//! Transports: MCP over HTTP (one resident process shared by every agent) and MCP
//! over stdio (one process per client, for hosts that only speak stdio).
//!
//! The HTTP side runs on a single-threaded Tokio runtime. Tool calls run on Tokio's
//! blocking pool, whose threads are created on demand and exit after a few idle
//! seconds, so a resting server is one parked thread waiting on epoll.

use std::convert::Infallible;
use std::io::{BufRead, Write};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Bytes, Incoming};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, HOST, ORIGIN};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::Value;
use tokio::net::TcpListener;

use crate::auth::{self, Access};
use crate::engine::Engine;
use crate::mcp;

const MAX_BODY: usize = 8 * 1024 * 1024;

pub fn serve_http(engine: Arc<Engine>, bind: &str) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .max_blocking_threads(4)
        .thread_keep_alive(Duration::from_secs(5))
        .thread_stack_size(512 * 1024)
        .build()?;
    runtime.block_on(async move {
        let listener = bind_listener(bind).await?;
        check_exposure(
            listener.local_addr()?,
            engine.config.server.requires_token(),
        )?;
        eprintln!(
            "lessmemory: serving MCP on http://{}/mcp",
            listener.local_addr()?
        );
        loop {
            let (stream, _) = match listener.accept().await {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("lessmemory: accept failed: {e}");
                    // Back off so a persistent error (fd exhaustion) cannot spin.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            };
            let engine = engine.clone();
            tokio::spawn(async move {
                let service = service_fn(move |req| route(engine.clone(), req));
                let conn = http1::Builder::new()
                    .timer(TokioTimer::new())
                    .header_read_timeout(Duration::from_secs(30))
                    .keep_alive(true)
                    .serve_connection(TokioIo::new(stream), service);
                if let Err(e) = conn.await
                    && !e.is_incomplete_message()
                {
                    eprintln!("lessmemory: connection error: {e}");
                }
            });
        }
    })
}

/// Use a socket handed over by systemd socket activation when present, so the
/// unit can start the daemon on the first connection.
async fn bind_listener(bind: &str) -> Result<TcpListener> {
    if std::env::var("LISTEN_FDS").ok().as_deref() == Some("1")
        && std::env::var("LISTEN_PID").ok() == Some(std::process::id().to_string())
    {
        use std::os::fd::FromRawFd;
        // SAFETY: with LISTEN_PID matching, fd 3 is the descriptor systemd passed us
        // and nothing else owns it. If it is not a TCP listener, later socket calls
        // return errors (reported at startup); it is not memory-unsafe.
        let std_listener = unsafe { std::net::TcpListener::from_raw_fd(3) };
        std_listener.set_nonblocking(true)?;
        return Ok(TcpListener::from_std(std_listener)?);
    }
    TcpListener::bind(bind)
        .await
        .with_context(|| format!("binding {bind}"))
}

/// Refuse to serve beyond loopback without a bearer token.
fn check_exposure(addr: SocketAddr, requires_token: bool) -> Result<()> {
    if !addr.ip().is_loopback() && !requires_token {
        bail!(
            "refusing to listen on {addr}: it is not a loopback address and no token is set; \
             set server.token (or LESSMEMORY_TOKEN) or bind to 127.0.0.1"
        );
    }
    Ok(())
}

async fn route(
    engine: Arc<Engine>,
    req: Request<Incoming>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    let access = if engine.config.server.requires_token() {
        let presented = req
            .headers()
            .get(AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        match presented.and_then(|t| auth::authenticate(&engine.config.server, t)) {
            Some(access) => access,
            None => {
                return Ok(plain(
                    StatusCode::UNAUTHORIZED,
                    "missing or wrong bearer token",
                ));
            }
        }
    } else if local_request(&req) {
        Access::full("local")
    } else {
        // Without a token, refuse foreign Host and Origin values (DNS rebinding).
        return Ok(plain(StatusCode::FORBIDDEN, "host or origin not allowed"));
    };

    let path = req.uri().path().trim_end_matches('/');
    match (req.method(), path) {
        (&Method::POST, "/mcp") => Ok(handle_post(engine, req, access).await),
        (&Method::GET, "/health") => {
            let body = tokio::task::spawn_blocking(move || engine.status())
                .await
                .ok()
                .and_then(|r| r.ok())
                .map(|v| v.to_string())
                .unwrap_or_else(|| "{}".into());
            Ok(json_response(StatusCode::OK, body))
        }
        // Stateless server: no SSE stream and no sessions to delete.
        (_, "/mcp") => Ok(plain(StatusCode::METHOD_NOT_ALLOWED, "use POST")),
        _ => Ok(plain(StatusCode::NOT_FOUND, "not found")),
    }
}

async fn handle_post(
    engine: Arc<Engine>,
    req: Request<Incoming>,
    access: Access,
) -> Response<Full<Bytes>> {
    // The timer lives only while a body is being read.
    let read = tokio::time::timeout(
        Duration::from_secs(30),
        Limited::new(req.into_body(), MAX_BODY).collect(),
    );
    let body = match read.await {
        Ok(Ok(b)) => b.to_bytes(),
        Ok(Err(_)) => return plain(StatusCode::PAYLOAD_TOO_LARGE, "body too large"),
        Err(_) => return plain(StatusCode::REQUEST_TIMEOUT, "body read timed out"),
    };
    // Refuse arrays before parsing so a huge batch costs nothing.
    if body.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'[') {
        return json_response(StatusCode::BAD_REQUEST, batch_error().to_string());
    }
    let message: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            let err = serde_json::json!({
                "jsonrpc": "2.0", "id": null,
                "error": { "code": -32700, "message": format!("parse error: {e}") }
            });
            return json_response(StatusCode::BAD_REQUEST, err.to_string());
        }
    };
    if message.is_array() {
        return json_response(StatusCode::BAD_REQUEST, batch_error().to_string());
    }
    let reply = tokio::task::spawn_blocking(move || mcp::handle(&engine, &message, &access)).await;
    match reply {
        Ok(Some(v)) => json_response(StatusCode::OK, v.to_string()),
        Ok(None) => plain(StatusCode::ACCEPTED, ""),
        // Release builds use panic = "abort", so this only fires for a cancelled task.
        Err(_) => plain(StatusCode::INTERNAL_SERVER_ERROR, "handler failed"),
    }
}

/// JSON-RPC batching was removed from MCP (2025-06-18); arrays are refused.
fn batch_error() -> Value {
    serde_json::json!({
        "jsonrpc": "2.0", "id": null,
        "error": { "code": -32600, "message": "batching not supported" }
    })
}

/// `localhost`, `127.0.0.1` or `[::1]`, with an optional numeric `:port`.
fn local_authority(a: &str) -> bool {
    let (host, port) = if let Some(rest) = a.strip_prefix('[') {
        match rest.split_once(']') {
            Some((h, p)) => (h, p),
            None => return false,
        }
    } else {
        match a.find(':') {
            Some(i) => (&a[..i], &a[i..]),
            None => (a, ""),
        }
    };
    let host_ok = if a.starts_with('[') {
        host == "::1"
    } else {
        host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1"
    };
    let port_ok = port.is_empty()
        || port.strip_prefix(':').is_some_and(|d| {
            !d.is_empty() && d.len() <= 5 && d.bytes().all(|b| b.is_ascii_digit())
        });
    host_ok && port_ok
}

fn origin_ok(origin: &str) -> bool {
    origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
        .is_some_and(local_authority)
}

/// Non-browser clients send no Origin; a Host header is required to be local.
fn local_request(req: &Request<Incoming>) -> bool {
    let host_ok = match req.headers().get(HOST) {
        Some(h) => h.to_str().is_ok_and(local_authority),
        None => req
            .uri()
            .authority()
            .is_none_or(|a| local_authority(a.as_str())),
    };
    let origin_good = match req.headers().get(ORIGIN) {
        Some(o) => o.to_str().is_ok_and(origin_ok),
        None => true,
    };
    host_ok && origin_good
}

fn json_response(status: StatusCode, body: String) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(body)))
        .expect("static response parts are valid")
}

fn plain(status: StatusCode, text: &str) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(Full::new(Bytes::from(text.to_string())))
        .expect("static response parts are valid")
}

/// MCP over stdio: newline-delimited JSON-RPC on stdin/stdout.
pub fn serve_stdio(engine: Arc<Engine>) -> Result<()> {
    // The process that spawned us owns it: full access.
    let stdio = Access::full("stdio");
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if line.trim_start().starts_with('[') {
            writeln!(stdout, "{}", batch_error())?;
            stdout.flush()?;
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(Value::Array(_)) => Some(batch_error()),
            Ok(msg) => mcp::handle(&engine, &msg, &stdio),
            Err(e) => Some(serde_json::json!({
                "jsonrpc": "2.0", "id": null,
                "error": { "code": -32700, "message": format!("parse error: {e}") }
            })),
        };
        if let Some(v) = reply {
            writeln!(stdout, "{v}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_table() {
        for ok in [
            "http://localhost",
            "http://localhost:3000",
            "https://127.0.0.1:8765",
            "http://[::1]",
            "http://[::1]:80",
        ] {
            assert!(origin_ok(ok), "{ok}");
        }
        for bad in [
            "null",
            "",
            "http://[::1].evil.com",
            "evil://localhost",
            "http://localhost.evil.com",
            "http://localhost:80.evil.com",
            "http://localhost:",
            "http://localhost/",
            "http://localhost@evil.com",
            "http://evil.com",
            "ftp://localhost",
            "http://127.0.0.1.evil.com",
            "http://[::1",
        ] {
            assert!(!origin_ok(bad), "{bad}");
        }
    }

    #[test]
    fn host_table() {
        for ok in [
            "localhost",
            "LOCALHOST:80",
            "localhost:8765",
            "127.0.0.1:1",
            "[::1]:8765",
        ] {
            assert!(local_authority(ok), "{ok}");
        }
        for bad in [
            "evil.com",
            "localhost.evil.com:80",
            "10.0.0.1:8765",
            "[::2]",
            "localhost:abc",
        ] {
            assert!(!local_authority(bad), "{bad}");
        }
    }

    #[test]
    fn exposure_needs_token() {
        let lo: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let lo6: SocketAddr = "[::1]:1".parse().unwrap();
        let any: SocketAddr = "0.0.0.0:1".parse().unwrap();
        let lan: SocketAddr = "192.168.1.5:1".parse().unwrap();
        assert!(check_exposure(lo, false).is_ok());
        assert!(check_exposure(lo6, false).is_ok());
        assert!(check_exposure(any, false).is_err());
        assert!(check_exposure(lan, false).is_err());
        assert!(check_exposure(any, true).is_ok());
    }

    #[test]
    fn batch_is_rejected_with_32600() {
        let e = batch_error();
        assert_eq!(e["error"]["code"], -32600);
        assert_eq!(e["error"]["message"], "batching not supported");
    }
}
