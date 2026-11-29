//! Transports: MCP over HTTP (one resident process shared by every agent) and MCP
//! over stdio (one process per client, for hosts that only speak stdio).
//!
//! The HTTP side runs on a single-threaded Tokio runtime. Tool calls run on Tokio's
//! blocking pool, whose threads are created on demand and exit after a few idle
//! seconds, so a resting server is one parked thread waiting on epoll.

use std::convert::Infallible;
use std::io::{BufRead, Write};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Bytes, Incoming};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, ORIGIN};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::Value;
use tokio::net::TcpListener;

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
        eprintln!(
            "lessmemory: serving MCP on http://{}/mcp",
            listener.local_addr()?
        );
        loop {
            let (stream, _) = match listener.accept().await {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("lessmemory: accept failed: {e}");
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
        // SAFETY: systemd guarantees fd 3 is the listening socket it passed us.
        let std_listener = unsafe { std::net::TcpListener::from_raw_fd(3) };
        std_listener.set_nonblocking(true)?;
        return Ok(TcpListener::from_std(std_listener)?);
    }
    TcpListener::bind(bind)
        .await
        .with_context(|| format!("binding {bind}"))
}

async fn route(
    engine: Arc<Engine>,
    req: Request<Incoming>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    if let Some(expected) = &engine.config.server.token {
        let ok = req
            .headers()
            .get(AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|t| constant_time_eq(t.as_bytes(), expected.as_bytes()));
        if !ok {
            return Ok(plain(
                StatusCode::UNAUTHORIZED,
                "missing or wrong bearer token",
            ));
        }
    } else if !origin_allowed(&req) {
        // Without a token, refuse browser requests from foreign origins (DNS rebinding).
        return Ok(plain(StatusCode::FORBIDDEN, "origin not allowed"));
    }

    let path = req.uri().path().trim_end_matches('/');
    match (req.method(), path) {
        (&Method::POST, "/mcp") => Ok(handle_post(engine, req).await),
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

async fn handle_post(engine: Arc<Engine>, req: Request<Incoming>) -> Response<Full<Bytes>> {
    let body = match Limited::new(req.into_body(), MAX_BODY).collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => return plain(StatusCode::PAYLOAD_TOO_LARGE, "body too large"),
    };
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
    let reply = tokio::task::spawn_blocking(move || match &message {
        Value::Array(batch) => {
            let out: Vec<Value> = batch
                .iter()
                .filter_map(|m| mcp::handle(&engine, m))
                .collect();
            (!out.is_empty()).then_some(Value::Array(out))
        }
        single => mcp::handle(&engine, single),
    })
    .await;
    match reply {
        Ok(Some(v)) => json_response(StatusCode::OK, v.to_string()),
        Ok(None) => plain(StatusCode::ACCEPTED, ""),
        Err(_) => plain(StatusCode::INTERNAL_SERVER_ERROR, "handler panicked"),
    }
}

fn origin_allowed(req: &Request<Incoming>) -> bool {
    let Some(origin) = req.headers().get(ORIGIN).and_then(|v| v.to_str().ok()) else {
        return true; // non-browser clients do not send Origin
    };
    let host = origin
        .split("://")
        .nth(1)
        .unwrap_or("")
        .split(['/', ':'])
        .next()
        .unwrap_or("");
    let host = if origin.contains("://[") {
        origin
            .split("://")
            .nth(1)
            .and_then(|r| r.split(']').next())
            .map(|h| h.trim_start_matches('['))
            .unwrap_or("")
    } else {
        host
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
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
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(Value::Array(batch)) => {
                let out: Vec<Value> = batch
                    .iter()
                    .filter_map(|m| mcp::handle(&engine, m))
                    .collect();
                (!out.is_empty()).then_some(Value::Array(out))
            }
            Ok(msg) => mcp::handle(&engine, &msg),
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
