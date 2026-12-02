//! Model Context Protocol: JSON-RPC message handling and the tool catalogue.
//!
//! Only the `tools` capability is implemented. The handler is stateless (no
//! sessions, no server-initiated messages), which lets the HTTP transport answer
//! every POST with a plain JSON body.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

use crate::auth::Access;
use crate::engine::{EditArgs, Engine, SearchArgs, WriteArgs};
use crate::search::Filters;

const SERVER_INSTRUCTIONS: &str = "LessMemory is a shared, persistent Markdown memory. \
Search it before answering questions about past work, decisions, conventions or people \
(search, then read). Save durable knowledge with write: decisions and their reasons, \
gotchas, conventions, how-tos. Prefer editing an existing note over creating a near \
duplicate. Use facts (`- [category] text`) and links (`- kind [[Other Note]]`) to \
structure notes. Never store secrets or confidential third-party code.";

/// Handle one JSON-RPC message for a caller with `access`. Returns `None` for
/// notifications.
pub fn handle(engine: &Arc<Engine>, msg: &Value, access: &Access) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or(Value::Null);

    // Notifications (no id) never get a response.
    let id = id?;

    let result = match method {
        "initialize" => Ok(initialize(&params)),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": visible_tools(access) })),
        "tools/call" => Ok(call_tool(engine, &params, access)),
        "resources/list" => Ok(json!({ "resources": [] })),
        "prompts/list" => Ok(json!({ "prompts": [] })),
        _ => Err((-32601, format!("method not found: {method}"))),
    };
    Some(match result {
        Ok(r) => json!({ "jsonrpc": "2.0", "id": id, "result": r }),
        Err((code, message)) => {
            json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
        }
    })
}

fn initialize(params: &Value) -> Value {
    // We only use the stable core of the protocol (tools), so accepting the
    // version the client asks for is safe and avoids needless negotiation failures.
    let version = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or("2025-06-18")
        .to_string();
    json!({
        "protocolVersion": version,
        "capabilities": { "tools": { "listChanged": false } },
        "serverInfo": { "name": "lessmemory", "version": env!("CARGO_PKG_VERSION") },
        "instructions": SERVER_INSTRUCTIONS,
    })
}

/// The tools a caller may use: a read-only token does not even see the others,
/// which also keeps its agents' context smaller.
fn visible_tools(access: &Access) -> Vec<Value> {
    tool_list()
        .into_iter()
        .filter(|t| !access.read_only || is_read_only(t))
        .collect()
}

fn is_read_only(tool: &Value) -> bool {
    tool["annotations"]["readOnlyHint"].as_bool() == Some(true)
}

/// Check a call against the caller's access, then run it.
fn authorized_dispatch(
    engine: &Arc<Engine>,
    name: &str,
    args: &Value,
    access: &Access,
) -> Result<String> {
    let Some(tool) = tool_list().into_iter().find(|t| t["name"] == name) else {
        return dispatch(engine, name, args); // reports the unknown tool
    };
    if name == "projects" {
        let listing = access.filter_projects(engine.projects()?);
        return Ok(serde_json::to_string_pretty(&listing)?);
    }
    let requested = s(args, "project");
    // A scoped token learns nothing about projects outside its scope, not even
    // whether they exist: refuse before the name is looked up.
    if let Some(p) = requested.as_deref()
        && !access.allows_project(p)
    {
        access.check_call(name, is_read_only(&tool), p)?;
    }
    let (project, _) = engine.config.project(requested.as_deref())?;
    access.check_call(name, is_read_only(&tool), project)?;
    crate::provenance::with_actor(&access.name, || dispatch(engine, name, args))
}

fn call_tool(engine: &Arc<Engine>, params: &Value, access: &Access) -> Value {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    match authorized_dispatch(engine, name, &args, access) {
        Ok(text) => json!({ "content": [{ "type": "text", "text": text }] }),
        // Tool failures are results with isError, so the model can read and adapt.
        Err(e) => {
            json!({ "content": [{ "type": "text", "text": format!("{e:#}") }], "isError": true })
        }
    }
}

fn s(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|v| !v.is_empty())
}

fn req(args: &Value, key: &str) -> Result<String> {
    s(args, key).ok_or_else(|| anyhow!("missing required argument `{key}`"))
}

fn n(args: &Value, key: &str) -> Option<u64> {
    args.get(key)
        .and_then(|v| v.as_u64().or_else(|| v.as_str()?.parse().ok()))
}

fn string_list(args: &Value, key: &str) -> Vec<String> {
    match args.get(key) {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect(),
        Some(Value::String(s)) => s
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

pub fn dispatch(engine: &Arc<Engine>, name: &str, args: &Value) -> Result<String> {
    let project = s(args, "project");
    let project = project.as_deref();
    match name {
        "search" => {
            let hits = engine.search(&SearchArgs {
                query: req(args, "query")?,
                project: project.map(str::to_string),
                mode: s(args, "mode"),
                limit: n(args, "limit").map(|v| v as usize),
                filters: Filters {
                    kind: s(args, "type"),
                    tag: s(args, "tag"),
                    folder: s(args, "folder"),
                },
            })?;
            if hits.is_empty() {
                return Ok(
                    "No matches. Try other words, or mode=semantic for meaning-based search."
                        .into(),
                );
            }
            let mut out = String::new();
            for (i, h) in hits.iter().enumerate() {
                let section = if h.section.is_empty() || h.section == h.title {
                    String::new()
                } else {
                    format!(" § {}", h.section)
                };
                out.push_str(&format!(
                    "{}. {} ({}) [{:.2}]{section}\n   path: {}\n   {}\n",
                    i + 1,
                    h.title,
                    h.kind,
                    h.score,
                    h.path,
                    h.snippet
                ));
            }
            Ok(out)
        }
        "read" => {
            let (row, content) = engine.read(&req(args, "identifier")?, project)?;
            Ok(format!(
                "path: {}\nchecksum: {}\n\n{}",
                row.path, row.checksum, content
            ))
        }
        "write" => {
            let w = engine.write(&WriteArgs {
                title: req(args, "title")?,
                content: req(args, "content")?,
                folder: s(args, "folder"),
                path: s(args, "path"),
                tags: string_list(args, "tags"),
                kind: s(args, "type"),
                project: project.map(str::to_string),
                overwrite: args
                    .get("overwrite")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            })?;
            let verb = if w.created { "Created" } else { "Overwrote" };
            Ok(format!("{verb} {}\nchecksum: {}", w.path, w.checksum))
        }
        "edit" => {
            let w = engine.edit(&EditArgs {
                identifier: req(args, "identifier")?,
                project: project.map(str::to_string),
                operation: req(args, "operation")?,
                content: s(args, "content").unwrap_or_default(),
                find: s(args, "find"),
                section: s(args, "section"),
                expected_checksum: s(args, "expected_checksum"),
            })?;
            Ok(format!("Edited {}\nchecksum: {}", w.path, w.checksum))
        }
        "delete" => Ok(format!(
            "Deleted {}",
            engine.delete(&req(args, "identifier")?, project)?
        )),
        "move" => {
            let dest = engine.move_note(
                &req(args, "identifier")?,
                &req(args, "destination")?,
                project,
            )?;
            Ok(format!("Moved to {dest}"))
        }
        "list" => Ok(serde_json::to_string_pretty(
            &engine.list(s(args, "folder").as_deref(), project)?,
        )?),
        "context" => Ok(serde_json::to_string_pretty(
            &engine.context(&req(args, "identifier")?, project)?,
        )?),
        "recent" => {
            let rows = engine.recent(
                project,
                n(args, "days").unwrap_or(7),
                n(args, "limit").unwrap_or(20) as usize,
            )?;
            if rows.is_empty() {
                return Ok("No notes changed in that period.".into());
            }
            Ok(rows
                .iter()
                .map(|r| format!("- {} ({})", r.title, r.path))
                .collect::<Vec<_>>()
                .join("\n"))
        }
        "projects" => Ok(serde_json::to_string_pretty(&engine.projects()?)?),
        other => Err(anyhow!("unknown tool '{other}'")),
    }
}

fn tool(name: &str, description: &str, props: Value, required: &[&str], read_only: bool) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": { "type": "object", "properties": props, "required": required },
        "annotations": { "readOnlyHint": read_only, "destructiveHint": name == "delete" },
    })
}

pub fn tool_list() -> Vec<Value> {
    let project =
        json!({ "type": "string", "description": "Project name; omit for the default project." });
    let ident = json!({ "type": "string", "description": "Note path (e.g. area/note.md), permalink, or title." });
    vec![
        tool(
            "search",
            "Ranked search over notes. mode: auto (hybrid when vectors exist), text (keywords, BM25), semantic (meaning), hybrid. Returns titles, paths and snippets; follow up with read.",
            json!({
                "query": { "type": "string" },
                "mode": { "type": "string", "enum": ["auto", "text", "semantic", "hybrid"] },
                "limit": { "type": "integer", "minimum": 1, "maximum": 50 },
                "type": { "type": "string", "description": "Only notes with this frontmatter type." },
                "tag": { "type": "string", "description": "Only notes with this tag." },
                "folder": { "type": "string", "description": "Only notes under this folder." },
                "project": project,
            }),
            &["query"],
            true,
        ),
        tool(
            "read",
            "Read a note's full Markdown. The returned checksum can guard a later edit.",
            json!({ "identifier": ident, "project": project }),
            &["identifier"],
            true,
        ),
        tool(
            "write",
            "Create a note (fails if it exists unless overwrite=true). Body is Markdown; use `- [category] fact` lines and `- relation [[Other Note]]` links for structure.",
            json!({
                "title": { "type": "string" },
                "content": { "type": "string", "description": "Markdown body (frontmatter is generated)." },
                "folder": { "type": "string", "description": "Folder inside the project, e.g. decisions/infra." },
                "path": { "type": "string", "description": "Explicit relative .md path; overrides folder+title." },
                "tags": { "type": "array", "items": { "type": "string" } },
                "type": { "type": "string", "description": "Frontmatter type, default note." },
                "overwrite": { "type": "boolean" },
                "project": project,
            }),
            &["title", "content"],
            false,
        ),
        tool(
            "edit",
            "Change an existing note in place. operation: append | prepend | replace (exact unique `find` -> content) | replace_section (`section` heading) | replace_all.",
            json!({
                "identifier": ident,
                "operation": { "type": "string", "enum": ["append", "prepend", "replace", "replace_section", "replace_all"] },
                "content": { "type": "string" },
                "find": { "type": "string" },
                "section": { "type": "string" },
                "expected_checksum": { "type": "string", "description": "Checksum from read; the edit fails if the note changed since." },
                "project": project,
            }),
            &["identifier", "operation"],
            false,
        ),
        tool(
            "context",
            "A note's structure: facts, outgoing links and backlinks. Use to walk related notes.",
            json!({ "identifier": ident, "project": project }),
            &["identifier"],
            true,
        ),
        tool(
            "list",
            "List notes and subfolders in a folder (root when omitted).",
            json!({ "folder": { "type": "string" }, "project": project }),
            &[],
            true,
        ),
        tool(
            "recent",
            "Notes changed in the last N days, newest first.",
            json!({ "days": { "type": "integer", "minimum": 1 }, "limit": { "type": "integer" }, "project": project }),
            &[],
            true,
        ),
        tool(
            "move",
            "Move or rename a note. destination: a folder, or a full relative .md path.",
            json!({ "identifier": ident, "destination": { "type": "string" }, "project": project }),
            &["identifier", "destination"],
            false,
        ),
        tool(
            "delete",
            "Delete a note file.",
            json!({ "identifier": ident, "project": project }),
            &["identifier"],
            false,
        ),
        tool(
            "projects",
            "List projects with note counts.",
            json!({}),
            &[],
            true,
        ),
    ]
}
