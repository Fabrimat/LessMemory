//! Model Context Protocol: JSON-RPC message handling and the tool catalogue.
//!
//! Only the `tools` capability is implemented. The handler is stateless (no
//! sessions, no server-initiated messages), which lets the HTTP transport answer
//! every POST with a plain JSON body.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

use crate::engine::{EditArgs, Engine, SearchArgs, WriteArgs};
use crate::search::Filters;

const SERVER_INSTRUCTIONS: &str = "LessMemory is a shared, persistent Markdown memory. \
Search it before answering questions about past work, decisions, conventions or people \
(search, then read). Save durable knowledge with write: decisions and their reasons, \
gotchas, conventions, how-tos. Prefer editing an existing note over creating a near \
duplicate. Use facts (`- [category] text`) and links (`- kind [[Other Note]]`) to \
structure notes. Never store secrets or confidential third-party code.";

/// Handle one JSON-RPC message. Returns `None` for notifications.
pub fn handle(engine: &Arc<Engine>, msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or(Value::Null);

    // Notifications (no id) never get a response.
    let id = id?;

    let result = match method {
        "initialize" => Ok(initialize(&params)),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_list() })),
        "tools/call" => Ok(call_tool(engine, &params)),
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

fn call_tool(engine: &Arc<Engine>, params: &Value) -> Value {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    match dispatch(engine, name, &args) {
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
        "facts" => {
            let (project, _) = engine.config.project(project)?;
            let query = crate::facts::Query {
                category: s(args, "category"),
                tag: s(args, "tag"),
                folder: s(args, "folder"),
                contains: s(args, "contains"),
                limit: n(args, "limit").map_or(100, |v| v.min(500) as usize),
            };
            let found = crate::facts::query(&engine.store(), project, &query)?;
            if found.is_empty() {
                return Ok("No matching facts.".into());
            }
            // One line per fact keeps the answer small.
            Ok(found
                .iter()
                .map(|f| {
                    format!(
                        "- [{}] {} ({})",
                        f["category"].as_str().unwrap_or(""),
                        f["text"].as_str().unwrap_or(""),
                        f["path"].as_str().unwrap_or("")
                    )
                })
                .collect::<Vec<_>>()
                .join("\n"))
        }
        "doctor" => {
            let (project, _) = engine.config.project(project)?;
            let similarity = args
                .get("similarity")
                .and_then(Value::as_f64)
                .map_or(0.92, |v| v as f32);
            let report = crate::doctor::report(&engine.store(), project, similarity)?;
            Ok(serde_json::to_string_pretty(&report)?)
        }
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
            "facts",
            "List `- [category] text` facts across notes. Filters: category, tag, folder, contains.",
            json!({
                "category": { "type": "string" },
                "tag": { "type": "string" },
                "folder": { "type": "string" },
                "contains": { "type": "string" },
                "limit": { "type": "integer", "minimum": 1, "maximum": 500 },
                "project": project,
            }),
            &[],
            true,
        ),
        tool(
            "doctor",
            "Memory health report: broken links, duplicate titles, empty and near-duplicate notes.",
            json!({ "similarity": { "type": "number" }, "project": project }),
            &[],
            true,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_and_facts_are_read_only_and_small() {
        let tools = tool_list();
        for name in ["doctor", "facts"] {
            let t = tools.iter().find(|t| t["name"] == name).unwrap();
            assert_eq!(t["annotations"]["readOnlyHint"], true, "{name}");
            assert!(t["description"].as_str().unwrap().len() <= 100, "{name}");
        }
    }

    #[test]
    fn doctor_and_facts_answer_over_dispatch() {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("r.md"),
            "# R\n- [decision] Tag first #release\n- [[Nowhere]]\n",
        )
        .unwrap();
        let mut config = crate::config::Config::default();
        config.projects.clear();
        config
            .projects
            .insert("p".into(), root.path().to_path_buf());
        config.default_project = "p".into();
        config.data_dir = data.path().to_path_buf();
        config.embed.enabled = false;
        let engine = Engine::open(config).unwrap();
        engine.scan_all(false).unwrap();
        let facts = dispatch(&engine, "facts", &json!({"tag": "release"})).unwrap();
        assert_eq!(facts, "- [decision] Tag first #release (r.md)");
        let none = dispatch(&engine, "facts", &json!({"category": "gotcha"})).unwrap();
        assert_eq!(none, "No matching facts.");
        let report: Value =
            serde_json::from_str(&dispatch(&engine, "doctor", &json!({})).unwrap()).unwrap();
        assert_eq!(report["unresolved_links"][0]["target"], "Nowhere");
    }
}
