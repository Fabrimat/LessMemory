//! Who a request is and what it may do.
//!
//! `server.token` (or `LESSMEMORY_TOKEN`) is the original single token and keeps
//! granting full access. `[[server.tokens]]` adds named tokens, each optionally
//! limited to some projects and/or to read-only tools, so one server can be
//! shared between trusted writers and read-only consumers. Without any token the
//! server only answers loopback requests and every caller has full access.

use anyhow::{Result, bail};
use serde_json::Value;

use crate::config::ServerConfig;

/// The rights attached to one request.
#[derive(Debug, Clone, PartialEq)]
pub struct Access {
    /// Token name (`default` for `server.token`, `local` without auth, `cli`
    /// and `stdio` for the local transports).
    pub name: String,
    /// Projects this caller may use; `None` means all.
    pub projects: Option<Vec<String>>,
    /// Only read-only tools.
    pub read_only: bool,
}

impl Access {
    pub fn full(name: &str) -> Self {
        Access {
            name: name.to_string(),
            projects: None,
            read_only: false,
        }
    }

    pub fn allows_project(&self, project: &str) -> bool {
        self.projects
            .as_ref()
            .is_none_or(|p| p.iter().any(|q| q == project))
    }

    /// Refuse a tool call this caller may not make. `read_only_tool` tells
    /// whether the tool only reads; `project` is the project the call resolves
    /// to (the default one when the arguments name none).
    pub fn check_call(&self, tool: &str, read_only_tool: bool, project: &str) -> Result<()> {
        if self.read_only && !read_only_tool {
            bail!("token '{}' is read-only; `{tool}` changes notes", self.name);
        }
        if !self.allows_project(project) {
            let allowed = self.projects.as_deref().unwrap_or_default().join(", ");
            bail!(
                "token '{}' may not use project '{project}' (allowed: {allowed}); pass `project`",
                self.name
            );
        }
        Ok(())
    }

    /// Keep only the entries of a `projects` listing this caller may see.
    pub fn filter_projects(&self, listing: Value) -> Value {
        match listing {
            Value::Array(items) => Value::Array(
                items
                    .into_iter()
                    .filter(|p| p["name"].as_str().is_some_and(|n| self.allows_project(n)))
                    .collect(),
            ),
            other => other,
        }
    }
}

/// The access a bearer token grants, or `None` if it matches no token.
/// Every configured token is compared, in constant time, so the answer time
/// does not depend on which one (if any) matched.
pub fn authenticate(server: &ServerConfig, presented: &str) -> Option<Access> {
    let mut found = None;
    if let Some(t) = &server.token
        && constant_time_eq(presented.as_bytes(), t.as_bytes())
    {
        found = Some(Access::full("default"));
    }
    for scoped in &server.tokens {
        if constant_time_eq(presented.as_bytes(), scoped.token.as_bytes()) && found.is_none() {
            found = Some(Access {
                name: scoped.name.clone(),
                projects: (!scoped.projects.is_empty()).then(|| scoped.projects.clone()),
                read_only: scoped.read_only,
            });
        }
    }
    found
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TokenConfig;

    fn server() -> ServerConfig {
        ServerConfig {
            token: Some("admin-secret".into()),
            tokens: vec![
                TokenConfig {
                    name: "reader".into(),
                    token: "reader-secret".into(),
                    projects: vec!["work".into()],
                    read_only: true,
                    token_env: None,
                },
                TokenConfig {
                    name: "writer".into(),
                    token: "writer-secret".into(),
                    projects: Vec::new(),
                    read_only: false,
                    token_env: None,
                },
            ],
            ..ServerConfig::default()
        }
    }

    #[test]
    fn tokens_map_to_their_access() {
        let s = server();
        assert_eq!(
            authenticate(&s, "admin-secret"),
            Some(Access::full("default"))
        );
        let reader = authenticate(&s, "reader-secret").unwrap();
        assert_eq!(reader.name, "reader");
        assert!(reader.read_only);
        assert!(reader.allows_project("work") && !reader.allows_project("main"));
        assert_eq!(authenticate(&s, "writer-secret").unwrap().projects, None);
        assert_eq!(authenticate(&s, "wrong"), None);
        assert_eq!(authenticate(&s, ""), None);
    }

    #[test]
    fn calls_are_checked() {
        let reader = authenticate(&server(), "reader-secret").unwrap();
        assert!(reader.check_call("search", true, "work").is_ok());
        let e = reader
            .check_call("write", false, "work")
            .unwrap_err()
            .to_string();
        assert!(e.contains("read-only"), "{e}");
        let e = reader
            .check_call("search", true, "main")
            .unwrap_err()
            .to_string();
        assert!(e.contains("allowed: work"), "{e}");
        assert!(Access::full("x").check_call("delete", false, "any").is_ok());
        let listing = serde_json::json!([{"name": "main"}, {"name": "work"}]);
        assert_eq!(
            reader.filter_projects(listing),
            serde_json::json!([{"name": "work"}])
        );
    }

    #[test]
    fn mcp_calls_respect_access() {
        use serde_json::json;
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.projects.clear();
        config
            .projects
            .insert("main".into(), root.path().join("main"));
        config
            .projects
            .insert("work".into(), root.path().join("work"));
        config.default_project = "main".into();
        config.data_dir = data.path().to_path_buf();
        config.embed.enabled = false;
        let engine = crate::engine::Engine::open(config).unwrap();
        engine.scan_all(false).unwrap(); // creates the project directories
        let reader = Access {
            name: "reader".into(),
            projects: Some(vec!["work".into()]),
            read_only: true,
        };
        let call = |access: &Access, name: &str, args: Value| {
            let msg = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": name, "arguments": args}});
            crate::mcp::handle(&engine, &msg, access).unwrap()["result"].clone()
        };

        let list = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"});
        let tools = crate::mcp::handle(&engine, &list, &reader).unwrap();
        let names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert!(
            names.contains(&"search") && !names.contains(&"write"),
            "{names:?}"
        );

        let write = json!({"title": "T", "content": "x", "project": "work"});
        let denied = call(&reader, "write", write.clone());
        assert_eq!(denied["isError"], true);
        assert!(
            denied["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("read-only")
        );
        // The default project is not allowed for this token, so it must say which.
        let other = call(&reader, "list", json!({}));
        assert!(
            other["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("allowed: work")
        );
        assert!(
            call(&reader, "list", json!({"project": "work"}))
                .get("isError")
                .is_none()
        );
        // An unknown project gets the same answer as a forbidden one.
        let ghost = call(&reader, "list", json!({"project": "ghost"}));
        let ghost = ghost["content"][0]["text"].as_str().unwrap();
        assert!(
            ghost.contains("allowed: work") && !ghost.contains("main"),
            "{ghost}"
        );
        let projects = call(&reader, "projects", json!({}));
        let text = projects["content"][0]["text"].as_str().unwrap();
        assert!(
            text.contains("\"work\"") && !text.contains("\"main\""),
            "{text}"
        );

        let full = Access::full("default");
        assert!(call(&full, "write", write).get("isError").is_none());
        assert!(root.path().join("work/T.md").exists());
    }
}
