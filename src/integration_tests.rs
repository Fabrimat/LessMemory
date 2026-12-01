//! End-to-end tests of the tool layer against a real temporary index: argument
//! parsing and output of `mcp::dispatch`, keyword search, and note lookups.
//! Embedding is off, so no worker is ever started.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::config::Config;
use crate::engine::Engine;
use crate::mcp;
use crate::search::{self, Filters};

struct Fixture {
    root: tempfile::TempDir,
    _data: tempfile::TempDir,
    engine: Arc<Engine>,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.projects.clear();
        config
            .projects
            .insert("p".into(), root.path().to_path_buf());
        config
            .projects
            .insert("other".into(), root.path().join("other-project"));
        config.default_project = "p".into();
        config.data_dir = data.path().to_path_buf();
        config.embed.enabled = false;
        let engine = Engine::open(config).unwrap();
        Fixture {
            root,
            _data: data,
            engine,
        }
    }

    fn call(&self, tool: &str, args: Value) -> String {
        mcp::dispatch(&self.engine, tool, &args).unwrap_or_else(|e| panic!("{tool} {args}: {e:#}"))
    }

    fn fails(&self, tool: &str, args: Value) -> String {
        format!(
            "{:#}",
            mcp::dispatch(&self.engine, tool, &args).expect_err("expected an error")
        )
    }

    fn file(&self, rel: &str, text: &str) {
        let path = self.root.path().join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn text(&self, query: &str, filters: &Filters) -> Vec<String> {
        search::text(&self.engine.store(), "p", query, filters, 10)
            .unwrap()
            .into_iter()
            .map(|h| h.path)
            .collect()
    }
}

#[test]
fn write_read_edit_and_search_round_trip() {
    let f = Fixture::new();
    let out = f.call(
        "write",
        json!({"title": "Release Process", "folder": "ops", "content": "- [rule] Tag first #release\n\nCut from tags.", "tags": "ops, release", "type": "guide"}),
    );
    assert!(
        out.starts_with("Created ops/Release Process.md\nchecksum: "),
        "{out}"
    );
    let again = f.fails(
        "write",
        json!({"title": "Release Process", "folder": "ops", "content": "x"}),
    );
    assert!(again.contains("already exists"), "{again}");

    let read = f.call("read", json!({"identifier": "release-process"}));
    assert!(
        read.starts_with("path: ops/Release Process.md\nchecksum: "),
        "{read}"
    );
    assert!(read.contains("type: guide") && read.contains("Cut from tags."));
    let checksum = read
        .lines()
        .nth(1)
        .unwrap()
        .trim_start_matches("checksum: ");

    let edited = f.call(
        "edit",
        json!({"identifier": "Release Process", "operation": "append", "content": "Then announce.", "expected_checksum": checksum}),
    );
    assert!(
        edited.starts_with("Edited ops/Release Process.md"),
        "{edited}"
    );
    let stale = f.fails(
        "edit",
        json!({"identifier": "ops/Release Process.md", "operation": "append", "content": "x", "expected_checksum": checksum}),
    );
    assert!(stale.contains("changed since you read it"), "{stale}");

    let hits = f.call("search", json!({"query": "announce"}));
    assert!(hits.starts_with("1. Release Process (guide) ["), "{hits}");
    assert!(hits.contains("path: ops/Release Process.md"), "{hits}");
    let none = f.call("search", json!({"query": "zebra"}));
    assert!(none.starts_with("No matches."), "{none}");
    let filtered = f.call("search", json!({"query": "announce", "type": "decision"}));
    assert!(filtered.starts_with("No matches."), "{filtered}");
}

#[test]
fn listing_context_recent_projects_move_delete() {
    let f = Fixture::new();
    f.file(
        "a/one.md",
        "# One\n\n- depends_on [[Two]]\n- [[Missing Note]]\n",
    );
    f.file("a/b/two.md", "# Two\n\nBack to [[One]].\n");
    f.engine.scan_all(false).unwrap();

    let list: Value = serde_json::from_str(&f.call("list", json!({"folder": "a"}))).unwrap();
    assert_eq!(list["notes"][0]["path"], "a/one.md");
    assert_eq!(list["folders"], json!([{"folder": "a/b/", "notes": 1}]));

    let ctx: Value =
        serde_json::from_str(&f.call("context", json!({"identifier": "One"}))).unwrap();
    assert_eq!(
        ctx["links_out"],
        json!([
            {"kind": "depends_on", "target": "Two", "path": "a/b/two.md"},
            {"kind": "relates_to", "target": "Missing Note", "path": null}
        ])
    );
    assert_eq!(
        ctx["links_in"],
        json!([{"kind": "links_to", "from": "Two", "path": "a/b/two.md"}])
    );

    let recent = f.call("recent", json!({"days": "3"}));
    assert!(recent.contains("- One (a/one.md)") && recent.contains("- Two (a/b/two.md)"));

    let projects: Value = serde_json::from_str(&f.call("projects", json!({}))).unwrap();
    assert_eq!(projects[1]["name"], "p");
    assert_eq!(projects[1]["notes"], 2);
    assert_eq!(projects[1]["default"], true);
    assert_eq!(projects[0]["notes"], 0);

    assert_eq!(
        f.call(
            "move",
            json!({"identifier": "a/one.md", "destination": "c"})
        ),
        "Moved to c/one.md"
    );
    assert!(f.root.path().join("c/one.md").exists());
    assert_eq!(
        f.call("delete", json!({"identifier": "One"})),
        "Deleted c/one.md"
    );
    assert!(!f.root.path().join("c/one.md").exists());
    assert!(
        f.fails("read", json!({"identifier": "One"}))
            .contains("no note 'One'")
    );
}

#[test]
fn bad_arguments_are_reported() {
    let f = Fixture::new();
    assert!(
        f.fails("search", json!({}))
            .contains("missing required argument `query`")
    );
    assert!(
        f.fails("write", json!({"title": "T"}))
            .contains("`content`")
    );
    assert!(f.fails("nope", json!({})).contains("unknown tool 'nope'"));
    assert!(
        f.fails("list", json!({"project": "ghost"}))
            .contains("unknown project 'ghost'")
    );
    assert!(
        f.fails(
            "write",
            json!({"title": "T", "content": "x", "path": "../x.md"})
        )
        .contains("inside the project")
    );
    let mode = f.fails("search", json!({"query": "x", "mode": "fuzzy"}));
    assert!(mode.contains("unknown search mode"), "{mode}");
}

#[test]
fn text_search_ranks_filters_and_falls_back() {
    let f = Fixture::new();
    f.file(
        "infra/deploy.md",
        "---\ntype: guide\ntags: [ops]\n---\n# Deploy\n\nKubernetes rollout and rollback.\n",
    );
    f.file(
        "notes/rollout.md",
        "# Rollout diary\n\nThe rollout went fine.\n",
    );
    f.file(
        "notes/other.md",
        "# Other\n\nNothing about deployments here, only kubernetes.\n",
    );
    f.engine.scan_all(false).unwrap();
    let none = Filters::default();

    // All terms first: only the note with both words, ranked first.
    assert_eq!(f.text("kubernetes rollback", &none)[0], "infra/deploy.md");
    // A missing term falls back to any term instead of returning nothing.
    let any = f.text("rollout zeppelin", &none);
    assert!(any.contains(&"notes/rollout.md".to_string()), "{any:?}");
    // The last word is a prefix (typed so far).
    assert_eq!(f.text("roll", &none).len(), 2);
    // FTS5 syntax in user text is inert, not an error.
    assert!(!f.text("kubernetes OR NEAR( \"* -", &none).is_empty());
    assert!(f.text("  ...  ", &none).is_empty());

    let only = |kind: Option<&str>, tag: Option<&str>, folder: Option<&str>| Filters {
        kind: kind.map(str::to_string),
        tag: tag.map(str::to_string),
        folder: folder.map(str::to_string),
    };
    assert_eq!(
        f.text("kubernetes", &only(Some("guide"), None, None)),
        ["infra/deploy.md"]
    );
    assert_eq!(
        f.text("kubernetes", &only(None, Some("ops"), None)),
        ["infra/deploy.md"]
    );
    assert_eq!(
        f.text("kubernetes", &only(None, None, Some("notes/"))),
        ["notes/other.md"]
    );
    assert!(
        f.text("kubernetes", &only(None, Some("missing"), None))
            .is_empty()
    );
}

#[test]
fn lookups_by_path_permalink_and_title() {
    let f = Fixture::new();
    f.file(
        "area/Topic Note.md",
        "---\ntitle: Topic Note\npermalink: area/topic\n---\nbody\n",
    );
    f.file("x/dup.md", "# Same\n");
    f.file("y/dup.md", "# Same\n");
    f.engine.scan_all(false).unwrap();
    let store = f.engine.store();
    let path = |ident: &str| store.resolve("p", ident).unwrap().map(|r| r.path);
    let want = Some("area/Topic Note.md".to_string());
    assert_eq!(path("area/Topic Note.md"), want);
    assert_eq!(path("area/Topic Note"), want);
    assert_eq!(path("memory://area/topic"), want);
    assert_eq!(path("topic note"), want);
    assert_eq!(path("nothing"), None);
    // `resolve` picks one of several matches; `resolve_unique` refuses.
    assert!(path("Same").is_some());
    let err = store.resolve_unique("p", "Same").unwrap_err().to_string();
    assert!(
        err.contains("x/dup.md") && err.contains("y/dup.md"),
        "{err}"
    );
    assert_eq!(
        store.resolve_unique("p", "y/dup").unwrap().map(|r| r.path),
        Some("y/dup.md".to_string())
    );
    // Projects are separate namespaces.
    assert_eq!(
        store.resolve("other", "Same").unwrap().map(|r| r.path),
        None
    );
}
