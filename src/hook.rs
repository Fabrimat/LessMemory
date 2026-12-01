//! Agent lifecycle hooks (Claude Code and Codex share the same hook contract).
//!
//! Hooks make memory use automatic instead of relying on the model remembering to
//! search: `session-start` injects a short brief at the start of every session and
//! `prompt` injects the few notes that match the user's message. Both open the
//! index read-only and do keyword search only, so they finish in milliseconds and
//! never start the embedding worker. Any failure prints nothing and exits 0: a
//! broken memory must never block an agent.

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::{Value, json};

use crate::config::Config;
use crate::engine::now_millis;
use crate::search::{self, Filters};
use crate::store::Store;

pub enum Event {
    SessionStart,
    Prompt,
}

pub fn run(config: &Config, event: Event, project: Option<&str>, plain: bool) -> Result<()> {
    let mut input = String::new();
    let _ = std::io::stdin().read_to_string(&mut input);
    let payload: Value = serde_json::from_str(&input).unwrap_or(Value::Null);
    let context = match build(config, &event, project, &payload) {
        Ok(Some(text)) => text,
        Ok(None) => return Ok(()),
        Err(e) => {
            eprintln!("lessmemory hook: {e:#}");
            return Ok(());
        }
    };
    if plain {
        println!("{context}");
    } else {
        let name = match event {
            Event::SessionStart => "SessionStart",
            Event::Prompt => "UserPromptSubmit",
        };
        let out = json!({
            "hookSpecificOutput": { "hookEventName": name, "additionalContext": context }
        });
        println!("{out}");
    }
    Ok(())
}

fn build(
    config: &Config,
    event: &Event,
    project: Option<&str>,
    payload: &Value,
) -> Result<Option<String>> {
    let (project, _) = config.project(project)?;
    let db = config.db_path();
    if !db.exists() {
        return Ok(None);
    }
    let store = Store::open_readonly(&db)?;
    let cwd = payload
        .get("cwd")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok());
    let repo = cwd.as_deref().and_then(repo_name);
    match event {
        Event::SessionStart => session_brief(&store, project, repo.as_deref()).map(Some),
        Event::Prompt => {
            let prompt = payload.get("prompt").and_then(Value::as_str).unwrap_or("");
            prompt_matches(&store, project, prompt)
        }
    }
}

fn session_brief(store: &Store, project: &str, repo: Option<&str>) -> Result<String> {
    let folder_hint = repo
        .map(|r| format!("`{r}/`"))
        .unwrap_or_else(|| "a topic folder".into());
    let mut out = format!(
        "## Memory (lessmemory)\n\
         You have a shared, persistent Markdown memory through the lessmemory MCP tools \
         (search, read, write, edit, context, recent). Project: `{project}`.\n\
         - Before non-trivial work, search it for this repository and the task topic.\n\
         - When you settle a decision, find a gotcha or learn a convention worth keeping, \
         write a short note (or edit the existing one) in {folder_hint}. One topic per note; \
         use `- [category] fact` lines and `- relation [[Other Note]]` links.\n\
         - Never store secrets, credentials or confidential third-party code.\n"
    );
    if let Some(repo) = repo {
        let mut hits = store_list(store, project, repo)?;
        if hits.is_empty() {
            hits = search::text(store, project, repo, &Filters::default(), 6)?
                .into_iter()
                .map(|h| (h.title, h.path))
                .collect();
        }
        if !hits.is_empty() {
            out.push_str(&format!("\nNotes about `{repo}`:\n"));
            for (title, path) in hits.iter().take(8) {
                out.push_str(&format!("- {title} ({path})\n"));
            }
        }
    }
    let week_ago = now_millis() - 7 * 86_400_000;
    let recent = store.recent(project, week_ago, 5)?;
    if !recent.is_empty() {
        out.push_str("\nRecently changed:\n");
        for r in recent {
            out.push_str(&format!("- {} ({})\n", r.title, r.path));
        }
    }
    Ok(out)
}

fn store_list(store: &Store, project: &str, repo: &str) -> Result<Vec<(String, String)>> {
    Ok(store
        .list_paths(project, &format!("{repo}/"))?
        .into_iter()
        .map(|r| (r.title, r.path))
        .collect())
}

/// Notes relevant to the prompt, or None when nothing clearly matches. Requires at
/// least two distinct prompt words in a hit so that common words alone do not
/// inject noise into every turn.
fn prompt_matches(store: &Store, project: &str, prompt: &str) -> Result<Option<String>> {
    let mut words: Vec<String> = search::tokens(prompt)
        .into_iter()
        .filter(|w| w.chars().count() >= 4)
        .collect();
    // Longest (most specific) words first. Ties are broken alphabetically so that
    // equal words end up adjacent and `dedup` removes every repeat, not just
    // consecutive ones: a repeated word must not count as two distinct matches.
    words.sort_by(|a, b| {
        b.chars()
            .count()
            .cmp(&a.chars().count())
            .then_with(|| a.cmp(b))
    });
    words.dedup();
    words.truncate(10);
    if words.is_empty() {
        return Ok(None);
    }
    let needed = if words.len() == 1 { 1 } else { 2 };
    let query = words.join(" ");
    let hits = search::text(store, project, &query, &Filters::default(), 8)?;
    let relevant: Vec<_> = hits
        .into_iter()
        .filter(|h| {
            let hay = format!("{} {} {}", h.title, h.section, h.snippet).to_lowercase();
            words.iter().filter(|w| hay.contains(w.as_str())).count() >= needed
        })
        .take(3)
        .collect();
    if relevant.is_empty() {
        return Ok(None);
    }
    let mut out =
        String::from("Possibly relevant notes in lessmemory memory (read them if useful):\n");
    for h in relevant {
        out.push_str(&format!("- {} ({}): {}\n", h.title, h.path, h.snippet));
    }
    Ok(Some(out))
}

/// Name of the repository containing `dir`. For a linked worktree this is the main
/// checkout's directory name, not the (often random) worktree directory name.
pub fn repo_name(dir: &Path) -> Option<String> {
    let mut cur = Some(dir);
    while let Some(d) = cur {
        let git = d.join(".git");
        if git.is_dir() {
            return name_of(d);
        }
        if git.is_file() {
            let text = std::fs::read_to_string(&git).ok()?;
            let gitdir = PathBuf::from(text.trim().strip_prefix("gitdir:")?.trim());
            // <main>/.git/worktrees/<name>  ->  <main>
            let main = gitdir
                .ancestors()
                .find(|a| a.file_name().is_some_and(|n| n == ".git"))?;
            return main.parent().and_then(name_of);
        }
        cur = d.parent();
    }
    None
}

fn name_of(p: &Path) -> Option<String> {
    p.file_name().and_then(|n| n.to_str()).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worktree_maps_to_main_repo() {
        let tmp = tempfile::tempdir().unwrap();
        let main = tmp.path().join("my-repo");
        std::fs::create_dir_all(main.join(".git/worktrees/wt1")).unwrap();
        let wt = tmp.path().join("random-name");
        std::fs::create_dir_all(wt.join("sub")).unwrap();
        std::fs::write(
            wt.join(".git"),
            format!("gitdir: {}\n", main.join(".git/worktrees/wt1").display()),
        )
        .unwrap();
        assert_eq!(repo_name(&wt.join("sub")).as_deref(), Some("my-repo"));
        assert_eq!(repo_name(&main).as_deref(), Some("my-repo"));
    }

    #[test]
    fn repeated_prompt_word_counts_once() {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("d.md"), "# Deploy\nHow we deploy.\n").unwrap();
        std::fs::write(
            root.path().join("s.md"),
            "# Server deploy\nThe server deploy steps.\n",
        )
        .unwrap();
        let db = data.path().join("index.db");
        {
            let mut store = Store::open(&db).unwrap();
            crate::indexer::scan(&mut store, "p", root.path(), false).unwrap();
        }
        let store = Store::open_readonly(&db).unwrap();
        // "deploy" and "server" have the same length, so before the fix the two
        // "deploy" were not adjacent after sorting and both survived dedup.
        let out = prompt_matches(&store, "p", "deploy server deploy")
            .unwrap()
            .expect("the note with both words matches");
        assert!(out.contains("s.md"), "{out}");
        assert!(
            !out.contains("d.md"),
            "matches one distinct word only: {out}"
        );
    }
}
