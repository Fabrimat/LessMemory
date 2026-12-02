//! Provenance: who changed which note.
//!
//! Every change made through LessMemory (write, edit, move, delete) is logged on
//! stderr (the service journal) with the caller's name: the scoped token's name,
//! `default` for `server.token`, `local`, `stdio` or `cli`.
//!
//! With `[history] git = true`, each change is also committed right away to the
//! git repository containing the project, touching only the paths of that change
//! and with the caller as the commit author. Other edits (an editor, `git pull`,
//! files changed by hand) are left alone for whatever else commits the directory,
//! such as a periodic `git add -A && git commit`: the two do not overlap, and if
//! git is busy (`index.lock`) the change simply stays for that other commit.
//! A failed commit never fails the tool call.

use std::cell::RefCell;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use serde::Deserialize;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HistoryConfig {
    /// Commit every change to the git repository containing the project.
    pub git: bool,
    /// Let git sign these commits as its configuration says. Off by default,
    /// because signing can wait on a passphrase prompt nobody will answer.
    pub sign: bool,
}

thread_local! {
    static ACTOR: RefCell<String> = RefCell::new("cli".to_string());
}

/// Run `f` with `name` as the author of any change it makes on this thread.
pub fn with_actor<R>(name: &str, f: impl FnOnce() -> R) -> R {
    let previous = ACTOR.with(|a| a.replace(name.to_string()));
    let out = f();
    ACTOR.with(|a| *a.borrow_mut() = previous);
    out
}

pub fn actor() -> String {
    ACTOR.with(|a| a.borrow().clone())
}

/// Record a change to `paths` (project-relative) made by the current actor.
pub fn record(config: &HistoryConfig, project: &str, root: &Path, op: &str, paths: &[&str]) {
    let who = actor();
    let shown: Vec<String> = paths.iter().map(|p| printable(p)).collect();
    eprintln!(
        "lessmemory: {} {} {}:{}",
        printable(&who),
        printable(op),
        printable(project),
        shown.join(" -> ")
    );
    if config.git
        && let Err(e) = commit(config, root, &who, op, paths)
    {
        eprintln!(
            "lessmemory: git commit of {} skipped: {e}",
            paths.join(", ")
        );
    }
}

fn commit(
    config: &HistoryConfig,
    root: &Path,
    who: &str,
    op: &str,
    paths: &[&str],
) -> Result<(), String> {
    if git(root, &["rev-parse", "--is-inside-work-tree"]).is_err() {
        return Err("the project is not inside a git repository".into());
    }
    let mut add = vec!["add", "-A", "--"];
    add.extend_from_slice(paths);
    git_retrying(root, &add)?;
    let mut staged = vec!["diff", "--cached", "--quiet", "--"];
    staged.extend_from_slice(paths);
    if git(root, &staged).is_ok() {
        return Ok(()); // nothing changed in git's eyes
    }
    // Paths come from agents: a newline in one must not forge a log line or a
    // commit trailer.
    let shown: Vec<String> = paths.iter().map(|p| printable(p)).collect();
    let message = format!(
        "lessmemory: {} {}\n\nAgent: {}",
        printable(op),
        shown.join(" -> "),
        printable(who)
    );
    let author = format!("{who} <{}@lessmemory>", email_part(who));
    let mut args = Vec::new();
    if !config.sign {
        args.extend(["-c", "commit.gpgsign=false"]);
    }
    args.extend(["commit", "-q", "-m", &message, "--author", &author, "--"]);
    args.extend_from_slice(paths);
    git_retrying(root, &args)
}

/// `text` with control characters (newlines, escapes) shown as `\u{..}`.
fn printable(text: &str) -> String {
    text.chars()
        .flat_map(|c| {
            if c.is_control() {
                c.escape_unicode().collect::<Vec<_>>()
            } else {
                vec![c]
            }
        })
        .collect()
}

/// A name usable in an email address local part.
fn email_part(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "-_.".contains(c) {
                c
            } else {
                '-'
            }
        })
        .collect();
    if s.is_empty() { "agent".into() } else { s }
}

/// Run git, retrying a few times while another git process holds the index.
fn git_retrying(root: &Path, args: &[&str]) -> Result<(), String> {
    let mut last = String::new();
    for attempt in 0..5 {
        match git(root, args) {
            Ok(()) => return Ok(()),
            Err(e) if e.contains("index.lock") => {
                last = e;
                std::thread::sleep(Duration::from_millis(100 << attempt));
            }
            Err(e) => return Err(e),
        }
    }
    Err(last)
}

fn git(root: &Path, args: &[&str]) -> Result<(), String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        // Note paths are file names, never patterns: `a*.md` must not match `ab.md`.
        .env("GIT_LITERAL_PATHSPECS", "1")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("running git: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EditArgs, Engine, WriteArgs};
    use std::sync::Arc;

    fn sh(dir: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    /// A git repository whose `notes/` folder is the project, with git history on.
    fn setup(git_on: bool) -> (tempfile::TempDir, tempfile::TempDir, Arc<Engine>) {
        let repo = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        sh(repo.path(), &["init", "-q"]);
        sh(repo.path(), &["config", "user.name", "Owner"]);
        sh(repo.path(), &["config", "user.email", "owner@example.com"]);
        let notes = repo.path().join("notes");
        std::fs::create_dir_all(&notes).unwrap();
        let mut config = crate::config::Config::default();
        config.projects.clear();
        config.projects.insert("p".into(), notes);
        config.default_project = "p".into();
        config.data_dir = data.path().to_path_buf();
        config.embed.enabled = false;
        config.history.git = git_on;
        (repo, data, Engine::open(config).unwrap())
    }

    fn write(engine: &Engine, title: &str) {
        engine
            .write(&WriteArgs {
                title: title.into(),
                content: "body".into(),
                ..Default::default()
            })
            .unwrap();
    }

    fn log(repo: &Path) -> Vec<String> {
        sh(repo, &["log", "--format=%an|%cn|%s"])
            .lines()
            .map(str::to_string)
            .collect()
    }

    #[test]
    fn each_change_is_committed_with_its_author() {
        let (repo, _data, engine) = setup(true);
        // An unrelated hand edit must be left for whatever else commits the folder.
        std::fs::write(repo.path().join("notes/by-hand.md"), "# Hand\n").unwrap();
        with_actor("alice", || write(&engine, "Plan"));
        with_actor("bob", || {
            engine
                .edit(&EditArgs {
                    identifier: "Plan".into(),
                    operation: "append".into(),
                    content: "more".into(),
                    ..Default::default()
                })
                .unwrap();
            engine.move_note("Plan", "done", None).unwrap();
        });
        engine.delete("done/Plan.md", None).unwrap();
        assert_eq!(
            log(repo.path()),
            [
                "cli|Owner|lessmemory: delete done/Plan.md",
                "bob|Owner|lessmemory: move Plan.md -> done/Plan.md",
                "bob|Owner|lessmemory: edit (append) Plan.md",
                "alice|Owner|lessmemory: write Plan.md",
            ]
        );
        let body = sh(repo.path(), &["log", "-1", "--skip=3", "--format=%b"]);
        assert_eq!(body, "Agent: alice");
        let status = sh(repo.path(), &["status", "--porcelain", "-uall"]);
        assert_eq!(status, "?? notes/by-hand.md");
    }

    #[test]
    fn busy_git_or_no_repo_never_fails_the_change() {
        let (repo, _data, engine) = setup(true);
        std::fs::write(repo.path().join(".git/index.lock"), "").unwrap();
        write(&engine, "Locked");
        assert!(repo.path().join("notes/Locked.md").exists());
        std::fs::remove_file(repo.path().join(".git/index.lock")).unwrap();
        assert!(log_is_empty(repo.path()));

        let (repo, _data, engine) = setup(false);
        write(&engine, "Off");
        assert!(log_is_empty(repo.path()));

        std::fs::remove_dir_all(repo.path().join(".git")).unwrap();
        let mut config = engine.config.clone();
        config.history.git = true;
        drop(engine);
        let engine = Engine::open(config).unwrap();
        write(&engine, "No repo");
        assert!(repo.path().join("notes/No repo.md").exists());
    }

    #[test]
    fn paths_are_literal_and_printable() {
        let (repo, _data, engine) = setup(true);
        std::fs::write(repo.path().join("notes/ab.md"), "# By hand\n").unwrap();
        let star = WriteArgs {
            title: "Star".into(),
            content: "x".into(),
            path: Some("a*.md".into()),
            ..Default::default()
        };
        engine.write(&star).unwrap();
        let committed = sh(repo.path(), &["show", "--name-only", "--format=", "HEAD"]);
        assert_eq!(committed, "notes/a*.md");
        let odd = WriteArgs {
            title: "Odd".into(),
            content: "x".into(),
            path: Some("x\nAgent: mallory.md".into()),
            ..Default::default()
        };
        engine.write(&odd).unwrap();
        let body = sh(repo.path(), &["log", "-1", "--format=%B"]);
        assert_eq!(body.matches("Agent:").count(), 2, "{body}");
        assert!(body.ends_with("Agent: cli"), "{body}");
        assert!(body.contains("\\u{a}"), "{body}");
        assert_eq!(printable("a\tb"), "a\\u{9}b");
    }

    #[test]
    fn mcp_callers_are_named_by_their_token() {
        let (repo, _data, engine) = setup(true);
        let access = crate::auth::Access::full("carol");
        let msg = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "write", "arguments": {"title": "Via MCP", "content": "x"}}});
        let reply = crate::mcp::handle(&engine, &msg, &access).unwrap();
        assert!(reply["result"].get("isError").is_none(), "{reply}");
        assert_eq!(
            log(repo.path()),
            ["carol|Owner|lessmemory: write Via MCP.md"]
        );
        // The name does not leak into later work on the same thread.
        assert_eq!(actor(), "cli");
    }

    fn log_is_empty(repo: &Path) -> bool {
        !Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(["rev-parse", "HEAD"])
            .output()
            .unwrap()
            .status
            .success()
    }
}
