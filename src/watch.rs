//! Picking up edits made outside lessmemory (an editor, git pull, another tool).
//!
//! Uses the kernel's change notifications (inotify on Linux): the watcher thread
//! sleeps in the kernel until something changes, so watching costs no CPU at rest.
//! Bursts (a git checkout touching hundreds of files) are coalesced before indexing.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use anyhow::Result;
use notify::{EventKind, RecursiveMode, Watcher};

use crate::engine::Engine;

const SETTLE: Duration = Duration::from_millis(400);

/// Start watching every project. The returned watcher must be kept alive.
pub fn start(engine: Arc<Engine>) -> Result<notify::RecommendedWatcher> {
    let (tx, rx) = channel::<notify::Result<notify::Event>>();
    let mut watcher = notify::recommended_watcher(tx)?;
    let roots: Vec<(String, PathBuf)> = engine
        .config
        .projects
        .iter()
        .map(|(name, root)| {
            let root = root.canonicalize().unwrap_or_else(|_| root.clone());
            (name.clone(), root)
        })
        .collect();
    for (_, root) in &roots {
        std::fs::create_dir_all(root)?;
        watcher.watch(root, RecursiveMode::Recursive)?;
    }

    std::thread::Builder::new()
        .name("watch".into())
        .stack_size(256 * 1024)
        .spawn(move || {
            // Block until the first event, then keep collecting until the tree has
            // been quiet for SETTLE, then index the batch.
            while let Ok(first) = rx.recv() {
                let mut changed: BTreeSet<PathBuf> = BTreeSet::new();
                let mut lost = collect(first, &mut changed);
                loop {
                    match rx.recv_timeout(SETTLE) {
                        Ok(ev) => lost |= collect(ev, &mut changed),
                        Err(RecvTimeoutError::Timeout) => break,
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                }
                if lost {
                    // Events were dropped, so the changed paths are incomplete:
                    // reconcile every project instead.
                    for (project, _) in &roots {
                        if let Err(e) = engine.rescan(project) {
                            eprintln!("lessmemory: rescanning {project} failed: {e:#}");
                        }
                    }
                    continue;
                }
                let mut rescan: BTreeSet<String> = BTreeSet::new();
                for path in changed {
                    let Some((project, rel)) = locate(&roots, &path) else {
                        continue;
                    };
                    if is_hidden(&rel) {
                        continue; // our temp files, editor swap files, .git and its contents
                    }
                    if rel.ends_with(".md") {
                        if let Err(e) = engine.file_changed(&project, &rel) {
                            eprintln!("lessmemory: indexing {rel} failed: {e:#}");
                        }
                    } else {
                        // A directory appeared, vanished or was renamed: individual
                        // file events may be missing, so reconcile the whole project
                        // (cheap, unchanged files are skipped by mtime and size).
                        rescan.insert(project);
                    }
                }
                for project in rescan {
                    if let Err(e) = engine.rescan(&project) {
                        eprintln!("lessmemory: rescanning {project} failed: {e:#}");
                    }
                }
            }
        })?;
    Ok(watcher)
}

/// True when any segment of a project-relative path is hidden.
fn is_hidden(rel: &str) -> bool {
    rel.split('/').any(|seg| seg.starts_with('.'))
}

/// Add the paths an event touched. Returns true when events may have been lost:
/// the kernel queue overflowed (a path-less event flagged `Rescan`) or the
/// watcher reported an error. Either way only a full rescan is reliable.
fn collect(event: notify::Result<notify::Event>, into: &mut BTreeSet<PathBuf>) -> bool {
    let event = match event {
        Ok(event) => event,
        Err(e) => {
            eprintln!("lessmemory: file watcher error, rescanning: {e}");
            return true;
        }
    };
    if event.need_rescan() {
        eprintln!("lessmemory: file watcher lost events, rescanning");
        return true;
    }
    if matches!(event.kind, EventKind::Access(_)) {
        return false;
    }
    into.extend(event.paths);
    false
}

fn locate(roots: &[(String, PathBuf)], path: &std::path::Path) -> Option<(String, String)> {
    roots.iter().find_map(|(name, root)| {
        let rel = path.strip_prefix(root).ok()?.to_str()?.replace('\\', "/");
        Some((name.clone(), rel))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_in_any_segment() {
        assert!(is_hidden(".git/objects/ab/cdef"));
        assert!(is_hidden(".git/index.lock"));
        assert!(is_hidden("a/.hidden/b.md"));
        assert!(is_hidden("a/.b.md.1.2.lessmemory-tmp"));
        assert!(!is_hidden("a/b.md"));
        assert!(!is_hidden("a"));
    }

    #[test]
    fn lost_events_ask_for_a_rescan() {
        use notify::event::{AccessKind, CreateKind, Flag};
        let mut paths = BTreeSet::new();
        // inotify queue overflow: no paths, Rescan flag.
        let overflow = notify::Event::new(EventKind::Other).set_flag(Flag::Rescan);
        assert!(collect(Ok(overflow), &mut paths));
        assert!(collect(
            Err(notify::Error::generic("watch failed")),
            &mut paths
        ));
        assert!(paths.is_empty());
        let access =
            notify::Event::new(EventKind::Access(AccessKind::Any)).add_path("/r/a.md".into());
        assert!(!collect(Ok(access), &mut paths));
        assert!(paths.is_empty());
        let create =
            notify::Event::new(EventKind::Create(CreateKind::File)).add_path("/r/b.md".into());
        assert!(!collect(Ok(create), &mut paths));
        assert_eq!(
            paths.into_iter().collect::<Vec<_>>(),
            [PathBuf::from("/r/b.md")]
        );
    }
}
