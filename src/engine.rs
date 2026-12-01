//! The operations behind every tool, independent of transport.
//!
//! One `Engine` is shared by the HTTP server, the stdio server and the CLI. The
//! store sits behind a mutex: requests are short and serialized, which keeps the
//! single SQLite writer simple and avoids any connection pool. Operations that read
//! a note and write it back (write, edit, move, delete) additionally hold a write
//! lock for their whole duration so concurrent edits cannot overwrite each other.
//! The same operations also take an advisory file lock in the data directory, so
//! separate processes (the daemon and CLI calls) are serialized too.
//! Lock order: in-process write lock, then file lock, then the store lock.

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use serde_json::{Value, json};

use crate::config::Config;
use crate::embed::Embedder;
use crate::indexer::{self, checksum};
use crate::note;
use crate::paths;
use crate::search::{self, Filters, Mode};
use crate::store::{NoteRow, Store};

pub struct Engine {
    pub config: Config,
    store: Mutex<Store>,
    write_lock: Mutex<()>,
    lock_file: std::fs::File,
    embedder: Mutex<Embedder>,
    kick: Mutex<Option<Sender<()>>>,
}

#[derive(Debug, Default)]
pub struct SearchArgs {
    pub query: String,
    pub project: Option<String>,
    pub mode: Option<String>,
    pub limit: Option<usize>,
    pub filters: Filters,
}

#[derive(Debug, Default)]
pub struct WriteArgs {
    pub title: String,
    pub content: String,
    pub folder: Option<String>,
    pub path: Option<String>,
    pub tags: Vec<String>,
    pub kind: Option<String>,
    pub project: Option<String>,
    pub overwrite: bool,
}

#[derive(Debug, Default)]
pub struct EditArgs {
    pub identifier: String,
    pub project: Option<String>,
    pub operation: String,
    pub content: String,
    pub find: Option<String>,
    pub section: Option<String>,
    pub expected_checksum: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Written {
    pub path: String,
    pub title: String,
    pub checksum: String,
    pub created: bool,
}

/// Holds the file lock and the in-process write lock; drops the file lock first.
struct WriteGuard<'a> {
    file: &'a std::fs::File,
    _thread: MutexGuard<'a, ()>,
}

impl Drop for WriteGuard<'_> {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor is valid for the lifetime of the borrowed file.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

impl Engine {
    pub fn open(config: Config) -> Result<Arc<Self>> {
        let store = Store::open(&config.db_path())?;
        let lock_path = config.data_dir.join("write.lock");
        let lock_file = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .mode(0o600)
                .custom_flags(libc::O_CLOEXEC)
                .open(&lock_path)
                .with_context(|| format!("opening {}", lock_path.display()))?
        };
        let embedder = Embedder::new(config.embed.clone());
        Ok(Arc::new(Engine {
            config,
            store: Mutex::new(store),
            write_lock: Mutex::new(()),
            lock_file,
            embedder: Mutex::new(embedder),
            kick: Mutex::new(None),
        }))
    }

    pub fn store(&self) -> MutexGuard<'_, Store> {
        self.store.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Serialize read-modify-write operations. Both locks are needed: the mutex
    /// orders threads of this process, the flock orders other processes using the
    /// same data directory (each Engine holds its own file descriptor, and flock
    /// locks belong to the open file description). Released in reverse order.
    fn write_guard(&self) -> Result<WriteGuard<'_>> {
        use std::os::fd::AsRawFd;
        let thread = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let fd = self.lock_file.as_raw_fd();
        loop {
            // SAFETY: fd is a valid open descriptor owned by self for this call.
            if unsafe { libc::flock(fd, libc::LOCK_EX) } == 0 {
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::Interrupted {
                return Err(anyhow!("locking the data directory: {err}"));
            }
        }
        Ok(WriteGuard {
            file: &self.lock_file,
            _thread: thread,
        })
    }

    // --- Indexing -------------------------------------------------------------------

    pub fn scan_all(&self, rebuild: bool) -> Result<Value> {
        let mut out = serde_json::Map::new();
        for (name, root) in &self.config.projects {
            let report = indexer::scan(&mut self.store(), name, root, rebuild)?;
            out.insert(name.clone(), serde_json::to_value(report)?);
        }
        self.kick();
        Ok(Value::Object(out))
    }

    pub fn rescan(&self, project: &str) -> Result<()> {
        let (name, root) = self.config.project(Some(project))?;
        indexer::scan(&mut self.store(), name, root, false)?;
        self.kick();
        Ok(())
    }

    /// Re-index a file reported by the watcher, skipping it if its bytes did not
    /// change (our own writes are indexed synchronously and then echoed back).
    pub fn file_changed(&self, project: &str, rel: &str) -> Result<()> {
        if !indexer::is_note_path(rel) {
            return Ok(());
        }
        let (_, root) = self.config.project(Some(project))?;
        let mut store = self.store();
        if let Some((bytes, _)) = indexer::read_regular(root, rel) {
            let sum = checksum(&bytes);
            let current: Option<String> = store
                .conn
                .query_row(
                    "SELECT checksum FROM notes WHERE project = ?1 AND path = ?2",
                    rusqlite::params![project, rel],
                    |r| r.get(0),
                )
                .ok();
            if current.as_deref() == Some(sum.as_str()) {
                return Ok(());
            }
        }
        indexer::index_one(&mut store, project, root, rel)?;
        drop(store);
        self.kick();
        Ok(())
    }

    // --- Background work --------------------------------------------------------------

    /// Start the housekeeping thread: embeds pending chunks after changes, then,
    /// once things are quiet, checkpoints the WAL and hands freed heap back to the
    /// OS. It blocks on a channel in between, so an idle daemon has no timers.
    pub fn start_housekeeping(self: &Arc<Self>) {
        let (tx, rx) = channel::<()>();
        *self.kick.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
        let engine = self.clone();
        std::thread::Builder::new()
            .name("housekeeping".into())
            .stack_size(256 * 1024)
            .spawn(move || engine.housekeeping(rx))
            .expect("spawning housekeeping thread");
        self.kick();
    }

    /// Signal that something happened; a no-op when no housekeeping thread runs.
    pub fn kick(&self) {
        if let Some(tx) = self.kick.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let _ = tx.send(());
        }
    }

    fn housekeeping(&self, rx: Receiver<()>) {
        const QUIET: Duration = Duration::from_secs(15);
        while rx.recv().is_ok() {
            loop {
                if let Err(e) = self.embed_pending() {
                    eprintln!("lessmemory: background embedding failed: {e:#}");
                }
                match rx.recv_timeout(QUIET) {
                    Ok(()) => continue,
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
            if let Err(e) = self.store().compact_idle() {
                eprintln!("lessmemory: idle compaction failed: {e:#}");
            }
            release_heap();
        }
    }

    /// Embed every chunk without a vector, in batches. The store lock is only held
    /// for reads and writes, never while the worker computes.
    pub fn embed_pending(&self) -> Result<usize> {
        let mut done = 0;
        let (enabled, batch) = {
            let e = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
            (e.enabled(), e.batch_size())
        };
        if !enabled {
            return Ok(0);
        }
        loop {
            let pending = self.store().pending_chunks(batch)?;
            if pending.is_empty() {
                return Ok(done);
            }
            let texts: Vec<String> = pending.iter().map(|p| p.text.clone()).collect();
            let result = {
                let mut e = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
                e.embed(&texts)
            };
            let (dim, vectors) = match result {
                Ok(r) => r,
                Err(err) => {
                    // Set aside the chunks that fail on their own, then go on
                    // with the rest; a broken worker or model stays an error.
                    self.set_aside_failing(&pending, err)?;
                    continue;
                }
            };
            let model = self.config.embed.model.clone();
            let mut store = self.store();
            store.ensure_vectors(&model, dim)?;
            let items: Vec<(i64, Vec<f32>)> = pending.iter().map(|p| p.id).zip(vectors).collect();
            store.store_vectors(&items)?;
            done += items.len();
        }
    }

    /// A batch failed. If the worker works at all (it embeds an empty text), the
    /// cause is in the batch: embed each chunk alone and set aside those that
    /// fail, so one text that crashes the worker cannot stall the whole queue.
    /// Set-aside chunks are retried when their note changes or the model does.
    /// Returns the original error when the worker itself is broken, or when no
    /// single chunk fails alone (a transient failure, retried at the next kick).
    fn set_aside_failing(
        &self,
        pending: &[crate::store::PendingChunk],
        err: anyhow::Error,
    ) -> Result<()> {
        let mut e = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
        if e.embed(&[String::new()]).is_err() {
            return Err(err);
        }
        let failing: Vec<i64> = pending
            .iter()
            .filter(|p| e.embed(std::slice::from_ref(&p.text)).is_err())
            .map(|p| p.id)
            .collect();
        drop(e);
        if failing.is_empty() {
            return Err(err);
        }
        eprintln!(
            "lessmemory: setting aside {} chunk(s) the embedding worker fails on: {err:#}",
            failing.len()
        );
        self.store().set_aside(&failing)
    }

    // --- Tools ------------------------------------------------------------------------

    pub fn search(&self, args: &SearchArgs) -> Result<Vec<search::Hit>> {
        let (project, _) = self.config.project(args.project.as_deref())?;
        let limit = args.limit.unwrap_or(10).clamp(1, 50);
        let auto = args.mode.as_deref().unwrap_or("auto") == "auto";
        let mode = match args.mode.as_deref().unwrap_or("auto") {
            "text" => Mode::Text,
            "semantic" => Mode::Semantic,
            "hybrid" => Mode::Hybrid,
            "auto" => {
                if self.config.embed.enabled && self.store().has_vectors()? {
                    Mode::Hybrid
                } else {
                    Mode::Text
                }
            }
            other => bail!("unknown search mode '{other}' (use auto, text, semantic, hybrid)"),
        };
        let text_hits = match mode {
            Mode::Semantic => Vec::new(),
            _ => search::text(&self.store(), project, &args.query, &args.filters, limit)?,
        };
        if mode == Mode::Text {
            return Ok(text_hits);
        }
        let embedded = {
            let mut e = self.embedder.lock().unwrap_or_else(|e| e.into_inner());
            e.embed(std::slice::from_ref(&args.query))
                .and_then(|(_, mut v)| v.pop().ok_or_else(|| anyhow!("no query vector returned")))
        };
        let vector = match embedded {
            Ok(v) => v,
            Err(e) if auto => {
                eprintln!("lessmemory: semantic search unavailable, using text only: {e:#}");
                return Ok(text_hits);
            }
            Err(e) => return Err(e),
        };
        let sem = search::semantic(
            &self.store(),
            project,
            &vector,
            &args.filters,
            limit,
            self.config.embed.min_similarity,
        )?;
        Ok(match mode {
            Mode::Semantic => sem,
            _ => search::fuse(text_hits, sem, limit),
        })
    }

    pub fn read(&self, identifier: &str, project: Option<&str>) -> Result<(NoteRow, String)> {
        let (project, root) = self.config.project(project)?;
        let row = self.find(project, identifier)?;
        let full = paths::contained(root, &row.path)?;
        let content =
            std::fs::read_to_string(&full).with_context(|| format!("reading {}", row.path))?;
        Ok((row, content))
    }

    pub fn write(&self, args: &WriteArgs) -> Result<Written> {
        let (project, root) = self.config.project(args.project.as_deref())?;
        if args.title.trim().is_empty() {
            bail!("title is required");
        }
        let rel = match &args.path {
            Some(p) => paths::relative_note_path(p)?,
            None => {
                let folder = paths::relative_folder(args.folder.as_deref().unwrap_or(""))?;
                let file = format!("{}.md", file_name(&args.title));
                if folder.is_empty() {
                    file
                } else {
                    format!("{folder}/{file}")
                }
            }
        };
        let full = paths::contained(root, &rel)?;
        let _write = self.write_guard()?;
        let exists = full.exists();
        if exists && !args.overwrite {
            bail!("{rel} already exists; read it and use edit, or pass overwrite=true");
        }
        let kind = args.kind.as_deref().unwrap_or("note");
        let text = note::render(args.title.trim(), kind, &args.tags, &args.content);
        paths::atomic_write(&full, &text)?;
        indexer::index_one(&mut self.store(), project, root, &rel)?;
        self.kick();
        Ok(Written {
            path: rel,
            title: args.title.trim().to_string(),
            checksum: checksum(text.as_bytes()),
            created: !exists,
        })
    }

    pub fn edit(&self, args: &EditArgs) -> Result<Written> {
        let (project, root) = self.config.project(args.project.as_deref())?;
        let _write = self.write_guard()?;
        let row = self.find_unique(project, &args.identifier)?;
        let full = paths::contained(root, &row.path)?;
        let current = std::fs::read_to_string(&full)?;
        let current_sum = checksum(current.as_bytes());
        if let Some(expected) = &args.expected_checksum
            && expected != &current_sum
        {
            bail!(
                "{} changed since you read it (checksum {current_sum}); read it again",
                row.path
            );
        }
        let updated = apply_edit(&current, args)?;
        paths::atomic_write(&full, &updated)?;
        indexer::index_one(&mut self.store(), project, root, &row.path)?;
        self.kick();
        Ok(Written {
            path: row.path,
            title: row.title,
            checksum: checksum(updated.as_bytes()),
            created: false,
        })
    }

    pub fn delete(&self, identifier: &str, project: Option<&str>) -> Result<String> {
        let (project, root) = self.config.project(project)?;
        let _write = self.write_guard()?;
        let row = self.find_unique(project, identifier)?;
        let full = paths::contained(root, &row.path)?;
        std::fs::remove_file(&full).with_context(|| format!("deleting {}", row.path))?;
        self.store().remove(project, &row.path)?;
        Ok(row.path)
    }

    pub fn move_note(
        &self,
        identifier: &str,
        destination: &str,
        project: Option<&str>,
    ) -> Result<String> {
        let (project, root) = self.config.project(project)?;
        let _write = self.write_guard()?;
        let row = self.find_unique(project, identifier)?;
        let dest = if destination.ends_with(".md") {
            paths::relative_note_path(destination)?
        } else {
            let folder = paths::relative_folder(destination)?;
            let name = row.path.rsplit('/').next().unwrap_or(&row.path);
            if folder.is_empty() {
                name.to_string()
            } else {
                format!("{folder}/{name}")
            }
        };
        let from = paths::contained(root, &row.path)?;
        let to = paths::contained(root, &dest)?;
        if to.exists() {
            bail!("{dest} already exists");
        }
        if let Some(dir) = to.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::rename(&from, &to)?;
        let mut store = self.store();
        store.remove(project, &row.path)?;
        indexer::index_one(&mut store, project, root, &dest)?;
        drop(store);
        self.kick();
        Ok(dest)
    }

    pub fn list(&self, folder: Option<&str>, project: Option<&str>) -> Result<Value> {
        let (project, _) = self.config.project(project)?;
        let folder = paths::relative_folder(folder.unwrap_or(""))?;
        let prefix = if folder.is_empty() {
            String::new()
        } else {
            format!("{folder}/")
        };
        let rows = self.store().list_paths(project, &prefix)?;
        let mut folders = std::collections::BTreeMap::<String, usize>::new();
        let mut notes = Vec::new();
        for r in rows {
            let rest = &r.path[prefix.len()..];
            match rest.split_once('/') {
                Some((sub, _)) => *folders.entry(format!("{prefix}{sub}/")).or_default() += 1,
                None => notes.push(json!({"path": r.path, "title": r.title, "type": r.kind})),
            }
        }
        let folders: Vec<Value> = folders
            .into_iter()
            .map(|(f, n)| json!({"folder": f, "notes": n}))
            .collect();
        Ok(json!({"project": project, "folder": prefix, "folders": folders, "notes": notes}))
    }

    pub fn context(&self, identifier: &str, project: Option<&str>) -> Result<Value> {
        let (project, _) = self.config.project(project)?;
        let row = self.find(project, identifier)?;
        let store = self.store();
        let facts: Vec<Value> = store
            .facts(row.id)?
            .into_iter()
            .map(|(c, t)| json!({"category": c, "text": t}))
            .collect();
        let outgoing: Vec<Value> = store
            .outgoing(row.id, project)?
            .into_iter()
            .map(|l| json!({"kind": l.kind, "target": l.target, "path": l.resolved}))
            .collect();
        let incoming: Vec<Value> = store
            .incoming(&row)?
            .into_iter()
            .map(|(kind, n)| json!({"kind": kind, "from": n.title, "path": n.path}))
            .collect();
        Ok(json!({
            "note": {"path": row.path, "title": row.title, "type": row.kind, "tags": row.tags},
            "facts": facts,
            "links_out": outgoing,
            "links_in": incoming,
        }))
    }

    pub fn recent(&self, project: Option<&str>, days: u64, limit: usize) -> Result<Vec<NoteRow>> {
        let (project, _) = self.config.project(project)?;
        let span = i64::try_from(days)
            .unwrap_or(i64::MAX)
            .saturating_mul(86_400_000);
        let since = now_millis().saturating_sub(span);
        self.store().recent(project, since, limit.clamp(1, 100))
    }

    pub fn projects(&self) -> Result<Value> {
        let store = self.store();
        let mut out = Vec::new();
        for (name, root) in &self.config.projects {
            out.push(json!({
                "name": name,
                "path": root.display().to_string(),
                "notes": store.count(name)?,
                "default": name == &self.config.default_project,
            }));
        }
        Ok(Value::Array(out))
    }

    pub fn status(&self) -> Result<Value> {
        let store = self.store();
        let running = self
            .embedder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running();
        Ok(json!({
            "version": env!("CARGO_PKG_VERSION"),
            "projects": self.config.projects.len(),
            "embedding": {
                "enabled": self.config.embed.enabled,
                "model": self.config.embed.model,
                "indexed_model": store.meta_get("embed_model")?,
                "pending_chunks": store.pending_count()?,
                "set_aside_chunks": store.set_aside_count()?,
                "worker_running": running,
            },
        }))
    }

    fn find_unique(&self, project: &str, identifier: &str) -> Result<NoteRow> {
        self.store()
            .resolve_unique(project, identifier)?
            .ok_or_else(|| anyhow!("no note '{identifier}' in project '{project}'; try search"))
    }

    fn find(&self, project: &str, identifier: &str) -> Result<NoteRow> {
        self.store()
            .resolve(project, identifier)?
            .ok_or_else(|| anyhow!("no note '{identifier}' in project '{project}'; try search"))
    }
}

/// File name for a new note: keeps readable words and case, drops path-hostile
/// characters. Distinct from the permalink slug on purpose.
fn file_name(title: &str) -> String {
    let cleaned: String = title
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.') {
                c
            } else {
                ' '
            }
        })
        .collect();
    let joined = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let joined = joined
        .trim_matches(|c: char| c == '.' || c.is_whitespace())
        .to_string();
    if joined.is_empty() {
        "untitled".to_string()
    } else {
        joined
    }
}

fn apply_edit(current: &str, args: &EditArgs) -> Result<String> {
    let content = args.content.as_str();
    Ok(match args.operation.as_str() {
        "append" => {
            let mut s = current.trim_end_matches('\n').to_string();
            s.push_str("\n\n");
            s.push_str(content.trim_matches('\n'));
            s.push('\n');
            s
        }
        "prepend" => {
            // Insert after frontmatter so metadata stays at the top.
            let (front, body) = note::split_frontmatter(current);
            match front {
                Some(_) => {
                    let head_len = current.len() - body.len();
                    format!(
                        "{}\n{}\n\n{}",
                        current[..head_len].trim_end_matches('\n'),
                        content.trim_matches('\n'),
                        body.trim_start_matches('\n')
                    )
                }
                None => format!("{}\n\n{}", content.trim_matches('\n'), current),
            }
        }
        "replace" => {
            let find = args
                .find
                .as_deref()
                .filter(|f| !f.is_empty())
                .ok_or_else(|| {
                    anyhow!("operation 'replace' needs `find` (exact text to replace)")
                })?;
            match current.matches(find).count() {
                0 => bail!("`find` text not present in the note"),
                1 => current.replacen(find, content, 1),
                n => bail!("`find` text occurs {n} times; include more context to make it unique"),
            }
        }
        "replace_section" => {
            let section = args
                .section
                .as_deref()
                .ok_or_else(|| anyhow!("operation 'replace_section' needs `section` (heading)"))?;
            replace_section(current, section, content)?
        }
        "replace_all" => {
            // Full rewrite of the body; frontmatter is kept unless content brings its own.
            let (front, _) = note::split_frontmatter(current);
            let (new_front, _) = note::split_frontmatter(content);
            match (front, new_front) {
                (Some(f), None) => format!("---\n{f}---\n\n{}", content.trim_start_matches('\n')),
                _ => content.to_string(),
            }
        }
        other => bail!(
            "unknown operation '{other}' (append, prepend, replace, replace_section, replace_all)"
        ),
    })
}

/// Replace the body under a heading (up to the next heading of the same or higher
/// level), keeping the heading line itself.
fn replace_section(current: &str, section: &str, content: &str) -> Result<String> {
    let wanted = section.trim().trim_start_matches('#').trim().to_lowercase();
    let lines: Vec<&str> = current.split_inclusive('\n').collect();
    let level_of = |l: &str| -> Option<(usize, String)> {
        let t = l.trim_end();
        let hashes = t.chars().take_while(|c| *c == '#').count();
        (hashes > 0 && t[hashes..].starts_with(' '))
            .then(|| (hashes, t[hashes..].trim().to_lowercase()))
    };
    let start = lines
        .iter()
        .position(|l| level_of(l).is_some_and(|(_, h)| h == wanted))
        .ok_or_else(|| anyhow!("no heading '{section}' in the note"))?;
    let level = level_of(lines[start]).map(|(l, _)| l).unwrap_or(1);
    let end = lines[start + 1..]
        .iter()
        .position(|l| level_of(l).is_some_and(|(lv, _)| lv <= level))
        .map(|i| start + 1 + i)
        .unwrap_or(lines.len());
    let mut out: String = lines[..=start].concat();
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push('\n');
    out.push_str(content.trim_matches('\n'));
    out.push_str("\n\n");
    out.push_str(&lines[end..].concat());
    Ok(out.trim_end_matches('\n').to_string() + "\n")
}

pub fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Return freed heap pages to the kernel. glibc keeps them otherwise, which would
/// make the resting RSS track the busiest moment rather than the current need.
fn release_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: glibc's malloc_trim takes no pointers and only returns memory that
    // is already free to the kernel; it is safe to call at any point.
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edit(op: &str, content: &str) -> EditArgs {
        EditArgs {
            operation: op.into(),
            content: content.into(),
            ..Default::default()
        }
    }

    #[test]
    fn section_replacement_keeps_neighbours() {
        let doc = "# T\n\n## A\nold a\n\n### A.1\nnested\n\n## B\nkeep b\n";
        let mut a = edit("replace_section", "new a");
        a.section = Some("A".into());
        let out = apply_edit(doc, &a).unwrap();
        assert_eq!(out, "# T\n\n## A\n\nnew a\n\n## B\nkeep b\n");
    }

    #[test]
    fn prepend_goes_after_frontmatter() {
        let doc = "---\ntitle: X\n---\n\nbody\n";
        let out = apply_edit(doc, &edit("prepend", "first")).unwrap();
        assert_eq!(out, "---\ntitle: X\n---\nfirst\n\nbody\n");
    }

    #[test]
    fn replace_requires_unique_match() {
        let mut a = edit("replace", "Z");
        a.find = Some("x".into());
        assert!(apply_edit("x x", &a).is_err());
        assert_eq!(apply_edit("x y", &a).unwrap(), "Z y");
    }

    #[test]
    fn file_changed_ignores_symlinks() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.md"), "# S\nsecret").unwrap();
        symlink(outside.path().join("secret.md"), root.path().join("x.md")).unwrap();
        symlink(outside.path(), root.path().join("sub")).unwrap();
        std::fs::write(root.path().join("ok.md"), "# Ok\nfine").unwrap();
        let mut config = Config::default();
        config.projects.clear();
        config
            .projects
            .insert("p".into(), root.path().to_path_buf());
        config.default_project = "p".into();
        config.data_dir = data.path().to_path_buf();
        let engine = Engine::open(config).unwrap();
        engine.file_changed("p", "x.md").unwrap();
        engine.file_changed("p", "sub/secret.md").unwrap();
        assert_eq!(engine.store().stamps("p").unwrap().len(), 0);
        engine.file_changed("p", "ok.md").unwrap();
        assert_eq!(engine.store().stamps("p").unwrap().len(), 1);
    }

    #[test]
    fn file_names_are_safe() {
        assert_eq!(file_name("A/B: c?"), "A B c");
        assert_eq!(file_name("../.."), "untitled");
    }

    fn test_engine(root: &std::path::Path, data: &std::path::Path) -> Arc<Engine> {
        let mut config = Config::default();
        config.projects.clear();
        config.projects.insert("p".into(), root.to_path_buf());
        config.default_project = "p".into();
        config.data_dir = data.to_path_buf();
        Engine::open(config).unwrap()
    }

    fn write_note(engine: &Engine, title: &str, path: &str) {
        engine
            .write(&WriteArgs {
                title: title.into(),
                content: "body".into(),
                path: Some(path.into()),
                ..Default::default()
            })
            .unwrap();
    }

    #[test]
    fn concurrent_appends_are_not_lost() {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        let engine = test_engine(root.path(), data.path());
        write_note(&engine, "Log", "log.md");
        let n = 32;
        let handles: Vec<_> = (0..n)
            .map(|i| {
                let engine = engine.clone();
                std::thread::spawn(move || {
                    engine
                        .edit(&EditArgs {
                            identifier: "log.md".into(),
                            operation: "append".into(),
                            content: format!("line-{i}"),
                            ..Default::default()
                        })
                        .unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let text = std::fs::read_to_string(root.path().join("log.md")).unwrap();
        for i in 0..n {
            assert!(
                text.lines().any(|l| l == format!("line-{i}")),
                "lost line-{i}"
            );
        }
    }

    #[test]
    fn concurrent_appends_across_engines_are_not_lost() {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        let a = test_engine(root.path(), data.path());
        let b = test_engine(root.path(), data.path());
        write_note(&a, "Log", "log.md");
        let n = 24;
        let handles: Vec<_> = (0..n)
            .map(|i| {
                let engine = if i % 2 == 0 { a.clone() } else { b.clone() };
                std::thread::spawn(move || {
                    engine
                        .edit(&EditArgs {
                            identifier: "log.md".into(),
                            operation: "append".into(),
                            content: format!("line-{i}"),
                            ..Default::default()
                        })
                        .unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let text = std::fs::read_to_string(root.path().join("log.md")).unwrap();
        for i in 0..n {
            assert!(
                text.lines().any(|l| l == format!("line-{i}")),
                "lost line-{i}"
            );
        }
    }

    /// A stand-in embedding worker that crashes on any batch containing POISON.
    fn fake_worker(dir: &std::path::Path) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join("fake-worker");
        std::fs::write(
            &path,
            "#!/usr/bin/env python3\n\
             import json, sys\n\
             print(json.dumps({'model': 'm', 'dim': 2}), flush=True)\n\
             for line in sys.stdin:\n\
             \x20   texts = json.loads(line)['texts']\n\
             \x20   if any('POISON' in t for t in texts):\n\
             \x20       sys.exit(1)\n\
             \x20   print(json.dumps({'vectors': [[1.0, 0.0] for _ in texts]}), flush=True)\n",
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[test]
    fn a_chunk_that_crashes_the_worker_does_not_stall_the_queue() {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        for i in 0..5 {
            std::fs::write(
                root.path().join(format!("n{i}.md")),
                format!("# N{i}\nfine"),
            )
            .unwrap();
        }
        std::fs::write(root.path().join("bad.md"), "# Bad\nPOISON").unwrap();
        let engine = test_engine(root.path(), data.path());
        engine
            .embedder
            .lock()
            .unwrap()
            .set_program(fake_worker(data.path()));
        engine.scan_all(false).unwrap();
        assert_eq!(engine.embed_pending().unwrap(), 5);
        let store = engine.store();
        assert_eq!(store.pending_count().unwrap(), 0);
        assert_eq!(store.set_aside_count().unwrap(), 1);
        drop(store);
        // Fixing the note brings its chunk back into the queue.
        std::fs::write(root.path().join("bad.md"), "# Bad\nhealed").unwrap();
        engine.file_changed("p", "bad.md").unwrap();
        assert_eq!(engine.embed_pending().unwrap(), 1);
        assert_eq!(engine.store().set_aside_count().unwrap(), 0);
    }

    #[test]
    fn a_broken_worker_sets_nothing_aside() {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("a.md"), "# A\none").unwrap();
        let engine = test_engine(root.path(), data.path());
        engine
            .embedder
            .lock()
            .unwrap()
            .set_program(std::path::PathBuf::from("/nonexistent/worker"));
        engine.scan_all(false).unwrap();
        assert!(engine.embed_pending().is_err());
        assert_eq!(engine.store().set_aside_count().unwrap(), 0);
        // Even a single failing chunk is not blamed while the worker is broken.
        assert_eq!(engine.store().pending_count().unwrap(), 1);
    }

    #[test]
    fn destructive_ops_reject_ambiguous_identifier() {
        let root = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        let engine = test_engine(root.path(), data.path());
        write_note(&engine, "Notes", "a/one.md");
        write_note(&engine, "Notes", "b/two.md");
        let err = engine.delete("Notes", None).unwrap_err().to_string();
        assert!(
            err.contains("a/one.md") && err.contains("b/two.md"),
            "{err}"
        );
        assert!(engine.move_note("Notes", "c", None).is_err());
        let edit = EditArgs {
            identifier: "Notes".into(),
            operation: "append".into(),
            content: "x".into(),
            ..Default::default()
        };
        assert!(engine.edit(&edit).is_err());
        assert!(root.path().join("a/one.md").exists());
        assert!(root.path().join("b/two.md").exists());
        // An exact path still works, and read keeps best-match behaviour.
        assert!(engine.read("Notes", None).is_ok());
        assert_eq!(engine.delete("a/one.md", None).unwrap(), "a/one.md");
        assert!(!root.path().join("a/one.md").exists());
    }
}
