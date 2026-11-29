//! Keeping the index in step with the files.
//!
//! Files are the source of truth. A full scan compares (mtime, size) first and only
//! hashes files whose stamp moved, so a no-op rescan of thousands of notes is a
//! directory walk plus a handful of stats.

use std::collections::HashMap;
use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::note;
use crate::store::Store;

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct ScanReport {
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub unchanged: usize,
}

pub fn checksum(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// True for files we index: `.md`, not hidden, not inside a hidden directory.
pub fn is_note_path(rel: &str) -> bool {
    rel.ends_with(".md") && !rel.split('/').any(|seg| seg.starts_with('.'))
}

pub fn scan(store: &mut Store, project: &str, root: &Path, rebuild: bool) -> Result<ScanReport> {
    std::fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
    let mut known: HashMap<String, (i64, i64, String)> = store
        .stamps(project)?
        .into_iter()
        .map(|s| (s.path, (s.mtime, s.size, s.checksum)))
        .collect();
    let mut report = ScanReport::default();

    let walker = WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.'));
    for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                eprintln!("lessmemory: skipping unreadable entry: {err}");
                continue;
            }
        };
        if !entry.file_type().is_file() {
            continue;
        }
        let Ok(rel) = entry.path().strip_prefix(root) else {
            continue;
        };
        let Some(rel) = rel.to_str().map(|s| s.replace('\\', "/")) else {
            continue;
        };
        if !is_note_path(&rel) {
            continue;
        }
        let meta = match entry.metadata() {
            Ok(m) => m,
            Err(err) => {
                eprintln!("lessmemory: skipping {rel}: {err}");
                continue;
            }
        };
        let (mtime, size) = stamp(&meta);
        match known.remove(&rel) {
            Some((m, s, _)) if !rebuild && m == mtime && s == size => report.unchanged += 1,
            Some((_, _, old_sum)) => {
                let Some(bytes) = read_for_scan(entry.path(), &rel) else {
                    continue;
                };
                let sum = checksum(&bytes);
                if !rebuild && sum == old_sum {
                    // Touched but identical: refresh the stamp only.
                    store.conn.execute(
                        "UPDATE notes SET mtime = ?1, size = ?2 WHERE project = ?3 AND path = ?4",
                        rusqlite::params![mtime, size, project, rel],
                    )?;
                    report.unchanged += 1;
                } else {
                    index_bytes(store, project, &rel, &bytes, &sum, mtime, size)?;
                    report.updated += 1;
                }
            }
            None => {
                let Some(bytes) = read_for_scan(entry.path(), &rel) else {
                    continue;
                };
                let sum = checksum(&bytes);
                index_bytes(store, project, &rel, &bytes, &sum, mtime, size)?;
                report.added += 1;
            }
        }
    }
    for gone in known.keys() {
        store.remove(project, gone)?;
        report.removed += 1;
    }
    Ok(report)
}

/// Read one file during a scan; an unreadable one is logged and skipped so a
/// single bad note cannot abort indexing of the rest.
fn read_for_scan(path: &Path, rel: &str) -> Option<Vec<u8>> {
    match std::fs::read(path) {
        Ok(b) => Some(b),
        Err(err) => {
            eprintln!("lessmemory: skipping {rel}: {err}");
            None
        }
    }
}

/// Read a note without following symlinks: the final component is opened with
/// O_NOFOLLOW (and O_NONBLOCK, so a FIFO cannot hang the open), ancestors must
/// resolve inside the project root, and only regular files qualify. Returns None
/// for anything else (missing, link, directory, escape).
pub fn read_regular(root: &Path, rel: &str) -> Option<(Vec<u8>, std::fs::Metadata)> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;

    let full = crate::paths::contained(root, rel).ok()?;
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&full)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.read_to_end(&mut bytes).ok()?;
    Some((bytes, meta))
}

/// Re-index one file after a write or a watcher event. Missing file, symlink or
/// anything that is not a regular file inside the project = removal.
pub fn index_one(store: &mut Store, project: &str, root: &Path, rel: &str) -> Result<()> {
    match read_regular(root, rel) {
        Some((bytes, meta)) => {
            let sum = checksum(&bytes);
            let (mtime, size) = stamp(&meta);
            index_bytes(store, project, rel, &bytes, &sum, mtime, size)
        }
        None => store.remove(project, rel).map(|_| ()),
    }
}

fn index_bytes(
    store: &mut Store,
    project: &str,
    rel: &str,
    bytes: &[u8],
    sum: &str,
    mtime: i64,
    size: i64,
) -> Result<()> {
    let text = String::from_utf8_lossy(bytes);
    let stem = Path::new(rel)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(rel);
    let parsed = note::parse(&text, stem);
    store.upsert(project, rel, &parsed, sum, mtime, size)?;
    Ok(())
}

fn stamp(meta: &std::fs::Metadata) -> (i64, i64) {
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    (mtime, meta.len() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn count(store: &Store, project: &str) -> usize {
        store.stamps(project).unwrap().len()
    }

    fn setup() -> (tempfile::TempDir, tempfile::TempDir, Store) {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let store = Store::open(&root.path().join(".db")).unwrap();
        (root, outside, store)
    }

    #[test]
    fn regular_file_indexes() {
        let (root, _o, mut store) = setup();
        std::fs::write(root.path().join("a.md"), "# A\nhello").unwrap();
        index_one(&mut store, "p", root.path(), "a.md").unwrap();
        assert_eq!(count(&store, "p"), 1);
    }

    #[test]
    fn symlinked_file_is_not_indexed_and_is_removed() {
        let (root, outside, mut store) = setup();
        std::fs::write(outside.path().join("secret.md"), "# S\nsecret").unwrap();
        std::fs::write(root.path().join("x.md"), "# X\nreal").unwrap();
        index_one(&mut store, "p", root.path(), "x.md").unwrap();
        assert_eq!(count(&store, "p"), 1);
        std::fs::remove_file(root.path().join("x.md")).unwrap();
        symlink(outside.path().join("secret.md"), root.path().join("x.md")).unwrap();
        index_one(&mut store, "p", root.path(), "x.md").unwrap();
        assert_eq!(count(&store, "p"), 0);
    }

    #[test]
    fn symlinked_directory_component_is_not_indexed() {
        let (root, outside, mut store) = setup();
        std::fs::write(outside.path().join("x.md"), "# S\nsecret").unwrap();
        symlink(outside.path(), root.path().join("sub")).unwrap();
        index_one(&mut store, "p", root.path(), "sub/x.md").unwrap();
        assert_eq!(count(&store, "p"), 0);
    }

    #[test]
    fn fifo_named_md_does_not_hang() {
        let (root, _o, mut store) = setup();
        let fifo = std::ffi::CString::new(root.path().join("p.md").to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        index_one(&mut store, "p", root.path(), "p.md").unwrap();
        assert_eq!(count(&store, "p"), 0);
    }

    #[test]
    fn unreadable_note_is_skipped_by_scan() {
        use std::os::unix::fs::PermissionsExt;
        let (root, _o, mut store) = setup();
        std::fs::write(root.path().join("good.md"), "# G\nfine").unwrap();
        let bad = root.path().join("bad.md");
        std::fs::write(&bad, "# B\nsecret").unwrap();
        std::fs::set_permissions(&bad, std::fs::Permissions::from_mode(0o000)).unwrap();
        if std::fs::read(&bad).is_ok() {
            return; // running as root: mode 000 is readable
        }
        let report = scan(&mut store, "p", root.path(), false).unwrap();
        assert_eq!(report.added, 1);
        assert_eq!(count(&store, "p"), 1);
    }
}
