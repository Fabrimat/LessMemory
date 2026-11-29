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

    let walker = WalkDir::new(root).follow_links(false).into_iter().filter_entry(|e| {
        e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.')
    });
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
        let Ok(rel) = entry.path().strip_prefix(root) else { continue };
        let Some(rel) = rel.to_str().map(|s| s.replace('\\', "/")) else { continue };
        if !is_note_path(&rel) {
            continue;
        }
        let meta = entry.metadata()?;
        let (mtime, size) = stamp(&meta);
        match known.remove(&rel) {
            Some((m, s, _)) if !rebuild && m == mtime && s == size => report.unchanged += 1,
            Some((_, _, old_sum)) => {
                let bytes = std::fs::read(entry.path())?;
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
                let bytes = std::fs::read(entry.path())?;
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

/// Re-index one file after a write or a watcher event. Missing file = removal.
pub fn index_one(store: &mut Store, project: &str, root: &Path, rel: &str) -> Result<()> {
    let full = root.join(rel);
    match std::fs::metadata(&full) {
        Ok(meta) if meta.is_file() => {
            let bytes = std::fs::read(&full)?;
            let sum = checksum(&bytes);
            let (mtime, size) = stamp(&meta);
            index_bytes(store, project, rel, &bytes, &sum, mtime, size)
        }
        _ => store.remove(project, rel).map(|_| ()),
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
    let stem = Path::new(rel).file_stem().and_then(|s| s.to_str()).unwrap_or(rel);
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
