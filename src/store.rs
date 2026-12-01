//! The SQLite index.
//!
//! Everything in here is derived from the Markdown files and can be rebuilt with
//! `lessmemory index --rebuild`. Keeping it in one SQLite file (FTS5 for words, sqlite-vec
//! for vectors) means no server, no resident vector cache, and reads served from the
//! OS page cache rather than from this process's heap.

use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::Serialize;

use crate::note::Note;

const SCHEMA_VERSION: i64 = 1;

pub struct Store {
    pub conn: Connection,
}

#[derive(Debug, Clone, Serialize)]
pub struct NoteRow {
    pub id: i64,
    pub project: String,
    pub path: String,
    pub permalink: String,
    pub title: String,
    pub kind: String,
    pub tags: Vec<String>,
    pub checksum: String,
    pub modified: i64,
}

#[derive(Debug, Clone)]
pub struct FileStamp {
    pub path: String,
    pub mtime: i64,
    pub size: i64,
    pub checksum: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LinkRow {
    pub kind: String,
    pub target: String,
    /// Path of the resolved note, when the target exists.
    pub resolved: Option<String>,
}

pub struct PendingChunk {
    pub id: i64,
    pub text: String,
}

/// Register sqlite-vec as an auto-extension once; returns the SQLite result code.
fn register_vec() -> i32 {
    static ONCE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        // The sqlite-vec crate declares its entry point as `fn()`, but the C symbol
        // is a standard extension entry point: (db, error message out, api routines)
        // returning an int. That is exactly the signature rusqlite's binding of
        // sqlite3_auto_extension expects, so the pointer is cast to that type.
        type Entry = unsafe extern "C" fn(
            *mut rusqlite::ffi::sqlite3,
            *mut *mut std::ffi::c_char,
            *const rusqlite::ffi::sqlite3_api_routines,
        ) -> std::ffi::c_int;
        // SAFETY: the pointer is the address of a statically linked function whose
        // real C signature is `Entry`; sqlite3_auto_extension is safe to call at any
        // time and the registration only affects connections opened afterwards.
        unsafe {
            let entry: Entry =
                std::mem::transmute::<*const (), Entry>(sqlite_vec::sqlite3_vec_init as *const ());
            rusqlite::ffi::sqlite3_auto_extension(Some(entry))
        }
    })
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        let rc = register_vec();
        if rc != rusqlite::ffi::SQLITE_OK {
            anyhow::bail!("registering sqlite-vec failed (sqlite error code {rc})");
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating data dir {}", dir.display()))?;
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        tune(&conn)?;
        let store = Store { conn };
        store.migrate()?;
        Ok(store)
    }

    /// A read-only handle for short-lived processes (hooks, CLI search) that must
    /// never block or race the daemon's writer.
    pub fn open_readonly(path: &Path) -> Result<Self> {
        let rc = register_vec();
        if rc != rusqlite::ffi::SQLITE_OK {
            anyhow::bail!("registering sqlite-vec failed (sqlite error code {rc})");
        }
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("opening {} read-only", path.display()))?;
        conn.busy_timeout(std::time::Duration::from_secs(2))?;
        conn.pragma_update(None, "cache_size", -512)?;
        Ok(Store { conn })
    }

    /// Write transactions start IMMEDIATE: a deferred one that reads first and then
    /// writes fails at once with SQLITE_BUSY_SNAPSHOT in WAL mode if another process
    /// committed in between, ignoring the busy timeout. Taking the write lock up
    /// front makes a competing writer wait instead.
    fn write_tx(&mut self) -> rusqlite::Result<rusqlite::Transaction<'_>> {
        self.conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
    }

    fn migrate(&self) -> Result<()> {
        let version: i64 = self
            .conn
            .pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version == SCHEMA_VERSION {
            return Ok(());
        }
        // A newer lessmemory built this index. Dropping it would break that build
        // (possibly a running daemon) and force a full re-index and re-embed when
        // it next starts, so refuse instead.
        if version > SCHEMA_VERSION {
            anyhow::bail!(
                "the index was created by a newer lessmemory (schema {version}, this build \
                 supports {SCHEMA_VERSION}); upgrade lessmemory, or delete the index to rebuild it"
            );
        }
        // Derived state: on an older schema, drop and rebuild rather than migrate.
        self.conn.execute_batch(
            "DROP TABLE IF EXISTS notes; DROP TABLE IF EXISTS facts; DROP TABLE IF EXISTS links;
             DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS chunks_fts;
             DROP TABLE IF EXISTS chunk_vec; DROP TABLE IF EXISTS meta;",
        )?;
        self.conn.execute_batch(
            "CREATE TABLE notes (
                id INTEGER PRIMARY KEY,
                project TEXT NOT NULL,
                path TEXT NOT NULL,
                permalink TEXT NOT NULL,
                title TEXT NOT NULL,
                kind TEXT NOT NULL,
                tags TEXT NOT NULL,
                meta TEXT NOT NULL,
                checksum TEXT NOT NULL,
                mtime INTEGER NOT NULL,
                size INTEGER NOT NULL,
                UNIQUE(project, path)
             );
             CREATE INDEX notes_permalink ON notes(project, permalink);
             CREATE INDEX notes_title ON notes(project, title COLLATE NOCASE);
             CREATE INDEX notes_mtime ON notes(project, mtime);
             CREATE TABLE facts (
                note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
                category TEXT NOT NULL,
                text TEXT NOT NULL,
                tags TEXT NOT NULL
             );
             CREATE INDEX facts_note ON facts(note_id);
             CREATE TABLE links (
                note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                target TEXT NOT NULL,
                target_key TEXT NOT NULL
             );
             CREATE INDEX links_note ON links(note_id);
             CREATE INDEX links_target ON links(target_key);
             CREATE TABLE chunks (
                id INTEGER PRIMARY KEY,
                note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
                ord INTEGER NOT NULL,
                heading TEXT NOT NULL,
                text TEXT NOT NULL,
                embedded INTEGER NOT NULL DEFAULT 0
             );
             CREATE INDEX chunks_note ON chunks(note_id);
             CREATE INDEX chunks_pending ON chunks(embedded) WHERE embedded = 0;
             CREATE VIRTUAL TABLE chunks_fts USING fts5(
                title, heading, text, tags,
                content='', contentless_delete=1,
                tokenize='unicode61 remove_diacritics 2'
             );
             CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
        )?;
        self.conn
            .pragma_update(None, "user_version", SCHEMA_VERSION)?;
        Ok(())
    }

    // --- File bookkeeping -------------------------------------------------------

    pub fn stamps(&self, project: &str) -> Result<Vec<FileStamp>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT path, mtime, size, checksum FROM notes WHERE project = ?1")?;
        let rows = stmt.query_map([project], |r| {
            Ok(FileStamp {
                path: r.get(0)?,
                mtime: r.get(1)?,
                size: r.get(2)?,
                checksum: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Replace everything indexed for one file in a single transaction.
    pub fn upsert(
        &mut self,
        project: &str,
        path: &str,
        note: &Note,
        checksum: &str,
        mtime: i64,
        size: i64,
    ) -> Result<i64> {
        let tx = self.write_tx()?;
        let tags_json = serde_json::to_string(&note.tags)?;
        let meta_json = serde_json::to_string(&note.meta)?;
        let existing: Option<i64> = tx
            .query_row(
                "SELECT id FROM notes WHERE project = ?1 AND path = ?2",
                params![project, path],
                |r| r.get(0),
            )
            .optional()?;
        let id = match existing {
            Some(id) => {
                delete_children(&tx, id)?;
                tx.execute(
                    "UPDATE notes SET permalink=?2, title=?3, kind=?4, tags=?5, meta=?6,
                     checksum=?7, mtime=?8, size=?9 WHERE id=?1",
                    params![
                        id,
                        note.permalink,
                        note.title,
                        note.kind,
                        tags_json,
                        meta_json,
                        checksum,
                        mtime,
                        size
                    ],
                )?;
                id
            }
            None => {
                tx.execute(
                    "INSERT INTO notes (project, path, permalink, title, kind, tags, meta,
                     checksum, mtime, size) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
                    params![
                        project,
                        path,
                        note.permalink,
                        note.title,
                        note.kind,
                        tags_json,
                        meta_json,
                        checksum,
                        mtime,
                        size
                    ],
                )?;
                tx.last_insert_rowid()
            }
        };

        {
            let mut fact = tx.prepare_cached(
                "INSERT INTO facts (note_id, category, text, tags) VALUES (?1,?2,?3,?4)",
            )?;
            for f in &note.facts {
                fact.execute(params![id, f.category, f.text, f.tags.join(" ")])?;
            }
            let mut link = tx.prepare_cached(
                "INSERT INTO links (note_id, kind, target, target_key) VALUES (?1,?2,?3,?4)",
            )?;
            for l in &note.links {
                link.execute(params![id, l.kind, l.target, link_key(&l.target)])?;
            }
            let mut chunk = tx.prepare_cached(
                "INSERT INTO chunks (note_id, ord, heading, text) VALUES (?1,?2,?3,?4)",
            )?;
            let mut fts = tx.prepare_cached(
                "INSERT INTO chunks_fts (rowid, title, heading, text, tags) VALUES (?1,?2,?3,?4,?5)",
            )?;
            let tag_text = note.tags.join(" ");
            // A note with no body still deserves one searchable row for its title.
            let fallback = [crate::note::Chunk {
                heading: String::new(),
                text: String::new(),
            }];
            let chunks = if note.chunks.is_empty() {
                &fallback[..]
            } else {
                &note.chunks[..]
            };
            for (ord, c) in chunks.iter().enumerate() {
                chunk.execute(params![id, ord as i64, c.heading, c.text])?;
                let cid = tx.last_insert_rowid();
                fts.execute(params![cid, note.title, c.heading, c.text, tag_text])?;
            }
        }
        tx.commit()?;
        Ok(id)
    }

    pub fn remove(&mut self, project: &str, path: &str) -> Result<bool> {
        let tx = self.write_tx()?;
        let id: Option<i64> = tx
            .query_row(
                "SELECT id FROM notes WHERE project = ?1 AND path = ?2",
                params![project, path],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(id) = id {
            delete_children(&tx, id)?;
            tx.execute("DELETE FROM notes WHERE id = ?1", [id])?;
        }
        tx.commit()?;
        Ok(id.is_some())
    }

    // --- Lookups ------------------------------------------------------------------

    /// Find a note by path, permalink, or title (in that order of precedence).
    pub fn resolve(&self, project: &str, identifier: &str) -> Result<Option<NoteRow>> {
        let ident = identifier
            .trim()
            .trim_start_matches("memory://")
            .trim_matches('/');
        let with_ext = if ident.ends_with(".md") {
            ident.to_string()
        } else {
            format!("{ident}.md")
        };
        let slug = crate::note::slugify_path(ident.trim_end_matches(".md"));
        let row = self
            .conn
            .query_row(
                &format!(
                    "SELECT {NOTE_COLS} FROM notes WHERE project = ?1 AND
                     (path = ?2 OR path = ?3 OR permalink = ?4 OR title = ?2 COLLATE NOCASE)
                     ORDER BY (path = ?2 OR path = ?3) DESC, (permalink = ?4) DESC LIMIT 1"
                ),
                params![project, ident, with_ext, slug],
                note_row,
            )
            .optional()?;
        Ok(row)
    }

    /// Like `resolve`, for operations that change or remove a note: an exact path
    /// wins; otherwise the identifier must match a single note by permalink or
    /// title, and an ambiguous one is an error listing the candidate paths.
    pub fn resolve_unique(&self, project: &str, identifier: &str) -> Result<Option<NoteRow>> {
        let ident = identifier
            .trim()
            .trim_start_matches("memory://")
            .trim_matches('/');
        let with_ext = if ident.ends_with(".md") {
            ident.to_string()
        } else {
            format!("{ident}.md")
        };
        let by_path = self
            .conn
            .query_row(
                &format!(
                    "SELECT {NOTE_COLS} FROM notes WHERE project = ?1 AND (path = ?2 OR path = ?3)
                     ORDER BY (path = ?2) DESC LIMIT 1"
                ),
                params![project, ident, with_ext],
                note_row,
            )
            .optional()?;
        if by_path.is_some() {
            return Ok(by_path);
        }
        let slug = crate::note::slugify_path(ident.trim_end_matches(".md"));
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {NOTE_COLS} FROM notes WHERE project = ?1 AND
             (permalink = ?2 OR title = ?3 COLLATE NOCASE) ORDER BY path LIMIT 10"
        ))?;
        let mut rows: Vec<NoteRow> = stmt
            .query_map(params![project, slug, ident], note_row)?
            .collect::<rusqlite::Result<_>>()?;
        if rows.len() > 1 {
            let paths: Vec<&str> = rows.iter().map(|r| r.path.as_str()).collect();
            anyhow::bail!(
                "'{identifier}' matches several notes ({}); use the exact path",
                paths.join(", ")
            );
        }
        Ok(rows.pop())
    }

    pub fn recent(&self, project: &str, since: i64, limit: usize) -> Result<Vec<NoteRow>> {
        let mut stmt = self.conn.prepare_cached(&format!(
            "SELECT {NOTE_COLS} FROM notes WHERE project = ?1 AND mtime >= ?2
             ORDER BY mtime DESC LIMIT ?3"
        ))?;
        let rows = stmt.query_map(params![project, since, limit as i64], note_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn list_paths(&self, project: &str, prefix: &str) -> Result<Vec<NoteRow>> {
        let mut stmt = self.conn.prepare_cached(&format!(
            "SELECT {NOTE_COLS} FROM notes WHERE project = ?1 AND substr(path, 1, length(?2)) = ?2
             ORDER BY path"
        ))?;
        let rows = stmt.query_map(params![project, prefix], note_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn outgoing(&self, note_id: i64, project: &str) -> Result<Vec<LinkRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT l.kind, l.target,
                (SELECT n.path FROM notes n WHERE n.project = ?2 AND
                   (n.permalink = l.target_key OR n.title = l.target COLLATE NOCASE) LIMIT 1)
             FROM links l WHERE l.note_id = ?1",
        )?;
        let rows = stmt.query_map(params![note_id, project], |r| {
            Ok(LinkRow {
                kind: r.get(0)?,
                target: r.get(1)?,
                resolved: r.get(2)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Notes that link to this one, with the link kind.
    pub fn incoming(&self, note: &NoteRow) -> Result<Vec<(String, NoteRow)>> {
        let mut stmt = self.conn.prepare_cached(&format!(
            "SELECT DISTINCT l.kind, {NOTE_COLS_N} FROM links l JOIN notes n ON n.id = l.note_id
             WHERE n.project = ?1 AND (l.target_key = ?2 OR l.target = ?3 COLLATE NOCASE)
               AND n.id != ?4"
        ))?;
        let rows = stmt.query_map(
            params![note.project, note.permalink, note.title, note.id],
            |r| Ok((r.get::<_, String>(0)?, note_row_at(r, 1)?)),
        )?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn facts(&self, note_id: i64) -> Result<Vec<(String, String)>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT category, text FROM facts WHERE note_id = ?1")?;
        let rows = stmt.query_map([note_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn count(&self, project: &str) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT count(*) FROM notes WHERE project = ?1",
            [project],
            |r| r.get(0),
        )?)
    }

    // --- Embeddings -----------------------------------------------------------------

    pub fn meta_get(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0))
            .optional()?)
    }

    /// Make sure the vector table matches the active model. A different model or
    /// dimension invalidates every stored vector, so they are dropped and re-queued.
    pub fn ensure_vectors(&mut self, model: &str, dim: usize) -> Result<()> {
        let current = (self.meta_get("embed_model")?, self.meta_get("embed_dim")?);
        let wanted = (Some(model.to_string()), Some(dim.to_string()));
        let has_table: bool = self.conn.query_row(
            "SELECT count(*) FROM sqlite_master WHERE name = 'chunk_vec'",
            [],
            |r| Ok(r.get::<_, i64>(0)? > 0),
        )?;
        if current == wanted && has_table {
            return Ok(());
        }
        let tx = self.write_tx()?;
        tx.execute_batch("DROP TABLE IF EXISTS chunk_vec; UPDATE chunks SET embedded = 0;")?;
        tx.execute_batch(&format!(
            "CREATE VIRTUAL TABLE chunk_vec USING vec0(embedding float[{dim}] distance_metric=cosine)"
        ))?;
        tx.execute(
            "INSERT INTO meta (key, value) VALUES ('embed_model', ?1), ('embed_dim', ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![model, dim.to_string()],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn has_vectors(&self) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT count(*) FROM sqlite_master WHERE name = 'chunk_vec'",
            [],
            |r| Ok(r.get::<_, i64>(0)? > 0),
        )?)
    }

    pub fn pending_chunks(&self, limit: usize) -> Result<Vec<PendingChunk>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT c.id, n.title, c.heading, c.text FROM chunks c JOIN notes n ON n.id = c.note_id
             WHERE c.embedded = 0 LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit as i64], |r| {
            let title: String = r.get(1)?;
            let heading: String = r.get(2)?;
            let text: String = r.get(3)?;
            Ok(PendingChunk {
                id: r.get(0)?,
                text: embed_text(&title, &heading, &text),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn pending_count(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT count(*) FROM chunks WHERE embedded = 0", [], |r| {
                r.get(0)
            })?)
    }

    /// Store vectors for chunks, each with the text it was computed from. A chunk
    /// whose text changed while the worker was busy is skipped, and so is one that
    /// was deleted: its replacement is already queued. Comparing the text, not just
    /// the id, matters because SQLite reuses the highest rowids, so a re-indexed note
    /// can get back the very ids of the chunks it replaced.
    pub fn store_vectors(&mut self, items: &[(i64, &str, Vec<f32>)]) -> Result<()> {
        let tx = self.write_tx()?;
        {
            let mut current = tx.prepare_cached(
                "SELECT n.title, c.heading, c.text FROM chunks c JOIN notes n ON n.id = c.note_id
                 WHERE c.id = ?1",
            )?;
            let mut del = tx.prepare_cached("DELETE FROM chunk_vec WHERE rowid = ?1")?;
            let mut ins =
                tx.prepare_cached("INSERT INTO chunk_vec (rowid, embedding) VALUES (?1, ?2)")?;
            let mut mark = tx.prepare_cached("UPDATE chunks SET embedded = 1 WHERE id = ?1")?;
            for (id, text, vector) in items {
                let now: Option<String> = current
                    .query_row([id], |r| {
                        Ok(embed_text(
                            &r.get::<_, String>(0)?,
                            &r.get::<_, String>(1)?,
                            &r.get::<_, String>(2)?,
                        ))
                    })
                    .optional()?;
                if now.as_deref() != Some(*text) {
                    continue;
                }
                del.execute([id])?;
                ins.execute(params![id, f32_bytes(vector)])?;
                mark.execute([id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Release memory and fold the WAL back into the main file. Called when the
    /// daemon goes idle so that a resting process holds no write-ahead log or cache.
    pub fn compact_idle(&self) -> Result<()> {
        self.conn
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA shrink_memory;")?;
        Ok(())
    }
}

pub const NOTE_COLS: &str = "id, project, path, permalink, title, kind, tags, checksum, mtime";
const NOTE_COLS_N: &str =
    "n.id, n.project, n.path, n.permalink, n.title, n.kind, n.tags, n.checksum, n.mtime";

pub fn note_row(r: &rusqlite::Row) -> rusqlite::Result<NoteRow> {
    note_row_at(r, 0)
}

pub fn note_row_at(r: &rusqlite::Row, o: usize) -> rusqlite::Result<NoteRow> {
    let tags: String = r.get(o + 6)?;
    Ok(NoteRow {
        id: r.get(o)?,
        project: r.get(o + 1)?,
        path: r.get(o + 2)?,
        permalink: r.get(o + 3)?,
        title: r.get(o + 4)?,
        kind: r.get(o + 5)?,
        tags: serde_json::from_str(&tags).unwrap_or_default(),
        checksum: r.get(o + 7)?,
        modified: r.get(o + 8)?,
    })
}

fn delete_children(tx: &rusqlite::Transaction, note_id: i64) -> Result<()> {
    let has_vec: bool = tx.query_row(
        "SELECT count(*) FROM sqlite_master WHERE name = 'chunk_vec'",
        [],
        |r| Ok(r.get::<_, i64>(0)? > 0),
    )?;
    if has_vec {
        tx.execute(
            "DELETE FROM chunk_vec WHERE rowid IN (SELECT id FROM chunks WHERE note_id = ?1)",
            [note_id],
        )?;
    }
    tx.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE note_id = ?1)",
        [note_id],
    )?;
    tx.execute("DELETE FROM chunks WHERE note_id = ?1", [note_id])?;
    tx.execute("DELETE FROM facts WHERE note_id = ?1", [note_id])?;
    tx.execute("DELETE FROM links WHERE note_id = ?1", [note_id])?;
    Ok(())
}

/// Normalized key a link target is matched on (same slug rules as permalinks).
pub fn link_key(target: &str) -> String {
    crate::note::slugify_path(target)
}

pub fn embed_text(title: &str, heading: &str, text: &str) -> String {
    match heading.is_empty() || heading == title {
        true => format!("{title}\n{text}"),
        false => format!("{title} / {heading}\n{text}"),
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Connection tuning aimed at a small, quiet resident footprint.
fn tune(conn: &Connection) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         PRAGMA temp_store = FILE;
         PRAGMA mmap_size = 0;
         PRAGMA cache_size = -2048;
         PRAGMA wal_autocheckpoint = 256;",
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embed_all(store: &mut Store, pending: &[PendingChunk]) {
        let items: Vec<_> = pending
            .iter()
            .map(|p| (p.id, p.text.as_str(), vec![1.0, 0.0]))
            .collect();
        store.store_vectors(&items).unwrap();
    }

    #[test]
    fn vector_is_not_stored_for_text_that_changed_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(&dir.path().join("i.db")).unwrap();
        store.ensure_vectors("m", 2).unwrap();
        let old = crate::note::parse("# A\nold text", "a");
        store.upsert("p", "a.md", &old, "x", 1, 1).unwrap();
        let pending = store.pending_chunks(10).unwrap();
        // The file changes while the worker computes; SQLite hands the new chunks
        // the ids of the ones it just deleted.
        let new = crate::note::parse("# A\ncompletely new text", "a");
        store.upsert("p", "a.md", &new, "y", 2, 2).unwrap();
        let reused = store.pending_chunks(10).unwrap();
        assert_eq!(pending[0].id, reused[0].id, "test relies on rowid reuse");
        embed_all(&mut store, &pending);
        assert_eq!(store.pending_count().unwrap(), 1);
        embed_all(&mut store, &reused);
        assert_eq!(store.pending_count().unwrap(), 0);
    }

    #[test]
    fn newer_index_is_refused_not_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("i.db");
        {
            let mut store = Store::open(&db).unwrap();
            let note = crate::note::parse("# A\nkeep me", "a");
            store.upsert("p", "a.md", &note, "x", 1, 1).unwrap();
            store
                .conn
                .pragma_update(None, "user_version", SCHEMA_VERSION + 1)
                .unwrap();
        }
        let err = Store::open(&db).err().expect("newer index must be refused");
        assert!(err.to_string().contains("newer lessmemory"), "{err:#}");
        let conn = Connection::open(&db).unwrap();
        let notes: i64 = conn
            .query_row("SELECT count(*) FROM notes", [], |r| r.get(0))
            .unwrap();
        assert_eq!(notes, 1);
    }

    #[test]
    fn older_index_is_rebuilt() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("i.db");
        {
            let conn = Connection::open(&db).unwrap();
            conn.execute_batch("CREATE TABLE notes (legacy TEXT); PRAGMA user_version = 0;")
                .unwrap();
        }
        let store = Store::open(&db).unwrap();
        assert_eq!(store.count("p").unwrap(), 0);
    }
}
