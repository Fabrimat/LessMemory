//! `lessmemory facts`: query the facts written as `- [category] text #tag` lines
//! across notes, such as every `[decision]` tagged `#release`, or every
//! `[gotcha]` under `infra/`. Read-only.

use anyhow::Result;
use rusqlite::params;
use serde_json::{Value, json};

use crate::store::Store;

#[derive(Debug, Default)]
pub struct Query {
    /// Fact category, case-insensitive (`decision` matches `[Decision]`).
    pub category: Option<String>,
    /// A `#tag` on the fact itself, or a frontmatter tag of its note.
    pub tag: Option<String>,
    /// Only notes under this folder.
    pub folder: Option<String>,
    /// Case-insensitive substring of the fact text.
    pub contains: Option<String>,
    pub limit: usize,
}

/// Matching facts, grouped by note path, in file order within a note.
pub fn query(store: &Store, project: &str, q: &Query) -> Result<Vec<Value>> {
    let tag = q.tag.as_deref().map(|t| t.trim_start_matches('#'));
    let folder = q
        .folder
        .as_deref()
        .map(|f| f.trim_matches('/'))
        .filter(|f| !f.is_empty())
        .map(|f| format!("{f}/"));
    let mut stmt = store.conn.prepare(
        "SELECT f.category, f.text, f.tags, n.path, n.title
         FROM facts f JOIN notes n ON n.id = f.note_id
         WHERE n.project = ?1
           AND (?2 IS NULL OR f.category = ?2 COLLATE NOCASE)
           AND (?3 IS NULL OR instr(' ' || f.tags || ' ', ' ' || ?3 || ' ') > 0
                OR EXISTS (SELECT 1 FROM json_each(n.tags) WHERE value = ?3))
           AND (?4 IS NULL OR substr(n.path, 1, length(?4)) = ?4)
           AND (?5 IS NULL OR instr(lower(f.text), lower(?5)) > 0)
         ORDER BY n.path, f.rowid
         LIMIT ?6",
    )?;
    let rows = stmt.query_map(
        params![
            project,
            q.category,
            tag,
            folder,
            q.contains,
            q.limit.max(1) as i64
        ],
        |r| {
            let tags: String = r.get(2)?;
            Ok(json!({
                "category": r.get::<_, String>(0)?,
                "text": r.get::<_, String>(1)?,
                "tags": tags.split_whitespace().collect::<Vec<_>>(),
                "path": r.get::<_, String>(3)?,
                "title": r.get::<_, String>(4)?,
            }))
        },
    )?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(store: &Store, q: Query) -> Vec<String> {
        query(store, "p", &Query { limit: 100, ..q })
            .unwrap()
            .into_iter()
            .map(|f| f["text"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn filters_by_category_tag_folder_and_text() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(&dir.path().join("i.db")).unwrap();
        for (path, text) in [
            (
                "ops/release.md",
                "# Release\n- [decision] Cut releases from tags #release\n- [Gotcha] CI cache expires #ci\n",
            ),
            (
                "infra/db.md",
                "---\ntags: [release]\n---\n# DB\n- [decision] Backups nightly\n- [gotcha] Staging resets Sunday\n",
            ),
            (
                "other.md",
                "# Other\n- [decision] Prefer small PRs #releases\n",
            ),
        ] {
            let note = crate::note::parse(text, "x");
            store.upsert("p", path, &note, "x", 1, 1).unwrap();
        }
        let q = |category: Option<&str>, tag: Option<&str>, folder: Option<&str>| Query {
            category: category.map(str::to_string),
            tag: tag.map(str::to_string),
            folder: folder.map(str::to_string),
            ..Default::default()
        };
        assert_eq!(texts(&store, q(None, None, None)).len(), 5);
        // A fact tag or the note's own tag; `#releases` is a different tag.
        assert_eq!(
            texts(&store, q(Some("decision"), Some("#release"), None)),
            ["Backups nightly", "Cut releases from tags #release"]
        );
        assert_eq!(
            texts(&store, q(Some("GOTCHA"), None, Some("infra"))),
            ["Staging resets Sunday"]
        );
        let contains = Query {
            contains: Some("CACHE".into()),
            ..Default::default()
        };
        assert_eq!(texts(&store, contains), ["CI cache expires #ci"]);
        let one = query(
            &store,
            "p",
            &Query {
                limit: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0]["path"], "infra/db.md");
        assert_eq!(one[0]["tags"], json!([]));
        assert!(
            query(&store, "elsewhere", &Query::default())
                .unwrap()
                .is_empty()
        );
    }
}
