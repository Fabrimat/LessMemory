//! `lessmemory doctor`: a read-only health report of one project's notes.
//!
//! A memory written by many agents drifts: links point at notes that were never
//! written or got renamed, two notes end up with the same title (which makes
//! `edit`, `move` and `delete` refuse that identifier), notes stay empty, and the
//! same knowledge gets written twice in different words. This lists all of that
//! so someone can act on it. It only reads the index; it never changes a note.

use std::collections::BTreeMap;

use anyhow::Result;
use rusqlite::params;
use serde_json::{Value, json};

use crate::store::Store;

/// Projects bigger than this skip the pairwise near-duplicate check, which is
/// quadratic in the number of notes.
const MAX_NOTES_COMPARED: usize = 5000;

pub fn report(store: &Store, project: &str, similarity: f32) -> Result<Value> {
    Ok(json!({
        "project": project,
        "notes": store.count(project)?,
        "unresolved_links": unresolved_links(store, project)?,
        "duplicate_titles": duplicates(store, project, "lower(title)")?,
        "duplicate_permalinks": duplicates(store, project, "permalink")?,
        "empty_notes": empty_notes(store, project)?,
        "near_duplicates": near_duplicates(store, project, similarity)?,
    }))
}

/// Links whose target matches no note of the project by permalink or title.
fn unresolved_links(store: &Store, project: &str) -> Result<Vec<Value>> {
    let mut stmt = store.conn.prepare(
        "SELECT n.path, l.kind, l.target FROM links l JOIN notes n ON n.id = l.note_id
         WHERE n.project = ?1 AND NOT EXISTS (
            SELECT 1 FROM notes t WHERE t.project = ?1
              AND (t.permalink = l.target_key OR t.title = l.target COLLATE NOCASE))
         ORDER BY n.path, l.target",
    )?;
    let rows = stmt.query_map([project], |r| {
        Ok(
            json!({"from": r.get::<_, String>(0)?, "kind": r.get::<_, String>(1)?,
                  "target": r.get::<_, String>(2)?}),
        )
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Groups of notes sharing the value of `key` (an SQL expression on `notes`).
fn duplicates(store: &Store, project: &str, key: &str) -> Result<Vec<Value>> {
    let mut stmt = store.conn.prepare(&format!(
        "SELECT {key}, path FROM notes WHERE project = ?1 AND {key} IN (
            SELECT {key} FROM notes WHERE project = ?1 GROUP BY {key} HAVING count(*) > 1)
         ORDER BY {key}, path"
    ))?;
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let rows = stmt.query_map([project], |r| Ok((r.get::<_, String>(0)?, r.get(1)?)))?;
    for row in rows {
        let (value, path) = row?;
        groups.entry(value).or_default().push(path);
    }
    Ok(groups
        .into_iter()
        .map(|(value, paths)| json!({"value": value, "paths": paths}))
        .collect())
}

/// Notes with no text beyond their headings.
fn empty_notes(store: &Store, project: &str) -> Result<Vec<String>> {
    let mut stmt = store.conn.prepare(
        "SELECT n.path FROM notes n WHERE n.project = ?1 AND NOT EXISTS (
            SELECT 1 FROM chunks c WHERE c.note_id = n.id AND trim(c.text) != '')
         ORDER BY n.path",
    )?;
    let rows = stmt.query_map([project], |r| r.get(0))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Pairs of notes whose mean chunk vectors have a cosine similarity of at least
/// `similarity`, most similar first. Needs embeddings; reports why it was
/// skipped otherwise.
fn near_duplicates(store: &Store, project: &str, similarity: f32) -> Result<Value> {
    if !store.has_vectors()? {
        return Ok(json!({"skipped": "no embeddings in the index"}));
    }
    let mut stmt = store.conn.prepare(
        "SELECT n.path, v.embedding FROM chunk_vec v
         JOIN chunks c ON c.id = v.rowid JOIN notes n ON n.id = c.note_id
         WHERE n.project = ?1 AND c.embedded = 1 ORDER BY n.path",
    )?;
    let mut sums: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let rows = stmt.query_map(params![project], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
    })?;
    for row in rows {
        let (path, bytes) = row?;
        let v: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let sum = sums.entry(path).or_insert_with(|| vec![0.0; v.len()]);
        if sum.len() == v.len() {
            sum.iter_mut().zip(&v).for_each(|(s, x)| *s += x);
        }
    }
    if sums.len() > MAX_NOTES_COMPARED {
        return Ok(json!({"skipped": format!(
            "{} embedded notes; the pairwise check is limited to {MAX_NOTES_COMPARED}",
            sums.len()
        )}));
    }
    // Normalize each note's centroid, so a dot product is a cosine.
    let notes: Vec<(String, Vec<f32>)> = sums
        .into_iter()
        .filter_map(|(path, mut v)| {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            (norm > 0.0).then(|| {
                v.iter_mut().for_each(|x| *x /= norm);
                (path, v)
            })
        })
        .collect();
    let mut pairs = Vec::new();
    for (i, (a, va)) in notes.iter().enumerate() {
        for (b, vb) in &notes[i + 1..] {
            let cos: f32 = va.iter().zip(vb).map(|(x, y)| x * y).sum();
            if cos >= similarity {
                pairs.push((cos, a, b));
            }
        }
    }
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(y.1)));
    Ok(Value::Array(
        pairs
            .into_iter()
            .map(|(cos, a, b)| {
                json!({"similarity": (f64::from(cos) * 1000.0).round() / 1000.0, "paths": [a, b]})
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store_with(notes: &[(&str, &str)]) -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(&dir.path().join("i.db")).unwrap();
        for (path, text) in notes {
            let stem = path.trim_end_matches(".md");
            let note = crate::note::parse(text, stem);
            store.upsert("p", path, &note, "x", 1, 1).unwrap();
        }
        (dir, store)
    }

    #[test]
    fn reports_links_duplicates_and_empty_notes() {
        let (_dir, store) = store_with(&[
            ("a.md", "# Alpha\n\n- depends_on [[Beta]]\n- [[Gone]]\n"),
            ("b.md", "# Beta\n\nSee [[alpha]].\n"),
            ("x/c.md", "# Beta\n\ntext\n"),
            ("empty.md", "---\ntitle: Empty\n---\n# Empty\n"),
        ]);
        let r = report(&store, "p", 0.9).unwrap();
        assert_eq!(r["notes"], 4);
        assert_eq!(
            r["unresolved_links"],
            json!([{"from": "a.md", "kind": "relates_to", "target": "Gone"}])
        );
        assert_eq!(
            r["duplicate_titles"],
            json!([{"value": "beta", "paths": ["b.md", "x/c.md"]}])
        );
        assert_eq!(
            r["duplicate_permalinks"],
            json!([{"value": "beta", "paths": ["b.md", "x/c.md"]}])
        );
        assert_eq!(r["empty_notes"], json!(["empty.md"]));
        assert_eq!(
            r["near_duplicates"],
            json!({"skipped": "no embeddings in the index"})
        );
    }

    #[test]
    fn finds_near_duplicates_from_vectors() {
        let (_dir, mut store) = store_with(&[
            ("a.md", "# A\n\none"),
            ("b.md", "# B\n\ntwo"),
            ("c.md", "# C\n\nthree"),
        ]);
        store.ensure_vectors("m", 2).unwrap();
        // a and b point almost the same way; c is orthogonal.
        store
            .conn
            .execute_batch(
                "INSERT INTO chunk_vec (rowid, embedding)
                   SELECT c.id, CASE n.path WHEN 'a.md' THEN '[1.0, 0.0]'
                                            WHEN 'b.md' THEN '[0.99, 0.1]'
                                            ELSE '[0.0, 1.0]' END
                   FROM chunks c JOIN notes n ON n.id = c.note_id;
                 UPDATE chunks SET embedded = 1;",
            )
            .unwrap();
        let r = report(&store, "p", 0.9).unwrap();
        let pairs = r["near_duplicates"].as_array().unwrap();
        assert_eq!(pairs.len(), 1, "{pairs:?}");
        assert_eq!(pairs[0]["paths"], json!(["a.md", "b.md"]));
        assert!(pairs[0]["similarity"].as_f64().unwrap() > 0.99);
        assert_eq!(
            report(&store, "p", 0.0).unwrap()["near_duplicates"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }
}
