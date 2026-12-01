//! Ranked retrieval: BM25 over FTS5, cosine KNN over sqlite-vec, and a hybrid that
//! fuses both with reciprocal rank fusion (RRF). Results are grouped per note and
//! carry the best-matching section and a short snippet.

use std::collections::HashMap;

use anyhow::Result;
use rusqlite::params;
use serde::Serialize;

use crate::store::{Store, f32_bytes};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Text,
    Semantic,
    Hybrid,
}

#[derive(Debug, Clone, Default)]
pub struct Filters {
    pub kind: Option<String>,
    pub tag: Option<String>,
    pub folder: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub path: String,
    pub title: String,
    pub kind: String,
    pub tags: Vec<String>,
    pub section: String,
    pub snippet: String,
    pub score: f64,
}

/// RRF constant: dampens the advantage of rank 1 over rank 2; 60 is the usual value.
const RRF_K: f64 = 60.0;

pub fn text(
    store: &Store,
    project: &str,
    query: &str,
    filters: &Filters,
    limit: usize,
) -> Result<Vec<Hit>> {
    let tokens = tokens(query);
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    // All terms first for precision; any term as a fallback so a query never comes
    // back empty just because one word is missing.
    let mut hits = fts(store, project, &fts_query(&tokens, " AND "), filters, limit)?;
    if hits.len() < limit && tokens.len() > 1 {
        let extra = fts(store, project, &fts_query(&tokens, " OR "), filters, limit)?;
        for h in extra {
            if !hits.iter().any(|x| x.path == h.path) && hits.len() < limit {
                hits.push(h);
            }
        }
    }
    for h in &mut hits {
        h.snippet = snippet(&h.snippet, &tokens);
    }
    Ok(hits)
}

/// Cosine KNN. Hits below `min_similarity` are dropped: KNN always returns its k
/// nearest rows however unrelated, so without a cutoff every query "matches".
pub fn semantic(
    store: &Store,
    project: &str,
    vector: &[f32],
    filters: &Filters,
    limit: usize,
    min_similarity: f32,
) -> Result<Vec<Hit>> {
    if !store.has_vectors()? {
        return Ok(Vec::new());
    }
    // KNN runs over every project's vectors and the filters apply afterwards, so
    // the nearest `k` can all belong elsewhere. Start with a modest over-fetch and
    // widen it while the filtered result is short, until `k` covers every vector
    // or reaches sqlite-vec's limit.
    let total = store.embedded_count()?;
    let mut k = (limit * 8).max(40);
    loop {
        let rows = knn(store, project, vector, filters, k, min_similarity)?;
        // Filter before grouping so `limit` counts relevant notes only.
        let mut hits = group_best(retain_similar(rows, min_similarity), limit);
        if hits.len() >= limit || k >= total || k >= KNN_MAX {
            for h in &mut hits {
                h.snippet = snippet(&h.snippet, &[]);
            }
            return Ok(hits);
        }
        k = (k * 4).min(KNN_MAX);
    }
}

/// sqlite-vec refuses a KNN `k` above this.
const KNN_MAX: usize = 4096;

/// The `k` nearest chunks of all projects, filtered, nearest first. Rows below
/// `min_similarity` are dropped in SQL, so a widened `k` does not copy thousands
/// of irrelevant chunk texts out of SQLite.
fn knn(
    store: &Store,
    project: &str,
    vector: &[f32],
    filters: &Filters,
    k: usize,
    min_similarity: f32,
) -> Result<Vec<Hit>> {
    let mut stmt = store.conn.prepare_cached(
        "SELECT n.path, n.title, n.kind, n.tags, c.heading, c.text, v.distance
         FROM (SELECT rowid, distance FROM chunk_vec WHERE embedding MATCH ?1 AND k = ?2) v
         JOIN chunks c ON c.id = v.rowid JOIN notes n ON n.id = c.note_id
         WHERE n.project = ?3
           AND (?4 IS NULL OR n.kind = ?4)
           AND (?5 IS NULL OR EXISTS (SELECT 1 FROM json_each(n.tags) WHERE value = ?5))
           AND (?6 IS NULL OR substr(n.path, 1, length(?6)) = ?6)
           AND v.distance <= ?7
         ORDER BY v.distance",
    )?;
    let rows = stmt.query_map(
        params![
            f32_bytes(vector),
            k as i64,
            project,
            filters.kind,
            filters.tag,
            folder_prefix(filters),
            1.0 - f64::from(min_similarity)
        ],
        |r| {
            let tags: String = r.get(3)?;
            let distance: f64 = r.get(6)?;
            Ok(Hit {
                path: r.get(0)?,
                title: r.get(1)?,
                kind: r.get(2)?,
                tags: serde_json::from_str(&tags).unwrap_or_default(),
                section: r.get(4)?,
                snippet: r.get(5)?,
                score: similarity(distance),
            })
        },
    )?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

/// The vec0 table uses `distance_metric=cosine`, so distance is `1 - cos` (0..2)
/// and the cosine similarity is its complement.
fn similarity(distance: f64) -> f64 {
    1.0 - distance
}

/// Keeps hits scoring at least `min_similarity`. A NaN score (zero vector) never passes.
fn retain_similar(mut hits: Vec<Hit>, min_similarity: f32) -> Vec<Hit> {
    hits.retain(|h| h.score >= f64::from(min_similarity));
    hits
}

/// Fuse two ranked lists. Each note scores sum(1 / (RRF_K + rank)).
pub fn fuse(text_hits: Vec<Hit>, semantic_hits: Vec<Hit>, limit: usize) -> Vec<Hit> {
    let mut by_path: HashMap<String, (f64, Hit)> = HashMap::new();
    for list in [text_hits, semantic_hits] {
        for (rank, hit) in list.into_iter().enumerate() {
            let add = 1.0 / (RRF_K + rank as f64 + 1.0);
            by_path
                .entry(hit.path.clone())
                .and_modify(|(s, _)| *s += add)
                .or_insert((add, hit));
        }
    }
    let mut fused: Vec<Hit> = by_path
        .into_values()
        .map(|(score, mut hit)| {
            hit.score = (score * 1000.0).round() / 1000.0;
            hit
        })
        .collect();
    fused.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.path.cmp(&b.path))
    });
    fused.truncate(limit);
    fused
}

fn fts(
    store: &Store,
    project: &str,
    match_expr: &str,
    filters: &Filters,
    limit: usize,
) -> Result<Vec<Hit>> {
    // Column weights: title, heading, text, tags.
    let mut stmt = store.conn.prepare_cached(
        "SELECT n.path, n.title, n.kind, n.tags, c.heading, c.text,
                bm25(chunks_fts, 6.0, 3.0, 1.0, 4.0) AS rank
         FROM chunks_fts f JOIN chunks c ON c.id = f.rowid JOIN notes n ON n.id = c.note_id
         WHERE chunks_fts MATCH ?1 AND n.project = ?2
           AND (?3 IS NULL OR n.kind = ?3)
           AND (?4 IS NULL OR EXISTS (SELECT 1 FROM json_each(n.tags) WHERE value = ?4))
           AND (?5 IS NULL OR substr(n.path, 1, length(?5)) = ?5)
         ORDER BY rank LIMIT ?6",
    )?;
    let rows = stmt.query_map(
        params![
            match_expr,
            project,
            filters.kind,
            filters.tag,
            folder_prefix(filters),
            (limit * 8) as i64
        ],
        |r| {
            let tags: String = r.get(3)?;
            let rank: f64 = r.get(6)?;
            Ok(Hit {
                path: r.get(0)?,
                title: r.get(1)?,
                kind: r.get(2)?,
                tags: serde_json::from_str(&tags).unwrap_or_default(),
                section: r.get(4)?,
                snippet: r.get(5)?,
                score: ((-rank) * 1000.0).round() / 1000.0,
            })
        },
    )?;
    Ok(group_best(
        rows.collect::<rusqlite::Result<Vec<_>>>()?,
        limit,
    ))
}

/// Rows arrive best-first; keep the first (best) chunk per note.
fn group_best(rows: Vec<Hit>, limit: usize) -> Vec<Hit> {
    let mut seen = std::collections::HashSet::new();
    rows.into_iter()
        .filter(|h| seen.insert(h.path.clone()))
        .take(limit)
        .collect()
}

fn folder_prefix(filters: &Filters) -> Option<String> {
    filters
        .folder
        .as_deref()
        .map(|f| f.trim_matches('/'))
        .filter(|f| !f.is_empty())
        .map(|f| format!("{f}/"))
}

pub fn tokens(query: &str) -> Vec<String> {
    query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Quote every token (so FTS5 operators in user text are inert) and allow prefix
/// matching on the last one, which is usually the word still being typed.
fn fts_query(tokens: &[String], joiner: &str) -> String {
    let last = tokens.len() - 1;
    tokens
        .iter()
        .enumerate()
        .map(|(i, t)| {
            if i == last {
                format!("\"{t}\"*")
            } else {
                format!("\"{t}\"")
            }
        })
        .collect::<Vec<_>>()
        .join(joiner)
}

/// About 240 characters around the first matched token (or the start).
fn snippet(text: &str, tokens: &[String]) -> String {
    const WIDTH: usize = 240;
    let lower = text.to_lowercase();
    let at = tokens
        .iter()
        .filter_map(|t| lower.find(t.as_str()))
        .min()
        .unwrap_or(0);
    // `lower` can differ in byte length from `text`; map through char offsets.
    let char_at = lower[..at.min(lower.len())].chars().count();
    let start = char_at.saturating_sub(WIDTH / 3);
    let piece: String = text.chars().skip(start).take(WIDTH).collect();
    let piece = piece.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.push_str(&piece);
    if text.chars().count() > start + WIDTH {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(path: &str, score: f64) -> Hit {
        Hit {
            path: path.into(),
            title: path.into(),
            kind: "note".into(),
            tags: Vec::new(),
            section: String::new(),
            snippet: String::new(),
            score,
        }
    }

    #[test]
    fn similarity_cutoff_drops_weak_hits() {
        let kept = retain_similar(vec![hit("a", 0.6), hit("b", 0.25), hit("c", 0.1)], 0.25);
        let paths: Vec<_> = kept.iter().map(|h| h.path.as_str()).collect();
        assert_eq!(paths, ["a", "b"]);
    }

    #[test]
    fn similarity_is_cosine_from_distance() {
        assert!((similarity(0.0) - 1.0).abs() < 1e-12);
        assert!((similarity(0.75) - 0.25).abs() < 1e-12);
        assert!(similarity(1.5) < 0.0);
    }

    #[test]
    fn similarity_cutoff_drops_nan_and_negative_scores() {
        let kept = retain_similar(vec![hit("a", f64::NAN), hit("b", -0.5), hit("c", 0.3)], 0.2);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].path, "c");
        assert_eq!(retain_similar(vec![hit("d", -0.5)], -1.0).len(), 1);
    }

    #[test]
    fn semantic_filter_finds_a_match_beyond_the_first_k() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(&dir.path().join("i.db")).unwrap();
        store.ensure_vectors("m", 2).unwrap();
        // 60 chunks elsewhere sit exactly on the query; the one under the filter
        // is a good but not perfect match (similarity 0.8).
        for i in 0..60 {
            let n = crate::note::parse(&format!("# A{i}\ntext"), "a");
            store
                .upsert("p", &format!("busy/a{i}.md"), &n, "x", 1, 1)
                .unwrap();
        }
        let n = crate::note::parse("# Target\ntext", "t");
        store.upsert("p", "quiet/t.md", &n, "x", 1, 1).unwrap();
        // Written directly so the test does not depend on how vectors are stored.
        store
            .conn
            .execute_batch(
                "INSERT INTO chunk_vec (rowid, embedding)
                   SELECT c.id, CASE WHEN n.title = 'Target' THEN '[0.8, 0.6]' ELSE '[1.0, 0.0]' END
                   FROM chunks c JOIN notes n ON n.id = c.note_id;
                 UPDATE chunks SET embedded = 1;",
            )
            .unwrap();
        let quiet = Filters {
            folder: Some("quiet".into()),
            ..Default::default()
        };
        let hits = semantic(&store, "p", &[1.0, 0.0], &quiet, 5, 0.2).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "quiet/t.md");
        assert!((hits[0].score - 0.8).abs() < 1e-6);
        // The similarity cutoff still applies at any `k`.
        assert!(
            semantic(&store, "p", &[1.0, 0.0], &quiet, 5, 0.9)
                .unwrap()
                .is_empty()
        );
        // Unfiltered, the nearest notes still come first and the limit holds.
        let all = semantic(&store, "p", &[1.0, 0.0], &Filters::default(), 5, 0.2).unwrap();
        assert_eq!(all.len(), 5);
        assert!(all.iter().all(|h| h.path.starts_with("busy/")));
    }

    #[test]
    fn fuse_ranks_notes_found_by_both_lists_first() {
        let fused = fuse(vec![hit("a", 1.0), hit("b", 1.0)], vec![hit("b", 0.5)], 10);
        assert_eq!(fused[0].path, "b");
        assert_eq!(fused.len(), 2);
    }
}
