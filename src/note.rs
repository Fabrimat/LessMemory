//! Markdown note parsing.
//!
//! A note is a Markdown file with optional YAML frontmatter. Beyond plain text we
//! extract three kinds of structure, all from ordinary Markdown syntax:
//!
//! * facts: list items that start with a bracketed category, `- [decision] ...`
//! * links: list items of the form `- kind [[Target]]`, plus any `[[Target]]` in prose
//! * chunks: heading-delimited sections, used as the unit of search
//!
//! Parsing never fails on content: malformed frontmatter is treated as body text so a
//! hand-edited file always stays searchable.

use std::collections::BTreeMap;

use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub struct Note {
    pub title: String,
    pub kind: String,
    pub tags: Vec<String>,
    pub permalink: String,
    /// Frontmatter keys other than title/type/tags/permalink.
    pub meta: BTreeMap<String, Value>,
    /// Everything after the frontmatter.
    pub body: String,
    pub facts: Vec<Fact>,
    pub links: Vec<Link>,
    pub chunks: Vec<Chunk>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fact {
    pub category: String,
    pub text: String,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub kind: String,
    pub target: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub heading: String,
    pub text: String,
}

/// Upper bound for one search chunk. Long sections are split on paragraph breaks so
/// that both BM25 and embeddings score focused passages instead of whole files.
const CHUNK_CHARS: usize = 1200;

pub fn parse(source: &str, file_stem: &str) -> Note {
    let (front, body) = split_frontmatter(source);
    let mut meta: BTreeMap<String, Value> = front
        .and_then(|f| serde_yaml_ng::from_str::<serde_yaml_ng::Value>(f).ok())
        .and_then(|y| serde_json::to_value(y).ok())
        .and_then(|v| match v {
            Value::Object(map) => Some(map.into_iter().collect()),
            _ => None,
        })
        .unwrap_or_default();

    let title = take_string(&mut meta, "title")
        .or_else(|| first_h1(body))
        .unwrap_or_else(|| file_stem.to_string());
    let kind = take_string(&mut meta, "type").unwrap_or_else(|| "note".to_string());
    let tags = meta.remove("tags").map(tag_list).unwrap_or_default();
    let permalink = take_string(&mut meta, "permalink")
        .map(|p| slugify_path(&p))
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| slugify(&title));

    let (facts, links) = extract_structure(body);
    let chunks = chunk(body);
    Note {
        title,
        kind,
        tags,
        permalink,
        meta,
        body: body.to_string(),
        facts,
        links,
        chunks,
    }
}

/// Render a new note file. Only used for notes this program creates; existing files
/// are edited textually so user formatting is preserved byte for byte.
pub fn render(title: &str, kind: &str, tags: &[String], body: &str) -> String {
    let mut front = serde_yaml_ng::Mapping::new();
    front.insert("title".into(), title.into());
    front.insert("type".into(), kind.into());
    if !tags.is_empty() {
        front.insert(
            "tags".into(),
            serde_yaml_ng::Value::Sequence(tags.iter().map(|t| t.as_str().into()).collect()),
        );
    }
    let yaml = serde_yaml_ng::to_string(&front).unwrap_or_default();
    let body = body.trim_start_matches('\n');
    let mut out = format!("---\n{yaml}---\n\n");
    if !body.trim_start().starts_with("# ") {
        out.push_str(&format!("# {title}\n\n"));
    }
    out.push_str(body);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

pub fn split_frontmatter(source: &str) -> (Option<&str>, &str) {
    let src = source.strip_prefix('\u{feff}').unwrap_or(source);
    let Some(rest) = src
        .strip_prefix("---\n")
        .or_else(|| src.strip_prefix("---\r\n"))
    else {
        return (None, src);
    };
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        if line.trim_end() == "---" {
            let body = &rest[offset + line.len()..];
            return (Some(&rest[..offset]), body);
        }
        offset += line.len();
    }
    (None, src)
}

fn take_string(meta: &mut BTreeMap<String, Value>, key: &str) -> Option<String> {
    match meta.remove(key)? {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn tag_list(value: Value) -> Vec<String> {
    let raw: Vec<String> = match value {
        Value::Array(items) => items
            .into_iter()
            .filter_map(|v| match v {
                Value::String(s) => Some(s),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
            .collect(),
        Value::String(s) => s.split(',').map(str::to_string).collect(),
        _ => Vec::new(),
    };
    raw.into_iter()
        .map(|t| t.trim().trim_start_matches('#').to_string())
        .filter(|t| !t.is_empty())
        .collect()
}

/// The first `# ` heading outside fenced code: a shell or Python comment in a
/// code block is not a title.
fn first_h1(body: &str) -> Option<String> {
    let mut in_code = false;
    body.lines()
        .find_map(|l| {
            let t = l.trim_start();
            if t.starts_with("```") || t.starts_with("~~~") {
                in_code = !in_code;
                return None;
            }
            if in_code { None } else { l.strip_prefix("# ") }
        })
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

fn extract_structure(body: &str) -> (Vec<Fact>, Vec<Link>) {
    let mut facts = Vec::new();
    let mut links = Vec::new();
    let mut in_code = false;
    for line in body.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            continue;
        }
        let item = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "));
        match item {
            Some(item) => {
                if let Some(fact) = parse_fact(item) {
                    facts.push(fact);
                    // Wiki links inside a fact still connect notes.
                    links.extend(inline_links(item, "links_to"));
                } else if let Some(link) = parse_list_link(item) {
                    let extra = item.find("]]").map(|i| &item[i + 2..]).unwrap_or("");
                    links.push(link);
                    links.extend(inline_links(extra, "links_to"));
                } else {
                    links.extend(inline_links(item, "links_to"));
                }
            }
            None => links.extend(inline_links(line, "links_to")),
        }
    }
    // Keep the first occurrence of each (kind, target), wherever repeats appear.
    let mut seen = std::collections::HashSet::new();
    links.retain(|l| seen.insert((l.kind.clone(), l.target.clone())));
    (facts, links)
}

/// `[category] text #tag (context)`; task checkboxes and Markdown links are not facts.
fn parse_fact(item: &str) -> Option<Fact> {
    let rest = item.strip_prefix('[')?;
    if rest.starts_with('[') {
        return None;
    }
    let close = rest.find(']')?;
    let category = rest[..close].trim();
    if category.is_empty() || matches!(category, "x" | "X" | "-") || category.contains(['(', ')']) {
        return None;
    }
    let text = rest[close + 1..].trim();
    if text.starts_with('(') || text.is_empty() {
        return None;
    }
    let tags = text
        .split_whitespace()
        .filter_map(|w| w.strip_prefix('#'))
        .map(|t| t.trim_end_matches([',', '.', ';']).to_string())
        .filter(|t| !t.is_empty())
        .collect();
    Some(Fact {
        category: category.to_string(),
        text: text.to_string(),
        tags,
    })
}

/// `kind [[Target]]` or a bare `[[Target]]` at the start of a list item.
fn parse_list_link(item: &str) -> Option<Link> {
    let open = item.find("[[")?;
    let before = item[..open].trim();
    if before.contains(char::is_whitespace) && !before.is_empty() {
        return None; // prose that happens to contain a link
    }
    let after = &item[open + 2..];
    let close = after.find("]]")?;
    let target = clean_target(&after[..close])?;
    let kind = if before.is_empty() {
        "relates_to"
    } else {
        before
    };
    Some(Link {
        kind: kind.to_string(),
        target,
    })
}

fn inline_links(text: &str, kind: &str) -> Vec<Link> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find("[[") {
        let after = &rest[open + 2..];
        let Some(close) = after.find("]]") else { break };
        if let Some(target) = clean_target(&after[..close]) {
            out.push(Link {
                kind: kind.to_string(),
                target,
            });
        }
        rest = &after[close + 2..];
    }
    out
}

/// Strip an Obsidian-style alias (`[[Target|shown]]`) or heading (`[[Target#h]]`).
fn clean_target(raw: &str) -> Option<String> {
    let t = raw.split(['|', '#']).next().unwrap_or("").trim();
    (!t.is_empty()).then(|| t.to_string())
}

fn chunk(body: &str) -> Vec<Chunk> {
    let mut sections: Vec<(String, String)> = vec![(String::new(), String::new())];
    let mut in_code = false;
    for line in body.lines() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_code = !in_code;
        }
        if !in_code && t.starts_with('#') {
            let heading = t.trim_start_matches('#');
            if heading.starts_with(' ') {
                sections.push((heading.trim().to_string(), String::new()));
                continue;
            }
        }
        let current = &mut sections.last_mut().expect("never empty").1;
        current.push_str(line);
        current.push('\n');
    }

    let mut chunks = Vec::new();
    for (heading, text) in sections {
        let text = text.trim();
        if text.is_empty() && heading.is_empty() {
            continue;
        }
        if text.chars().count() <= CHUNK_CHARS {
            chunks.push(Chunk {
                heading,
                text: text.to_string(),
            });
            continue;
        }
        let mut buf = String::new();
        for para in text.split("\n\n") {
            if !buf.is_empty() && buf.chars().count() + para.chars().count() > CHUNK_CHARS {
                chunks.push(Chunk {
                    heading: heading.clone(),
                    text: std::mem::take(&mut buf),
                });
            }
            if !buf.is_empty() {
                buf.push_str("\n\n");
            }
            buf.push_str(para);
        }
        if !buf.trim().is_empty() {
            chunks.push(Chunk {
                heading: heading.clone(),
                text: buf,
            });
        }
    }
    chunks
}

/// Lowercase ASCII-ish slug: letters and digits kept (accents folded), rest -> '-'.
pub fn slugify(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut dash = false;
    for c in text.chars().flat_map(fold_accent) {
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    out.trim_end_matches('-').to_string()
}

/// Slugify each `/`-separated segment, keeping the hierarchy.
pub fn slugify_path(text: &str) -> String {
    text.split('/')
        .map(slugify)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("/")
}

fn fold_accent(c: char) -> Vec<char> {
    let folded = match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'A',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'È' | 'É' | 'Ê' | 'Ë' => 'E',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'Ì' | 'Í' | 'Î' | 'Ï' => 'I',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => 'O',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'Ù' | 'Ú' | 'Û' | 'Ü' => 'U',
        'ñ' => 'n',
        'Ñ' => 'N',
        'ç' => 'c',
        'Ç' => 'C',
        'ß' => return vec!['s', 's'],
        other => other,
    };
    vec![folded]
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "---\ntitle: Deploy Checklist\ntype: guide\ntags: [ops, release]\nowner: alice\n---\n\n# Deploy Checklist\n\nSee [[Rollback Plan]] before starting.\n\n## Facts\n- [rule] Never deploy on Friday #ops\n- [ ] not a fact\n- [link](http://x) not a fact\n\n## Links\n- depends_on [[CI Pipeline]]\n- [[Monitoring]]\n";

    #[test]
    fn parses_frontmatter_and_structure() {
        let n = parse(SAMPLE, "deploy");
        assert_eq!(n.title, "Deploy Checklist");
        assert_eq!(n.kind, "guide");
        assert_eq!(n.tags, vec!["ops", "release"]);
        assert_eq!(n.permalink, "deploy-checklist");
        assert_eq!(n.meta.get("owner"), Some(&Value::String("alice".into())));
        assert_eq!(n.facts.len(), 1);
        assert_eq!(n.facts[0].category, "rule");
        assert_eq!(n.facts[0].tags, vec!["ops"]);
        let kinds: Vec<_> = n
            .links
            .iter()
            .map(|l| (l.kind.as_str(), l.target.as_str()))
            .collect();
        assert_eq!(
            kinds,
            vec![
                ("links_to", "Rollback Plan"),
                ("depends_on", "CI Pipeline"),
                ("relates_to", "Monitoring")
            ]
        );
        let headings: Vec<_> = n.chunks.iter().map(|c| c.heading.as_str()).collect();
        assert_eq!(headings, vec!["Deploy Checklist", "Facts", "Links"]);
    }

    #[test]
    fn falls_back_without_frontmatter() {
        let n = parse("Just text with [[A|alias]] and [[B#section]].\n", "my file");
        assert_eq!(n.title, "my file");
        assert_eq!(n.permalink, "my-file");
        assert_eq!(n.links.len(), 2);
        assert_eq!(n.links[1].target, "B");
    }

    #[test]
    fn title_skips_code_and_links_are_unique() {
        let n = parse(
            "```sh\n# not a title\n```\n\n# Real\n\nSee [[A]].\n\nAgain [[A]] and [[B]].\n- [[A]]\n",
            "f",
        );
        assert_eq!(n.title, "Real");
        let links: Vec<_> = n
            .links
            .iter()
            .map(|l| (l.kind.as_str(), l.target.as_str()))
            .collect();
        assert_eq!(
            links,
            [("links_to", "A"), ("links_to", "B"), ("relates_to", "A")]
        );
    }

    #[test]
    fn broken_frontmatter_is_body() {
        let n = parse("---\ntitle: [unclosed\n---\nbody\n", "x");
        assert_eq!(n.title, "x");
    }

    #[test]
    fn slugs_fold_accents() {
        assert_eq!(slugify("Perché è così? Ünïcode!"), "perche-e-cosi-unicode");
        assert_eq!(
            slugify_path("Area/Sotto Cartella/Nota"),
            "area/sotto-cartella/nota"
        );
    }

    #[test]
    fn long_sections_are_split() {
        let para = "word ".repeat(150);
        let body = format!("## Big\n\n{para}\n\n{para}\n\n{para}\n");
        let n = parse(&body, "big");
        assert!(n.chunks.len() >= 2);
        assert!(n.chunks.iter().all(|c| c.heading == "Big"));
    }

    #[test]
    fn render_round_trips() {
        let text = render("Hello", "note", &["a".into()], "Some body");
        let n = parse(&text, "hello");
        assert_eq!(n.title, "Hello");
        assert_eq!(n.tags, vec!["a"]);
        assert!(n.body.contains("# Hello"));
    }
}
