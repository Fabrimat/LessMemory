//! The text normalizer of a `tokenizer.json`, for the node types static embedding
//! models actually ship with.
//!
//! SentencePiece-derived tokenizers (XLM-R, bge-m3, ...) normalize with a
//! `Precompiled` charsmap: a serialized double-array trie that maps input byte
//! sequences to replacement strings. It is not plain NFKC (it also folds
//! whitespace and drops control characters), so it is interpreted as-is rather
//! than approximated.

use anyhow::{Result, anyhow, bail};
use serde::Deserialize;
use unicode_segmentation::UnicodeSegmentation;

/// A normalizer node as serialized in `tokenizer.json`.
#[derive(Deserialize)]
#[serde(tag = "type")]
pub enum NormalizerSpec {
    Sequence {
        normalizers: Vec<NormalizerSpec>,
    },
    Precompiled {
        precompiled_charsmap: String,
    },
    Replace {
        pattern: PatternSpec,
        content: String,
    },
    Strip {
        strip_left: bool,
        strip_right: bool,
    },
    #[serde(other)]
    Unsupported,
}

#[derive(Deserialize)]
pub enum PatternSpec {
    String(String),
    Regex(String),
}

/// One step of a flattened normalizer pipeline.
enum Step {
    Charsmap(Charsmap),
    ReplaceText {
        from: String,
        to: String,
    },
    /// A regex replacement of the form `X+` or `X{n,}`: every run of at least
    /// `min` characters satisfying `class` becomes `to`.
    ReplaceRuns {
        class: CharClass,
        min: usize,
        to: String,
    },
    Strip {
        left: bool,
        right: bool,
    },
}

/// A character class of a regex pattern.
type CharClass = fn(char) -> bool;

/// The regex patterns this module reproduces, as (pattern, class, minimum run).
///
/// `tokenizers` compiles them with Oniguruma, whose `\s` on UTF-8 text is the
/// Unicode `White_Space` set (its `CR_Space` table), the same set as
/// [`char::is_whitespace`]. Any other pattern sends the model to the crate.
const KNOWN_PATTERNS: &[(&str, CharClass, usize)] = &[
    (r"\s+", char::is_whitespace, 1),
    (r" {2,}", is_space, 2),
    (r" +", is_space, 1),
];

fn is_space(c: char) -> bool {
    c == ' '
}

/// A normalizer pipeline, applied step by step in declaration order.
pub struct Normalizer {
    steps: Vec<Step>,
}

impl Normalizer {
    /// Build from the `normalizer` node, or `None` if it uses a node type this
    /// module does not implement (the caller then falls back to `tokenizers`).
    pub fn from_spec(spec: Option<NormalizerSpec>) -> Result<Option<Self>> {
        let mut steps = Vec::new();
        if let Some(spec) = spec
            && !flatten(spec, &mut steps)?
        {
            return Ok(None);
        }
        Ok(Some(Self { steps }))
    }

    pub fn apply(&self, text: &str) -> String {
        let mut text = text.to_owned();
        for step in &self.steps {
            text = match step {
                Step::Charsmap(map) => map.normalize(&text),
                Step::ReplaceText { from, to } => text.replace(from.as_str(), to),
                Step::ReplaceRuns { class, min, to } => replace_runs(&text, *class, *min, to),
                Step::Strip { left, right } => strip(&text, *left, *right).to_owned(),
            };
        }
        text
    }
}

/// Append the steps of `spec` to `steps`; `false` if any node is unsupported.
fn flatten(spec: NormalizerSpec, steps: &mut Vec<Step>) -> Result<bool> {
    match spec {
        NormalizerSpec::Sequence { normalizers } => {
            for inner in normalizers {
                if !flatten(inner, steps)? {
                    return Ok(false);
                }
            }
        }
        NormalizerSpec::Precompiled {
            precompiled_charsmap,
        } => {
            steps.push(Step::Charsmap(Charsmap::parse(&base64_decode(
                &precompiled_charsmap,
            )?)?));
        }
        // An empty pattern matches between every character; `tokenizers` and
        // `str::replace` disagree there, so leave it to the crate.
        NormalizerSpec::Replace {
            pattern: PatternSpec::String(from),
            ..
        } if from.is_empty() => {
            return Ok(false);
        }
        NormalizerSpec::Replace {
            pattern: PatternSpec::String(from),
            content,
        } => {
            steps.push(Step::ReplaceText { from, to: content });
        }
        // The crate inserts `content` literally (no group references), so a
        // known pattern is fully described by its character class and run length.
        NormalizerSpec::Replace {
            pattern: PatternSpec::Regex(pattern),
            content,
        } => {
            let Some(&(_, class, min)) = KNOWN_PATTERNS.iter().find(|(p, ..)| *p == pattern) else {
                return Ok(false);
            };
            steps.push(Step::ReplaceRuns {
                class,
                min,
                to: content,
            });
        }
        NormalizerSpec::Strip {
            strip_left,
            strip_right,
        } => {
            steps.push(Step::Strip {
                left: strip_left,
                right: strip_right,
            });
        }
        NormalizerSpec::Unsupported => return Ok(false),
    }
    Ok(true)
}

/// Replace every maximal run of at least `min` characters in `class` with `to`.
fn replace_runs(text: &str, class: CharClass, min: usize, to: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut run_start = None;
    let mut run_len = 0;
    let flush = |out: &mut String, start: usize, end: usize, len: usize| {
        out.push_str(if len >= min { to } else { &text[start..end] });
    };
    for (i, c) in text.char_indices() {
        if class(c) {
            run_start.get_or_insert(i);
            run_len += 1;
            continue;
        }
        if let Some(start) = run_start.take() {
            flush(&mut out, start, i, run_len);
            run_len = 0;
        }
        out.push(c);
    }
    if let Some(start) = run_start {
        flush(&mut out, start, text.len(), run_len);
    }
    out
}

fn strip(text: &str, left: bool, right: bool) -> &str {
    let text = if left { text.trim_start() } else { text };
    if right { text.trim_end() } else { text }
}

// --- Precompiled charsmap ---------------------------------------------------------

/// SentencePiece's precompiled normalization map.
///
/// Layout: `u32` trie size in bytes, the trie as little-endian `u32` units (a
/// Darts double array over input bytes), then a blob of NUL-terminated
/// replacement strings that trie values point into.
pub struct Charsmap {
    units: Vec<u32>,
    replacements: Box<str>,
}

impl Charsmap {
    pub fn parse(blob: &[u8]) -> Result<Self> {
        let header: [u8; 4] = blob
            .get(..4)
            .ok_or_else(|| anyhow!("charsmap too short"))?
            .try_into()?;
        let trie_len = u32::from_le_bytes(header) as usize;
        let Some(trie) = blob.get(4..4 + trie_len) else {
            bail!("charsmap trie out of bounds")
        };
        if trie.is_empty() || trie.len() % 4 != 0 {
            bail!("charsmap trie has a bad size");
        }
        let units = trie
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let replacements = std::str::from_utf8(&blob[4 + trie_len..])
            .map_err(|_| anyhow!("charsmap replacements are not UTF-8"))?
            .into();
        Ok(Self {
            units,
            replacements,
        })
    }

    /// Normalize like `tokenizers`' `Precompiled`: per extended grapheme, try a
    /// replacement for the whole grapheme when it is short, otherwise per char.
    /// The quirks (the 6-byte limit, whole-chunk replacement on a prefix hit)
    /// are SentencePiece's and are kept because the vocabulary was built with them.
    pub fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for grapheme in text.graphemes(true) {
            if grapheme.len() < 6
                && let Some(norm) = self.transform(grapheme)
            {
                out.push_str(norm);
                continue;
            }
            for (i, c) in grapheme.char_indices() {
                let part = &grapheme[i..i + c.len_utf8()];
                out.push_str(self.transform(part).unwrap_or(part));
            }
        }
        out
    }

    /// Replacement for `chunk`, chosen by the shortest trie key that prefixes it.
    fn transform(&self, chunk: &str) -> Option<&str> {
        let start = self.shortest_prefix_value(chunk.as_bytes())?;
        let tail = self.replacements.get(start..)?;
        Some(&tail[..tail.find('\0').unwrap_or(tail.len())])
    }

    /// Walk the double array along `key` and return the value of the first leaf hit.
    fn shortest_prefix_value(&self, key: &[u8]) -> Option<usize> {
        let unit = |pos: usize| self.units.get(pos).copied();
        let mut pos = offset(unit(0)?);
        for &byte in key.iter().take_while(|&&b| b != 0) {
            pos ^= byte as usize;
            let u = unit(pos)?;
            if label(u) != byte as u32 {
                return None;
            }
            pos ^= offset(u);
            if has_leaf(u) {
                return Some(value(unit(pos)?));
            }
        }
        None
    }
}

// Darts unit encoding: label in the low byte (bit 31 marks a value unit), a
// leaf flag in bit 8, and a child offset in the top bits, shifted by 8 more
// when bit 9 is set.
fn has_leaf(unit: u32) -> bool {
    (unit >> 8) & 1 == 1
}

fn value(unit: u32) -> usize {
    (unit & 0x7fff_ffff) as usize
}

fn label(unit: u32) -> u32 {
    unit & 0x8000_00ff
}

fn offset(unit: u32) -> usize {
    ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize
}

/// Standard base64 with optional padding, as `tokenizers` writes the charsmap.
fn base64_decode(text: &str) -> Result<Vec<u8>> {
    fn sextet(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    }
    let body = text.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    for chunk in body.chunks(4) {
        if chunk.len() == 1 {
            bail!("truncated base64");
        }
        let mut acc = 0u32;
        for &c in chunk {
            acc = acc << 6 | sextet(c).ok_or_else(|| anyhow!("invalid base64 byte {c:#x}"))?;
        }
        acc <<= 6 * (4 - chunk.len() as u32);
        out.extend_from_slice(&acc.to_be_bytes()[1..chunk.len()]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trips_all_padding_lengths() {
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("Zg==").unwrap(), b"f");
        assert_eq!(base64_decode("Zm8=").unwrap(), b"fo");
        assert_eq!(base64_decode("Zm9v").unwrap(), b"foo");
        assert_eq!(base64_decode("Zm9vYmE").unwrap(), b"fooba");
        assert!(base64_decode("Zm9v!").is_err());
    }

    #[test]
    fn pipeline_applies_steps_in_order() {
        let spec: NormalizerSpec = serde_json::from_str(
            r#"{"type":"Sequence","normalizers":[
                {"type":"Replace","pattern":{"String":"."},"content":" . "},
                {"type":"Replace","pattern":{"Regex":"\\s+"},"content":" "},
                {"type":"Strip","strip_left":true,"strip_right":true}]}"#,
        )
        .unwrap();
        let normalizer = Normalizer::from_spec(Some(spec)).unwrap().unwrap();
        assert_eq!(normalizer.apply("  a.b \t c.  "), "a . b c .");
    }

    #[test]
    fn unknown_nodes_are_reported_unsupported() {
        let spec: NormalizerSpec =
            serde_json::from_str(r#"{"type":"Sequence","normalizers":[{"type":"NFKC"}]}"#).unwrap();
        assert!(Normalizer::from_spec(Some(spec)).unwrap().is_none());
        let spec: NormalizerSpec = serde_json::from_str(
            r#"{"type":"Replace","pattern":{"Regex":"[a-z]+"},"content":"x"}"#,
        )
        .unwrap();
        assert!(Normalizer::from_spec(Some(spec)).unwrap().is_none());
    }

    /// Every known regex pattern, and Strip, against `tokenizers` (Oniguruma),
    /// with code points placed inside, around and in runs: all of them up to
    /// U+3100 (every whitespace character lies below), a sample above.
    #[test]
    fn known_patterns_match_tokenizers() {
        use tokenizers::normalizers::NormalizerWrapper;
        use tokenizers::{NormalizedString, Normalizer as _};

        for (pattern, ..) in KNOWN_PATTERNS {
            for strip in [false, true] {
                let mut nodes = vec![serde_json::json!(
                    {"type": "Replace", "pattern": {"Regex": pattern}, "content": "_$1"})];
                if strip {
                    nodes.push(serde_json::json!(
                        {"type": "Strip", "strip_left": true, "strip_right": true}));
                }
                let spec = serde_json::json!({"type": "Sequence", "normalizers": nodes});
                let theirs: NormalizerWrapper = serde_json::from_value(spec.clone()).unwrap();
                let ours = Normalizer::from_spec(Some(serde_json::from_value(spec).unwrap()))
                    .unwrap()
                    .unwrap();
                let mut text = String::new();
                let code_points = (0..0x3100).chain((0x3100..=0x10ffff).step_by(97));
                for c in code_points.filter_map(char::from_u32) {
                    text.clear();
                    for part in [&format!("{c}a{c}{c} b  {c}"), "  x\u{a0} \t"] {
                        text.push_str(part);
                    }
                    let mut normalized = NormalizedString::from(text.as_str());
                    theirs.normalize(&mut normalized).unwrap();
                    assert_eq!(ours.apply(&text), normalized.get(), "{pattern} {c:?}");
                }
            }
        }
    }
}
