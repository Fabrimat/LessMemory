//! A compact, ids-only Unigram tokenizer driven by `tokenizer.json`.
//!
//! `tokenizers::Tokenizer` keeps a large Unigram vocabulary as owned strings, hash
//! maps and a node-per-byte trie; for the 500k-piece bge-m3 vocabulary that is
//! hundreds of MB of heap. Encoding for a static embedding only needs token ids,
//! so this keeps just:
//!
//! - the pieces in an `fst` map (piece bytes -> id), a few MB,
//! - one `f64` score per id (the scores do not survive a round trip through
//!   `f32`, and Viterbi ties are common, so they are kept exact),
//! - the normalizer pipeline and the literal added tokens.
//!
//! The file is streamed: each piece is copied into one byte arena as the JSON
//! parser yields it, so neither the 10-20 MB file nor a string per piece is ever
//! held in memory.
//!
//! Segmentation follows `tokenizers`' Unigram exactly: candidates are visited by
//! start position and then by length, a later candidate wins only on a strictly
//! higher score, a character with no single-character piece scores
//! `min_score - 10` as unknown, and a run of unknown characters is fused and then
//! resolved as one piece, as bytes (under byte fallback) or as the unk id.

use std::fmt;
use std::io::Read;

use anyhow::{Context, Result, bail};
use fst::raw::Output;
use fst::{Map, MapBuilder};
use serde::Deserialize;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

use super::normalize::{Normalizer, NormalizerSpec};

/// `tokenizers`' `K_UNK_PENALTY`: an unknown character scores this much below
/// the lowest-scoring piece.
const UNK_PENALTY: f64 = 10.0;

// --- tokenizer.json schema (only the parts we read) -------------------------------

#[derive(Deserialize)]
struct TokenizerFile {
    #[serde(default)]
    added_tokens: Vec<AddedTokenSpec>,
    normalizer: Option<NormalizerSpec>,
    pre_tokenizer: Option<PreTokenizerSpec>,
    model: ModelSpec,
}

#[derive(Deserialize)]
struct AddedTokenSpec {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum PreTokenizerSpec {
    Metaspace {
        replacement: char,
        #[serde(default)]
        add_prefix_space: Option<bool>,
        #[serde(default)]
        prepend_scheme: Option<String>,
        #[serde(default)]
        split: Option<bool>,
    },
    #[serde(other)]
    Unsupported,
}

#[derive(Deserialize)]
struct ModelSpec {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_id: Option<usize>,
    #[serde(default)]
    byte_fallback: bool,
    vocab: Vocab,
}

/// A Unigram vocabulary is a list of `[piece, score]`; other models use a map,
/// which is skipped without buffering so their files still parse cheaply.
enum Vocab {
    Unigram(VocabData),
    Other,
}

/// All pieces back to back in one arena, piece `i` ending at `ends[i]`.
#[derive(Default)]
struct VocabData {
    bytes: Vec<u8>,
    ends: Vec<u32>,
    scores: Vec<f64>,
}

impl VocabData {
    fn len(&self) -> usize {
        self.ends.len()
    }

    fn piece(&self, id: usize) -> &[u8] {
        let start = id.checked_sub(1).map_or(0, |prev| self.ends[prev] as usize);
        &self.bytes[start..self.ends[id] as usize]
    }
}

impl<'de> Deserialize<'de> for Vocab {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct VocabVisitor;
        impl<'de> Visitor<'de> for VocabVisitor {
            type Value = Vocab;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a vocabulary list or map")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut data = VocabData::default();
                while seq.next_element_seed(EntrySeed(&mut data))?.is_some() {}
                data.bytes.shrink_to_fit();
                data.ends.shrink_to_fit();
                data.scores.shrink_to_fit();
                Ok(Vocab::Unigram(data))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(Vocab::Other)
            }
        }
        deserializer.deserialize_any(VocabVisitor)
    }
}

/// One `[piece, score]` entry, appended to the arena as it is parsed.
struct EntrySeed<'v>(&'v mut VocabData);

impl<'de> DeserializeSeed<'de> for EntrySeed<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for EntrySeed<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a [piece, score] pair")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let data = self.0;
        if seq.next_element_seed(PieceSeed(&mut data.bytes))?.is_none() {
            return Err(de::Error::invalid_length(0, &"a [piece, score] pair"));
        }
        let Some(score) = seq.next_element::<f64>()? else {
            return Err(de::Error::invalid_length(1, &"a [piece, score] pair"));
        };
        let end = u32::try_from(data.bytes.len())
            .map_err(|_| de::Error::custom("vocabulary larger than 4 GiB"))?;
        data.ends.push(end);
        data.scores.push(score);
        Ok(())
    }
}

/// A piece string, copied into the arena without an intermediate allocation.
struct PieceSeed<'b>(&'b mut Vec<u8>);

impl<'de> DeserializeSeed<'de> for PieceSeed<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for PieceSeed<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a piece string")
    }
    fn visit_str<E: de::Error>(self, piece: &str) -> Result<(), E> {
        self.0.extend_from_slice(piece.as_bytes());
        Ok(())
    }
}

// --- Tokenizer --------------------------------------------------------------------

/// How Metaspace adds the leading `▁` to a pre-token.
#[derive(Clone, Copy, PartialEq)]
enum Prepend {
    Always,
    /// Only on the pre-token that starts the input.
    First,
    Never,
}

struct Metaspace {
    replacement: char,
    prepend: Prepend,
    split: bool,
}

pub struct Unigram {
    pieces: Map<Vec<u8>>,
    scores: Vec<f64>,
    unk_id: u32,
    unk_score: f64,
    byte_fallback: bool,
    /// Token id of each `<0xXX>` byte piece, if the vocabulary has it.
    byte_ids: [Option<u32>; 256],
    /// Added tokens matched verbatim in the raw input, as (content, id).
    added: Vec<(String, u32)>,
    normalizer: Normalizer,
    metaspace: Option<Metaspace>,
    /// Median byte length of the vocabulary pieces; model2vec truncates the raw
    /// input to `max_length` times this many characters before tokenizing.
    pub median_piece_len: usize,
    /// One past the largest id this tokenizer can emit.
    pub id_bound: usize,
}

impl Unigram {
    /// Build from a `tokenizer.json` stream. `Ok(None)` means the file is valid
    /// but describes a pipeline this tokenizer does not reproduce.
    pub fn from_reader(reader: impl Read) -> Result<Option<Self>> {
        let file: TokenizerFile =
            serde_json::from_reader(reader).context("parsing tokenizer.json")?;
        let (Some("Unigram"), Vocab::Unigram(vocab)) =
            (file.model.kind.as_deref(), file.model.vocab)
        else {
            return Ok(None);
        };
        // Without an unk id `tokenizers` fails on unknown characters instead of
        // emitting a token, which cannot be mirrored here.
        let Some(unk_id) = file.model.unk_id else {
            return Ok(None);
        };
        let Some(normalizer) = Normalizer::from_spec(file.normalizer)? else {
            return Ok(None);
        };
        let metaspace = match file.pre_tokenizer {
            None => None,
            Some(spec) => match metaspace_from_spec(spec) {
                Some(m) => Some(m),
                None => return Ok(None),
            },
        };
        // Added tokens matched after normalization, or with whitespace handling,
        // need more of `tokenizers`' machinery than this reproduces.
        if file
            .added_tokens
            .iter()
            .any(|t| t.normalized || t.lstrip || t.rstrip || t.single_word)
        {
            return Ok(None);
        }
        if unk_id >= vocab.len() {
            bail!("unk_id {unk_id} is outside the vocabulary");
        }
        if std::str::from_utf8(&vocab.bytes).is_err() {
            bail!("vocabulary is not UTF-8");
        }

        let (pieces, median_piece_len) = build_piece_map(&vocab)?;
        let VocabData { scores, .. } = vocab;
        let min_score = scores.iter().copied().fold(f64::INFINITY, f64::min);

        let mut byte_ids = [None; 256];
        for (byte, slot) in byte_ids.iter_mut().enumerate() {
            *slot = pieces.get(format!("<0x{byte:02X}>")).map(|id| id as u32);
        }
        let added: Vec<(String, u32)> = file
            .added_tokens
            .into_iter()
            .filter(|t| !t.content.is_empty())
            .map(|t| (t.content, t.id))
            .collect();
        let id_bound = added
            .iter()
            .map(|&(_, id)| id as usize + 1)
            .fold(scores.len(), usize::max);

        Ok(Some(Self {
            pieces,
            unk_id: unk_id as u32,
            unk_score: min_score - UNK_PENALTY,
            scores,
            byte_fallback: file.model.byte_fallback,
            byte_ids,
            added,
            normalizer,
            metaspace,
            median_piece_len,
            id_bound,
        }))
    }

    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    /// Token ids of `text` without special tokens, as
    /// `Tokenizer::encode_fast(text, false).get_ids()` would give them.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut best = Vec::new();
        for segment in self.split_added(text) {
            match segment {
                Segment::Added(id) => ids.push(id),
                Segment::Text { text, at_start } => {
                    let normalized = self.normalizer.apply(text);
                    self.pre_tokenize(normalized, at_start, |piece| {
                        self.viterbi(piece, &mut best, &mut ids)
                    });
                }
            }
        }
        ids
    }

    /// Split raw input around added tokens (leftmost, then longest match).
    fn split_added<'t>(&self, text: &'t str) -> Vec<Segment<'t>> {
        let mut segments = Vec::new();
        let (mut pos, mut text_start) = (0, 0);
        while pos < text.len() {
            let rest = &text[pos..];
            let hit = self
                .added
                .iter()
                .filter(|(content, _)| rest.starts_with(content.as_str()))
                .max_by_key(|(c, _)| c.len());
            match hit {
                Some((content, id)) => {
                    if text_start < pos {
                        segments.push(Segment::Text {
                            text: &text[text_start..pos],
                            at_start: text_start == 0,
                        });
                    }
                    segments.push(Segment::Added(*id));
                    pos += content.len();
                    text_start = pos;
                }
                None => pos += rest.chars().next().map_or(1, char::len_utf8),
            }
        }
        if text_start < text.len() {
            segments.push(Segment::Text {
                text: &text[text_start..],
                at_start: text_start == 0,
            });
        }
        segments
    }

    /// Metaspace: spaces become the replacement character, a leading one is
    /// added per the prepend scheme, and with `split` the text breaks before
    /// every replacement character. Empty pre-tokens are dropped, as in the crate.
    fn pre_tokenize(&self, normalized: String, at_start: bool, mut emit: impl FnMut(&str)) {
        let Some(meta) = &self.metaspace else {
            if !normalized.is_empty() {
                emit(&normalized);
            }
            return;
        };
        if normalized.is_empty() {
            return;
        }
        let mut text = normalized.replace(' ', meta.replacement.encode_utf8(&mut [0; 4]));
        let prepend = match meta.prepend {
            Prepend::Always => true,
            Prepend::First => at_start,
            Prepend::Never => false,
        };
        if prepend && !text.starts_with(meta.replacement) {
            text.insert(0, meta.replacement);
        }
        if !meta.split {
            emit(&text);
            return;
        }
        let mut start = 0;
        for (i, _) in text.match_indices(meta.replacement) {
            if i > start {
                emit(&text[start..i]);
            }
            start = i;
        }
        if start < text.len() {
            emit(&text[start..]);
        }
    }

    /// Append the ids of one pre-token, by best-path (Viterbi) segmentation.
    fn viterbi(&self, text: &str, best: &mut Vec<Option<BestPath>>, out: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let size = bytes.len();
        if size == 0 {
            return;
        }
        best.clear();
        best.resize(size + 1, None);
        let fst = self.pieces.as_fst();

        let mut starts_at = 0;
        while starts_at < size {
            let score_here = best[starts_at].map_or(0.0, |p| p.score);
            let char_len = utf8_len(bytes[starts_at]);
            let mut has_single_char_piece = false;
            // Every piece starting here, shortest first.
            let (mut node, mut output) = (fst.root(), Output::zero());
            for (end, &byte) in bytes.iter().enumerate().skip(starts_at) {
                let Some(i) = node.find_input(byte) else {
                    break;
                };
                let transition = node.transition(i);
                output = output.cat(transition.out);
                node = fst.node(transition.addr);
                if node.is_final() {
                    let id = output.cat(node.final_output()).value() as u32;
                    let len = end + 1 - starts_at;
                    relax(
                        &mut best[end + 1],
                        self.scores[id as usize] + score_here,
                        starts_at,
                        id,
                    );
                    has_single_char_piece |= len == char_len;
                }
            }
            if !has_single_char_piece {
                relax(
                    &mut best[starts_at + char_len],
                    self.unk_score + score_here,
                    starts_at,
                    self.unk_id,
                );
            }
            starts_at += char_len;
        }

        // Walk back from the end, fusing runs of unknown characters; ids come
        // out in reverse and the new tail of `out` is flipped at the end.
        let mark = out.len();
        let mut ends_at = size;
        let mut unk_run_end = None;
        while ends_at > 0 {
            let path = best[ends_at].expect("every char boundary is reachable");
            if path.token_id == self.unk_id {
                unk_run_end.get_or_insert(ends_at);
            } else {
                if let Some(run_end) = unk_run_end.take() {
                    self.push_unknown_rev(&text[ends_at..run_end], out);
                }
                out.push(path.token_id);
            }
            ends_at = path.starts_at;
        }
        if let Some(run_end) = unk_run_end {
            self.push_unknown_rev(&text[..run_end], out);
        }
        out[mark..].reverse();
    }

    /// Ids of a fused unknown run, reversed: the piece it spells if any, else its
    /// bytes under byte fallback, else the unk id.
    fn push_unknown_rev(&self, run: &str, out: &mut Vec<u32>) {
        if let Some(id) = self.pieces.get(run) {
            out.push(id as u32);
            return;
        }
        if self.byte_fallback {
            let bytes: Option<Vec<u32>> = run
                .bytes()
                .rev()
                .map(|b| self.byte_ids[b as usize])
                .collect();
            if let Some(bytes) = bytes {
                out.extend(bytes);
                return;
            }
        }
        out.push(self.unk_id);
    }
}

enum Segment<'t> {
    Added(u32),
    Text { text: &'t str, at_start: bool },
}

#[derive(Clone, Copy)]
struct BestPath {
    score: f64,
    starts_at: usize,
    token_id: u32,
}

/// Take the candidate if the slot is empty or it scores strictly higher, which
/// is what makes ties resolve exactly as in `tokenizers`.
fn relax(slot: &mut Option<BestPath>, score: f64, starts_at: usize, token_id: u32) {
    if slot.is_none_or(|p| score > p.score) {
        *slot = Some(BestPath {
            score,
            starts_at,
            token_id,
        });
    }
}

/// Metaspace settings as `tokenizers` reads them, including the legacy
/// `add_prefix_space: false`, which means `never` (and contradicts any other
/// declared scheme, a file the crate rejects).
fn metaspace_from_spec(spec: PreTokenizerSpec) -> Option<Metaspace> {
    let PreTokenizerSpec::Metaspace {
        replacement,
        add_prefix_space,
        prepend_scheme,
        split,
    } = spec
    else {
        return None;
    };
    let mut prepend = match prepend_scheme.as_deref() {
        None | Some("always") => Prepend::Always,
        Some("first") => Prepend::First,
        Some("never") => Prepend::Never,
        Some(_) => return None,
    };
    if add_prefix_space == Some(false) {
        if prepend_scheme.is_some() && prepend != Prepend::Never {
            return None;
        }
        prepend = Prepend::Never;
    }
    Some(Metaspace {
        replacement,
        prepend,
        split: split.unwrap_or(true),
    })
}

/// The piece -> id map and the median piece length in bytes.
///
/// A piece listed twice resolves to its last id, as in `tokenizers`' own
/// piece-to-id map; the median is taken over the distinct pieces for the same
/// reason (model2vec computes it from that map).
fn build_piece_map(vocab: &VocabData) -> Result<(Map<Vec<u8>>, usize)> {
    let mut order: Vec<u32> = (0..vocab.len() as u32).collect();
    // Stable sort keeps duplicates in id order, so the last of each run wins.
    order.sort_by(|&a, &b| vocab.piece(a as usize).cmp(vocab.piece(b as usize)));
    let mut builder = MapBuilder::memory();
    // Piece lengths are small; a histogram finds the median without a sort.
    let mut lens: Vec<u32> = Vec::new();
    let mut distinct = 0usize;
    for (i, &id) in order.iter().enumerate() {
        let piece = vocab.piece(id as usize);
        let next_is_same = order
            .get(i + 1)
            .is_some_and(|&n| vocab.piece(n as usize) == piece);
        if next_is_same {
            continue;
        }
        builder.insert(piece, u64::from(id))?;
        if lens.len() <= piece.len() {
            lens.resize(piece.len() + 1, 0);
        }
        lens[piece.len()] += 1;
        distinct += 1;
    }
    drop(order);
    // The element at index `distinct / 2` of the sorted lengths.
    let mut seen = 0usize;
    let median = lens
        .iter()
        .position(|&n| {
            seen += n as usize;
            seen > distinct / 2
        })
        .unwrap_or(1);
    Ok((builder.into_map(), median))
}

/// Length of the UTF-8 sequence that starts with `lead`.
fn utf8_len(lead: u8) -> usize {
    match lead {
        0x00..=0x7f => 1,
        0x80..=0xdf => 2,
        0xe0..=0xef => 3,
        _ => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A small bge-m3-shaped tokenizer: Metaspace without split, two literal
    /// added tokens and a vocabulary with tied scores and gaps.
    fn small(byte_fallback: bool, split: bool) -> (Unigram, tokenizers::Tokenizer) {
        let mut vocab = vec![json!(["[PAD]", -10.0]), json!(["[UNK]", -10.0])];
        for (piece, score) in [
            ("▁", -3.0),
            ("a", -2.0),
            ("b", -2.0),
            ("c", -2.5),
            ("▁a", -2.0),
            ("ab", -3.0),
            ("▁ab", -4.0),
            ("bc", -4.5),
            ("abc", -6.0),
            ("é", -5.0),
            (".", -1.0),
            ("▁ciao", -3.0),
            ("▁mondo", -3.0),
            ("ciao", -4.0),
            ("o", -2.0),
            ("i", -2.0),
            ("m", -2.0),
            ("n", -2.0),
            ("d", -2.0),
            ("▁c", -2.0),
            ("x", -2.0),
            ("▁x", -2.0),
            ("ab", -1.0),
            ("\"q\\", -2.0),
        ] {
            vocab.push(json!([piece, score]));
        }
        if byte_fallback {
            for byte in 0..=255u8 {
                vocab.push(json!([format!("<0x{byte:02X}>"), -20.0]));
            }
        }
        let added = |id: usize, content: &str| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        };
        let spec = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [added(0, "[PAD]"), added(1, "[UNK]")],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Replace", "pattern": {"String": "."}, "content": " . "},
                {"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "},
                {"type": "Strip", "strip_left": true, "strip_right": true}]},
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": split},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "Unigram", "unk_id": 1, "vocab": vocab, "byte_fallback": byte_fallback},
        })
        .to_string();
        let ours = Unigram::from_reader(spec.as_bytes())
            .unwrap()
            .expect("supported pipeline");
        let crate_tok: tokenizers::Tokenizer = spec.parse().unwrap();
        (ours, crate_tok)
    }

    const TEXTS: &[&str] = &[
        "",
        " ",
        "a",
        "abc",
        "ab ab abc",
        "ciao mondo.",
        "  ciao   mondo  ",
        "zzz",
        "aZb",
        "a[UNK]b",
        "[PAD][UNK]",
        "x [PAD] y",
        "é é è",
        "ab.bc..c",
        "日本 abc",
        "ciaociao",
        "\"q\\ a\"q\\b",
    ];

    #[test]
    fn matches_tokenizers_crate() {
        for (byte_fallback, split) in [(false, false), (true, false), (false, true), (true, true)] {
            let (ours, theirs) = small(byte_fallback, split);
            for text in TEXTS {
                let want = theirs.encode_fast(*text, false).unwrap().get_ids().to_vec();
                assert_eq!(
                    ours.encode(text),
                    want,
                    "{text:?} byte_fallback={byte_fallback} split={split}"
                );
            }
        }
    }

    #[test]
    fn duplicate_piece_resolves_to_last_id() {
        let (ours, _) = small(false, false);
        assert_eq!(ours.pieces.get("ab"), Some(24));
    }

    #[test]
    fn escaped_pieces_are_unescaped() {
        let (ours, _) = small(false, false);
        assert_eq!(ours.pieces.get("\"q\\"), Some(25));
    }

    #[test]
    fn median_matches_tokenizers_vocab() {
        for byte_fallback in [false, true] {
            let (ours, theirs) = small(byte_fallback, false);
            let mut lens: Vec<usize> = theirs.get_vocab(false).keys().map(String::len).collect();
            lens.sort_unstable();
            assert_eq!(ours.median_piece_len, lens[lens.len() / 2]);
        }
    }

    #[test]
    fn legacy_add_prefix_space_false_means_never() {
        let spec: PreTokenizerSpec = serde_json::from_value(
            json!({"type": "Metaspace", "replacement": "▁", "add_prefix_space": false}),
        )
        .unwrap();
        assert!(metaspace_from_spec(spec).is_some_and(|m| m.prepend == Prepend::Never));
        let spec: PreTokenizerSpec = serde_json::from_value(json!({"type": "Metaspace",
            "replacement": "▁", "add_prefix_space": false, "prepend_scheme": "always"}))
        .unwrap();
        assert!(metaspace_from_spec(spec).is_none());
    }

    #[test]
    fn other_models_are_not_supported() {
        let wordpiece = json!({"added_tokens": [], "normalizer": null, "pre_tokenizer": null,
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "a": 1}}});
        assert!(
            Unigram::from_reader(wordpiece.to_string().as_bytes())
                .unwrap()
                .is_none()
        );
    }
}
