//! Parity of the worker's encoders with model2vec-rs on real models.
//!
//! These tests need `minishlab/potion-multilingual-128M` and
//! `minishlab/potion-base-8M` in the local Hugging Face cache. They never
//! download anything: a model that is not cached is reported and skipped. The
//! references load whole tables into memory (about 3.5 GB in total when the
//! tests run in parallel; add `--test-threads=1` to halve that), so they are
//! opt-in:
//!
//!     cargo test --release parity -- --ignored --nocapture

use std::path::PathBuf;

use model2vec_rs::model::StaticModel;

use super::mapped::{self, Encoder, LeanModel};

const MULTILINGUAL: &str = "minishlab/potion-multilingual-128M";
const BASE: &str = "minishlab/potion-base-8M";

/// Snapshot directory of a cached model, or `None` (with a note) if any of its
/// files is missing.
fn cached(model: &str) -> Option<PathBuf> {
    let repo = hf_hub::Cache::from_env().model(model.to_string());
    let mut dir = None;
    for file in ["config.json", "tokenizer.json", "model.safetensors"] {
        let Some(path) = repo.get(file) else {
            eprintln!("skipped: {model} is not in the local Hugging Face cache");
            return None;
        };
        dir = path.parent().map(PathBuf::from);
    }
    dir
}

fn sentences() -> Vec<String> {
    let mut texts: Vec<String> = [
        "",
        "   ",
        "ciao mondo",
        "una frase di prova più lunga",
        "Perché la città è così affollata? Andiamo là, però non subito.",
        "L'università degli studi di Milano ha aperto un nuovo corso.",
        "Questo è un test: numeri 3,14 e 2.718, data 29/11/2026.",
        "The quick brown fox jumps over the lazy dog.",
        "It's 3:45 p.m.; the price is $1,299.99 (incl. 21% VAT).",
        "Semantic search over Markdown notes, with full-text fallback.",
        "Don't panic!!! Why?? Because... reasons.",
        "Größere Äpfel schmecken süßer als kleinere, sagt Jürgen.",
        "Die Straße ist nass; Fußgänger müssen aufpassen.",
        "Donaudampfschifffahrtsgesellschaftskapitän",
        "Les élèves ont étudié l'histoire de la Révolution française.",
        "Où est la bibliothèque ? À côté de l'hôpital, près du château.",
        "Ça va très bien, merci beaucoup !",
        "fn parse_tokenizer_json(bytes: &[u8]) -> Result<Option<Self>>",
        "getUserByIdAsync snake_case_identifier kebab-case-name CONSTANT_VALUE",
        "std::collections::HashMap<String, Vec<u32>>",
        "def f(x): return x**2  # squares\nprint(f(3))",
        "https://example.com/a/b?c=d&e=f#g user@example.org",
        "SELECT id, title FROM notes WHERE score > 0.5 ORDER BY id;",
        "<div class=\"note\">[[Wiki Link]]</div> `inline code` {json: true}",
        "\u{1F600} emoji 👩‍👩‍👧‍👦 👍🏽 🇮🇹 🎉🔥",
        "Smile :) or :-( ... ¯\\_(ツ)_/¯",
        "e\u{301} é ñ n\u{303} ç Å ø",
        "ﬁ ﬂ Ⅻ ① ㎏ ＦＵＬＬＷＩＤＴＨ ｶﾀｶﾅ",
        "1234567890 0.001 -42 +7 1e10 3/4 50% #1",
        "2026-11-29T17:24:00Z v1.2.3-beta.4",
        "Москва — столица России.",
        "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας.",
        "你好，世界！今天天气很好。",
        "日本語の文章を正しく分割できますか？",
        "안녕하세요, 세계!",
        "مرحبا بالعالم، كيف حالك اليوم؟",
        "नमस्ते दुनिया, आज मौसम अच्छा है।",
        "tab\tseparated\u{b}vertical\u{c}feed CRLF\r\nline",
        "\u{a0}nbsp\u{3000}ideographic\u{2009}thin\u{200b}zero",
        "\u{0}\u{1}control\u{7f}chars",
        "a [UNK] token and a [PAD] token inline",
        "    leading and trailing spaces    ",
        "z̷̢̛a̴l̸g̵o̶ text",
        "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝟙𝟚𝟛",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    // Longer than max_length tokens, so both the character pre-truncation and the
    // token cut apply.
    texts.push(texts[2..20].join(" ").repeat(12));
    texts.push("parola ".repeat(900));
    texts.push("x".repeat(5000));
    texts
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    match (na == 0.0, nb == 0.0) {
        (true, true) => 1.0,
        (false, false) => dot / (na * nb),
        _ => 0.0,
    }
}

/// Median byte length over the reference tokenizer's vocabulary, as model2vec-rs
/// computes it for its own pre-truncation.
fn median_len(tok: &tokenizers::Tokenizer) -> usize {
    let mut lens: Vec<usize> = tok.get_vocab(false).keys().map(String::len).collect();
    lens.sort_unstable();
    lens.get(lens.len() / 2).copied().unwrap_or(1)
}

/// The compact model, the model2vec-rs reference and the reference tokenizer.
fn load_multilingual() -> Option<(LeanModel, StaticModel, tokenizers::Tokenizer)> {
    let dir = cached(MULTILINGUAL)?;
    let Encoder::Lean(ours) = mapped::load_dir(&dir).expect("load lean model") else {
        panic!("{MULTILINGUAL} should take the compact Unigram path");
    };
    let reference = StaticModel::from_pretrained(&dir, None, None, None).expect("load reference");
    let ref_tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
        .expect("load reference tokenizer");
    Some((*ours, reference, ref_tok))
}

/// Reference ids for `text`, after the same character pre-truncation.
fn reference_ids(ref_tok: &tokenizers::Tokenizer, text: &str, max_chars: usize) -> Vec<u32> {
    let truncated = text
        .char_indices()
        .nth(max_chars)
        .map_or(text, |(i, _)| &text[..i]);
    ref_tok
        .encode_fast(truncated, false)
        .unwrap()
        .get_ids()
        .to_vec()
}

#[test]
#[ignore = "needs the cached multilingual model and ~1.7 GB of memory"]
fn parity_with_model2vec_on_multilingual_model() {
    let Some((ours, reference, ref_tok)) = load_multilingual() else {
        return;
    };
    assert_eq!(ours.median_piece_len(), median_len(&ref_tok));
    let max_chars = reference.max_length().expect("max_length") * median_len(&ref_tok);

    let texts = sentences();
    let (mut same_ids, mut same_vec) = (0usize, 0usize);
    let (mut min_cos, mut sum_cos, mut max_diff) = (f64::INFINITY, 0.0, 0.0_f32);
    for text in &texts {
        let want_ids = reference_ids(&ref_tok, text, max_chars);
        let got_ids = ours.token_ids(text);
        if got_ids == want_ids {
            same_ids += 1;
        } else {
            eprintln!("token ids differ for {text:?}\n  ours: {got_ids:?}\n  ref:  {want_ids:?}");
        }
        let (got, want) = (ours.encode_one(text), reference.encode_single(text));
        let diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        max_diff = max_diff.max(diff);
        same_vec += usize::from(got == want);
        let cos = cosine(&got, &want);
        min_cos = min_cos.min(cos);
        sum_cos += cos;
    }
    let n = texts.len();
    let mean_cos = sum_cos / n as f64;
    let same_pct = 100.0 * same_ids as f64 / n as f64;
    eprintln!(
        "{n} texts: cosine min {min_cos:.6} mean {mean_cos:.6}; identical ids {same_pct:.1}%; \
         bit-identical vectors {same_vec}/{n}; max abs diff {max_diff:e}"
    );
    assert!(n >= 40);
    assert!(mean_cos >= 0.995, "mean cosine {mean_cos}");
    assert!(min_cos >= 0.97, "min cosine {min_cos}");
    assert!(same_pct >= 90.0, "identical token ids {same_pct}%");
}

/// Token ids for every Unicode scalar value in a few positions, then for random
/// mixes of scripts, punctuation, whitespace, marks, emoji and added tokens.
#[test]
#[ignore = "needs the cached multilingual model and ~1.7 GB of memory"]
fn parity_of_token_ids_on_all_code_points_and_random_text() {
    let Some((ours, _, ref_tok)) = load_multilingual() else {
        return;
    };
    let max_chars = usize::MAX;
    let mut mismatches = Vec::new();
    let mut check = |text: &str| {
        if ours.token_ids(text) != reference_ids(&ref_tok, text, max_chars) {
            mismatches.push(text.to_string());
        }
    };

    let mut text = String::new();
    let mut code_points = 0usize;
    for c in (0..=0x10ffff).filter_map(char::from_u32) {
        text.clear();
        text.extend([
            c, 'a', c, c, ' ', 'b', '.', c, ' ', '[', 'U', 'N', 'K', ']', c,
        ]);
        check(&text);
        code_points += 1;
    }

    const FRAGMENTS: &[&str] = &[
        "ciao",
        "mondo",
        "the",
        "Straße",
        "élève",
        "naïve",
        "über",
        "a",
        "Z",
        "42",
        "3.14",
        " ",
        "  ",
        "\t",
        "\n",
        "\r\n",
        "\u{a0}",
        "\u{3000}",
        "\u{2028}",
        "\u{85}",
        "\u{200b}",
        "\u{200d}",
        "\u{feff}",
        "\u{0}",
        "\u{1f}",
        "\u{7f}",
        "!",
        "\"",
        "#",
        "$",
        "%",
        "&",
        "'",
        "(",
        ")",
        "*",
        "+",
        ",",
        "-",
        ".",
        "/",
        ":",
        ";",
        "<",
        "=",
        ">",
        "?",
        "@",
        "[",
        "\\",
        "]",
        "^",
        "_",
        "`",
        "{",
        "|",
        "}",
        "~",
        "…",
        "—",
        "«",
        "»",
        "¿",
        "\u{301}",
        "\u{308}",
        "\u{fe0f}",
        "e\u{301}",
        "日本語",
        "中文",
        "한국어",
        "\u{1100}\u{1161}",
        "ไทย",
        "हिन्दी",
        "क्ष",
        "العربية",
        "עברית",
        "русский",
        "ελληνικά",
        "👍",
        "🏽",
        "👩‍💻",
        "🇧🇪",
        "ﬁ",
        "Ⅻ",
        "①",
        "㎏",
        "ＡＢＣ",
        "ｶﾀｶﾅ",
        "𝔘",
        "𝟙",
        "\u{e000}",
        "\u{ffff}",
        "▁",
        "▁▁",
        "[UNK]",
        "[PAD]",
        "[UN",
        "K]",
        "[",
        "UNK",
        "getUserById",
        "snake_case",
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let random = 20_000;
    for _ in 0..random {
        text.clear();
        for _ in 0..next() % 30 {
            text.push_str(FRAGMENTS[(next() % FRAGMENTS.len() as u64) as usize]);
        }
        check(&text);
    }

    let total = code_points + random;
    eprintln!(
        "{total} texts ({code_points} code points, {random} random): {} with different ids",
        mismatches.len()
    );
    for text in mismatches.iter().take(20) {
        eprintln!("  differs: {text:?}");
    }
    assert!(mismatches.is_empty());
}

/// potion-base-8M uses WordPiece, which the compact tokenizer does not handle:
/// it must load through model2vec-rs over the mapped table and agree exactly
/// with a model2vec-rs model loaded the usual way.
#[test]
#[ignore = "needs the cached potion-base-8M model"]
fn parity_with_model2vec_on_base_model() {
    let Some(dir) = cached(BASE) else {
        return;
    };
    let ours = mapped::load_dir(&dir).expect("load model");
    assert!(
        matches!(ours, Encoder::Crate(_)),
        "{BASE} should use model2vec-rs"
    );
    let reference = StaticModel::from_pretrained(&dir, None, None, None).expect("load reference");
    assert_eq!(ours.dim(), reference.dim());

    let texts = sentences();
    let got = ours.encode(&texts);
    let want = reference.encode(&texts);
    let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    eprintln!(
        "{} texts: bit-identical vectors {same}/{}",
        texts.len(),
        texts.len()
    );
    assert_eq!(same, texts.len());
}
