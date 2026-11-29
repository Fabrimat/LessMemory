//! Parity of the compact Unigram encoder with model2vec-rs on a real model.
//!
//! Needs `minishlab/potion-multilingual-128M` in the local Hugging Face cache (it
//! is never downloaded here) and loads the full table into memory for the
//! reference, so it is opt-in:
//!
//!     cargo test --release parity -- --ignored --nocapture

use model2vec_rs::model::StaticModel;

use super::mapped::{self, Encoder};

const MODEL: &str = "minishlab/potion-multilingual-128M";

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

#[test]
#[ignore = "needs the cached multilingual model and ~1 GB of memory"]
fn parity_with_model2vec_on_multilingual_model() {
    let cache = hf_hub::Cache::from_env();
    let Some(tokenizer_path) = cache.model(MODEL.to_string()).get("tokenizer.json") else {
        eprintln!("skipped: {MODEL} is not in the local Hugging Face cache");
        return;
    };
    let dir = tokenizer_path.parent().expect("snapshot directory");

    let Encoder::Lean(ours) = mapped::load_dir(dir).expect("load lean model") else {
        panic!("{MODEL} should take the compact Unigram path");
    };
    let reference = StaticModel::from_pretrained(dir, None, None, None).expect("load reference");
    let ref_tok =
        tokenizers::Tokenizer::from_file(&tokenizer_path).expect("load reference tokenizer");
    let max_chars = reference.max_length().expect("max_length") * median_len(&ref_tok);

    let texts = sentences();
    let (mut same_ids, mut min_cos, mut sum_cos) = (0usize, f64::INFINITY, 0.0);
    for text in &texts {
        let truncated = text
            .char_indices()
            .nth(max_chars)
            .map_or(text.as_str(), |(i, _)| &text[..i]);
        let want_ids = ref_tok
            .encode_fast(truncated, false)
            .unwrap()
            .get_ids()
            .to_vec();
        let got_ids = ours.token_ids(text);
        if got_ids == want_ids {
            same_ids += 1;
        } else {
            eprintln!("token ids differ for {text:?}\n  ours: {got_ids:?}\n  ref:  {want_ids:?}");
        }
        let cos = cosine(&ours.encode_one(text), &reference.encode_single(text));
        min_cos = min_cos.min(cos);
        sum_cos += cos;
    }
    let n = texts.len();
    let mean_cos = sum_cos / n as f64;
    let same_pct = 100.0 * same_ids as f64 / n as f64;
    eprintln!(
        "{n} texts: cosine min {min_cos:.6} mean {mean_cos:.6}; identical ids {same_pct:.1}%"
    );
    assert!(n >= 40);
    assert!(mean_cos >= 0.995, "mean cosine {mean_cos}");
    assert!(min_cos >= 0.97, "min cosine {min_cos}");
    assert!(same_pct >= 90.0, "identical token ids {same_pct}%");
}
