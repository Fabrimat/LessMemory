//! Embeddings, kept out of the resident process.
//!
//! The daemon never loads a model. When vectors are needed it starts
//! `lessmemory embed-worker` as a child process and talks to it over stdin/stdout with
//! one JSON object per line. The worker exits on its own after a period without
//! requests, so the model's memory is returned to the OS in full (a freed model
//! inside a long-lived process usually is not).
//!
//! Protocol:
//!   worker -> {"model": "...", "dim": 256}                 once, after loading
//!   daemon -> {"texts": ["...", ...]}
//!   worker -> {"vectors": [[...], ...]} | {"error": "..."}

use std::io::{BufRead, BufReader, Write};
use std::process::{ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};

use crate::config::EmbedConfig;

#[cfg(feature = "embed")]
mod normalize;
#[cfg(all(test, feature = "embed"))]
mod parity;
#[cfg(feature = "embed")]
mod unigram;

#[derive(Serialize, Deserialize)]
struct Hello {
    model: String,
    dim: usize,
}

#[derive(Serialize, Deserialize)]
struct Request {
    texts: Vec<String>,
}

#[derive(Serialize, Deserialize, Default)]
struct Response {
    #[serde(default)]
    vectors: Vec<Vec<f32>>,
    #[serde(default)]
    error: Option<String>,
}

struct Worker {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    alive: Arc<AtomicBool>,
    dim: usize,
}

/// Client side, owned by the daemon (or a one-shot CLI command).
pub struct Embedder {
    config: EmbedConfig,
    worker: Option<Worker>,
}

impl Embedder {
    pub fn new(config: EmbedConfig) -> Self {
        Self { config, worker: None }
    }

    pub fn enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn batch_size(&self) -> usize {
        self.config.batch_size.max(1)
    }

    pub fn running(&self) -> bool {
        self.worker.as_ref().is_some_and(|w| w.alive.load(Ordering::Acquire))
    }

    /// Embed texts, starting the worker if needed. Retries once if the worker had
    /// exited on idle between our liveness check and the write.
    pub fn embed(&mut self, texts: &[String]) -> Result<(usize, Vec<Vec<f32>>)> {
        if !self.config.enabled {
            bail!("semantic search is disabled in the configuration");
        }
        if texts.is_empty() {
            return Ok((self.worker.as_ref().map(|w| w.dim).unwrap_or(0), Vec::new()));
        }
        for attempt in 0..2 {
            if !self.running() {
                self.worker = Some(self.spawn()?);
            }
            let worker = self.worker.as_mut().expect("just spawned");
            match roundtrip(worker, texts) {
                Ok(vectors) => return Ok((worker.dim, vectors)),
                Err(e) if attempt == 0 && !worker.alive.load(Ordering::Acquire) => {
                    eprintln!("lessmemory: embedding worker went away ({e}); restarting");
                    self.worker = None;
                }
                Err(e) => {
                    self.worker = None;
                    return Err(e);
                }
            }
        }
        unreachable!("loop returns on both attempts")
    }

    fn spawn(&self) -> Result<Worker> {
        let exe = std::env::current_exe().context("locating lessmemory executable")?;
        let mut child = Command::new(exe)
            .arg("embed-worker")
            .arg("--model")
            .arg(&self.config.model)
            .arg("--idle-timeout")
            .arg(self.config.idle_timeout_secs.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("starting embedding worker")?;
        let stdin = child.stdin.take().expect("piped");
        let mut stdout = BufReader::new(child.stdout.take().expect("piped"));

        // A thread parked in wait() reaps the worker the moment it exits, so no
        // zombie is left behind and the daemon needs no polling timer.
        let alive = Arc::new(AtomicBool::new(true));
        let flag = alive.clone();
        std::thread::Builder::new()
            .name("embed-reaper".into())
            .stack_size(64 * 1024)
            .spawn(move || {
                let _ = child.wait();
                flag.store(false, Ordering::Release);
            })?;

        let mut line = String::new();
        stdout.read_line(&mut line)?;
        let hello: Hello = serde_json::from_str(line.trim())
            .map_err(|_| anyhow!("embedding worker failed to start (see its stderr above)"))?;
        Ok(Worker { stdin, stdout, alive, dim: hello.dim })
    }
}

fn roundtrip(worker: &mut Worker, texts: &[String]) -> Result<Vec<Vec<f32>>> {
    let mut payload = serde_json::to_vec(&Request { texts: texts.to_vec() })?;
    payload.push(b'\n');
    worker.stdin.write_all(&payload)?;
    worker.stdin.flush()?;
    let mut line = String::new();
    if worker.stdout.read_line(&mut line)? == 0 {
        bail!("embedding worker closed its output");
    }
    let resp: Response = serde_json::from_str(line.trim())?;
    if let Some(err) = resp.error {
        bail!("embedding worker: {err}");
    }
    if resp.vectors.len() != texts.len() {
        bail!("embedding worker returned {} vectors for {} texts", resp.vectors.len(), texts.len());
    }
    Ok(resp.vectors)
}

// --- Worker process -------------------------------------------------------------

/// Entry point of `lessmemory embed-worker`. Loads the model once, answers requests,
/// exits after `idle_timeout` seconds without one or when stdin closes.
#[cfg(feature = "embed")]
pub fn run_worker(model: &str, idle_timeout: u64) -> Result<()> {
    use std::sync::mpsc;

    let model_ref = model;
    let model = mapped::load(model_ref).with_context(|| format!("loading model {model_ref}"))?;
    let dim = model.dim();
    // Tokenizer construction parses a large JSON file; give that scratch memory back.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }

    let mut out = std::io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string(&Hello { model: model_ref.into(), dim })?)?;
    out.flush()?;

    // stdin is read on a helper thread so the main loop can time out on idleness.
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) => {
                    if tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let idle = Duration::from_secs(idle_timeout.max(1));
    loop {
        let line = match rx.recv_timeout(idle) {
            Ok(l) => l,
            Err(_) => return Ok(()), // idle or stdin closed: exit and free everything
        };
        let resp = match serde_json::from_str::<Request>(&line) {
            Ok(req) => Response { vectors: model.encode(&req.texts), error: None },
            Err(e) => Response { error: Some(format!("bad request: {e}")), ..Default::default() },
        };
        writeln!(out, "{}", serde_json::to_string(&resp)?)?;
        out.flush()?;
    }
}

#[cfg(not(feature = "embed"))]
pub fn run_worker(_model: &str, _idle_timeout: u64) -> Result<()> {
    bail!("this build of lessmemory was compiled without the `embed` feature")
}

/// Loading a Model2Vec model without reading its embedding table into the heap.
///
/// A static embedding model is one big `vocab x dim` table plus a tokenizer.
/// Encoding a sentence only touches the rows of its tokens, so the table is
/// memory-mapped instead of read: the kernel pages in just the rows actually used,
/// as clean file-backed pages it can drop under pressure. For a 500k-token
/// multilingual model this turns a ~1.5 GB heap into a few tens of MB resident.
///
/// The tokenizer is the other big cost: `tokenizers` holds a 500k-piece Unigram
/// vocabulary in hundreds of MB of heap. Unigram models therefore use the compact
/// tokenizer in [`super::unigram`] and pool rows here; other tokenizers (such as
/// WordPiece, which model2vec-rs already handles compactly) go through model2vec-rs.
#[cfg(feature = "embed")]
mod mapped {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use anyhow::{Context, Result, anyhow, bail};
    use memmap2::{Advice, Mmap};
    use model2vec_rs::model::{DEFAULT_MAX_LENGTH, StaticModel};
    use serde_json::Value;

    use super::unigram::Unigram;

    /// An f32 slice that lives inside a memory map.
    struct MappedF32 {
        map: Mmap,
        offset: usize,
        len: usize,
    }

    impl AsRef<[f32]> for MappedF32 {
        fn as_ref(&self) -> &[f32] {
            let bytes = &self.map[self.offset..self.offset + self.len * 4];
            // SAFETY: alignment and bounds are checked in `load` before construction;
            // every bit pattern is a valid f32; the map is read-only and outlives the slice.
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), self.len) }
        }
    }

    /// A loaded model, whichever tokenizer path it took.
    pub enum Encoder {
        Lean(Box<LeanModel>),
        Crate(StaticModel),
    }

    impl Encoder {
        pub fn dim(&self) -> usize {
            match self {
                Encoder::Lean(model) => model.dim,
                Encoder::Crate(model) => model.dim(),
            }
        }

        pub fn encode(&self, texts: &[String]) -> Vec<Vec<f32>> {
            match self {
                Encoder::Lean(model) => texts.iter().map(|t| model.encode_one(t)).collect(),
                Encoder::Crate(model) => model.encode(texts),
            }
        }
    }

    /// Our Unigram tokenizer over the memory-mapped F32 table, pooling exactly as
    /// model2vec does: mean of the rows of the first `max_length` tokens with the
    /// unk token left out, then optional L2 normalization.
    pub struct LeanModel {
        tokenizer: Unigram,
        table: MappedF32,
        dim: usize,
        max_length: Option<usize>,
        normalize: bool,
    }

    impl LeanModel {
        /// Token ids of `text`, after the same character-level pre-truncation
        /// model2vec applies (`max_length` times the median piece length) and
        /// before the token-level cut and unk filtering done when pooling.
        pub fn token_ids(&self, text: &str) -> Vec<u32> {
            let text = match self.max_length {
                Some(max) => truncate_chars(text, max.saturating_mul(self.tokenizer.median_piece_len)),
                None => text,
            };
            self.tokenizer.encode(text)
        }

        pub fn encode_one(&self, text: &str) -> Vec<f32> {
            let ids = self.token_ids(text);
            let ids = &ids[..self.max_length.map_or(ids.len(), |max| max.min(ids.len()))];
            let table = self.table.as_ref();
            let unk = self.tokenizer.unk_id();
            let mut sum = vec![0.0_f32; self.dim];
            let mut count = 0usize;
            for &id in ids.iter().filter(|&&id| id != unk) {
                let row = &table[id as usize * self.dim..][..self.dim];
                sum.iter_mut().zip(row).for_each(|(s, x)| *s += x);
                count += 1;
            }
            // No tokens (empty or all-unknown input) gives the zero vector, as in
            // model2vec: the count and the norm are both clamped away from zero.
            let mean = 1.0 / count.max(1) as f32;
            sum.iter_mut().for_each(|s| *s *= mean);
            if self.normalize {
                let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                sum.iter_mut().for_each(|s| *s /= norm);
            }
            sum
        }
    }

    /// The first `chars` characters of `text`.
    fn truncate_chars(text: &str, chars: usize) -> &str {
        text.char_indices().nth(chars).map_or(text, |(i, _)| &text[..i])
    }

    pub fn load(model: &str) -> Result<Encoder> {
        load_dir(&resolve(model)?)
    }

    pub fn load_dir(dir: &Path) -> Result<Encoder> {
        let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .context("parsing config.json")?;
        let file = std::fs::File::open(dir.join("model.safetensors"))?;
        // SAFETY: the model file is treated as read-only; it lives in the HF cache or
        // a directory the user configured, and is not modified while we run.
        let map = unsafe { Mmap::map(&file)? };
        let _ = map.advise(Advice::Random);

        let header_len = u64::from_le_bytes(map.get(..8).ok_or_else(|| anyhow!("empty model file"))?.try_into()?) as usize;
        let header: Value = serde_json::from_slice(&map[8..8 + header_len]).context("safetensors header")?;
        let tensors = header.as_object().ok_or_else(|| anyhow!("bad safetensors header"))?;
        let names: Vec<&str> = tensors.keys().map(String::as_str).filter(|k| *k != "__metadata__").collect();
        let emb = &tensors.get("embeddings").ok_or_else(|| anyhow!("no `embeddings` tensor"))?;
        let dtype = emb["dtype"].as_str().unwrap_or("");
        if dtype != "F32" || names.len() != 1 {
            // Quantized or weighted variants: let model2vec-rs decode them in memory.
            drop(map);
            return StaticModel::from_pretrained(dir, None, None, None)
                .map(Encoder::Crate)
                .map_err(|e| anyhow!("{e}"));
        }
        let shape: Vec<usize> = emb["shape"].as_array().into_iter().flatten().filter_map(|v| v.as_u64().map(|n| n as usize)).collect();
        let [rows, cols] = shape[..] else { bail!("embeddings tensor is not 2-D") };
        let offsets: Vec<usize> = emb["data_offsets"].as_array().into_iter().flatten().filter_map(|v| v.as_u64().map(|n| n as usize)).collect();
        let [begin, end] = offsets[..] else { bail!("bad data_offsets") };
        let offset = 8 + header_len + begin;
        if end - begin != rows * cols * 4 || offset + rows * cols * 4 > map.len() {
            bail!("embeddings tensor size does not match its shape");
        }
        if !(map.as_ptr() as usize + offset).is_multiple_of(std::mem::align_of::<f32>()) {
            bail!("embeddings tensor is not 4-byte aligned");
        }
        let table = MappedF32 { map, offset, len: rows * cols };

        let normalize = config.get("normalize").and_then(Value::as_bool).unwrap_or(true);
        let max_length = match config.get("max_length") {
            None => Some(DEFAULT_MAX_LENGTH),
            Some(v) => v.as_u64().map(|n| n as usize),
        };

        // tokenizer.json is mapped rather than read so that, once parsed, none of
        // its 10-20 MB stays behind in the heap; the map is dropped on return.
        let tok_file = std::fs::File::open(dir.join("tokenizer.json"))?;
        // SAFETY: as above, a read-only file nobody modifies while we run.
        let tok_json = unsafe { Mmap::map(&tok_file)? };
        if let Some(tokenizer) = Unigram::from_json(&tok_json)? {
            if tokenizer.id_bound > rows {
                bail!("tokenizer has {} ids but the embedding table only {rows} rows", tokenizer.id_bound);
            }
            return Ok(Encoder::Lean(Box::new(LeanModel { tokenizer, table, dim: cols, max_length, normalize })));
        }

        let tokenizer = tokenizers::Tokenizer::from_bytes(&tok_json[..])
            .map_err(|e| anyhow!("loading tokenizer: {e}"))?;
        drop(tok_json);
        let table: Arc<dyn AsRef<[f32]> + Send + Sync> = Arc::new(table);
        let model = StaticModel::from_shared(tokenizer, table, rows, cols, normalize, None, None)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(Encoder::Crate(model.with_max_length(max_length)))
    }

    /// A local directory as-is, otherwise a Hugging Face repo id fetched into (or
    /// found in) the standard HF cache.
    fn resolve(model: &str) -> Result<PathBuf> {
        let local = Path::new(model);
        if local.join("model.safetensors").exists() {
            return Ok(local.to_path_buf());
        }
        let api = hf_hub::api::sync::Api::new()?;
        let repo = api.model(model.to_string());
        let mut dir = None;
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            let path = repo.get(file).with_context(|| format!("fetching {file} from {model}"))?;
            dir = path.parent().map(Path::to_path_buf);
        }
        dir.ok_or_else(|| anyhow!("could not resolve model {model}"))
    }
}
