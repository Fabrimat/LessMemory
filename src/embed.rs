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
use std::time::{Duration, Instant};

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
    pid: u32,
    dim: usize,
}

impl Worker {
    /// Kill a worker that stopped answering. The reaper thread then collects it.
    fn kill(&self) {
        kill_if_alive(self.pid, &self.alive);
    }
}

/// SIGKILL `pid` unless the reaper already saw it exit (so a recycled pid is
/// never hit, short of the instant between exit and the reaper's store).
fn kill_if_alive(pid: u32, alive: &AtomicBool) {
    if alive.load(Ordering::Acquire)
        && let Ok(pid) = libc::pid_t::try_from(pid)
    {
        // SAFETY: kill takes no pointers; at worst it signals a process we own.
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
}

/// A worker that did not answer within its deadline.
#[derive(Debug)]
struct TimedOut(&'static str, Duration);

impl std::fmt::Display for TimedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "embedding worker gave no {} within {} s (see embed.*_timeout_secs); killed it",
            self.0,
            self.1.as_secs()
        )
    }
}

impl std::error::Error for TimedOut {}

/// `Some(duration)` for a positive number of seconds, `None` (no limit) for 0.
fn limit(secs: u64) -> Option<Duration> {
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// Client side, owned by the daemon (or a one-shot CLI command).
pub struct Embedder {
    config: EmbedConfig,
    worker: Option<Worker>,
}

impl Embedder {
    pub fn new(config: EmbedConfig) -> Self {
        Self {
            config,
            worker: None,
        }
    }

    pub fn enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn batch_size(&self) -> usize {
        self.config.batch_size.max(1)
    }

    pub fn running(&self) -> bool {
        self.worker
            .as_ref()
            .is_some_and(|w| w.alive.load(Ordering::Acquire))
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
            match roundtrip(worker, texts, limit(self.config.request_timeout_secs)) {
                Ok(vectors) => return Ok((worker.dim, vectors)),
                Err(e) if e.is::<TimedOut>() => {
                    // A hung worker is not retried: that would wait out the
                    // deadline twice while every search queues behind it.
                    worker.kill();
                    self.worker = None;
                    return Err(e);
                }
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
        let pid = child.id();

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

        let line = match read_line_within(
            &mut stdout,
            "model load",
            limit(self.config.startup_timeout_secs),
        ) {
            Ok(line) => line,
            Err(e) => {
                kill_if_alive(pid, &alive);
                return Err(e);
            }
        };
        let hello: Hello = serde_json::from_str(line.trim())
            .map_err(|_| anyhow!("embedding worker failed to start (see its stderr above)"))?;
        Ok(Worker {
            stdin,
            stdout,
            alive,
            pid,
            dim: hello.dim,
        })
    }
}

fn roundtrip(
    worker: &mut Worker,
    texts: &[String],
    timeout: Option<Duration>,
) -> Result<Vec<Vec<f32>>> {
    let mut payload = serde_json::to_vec(&Request {
        texts: texts.to_vec(),
    })?;
    payload.push(b'\n');
    worker.stdin.write_all(&payload)?;
    worker.stdin.flush()?;
    let line = read_line_within(&mut worker.stdout, "answer", timeout)?;
    if line.is_empty() {
        bail!("embedding worker closed its output");
    }
    let resp: Response = serde_json::from_str(line.trim())?;
    if let Some(err) = resp.error {
        bail!("embedding worker: {err}");
    }
    if resp.vectors.len() != texts.len() {
        bail!(
            "embedding worker returned {} vectors for {} texts",
            resp.vectors.len(),
            texts.len()
        );
    }
    Ok(resp.vectors)
}

/// Read one line (with its newline; empty at end of file), giving up with
/// [`TimedOut`] if none is complete within `timeout`. Only waits in `poll`, so
/// bytes already buffered are used first and a partial line keeps its progress.
fn read_line_within(
    reader: &mut BufReader<ChildStdout>,
    what: &'static str,
    timeout: Option<Duration>,
) -> Result<String> {
    use std::os::fd::AsRawFd;
    let deadline = timeout.map(|t| (Instant::now() + t, t));
    let mut line = Vec::new();
    loop {
        let buffered = reader.buffer();
        if let Some(i) = buffered.iter().position(|&b| b == b'\n') {
            line.extend_from_slice(&buffered[..=i]);
            reader.consume(i + 1);
            break;
        }
        let n = buffered.len();
        line.extend_from_slice(buffered);
        reader.consume(n);
        if let Some((at, total)) = deadline {
            let left = at.saturating_duration_since(Instant::now());
            if left.is_zero() || !readable_within(reader.get_ref().as_raw_fd(), left)? {
                return Err(TimedOut(what, total).into());
            }
        }
        if reader.fill_buf()?.is_empty() {
            break; // end of file
        }
    }
    String::from_utf8(line).context("embedding worker output is not UTF-8")
}

/// Wait until `fd` is readable (data or end of file) or `timeout` passes.
fn readable_within(fd: std::os::fd::RawFd, timeout: Duration) -> std::io::Result<bool> {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let ms = libc::c_int::try_from(left.as_millis()).unwrap_or(libc::c_int::MAX);
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd for the duration of the call.
        match unsafe { libc::poll(&mut pfd, 1, ms) } {
            0 if left.is_zero() || ms < libc::c_int::MAX => return Ok(false),
            0 => continue,
            n if n > 0 => return Ok(true),
            _ => {
                let err = std::io::Error::last_os_error();
                if err.kind() != std::io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
        }
    }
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
    // Tokenizer construction leaves sorting and parsing scratch behind; give it back.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: glibc's malloc_trim takes no pointers and only returns memory that
    // is already free to the kernel; it is safe to call at any point.
    unsafe {
        libc::malloc_trim(0);
    }

    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "{}",
        serde_json::to_string(&Hello {
            model: model_ref.into(),
            dim
        })?
    )?;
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

    let idle = std::time::Duration::from_secs(idle_timeout.max(1));
    loop {
        let line = match rx.recv_timeout(idle) {
            Ok(l) => l,
            Err(_) => return Ok(()), // idle or stdin closed: exit and free everything
        };
        let resp = match serde_json::from_str::<Request>(&line) {
            Ok(req) => Response {
                vectors: model.encode(&req.texts),
                error: None,
            },
            Err(e) => Response {
                error: Some(format!("bad request: {e}")),
                ..Default::default()
            },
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
    use std::io::BufReader;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use anyhow::{Context, Result, anyhow, bail};
    use memmap2::{Advice, Mmap};
    use model2vec_rs::model::{DEFAULT_MAX_LENGTH, StaticModel};
    use serde_json::Value;

    use super::unigram::Unigram;

    /// Names model2vec looks the embedding table up under, in its order.
    const TABLE_NAMES: [&str; 3] = ["embeddings", "0", "embedding.weight"];

    /// A little-endian f32 table that lives inside a memory map.
    ///
    /// Invariant, established by [`map_table`]: `offset..offset + 4 * len` lies
    /// inside the map and `map.as_ptr() + offset` is 4-byte aligned.
    struct MappedF32 {
        map: Mmap,
        offset: usize,
        len: usize,
    }

    impl AsRef<[f32]> for MappedF32 {
        fn as_ref(&self) -> &[f32] {
            // Bounds-checked, so a broken invariant panics instead of reading
            // out of bounds.
            let bytes = &self.map[self.offset..self.offset + self.len * 4];
            assert!(bytes.as_ptr().cast::<f32>().is_aligned());
            // SAFETY: `bytes` is a live, initialized region of `bytes.len()` bytes
            // borrowed from `self.map`, so the f32 view (a quarter as many elements)
            // is in bounds and lives no longer than `self`; it is 4-byte aligned
            // (asserted above); every bit pattern is a valid f32, and the host is
            // little-endian like the file (checked in `map_table`). The map itself
            // is read-only; see the SAFETY note in `map_table` for what is assumed
            // about the file underneath it.
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) }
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
                Some(max) => {
                    truncate_chars(text, max.saturating_mul(self.tokenizer.median_piece_len))
                }
                None => text,
            };
            self.tokenizer.encode(text)
        }

        /// Median piece length the character pre-truncation is based on.
        #[cfg(test)]
        pub fn median_piece_len(&self) -> usize {
            self.tokenizer.median_piece_len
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
        text.char_indices()
            .nth(chars)
            .map_or(text, |(i, _)| &text[..i])
    }

    pub fn load(model: &str) -> Result<Encoder> {
        load_dir(&resolve(model)?)
    }

    pub fn load_dir(dir: &Path) -> Result<Encoder> {
        let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .context("parsing config.json")?;
        let normalize = config
            .get("normalize")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        // As model2vec-rs reads it: absent means the default, null means no limit.
        let max_length = match config.get("max_length") {
            None => Some(DEFAULT_MAX_LENGTH),
            Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| anyhow!("invalid max_length in config.json: {v}"))?,
            ),
        };

        let Some((table, rows, cols)) = map_table(&dir.join("model.safetensors"))? else {
            // Quantized, weighted or otherwise unusual tables: let model2vec-rs
            // decode them in memory.
            return StaticModel::from_pretrained(dir, None, None, None)
                .map(Encoder::Crate)
                .map_err(|e| anyhow!("{e}"));
        };

        // The compact tokenizer streams the file; anything it does not reproduce
        // (or cannot parse) goes to `tokenizers` instead, which reports real errors.
        let tok_path = dir.join("tokenizer.json");
        let lean = std::fs::File::open(&tok_path)
            .map_err(anyhow::Error::from)
            .and_then(|f| Unigram::from_reader(BufReader::with_capacity(1 << 16, f)));
        if let Err(e) = &lean {
            eprintln!("lessmemory: compact tokenizer unavailable ({e:#}), using tokenizers");
        }
        if let Ok(Some(tokenizer)) = lean {
            if tokenizer.id_bound > rows {
                bail!(
                    "tokenizer has {} ids but the embedding table only {rows} rows",
                    tokenizer.id_bound
                );
            }
            return Ok(Encoder::Lean(Box::new(LeanModel {
                tokenizer,
                table,
                dim: cols,
                max_length,
                normalize,
            })));
        }

        let tok_json = std::fs::read(&tok_path).context("reading tokenizer.json")?;
        let tokenizer = tokenizers::Tokenizer::from_bytes(&tok_json)
            .map_err(|e| anyhow!("loading tokenizer: {e}"))?;
        drop(tok_json);
        let table: Arc<dyn AsRef<[f32]> + Send + Sync> = Arc::new(table);
        let model = StaticModel::from_shared(tokenizer, table, rows, cols, normalize, None, None)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(Encoder::Crate(model.with_max_length(max_length)))
    }

    /// Map the embedding table of a safetensors file in place, with its rows and
    /// columns. `Ok(None)` when it is not a lone little-endian F32 table (or the
    /// host is big-endian), which the caller leaves to model2vec-rs.
    ///
    /// Layout: an 8-byte little-endian header length, a JSON header naming each
    /// tensor's dtype, shape and `[begin, end)` byte range relative to the end of
    /// the header, then the data. Every offset is checked against the file size
    /// with overflow-checked arithmetic, since the file is not trusted.
    fn map_table(path: &Path) -> Result<Option<(MappedF32, usize, usize)>> {
        if cfg!(target_endian = "big") {
            return Ok(None);
        }
        let file = std::fs::File::open(path)?;
        // SAFETY: a file mapping is only sound while nobody truncates or rewrites
        // the file: truncation would make reads of the vanished pages fault
        // (SIGBUS) and a rewrite would change bytes behind a shared reference.
        // This process never writes model files, and the files it maps are not
        // edited in place by others: the Hugging Face cache writes each blob to a
        // temporary file and renames it into place, and a local model directory
        // is expected to stay untouched while a worker uses it. That expectation
        // is the one assumption this mapping rests on.
        let map = unsafe { Mmap::map(&file)? };
        let _ = map.advise(Advice::Random);

        let header_len = map
            .get(..8)
            .and_then(|b| b.try_into().ok())
            .map(u64::from_le_bytes)
            .ok_or_else(|| anyhow!("model file too short"))?;
        let header_end = usize::try_from(header_len)
            .ok()
            .and_then(|n| n.checked_add(8))
            .filter(|&end| end <= map.len())
            .ok_or_else(|| anyhow!("safetensors header out of bounds"))?;
        let header: Value =
            serde_json::from_slice(&map[8..header_end]).context("safetensors header")?;
        let tensors = header
            .as_object()
            .ok_or_else(|| anyhow!("bad safetensors header"))?;
        let names: Vec<&str> = tensors
            .keys()
            .map(String::as_str)
            .filter(|k| *k != "__metadata__")
            .collect();
        let Some(emb) = TABLE_NAMES.iter().find_map(|n| tensors.get(*n)) else {
            return Ok(None);
        };
        if names.len() != 1 || emb["dtype"].as_str() != Some("F32") {
            return Ok(None);
        }
        let numbers = |key: &str| -> Vec<usize> {
            emb[key]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect()
        };
        let [rows, cols] = numbers("shape")[..] else {
            bail!("embeddings tensor is not 2-D")
        };
        let [begin, end] = numbers("data_offsets")[..] else {
            bail!("bad data_offsets")
        };
        if cols == 0 {
            bail!("embedding dimension is 0");
        }
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow!("embeddings tensor shape overflows"))?;
        let byte_len = len
            .checked_mul(4)
            .ok_or_else(|| anyhow!("embeddings tensor shape overflows"))?;
        let offset = header_end
            .checked_add(begin)
            .filter(|_| end.checked_sub(begin) == Some(byte_len))
            .filter(|o| o.checked_add(byte_len).is_some_and(|e| e <= map.len()))
            .ok_or_else(|| anyhow!("embeddings tensor size does not match its shape"))?;
        // The map starts on a page boundary, so this is the tensor's offset mod 4.
        if !(map.as_ptr() as usize + offset).is_multiple_of(std::mem::align_of::<f32>()) {
            return Ok(None);
        }
        Ok(Some((MappedF32 { map, offset, len }, rows, cols)))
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
            let path = repo
                .get(file)
                .with_context(|| format!("fetching {file} from {model}"))?;
            dir = path.parent().map(Path::to_path_buf);
        }
        dir.ok_or_else(|| anyhow!("could not resolve model {model}"))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A safetensors file with the given header and `data` bytes after it.
        fn file(header: &str, data: &[u8]) -> tempfile::NamedTempFile {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(data);
            let f = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(f.path(), bytes).unwrap();
            f
        }

        fn table(header: &str, data: &[u8]) -> Result<Option<(MappedF32, usize, usize)>> {
            map_table(file(header, data).path())
        }

        #[test]
        fn maps_a_valid_table() {
            let floats = [1.0_f32, -2.0, 0.5, 4.0, 8.0, 16.0];
            let data: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
            // 8 + 72 header bytes keep the data 4-byte aligned.
            let header = format!(
                "{:<72}",
                r#"{"embeddings":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}}"#
            );
            let (t, rows, cols) = table(&header, &data).unwrap().expect("mapped");
            assert_eq!((rows, cols), (3, 2));
            assert_eq!(t.as_ref(), floats);
        }

        #[test]
        fn rejects_malformed_tables_without_panicking() {
            let data = [0u8; 24];
            for header in [
                // Shape whose byte size overflows usize.
                r#"{"embeddings":{"dtype":"F32","shape":[4611686018427387904,4],"data_offsets":[0,0]}}"#,
                // Offsets past the end of the file, reversed, or not matching the shape.
                r#"{"embeddings":{"dtype":"F32","shape":[3,2],"data_offsets":[0,2400]}}"#,
                r#"{"embeddings":{"dtype":"F32","shape":[3,2],"data_offsets":[24,0]}}"#,
                r#"{"embeddings":{"dtype":"F32","shape":[3,2],"data_offsets":[18446744073709551615,23]}}"#,
                r#"{"embeddings":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}}"#,
                r#"{"embeddings":{"dtype":"F32","shape":[6,0],"data_offsets":[0,0]}}"#,
            ] {
                assert!(table(header, &data).is_err(), "{header}");
            }
            // A header length pointing far beyond the file.
            let f = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(f.path(), u64::MAX.to_le_bytes()).unwrap();
            assert!(map_table(f.path()).is_err());
        }

        #[test]
        fn leaves_unusual_tables_to_model2vec() {
            let data = [0u8; 64];
            for header in [
                r#"{"embeddings":{"dtype":"F16","shape":[3,2],"data_offsets":[0,12]}}"#,
                r#"{"embeddings":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]},"weights":{"dtype":"F32","shape":[3],"data_offsets":[24,36]}}"#,
                r#"{"other":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}}"#,
            ] {
                assert!(table(header, &data).unwrap().is_none(), "{header}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn child_stdout(script: &str) -> (std::process::Child, BufReader<ChildStdout>) {
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(script)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        (child, out)
    }

    #[test]
    fn reads_lines_then_end_of_file() {
        let (mut child, mut out) = child_stdout("printf 'one\\ntw'; sleep 0.2; printf 'o\\n'");
        let t = Some(Duration::from_secs(5));
        assert_eq!(read_line_within(&mut out, "answer", t).unwrap(), "one\n");
        // The second line arrives in two writes and is reassembled.
        assert_eq!(read_line_within(&mut out, "answer", t).unwrap(), "two\n");
        assert_eq!(read_line_within(&mut out, "answer", t).unwrap(), "");
        assert_eq!(read_line_within(&mut out, "answer", None).unwrap(), "");
        child.wait().unwrap();
    }

    #[test]
    fn silent_worker_times_out() {
        let (mut child, mut out) = child_stdout("printf 'partial'; sleep 10");
        let started = Instant::now();
        let err =
            read_line_within(&mut out, "answer", Some(Duration::from_millis(200))).unwrap_err();
        assert!(err.is::<TimedOut>(), "{err:#}");
        assert!(started.elapsed() < Duration::from_secs(5));
        let alive = AtomicBool::new(true);
        kill_if_alive(child.id(), &alive);
        assert!(!child.wait().unwrap().success());
    }

    #[test]
    fn zero_means_no_limit() {
        assert_eq!(limit(0), None);
        assert_eq!(limit(3), Some(Duration::from_secs(3)));
    }
}
