# LessMemory code analysis, December 2026

Scope: the whole repository at `c082154` (about 6,600 lines of Rust, the README,
`docs/FORMAT.md`, the examples, `scripts/measure.sh` and CI). Every source file was read
in full, including the compact tokenizer (`src/embed/unigram.rs`, `normalize.rs`); the
opt-in parity tests (`src/embed/parity.rs`) were only skimmed.
The baseline is green: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`
(with and without default features) and `cargo test` (47 passed, 3 ignored parity tests).

Findings marked **confirmed** have a failing test that was run against `c082154`. Each
of those tests goes into the PR that fixes the finding. Findings marked **suspected** come
from reading the code and have not been reproduced.

Proposal IDs (F = fix, T = tests/CI, D = docs/DX, N = new direction) are stable, and the
implementing PRs cite them.

## Summary

The codebase is small, careful and well commented. Path containment, atomic writes,
symlink and FIFO handling, cross-process write serialization, DNS-rebinding defense and
the out-of-process embedder are all done with care and have tests. Most of the real
problems are in the **derived-state consistency** of the index: vectors can end up
attached to the wrong text, and the index can stop tracking the files, silently and
until a restart. Next come a few **edit correctness** bugs and some **search recall**
gaps. Coverage is good for parsing and paths and thin for `store`, `search::text` and
the MCP dispatch layer.

## Findings, ranked by impact

| # | Area | Finding | Status | Impact |
|---|------|---------|--------|--------|
| 1 | Index / embeddings | A vector can be stored for the wrong chunk text | confirmed | High |
| 2 | Watcher | Lost inotify events (queue overflow) are ignored, so the index drifts from the files | confirmed by reading `notify` 9 | High |
| 3 | Embeddings | A model change goes unnoticed when nothing is pending, so old vectors are queried with the new model | confirmed | High |
| 4 | Edit | `replace_section` treats `#` lines inside fenced code as headings and corrupts the note | confirmed | Medium-high |
| 5 | Search | Semantic search with a folder, tag or type filter (or with several projects) can return nothing | confirmed | Medium |
| 6 | Read | `read` returns the indexed checksum with the on-disk content | confirmed | Medium |
| 7 | Index schema | Any binary with a different `SCHEMA_VERSION` drops the index, including an older one and one-shot CLI commands | confirmed by reading | Medium (latent) |
| 8 | Embeddings | No timeout on the worker: a hung worker blocks every semantic and auto search | suspected | Medium |
| 9 | Hook | Duplicate prompt words can satisfy the "two distinct words" rule | confirmed by reading | Low-medium |
| 10 | Parse | `first_h1` takes a `# ` line inside fenced code as the title | confirmed | Low-medium |
| 11 | Move | Check-then-rename can overwrite a file created in between | suspected | Low |
| 12 | Parse | `links.dedup()` only removes adjacent duplicates | confirmed by reading | Low |
| 13 | Embeddings | One text that crashes the worker stalls the whole embedding queue | suspected | Low |
| 14 | CI | `--no-default-features` is never built or tested in CI | confirmed | Low |
| 15 | MCP | Tool annotations mark `write`, `edit` and `move` as non-destructive | confirmed by reading | Low |

### 1. A vector can be stored for the wrong chunk text (confirmed)

`chunks.id` is an `INTEGER PRIMARY KEY` without `AUTOINCREMENT`, so SQLite reuses the
highest ids after they are deleted. `embed_pending` reads a batch, releases the store
lock while the worker computes, then calls `store_vectors`. That function only checks
that the chunk id still exists. If the most recently indexed note is edited while the
worker runs (an agent appending to a log, an editor autosave), `upsert` deletes its
chunks and inserts new ones with the **same ids**. The old text's vector is then stored
for the new text and the chunk is marked `embedded = 1`, so it is never corrected until
the note changes again. Semantic search then ranks that section by stale content.

Test: upsert a note, take `pending_chunks`, upsert new text for it, call `store_vectors`
with the old ids, and assert that something is still pending. Today nothing is.

### 2. Lost watcher events are ignored (confirmed by reading `notify` 9)

On `IN_Q_OVERFLOW` the `notify` inotify backend emits an `EventKind::Other` event that
has the `Rescan` flag and **no paths**. A failed watch arrives as `Err(..)`.
`watch::collect` keeps only event paths and drops errors, so in both cases nothing is
re-indexed. A large `git pull`, a checkout or a sync tool that touches thousands of
files can overflow the queue (the default `max_queued_events` is 16384). The index then
silently misses changes until the next restart. The fix is to rescan every project
whenever an event needs a rescan or the watcher reports an error.

### 3. A model change goes unnoticed (confirmed)

`Store::ensure_vectors` is the only place that compares the indexed model with the
configured one, and it runs only after the worker has embedded a batch. After a restart
with a different `embed.model`, `embed_pending` returns early when no chunk is pending,
which is the normal state. The old vectors stay, and every semantic or hybrid query is
embedded with the new model and compared against the old model's vectors. If the
dimensions match, the result is meaningless ranking; if they differ, sqlite-vec errors.
`Engine::search` propagates the error from `search::semantic` even in `auto` mode, so the
text results are lost too.

Test: index with vectors for `old-model`, open an engine configured for `new-model`, run
`embed_pending`, and see that `embed_model` is still `old-model`.

### 4. `replace_section` corrupts notes with fenced code (confirmed)

`replace_section` finds headings with a plain `#` prefix test and does not track code
fences, unlike `note::chunk`. A shell or Python comment inside a fenced block ends the
section early. For `## Setup` holding a fenced block with `# install`, replacing the
section produced:

```text
## Setup

new

# install
make
```  <- orphaned closing fence
old tail
```

The old content stays and the fences become unbalanced, which breaks the rendering of
the rest of the note. A section whose heading text matches a comment can also be
matched inside the code block.

### 5. Semantic search starves under filters (confirmed)

`search::semantic` runs KNN with `k = max(limit * 8, 40)` over the vectors of **every**
project, then applies the project, type, tag and folder filters. When more than `k`
chunks elsewhere are closer to the query, a perfectly good match inside the filter
(similarity 0.8 in the test) is never returned. Hybrid search hides this partly through
its text half, but `mode=semantic` and filtered queries return nothing. The fix is to
widen `k` adaptively while the filtered result is short, up to the number of vectors or
the sqlite-vec limit.

### 6. `read` returns a checksum that does not match its content (confirmed)

`Engine::read` returns `row.checksum` from the index together with the file read from
disk. After an outside edit, the index lags by the watcher's settle time (or by much
longer, see finding 2). The agent's next guarded `edit` then fails with "changed since
you read it" even though nothing changed after the read. The fix is to hash the
returned content.

### 7. Schema version mismatch drops the index in both directions (confirmed by reading)

`Store::migrate` drops and recreates every table whenever `user_version` differs from
`SCHEMA_VERSION`, **including when the file is newer**. `Store::open` is used by every
CLI command (`status`, `search`, `tool`, `index`), not only by the daemon. Once the
schema changes for the first time, two things become possible. A one-shot command from
a newer build wipes the tables under a running older daemon, whose statements then fail
until restart. An older binary still on `PATH` downgrades the index, which then
rebuilds and re-embeds on the next start of the new one. The fix is to refuse to open
an index newer than the binary, with a clear message, and to keep the rebuild for older
indexes.

### 8. No timeout on the embedding worker (suspected)

`Embedder::spawn` and `roundtrip` block on `read_line` with no deadline while holding the
`embedder` mutex. A worker stuck on startup (a model download over a stalled network) or
during encoding blocks background embedding. It also blocks every `auto` and `hybrid`
search, which waits on the same mutex instead of falling back to text. Only four
blocking threads serve HTTP, so a few such searches can stall the whole server.

### 9. Prompt hook counts duplicate words (confirmed by reading)

`hook::prompt_matches` sorts words by length and then calls `dedup()`, which removes only
adjacent duplicates. In "deploy server deploy" the two `deploy` are separated by
`server` (same length), so `deploy` counts twice. A note that mentions only `deploy` then
passes the "at least two distinct words" filter, and the hook injects noise.

### 10. Title from a `#` line inside code (confirmed)

`note::first_h1` does not skip fenced code. A note without a `title` whose body starts
with a code block containing `# comment` is titled "comment". That changes its
permalink and how `[[links]]` resolve to it.

### 11. `move` can overwrite (suspected)

`move_note` checks `to.exists()` and then calls `rename`, which replaces an existing
target. The write lock orders LessMemory's own operations, but an editor or sync tool
can create the destination in between. A no-clobber primitive (`renameat2` with
`RENAME_NOREPLACE`, or `link` plus `unlink`) closes the gap.

### 12. Duplicate link rows (confirmed by reading)

`extract_structure` calls `links.dedup()`, which only removes consecutive duplicates. A
note that links to `[[A]]` twice in separate paragraphs stores two rows, and `context`
lists the link twice. `incoming` hides it with `DISTINCT`, but `outgoing` does not.

### 13. Poison batch (suspected)

If one chunk deterministically crashes the worker (a tokenizer bug on an exotic input),
the whole batch of 64 fails. Every later kick retries the same batch first, so nothing
else is ever embedded. Bisecting a failed batch would isolate the bad chunk.

No concrete trigger was found. In the compact tokenizer, the Viterbi `expect` holds
because every character boundary is reachable (a piece or the unknown fallback), and
the row index is bounded by the `id_bound <= rows` check done at load time. The risk
is therefore limited to the `tokenizers` fallback path and to future changes.

### 14. CI does not build without the `embed` feature (confirmed)

The README documents `--no-default-features` as a supported install, but CI only builds
the default features. It builds cleanly today, but nothing prevents a regression.

### 15. Tool annotations understate destructiveness (confirmed by reading)

In MCP, `destructiveHint` defaults to `true` for non-read-only tools. `mcp::tool` sets it
to `false` for everything except `delete`, yet `write` with `overwrite`, `edit` with
`replace_all` and `move` can all discard content. `openWorldHint` (should be `false`) is
not set either. Clients may use these hints for approval prompts, so changing them is a
user-facing decision (see "Needs a decision").

## Other observations

**Security.** The posture is good for a local tool. Notes are injected into agent
context by the hooks and returned by tools, so anything written to memory, including by
another agent, is a prompt-injection surface. That is inherent to shared memory and
worth a sentence in the README. The `Bearer` scheme is compared case-sensitively (RFC
7235 says schemes are case-insensitive). There is no limit on concurrent connections;
the server binds to loopback by default, so this is minor.

**Performance.** Fine at the current scale. Every edit deletes and re-inserts all of a
note's chunks, so an append to a long log re-embeds every section. Keeping chunks whose
text did not change would cut embedding work for append-heavy notes. `incoming` uses
`target_key = ? OR target = ? COLLATE NOCASE`, which prevents index use on `links`;
`list_paths` and the folder filter use `substr` rather than a range on the path index.
Neither matters below tens of thousands of notes.

**Dead or unused data.** `facts.tags` and `notes.meta` are written on every upsert and
never read. Fact tags in particular are parsed and then lost to every tool.

**Tests and coverage.** `note`, `paths`, the server's host and origin checks, the
indexer's symlink handling and the embedder's file parsing are well covered. There are
no tests against a real store for `Store::resolve*`, `outgoing`, `incoming`,
`search::text` (the AND-then-OR fallback, filters) or `mcp::dispatch` (argument parsing
and output format), and the watcher has no behavioural test.

**Docs and DX.** The README is accurate. It does not say that CLI commands open the same
index as the daemon, or that a schema change rebuilds the index. `lessmemory status`
shows no per-project counts of stale or broken state, such as unresolved links or
duplicate titles.

## Proposals

### Fixes

| ID | Proposal | Finding | Value | Effort | Risk |
|----|----------|---------|-------|--------|------|
| F1 | Rescan all projects when the watcher reports overflow or an error | 2 | High | S | Low |
| F2 | `store_vectors` only stores a vector if the chunk text it was computed from is unchanged | 1 | High | S | Low |
| F3 | Invalidate vectors when the configured model differs from the indexed one; in `auto`, fall back to text on any semantic failure | 3 | High | S | Low |
| F4 | Track code fences in `replace_section` | 4 | Medium-high | S | Low |
| F5 | Widen semantic KNN `k` adaptively under filters | 5 | Medium | S | Low |
| F6 | `read` returns the checksum of the returned content | 6 | Medium | XS | Low |
| F7 | Refuse to open an index newer than the binary instead of dropping it | 7 | Medium | S | Low |
| F8 | Deadlines for the worker handshake and responses; kill a hung worker | 8 | Medium | M | Medium |
| F9 | Deduplicate prompt words properly in the prompt hook | 9 | Low-medium | XS | Low |
| F10 | Skip fenced code in `first_h1`; full dedup of links | 10, 12 | Low-medium | XS | Low; titles of affected notes change |
| F11 | No-clobber `move` | 11 | Low | S | Low |
| F12 | Bisect a failed embedding batch to isolate a poison chunk | 13 | Low | M | Low |

### Tests, CI, docs

| ID | Proposal | Value | Effort | Risk |
|----|----------|-------|--------|------|
| T1 | CI: clippy and test with `--no-default-features` | Low-medium | XS | None |
| T2 | Integration tests for `mcp::dispatch`, `search::text` and `Store` lookups against a real temporary store | Medium | M | None |
| D1 | README: CLI and daemon share the index; schema changes rebuild it; memory content is agent input (prompt-injection note) | Low | XS | None |

### New directions

| ID | Direction | Value | Effort | Risk |
|----|-----------|-------|--------|------|
| N1 | **Memory hygiene ("doctor").** A read-only report of unresolved `[[links]]`, duplicate titles and permalinks (which already make `edit`, `move` and `delete` refuse an identifier), empty notes, and, with vectors, near-duplicate notes (cosine above about 0.9 between whole-note centroids). A shared memory written by many agents accumulates near duplicates; this turns that into a list someone can act on. Start as a CLI command, and expose it as an MCP tool later. | High | M | Low (read-only) |
| N2 | **Structured fact queries.** Facts (`- [decision] ...`) and their `#tags` are parsed and stored, but no tool can query them. A `facts` query ("every `[decision]` tagged `#release`", "all `[gotcha]` under `infra/`") would make the structured layer useful, at low cost: the table exists. | High | S-M | Low; adds tool surface |
| N3 | **Provenance and history.** Record which client wrote or edited a note (MCP `clientInfo`, or a header), and optionally commit the notes directory to git after writes. That gives an audit trail and undo for a memory shared by many agents. | Medium-high | M | Medium; touches the notes directory |
| N4 | **Scoped tokens.** Several tokens, each limited to some projects and optionally read-only, so one server can be shared between trusted writers and read-only consumers. | Medium | M | Medium; security-sensitive |

## Needs a decision (not implemented)

- **F8 deadlines**: picking a timeout is a policy choice. A first download of a large
  model can legitimately take minutes, so the handshake deadline needs either a
  generous default or a config key.
- **Tool annotations (finding 15)**: correcting `destructiveHint` can change how clients
  prompt for approval.
- **N1 and N2 as MCP tools**: every tool adds to every agent's context; whether to expose
  them, or keep them CLI-only, is a product call.
- **N3 and N4**: both change what the server stores or who can do what.
- Default model, `min_similarity` and slug or permalink rules: unchanged on purpose.
