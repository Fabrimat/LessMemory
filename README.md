# LessMemory

A tiny, local-first memory for AI agents. Your knowledge lives in plain Markdown
files; LessMemory indexes them and serves search, read and write tools over the
[Model Context Protocol](https://modelcontextprotocol.io) to Claude Code, Codex
and any other MCP client.

It is built to sit in the background all day and cost (almost) nothing:

| State | Resident memory | CPU |
|---|---|---|
| Idle daemon | ~10 MB | 0 wakeups, 0 CPU ticks |
| Under load (300 writes + 200 text searches) | ~12 MB peak | |
| Semantic search | daemon ~12-13 MB, plus an embedding worker that exits after 60 s idle | |
| Embedding worker, `potion-multilingual-128M` (default) | ~20 MB steady, ~32 MB peak while loading | load ~0.6 s |
| Embedding worker, `potion-base-8M` | ~16 MB steady, ~27 MB peak while loading | load ~0.1 s |

Measured with [`scripts/measure.sh`](scripts/measure.sh) on Linux x86_64; run it
yourself, numbers depend on your notes and model.

## How it works

- **Markdown is the source of truth.** Notes are ordinary `.md` files with optional
  YAML frontmatter. Edit them with any editor, keep them in git. The index is
  derived state and can be deleted at any time.
- **One SQLite file** holds the index: FTS5 for keyword search (BM25) and
  [sqlite-vec](https://github.com/asg017/sqlite-vec) for vectors. Nothing is kept
  in process memory; reads come from the OS page cache.
- **Embeddings run out of process.** The daemon never loads a model. When vectors
  are needed it starts `lessmemory embed-worker`, which loads a
  [Model2Vec](https://github.com/MinishLab/model2vec) static model (memory-mapped)
  and exits after a configurable idle period, returning all of its memory.
- **Hybrid search.** Keyword and semantic rankings are fused with reciprocal rank
  fusion. Search ranks sections, not whole files.
- **No polling.** File changes arrive through inotify, background work is driven
  by channels, and freed heap is handed back to the OS once things are quiet.

## Install

```sh
cargo install --git https://github.com/Fabrimat/LessMemory
# or: cargo build --release && cp target/release/lessmemory ~/.local/bin/
```

Without semantic search (smaller binary, no model download):

```sh
cargo install --git https://github.com/Fabrimat/LessMemory --no-default-features
```

## Configure

`~/.config/lessmemory/config.toml` (every key is optional; see
[`examples/config.toml`](examples/config.toml)):

```toml
default_project = "main"

[projects]
main = "~/memory"

[server]
bind = "127.0.0.1:8765"
# token = "..."     # bearer token; required if you bind beyond loopback

[embed]
enabled = true
model = "minishlab/potion-multilingual-128M"   # or potion-base-8M for English only
idle_timeout_secs = 60
# min_similarity = 0.2     # semantic relevance cutoff, see below
```

`embed.min_similarity` is the minimum cosine similarity (shown as the score in
semantic results) for a semantic hit to be returned; nearest-neighbour search
always yields something, so without it every query matches. It does not affect
keyword hits in hybrid mode. The default 0.2 was calibrated on a small mixed
Italian/English corpus with `potion-multilingual-128M`: paraphrased queries
scored 0.17 to 0.71 for the right note (mostly above 0.3), while nonsense
queries peaked around 0.25, so no value separates them perfectly and 0.2
favours recall (the fused ranking pushes weak hits down anyway). Static models
are noisy; `potion-base-8M` scores differently and is best used with about 0.3.

## Run

```sh
lessmemory serve            # HTTP MCP endpoint at http://127.0.0.1:8765/mcp
lessmemory serve --stdio    # MCP over stdio, for hosts that spawn servers
lessmemory index            # one-off index (+ embeddings)
lessmemory search "release checklist"
lessmemory status
```

A systemd user unit with resource ceilings is in
[`examples/lessmemory.service`](examples/lessmemory.service). It also supports
socket activation (`LISTEN_FDS`).

## Connect your agents

**Claude Code**: add the server (`claude mcp add --transport http lessmemory
http://127.0.0.1:8765/mcp`, or [`examples/mcp.json`](examples/mcp.json)).

**Codex**: see [`examples/codex-config.toml`](examples/codex-config.toml).

### Make it automatic

Agents forget to use tools they are not reminded of. Two hooks fix that; both read
the index directly (read-only, keyword search only) and finish in about 10 ms:

- `lessmemory hook session-start` injects a short brief: how to use the memory,
  the notes filed under the current repository's folder, and recent changes.
  Linked git worktrees are mapped back to the main repository name.
- `lessmemory hook prompt` injects up to three notes that clearly match the
  user's message, and nothing otherwise.

Claude Code: [`examples/claude-settings.json`](examples/claude-settings.json).
Codex: [`examples/codex-hooks.json`](examples/codex-hooks.json). Hooks never fail
the agent: on any error they print nothing and exit 0.

## Tools

| Tool | Purpose |
|---|---|
| `search` | Ranked search: `auto`, `text`, `semantic` or `hybrid`; filters by type, tag, folder |
| `read` | Full note, with a checksum for guarded edits |
| `write` | Create a note (refuses to overwrite unless asked) |
| `edit` | `append`, `prepend`, `replace`, `replace_section`, `replace_all`, optional checksum guard |
| `context` | Facts, outgoing links and backlinks of a note |
| `list` | Notes and subfolders of a folder |
| `recent` | Notes changed in the last N days |
| `move`, `delete` | File operations, confined to the project directory |
| `projects` | Configured projects and note counts |

The note syntax (facts, links, sections) is described in
[`docs/FORMAT.md`](docs/FORMAT.md).

## Security

- Binds to loopback by default. Binding to any non-loopback address (including
  socket activation) without `server.token` (or `LESSMEMORY_TOKEN`) is refused at
  startup; requests must then send `Authorization: Bearer`. An empty token counts as unset.
- Scoped tokens: `[[server.tokens]]` entries add named tokens, each optionally
  limited to some `projects` and/or `read_only` (a read-only token does not even
  see the tools that change notes). `server.token` keeps full access. Secrets can
  come from the environment with `token_env`. See
  [`examples/config.toml`](examples/config.toml).
- Without a token, requests whose `Host` or `Origin` is not localhost, 127.0.0.1 or
  [::1] are refused (DNS rebinding defense).
- JSON-RPC batch arrays are rejected (batching was removed from MCP).
- Every path from a tool call is validated: no absolute paths, no `..`, no hidden
  segments, no symlink escapes, `.md` only. Writes are atomic.

## History

Every change made through LessMemory is logged with who made it (the scoped
token's name, `default` for `server.token`, `cli` for the command line), for
example `lessmemory: alice edit (append) main:ops/release.md`.

With `[history] git = true`, each change is also committed at once to the git
repository holding the project, touching only that change's paths, with the caller
as the commit author (and an `Agent:` trailer). `git log --format='%an %ad %s' --
<note>` then shows who wrote what. Changes made outside LessMemory are not
committed; a periodic `git add -A && git commit` (cron or a systemd timer) keeps
working alongside and picks them up. If git is busy, the change is left for that
commit; a failed commit never fails the tool call. Commits are not signed unless
`sign = true`, since signing may wait for a passphrase.

## License

MIT
