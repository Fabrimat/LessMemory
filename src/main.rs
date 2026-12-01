//! lessmemory: a tiny, local-first Markdown memory server for AI agents.

mod config;
mod doctor;
mod embed;
mod engine;
mod facts;
mod hook;
mod indexer;
mod mcp;
mod note;
mod paths;
mod search;
mod server;
mod store;
mod watch;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use serde_json::json;

use crate::config::Config;
use crate::engine::Engine;

#[derive(Parser)]
#[command(
    name = "lessmemory",
    version,
    about = "Markdown memory for AI agents, served over MCP"
)]
struct Cli {
    /// Path to config.toml (default: $LESSMEMORY_CONFIG or ~/.config/lessmemory/config.toml).
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the MCP server (HTTP by default), watching projects for changes.
    Serve {
        /// Speak MCP over stdin/stdout instead of HTTP.
        #[arg(long)]
        stdio: bool,
        /// Override the bind address from the config.
        #[arg(long)]
        bind: Option<String>,
    },
    /// Index all projects now (also computes pending embeddings).
    Index {
        /// Re-parse every file even if unchanged.
        #[arg(long)]
        rebuild: bool,
        /// Skip computing embeddings.
        #[arg(long)]
        no_embed: bool,
    },
    /// Search from the command line.
    Search {
        query: Vec<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long, default_value = "text")]
        mode: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Call any MCP tool directly with JSON arguments.
    Tool {
        name: String,
        #[arg(default_value = "{}")]
        args: String,
    },
    /// Show index and embedding status.
    Status,
    /// Report broken links, duplicate titles and permalinks, empty notes and
    /// near-duplicate notes (read-only; prints JSON).
    Doctor {
        #[arg(long)]
        project: Option<String>,
        /// Cosine similarity from which two notes count as near duplicates.
        #[arg(long, default_value_t = 0.92)]
        similarity: f32,
    },
    /// List facts (`- [category] text #tag` lines) across notes (read-only; prints JSON).
    Facts {
        #[arg(long)]
        project: Option<String>,
        /// Fact category, case-insensitive (e.g. decision, gotcha).
        #[arg(long)]
        category: Option<String>,
        /// A #tag on the fact, or a frontmatter tag of its note.
        #[arg(long)]
        tag: Option<String>,
        /// Only notes under this folder.
        #[arg(long)]
        folder: Option<String>,
        /// Case-insensitive text the fact must contain.
        #[arg(long)]
        contains: Option<String>,
        #[arg(long, default_value_t = 200)]
        limit: usize,
    },
    /// Agent hook entry points (read the hook payload on stdin).
    Hook {
        #[command(subcommand)]
        event: HookEvent,
        #[arg(long, global = true)]
        project: Option<String>,
        /// Print plain text instead of hook JSON.
        #[arg(long, global = true)]
        plain: bool,
    },
    /// Internal: the on-demand embedding worker process.
    #[command(hide = true)]
    EmbedWorker {
        #[arg(long)]
        model: String,
        #[arg(long, default_value_t = 60)]
        idle_timeout: u64,
    },
}

#[derive(Subcommand)]
enum HookEvent {
    /// Brief the agent at session start.
    SessionStart,
    /// Surface notes matching the user's prompt.
    Prompt,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::EmbedWorker {
            model,
            idle_timeout,
        } => embed::run_worker(&model, idle_timeout),
        Command::Hook {
            event,
            project,
            plain,
        } => {
            // Hooks must never fail the agent: even a bad config exits 0 silently.
            let Ok(config) = Config::load(cli.config.as_deref()) else {
                return Ok(());
            };
            let event = match event {
                HookEvent::SessionStart => hook::Event::SessionStart,
                HookEvent::Prompt => hook::Event::Prompt,
            };
            hook::run(&config, event, project.as_deref(), plain)
        }
        command => {
            let config = Config::load(cli.config.as_deref())?;
            run(config, command)
        }
    }
}

fn run(config: Config, command: Command) -> Result<()> {
    match command {
        Command::Serve { stdio, bind } => {
            let bind = bind.unwrap_or_else(|| config.server.bind.clone());
            let engine = Engine::open(config)?;
            let report = engine.scan_all(false)?;
            eprintln!("lessmemory: index ready {report}");
            let _watcher = watch::start(engine.clone())?;
            engine.start_housekeeping();
            if stdio {
                server::serve_stdio(engine)
            } else {
                server::serve_http(engine, &bind)
            }
        }
        Command::Index { rebuild, no_embed } => {
            let engine = Engine::open(config)?;
            let report = engine.scan_all(rebuild)?;
            let embedded = if no_embed { 0 } else { engine.embed_pending()? };
            engine.store().compact_idle()?;
            println!("{}", json!({ "scan": report, "embedded_chunks": embedded }));
            Ok(())
        }
        Command::Search {
            query,
            project,
            mode,
            limit,
        } => {
            let engine = Engine::open(config)?;
            let args = json!({ "query": query.join(" "), "project": project, "mode": mode, "limit": limit });
            println!("{}", mcp::dispatch(&engine, "search", &args)?);
            Ok(())
        }
        Command::Tool { name, args } => {
            let engine = Engine::open(config)?;
            let args: serde_json::Value = serde_json::from_str(&args)?;
            println!("{}", mcp::dispatch(&engine, &name, &args)?);
            Ok(())
        }
        Command::Status => {
            let engine = Engine::open(config)?;
            let mut status = engine.status()?;
            status["projects"] = engine.projects()?;
            println!("{}", serde_json::to_string_pretty(&status)?);
            Ok(())
        }
        Command::Doctor {
            project,
            similarity,
        } => {
            let (project, _) = config.project(project.as_deref())?;
            let store = open_index_readonly(&config)?;
            let report = doctor::report(&store, project, similarity)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Facts {
            project,
            category,
            tag,
            folder,
            contains,
            limit,
        } => {
            let (project, _) = config.project(project.as_deref())?;
            let store = open_index_readonly(&config)?;
            let query = facts::Query {
                category,
                tag,
                folder,
                contains,
                limit,
            };
            let found = facts::query(&store, project, &query)?;
            println!("{}", serde_json::to_string_pretty(&found)?);
            Ok(())
        }
        Command::Hook { .. } | Command::EmbedWorker { .. } => unreachable!("handled in main"),
    }
}

/// The index, read-only: never migrates it, and never blocks a running daemon.
fn open_index_readonly(config: &Config) -> Result<store::Store> {
    let db = config.db_path();
    if !db.exists() {
        anyhow::bail!("no index at {}; run `lessmemory index` first", db.display());
    }
    store::Store::open_readonly(&db)
}
