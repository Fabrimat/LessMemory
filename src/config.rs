//! Configuration: where projects live, where the index lives, how to serve.
//!
//! Read once at startup from `$LESSMEMORY_CONFIG`, or `$XDG_CONFIG_HOME/lessmemory/config.toml`,
//! or `~/.config/lessmemory/config.toml`. Every field has a default, so an absent file
//! gives a working single-project setup rooted at `~/memory`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Project name used when a tool call does not name one.
    pub default_project: String,
    /// Project name -> directory of Markdown notes.
    pub projects: BTreeMap<String, PathBuf>,
    /// Directory holding the SQLite index. Derived state only: safe to delete.
    pub data_dir: PathBuf,
    pub server: ServerConfig,
    pub embed: EmbedConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Address for the HTTP MCP endpoint. Loopback by default on purpose.
    pub bind: String,
    /// Optional bearer token; when set, every HTTP request must carry it. Empty
    /// counts as unset. Required to bind to any non-loopback address.
    pub token: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbedConfig {
    /// Turn semantic search (and the embedding worker) on or off entirely.
    pub enabled: bool,
    /// Model2Vec model: a Hugging Face repo id or a local directory.
    pub model: String,
    /// Seconds of inactivity before the embedding worker process exits.
    pub idle_timeout_secs: u64,
    /// Texts per request sent to the worker.
    pub batch_size: usize,
    /// Minimum cosine similarity for a semantic hit to be returned. Weaker
    /// neighbours are dropped in semantic and hybrid search; text search is unaffected.
    /// 0.2 suits potion-multilingual-128M; potion-base-8M scores differently, use about 0.3.
    pub min_similarity: f32,
    /// Seconds a starting worker may take to load its model, including a first
    /// download from Hugging Face; a worker still silent after that is killed.
    /// 0 waits forever.
    pub startup_timeout_secs: u64,
    /// Seconds a running worker may take to answer one batch before it is
    /// killed. 0 waits forever.
    pub request_timeout_secs: u64,
}

impl Default for Config {
    fn default() -> Self {
        let mut projects = BTreeMap::new();
        projects.insert("main".to_string(), home().join("memory"));
        Self {
            default_project: "main".to_string(),
            projects,
            data_dir: xdg_dir("XDG_DATA_HOME", ".local/share").join("lessmemory"),
            server: ServerConfig::default(),
            embed: EmbedConfig::default(),
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8765".to_string(),
            token: None,
        }
    }
}

impl Default for EmbedConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            model: "minishlab/potion-multilingual-128M".to_string(),
            idle_timeout_secs: 60,
            batch_size: 64,
            min_similarity: 0.2,
            // Generous on purpose: a large model on a slow link takes minutes.
            startup_timeout_secs: 3600,
            // A batch normally takes milliseconds; this only catches a hung worker.
            request_timeout_secs: 300,
        }
    }
}

impl Config {
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let path = match explicit {
            Some(p) => Some(p.to_path_buf()),
            None => std::env::var_os("LESSMEMORY_CONFIG")
                .map(PathBuf::from)
                .or_else(|| {
                    let p = xdg_dir("XDG_CONFIG_HOME", ".config").join("lessmemory/config.toml");
                    p.exists().then_some(p)
                }),
        };
        let mut config: Config = match &path {
            Some(p) => {
                let text = std::fs::read_to_string(p)
                    .with_context(|| format!("reading config {}", p.display()))?;
                toml::from_str(&text).with_context(|| format!("parsing config {}", p.display()))?
            }
            None => Config::default(),
        };
        config.server.token = effective_token(
            config.server.token.take(),
            std::env::var("LESSMEMORY_TOKEN").ok(),
        );
        config.data_dir = expand_tilde(&config.data_dir);
        for dir in config.projects.values_mut() {
            *dir = expand_tilde(dir);
        }
        if !config.projects.contains_key(&config.default_project) {
            bail!(
                "default_project '{}' is not listed under [projects]",
                config.default_project
            );
        }
        Ok(config)
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("index.db")
    }

    /// Resolve an optional project name from a tool call to (name, root).
    pub fn project(&self, name: Option<&str>) -> Result<(&str, &Path)> {
        let name = name
            .filter(|n| !n.is_empty())
            .unwrap_or(&self.default_project);
        match self.projects.get_key_value(name) {
            Some((k, v)) => Ok((k.as_str(), v.as_path())),
            None => bail!(
                "unknown project '{name}'; known projects: {}",
                self.projects.keys().cloned().collect::<Vec<_>>().join(", ")
            ),
        }
    }
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn xdg_dir(var: &str, fallback: &str) -> PathBuf {
    match std::env::var_os(var) {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => home().join(fallback),
    }
}

fn expand_tilde(path: &Path) -> PathBuf {
    match path.strip_prefix("~") {
        Ok(rest) => home().join(rest),
        Err(_) => path.to_path_buf(),
    }
}

/// The token in effect: a non-blank `LESSMEMORY_TOKEN` overrides the config file,
/// and an empty or blank value means "no token", never "accept anything". A blank
/// environment variable (an unset shell variable, `Environment=LESSMEMORY_TOKEN=`)
/// must not erase a token set in the file.
fn effective_token(file: Option<String>, env: Option<String>) -> Option<String> {
    let blank = |t: &String| t.trim().is_empty();
    env.filter(|t| !blank(t)).or(file).filter(|t| !blank(t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_timeouts_default_and_parse() {
        let c: Config = toml::from_str("").unwrap();
        assert_eq!(c.embed.startup_timeout_secs, 3600);
        assert_eq!(c.embed.request_timeout_secs, 300);
        let c: Config =
            toml::from_str("[embed]\nstartup_timeout_secs = 0\nrequest_timeout_secs = 30\n")
                .unwrap();
        assert_eq!(c.embed.startup_timeout_secs, 0);
        assert_eq!(c.embed.request_timeout_secs, 30);
    }

    #[test]
    fn empty_token_is_none() {
        let s = |v: &str| Some(v.to_string());
        assert_eq!(effective_token(s("  "), None), None);
        assert_eq!(effective_token(s(""), s(" ")), None);
        assert_eq!(effective_token(None, None), None);
        // A blank environment variable keeps the file's token.
        assert_eq!(effective_token(s("file"), s("")), s("file"));
        assert_eq!(effective_token(s("file"), s("  ")), s("file"));
        assert_eq!(effective_token(s("file"), s("env")), s("env"));
        assert_eq!(effective_token(None, s("env")), s("env"));
    }
}
