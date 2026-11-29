//! Turning agent-supplied names into paths that are guaranteed to stay inside a
//! project directory. Every write, move and delete goes through here.

use std::path::{Component, Path, PathBuf};

use anyhow::{Result, bail};

/// Validate a project-relative path such as `area/topic/note.md`.
///
/// Rejects absolute paths, `..`, empty segments, hidden segments and anything that
/// is not a `.md` file. Returns the normalized relative path using `/` separators.
pub fn relative_note_path(raw: &str) -> Result<String> {
    let raw = raw.trim().trim_start_matches("./");
    if raw.is_empty() {
        bail!("empty path");
    }
    let path = Path::new(raw);
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(seg) => {
                let seg = seg
                    .to_str()
                    .ok_or_else(|| anyhow::anyhow!("path is not UTF-8"))?;
                if seg.starts_with('.') {
                    bail!("hidden path segments are not allowed: {raw}");
                }
                parts.push(seg);
            }
            Component::CurDir => {}
            _ => bail!("path must be relative and stay inside the project: {raw}"),
        }
    }
    let joined = parts.join("/");
    if !joined.ends_with(".md") {
        bail!("notes must be .md files: {raw}");
    }
    Ok(joined)
}

/// Validate a folder (may be empty for the project root).
pub fn relative_folder(raw: &str) -> Result<String> {
    let raw = raw.trim().trim_matches('/');
    if raw.is_empty() {
        return Ok(String::new());
    }
    let probe = relative_note_path(&format!("{raw}/x.md"))?;
    Ok(probe.trim_end_matches("/x.md").to_string())
}

/// Join a validated relative path onto the root and verify, after resolving any
/// symlinks in existing ancestors, that the result is still under the root.
pub fn contained(root: &Path, rel: &str) -> Result<PathBuf> {
    let full = root.join(rel);
    let root_real = root.canonicalize()?;
    let mut probe = full.as_path();
    while !probe.exists() {
        probe = match probe.parent() {
            Some(p) => p,
            None => break,
        };
    }
    if probe.exists() {
        let real = probe.canonicalize()?;
        if !real.starts_with(&root_real) {
            bail!("path escapes the project directory: {rel}");
        }
    }
    Ok(full)
}

/// Write via a temporary file and rename, so readers never observe a half-written
/// note and a crash leaves either the old or the new content.
pub fn atomic_write(path: &Path, content: &str) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("note");
    let tmp = path.with_file_name(format!(".{file_name}.lessmemory-tmp"));
    std::fs::write(&tmp, content)?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_escapes() {
        assert!(relative_note_path("../x.md").is_err());
        assert!(relative_note_path("/etc/x.md").is_err());
        assert!(relative_note_path("a/../../x.md").is_err());
        assert!(relative_note_path(".git/x.md").is_err());
        assert!(relative_note_path("a/b.txt").is_err());
        assert_eq!(relative_note_path("./a/b.md").unwrap(), "a/b.md");
        assert_eq!(relative_folder("/a/b/").unwrap(), "a/b");
        assert_eq!(relative_folder("").unwrap(), "");
    }

    #[test]
    fn rejects_symlink_escape() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join("link")).unwrap();
        assert!(contained(root.path(), "link/x.md").is_err());
        assert!(contained(root.path(), "fine/x.md").is_ok());
    }
}
