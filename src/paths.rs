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
/// note. The temporary file is created exclusively (never following a symlink),
/// flushed to disk before the rename, and the directory entry is synced after it,
/// so a crash leaves either the old or the new content. An existing file's
/// permission bits are kept.
pub fn atomic_write(path: &Path, content: &str) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(dir)?;
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("note");
    let tmp = dir.join(format!(
        ".{file_name}.{}.{}.lessmemory-tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let mode = std::fs::symlink_metadata(path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.permissions().mode() & 0o7777);
    let written = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp)?;
        if let Some(mode) = mode {
            file.set_permissions(std::fs::Permissions::from_mode(mode))?;
        }
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

/// Rename `from` to `to`, failing with `AlreadyExists` instead of replacing an
/// existing `to`. A check followed by `rename` leaves a window in which another
/// program (an editor, a sync tool) can create `to` and lose it; this has none.
///
/// Uses `renameat2(RENAME_NOREPLACE)` where available. Filesystems without it get
/// `link` + `unlink`, which is equally no-clobber (both names exist for an
/// instant), and as a last resort a plain check-then-rename.
pub fn rename_no_clobber(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = |p: &Path| std::ffi::CString::new(p.as_os_str().as_bytes());
        let (src, dst) = (c(from)?, c(to)?);
        // SAFETY: both pointers are valid NUL-terminated strings that outlive the
        // call; AT_FDCWD makes relative paths resolve like `rename`.
        let rc = unsafe {
            libc::renameat2(
                libc::AT_FDCWD,
                src.as_ptr(),
                libc::AT_FDCWD,
                dst.as_ptr(),
                libc::RENAME_NOREPLACE,
            )
        };
        if rc == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if !matches!(err.raw_os_error(), Some(libc::EINVAL | libc::ENOSYS)) {
            return Err(err);
        }
    }
    match std::fs::hard_link(from, to) {
        Ok(()) => std::fs::remove_file(from),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(e),
        Err(_) => {
            if to.symlink_metadata().is_ok() {
                return Err(std::io::ErrorKind::AlreadyExists.into());
            }
            std::fs::rename(from, to)
        }
    }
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

    #[test]
    fn atomic_write_ignores_planted_symlink() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("victim");
        std::fs::write(&target, "untouched").unwrap();
        // Old fixed temp name, plus a few that a guess might hit.
        symlink(&target, root.path().join(".n.md.lessmemory-tmp")).unwrap();
        for pid in 0..3 {
            symlink(
                &target,
                root.path()
                    .join(format!(".n.md.{}.{pid}.lessmemory-tmp", std::process::id())),
            )
            .unwrap();
        }
        let note = root.path().join("n.md");
        atomic_write(&note, "hello").unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "untouched");
        assert!(!std::fs::symlink_metadata(&note).unwrap().is_symlink());
        assert_eq!(std::fs::read_to_string(&note).unwrap(), "hello");
    }

    #[test]
    fn rename_never_replaces_an_existing_file() {
        let root = tempfile::tempdir().unwrap();
        let (a, b) = (root.path().join("a.md"), root.path().join("b.md"));
        std::fs::write(&a, "a").unwrap();
        std::fs::write(&b, "b").unwrap();
        let err = rename_no_clobber(&a, &b).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "a");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "b");
        let c = root.path().join("c.md");
        rename_no_clobber(&a, &c).unwrap();
        assert!(!a.exists());
        assert_eq!(std::fs::read_to_string(&c).unwrap(), "a");
    }

    #[test]
    fn atomic_write_preserves_mode() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let note = root.path().join("n.md");
        std::fs::write(&note, "a").unwrap();
        std::fs::set_permissions(&note, std::fs::Permissions::from_mode(0o600)).unwrap();
        atomic_write(&note, "b").unwrap();
        let mode = std::fs::metadata(&note).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(std::fs::read_to_string(&note).unwrap(), "b");
    }
}
