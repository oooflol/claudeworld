//! The RON files of a world directory: written atomically, and set aside instead of overwritten
//! when they cannot be read.

use anyhow::{Context, Result};
use std::path::Path;

/// Hands the text of `path` to `load`; whether there was a file and it loaded. A file that cannot
/// be read is renamed to `<name>.ron.bad`, so that the next save does not overwrite it.
pub fn load_or_set_aside(path: &Path, load: impl FnOnce(&str) -> Result<()>) -> bool {
    if !path.exists() {
        return false;
    }
    let text = std::fs::read_to_string(path).context("cannot read the file");
    match text.and_then(|text| load(&text)) {
        Ok(()) => true,
        Err(e) => {
            let aside = path.with_extension("ron.bad");
            tracing::error!(
                "cannot load {}: {e:#}; moved to {}",
                path.display(),
                aside.display()
            );
            if let Err(e) = std::fs::rename(path, &aside) {
                tracing::error!("cannot set {} aside: {e}", path.display());
            }
            false
        }
    }
}

/// Writes `text` to `path` in one step: a crash leaves the old file or the new one.
pub fn write(path: &Path, text: &str) -> Result<()> {
    let tmp = path.with_extension("ron.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// An empty directory for the test `name`.
#[cfg(test)]
pub(crate) fn test_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("cw_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("test directory");
    dir
}
