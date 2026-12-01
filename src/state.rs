//! `~/.local/state/imla/state.toml`: what the daemon remembers between runs.
//! Kept apart from the config so a config managed by dotfiles never drifts.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct State {
    /// The language selected last; one of `languages.list`.
    pub language: Option<String>,
    /// Whether parts are pasted live at pauses (overrides config default).
    #[serde(alias = "live_cut")]
    pub live_paste: Option<bool>,
}

impl State {
    pub fn path() -> PathBuf {
        crate::paths::state_dir().join("state.toml")
    }

    /// The saved state; a missing or unreadable file is a fresh start.
    pub fn load_from(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        toml::from_str(&text).unwrap_or_else(|e| {
            tracing::warn!("ignoring {}: {e}", path.display());
            Self::default()
        })
    }

    /// Written atomically, so a crash never leaves half a file.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        let dir = path.parent().context("state path has no directory")?;
        std::fs::create_dir_all(dir)?;
        let tmp = path.with_extension("toml.part");
        std::fs::write(&tmp, toml::to_string(self)?)?;
        std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_tolerates_garbage() {
        let dir = std::env::temp_dir().join(format!("imla-state-{}", std::process::id()));
        let path = dir.join("state.toml");
        assert_eq!(State::load_from(&path), State::default());
        let s = State {
            language: Some("ar".into()),
            live_paste: Some(true),
        };
        s.save_to(&path).unwrap();
        assert_eq!(State::load_from(&path), s);
        std::fs::write(&path, "language = [").unwrap();
        assert_eq!(State::load_from(&path), State::default());
        std::fs::remove_dir_all(&dir).ok();
    }
}
