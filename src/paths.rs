//! XDG locations, all under an `imla` directory.

use std::path::PathBuf;

fn under(base: Option<PathBuf>, fallback: &str) -> PathBuf {
    base.unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(fallback))
        .join("imla")
}

pub fn config_dir() -> PathBuf {
    under(dirs::config_dir(), ".config")
}

/// Written by the daemon: current language, portal tokens.
pub fn state_dir() -> PathBuf {
    under(dirs::state_dir(), ".local/state")
}

/// History database and recordings.
pub fn data_dir() -> PathBuf {
    under(dirs::data_dir(), ".local/share")
}

/// Per-user runtime directory (falls back to the system temp dir).
pub fn runtime_dir() -> PathBuf {
    dirs::runtime_dir().unwrap_or_else(std::env::temp_dir)
}

/// The daemon's control socket.
pub fn socket() -> PathBuf {
    runtime_dir().join("imla.sock")
}
