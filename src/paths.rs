//! XDG locations, all under an `imla` directory.

use std::path::PathBuf;

fn under(base: Option<PathBuf>, fallback: &str) -> PathBuf {
    base.unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(fallback))
        .join("imla")
}

pub fn config_dir() -> PathBuf {
    under(dirs::config_dir(), ".config")
}
