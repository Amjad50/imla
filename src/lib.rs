//! imla: fast, light voice dictation for Linux.

/// The desktop's name for imla (portals, notifications, the desktop file).
pub const APP_ID: &str = "io.github.amjad50.imla";

pub mod audio;
pub mod clean;
pub mod config;
pub mod daemon;
pub mod hotkeys;
pub mod install;
pub mod ipc;
pub mod output;
pub mod overlay;
pub mod paths;
pub mod polish;
pub mod recorder;
pub mod setup;
pub mod sound;
pub mod state;
pub mod store;
pub mod stt;
pub mod tray;
pub mod vad;
