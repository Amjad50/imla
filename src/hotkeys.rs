//! Global hotkeys through the GlobalShortcuts portal (KDE Plasma, Hyprland,
//! GNOME). The desktop owns the keys: users see and change them in its
//! settings, and imla only hears "pressed" and "released".
//!
//! On Hyprland the binding lives in hyprland.conf:
//! `bind = , F9, global, io.github.amjad50.imla:dictate`

use std::time::Duration;

use anyhow::{Context, Result};
use ashpd::desktop::CreateSessionOptions;
use ashpd::desktop::global_shortcuts::{BindShortcutsOptions, GlobalShortcuts, NewShortcut};
use futures_util::StreamExt;
use tokio::sync::mpsc;

use crate::config::Hotkeys;

/// Holding `dictate` at least this long makes it push-to-talk: releasing stops.
const HOLD: Duration = Duration::from_millis(400);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Action {
    /// `dictate` went down.
    DictateDown,
    /// `dictate` came back up after being held for push-to-talk.
    DictateHeldUp,
    NextLanguage,
    Cancel,
}

/// Registers the shortcuts and forwards their presses until the portal goes
/// away. The first time, the desktop may ask the user to confirm the keys.
pub async fn run(keys: &Hotkeys, actions: mpsc::UnboundedSender<Action>) -> Result<()> {
    let wanted = [
        (
            "dictate",
            "Start or stop dictating (hold to talk)",
            Some(keys.dictate.as_str()),
        ),
        (
            "next-language",
            "Switch the dictation language",
            Some(keys.next_language.as_str()),
        ),
        ("cancel", "Cancel the dictation", keys.cancel.as_deref()),
    ];
    let shortcuts: Vec<NewShortcut> = wanted
        .iter()
        .map(|(id, description, trigger)| {
            NewShortcut::new(*id, *description).preferred_trigger(trigger.filter(|t| !t.is_empty()))
        })
        .collect();

    let portal = GlobalShortcuts::new()
        .await
        .context("no GlobalShortcuts portal; bind `imla toggle` in your compositor instead")?;
    let session = portal
        .create_session(CreateSessionOptions::default())
        .await?;
    let bound = portal
        .bind_shortcuts(&session, &shortcuts, None, BindShortcutsOptions::default())
        .await?
        .response()
        .context("the desktop did not bind the shortcuts")?;
    for s in bound.shortcuts() {
        tracing::info!("hotkey {}: {}", s.id(), s.trigger_description());
    }

    let mut down = portal.receive_activated().await?;
    let mut up = portal.receive_deactivated().await?;
    let mut pressed_at = None;
    loop {
        tokio::select! {
            Some(a) = down.next() => {
                let action = match a.shortcut_id() {
                    "dictate" => {
                        pressed_at = Some(a.timestamp());
                        Action::DictateDown
                    }
                    "next-language" => Action::NextLanguage,
                    "cancel" => Action::Cancel,
                    _ => continue,
                };
                let _ = actions.send(action);
            }
            Some(d) = up.next() => {
                if d.shortcut_id() == "dictate"
                    && let Some(at) = pressed_at.take()
                    && d.timestamp().saturating_sub(at) >= HOLD
                {
                    let _ = actions.send(Action::DictateHeldUp);
                }
            }
            else => return Ok(()),
        }
    }
}
