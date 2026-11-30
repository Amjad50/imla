//! Typing text into whatever window has focus.
//!
//! The text is put on both the clipboard and the primary selection, then the
//! paste keys are pressed: Shift+Insert by default, because GUI toolkits
//! paste the clipboard on it and terminals paste the primary selection, so
//! no app needs special casing, and Insert does not move with the keyboard
//! layout the way V does. What was in both selections before is restored by
//! the caller once the pastes are over ([`Saved`]).

use std::io::Read;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use ashpd::desktop::remote_desktop::{
    DeviceType, KeyState, NotifyKeyboardKeycodeOptions, RemoteDesktop, SelectDevicesOptions,
    StartOptions,
};
use ashpd::desktop::{CreateSessionOptions, PersistMode, Session};
use wl_clipboard_rs::{copy, paste};

use crate::state::State;

/// Evdev key codes for a chord like `shift+insert`.
pub fn parse_chord(chord: &str) -> Result<Vec<i32>> {
    chord
        .split('+')
        .map(|key| {
            Ok(match key.trim().to_ascii_lowercase().as_str() {
                "ctrl" | "control" => 29,
                "shift" => 42,
                "alt" => 56,
                "super" | "meta" => 125,
                "insert" => 110,
                "v" => 47,
                other => bail!("unknown key {other:?} in paste chord {chord:?}"),
            })
        })
        .collect()
}

/// Presses keys in the focused window.
pub struct Keyboard {
    portal: RemoteDesktop,
    session: Session<RemoteDesktop>,
}

impl Keyboard {
    /// Starts a RemoteDesktop session. The first time, the desktop asks the
    /// user for permission; the token it returns skips that from then on.
    pub async fn connect(state: &mut State) -> Result<Self> {
        let portal = RemoteDesktop::new()
            .await
            .context("no RemoteDesktop portal (needed to press the paste keys)")?;
        let session = portal
            .create_session(CreateSessionOptions::default())
            .await?;
        portal
            .select_devices(
                &session,
                SelectDevicesOptions::default()
                    .set_devices(DeviceType::KEYBOARD)
                    .set_persist_mode(PersistMode::ExplicitlyRevoked)
                    .set_restore_token(state.remote_desktop_token.as_deref()),
            )
            .await?;
        let started = portal
            .start(&session, None, StartOptions::default())
            .await?
            .response()
            .context("permission to press keys was not granted")?;
        if !started.devices().contains(DeviceType::KEYBOARD) {
            bail!("the desktop did not grant keyboard access");
        }
        state.remote_desktop_token = started.restore_token().map(str::to_owned);
        Ok(Self { portal, session })
    }

    /// Presses the keys in order and releases them in reverse.
    pub async fn press(&self, keys: &[i32]) -> Result<()> {
        for (key, state) in keys
            .iter()
            .map(|&k| (k, KeyState::Pressed))
            .chain(keys.iter().rev().map(|&k| (k, KeyState::Released)))
        {
            self.portal
                .notify_keyboard_keycode(
                    &self.session,
                    key,
                    state,
                    NotifyKeyboardKeycodeOptions::default(),
                )
                .await?;
            tokio::time::sleep(Duration::from_millis(4)).await;
        }
        Ok(())
    }
}

/// Reads a pipe to its end, or gives up (`None`) once `deadline` has passed.
fn read_by(pipe: impl std::os::fd::AsRawFd + Read, deadline: Duration) -> Option<Vec<u8>> {
    let fd = pipe.as_raw_fd();
    let mut pipe = pipe;
    let end = std::time::Instant::now() + deadline;
    let mut bytes = Vec::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let left = end.saturating_duration_since(std::time::Instant::now());
        let mut poll = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd, and the pipe outlives the call.
        let ready = unsafe { libc::poll(&mut poll, 1, left.as_millis() as libc::c_int) };
        if ready <= 0 {
            return None;
        }
        match pipe.read(&mut buf) {
            Ok(0) => return Some(bytes),
            Ok(n) => bytes.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
}

/// Puts `text` on the clipboard and the primary selection.
pub fn set_selections(text: &str) -> Result<()> {
    let mut options = copy::Options::new();
    // Marked sensitive so clipboard managers (Klipper, cliphist) do not keep
    // every dictated part; imla has its own history.
    options.clipboard(copy::ClipboardType::Both).sensitive(true);
    options
        .copy(
            copy::Source::Bytes(text.as_bytes().into()),
            copy::MimeType::Text,
        )
        .map_err(|e| anyhow!("setting the clipboard: {e}"))
}

/// Puts `text` on the clipboard to stay (unlike a paste, managers may keep it).
pub fn copy_to_clipboard(text: &str) -> Result<()> {
    copy::Options::new()
        .copy(
            copy::Source::Bytes(text.as_bytes().into()),
            copy::MimeType::Text,
        )
        .map_err(|e| anyhow!("setting the clipboard: {e}"))
}

/// What the selections held before dictating, to put back afterwards.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Saved {
    /// Every format the clipboard offered (text, images, rich text, ...).
    pub clipboard: Vec<(String, Vec<u8>)>,
    pub primary: Option<String>,
}

const SAVE_LIMIT: usize = 32 << 20;

/// How long one format may take to arrive. Apps advertise formats they never
/// deliver (Firefox offers `SAVE_TARGETS` and `COMPOUND_TEXT` and then stays
/// silent); those are skipped instead of hanging the dictation.
const FORMAT_DEADLINE: Duration = Duration::from_millis(250);

/// X11 selection plumbing, not content.
const SKIP: &[&str] = &[
    "TARGETS",
    "MULTIPLE",
    "SAVE_TARGETS",
    "TIMESTAMP",
    "DELETE",
    "INCR",
];

impl Saved {
    /// Reads both selections, skipping any format that does not arrive in time.
    pub fn read() -> Self {
        let seat = paste::Seat::Unspecified;
        let mut saved = Self::default();
        let mut total = 0;
        let types =
            paste::get_mime_types_ordered(paste::ClipboardType::Regular, seat).unwrap_or_default();
        for mime in types.into_iter().filter(|m| !SKIP.contains(&m.as_str())) {
            let contents = paste::get_contents(
                paste::ClipboardType::Regular,
                seat,
                paste::MimeType::Specific(&mime),
            );
            if let Some(bytes) = contents
                .ok()
                .and_then(|(pipe, _)| read_by(pipe, FORMAT_DEADLINE))
                && total + bytes.len() <= SAVE_LIMIT
            {
                total += bytes.len();
                saved.clipboard.push((mime, bytes));
            }
        }
        saved.primary =
            paste::get_contents(paste::ClipboardType::Primary, seat, paste::MimeType::Text)
                .ok()
                .and_then(|(pipe, _)| read_by(pipe, FORMAT_DEADLINE))
                .and_then(|bytes| String::from_utf8(bytes).ok());
        saved
    }

    /// Puts both selections back as they were (empty if they were empty).
    pub fn restore(self) -> Result<()> {
        if self.clipboard.is_empty() {
            copy::clear(copy::ClipboardType::Regular, copy::Seat::All)?;
        } else {
            let sources = self
                .clipboard
                .into_iter()
                .map(|(mime, bytes)| copy::MimeSource {
                    source: copy::Source::Bytes(bytes.into()),
                    mime_type: copy::MimeType::Specific(mime),
                })
                .collect();
            let mut options = copy::Options::new();
            options.clipboard(copy::ClipboardType::Regular);
            options.copy_multi(sources)?;
        }
        match self.primary {
            None => copy::clear(copy::ClipboardType::Primary, copy::Seat::All)?,
            Some(text) => {
                let mut options = copy::Options::new();
                options.clipboard(copy::ClipboardType::Primary);
                options.copy(
                    copy::Source::Bytes(text.into_bytes().into()),
                    copy::MimeType::Text,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chords_parse_to_evdev_codes() {
        assert_eq!(parse_chord("shift+insert").unwrap(), [42, 110]);
        assert_eq!(parse_chord("Ctrl + Shift + V").unwrap(), [29, 42, 47]);
        assert!(parse_chord("ctrl+x").is_err());
    }
}
