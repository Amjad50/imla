//! The daemon's control socket: one JSON request per line, one JSON reply.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "kebab-case")]
pub enum Request {
    /// Start dictating, or stop if already dictating.
    Toggle,
    Start,
    /// Stop; the speech in progress still becomes text.
    Stop,
    /// Stop and drop whatever has not been typed yet.
    Cancel,
    /// Step to the next language in `languages.list`.
    NextLanguage,
    SetLanguage {
        language: String,
    },
    /// Enable or disable live pasting at pauses (`false` pastes all at once on Stop).
    #[serde(alias = "set-live-cut")]
    SetLivePaste {
        enabled: bool,
    },
    /// Toggle live pasting on or off.
    #[serde(alias = "toggle-live-cut")]
    ToggleLivePaste,
    Status,
    /// Stream one JSON `Status` line whenever daemon state changes.
    Follow,
    /// Transcribe a dictation's failed parts again and put its text on the clipboard.
    Retry {
        id: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Status {
    pub recording: bool,
    /// The dictation in progress.
    pub dictation: Option<String>,
    pub language: String,
    /// Whether parts are pasted live at pauses (`false` = paste once on Stop).
    #[serde(default, alias = "live_cut")]
    pub live_paste: bool,
    /// Parts cut but not typed yet.
    pub pending: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "kebab-case")]
pub enum Reply {
    Ok { status: Status },
    Error { message: String },
}

/// Sends one request to the running daemon.
pub async fn send(request: &Request) -> Result<Status> {
    let socket = crate::paths::socket();
    let stream = UnixStream::connect(&socket)
        .await
        .with_context(|| format!("imla is not running (no daemon at {})", socket.display()))?;
    let (read, mut write) = stream.into_split();
    let mut line = serde_json::to_string(request)?;
    line.push('\n');
    write.write_all(line.as_bytes()).await?;
    let mut reply = String::new();
    BufReader::new(read).read_line(&mut reply).await?;
    match serde_json::from_str(&reply).context("unreadable reply from the daemon")? {
        Reply::Ok { status } => Ok(status),
        Reply::Error { message } => bail!(message),
    }
}

/// Streams JSON status updates from the daemon, invoking `on_status` for each
/// update until the daemon closes the socket.
pub async fn follow(mut on_status: impl FnMut(Status)) -> Result<()> {
    let socket = crate::paths::socket();
    let stream = UnixStream::connect(&socket)
        .await
        .with_context(|| format!("imla is not running (no daemon at {})", socket.display()))?;
    let (read, mut write) = stream.into_split();
    let mut line = serde_json::to_string(&Request::Follow)?;
    line.push('\n');
    write.write_all(line.as_bytes()).await?;

    let mut reader = BufReader::new(read);
    let mut buf = String::new();
    loop {
        buf.clear();
        if reader.read_line(&mut buf).await? == 0 {
            return Ok(());
        }
        let status: Status =
            serde_json::from_str(&buf).context("unreadable status update from the daemon")?;
        on_status(status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_are_small_json_objects() {
        assert_eq!(
            serde_json::to_string(&Request::Toggle).unwrap(),
            r#"{"cmd":"toggle"}"#
        );
        let r: Request = serde_json::from_str(r#"{"cmd":"set-language","language":"ar"}"#).unwrap();
        assert_eq!(
            r,
            Request::SetLanguage {
                language: "ar".into()
            }
        );
    }
}
