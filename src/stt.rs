//! Speech to text over an OpenAI-compatible `/audio/transcriptions` endpoint
//! (Groq, OpenAI, a local whisper server, ...).

use std::fmt;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use reqwest::{StatusCode, header};
use serde::Deserialize;

use crate::config::Provider;

#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// What the provider detected or was told, as it names it ("english").
    pub language: Option<String>,
    /// Mean over the provider's segments; closer to 0 is more confident.
    pub avg_logprob: Option<f32>,
    /// Mean over the provider's segments; near 1 means it heard no speech.
    pub no_speech_prob: Option<f32>,
}

/// Why a request failed, and whether trying again can help.
#[derive(Debug)]
pub struct Error {
    pub message: String,
    pub retry: Retry,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Retry {
    /// A bad key, model or request: the same request will fail again.
    Never,
    /// Network trouble, rate limits, server errors. The provider may say when.
    Later(Option<Duration>),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub struct OpenAi {
    http: reqwest::Client,
    url: String,
    model: String,
    key: Option<String>,
}

impl OpenAi {
    /// `groq` and `openai` need only a key; other names need `base_url` and `model`.
    pub fn new(name: &str, p: &Provider) -> Result<Self> {
        let (base, model) = match name {
            "groq" => ("https://api.groq.com/openai/v1", "whisper-large-v3-turbo"),
            "openai" => ("https://api.openai.com/v1", "whisper-1"),
            _ => ("", ""),
        };
        let base = p.base_url.as_deref().unwrap_or(base).trim_end_matches('/');
        let model = p.model.as_deref().unwrap_or(model);
        if base.is_empty() || model.is_empty() {
            bail!("provider {name:?} needs base_url and model");
        }
        let key = p
            .api_key
            .as_ref()
            .map(|s| {
                s.read()
                    .with_context(|| format!("api_key of provider {name:?}"))
            })
            .transpose()?;
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(60))
            .build()?;
        Ok(Self {
            http,
            url: format!("{base}/audio/transcriptions"),
            model: model.to_owned(),
            key,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Transcribes one FLAC part. `language` is an ISO-639-1 code; `None` lets
    /// the provider detect it. `prompt` is an optional Whisper steering prompt.
    pub async fn transcribe(
        &self,
        flac: Vec<u8>,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<Transcript, Error> {
        self.transcribe_file(flac, "part.flac", language, prompt)
            .await
    }

    /// Transcribes a whole audio file as is (ogg, opus, mp3, m4a, wav, webm, flac);
    /// the provider decodes it, and `file_name`'s extension tells it the format.
    pub async fn transcribe_file(
        &self,
        bytes: Vec<u8>,
        file_name: &str,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<Transcript, Error> {
        let file = reqwest::multipart::Part::bytes(bytes).file_name(file_name.to_owned());
        let mut form = reqwest::multipart::Form::new()
            .part("file", file)
            .text("model", self.model.clone())
            .text("response_format", "verbose_json")
            .text("temperature", "0");
        if let Some(language) = language {
            form = form.text("language", language.to_owned());
        }
        if let Some(prompt) = prompt.map(str::trim).filter(|p| !p.is_empty()) {
            form = form.text("prompt", prompt.to_owned());
        }
        let mut request = self.http.post(&self.url).multipart(form);
        if let Some(key) = &self.key {
            request = request.bearer_auth(key);
        }

        let response = request.send().await.map_err(|e| Error {
            message: format!("request failed: {e}"),
            retry: Retry::Later(None),
        })?;
        let status = response.status();
        if !status.is_success() {
            let retry_after = response
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<f64>().ok())
                .map(Duration::from_secs_f64);
            let body = response.text().await.unwrap_or_default();
            let retry = if status == StatusCode::TOO_MANY_REQUESTS
                || status == StatusCode::REQUEST_TIMEOUT
                || status.is_server_error()
            {
                Retry::Later(retry_after)
            } else {
                Retry::Never
            };
            return Err(Error {
                message: format!("{status}: {}", body.trim()),
                retry,
            });
        }
        let body: Verbose = response.json().await.map_err(|e| Error {
            message: format!("unreadable response: {e}"),
            retry: Retry::Later(None),
        })?;
        Ok(body.into())
    }
}

#[derive(Deserialize)]
struct Verbose {
    text: String,
    language: Option<String>,
    #[serde(default)]
    segments: Vec<VerboseSegment>,
}

#[derive(Deserialize)]
struct VerboseSegment {
    avg_logprob: Option<f32>,
    no_speech_prob: Option<f32>,
}

impl From<Verbose> for Transcript {
    fn from(v: Verbose) -> Self {
        let mean = |values: Vec<f32>| {
            (!values.is_empty()).then(|| values.iter().sum::<f32>() / values.len() as f32)
        };
        Self {
            text: v.text.trim().to_owned(),
            language: v.language,
            avg_logprob: mean(v.segments.iter().filter_map(|s| s.avg_logprob).collect()),
            no_speech_prob: mean(v.segments.iter().filter_map(|s| s.no_speech_prob).collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Serves one canned HTTP response and hands back the request it got.
    async fn serve_once(
        status: &str,
        headers: &str,
        body: &str,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let response = format!(
            "HTTP/1.1 {status}\r\n{headers}content-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                let n = socket.read(&mut buf).await.unwrap();
                request.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&request);
                if let Some(end) = text.find("\r\n\r\n") {
                    let length = text[..end]
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if request.len() >= end + 4 + length {
                        break;
                    }
                }
            }
            socket.write_all(response.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&request).into_owned()
        });
        (url, task)
    }

    fn provider(url: &str) -> OpenAi {
        let p = Provider {
            base_url: Some(url.into()),
            model: Some("whisper-test".into()),
            ..Default::default()
        };
        OpenAi::new("local-test", &p).unwrap()
    }

    #[tokio::test]
    async fn sends_the_part_and_reads_verbose_json() {
        let body = r#"{"task":"transcribe","language":"arabic","duration":1.2,"text":" مرحبا ",
            "segments":[{"avg_logprob":-0.2,"no_speech_prob":0.1},{"avg_logprob":-0.4,"no_speech_prob":0.3}]}"#;
        let (url, server) = serve_once("200 OK", "", body).await;
        let t = provider(&url)
            .transcribe(b"fLaCdata".to_vec(), Some("ar"), Some("إملاء واضح."))
            .await
            .unwrap();
        assert_eq!(t.text, "مرحبا");
        assert_eq!(t.language.as_deref(), Some("arabic"));
        assert!((t.avg_logprob.unwrap() + 0.3).abs() < 1e-6);
        assert!((t.no_speech_prob.unwrap() - 0.2).abs() < 1e-6);

        let request = server.await.unwrap();
        assert!(request.starts_with("POST /audio/transcriptions"));
        for field in [
            "\"model\"\r\n\r\nwhisper-test",
            "\"language\"\r\n\r\nar",
            "\"prompt\"\r\n\r\nإملاء واضح.",
            "\"response_format\"\r\n\r\nverbose_json",
            "fLaCdata",
        ] {
            assert!(request.contains(field), "missing {field:?}");
        }
    }

    #[tokio::test]
    async fn auto_sends_no_language_or_prompt() {
        let (url, server) = serve_once("200 OK", "", r#"{"text":"hi"}"#).await;
        provider(&url).transcribe(vec![], None, None).await.unwrap();
        let req = server.await.unwrap();
        assert!(!req.contains("name=\"language\""));
        assert!(!req.contains("name=\"prompt\""));
    }

    #[tokio::test]
    async fn rate_limits_are_retried_after_the_given_delay() {
        let (url, _) = serve_once("429 Too Many Requests", "retry-after: 2\r\n", "{}").await;
        let e = provider(&url)
            .transcribe(vec![], None, None)
            .await
            .unwrap_err();
        assert_eq!(e.retry, Retry::Later(Some(Duration::from_secs(2))));
    }

    #[tokio::test]
    async fn bad_keys_are_not_retried() {
        let (url, _) = serve_once("401 Unauthorized", "", r#"{"error":"invalid key"}"#).await;
        let e = provider(&url)
            .transcribe(vec![], None, None)
            .await
            .unwrap_err();
        assert_eq!(e.retry, Retry::Never);
        assert!(e.message.contains("invalid key"));
    }

    #[tokio::test]
    async fn unreachable_servers_are_retried() {
        let e = provider("http://127.0.0.1:1")
            .transcribe(vec![], None, None)
            .await
            .unwrap_err();
        assert_eq!(e.retry, Retry::Later(None));
    }
}
