//! Optional fast LLM cleanup pass over any OpenAI-compatible
//! `/chat/completions` endpoint (e.g. Groq `llama-3.1-8b-instant`).
//!
//! Disabled by default. When enabled, errors, timeouts, or suspiciously long
//! replies fall back to the locally cleaned text so dictation never stalls.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::{Polish, Provider};

const DEFAULT_SYSTEM_PROMPT: &str = "\
Clean up this dictated text: fix punctuation, capitalization, and obvious \
speech-to-text mistakes, and remove verbal stumbles or false starts. \
Keep the exact language (English, Arabic, or mixed), wording, and meaning. \
Never translate, answer questions, explain, or add commentary. \
Output ONLY the cleaned text.";

pub struct Polisher {
    http: reqwest::Client,
    url: String,
    model: String,
    key: Option<String>,
    system_prompt: String,
}

impl Polisher {
    /// Builds a polisher if `polish.enabled` is true; returns `Ok(None)` when
    /// disabled. When `base_url` or `api_key` are omitted, they are inherited
    /// from `[provider.<polish.provider>]` (defaulting to the first provider, or
    /// `"groq"` when that is `azure`, whose endpoint has no chat API).
    pub fn from_config(
        polish: &Polish,
        providers: &BTreeMap<String, Provider>,
        default_provider: Option<&str>,
    ) -> Result<Option<Self>> {
        if !polish.enabled {
            return Ok(None);
        }
        let source_name = polish
            .provider
            .as_deref()
            .or(default_provider.filter(|p| *p != "azure"))
            .unwrap_or("groq");
        let inherited = providers.get(source_name);

        let (preset_base, preset_model) = match source_name {
            "groq" => ("https://api.groq.com/openai/v1", "llama-3.1-8b-instant"),
            "openai" => ("https://api.openai.com/v1", "gpt-4o-mini"),
            _ => ("", ""),
        };

        let base = polish
            .base_url
            .as_deref()
            .or_else(|| inherited.and_then(|p| p.base_url.as_deref()))
            .unwrap_or(preset_base)
            .trim_end_matches('/');
        let model = polish.model.as_deref().unwrap_or(preset_model).trim();
        if base.is_empty() || model.is_empty() {
            bail!("polish needs base_url and model");
        }

        let key_source = polish
            .api_key
            .as_ref()
            .or_else(|| inherited.and_then(|p| p.api_key.as_ref()));
        let key = key_source
            .map(|s| s.read().context("reading polish api_key"))
            .transpose()?;

        let http = reqwest::Client::builder()
            .connect_timeout(polish.timeout)
            .timeout(polish.timeout)
            .build()?;

        Ok(Some(Self {
            http,
            url: format!("{base}/chat/completions"),
            model: model.to_owned(),
            key,
            system_prompt: polish
                .system_prompt
                .clone()
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_owned()),
        }))
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Polishes `text`, falling back to `text` unchanged on any error,
    /// timeout, empty reply, or runaway expansion.
    pub async fn polish(&self, text: &str, language: Option<&str>) -> String {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        match self.request(trimmed, language).await {
            Ok(cleaned) => cleaned,
            Err(e) => {
                tracing::warn!("polish skipped (keeping original): {e:#}");
                trimmed.to_owned()
            }
        }
    }

    async fn request(&self, text: &str, language: Option<&str>) -> Result<String> {
        let system = match language {
            Some(lang) => format!(
                "{}\nTarget language code: {lang}. Keep the text in this language.",
                self.system_prompt
            ),
            None => self.system_prompt.clone(),
        };
        let body = ChatRequest {
            model: &self.model,
            temperature: 0.0,
            messages: [
                Message {
                    role: "system",
                    content: &system,
                },
                Message {
                    role: "user",
                    content: text,
                },
            ],
        };
        let mut req = self.http.post(&self.url).json(&body);
        if let Some(key) = &self.key {
            req = req.bearer_auth(key);
        }
        let resp = req
            .send()
            .await
            .context("chat/completions request failed")?;
        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            bail!("{status}: {}", err_body.trim());
        }
        let parsed: ChatResponse = resp.json().await.context("unreadable polish response")?;
        let raw = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .unwrap_or_default();
        let cleaned = strip_accidental_quotes(text, raw.trim());
        if cleaned.is_empty() {
            bail!("polish returned empty text");
        }
        // Guard against an LLM answering the dictation instead of cleaning it.
        let in_len = text.chars().count();
        let out_len = cleaned.chars().count();
        if out_len > in_len.saturating_mul(2) + 60 {
            bail!("polish output too long ({out_len} chars vs {in_len} input)");
        }
        Ok(cleaned.to_owned())
    }
}

fn strip_accidental_quotes<'a>(input: &str, output: &'a str) -> &'a str {
    let input_quoted = (input.starts_with('"') && input.ends_with('"'))
        || (input.starts_with('\'') && input.ends_with('\''));
    if !input_quoted && output.len() >= 2 && output.starts_with('"') && output.ends_with('"') {
        return &output[1..output.len() - 1];
    }
    output
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    messages: [Message<'a>; 2],
}

#[derive(Serialize)]
struct Message<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    #[serde(default)]
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ChoiceMessage,
}

#[derive(Deserialize)]
struct ChoiceMessage {
    content: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn serve_once(status: &str, body: &str) -> (String, tokio::task::JoinHandle<String>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                let n = socket.read(&mut buf).await.unwrap();
                if n == 0 {
                    break;
                }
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

    fn polisher(url: &str) -> Polisher {
        let cfg = Polish {
            enabled: true,
            provider: Some("custom".into()),
            base_url: Some(url.into()),
            model: Some("test-llm".into()),
            api_key: None,
            timeout: Duration::from_secs(2),
            system_prompt: None,
        };
        Polisher::from_config(&cfg, &BTreeMap::new(), None)
            .unwrap()
            .unwrap()
    }

    #[tokio::test]
    async fn polishes_text_and_strips_accidental_quotes() {
        let body = r#"{"choices":[{"message":{"content":"\"Hello, world.\""}}]}"#;
        let (url, server) = serve_once("200 OK", body).await;
        let out = polisher(&url).polish("hello world", Some("en")).await;
        assert_eq!(out, "Hello, world.");
        let req = server.await.unwrap();
        assert!(req.starts_with("POST /chat/completions"));
        assert!(req.contains("\"model\":\"test-llm\""));
    }

    #[tokio::test]
    async fn falls_back_on_error_or_runaway_reply() {
        let (url, _) = serve_once("500 Internal Server Error", "boom").await;
        assert_eq!(polisher(&url).polish("keep me", None).await, "keep me");

        let long_reply = "A".repeat(200);
        let body = format!(r#"{{"choices":[{{"message":{{"content":"{long_reply}"}}}}]}}"#);
        let (url, _) = serve_once("200 OK", &body).await;
        assert_eq!(polisher(&url).polish("short", None).await, "short");
    }

    #[test]
    fn disabled_by_default() {
        assert!(
            Polisher::from_config(&Polish::default(), &BTreeMap::new(), Some("groq"))
                .unwrap()
                .is_none()
        );
    }
}
