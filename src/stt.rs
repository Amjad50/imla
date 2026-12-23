//! Speech to text over an OpenAI-compatible `/audio/transcriptions` endpoint
//! (Groq, OpenAI, a local whisper server, ...) or Azure Speech.

use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use reqwest::{StatusCode, header};
use serde::Deserialize;

use crate::config::{Config, Provider};

/// Attempts per model before falling back to the next one.
const ATTEMPTS: u32 = 3;
/// The longest a rate limit is waited out. A model told to wait longer (its
/// daily or minute quota is used up) rests and the next model is used.
const MAX_WAIT: Duration = Duration::from_secs(10);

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
    /// Speaks the Azure Speech API instead.
    azure: bool,
}

impl OpenAi {
    /// One client for each of the provider's models, in the order to try them.
    /// `groq` and `openai` need only a key, `azure` a key and `base_url` (the
    /// resource's endpoint); other names need `base_url` and `model`.
    pub fn per_model(name: &str, p: &Provider) -> Result<Vec<Self>> {
        let (base, models): (&str, &[&str]) = match name {
            "groq" => (
                "https://api.groq.com/openai/v1",
                &["whisper-large-v3-turbo", "whisper-large-v3"],
            ),
            "openai" => ("https://api.openai.com/v1", &["whisper-1"]),
            "azure" => ("", &["MAI-Transcribe-2.5"]),
            _ => ("", &[]),
        };
        let base = p.base_url.as_deref().unwrap_or(base).trim_end_matches('/');
        let models: Vec<&str> = if p.model.is_empty() {
            models.to_vec()
        } else {
            p.model.iter().map(|m| m.trim()).collect()
        };
        if base.is_empty() || models.is_empty() || models.contains(&"") {
            bail!("provider {name:?} needs base_url and model");
        }
        let azure = name == "azure";
        let path = if azure {
            "speechtotext/transcriptions:transcribe?api-version=2025-10-15"
        } else {
            "audio/transcriptions"
        };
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
        Ok(models
            .into_iter()
            .map(|model| Self {
                http: http.clone(),
                url: format!("{base}/{path}"),
                model: model.to_owned(),
                key: key.clone(),
                azure,
            })
            .collect())
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Transcribes one FLAC part. `language` is an ISO-639-1 code; `None` lets
    /// the provider detect it. `prompt` is an optional Whisper steering prompt,
    /// which Azure has no equivalent for and never gets.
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
        let mut form = reqwest::multipart::Form::new();
        if self.azure {
            let mut definition = serde_json::json!({
                "enhancedMode": { "enabled": true, "model": self.model }
            });
            if let Some(language) = language {
                definition["locales"] = serde_json::json!([language]);
            }
            form = form
                .part("audio", file)
                .text("definition", definition.to_string());
        } else {
            form = form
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
        }
        let mut request = self.http.post(&self.url).multipart(form);
        if let Some(key) = &self.key {
            request = if self.azure {
                request.header("Ocp-Apim-Subscription-Key", key)
            } else {
                request.bearer_auth(key)
            };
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
        let body = if self.azure {
            response.json::<Azure>().await.map(Transcript::from)
        } else {
            response.json::<Verbose>().await.map(Transcript::from)
        };
        body.map_err(|e| Error {
            message: format!("unreadable response: {e}"),
            retry: Retry::Later(None),
        })
    }
}

/// What a transcription ended with: `(provider, model, transcript, attempts)`,
/// or `(the last error, attempts)`.
pub type Outcome = Result<(String, String, Transcript, u32), (String, u32)>;

/// Every model of every provider in `transcription.providers`, tried in order.
/// A model whose quota ran out rests until the provider says it is back.
pub struct Chain {
    links: Vec<Link>,
}

struct Link {
    provider: String,
    client: OpenAi,
    /// Until when the provider said this model is rate limited.
    resting_until: Mutex<Option<Instant>>,
}

impl Link {
    fn resting(&self, now: Instant) -> bool {
        self.resting_until
            .lock()
            .unwrap()
            .is_some_and(|until| until > now)
    }

    fn rest(&self, until: Option<Instant>) {
        *self.resting_until.lock().unwrap() = until;
    }
}

impl Chain {
    /// The chain of `transcription.providers`, and why any of them is left out.
    pub fn from_config(config: &Config) -> (Self, Vec<String>) {
        let providers: Vec<(&str, Provider)> = config
            .transcription
            .providers
            .iter()
            .map(|name| {
                let settings = config.provider.get(name).cloned().unwrap_or_default();
                (name.as_str(), settings)
            })
            .collect();
        Self::new(providers.iter().map(|(name, p)| (*name, p)))
    }

    /// The chain of `providers` in order, and why any of them is left out.
    pub fn new<'a>(
        providers: impl IntoIterator<Item = (&'a str, &'a Provider)>,
    ) -> (Self, Vec<String>) {
        let mut links = Vec::new();
        let mut errors = Vec::new();
        for (name, settings) in providers {
            match OpenAi::per_model(name, settings) {
                Ok(clients) => links.extend(clients.into_iter().map(|client| Link {
                    provider: name.to_owned(),
                    client,
                    resting_until: Mutex::new(None),
                })),
                Err(e) => errors.push(format!("{e:#}")),
            }
        }
        (Self { links }, errors)
    }

    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    /// Transcribes `bytes` (named `file_name`, whose extension gives the
    /// format) with the first model that can, retrying what can be retried.
    /// Resting models go last and get a single try, in case their quota is
    /// back sooner than the provider said.
    pub async fn transcribe(
        &self,
        bytes: Vec<u8>,
        file_name: &str,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Outcome {
        let now = Instant::now();
        let (ready, resting): (Vec<&Link>, Vec<&Link>) =
            self.links.iter().partition(|l| !l.resting(now));
        let order = ready
            .into_iter()
            .map(|l| (l, ATTEMPTS))
            .chain(resting.into_iter().map(|l| (l, 1)));

        let mut attempts = 0;
        let mut last = String::from("no provider");
        for (link, tries) in order {
            let name = format!("{}/{}", link.provider, link.client.model());
            for attempt in 0..tries {
                attempts += 1;
                let result = link
                    .client
                    .transcribe_file(bytes.clone(), file_name, language, prompt)
                    .await;
                let e = match result {
                    Ok(t) => {
                        link.rest(None);
                        let model = link.client.model().to_owned();
                        return Ok((link.provider.clone(), model, t, attempts));
                    }
                    Err(e) => e,
                };
                tracing::warn!("{name}: {e}");
                last = format!("{name}: {e}");
                match e.retry {
                    Retry::Never => break,
                    Retry::Later(Some(after)) if after > MAX_WAIT => {
                        tracing::warn!("{name} is rate limited for {after:?}, resting it");
                        link.rest(Some(Instant::now() + after));
                        break;
                    }
                    Retry::Later(after) if attempt + 1 < tries => {
                        let backoff = Duration::from_secs(1 << attempt);
                        tokio::time::sleep(after.unwrap_or(backoff).min(MAX_WAIT)).await;
                    }
                    Retry::Later(_) => {}
                }
            }
        }
        Err((last, attempts))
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

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Azure {
    combined_phrases: Vec<AzureText>,
    #[serde(default)]
    phrases: Vec<AzurePhrase>,
}

#[derive(Deserialize)]
struct AzureText {
    text: String,
}

#[derive(Deserialize)]
struct AzurePhrase {
    locale: Option<String>,
}

impl From<Azure> for Transcript {
    fn from(a: Azure) -> Self {
        let texts: Vec<&str> = a.combined_phrases.iter().map(|c| c.text.trim()).collect();
        Self {
            text: texts.join(" ").trim().to_owned(),
            language: a.phrases.into_iter().find_map(|p| p.locale),
            avg_logprob: None,
            no_speech_prob: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const PART: &str = "part.flac";

    fn response(status: &str, headers: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\n{headers}content-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    /// Reads one whole HTTP request off `socket`.
    async fn read_request(socket: &mut tokio::net::TcpStream) -> String {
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
                    return text.into_owned();
                }
            }
        }
    }

    /// Serves one canned HTTP response and hands back the request it got.
    async fn serve_once(
        status: &str,
        headers: &str,
        body: &str,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let response = response(status, headers, body);
        let task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_request(&mut socket).await;
            socket.write_all(response.as_bytes()).await.unwrap();
            request
        });
        (url, task)
    }

    /// Answers each request by the model it names: `limited` models get a 429
    /// with `retry-after`, the others a transcript naming them. Hands back the
    /// models asked for, in order.
    async fn serve_models(
        limited: &'static [(&'static str, &'static str)],
    ) -> (String, std::sync::Arc<Mutex<Vec<String>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let asked = std::sync::Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let request = read_request(&mut socket).await;
                let model = request
                    .split("name=\"model\"\r\n\r\n")
                    .nth(1)
                    .and_then(|rest| rest.lines().next())
                    .unwrap_or_default()
                    .to_owned();
                log.lock().unwrap().push(model.clone());
                let answer = match limited.iter().find(|(m, _)| *m == model) {
                    Some((_, after)) => response(
                        "429 Too Many Requests",
                        &format!("retry-after: {after}\r\n"),
                        r#"{"error":{"message":"Rate limit reached"}}"#,
                    ),
                    None => response("200 OK", "", &format!(r#"{{"text":"by {model}"}}"#)),
                };
                socket.write_all(answer.as_bytes()).await.unwrap();
            }
        });
        (url, asked)
    }

    fn chain(url: &str, models: &[&str]) -> Chain {
        let p = Provider {
            base_url: Some(url.into()),
            model: models.iter().map(|&m| m.to_owned()).collect(),
            ..Default::default()
        };
        let (chain, errors) = Chain::new([("local-test", &p)]);
        assert!(errors.is_empty(), "{errors:?}");
        chain
    }

    fn provider(url: &str) -> OpenAi {
        let p = Provider {
            base_url: Some(url.into()),
            model: vec!["whisper-test".into()],
            ..Default::default()
        };
        OpenAi::per_model("local-test", &p).unwrap().remove(0)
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
    async fn azure_gets_its_own_request_and_response_shape() {
        let body = r#"{"durationMilliseconds":1200,"combinedPhrases":[{"text":" مرحبا "}],
            "phrases":[{"offsetMilliseconds":40,"text":"مرحبا","locale":"ar","confidence":0}]}"#;
        let (url, server) = serve_once("200 OK", "", body).await;
        let mut azure = OpenAi::per_model(
            "azure",
            &Provider {
                base_url: Some(format!("{url}/")),
                ..Default::default()
            },
        )
        .unwrap()
        .remove(0);
        azure.key = Some("secret".into());
        let t = azure
            .transcribe(b"fLaCdata".to_vec(), Some("ar"), Some("steer"))
            .await
            .unwrap();
        assert_eq!(t.text, "مرحبا");
        assert_eq!(t.language.as_deref(), Some("ar"));

        let request = server.await.unwrap();
        assert!(request.starts_with(
            "POST /speechtotext/transcriptions:transcribe?api-version=2025-10-15 HTTP"
        ));
        assert!(
            request
                .to_ascii_lowercase()
                .contains("ocp-apim-subscription-key: secret")
        );
        assert!(!request.to_ascii_lowercase().contains("authorization:"));
        assert!(!request.contains("steer"));
        assert!(request.contains("name=\"audio\""));
        let definition = request
            .lines()
            .find(|l| l.starts_with('{'))
            .expect("a definition");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(definition).unwrap(),
            serde_json::json!({
                "enhancedMode": { "enabled": true, "model": "MAI-Transcribe-2.5" },
                "locales": ["ar"]
            })
        );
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

    #[test]
    fn groq_falls_back_to_v3_by_default() {
        let models: Vec<String> = OpenAi::per_model("groq", &Provider::default())
            .unwrap()
            .iter()
            .map(|c| c.model().to_owned())
            .collect();
        assert_eq!(models, ["whisper-large-v3-turbo", "whisper-large-v3"]);
        let local = Provider {
            base_url: Some("http://localhost".into()),
            ..Default::default()
        };
        assert!(OpenAi::per_model("local", &local).is_err());
    }

    #[tokio::test]
    async fn a_used_up_model_rests_while_the_next_one_works() {
        let (url, asked) = serve_models(&[("turbo", "3600")]).await;
        let chain = chain(&url, &["turbo", "v3"]);

        let (provider, model, t, attempts) =
            chain.transcribe(vec![], PART, None, None).await.unwrap();
        assert_eq!((provider.as_str(), model.as_str()), ("local-test", "v3"));
        assert_eq!(t.text, "by v3");
        assert_eq!(attempts, 2, "no waiting out an hour-long limit");

        // The next part goes straight to v3.
        let (_, model, _, attempts) = chain.transcribe(vec![], PART, None, None).await.unwrap();
        assert_eq!((model.as_str(), attempts), ("v3", 1));
        assert_eq!(*asked.lock().unwrap(), ["turbo", "v3", "v3"]);
    }

    #[tokio::test]
    async fn resting_models_still_get_one_try_when_nothing_else_works() {
        let (url, asked) = serve_models(&[("turbo", "3600"), ("v3", "60")]).await;
        let chain = chain(&url, &["turbo", "v3"]);
        let (message, attempts) = chain
            .transcribe(vec![], PART, None, None)
            .await
            .unwrap_err();
        assert!(message.starts_with("local-test/v3: 429"), "{message}");
        assert_eq!(attempts, 2);

        let (_, attempts) = chain
            .transcribe(vec![], PART, None, None)
            .await
            .unwrap_err();
        assert_eq!(attempts, 2, "one try each, no retries");
        assert_eq!(*asked.lock().unwrap(), ["turbo", "v3", "turbo", "v3"]);
    }

    #[tokio::test]
    async fn short_rate_limits_are_waited_out_on_the_same_model() {
        let (url, asked) = serve_models(&[("turbo", "0.01")]).await;
        let chain = chain(&url, &["turbo", "v3"]);
        let (_, model, _, attempts) = chain.transcribe(vec![], PART, None, None).await.unwrap();
        assert_eq!((model.as_str(), attempts), ("v3", ATTEMPTS + 1));
        assert_eq!(*asked.lock().unwrap(), ["turbo", "turbo", "turbo", "v3"]);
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
