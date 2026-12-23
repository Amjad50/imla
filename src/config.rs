//! `~/.config/imla/config.toml`: every key is optional, the daemon never writes it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Deserializer};

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub hotkeys: Hotkeys,
    pub languages: Languages,
    pub segmentation: Segmentation,
    pub transcription: Transcription,
    /// `[provider.<name>]`: settings per provider, named in `transcription.providers`.
    pub provider: BTreeMap<String, Provider>,
    pub cleanup: Cleanup,
    pub polish: Polish,
    pub output: Output,
    pub ui: Ui,
    pub history: History,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Hotkeys {
    pub dictate: String,
    pub next_language: String,
    pub cancel: Option<String>,
}

impl Default for Hotkeys {
    fn default() -> Self {
        Self {
            dictate: "F9".into(),
            next_language: "F8".into(),
            cancel: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Languages {
    /// What `next-language` steps through; `auto` lets the provider detect it.
    pub list: Vec<String>,
    /// Optional per-language Whisper prompts (keyed by `"en"`, `"ar"`, `"auto"`, ...).
    pub prompts: BTreeMap<String, String>,
}

impl Default for Languages {
    fn default() -> Self {
        Self {
            list: vec!["auto".into(), "en".into()],
            prompts: BTreeMap::new(),
        }
    }
}

impl Languages {
    /// Returns the configured Whisper prompt for `language` (`None` = `"auto"`),
    /// falling back from regional tags like `"en-us"` to `"en"`.
    pub fn prompt_for(&self, language: Option<&str>) -> Option<&str> {
        let key = language.unwrap_or("auto");
        let direct = self.prompts.get(key).map(String::as_str);
        let base = direct.or_else(|| {
            key.split(['-', '_'])
                .next()
                .and_then(|b| self.prompts.get(b).map(String::as_str))
        });
        base.map(str::trim).filter(|s| !s.is_empty())
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Segmentation {
    /// Silence that ends a part.
    #[serde(deserialize_with = "duration")]
    pub pause: Duration,
    /// Longest part; a longer stretch is cut at its quietest point.
    #[serde(deserialize_with = "duration")]
    pub max_part: Duration,
}

impl Default for Segmentation {
    fn default() -> Self {
        Self {
            pause: Duration::from_secs(1),
            max_part: Duration::from_secs(180),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Transcription {
    /// Tried in order for each part.
    pub providers: Vec<String>,
}

impl Default for Transcription {
    fn default() -> Self {
        Self {
            providers: vec!["groq".into()],
        }
    }
}

/// An OpenAI-compatible `/audio/transcriptions` endpoint, or Azure Speech when named `azure`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Provider {
    pub base_url: Option<String>,
    /// One model, or several tried in order: providers limit each model on
    /// its own (Groq's free tier: 100 requests a day each), so every extra
    /// model adds its quota. Empty means the provider's default.
    #[serde(deserialize_with = "one_or_many")]
    pub model: Vec<String>,
    pub api_key: Option<Secret>,
    /// Requests per minute the client stays under.
    pub rpm: Option<u32>,
}

/// Where a secret comes from; secrets themselves never live in the config.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, untagged)]
pub enum Secret {
    Env { env: String },
    File { file: String },
    Cmd { cmd: String },
}

impl Secret {
    pub fn read(&self) -> Result<String> {
        let value = match self {
            Self::Env { env } => {
                std::env::var(env).with_context(|| format!("${env} is not set"))?
            }
            Self::File { file } => {
                let path = expand_home(file);
                std::fs::read_to_string(&path)
                    .with_context(|| format!("reading {}", path.display()))?
            }
            Self::Cmd { cmd } => {
                let out = std::process::Command::new("sh")
                    .args(["-c", cmd])
                    .output()?;
                if !out.status.success() {
                    bail!(
                        "`{cmd}` failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    );
                }
                String::from_utf8(out.stdout)?
            }
        };
        let value = value.trim().to_owned();
        if value.is_empty() {
            bail!("the secret is empty");
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Cleanup {
    /// Drop Whisper silence/subtitle hallucinations and low-confidence ghosts.
    pub filter_hallucinations: bool,
    /// Strip standalone vocal hesitation fillers ("um", "uh", "erm", "امم", ...).
    pub filter_fillers: bool,
    /// Additional user-configured filler words or short phrases to strip.
    pub extra_fillers: Vec<String>,
}

impl Default for Cleanup {
    fn default() -> Self {
        Self {
            filter_hallucinations: true,
            filter_fillers: true,
            extra_fillers: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Polish {
    /// Run an optional fast LLM cleanup pass after transcription.
    pub enabled: bool,
    /// Provider section to inherit `base_url` and `api_key` from (default: first provider, or `"groq"` if that is `"azure"`).
    pub provider: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub api_key: Option<Secret>,
    #[serde(deserialize_with = "duration")]
    pub timeout: Duration,
    pub system_prompt: Option<String>,
}

impl Default for Polish {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: None,
            base_url: None,
            model: None,
            api_key: None,
            timeout: Duration::from_secs(4),
            system_prompt: None,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Output {
    /// Keys that paste in GUI apps. `none` only copies to the clipboard.
    pub paste: String,
    /// Keys that paste when a terminal emulator is focused (`ctrl+shift+v` by
    /// default). Set to `none` to always use `paste`.
    pub terminal_paste: String,
    /// Restore whatever was on the clipboard before dictating. When `false`
    /// (default), the finished dictation stays on the clipboard so you can
    /// paste it manually if an app missed the paste keys.
    pub restore_clipboard: bool,
    /// Paste each part immediately at pauses while speaking. When `false`
    /// (default), parts are still cut and transcribed in the background while
    /// you talk, then pasted all at once when you press Stop.
    pub live_paste: bool,
}

impl Default for Output {
    fn default() -> Self {
        Self {
            paste: "shift+insert".into(),
            terminal_paste: "ctrl+shift+v".into(),
            restore_clipboard: false,
            live_paste: false,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ui {
    /// Show the floating dictation pill while recording or switching languages.
    pub show_pill: bool,
    /// Show a StatusNotifierItem system tray icon.
    pub show_tray: bool,
    /// Play subtle chimes when starting, stopping, or cancelling dictation.
    pub sounds: bool,
}

impl Default for Ui {
    fn default() -> Self {
        Self {
            show_pill: true,
            show_tray: true,
            sounds: true,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct History {
    /// Audio older than this is deleted; text is kept.
    pub keep_days: u32,
    #[serde(deserialize_with = "size")]
    pub max_size: u64,
}

impl Default for History {
    fn default() -> Self {
        Self {
            keep_days: 30,
            max_size: 2 << 30,
        }
    }
}

impl Config {
    pub fn path() -> PathBuf {
        crate::paths::config_dir().join("config.toml")
    }

    /// The config at [`Config::path`], or the defaults when there is none.
    pub fn load() -> Result<Self> {
        Self::load_from(&Self::path())
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => toml::from_str(&text).with_context(|| format!("in {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }
}

pub fn expand_home(path: &str) -> PathBuf {
    match path.strip_prefix("~/") {
        Some(rest) => dirs::home_dir().unwrap_or_default().join(rest),
        None => PathBuf::from(path),
    }
}

fn one_or_many<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged, expecting = "a model name or a list of them")]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(model) => vec![model],
        OneOrMany::Many(models) => models,
    })
}

fn duration<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
    let text = String::deserialize(d)?;
    parse_duration(&text).ok_or_else(|| {
        serde::de::Error::custom(format!("bad duration {text:?}, try \"800ms\" or \"1.5s\""))
    })
}

fn size<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let text = String::deserialize(d)?;
    parse_size(&text).ok_or_else(|| {
        serde::de::Error::custom(format!("bad size {text:?}, try \"500MB\" or \"2GB\""))
    })
}

fn split_unit(text: &str) -> (f64, String) {
    let text = text.trim();
    let at = text
        .find(|c: char| c.is_ascii_alphabetic())
        .unwrap_or(text.len());
    (
        text[..at].trim().parse().unwrap_or(f64::NAN),
        text[at..].to_ascii_lowercase(),
    )
}

pub fn parse_duration(text: &str) -> Option<Duration> {
    let (n, unit) = split_unit(text);
    let secs = match unit.as_str() {
        "ms" => n / 1000.0,
        "s" => n,
        "m" | "min" => n * 60.0,
        _ => return None,
    };
    (secs.is_finite() && secs >= 0.0).then(|| Duration::from_secs_f64(secs))
}

pub fn parse_size(text: &str) -> Option<u64> {
    let (n, unit) = split_unit(text);
    let scale = match unit.as_str() {
        "b" | "" => 1u64,
        "kb" => 1 << 10,
        "mb" => 1 << 20,
        "gb" => 1 << 30,
        _ => return None,
    };
    (n.is_finite() && n >= 0.0).then_some((n * scale as f64) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_config_is_all_defaults() {
        let c: Config = toml::from_str("").unwrap();
        assert_eq!(c.hotkeys.dictate, "F9");
        assert_eq!(c.segmentation.pause, Duration::from_secs(1));
        assert_eq!(c.segmentation.max_part, Duration::from_secs(180));
        assert_eq!(c.transcription.providers, ["groq"]);
        assert_eq!(c.history.max_size, 2 << 30);
    }

    #[test]
    fn full_config_parses() {
        let c: Config = toml::from_str(
            r#"
            [languages]
            list = ["auto", "en", "ar"]
            [segmentation]
            pause = "800ms"
            max_part = "1m"
            [transcription]
            providers = ["groq", "local"]
            [provider.groq]
            model = "whisper-large-v3"
            api_key = { env = "GROQ_API_KEY" }
            [history]
            max_size = "1.5GB"
            "#,
        )
        .unwrap();
        assert_eq!(c.languages.list, ["auto", "en", "ar"]);
        assert_eq!(c.segmentation.pause, Duration::from_millis(800));
        assert_eq!(c.segmentation.max_part, Duration::from_secs(60));
        let groq = &c.provider["groq"];
        assert_eq!(groq.model, ["whisper-large-v3"]);
        assert!(matches!(groq.api_key, Some(Secret::Env { .. })));
        assert_eq!(c.history.max_size, 3 << 29);
    }

    #[test]
    fn a_provider_can_list_fallback_models() {
        let c: Config = toml::from_str(
            r#"
            [provider.groq]
            model = ["whisper-large-v3-turbo", "whisper-large-v3"]
            [provider.local]
            base_url = "http://localhost:8080/v1"
            "#,
        )
        .unwrap();
        assert_eq!(
            c.provider["groq"].model,
            ["whisper-large-v3-turbo", "whisper-large-v3"]
        );
        assert!(c.provider["local"].model.is_empty());
        assert!(toml::from_str::<Config>("[provider.groq]\nmodel = 3").is_err());
    }

    #[test]
    fn typos_are_errors_not_silently_ignored() {
        assert!(toml::from_str::<Config>("[segmentation]\npuase = \"1s\"").is_err());
        assert!(toml::from_str::<Config>("[segmentation]\npause = \"1 sec\"").is_err());
    }

    #[test]
    fn prompts_cleanup_and_polish_parse() {
        let c: Config = toml::from_str(
            r#"
            [languages]
            list = ["auto", "en", "ar"]
            [languages.prompts]
            en = "Technical dictation."
            ar = "إملاء تقني."
            [cleanup]
            filter_hallucinations = true
            filter_fillers = true
            extra_fillers = ["you know"]
            [polish]
            enabled = true
            model = "llama-3.1-8b-instant"
            timeout = "3s"
            "#,
        )
        .unwrap();
        assert_eq!(
            c.languages.prompt_for(Some("en-us")),
            Some("Technical dictation.")
        );
        assert_eq!(c.languages.prompt_for(Some("ar")), Some("إملاء تقني."));
        assert_eq!(c.languages.prompt_for(None), None);
        assert_eq!(c.cleanup.extra_fillers, ["you know"]);
        assert!(c.polish.enabled);
        assert_eq!(c.polish.timeout, Duration::from_secs(3));
    }

    #[test]
    fn secrets_come_from_commands() {
        let s = Secret::Cmd {
            cmd: "printf ' gsk_x\\n'".into(),
        };
        assert_eq!(s.read().unwrap(), "gsk_x");
        assert!(Secret::Cmd { cmd: "true".into() }.read().is_err());
    }
}
