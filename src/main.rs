use anyhow::Result;
use clap::{Parser, Subcommand};
use imla::ipc::{self, Request, Status};
use imla::{config, paths, store::Store};

/// Fast, light voice dictation for Linux.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the daemon (normally started by the systemd user service).
    Daemon,
    /// Start dictating, or stop if dictating.
    Toggle,
    /// Start dictating.
    Start,
    /// Stop dictating; what you were saying still becomes text.
    Stop,
    /// Stop dictating and drop what has not been typed yet.
    Cancel,
    /// Show the language, or change it: `next`, or a code such as `ar`.
    Lang { language: Option<String> },
    /// Show or change live pasting at pauses: `on`, `off`, or `toggle` (`off` = paste on Stop).
    Live { mode: Option<String> },
    /// Show what the daemon is doing (pass --follow for streaming JSON, e.g. Waybar/Quickshell).
    Status {
        /// Stream one JSON object per line as daemon state changes.
        #[arg(short, long)]
        follow: bool,
        /// Print a single JSON object instead of human-readable text.
        #[arg(long)]
        json: bool,
    },
    /// List recent dictations, or show one in full.
    History {
        id: Option<String>,
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: u32,
    },
    /// Transcribe a dictation's failed parts again; its text goes to the clipboard.
    Retry { id: String },
    /// Transcribe audio files (e.g. voice notes) with the first provider and print the text.
    Transcribe {
        files: Vec<std::path::PathBuf>,
        /// ISO-639-1 code such as `en` or `ar`; detected when left out.
        #[arg(short, long)]
        language: Option<String>,
        /// Model to use instead of the provider's configured one.
        #[arg(short, long)]
        model: Option<String>,
    },
    /// Print the effective configuration and check the providers' keys.
    Config,
    /// Interactive setup wizard: writes config.toml and installs the user service.
    Setup,
    /// Check config, API keys, microphone, Wayland capabilities, paste backend, and service.
    Doctor,
    /// Install and enable the systemd user service and desktop file for this binary.
    Install,
    /// Stop, disable, and remove the systemd user service and desktop file.
    Uninstall,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("IMLA_LOG")
                .unwrap_or_else(|_| "info,whisper_rs=warn".into()),
        )
        .init();

    let request = match Cli::parse().command {
        Command::Daemon => return imla::daemon::run().await,
        Command::History { id, limit } => return history(id, limit),
        Command::Config => return show_config(),
        Command::Transcribe {
            files,
            language,
            model,
        } => return transcribe(files, language, model).await,
        Command::Setup => return imla::setup::setup().await,
        Command::Doctor => return imla::setup::doctor().await,
        Command::Install => return imla::install::install(),
        Command::Uninstall => return imla::install::uninstall(),
        Command::Status { follow: true, .. } => {
            return ipc::follow(|s| {
                if let Ok(line) = serde_json::to_string(&s) {
                    println!("{line}");
                }
            })
            .await;
        }
        Command::Status {
            follow: false,
            json: true,
        } => {
            let s = ipc::send(&Request::Status).await?;
            println!("{}", serde_json::to_string(&s)?);
            return Ok(());
        }
        Command::Status {
            follow: false,
            json: false,
        } => Request::Status,
        Command::Toggle => Request::Toggle,
        Command::Start => Request::Start,
        Command::Stop => Request::Stop,
        Command::Cancel => Request::Cancel,
        Command::Lang { language: None } => Request::Status,
        Command::Lang { language: Some(l) } if l == "next" => Request::NextLanguage,
        Command::Lang {
            language: Some(language),
        } => Request::SetLanguage { language },
        Command::Live { mode: None } => Request::Status,
        Command::Live { mode: Some(m) } => match m.to_ascii_lowercase().as_str() {
            "on" | "true" | "1" | "enable" => Request::SetLivePaste { enabled: true },
            "off" | "false" | "0" | "disable" => Request::SetLivePaste { enabled: false },
            "toggle" => Request::ToggleLivePaste,
            other => anyhow::bail!("expected on, off, or toggle (got {other:?})"),
        },
        Command::Retry { id } => Request::Retry { id },
    };
    print_status(&ipc::send(&request).await?);
    Ok(())
}

fn print_status(s: &Status) {
    let what = match &s.dictation {
        Some(id) => format!("recording {id}"),
        None => "idle".into(),
    };
    let mode = if s.live_paste { "live" } else { "on-stop" };
    let pending = match s.pending {
        0 => String::new(),
        n => format!(", {n} part(s) pending"),
    };
    println!("{what}, language {}, mode {mode}{pending}", s.language);
}

fn history(id: Option<String>, limit: u32) -> Result<()> {
    let store = Store::open(&paths::data_dir())?;
    let Some(id) = id else {
        for d in store.list(limit)? {
            let failed = match d.failed {
                0 => String::new(),
                n => format!(", {n} failed"),
            };
            println!(
                "{}  {:<9} {} part(s){failed}  {}",
                d.id,
                d.status,
                d.parts,
                preview(&d.text)
            );
        }
        return Ok(());
    };
    for p in store.parts(&id)? {
        println!(
            "#{} {:.1}-{:.1}s {} {} (attempts {})",
            p.seq,
            p.start.as_secs_f32(),
            p.end.as_secs_f32(),
            p.language.as_deref().unwrap_or("auto"),
            p.status,
            p.attempts
        );
        if let Some(text) = &p.text
            && !text.is_empty()
        {
            println!("   {text}");
        }
        if let Some(raw) = &p.raw_text
            && p.text.as_deref() != Some(raw.as_str())
        {
            println!("   raw: {raw}");
        }
        if let Some(error) = &p.error {
            println!("   error: {error}");
        }
        if let Some(audio) = &p.audio {
            println!("   {}", audio.display());
        }
    }
    Ok(())
}

fn preview(text: &str) -> String {
    let mut chars = text.chars();
    let short: String = chars.by_ref().take(70).collect();
    if chars.next().is_some() {
        format!("{short}…")
    } else {
        short
    }
}

async fn transcribe(
    files: Vec<std::path::PathBuf>,
    language: Option<String>,
    model: Option<String>,
) -> Result<()> {
    let config = config::Config::load()?;
    let (chain, errors) = match model {
        // `-m` pins one model of the first provider.
        Some(model) => {
            let name = config
                .transcription
                .providers
                .first()
                .ok_or_else(|| anyhow::anyhow!("no providers in transcription.providers"))?;
            let mut settings = config.provider.get(name).cloned().unwrap_or_default();
            settings.model = vec![model];
            imla::stt::Chain::new([(name.as_str(), &settings)])
        }
        None => imla::stt::Chain::from_config(&config),
    };
    if chain.is_empty() {
        if errors.is_empty() {
            anyhow::bail!("no providers in transcription.providers");
        }
        anyhow::bail!("{}", errors.join("; "));
    }
    let prompt = config.languages.prompt_for(language.as_deref());
    let mut failed = false;
    for path in &files {
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "audio".into());
        let result = match std::fs::read(path) {
            Ok(bytes) => chain
                .transcribe(bytes, &file_name, language.as_deref(), prompt)
                .await
                .map(|(_, _, t, _)| t)
                .map_err(|(message, _)| anyhow::anyhow!(message)),
            Err(e) => Err(e.into()),
        };
        match result {
            Ok(t) if files.len() == 1 => println!("{}", t.text),
            Ok(t) => println!("## {file_name}\n\n{}\n", t.text),
            Err(e) => {
                failed = true;
                eprintln!("{}: {e:#}", path.display());
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
    Ok(())
}

fn show_config() -> Result<()> {
    let path = config::Config::path();
    let config = config::Config::load()?;
    let note = if path.exists() {
        ""
    } else {
        " (missing, defaults)"
    };
    println!("# {}{note}", path.display());
    println!("{config:#?}");
    for name in &config.transcription.providers {
        let key = config.provider.get(name).and_then(|p| p.api_key.as_ref());
        match key.map(config::Secret::read) {
            None => println!("{name}: no api_key"),
            Some(Ok(key)) => println!("{name}: api key …{}", &key[key.len().saturating_sub(4)..]),
            Some(Err(e)) => println!("{name}: api key unreadable: {e:#}"),
        }
    }
    Ok(())
}
