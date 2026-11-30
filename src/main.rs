use anyhow::Result;
use clap::{Parser, Subcommand};
use imla::config;

/// Fast, light voice dictation for Linux.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the effective configuration and where it was read from.
    Config,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("IMLA_LOG")
                .unwrap_or_else(|_| "info,whisper_rs=warn".into()),
        )
        .init();

    match Cli::parse().command {
        Command::Config => {
            let path = config::Config::path();
            let config = config::Config::load()?;
            println!(
                "# {}{}",
                path.display(),
                if path.exists() {
                    ""
                } else {
                    " (missing, defaults)"
                }
            );
            println!("{config:#?}");
            for name in &config.transcription.providers {
                let key = config.provider.get(name).and_then(|p| p.api_key.as_ref());
                match key.map(config::Secret::read) {
                    None => println!("{name}: no api_key"),
                    Some(Ok(key)) => {
                        println!("{name}: api key …{}", &key[key.len().saturating_sub(4)..])
                    }
                    Some(Err(e)) => println!("{name}: api key unreadable: {e:#}"),
                }
            }
        }
    }
    Ok(())
}
