//! Interactive `imla setup` wizard and `imla doctor` environment diagnostics.

use std::fs::OpenOptions;
use std::io::{self, IsTerminal, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::wl_registry;
use wayland_client::{Connection, Dispatch, QueueHandle};

use crate::config::Config;
use crate::stt::OpenAi;
use crate::{install, paths, vad};

// ---------------------------------------------------------------------------
// `imla doctor`
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Level {
    Ok,
    Warn,
    Fail,
}

struct Printer {
    color: bool,
    failures: usize,
    warnings: usize,
}

impl Printer {
    fn new() -> Self {
        Self {
            color: io::stdout().is_terminal(),
            failures: 0,
            warnings: 0,
        }
    }

    fn report(&mut self, level: Level, label: &str, detail: &str) {
        match level {
            Level::Ok => {}
            Level::Warn => self.warnings += 1,
            Level::Fail => self.failures += 1,
        }
        let tag = match (level, self.color) {
            (Level::Ok, true) => "\x1b[32mOK  \x1b[0m",
            (Level::Warn, true) => "\x1b[33mWARN\x1b[0m",
            (Level::Fail, true) => "\x1b[31mFAIL\x1b[0m",
            (Level::Ok, false) => "OK  ",
            (Level::Warn, false) => "WARN",
            (Level::Fail, false) => "FAIL",
        };
        println!("[{tag}] {label:<16} {detail}");
    }
}

struct ProbeState;

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for ProbeState {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

struct WaylandCaps {
    connected: bool,
    layer_shell: bool,
    virtual_keyboard: bool,
    data_control: bool,
}

fn probe_wayland() -> WaylandCaps {
    let Ok(conn) = Connection::connect_to_env() else {
        return WaylandCaps {
            connected: false,
            layer_shell: false,
            virtual_keyboard: false,
            data_control: false,
        };
    };
    let Ok((globals, _)) = registry_queue_init::<ProbeState>(&conn) else {
        return WaylandCaps {
            connected: true,
            layer_shell: false,
            virtual_keyboard: false,
            data_control: false,
        };
    };
    let mut caps = WaylandCaps {
        connected: true,
        layer_shell: false,
        virtual_keyboard: false,
        data_control: false,
    };
    globals.contents().with_list(|list| {
        for g in list {
            match g.interface.as_str() {
                "zwlr_layer_shell_v1" => caps.layer_shell = true,
                "zwp_virtual_keyboard_manager_v1" => caps.virtual_keyboard = true,
                "ext_data_control_manager_v1" | "zwlr_data_control_manager_v1" => {
                    caps.data_control = true;
                }
                _ => {}
            }
        }
    });
    caps
}

pub async fn doctor() -> Result<()> {
    let mut p = Printer::new();

    // 1. Config
    let cfg_path = Config::path();
    let config = match Config::load() {
        Ok(c) => {
            if cfg_path.exists() {
                p.report(Level::Ok, "config", &cfg_path.display().to_string());
            } else {
                p.report(
                    Level::Warn,
                    "config",
                    &format!(
                        "{} missing (using defaults; run `imla setup`)",
                        cfg_path.display()
                    ),
                );
            }
            Some(c)
        }
        Err(e) => {
            p.report(Level::Fail, "config", &format!("{e:#}"));
            None
        }
    };

    // 2. Transcription providers & API keys
    if let Some(c) = &config {
        let mut usable = 0usize;
        for name in &c.transcription.providers {
            let settings = c.provider.get(name).cloned().unwrap_or_default();
            match OpenAi::per_model(name, &settings) {
                Ok(clients) => {
                    let models: Vec<&str> = clients.iter().map(OpenAi::model).collect();
                    let key_hint = settings
                        .api_key
                        .as_ref()
                        .and_then(|s| s.read().ok())
                        .map(|k| format!("key …{}", &k[k.len().saturating_sub(4)..]))
                        .unwrap_or_else(|| "no api_key".into());
                    p.report(
                        Level::Ok,
                        &format!("provider.{name}"),
                        &format!(
                            "model{} {}, {key_hint}",
                            if models.len() > 1 { "s" } else { "" },
                            models.join(" → ")
                        ),
                    );
                    usable += 1;
                }
                Err(e) => {
                    p.report(Level::Fail, &format!("provider.{name}"), &format!("{e:#}"));
                }
            }
        }
        if usable == 0 {
            p.report(Level::Fail, "providers", "no usable transcription provider");
        }
    }

    // 3. Microphone
    let host = cpal::default_host();
    match host.default_input_device() {
        Some(dev) => {
            let name = dev
                .description()
                .map(|d| d.name().to_owned())
                .unwrap_or_else(|_| "default".into());
            let ok_16k = dev
                .supported_input_configs()
                .map(|mut cfgs| {
                    cfgs.any(|c| {
                        c.channels() == 1
                            && c.sample_format() == cpal::SampleFormat::F32
                            && (c.min_sample_rate()..=c.max_sample_rate())
                                .contains(&(vad::RATE as u32))
                    })
                })
                .unwrap_or(false);
            if ok_16k {
                p.report(Level::Ok, "microphone", &format!("{name} (16 kHz mono)"));
            } else {
                p.report(
                    Level::Fail,
                    "microphone",
                    &format!("{name} does not support 16 kHz mono f32"),
                );
            }
        }
        None => p.report(Level::Fail, "microphone", "no default input device found"),
    }

    // 4. Wayland + overlay + clipboard
    let wl = probe_wayland();
    if wl.connected {
        let disp = std::env::var("WAYLAND_DISPLAY").unwrap_or_else(|_| "wayland-0".into());
        p.report(Level::Ok, "wayland", &disp);
        if wl.layer_shell {
            p.report(Level::Ok, "overlay pill", "zwlr_layer_shell_v1 available");
        } else {
            p.report(
                Level::Warn,
                "overlay pill",
                "compositor lacks zwlr_layer_shell_v1 (pill disabled)",
            );
        }
        if wl.data_control {
            p.report(Level::Ok, "clipboard", "Wayland data-control available");
        } else {
            p.report(
                Level::Warn,
                "clipboard",
                "no Wayland data-control protocol detected",
            );
        }
    } else {
        p.report(Level::Fail, "wayland", "cannot connect to Wayland display");
    }

    // 5. Silent paste backend
    let paste_none = config
        .as_ref()
        .is_some_and(|c| c.output.paste.eq_ignore_ascii_case("none"));
    let uinput_ok = OpenOptions::new().write(true).open("/dev/uinput").is_ok();
    if paste_none {
        p.report(
            Level::Ok,
            "paste backend",
            "clipboard-only (output.paste = \"none\")",
        );
    } else if wl.virtual_keyboard {
        p.report(
            Level::Ok,
            "paste backend",
            "Wayland zwp_virtual_keyboard_v1",
        );
    } else if uinput_ok {
        p.report(
            Level::Ok,
            "paste backend",
            "/dev/uinput writable (silent auto-paste)",
        );
    } else {
        p.report(
            Level::Warn,
            "paste backend",
            "neither virtual-keyboard nor /dev/uinput writable; text will copy to clipboard only (run `sudo usermod -aG input $USER` for silent auto-paste)",
        );
    }

    // 6. Systemd user service + running daemon
    let enabled = Command::new("systemctl")
        .args(["--user", "is-enabled", "imla.service"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".into());
    let active = Command::new("systemctl")
        .args(["--user", "is-active", "imla.service"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".into());
    if enabled == "enabled" && active == "active" {
        p.report(Level::Ok, "systemd", "imla.service enabled and active");
    } else {
        p.report(
            Level::Warn,
            "systemd",
            &format!("imla.service is {enabled}/{active} (run `imla install`)"),
        );
    }

    match crate::ipc::send(&crate::ipc::Request::Status).await {
        Ok(st) => p.report(
            Level::Ok,
            "daemon",
            &format!(
                "responding at {} (language: {})",
                paths::socket().display(),
                st.language
            ),
        ),
        Err(e) => p.report(Level::Warn, "daemon", &format!("{e:#}")),
    }

    println!();
    if p.failures > 0 {
        bail!(
            "doctor found {} failure(s) and {} warning(s)",
            p.failures,
            p.warnings
        );
    }
    println!(
        "All critical checks passed ({} warning{}).",
        p.warnings,
        if p.warnings == 1 { "" } else { "s" }
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// `imla setup`
// ---------------------------------------------------------------------------

pub async fn setup() -> Result<()> {
    println!("imla setup\n");

    let langs_raw = prompt("Languages (comma-separated)", "auto, en, ar")?;
    let languages: Vec<String> = langs_raw
        .split(',')
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    let languages = if languages.is_empty() {
        vec!["auto".into(), "en".into(), "ar".into()]
    } else {
        languages
    };

    let dictate = prompt("Dictate hotkey (tap = toggle, hold = push-to-talk)", "F9")?;
    let next_lang = prompt("Next-language hotkey", "F8")?;

    let key_path = paths::config_dir().join("groq.key");
    let api_key_toml = configure_groq_key(&key_path)?;

    let polish = confirm(
        "Enable optional LLM polish pass (Groq llama-3.1-8b-instant)?",
        false,
    )?;

    let cfg_path = Config::path();
    if cfg_path.exists() {
        let overwrite = confirm(
            &format!(
                "{} already exists. Overwrite (backup saved to config.toml.bak)?",
                cfg_path.display()
            ),
            false,
        )?;
        if !overwrite {
            println!("Kept existing {}.", cfg_path.display());
            if confirm("Install/restart imla.service now?", true)? {
                install::install()?;
            }
            return Ok(());
        }
        let bak = cfg_path.with_extension("toml.bak");
        std::fs::copy(&cfg_path, &bak)
            .with_context(|| format!("backing up to {}", bak.display()))?;
        println!("Backed up previous config to {}", bak.display());
    }

    let rendered = render_config(&dictate, &next_lang, &languages, &api_key_toml, polish);
    // Validate that the rendered config parses cleanly before writing.
    toml::from_str::<Config>(&rendered).context("internal error: generated invalid config")?;
    if let Some(parent) = cfg_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&cfg_path, rendered)
        .with_context(|| format!("writing {}", cfg_path.display()))?;
    println!("Wrote {}", cfg_path.display());

    if confirm("Install, enable, and start imla.service now?", true)? {
        install::install()?;
    }

    println!("\nRunning diagnostics...\n");
    let _ = doctor().await;
    Ok(())
}

fn configure_groq_key(key_path: &Path) -> Result<String> {
    if key_path.exists()
        && confirm(
            &format!("Use existing Groq key at {}?", key_path.display()),
            true,
        )?
    {
        return Ok(r#"{ file = "~/.config/imla/groq.key" }"#.into());
    }
    let key = prompt(
        "Groq API key (paste gsk_... to save to ~/.config/imla/groq.key, or leave blank to use $GROQ_API_KEY)",
        "",
    )?;
    if key.is_empty() {
        return Ok(r#"{ env = "GROQ_API_KEY" }"#.into());
    }
    if let Some(parent) = key_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(key_path, format!("{key}\n"))
        .with_context(|| format!("writing {}", key_path.display()))?;
    std::fs::set_permissions(key_path, std::fs::Permissions::from_mode(0o600))?;
    println!("Saved key to {} (mode 0600)", key_path.display());
    Ok(r#"{ file = "~/.config/imla/groq.key" }"#.into())
}

fn render_config(
    dictate: &str,
    next_lang: &str,
    languages: &[String],
    api_key_toml: &str,
    polish: bool,
) -> String {
    let lang_list = languages
        .iter()
        .map(|l| format!("{l:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "# imla configuration. Every key is optional; the daemon never writes this file.\n\
         \n\
         [hotkeys]\n\
         dictate = {dictate:?}        # tap to toggle, hold for push-to-talk\n\
         next_language = {next_lang:?}\n\
         \n\
         [languages]\n\
         list = [{lang_list}]\n\
         \n\
         # Optional per-language Whisper prompts:\n\
         # [languages.prompts]\n\
         # en = \"Technical dictation with clean punctuation.\"\n\
         # ar = \"إملاء عربي واضح بعلامات الترقيم.\"\n\
         \n\
         [segmentation]\n\
         pause = \"1s\"               # silence that ends a part\n\
         max_part = \"3m\"            # fallback split ceiling (valley search + 1.5s overlap)\n\
         \n\
         [transcription]\n\
         providers = [\"groq\"]\n\
         \n\
         [provider.groq]\n\
         # Tried in order; on Groq's free tier each model has its own daily quota.\n\
         model = [\"whisper-large-v3-turbo\", \"whisper-large-v3\"]\n\
         api_key = {api_key_toml}\n\
         \n\
         [cleanup]\n\
         filter_hallucinations = true\n\
         filter_fillers = true\n\
         extra_fillers = []\n\
         \n\
         [polish]\n\
         enabled = {polish}\n\
         \n\
         [output]\n\
         paste = \"shift+insert\"     # or \"ctrl+v\", or \"none\" to only copy\n\
         terminal_paste = \"ctrl+shift+v\"\n\
         restore_clipboard = false\n\
         \n\
         [ui]\n\
         show_pill = true\n\
         show_tray = true\n\
         sounds = true\n\
         \n\
         [history]\n\
         keep_days = 30\n\
         max_size = \"2GB\"\n"
    )
}

fn prompt(question: &str, default: &str) -> Result<String> {
    if default.is_empty() {
        print!("{question}: ");
    } else {
        print!("{question} [{default}]: ");
    }
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    let trimmed = line.trim();
    if trimmed.is_empty() {
        Ok(default.to_owned())
    } else {
        Ok(trimmed.to_owned())
    }
}

fn confirm(question: &str, default_yes: bool) -> Result<bool> {
    let hint = if default_yes { "Y/n" } else { "y/N" };
    print!("{question} [{hint}]: ");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    let ans = line.trim().to_ascii_lowercase();
    Ok(match ans.as_str() {
        "" => default_yes,
        "y" | "yes" => true,
        "n" | "no" => false,
        _ => default_yes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_config_parses_cleanly() {
        let toml_text = render_config(
            "F9",
            "F8",
            &["auto".into(), "en".into(), "ar".into()],
            r#"{ env = "GROQ_API_KEY" }"#,
            true,
        );
        let cfg: Config = toml::from_str(&toml_text).unwrap();
        assert_eq!(cfg.hotkeys.dictate, "F9");
        assert_eq!(cfg.languages.list, ["auto", "en", "ar"]);
        assert!(cfg.polish.enabled);
    }
}
