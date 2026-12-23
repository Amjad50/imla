# imla

<img src="assets/imla.svg" alt="imla" width="72"/>

[![Build status](https://github.com/Amjad50/imla/actions/workflows/ci.yml/badge.svg)](https://github.com/Amjad50/imla/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/imla)](https://crates.io/crates/imla)
[![license](https://img.shields.io/github/license/Amjad50/imla)](./LICENSE)

**imla** is a lightweight voice dictation tool for Linux (Wayland) written in Rust.

Press a shortcut, speak, and the transcribed text is pasted where your cursor is using Groq, Azure Speech, or any OpenAI-compatible Whisper API. It splits and transcribes speech in the background at pauses so pasting on stop is nearly instant (with an optional live-paste toggle in the tray or CLI), lets you switch dictation languages mid-sentence, and keeps local recordings in history so failed requests can be retried.

## Installation

### Prebuilt binaries / Cargo

You can install `imla` from [crates.io](https://crates.io/crates/imla) using `cargo-binstall` or `cargo`:

```sh
cargo binstall imla
# or
cargo install imla
```

Prebuilt Linux binaries (`x86_64` and `aarch64`) are also attached to [Releases](https://github.com/Amjad50/imla/releases). Drop the binary in `~/.local/bin/imla` and make it executable.

### Building from source

```sh
cargo build --release
install -Dm 755 target/release/imla ~/.local/bin/imla
```

### Setup

Run the setup wizard to create `~/.config/imla/config.toml` and enable the systemd user service:

```sh
imla setup
```

If you already manage your config (e.g. with dotfiles/chezmoi, see [dist/chezmoi.toml.example](./dist/chezmoi.toml.example)), register the service directly:

```sh
imla install
```

On KDE Plasma, add your user to the `input` group once (`sudo usermod -aG input $USER`, then re-login) for silent auto-paste via `/dev/uinput`. On Hyprland, Sway, and niri it works out of the box via `virtual-keyboard`.

## Controls

| Input | Action |
| --- | --- |
| `F9` (tap) | Start / stop dictating |
| `F9` (hold) | Push-to-talk |
| `F8` | Cycle dictation language |
| Tray left-click | Toggle dictation |
| Tray middle-click | Cycle language |
| Tray right-click | Live-paste toggle, language menu & recent dictations |

## Configuration

Config lives at `~/.config/imla/config.toml` (all keys are optional):

```toml
[hotkeys]
dictate = "F9"
next_language = "F8"

[languages]
list = ["auto", "en", "ar"]

[provider.groq]
# Tried in order. Groq's free tier limits each model separately (100 requests a day),
# so a model that runs out rests until its quota is back and the next one takes over.
model = ["whisper-large-v3-turbo", "whisper-large-v3"]
api_key = { file = "~/.config/imla/groq.key" } # or { env = "GROQ_API_KEY" } / { cmd = "..." }
```

To use Azure Speech (MAI-Transcribe), name the provider `azure`:

```toml
[transcription]
providers = ["azure", "groq"] # tried in order

[provider.azure]
base_url = "https://<region>.api.cognitive.microsoft.com" # the resource's endpoint
model = "MAI-Transcribe-2.5" # the default
api_key = { file = "~/.config/imla/azure.key" }
```

`languages.prompts` are not sent to Azure, which has no equivalent.

## CLI

```sh
imla toggle | start | stop | cancel
imla lang [next | <code>]
imla live [on | off | toggle]
imla status [--follow | --json]
imla history [id]
imla retry <id>
imla transcribe [-l <lang>] [-m <model>] <file>...   # voice notes etc. (ogg, opus, mp3, m4a, wav, webm, flac)
imla doctor
```

## License

This project is under [MIT](./LICENSE) license.
