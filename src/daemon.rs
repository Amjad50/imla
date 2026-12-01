//! The daemon: one process that owns the microphone, the history, the
//! providers and the keyboard, driven over the control socket.
//!
//! A dictation is a recorder (microphone → parts) feeding a pipeline: each
//! part is numbered, given the language selected at that moment, saved, and
//! transcribed concurrently, then typed strictly in order by the typist.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Mutex, Notify, Semaphore, mpsc, watch};

use crate::clean;
use crate::config::{Cleanup, Config, Languages};
use crate::hotkeys::Action;
use crate::ipc::{Reply, Request, Status};
use crate::output::{FocusDetector, Keyboard, Saved, parse_chord, set_selections};
use crate::overlay::{OverlayAction, OverlayHandle, PillState};
use crate::polish::Polisher;
use crate::recorder::Recorder;
use crate::sound::{self, Cue};
use crate::state::State;
use crate::store::{Dictation, Done, Store};
use crate::stt::{OpenAi, Retry, Transcript};
use crate::tray::{TrayAction, TrayHandle};
use crate::vad::{self, Part};
use crate::{audio, paths};

/// Parts transcribed at once.
const IN_FLIGHT: usize = 3;
/// Attempts per provider before falling back to the next one.
const ATTEMPTS: u32 = 3;
/// The clipboard is put back (or consolidated in live-paste mode) once pastes
/// have paused this long.
const RESTORE_AFTER: Duration = Duration::from_millis(600);
/// Time for the Wayland selection offer to flush and reach the focused window
/// before the paste keys are pressed.
const CLIPBOARD_SETTLE: Duration = Duration::from_millis(40);
/// Time for the focused app to read the selection before it changes again.
const PASTE_SETTLE: Duration = Duration::from_millis(120);

/// What every dictation shares, fixed for the daemon's lifetime.
struct Shared {
    store: Store,
    providers: Vec<(String, OpenAi)>,
    /// Why no provider is usable, when none is.
    providers_error: Option<String>,
    vad_model: PathBuf,
    params: vad::Params,
    languages: Vec<String>,
    language_config: Languages,
    cleanup: Cleanup,
    polisher: Option<Polisher>,
    language: watch::Sender<String>,
    state: std::sync::Mutex<State>,
    typist: mpsc::UnboundedSender<Typed>,
    in_flight: Semaphore,
    /// Parts cut but not typed yet, over all dictations.
    pending: AtomicUsize,
    /// Whether the microphone is actively recording.
    recording: AtomicBool,
    /// Whether parts are pasted live at pauses (`false` pastes once on Stop).
    live_paste: AtomicBool,
    /// Active dictation id while recording (for instant status snapshots).
    dictation_id: std::sync::Mutex<Option<String>>,
    /// Broadcasts daemon status snapshots to `imla status --follow` clients.
    status_tx: watch::Sender<Status>,
    /// Floating Flow-style pill overlay, if layer-shell is available.
    overlay: Option<OverlayHandle>,
    /// System tray icon (StatusNotifierItem), if available.
    tray: Option<TrayHandle>,
    /// Whether start/stop/cancel sound cues are enabled.
    sounds: bool,
}

struct Active {
    dictation: String,
    recorder: Recorder,
    cancelled: Arc<AtomicBool>,
}

type Current = Mutex<Option<Active>>;

pub async fn run() -> Result<()> {
    let config = Config::load()?;
    let socket = paths::socket();
    let listener = bind(&socket).await?;
    let data = paths::data_dir();

    let mut providers = Vec::new();
    let mut errors = Vec::new();
    for name in &config.transcription.providers {
        let settings = config.provider.get(name).cloned().unwrap_or_default();
        match OpenAi::new(name, &settings) {
            Ok(p) => providers.push((name.clone(), p)),
            Err(e) => errors.push(format!("{e:#}")),
        }
    }
    let providers_error = providers.is_empty().then(|| {
        let why = errors.join("; ");
        if why.is_empty() {
            "no providers in transcription.providers".into()
        } else {
            why
        }
    });
    if let Some(e) = &providers_error {
        tracing::error!("cannot transcribe: {e}");
    }

    let mut languages = config.languages.list.clone();
    if languages.is_empty() {
        languages.push("auto".into());
    }
    let state = State::load_from(&State::path());
    let language = state
        .language
        .clone()
        .filter(|l| languages.contains(l))
        .unwrap_or_else(|| languages[0].clone());
    let live_paste = state.live_paste.unwrap_or(config.output.live_paste);

    // Portals key permissions and shortcuts by app id; say who we are first.
    match crate::APP_ID.try_into() {
        Ok(id) => {
            if let Err(e) = ashpd::register_host_app(id).await {
                tracing::warn!("registering with the portals as {}: {e}", crate::APP_ID);
            }
        }
        Err(e) => tracing::warn!("bad app id: {e}"),
    }

    // `paste = "none"`: text only goes to the clipboard, no keys are pressed.
    let chord = match config.output.paste.as_str() {
        "none" => None,
        chord => Some(parse_chord(chord)?),
    };
    let terminal_chord = match config.output.terminal_paste.as_str() {
        "none" => None,
        chord => Some(parse_chord(chord)?),
    };
    let (typist, typed) = mpsc::unbounded_channel();

    let (overlay_tx, overlay_rx) = mpsc::unbounded_channel();
    let overlay = if config.ui.show_pill {
        match OverlayHandle::spawn(languages.clone(), language.clone(), overlay_tx) {
            Ok(handle) => {
                tracing::info!("overlay pill ready");
                Some(handle)
            }
            Err(e) => {
                tracing::info!("overlay pill unavailable (continuing without it): {e:#}");
                None
            }
        }
    } else {
        None
    };

    let (tray_tx, tray_rx) = mpsc::unbounded_channel();
    let tray = if config.ui.show_tray {
        match TrayHandle::spawn(
            languages.clone(),
            language.clone(),
            live_paste,
            config.hotkeys.dictate.clone(),
            config.hotkeys.next_language.clone(),
            data.clone(),
            tray_tx,
        )
        .await
        {
            Ok(handle) => {
                tracing::info!("system tray ready");
                Some(handle)
            }
            Err(e) => {
                tracing::info!("system tray unavailable (continuing without it): {e:#}");
                None
            }
        }
    } else {
        None
    };

    let polisher = match Polisher::from_config(
        &config.polish,
        &config.provider,
        config.transcription.providers.first().map(String::as_str),
    ) {
        Ok(Some(p)) => {
            tracing::info!("polish enabled ({})", p.model());
            Some(p)
        }
        Ok(None) => None,
        Err(e) => {
            tracing::warn!("polish disabled: {e:#}");
            None
        }
    };

    let initial_status = Status {
        recording: false,
        dictation: None,
        language: language.clone(),
        live_paste,
        pending: 0,
    };
    let shared = Arc::new(Shared {
        store: Store::open(&data)?,
        providers,
        providers_error,
        vad_model: vad::model_file(&data)?,
        params: vad::Params::new(config.segmentation.pause, config.segmentation.max_part),
        languages,
        language_config: config.languages.clone(),
        cleanup: config.cleanup.clone(),
        polisher,
        language: watch::channel(language).0,
        state: std::sync::Mutex::new(state),
        typist,
        in_flight: Semaphore::new(IN_FLIGHT),
        pending: AtomicUsize::new(0),
        recording: AtomicBool::new(false),
        live_paste: AtomicBool::new(live_paste),
        dictation_id: std::sync::Mutex::new(None),
        status_tx: watch::channel(initial_status).0,
        overlay,
        tray,
        sounds: config.ui.sounds,
    });
    tokio::spawn(run_typist(
        typed,
        chord,
        terminal_chord,
        config.output.restore_clipboard,
    ));
    let keep = Duration::from_secs(u64::from(config.history.keep_days) * 86_400);
    let max_size = config.history.max_size;
    tokio::spawn({
        let shared = shared.clone();
        async move {
            recover(&shared).await;
            loop {
                match shared.store.apply_retention(keep, max_size) {
                    Ok(0) => {}
                    Ok(n) => tracing::info!("retention freed {n} bytes of audio"),
                    Err(e) => tracing::warn!("retention: {e:#}"),
                }
                tokio::time::sleep(Duration::from_secs(6 * 3600)).await;
            }
        }
    });

    tracing::info!("listening on {}", socket.display());
    let current: Arc<Current> = Arc::default();
    let quit = Arc::new(Notify::new());
    spawn_hotkeys(config.hotkeys.clone(), shared.clone(), current.clone());
    spawn_overlay_actions(overlay_rx, shared.clone(), current.clone());
    spawn_tray_actions(tray_rx, shared.clone(), current.clone(), quit.clone());
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    loop {
        tokio::select! {
            conn = listener.accept() => {
                let (stream, _) = conn?;
                tokio::spawn(serve(stream, shared.clone(), current.clone()));
            }
            _ = tokio::signal::ctrl_c() => break,
            _ = terminate.recv() => break,
            _ = quit.notified() => break,
        }
    }

    tracing::info!("shutting down");
    if let Some(overlay) = &shared.overlay {
        overlay.shutdown();
    }
    if let Some(tray) = &shared.tray {
        tray.shutdown().await;
    }
    if let Some(active) = current.lock().await.take() {
        shared.recording.store(false, Ordering::Relaxed);
        let _ = tokio::task::spawn_blocking(move || active.recorder.stop()).await;
    }
    let deadline = Instant::now() + Duration::from_secs(15);
    while shared.pending.load(Ordering::Relaxed) > 0 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let _ = std::fs::remove_file(&socket);
    Ok(())
}

/// Binds the control socket, refusing to start next to a running daemon.
async fn bind(socket: &std::path::Path) -> Result<UnixListener> {
    if UnixStream::connect(socket).await.is_ok() {
        bail!("imla is already running ({})", socket.display());
    }
    let _ = std::fs::remove_file(socket);
    UnixListener::bind(socket).with_context(|| format!("binding {}", socket.display()))
}

async fn serve(stream: UnixStream, shared: Arc<Shared>, current: Arc<Current>) {
    let (read, mut write) = stream.into_split();
    let mut line = String::new();
    if BufReader::new(read).read_line(&mut line).await.is_err() {
        return;
    }
    let request = match serde_json::from_str::<Request>(&line) {
        Ok(Request::Follow) => return serve_follow(write, &shared).await,
        Ok(request) => request,
        Err(e) => {
            let reply = Reply::Error {
                message: format!("bad request: {e}"),
            };
            let mut out = serde_json::to_string(&reply).unwrap_or_default();
            out.push('\n');
            let _ = write.write_all(out.as_bytes()).await;
            return;
        }
    };
    let reply = match handle(request, &shared, &current).await {
        Ok(()) => Reply::Ok {
            status: status(&shared, &current).await,
        },
        Err(e) => Reply::Error {
            message: format!("{e:#}"),
        },
    };
    let mut reply = serde_json::to_string(&reply).unwrap_or_default();
    reply.push('\n');
    let _ = write.write_all(reply.as_bytes()).await;
}

async fn serve_follow(mut write: tokio::net::unix::OwnedWriteHalf, shared: &Shared) {
    let mut rx = shared.status_tx.subscribe();
    loop {
        let current = rx.borrow_and_update().clone();
        let mut line = match serde_json::to_string(&current) {
            Ok(s) => s,
            Err(_) => return,
        };
        line.push('\n');
        if write.write_all(line.as_bytes()).await.is_err() {
            return;
        }
        if rx.changed().await.is_err() {
            return;
        }
    }
}

fn publish_status(shared: &Shared) {
    let snap = Status {
        recording: shared.recording.load(Ordering::Relaxed),
        dictation: shared
            .dictation_id
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone(),
        language: shared.language.borrow().clone(),
        live_paste: shared.live_paste.load(Ordering::Relaxed),
        pending: shared.pending.load(Ordering::Relaxed),
    };
    shared.status_tx.send_if_modified(|cur| {
        if *cur == snap {
            false
        } else {
            *cur = snap;
            true
        }
    });
}

async fn status(shared: &Shared, current: &Current) -> Status {
    let current = current.lock().await;
    Status {
        recording: current.is_some(),
        dictation: current.as_ref().map(|a| a.dictation.clone()),
        language: shared.language.borrow().clone(),
        live_paste: shared.live_paste.load(Ordering::Relaxed),
        pending: shared.pending.load(Ordering::Relaxed),
    }
}

async fn handle(request: Request, shared: &Arc<Shared>, current: &Current) -> Result<()> {
    match request {
        Request::Toggle => {
            if current.lock().await.is_some() {
                stop(shared, current, false).await
            } else {
                start(shared, current).await
            }
        }
        Request::Start => start(shared, current).await,
        Request::Stop => stop(shared, current, false).await,
        Request::Cancel => stop(shared, current, true).await,
        Request::NextLanguage => {
            let now = shared.language.borrow().clone();
            let at = shared
                .languages
                .iter()
                .position(|l| *l == now)
                .map_or(0, |i| i + 1);
            set_language(
                shared,
                shared.languages[at % shared.languages.len()].clone(),
                true,
            )
        }
        Request::SetLanguage { language } => set_language(shared, language, true),
        Request::SetLivePaste { enabled } => set_live_paste(shared, enabled),
        Request::ToggleLivePaste => {
            let next = !shared.live_paste.load(Ordering::Relaxed);
            set_live_paste(shared, next)
        }
        Request::Status | Request::Follow => Ok(()),
        Request::Retry { id } => {
            shared.store.parts(&id)?;
            let shared = shared.clone();
            tokio::spawn(async move {
                match retry(&shared, &id).await {
                    Ok(text) => notify(
                        "Dictation retried",
                        &format!("Its text is on the clipboard:\n{text}"),
                    ),
                    Err(e) => notify("Retry failed", &format!("{e:#}")),
                }
            });
            Ok(())
        }
    }
}

/// Turns hotkey presses into requests: a tap toggles, and releasing a key
/// held for push-to-talk stops the dictation that press started.
fn spawn_hotkeys(keys: crate::config::Hotkeys, shared: Arc<Shared>, current: Arc<Current>) {
    let (tx, mut rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        if let Err(e) = crate::hotkeys::run(&keys, tx).await {
            tracing::warn!("hotkeys: {e:#}");
        }
    });
    tokio::spawn(async move {
        let mut press_started = false;
        while let Some(action) = rx.recv().await {
            let request = match action {
                Action::DictateDown => {
                    press_started = current.lock().await.is_none();
                    Request::Toggle
                }
                Action::DictateHeldUp if press_started => Request::Stop,
                Action::DictateHeldUp => continue,
                Action::NextLanguage => Request::NextLanguage,
                Action::Cancel => Request::Cancel,
            };
            if let Err(e) = handle(request, &shared, &current).await {
                tracing::warn!("{e:#}");
            }
        }
    });
}

fn spawn_overlay_actions(
    mut rx: mpsc::UnboundedReceiver<OverlayAction>,
    shared: Arc<Shared>,
    current: Arc<Current>,
) {
    tokio::spawn(async move {
        while let Some(action) = rx.recv().await {
            let res = match action {
                OverlayAction::Stop => stop(&shared, &current, false).await,
                OverlayAction::Cancel => stop(&shared, &current, true).await,
                OverlayAction::SelectLanguage(language) => set_language(&shared, language, false),
            };
            if let Err(e) = res {
                tracing::warn!("overlay action: {e:#}");
            }
        }
    });
}

fn spawn_tray_actions(
    mut rx: mpsc::UnboundedReceiver<TrayAction>,
    shared: Arc<Shared>,
    current: Arc<Current>,
    quit: Arc<Notify>,
) {
    tokio::spawn(async move {
        while let Some(action) = rx.recv().await {
            let res = match action {
                TrayAction::Toggle => handle(Request::Toggle, &shared, &current).await,
                TrayAction::Stop => stop(&shared, &current, false).await,
                TrayAction::Cancel => stop(&shared, &current, true).await,
                TrayAction::NextLanguage => handle(Request::NextLanguage, &shared, &current).await,
                TrayAction::SelectLanguage(language) => set_language(&shared, language, true),
                TrayAction::SetLivePaste(enabled) => set_live_paste(&shared, enabled),
                TrayAction::CopyText(text) => {
                    tokio::task::spawn_blocking(move || crate::output::copy_to_clipboard(&text))
                        .await
                        .unwrap_or_else(|e| Err(anyhow!("{e}")))
                }
                TrayAction::Quit => {
                    quit.notify_one();
                    break;
                }
            };
            if let Err(e) = res {
                tracing::warn!("tray action: {e:#}");
            }
        }
    });
}

fn sync_pill(shared: &Shared) {
    publish_status(shared);
    let state = if shared.recording.load(Ordering::Relaxed) {
        PillState::Listening
    } else if shared.pending.load(Ordering::Relaxed) > 0 {
        PillState::Processing
    } else {
        PillState::Idle
    };
    if let Some(overlay) = &shared.overlay {
        overlay.set_state(state);
    }
    if let Some(tray) = shared.tray.clone() {
        tokio::spawn(async move {
            tray.set_state(state).await;
        });
    }
}

fn set_language(shared: &Shared, language: String, flash: bool) -> Result<()> {
    tracing::info!("language: {language}");
    shared.language.send_replace(language.clone());
    publish_status(shared);
    if let Some(overlay) = &shared.overlay {
        overlay.set_language(language.clone(), flash);
    }
    if let Some(tray) = shared.tray.clone() {
        let lang = language.clone();
        tokio::spawn(async move {
            tray.set_language(lang).await;
        });
    }
    let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    state.language = Some(language);
    state.save_to(&State::path())
}

fn set_live_paste(shared: &Shared, enabled: bool) -> Result<()> {
    tracing::info!("live_paste: {enabled}");
    shared.live_paste.store(enabled, Ordering::Relaxed);
    publish_status(shared);
    if let Some(tray) = shared.tray.clone() {
        tokio::spawn(async move {
            tray.set_live_paste(enabled).await;
        });
    }
    let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    state.live_paste = Some(enabled);
    state.save_to(&State::path())
}

async fn start(shared: &Arc<Shared>, current: &Current) -> Result<()> {
    let mut current = current.lock().await;
    if current.is_some() {
        return Ok(());
    }
    if let Some(e) = &shared.providers_error {
        notify(
            "imla cannot transcribe",
            &format!("{e}. Check `imla config`."),
        );
        bail!("cannot transcribe: {e}");
    }
    let dictation = shared.store.begin()?;
    let (parts_tx, parts_rx) = mpsc::unbounded_channel();
    let level_out = shared.overlay.as_ref().map(OverlayHandle::level_slot);
    let started = tokio::task::spawn_blocking({
        let (params, model, live) = (
            shared.params,
            shared.vad_model.clone(),
            dictation.live_audio(),
        );
        move || Recorder::start(params, &model, live, parts_tx, level_out)
    })
    .await?;
    let recorder = match started {
        Ok(r) => r,
        Err(e) => {
            shared.store.finish(&dictation, "done")?;
            notify("imla cannot record", &format!("{e:#}"));
            return Err(e);
        }
    };
    tracing::info!("dictation {} started", dictation.id);
    let cancelled = Arc::new(AtomicBool::new(false));
    *current = Some(Active {
        dictation: dictation.id.clone(),
        recorder,
        cancelled: cancelled.clone(),
    });
    *shared
        .dictation_id
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(dictation.id.clone());
    shared.recording.store(true, Ordering::Relaxed);
    sync_pill(shared);
    if shared.sounds {
        sound::play(Cue::Start);
    }
    tokio::spawn(pipeline(shared.clone(), dictation, parts_rx, cancelled));
    Ok(())
}

async fn stop(shared: &Shared, current: &Current, cancel: bool) -> Result<()> {
    let Some(active) = current.lock().await.take() else {
        return Ok(());
    };
    tracing::info!(
        "dictation {} {}",
        active.dictation,
        if cancel { "cancelled" } else { "stopped" }
    );
    active.cancelled.store(cancel, Ordering::Relaxed);
    *shared
        .dictation_id
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
    shared.recording.store(false, Ordering::Relaxed);
    if shared.sounds {
        sound::play(if cancel { Cue::Cancel } else { Cue::Stop });
    }
    let res = tokio::task::spawn_blocking(move || {
        if cancel {
            active.recorder.cancel()
        } else {
            active.recorder.stop()
        }
    })
    .await?;
    sync_pill(shared);
    res
}

/// Saves, transcribes and types the parts of one dictation as they are cut.
async fn pipeline(
    shared: Arc<Shared>,
    dictation: Dictation,
    mut parts: mpsc::UnboundedReceiver<Part>,
    cancelled: Arc<AtomicBool>,
) {
    let (order_tx, mut order_rx) =
        mpsc::unbounded_channel::<(bool, tokio::task::JoinHandle<Option<String>>)>();
    let typer = tokio::spawn({
        let (shared, cancelled) = (shared.clone(), cancelled.clone());
        let id = dictation.id.clone();
        async move {
            let mut first = true;
            let mut prev_text = String::new();
            let mut deferred = String::new();
            while let Some((overlapped, part)) = order_rx.recv().await {
                let text = part
                    .await
                    .ok()
                    .flatten()
                    .map(|t| {
                        if overlapped && !prev_text.is_empty() {
                            clean::strip_overlap(&prev_text, &t)
                        } else {
                            t
                        }
                    })
                    .filter(|t| !t.is_empty());
                if let Some(text) = text
                    && !cancelled.load(Ordering::Relaxed)
                {
                    prev_text = text.clone();
                    if shared.live_paste.load(Ordering::Relaxed) {
                        let out = if deferred.is_empty() {
                            text
                        } else {
                            let mut combined = std::mem::take(&mut deferred);
                            combined.push(' ');
                            combined.push_str(&text);
                            combined
                        };
                        let out = if first { out } else { format!(" {out}") };
                        let dictation = id.clone();
                        let _ = shared.typist.send(Typed {
                            dictation,
                            text: out,
                        });
                        first = false;
                    } else {
                        if !deferred.is_empty() {
                            deferred.push(' ');
                        }
                        deferred.push_str(&text);
                    }
                }
                shared.pending.fetch_sub(1, Ordering::Relaxed);
                sync_pill(&shared);
            }
            if !deferred.is_empty() && !cancelled.load(Ordering::Relaxed) {
                let text = if first {
                    deferred
                } else {
                    format!(" {deferred}")
                };
                let _ = shared.typist.send(Typed {
                    dictation: id,
                    text,
                });
            }
        }
    });

    let mut seq = 0;
    while let Some(part) = parts.recv().await {
        seq += 1;
        shared.pending.fetch_add(1, Ordering::Relaxed);
        sync_pill(&shared);
        let overlapped = part.overlapped;
        // Bound now, when the part is cut and sent: a switch while speaking
        // applies to the sentence being spoken.
        let language = Some(shared.language.borrow().clone()).filter(|l| l != "auto");
        let saved = save_part(&shared, &dictation, seq, &part, language.as_deref()).await;
        let samples = part.samples;
        let job = tokio::spawn({
            let (shared, id) = (shared.clone(), dictation.id.clone());
            async move {
                let flac = match saved {
                    Ok(flac) => flac,
                    Err(e) => {
                        tracing::error!("part {seq} of {id} not saved: {e:#}");
                        return None;
                    }
                };
                transcribe_part(&shared, &id, seq, flac, Some(samples), language.as_deref()).await
            }
        });
        let _ = order_tx.send((overlapped, job));
    }
    drop(order_tx);
    let _ = typer.await;
    let status = if cancelled.load(Ordering::Relaxed) {
        "cancelled"
    } else {
        "done"
    };
    if let Err(e) = shared.store.finish(&dictation, status) {
        tracing::error!("finishing {}: {e:#}", dictation.id);
    }
}

async fn save_part(
    shared: &Shared,
    d: &Dictation,
    seq: u32,
    part: &Part,
    language: Option<&str>,
) -> Result<Vec<u8>> {
    let samples = part.samples.clone();
    let flac = tokio::task::spawn_blocking(move || audio::flac(&samples)).await??;
    shared
        .store
        .add_part(d, seq, part.start, part.end(), language, &flac)?;
    Ok(flac)
}

/// Minimum audio length (in samples) eligible for automatic split-fallback on
/// provider failure (20 seconds at 16 kHz).
const MIN_FALLBACK_SPLIT_SAMPLES: usize = 20 * vad::RATE;
/// Maximum recursive bisection depth when splitting a failing part.
const MAX_FALLBACK_DEPTH: u8 = 4;

/// Transcribes one saved part, runs text cleanup and optional LLM polish,
/// records raw + cleaned text in history, and returns `None` if failed or filtered.
///
/// If the provider rejects a large part (e.g. HTTP 413 payload too large) and
/// raw `samples` are available, automatically splits the audio at quiet valleys
/// with 1.5 s overlap and transcribes the splits one by one.
async fn transcribe_part(
    shared: &Shared,
    id: &str,
    seq: u32,
    flac: Vec<u8>,
    samples: Option<Vec<f32>>,
    language: Option<&str>,
) -> Option<String> {
    let _permit = shared.in_flight.acquire().await.ok()?;
    let began = Instant::now();
    let prompt = shared.language_config.prompt_for(language);
    let outcome = match transcribe(&shared.providers, flac, language, prompt).await {
        Ok(ok) => Ok(ok),
        Err((message, attempts)) => {
            if let Some(pcm) = samples
                && pcm.len() >= MIN_FALLBACK_SPLIT_SAMPLES
            {
                tracing::warn!(
                    "part {seq} of {id} failed ({message}); falling back to split transcription"
                );
                transcribe_split_fallback(shared, &pcm, language, prompt, 0)
                    .await
                    .map(|(name, model, transcript, extra_attempts)| {
                        (name, model, transcript, attempts + extra_attempts)
                    })
                    .map_err(|(err, extra_attempts)| (err, attempts + extra_attempts))
            } else {
                Err((message, attempts))
            }
        }
    };
    match outcome {
        Ok((name, model, transcript, attempts)) => {
            let mut text = clean::clean_transcript(&transcript, &shared.cleanup);
            if !text.is_empty()
                && let Some(polisher) = &shared.polisher
            {
                text = polisher.polish(&text, language).await;
            }
            let done = Done {
                provider: &name,
                model: &model,
                transcript: &transcript,
                text: &text,
                attempts,
                latency: began.elapsed(),
            };
            if let Err(e) = shared.store.part_done(id, seq, &done) {
                tracing::error!("recording part {seq} of {id}: {e:#}");
            }
            if text.is_empty() {
                tracing::info!(
                    "part {seq} of {id} filtered in {:?} (raw: {:?})",
                    began.elapsed(),
                    transcript.text
                );
                None
            } else {
                tracing::info!("part {seq} of {id} in {:?}: {:?}", began.elapsed(), text);
                Some(text)
            }
        }
        Err((message, attempts)) => {
            tracing::error!("part {seq} of {id} failed: {message}");
            let _ = shared.store.part_failed(id, seq, &message, attempts);
            notify(
                "A part could not be transcribed",
                &format!(
                    "Part {seq} of dictation {id}: {message}\nIts audio is saved: imla retry {id}"
                ),
            );
            None
        }
    }
}

type TranscribeResult = Result<(String, String, Transcript, u32), (String, u32)>;

/// Recursively bisects `samples` at its quietest middle energy valley (with
/// 1.5 s overlap) and transcribes the pieces sequentially, deduplicating the
/// overlap boundary.
fn transcribe_split_fallback<'a>(
    shared: &'a Shared,
    samples: &'a [f32],
    language: Option<&'a str>,
    prompt: Option<&'a str>,
    depth: u8,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = TranscribeResult> + Send + 'a>> {
    Box::pin(async move {
        let overlap = vad::frames(Duration::from_millis(1500)) * vad::FRAME;
        let Some((left, right)) = vad::Segmenter::split_samples_fallback(samples, overlap) else {
            return Err(("audio too short to split further".into(), 0));
        };
        let mut total_attempts = 0u32;
        let mut last_name = String::new();
        let mut last_model = String::new();
        let mut detected_lang = None;
        let mut combined = String::new();

        for (idx, chunk) in [left, right].into_iter().enumerate() {
            let chunk_for_flac = chunk.clone();
            let flac = tokio::task::spawn_blocking(move || audio::flac(&chunk_for_flac))
                .await
                .map_err(|e| (format!("flac task failed: {e}"), total_attempts))?
                .map_err(|e| (format!("flac encode failed: {e:#}"), total_attempts))?;

            let res = match transcribe(&shared.providers, flac, language, prompt).await {
                Ok(ok) => ok,
                Err((err, att)) => {
                    total_attempts += att;
                    if depth + 1 < MAX_FALLBACK_DEPTH && chunk.len() >= MIN_FALLBACK_SPLIT_SAMPLES {
                        transcribe_split_fallback(shared, &chunk, language, prompt, depth + 1)
                            .await
                            .map_err(|(e, a)| (e, total_attempts + a))?
                    } else {
                        return Err((err, total_attempts));
                    }
                }
            };
            let (name, model, transcript, att) = res;
            total_attempts += att;
            last_name = name;
            last_model = model;
            if detected_lang.is_none() {
                detected_lang = transcript.language.clone();
            }
            let piece = clean::clean_transcript(&transcript, &shared.cleanup);
            let piece = if idx > 0 && !combined.is_empty() && !piece.is_empty() {
                clean::strip_overlap(&combined, &piece)
            } else {
                piece
            };
            if !piece.is_empty() {
                if !combined.is_empty() {
                    combined.push(' ');
                }
                combined.push_str(&piece);
            }
        }

        Ok((
            last_name,
            last_model,
            Transcript {
                text: combined,
                language: detected_lang,
                avg_logprob: None,
                no_speech_prob: None,
            },
            total_attempts,
        ))
    })
}

/// Tries each provider in order, retrying what can be retried.
/// Returns (provider, model, transcript, attempts) or (last error, attempts).
async fn transcribe(
    providers: &[(String, OpenAi)],
    flac: Vec<u8>,
    language: Option<&str>,
    prompt: Option<&str>,
) -> Result<(String, String, Transcript, u32), (String, u32)> {
    let mut attempts = 0;
    let mut last = String::from("no provider");
    for (name, provider) in providers {
        for attempt in 0..ATTEMPTS {
            attempts += 1;
            match provider.transcribe(flac.clone(), language, prompt).await {
                Ok(t) => return Ok((name.clone(), provider.model().to_owned(), t, attempts)),
                Err(e) => {
                    tracing::warn!("{name}: {e}");
                    last = format!("{name}: {e}");
                    match e.retry {
                        Retry::Never => break,
                        Retry::Later(after) if attempt + 1 < ATTEMPTS => {
                            let backoff = Duration::from_secs(1 << attempt);
                            tokio::time::sleep(
                                after.unwrap_or(backoff).min(Duration::from_secs(10)),
                            )
                            .await;
                        }
                        Retry::Later(_) => {}
                    }
                }
            }
        }
    }
    Err((last, attempts))
}

/// Transcribes a dictation's unfinished parts again; returns its whole text,
/// which is also put on the clipboard.
async fn retry(shared: &Shared, id: &str) -> Result<String> {
    let mut texts = Vec::new();
    for part in shared.store.parts(id)? {
        if part.status == "done" {
            texts.extend(part.text);
            continue;
        }
        let audio = part
            .audio
            .ok_or_else(|| anyhow!("part {} has no audio left", part.seq))?;
        let flac = tokio::fs::read(&audio)
            .await
            .with_context(|| format!("reading {}", audio.display()))?;
        let text = transcribe_part(shared, id, part.seq, flac, None, part.language.as_deref())
            .await
            .ok_or_else(|| anyhow!("part {} failed again", part.seq))?;
        texts.push(text);
    }
    let text = texts.join(" ");
    let copy = text.clone();
    tokio::task::spawn_blocking(move || crate::output::copy_to_clipboard(&copy)).await??;
    Ok(text)
}

/// Finds dictations a crash interrupted and turns their audio into history.
async fn recover(shared: &Shared) {
    let interrupted = match shared.store.interrupted() {
        Ok(found) => found,
        Err(e) => return tracing::warn!("looking for interrupted dictations: {e:#}"),
    };
    for (dictation, after) in interrupted {
        match recover_one(shared, &dictation, after).await {
            Ok(n) => {
                tracing::info!("recovered {n} part(s) of {}", dictation.id);
                notify(
                    "Recovered an interrupted dictation",
                    &format!(
                        "{n} part(s) of {} were transcribed into the history: imla history show {}",
                        dictation.id, dictation.id
                    ),
                );
            }
            Err(e) => tracing::error!("recovering {}: {e:#}", dictation.id),
        }
    }
}

async fn recover_one(shared: &Shared, dictation: &Dictation, after: Duration) -> Result<usize> {
    let pcm = tokio::fs::read(dictation.live_audio()).await?;
    let samples: Vec<f32> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| i16::from_le_bytes(b) as f32 / 32768.0)
        .collect();
    let (model, params) = (shared.vad_model.clone(), shared.params);
    let parts = tokio::task::spawn_blocking(move || -> Result<Vec<Part>> {
        let mut vad = vad::Vad::new(&model)?;
        let mut segmenter = vad::Segmenter::new(params);
        let mut parts = Vec::new();
        for (frame, prob) in vad.push(&samples)?.into_iter().chain(vad.flush()?) {
            parts.extend(segmenter.push(&frame, prob));
        }
        parts.extend(segmenter.finish());
        Ok(parts)
    })
    .await??;

    let mut seq = shared
        .store
        .parts(&dictation.id)
        .map(|p| p.len() as u32)
        .unwrap_or(0);
    let mut recovered = 0;
    for part in parts.into_iter().filter(|p| p.end() > after) {
        seq += 1;
        let flac = save_part(shared, dictation, seq, &part, None).await?;
        transcribe_part(shared, &dictation.id, seq, flac, Some(part.samples), None).await;
        recovered += 1;
    }
    shared.store.finish(dictation, "recovered")?;
    Ok(recovered)
}

/// One transcribed part, ready to go where the cursor is.
struct Typed {
    dictation: String,
    /// Starts with a space unless it is the dictation's first part.
    text: String,
}

/// Types parts in the order they arrive. With a silent key backend
/// (Wayland virtual-keyboard or `/dev/uinput`) each part is put on the
/// clipboard and pasted, then the selections are restored once pastes pause.
/// Without key injection (or when `output.paste = "none"`), the clipboard
/// holds the whole dictation so far.
async fn run_typist(
    rx: mpsc::UnboundedReceiver<Typed>,
    chord: Option<Vec<u32>>,
    terminal_chord: Option<Vec<u32>>,
    restore: bool,
) {
    let Some(chord) = chord else {
        tracing::info!("output.paste = none; dictated text goes to the clipboard");
        return copy_parts(rx).await;
    };
    match tokio::task::spawn_blocking(Keyboard::connect).await {
        Ok(Ok(keyboard)) => paste_parts(rx, keyboard, chord, terminal_chord, restore).await,
        Ok(Err(e)) => {
            tracing::warn!("cannot press paste keys, text will only reach the clipboard: {e:#}");
            copy_parts(rx).await
        }
        Err(e) => {
            tracing::warn!("keyboard task panicked, falling back to clipboard-only: {e:#}");
            copy_parts(rx).await
        }
    }
}

async fn paste_parts(
    mut rx: mpsc::UnboundedReceiver<Typed>,
    mut keyboard: Keyboard,
    chord: Vec<u32>,
    terminal_chord: Option<Vec<u32>>,
    restore: bool,
) {
    let mut saved: Option<Saved> = None;
    let mut focus = FocusDetector::default();
    // When `!restore`, keep track of multi-part dictations (live-paste mode) so
    // the full text lands on the clipboard once parts finish arriving.
    let mut current_dictation = String::new();
    let mut full_text = String::new();
    let mut parts_in_dictation = 0usize;
    let mut needs_full_copy = false;

    loop {
        let next = if saved.is_some() || needs_full_copy {
            tokio::select! {
                typed = rx.recv() => typed,
                _ = tokio::time::sleep(RESTORE_AFTER) => {
                    if let Some(saved) = saved.take() {
                        if let Ok(Err(e)) = tokio::task::spawn_blocking(move || saved.restore()).await {
                            tracing::warn!("restoring the clipboard: {e:#}");
                        }
                    } else if needs_full_copy {
                        needs_full_copy = false;
                        let copy = full_text.clone();
                        if let Ok(Err(e)) = tokio::task::spawn_blocking(move || set_selections(&copy, false)).await {
                            tracing::warn!("updating clipboard with full dictation: {e:#}");
                        }
                    }
                    continue;
                }
            }
        } else {
            rx.recv().await
        };
        let Some(Typed { dictation, text }) = next else {
            break;
        };
        if restore && saved.is_none() {
            saved = tokio::task::spawn_blocking(Saved::read).await.ok();
        }
        if !restore {
            if dictation != current_dictation {
                current_dictation = dictation;
                full_text.clear();
                parts_in_dictation = 0;
            }
            full_text.push_str(&text);
            parts_in_dictation += 1;
            needs_full_copy = parts_in_dictation > 1;
        }
        if let Ok(Err(e)) =
            tokio::task::spawn_blocking(move || set_selections(&text, restore)).await
        {
            tracing::error!("clipboard: {e:#}");
            continue;
        }
        let use_terminal = if terminal_chord.is_some() {
            let ((), is_term) =
                tokio::join!(tokio::time::sleep(CLIPBOARD_SETTLE), focus.is_terminal());
            is_term
        } else {
            tokio::time::sleep(CLIPBOARD_SETTLE).await;
            false
        };
        let keys = if use_terminal {
            terminal_chord.as_ref().unwrap_or(&chord).clone()
        } else {
            chord.clone()
        };
        let (kb, pressed) = tokio::task::spawn_blocking(move || {
            let res = keyboard.press(&keys);
            (keyboard, res)
        })
        .await
        .expect("keyboard task should not panic");
        keyboard = kb;
        if let Err(e) = pressed {
            tracing::error!("pressing the paste keys: {e:#}");
            // Leave the dictated text on the clipboard instead of clobbering it.
            saved = None;
        }
        tokio::time::sleep(PASTE_SETTLE).await;
    }
}

async fn copy_parts(mut rx: mpsc::UnboundedReceiver<Typed>) {
    let (mut dictation, mut text) = (String::new(), String::new());
    while let Some(typed) = rx.recv().await {
        if typed.dictation != dictation {
            (dictation, text) = (typed.dictation, String::new());
        }
        text.push_str(&typed.text);
        let copy = text.clone();
        if let Ok(Err(e)) =
            tokio::task::spawn_blocking(move || crate::output::copy_to_clipboard(&copy)).await
        {
            tracing::error!("clipboard: {e:#}");
        }
    }
}

fn notify(summary: &str, body: &str) {
    let (summary, body) = (summary.to_owned(), body.to_owned());
    tokio::task::spawn_blocking(move || {
        let shown = notify_rust::Notification::new()
            .appname("imla")
            .icon(crate::APP_ID)
            .summary(&summary)
            .body(&body)
            .show();
        if let Err(e) = shown {
            tracing::warn!("notification: {e}");
        }
    });
}
