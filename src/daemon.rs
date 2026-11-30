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
use tokio::sync::{Mutex, Semaphore, mpsc, watch};

use crate::config::Config;
use crate::hotkeys::Action;
use crate::ipc::{Reply, Request, Status};
use crate::output::{Keyboard, Saved, parse_chord, set_selections};
use crate::recorder::Recorder;
use crate::state::State;
use crate::store::{Dictation, Done, Store};
use crate::stt::{OpenAi, Retry, Transcript};
use crate::vad::{self, Part};
use crate::{audio, paths};

/// Parts transcribed at once.
const IN_FLIGHT: usize = 3;
/// Attempts per provider before falling back to the next one.
const ATTEMPTS: u32 = 3;
/// The clipboard is put back once pastes have paused this long.
const RESTORE_AFTER: Duration = Duration::from_millis(600);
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
    language: watch::Sender<String>,
    state: std::sync::Mutex<State>,
    typist: mpsc::UnboundedSender<Typed>,
    in_flight: Semaphore,
    /// Parts cut but not typed yet, over all dictations.
    pending: AtomicUsize,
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
    let (typist, typed) = mpsc::unbounded_channel();

    let shared = Arc::new(Shared {
        store: Store::open(&data)?,
        providers,
        providers_error,
        vad_model: vad::model_file(&data)?,
        params: vad::Params::new(config.segmentation.pause, config.segmentation.max_part),
        languages,
        language: watch::channel(language).0,
        state: std::sync::Mutex::new(state),
        typist,
        in_flight: Semaphore::new(IN_FLIGHT),
        pending: AtomicUsize::new(0),
    });
    tokio::spawn(run_typist(
        shared.clone(),
        typed,
        chord,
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
    spawn_hotkeys(config.hotkeys.clone(), shared.clone(), current.clone());
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    loop {
        tokio::select! {
            conn = listener.accept() => {
                let (stream, _) = conn?;
                tokio::spawn(serve(stream, shared.clone(), current.clone()));
            }
            _ = tokio::signal::ctrl_c() => break,
            _ = terminate.recv() => break,
        }
    }

    tracing::info!("shutting down");
    if let Some(active) = current.lock().await.take() {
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
    let reply = match serde_json::from_str::<Request>(&line) {
        Ok(request) => match handle(request, &shared, &current).await {
            Ok(()) => Reply::Ok {
                status: status(&shared, &current).await,
            },
            Err(e) => Reply::Error {
                message: format!("{e:#}"),
            },
        },
        Err(e) => Reply::Error {
            message: format!("bad request: {e}"),
        },
    };
    let mut reply = serde_json::to_string(&reply).unwrap_or_default();
    reply.push('\n');
    let _ = write.write_all(reply.as_bytes()).await;
}

async fn status(shared: &Shared, current: &Current) -> Status {
    let current = current.lock().await;
    Status {
        recording: current.is_some(),
        dictation: current.as_ref().map(|a| a.dictation.clone()),
        language: shared.language.borrow().clone(),
        pending: shared.pending.load(Ordering::Relaxed),
    }
}

async fn handle(request: Request, shared: &Arc<Shared>, current: &Current) -> Result<()> {
    match request {
        Request::Toggle => {
            if current.lock().await.is_some() {
                stop(current, false).await
            } else {
                start(shared, current).await
            }
        }
        Request::Start => start(shared, current).await,
        Request::Stop => stop(current, false).await,
        Request::Cancel => stop(current, true).await,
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
            )
        }
        Request::SetLanguage { language } => set_language(shared, language),
        Request::Status => Ok(()),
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

fn set_language(shared: &Shared, language: String) -> Result<()> {
    tracing::info!("language: {language}");
    shared.language.send_replace(language.clone());
    let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    state.language = Some(language);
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
    let started = tokio::task::spawn_blocking({
        let (params, model, live) = (
            shared.params,
            shared.vad_model.clone(),
            dictation.live_audio(),
        );
        move || Recorder::start(params, &model, live, parts_tx)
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
    tokio::spawn(pipeline(shared.clone(), dictation, parts_rx, cancelled));
    Ok(())
}

async fn stop(current: &Current, cancel: bool) -> Result<()> {
    let Some(active) = current.lock().await.take() else {
        return Ok(());
    };
    tracing::info!(
        "dictation {} {}",
        active.dictation,
        if cancel { "cancelled" } else { "stopped" }
    );
    active.cancelled.store(cancel, Ordering::Relaxed);
    tokio::task::spawn_blocking(move || {
        if cancel {
            active.recorder.cancel()
        } else {
            active.recorder.stop()
        }
    })
    .await?
}

/// Saves, transcribes and types the parts of one dictation as they are cut.
async fn pipeline(
    shared: Arc<Shared>,
    dictation: Dictation,
    mut parts: mpsc::UnboundedReceiver<Part>,
    cancelled: Arc<AtomicBool>,
) {
    let (order_tx, mut order_rx) =
        mpsc::unbounded_channel::<tokio::task::JoinHandle<Option<String>>>();
    let typer = tokio::spawn({
        let (shared, cancelled) = (shared.clone(), cancelled.clone());
        let id = dictation.id.clone();
        async move {
            let mut first = true;
            while let Some(part) = order_rx.recv().await {
                let text = part.await.ok().flatten().filter(|t| !t.is_empty());
                if let Some(text) = text
                    && !cancelled.load(Ordering::Relaxed)
                {
                    let text = if first { text } else { format!(" {text}") };
                    let dictation = id.clone();
                    let _ = shared.typist.send(Typed { dictation, text });
                    first = false;
                }
                shared.pending.fetch_sub(1, Ordering::Relaxed);
            }
        }
    });

    let mut seq = 0;
    while let Some(part) = parts.recv().await {
        seq += 1;
        shared.pending.fetch_add(1, Ordering::Relaxed);
        // Bound now, when the part is cut and sent: a switch while speaking
        // applies to the sentence being spoken.
        let language = Some(shared.language.borrow().clone()).filter(|l| l != "auto");
        let saved = save_part(&shared, &dictation, seq, &part, language.as_deref()).await;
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
                transcribe_part(&shared, &id, seq, flac, language.as_deref()).await
            }
        });
        let _ = order_tx.send(job);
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

/// Transcribes one saved part, recording the outcome; `None` if it failed.
async fn transcribe_part(
    shared: &Shared,
    id: &str,
    seq: u32,
    flac: Vec<u8>,
    language: Option<&str>,
) -> Option<String> {
    let _permit = shared.in_flight.acquire().await.ok()?;
    let began = Instant::now();
    match transcribe(&shared.providers, flac, language).await {
        Ok((name, model, transcript, attempts)) => {
            let done = Done {
                provider: &name,
                model: &model,
                transcript: &transcript,
                attempts,
                latency: began.elapsed(),
            };
            if let Err(e) = shared.store.part_done(id, seq, &done) {
                tracing::error!("recording part {seq} of {id}: {e:#}");
            }
            tracing::info!(
                "part {seq} of {id} in {:?}: {:?}",
                began.elapsed(),
                transcript.text
            );
            Some(transcript.text)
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

/// Tries each provider in order, retrying what can be retried.
/// Returns (provider, model, transcript, attempts) or (last error, attempts).
async fn transcribe(
    providers: &[(String, OpenAi)],
    flac: Vec<u8>,
    language: Option<&str>,
) -> Result<(String, String, Transcript, u32), (String, u32)> {
    let mut attempts = 0;
    let mut last = String::from("no provider");
    for (name, provider) in providers {
        for attempt in 0..ATTEMPTS {
            attempts += 1;
            match provider.transcribe(flac.clone(), language).await {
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
        let text = transcribe_part(shared, id, part.seq, flac, part.language.as_deref())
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
        transcribe_part(shared, &dictation.id, seq, flac, None).await;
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

/// Types parts in the order they arrive. With key access each part is pasted
/// and the selections are put back once pastes pause; without it the
/// clipboard holds the whole dictation so far.
///
/// Key access is asked for here, in the background, so a permission dialog
/// left open never blocks the daemon: parts wait in the queue meanwhile.
async fn run_typist(
    shared: Arc<Shared>,
    rx: mpsc::UnboundedReceiver<Typed>,
    chord: Option<Vec<i32>>,
    restore: bool,
) {
    let Some(chord) = chord else {
        return copy_parts(rx).await;
    };
    let mut state = shared
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    match Keyboard::connect(&mut state).await {
        Ok(keyboard) => {
            {
                let mut saved = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                saved.remote_desktop_token = state.remote_desktop_token.take();
                if let Err(e) = saved.save_to(&State::path()) {
                    tracing::warn!("saving state: {e:#}");
                }
            }
            paste_parts(rx, keyboard, chord, restore).await
        }
        Err(e) => {
            tracing::warn!("cannot press keys, text will only reach the clipboard: {e:#}");
            notify(
                "imla can only copy",
                &format!("{e:#}. Dictated text goes to the clipboard."),
            );
            copy_parts(rx).await
        }
    }
}

async fn paste_parts(
    mut rx: mpsc::UnboundedReceiver<Typed>,
    keyboard: Keyboard,
    chord: Vec<i32>,
    restore: bool,
) {
    let mut saved: Option<Saved> = None;
    loop {
        let next = if saved.is_some() {
            tokio::select! {
                typed = rx.recv() => typed,
                _ = tokio::time::sleep(RESTORE_AFTER) => {
                    let saved = saved.take().expect("checked above");
                    if let Ok(Err(e)) = tokio::task::spawn_blocking(move || saved.restore()).await {
                        tracing::warn!("restoring the clipboard: {e:#}");
                    }
                    continue;
                }
            }
        } else {
            rx.recv().await
        };
        let Some(Typed { text, .. }) = next else {
            break;
        };
        if restore && saved.is_none() {
            saved = tokio::task::spawn_blocking(Saved::read).await.ok();
        }
        if let Ok(Err(e)) = tokio::task::spawn_blocking(move || set_selections(&text)).await {
            tracing::error!("clipboard: {e:#}");
            continue;
        }
        if let Err(e) = keyboard.press(&chord).await {
            tracing::error!("pressing the paste keys: {e:#}");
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
            .icon("audio-input-microphone")
            .summary(&summary)
            .body(&body)
            .show();
        if let Err(e) = shown {
            tracing::warn!("notification: {e}");
        }
    });
}
