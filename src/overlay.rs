//! Flow-style floating dictation pill on a Wayland layer-shell surface.
//!
//! A dark capsule anchored at the bottom center of the screen, hidden while idle:
//! - dictating: active language chip + live 16-bar waveform driven by mic RMS;
//! - processing (transcribing tail): soft travelling shimmer wave;
//! - hovered while dictating: smoothly unfolds Cancel, all language chips,
//!   waveform, and Stop, so language can be switched mid-dictation with a click;
//! - language switched while idle (F8 / CLI): flashes the language chips for
//!   1.5 s with a sliding highlight, then fades away.
//!
//! Runs on its own thread with a calloop event loop. Never takes keyboard
//! focus (`KeyboardInteractivity::None`), and sets the surface input region to
//! just the visible capsule (empty when hidden), so clicks pass through.

use std::f32::consts::PI;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use smithay_client_toolkit::compositor::{CompositorHandler, CompositorState, Region};
use smithay_client_toolkit::output::{OutputHandler, OutputState};
use smithay_client_toolkit::reexports::calloop::channel::{self, Event as ChannelEvent};
use smithay_client_toolkit::reexports::calloop::timer::{TimeoutAction, Timer};
use smithay_client_toolkit::reexports::calloop::{EventLoop, LoopHandle};
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryState};
use smithay_client_toolkit::seat::pointer::{
    BTN_LEFT, PointerEvent, PointerEventKind, PointerHandler,
};
use smithay_client_toolkit::seat::{Capability, SeatHandler, SeatState};
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::wlr_layer::{
    Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
    LayerSurfaceConfigure,
};
use smithay_client_toolkit::shm::slot::SlotPool;
use smithay_client_toolkit::shm::{Shm, ShmHandler};
use smithay_client_toolkit::{delegate_dispatch2, delegate_registry, registry_handlers};
use tiny_skia::{Color, FillRule, LineCap, Paint, Path, PathBuilder, Pixmap, Stroke, Transform};
use tokio::sync::mpsc;
use wayland_client::globals::registry_queue_init;
use wayland_client::protocol::{wl_output, wl_pointer, wl_seat, wl_shm, wl_surface};
use wayland_client::{Connection, QueueHandle};

const H: f32 = 40.0;
const CHIP_W: f32 = 40.0;
const CHIP_H: f32 = 26.0;
const BTN: f32 = 28.0;
const GAP: f32 = 8.0;
const PAD: f32 = 6.0;
const BARS: usize = 16;
const BAR_W: f32 = 3.0;
const BAR_GAP: f32 = 2.5;
const WAVE_W: f32 = BARS as f32 * BAR_W + (BARS - 1) as f32 * BAR_GAP;
const SHADOW: f32 = 8.0;
const BOTTOM_MARGIN: i32 = 14;
const TICK_MS: u64 = 16;
const EASE: f32 = 0.22;
const HOLD: Duration = Duration::from_millis(1500);
const LEAVE_GRACE: Duration = Duration::from_millis(450);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillState {
    Idle,
    Listening,
    Processing,
}

impl PillState {
    fn dictating(self) -> bool {
        matches!(self, Self::Listening | Self::Processing)
    }
}

/// Actions triggered by clicking the pill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverlayAction {
    Stop,
    Cancel,
    SelectLanguage(String),
}

enum Cmd {
    State(PillState),
    Language { language: String, flash: bool },
    Shutdown,
}

/// Thread-safe handle owned by the daemon to drive the overlay pill.
#[derive(Clone)]
pub struct OverlayHandle {
    tx: channel::Sender<Cmd>,
    level: Arc<AtomicU32>,
}

impl OverlayHandle {
    /// Spawns the Wayland layer-shell overlay thread. Returns `Err` if Wayland
    /// or `zwlr_layer_shell_v1` is not available (the daemon runs fine without it).
    pub fn spawn(
        languages: Vec<String>,
        initial_language: String,
        actions: mpsc::UnboundedSender<OverlayAction>,
    ) -> Result<Self> {
        let (tx, rx) = channel::channel();
        let level = Arc::new(AtomicU32::new(0));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();

        let thread_level = level.clone();
        std::thread::Builder::new()
            .name("imla-overlay".into())
            .spawn(move || {
                if let Err(e) = run_overlay(
                    languages,
                    initial_language,
                    thread_level,
                    rx,
                    actions,
                    ready_tx,
                ) {
                    tracing::warn!("overlay exited: {e:#}");
                }
            })
            .context("spawning overlay thread")?;

        ready_rx
            .recv()
            .context("overlay thread exited before initializing")??;
        Ok(Self { tx, level })
    }

    pub fn set_state(&self, state: PillState) {
        let _ = self.tx.send(Cmd::State(state));
    }

    pub fn set_language(&self, language: String, flash: bool) {
        let _ = self.tx.send(Cmd::Language { language, flash });
    }

    /// Shared RMS loudness slot (`f32` bits in `0.0..=1.0`), written by the recorder.
    pub fn level_slot(&self) -> Arc<AtomicU32> {
        self.level.clone()
    }

    pub fn shutdown(&self) {
        let _ = self.tx.send(Cmd::Shutdown);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hit {
    Cancel,
    Stop,
    Lang(Option<usize>),
}

#[derive(Debug, Clone, Copy)]
struct Span {
    x: f32,
    w: f32,
}

#[derive(Debug, Clone, Copy)]
struct Layout {
    capsule: Span,
    cancel: Span,
    lang: Span,
    wave: Span,
    stop: Span,
}

fn compute_layout(width: f32, n: usize, btn: f32, menu: f32, rec: f32) -> Layout {
    let n = n.max(1) as f32;
    let cancel_w = BTN * btn;
    let cancel_gap = GAP * btn;
    let lang_w = CHIP_W * (1.0 + (n - 1.0) * menu);
    let lang_gap = GAP * rec;
    let wave_w = WAVE_W * rec;
    let wave_gap = GAP * btn;
    let stop_w = BTN * btn;

    let total = 2.0 * PAD + cancel_w + cancel_gap + lang_w + lang_gap + wave_w + wave_gap + stop_w;
    let cap_x = (width - total) * 0.5;
    let mut x = cap_x + PAD;
    let cancel = Span { x, w: cancel_w };
    x += cancel_w + cancel_gap;
    let lang = Span { x, w: lang_w };
    x += lang_w + lang_gap;
    let wave = Span { x, w: wave_w };
    x += wave_w + wave_gap;
    let stop = Span { x, w: stop_w };

    Layout {
        capsule: Span { x: cap_x, w: total },
        cancel,
        lang,
        wave,
        stop,
    }
}

fn chip_label(code: &str) -> String {
    if code.eq_ignore_ascii_case("auto") {
        return "Auto".into();
    }
    code.split(['-', '_'])
        .next()
        .unwrap_or(code)
        .to_ascii_uppercase()
}

#[derive(Default, Clone, Copy)]
struct Anim {
    shown: f32,
    menu: f32,
    btn: f32,
    rec: f32,
}

struct App {
    registry_state: RegistryState,
    seat_state: SeatState,
    output_state: OutputState,
    compositor_state: CompositorState,
    shm: Shm,
    pool: SlotPool,
    layer: LayerSurface,
    pointer: Option<wl_pointer::WlPointer>,
    loop_handle: LoopHandle<'static, Self>,

    width: u32,
    height: u32,
    scale: i32,
    configured: bool,
    exit: bool,

    languages: Vec<String>,
    active: usize,
    state: PillState,
    hovered: bool,
    flashing: bool,
    pointer_x: Option<f32>,
    leave_at: Option<Instant>,
    flash_until: Option<Instant>,

    anim: Anim,
    target: Anim,
    hl: f32,
    level_slot: Arc<AtomicU32>,
    level: f32,
    t: f32,
    tick_armed: bool,
    last_tick: Instant,

    font: Option<fontdue::Font>,
    actions: mpsc::UnboundedSender<OverlayAction>,
}

fn run_overlay(
    mut languages: Vec<String>,
    initial_language: String,
    level_slot: Arc<AtomicU32>,
    cmd_rx: channel::Channel<Cmd>,
    actions: mpsc::UnboundedSender<OverlayAction>,
    ready: std::sync::mpsc::Sender<Result<()>>,
) -> Result<()> {
    if languages.is_empty() {
        languages.push("auto".into());
    }
    let active = languages
        .iter()
        .position(|l| l == &initial_language)
        .unwrap_or(0);

    let init = (|| -> Result<_> {
        let conn = Connection::connect_to_env().context("connecting to Wayland")?;
        let (globals, event_queue) =
            registry_queue_init::<App>(&conn).context("reading Wayland globals")?;
        let qh = event_queue.handle();
        let compositor_state =
            CompositorState::bind(&globals, &qh).context("wl_compositor unavailable")?;
        let layer_shell =
            LayerShell::bind(&globals, &qh).context("zwlr_layer_shell_v1 unavailable")?;
        let shm = Shm::bind(&globals, &qh).context("wl_shm unavailable")?;

        let widest = compute_layout(0.0, languages.len(), 1.0, 1.0, 1.0)
            .capsule
            .w;
        let width = widest.ceil() as u32 + (2.0 * SHADOW) as u32;
        let height = H as u32 + (2.0 * SHADOW) as u32;

        let surface = compositor_state.create_surface(&qh);
        let layer =
            layer_shell.create_layer_surface(&qh, surface, Layer::Top, Some("imla-flow-bar"), None);
        layer.set_anchor(Anchor::BOTTOM);
        layer.set_margin(0, 0, BOTTOM_MARGIN, 0);
        layer.set_exclusive_zone(0);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        layer.set_size(width, height);
        // Start click-through while idle.
        if let Ok(region) = Region::new(&compositor_state) {
            layer.set_input_region(Some(region.wl_region()));
        }
        layer.commit();

        let pool = SlotPool::new((width * height * 4 * 4) as usize, &shm)
            .context("allocating Wayland shm pool")?;
        let event_loop = EventLoop::<App>::try_new().context("creating calloop event loop")?;
        let loop_handle = event_loop.handle();
        WaylandSource::new(conn, event_queue)
            .insert(loop_handle.clone())
            .map_err(|e| anyhow::anyhow!("inserting WaylandSource: {e}"))?;

        let app = App {
            registry_state: RegistryState::new(&globals),
            seat_state: SeatState::new(&globals, &qh),
            output_state: OutputState::new(&globals, &qh),
            compositor_state,
            shm,
            pool,
            layer,
            pointer: None,
            loop_handle,
            width,
            height,
            scale: 1,
            configured: false,
            exit: false,
            languages,
            active,
            state: PillState::Idle,
            hovered: false,
            flashing: false,
            pointer_x: None,
            leave_at: None,
            flash_until: None,
            anim: Anim::default(),
            target: Anim::default(),
            hl: active as f32,
            level_slot,
            level: 0.0,
            t: 0.0,
            tick_armed: false,
            last_tick: Instant::now(),
            font: load_sans_bold(),
            actions,
        };
        Ok((event_loop, app))
    })();

    let (mut event_loop, mut app) = match init {
        Ok(pair) => {
            let _ = ready.send(Ok(()));
            pair
        }
        Err(e) => {
            let _ = ready.send(Err(anyhow::anyhow!("{e:#}")));
            return Err(e);
        }
    };

    app.loop_handle
        .insert_source(cmd_rx, |ev, _, app| match ev {
            ChannelEvent::Msg(cmd) => app.handle_cmd(cmd),
            ChannelEvent::Closed => app.exit = true,
        })
        .map_err(|e| anyhow::anyhow!("inserting command channel: {e}"))?;

    while !app.exit {
        event_loop.dispatch(None, &mut app)?;
    }
    Ok(())
}

impl App {
    fn handle_cmd(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::State(state) => {
                if self.state != state {
                    self.state = state;
                    self.retarget();
                }
            }
            Cmd::Language { language, flash } => {
                if let Some(idx) = self.languages.iter().position(|l| l == &language) {
                    self.active = idx;
                }
                if flash {
                    self.flashing = true;
                    self.flash_until = Some(Instant::now() + HOLD);
                    self.retarget();
                } else {
                    self.ensure_ticking();
                }
            }
            Cmd::Shutdown => {
                self.exit = true;
            }
        }
    }

    fn retarget(&mut self) {
        let dictating = self.state.dictating();
        let menu = self.hovered || self.flashing;
        self.target = Anim {
            shown: if dictating || menu { 1.0 } else { 0.0 },
            menu: if menu { 1.0 } else { 0.0 },
            btn: if dictating && self.hovered { 1.0 } else { 0.0 },
            rec: if dictating { 1.0 } else { 0.0 },
        };
        self.update_input_region();
        self.ensure_ticking();
    }

    fn update_input_region(&self) {
        let Ok(region) = Region::new(&self.compositor_state) else {
            return;
        };
        if self.target.shown > 0.0 {
            let l = compute_layout(
                self.width as f32,
                self.languages.len(),
                self.target.btn,
                self.target.menu,
                self.target.rec,
            );
            region.add(
                l.capsule.x.floor() as i32,
                SHADOW as i32,
                l.capsule.w.ceil() as i32,
                H as i32,
            );
        }
        self.layer.set_input_region(Some(region.wl_region()));
        if self.configured {
            self.layer.commit();
        }
    }

    fn ensure_ticking(&mut self) {
        if self.tick_armed {
            return;
        }
        self.tick_armed = true;
        self.last_tick = Instant::now();
        let _ = self.loop_handle.insert_source(
            Timer::from_duration(Duration::from_millis(TICK_MS)),
            |_, _, app| app.on_tick(),
        );
    }

    fn on_tick(&mut self) -> TimeoutAction {
        let now = Instant::now();
        let dt = now
            .saturating_duration_since(self.last_tick)
            .as_secs_f32()
            .clamp(0.004, 0.05);
        self.last_tick = now;
        self.t += dt;

        // Check deferred hover leave & flash expiration.
        let mut retargeted = false;
        if let Some(at) = self.leave_at
            && now >= at
        {
            self.leave_at = None;
            self.hovered = false;
            retargeted = true;
        }
        if let Some(until) = self.flash_until
            && now >= until
        {
            self.flash_until = None;
            self.flashing = false;
            retargeted = true;
        }
        if retargeted {
            self.retarget();
        }

        // Frame-rate independent easing matched to 0.22 @ 60fps.
        let ease = 1.0 - (1.0 - EASE).powf(dt * 60.0);
        self.anim.shown += (self.target.shown - self.anim.shown) * ease;
        self.anim.menu += (self.target.menu - self.anim.menu) * ease;
        self.anim.btn += (self.target.btn - self.anim.btn) * ease;
        self.anim.rec += (self.target.rec - self.anim.rec) * ease;
        self.hl += (self.active as f32 - self.hl) * ease;

        let target_level = if self.state == PillState::Listening {
            f32::from_bits(self.level_slot.load(Ordering::Relaxed)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let level_ease = if target_level > self.level {
            0.42
        } else {
            0.16
        };
        self.level += (target_level - self.level) * level_ease;

        let settled = !self.state.dictating()
            && self.leave_at.is_none()
            && self.flash_until.is_none()
            && (self.active as f32 - self.hl).abs() < 0.002
            && (self.target.shown - self.anim.shown).abs() < 0.002
            && (self.target.menu - self.anim.menu).abs() < 0.002
            && (self.target.btn - self.anim.btn).abs() < 0.002
            && (self.target.rec - self.anim.rec).abs() < 0.002;

        if settled {
            self.anim = self.target;
            self.hl = self.active as f32;
            self.level = 0.0;
            self.tick_armed = false;
        }

        if self.configured {
            self.draw();
        }

        if settled {
            TimeoutAction::Drop
        } else {
            TimeoutAction::ToDuration(Duration::from_millis(TICK_MS))
        }
    }

    fn hit(&self, x: f32) -> Option<Hit> {
        let l = compute_layout(
            self.width as f32,
            self.languages.len(),
            self.target.btn,
            self.target.menu,
            self.target.rec,
        );
        if l.cancel.w > 0.0 && x >= l.cancel.x && x < l.cancel.x + l.cancel.w {
            return Some(Hit::Cancel);
        }
        if l.stop.w > 0.0 && x >= l.stop.x && x < l.stop.x + l.stop.w {
            return Some(Hit::Stop);
        }
        if l.lang.w > 0.0 && x >= l.lang.x && x < l.lang.x + l.lang.w {
            if self.target.menu <= 0.0 {
                return Some(Hit::Lang(None));
            }
            let idx = ((x - l.lang.x) / CHIP_W).floor().max(0.0) as usize;
            return Some(Hit::Lang(Some(idx.min(self.languages.len() - 1))));
        }
        None
    }

    fn draw(&mut self) {
        let scale = self.scale.max(1);
        let pw = self.width * scale as u32;
        let ph = self.height * scale as u32;
        let stride = (pw * 4) as i32;

        let rendered = if self.anim.shown >= 0.004 {
            Pixmap::new(pw, ph).map(|mut pixmap| {
                self.render(&mut pixmap, scale as f32);
                pixmap
            })
        } else {
            None
        };

        let Ok((buffer, canvas)) =
            self.pool
                .create_buffer(pw as i32, ph as i32, stride, wl_shm::Format::Argb8888)
        else {
            return;
        };

        if let Some(pixmap) = rendered {
            let alpha = self.anim.shown.clamp(0.0, 1.0);
            // Convert tiny-skia premultiplied RGBA -> Wayland premultiplied ARGB8888 (BGRA on LE)
            // while applying global fade `shown`.
            for (src, dst) in pixmap
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .zip(canvas.as_chunks_mut::<4>().0.iter_mut())
            {
                dst[0] = (src[2] as f32 * alpha + 0.5) as u8;
                dst[1] = (src[1] as f32 * alpha + 0.5) as u8;
                dst[2] = (src[0] as f32 * alpha + 0.5) as u8;
                dst[3] = (src[3] as f32 * alpha + 0.5) as u8;
            }
        } else {
            canvas.fill(0);
        }

        let surface = self.layer.wl_surface();
        surface.set_buffer_scale(scale);
        surface.damage_buffer(0, 0, pw as i32, ph as i32);
        let _ = buffer.attach_to(surface);
        surface.commit();
    }

    fn render(&self, pixmap: &mut Pixmap, scale: f32) {
        let xf = Transform::from_scale(scale, scale);
        let a = self.anim;
        let l = compute_layout(
            self.width as f32,
            self.languages.len(),
            a.btn,
            a.menu,
            a.rec,
        );
        let top = SHADOW;
        let mid = top + H * 0.5;
        let hover = self.pointer_x.and_then(|x| self.hit(x));

        // Soft drop shadow (two layered rounded pills).
        for (grow, alpha) in [(5.0f32, 0.06f32), (2.5, 0.12)] {
            if let Some(path) = rounded_rect(
                l.capsule.x - grow,
                top - grow + 2.0,
                l.capsule.w + 2.0 * grow,
                H + 2.0 * grow,
                H * 0.5 + grow,
            ) {
                fill_path(
                    pixmap,
                    &path,
                    Color::from_rgba(0.0, 0.0, 0.0, alpha).unwrap(),
                    xf,
                );
            }
        }

        // Capsule body + subtle hairline border.
        if let Some(cap) = rounded_rect(l.capsule.x, top, l.capsule.w, H, H * 0.5) {
            fill_path(
                pixmap,
                &cap,
                Color::from_rgba(0.05, 0.05, 0.07, 0.94).unwrap(),
                xf,
            );
            stroke_path(
                pixmap,
                &cap,
                Color::from_rgba(1.0, 1.0, 1.0, 0.10).unwrap(),
                1.0,
                LineCap::Round,
                xf,
            );
        }

        // Cancel button (left) & Stop button (right).
        draw_button(
            pixmap,
            l.cancel,
            mid,
            a.btn,
            hover == Some(Hit::Cancel),
            false,
            xf,
        );
        self.draw_languages(pixmap, l.lang, top, a.menu, hover, scale, xf);
        self.draw_wave(pixmap, l.wave, mid, a.rec, xf);
        draw_button(
            pixmap,
            l.stop,
            mid,
            a.btn,
            hover == Some(Hit::Stop),
            true,
            xf,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_languages(
        &self,
        pixmap: &mut Pixmap,
        span: Span,
        top: f32,
        menu: f32,
        hover: Option<Hit>,
        scale: f32,
        xf: Transform,
    ) {
        let y = top + (H - CHIP_H) * 0.5;
        let chip_x = |pos: f32| span.x + pos * CHIP_W * menu;

        // Hover pill behind non-active chip.
        if let Some(Hit::Lang(Some(idx))) = hover
            && idx != self.active
            && menu > 0.02
            && let Some(pill) = rounded_rect(
                chip_x(idx as f32) + 1.0,
                y,
                CHIP_W - 2.0,
                CHIP_H,
                CHIP_H * 0.5,
            )
        {
            fill_path(
                pixmap,
                &pill,
                Color::from_rgba(1.0, 1.0, 1.0, 0.08 * menu).unwrap(),
                xf,
            );
        }

        // Sliding active chip highlight.
        if let Some(hl) = rounded_rect(chip_x(self.hl) + 1.0, y, CHIP_W - 2.0, CHIP_H, CHIP_H * 0.5)
        {
            fill_path(
                pixmap,
                &hl,
                Color::from_rgba(1.0, 1.0, 1.0, 0.14 + 0.78 * menu).unwrap(),
                xf,
            );
        }

        // Clip bounds in physical pixels for text drawing.
        let clip_x0 = (span.x * scale).floor() as i32;
        let clip_x1 = ((span.x + span.w) * scale).ceil() as i32;

        for (index, code) in self.languages.iter().enumerate() {
            let cover = (1.0 - (index as f32 - self.hl).abs()).max(0.0);
            let alpha = (0.65 * menu).max(cover);
            if alpha < 0.01 {
                continue;
            }
            let shade = 1.0 - 0.92 * menu * cover;
            let label = chip_label(code);
            let cx = chip_x(index as f32) + CHIP_W * 0.5;
            let cy = y + CHIP_H * 0.5;
            if let Some(font) = &self.font {
                draw_centered_text(
                    pixmap,
                    font,
                    &label,
                    11.5 * scale,
                    cx * scale,
                    cy * scale,
                    shade,
                    alpha,
                    clip_x0,
                    clip_x1,
                );
            }
        }
    }

    fn draw_wave(&self, pixmap: &mut Pixmap, span: Span, mid: f32, rec: f32, xf: Transform) {
        if rec < 0.02 {
            return;
        }
        let listening = self.state == PillState::Listening;
        let loud = if listening {
            // Map RMS (roughly 0.001..1.0) onto a lively 0..1 dB scale.
            let db = 20.0 * self.level.max(0.001).log10();
            ((db + 48.0) / 42.0).clamp(0.08, 1.0)
        } else {
            0.0
        };

        for i in 0..BARS {
            let fi = i as f32;
            let (height, alpha) = if listening {
                let envelope = 0.25 + 0.75 * (PI * (fi + 0.5) / BARS as f32).sin();
                let wiggle =
                    0.55 + 0.45 * (self.t * 9.0 + fi * 1.7).sin() * (self.t * 4.3 + fi * 0.6).cos();
                (loud * envelope * wiggle * (CHIP_H - 2.0), 0.95)
            } else {
                // Transcribing the tail: soft travelling shimmer wave.
                let wave = 0.12 + 0.18 * (0.5 + 0.5 * (self.t * 7.0 - fi * 0.55).sin());
                (wave * CHIP_H, 0.55)
            };
            let bar_x = span.x + (fi * (BAR_W + BAR_GAP) + BAR_W * 0.5) * rec;
            if bar_x < span.x || bar_x > span.x + span.w {
                continue;
            }
            let half = (height * 0.5).max(1.2);
            let mut pb = PathBuilder::new();
            pb.move_to(bar_x, mid - half);
            pb.line_to(bar_x, mid + half);
            if let Some(line) = pb.finish() {
                stroke_path(
                    pixmap,
                    &line,
                    Color::from_rgba(1.0, 1.0, 1.0, alpha * rec).unwrap(),
                    BAR_W,
                    LineCap::Round,
                    xf,
                );
            }
        }
    }
}

fn draw_button(
    pixmap: &mut Pixmap,
    span: Span,
    mid: f32,
    vis: f32,
    hot: bool,
    stop: bool,
    xf: Transform,
) {
    if vis < 0.02 {
        return;
    }
    let cx = span.x + span.w * 0.5;
    let r = BTN * 0.5 * vis;
    if let Some(circle) = PathBuilder::from_circle(cx, mid, r) {
        let bg = if stop {
            Color::from_rgba(0.94, 0.27, 0.27, (0.84 + 0.16 * f32::from(hot)) * vis).unwrap()
        } else {
            Color::from_rgba(1.0, 1.0, 1.0, (0.10 + 0.14 * f32::from(hot)) * vis).unwrap()
        };
        fill_path(pixmap, &circle, bg, xf);
    }
    let fg = Color::from_rgba(1.0, 1.0, 1.0, 0.95 * vis).unwrap();
    if stop {
        let side = 8.0 * vis;
        if let Some(sq) = rounded_rect(cx - side * 0.5, mid - side * 0.5, side, side, 1.8 * vis) {
            fill_path(pixmap, &sq, fg, xf);
        }
    } else {
        let arm = 4.5 * vis;
        let mut pb = PathBuilder::new();
        pb.move_to(cx - arm, mid - arm);
        pb.line_to(cx + arm, mid + arm);
        pb.move_to(cx + arm, mid - arm);
        pb.line_to(cx - arm, mid + arm);
        if let Some(cross) = pb.finish() {
            stroke_path(pixmap, &cross, fg, 1.8, LineCap::Round, xf);
        }
    }
}

fn fill_path(pixmap: &mut Pixmap, path: &Path, color: Color, xf: Transform) {
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(path, &paint, FillRule::Winding, xf, None);
}

fn stroke_path(
    pixmap: &mut Pixmap,
    path: &Path,
    color: Color,
    width: f32,
    line_cap: LineCap,
    xf: Transform,
) {
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_cap,
        ..Stroke::default()
    };
    pixmap.stroke_path(path, &paint, &stroke, xf, None);
}

/// Builds a rounded rectangle path using cubic Bézier quarter-circles.
fn rounded_rect(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<Path> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let r = r.min(w * 0.5).min(h * 0.5);
    let k = r * 0.552_284_8;
    let x1 = x + w;
    let y1 = y + h;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x1 - r, y);
    pb.cubic_to(x1 - r + k, y, x1, y + r - k, x1, y + r);
    pb.line_to(x1, y1 - r);
    pb.cubic_to(x1, y1 - r + k, x1 - r + k, y1, x1 - r, y1);
    pb.line_to(x + r, y1);
    pb.cubic_to(x + r - k, y1, x, y1 - r + k, x, y1 - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

fn load_sans_bold() -> Option<fontdue::Font> {
    let mut candidates = Vec::new();
    if let Ok(out) = Command::new("fc-match")
        .args(["-f", "%{file}", "sans:bold"])
        .output()
        && out.status.success()
    {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !p.is_empty() {
            candidates.push(p);
        }
    }
    candidates.extend(
        [
            "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        .into_iter()
        .map(str::to_owned),
    );
    for path in candidates {
        if let Ok(bytes) = std::fs::read(&path)
            && let Ok(font) = fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default())
        {
            return Some(font);
        }
    }
    tracing::warn!("no sans-bold font found for overlay labels");
    None
}

#[allow(clippy::too_many_arguments)]
fn draw_centered_text(
    pixmap: &mut Pixmap,
    font: &fontdue::Font,
    text: &str,
    px: f32,
    cx: f32,
    cy: f32,
    shade: f32,
    alpha: f32,
    clip_x0: i32,
    clip_x1: i32,
) {
    let glyphs: Vec<_> = text.chars().map(|ch| font.rasterize(ch, px)).collect();
    let total_w: f32 = glyphs.iter().map(|(m, _)| m.advance_width).sum();
    let max_h = glyphs
        .iter()
        .map(|(m, _)| m.height as f32 + m.ymin as f32)
        .fold(0.0f32, f32::max);
    let baseline = cy + max_h * 0.45;
    let mut pen_x = cx - total_w * 0.5;

    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let data = pixmap.data_mut();

    for (m, bitmap) in glyphs {
        let gx0 = (pen_x + m.xmin as f32).round() as i32;
        let gy0 = (baseline - m.height as f32 - m.ymin as f32).round() as i32;
        for row in 0..m.height {
            let py = gy0 + row as i32;
            if py < 0 || py >= ph {
                continue;
            }
            for col in 0..m.width {
                let px_i = gx0 + col as i32;
                if px_i < 0 || px_i >= pw || px_i < clip_x0 || px_i >= clip_x1 {
                    continue;
                }
                let cov = bitmap[row * m.width + col] as f32 / 255.0;
                let sa = cov * alpha;
                if sa <= 0.001 {
                    continue;
                }
                let idx = ((py * pw + px_i) * 4) as usize;
                let sr = shade * sa;
                let inv = 1.0 - sa;
                let dr = data[idx] as f32 / 255.0;
                let dg = data[idx + 1] as f32 / 255.0;
                let db = data[idx + 2] as f32 / 255.0;
                let da = data[idx + 3] as f32 / 255.0;
                data[idx] = ((sr + dr * inv).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                data[idx + 1] = ((sr + dg * inv).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                data[idx + 2] = ((sr + db * inv).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                data[idx + 3] = ((sa + da * inv).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        pen_x += m.advance_width;
    }
}

// ---------------------------------------------------------------------------
// smithay-client-toolkit handlers
// ---------------------------------------------------------------------------

impl CompositorHandler for App {
    fn scale_factor_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        new_factor: i32,
    ) {
        if self.scale != new_factor {
            self.scale = new_factor.max(1);
            if self.configured {
                self.draw();
            }
        }
    }

    fn transform_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: wl_output::Transform,
    ) {
    }

    fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {}

    fn surface_enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }

    fn surface_leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for App {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}

impl LayerShellHandler for App {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.exit = true;
    }

    fn configure(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _: u32,
    ) {
        if configure.new_size.0 > 0 {
            self.width = configure.new_size.0;
        }
        if configure.new_size.1 > 0 {
            self.height = configure.new_size.1;
        }
        self.configured = true;
        self.update_input_region();
        self.draw();
    }
}

impl SeatHandler for App {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }

    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}

    fn new_capability(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Pointer && self.pointer.is_none() {
            self.pointer = self.seat_state.get_pointer(qh, &seat).ok();
        }
    }

    fn remove_capability(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Pointer
            && let Some(p) = self.pointer.take()
        {
            p.release();
        }
    }

    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

impl PointerHandler for App {
    fn pointer_frame(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for ev in events {
            if &ev.surface != self.layer.wl_surface() {
                continue;
            }
            match ev.kind {
                PointerEventKind::Enter { .. } => {
                    self.leave_at = None;
                    self.pointer_x = Some(ev.position.0 as f32);
                    self.hovered = true;
                    self.retarget();
                }
                PointerEventKind::Leave { .. } => {
                    self.pointer_x = None;
                    self.leave_at = Some(Instant::now() + LEAVE_GRACE);
                    self.ensure_ticking();
                }
                PointerEventKind::Motion { .. } => {
                    self.pointer_x = Some(ev.position.0 as f32);
                    if self.configured {
                        self.draw();
                    }
                }
                PointerEventKind::Press { button, .. } if button == BTN_LEFT => {
                    if let Some(hit) = self.hit(ev.position.0 as f32) {
                        match hit {
                            Hit::Cancel => {
                                let _ = self.actions.send(OverlayAction::Cancel);
                            }
                            Hit::Stop => {
                                let _ = self.actions.send(OverlayAction::Stop);
                            }
                            Hit::Lang(Some(idx)) if idx != self.active => {
                                if let Some(lang) = self.languages.get(idx).cloned() {
                                    self.active = idx;
                                    self.ensure_ticking();
                                    let _ = self.actions.send(OverlayAction::SelectLanguage(lang));
                                }
                            }
                            Hit::Lang(_) => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

impl ShmHandler for App {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl ProvidesRegistryState for App {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState, SeatState];
}

delegate_registry!(App);
delegate_dispatch2!(App);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chip_labels_are_short() {
        assert_eq!(chip_label("auto"), "Auto");
        assert_eq!(chip_label("en"), "EN");
        assert_eq!(chip_label("en-us"), "EN");
        assert_eq!(chip_label("ar"), "AR");
    }

    #[test]
    fn layout_centers_capsule() {
        let l = compute_layout(300.0, 3, 1.0, 1.0, 1.0);
        assert!((l.capsule.x * 2.0 + l.capsule.w - 300.0).abs() < 0.01);
        assert!(l.cancel.w > 0.0 && l.stop.w > 0.0 && l.wave.w > 0.0);
        assert!((l.lang.w - 3.0 * CHIP_W).abs() < 0.01);
    }
}
