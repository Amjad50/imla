//! System tray icon (StatusNotifierItem via `ksni`).
//!
//! Works natively on KDE Plasma, Waybar, Hyprland/caelestia, and GNOME
//! AppIndicator. Renders a crisp vector microphone icon in 32x32 and 64x64
//! with state tinting (white when idle, red while recording, amber while
//! transcribing the tail).

use std::f32::consts::FRAC_PI_2;
use std::path::PathBuf;
use std::process::Command;

use anyhow::Result;
use ksni::TrayMethods;
use tiny_skia::{
    BlendMode, Color, FillRule, LineCap, Paint, Path, PathBuilder, Pixmap, PixmapPaint, Stroke,
    Transform,
};
use tokio::sync::mpsc;

use crate::overlay::PillState;
use crate::store::Store;

/// Actions triggered by clicking the tray icon or its menu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrayAction {
    Toggle,
    Stop,
    Cancel,
    NextLanguage,
    SelectLanguage(String),
    SetLivePaste(bool),
    CopyText(String),
    Quit,
}

#[derive(Clone)]
pub struct TrayHandle {
    inner: ksni::Handle<ImlaTray>,
}

impl TrayHandle {
    #[allow(clippy::too_many_arguments)]
    pub async fn spawn(
        languages: Vec<String>,
        initial_language: String,
        initial_live_paste: bool,
        dictate_key: String,
        next_lang_key: String,
        data_dir: PathBuf,
        actions: mpsc::UnboundedSender<TrayAction>,
    ) -> Result<Self> {
        let active = languages
            .iter()
            .position(|l| l == &initial_language)
            .unwrap_or(0);
        let tray = ImlaTray {
            state: PillState::Idle,
            languages,
            active,
            live_paste: initial_live_paste,
            dictate_key,
            next_lang_key,
            data_dir,
            recent: Vec::new(),
            icons_idle: render_icons(PillState::Idle),
            icons_listening: render_icons(PillState::Listening),
            icons_processing: render_icons(PillState::Processing),
            actions,
        };
        let inner = tray.assume_sni_available(true).spawn().await?;
        Ok(Self { inner })
    }

    pub async fn set_state(&self, state: PillState) {
        self.inner.update(move |t| t.state = state).await;
    }

    pub async fn set_language(&self, language: String) {
        self.inner
            .update(move |t| {
                if let Some(idx) = t.languages.iter().position(|l| l == &language) {
                    t.active = idx;
                }
            })
            .await;
    }

    pub async fn set_live_paste(&self, enabled: bool) {
        self.inner.update(move |t| t.live_paste = enabled).await;
    }

    pub async fn shutdown(&self) {
        self.inner.shutdown().await;
    }
}

struct ImlaTray {
    state: PillState,
    languages: Vec<String>,
    active: usize,
    live_paste: bool,
    dictate_key: String,
    next_lang_key: String,
    data_dir: PathBuf,
    recent: Vec<(String, String)>,
    icons_idle: Vec<ksni::Icon>,
    icons_listening: Vec<ksni::Icon>,
    icons_processing: Vec<ksni::Icon>,
    actions: mpsc::UnboundedSender<TrayAction>,
}

impl ImlaTray {
    fn current_language(&self) -> &str {
        self.languages
            .get(self.active)
            .map(String::as_str)
            .unwrap_or("auto")
    }

    fn refresh_recent(&mut self) {
        let Ok(store) = Store::open(&self.data_dir) else {
            return;
        };
        let Ok(list) = store.list(6) else {
            return;
        };
        self.recent = list
            .into_iter()
            .filter(|d| !d.text.trim().is_empty())
            .map(|d| (preview(&d.text, 48), d.text))
            .collect();
    }
}

impl ksni::Tray for ImlaTray {
    fn id(&self) -> String {
        crate::APP_ID.into()
    }

    fn category(&self) -> ksni::Category {
        ksni::Category::ApplicationStatus
    }

    fn status(&self) -> ksni::Status {
        match self.state {
            PillState::Idle => ksni::Status::Active,
            PillState::Listening | PillState::Processing => ksni::Status::NeedsAttention,
        }
    }

    fn title(&self) -> String {
        match self.state {
            PillState::Idle => "imla".into(),
            PillState::Listening => "imla — Recording".into(),
            PillState::Processing => "imla — Transcribing".into(),
        }
    }

    fn icon_pixmap(&self) -> Vec<ksni::Icon> {
        match self.state {
            PillState::Idle => self.icons_idle.clone(),
            PillState::Listening => self.icons_listening.clone(),
            PillState::Processing => self.icons_processing.clone(),
        }
    }

    fn attention_icon_pixmap(&self) -> Vec<ksni::Icon> {
        self.icon_pixmap()
    }

    fn tool_tip(&self) -> ksni::ToolTip {
        let state = match self.state {
            PillState::Idle => "Idle",
            PillState::Listening => "Listening…",
            PillState::Processing => "Transcribing…",
        };
        let lang = lang_label(self.current_language());
        let mode = if self.live_paste { "Live" } else { "On stop" };
        let description = format!(
            "{state} · {lang} · {mode}\nLeft-click: dictate ({}) · Middle-click: switch language ({})",
            self.dictate_key, self.next_lang_key
        );
        ksni::ToolTip {
            title: "imla".into(),
            description,
            icon_name: String::new(),
            icon_pixmap: Vec::new(),
        }
    }

    fn activate(&mut self, _x: i32, _y: i32) {
        let _ = self.actions.send(TrayAction::Toggle);
    }

    fn secondary_activate(&mut self, _x: i32, _y: i32) {
        let _ = self.actions.send(TrayAction::NextLanguage);
    }

    fn menu_about_to_show(&mut self) {
        self.refresh_recent();
    }

    fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
        use ksni::menu::*;

        let mut items: Vec<MenuItem<Self>> = Vec::new();

        if self.state == PillState::Listening {
            items.push(
                StandardItem {
                    label: format!("Stop dictating ({})", self.dictate_key),
                    icon_name: "media-playback-stop".into(),
                    activate: Box::new(|this: &mut Self| {
                        let _ = this.actions.send(TrayAction::Stop);
                    }),
                    ..Default::default()
                }
                .into(),
            );
            items.push(
                StandardItem {
                    label: "Cancel dictation".into(),
                    icon_name: "process-stop".into(),
                    activate: Box::new(|this: &mut Self| {
                        let _ = this.actions.send(TrayAction::Cancel);
                    }),
                    ..Default::default()
                }
                .into(),
            );
        } else {
            items.push(
                StandardItem {
                    label: format!("Start dictating ({})", self.dictate_key),
                    icon_name: "audio-input-microphone".into(),
                    activate: Box::new(|this: &mut Self| {
                        let _ = this.actions.send(TrayAction::Toggle);
                    }),
                    ..Default::default()
                }
                .into(),
            );
        }

        items.push(MenuItem::Separator);

        items.push(
            CheckmarkItem {
                label: "Live paste on pauses".into(),
                checked: self.live_paste,
                activate: Box::new(|this: &mut Self| {
                    this.live_paste = !this.live_paste;
                    let _ = this.actions.send(TrayAction::SetLivePaste(this.live_paste));
                }),
                ..Default::default()
            }
            .into(),
        );

        items.push(MenuItem::Separator);

        items.push(
            RadioGroup {
                selected: self.active,
                select: Box::new(|this: &mut Self, idx| {
                    if let Some(lang) = this.languages.get(idx).cloned() {
                        this.active = idx;
                        let _ = this.actions.send(TrayAction::SelectLanguage(lang));
                    }
                }),
                options: self
                    .languages
                    .iter()
                    .map(|code| RadioItem {
                        label: format!("Language: {}", lang_label(code)),
                        ..Default::default()
                    })
                    .collect(),
            }
            .into(),
        );

        items.push(MenuItem::Separator);

        let recent_sub: Vec<MenuItem<Self>> = if self.recent.is_empty() {
            vec![
                StandardItem {
                    label: "No dictations yet".into(),
                    enabled: false,
                    ..Default::default()
                }
                .into(),
            ]
        } else {
            self.recent
                .iter()
                .map(|(label, full)| {
                    let full = full.clone();
                    StandardItem {
                        label: label.clone(),
                        icon_name: "edit-copy".into(),
                        activate: Box::new(move |this: &mut Self| {
                            let _ = this.actions.send(TrayAction::CopyText(full.clone()));
                        }),
                        ..Default::default()
                    }
                    .into()
                })
                .collect()
        };
        items.push(
            SubMenu {
                label: "Recent dictations (copy)".into(),
                icon_name: "document-open-recent".into(),
                submenu: recent_sub,
                ..Default::default()
            }
            .into(),
        );

        items.push(
            StandardItem {
                label: "Open config".into(),
                icon_name: "configure".into(),
                activate: Box::new(|_| {
                    let path = crate::config::Config::path();
                    let _ = Command::new("xdg-open").arg(path).spawn();
                }),
                ..Default::default()
            }
            .into(),
        );

        items.push(MenuItem::Separator);

        items.push(
            StandardItem {
                label: "Quit imla".into(),
                icon_name: "application-exit".into(),
                activate: Box::new(|this: &mut Self| {
                    let _ = this.actions.send(TrayAction::Quit);
                }),
                ..Default::default()
            }
            .into(),
        );

        items
    }
}

fn lang_label(code: &str) -> String {
    if code.eq_ignore_ascii_case("auto") {
        return "Auto".into();
    }
    code.split(['-', '_'])
        .next()
        .unwrap_or(code)
        .to_ascii_uppercase()
}

fn preview(text: &str, max_chars: usize) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = flat.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

fn render_icons(state: PillState) -> Vec<ksni::Icon> {
    [32u32, 64u32]
        .into_iter()
        .filter_map(|size| render_icon(state, size))
        .collect()
}

/// Draws the Qalam Wave logo (calligraphy nib + acoustic ripple arcs) onto a
/// `size x size` ARGB32 (network byte order) pixmap for StatusNotifierItem.
fn render_icon(state: PillState, size: u32) -> Option<ksni::Icon> {
    let mut pixmap = Pixmap::new(size, size)?;
    // Design in canonical 32x32 coordinate space and scale up cleanly.
    let xf = Transform::from_scale(size as f32 / 32.0, size as f32 / 32.0);

    let (fg, acc, glow) = match state {
        PillState::Idle => (
            Color::from_rgba(0.94, 0.95, 0.98, 0.98).unwrap(),
            Color::from_rgba(0.45, 0.74, 1.00, 1.00).unwrap(),
            None,
        ),
        PillState::Listening => (
            Color::from_rgba(0.96, 0.30, 0.30, 1.00).unwrap(),
            Color::from_rgba(0.98, 0.46, 0.38, 1.00).unwrap(),
            Some(Color::from_rgba(0.96, 0.27, 0.27, 0.26).unwrap()),
        ),
        PillState::Processing => (
            Color::from_rgba(0.98, 0.72, 0.20, 1.00).unwrap(),
            Color::from_rgba(1.00, 0.84, 0.38, 1.00).unwrap(),
            Some(Color::from_rgba(0.98, 0.72, 0.20, 0.22).unwrap()),
        ),
    };

    if let Some(glow_color) = glow
        && let Some(bg) = PathBuilder::from_circle(16.0, 16.0, 14.2)
    {
        fill(&mut pixmap, &bg, glow_color, xf);
    }

    // Draw the calligraphy nib on its own layer so the ink slit & breather hole
    // punch cleanly through the nib without erasing the background glow.
    if let Some(mut nib_layer) = Pixmap::new(size, size) {
        let mut pb = PathBuilder::new();
        pb.move_to(6.2, 25.8);
        pb.line_to(11.4, 12.2);
        pb.line_to(21.4, 5.2);
        pb.line_to(26.6, 10.4);
        pb.line_to(19.6, 20.4);
        pb.close();
        if let Some(nib) = pb.finish() {
            fill(&mut nib_layer, &nib, fg, xf);
        }

        let mut clear = Paint {
            blend_mode: BlendMode::Clear,
            anti_alias: true,
            ..Paint::default()
        };
        clear.set_color(Color::BLACK);

        let mut slit = PathBuilder::new();
        slit.move_to(6.0, 26.0);
        slit.line_to(15.2, 16.8);
        if let Some(path) = slit.finish() {
            let stroke_cfg = Stroke {
                width: 1.6,
                line_cap: LineCap::Round,
                ..Stroke::default()
            };
            nib_layer.stroke_path(&path, &clear, &stroke_cfg, xf, None);
        }
        if let Some(hole) = PathBuilder::from_circle(16.2, 15.8, 2.1) {
            nib_layer.fill_path(&hole, &clear, FillRule::Winding, xf, None);
        }

        pixmap.draw_pixmap(
            0,
            0,
            nib_layer.as_ref(),
            &PixmapPaint::default(),
            Transform::identity(),
            None,
        );
    }

    // Two acoustic soundwave ripple arcs radiating from the nib.
    if let Some(arc1) = arc_path(19.5, 19.5, 6.5, 0.15, FRAC_PI_2 - 0.15) {
        stroke(&mut pixmap, &arc1, acc, 2.2, xf);
    }
    if let Some(arc2) = arc_path(19.5, 19.5, 10.4, 0.10, FRAC_PI_2 - 0.10) {
        stroke(&mut pixmap, &arc2, acc, 2.2, xf);
    }

    // Convert tiny-skia premultiplied RGBA -> SNI straight ARGB32 big-endian.
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for &[r, g, b, a] in pixmap.data().as_chunks::<4>().0 {
        if a == 0 {
            data.extend_from_slice(&[0, 0, 0, 0]);
        } else if a == 255 {
            data.extend_from_slice(&[255, r, g, b]);
        } else {
            let af = a as f32 / 255.0;
            let ur = (r as f32 / af).clamp(0.0, 255.0) as u8;
            let ug = (g as f32 / af).clamp(0.0, 255.0) as u8;
            let ub = (b as f32 / af).clamp(0.0, 255.0) as u8;
            data.extend_from_slice(&[a, ur, ug, ub]);
        }
    }

    Some(ksni::Icon {
        width: size as i32,
        height: size as i32,
        data,
    })
}

fn fill(pixmap: &mut Pixmap, path: &Path, color: Color, xf: Transform) {
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(path, &paint, FillRule::Winding, xf, None);
}

fn stroke(pixmap: &mut Pixmap, path: &Path, color: Color, width: f32, xf: Transform) {
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    pixmap.stroke_path(path, &paint, &stroke, xf, None);
}

fn arc_path(cx: f32, cy: f32, r: f32, a0: f32, a1: f32) -> Option<Path> {
    let steps = 16;
    let mut pb = PathBuilder::new();
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let a = a0 + (a1 - a0) * t;
        let x = cx + r * a.cos();
        let y = cy + r * a.sin();
        if i == 0 {
            pb.move_to(x, y);
        } else {
            pb.line_to(x, y);
        }
    }
    pb.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tray_icons_render_non_empty_pixels() {
        for state in [PillState::Idle, PillState::Listening, PillState::Processing] {
            let icons = render_icons(state);
            assert_eq!(icons.len(), 2);
            assert_eq!(icons[0].data.len(), 32 * 32 * 4);
            assert!(icons[0].data.iter().any(|&b| b > 0));
        }
    }
}
