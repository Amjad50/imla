//! Typing text into whatever window has focus.
//!
//! The text is put on both the clipboard and the primary selection, then the
//! paste keys are pressed: Shift+Insert by default, because GUI toolkits
//! paste the clipboard on it and terminals paste the primary selection, so
//! no app needs special casing, and Insert does not move with the keyboard
//! layout the way V does. What was in both selections before is restored by
//! the caller once the pastes are over ([`Saved`]).
//!
//! Paste keys are injected without any RemoteDesktop portal or permission
//! popup:
//! 1. Wayland `zwp_virtual_keyboard_v1` (Hyprland, Sway, niri, COSMIC)
//! 2. Linux `/dev/uinput` (KDE Plasma and any compositor when accessible)
//!
//! If neither is available, the daemon falls back to clipboard-only mode.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::OpenOptionsExt;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{wl_keyboard, wl_registry, wl_seat};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
    zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
};
use wl_clipboard_rs::{copy, paste};

/// Evdev key codes for a chord like `shift+insert`.
pub fn parse_chord(chord: &str) -> Result<Vec<u32>> {
    chord
        .split('+')
        .map(|key| {
            Ok(match key.trim().to_ascii_lowercase().as_str() {
                "ctrl" | "control" => 29,
                "shift" => 42,
                "alt" => 56,
                "super" | "meta" => 125,
                "insert" => 110,
                "v" => 47,
                other => bail!("unknown key {other:?} in paste chord {chord:?}"),
            })
        })
        .collect()
}

/// Presses paste key chords in the focused window.
pub enum Keyboard {
    VirtualKeyboard(VirtualKeyboard),
    Uinput(UinputKeyboard),
}

impl Keyboard {
    /// Connects to the best available key-injection backend without asking for
    /// RemoteDesktop privileges.
    pub fn connect() -> Result<Self> {
        let vk_err = match VirtualKeyboard::connect() {
            Ok(vk) => {
                tracing::info!("paste keys via Wayland virtual-keyboard");
                return Ok(Self::VirtualKeyboard(vk));
            }
            Err(e) => e,
        };
        match UinputKeyboard::connect() {
            Ok(ui) => {
                tracing::info!("paste keys via /dev/uinput");
                Ok(Self::Uinput(ui))
            }
            Err(ui_err) => Err(anyhow!(
                "no silent key backend available (virtual-keyboard: {vk_err:#}; /dev/uinput: {ui_err:#})"
            )),
        }
    }

    /// Presses the keys in order and releases them in reverse.
    pub fn press(&mut self, keys: &[u32]) -> Result<()> {
        match self {
            Self::VirtualKeyboard(vk) => vk.press(keys),
            Self::Uinput(ui) => ui.press(keys),
        }
    }
}

// ---------------------------------------------------------------------------
// Backend 1: Wayland zwp_virtual_keyboard_v1 (Hyprland, Sway, niri, COSMIC)
// ---------------------------------------------------------------------------

/// Minimal valid XKB keymap covering the keys supported by [`parse_chord`].
/// XKB keycodes are evdev keycode + 8.
const PASTE_KEYMAP: &str = r#"xkb_keymap {
    xkb_keycodes "imla" {
        minimum = 8;
        maximum = 255;
        <LCTL> = 37;
        <LFSH> = 50;
        <AB04> = 55;
        <LALT> = 64;
        <INS>  = 118;
        <LWIN> = 133;
    };
    xkb_types "complete" {
        virtual_modifiers Super;
        type "ONE_LEVEL" {
            modifiers = none;
            level_name[Level1] = "Any";
        };
    };
    xkb_compatibility "complete" {
        interpret Any+AnyOf(all) { action = SetMods(modifiers=modMapMods,clearLocks); };
    };
    xkb_symbols "imla" {
        key <LCTL> { [ Control_L ] };
        key <LFSH> { [ Shift_L ] };
        key <AB04> { [ v ] };
        key <LALT> { [ Alt_L ] };
        key <INS>  { [ Insert ] };
        key <LWIN> { [ Super_L ] };
        modifier_map Shift   { <LFSH> };
        modifier_map Control { <LCTL> };
        modifier_map Mod1    { <LALT> };
        modifier_map Mod4    { <LWIN> };
    };
};
"#;

struct VkState;

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for VkState {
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

impl Dispatch<wl_seat::WlSeat, ()> for VkState {
    fn event(
        _: &mut Self,
        _: &wl_seat::WlSeat,
        _: wl_seat::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpVirtualKeyboardManagerV1, ()> for VkState {
    fn event(
        _: &mut Self,
        _: &ZwpVirtualKeyboardManagerV1,
        _: <ZwpVirtualKeyboardManagerV1 as wayland_client::Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpVirtualKeyboardV1, ()> for VkState {
    fn event(
        _: &mut Self,
        _: &ZwpVirtualKeyboardV1,
        _: <ZwpVirtualKeyboardV1 as wayland_client::Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

pub struct VirtualKeyboard {
    conn: Connection,
    queue: EventQueue<VkState>,
    vk: ZwpVirtualKeyboardV1,
    started: Instant,
}

impl VirtualKeyboard {
    fn connect() -> Result<Self> {
        let conn = Connection::connect_to_env().context("connecting to Wayland")?;
        let (globals, mut queue) =
            registry_queue_init::<VkState>(&conn).context("reading Wayland globals")?;
        let qh = queue.handle();
        let seat: wl_seat::WlSeat = globals.bind(&qh, 1..=9, ()).context("no wl_seat global")?;
        let manager: ZwpVirtualKeyboardManagerV1 = globals
            .bind(&qh, 1..=1, ())
            .context("compositor does not expose zwp_virtual_keyboard_v1")?;
        let vk = manager.create_virtual_keyboard(&seat, &qh, ());
        let fd = memfd_with_bytes(PASTE_KEYMAP.as_bytes())?;
        vk.keymap(
            wl_keyboard::KeymapFormat::XkbV1.into(),
            fd.as_fd(),
            PASTE_KEYMAP.len() as u32,
        );
        queue
            .roundtrip(&mut VkState)
            .context("initializing virtual keyboard")?;
        Ok(Self {
            conn,
            queue,
            vk,
            started: Instant::now(),
        })
    }

    fn press(&mut self, keys: &[u32]) -> Result<()> {
        let mut mods = 0u32;
        for &key in keys {
            let t = self.started.elapsed().as_millis() as u32;
            if let Some(bit) = modifier_bit(key) {
                mods |= bit;
                self.vk.modifiers(mods, 0, 0, 0);
            } else {
                self.vk.key(t, key, 1);
            }
            self.conn.flush()?;
            std::thread::sleep(Duration::from_millis(6));
        }
        for &key in keys.iter().rev() {
            let t = self.started.elapsed().as_millis() as u32;
            if let Some(bit) = modifier_bit(key) {
                mods &= !bit;
                self.vk.modifiers(mods, 0, 0, 0);
            } else {
                self.vk.key(t, key, 0);
            }
            self.conn.flush()?;
            std::thread::sleep(Duration::from_millis(6));
        }
        self.queue.roundtrip(&mut VkState)?;
        Ok(())
    }
}

fn modifier_bit(evdev_key: u32) -> Option<u32> {
    match evdev_key {
        42 => Some(1 << 0),  // Shift
        29 => Some(1 << 2),  // Control
        56 => Some(1 << 3),  // Mod1 (Alt)
        125 => Some(1 << 6), // Mod4 (Super)
        _ => None,
    }
}

fn memfd_with_bytes(bytes: &[u8]) -> Result<OwnedFd> {
    let name = c"imla-keymap";
    // SAFETY: valid NUL-terminated C string; MFD_CLOEXEC closes fd on exec.
    let raw = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if raw < 0 {
        return Err(std::io::Error::last_os_error()).context("memfd_create");
    }
    // SAFETY: `raw` is a fresh owned fd returned by memfd_create.
    let mut file = unsafe { File::from_raw_fd(raw) };
    file.write_all(bytes)?;
    Ok(file.into())
}

// ---------------------------------------------------------------------------
// Backend 2: Linux /dev/uinput (KDE Plasma & universal Wayland fallback)
// ---------------------------------------------------------------------------

const EV_SYN: u16 = 0x00;
const EV_KEY: u16 = 0x01;
const SYN_REPORT: u16 = 0;
const BUS_VIRTUAL: u16 = 0x06;

const UI_DEV_CREATE: libc::c_ulong = 0x5501;
const UI_DEV_DESTROY: libc::c_ulong = 0x5502;
const UI_DEV_SETUP: libc::c_ulong = 0x405c_5503;
const UI_SET_EVBIT: libc::c_ulong = 0x4004_5564;
const UI_SET_KEYBIT: libc::c_ulong = 0x4004_5565;

#[repr(C)]
struct InputId {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
}

#[repr(C)]
struct UinputSetup {
    id: InputId,
    name: [u8; 80],
    ff_effects_max: u32,
}

pub struct UinputKeyboard {
    file: File,
}

impl UinputKeyboard {
    fn connect() -> Result<Self> {
        let file = OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open("/dev/uinput")
            .context("opening /dev/uinput (add user to the `input` group for silent auto-paste)")?;
        let fd = file.as_raw_fd();

        ioctl_int(fd, UI_SET_EVBIT, i32::from(EV_KEY))?;
        ioctl_int(fd, UI_SET_EVBIT, i32::from(EV_SYN))?;
        // Advertise standard keyboard keys 1..=127 so udev/libinput classifies
        // the device as ID_INPUT_KEYBOARD.
        for key in 1..=127 {
            ioctl_int(fd, UI_SET_KEYBIT, key)?;
        }

        let mut setup = UinputSetup {
            id: InputId {
                bustype: BUS_VIRTUAL,
                vendor: 0x1234,
                product: 0x5678,
                version: 1,
            },
            name: [0u8; 80],
            ff_effects_max: 0,
        };
        let label = b"imla virtual keyboard";
        setup.name[..label.len()].copy_from_slice(label);

        // SAFETY: `setup` matches Linux's `struct uinput_setup` layout (92 bytes).
        if unsafe { libc::ioctl(fd, UI_DEV_SETUP, &setup) } < 0 {
            return Err(std::io::Error::last_os_error()).context("UI_DEV_SETUP");
        }
        // SAFETY: `fd` is a configured uinput descriptor.
        if unsafe { libc::ioctl(fd, UI_DEV_CREATE) } < 0 {
            return Err(std::io::Error::last_os_error()).context("UI_DEV_CREATE");
        }
        // Let udev/libinput attach the new virtual keyboard before any paste.
        std::thread::sleep(Duration::from_millis(150));
        Ok(Self { file })
    }

    fn emit(&mut self, type_: u16, code: u16, value: i32) -> Result<()> {
        let ev = libc::input_event {
            time: libc::timeval {
                tv_sec: 0,
                tv_usec: 0,
            },
            type_,
            code,
            value,
        };
        // SAFETY: `libc::input_event` is plain old data matching the kernel ABI.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&ev as *const libc::input_event).cast::<u8>(),
                std::mem::size_of::<libc::input_event>(),
            )
        };
        self.file.write_all(bytes)?;
        Ok(())
    }

    fn press(&mut self, keys: &[u32]) -> Result<()> {
        for &key in keys {
            self.emit(EV_KEY, key as u16, 1)?;
            self.emit(EV_SYN, SYN_REPORT, 0)?;
            std::thread::sleep(Duration::from_millis(6));
        }
        for &key in keys.iter().rev() {
            self.emit(EV_KEY, key as u16, 0)?;
            self.emit(EV_SYN, SYN_REPORT, 0)?;
            std::thread::sleep(Duration::from_millis(6));
        }
        Ok(())
    }
}

impl Drop for UinputKeyboard {
    fn drop(&mut self) {
        // SAFETY: best-effort teardown of our uinput device on exit.
        unsafe {
            libc::ioctl(self.file.as_raw_fd(), UI_DEV_DESTROY);
        }
    }
}

fn ioctl_int(fd: libc::c_int, req: libc::c_ulong, val: libc::c_int) -> Result<()> {
    // SAFETY: `req` expects an integer argument on a valid uinput fd.
    if unsafe { libc::ioctl(fd, req, val) } < 0 {
        return Err(std::io::Error::last_os_error()).with_context(|| format!("ioctl {req:#x}"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Wayland clipboard & primary selection
// ---------------------------------------------------------------------------

/// Reads a pipe to its end, or gives up (`None`) once `deadline` has passed.
fn read_by(pipe: impl AsRawFd + Read, deadline: Duration) -> Option<Vec<u8>> {
    let fd = pipe.as_raw_fd();
    let mut pipe = pipe;
    let end = Instant::now() + deadline;
    let mut bytes = Vec::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let left = end.saturating_duration_since(Instant::now());
        let mut poll = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd, and the pipe outlives the call.
        let ready = unsafe { libc::poll(&mut poll, 1, left.as_millis() as libc::c_int) };
        if ready <= 0 {
            return None;
        }
        match pipe.read(&mut buf) {
            Ok(0) => return Some(bytes),
            Ok(n) => bytes.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
}

/// Puts `text` on the clipboard and the primary selection.
pub fn set_selections(text: &str) -> Result<()> {
    let mut options = copy::Options::new();
    // Marked sensitive so clipboard managers (Klipper, cliphist) do not keep
    // every dictated part; imla has its own history.
    options.clipboard(copy::ClipboardType::Both).sensitive(true);
    options
        .copy(
            copy::Source::Bytes(text.as_bytes().into()),
            copy::MimeType::Text,
        )
        .map_err(|e| anyhow!("setting the clipboard: {e}"))
}

/// Puts `text` on the clipboard to stay (unlike a paste, managers may keep it).
pub fn copy_to_clipboard(text: &str) -> Result<()> {
    copy::Options::new()
        .copy(
            copy::Source::Bytes(text.as_bytes().into()),
            copy::MimeType::Text,
        )
        .map_err(|e| anyhow!("setting the clipboard: {e}"))
}

/// What the selections held before dictating, to put back afterwards.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Saved {
    /// Every format the clipboard offered (text, images, rich text, ...).
    pub clipboard: Vec<(String, Vec<u8>)>,
    pub primary: Option<String>,
}

const SAVE_LIMIT: usize = 32 << 20;

/// How long one format may take to arrive. Apps advertise formats they never
/// deliver (Firefox offers `SAVE_TARGETS` and `COMPOUND_TEXT` and then stays
/// silent); those are skipped instead of hanging the dictation.
const FORMAT_DEADLINE: Duration = Duration::from_millis(250);

/// X11 selection plumbing, not content.
const SKIP: &[&str] = &[
    "TARGETS",
    "MULTIPLE",
    "SAVE_TARGETS",
    "TIMESTAMP",
    "DELETE",
    "INCR",
];

impl Saved {
    /// Reads both selections, skipping any format that does not arrive in time.
    pub fn read() -> Self {
        let seat = paste::Seat::Unspecified;
        let mut saved = Self::default();
        let mut total = 0;
        let types =
            paste::get_mime_types_ordered(paste::ClipboardType::Regular, seat).unwrap_or_default();
        for mime in types.into_iter().filter(|m| !SKIP.contains(&m.as_str())) {
            let contents = paste::get_contents(
                paste::ClipboardType::Regular,
                seat,
                paste::MimeType::Specific(&mime),
            );
            if let Some(bytes) = contents
                .ok()
                .and_then(|(pipe, _)| read_by(pipe, FORMAT_DEADLINE))
                && total + bytes.len() <= SAVE_LIMIT
            {
                total += bytes.len();
                saved.clipboard.push((mime, bytes));
            }
        }
        saved.primary =
            paste::get_contents(paste::ClipboardType::Primary, seat, paste::MimeType::Text)
                .ok()
                .and_then(|(pipe, _)| read_by(pipe, FORMAT_DEADLINE))
                .and_then(|bytes| String::from_utf8(bytes).ok());
        saved
    }

    /// Puts both selections back as they were (empty if they were empty).
    pub fn restore(self) -> Result<()> {
        if self.clipboard.is_empty() {
            copy::clear(copy::ClipboardType::Regular, copy::Seat::All)?;
        } else {
            let sources = self
                .clipboard
                .into_iter()
                .map(|(mime, bytes)| copy::MimeSource {
                    source: copy::Source::Bytes(bytes.into()),
                    mime_type: copy::MimeType::Specific(mime),
                })
                .collect();
            let mut options = copy::Options::new();
            options.clipboard(copy::ClipboardType::Regular);
            options.copy_multi(sources)?;
        }
        match self.primary {
            None => copy::clear(copy::ClipboardType::Primary, copy::Seat::All)?,
            Some(text) => {
                let mut options = copy::Options::new();
                options.clipboard(copy::ClipboardType::Primary);
                options.copy(
                    copy::Source::Bytes(text.into_bytes().into()),
                    copy::MimeType::Text,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chords_parse_to_evdev_codes() {
        assert_eq!(parse_chord("shift+insert").unwrap(), [42, 110]);
        assert_eq!(parse_chord("Ctrl + Shift + V").unwrap(), [29, 42, 47]);
        assert!(parse_chord("ctrl+x").is_err());
    }

    #[test]
    fn uinput_setup_matches_kernel_abi_size() {
        assert_eq!(std::mem::size_of::<UinputSetup>(), 92);
    }
}
