//! The real Wayland clipboard: `cargo test --test clipboard -- --ignored`

use std::io::Read;
use std::time::Duration;

use imla::output::{Saved, set_selections};
use wl_clipboard_rs::paste::{ClipboardType, MimeType, Seat, get_contents};

fn read(clipboard: ClipboardType) -> String {
    let (mut pipe, _) = get_contents(clipboard, Seat::Unspecified, MimeType::Text).unwrap();
    let mut text = String::new();
    pipe.read_to_string(&mut text).unwrap();
    text
}

#[test]
#[ignore = "uses the real Wayland clipboard"]
fn selections_are_filled_then_put_back_exactly() {
    let before = Saved::read();
    let text = "imla clipboard test, مرحبا بالعالم";
    set_selections(text, true).unwrap();
    assert_eq!(read(ClipboardType::Regular), text);
    assert_eq!(read(ClipboardType::Primary), text);

    before.clone().restore().unwrap();
    std::thread::sleep(Duration::from_millis(200));
    // The text comes back. (Which formats are offered can be rewritten by a
    // clipboard manager such as Klipper, so only the text is compared.)
    let text_of = |s: &Saved| {
        s.clipboard
            .iter()
            .find(|(mime, _)| mime == "text/plain;charset=utf-8")
            .map(|(_, bytes)| bytes.clone())
    };
    assert_eq!(text_of(&Saved::read()), text_of(&before));
}
