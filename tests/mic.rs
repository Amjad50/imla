//! The real microphone: `cargo test --test mic -- --ignored`

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use imla::recorder::Recorder;
use imla::vad::{self, Params};

#[test]
#[ignore = "needs a microphone"]
fn records_to_live_pcm_while_running() {
    let dir = std::env::temp_dir().join(format!("imla-mic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let live = dir.join("live.pcm");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let params = Params::new(Duration::from_secs(1), Duration::from_secs(45));
    let rec = Recorder::start(
        params,
        &vad::model_file(&dir).unwrap(),
        live.clone(),
        tx,
        None,
        Arc::new(AtomicBool::new(true)),
    )
    .unwrap();
    std::thread::sleep(Duration::from_millis(1500));
    let level = rec.level();
    rec.stop().unwrap();

    let bytes = std::fs::metadata(&live).unwrap().len();
    let parts = std::iter::from_fn(|| rx.try_recv().ok()).count();
    eprintln!("live.pcm: {bytes} bytes, level {level:.4}, parts {parts}");
    std::fs::remove_dir_all(&dir).ok();
    // 16 kHz s16 mono is 32 000 bytes/s; allow for the stream's start-up.
    assert!((38_000..=52_000).contains(&bytes), "{bytes} bytes");
    assert!(
        level > 0.0,
        "silence from the microphone is never exactly zero"
    );
}
