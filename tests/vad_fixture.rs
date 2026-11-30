//! The VAD and segmenter on real speech: two sentences 1.5 s apart, the first
//! with a comma pause that must not split it.

use std::time::Duration;

use imla::vad::{Params, SILERO_MODEL, Segmenter, Vad};

fn secs(d: Duration) -> f64 {
    d.as_secs_f64()
}

#[test]
fn two_sentences_make_two_parts() {
    let dir = std::env::temp_dir().join(format!("imla-vad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("silero.bin");
    std::fs::write(&model, SILERO_MODEL).unwrap();

    let reader = hound::WavReader::open("tests/fixtures/two-parts.wav").unwrap();
    assert_eq!(reader.spec().sample_rate, 16_000);
    let audio: Vec<f32> = reader
        .into_samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect();

    let mut vad = Vad::new(&model).unwrap();
    let mut seg = Segmenter::new(Params::new(Duration::from_secs(1), Duration::from_secs(45)));
    let mut parts = Vec::new();
    // 20 ms at a time, like an audio callback.
    for chunk in audio.chunks(320) {
        for (frame, prob) in vad.push(chunk).unwrap() {
            parts.extend(seg.push(&frame, prob));
        }
    }
    for (frame, prob) in vad.flush().unwrap() {
        parts.extend(seg.push(&frame, prob));
    }
    parts.extend(seg.finish());
    std::fs::remove_dir_all(&dir).ok();

    let spans: Vec<(f64, f64)> = parts
        .iter()
        .map(|p| (secs(p.start), secs(p.end())))
        .collect();
    assert_eq!(spans.len(), 2, "{spans:?}");
    // Speech (measured with ffmpeg silencedetect) is 0.61..4.36 s and 6.27..9.75 s;
    // parts add 0.2 s of padding on each side.
    let close = |got: f64, want: f64| (got - want).abs() < 0.15;
    assert!(
        close(spans[0].0, 0.41) && close(spans[0].1, 4.56),
        "{spans:?}"
    );
    assert!(
        close(spans[1].0, 6.07) && close(spans[1].1, 9.95),
        "{spans:?}"
    );
}
