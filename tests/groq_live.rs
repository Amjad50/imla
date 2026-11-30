//! Against the real Groq API: `GROQ_API_KEY=… cargo test --test groq_live -- --ignored`

use std::time::Duration;

use imla::config::{Provider, Secret};
use imla::stt::OpenAi;
use imla::vad::{Params, SILERO_MODEL, Segmenter, Vad};

#[tokio::test]
#[ignore = "needs GROQ_API_KEY and the network"]
async fn the_fixture_transcribes_part_by_part() {
    let dir = std::env::temp_dir().join(format!("imla-groq-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("silero.bin");
    std::fs::write(&model, SILERO_MODEL).unwrap();
    let audio: Vec<f32> = hound::WavReader::open("tests/fixtures/two-parts.wav")
        .unwrap()
        .into_samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect();

    let mut vad = Vad::new(&model).unwrap();
    let mut seg = Segmenter::new(Params::new(Duration::from_secs(1), Duration::from_secs(45)));
    let mut parts = Vec::new();
    for (frame, prob) in vad
        .push(&audio)
        .unwrap()
        .into_iter()
        .chain(vad.flush().unwrap())
    {
        parts.extend(seg.push(&frame, prob));
    }
    parts.extend(seg.finish());
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(parts.len(), 2);

    let groq = OpenAi::new(
        "groq",
        &Provider {
            api_key: Some(Secret::Env {
                env: "GROQ_API_KEY".into(),
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let mut texts = Vec::new();
    for part in &parts {
        let flac = imla::audio::flac(&part.samples).unwrap();
        let t = groq.transcribe(flac, Some("en")).await.unwrap();
        eprintln!("{:?} -> {t:?}", part.start);
        texts.push(t.text.to_lowercase());
    }
    assert!(texts[0].contains("first part"), "{texts:?}");
    assert!(texts[1].contains("second part"), "{texts:?}");
}
