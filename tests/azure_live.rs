//! Against the real Azure Speech API:
//! `AZURE_SPEECH_ENDPOINT=… AZURE_SPEECH_KEY=… cargo test --test azure_live -- --ignored --nocapture`

use imla::config::{Provider, Secret};
use imla::stt::OpenAi;

#[tokio::test]
#[ignore = "needs AZURE_SPEECH_ENDPOINT, AZURE_SPEECH_KEY and the network"]
async fn the_fixture_transcribes() {
    let azure = OpenAi::per_model(
        "azure",
        &Provider {
            base_url: Some(std::env::var("AZURE_SPEECH_ENDPOINT").unwrap()),
            api_key: Some(Secret::Env {
                env: "AZURE_SPEECH_KEY".into(),
            }),
            ..Default::default()
        },
    )
    .unwrap()
    .remove(0);
    let samples: Vec<f32> = hound::WavReader::open("tests/fixtures/two-parts.wav")
        .unwrap()
        .into_samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect();
    let flac = imla::audio::flac(&samples).unwrap();
    for language in [Some("en"), None] {
        let t = azure
            .transcribe(flac.clone(), language, None)
            .await
            .unwrap();
        eprintln!("{language:?} -> {t:?}");
        let text = t.text.to_lowercase();
        assert!(text.contains("first part"), "{text:?}");
        assert!(text.contains("second part"), "{text:?}");
    }
}
