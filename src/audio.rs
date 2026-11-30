//! Audio formats. Everything inside imla is 16 kHz mono `f32`.

use anyhow::{Result, anyhow};
use flacenc::component::BitRepr;
use flacenc::error::Verify;

use crate::vad::RATE;

pub fn to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
}

/// 16-bit FLAC: lossless, about half the size of WAV for speech.
pub fn flac(samples: &[f32]) -> Result<Vec<u8>> {
    let pcm: Vec<i32> = samples.iter().map(|&s| to_i16(s).into()).collect();
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|e| anyhow!("FLAC config: {e:?}"))?;
    let source = flacenc::source::MemSource::from_samples(&pcm, 1, 16, RATE);
    let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| anyhow!("FLAC encoding: {e:?}"))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| anyhow!("FLAC encoding: {e:?}"))?;
    Ok(sink.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flac_is_a_flac_stream_smaller_than_pcm() {
        let tone: Vec<f32> = (0..RATE)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / RATE as f32).sin() * 0.3)
            .collect();
        let bytes = flac(&tone).unwrap();
        assert_eq!(&bytes[..4], b"fLaC");
        assert!(bytes.len() < RATE * 2, "{} bytes", bytes.len());
    }
}
