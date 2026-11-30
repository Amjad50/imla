//! Subtle synthesized sound cues played through the default audio output
//! via `cpal` (zero external assets or subprocesses).
//!
//! Pure-tone soft chimes stay well below Silero VAD's speech detector and
//! never pollute recordings.

use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cue {
    /// Dictation started: gentle upward two-tone chime.
    Start,
    /// Dictation stopped: gentle downward two-tone chime.
    Stop,
    /// Dictation cancelled: soft low tap.
    Cancel,
}

/// Plays a subtle cue asynchronously on a short-lived background thread.
/// Any audio-output error is logged and ignored so sound never breaks dictation.
pub fn play(cue: Cue) {
    let _ = std::thread::Builder::new()
        .name("imla-sound".into())
        .spawn(move || {
            if let Err(e) = play_blocking(cue) {
                tracing::debug!("sound cue {cue:?} skipped: {e:#}");
            }
        });
}

fn play_blocking(cue: Cue) -> anyhow::Result<()> {
    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else {
        return Ok(());
    };
    let supported = device.default_output_config()?;
    let rate = supported.sample_rate() as f32;
    let channels = supported.channels() as usize;
    let samples = synth(cue, rate);
    let total_ms = (samples.len() as f32 / rate * 1000.0).ceil() as u64;

    let done = Arc::new(AtomicBool::new(false));
    let done_cb = done.clone();
    let mut pos = 0usize;

    let config: cpal::StreamConfig = supported.into();
    let stream = match supported.sample_format() {
        cpal::SampleFormat::F32 => device.build_output_stream(
            config,
            move |out: &mut [f32], _: &_| {
                write_frames(out, channels, &samples, &mut pos, &done_cb, |s| s);
            },
            |_| {},
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_output_stream(
            config,
            move |out: &mut [i16], _: &_| {
                write_frames(out, channels, &samples, &mut pos, &done_cb, |s| {
                    (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
                });
            },
            |_| {},
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_output_stream(
            config,
            move |out: &mut [u16], _: &_| {
                write_frames(out, channels, &samples, &mut pos, &done_cb, |s| {
                    ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16
                });
            },
            |_| {},
            None,
        )?,
        _ => return Ok(()),
    };

    stream.play()?;
    // Wait until playback finishes plus a short drain tail for PipeWire.
    std::thread::sleep(Duration::from_millis(total_ms + 80));
    drop(stream);
    Ok(())
}

fn write_frames<T: Copy>(
    out: &mut [T],
    channels: usize,
    samples: &[f32],
    pos: &mut usize,
    done: &AtomicBool,
    convert: impl Fn(f32) -> T,
) {
    let zero = convert(0.0);
    for frame in out.chunks_mut(channels.max(1)) {
        let s = if *pos < samples.len() {
            let v = samples[*pos];
            *pos += 1;
            convert(v)
        } else {
            done.store(true, Ordering::Relaxed);
            zero
        };
        frame.fill(s);
    }
}

/// Synthesizes a soft, warm chime in mono f32 (`-1.0..=1.0`).
fn synth(cue: Cue, rate: f32) -> Vec<f32> {
    let notes: &[(f32, f32, f32)] = match cue {
        // (start_sec, duration_sec, freq_hz)
        Cue::Start => &[(0.0, 0.065, 523.25), (0.045, 0.085, 659.25)],
        Cue::Stop => &[(0.0, 0.060, 587.33), (0.042, 0.085, 440.0)],
        Cue::Cancel => &[(0.0, 0.075, 330.0)],
    };
    let total_secs = notes.iter().map(|(s, d, _)| s + d).fold(0.0f32, f32::max);
    let len = (total_secs * rate).ceil() as usize;
    let mut buf = vec![0.0f32; len];
    let gain = 0.14;

    for &(start, dur, freq) in notes {
        let i0 = (start * rate) as usize;
        let n = (dur * rate) as usize;
        for i in 0..n {
            if i0 + i >= len {
                break;
            }
            let t = i as f32 / rate;
            let p = i as f32 / n.max(1) as f32;
            // Fast smooth attack (8%) + gentle cosine-tapered exponential decay.
            let env = if p < 0.08 {
                p / 0.08
            } else {
                let d = (p - 0.08) / 0.92;
                (1.0 - d).powf(1.8)
            };
            // Warm fundamental + tiny soft 2nd harmonic.
            let wave = (TAU * freq * t).sin() + 0.12 * (TAU * 2.0 * freq * t).sin();
            buf[i0 + i] += wave * env * gain;
        }
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cues_synthesize_bounded_samples() {
        for cue in [Cue::Start, Cue::Stop, Cue::Cancel] {
            let s = synth(cue, 48_000.0);
            assert!(!s.is_empty());
            assert!(s.iter().all(|v| v.is_finite() && v.abs() <= 0.5));
            assert!(s.iter().any(|v| v.abs() > 0.05));
        }
    }
}
