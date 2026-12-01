//! Speech detection and cutting a recording into parts at pauses.
//!
//! [`Vad`] turns 16 kHz audio into one speech probability per 32 ms frame
//! (Silero, through whisper.cpp). [`Segmenter`] is pure logic over those
//! frames: it decides where each part starts and ends.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use whisper_rs::{WhisperVadContext, WhisperVadContextParams};

pub const RATE: usize = 16_000;
/// Silero's window: 32 ms at 16 kHz.
pub const FRAME: usize = 512;

/// Frames scored per whisper.cpp call; batching keeps the CPU cost negligible.
const BLOCK: usize = 8;
/// whisper.cpp restarts Silero's state on every call, so each block is scored
/// after this much of the audio before it.
const CONTEXT: usize = 16;

pub const SILERO_MODEL: &[u8] = include_bytes!("../assets/ggml-silero-v5.1.2.bin");

/// The embedded Silero model as a file in `dir` (whisper.cpp only loads from
/// disk), written once.
pub fn model_file(dir: &Path) -> Result<PathBuf> {
    let path = dir.join("ggml-silero-v5.1.2.bin");
    if std::fs::metadata(&path).map(|m| m.len()).ok() != Some(SILERO_MODEL.len() as u64) {
        std::fs::create_dir_all(dir)?;
        let tmp = path.with_extension("part");
        std::fs::write(&tmp, SILERO_MODEL)?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(path)
}

pub fn frames(d: Duration) -> usize {
    (d.as_secs_f64() * RATE as f64 / FRAME as f64).round() as usize
}

pub struct Vad {
    ctx: WhisperVadContext,
    /// Audio not yet scored, always shorter than a block after `push`.
    pending: Vec<f32>,
    /// The last `CONTEXT` frames already scored.
    context: Vec<f32>,
}

impl Vad {
    pub fn new(model: &Path) -> Result<Self> {
        static LOGGING: std::sync::Once = std::sync::Once::new();
        LOGGING.call_once(whisper_rs::install_logging_hooks);
        let mut params = WhisperVadContextParams::default();
        params.set_n_threads(1);
        let model = model.to_str().context("model path is not UTF-8")?;
        let ctx = WhisperVadContext::new(model, params)
            .map_err(|e| anyhow!("loading the VAD model {model}: {e:?}"))?;
        Ok(Self {
            ctx,
            pending: Vec::new(),
            context: Vec::new(),
        })
    }

    /// Adds audio and returns the probabilities of the frames it completed,
    /// together with those frames' samples, in whole blocks.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<(Vec<f32>, f32)>> {
        self.pending.extend_from_slice(samples);
        let ready = self.pending.len() / (BLOCK * FRAME) * BLOCK * FRAME;
        self.score(ready)
    }

    /// Scores whatever is left, padding the last frame with silence.
    pub fn flush(&mut self) -> Result<Vec<(Vec<f32>, f32)>> {
        let ready = self.pending.len().div_ceil(FRAME) * FRAME;
        self.pending.resize(ready, 0.0);
        self.score(ready)
    }

    fn score(&mut self, ready: usize) -> Result<Vec<(Vec<f32>, f32)>> {
        if ready == 0 {
            return Ok(Vec::new());
        }
        let new: Vec<f32> = self.pending.drain(..ready).collect();
        let input = [self.context.as_slice(), &new].concat();
        self.ctx
            .detect_speech(&input)
            .map_err(|e| anyhow!("VAD failed: {e:?}"))?;
        let probs = self.ctx.probabilities();
        let probs = &probs[probs.len() - ready / FRAME..];
        let keep = input.len().min(CONTEXT * FRAME);
        self.context = input[input.len() - keep..].to_vec();
        Ok(new
            .chunks(FRAME)
            .zip(probs)
            .map(|(frame, &p)| (frame.to_vec(), p))
            .collect())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Params {
    /// A frame at or above this is speech.
    pub threshold: f32,
    /// Speech only stops once a frame falls below this (hysteresis).
    pub neg_threshold: f32,
    /// Silent frames that end a part.
    pub pause: usize,
    /// Longest part, in frames.
    pub max_part: usize,
    /// Parts with fewer speech frames are noise and are dropped.
    pub min_speech: usize,
    /// Frames kept around the speech on both sides.
    pub pad: usize,
    /// A part over `max_part` searches this many trailing frames for the quietest valley.
    pub search: usize,
    /// Frames of audio overlap kept on forced `max_part` splits so Whisper hears full
    /// word context across the cut (deduplicated at the text boundary).
    pub overlap: usize,
}

impl Params {
    pub fn new(pause: Duration, max_part: Duration) -> Self {
        let max_part = frames(max_part).max(frames(Duration::from_secs(2)));
        let search = frames(Duration::from_secs(15)).min(max_part / 2).max(1);
        let overlap = frames(Duration::from_millis(1500))
            .min(search / 2)
            .min(max_part / 4);
        Self {
            threshold: 0.5,
            neg_threshold: 0.35,
            pause: frames(pause).max(1),
            max_part,
            min_speech: frames(Duration::from_millis(250)),
            pad: frames(Duration::from_millis(200)),
            search,
            overlap,
        }
    }
}

#[derive(Debug)]
pub struct Part {
    /// Offset of the first sample from the start of the dictation.
    pub start: Duration,
    pub samples: Vec<f32>,
    /// True when this part starts with overlapped audio from a forced `max_part`
    /// split of the previous part, so its leading words should be deduplicated.
    pub overlapped: bool,
}

impl Part {
    pub fn end(&self) -> Duration {
        self.start + Duration::from_secs_f64(self.samples.len() as f64 / RATE as f64)
    }
}

/// Cuts a stream of scored frames into parts. Frame indices are absolute,
/// counted from the start of the dictation.
pub struct Segmenter {
    p: Params,
    /// Frames kept: the current part, or the pre-roll while idle.
    samples: Vec<f32>,
    probs: Vec<f32>,
    /// Per-frame RMS loudness for valley scoring during forced splits.
    rms: Vec<f32>,
    /// Absolute index of the first kept frame.
    first: usize,
    speech: Option<Speech>,
    /// True when the buffered head overlaps the tail of the previous part.
    next_overlapped: bool,
}

#[derive(Debug, Clone, Copy)]
struct Speech {
    /// Absolute index of the last frame that was not silent.
    last_voiced: usize,
    /// Frames at or above `threshold`.
    voiced: usize,
}

impl Segmenter {
    pub fn new(p: Params) -> Self {
        Self {
            p,
            samples: Vec::new(),
            probs: Vec::new(),
            rms: Vec::new(),
            first: 0,
            speech: None,
            next_overlapped: false,
        }
    }

    fn next(&self) -> usize {
        self.first + self.probs.len()
    }

    /// Adds one frame; returns a part when this frame completes one.
    pub fn push(&mut self, frame: &[f32], prob: f32) -> Option<Part> {
        self.push_with_mode(frame, prob, true)
    }

    /// Adds one frame. When `live_cut` is `false`, nothing is emitted while
    /// speaking — call [`Segmenter::finish_all`] on stop to emit the whole
    /// recording (splitting only if it exceeds `max_part`).
    pub fn push_with_mode(&mut self, frame: &[f32], prob: f32, live_cut: bool) -> Option<Part> {
        let at = self.next();
        let energy = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len().max(1) as f32).sqrt();
        self.samples.extend_from_slice(frame);
        self.probs.push(prob);
        self.rms.push(energy);

        let Some(mut speech) = self.speech else {
            if prob >= self.p.threshold {
                self.speech = Some(Speech {
                    last_voiced: at,
                    voiced: 1,
                });
            } else {
                self.drop_front(self.probs.len().saturating_sub(self.p.pad));
            }
            return None;
        };

        if prob >= self.p.neg_threshold {
            speech.last_voiced = at;
        }
        if prob >= self.p.threshold {
            speech.voiced += 1;
        }
        self.speech = Some(speech);

        if !live_cut {
            return None;
        }

        if at - speech.last_voiced >= self.p.pause {
            return self.end_part(speech);
        }
        if self.probs.len() >= self.p.max_part {
            return self.split();
        }
        None
    }

    /// Ends the dictation: returns the part in progress, if it holds speech.
    pub fn finish(&mut self) -> Option<Part> {
        let speech = self.speech?;
        self.end_part(speech)
    }

    /// Ends the dictation and returns all remaining speech as one or more
    /// parts. When `live_cut` was disabled, a long recording exceeding
    /// `max_part` is split cleanly at quiet valleys with overlap.
    pub fn finish_all(&mut self) -> Vec<Part> {
        let Some(speech) = self.speech else {
            return Vec::new();
        };
        let keep_end = (speech.last_voiced + 1 + self.p.pad).min(self.next());
        let keep_len = keep_end.saturating_sub(self.first);
        self.samples.truncate(keep_len * FRAME);
        self.probs.truncate(keep_len);
        self.rms.truncate(keep_len);

        let mut parts = Vec::new();
        while self.probs.len() > self.p.max_part {
            if let Some(part) = self.split_at_limit(self.p.max_part) {
                parts.push(part);
            } else {
                break;
            }
        }
        if let Some(s) = self.speech
            && let Some(part) = self.end_part(s)
        {
            parts.push(part);
        }
        parts
    }

    /// Closes the part `pad` frames after its last voiced frame.
    fn end_part(&mut self, speech: Speech) -> Option<Part> {
        let end = (speech.last_voiced + 1 + self.p.pad).min(self.next());
        let part = self.take(end, speech.voiced, 0);
        self.speech = None;
        self.next_overlapped = false;
        let keep_from = self.probs.len().saturating_sub(self.p.pad);
        self.drop_front(keep_from);
        part
    }

    /// The part reached `max_part` while still speaking: find the quietest
    /// ~160 ms valley in the trailing `search` window, emit up to that cut,
    /// and retain `overlap` frames before the cut for the next part.
    fn split(&mut self) -> Option<Part> {
        self.split_at_limit(self.probs.len())
    }

    fn split_at_limit(&mut self, limit: usize) -> Option<Part> {
        let len = limit.min(self.probs.len());
        let from = len.saturating_sub(self.p.search).max(1);
        let max_rms = self.rms[from..len].iter().copied().fold(0.0f32, f32::max);
        let score_at = |center: usize| -> f32 {
            // 5-frame (~160 ms) rolling valley combining VAD prob + normalized RMS.
            let lo = center.saturating_sub(2).max(from);
            let hi = (center + 3).min(len);
            let count = (hi - lo).max(1) as f32;
            let avg_prob: f32 = self.probs[lo..hi].iter().sum::<f32>() / count;
            let avg_rms: f32 = if max_rms > 1e-6 {
                self.rms[lo..hi].iter().sum::<f32>() / (count * max_rms)
            } else {
                0.0
            };
            avg_prob + 0.25 * avg_rms
        };
        let cut = (from..len)
            .min_by(|&a, &b| score_at(a).total_cmp(&score_at(b)).then(b.cmp(&a)))
            .unwrap_or(len);

        let voiced = self.probs[..cut]
            .iter()
            .filter(|&&p| p >= self.p.threshold)
            .count();
        // Always advance by at least 1 frame so the segmenter cannot stall.
        let overlap = self.p.overlap.min(cut.saturating_sub(1));
        let part = self.take(self.first + cut, voiced, overlap);
        self.next_overlapped = part.is_some() && overlap > 0;

        let rest_voiced = self
            .probs
            .iter()
            .filter(|&&p| p >= self.p.threshold)
            .count();
        let last_voiced = self
            .probs
            .iter()
            .rposition(|&p| p >= self.p.neg_threshold)
            .map_or(self.first, |i| self.first + i);
        self.speech = Some(Speech {
            last_voiced,
            voiced: rest_voiced,
        });
        part
    }

    /// Emits frames before absolute index `end` and advances the buffer to
    /// `end - overlap` (keeping `overlap` trailing frames for the next part).
    fn take(&mut self, end: usize, voiced: usize, overlap: usize) -> Option<Part> {
        let start = self.first;
        let n = end - start;
        let samples = self.samples[..n * FRAME].to_vec();
        let advance = n.saturating_sub(overlap);
        self.samples.drain(..advance * FRAME);
        self.probs.drain(..advance);
        self.rms.drain(..advance);
        self.first += advance;
        let overlapped = self.next_overlapped;
        (voiced >= self.p.min_speech).then(|| Part {
            start: Duration::from_secs_f64((start * FRAME) as f64 / RATE as f64),
            samples,
            overlapped,
        })
    }

    /// Splits a raw 16 kHz audio slice in half near its quietest ~160 ms energy
    /// valley (within the middle 40% of the clip), keeping `overlap` samples of
    /// audio context on the second half for boundary deduplication.
    pub fn split_samples_fallback(samples: &[f32], overlap: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let total_frames = samples.len() / FRAME;
        if total_frames < 16 {
            return None;
        }
        let lo_frame = (total_frames * 3) / 10;
        let hi_frame = ((total_frames * 7) / 10).max(lo_frame + 1);
        let frame_rms = |f: usize| -> f32 {
            let slice = &samples[f * FRAME..(f + 1) * FRAME];
            (slice.iter().map(|s| s * s).sum::<f32>() / FRAME as f32).sqrt()
        };
        let rms: Vec<f32> = (0..total_frames).map(frame_rms).collect();
        let cut_frame = (lo_frame..hi_frame)
            .min_by(|&a, &b| {
                let avg = |c: usize| -> f32 {
                    let s = c.saturating_sub(2).max(lo_frame);
                    let e = (c + 3).min(hi_frame);
                    rms[s..e].iter().sum::<f32>() / (e - s).max(1) as f32
                };
                avg(a).total_cmp(&avg(b))
            })
            .unwrap_or(total_frames / 2);
        let cut = cut_frame * FRAME;
        let ov = overlap.min(cut / 2);
        let left = samples[..cut].to_vec();
        let right = samples[cut - ov..].to_vec();
        Some((left, right))
    }

    fn drop_front(&mut self, n: usize) {
        self.samples.drain(..n * FRAME);
        self.probs.drain(..n);
        self.rms.drain(..n);
        self.first += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Params {
        Params {
            threshold: 0.5,
            neg_threshold: 0.35,
            pause: 10,
            max_part: 100,
            min_speech: 3,
            pad: 2,
            search: 20,
            overlap: 0,
        }
    }

    /// Feeds probabilities as frames whose samples are their own index, so
    /// every part can be checked for exactly which frames it holds.
    fn run(p: Params, probs: &[f32]) -> Vec<(usize, usize)> {
        let mut seg = Segmenter::new(p);
        let mut parts = Vec::new();
        for (i, &prob) in probs.iter().enumerate() {
            parts.extend(seg.push(&[i as f32; FRAME], prob));
        }
        parts.extend(seg.finish());
        parts
            .iter()
            .map(|part| {
                let frames: Vec<usize> =
                    part.samples.chunks(FRAME).map(|f| f[0] as usize).collect();
                assert!(frames.windows(2).all(|w| w[1] == w[0] + 1), "contiguous");
                assert_eq!(part.start, Duration::from_millis(32) * frames[0] as u32);
                (frames[0], *frames.last().unwrap())
            })
            .collect()
    }

    fn probs(spans: &[(f32, usize)]) -> Vec<f32> {
        spans.iter().flat_map(|&(p, n)| vec![p; n]).collect()
    }

    #[test]
    fn one_utterance_is_one_part_with_padding() {
        assert_eq!(
            run(params(), &probs(&[(0.0, 20), (0.9, 30), (0.0, 40)])),
            [(18, 51)]
        );
    }

    #[test]
    fn a_short_breath_does_not_cut_a_long_pause_does() {
        let short = probs(&[(0.9, 20), (0.1, 6), (0.9, 20), (0.0, 30)]);
        assert_eq!(run(params(), &short), [(0, 47)]);
        let long = probs(&[(0.9, 20), (0.1, 15), (0.9, 20), (0.0, 30)]);
        assert_eq!(run(params(), &long), [(0, 21), (33, 56)]);
    }

    #[test]
    fn hysteresis_keeps_quiet_speech_in_the_part() {
        // 0.4 is not speech on its own, but it does not end speech either.
        let p = probs(&[(0.9, 10), (0.4, 30), (0.9, 10), (0.0, 30)]);
        assert_eq!(run(params(), &p), [(0, 51)]);
    }

    #[test]
    fn noise_shorter_than_min_speech_is_dropped() {
        assert!(run(params(), &probs(&[(0.0, 10), (0.9, 2), (0.0, 30)])).is_empty());
    }

    #[test]
    fn stopping_mid_speech_keeps_the_part() {
        assert_eq!(run(params(), &probs(&[(0.0, 5), (0.9, 20)])), [(3, 24)]);
    }

    #[test]
    fn over_long_speech_is_cut_at_its_quietest_valley_with_overlap() {
        let mut p = probs(&[(0.9, 150), (0.0, 30)]);
        // A 5-frame quiet breath valley centered at frame 90.
        p[88..=92].fill(0.2);
        let mut cfg = params();
        cfg.overlap = 5;
        let mut seg = Segmenter::new(cfg);
        let mut parts = Vec::new();
        for (i, &prob) in p.iter().enumerate() {
            parts.extend(seg.push(&[i as f32; FRAME], prob));
        }
        parts.extend(seg.finish());
        assert_eq!(parts.len(), 2);
        assert!(!parts[0].overlapped);
        assert!(parts[1].overlapped);
        let first_end = parts[0].samples.chunks(FRAME).last().unwrap()[0] as usize;
        let second_start = parts[1].samples.chunks(FRAME).next().unwrap()[0] as usize;
        assert!((87..=92).contains(&first_end), "cut at {first_end}");
        assert_eq!(second_start, first_end + 1 - 5);
    }

    #[test]
    fn parts_never_exceed_max_part() {
        let mut cfg = params();
        cfg.overlap = 5;
        let parts = run(cfg, &probs(&[(0.9, 450)]));
        assert!(parts.iter().all(|&(a, b)| b - a < 100), "{parts:?}");
        assert_eq!(parts.first().unwrap().0, 0);
        assert_eq!(parts.last().unwrap().1, 449);
    }

    #[test]
    fn live_cut_disabled_waits_until_stop_and_splits_only_if_over_limit() {
        let mut cfg = params();
        cfg.overlap = 4;
        let mut seg = Segmenter::new(cfg);
        // Long pause in the middle + exceeds max_part (100): nothing emitted mid-recording.
        let stream = probs(&[(0.9, 40), (0.0, 25), (0.9, 80), (0.0, 20)]);
        for (i, &prob) in stream.iter().enumerate() {
            assert!(
                seg.push_with_mode(&[i as f32; FRAME], prob, false)
                    .is_none()
            );
        }
        let parts = seg.finish_all();
        assert_eq!(parts.len(), 2);
        assert!(!parts[0].overlapped);
        assert!(parts[1].overlapped);
    }

    #[test]
    fn fallback_split_finds_quiet_middle_and_keeps_overlap() {
        let mut audio = vec![0.5f32; 40 * FRAME];
        // Make frames 18..23 silent in the middle.
        for s in &mut audio[18 * FRAME..23 * FRAME] {
            *s = 0.0;
        }
        let (left, right) = Segmenter::split_samples_fallback(&audio, 2 * FRAME).unwrap();
        assert!((17 * FRAME..=23 * FRAME).contains(&left.len()));
        assert_eq!(left.len() + right.len(), audio.len() + 2 * FRAME);
    }
}
