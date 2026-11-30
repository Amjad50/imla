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
    /// A part over `max_part` is cut at the quietest of its last this-many frames.
    pub search: usize,
}

impl Params {
    pub fn new(pause: Duration, max_part: Duration) -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: 0.35,
            pause: frames(pause).max(1),
            max_part: frames(max_part).max(frames(Duration::from_secs(2))),
            min_speech: frames(Duration::from_millis(250)),
            pad: frames(Duration::from_millis(200)),
            search: frames(Duration::from_secs(5)),
        }
    }
}

#[derive(Debug)]
pub struct Part {
    /// Offset of the first sample from the start of the dictation.
    pub start: Duration,
    pub samples: Vec<f32>,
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
    /// Absolute index of the first kept frame.
    first: usize,
    speech: Option<Speech>,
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
            first: 0,
            speech: None,
        }
    }

    fn next(&self) -> usize {
        self.first + self.probs.len()
    }

    /// Adds one frame; returns a part when this frame completes one.
    pub fn push(&mut self, frame: &[f32], prob: f32) -> Option<Part> {
        let at = self.next();
        self.samples.extend_from_slice(frame);
        self.probs.push(prob);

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

    /// Closes the part `pad` frames after its last voiced frame.
    fn end_part(&mut self, speech: Speech) -> Option<Part> {
        let end = (speech.last_voiced + 1 + self.p.pad).min(self.next());
        let part = self.take(end, speech.voiced);
        self.speech = None;
        let keep_from = self.probs.len().saturating_sub(self.p.pad);
        self.drop_front(keep_from);
        part
    }

    /// The part reached `max_part` while still speaking: cut at the quietest
    /// frame near its end and keep going with the rest.
    fn split(&mut self) -> Option<Part> {
        let len = self.probs.len();
        let from = len.saturating_sub(self.p.search).max(1);
        let cut = (from..len)
            .min_by(|&a, &b| self.probs[a].total_cmp(&self.probs[b]).then(b.cmp(&a)))
            .unwrap_or(len);
        let voiced = self.probs[..cut]
            .iter()
            .filter(|&&p| p >= self.p.threshold)
            .count();
        let part = self.take(self.first + cut, voiced);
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

    /// Removes the kept frames before absolute index `end` and returns them as
    /// a part, unless they hold too little speech.
    fn take(&mut self, end: usize, voiced: usize) -> Option<Part> {
        let start = self.first;
        let n = end - start;
        let samples: Vec<f32> = self.samples.drain(..n * FRAME).collect();
        self.probs.drain(..n);
        self.first = end;
        (voiced >= self.p.min_speech).then(|| Part {
            start: Duration::from_secs_f64((start * FRAME) as f64 / RATE as f64),
            samples,
        })
    }

    fn drop_front(&mut self, n: usize) {
        self.samples.drain(..n * FRAME);
        self.probs.drain(..n);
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
    fn over_long_speech_is_cut_at_its_quietest_frame() {
        let mut p = probs(&[(0.9, 150), (0.0, 30)]);
        p[90] = 0.2; // a dip inside the last `search` frames before frame 100
        let parts = run(params(), &p);
        assert_eq!(parts, [(0, 89), (90, 151)]);
    }

    #[test]
    fn parts_never_exceed_max_part() {
        let parts = run(params(), &probs(&[(0.9, 450)]));
        assert!(parts.iter().all(|&(a, b)| b - a < 100), "{parts:?}");
        assert_eq!(parts.first().unwrap().0, 0);
        assert_eq!(parts.last().unwrap().1, 449);
    }
}
