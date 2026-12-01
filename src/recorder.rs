//! Recording one dictation: the microphone is open only while it runs.
//!
//! One thread per dictation owns the input stream. It appends every sample
//! to the crash-safe `live.pcm`, scores it with the VAD, and hands each part
//! to the async side as soon as the segmenter cuts it.

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use tokio::sync::mpsc::UnboundedSender;

use crate::vad::{self, Part, Segmenter, Vad};

pub struct Recorder {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<Result<()>>>,
}

/// What the recording thread and its handle share.
struct Shared {
    stop: AtomicBool,
    /// Cancelled: the speech in progress is thrown away instead of sent.
    discard_tail: AtomicBool,
    /// RMS of the latest audio, as `f32` bits.
    level: AtomicU32,
    /// Optional external loudness mirror (e.g. for the overlay waveform).
    level_out: Option<Arc<AtomicU32>>,
    /// Live flag controlling whether pauses cut parts mid-dictation.
    live_cut: Arc<AtomicBool>,
}

impl Recorder {
    /// Opens the default microphone at 16 kHz mono and starts cutting parts.
    /// Returns once the microphone is open, or with the reason it is not.
    pub fn start(
        params: vad::Params,
        vad_model: &Path,
        live: PathBuf,
        parts: UnboundedSender<Part>,
        level_out: Option<Arc<AtomicU32>>,
        live_cut: Arc<AtomicBool>,
    ) -> Result<Self> {
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            discard_tail: AtomicBool::new(false),
            level: AtomicU32::new(0),
            level_out,
            live_cut,
        });
        let (ready_tx, ready_rx) = mpsc::channel();
        let vad = Vad::new(vad_model)?;
        let thread = std::thread::Builder::new()
            .name("imla-recorder".into())
            .spawn({
                let shared = shared.clone();
                move || {
                    let result = record(params, vad, &live, &parts, &shared, &ready_tx);
                    if let Err(e) = &result {
                        let _ = ready_tx.send(Err(anyhow!("{e:#}")));
                    }
                    result
                }
            })?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                shared,
                thread: Some(thread),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(thread
                .join()
                .map_err(|_| anyhow!("the recorder panicked"))?
                .err()
                .unwrap_or_else(|| anyhow!("the recorder stopped"))),
        }
    }

    /// Microphone loudness of the latest audio, 0.0 ..= 1.0 (RMS).
    pub fn level(&self) -> f32 {
        f32::from_bits(self.shared.level.load(Ordering::Relaxed))
    }

    /// Stops recording; the speech in progress becomes the last part.
    pub fn stop(mut self) -> Result<()> {
        self.join()
    }

    /// Stops recording and throws the speech in progress away.
    pub fn cancel(mut self) -> Result<()> {
        self.shared.discard_tail.store(true, Ordering::Relaxed);
        self.join()
    }

    fn join(&mut self) -> Result<()> {
        self.shared.stop.store(true, Ordering::Relaxed);
        match self.thread.take() {
            Some(t) => t.join().map_err(|_| anyhow!("the recorder panicked"))?,
            None => Ok(()),
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

fn record(
    params: vad::Params,
    mut vad: Vad,
    live: &Path,
    parts: &UnboundedSender<Part>,
    shared: &Shared,
    ready: &mpsc::Sender<Result<()>>,
) -> Result<()> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .context("no microphone (no default input device)")?;
    let supports_16k_mono = device.supported_input_configs()?.any(|c| {
        c.channels() == 1
            && c.sample_format() == cpal::SampleFormat::F32
            && (c.min_sample_rate()..=c.max_sample_rate()).contains(&(vad::RATE as u32))
    });
    if !supports_16k_mono {
        bail!("the microphone cannot record 16 kHz mono; imla expects PipeWire or PulseAudio");
    }
    let config = cpal::StreamConfig {
        channels: 1,
        sample_rate: vad::RATE as u32,
        buffer_size: cpal::BufferSize::Default,
    };
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let stream = device.build_input_stream(
        config,
        move |data: &[f32], _: &_| {
            let _ = tx.send(data.to_vec());
        },
        |e| tracing::warn!("microphone: {e}"),
        None,
    )?;
    stream.play()?;
    let mut file = BufWriter::new(
        std::fs::File::create(live).with_context(|| format!("creating {}", live.display()))?,
    );
    let _ = ready.send(Ok(()));

    let mut segmenter = Segmenter::new(params);
    let mut feed = |scored: Vec<(Vec<f32>, f32)>| {
        let live_cut = shared.live_cut.load(Ordering::Relaxed);
        for (frame, prob) in scored {
            if let Some(part) = segmenter.push_with_mode(&frame, prob, live_cut) {
                let _ = parts.send(part);
            }
        }
    };
    while !shared.stop.load(Ordering::Relaxed) {
        let Ok(samples) = rx.recv_timeout(Duration::from_millis(50)) else {
            continue;
        };
        let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();
        let bits = rms.to_bits();
        shared.level.store(bits, Ordering::Relaxed);
        if let Some(out) = &shared.level_out {
            out.store(bits, Ordering::Relaxed);
        }
        for s in &samples {
            file.write_all(&crate::audio::to_i16(*s).to_le_bytes())?;
        }
        feed(vad.push(&samples)?);
        file.flush()?;
    }
    drop(stream);
    shared.level.store(0, Ordering::Relaxed);
    if let Some(out) = &shared.level_out {
        out.store(0, Ordering::Relaxed);
    }
    if !shared.discard_tail.load(Ordering::Relaxed) {
        // What the callback had already delivered still belongs to the dictation.
        let rest: Vec<f32> = rx.try_iter().flatten().collect();
        for s in &rest {
            file.write_all(&crate::audio::to_i16(*s).to_le_bytes())?;
        }
        feed(vad.push(&rest)?);
        feed(vad.flush()?);
        drop(feed);
        for part in segmenter.finish_all() {
            let _ = parts.send(part);
        }
    }
    file.flush()?;
    Ok(())
}
