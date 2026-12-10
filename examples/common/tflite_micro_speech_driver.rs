//! The tflite_micro_speech_int8 example's program, shared by
//! `examples/tflite_micro_speech_int8.rs` (which parses the command line) and
//! `tests/tflite_micro_speech_golden.rs` (which runs it in-process against
//! the C++ goldens). Port of tinymind (C++)
//! `examples/tflite_micro_speech_int8/tflite_micro_speech_int8.cpp`; see
//! `examples/tflite_micro_speech_int8.rs`.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_fixed;

#[path = "tflite_micro_speech_frontend.rs"]
mod frontend;
#[path = "tflite_micro_speech_model.rs"]
mod model;
#[path = "tflite_micro_speech_reference.rs"]
mod reference;

const FEATURES_CSV: &str = "tflite_micro_speech_int8_features.csv";
const STREAM_CSV: &str = "tflite_micro_speech_int8_stream.csv";

const WINDOW: usize = frontend::WINDOW_SIZE;
const CHANNELS: usize = frontend::CHANNELS;
/// Samples between frames: 20 ms.
const STRIDE: usize = 320;
/// Frames the model scores at once: one second.
const FRAMES: usize = 49;
const SAMPLES: usize = 16000;
const STREAM_SAMPLES: usize = 5 * SAMPLES;
const LABELS: [&str; 4] = ["silence", "unknown", "yes", "no"];
/// The five-second stream.
const STREAM: [&str; 5] = ["silence", "yes", "noise", "no", "silence"];

type Features = [i8; CHANNELS];

/// The samples of a 16-bit mono WAV file, at most `capacity`, as the C++
/// `readWav`: the RIFF chunks walked to `data`.
fn read_wav(data_dir: &Path, name: &str, capacity: usize) -> io::Result<Vec<i16>> {
    let path = data_dir.join(format!("{name}_1000ms.wav"));
    let bytes = fs::read(&path)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot open {}: {e}", path.display())))?;
    let mut samples = Vec::new();
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let mut at = 12;
        while let Some(chunk) = bytes.get(at..at + 8) {
            let size = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
            if &chunk[..4] == b"data" {
                let body = bytes.get(at + 8..).unwrap_or(&[]);
                let n = (size / 2).min(capacity).min(body.len() / 2);
                samples = body[..2 * n]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]))
                    .collect();
                break;
            }
            at += 8 + size + (size & 1);
        }
    }
    Ok(samples)
}

fn fnv1a(rows: &[Features]) -> u32 {
    rows.as_flattened().iter().fold(2_166_136_261u32, |h, &v| {
        (h ^ u32::from(v as u8)).wrapping_mul(16_777_619)
    })
}

/// Features of every frame of `audio`, through the front end as it stands.
fn features_of(fe: &mut frontend::Frontend, audio: &[i16]) -> Vec<Features> {
    let mut rows = Vec::new();
    let mut s = 0;
    while s + WINDOW <= audio.len() {
        let frame: &[i16; WINDOW] = audio[s..s + WINDOW].try_into().unwrap();
        let mut row = [0i8; CHANNELS];
        fe.process(frame, &mut row);
        rows.push(row);
        s += STRIDE;
    }
    rows
}

/// The model's int8 scores for the 49 frames from `rows[0]`.
fn scores(rows: &[Features], arena: &mut model::Arena) -> [i8; 4] {
    let mut input: model::Input = [[[0; 1]; CHANNELS]; FRAMES];
    for (x, row) in input.iter_mut().zip(rows) {
        for (d, &v) in x.iter_mut().zip(row) {
            d[0] = v;
        }
    }
    model::forward(&input, arena)
}

fn argmax(scores: &[i8; 4]) -> usize {
    let mut best = 0;
    for i in 1..4 {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    best
}

fn load_stream(data_dir: &Path) -> io::Result<Vec<i16>> {
    let mut audio = Vec::with_capacity(STREAM_SAMPLES);
    for name in STREAM {
        let samples = read_wav(data_dir, name, SAMPLES)?;
        if samples.len() != SAMPLES {
            return Err(io::Error::other(format!("cannot read {name}")));
        }
        audio.extend(samples);
    }
    Ok(audio)
}

/// The windows of the stream the model scores: the last frame of each.
fn stream_window_ends(frames: usize) -> impl Iterator<Item = usize> {
    (FRAMES..=frames).step_by(reference::STREAM_HOP)
}

/// The `--golden` output: the int8 scores of every window of the stream.
pub fn golden(data_dir: &Path, stdout: &mut dyn Write) -> io::Result<()> {
    let audio = load_stream(data_dir)?;
    let mut fe = Box::new(frontend::Frontend::new(&frontend::CONFIG));
    let rows = features_of(&mut fe, &audio);
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    writeln!(
        stdout,
        "# tflite_micro_speech_int8 golden output: int8 scores (silence unknown yes no) of each stream window"
    )?;
    for end in stream_window_ends(rows.len()) {
        let s = scores(&rows[end - FRAMES..], &mut arena);
        writeln!(stdout, "{} {} {} {}", s[0], s[1], s[2], s[3])?;
    }
    Ok(())
}

/// Every recording through a fresh front end and the model, then the
/// five-second stream through one front end; writes the two CSV files into
/// `out_dir` and the table to `stdout`. Returns whether every feature and
/// every score equal TensorFlow Lite for Microcontrollers' (the C++ example
/// exits with 1 otherwise).
pub fn run(out_dir: &Path, data_dir: &Path, stdout: &mut dyn Write) -> io::Result<bool> {
    let mut fe = Box::new(frontend::Frontend::new(&frontend::CONFIG));
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let mut mismatches = 0;

    let mut csv = BufWriter::new(File::create(out_dir.join(FEATURES_CSV))?);
    write!(csv, "recording,frame")?;
    for c in 0..CHANNELS {
        write!(csv, ",f{c}")?;
    }
    writeln!(csv)?;

    writeln!(
        stdout,
        "recording  silence unknown    yes     no   result   matches TFLM"
    )?;
    for (r, name) in reference::RECORDINGS.iter().enumerate() {
        let audio = read_wav(data_dir, name, SAMPLES)?;
        if audio.len() != SAMPLES {
            return Err(io::Error::other(format!("cannot read {name}")));
        }
        fe.reset();
        let rows = features_of(&mut fe, &audio);
        let s = scores(&rows, &mut arena);
        let same = rows.len() == FRAMES
            && fnv1a(&rows) == reference::FEATURE_HASH[r]
            && s == reference::SCORES[r];
        mismatches += usize::from(!same);
        write!(stdout, "{name:<9}")?;
        for v in s {
            let p = f64::from(i32::from(v) + 128) / 256.0;
            write!(stdout, " {:>7}", fmt_fixed(p, 3))?;
        }
        writeln!(
            stdout,
            "   {:<8} {}",
            LABELS[argmax(&s)],
            if same { "yes" } else { "NO" }
        )?;
        for (k, row) in rows.iter().enumerate() {
            write!(csv, "{name},{k}")?;
            for v in row {
                write!(csv, ",{v}")?;
            }
            writeln!(csv)?;
        }
    }
    csv.flush()?;

    // One front end over silence, yes, noise, no, silence; the model on the
    // last 49 frames every 40 ms.
    let audio = load_stream(data_dir)?;
    fe.reset();
    let rows = features_of(&mut fe, &audio);
    let mut stream = BufWriter::new(File::create(out_dir.join(STREAM_CSV))?);
    writeln!(stream, "window,end_s,silence,unknown,yes,no")?;
    let mut windows = 0;
    let mut stream_mismatches = 0;
    for end in stream_window_ends(rows.len()) {
        let s = scores(&rows[end - FRAMES..], &mut arena);
        if reference::STREAM_SCORES.get(windows) != Some(&s) {
            stream_mismatches += 1;
        }
        let end_seconds = ((end - 1) * STRIDE + WINDOW) as f64 / 16000.0;
        writeln!(
            stream,
            "{windows},{},{},{},{},{}",
            fmt_fixed(end_seconds, 3),
            i32::from(s[0]) + 128,
            i32::from(s[1]) + 128,
            i32::from(s[2]) + 128,
            i32::from(s[3]) + 128
        )?;
        windows += 1;
    }
    stream.flush()?;
    let stream_same = rows.len() == reference::STREAM_FRAMES
        && windows == reference::STREAM_WINDOWS
        && stream_mismatches == 0;
    mismatches += usize::from(!stream_same);
    writeln!(
        stdout,
        "stream: {} frames, {windows} windows scored, {} TFLM",
        rows.len(),
        if stream_same {
            "every score matches"
        } else {
            "DIFFERS FROM"
        }
    )?;
    Ok(mismatches == 0)
}
