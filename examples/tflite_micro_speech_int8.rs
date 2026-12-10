//! Port of tinymind (C++) `examples/tflite_micro_speech_int8`: TensorFlow
//! Lite for Microcontrollers' micro_speech keyword spotter. The audio front
//! end ([`tinymind::int8::microfrontend::QMicroFrontend`], its tables
//! imported by `tools/import_tflite/tinymind_import_frontend.py` from TFLite
//! Micro's audio preprocessor model) turns each 30 ms frame of 16 kHz audio
//! into 40 int8 features, every 20 ms, and the keyword model (the Rust module
//! `tools/import_tflite` generated from `micro_speech_quantized.tflite`, in one
//! 4,004-byte activation arena) scores 49 frames, one second, as silence,
//! unknown, "yes" or "no".
//!
//! Every feature and every score must equal what TFLite Micro computes: the
//! four recordings TFLite Micro's test uses, each through a fresh front end,
//! and a five-second stream of silence, "yes", noise, "no" and silence through
//! one front end whose noise estimate runs on, scored every 40 ms. The
//! program writes the same files the C++ example writes, byte for byte:
//!
//! - stdout: per recording the four scores as probabilities, the winning
//!   label and whether the features and scores equal TFLite Micro's; then the
//!   stream's frames and windows
//! - `tflite_micro_speech_int8_features.csv`: every recording's 49 rows of
//!   40 features
//! - `tflite_micro_speech_int8_stream.csv`: the scores of every window of the
//!   stream
//!
//! With `--golden`, it prints the stream's int8 scores instead, as the C++
//! example's `--golden`. The C++ example's `--bench` (host timings) is not
//! ported.
//!
//! It exits with status 1 if anything differs from TFLite Micro, as the C++
//! example does.
//!
//! Run: `cargo run --release --example tflite_micro_speech_int8 --
//! [--golden] [output_dir] [data_dir]`. The default output dir is `output`;
//! the recordings (`yes_1000ms.wav`, `no_1000ms.wav`, `silence_1000ms.wav`,
//! `noise_1000ms.wav`) are read from this repository's `data/` by default
//! (not in the published crate; clone the repository to run this example).
//! The generated model module uses an arena, which needs Rust 1.88.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

#[path = "common/tflite_micro_speech_driver.rs"]
mod tflite_micro_speech_driver;

fn main() -> io::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let golden = args.first().is_some_and(|a| a == "--golden");
    if golden {
        args.remove(0);
    }
    let mut args = args.into_iter();
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let data_dir = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/data")));

    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    let result = if golden {
        tflite_micro_speech_driver::golden(&data_dir, &mut stdout).map(|()| true)
    } else {
        fs::create_dir_all(&out_dir)?;
        tflite_micro_speech_driver::run(&out_dir, &data_dir, &mut stdout)
    };
    match result {
        Ok(same) => {
            stdout.flush()?;
            // Every feature and score must be what TFLite Micro computes.
            if !same {
                std::process::exit(1);
            }
            Ok(())
        }
        Err(e) => {
            eprintln!("tflite_micro_speech_int8: {e}");
            std::process::exit(1);
        }
    }
}
