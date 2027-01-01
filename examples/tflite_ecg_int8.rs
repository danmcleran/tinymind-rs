//! Heartbeat classes from an ECG: port of tinymind (C++)
//! `examples/tflite_ecg_int8`. A network with 720 bytes of weights sorts every
//! heartbeat into one of three classes: N (normal, and also bundle branch
//! block), S (early, started above the ventricles) or V (started in the
//! ventricles). It was trained in Keras on recordings of 21 people, converted
//! to an int8 TensorFlow Lite model by TFLiteConverter, and the module it runs
//! from was generated from that `.tflite` file by
//! `tools/import_tflite/tinymind_import_tflite.py`
//! (`tools/import_tflite/example_ecg.py`).
//!
//! A heartbeat is 165 int8 values: for each of 80 samples around it, how much
//! it differs from the person's usual heartbeat and the signal itself, then
//! five values about the time between the last heartbeats. The model slices the
//! two kinds apart, and joins them again before its last layer.
//!
//! The program runs it on 60 heartbeats, and every output must equal the one
//! TensorFlow Lite for Microcontrollers computed: it exits with status 1 if one
//! does not. The 60 hold as many heartbeats of each class, so they do not show
//! how good the network is; `--test-set` does that on a file tinymind (C++)'s
//! `train.py` writes, which is not in either repository. On those 49,650
//! heartbeats of 22 people the network was not trained on, it finds 88.7% of V,
//! but only 18.0% of S: its S output should not be used. This is an example of
//! running a small model on a microcontroller. It is not a medical device.
//!
//! Output files, the same as the C++ example's: every heartbeat's class and
//! scores (`tflite_ecg_int8.csv`), the agreement and the memory
//! (`tflite_ecg_int8_summary.csv`), the samples (`tflite_ecg_int8_signals.csv`),
//! and with `--test-set` the confusion matrix (`tflite_ecg_int8_test_set.csv`).
//!
//! Run: `cargo run --release --example tflite_ecg_int8 -- [--golden | --test-set FILE] [out_dir] [beats]`
//! (defaults: `output` and the `data/ecg_beats.bin` in this repository; with
//! `--golden` the int8 outputs are printed instead and nothing is written).
//! The heartbeats contain information from the MIT-BIH Arrhythmia Database
//! v1.0.0 (<https://doi.org/10.13026/C2F305>), which is made available under
//! the ODC Attribution License (they are not part of the published crate; clone
//! the repository to run this example). The generated module uses an arena,
//! which needs Rust 1.88.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

#[path = "common/tflite_ecg_driver.rs"]
mod tflite_ecg_driver;

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    let golden = args.next_if(|a| a == "--golden").is_some();
    let test_set = if args.next_if(|a| a == "--test-set").is_some() {
        Some(PathBuf::from(args.next().unwrap_or_else(|| {
            eprintln!("tflite_ecg_int8: --test-set needs a file");
            std::process::exit(2);
        })))
    } else {
        None
    };
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let beats = args.next().map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("data/ecg_beats.bin"),
        PathBuf::from,
    );

    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    let result = if golden {
        tflite_ecg_driver::golden(&beats, &mut stdout).map(|()| 0)
    } else {
        fs::create_dir_all(&out_dir)?;
        match test_set {
            Some(records) => tflite_ecg_driver::test_set(&records, &out_dir, &mut stdout),
            None => tflite_ecg_driver::run(&out_dir, &beats, &mut stdout),
        }
    };
    match result {
        Ok(differing) => {
            stdout.flush()?;
            // The generated models must compute exactly what TFLite Micro computes.
            if differing != 0 {
                std::process::exit(1);
            }
            Ok(())
        }
        Err(e) => {
            eprintln!("tflite_ecg_int8: {e}");
            std::process::exit(1);
        }
    }
}
