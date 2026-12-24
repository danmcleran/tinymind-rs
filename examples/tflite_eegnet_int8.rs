//! EEGNet on motor imagery EEG: port of tinymind (C++)
//! `examples/tflite_eegnet_int8`. EEGNet is a small convolutional network for
//! brain signals. This one reads 2 seconds of EEG from 38 electrodes and says
//! which of four things the person was doing: imagining moving the left fist,
//! the right fist or both feet, or resting. It was trained in Keras on
//! recordings of 105 people, converted to int8 TensorFlow Lite models by
//! TFLiteConverter, and the modules it runs from were generated from those
//! `.tflite` files by `tools/import_tflite/tinymind_import_tflite.py`
//! (`tools/import_tflite/example_eegnet.py`).
//!
//! There are two models of the same trained network. The published one filters
//! each electrode in time and then combines the electrodes; the other combines
//! them first, which is the same function in float and needs a tenth of the
//! activation memory (3,424 bytes, not 34,240). EEGNet uses the ELU
//! activation, which the converter leaves in float; the importer makes each
//! one a 256-entry int8 table with the same results.
//!
//! The program runs both on 20 trials, and every output must equal the one
//! TensorFlow Lite for Microcontrollers computed: it exits with status 1 if one
//! does not. 20 trials are too few to measure accuracy; `--test-set` does that
//! on a file tinymind (C++)'s `train.py` writes, which is not in either
//! repository. On the committed models' 1,764 test trials, from people the
//! network was not trained on, about three answers in five are right (guessing
//! gives one in four). This is a benchmark task from the research literature,
//! not a usable brain-computer interface and not a medical device.
//!
//! Output files, the same as the C++ example's: every trial's class and scores
//! (`tflite_eegnet_int8.csv`), the agreement and the memory
//! (`tflite_eegnet_int8_summary.csv`), and with `--test-set` the confusion
//! matrix (`tflite_eegnet_int8_test_set.csv`).
//!
//! Run: `cargo run --release --example tflite_eegnet_int8 -- [--golden | --test-set FILE] [out_dir] [trials]`
//! (defaults: `output` and the `data/eeg_trials.bin` in this repository; with
//! `--golden` the int8 outputs are printed instead and nothing is written).
//! The trials contain information from the EEG Motor Movement/Imagery Dataset
//! v1.0.0 (<https://doi.org/10.13026/C28G6P>), which is made available under
//! the ODC Attribution License (they are not part of the published crate; clone
//! the repository to run this example). The generated modules use an arena,
//! which needs Rust 1.88.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

#[path = "common/tflite_eegnet_driver.rs"]
mod tflite_eegnet_driver;

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    let golden = args.next_if(|a| a == "--golden").is_some();
    let test_set = if args.next_if(|a| a == "--test-set").is_some() {
        Some(PathBuf::from(args.next().unwrap_or_else(|| {
            eprintln!("tflite_eegnet_int8: --test-set needs a file");
            std::process::exit(2);
        })))
    } else {
        None
    };
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let trials = args.next().map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("data/eeg_trials.bin"),
        PathBuf::from,
    );

    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    let result = if golden {
        tflite_eegnet_driver::golden(&trials, &mut stdout).map(|()| 0)
    } else {
        fs::create_dir_all(&out_dir)?;
        match test_set {
            Some(records) => tflite_eegnet_driver::test_set(&records, &out_dir, &mut stdout),
            None => tflite_eegnet_driver::run(&out_dir, &trials, &mut stdout),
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
            eprintln!("tflite_eegnet_int8: {e}");
            std::process::exit(1);
        }
    }
}
