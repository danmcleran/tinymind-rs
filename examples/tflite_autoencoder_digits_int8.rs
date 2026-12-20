//! Anomaly detection with an int8 autoencoder: port of tinymind (C++)
//! `examples/tflite_autoencoder_digits_int8`. The model has learned to copy
//! the UCI optical digits 0 to 4 through a layer of eight values; how badly
//! it copies an image is that image's anomaly score
//! ([`tinymind::int8::QReconstructionError`], the module's
//! `model_reconstruction_error`). It was trained in Keras, converted to an
//! int8 TensorFlow Lite model by TFLiteConverter, and the module it runs from
//! was generated from that `.tflite` file by
//! `tools/import_tflite/tinymind_import_tflite.py` with `reconstruction=True`
//! (`tools/import_tflite/example_autoencoder.py`).
//!
//! The anomalies are the digits 5 to 9, which the model has never seen, and
//! normal digits with two columns lost, a patch inverted or noise on every
//! pixel. The alarm threshold comes from held-out normal digits
//! ([`tinymind::int8::uncertainty::QScoreHistogram`]), and the full and the
//! diagonal Gaussian anomaly scores, fitted to the same digits, are the
//! baselines: they are better at the pixel noise, the autoencoder at the
//! rest. Every output of all 4,500 images must hash to what TensorFlow Lite
//! for Microcontrollers gave; the program exits with status 1 if one does not.
//!
//! Output files, the same as the C++ example's: the area under the ROC curve
//! and the share flagged, per detector and set
//! (`tflite_autoencoder_digits_int8.csv`), every image's score (`_scores`),
//! some images with the model's copies (`_images`), and the alarm rate over a
//! stream whose middle third is unseen digits (`_stream`).
//!
//! Run: `cargo run --release --features std --example tflite_autoencoder_digits_int8 -- [--golden] [out_dir] [train set] [test set]`
//! (defaults: `output`, the `data/optdigits.tra` and `data/optdigits.tes` in
//! this repository; with `--golden` the reconstruction errors of the first 16
//! images per set are printed instead and nothing is written). The digits are
//! UCI Optical Recognition of Handwritten Digits, E. Alpaydin and C. Kaynak,
//! CC BY 4.0 (not part of the published crate; clone the repository to run
//! this example). The generated module uses an arena, which needs Rust 1.88.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

#[path = "common/tflite_autoencoder_digits_driver.rs"]
mod tflite_autoencoder_digits_driver;

fn main() -> io::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let golden = args.first().is_some_and(|a| a == "--golden");
    if golden {
        args.remove(0);
    }
    let mut args = args.into_iter();
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let mut data = |default: &str| {
        args.next()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(default))
    };
    let train_set = data("data/optdigits.tra");
    let test_set = data("data/optdigits.tes");

    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    let result = if golden {
        tflite_autoencoder_digits_driver::golden(&test_set, &mut stdout).map(|()| true)
    } else {
        fs::create_dir_all(&out_dir)?;
        tflite_autoencoder_digits_driver::run(&out_dir, &train_set, &test_set, &mut stdout)
    };
    match result {
        Ok(same) => {
            stdout.flush()?;
            // The generated model must compute exactly what TFLite Micro computes.
            if !same {
                std::process::exit(1);
            }
            Ok(())
        }
        Err(e) => {
            eprintln!("tflite_autoencoder_digits_int8: {e}");
            std::process::exit(1);
        }
    }
}
