//! Port of tinymind (C++) `examples/tflite_fomo_digits_int8`: FOMO-style
//! object detection. Scenes of 32 x 32 pixels holding one to four UCI
//! optical digits (built from the 1,797 test digits with the generator the
//! example's train.py used) go through an int8 model trained in Keras and
//! converted by TFLiteConverter, which ends in a softmax over the 11 class
//! scores (background and ten digits) of every cell of an 8 x 8 grid. The
//! model runs from the Rust module `tools/import_tflite` generated from the
//! `.tflite` file that example commits (with `fomo=10`), in one 8,960-byte
//! activation arena, and the module's `FomoDecoder`
//! ([`tinymind::int8::QFomoDecoder`]) turns each grid into digit centroids.
//! Every scene's int8 outputs must hash to what TensorFlow Lite for
//! Microcontrollers computed, and the detections must count as the example's
//! train.py counted them on TFLite Micro's outputs. The program writes the
//! same files the C++ example writes, byte for byte:
//!
//! - stdout: scenes and digits, how many scenes' outputs equal TFLite
//!   Micro's, digits found and false detections at probability 0.5,
//!   precision, recall, F1, the mean centroid error, arena and weight sizes
//! - `tflite_fomo_digits_int8.csv`: per scene, every digit's true centre and
//!   every detection (class, centroid in pixels, cells, score, whether it
//!   matched a digit)
//! - `tflite_fomo_digits_int8_thresholds.csv`: precision and recall over
//!   score thresholds
//! - `tflite_fomo_digits_int8_scenes.csv`: the first 64 scenes' pixels
//!
//! With `--golden`, it prints the detections of the first 16 scenes instead,
//! as the C++ example's `--golden`. The C++ example's `--bench` (host
//! timings) is not ported.
//!
//! It exits with status 1 if anything differs from TFLite Micro, as the C++
//! example does.
//!
//! Run: `cargo run --release --example tflite_fomo_digits_int8 --
//! [--golden] [output_dir] [test_set]`. The default output dir is `output`;
//! the default test set is this repository's `data/optdigits.tes` (not in
//! the published crate; clone the repository to run this example). The
//! generated module uses an arena, which needs Rust 1.88.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

#[path = "common/tflite_fomo_digits_driver.rs"]
mod tflite_fomo_digits_driver;

fn main() -> io::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let golden = args.first().is_some_and(|a| a == "--golden");
    if golden {
        args.remove(0);
    }
    let mut args = args.into_iter();
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let test_set = args.next().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/data/optdigits.tes"))
    });

    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    let result = if golden {
        tflite_fomo_digits_driver::golden(&test_set, &mut stdout).map(|()| true)
    } else {
        fs::create_dir_all(&out_dir)?;
        tflite_fomo_digits_driver::run(&out_dir, &test_set, &mut stdout)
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
            eprintln!("tflite_fomo_digits_int8: {e}");
            std::process::exit(1);
        }
    }
}
