//! Port of tinymind (C++) `examples/tflite_digits_int8`: a residual int8 CNN,
//! trained in Keras and converted to an int8 TensorFlow Lite model by
//! TFLiteConverter, reads the UCI optical digits (8x8 bitmaps, 1,797 test
//! digits). It runs from the Rust module that `tools/import_tflite` generated
//! from the `.tflite` file that example commits, in one activation arena
//! planned by tinymind (C++)'s planner (1,536 bytes), and every output is
//! checked against the one TensorFlow Lite for Microcontrollers computed for
//! the same digit. The program writes the same files the C++ example writes,
//! byte for byte:
//!
//! - stdout: accuracies (this model, TFLite Micro's, the float Keras
//!   model's), how many outputs differ from TFLite Micro's, the arena and
//!   weight sizes
//! - `tflite_digits_int8.csv`: per digit, the label, the classes this model,
//!   TFLite Micro and Keras give, whether all 10 outputs equal TFLite Micro's,
//!   the confidence, and the pixels
//! - `tflite_digits_int8_plan.csv`: the arena plan
//! - `tflite_digits_int8_summary.csv`: the figures above as CSV
//!
//! It exits with status 1 if any output differs from TFLite Micro's, as the
//! C++ example does.
//!
//! The outputs it compares with are those of a TFLite Micro that rounds twice.
//! Compiled with `RUSTFLAGS="--cfg tinymind_single_rounding"`, the example rounds
//! once and compares with those of one that does too: 568 of the 17,970 differ.
//!
//! Run: `cargo run --release --example tflite_digits_int8 --
//! [output_dir] [test_set]`. The default output dir is `output`; the default
//! test set is this repository's `data/optdigits.tes` (not in the published
//! crate; clone the repository to run this example). The generated module
//! uses an arena, which needs Rust 1.88.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

#[path = "common/tflite_digits_driver.rs"]
mod tflite_digits_driver;

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let test_set = args.next().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/data/optdigits.tes"))
    });
    fs::create_dir_all(&out_dir)?;

    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    match tflite_digits_driver::run(&out_dir, &test_set, &mut stdout) {
        Ok(differing) => {
            stdout.flush()?;
            // The generated model must compute exactly what TFLite Micro computes.
            if differing != 0 {
                std::process::exit(1);
            }
            Ok(())
        }
        Err(e) => {
            eprintln!("tflite_digits_int8: {e}");
            std::process::exit(1);
        }
    }
}
