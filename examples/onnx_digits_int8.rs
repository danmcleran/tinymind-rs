//! Port of tinymind (C++) `examples/onnx_digits_int8`: a residual int8 CNN
//! reads the UCI optical digits (8x8 bitmaps, 1,797 test digits), run from
//! Rust modules that `tools/import_onnx` generated from the ONNX models that
//! example commits, in four variants: int8, every weight layer on packed int4
//! weights (fine-tuned with int4 quantization-aware training), every weight
//! layer on 3-bit palettized weights, and int16 activations with the int8
//! weights (16x8). Each model runs in one activation arena planned by
//! tinymind (C++)'s planner (1,024 bytes; 2,048 for 16x8). The int8 model
//! also runs bound at run time from a weight blob (`tinymind::int8::weight_blob`,
//! tinymind (C++)'s format): the blob of its own weights, then an update to the
//! QAT model's, of which a corrupted copy is refused. The program writes the
//! same files the C++ example writes, byte for byte:
//!
//! - stdout: accuracies, agreement with ONNX Runtime and the float model, the
//!   arena and weight sizes, the weight blob's size and outcomes, the logit
//!   error against float activations
//! - `onnx_digits_int8.csv`: per digit, the label, the models' classes, ONNX
//!   Runtime's and the float model's, and the pixels
//! - `onnx_digits_int8_logits.csv`: the int8 and 16x8 logits in real units
//!   next to the float-activation reference, first 256 digits
//! - `onnx_digits_int8_plan.csv`: the arena plan
//! - `onnx_digits_int8_summary.csv`: the figures above as CSV
//!
//! It also checks that the int8 model with its convolutions and depthwise
//! layer adapted at test time (`tinymind::int8::QTtaAdapter`, the importer's
//! `adapt=` option) gives the shipped model's logits on every digit until it
//! observes a frame. With `--drift` it instead measures that adaptive model
//! on the test digits read through a simulated sensor drift (each pixel
//! intensity x in [0, 1] read as gain * x + offset, for gains 1 to 0.4 and
//! offsets -0.10 to +0.30), with clean targets from 256 training digits and
//! 10 shuffled orders of the test set, and on a stream whose drift grows:
//!
//! - stdout: the shipped and adapted accuracies per drift
//! - `onnx_digits_int8_drift.csv`: per drift, the shipped accuracy and the
//!   adapted one (mean, deviation and worst over the orders; mean and
//!   deviation observing one frame in four)
//! - `onnx_digits_int8_drift_stream.csv`: per digit of the growing-drift
//!   stream, the drift and whether each model classified it correctly
//!
//! With `--uncertainty` it measures how well three uncertainty scores
//! (`tinymind::int8::uncertainty`: the largest softmax probability, the
//! logit margin, and `QTemporalUncertainty` over a stream with the layer
//! before the classifier as features) flag wrong predictions on a simulated
//! camera watching each test digit for six noisy frames, without drift,
//! with a fixed drift and with drift episodes, over five noise seeds; the
//! temporal score's combiner was fitted by `tools/uncertainty` on the
//! frames `--uncertainty-train` writes from the training digits:
//!
//! - stdout and `onnx_digits_int8_uncertainty.csv`: per drift and score, the
//!   accuracy, the AUROC for wrong frames (mean and deviation), the accuracy
//!   kept when abstaining on the least certain 10% and 20%, and how often a
//!   threshold set on clean training frames (alpha 0.1) abstains, with the
//!   accuracy of what it accepts
//! - `onnx_digits_int8_uncertainty_curve.csv`: accuracy against the fraction
//!   abstained, under drift episodes
//! - `onnx_digits_int8_uncertainty_train.csv` (`--uncertainty-train`): per
//!   training frame, whether it was wrong, the margin, the softmax, the
//!   features and the tracker's four scores
//!
//! Run: `cargo run --release --example onnx_digits_int8 --
//! [output_dir] [test_set] [blob_dir]`, `-- --drift [output_dir]
//! [train_set] [test_set]`, or `-- --uncertainty[-train] [output_dir]
//! [train_set] [test_set]`. The default output dir is `output`; the default
//! test set is this repository's `data/optdigits.tes`, the training set
//! `data/optdigits.tra`, and the blobs `data/digits_int8.bin` and
//! `data/digits_qat_int8.bin` (not in the published crate; clone the
//! repository to run this example). The generated modules use the
//! importer's arena option, which needs Rust 1.88.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

#[path = "common/onnx_digits_driver.rs"]
mod onnx_digits_driver;

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("--drift") {
        args.next();
        let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
        let data = |name: &str| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("data")
                .join(name)
        };
        let train_set = args
            .next()
            .map(PathBuf::from)
            .unwrap_or_else(|| data("optdigits.tra"));
        let test_set = args
            .next()
            .map(PathBuf::from)
            .unwrap_or_else(|| data("optdigits.tes"));
        fs::create_dir_all(&out_dir)?;
        let stdout = io::stdout();
        let mut stdout = BufWriter::new(stdout.lock());
        if let Err(e) = onnx_digits_driver::drift(&out_dir, &train_set, &test_set, &mut stdout) {
            eprintln!("onnx_digits_int8: {e}");
            std::process::exit(1);
        }
        return stdout.flush();
    }
    let study = args.peek().map(String::as_str);
    if study == Some("--uncertainty-train") || study == Some("--uncertainty") {
        let train_only = study == Some("--uncertainty-train");
        args.next();
        let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
        let data = |name: &str| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("data")
                .join(name)
        };
        let train_set = args
            .next()
            .map(PathBuf::from)
            .unwrap_or_else(|| data("optdigits.tra"));
        let test_set = args
            .next()
            .map(PathBuf::from)
            .unwrap_or_else(|| data("optdigits.tes"));
        fs::create_dir_all(&out_dir)?;
        let stdout = io::stdout();
        let mut stdout = BufWriter::new(stdout.lock());
        let result = if train_only {
            onnx_digits_driver::uncertainty_train(&out_dir, &train_set, &mut stdout)
        } else {
            onnx_digits_driver::uncertainty(&out_dir, &train_set, &test_set, &mut stdout)
        };
        if let Err(e) = result {
            eprintln!("onnx_digits_int8: {e}");
            std::process::exit(1);
        }
        return stdout.flush();
    }
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let test_set = args.next().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/data/optdigits.tes"))
    });
    let blob_dir = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/data")));
    fs::create_dir_all(&out_dir)?;

    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    if let Err(e) = onnx_digits_driver::run(&out_dir, &test_set, &blob_dir, &mut stdout) {
        eprintln!("onnx_digits_int8: {e}");
        std::process::exit(1);
    }
    stdout.flush()
}
