//! Port of tinymind (C++) `examples/elman_vowels`: which of nine speakers said
//! a vowel, from the UCI Japanese Vowels recordings (7 to 29 frames of 12
//! coefficients each). An Elman network ([`ElmanNetwork`]) is trained in `f64`,
//! and its weights are then converted to Q16.16 and Q8.8 and run by the
//! inference-only network ([`InferenceElman`]) a microcontroller would hold in
//! flash. The output is byte-identical to the C++ example's, but for the C++'s
//! fourth network, in Q4.4, which this crate cannot store:
//!
//! - stdout: the training error, and each format's accuracy and weight bytes
//! - `vowels_loss.csv`: the training error of every epoch
//! - `vowels_accuracy.csv`: one row per format
//! - `vowels_confusion.csv`: the Q8.8 network's confusion matrix
//!
//! Run: `cargo run --release --features std --example elman_vowels --
//! [output_dir] [data_dir]` (default `output` and `data`; `data_dir` holds
//! `ae.train` and `ae.test`).
//!
//! [`ElmanNetwork`]: tinymind::recurrent::ElmanNetwork
//! [`InferenceElman`]: tinymind::recurrent::InferenceElman

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/vowels_driver.rs"]
mod vowels_driver;

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let data_dir = args.next().map_or_else(
        || PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/data")),
        PathBuf::from,
    );
    fs::create_dir_all(&out_dir)?;
    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    vowels_driver::run(&out_dir, &data_dir, &mut stdout)
}
