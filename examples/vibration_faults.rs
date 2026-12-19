//! Port of tinymind (C++) `examples/vibration_faults`: which fault a machine
//! has, on machines the classifier was not trained on. Integer sensor
//! features ([`QBandEnergies`], [`QTimeStats`]) are compared with log-mel
//! front ends of 32 and 8 bands ([`QLogMelSpectrogram`]), each feeding the
//! same classifier, an int8 map and one host-fitted [`QGaussianAnomaly`] per
//! condition, with the features as computed and less the machine's own
//! baseline. Its output is byte-identical to the C++ example's:
//!
//! - stdout: recall on normal running and on each fault by severity, and the
//!   balanced accuracy, of every feature set
//! - `vibration_faults.csv`: the first fleet's test frames, with every
//!   classifier's prediction
//! - `vibration_faults_summary.csv`: recall by fleet, condition and severity
//! - `vibration_faults_confusion.csv`: the confusion matrices
//!
//! Run: `cargo run --release --features std --example vibration_faults --
//! [output_dir] [fleet seed]` (default `output` and the C++ example's five
//! fleets, about 15 s; a seed runs that fleet alone, as the C++ example's only
//! argument does).
//!
//! [`QBandEnergies`]: tinymind::int8::QBandEnergies
//! [`QTimeStats`]: tinymind::int8::QTimeStats
//! [`QLogMelSpectrogram`]: tinymind::int8::QLogMelSpectrogram
//! [`QGaussianAnomaly`]: tinymind::int8::QGaussianAnomaly

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/vibration_faults_driver.rs"]
mod vibration_faults_driver;

fn main() -> io::Result<()> {
    let out_dir = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "output".into()));
    let fleets: Vec<u32> = match std::env::args().nth(2) {
        Some(s) => vec![s.parse().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("bad fleet seed: {s}"))
        })?],
        None => vibration_faults_driver::DEFAULT_FLEETS.to_vec(),
    };
    fs::create_dir_all(&out_dir)?;
    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    vibration_faults_driver::run(&out_dir, &fleets, &mut stdout)
}
