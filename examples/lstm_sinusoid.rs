//! Port of tinymind (C++) `examples/lstm_sinusoid`: an LSTM network
//! ([`LstmNetwork`]) learns to predict the next sample of a sinusoid in
//! Q16.16 with round-up multiplies ([`QValueRoundUp`]), then predicts a
//! held-out copy of the signal shifted by half a sample, one step ahead and
//! free-running on its own outputs. The output is byte-identical to the C++
//! example's:
//!
//! - stdout: the training error and the held-out RMS errors against a
//!   persistence baseline
//! - `lstm_sinusoid.csv`: the true signal and both predictions over two periods
//!
//! Run: `cargo run --release --example lstm_sinusoid -- [output_dir]`
//! (default `output`).
//!
//! [`LstmNetwork`]: tinymind::recurrent::LstmNetwork
//! [`QValueRoundUp`]: tinymind::QValueRoundUp

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

// The driver holds both sinusoid examples; this one uses `run`.
#[allow(dead_code)]
#[path = "common/sinusoid_driver.rs"]
mod sinusoid_driver;

fn main() -> io::Result<()> {
    let out_dir = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "output".into()));
    fs::create_dir_all(&out_dir)?;
    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    sinusoid_driver::run(&out_dir, &mut stdout)
}
