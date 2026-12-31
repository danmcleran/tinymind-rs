//! Port of tinymind (C++) `examples/lstm_sinusoid_float`: the same LSTM
//! network ([`LstmNetwork`]) trained on a sinusoid twice, in Q16.16 with
//! round-up multiplies and in `f64`, then evaluated one step ahead and
//! free-running, to show what fixed point costs. The output is
//! byte-identical to the C++ example's:
//!
//! - stdout: the RMS error of each network in each mode
//! - `lstm_sinusoid_float.csv`: the true signal and the four predictions over
//!   two periods
//!
//! Run: `cargo run --release --features std --example lstm_sinusoid_float -- [output_dir]`
//! (default `output`).
//!
//! [`LstmNetwork`]: tinymind::recurrent::LstmNetwork

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

// The driver holds both sinusoid examples; this one uses `run_float`.
#[allow(dead_code)]
#[path = "common/sinusoid_driver.rs"]
mod sinusoid_driver;

fn main() -> io::Result<()> {
    let out_dir = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "output".into()));
    fs::create_dir_all(&out_dir)?;
    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    sinusoid_driver::run_float(&out_dir, &mut stdout)
}
