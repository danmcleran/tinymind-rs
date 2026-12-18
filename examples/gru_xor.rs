//! Port of tinymind (C++) `examples/gru_xor`: a GRU network
//! ([`GruNetwork`]) learns XOR, its state cleared before every sample, in
//! Q16.16 with round-up multiplies ([`QValueRoundUp`]). The output is
//! byte-identical to the C++ example's:
//!
//! - stdout: the final four-case error and each case's prediction
//! - `gru_xor_results.csv`: the four-case mean absolute error every 500 steps
//! - `gru_xor_decision_surface.csv`: the output over a 41 x 41 grid on [0, 1]^2
//!
//! Run: `cargo run --release --example gru_xor -- [output_dir] [learning
//! rate] [momentum]` (defaults `output`, 0.5 and 0.9, as the C++).
//!
//! [`GruNetwork`]: tinymind::recurrent::GruNetwork
//! [`QValueRoundUp`]: tinymind::QValueRoundUp

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/gru_xor_driver.rs"]
mod gru_xor_driver;

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "output".into()));
    let rate =
        |arg: Option<String>, default: f64| arg.map_or(default, |a| a.parse().expect("a number"));
    let lr = rate(args.next(), 0.5);
    let momentum = rate(args.next(), 0.9);
    fs::create_dir_all(&out_dir)?;
    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    gru_xor_driver::run(&out_dir, lr, momentum, &mut stdout)
}
