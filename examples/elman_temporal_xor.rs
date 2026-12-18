//! Port of tinymind (C++) `examples/elman_temporal_xor`: an Elman network
//! ([`ElmanNetwork`]) and a feed-forward network of the same shape learn
//! temporal XOR, where each target is the current input bit XOR the previous
//! one. Only the Elman network can remember the previous bit, so it learns the
//! task and the feed-forward network stays at chance. Both are trained in
//! Q16.16 with round-up multiplies ([`QValueRoundUp`]). The output is
//! byte-identical to the C++ example's:
//!
//! - stdout: the held-out accuracy of each network
//! - `elman_temporal_xor.csv`: both networks' first 48 held-out predictions
//!
//! Run: `cargo run --release --example elman_temporal_xor -- [output_dir]`
//! (default `output`).
//!
//! [`ElmanNetwork`]: tinymind::recurrent::ElmanNetwork
//! [`QValueRoundUp`]: tinymind::QValueRoundUp

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/elman_driver.rs"]
mod elman_driver;

fn main() -> io::Result<()> {
    let out_dir = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "output".into()));
    fs::create_dir_all(&out_dir)?;
    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    elman_driver::run(&out_dir, &mut stdout)
}
