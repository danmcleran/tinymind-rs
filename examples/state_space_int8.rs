//! Port of tinymind (C++) `examples/state_space_int8`: a diagonal state-space
//! (linear-recurrent, S4-style) layer in int8 as a streaming filter over a
//! four-channel signal, in both forms, [`QStateSpace1D`] (time-invariant) and
//! [`QSelectiveStateSpace1D`] (input-gated). Each runs once as `forward` over
//! the whole sequence and once `step` by `step`, which must agree byte for
//! byte; its state is four `i32`s whatever the sequence length. The output is
//! byte-identical to the C++ example's:
//!
//! - stdout: whether `step` matched `forward` and the int8 error against the
//!   float layers (with `--golden`, the C++ example's golden dump instead)
//! - `state_space_int8.csv`: channel 0 of the time-invariant layer over time,
//!   float against int8
//!
//! Run: `cargo run --release --features std --example state_space_int8 --
//! [--golden] [output_dir]` (default `output`). Exits with status 1 if the
//! check fails, as the C++ example does.
//!
//! [`QStateSpace1D`]: tinymind::int8::QStateSpace1D
//! [`QSelectiveStateSpace1D`]: tinymind::int8::QSelectiveStateSpace1D

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/state_space_driver.rs"]
mod state_space_driver;

fn main() -> io::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let golden = args.first().is_some_and(|a| a == "--golden");
    if golden {
        args.remove(0);
    }
    let out_dir = PathBuf::from(args.first().map_or("output", String::as_str));
    fs::create_dir_all(&out_dir)?;
    let stdout = io::stdout();
    let mut stdout = BufWriter::new(stdout.lock());
    let passed = state_space_driver::run(&out_dir, golden, &mut stdout)?;
    drop(stdout);
    if !passed {
        std::process::exit(1);
    }
    Ok(())
}
