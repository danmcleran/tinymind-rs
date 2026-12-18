//! Port of tinymind (C++) `examples/transformer_encoder_int8`: one int8
//! transformer encoder block (layer norm, linear attention, residual add,
//! layer norm, a ReLU feed-forward network, residual add) against the same
//! block in float. Every activation tensor is calibrated on eight synthetic
//! inputs. The output is byte-identical to the C++ example's:
//!
//! - stdout: each tensor's range and grid, and the int8 error against the
//!   float block (with `--golden`, the C++ example's golden dump instead)
//! - `transformer_encoder_int8.csv`: the first input's output, float
//!   against dequantized int8
//!
//! Run: `cargo run --release --features std --example
//! transformer_encoder_int8 -- [--golden] [output_dir]` (default `output`).
//! Exits with status 1 if the check fails, as the C++ example does.

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/transformer_encoder_driver.rs"]
mod transformer_encoder_driver;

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
    let passed = transformer_encoder_driver::run(&out_dir, golden, &mut stdout)?;
    drop(stdout);
    if !passed {
        std::process::exit(1);
    }
    Ok(())
}
