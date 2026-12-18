//! Port of tinymind (C++) `examples/transformer_encoder_stack_softmax_int8`: token ids through an int8
//! embedding table and a sinusoidal positional encoding, then two int8
//! transformer encoder blocks with softmax attention, against the same
//! stack in float. Every activation tensor is calibrated on eight synthetic
//! token sequences. The output is byte-identical to the C++ example's:
//!
//! - stdout: the grids and the int8 error against the float stack (with
//!   `--golden`, the C++ example's golden dump instead)
//! - `transformer_encoder_stack_softmax_int8.csv`: the first sequence's output, float against dequantized int8
//!
//! Run: `cargo run --release --features std --example
//! transformer_encoder_stack_softmax_int8 -- [--golden] [output_dir]` (default `output`).
//! Exits with status 1 if the check fails, as the C++ example does.

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/transformer_stack_driver.rs"]
mod transformer_stack_driver;

use transformer_stack_driver::Attention;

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
    let passed = transformer_stack_driver::run(Attention::Softmax, &out_dir, golden, &mut stdout)?;
    drop(stdout);
    if !passed {
        std::process::exit(1);
    }
    Ok(())
}
