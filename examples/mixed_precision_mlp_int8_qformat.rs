//! Port of tinymind (C++) `examples/mixed_precision_mlp_int8_qformat`: a
//! three-layer MLP in mixed precision. An int8 [`QDense`] layer with ReLU
//! feeds a Q8.8 dense layer through the integer bridge from the int8 affine
//! grid to the Q format ([`affine_to_qvalue_int`]), whose output goes back
//! to int8 through the reverse bridge ([`qvalue_to_affine_int`]) into an
//! int8 [`QDense`] classifier. Both bridges are integer only; their
//! parameters are built on the host from the calibrated grids. The output is
//! byte-identical to the C++ example's:
//!
//! - stdout: the worst error of the int8 logits against the float model
//!   (with `--golden`, the C++ example's golden dump instead)
//! - `mixed_precision_mlp_int8_qformat.csv`: sample 0's logits, float
//!   against int8
//!
//! Run: `cargo run --release --features std --example
//! mixed_precision_mlp_int8_qformat -- [--golden] [output_dir]` (default
//! `output`). Exits with status 1 if the check fails, as the C++ example
//! does.
//!
//! [`QDense`]: tinymind::int8::QDense
//! [`affine_to_qvalue_int`]: tinymind::int8::bridge::affine_to_qvalue_int
//! [`qvalue_to_affine_int`]: tinymind::int8::bridge::qvalue_to_affine_int

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/mixed_precision_driver.rs"]
mod mixed_precision_driver;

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
    let passed = mixed_precision_driver::run(&out_dir, golden, &mut stdout)?;
    drop(stdout);
    if !passed {
        std::process::exit(1);
    }
    Ok(())
}
