//! Port of tinymind (C++) `examples/seq2seq_softmax_int8`: an int8 encoder-decoder
//! transformer. Source tokens go through an encoder block into a memory;
//! target tokens through a decoder block with softmax causal
//! self-attention and cross-attention to the memory. The self-attention
//! also decodes one token at a time, which must reproduce the full-sequence
//! pass byte for byte. The output is byte-identical to the C++ example's:
//!
//! - stdout: the grids, the incremental-decode check and the int8 error
//!   against the float model (with `--golden`, the C++ example's golden
//!   dump instead)
//! - `seq2seq_softmax_int8.csv`: the first pair's decoder output, float against dequantized
//!   int8
//!
//! Run: `cargo run --release --features std --example
//! seq2seq_softmax_int8 -- [--golden] [output_dir]` (default `output`).
//! Exits with status 1 if a check fails, as the C++ example does.

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/seq2seq_driver.rs"]
mod seq2seq_driver;

use seq2seq_driver::Attention;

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
    let passed = seq2seq_driver::run(Attention::Softmax, &out_dir, golden, &mut stdout)?;
    drop(stdout);
    if !passed {
        std::process::exit(1);
    }
    Ok(())
}
