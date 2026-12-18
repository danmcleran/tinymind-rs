//! Port of tinymind (C++) `examples/tiny_generate_int8`: a decoder-only
//! nano language model in int8 that generates one token at a time. Each
//! step runs causal linear self-attention through `step`, so the whole
//! history is one fixed `E x E` state, whatever the sequence length. The
//! weights make it a "+1 counter"; the int8 greedy decode is compared with
//! the same model in float. The output is byte-identical to the C++
//! example's:
//!
//! - stdout: the float and int8 token streams per prompt and how many
//!   tokens agree (with `--golden`, the C++ example's golden dump instead)
//! - `tiny_generate_int8.csv`: every generated token, float against int8
//!
//! Run: `cargo run --release --features std --example tiny_generate_int8 --
//! [--golden] [output_dir]` (default `output`). Exits with status 1 if
//! fewer than 90% of the tokens agree, as the C++ example does.

use std::fs;
use std::io::{self, BufWriter};
use std::path::PathBuf;

#[path = "common/tiny_generate_driver.rs"]
mod tiny_generate_driver;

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
    let passed = tiny_generate_driver::run(&out_dir, golden, &mut stdout)?;
    drop(stdout);
    if !passed {
        std::process::exit(1);
    }
    Ok(())
}
