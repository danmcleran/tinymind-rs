// Golden tests for the six int8 transformer examples.
//
// The goldens in tests/golden/<example>/ come from tinymind's C++ examples of
// the same names, built with their Makefiles' release flags plus
// `-ffp-contract=off` (see `scripts/compare-with-cpp.sh`, which rebuilds them
// and diffs every file). Each example writes its report to stdout, the first
// sample (float against int8) to a CSV and, with `--golden`, its int8 outputs.

// Each driver includes examples/common/transformer_parts.rs as its own
// module, as it does in its example binary.
#![allow(clippy::duplicate_mod)]

mod common;

// The examples' programs, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/seq2seq_driver.rs"]
mod seq2seq_driver;
#[path = "../examples/common/tiny_generate_driver.rs"]
mod tiny_generate_driver;
#[path = "../examples/common/transformer_encoder_driver.rs"]
mod transformer_encoder_driver;
#[path = "../examples/common/transformer_stack_driver.rs"]
mod transformer_stack_driver;

use std::fs;
use std::io;
use std::path::Path;

use common::assert_same;

/// Run `run(out_dir, golden, out)` both ways and compare stdout, the CSV and
/// the golden dump with the C++ example's.
fn check(name: &str, run: impl Fn(&Path, bool, &mut Vec<u8>) -> io::Result<bool>) {
    let dir = std::env::temp_dir().join(format!("tinymind-{name}-golden-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = env!("CARGO_MANIFEST_DIR");
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/{name}/{f}")).unwrap();

    let mut stdout = Vec::new();
    assert!(
        run(&dir, false, &mut stdout).expect("example failed"),
        "{name} failed its check"
    );
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let csv = format!("{name}.csv");
    assert_same(&csv, &fs::read(dir.join(&csv)).unwrap(), &golden(&csv));

    let mut report = Vec::new();
    assert!(run(&dir, true, &mut report).expect("example failed"));
    assert_same("golden report", &report, &golden(&format!("{name}.golden")));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn transformer_encoder_matches_cpp_golden() {
    check("transformer_encoder_int8", |d, g, o| {
        transformer_encoder_driver::run(d, g, o)
    });
}

#[test]
fn transformer_encoder_stack_matches_cpp_golden() {
    use transformer_stack_driver::{Attention, run};
    check("transformer_encoder_stack_int8", |d, g, o| {
        run(Attention::Linear, d, g, o)
    });
}

#[test]
fn transformer_encoder_stack_softmax_matches_cpp_golden() {
    use transformer_stack_driver::{Attention, run};
    check("transformer_encoder_stack_softmax_int8", |d, g, o| {
        run(Attention::Softmax, d, g, o)
    });
}

#[test]
fn seq2seq_matches_cpp_golden() {
    use seq2seq_driver::{Attention, run};
    check("seq2seq_int8", |d, g, o| run(Attention::Linear, d, g, o));
}

#[test]
fn seq2seq_softmax_matches_cpp_golden() {
    use seq2seq_driver::{Attention, run};
    check("seq2seq_softmax_int8", |d, g, o| {
        run(Attention::Softmax, d, g, o)
    });
}

#[test]
fn tiny_generate_matches_cpp_golden() {
    check("tiny_generate_int8", |d, g, o| {
        tiny_generate_driver::run(d, g, o)
    });
}
