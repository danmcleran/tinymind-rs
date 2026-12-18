// Golden tests for the lstm_sinusoid and lstm_sinusoid_float examples.
//
// The goldens in tests/golden/sinusoid/ come from tinymind's C++
// `examples/lstm_sinusoid` and `examples/lstm_sinusoid_float`, built with
// their Makefiles' release flags (see `scripts/compare-with-cpp.sh`, which
// rebuilds both and diffs every file). `float_stdout.txt` is the float
// example's stdout.
// The examples' programs, run in-process (examples have no CARGO_BIN_EXE_*).

mod common;

#[allow(dead_code)]
#[path = "../examples/common/sinusoid_driver.rs"]
mod sinusoid_driver;

use std::fs;
use std::path::PathBuf;

use common::assert_same;

fn golden(f: &str) -> Vec<u8> {
    fs::read(format!(
        "{}/tests/golden/sinusoid/{f}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tinymind-{name}-golden-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn lstm_sinusoid_matches_cpp_golden() {
    let dir = scratch("sinusoid");
    let mut stdout = Vec::new();
    sinusoid_driver::run(&dir, &mut stdout).expect("lstm_sinusoid example failed");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let csv = "lstm_sinusoid.csv";
    assert_same(csv, &fs::read(dir.join(csv)).unwrap(), &golden(csv));
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "std")]
#[test]
fn lstm_sinusoid_float_matches_cpp_golden() {
    let dir = scratch("sinusoid-float");
    let mut stdout = Vec::new();
    sinusoid_driver::run_float(&dir, &mut stdout).expect("lstm_sinusoid_float example failed");
    assert_same("stdout", &stdout, &golden("float_stdout.txt"));
    let csv = "lstm_sinusoid_float.csv";
    assert_same(csv, &fs::read(dir.join(csv)).unwrap(), &golden(csv));
    let _ = fs::remove_dir_all(&dir);
}
