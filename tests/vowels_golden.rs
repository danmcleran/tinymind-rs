// Golden test for the elman_vowels example.
//
// The goldens in tests/golden/vowels/ come from tinymind's C++
// `examples/elman_vowels`, built with its Makefile's release flags (see
// `scripts/compare-with-cpp.sh`, which rebuilds it and diffs every file), less
// the lines of its Q4.4 network, which this crate cannot store.
#![cfg(feature = "std")]

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/vowels_driver.rs"]
mod vowels_driver;

use std::fs;
use std::path::Path;

use common::assert_same;

#[test]
fn elman_vowels_matches_cpp_golden() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("data");
    // The data files are left out of the published crate (Cargo.toml
    // `exclude`), so a test run from the crate's tarball has nothing to read.
    // A git checkout must have them.
    if !data.join("ae.train").exists() {
        assert!(
            !root.join(".git").exists(),
            "data/ae.train is missing from the checkout"
        );
        eprintln!("skipping: data/ae.* not in this copy of the crate");
        return;
    }

    let dir = std::env::temp_dir().join(format!("tinymind-vowels-golden-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden = |f: &str| fs::read(root.join("tests/golden/vowels").join(f)).unwrap();

    let mut stdout = Vec::new();
    vowels_driver::run(&dir, &data, &mut stdout).expect("elman_vowels failed");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    for f in [
        "vowels_loss.csv",
        "vowels_accuracy.csv",
        "vowels_confusion.csv",
    ] {
        assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    }
    let _ = fs::remove_dir_all(&dir);
}
