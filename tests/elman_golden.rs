// Golden test for the elman_temporal_xor example.
//
// The goldens in tests/golden/elman/ come from tinymind's C++
// `examples/elman_temporal_xor`, built with its Makefile's release flags (see
// `scripts/compare-with-cpp.sh`, which rebuilds it and diffs both files).

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/elman_driver.rs"]
mod elman_driver;

use std::fs;

use common::assert_same;

#[test]
fn elman_temporal_xor_matches_cpp_golden() {
    let dir = std::env::temp_dir().join(format!("tinymind-elman-golden-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = env!("CARGO_MANIFEST_DIR");
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/elman/{f}")).unwrap();

    let mut stdout = Vec::new();
    elman_driver::run(&dir, &mut stdout).expect("elman example failed");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let csv = fs::read(dir.join("elman_temporal_xor.csv")).unwrap();
    assert_same(
        "elman_temporal_xor.csv",
        &csv,
        &golden("elman_temporal_xor.csv"),
    );

    let _ = fs::remove_dir_all(&dir);
}
