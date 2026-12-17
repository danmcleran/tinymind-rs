// Golden test for the int8 state-space example.
//
// The goldens in tests/golden/state_space/ come from tinymind's C++
// `examples/state_space_int8`, built with its Makefile's release flags plus
// `-ffp-contract=off` (see `scripts/compare-with-cpp.sh`, which rebuilds it
// and diffs every file).

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/state_space_driver.rs"]
mod state_space_driver;

use std::fs;

use common::assert_same;

#[test]
fn state_space_matches_cpp_golden() {
    let dir = std::env::temp_dir().join(format!(
        "tinymind-state-space-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = env!("CARGO_MANIFEST_DIR");
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/state_space/{f}")).unwrap();

    let mut stdout = Vec::new();
    assert!(state_space_driver::run(&dir, false, &mut stdout).expect("state-space example failed"));
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let csv = fs::read(dir.join("state_space_int8.csv")).unwrap();
    assert_same(
        "state_space_int8.csv",
        &csv,
        &golden("state_space_int8.csv"),
    );

    let mut report = Vec::new();
    assert!(state_space_driver::run(&dir, true, &mut report).expect("state-space example failed"));
    assert_same("golden report", &report, &golden("state_space_int8.golden"));
    let _ = fs::remove_dir_all(&dir);
}
