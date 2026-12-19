// Golden test for the mixed-precision example.
//
// The goldens in tests/golden/mixed_precision/ come from tinymind's C++
// `examples/mixed_precision_mlp_int8_qformat`, built with its Makefile's release flags plus
// `-ffp-contract=off` (see `scripts/compare-with-cpp.sh`, which rebuilds it
// and diffs every file).

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/mixed_precision_driver.rs"]
mod mixed_precision_driver;

use std::fs;

use common::assert_same;

#[test]
fn mixed_precision_matches_cpp_golden() {
    let dir = std::env::temp_dir().join(format!(
        "tinymind-mixed-precision-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = env!("CARGO_MANIFEST_DIR");
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/mixed_precision/{f}")).unwrap();

    let mut stdout = Vec::new();
    assert!(
        mixed_precision_driver::run(&dir, false, &mut stdout)
            .expect("mixed-precision example failed")
    );
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let csv = fs::read(dir.join("mixed_precision_mlp_int8_qformat.csv")).unwrap();
    assert_same(
        "mixed_precision_mlp_int8_qformat.csv",
        &csv,
        &golden("mixed_precision_mlp_int8_qformat.csv"),
    );

    let mut report = Vec::new();
    assert!(
        mixed_precision_driver::run(&dir, true, &mut report)
            .expect("mixed-precision example failed")
    );
    assert_same(
        "golden report",
        &report,
        &golden("mixed_precision_mlp_int8_qformat.golden"),
    );
    let _ = fs::remove_dir_all(&dir);
}
