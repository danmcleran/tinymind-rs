// The gru_xor example against tinymind (C++)'s output: stdout, the error
// curve and the decision surface, byte for byte. The goldens in
// tests/golden/gru_xor/ come from the C++ example (scripts/compare-with-cpp.sh
// checks they are current).

mod common;

#[path = "../examples/common/gru_xor_driver.rs"]
mod gru_xor_driver;

use std::fs;

use common::assert_same;

#[test]
fn gru_xor_matches_cpp_golden() {
    let dir = std::env::temp_dir().join(format!("tinymind-gru-xor-golden-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = env!("CARGO_MANIFEST_DIR");
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/gru_xor/{f}")).unwrap();

    let mut stdout = Vec::new();
    gru_xor_driver::run(&dir, 0.5, 0.9, &mut stdout).expect("gru_xor example failed");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    for f in ["gru_xor_results.csv", "gru_xor_decision_surface.csv"] {
        assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    }

    let _ = fs::remove_dir_all(&dir);
}
