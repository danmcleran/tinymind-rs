// Golden test for the tflite_mobilenet_v3_int8 example.
//
// The goldens in tests/golden/tflite_mobilenet_v3/ come from tinymind's C++
// `examples/tflite_mobilenet_v3_int8`, built with its Makefile's release flags
// (see `scripts/compare-with-cpp.sh`, which rebuilds it and diffs every
// file). The gates file holds what the generated model's hook saw. The
// per-digit results (33 KB) are pinned here by byte length, line count and
// 64-bit FNV-1a hash instead of being committed. The example also checks
// every output against TensorFlow Lite Micro's. The generated model uses an
// arena, which needs Rust 1.88: CI's MSRV job skips this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/tflite_mobilenet_v3_driver.rs"]
mod tflite_mobilenet_v3_driver;

use std::fs;

use common::assert_same;

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[test]
fn tflite_mobilenet_v3_matches_cpp_golden() {
    let root = env!("CARGO_MANIFEST_DIR");
    let test_set = std::path::Path::new(root).join("data/optdigits.tes");
    // The test set is left out of the published crate (Cargo.toml `exclude`),
    // so a test run from the crate's tarball has nothing to read. A git
    // checkout must have it.
    if !test_set.exists() {
        assert!(
            !std::path::Path::new(root).join(".git").exists(),
            "data/optdigits.tes is missing from the checkout"
        );
        eprintln!("skipping: data/optdigits.tes not in this copy of the crate");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "tinymind-tflite-mobilenet-v3-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden =
        |f: &str| fs::read(format!("{root}/tests/golden/tflite_mobilenet_v3/{f}")).unwrap();

    let mut stdout = Vec::new();
    let differing = tflite_mobilenet_v3_driver::run(&dir, &test_set, &mut stdout)
        .expect("tflite_mobilenet_v3_int8 failed");
    assert_eq!(differing, 0, "outputs that differ from TFLite Micro's");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    for f in [
        "tflite_mobilenet_v3_int8_gates.csv",
        "tflite_mobilenet_v3_int8_summary.csv",
    ] {
        assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    }
    let data = fs::read(dir.join("tflite_mobilenet_v3_int8.csv")).unwrap();
    let newlines = data.iter().filter(|&&b| b == b'\n').count();
    assert_eq!(
        (data.len(), newlines),
        (33_089, 1798),
        "tflite_mobilenet_v3_int8.csv length, lines"
    );
    assert_eq!(
        fnv1a(&data),
        0x0795_6a15_f674_2a51,
        "tflite_mobilenet_v3_int8.csv FNV-1a"
    );
    let _ = fs::remove_dir_all(&dir);
}
