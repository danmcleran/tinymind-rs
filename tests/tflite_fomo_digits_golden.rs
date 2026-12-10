// Golden test for the tflite_fomo_digits_int8 example.
//
// The goldens in tests/golden/tflite_fomo_digits/ come from tinymind's C++
// `examples/tflite_fomo_digits_int8`, built with its Makefile's release flags
// (see `scripts/compare-with-cpp.sh`, which rebuilds it and diffs every
// file): its stdout, its `--golden` output and the threshold curve. The
// per-scene detections (103 KB) and the scenes' pixels (139 KB) are pinned
// here by byte length, line count and 64-bit FNV-1a hash instead of being
// committed. The example also checks every scene's outputs against TensorFlow
// Lite Micro's. The generated model uses an arena, which needs Rust 1.88:
// CI's MSRV job skips this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/tflite_fomo_digits_driver.rs"]
mod tflite_fomo_digits_driver;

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
fn tflite_fomo_digits_matches_cpp_golden() {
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
        "tinymind-tflite-fomo-digits-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/tflite_fomo_digits/{f}")).unwrap();

    let mut stdout = Vec::new();
    let same = tflite_fomo_digits_driver::run(&dir, &test_set, &mut stdout)
        .expect("tflite_fomo_digits_int8 failed");
    assert!(same, "outputs or detections differ from TFLite Micro's");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let f = "tflite_fomo_digits_int8_thresholds.csv";
    assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    let mut first16 = Vec::new();
    tflite_fomo_digits_driver::golden(&test_set, &mut first16).unwrap();
    assert_same("--golden", &first16, &golden("golden.txt"));
    for (f, len, lines, hash) in [
        (
            "tflite_fomo_digits_int8.csv",
            102_561,
            3032,
            0x66db_f839_bfc2_59bb,
        ),
        (
            "tflite_fomo_digits_int8_scenes.csv",
            139_055,
            65,
            0xd90b_e302_7a40_df8b,
        ),
    ] {
        let data = fs::read(dir.join(f)).unwrap();
        let newlines = data.iter().filter(|&&b| b == b'\n').count();
        assert_eq!((data.len(), newlines), (len, lines), "{f} length, lines");
        assert_eq!(fnv1a(&data), hash, "{f} FNV-1a");
    }
    let _ = fs::remove_dir_all(&dir);
}
