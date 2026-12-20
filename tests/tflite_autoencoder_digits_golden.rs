// Golden test for the tflite_autoencoder_digits_int8 example.
//
// The goldens in tests/golden/tflite_autoencoder_digits/ come from tinymind's
// C++ `examples/tflite_autoencoder_digits_int8`, built with its Makefile's
// release flags (see `scripts/compare-with-cpp.sh`, which rebuilds it and
// diffs every file): its stdout, its `--golden` output and the summary CSV.
// The scores of every image (95 KB), the shown images and the stream are
// pinned here by byte length, line count and 64-bit FNV-1a hash instead of
// being committed. The example also checks every image's outputs against
// TensorFlow Lite Micro's. The generated model uses an arena, which needs
// Rust 1.88: CI's MSRV job skips this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/tflite_autoencoder_digits_driver.rs"]
mod tflite_autoencoder_digits_driver;

use std::fs;
use std::path::Path;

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
fn tflite_autoencoder_digits_matches_cpp_golden() {
    let root = env!("CARGO_MANIFEST_DIR");
    let train_set = Path::new(root).join("data/optdigits.tra");
    let test_set = Path::new(root).join("data/optdigits.tes");
    // The digits are left out of the published crate (Cargo.toml `exclude`),
    // so a test run from the crate's tarball has nothing to read. A git
    // checkout must have them.
    if !(train_set.exists() && test_set.exists()) {
        assert!(
            !Path::new(root).join(".git").exists(),
            "data/optdigits.tra or data/optdigits.tes is missing from the checkout"
        );
        eprintln!("skipping: the digits are not in this copy of the crate");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "tinymind-tflite-autoencoder-digits-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden =
        |f: &str| fs::read(format!("{root}/tests/golden/tflite_autoencoder_digits/{f}")).unwrap();

    let mut stdout = Vec::new();
    let same = tflite_autoencoder_digits_driver::run(&dir, &train_set, &test_set, &mut stdout)
        .expect("tflite_autoencoder_digits_int8 failed");
    assert!(same, "outputs or scores differ from TFLite Micro's");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let f = "tflite_autoencoder_digits_int8.csv";
    assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    let mut first16 = Vec::new();
    tflite_autoencoder_digits_driver::golden(&test_set, &mut first16).unwrap();
    assert_same("--golden", &first16, &golden("golden.txt"));
    for (f, len, lines, hash) in [
        (
            "tflite_autoencoder_digits_int8_scores.csv",
            95_483,
            4501,
            0x60e6_e736_77d3_526e,
        ),
        (
            "tflite_autoencoder_digits_int8_images.csv",
            24_158,
            51,
            0x184a_1114_cd60_25a6,
        ),
        (
            "tflite_autoencoder_digits_int8_stream.csv",
            18_542,
            601,
            0x4f61_8c5c_7be9_59db,
        ),
    ] {
        let data = fs::read(dir.join(f)).unwrap();
        let newlines = data.iter().filter(|&&b| b == b'\n').count();
        assert_eq!((data.len(), newlines), (len, lines), "{f} length, lines");
        assert_eq!(fnv1a(&data), hash, "{f} FNV-1a");
    }
    let _ = fs::remove_dir_all(&dir);
}
