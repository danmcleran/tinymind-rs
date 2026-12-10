// Golden test for the tflite_micro_speech_int8 example.
//
// The goldens in tests/golden/tflite_micro_speech/ come from tinymind's C++
// `examples/tflite_micro_speech_int8`, built with its Makefile's release
// flags (see `scripts/compare-with-cpp.sh`, which rebuilds it and diffs every
// file): its stdout, its `--golden` output and the stream's scores. The
// recordings' features (34 KB) are pinned here by byte length, line count and
// 64-bit FNV-1a hash instead of being committed. The example also checks
// every feature and score against TensorFlow Lite Micro's. The generated
// model uses an arena, which needs Rust 1.88: CI's MSRV job skips this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/tflite_micro_speech_driver.rs"]
mod tflite_micro_speech_driver;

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
fn tflite_micro_speech_matches_cpp_golden() {
    let root = env!("CARGO_MANIFEST_DIR");
    let data_dir = std::path::Path::new(root).join("data");
    // The recordings are left out of the published crate (Cargo.toml
    // `exclude`), so a test run from the crate's tarball has nothing to read.
    // A git checkout must have them.
    if !data_dir.join("yes_1000ms.wav").exists() {
        assert!(
            !std::path::Path::new(root).join(".git").exists(),
            "data/yes_1000ms.wav is missing from the checkout"
        );
        eprintln!("skipping: the micro_speech recordings are not in this copy of the crate");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "tinymind-tflite-micro-speech-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden =
        |f: &str| fs::read(format!("{root}/tests/golden/tflite_micro_speech/{f}")).unwrap();

    let mut stdout = Vec::new();
    let same = tflite_micro_speech_driver::run(&dir, &data_dir, &mut stdout)
        .expect("tflite_micro_speech_int8 failed");
    assert!(same, "features or scores differ from TFLite Micro's");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let f = "tflite_micro_speech_int8_stream.csv";
    assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    let mut scores = Vec::new();
    tflite_micro_speech_driver::golden(&data_dir, &mut scores).unwrap();
    assert_same("--golden", &scores, &golden("golden.txt"));
    let f = "tflite_micro_speech_int8_features.csv";
    let data = fs::read(dir.join(f)).unwrap();
    let newlines = data.iter().filter(|&&b| b == b'\n').count();
    assert_eq!((data.len(), newlines), (34_297, 197), "{f} length, lines");
    assert_eq!(fnv1a(&data), 0xf7da_fa01_32de_97d0, "{f} FNV-1a");
    let _ = fs::remove_dir_all(&dir);
}
