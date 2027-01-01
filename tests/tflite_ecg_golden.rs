// Golden test for the tflite_ecg_int8 example.
//
// The goldens in tests/golden/tflite_ecg/ come from tinymind's C++
// `examples/tflite_ecg_int8`, built with its Makefile's release flags (see
// `scripts/compare-with-cpp.sh`, which rebuilds it and diffs every file): its
// stdout, its `--golden` output, its CSV files, and what `--test-set` prints
// and writes for a file made of the 60 committed heartbeats. The example also
// checks every output against TensorFlow Lite Micro's. The generated model
// uses an arena, which needs Rust 1.88: CI's MSRV job skips this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/tflite_ecg_driver.rs"]
mod tflite_ecg_driver;

use std::fs;
use std::path::Path;

use common::assert_same;
use tflite_ecg_driver::reference;

/// The records of a `--test-set` file, as tinymind's train.py writes them, for
/// the committed heartbeats: input, class, TFLite Micro's outputs.
fn records(beats: &[u8]) -> Vec<u8> {
    let mut file = Vec::new();
    for (b, beat) in beats.chunks_exact(reference::INPUTS).enumerate() {
        let outputs = b * reference::CLASSES..(b + 1) * reference::CLASSES;
        file.extend_from_slice(beat);
        file.push(reference::LABEL[b]);
        file.extend(reference::TFLM[outputs].iter().map(|&q| q as u8));
    }
    file
}

#[test]
fn tflite_ecg_matches_cpp_golden() {
    let root = env!("CARGO_MANIFEST_DIR");
    let beats = Path::new(root).join("data/ecg_beats.bin");
    // The heartbeats are left out of the published crate (Cargo.toml
    // `exclude`), so a test run from the crate's tarball has nothing to read. A
    // git checkout must have them.
    if !beats.exists() {
        assert!(
            !Path::new(root).join(".git").exists(),
            "data/ecg_beats.bin is missing from the checkout"
        );
        eprintln!("skipping: the heartbeats are not in this copy of the crate");
        return;
    }
    let dir =
        std::env::temp_dir().join(format!("tinymind-tflite-ecg-golden-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/tflite_ecg/{f}")).unwrap();

    let mut stdout = Vec::new();
    let differing =
        tflite_ecg_driver::run(&dir, &beats, &mut stdout).expect("tflite_ecg_int8 failed");
    assert_eq!(differing, 0, "outputs differ from TFLite Micro's");
    assert_same("stdout", &stdout, &golden("stdout.txt"));

    let mut outputs = Vec::new();
    tflite_ecg_driver::golden(&beats, &mut outputs).unwrap();
    assert_same("--golden", &outputs, &golden("golden.txt"));

    let test_set = dir.join("test_set.bin");
    fs::write(&test_set, records(&fs::read(&beats).unwrap())).unwrap();
    let mut stdout = Vec::new();
    let differing = tflite_ecg_driver::test_set(&test_set, &dir, &mut stdout).unwrap();
    assert_eq!(
        differing, 0,
        "--test-set: outputs differ from TFLite Micro's"
    );
    assert_same("--test-set", &stdout, &golden("test_set.txt"));

    for f in [
        "tflite_ecg_int8.csv",
        "tflite_ecg_int8_summary.csv",
        "tflite_ecg_int8_signals.csv",
        "tflite_ecg_int8_test_set.csv",
    ] {
        assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    }
    let _ = fs::remove_dir_all(&dir);
}
