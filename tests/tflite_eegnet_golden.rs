// Golden test for the tflite_eegnet_int8 example.
//
// The goldens in tests/golden/tflite_eegnet/ come from tinymind's C++
// `examples/tflite_eegnet_int8`, built with its Makefile's release flags (see
// `scripts/compare-with-cpp.sh`, which rebuilds it and diffs every file): its
// stdout, its `--golden` output, its CSV files, and what `--test-set` prints
// and writes for a file made of the 20 committed trials. The example also
// checks every output against TensorFlow Lite Micro's. The generated models
// use an arena, which needs Rust 1.88: CI's MSRV job skips this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/tflite_eegnet_driver.rs"]
mod tflite_eegnet_driver;

use std::fs;
use std::path::Path;

use common::assert_same;
use tflite_eegnet_driver::{INPUT_SIZE, reference};

/// The records of a `--test-set` file, as tinymind's train.py writes them,
/// for the committed trials: input, class, TFLite Micro's outputs for both
/// layer orders.
fn records(trials: &[u8]) -> Vec<u8> {
    let bytes = |outputs: &[i8]| outputs.iter().map(|&q| q as u8).collect::<Vec<u8>>();
    let mut file = Vec::new();
    for (t, trial) in trials.chunks_exact(INPUT_SIZE).enumerate() {
        let outputs = t * reference::CLASSES..(t + 1) * reference::CLASSES;
        file.extend_from_slice(trial);
        file.push(reference::LABEL[t]);
        file.extend(bytes(&reference::TFLM_PUBLISHED[outputs.clone()]));
        file.extend(bytes(&reference::TFLM_SWAPPED[outputs]));
    }
    file
}

#[test]
fn tflite_eegnet_matches_cpp_golden() {
    let root = env!("CARGO_MANIFEST_DIR");
    let trials = Path::new(root).join("data/eeg_trials.bin");
    // The trials are left out of the published crate (Cargo.toml `exclude`),
    // so a test run from the crate's tarball has nothing to read. A git
    // checkout must have them.
    if !trials.exists() {
        assert!(
            !Path::new(root).join(".git").exists(),
            "data/eeg_trials.bin is missing from the checkout"
        );
        eprintln!("skipping: the EEG trials are not in this copy of the crate");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "tinymind-tflite-eegnet-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/tflite_eegnet/{f}")).unwrap();

    let mut stdout = Vec::new();
    let differing =
        tflite_eegnet_driver::run(&dir, &trials, &mut stdout).expect("tflite_eegnet_int8 failed");
    assert_eq!(differing, 0, "outputs differ from TFLite Micro's");
    assert_same("stdout", &stdout, &golden("stdout.txt"));

    let mut outputs = Vec::new();
    tflite_eegnet_driver::golden(&trials, &mut outputs).unwrap();
    assert_same("--golden", &outputs, &golden("golden.txt"));

    let test_set = dir.join("test_set.bin");
    fs::write(&test_set, records(&fs::read(&trials).unwrap())).unwrap();
    let mut stdout = Vec::new();
    let differing = tflite_eegnet_driver::test_set(&test_set, &dir, &mut stdout).unwrap();
    assert_eq!(
        differing, 0,
        "--test-set: outputs differ from TFLite Micro's"
    );
    assert_same("--test-set", &stdout, &golden("test_set.txt"));

    for f in [
        "tflite_eegnet_int8.csv",
        "tflite_eegnet_int8_summary.csv",
        "tflite_eegnet_int8_test_set.csv",
    ] {
        assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    }
    let _ = fs::remove_dir_all(&dir);
}
