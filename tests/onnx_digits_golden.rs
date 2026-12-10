// Golden test for the onnx_digits_int8 example.
//
// The goldens in tests/golden/onnx_digits/ come from tinymind's C++
// `examples/onnx_digits_int8`, built with its Makefile's release flags plus
// -ffp-contract=off (see `scripts/compare-with-cpp.sh`, which rebuilds it and
// diffs every file). The per-digit results (291 KB) and logits (96 KB) are
// pinned here by byte length, line count and 64-bit FNV-1a hash instead of
// being committed. The generated models use the ONNX importer's arena
// option, which needs Rust 1.88: CI's MSRV job skips this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/onnx_digits_driver.rs"]
mod onnx_digits_driver;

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
fn onnx_digits_matches_cpp_golden() {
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
        "tinymind-onnx-digits-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/onnx_digits/{f}")).unwrap();

    let mut stdout = Vec::new();
    let blob_dir = std::path::Path::new(root).join("data");
    onnx_digits_driver::run(&dir, &test_set, &blob_dir, &mut stdout)
        .expect("onnx_digits_int8 failed");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    for f in ["onnx_digits_int8_plan.csv", "onnx_digits_int8_summary.csv"] {
        assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    }
    for (f, len, lines, hash) in [
        ("onnx_digits_int8.csv", 294_481, 1798, 0x2133_37dc_f9d7_b4d1),
        (
            "onnx_digits_int8_logits.csv",
            96_259,
            2561,
            0x8a7e_1fd9_0d36_9c77,
        ),
    ] {
        let data = fs::read(dir.join(f)).unwrap();
        let newlines = data.iter().filter(|&&b| b == b'\n').count();
        assert_eq!((data.len(), newlines), (len, lines), "{f} length, lines");
        assert_eq!(fnv1a(&data), hash, "{f} FNV-1a");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// The drift study (`--drift`, tinymind (C++) #358): the adaptive model on the
/// test digits through 20 drifted sensors (10 stream orders each) and a
/// growing drift. About 15 s in release and 8 minutes in debug, so it is
/// ignored by default; CI runs it with `cargo test --release --test
/// onnx_digits_golden -- --ignored`.
#[test]
#[ignore = "slow in debug; run with --release -- --ignored"]
fn onnx_digits_drift_matches_cpp_golden() {
    let root = env!("CARGO_MANIFEST_DIR");
    let data = std::path::Path::new(root).join("data");
    let (train_set, test_set) = (data.join("optdigits.tra"), data.join("optdigits.tes"));
    if !test_set.exists() || !train_set.exists() {
        assert!(
            !std::path::Path::new(root).join(".git").exists(),
            "data/optdigits.tra or .tes is missing from the checkout"
        );
        eprintln!("skipping: the optical digits are not in this copy of the crate");
        return;
    }
    let dir =
        std::env::temp_dir().join(format!("tinymind-onnx-digits-drift-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/onnx_digits/{f}")).unwrap();

    let mut stdout = Vec::new();
    onnx_digits_driver::drift(&dir, &train_set, &test_set, &mut stdout)
        .expect("onnx_digits_int8 --drift failed");
    assert_same("drift stdout", &stdout, &golden("drift_stdout.txt"));
    let f = "onnx_digits_int8_drift.csv";
    assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    let f = "onnx_digits_int8_drift_stream.csv";
    let data = fs::read(dir.join(f)).unwrap();
    let newlines = data.iter().filter(|&&b| b == b'\n').count();
    assert_eq!((data.len(), newlines), (43_822, 1798), "{f} length, lines");
    assert_eq!(fnv1a(&data), 0x28e4_6afa_13bf_722e, "{f} FNV-1a");
    let _ = fs::remove_dir_all(&dir);
}

/// The uncertainty study (`--uncertainty-train`, `--uncertainty`, tinymind
/// (C++) #369): the training frames for the combiner's fitter (pinned by
/// length, lines and hash: 28 MB) and the three scores on a simulated camera
/// stream of the test digits. About 3 s in release, so ignored by default
/// with the drift study; CI runs both.
#[test]
#[ignore = "slow in debug; run with --release -- --ignored"]
fn onnx_digits_uncertainty_matches_cpp_golden() {
    let root = env!("CARGO_MANIFEST_DIR");
    let data = std::path::Path::new(root).join("data");
    let (train_set, test_set) = (data.join("optdigits.tra"), data.join("optdigits.tes"));
    if !test_set.exists() || !train_set.exists() {
        assert!(
            !std::path::Path::new(root).join(".git").exists(),
            "data/optdigits.tra or .tes is missing from the checkout"
        );
        eprintln!("skipping: the optical digits are not in this copy of the crate");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "tinymind-onnx-digits-uncertainty-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/onnx_digits/{f}")).unwrap();

    let mut stdout = Vec::new();
    onnx_digits_driver::uncertainty_train(&dir, &train_set, &mut stdout)
        .expect("onnx_digits_int8 --uncertainty-train failed");
    assert_same(
        "uncertainty-train stdout",
        &stdout,
        &golden("uncertainty_train_stdout.txt"),
    );
    let f = "onnx_digits_int8_uncertainty_train.csv";
    let data = fs::read(dir.join(f)).unwrap();
    let newlines = data.iter().filter(|&&b| b == b'\n').count();
    assert_eq!(
        (data.len(), newlines),
        (28_709_798, 22_938),
        "{f} length, lines"
    );
    assert_eq!(fnv1a(&data), 0xc509_8e70_fd02_0185, "{f} FNV-1a");

    let mut stdout = Vec::new();
    onnx_digits_driver::uncertainty(&dir, &train_set, &test_set, &mut stdout)
        .expect("onnx_digits_int8 --uncertainty failed");
    assert_same(
        "uncertainty stdout",
        &stdout,
        &golden("uncertainty_stdout.txt"),
    );
    for f in [
        "onnx_digits_int8_uncertainty.csv",
        "onnx_digits_int8_uncertainty_curve.csv",
    ] {
        assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    }
    let _ = fs::remove_dir_all(&dir);
}
