// Golden tests for the vibration fault example.
//
// The goldens in tests/golden/vibration_faults/ come from tinymind's C++
// `examples/vibration_faults`, built with its Makefile's release flags (see
// `scripts/compare-with-cpp.sh`, which rebuilds it and diffs every file): the
// default run over five fleets, and in fleet11/ the run on the first of them
// alone. The per-frame CSV (3.4 MB, the first fleet's in both runs) is pinned
// here by byte length, line count and 64-bit FNV-1a hash instead of being
// committed.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/vibration_faults_driver.rs"]
mod vibration_faults_driver;

use std::fs;

use common::assert_same;
use vibration_faults_driver::DEFAULT_FLEETS;

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn check(fleets: &[u32], golden_dir: &str) {
    let dir = std::env::temp_dir().join(format!(
        "tinymind-vibration-faults-golden-{}-{}",
        fleets.len(),
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let root = env!("CARGO_MANIFEST_DIR");
    let golden = |f: &str| {
        fs::read(format!(
            "{root}/tests/golden/vibration_faults/{golden_dir}{f}"
        ))
        .unwrap()
    };

    let mut stdout = Vec::new();
    vibration_faults_driver::run(&dir, fleets, &mut stdout).expect("vibration_faults failed");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    for f in [
        "vibration_faults_summary.csv",
        "vibration_faults_confusion.csv",
    ] {
        assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    }
    let data = fs::read(dir.join("vibration_faults.csv")).unwrap();
    let newlines = data.iter().filter(|&&b| b == b'\n').count();
    assert_eq!(
        (data.len(), newlines, fnv1a(&data)),
        (3_355_972, 29_953, 0x4b69_9b6d_9027_6075),
        "vibration_faults.csv length, lines, FNV-1a"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn one_fleet_matches_cpp_golden() {
    check(&DEFAULT_FLEETS[..1], "fleet11/");
}

/// The default run. About 15 s in release and over a minute in debug, so CI
/// runs it in release.
#[test]
#[ignore = "slow in debug: cargo test --release --features std --test vibration_faults_golden -- --ignored"]
fn five_fleets_match_cpp_golden() {
    check(&DEFAULT_FLEETS, "");
}
