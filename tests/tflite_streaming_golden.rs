// Golden test for the tflite_streaming_int8 example.
//
// The goldens in tests/golden/tflite_streaming/ come from tinymind's C++
// `examples/tflite_streaming_int8`, built with its Makefile's release flags
// (see `scripts/compare-with-cpp.sh`, which rebuilds it and diffs every file).
// The per-frame results (54 KB) are pinned here by byte length, line count
// and 64-bit FNV-1a hash instead of being committed. The example also checks
// every output of `step` and `forward` against TensorFlow Lite Micro's. The
// generated models use an arena, which needs Rust 1.88: CI's MSRV job skips
// this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
#[path = "../examples/common/tflite_streaming_driver.rs"]
mod tflite_streaming_driver;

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
fn tflite_streaming_matches_cpp_golden() {
    let root = env!("CARGO_MANIFEST_DIR");
    let dir = std::env::temp_dir().join(format!(
        "tinymind-tflite-streaming-golden-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let golden = |f: &str| fs::read(format!("{root}/tests/golden/tflite_streaming/{f}")).unwrap();

    let mut stdout = Vec::new();
    let differing =
        tflite_streaming_driver::run(&dir, &mut stdout).expect("tflite_streaming_int8 failed");
    assert_eq!(differing, 0, "outputs that differ from TFLite Micro's");
    assert_same("stdout", &stdout, &golden("stdout.txt"));
    let f = "tflite_streaming_int8_summary.csv";
    assert_same(f, &fs::read(dir.join(f)).unwrap(), &golden(f));
    let data = fs::read(dir.join("tflite_streaming_int8.csv")).unwrap();
    let newlines = data.iter().filter(|&&b| b == b'\n').count();
    assert_eq!(
        (data.len(), newlines),
        (54_076, 800),
        "tflite_streaming_int8.csv length, lines"
    );
    assert_eq!(
        fnv1a(&data),
        0x0597_50dd_0840_d601,
        "tflite_streaming_int8.csv FNV-1a"
    );
    let _ = fs::remove_dir_all(&dir);
}
