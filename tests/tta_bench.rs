// The test-time adaptation workload of tinymind (C++)'s on-board benchmark
// (benchmarks/tier1_onboard, #357) on the host: calibrating the adaptive
// digits model on gen_tables.cpp's 8 clean digits must give its targets
// (`kTtaTargets`, the C++ struct's int64 words), and adapting to their
// drifted copies must give its output hash (`HASH_TTA`).
// tests/golden/features/tables.h is gen_tables.cpp's output, unchanged
// (scripts/compare-with-cpp.sh rebuilds it); bench/src/tta.rs runs the same
// workload on the boards. The model module needs Rust 1.88 (arena views).

#[path = "../examples/common/onnx_digits_adapt_model.rs"]
mod model;
#[path = "../examples/common/onnx_digits_reference.rs"]
mod reference;
#[path = "sweeps/tta_bench.rs"]
mod tta_bench;

use tta_bench::*;

/// The values of `static const <type> <name>[..] = {...};` in the golden
/// (nested braces flattened), without C++ integer suffixes.
fn array(header: &str, name: &str) -> Vec<i64> {
    let line = header
        .lines()
        .find(|l| l.contains(&format!(" {name}[")))
        .unwrap_or_else(|| panic!("{name} not in the golden"));
    let body = &line[line.find('{').unwrap()..line.rfind('}').unwrap()];
    body.split(',')
        .map(|v| {
            v.trim_matches(['{', '}', ' '])
                .trim_end_matches(['L', 'U', 'u'])
        })
        .map(|v| v.parse().unwrap())
        .collect()
}

fn hash(header: &str, name: &str) -> u32 {
    let line = header
        .lines()
        .find(|l| l.starts_with(&format!("#define {name} ")))
        .unwrap_or_else(|| panic!("{name} not in the golden"));
    let v = line.rsplit(' ').next().unwrap();
    u32::from_str_radix(v.trim_start_matches("0x").trim_end_matches('u'), 16).unwrap()
}

#[test]
fn tta_targets_and_hash_match_cpp() {
    let header = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/features/tables.h"
    ))
    .unwrap();
    let pixels: Vec<u8> = array(&header, "kDigitPixels")
        .into_iter()
        .map(|v| u8::try_from(v).unwrap())
        .collect();
    let pixels: [[u8; 64]; FRAMES] =
        core::array::from_fn(|s| pixels[s * 64..(s + 1) * 64].try_into().unwrap());

    let mut arena = [0i8; model::ARENA_BYTES];
    let mut calib = model::Calibration::new();
    let targets = calibrate_digits(&pixels, &mut arena, &mut calib);
    assert_eq!(
        target_words(&targets).to_vec(),
        array(&header, "kTtaTargets"),
        "targets"
    );
    let words: [i64; 80] = array(&header, "kTtaTargets").try_into().unwrap();
    assert_eq!(
        targets_from_words(&words),
        targets,
        "targets from the words"
    );

    let mut adapt = model::init_adaptation(&targets, MOMENTUM_SHIFT);
    let h = hash_digits_adapted(&pixels, &mut arena, &mut adapt);
    assert_eq!(h, hash(&header, "HASH_TTA"), "adapted outputs");
}
