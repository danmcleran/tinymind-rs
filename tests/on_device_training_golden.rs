// Golden test for the int8_on_device_training example.
//
// The goldens in tests/golden/on_device_training/ come from tinymind's C++
// `examples/int8_on_device_training`, built with its Makefile's release flags
// plus -ffp-contract=off (see `scripts/compare-with-cpp.sh`, which rebuilds it,
// runs the whole experiment on both sides, about five million forward passes,
// and diffs every file). The experiment takes minutes even in release, so
// this test checks what it can in `cargo test`: the memory CSV, the shipped
// model's accuracies (stdout's first line and the summary's `none` rows),
// and six results rows recomputed from scratch, one per method, across both
// scenarios and every number of shots, each an f32 run and its q12.20 twin
// adapting on the same shots at the rate the golden row records. The
// generated models use the ONNX importer's arena option, which needs Rust
// 1.88: CI's MSRV job skips this test.

mod common;

// The example's program, run in-process (examples have no CARGO_BIN_EXE_*).
// The test runs parts of it, not the whole experiment.
#[allow(dead_code)]
#[path = "../examples/common/on_device_training_driver.rs"]
mod on_device_training_driver;

use std::path::Path;

use common::assert_same;

const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/golden/on_device_training"
);

fn golden(name: &str) -> String {
    std::fs::read_to_string(Path::new(GOLDEN).join(name)).expect("golden file")
}

/// The data, or None in a copy of the crate without it: the data files are
/// left out of the published crate (Cargo.toml `exclude`). A git checkout
/// must have them.
fn experiment() -> Option<on_device_training_driver::Experiment> {
    let root = env!("CARGO_MANIFEST_DIR");
    let data = Path::new(root).join("data");
    if !data.join("optdigits.tra").exists() {
        assert!(
            !Path::new(root).join(".git").exists(),
            "data/optdigits.tra is missing from the checkout"
        );
        eprintln!("skipping: data/optdigits.* not in this copy of the crate");
        return None;
    }
    let ex = on_device_training_driver::load_experiment(
        &data.join("optdigits.tra"),
        &data.join("optdigits.tes"),
    );
    Some(ex.expect("the optical digits data"))
}

#[test]
fn memory_csv_matches_cpp() {
    let golden = golden("int8_on_device_training_memory.csv");
    assert_same(
        "int8_on_device_training_memory.csv",
        on_device_training_driver::memory_csv().as_bytes(),
        golden.as_bytes(),
    );
}

#[test]
fn shipped_model_matches_cpp() {
    let Some(mut ex) = experiment() else {
        return;
    };
    let (line, rows) = ex.shipped();
    let stdout = golden("stdout.txt");
    assert_eq!(
        Some(line.as_str()),
        stdout.lines().next(),
        "stdout's first line"
    );
    let summary = golden("int8_on_device_training_summary.csv");
    let none: Vec<&str> = summary.lines().filter(|l| l.contains(",none,")).collect();
    assert_eq!(rows, none, "the summary's rows for method none");
}

#[test]
fn adapted_runs_match_cpp() {
    let results = golden("int8_on_device_training.csv");
    let Some(mut ex) = experiment() else {
        return;
    };
    // (scenario, method, shots, seed): every method, both scenarios, every
    // number of shots.
    let picks = [
        ("photometric", "head", 10, 1),
        ("moved", "bias", 1, 2),
        ("photometric", "bias_head", 2, 4),
        ("moved", "sparse", 5, 3),
        ("photometric", "last_two", 2, 7),
        ("moved", "all_bias_head", 2, 10),
    ];
    for (scenario_name, method, shots, seed) in picks {
        let prefix = format!("{scenario_name},{method},{shots},{seed},");
        let want = results
            .lines()
            .find(|l| l.starts_with(&prefix))
            .unwrap_or_else(|| panic!("no golden row {prefix}"));
        let rate: f32 = want.split(',').nth(4).unwrap().parse().unwrap();
        let scenario = usize::from(scenario_name == "moved");
        let got = ex
            .results_row(method, scenario, shots, seed, rate)
            .expect("a known method");
        assert_eq!(got, want, "results row {prefix}");
    }
}
