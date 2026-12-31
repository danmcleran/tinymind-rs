//! The `float_to_int8` example: its report, its CSV file and the module it writes are
//! the committed ones, and that module, compiled, computes what the CSV says.
//!
//! There is no tinymind (C++) counterpart, so these files are this crate's own output:
//! a regression check. The network uses additions, multiplications and one division
//! only, so they are the same on every platform.
#![cfg(feature = "std")]

use std::fs;
use std::path::{Path, PathBuf};
use tinymind::int8::Quantization;

use tinymind::int8::calibration::{dequantize, quantize};

#[allow(dead_code)] // its `main`
#[path = "../examples/float_to_int8.rs"]
mod example;
#[path = "../examples/common/float_to_int8_model.rs"]
mod model;

/// The directory of the digit images, or `None` in a copy of the published crate, which
/// leaves them out (`exclude` in Cargo.toml). A git checkout must have them.
fn data() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("data");
    if data.join("optdigits.tra").exists() {
        return Some(data);
    }
    assert!(
        !root.join(".git").exists(),
        "data/optdigits.tra is missing from the checkout"
    );
    eprintln!("skipping: data/optdigits.* not in this copy of the crate");
    None
}

#[test]
fn output_is_the_committed_one() {
    let Some(data) = data() else { return };
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("float_to_int8");
    fs::create_dir_all(&out).unwrap();
    let mut stdout = Vec::new();
    example::run(&out, &data, &mut stdout).unwrap();
    assert_eq!(
        String::from_utf8(stdout).unwrap(),
        include_str!("golden/float_to_int8/stdout.txt")
    );
    let written = |name: &str| fs::read_to_string(out.join(name)).unwrap();
    assert!(written("model.rs") == include_str!("../examples/common/float_to_int8_model.rs"));
    assert!(written("float_to_int8.csv") == include_str!("golden/float_to_int8/float_to_int8.csv"));
}

#[test]
fn the_written_module_runs() {
    let Some(data) = data() else { return };
    let images = fs::read_to_string(data.join("optdigits.tes")).unwrap();
    let report = include_str!("golden/float_to_int8/float_to_int8.csv");
    let mut tested = 0;
    for (image, row) in images.lines().zip(report.lines().skip(1)) {
        let mut values = image.split(',').map(|v| v.parse::<f32>().unwrap());
        let input: model::Input = std::array::from_fn(|_| {
            let brightness = values.next().unwrap() / 16.0;
            quantize(
                brightness,
                Quantization::new(model::INPUT_SCALE, i32::from(model::INPUT_ZERO_POINT)),
                -128..=127,
            )
        });
        let output = model::forward(&input);
        let row: Vec<&str> = row.split(',').collect();
        let (digit, read): (usize, usize) = (row[0].parse().unwrap(), row[2].parse().unwrap());
        assert!(output[..read].iter().all(|&v| v < output[read]));
        assert!(output.iter().all(|&v| v <= output[read]));
        let zero_point = i32::from(model::OUTPUT_ZERO_POINT);
        let real = dequantize(
            output[digit],
            Quantization::new(model::OUTPUT_SCALE, zero_point),
        );
        assert_eq!(format!("{real:.4}"), row[4]);
        tested += 1;
    }
    assert_eq!(tested, 1797);
}
