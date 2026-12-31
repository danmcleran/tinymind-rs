// The int8 elementwise addition and its calibration against tinymind (C++)'s
// QAdd and buildQAddParams. tests/golden/add/stdout.txt is the output of
// scripts/cpp/add_sweep.cpp, which draws the same scales and parameters from
// the same generator, in the same order, and runs the C++ layer;
// scripts/compare-with-cpp.sh rebuilds it and checks the golden is current.
// See that program for what the cases cover.

// The calibration functions need the `std` feature.
#![cfg(feature = "std")]

// The sweep itself is in tests/sweeps/add.rs, which bench/ also runs on
// Cortex-M.

#[path = "sweeps/add.rs"]
mod add;

use tinymind::int8::calibration::build_add;
use tinymind::int8::{QAdd, Quantization};

struct Calibrate;

impl add::Calibrate for Calibrate {
    fn add(&mut self, a: (f32, i8), b: (f32, i8), out: (f32, i8), qmin: i8, qmax: i8) -> QAdd {
        // Some cases have `qmin` above `qmax`, which the builder refuses and the layer takes.
        let [a, b, out] =
            [a, b, out].map(|(scale, zero_point)| Quantization::new(scale, zero_point.into()));
        let mut add = build_add(a, b, out, -128..=127).unwrap();
        add.output_requantizer.qmin = qmin;
        add.output_requantizer.qmax = qmax;
        add
    }
}

#[test]
fn add_matches_cpp() {
    let mut out = String::new();
    add::report(&mut out, &mut Calibrate);
    assert_eq!(out, include_str!("golden/add/stdout.txt"));
}
