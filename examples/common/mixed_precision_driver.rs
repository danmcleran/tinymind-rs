//! The mixed-precision example's program, shared by
//! `examples/mixed_precision_mlp_int8_qformat.rs` and
//! `tests/mixed_precision_golden.rs` (which runs it in-process against the
//! C++ goldens). Port of tinymind (C++)
//! `examples/mixed_precision_mlp_int8_qformat/mixed_precision_mlp_int8_qformat.cpp`.
//!
//! A three-layer MLP runs in mixed precision: an int8 [`QDense`] front layer
//! with ReLU, the integer bridge from the int8 affine grid to Q8.8, a Q8.8
//! dense layer (int32 accumulator), the bridge back to int8, and an int8
//! [`QDense`] classifier. The calibration and the float reference follow the
//! C++ step for step, in `f32`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::Q8_8;
use tinymind::int8::QDense;
use tinymind::int8::bridge::{
    affine_to_qvalue_int_buffer, float_to_qvalue, qvalue_to_affine_int_buffer,
};
use tinymind::int8::calibration::{
    RangeObserver, affine_params_asymmetric, build_affine_to_qvalue_int_params,
    build_qvalue_to_affine_int_params, build_requantizer, dequantize, quantize,
};
use tinymind::int8::qrelu;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_g;

/// Inputs to the front layer.
const E_IN: usize = 6;
/// Width of the two hidden layers.
const E_HIDDEN: usize = 8;
/// Logits.
const E_OUT: usize = 4;
/// Samples run through the mixed-precision model.
const NUM_INPUTS: usize = 4;
/// Samples the activation ranges are calibrated on.
const NUM_CALIB: usize = 32;

/// `out[o] = b[o] + sum_i w[o][i] * in[i]` in `f32`, in the C++ order.
fn fdense<const IN: usize, const OUT: usize>(
    input: &[f32; IN],
    w: &[[f32; IN]; OUT],
    b: &[f32; OUT],
) -> [f32; OUT] {
    core::array::from_fn(|o| {
        let mut a = b[o];
        for i in 0..IN {
            a += w[o][i] * input[i];
        }
        a
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for (&p, &q) in a.iter().zip(b) {
        let d = (p - q).abs();
        if d > m {
            m = d;
        }
    }
    m
}

/// `amp * sin(freq * i / n + phase)` for each weight, row-major (C++ `fillW`).
fn fill_w<const IN: usize, const OUT: usize>(amp: f32, freq: f32, phase: f32) -> [[f32; IN]; OUT] {
    let n = (IN * OUT) as f32;
    core::array::from_fn(|o| {
        core::array::from_fn(|i| {
            let t = (o * IN + i) as f32 / n;
            amp * (freq * t + phase).sin()
        })
    })
}

/// The largest `|w|` over a weight matrix, then the symmetric scale
/// `absmax / 127` (1 for an all-zero matrix).
fn weight_scale(w: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for &v in w {
        let a = v.abs();
        if a > m {
            m = a;
        }
    }
    if m > 0.0 { m / 127.0 } else { 1.0 }
}

/// Symmetric int8 weights (zero point 0) and `i32` biases on the
/// `input_scale * weight_scale` grid.
fn quantize_layer<const IN: usize, const OUT: usize>(
    w: &[[f32; IN]; OUT],
    b: &[f32; OUT],
    input_scale: f32,
    weight_scale: f32,
) -> ([[i8; IN]; OUT], [i32; OUT]) {
    let qw = w.map(|row| row.map(|v| quantize(v, weight_scale, 0, -128, 127)));
    let s = f64::from(input_scale) * f64::from(weight_scale);
    // C++ `static_cast<int32_t>(std::lround(...))`.
    let qb = b.map(|v| (f64::from(v) / s).round() as i64 as i32);
    (qw, qb)
}

/// The Q8.8 dense layer (C++ `qFormatDenseTanh`, whose activation is the
/// identity): raw products summed in `i32` (Q16.16) on top of the bias
/// shifted into Q16.16, rounded half away from zero back to Q8.8 and
/// saturated to the `i16` range.
fn q_format_dense<const IN: usize, const OUT: usize>(
    input: &[Q8_8; IN],
    w: &[[Q8_8; IN]; OUT],
    b: &[Q8_8; OUT],
) -> [Q8_8; OUT] {
    core::array::from_fn(|o| {
        let mut acc = i32::from(b[o].raw()) << 8;
        for i in 0..IN {
            acc += i32::from(w[o][i].raw()) * i32::from(input[i].raw());
        }
        let rounded = if acc >= 0 {
            acc + (1 << 7)
        } else {
            acc - (1 << 7)
        };
        let narrowed = (rounded >> 8).clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        Q8_8::from_raw(narrowed as i16)
    })
}

/// Run the example: print the report (or, with `golden`, the C++ golden
/// dump) to `out` and write `mixed_precision_mlp_int8_qformat.csv` into
/// `out_dir`. Returns whether the worst error is within the C++ tolerance.
pub fn run(out_dir: &Path, golden: bool, out: &mut impl Write) -> io::Result<bool> {
    // Hand-crafted weights for the two int8 layers and the Q-format middle.
    let w_front = fill_w::<E_IN, E_HIDDEN>(0.30, 5.0, 0.2);
    let w_mid = fill_w::<E_HIDDEN, E_HIDDEN>(0.25, 4.0, 0.5);
    let w_back = fill_w::<E_HIDDEN, E_OUT>(0.40, 3.0, 0.7);
    let b_front = [0.0f32; E_HIDDEN];
    let b_mid = [0.0f32; E_HIDDEN];
    let b_back = [0.0f32; E_OUT];

    // Synthetic calibration data.
    let inputs: [[f32; E_IN]; NUM_CALIB] = core::array::from_fn(|s| {
        core::array::from_fn(|i| {
            let phase = (s * 9 + i) as f32 * 0.17f32;
            0.7f32 * phase.sin() + 0.2f32 * (0.4f32 * (s + i) as f32).cos()
        })
    });

    // Float reference and range observation. The float middle layer has no
    // activation, as the Q8.8 one.
    let (mut o_in, mut o_h1, mut o_h1_relu, mut o_h2, mut o_out) = (
        RangeObserver::new(),
        RangeObserver::new(),
        RangeObserver::new(),
        RangeObserver::new(),
        RangeObserver::new(),
    );
    let mut float_logits = [[0.0f32; E_OUT]; NUM_CALIB];
    for (x, logits) in inputs.iter().zip(&mut float_logits) {
        let h1 = fdense(x, &w_front, &b_front);
        let h1_relu = h1.map(|v| if v < 0.0 { 0.0 } else { v });
        let h2 = fdense(&h1_relu, &w_mid, &b_mid);
        *logits = fdense(&h2, &w_back, &b_back);
        o_in.observe_all(x);
        o_h1.observe_all(&h1);
        o_h1_relu.observe_all(&h1_relu);
        o_h2.observe_all(&h2);
        o_out.observe_all(logits);
    }

    // Affine grids of the int8 tensors. The ReLU output stays on h1's grid
    // (clamped at its zero point).
    let (in_scale, in_zp) =
        affine_params_asymmetric(o_in.min_value, o_in.max_value, -128, 127).expect("usable scales");
    let (h1_scale, h1_zp) =
        affine_params_asymmetric(o_h1.min_value, o_h1.max_value, -128, 127).expect("usable scales");
    let (h2_scale, h2_zp) =
        affine_params_asymmetric(o_h2.min_value, o_h2.max_value, -128, 127).expect("usable scales");
    let (out_scale, out_zp) = affine_params_asymmetric(o_out.min_value, o_out.max_value, -128, 127)
        .expect("usable scales");

    // The two precision bridges, built on the host.
    let to_q = build_affine_to_qvalue_int_params::<Q8_8>(h1_scale, h1_zp).expect("usable scales");
    let to_i8 = build_qvalue_to_affine_int_params::<Q8_8>(h2_scale, h2_zp, -128, 127)
        .expect("usable scales");

    // Symmetric int8 weights and i32 biases for the two int8 layers.
    let ws_front = weight_scale(w_front.as_flattened());
    let ws_back = weight_scale(w_back.as_flattened());
    let (qw_front, qb_front) = quantize_layer(&w_front, &b_front, in_scale, ws_front);
    let (qw_back, qb_back) = quantize_layer(&w_back, &b_back, h2_scale, ws_back);

    // Q8.8 weights for the middle layer.
    let qw_mid = w_mid.map(|row| row.map(float_to_qvalue::<Q8_8>));
    let qb_mid = b_mid.map(float_to_qvalue::<Q8_8>);

    let front = QDense {
        weights: &qw_front,
        biases: Some(&qb_front),
        input_zero_point: in_zp as i8,
        requantizer: build_requantizer(in_scale, ws_front, h1_scale, h1_zp, -128, 127)
            .expect("usable scales"),
    };
    let back = QDense {
        weights: &qw_back,
        biases: Some(&qb_back),
        input_zero_point: h2_zp as i8,
        requantizer: build_requantizer(h2_scale, ws_back, out_scale, out_zp, -128, 127)
            .expect("usable scales"),
    };

    // The mixed-precision forward pass.
    let mut all_q_logits = [[0i8; E_OUT]; NUM_INPUTS];
    let mut worst_err = 0.0f32;
    for (s, q_logits) in all_q_logits.iter_mut().enumerate() {
        let q_in = inputs[s].map(|v| quantize(v, in_scale, in_zp, -128, 127));
        let mut q_h1 = [0i8; E_HIDDEN];
        front.forward(&q_in, &mut q_h1);
        let q_h1 = q_h1.map(|v| qrelu(v, h1_zp as i8));
        let mut qf_h1 = [Q8_8::from_raw(0); E_HIDDEN];
        affine_to_qvalue_int_buffer(&q_h1, &mut qf_h1, &to_q);
        let qf_h2 = q_format_dense(&qf_h1, &qw_mid, &qb_mid);
        let mut q_h2 = [0i8; E_HIDDEN];
        qvalue_to_affine_int_buffer(&qf_h2, &mut q_h2, &to_i8);
        back.forward(&q_h2, q_logits);

        let deq_logits = q_logits.map(|q| dequantize(q, out_scale, out_zp));
        let err = max_abs_diff(&deq_logits, &float_logits[s]);
        if err > worst_err {
            worst_err = err;
        }
        if s == 0 {
            let path = out_dir.join("mixed_precision_mlp_int8_qformat.csv");
            let mut csv = BufWriter::new(File::create(path)?);
            writeln!(csv, "index,float,int8")?;
            for i in 0..E_OUT {
                writeln!(csv, "{i},{:.6},{:.6}", float_logits[0][i], deq_logits[i])?;
            }
            csv.flush()?;
        }
    }

    if golden {
        writeln!(out, "# mixed_precision_mlp_int8_qformat golden output")?;
        writeln!(out, "# samples={NUM_INPUTS} classes={E_OUT}")?;
        for (s, logits) in all_q_logits.iter().enumerate() {
            write!(out, "sample {s}:")?;
            for v in logits {
                write!(out, " {v}")?;
            }
            writeln!(out)?;
        }
        return Ok(true);
    }

    let lrange = o_out.max_value - o_out.min_value;
    let tol = if lrange > 0.0 { 0.6f32 * lrange } else { 1.0 };
    writeln!(
        out,
        "mixed_precision_mlp_int8_qformat: worst max-abs error vs float = {} (tolerance {}, logits range {})",
        fmt_g(f64::from(worst_err)),
        fmt_g(f64::from(tol)),
        fmt_g(f64::from(lrange))
    )?;
    let ok = worst_err <= tol;
    writeln!(out, "{}", if ok { "PASS" } else { "FAIL" })?;
    Ok(ok)
}
