//! The int8 state-space example's program, shared by
//! `examples/state_space_int8.rs` and `tests/state_space_golden.rs` (which runs
//! it in-process against the C++ goldens). Port of tinymind (C++)
//! `examples/state_space_int8/state_space_int8.cpp`.
//!
//! A four-channel synthetic signal runs through two int8 diagonal state-space
//! layers, [`QStateSpace1D`] and [`QSelectiveStateSpace1D`], each as one
//! `forward` over the sequence and as `step` per timestep (which must agree
//! byte for byte), and their outputs are compared with a float reference.
//! The float arithmetic follows the C++ step for step, in `f32`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::int8::calibration::{
    affine_params_asymmetric, build_selective_gate_params, build_ssm_params, dequantize, quantize,
};
use tinymind::int8::{QSelectiveStateSpace1D, QStateSpace1D};

/// Sequence length.
const T: usize = 32;
/// Channels (independent recurrences).
const C: usize = 4;

fn absmax(b: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for &v in b {
        let a = if v < 0.0 { -v } else { v };
        if a > m {
            m = a;
        }
    }
    m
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

/// The real coefficients, set at the top of the C++ source.
struct Model {
    a: [f32; C],
    b: [f32; C],
    c: [f32; C],
    d: [f32; C],
    wg: [f32; C],
    bg: [f32; C],
}

impl Model {
    /// The hard-sigmoid gate of channel `ch` for input `x`.
    fn gate(&self, ch: usize, x: f32) -> f32 {
        // The C++'s two ifs: `f32::clamp` makes the same comparisons.
        (self.wg[ch] * x + self.bg[ch]).clamp(0.0, 1.0)
    }

    /// The float layers (C++ `floatLTI`, `floatSelective`).
    fn float(&self, x: &[[f32; C]; T], selective: bool) -> [[f32; C]; T] {
        let mut s = [0.0f32; C];
        let mut y = [[0.0f32; C]; T];
        for t in 0..T {
            for ch in 0..C {
                let xv = x[t][ch];
                s[ch] = if selective {
                    self.a[ch] * s[ch] + self.gate(ch, xv) * self.b[ch] * xv
                } else {
                    self.a[ch] * s[ch] + self.b[ch] * xv
                };
                y[t][ch] = self.c[ch] * s[ch] + self.d[ch] * xv;
            }
        }
        y
    }

    /// The largest state magnitude over the sequence, for the state scale
    /// (the C++ `stateAbsmax` lambda; note `drive * g`, not `g * b * x`).
    fn state_absmax(&self, x: &[[f32; C]; T], selective: bool) -> f32 {
        let mut s = [0.0f32; C];
        let mut m = 0.0f32;
        for xt in x {
            for ch in 0..C {
                let mut drive = self.b[ch] * xt[ch];
                if selective {
                    drive *= self.gate(ch, xt[ch]);
                }
                s[ch] = self.a[ch] * s[ch] + drive;
                let av = s[ch].abs();
                if av > m {
                    m = av;
                }
            }
        }
        m
    }
}

/// Run the example: print the report (or, with `golden`, the C++ golden
/// dump) to `out` and write `state_space_int8.csv` into `out_dir`. Returns
/// whether it passed: `step` equal to `forward` and both errors within the
/// C++ bounds.
pub fn run(out_dir: &Path, golden: bool, out: &mut impl Write) -> io::Result<bool> {
    // A deterministic multi-channel signal.
    let mut x = [[0.0f32; C]; T];
    for (t, row) in x.iter_mut().enumerate() {
        for (ch, v) in row.iter_mut().enumerate() {
            let f = 0.25f32 + 0.20f32 * ch as f32;
            let tt = t as f32;
            *v = 0.8f32 * (f * tt).sin() * (-0.02f32 * tt).exp()
                + 0.15f32 * (1.7f32 * tt + ch as f32).sin();
        }
    }

    // |a| < 1 for stability; a mix of poles.
    let m = Model {
        a: [0.88, -0.55, 0.70, 0.30],
        b: [0.50, 0.70, -0.45, 0.60],
        c: [0.90, 0.65, 0.80, -0.70],
        d: [0.10, -0.08, 0.12, 0.05],
        wg: [1.4, 0.9, -1.1, 0.7],
        bg: [0.3, 0.1, 0.5, 0.2],
    };
    let y_lti = m.float(&x, false);
    let y_sel = m.float(&x, true);

    // Grids. The state is stored in i32 on a grid of absmax / 32767.
    let x_abs = absmax(x.as_flattened());
    let (x_scale, x_zp) =
        affine_params_asymmetric(-x_abs, x_abs, -128, 127).expect("usable scales");
    let lti_abs = absmax(y_lti.as_flattened());
    let sel_abs = absmax(y_sel.as_flattened());
    let (lti_scale, lti_zp) =
        affine_params_asymmetric(-lti_abs, lti_abs, -128, 127).expect("usable scales");
    let (sel_scale, sel_zp) =
        affine_params_asymmetric(-sel_abs, sel_abs, -128, 127).expect("usable scales");
    let s_lti = m.state_absmax(&x, false) / 32767.0f32;
    let s_sel = m.state_absmax(&x, true) / 32767.0f32;

    let x_q = x.map(|row| row.map(|v| quantize(v, x_scale, x_zp, -128, 127)));

    // The time-invariant layer, once as forward() and once stepped.
    let p = build_ssm_params(&m.a, &m.b, &m.c, Some(&m.d), x_scale, s_lti, lti_scale)
        .expect("usable scales");
    let lti = QStateSpace1D {
        input_zero_point: x_zp as i8,
        output_zero_point: lti_zp as i8,
        qmin: -128,
        qmax: 127,
        a: &p.a,
        b: &p.b,
        c: &p.c,
        d: p.d.as_ref(),
    };
    let mut state = [0i32; C];
    let mut lti_full = [[0i8; C]; T];
    lti.forward(&x_q, &mut state, &mut lti_full);
    let mut state = [0i32; C];
    let mut lti_step = [[0i8; C]; T];
    for (xt, yt) in x_q.iter().zip(&mut lti_step) {
        lti.step(xt, &mut state, yt);
    }
    let mut mismatches = lti_full
        .as_flattened()
        .iter()
        .zip(lti_step.as_flattened())
        .filter(|(p, q)| p != q)
        .count();

    // The selective layer.
    let p = build_ssm_params(&m.a, &m.b, &m.c, Some(&m.d), x_scale, s_sel, sel_scale)
        .expect("usable scales");
    let (gate, gate_bias) =
        build_selective_gate_params(&m.wg, &m.bg, x_scale).expect("usable scales");
    let sel = QSelectiveStateSpace1D {
        input_zero_point: x_zp as i8,
        output_zero_point: sel_zp as i8,
        qmin: -128,
        qmax: 127,
        a: &p.a,
        b: &p.b,
        c: &p.c,
        d: p.d.as_ref(),
        gate: &gate,
        gate_bias: &gate_bias,
    };
    let mut state = [0i32; C];
    let mut sel_full = [[0i8; C]; T];
    sel.forward(&x_q, &mut state, &mut sel_full);
    let mut state = [0i32; C];
    let mut sel_step = [[0i8; C]; T];
    for (xt, yt) in x_q.iter().zip(&mut sel_step) {
        sel.step(xt, &mut state, yt);
    }
    mismatches += sel_full
        .as_flattened()
        .iter()
        .zip(sel_step.as_flattened())
        .filter(|(p, q)| p != q)
        .count();
    let equivalent = mismatches == 0;

    // Errors against the float layers.
    let deq_lti = lti_full.map(|row| row.map(|q| dequantize(q, lti_scale, lti_zp)));
    let deq_sel = sel_full.map(|row| row.map(|q| dequantize(q, sel_scale, sel_zp)));
    let err_lti = max_abs_diff(deq_lti.as_flattened(), y_lti.as_flattened());
    let err_sel = max_abs_diff(deq_sel.as_flattened(), y_sel.as_flattened());

    // Channel 0 of the time-invariant layer over time: float against int8.
    let mut csv = BufWriter::new(File::create(out_dir.join("state_space_int8.csv"))?);
    writeln!(csv, "index,float,int8")?;
    for t in 0..T {
        writeln!(csv, "{t},{:.6},{:.6}", y_lti[t][0], deq_lti[t][0])?;
    }
    csv.flush()?;

    if golden {
        writeln!(out, "# state_space_int8 golden output")?;
        writeln!(
            out,
            "# seq={T} channels={C} cache_equiv={}",
            u8::from(equivalent)
        )?;
        write!(out, "lti:")?;
        for v in lti_full.as_flattened() {
            write!(out, " {v}")?;
        }
        write!(out, "\nsel:")?;
        for v in sel_full.as_flattened() {
            write!(out, " {v}")?;
        }
        writeln!(out)?;
        return Ok(true);
    }

    writeln!(
        out,
        "Diagonal state-space (S4-lite) int8 vs float reference"
    )?;
    writeln!(
        out,
        "  seq={T}  channels={C}   state: {C} x int32 (fixed, any length)"
    )?;
    write!(out, "  streaming step() == full-sequence forward(): ")?;
    if equivalent {
        writeln!(out, "YES (byte-identical, both variants)")?;
    } else {
        writeln!(out, "NO")?;
        writeln!(out, "  FAIL: {mismatches} cells diverged")?;
    }
    writeln!(
        out,
        "  LTI       max-abs err: {err_lti:.5}   ({:.1}% of range)",
        100.0f32 * err_lti / (lti_abs + 1e-6f32)
    )?;
    writeln!(
        out,
        "  selective max-abs err: {err_sel:.5}   ({:.1}% of range)",
        100.0f32 * err_sel / (sel_abs + 1e-6f32)
    )?;

    let ok = equivalent && err_lti < 0.10f32 * lti_abs && err_sel < 0.12f32 * sel_abs;
    writeln!(out, "{}", if ok { "PASS" } else { "FAIL" })?;
    Ok(ok)
}
