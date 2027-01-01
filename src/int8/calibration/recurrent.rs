//! The LSTM and GRU cells and the state-space layers.

use super::activation::{SIGMOID_LUT_OUTPUT_SCALE, TANH_LUT_OUTPUT_SCALE};
use super::error::{CalibrationError, check_finite, check_scale, check_scales};
use super::scales::{quantize_multiplier, round_to_i32, signed_quantize_multiplier};
use crate::int8::{GruParams, LstmParams, Multiplier, SsmCoefficients};
#[cfg(doc)]
use crate::int8::{QGruCell, QLstmCell};

/// The float scales a [`QLstmCell`] is calibrated from. Gates are in the order i, f, g, o.
#[doc(alias = "QLSTMScales")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LstmScales {
    /// Scale of the input tensor.
    pub input_scale: f32,
    /// Scale of the hidden state.
    pub hidden_scale: f32,
    /// Scale of the cell state.
    pub cell_scale: f32,
    /// Scale of the LUTs' input grid, shared by every gate and the cell's tanh.
    pub lut_input_scale: f32,
    /// Per gate, the scale of the symmetric input weights.
    pub input_weight_scales: [f32; 4],
    /// Per gate, the scale of the symmetric recurrent weights.
    pub recurrent_weight_scales: [f32; 4],
}

/// Per gate, the multipliers rescaling the input and recurrent sums to the LUT
/// input grid: `input_scale * weight_scale / lut_input_scale`, in `f64`.
#[allow(clippy::type_complexity)]
fn gate_rescales<const G: usize>(
    input_scale: f32,
    hidden_scale: f32,
    lut_input_scale: f32,
    input_weight_scales: &[f32; G],
    recurrent_weight_scales: &[f32; G],
) -> ([i32; G], [i32; G], [i32; G], [i32; G]) {
    let mut out = ([0; G], [0; G], [0; G], [0; G]);
    let lut = f64::from(lut_input_scale);
    for g in 0..G {
        let r_in = f64::from(input_scale) * f64::from(input_weight_scales[g]) / lut;
        Multiplier {
            multiplier: out.0[g],
            shift: out.1[g],
        } = quantize_multiplier(r_in);
        let r_rec = f64::from(hidden_scale) * f64::from(recurrent_weight_scales[g]) / lut;
        Multiplier {
            multiplier: out.2[g],
            shift: out.3[g],
        } = quantize_multiplier(r_rec);
    }
    out
}

/// Build a [`QLstmCell`]'s multipliers and shifts from its float scales. The ratios are
/// formed in `f64` from the `f32` scales, as the C++ does. The hidden state is rescaled to
/// `hidden_zero_point` and held in `-128..=127`.
///
/// An error for a scale that is not finite and above zero.
///
/// ```
/// use tinymind::int8::calibration::{
///     LstmScales, SIGMOID_LUT_OUTPUT_SCALE, TANH_LUT_OUTPUT_SCALE, build_lstm_params,
///     build_sigmoid_lut, build_tanh_lut, quantize, quantize_gate_biases,
/// };
/// use tinymind::int8::{QLstmCell, Quantization};
///
/// // A float LSTM with 1 input and 2 hidden units.
/// let w_in = [[[0.5f32], [-0.25]], [[0.3], [0.1]], [[-0.4], [0.2]], [[0.25], [0.5]]];
/// let w_rec = [[[0.1f32, 0.2], [0.0, -0.1]]; 4];
/// let bias = [[0.0f32, 0.1], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]];
///
/// let scales = LstmScales {
///     input_scale: 1.0 / 127.0,
///     hidden_scale: 1.0 / 127.0,
///     cell_scale: 4.0 / 127.0,
///     lut_input_scale: 8.0 / 127.0,
///     input_weight_scales: [0.5 / 127.0, 0.3 / 127.0, 0.4 / 127.0, 0.5 / 127.0],
///     recurrent_weight_scales: [0.2 / 127.0; 4],
/// };
/// let q = |w: f32, s: f32| quantize(w, Quantization::new(s, 0), -127..=127);
/// let input_weights: [[[i8; 1]; 2]; 4] =
///     core::array::from_fn(|g| w_in[g].map(|row| row.map(|w| q(w, scales.input_weight_scales[g]))));
/// let recurrent_weights: [[[i8; 2]; 2]; 4] = core::array::from_fn(|g| {
///     w_rec[g].map(|row| row.map(|w| q(w, scales.recurrent_weight_scales[g])))
/// });
/// let biases = quantize_gate_biases(&bias, scales.lut_input_scale);
/// let sums = Quantization::new(scales.lut_input_scale, 0);
/// let gate = Quantization::new(SIGMOID_LUT_OUTPUT_SCALE, -128);
/// let sigmoid = build_sigmoid_lut(sums, gate).unwrap();
/// let tanh = build_tanh_lut(sums, Quantization::new(TANH_LUT_OUTPUT_SCALE, 0)).unwrap();
///
/// let cell: QLstmCell<'_, 1, 2> = QLstmCell {
///     input_weights: &input_weights,
///     recurrent_weights: &recurrent_weights,
///     biases: &biases,
///     input_zero_point: 0,
///     hidden_zero_point: 0,
///     cell_zero_point: 0,
///     params: build_lstm_params(&scales).unwrap(),
///     sigmoid_lut: &sigmoid,
///     tanh_lut: &tanh,
///     cell_qmin: -127,
///     cell_qmax: 127,
///     tanh_cell_lut: &tanh,
///     output_qmin: -128,
///     output_qmax: 127,
/// };
/// let (mut h, mut c) = ([0i8; 2], [0i8; 2]);
/// for x in [0.5f32, -0.3, 0.7] {
///     cell.step(&[quantize(x, Quantization::new(scales.input_scale, 0), -128..=127)], &mut h, &mut c);
/// }
/// println!("h = {:?}", h.map(|v| f32::from(v) * scales.hidden_scale));
/// ```
#[doc(alias = "buildQLSTMParams")]
pub fn build_lstm_params(scales: &LstmScales) -> Result<LstmParams, CalibrationError> {
    check_scale("input_scale", scales.input_scale)?;
    check_scale("hidden_scale", scales.hidden_scale)?;
    check_scale("cell_scale", scales.cell_scale)?;
    check_scale("lut_input_scale", scales.lut_input_scale)?;
    check_scales("input_weight_scales", &scales.input_weight_scales)?;
    check_scales("recurrent_weight_scales", &scales.recurrent_weight_scales)?;
    let (in_m, in_s, rec_m, rec_s) = gate_rescales(
        scales.input_scale,
        scales.hidden_scale,
        scales.lut_input_scale,
        &scales.input_weight_scales,
        &scales.recurrent_weight_scales,
    );
    let sig = f64::from(SIGMOID_LUT_OUTPUT_SCALE);
    let tanh = f64::from(TANH_LUT_OUTPUT_SCALE);
    let c = f64::from(scales.cell_scale);
    let h = f64::from(scales.hidden_scale);
    let Multiplier {
        multiplier: f_times_c_multiplier,
        shift: f_times_c_shift,
    } = quantize_multiplier(sig * c / c);
    let Multiplier {
        multiplier: i_times_g_multiplier,
        shift: i_times_g_shift,
    } = quantize_multiplier(sig * tanh / c);
    let Multiplier {
        multiplier: cell_to_tanh_multiplier,
        shift: cell_to_tanh_shift,
    } = quantize_multiplier(c / f64::from(scales.lut_input_scale));
    let Multiplier {
        multiplier: output_multiplier,
        shift: output_shift,
    } = quantize_multiplier(sig * tanh / h);
    Ok(LstmParams {
        input_to_lut_multiplier: in_m,
        input_to_lut_shift: in_s,
        recurrent_to_lut_multiplier: rec_m,
        recurrent_to_lut_shift: rec_s,
        f_times_c_multiplier,
        f_times_c_shift,
        i_times_g_multiplier,
        i_times_g_shift,
        cell_to_tanh_multiplier,
        cell_to_tanh_shift,
        output_multiplier,
        output_shift,
    })
}

/// The float scales a [`QGruCell`] is calibrated from. Gates are in the order r, z, n.
#[doc(alias = "QGRUScales")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GruScales {
    /// Scale of the input tensor.
    pub input_scale: f32,
    /// Scale of the hidden state.
    pub hidden_scale: f32,
    /// Scale of the LUTs' input grid, shared by every gate.
    pub lut_input_scale: f32,
    /// Per gate, the scale of the symmetric input weights.
    pub input_weight_scales: [f32; 3],
    /// Per gate, the scale of the symmetric recurrent weights.
    pub recurrent_weight_scales: [f32; 3],
}

/// Build a [`QGruCell`]'s multipliers and shifts from its float scales. Use the LUTs and
/// biases as for [`build_lstm_params`].
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQGRUParams")]
pub fn build_gru_params(scales: &GruScales) -> Result<GruParams, CalibrationError> {
    check_scale("input_scale", scales.input_scale)?;
    check_scale("hidden_scale", scales.hidden_scale)?;
    check_scale("lut_input_scale", scales.lut_input_scale)?;
    check_scales("input_weight_scales", &scales.input_weight_scales)?;
    check_scales("recurrent_weight_scales", &scales.recurrent_weight_scales)?;
    let (in_m, in_s, rec_m, rec_s) = gate_rescales(
        scales.input_scale,
        scales.hidden_scale,
        scales.lut_input_scale,
        &scales.input_weight_scales,
        &scales.recurrent_weight_scales,
    );
    let sig = f64::from(SIGMOID_LUT_OUTPUT_SCALE);
    let tanh = f64::from(TANH_LUT_OUTPUT_SCALE);
    let h = f64::from(scales.hidden_scale);
    let Multiplier {
        multiplier: r_times_h_multiplier,
        shift: r_times_h_shift,
    } = quantize_multiplier(sig);
    let Multiplier {
        multiplier: one_minus_z_times_n_multiplier,
        shift: one_minus_z_times_n_shift,
    } = quantize_multiplier(sig * tanh / h);
    let Multiplier {
        multiplier: z_times_h_multiplier,
        shift: z_times_h_shift,
    } = quantize_multiplier(sig);
    Ok(GruParams {
        input_to_lut_multiplier: in_m,
        input_to_lut_shift: in_s,
        recurrent_to_lut_multiplier: rec_m,
        recurrent_to_lut_shift: rec_s,
        r_times_h_multiplier,
        r_times_h_shift,
        one_minus_z_times_n_multiplier,
        one_minus_z_times_n_shift,
        z_times_h_multiplier,
        z_times_h_shift,
    })
}

/// Quantize a recurrent cell's float biases, `biases[gate][unit]`, into the LUT
/// input grid: `round(b / lut_input_scale)` in `f64`, ties away from zero
/// (C++ `quantizeQLSTMBiases` with `G` = 4, `quantizeQGRUBiases` with `G` = 3).
/// A value beyond the `i32` range becomes the end of the range on its side, and
/// a NaN 0.
pub fn quantize_gate_biases<const G: usize, const HID: usize>(
    biases: &[[f32; HID]; G],
    lut_input_scale: f32,
) -> [[i32; HID]; G] {
    biases.map(|gate| gate.map(|b| round_to_i32(f64::from(b) / f64::from(lut_input_scale))))
}

/// The coefficients of a diagonal state-space layer
/// ([`QStateSpace1D`](crate::int8::QStateSpace1D),
/// [`QSelectiveStateSpace1D`](crate::int8::QSelectiveStateSpace1D)), from
/// [`build_ssm_params`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SsmParams<const C: usize> {
    /// The decay.
    pub a: SsmCoefficients<C>,
    /// The input drive.
    pub b: SsmCoefficients<C>,
    /// The readout.
    pub c: SsmCoefficients<C>,
    /// The skip, when the model has one.
    pub d: Option<SsmCoefficients<C>>,
}

/// The integer coefficients of a diagonal state-space layer from its real ones and the
/// input, state and output scales: `a` as it is (dimensionless), `b * x_scale / s_scale`,
/// `c * s_scale / y_scale` and `d * x_scale / y_scale`, each in `f64` and through
/// [`quantize_multiplier`] with its sign. The state is stored in `i32` at `s_scale`; |a| <
/// 1 keeps it bounded. `d` `None` leaves the skip out.
///
/// An error for a scale that is not finite and above zero, or a coefficient that
/// is not finite.
///
/// ```
/// use tinymind::int8::calibration::build_ssm_params;
///
/// let p = build_ssm_params(&[0.5], &[1.0], &[-1.0], None, 0.1, 0.1, 0.1).unwrap();
/// assert_eq!((p.a.multiplier, p.a.shift), ([1 << 30], [0]));
/// assert_eq!((p.c.multiplier, p.c.shift), ([-(1 << 30)], [-1]));
/// assert!(p.d.is_none());
/// ```
#[doc(alias = "buildQSSMParams")]
pub fn build_ssm_params<const C: usize>(
    a: &[f32; C],
    b: &[f32; C],
    c: &[f32; C],
    d: Option<&[f32; C]>,
    x_scale: f32,
    s_scale: f32,
    y_scale: f32,
) -> Result<SsmParams<C>, CalibrationError> {
    check_scale("x_scale", x_scale)?;
    check_scale("s_scale", s_scale)?;
    check_scale("y_scale", y_scale)?;
    check_finite("a", a)?;
    check_finite("b", b)?;
    check_finite("c", c)?;
    if let Some(d) = d {
        check_finite("d", d)?;
    }
    let (x, s, y) = (f64::from(x_scale), f64::from(s_scale), f64::from(y_scale));
    let build = |real: &[f32; C], ratio: &dyn Fn(f64) -> f64| {
        let mut k = SsmCoefficients {
            multiplier: [0; C],
            shift: [0; C],
        };
        for ((&r, m), sh) in real.iter().zip(&mut k.multiplier).zip(&mut k.shift) {
            Multiplier {
                multiplier: *m,
                shift: *sh,
            } = signed_quantize_multiplier(ratio(f64::from(r)));
        }
        k
    };
    // The C++ expression order: (real * scale) / scale.
    Ok(SsmParams {
        a: build(a, &|r| r),
        b: build(b, &|r| r * x / s),
        c: build(c, &|r| r * s / y),
        d: d.map(|d| build(d, &|r| r * x / y)),
    })
}

/// The gate of a [`QSelectiveStateSpace1D`](crate::int8::QSelectiveStateSpace1D), from
/// [`build_selective_gate_params`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectiveGateParams<const C: usize> {
    /// The coefficients: the layer's `gate`.
    pub gate: SsmCoefficients<C>,
    /// The biases in Q15: the layer's `gate_bias`.
    pub bias: [i32; C],
}

/// The gate of a [`QSelectiveStateSpace1D`](crate::int8::QSelectiveStateSpace1D) from its
/// real weights `wg` and biases `bg`: the gate is `wg * x + bg` in Q15, so the coefficient
/// is `wg * x_scale * 2^15` (applied to the input minus its zero point) and the bias
/// `bg * 2^15` rounded half away from zero.
///
/// An error for a scale that is not finite and above zero, or a weight or bias that is
/// not finite.
///
/// ```
/// use tinymind::int8::calibration::build_selective_gate_params;
///
/// let params = build_selective_gate_params(&[1.0], &[0.5], 1.0 / 32768.0).unwrap();
/// assert_eq!((params.gate.multiplier, params.gate.shift), ([1 << 30], [-1]));
/// assert_eq!(params.bias, [16384]);
/// ```
#[doc(alias = "buildQSelectiveGateParams")]
pub fn build_selective_gate_params<const C: usize>(
    wg: &[f32; C],
    bg: &[f32; C],
    x_scale: f32,
) -> Result<SelectiveGateParams<C>, CalibrationError> {
    check_scale("x_scale", x_scale)?;
    check_finite("wg", wg)?;
    check_finite("bg", bg)?;
    const Q15: f64 = 32768.0;
    let mut gate = SsmCoefficients {
        multiplier: [0; C],
        shift: [0; C],
    };
    let mut bias = [0; C];
    for (((&w, &b), (m, sh)), out) in wg
        .iter()
        .zip(bg)
        .zip(gate.multiplier.iter_mut().zip(&mut gate.shift))
        .zip(&mut bias)
    {
        Multiplier {
            multiplier: *m,
            shift: *sh,
        } = signed_quantize_multiplier(f64::from(w) * f64::from(x_scale) * Q15);
        *out = round_to_i32(f64::from(b) * Q15);
    }
    Ok(SelectiveGateParams { gate, bias })
}
