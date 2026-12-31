//! The LSTM and GRU cells and the state-space layers.

use super::activation::{SIGMOID_LUT_OUTPUT_SCALE, TANH_LUT_OUTPUT_SCALE};
use super::scales::{check_scales, quantize_multiplier, round_to_i32, signed_quantize_multiplier};
use crate::int8::SsmCoefficients;
#[cfg(doc)]
use crate::int8::{QGruCell, QLstmCell};

/// The float scales a [`QLstmCell`] is calibrated from (C++ `QLSTMScales`).
/// Gates are in the order i, f, g, o.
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

/// The multipliers and shifts of a [`QLstmCell`] (C++ `QLSTMParams`), with the
/// same field names as the cell. `output_multiplier` and `output_shift` go in
/// the cell's `output_requantizer`, with the hidden zero point and bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LstmParams {
    /// Per gate, the cell's `input_to_lut_multiplier`.
    pub input_to_lut_multiplier: [i32; 4],
    /// Per gate, the cell's `input_to_lut_shift`.
    pub input_to_lut_shift: [i32; 4],
    /// Per gate, the cell's `recurrent_to_lut_multiplier`.
    pub recurrent_to_lut_multiplier: [i32; 4],
    /// Per gate, the cell's `recurrent_to_lut_shift`.
    pub recurrent_to_lut_shift: [i32; 4],
    /// The cell's `f_times_c_multiplier`.
    pub f_times_c_multiplier: i32,
    /// The cell's `f_times_c_shift`.
    pub f_times_c_shift: i32,
    /// The cell's `i_times_g_multiplier`.
    pub i_times_g_multiplier: i32,
    /// The cell's `i_times_g_shift`.
    pub i_times_g_shift: i32,
    /// The cell's `cell_to_tanh_multiplier`.
    pub cell_to_tanh_multiplier: i32,
    /// The cell's `cell_to_tanh_shift`.
    pub cell_to_tanh_shift: i32,
    /// The `multiplier` of the cell's `output_requantizer`.
    pub output_multiplier: i32,
    /// The `shift` of the cell's `output_requantizer`.
    pub output_shift: i32,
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
        (out.0[g], out.1[g]) = quantize_multiplier(r_in);
        let r_rec = f64::from(hidden_scale) * f64::from(recurrent_weight_scales[g]) / lut;
        (out.2[g], out.3[g]) = quantize_multiplier(r_rec);
    }
    out
}

/// Build a [`QLstmCell`]'s multipliers and shifts from its float scales (C++
/// `buildQLSTMParams`). The ratios are formed in `f64` from the `f32` scales,
/// as the C++ does.
///
/// `None` for a scale that is not finite and above zero.
///
/// ```
/// use tinymind::int8::calibration::{
///     LstmScales, SIGMOID_LUT_OUTPUT_SCALE, TANH_LUT_OUTPUT_SCALE, build_lstm_params,
///     build_sigmoid_lut, build_tanh_lut, quantize, quantize_gate_biases,
/// };
/// use tinymind::int8::{QLstmCell, Requantizer};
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
/// let p = build_lstm_params(&scales).unwrap();
/// let q = |w: f32, s: f32| quantize(w, s, 0, -127, 127);
/// let input_weights: [[[i8; 1]; 2]; 4] =
///     core::array::from_fn(|g| w_in[g].map(|row| row.map(|w| q(w, scales.input_weight_scales[g]))));
/// let recurrent_weights: [[[i8; 2]; 2]; 4] = core::array::from_fn(|g| {
///     w_rec[g].map(|row| row.map(|w| q(w, scales.recurrent_weight_scales[g])))
/// });
/// let biases = quantize_gate_biases(&bias, scales.lut_input_scale);
/// let sigmoid = build_sigmoid_lut(scales.lut_input_scale, 0, SIGMOID_LUT_OUTPUT_SCALE, -128).unwrap();
/// let tanh = build_tanh_lut(scales.lut_input_scale, 0, TANH_LUT_OUTPUT_SCALE, 0).unwrap();
///
/// let cell: QLstmCell<'_, 1, 2> = QLstmCell {
///     input_weights: &input_weights,
///     recurrent_weights: &recurrent_weights,
///     biases: &biases,
///     input_zero_point: 0,
///     hidden_zero_point: 0,
///     cell_zero_point: 0,
///     input_to_lut_multiplier: p.input_to_lut_multiplier,
///     input_to_lut_shift: p.input_to_lut_shift,
///     recurrent_to_lut_multiplier: p.recurrent_to_lut_multiplier,
///     recurrent_to_lut_shift: p.recurrent_to_lut_shift,
///     sigmoid_lut: &sigmoid,
///     tanh_lut: &tanh,
///     f_times_c_multiplier: p.f_times_c_multiplier,
///     f_times_c_shift: p.f_times_c_shift,
///     i_times_g_multiplier: p.i_times_g_multiplier,
///     i_times_g_shift: p.i_times_g_shift,
///     cell_qmin: -127,
///     cell_qmax: 127,
///     cell_to_tanh_multiplier: p.cell_to_tanh_multiplier,
///     cell_to_tanh_shift: p.cell_to_tanh_shift,
///     tanh_cell_lut: &tanh,
///     output_requantizer: Requantizer {
///         multiplier: p.output_multiplier,
///         shift: p.output_shift,
///         zero_point: 0,
///         qmin: -128,
///         qmax: 127,
///     },
/// };
/// let (mut h, mut c) = ([0i8; 2], [0i8; 2]);
/// for x in [0.5f32, -0.3, 0.7] {
///     cell.forward(&[quantize(x, scales.input_scale, 0, -128, 127)], &mut h, &mut c);
/// }
/// println!("h = {:?}", h.map(|v| f32::from(v) * scales.hidden_scale));
/// ```
pub fn build_lstm_params(scales: &LstmScales) -> Option<LstmParams> {
    check_scales(&[
        scales.input_scale,
        scales.hidden_scale,
        scales.cell_scale,
        scales.lut_input_scale,
    ])?;
    check_scales(&scales.input_weight_scales)?;
    check_scales(&scales.recurrent_weight_scales)?;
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
    let (f_times_c_multiplier, f_times_c_shift) = quantize_multiplier(sig * c / c);
    let (i_times_g_multiplier, i_times_g_shift) = quantize_multiplier(sig * tanh / c);
    let (cell_to_tanh_multiplier, cell_to_tanh_shift) =
        quantize_multiplier(c / f64::from(scales.lut_input_scale));
    let (output_multiplier, output_shift) = quantize_multiplier(sig * tanh / h);
    Some(LstmParams {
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

/// The float scales a [`QGruCell`] is calibrated from (C++ `QGRUScales`).
/// Gates are in the order r, z, n.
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

/// The multipliers and shifts of a [`QGruCell`] (C++ `QGRUParams`), with the
/// same field names as the cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GruParams {
    /// Per gate, the cell's `input_to_lut_multiplier`.
    pub input_to_lut_multiplier: [i32; 3],
    /// Per gate, the cell's `input_to_lut_shift`.
    pub input_to_lut_shift: [i32; 3],
    /// Per gate, the cell's `recurrent_to_lut_multiplier`.
    pub recurrent_to_lut_multiplier: [i32; 3],
    /// Per gate, the cell's `recurrent_to_lut_shift`.
    pub recurrent_to_lut_shift: [i32; 3],
    /// The cell's `r_times_h_multiplier`.
    pub r_times_h_multiplier: i32,
    /// The cell's `r_times_h_shift`.
    pub r_times_h_shift: i32,
    /// The cell's `one_minus_z_times_n_multiplier`.
    pub one_minus_z_times_n_multiplier: i32,
    /// The cell's `one_minus_z_times_n_shift`.
    pub one_minus_z_times_n_shift: i32,
    /// The cell's `z_times_h_multiplier`.
    pub z_times_h_multiplier: i32,
    /// The cell's `z_times_h_shift`.
    pub z_times_h_shift: i32,
}

/// Build a [`QGruCell`]'s multipliers and shifts from its float scales (C++
/// `buildQGRUParams`). Use the LUTs and biases as for [`build_lstm_params`].
///
/// `None` for a scale that is not finite and above zero.
pub fn build_gru_params(scales: &GruScales) -> Option<GruParams> {
    check_scales(&[
        scales.input_scale,
        scales.hidden_scale,
        scales.lut_input_scale,
    ])?;
    check_scales(&scales.input_weight_scales)?;
    check_scales(&scales.recurrent_weight_scales)?;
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
    let (r_times_h_multiplier, r_times_h_shift) = quantize_multiplier(sig);
    let (one_minus_z_times_n_multiplier, one_minus_z_times_n_shift) =
        quantize_multiplier(sig * tanh / h);
    let (z_times_h_multiplier, z_times_h_shift) = quantize_multiplier(sig);
    Some(GruParams {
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

/// The integer coefficients of a diagonal state-space layer from its real
/// ones and the input, state and output scales (C++ `buildQSSMParams`):
/// `a` as it is (dimensionless), `b * x_scale / s_scale`, `c * s_scale /
/// y_scale` and `d * x_scale / y_scale`, each in `f64` and through
/// [`quantize_multiplier`] with its sign. The state is stored in `i32` at
/// `s_scale`; |a| < 1 keeps it bounded. `d` `None` leaves the skip out.
///
/// Returns `None` for a scale that is not finite and above zero, or a coefficient that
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
pub fn build_ssm_params<const C: usize>(
    a: &[f32; C],
    b: &[f32; C],
    c: &[f32; C],
    d: Option<&[f32; C]>,
    x_scale: f32,
    s_scale: f32,
    y_scale: f32,
) -> Option<SsmParams<C>> {
    check_scales(&[x_scale, s_scale, y_scale])?;
    let finite = |real: &[f32; C]| real.iter().all(|r| r.is_finite());
    if !(finite(a) && finite(b) && finite(c) && d.is_none_or(finite)) {
        return None;
    }
    let (x, s, y) = (f64::from(x_scale), f64::from(s_scale), f64::from(y_scale));
    let build = |real: &[f32; C], ratio: &dyn Fn(f64) -> f64| {
        let mut k = SsmCoefficients {
            multiplier: [0; C],
            shift: [0; C],
        };
        for ((&r, m), sh) in real.iter().zip(&mut k.multiplier).zip(&mut k.shift) {
            (*m, *sh) = signed_quantize_multiplier(ratio(f64::from(r)));
        }
        k
    };
    // The C++ expression order: (real * scale) / scale.
    Some(SsmParams {
        a: build(a, &|r| r),
        b: build(b, &|r| r * x / s),
        c: build(c, &|r| r * s / y),
        d: d.map(|d| build(d, &|r| r * x / y)),
    })
}

/// The gate of a [`QSelectiveStateSpace1D`](crate::int8::QSelectiveStateSpace1D)
/// from its real weights `wg` and biases `bg` (C++
/// `buildQSelectiveGateParams`): the gate is `wg * x + bg` in Q15, so the
/// coefficient is `wg * x_scale * 2^15` (applied to the input minus its zero
/// point) and the bias `bg * 2^15` rounded half away from zero. Returns
/// `(gate, gate_bias)`.
///
/// `None` for a scale that is not finite and above zero.
///
/// ```
/// use tinymind::int8::calibration::build_selective_gate_params;
///
/// let (gate, bias) = build_selective_gate_params(&[1.0], &[0.5], 1.0 / 32768.0).unwrap();
/// assert_eq!((gate.multiplier, gate.shift, bias), ([1 << 30], [-1], [16384]));
/// ```
pub fn build_selective_gate_params<const C: usize>(
    wg: &[f32; C],
    bg: &[f32; C],
    x_scale: f32,
) -> Option<(SsmCoefficients<C>, [i32; C])> {
    check_scales(&[x_scale])?;
    if !wg.iter().chain(bg).all(|r| r.is_finite()) {
        return None;
    }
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
        (*m, *sh) = signed_quantize_multiplier(f64::from(w) * f64::from(x_scale) * Q15);
        *out = round_to_i32(f64::from(b) * Q15);
    }
    Some((gate, bias))
}
