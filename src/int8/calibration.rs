//! Host-side calibration: turning real scales into the integer parameters and tables
//! that the int8 layers use. Needs the `std` feature.
//!
//! Run these functions on the host and embed the results as constants. The
//! [importers](https://danmcleran.github.io/tinymind-rs/int8) do that for a whole model.
//!
//! | For | Start with |
//! |---|---|
//! | A tensor's range and scale | [`RangeObserver`], [`affine_params_asymmetric`], [`affine_params_symmetric`] |
//! | A dense layer of a trained network | [`build_dense`] |
//! | Another layer's output scale | [`build_requantizer`] |
//! | Weights | [`per_channel_symmetric_scales`], [`quantize`], [`quantize_int4_per_channel`] |
//! | Biases | `round(bias / (input_scale * weight_scale))`, as an `i32`; for the LSTM and GRU cells [`quantize_gate_biases`] |
//! | A layer with parameters or tables of its own | Mostly a `build_` function, such as [`build_add`] or [`build_lstm_params`]; the layer's documentation says what it needs |
//!
//! **Unusable values are refused.** Every `build_` function that takes a scale returns
//! `None` for one that is not finite and above zero, and so do the range functions for a
//! NaN or an infinity. The `quantize` functions, which run once per value, do not: a
//! value past the ends of the integer becomes the nearest end, and a NaN 0. A scale is a
//! constant of your model, so `expect` is usually the right way to unwrap the result: it
//! stops on the host, not on the device.
//!
//! Each function names its tinymind (C++) counterpart. The float arithmetic follows the
//! C++ step for step, and `exp`, `tanh` and the like come from the system's math library
//! in both, so the results are the same on the same platform.

use std::format;
use std::string::String;

use super::bridge::{AffineToQValueIntParams, QValueToAffineIntParams, limited_to_i8};
use super::{
    LUT_SIZE, QAdd, QBatchNormChannelParams, QDensePerChannel, QReconstructionError, QSoftmax,
    ReconstructionValue, Requantizer, SsmCoefficients,
};
#[cfg(doc)]
use super::{
    QBandEnergies, QDiagGaussianAnomaly, QFft1D, QGaussianAnomaly, QGruCell, QLayerNorm1D,
    QLogMelSpectrogram, QLstmCell, QMfcc, QPositionalEncoding1D, bands_from_edges,
};
use crate::qformat::QFormat;

/// C `frexp`: `x = mantissa * 2^exponent` with `|mantissa|` in `[0.5, 1)`.
/// Zero, infinities and NaN come back unchanged with exponent 0.
fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        // Subnormal: scale into the normal range first.
        let (m, e) = frexp(x * f64::from_bits(0x4350_0000_0000_0000)); // 2^54
        return (m, e - 54);
    }
    let mantissa = f64::from_bits((bits & !(0x7ff << 52)) | (1022 << 52));
    (mantissa, biased - 1022)
}

/// `x` rounded to the nearest integer, ties away from zero as C `lround`, and
/// limited to `lowest..=highest`; a NaN gives 0, limited the same way (C++
/// `detail::roundToRange`).
fn round_to_range(x: f64, lowest: i32, highest: i32) -> i32 {
    let r = if x.is_nan() { 0.0 } else { x.round() };
    if r <= f64::from(lowest) {
        lowest
    } else if r >= f64::from(highest) {
        highest
    } else {
        r as i32
    }
}

/// [`round_to_range`] over all of `i32` (C++ `detail::roundToInt32`).
fn round_to_i32(x: f64) -> i32 {
    round_to_range(x, i32::MIN, i32::MAX)
}

/// Whether `scale` can be the step of a grid: finite and above zero.
pub(crate) fn usable(scale: impl Into<f64>) -> bool {
    let scale = scale.into();
    scale > 0.0 && scale.is_finite()
}

/// `None` unless every one of `scales` is [`usable`].
pub(crate) fn check_scales(scales: &[f32]) -> Option<()> {
    scales.iter().all(|&s| usable(s)).then_some(())
}

/// `q - zero_point` as an `f32`, for a zero point anywhere in `i32`.
fn offset_from(q: i32, zero_point: i32) -> f32 {
    (i64::from(q) - i64::from(zero_point)) as f32
}

/// Decompose a positive real scale ratio into a Q0.31 multiplier and a shift
/// (C++ `quantizeMultiplier`). Returns `(multiplier, shift)`: `shift < 0` for a
/// ratio above 1, `shift > 0` below 1. A zero ratio gives `(0, 0)`.
///
/// The shift always lies in `-31..=31`. A ratio
/// below 2^-32 rounds every `i32` accumulator to 0 and comes back as `(0, 0)`;
/// a ratio of 2^31 or more gets shift -31, which already saturates every
/// non-zero accumulator. An infinite ratio gets the largest multiplier, with its
/// sign, and that shift; a NaN gives `(0, 0)`.
pub fn quantize_multiplier(ratio: f64) -> (i32, i32) {
    if ratio == 0.0 || ratio.is_nan() {
        return (0, 0);
    }
    if ratio.is_infinite() {
        return (if ratio > 0.0 { i32::MAX } else { -i32::MAX }, -31);
    }
    let (mantissa, mut exponent) = frexp(ratio);
    // C++ llround: round half away from zero, as f64::round does.
    let mut q = (mantissa * (1i64 << 31) as f64).round() as i64;
    // The mantissa can round up to exactly 2^31; renormalise.
    if q == 1i64 << 31 {
        q >>= 1;
        exponent += 1;
    }
    let shift = -exponent;
    if shift > 31 {
        (0, 0)
    } else {
        (q as i32, shift.max(-31))
    }
}

/// Build a [`Requantizer`] for `(input_scale * weight_scale) / output_scale`
/// (C++ `buildRequantizer<int8_t>`). A zero point or bound that `i8` cannot
/// hold becomes the nearest one it can. `None` for a scale that is not finite and
/// above zero.
///
/// ```
/// use tinymind::int8::calibration::build_requantizer;
///
/// let requantizer = build_requantizer(0.5, 0.25, 0.25, 0, -128, 127).expect("usable scales");
/// assert_eq!(requantizer.apply(100), 50);
/// assert!(build_requantizer(0.5, 0.25, f32::NAN, 0, -128, 127).is_none());
/// ```
pub fn build_requantizer(
    input_scale: f32,
    weight_scale: f32,
    output_scale: f32,
    output_zero_point: i32,
    qmin: i32,
    qmax: i32,
) -> Option<Requantizer> {
    check_scales(&[input_scale, weight_scale, output_scale])?;
    let ratio = (f64::from(input_scale) * f64::from(weight_scale)) / f64::from(output_scale);
    let (multiplier, shift) = quantize_multiplier(ratio);
    Some(Requantizer {
        multiplier,
        shift,
        zero_point: limited_to_i8(output_zero_point),
        qmin: limited_to_i8(qmin),
        qmax: limited_to_i8(qmax),
    })
}

/// A requantizer for a pure rescale, `input_scale / output_scale`, with no
/// weight: for [`QConcat`](super::QConcat) inputs and anything else that
/// copies values from one grid to another (C++ `buildRescaler`, which is
/// `buildRequantizer` with a weight scale of 1).
///
/// `None` for a scale that is not finite and above zero.
pub fn build_rescaler(
    input_scale: f32,
    output_scale: f32,
    output_zero_point: i32,
    qmin: i32,
    qmax: i32,
) -> Option<Requantizer> {
    build_requantizer(
        input_scale,
        1.0,
        output_scale,
        output_zero_point,
        qmin,
        qmax,
    )
}

/// The requantizer of a [`QMul`](super::QMul): `input_a_scale * input_b_scale /
/// output_scale`, in `f64` from the `f32` scales (C++ `buildQMulRequantizer`;
/// the same ratio as [`build_requantizer`] with the second input's scale as the
/// weight scale).
///
/// `None` for a scale that is not finite and above zero.
pub fn build_mul_requantizer(
    input_a_scale: f32,
    input_b_scale: f32,
    output_scale: f32,
    output_zero_point: i32,
    qmin: i32,
    qmax: i32,
) -> Option<Requantizer> {
    build_requantizer(
        input_a_scale,
        input_b_scale,
        output_scale,
        output_zero_point,
        qmin,
        qmax,
    )
}

/// Build a [`QAdd`] for inputs `(scale, zero point)` `input_a` and `input_b`
/// and output `output` (C++ `buildQAddParams` with its default left shift of 20,
/// TFLite's). Both inputs are rescaled to twice the larger input scale; ratios
/// are formed in `f64` from the `f32` scales, as the C++ does. A zero point or
/// bound that `i8` cannot hold becomes the nearest one it can; raise `qmin` to
/// the output zero point to fuse a ReLU.
///
/// `None` for a scale that is not finite and above zero.
pub fn build_add(
    input_a: (f32, i32),
    input_b: (f32, i32),
    output: (f32, i32),
    qmin: i32,
    qmax: i32,
) -> Option<QAdd> {
    check_scales(&[input_a.0, input_b.0, output.0])?;
    const LEFT_SHIFT: i32 = 20;
    let (a_scale, b_scale) = (input_a.0, input_b.0);
    let max_in = if a_scale > b_scale { a_scale } else { b_scale };
    let twice_max = 2.0 * f64::from(max_in);
    let real_a = f64::from(a_scale) / twice_max;
    let real_b = f64::from(b_scale) / twice_max;
    let real_out = twice_max / ((1i64 << LEFT_SHIFT) as f64 * f64::from(output.0));
    let (input_a_multiplier, input_a_shift) = quantize_multiplier(real_a);
    let (input_b_multiplier, input_b_shift) = quantize_multiplier(real_b);
    let (multiplier, shift) = quantize_multiplier(real_out);
    Some(QAdd {
        input_a_zero_point: limited_to_i8(input_a.1),
        input_b_zero_point: limited_to_i8(input_b.1),
        left_shift: LEFT_SHIFT,
        input_a_multiplier,
        input_a_shift,
        input_b_multiplier,
        input_b_shift,
        output_requantizer: Requantizer {
            multiplier,
            shift,
            zero_point: limited_to_i8(output.1),
            qmin: limited_to_i8(qmin),
            qmax: limited_to_i8(qmax),
        },
    })
}

/// Symmetric affine parameters `(scale, 0)` covering `[fmin, fmax]`: the scale
/// maps the larger magnitude to `qmax` (C++ `computeAffineParamsSymmetric`).
/// A range of zeros, or a `qmax` of 0 or below, gives scale 1.0. `None` for a
/// bound that is not finite, or a range too narrow for a scale above zero.
pub fn affine_params_symmetric(fmin: f32, fmax: f32, qmax: i32) -> Option<(f32, i32)> {
    if !fmin.is_finite() || !fmax.is_finite() {
        return None;
    }
    let abs_min = if fmin < 0.0 { -fmin } else { fmin };
    let abs_max = if fmax < 0.0 { -fmax } else { fmax };
    let absmax = if abs_min > abs_max { abs_min } else { abs_max };
    if absmax == 0.0 || qmax <= 0 {
        return Some((1.0, 0));
    }
    let scale = absmax / qmax as f32;
    usable(scale).then_some((scale, 0))
}

/// The running minimum and maximum of the values it has observed, for fitting
/// an activation's scale from calibration inputs (C++ `RangeObserver`). Before
/// any observation the range is `[0, 0]`.
///
/// One NaN among the values makes both ends NaN for good, so that
/// [`affine_params_asymmetric`] and [`affine_params_symmetric`] refuse the range; the C++
/// leaves out a NaN that is not the first value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RangeObserver {
    /// Smallest value observed.
    pub min_value: f32,
    /// Largest value observed.
    pub max_value: f32,
    /// Whether anything has been observed.
    pub has_data: bool,
}

impl RangeObserver {
    /// An observer with nothing observed.
    pub fn new() -> Self {
        Self::default()
    }

    /// Widen the range to include `x`. The first value sets both ends.
    pub fn observe(&mut self, x: f32) {
        if !self.has_data || x.is_nan() {
            self.min_value = x;
            self.max_value = x;
            self.has_data = true;
        } else {
            if x < self.min_value {
                self.min_value = x;
            }
            if x > self.max_value {
                self.max_value = x;
            }
        }
    }

    /// [`observe`](Self::observe) each value in order.
    pub fn observe_all(&mut self, xs: &[f32]) {
        for &x in xs {
            self.observe(x);
        }
    }
}

/// Asymmetric per-tensor affine parameters `(scale, zero_point)` that map the
/// real range `[fmin, fmax]`, widened to include 0, onto `[qmin, qmax]` (C++
/// `computeAffineParamsAsymmetric`). An empty range gives `(1.0, qmin)`.
///
/// `None` for a bound that is not finite, for `qmax < qmin`, and for a range too
/// narrow or too wide for a finite scale above zero.
///
/// ```
/// use tinymind::int8::calibration::affine_params_asymmetric;
///
/// assert_eq!(affine_params_asymmetric(0.0, 255.0, -128, 127), Some((1.0, -128)));
/// assert_eq!(affine_params_asymmetric(0.0, f32::NAN, -128, 127), None);
/// ```
pub fn affine_params_asymmetric(fmin: f32, fmax: f32, qmin: i32, qmax: i32) -> Option<(f32, i32)> {
    if !fmin.is_finite() || !fmax.is_finite() {
        return None;
    }
    let fmin = if fmin > 0.0 { 0.0 } else { fmin };
    let fmax = if fmax < 0.0 { 0.0 } else { fmax };
    let qrange = offset_from(qmax, qmin);
    if fmax == fmin || qrange == 0.0 {
        return Some((1.0, qmin));
    }
    let scale = (fmax - fmin) / qrange;
    if !usable(scale) {
        return None;
    }
    let zp = f64::from(qmin) - f64::from(fmin) / f64::from(scale);
    Some((scale, round_to_range(zp, qmin, qmax)))
}

/// `scale`, or 1.0 for a scale that is too small for an `f32` and became 0: every
/// weight then quantizes to 0, as in a channel of zeros.
fn above_zero(scale: f32) -> f32 {
    if scale == 0.0 { 1.0 } else { scale }
}

/// One symmetric weight scale per output channel, `max |w| / qmax` over each
/// channel's weights (C++ `computePerChannelSymmetricScales`), as TFLite
/// quantizes depthwise and convolution weights. A channel of zeros, or a
/// `qmax` of 0 or below, gets scale 1.0, and so does a channel whose weights are too
/// small for a scale above zero. A channel with a NaN gets the scale NaN, which the
/// builders refuse; the C++ leaves the NaN out.
pub fn per_channel_symmetric_scales<const C: usize, const N: usize>(
    weights: &[[f32; N]; C],
    qmax: i32,
) -> [f32; C] {
    let mut scales = [1.0f32; C];
    for (scale, channel) in scales.iter_mut().zip(weights) {
        if channel.iter().any(|v| v.is_nan()) {
            *scale = f32::NAN;
            continue;
        }
        let mut absmax = 0.0f32;
        for &v in channel {
            let a = if v < 0.0 { -v } else { v };
            if a > absmax {
                absmax = a;
            }
        }
        if absmax != 0.0 && qmax > 0 {
            *scale = above_zero(absmax / qmax as f32);
        }
    }
    scales
}

/// Quantize a real value to int8: `round(x / scale) + zero_point`, ties away
/// from zero (as TFLite), saturated to `[qmin, qmax]` and to `i8` (C++
/// `quantize<int8_t>`). A NaN gives 0, saturated the same way.
pub fn quantize(x: f32, scale: f32, zero_point: i32, qmin: i32, qmax: i32) -> i8 {
    let q = (f64::from(x) / f64::from(scale)).round() + f64::from(zero_point);
    limited_to_i8(round_to_range(q, qmin, qmax))
}

/// The real value an int8 stands for: `scale * (q - zero_point)` (C++
/// `dequantize<int8_t>`).
pub fn dequantize(q: i8, scale: f32, zero_point: i32) -> f32 {
    scale * offset_from(i32::from(q), zero_point)
}

/// Round to nearest, ties away from zero, and saturate to int8 (C++
/// `qSaturateRoundToInt8`).
fn saturate_round_to_i8(v: f32) -> i8 {
    round_to_range(f64::from(v), -128, 127) as i8
}

/// A 256-entry lookup table for `f` from the input tensor's grid to the output
/// tensor's: dequantize each int8, apply `f`, requantize.
fn build_lut(
    input_scale: f32,
    input_zero_point: i32,
    output_scale: f32,
    output_zero_point: i32,
    f: impl Fn(f32) -> f32,
) -> [i8; LUT_SIZE] {
    core::array::from_fn(|index| {
        let x = index as i32 - 128;
        let x_real = input_scale * offset_from(x, input_zero_point);
        let y_q = output_zero_point as f32 + f(x_real) / output_scale;
        saturate_round_to_i8(y_q)
    })
}

/// Sigmoid lookup table, `1 / (1 + exp(-x))` (C++ `buildQSigmoidLUT`). An output
/// grid of scale 1/256 and zero point -128 uses the full int8 range.
///
/// `None` for a scale that is not finite and above zero.
pub fn build_sigmoid_lut(
    input_scale: f32,
    input_zero_point: i32,
    output_scale: f32,
    output_zero_point: i32,
) -> Option<[i8; LUT_SIZE]> {
    check_scales(&[input_scale, output_scale])?;
    Some(build_lut(
        input_scale,
        input_zero_point,
        output_scale,
        output_zero_point,
        |x| 1.0 / (1.0 + (-x).exp()),
    ))
}

/// Tanh lookup table (C++ `buildQTanhLUT`). An output grid of scale 1/128 and
/// zero point 0 uses the full int8 range.
///
/// `None` for a scale that is not finite and above zero.
pub fn build_tanh_lut(
    input_scale: f32,
    input_zero_point: i32,
    output_scale: f32,
    output_zero_point: i32,
) -> Option<[i8; LUT_SIZE]> {
    check_scales(&[input_scale, output_scale])?;
    Some(build_lut(
        input_scale,
        input_zero_point,
        output_scale,
        output_zero_point,
        f32::tanh,
    ))
}

/// [`QSoftmax`] parameters for an input tensor of scale `input_scale` and a
/// softmax of `beta` (1.0 for a plain softmax), both finite and above zero, computed as TFLite Micro does
/// for an int8 softmax (`PreprocessSoftmaxScaling` with 5 integer bits, then
/// `CalculateInputRadius`; C++ `buildQSoftmaxFixedPointParams`). With a scale
/// so small that no difference of two logits matters (which TFLite Micro
/// refuses), the multiplier is 0: every logit gets the same probability.
///
/// `None` for a scale that is not finite and above zero.
pub fn build_softmax(input_scale: f64, beta: f64) -> Option<QSoftmax> {
    if !usable(input_scale) || !usable(beta) {
        return None;
    }
    const INPUT_INTEGER_BITS: i32 = 5;
    let max_real_multiplier = ((1i64 << 31) - 1) as f64;
    let mut real_multiplier = beta * input_scale * (1i64 << (31 - INPUT_INTEGER_BITS)) as f64;
    if real_multiplier > max_real_multiplier {
        real_multiplier = max_real_multiplier;
    }

    // quantize_multiplier returns shift = -exponent; a multiplier above one is
    // a left shift.
    let (mut input_multiplier, mut shift) = quantize_multiplier(real_multiplier);
    if shift > 0 {
        // Below one: no difference of two int8 logits is worth a step of the
        // exponent's argument, and the layer has no right shift. TFLite Micro
        // refuses such a scale; here every logit gets the same share.
        (input_multiplier, shift) = (0, 0);
    }
    let input_left_shift = -shift;

    // 2^input_left_shift is exact in f64 (the C++ shifts an int64).
    let max_input_rescaled = f64::from((1 << INPUT_INTEGER_BITS) - 1)
        * (1i64 << (31 - INPUT_INTEGER_BITS)) as f64
        / 2f64.powi(input_left_shift);
    Some(QSoftmax {
        input_multiplier,
        input_left_shift,
        diff_min: (max_input_rescaled.floor() as i32).saturating_neg(),
    })
}

/// Output scale of the sigmoid LUTs the recurrent cells read: 1/256, with zero
/// point -128 (C++ `kQLstmSigmoidOutputScale`). Build them with
/// `build_sigmoid_lut(lut_input_scale, 0, SIGMOID_LUT_OUTPUT_SCALE, -128)`.
pub const SIGMOID_LUT_OUTPUT_SCALE: f32 = 1.0 / 256.0;

/// Output scale of the tanh LUTs the recurrent cells read: 1/128, with zero
/// point 0 (C++ `kQLstmTanhOutputScale`). Build them with
/// `build_tanh_lut(lut_input_scale, 0, TANH_LUT_OUTPUT_SCALE, 0)`.
pub const TANH_LUT_OUTPUT_SCALE: f32 = 1.0 / 128.0;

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

/// An int8 dense layer built from a trained one by [`build_dense`]: the arrays that a
/// [`QDensePerChannel`] borrows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseParams<const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: [[i8; IN]; OUT],
    /// One bias per output.
    pub biases: [i32; OUT],
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// `requantizers[o]` rescales output `o`.
    pub requantizers: [Requantizer; OUT],
}

impl<const IN: usize, const OUT: usize> DenseParams<IN, OUT> {
    /// The layer, borrowing these arrays.
    pub fn layer(&self) -> QDensePerChannel<'_, IN, OUT> {
        QDensePerChannel {
            weights: &self.weights,
            biases: Some(&self.biases),
            input_zero_point: self.input_zero_point,
            requantizers: &self.requantizers,
        }
    }

    /// The layer as Rust source: a `static` with this name, for a `no_std` project.
    ///
    /// The source names `QDensePerChannel` and `Requantizer`, so the module it goes into
    /// needs `use tinymind::int8::{QDensePerChannel, Requantizer};`.
    ///
    /// ```
    /// use tinymind::int8::calibration::build_dense;
    ///
    /// let grid = (1.0 / 64.0, 0);
    /// let params = build_dense(&[[0.5]], &[0.25], grid, grid, -128, 127).expect("usable values");
    /// let source = params.rust_source("LAYER");
    /// assert!(source.contains("static LAYER: QDensePerChannel<'static, 1, 1> = QDensePerChannel {"));
    /// ```
    pub fn rust_source(&self, name: &str) -> String {
        let row = |row: &[i8; IN]| format!("        {row:?},\n");
        let requantizer = |r: &Requantizer| format!("        {r:?},\n");
        format!(
            "#[rustfmt::skip]
static {name}: QDensePerChannel<'static, {IN}, {OUT}> = QDensePerChannel {{
    weights: &[
{}    ],
    biases: Some(&{:?}),
    input_zero_point: {},
    requantizers: &[
{}    ],
}};
",
            self.weights.iter().map(row).collect::<String>(),
            self.biases,
            self.input_zero_point,
            self.requantizers
                .iter()
                .map(requantizer)
                .collect::<String>(),
        )
    }
}

/// Turn a dense layer with real weights into an int8 one with a weight scale per output.
///
/// The weights are laid out as this crate's networks return them, for example
/// [`Dense::weights`](crate::Dense::weights): `weights[input][output]`. `input` and
/// `output` are the `(scale, zero_point)` of the two tensors, from
/// [`affine_params_asymmetric`]. For a network of another value type, convert the
/// weights to `f32` first, for example `weights.map(|row| row.map(|w| w.to_f64() as f32))`.
///
/// The activation decides the rest:
///
/// - Linear: `qmin` -128 and `qmax` 127.
/// - ReLU: the output's zero point as `qmin`, so that nothing below zero gets through.
/// - Tanh and sigmoid: build the layer as a linear one whose `output` is the grid of the
///   sums before the activation (their range comes from
///   [`Dense::pre_activations`](crate::Dense::pre_activations)), then look its outputs up
///   in the table of [`build_tanh_lut`] or [`build_sigmoid_lut`] with
///   [`apply_lut`](super::apply_lut).
///
/// Each output's weights use the whole range `-127..=127`, unless its bias would then
/// not fit in 31 bits; the scale is larger in that case.
///
/// `None` for a scale that is not finite and above zero, a zero point that `i8` cannot
/// hold, `qmin` above `qmax`, a weight or bias that is not finite, or a bias so large for
/// the input's scale that no weight scale fits it. There is no tinymind (C++)
/// counterpart: its importers do this in Python.
///
/// ```
/// use tinymind::int8::calibration::{build_dense, dequantize};
///
/// // y0 = 0.5 a + 0.25 b + 0.1, y1 = b - a
/// let weights = [[0.5f32, -1.0], [0.25, 1.0]];
/// let (input, output) = ((1.0 / 127.0, 0), (1.0 / 64.0, 0));
/// let params = build_dense(&weights, &[0.1, 0.0], input, output, -128, 127).expect("usable values");
/// let y = params.layer().forward(&[127, 64]); // a = 1, b = 0.504
/// assert!((dequantize(y[0], output.0, output.1) - 0.726).abs() < 0.01);
/// assert!((dequantize(y[1], output.0, output.1) + 0.496).abs() < 0.01);
/// ```
pub fn build_dense<const IN: usize, const OUT: usize>(
    weights: &[[f32; OUT]; IN],
    biases: &[f32; OUT],
    input: (f32, i32),
    output: (f32, i32),
    qmin: i32,
    qmax: i32,
) -> Option<DenseParams<IN, OUT>> {
    let input_zero_point = i8::try_from(input.1).ok()?;
    i8::try_from(output.1).ok()?;
    if qmin > qmax {
        return None;
    }
    let mut params = DenseParams {
        weights: [[0; IN]; OUT],
        biases: [0; OUT],
        input_zero_point,
        requantizers: [build_requantizer(input.0, 1.0, output.0, output.1, qmin, qmax)?; OUT],
    };
    let rows = params.weights.iter_mut().zip(&mut params.biases);
    for (o, ((row, bias), requantizer)) in rows.zip(&mut params.requantizers).enumerate() {
        let column = || weights.iter().map(|from| from[o]);
        if !biases[o].is_finite() || !column().all(f32::is_finite) {
            return None;
        }
        let largest = column().fold(0.0f32, |m, w| m.max(w.abs()));
        let for_bias = f64::from(biases[o]).abs() / (f64::from(input.0) * f64::from(1 << 30));
        let mut scale = (largest / 127.0).max(for_bias as f32);
        if scale == 0.0 {
            scale = 1.0;
        }
        *requantizer = build_requantizer(input.0, scale, output.0, output.1, qmin, qmax)?;
        for (q, w) in row.iter_mut().zip(column()) {
            *q = quantize(w, scale, 0, -127, 127);
        }
        *bias = round_to_i32(f64::from(biases[o]) / (f64::from(input.0) * f64::from(scale)));
    }
    Some(params)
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

/// The Q1.15 twiddle tables of a [`QFft1D`]`<N, HALF>`: `cos(-2πk/N)` and
/// `sin(-2πk/N)` for `k` in `0..N/2`, times 32768, rounded to nearest (ties
/// away from zero) and clamped to `i16` (C++ `buildQFFTTwiddles`). Returns
/// `(cos, sin)`.
///
/// `1.0` (`k = 0`) clamps to 32767, the convention of TFLite and CMSIS-DSP;
/// `-1.0` (the sine at `k = N/4`) is exactly -32768. `cos` and `sin` come from
/// the system math library, as in the C++, so the tables match the C++ ones on
/// the same platform. The same checks on `N` and `HALF` as the layer's apply.
///
/// ```
/// use tinymind::int8::QFft1D;
/// use tinymind::int8::calibration::build_fft_twiddles;
///
/// let (cos, sin) = build_fft_twiddles::<8, 4>();
/// assert_eq!(cos, [32767, 23170, 0, -23170]);
/// assert_eq!(sin, [0, -23170, -32768, -23170]);
/// let fft: QFft1D<'_, 8, 4> = QFft1D { twiddle_cos: &cos, twiddle_sin: &sin };
/// # let _ = fft;
/// ```
pub fn build_fft_twiddles<const N: usize, const HALF: usize>() -> ([i16; HALF], [i16; HALF]) {
    const {
        assert!(N >= 2, "FFT length must be at least 2");
        assert!(N.is_power_of_two(), "FFT length must be a power of two");
        assert!(HALF == N / 2, "HALF must be N / 2");
    }
    // C `lround`, then the C++ clamp to the i16 range.
    let q15 = |x: f64| (x * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
    let mut cos = [0i16; HALF];
    let mut sin = [0i16; HALF];
    for (k, (c, s)) in cos.iter_mut().zip(sin.iter_mut()).enumerate() {
        // The C++ literal 6.283185307179586476925286766559 is TAU as an f64.
        let phase = -core::f64::consts::TAU * k as f64 / N as f64;
        *c = q15(phase.cos());
        *s = q15(phase.sin());
    }
    (cos, sin)
}

/// The two twiddle tables of
/// [`microfrontend::QSignalRfft16`](super::microfrontend::QSignalRfft16)
/// for an FFT of `2 * HALF` points (C++ `buildQSignalRfftTwiddles`,
/// kissfft's `kf_cexp` with `FIXED_POINT=16`): `HALF` values
/// `floor(0.5 + 32767 * cos / sin(-2 pi i / HALF))` for the complex FFT and
/// `QUARTER = HALF / 2` values at phase `-pi ((i + 1) / HALF + 0.5)` for the
/// real-split step, each a (real, imaginary) pair. `HALF` must be a power of
/// two, at least 2; a wrong `QUARTER` is a compile error.
///
/// ```
/// use tinymind::int8::calibration::build_signal_rfft_twiddles;
/// use tinymind::int8::microfrontend::QSignalRfft16;
///
/// let (twiddles, super_twiddles) = build_signal_rfft_twiddles::<4, 2>();
/// assert_eq!(twiddles, [[32767, 0], [0, -32767], [-32767, 0], [0, 32767]]);
/// let fft: QSignalRfft16<'_, 8, 4> = QSignalRfft16 { twiddles: &twiddles, super_twiddles: &super_twiddles };
/// let mut spectrum = [[0i16; 2]; 5];
/// fft.apply(&[1000, 0, 0, 0, 0, 0, 0, 0], &mut spectrum, &mut [[0; 2]; 4]);
/// // An impulse: a flat spectrum of 1000 / 8.
/// assert!(spectrum.iter().all(|&[re, im]| re == 125 && im == 0));
/// ```
pub fn build_signal_rfft_twiddles<const HALF: usize, const QUARTER: usize>()
-> ([[i16; 2]; HALF], [[i16; 2]; QUARTER]) {
    const {
        assert!(
            HALF >= 2 && HALF.is_power_of_two(),
            "HALF must be a power of two, at least 2"
        );
        assert!(QUARTER * 2 == HALF, "QUARTER must be HALF / 2");
    }
    // kissfft's pi, the same double as PI.
    let pi = core::f64::consts::PI;
    let cexp = |phase: f64| {
        [
            (0.5 + 32767.0 * phase.cos()).floor() as i16,
            (0.5 + 32767.0 * phase.sin()).floor() as i16,
        ]
    };
    let half = HALF as f64;
    let twiddles = core::array::from_fn(|i| cexp(-2.0 * pi * i as f64 / half));
    let super_twiddles = core::array::from_fn(|i| cexp(-pi * ((i + 1) as f64 / half + 0.5)));
    (twiddles, super_twiddles)
}

/// Hann window of `N` values in Q1.15, 1.0 stored as 32767 (C++
/// `buildQHannWindow`), for [`QLogMelSpectrogram`]. `periodic` (as
/// `torch.hann_window`'s default) divides by `N`; symmetric by `N - 1`. A window
/// of one sample is 1.0 either way, as in torch.
///
/// ```
/// use tinymind::int8::calibration::build_hann_window;
///
/// assert_eq!(build_hann_window::<4>(true), [0, 16384, 32767, 16384]);
/// ```
pub fn build_hann_window<const N: usize>(periodic: bool) -> [i16; N] {
    if N == 1 {
        return [32767; N];
    }
    let denominator = if periodic { N } else { N.wrapping_sub(1) } as f64;
    core::array::from_fn(|i| {
        let w = 0.5 - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / denominator).cos();
        // C `lround`, then the C++ clamp at 32767.
        (w * 32768.0).round().min(32767.0) as i16
    })
}

/// A frequency in Hz on the HTK mel scale (C++ `qmelHzToMel`), the scale
/// [`build_mel_filterbank`] spaces its filters on.
pub fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// The frequency in Hz of an HTK mel value (C++ `qmelMelToHz`), the inverse
/// of [`hz_to_mel`]. With [`build_band_edges_from_hz`], mel-spaced band edges
/// for a [`QBandEnergies`]:
///
/// ```
/// use tinymind::int8::calibration::{build_band_edges_from_hz, hz_to_mel, mel_to_hz};
///
/// // 8 bands of a 256-point FFT at 3.2 kHz, from 5 to 1,600 Hz.
/// let (low, high) = (hz_to_mel(5.0), hz_to_mel(1600.0));
/// let hz: [f64; 9] = std::array::from_fn(|j| mel_to_hz(low + (high - low) * j as f64 / 8.0));
/// let edges = build_band_edges_from_hz::<256, 9>(3200.0, &hz);
/// assert_eq!(edges, [1, 10, 20, 32, 46, 63, 81, 103, 128]);
/// ```
pub fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// The float weight of FFT bin `bin` in mel band `band` (C++
/// `qmelFilterWeight`): torchaudio's triangular filters on the HTK mel scale,
/// unnormalized (`melscale_fbanks` with `norm=None`, `mel_scale="htk"`). Band
/// `m` rises from mel point `m` to `m + 1` and falls to `m + 2`, the
/// `bands + 2` points evenly spaced in mel from `f_min` to `f_max`.
pub fn mel_filter_weight(
    n_fft: usize,
    sample_rate: f64,
    bands: usize,
    f_min: f64,
    f_max: f64,
    band: usize,
    bin: usize,
) -> f64 {
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let step = (mel_max - mel_min) / (bands + 1) as f64;
    let lower = mel_to_hz(mel_min + step * band as f64);
    let center = mel_to_hz(mel_min + step * (band + 1) as f64);
    let upper = mel_to_hz(mel_min + step * (band + 2) as f64);
    let f = bin as f64 * sample_rate / n_fft as f64;
    let rising = (f - lower) / (center - lower);
    let falling = (upper - f) / (upper - center);
    let w = if rising < falling { rising } else { falling };
    if w > 0.0 { w } else { 0.0 }
}

/// The filter tables of a [`QLogMelSpectrogram`] with `BANDS` bands, from
/// [`build_mel_filterbank`]: borrow `band_start`, `band_length` and
/// [`weights`](Self::weights) into the layer.
#[derive(Clone, Debug)]
pub struct MelFilterbank<const BANDS: usize, const CAP: usize> {
    /// The first FFT bin of each band.
    pub band_start: [u16; BANDS],
    /// How many bins each band covers (0 for a band too narrow to reach a
    /// bin, which always reads the layer's `log_floor`).
    pub band_length: [u16; BANDS],
    /// The Q0.16 weights, band after band; only the first
    /// [`len`](Self::len) are used.
    pub weight_storage: [u16; CAP],
    /// How many entries of `weight_storage` the bands use.
    pub len: usize,
}

impl<const BANDS: usize, const CAP: usize> MelFilterbank<BANDS, CAP> {
    /// The weights the bands use, for [`QLogMelSpectrogram::weights`].
    pub fn weights(&self) -> &[u16] {
        self.weight_storage
            .get(..self.len)
            .unwrap_or(&self.weight_storage)
    }
}

/// Build a [`QLogMelSpectrogram`]'s filter tables for an `N`-point FFT at
/// `sample_rate` (C++ `buildQMelFilterbank`): `BANDS` triangular filters from
/// `f_min` to `f_max` Hz ([`mel_filter_weight`]), each covering the bins whose
/// rounded Q0.16 weight is nonzero. `None` if the weights need more than
/// `CAP` entries (`2 * (N / 2 + 1)` always suffices: each bin lies in at most
/// two bands).
///
/// The starts and lengths are 16-bit, so an FFT of more than 65,535 bins
/// (`N / 2 + 1`) does not compile, as with [`QLogMelSpectrogram`] (the C++
/// returns 0).
///
/// ```
/// use tinymind::int8::calibration::build_mel_filterbank;
///
/// // 256-point frames at 16 kHz, 32 bands from 20 Hz to 8 kHz.
/// let fb = build_mel_filterbank::<256, 32, 258>(16000.0, 20.0, 8000.0).unwrap();
/// assert_eq!(fb.weights().len(), fb.band_length.iter().map(|&l| usize::from(l)).sum::<usize>());
/// ```
///
/// One bin more than the tables hold:
///
/// ```compile_fail,E0080
/// use tinymind::int8::calibration::build_mel_filterbank;
///
/// let fb = build_mel_filterbank::<131070, 1, 1>(16000.0, 0.0, 16000.0);
/// ```
pub fn build_mel_filterbank<const N: usize, const BANDS: usize, const CAP: usize>(
    sample_rate: f64,
    f_min: f64,
    f_max: f64,
) -> Option<MelFilterbank<BANDS, CAP>> {
    const {
        assert!(
            N / 2 < 65535,
            "at most 65535 bins (N / 2 + 1): the band tables are 16-bit"
        )
    };
    if ![sample_rate, f_min, f_max].iter().all(|hz| hz.is_finite()) {
        return None;
    }
    let bins = N / 2 + 1;
    let weight = |m: usize, k: usize| {
        (mel_filter_weight(N, sample_rate, BANDS, f_min, f_max, m, k) * 65536.0).round() as i64
    };
    let mut fb = MelFilterbank {
        band_start: [0; BANDS],
        band_length: [0; BANDS],
        weight_storage: [0; CAP],
        len: 0,
    };
    for m in 0..BANDS {
        let mut first = bins;
        let mut last = 0;
        for k in 0..bins {
            if weight(m, k) > 0 {
                first = first.min(k);
                last = k;
            }
        }
        if first == bins {
            continue;
        }
        let length = last - first + 1;
        let slots = fb.weight_storage.get_mut(fb.len..fb.len + length)?;
        for (slot, k) in slots.iter_mut().zip(first..=last) {
            *slot = weight(m, k).min(65535) as u16;
        }
        fb.band_start[m] = first as u16;
        fb.band_length[m] = length as u16;
        fb.len += length;
    }
    Some(fb)
}

/// Orthonormal DCT-II matrix in Q1.15 for [`QMfcc`] (C++ `buildQDctMatrix`):
/// row `c` is `cos(π / M * (m + 1/2) * c)` times `sqrt(1 / M)` for `c = 0` and
/// `sqrt(2 / M)` otherwise, `M = BANDS` (torchaudio's `create_dct` with
/// `norm="ortho"`).
///
/// ```
/// use tinymind::int8::calibration::build_dct_matrix;
///
/// assert_eq!(build_dct_matrix::<2, 2>(), [[23170, 23170], [23170, -23170]]);
/// ```
pub fn build_dct_matrix<const BANDS: usize, const COEFFS: usize>() -> [[i16; BANDS]; COEFFS] {
    let m = BANDS as f64;
    core::array::from_fn(|c| {
        let scale = (if c == 0 { 1.0 } else { 2.0 } / m).sqrt();
        core::array::from_fn(|b| {
            let v = scale * (core::f64::consts::PI / m * (b as f64 + 0.5) * c as f64).cos();
            (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
        })
    })
}

/// Bin edges for [`QBandEnergies`] bands whose edges are the frequencies
/// `edges_hz`, for an `N`-point FFT at `sample_rate` (C++
/// `buildQBandEdgesFromHz`). A band from `f_lo` to `f_hi` covers the bins
/// whose frequency `k * sample_rate / N` lies in `[f_lo, f_hi)`, so an edge
/// `e` becomes `ceil(e * N / sample_rate)`, limited to `0..=N / 2 + 1`. Pass
/// the result to [`bands_from_edges`].
///
/// ```
/// use tinymind::int8::bands_from_edges;
/// use tinymind::int8::calibration::build_band_edges_from_hz;
///
/// // 256-point frames at 3,200 Hz: bins of 12.5 Hz.
/// let edges = build_band_edges_from_hz::<256, 3>(3200.0, &[10.0, 100.0, 1600.1]);
/// assert_eq!(edges, [1, 8, 129]);
/// let (start, length): ([u16; 2], [u16; 2]) = bands_from_edges(&edges);
/// assert_eq!((start, length), ([1, 8], [7, 121]));
/// ```
pub fn build_band_edges_from_hz<const N: usize, const EDGES: usize>(
    sample_rate: f64,
    edges_hz: &[f64; EDGES],
) -> [u16; EDGES] {
    let limit = (N / 2 + 1) as f64;
    edges_hz.map(|hz| {
        let bin = (hz * N as f64 / sample_rate).ceil();
        let bin = if bin < 0.0 { 0.0 } else { bin };
        (if bin > limit { limit } else { bin }) as u16
    })
}

/// `EDGES` bin edges (one more than there are bands) spaced geometrically
/// from `first_bin` to `end_bin`, one past the last bin, each band at least
/// one bin wide, for [`bands_from_edges`] (C++ `buildQLogSpacedBandEdges`).
/// With `B = EDGES - 1` bands, edge `j` is
/// `round(first_bin * (end_bin / first_bin)^(j / B))`, pushed up past the
/// edge before it and then, from the top down, pulled below the edge after
/// it. `None` if `first_bin` is 0 or there are fewer bins than bands (the C++
/// returns `false`).
///
/// ```
/// use tinymind::int8::calibration::build_log_spaced_band_edges;
///
/// assert_eq!(build_log_spaced_band_edges(1, 129), Some([1, 5, 26, 129]));
/// // Too few bins for three bands.
/// assert_eq!(build_log_spaced_band_edges::<4>(1, 3), None);
/// ```
pub fn build_log_spaced_band_edges<const EDGES: usize>(
    first_bin: u16,
    end_bin: u16,
) -> Option<[u16; EDGES]> {
    const { assert!(EDGES >= 2, "at least one band") };
    let bands = EDGES - 1;
    if first_bin == 0 || usize::from(end_bin.checked_sub(first_bin)?) < bands {
        return None;
    }
    let low = f64::from(first_bin);
    let ratio = f64::from(end_bin) / low;
    // usize: pushed-up edges may pass end_bin before the second loop.
    let mut edges = [usize::from(first_bin); EDGES];
    for j in 1..bands {
        let edge = (low * ratio.powf(j as f64 / bands as f64) + 0.5).floor() as usize;
        edges[j] = edge.max(edges[j - 1] + 1);
    }
    edges[bands] = usize::from(end_bin);
    for j in (1..bands).rev() {
        edges[j] = edges[j].min(edges[j + 1] - 1);
    }
    Some(edges.map(|e| e as u16))
}

/// Build [`QDiagGaussianAnomaly`] tables from a float fit (C++
/// `buildQDiagGaussianAnomaly`). Returns `(means, precision, bias)`, or `None`
/// if the fit has no usable tables: `input_scale` is not a positive finite
/// number, a weight is negative, infinite or a NaN, a mean is not finite on the
/// grid, a floored variance is not a positive finite number, or
/// `min_variance_lsb2` is a NaN. A weight of 0 gives a component that never wins.
///
/// - `means`, `variances`: per component and feature, in the features' real
///   units (scikit-learn: `means_` and `covariances_` with
///   `covariance_type="diag"`)
/// - `weights`: the mixture weights `pi_k` (`weights_`)
/// - `input_scale`, `input_zero_point`: the features' int8 grid,
///   `real = scale * (q - zero_point)`
/// - `min_variance_lsb2`: floor on every variance in LSB^2, so a feature that
///   barely moved in the fit does not dominate the score (0.25, half an LSB,
///   is a reasonable floor)
///
/// Means are rounded onto the grid (so a mean is off by up to half an LSB);
/// the bias uses the floored variances.
///
/// ```
/// use tinymind::int8::QDiagGaussianAnomaly;
/// use tinymind::int8::calibration::build_diag_gaussian_anomaly;
///
/// let (means, precision, bias) =
///     build_diag_gaussian_anomaly(&[[0.5]], &[[0.01]], &[1.0], 0.1, 0, 0.25).unwrap();
/// assert_eq!(means, [[5]]);
/// assert_eq!(precision, [[8388608]]); // variance 1 LSB^2
/// let model = QDiagGaussianAnomaly { means: &means, precision: &precision, bias: &bias };
/// assert_eq!(model.score(&[5]) - model.score(&[7]), -2 * 256);
/// // A fit that failed:
/// assert!(build_diag_gaussian_anomaly(&[[0.5]], &[[0.01]], &[f64::NAN], 0.1, 0, 0.25).is_none());
/// ```
#[allow(clippy::type_complexity)]
pub fn build_diag_gaussian_anomaly<const F: usize, const K: usize>(
    means: &[[f64; F]; K],
    variances: &[[f64; F]; K],
    weights: &[f64; K],
    input_scale: f32,
    input_zero_point: i32,
    min_variance_lsb2: f64,
) -> Option<([[i8; F]; K], [[u32; F]; K], [i32; K])> {
    let pi = core::f64::consts::PI;
    let scale = f64::from(input_scale);
    if !(scale > 0.0 && scale.is_finite()) || min_variance_lsb2.is_nan() {
        return None;
    }
    let mut means_out = [[0i8; F]; K];
    let mut precision_out = [[0u32; F]; K];
    let mut bias_out = [0i32; K];
    for k in 0..K {
        if !(weights[k] >= 0.0 && weights[k].is_finite()) {
            return None;
        }
        let mut b = -weights[k].ln();
        for f in 0..F {
            let mean_lsb = means[k][f] / scale;
            let mut variance_lsb = variances[k][f] / (scale * scale);
            if variance_lsb < min_variance_lsb2 {
                variance_lsb = min_variance_lsb2;
            }
            if !(mean_lsb.is_finite() && variance_lsb > 0.0 && variance_lsb.is_finite()) {
                return None;
            }
            let q = mean_lsb.round() + f64::from(input_zero_point);
            means_out[k][f] = round_to_range(q, -128, 127) as i8;
            let p = (16_777_216.0 / (2.0 * variance_lsb)).round();
            precision_out[k][f] = p.clamp(1.0, 4_294_967_295.0) as u32;

            b += 0.5 * (2.0 * pi * variance_lsb * scale * scale).ln();
        }
        bias_out[k] = round_to_i32(b * 256.0);
    }
    Some((means_out, precision_out, bias_out))
}

/// Build [`QGaussianAnomaly`] tables from a float fit (C++
/// `buildQGaussianAnomaly`). Returns `(whitening, offset, shift, bias)`, or
/// `None` if a regularized covariance is not positive definite and finite, a
/// whitening matrix needs a scale below 2^4 (a variance below about 2^-22
/// LSB^2), `input_scale` is not a positive finite number, a weight is negative,
/// infinite or a NaN, or a mean is not finite on the grid or makes an offset
/// overflow an `f64`. A weight of 0 gives a component that never wins.
///
/// - `means`: per component and feature, in the features' real units
///   (scikit-learn: `means_` with `covariance_type="full"`)
/// - `covariances`: per component, the `F x F` covariance matrix in real
///   units squared (`covariances_`); only the lower triangles are read
/// - `weights`: the mixture weights `pi_k` (`weights_`)
/// - `input_scale`, `input_zero_point`: the features' int8 grid,
///   `real = scale * (q - zero_point)`
/// - `regularization_lsb2`: added to every variance, in LSB^2, before the
///   factorization, so a direction the fit barely saw moving does not
///   dominate the score (scikit-learn's `reg_covar`, in grid units).
///   Features that sum to a constant leave the covariance singular and need
///   it; 0.01 is a reasonable value for int8 features.
///
/// Each `W_k` is scaled by `2^s_k`, the largest power of two (up to 2^30)
/// that keeps all of its entries in `i16`; a mean far off the grid has its
/// offsets clamped to ±2^30. `W` is `F * (F + 1) / 2`.
///
/// ```
/// use tinymind::int8::QGaussianAnomaly;
/// use tinymind::int8::calibration::build_gaussian_anomaly;
///
/// // Two features that move together: x1 = x0 plus a little noise.
/// let (whitening, offset, shift, bias) = build_gaussian_anomaly::<2, 1, 3>(
///     &[[0.0, 0.0]],
///     &[[[1.0, 0.99], [0.99, 1.0]]],
///     &[1.0],
///     0.1,
///     0,
///     0.01,
/// )
/// .unwrap();
/// let model = QGaussianAnomaly { whitening: &whitening, offset: &offset, shift: &shift, bias: &bias };
/// // Both features 10 LSB up is usual; one up and one down is not (about
/// // 100 nats more: 10 sqrt(2) LSB across a direction with variance 1 LSB^2).
/// let (usual, unusual) = (model.score(&[10, 10]), model.score(&[10, -10]));
/// assert!(unusual - usual > 95 * 256);
/// ```
#[allow(clippy::type_complexity)]
pub fn build_gaussian_anomaly<const F: usize, const K: usize, const W: usize>(
    means: &[[f64; F]; K],
    covariances: &[[[f64; F]; F]; K],
    weights: &[f64; K],
    input_scale: f32,
    input_zero_point: i32,
    regularization_lsb2: f64,
) -> Option<([[i16; W]; K], [[i32; F]; K], [u8; K], [i32; K])> {
    const { assert!(W == F * (F + 1) / 2, "W must be F * (F + 1) / 2") };
    let pi = core::f64::consts::PI;
    let scale = f64::from(input_scale);
    if !(scale > 0.0 && scale.is_finite()) {
        return None;
    }
    let at = |i: usize, j: usize| i * (i + 1) / 2 + j;
    let pow2 = |s: i32| f64::from_bits(((1023 + s) as u64) << 52);
    let mut whitening_out = [[0i16; W]; K];
    let mut offset_out = [[0i32; F]; K];
    let mut shift_out = [0u8; K];
    let mut bias_out = [0i32; K];
    // Packed lower triangles: L in LSB units, its inverse in 1/LSB.
    let mut l = [0f64; W];
    let mut inv = [0f64; W];
    for k in 0..K {
        if !(weights[k] >= 0.0 && weights[k].is_finite()) {
            return None;
        }
        let sigma = &covariances[k];
        // Cholesky, Sigma / scale^2 + reg I = L L^T.
        let mut log_determinant = 0.0; // of the covariance in real units
        for i in 0..F {
            for j in 0..=i {
                let mut v = sigma[i][j] / (scale * scale);
                if i == j {
                    v += regularization_lsb2;
                }
                for m in 0..j {
                    v -= l[at(i, m)] * l[at(j, m)];
                }
                if i == j {
                    if !(v > 0.0 && v.is_finite()) {
                        return None;
                    }
                    l[at(i, i)] = v.sqrt();
                    log_determinant += (v * scale * scale).ln();
                } else {
                    l[at(i, j)] = v / l[at(j, j)];
                }
            }
        }
        // W = L^-1, lower triangular, by forward substitution per column.
        for j in 0..F {
            inv[at(j, j)] = 1.0 / l[at(j, j)];
            for i in j + 1..F {
                let mut v = 0.0;
                for m in j..i {
                    v += l[at(i, m)] * inv[at(m, j)];
                }
                inv[at(i, j)] = -v / l[at(i, i)];
            }
        }
        // One scale for the whole matrix: the largest power of two (up to
        // 2^30) that keeps every entry in i16.
        let mut largest = 0.0f64;
        for &e in &inv {
            if e.abs() > largest {
                largest = e.abs();
            }
        }
        let mut s = 30;
        while s >= 4 && (largest * pow2(s)).round() > 32767.0 {
            s -= 1;
        }
        if s < 4 {
            return None;
        }
        for i in 0..F {
            let mut o = 0.0;
            for j in 0..=i {
                let q = (inv[at(i, j)] * pow2(s)).round();
                whitening_out[k][at(i, j)] = q as i16;
                o += q * (means[k][j] / scale + f64::from(input_zero_point));
            }
            // Every mean enters the row of its own feature, whose diagonal
            // entry may have rounded to 0: 0 times infinity is a NaN.
            if !o.is_finite() {
                return None;
            }
            let limit = 1 << 30;
            offset_out[k][i] = round_to_range(o, -limit, limit);
        }
        shift_out[k] = (2 * s - 7) as u8;
        let b = -weights[k].ln() + 0.5 * (F as f64 * (2.0 * pi).ln() + log_determinant);
        bias_out[k] = round_to_i32(b * 256.0);
    }
    Some((whitening_out, offset_out, shift_out, bias_out))
}

/// Build a [`QReconstructionError`] from the grids of an autoencoder's input
/// and output, `real = scale * (q - zero_point)` (C++
/// `buildQReconstructionError`).
///
/// `None` when a scale is not a positive finite number, when the input's
/// scale is more than 8 times the output's (the output cannot then cover the
/// input's range, so the network cannot copy it), or when it is less than
/// 2^-21 of it.
///
/// ```
/// use tinymind::int8::calibration::build_reconstruction_error;
///
/// // Pixels on a 1/255 grid, and a sigmoid's 1/256 grid.
/// let model = build_reconstruction_error(1.0 / 255.0, -128i8, 1.0 / 256.0, -128).unwrap();
/// assert_eq!(model.multiplier, 1_052_688);
/// // 254 / 255 is 254.996 output steps, which the sigmoid writes as 255.
/// assert_eq!(model.score(&[-128, 126], &[-128, 127]), 0);
/// assert!(build_reconstruction_error(1.0, 0i8, 0.1, 0).is_none()); // 10 to 1
/// ```
pub fn build_reconstruction_error<T: ReconstructionValue>(
    input_scale: f32,
    input_zero_point: T,
    output_scale: f32,
    output_zero_point: T,
) -> Option<QReconstructionError<T>> {
    let usable = |scale: f32| scale > 0.0 && scale.is_finite();
    if !usable(input_scale) || !usable(output_scale) {
        return None;
    }
    let m = (1_048_576.0 * f64::from(input_scale) / f64::from(output_scale) + 0.5).floor();
    (1.0..=8_388_608.0)
        .contains(&m)
        .then_some(QReconstructionError {
            multiplier: m as i32,
            input_zero_point,
            output_zero_point,
        })
}

/// Symmetric per-channel int4 quantization of a `[C][N]` float matrix (C++
/// `quantizeInt4PerChannel`): `scale_c = max_i |w[c][i]| / 7` (in `f32`) and
/// `q = round(w / scale_c)` in `-7..=7`, the symmetric range (-8 is not
/// used). A channel of zeros, or of weights too small for a scale above zero, gets
/// scale 1 and all-zero codes. A channel with a NaN gets the scale NaN, which
/// [`build_requantizer`] refuses; the C++ leaves the NaN out. Returns the
/// codes (pack them with [`pack_int4`](super::pack_int4)) and the scales.
///
/// ```
/// use tinymind::int8::calibration::quantize_int4_per_channel;
///
/// let (codes, scales) = quantize_int4_per_channel(&[[3.5, -1.25, 0.5], [0.0; 3]]);
/// assert_eq!(scales, [0.5, 1.0]);
/// assert_eq!(codes, [[7, -3, 1], [0; 3]]); // -2.5 rounds away from zero
/// ```
pub fn quantize_int4_per_channel<const C: usize, const N: usize>(
    weights: &[[f32; N]; C],
) -> ([[i8; N]; C], [f32; C]) {
    let mut codes = [[0i8; N]; C];
    let mut scales = [0f32; C];
    for ((row, scale), w) in codes.iter_mut().zip(scales.iter_mut()).zip(weights) {
        let mut largest = 0.0f32;
        for &v in w {
            let a = v.abs();
            if a > largest {
                largest = a;
            }
        }
        *scale = if w.iter().any(|v| v.is_nan()) {
            f32::NAN
        } else {
            above_zero(largest / 7.0)
        };
        for (q, &v) in row.iter_mut().zip(w) {
            // C `lround` on the double quotient, then the clamp to -7..=7.
            *q = (f64::from(v) / f64::from(*scale)).round().clamp(-7.0, 7.0) as i8;
        }
    }
    (codes, scales)
}

/// The 256-entry half-size table of one box dimension for
/// [`QDetectionParams`](super::detection::QDetectionParams) (C++
/// `buildQDetectionHalfSizeTable`): entry `k` is `0.5 * exp(v / size_scale)`
/// for the int8 value `k - 128` dequantized to `f32` as `v`, the quotient and
/// `exp` in `f64`, as TFLite Micro decodes. `size_scale` is TFLite's
/// `h_scale` or `w_scale`.
///
/// `None` for a scale that is not finite and above zero.
///
/// ```
/// use tinymind::int8::calibration::build_detection_half_size_table;
///
/// let table = build_detection_half_size_table(0.05, 0, 5.0).unwrap();
/// assert_eq!(table[128], 0.5); // the value 0: 0.5 * exp(0)
/// ```
pub fn build_detection_half_size_table(
    box_scale: f32,
    box_zero_point: i32,
    size_scale: f32,
) -> Option<[f64; 256]> {
    check_scales(&[box_scale, size_scale])?;
    Some(core::array::from_fn(|k| {
        let value = box_scale * offset_from(k as i32 - 128, box_zero_point);
        0.5 * (f64::from(value) / f64::from(size_scale)).exp()
    }))
}

/// The 256-entry center table of one box coordinate for
/// [`QDetectionParams`](super::detection::QDetectionParams) (C++
/// `buildQDetectionCenterTable`): entry `k` is `v / center_scale` for the
/// int8 value `k - 128` dequantized to `f32` as `v`, the quotient in `f64`.
/// `center_scale` is TFLite's `y_scale` or `x_scale`.
///
/// `None` for a scale that is not finite and above zero.
pub fn build_detection_center_table(
    box_scale: f32,
    box_zero_point: i32,
    center_scale: f32,
) -> Option<[f64; 256]> {
    check_scales(&[box_scale, center_scale])?;
    Some(core::array::from_fn(|k| {
        let value = box_scale * offset_from(k as i32 - 128, box_zero_point);
        f64::from(value) / f64::from(center_scale)
    }))
}

/// The smallest int8 score whose dequantized value is at least `threshold`
/// (TFLite keeps scores `>= threshold`), or 128 when none is (C++
/// `qDetectionScoreThreshold`).
///
/// ```
/// use tinymind::int8::calibration::detection_score_threshold;
///
/// // Scores on the logistic grid (1/256, -128): 0.3 keeps -51 and up.
/// assert_eq!(detection_score_threshold(1.0 / 256.0, -128, 0.3), -51);
/// assert_eq!(detection_score_threshold(1.0 / 256.0, -128, 1.0), 128);
/// ```
pub fn detection_score_threshold(score_scale: f32, score_zero_point: i32, threshold: f32) -> i32 {
    (-128..=127)
        .find(|&v| score_scale * offset_from(v, score_zero_point) >= threshold)
        .unwrap_or(128)
}

/// [`quantize_multiplier`] for a ratio of either sign: the magnitude's pair
/// with the multiplier negated for a negative ratio (C++
/// `signedQuantizeMultiplier`).
fn signed_quantize_multiplier(ratio: f64) -> (i32, i32) {
    let magnitude = if ratio < 0.0 { -ratio } else { ratio };
    let (m, shift) = quantize_multiplier(magnitude);
    // quantize_multiplier's multiplier is 0 or at least 2^30: no overflow.
    (if ratio < 0.0 { m.wrapping_neg() } else { m }, shift)
}

/// The coefficients of a diagonal state-space layer
/// ([`QStateSpace1D`](super::QStateSpace1D),
/// [`QSelectiveStateSpace1D`](super::QSelectiveStateSpace1D)), from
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

/// The gate of a [`QSelectiveStateSpace1D`](super::QSelectiveStateSpace1D)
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

/// Quantize a [`QLayerNorm1D`] `gamma` to Q1.14 (C++ `quantizeLayerNormGamma`):
/// `round(gamma * 2^14)`, saturated to `i16`. Fills as many entries as both
/// slices hold.
pub fn quantize_layer_norm_gamma(gamma: &[f32], out: &mut [i16]) {
    for (o, &g) in out.iter_mut().zip(gamma) {
        *o = round_to_range(f64::from(g) * f64::from(1 << 14), -32768, 32767) as i16;
    }
}

/// Quantize a [`QLayerNorm1D`] `beta` to output codes (C++
/// `quantizeLayerNormBeta`): `round(beta / output_scale)`. Fills as many
/// entries as both slices hold.
pub fn quantize_layer_norm_beta(beta: &[f32], output_scale: f32, out: &mut [i32]) {
    for (o, &b) in out.iter_mut().zip(beta) {
        *o = round_to_i32(f64::from(b) / f64::from(output_scale));
    }
}

/// A [`QLayerNorm1D`]'s `(output_multiplier, output_shift)` (C++
/// `buildQLayerNormOutputParams`): [`quantize_multiplier`] of
/// `1 / (2^28 * output_scale)`, which undoes the Q?.28 of the normalized value
/// times `gamma`.
///
/// `None` for a scale that is not finite and above zero.
pub fn build_layer_norm_output_params(output_scale: f32) -> Option<(i32, i32)> {
    check_scales(&[output_scale])?;
    Some(quantize_multiplier(
        1.0 / (f64::from(1u32 << 28) * f64::from(output_scale)),
    ))
}

/// A [`QLayerNorm1D`]'s `epsilon_q` (C++ `quantizeLayerNormEpsilon`):
/// `round(epsilon / input_scale^2)`, at least 1 (also for a scale whose
/// square is not positive), so a constant row never divides by zero, and at
/// most `i32::MAX`.
pub fn quantize_layer_norm_epsilon(epsilon: f32, input_scale: f32) -> i32 {
    let s2 = f64::from(input_scale) * f64::from(input_scale);
    if s2 <= 0.0 {
        return 1;
    }
    round_to_range(f64::from(epsilon) / s2, 1, i32::MAX)
}

/// The fixed sinusoidal positional encoding of "Attention Is All You Need"
/// for a [`QPositionalEncoding1D`] (C++ `sinusoidalPositionalTable`), in
/// `f32`: `out[pos * dim + 2i] = sin(pos / 10000^(2i / dim))` and
/// `out[pos * dim + 2i + 1] = cos(...)`, for `pos < seq_len` and as many
/// entries as `out` holds. Quantize it onto the table's grid before use.
pub fn sinusoidal_positional_table(seq_len: usize, dim: usize, out: &mut [f32]) {
    let positions = (0..seq_len).flat_map(|pos| (0..dim).map(move |i| (pos, i)));
    for (o, (pos, i)) in out.iter_mut().zip(positions) {
        let pair = i / 2;
        let exponent = (2 * pair) as f32 / dim as f32;
        let denom = 10000.0f32.powf(exponent);
        let angle = pos as f32 / denom;
        *o = if i & 1 == 0 { angle.sin() } else { angle.cos() };
    }
}

/// The exp table of a LUT softmax over scores on a grid of `input_scale`
/// (C++ `buildQSoftmaxExpLUT`): entry `i` is `exp((i - 255) * input_scale)`
/// in Q2.30 (`2^30` is 1.0), rounded half away from zero; index it with
/// [`softmax_lut_index`](super::softmax_lut_index). Used by
/// [`QAttentionSoftmax1D`](super::QAttentionSoftmax1D) and
/// [`QCausalAttentionSoftmax1D`](super::QCausalAttentionSoftmax1D).
///
/// `None` for a scale that is not finite and above zero.
pub fn build_softmax_exp_lut(input_scale: f32) -> Option<[i32; super::SOFTMAX_EXP_LUT_SIZE]> {
    check_scales(&[input_scale])?;
    let scale = f64::from(1u32 << 30);
    Some(core::array::from_fn(|idx| {
        let diff = idx as i32 - 255;
        let q = (f64::from(diff) * f64::from(input_scale)).exp() * scale;
        let q = q.clamp(0.0, 2_147_483_647.0);
        q.round() as i32
    }))
}

/// `1 / sqrt(n)` (C++ `qAttentionInvSqrt`), the factor a softmax
/// attention's score requantizer folds in for a projection width `n`.
pub fn attention_inv_sqrt(n: usize) -> f64 {
    1.0 / (n as f64).sqrt()
}

/// One batch-norm channel's scale, `gamma / sqrt(variance + epsilon)`, in
/// `f32` as the C++ builders compute it.
fn batch_norm_scale(gamma: f32, variance: f32, epsilon: f32) -> f32 {
    gamma / (variance + epsilon).sqrt()
}

/// A [`QBatchNorm1D`]'s or [`QBatchNorm2D`]'s per-channel parameters from
/// the float batch-norm constants (C++ `buildQBatchNormChannelParams`):
/// channel `c`'s scale `s = gamma / sqrt(variance + epsilon)` (in `f32`),
/// [`quantize_multiplier`] of `s * input_scale / output_scale` (in `f64`),
/// and `bias_addend = round((beta - s * mean) / output_scale)`. `None` also for a
/// channel whose scale or offset is not finite, as with a negative variance.
///
/// [`QBatchNorm1D`]: super::QBatchNorm1D
/// [`QBatchNorm2D`]: super::QBatchNorm2D
pub fn build_batch_norm_params<const C: usize>(
    gamma: &[f32; C],
    beta: &[f32; C],
    mean: &[f32; C],
    variance: &[f32; C],
    epsilon: f32,
    input_scale: f32,
    output_scale: f32,
) -> Option<[QBatchNormChannelParams; C]> {
    check_scales(&[input_scale, output_scale])?;
    let mut params = [QBatchNormChannelParams::default(); C];
    for (c, out) in params.iter_mut().enumerate() {
        let scale = batch_norm_scale(gamma[c], variance[c], epsilon);
        let ratio = f64::from(scale) * f64::from(input_scale) / f64::from(output_scale);
        let (multiplier, shift) = quantize_multiplier(ratio);
        let offset = beta[c] - scale * mean[c];
        if !scale.is_finite() || !offset.is_finite() {
            return None;
        }
        *out = QBatchNormChannelParams {
            multiplier,
            shift,
            bias_addend: round_to_i32(f64::from(offset) / f64::from(output_scale)),
        };
    }
    Some(params)
}

/// Fold a batch norm into the convolution before it, in place (C++
/// `foldBatchNorm`): with `s = gamma / sqrt(variance + epsilon)` per
/// filter, every weight of filter `f` becomes `w * s` and its bias `(b -
/// mean) * s + beta`, all in `f32`. `weights` holds the `F` filters one
/// after another (OHWI, the layout of the int8 convolutions), so its length
/// must be a multiple of `F`; otherwise nothing changes and the result is
/// `false`. Pass zero biases for a convolution without them. The folded
/// float weights and biases are then quantized as any others.
pub fn fold_batch_norm<const F: usize>(
    weights: &mut [f32],
    biases: &mut [f32; F],
    gamma: &[f32; F],
    beta: &[f32; F],
    mean: &[f32; F],
    variance: &[f32; F],
    epsilon: f32,
) -> bool {
    let per_filter = match weights.len().checked_div(F) {
        Some(n) if n * F == weights.len() => n,
        _ => return false,
    };
    for f in 0..F {
        let scale = batch_norm_scale(gamma[f], variance[f], epsilon);
        if let Some(filter) = weights.get_mut(f * per_filter..(f + 1) * per_filter) {
            for w in filter {
                *w *= scale;
            }
        }
        biases[f] = (biases[f] - mean[f]) * scale + beta[f];
    }
    true
}

/// Parameters of the integer bridge from the int8 grid `(scale,
/// zero_point)` into the Q format `Q` (C++ `buildAffineToQValueIntParams`):
/// [`quantize_multiplier`] of `scale * 2^FRAC` (in `f64`).
///
/// `None` for a scale that is not finite and above zero.
pub fn build_affine_to_qvalue_int_params<Q: QFormat>(
    scale: f32,
    zero_point: i32,
) -> Option<AffineToQValueIntParams> {
    check_scales(&[scale])?;
    let frac = (1u64 << Q::FRAC) as f64;
    let (multiplier, shift) = quantize_multiplier(f64::from(scale) * frac);
    Some(AffineToQValueIntParams {
        multiplier,
        shift,
        zero_point,
    })
}

/// Parameters of the integer bridge from the Q format `Q` onto the int8
/// grid `(scale, zero_point)` with outputs in `qmin..=qmax` (C++
/// `buildQValueToAffineIntParams`): [`quantize_multiplier`] of `1 / (scale
/// * 2^FRAC)` (in `f64`).
///
/// `None` for a scale that is not finite and above zero.
pub fn build_qvalue_to_affine_int_params<Q: QFormat>(
    scale: f32,
    zero_point: i32,
    qmin: i32,
    qmax: i32,
) -> Option<QValueToAffineIntParams> {
    check_scales(&[scale])?;
    let frac = (1u64 << Q::FRAC) as f64;
    let (multiplier, shift) = quantize_multiplier(1.0 / (f64::from(scale) * frac));
    Some(QValueToAffineIntParams {
        multiplier,
        shift,
        zero_point,
        qmin,
        qmax,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scales that no grid can have.
    const UNUSABLE: [f32; 5] = [0.0, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

    /// Every builder, with 0.5 for each scale but the one numbered `bad`: whether
    /// it gave a result. The order is that of the list in `unusable_scales_are_refused`.
    fn accepted(builder: usize, bad: usize, value: f32) -> bool {
        let s = |k: usize| if k == bad { value } else { 0.5 };
        let four = |k: usize| core::array::from_fn(|g| s(k + g));
        let three = |k: usize| core::array::from_fn(|g| s(k + g));
        let one = [0.5f32];
        match builder {
            0 => build_requantizer(s(0), s(1), s(2), 0, -128, 127).is_some(),
            1 => build_rescaler(s(0), s(1), 0, -128, 127).is_some(),
            2 => build_mul_requantizer(s(0), s(1), s(2), 0, -128, 127).is_some(),
            3 => build_add((s(0), 0), (s(1), 0), (s(2), 0), -128, 127).is_some(),
            4 => build_sigmoid_lut(s(0), 0, s(1), 0).is_some(),
            5 => build_tanh_lut(s(0), 0, s(1), 0).is_some(),
            6 => build_softmax(f64::from(s(0)), f64::from(s(1))).is_some(),
            7 => build_lstm_params(&LstmScales {
                input_scale: s(0),
                hidden_scale: s(1),
                cell_scale: s(2),
                lut_input_scale: s(3),
                input_weight_scales: four(4),
                recurrent_weight_scales: four(8),
            })
            .is_some(),
            8 => build_gru_params(&GruScales {
                input_scale: s(0),
                hidden_scale: s(1),
                lut_input_scale: s(2),
                input_weight_scales: three(3),
                recurrent_weight_scales: three(6),
            })
            .is_some(),
            9 => build_detection_half_size_table(s(0), 0, s(1)).is_some(),
            10 => build_detection_center_table(s(0), 0, s(1)).is_some(),
            11 => build_ssm_params(&one, &one, &one, Some(&one), s(0), s(1), s(2)).is_some(),
            12 => build_selective_gate_params(&one, &one, s(0)).is_some(),
            13 => build_layer_norm_output_params(s(0)).is_some(),
            14 => build_softmax_exp_lut(s(0)).is_some(),
            15 => build_batch_norm_params(&one, &one, &one, &one, 0.001, s(0), s(1)).is_some(),
            16 => build_affine_to_qvalue_int_params::<crate::Q8_8>(s(0), 0).is_some(),
            _ => build_qvalue_to_affine_int_params::<crate::Q8_8>(s(0), 0, -128, 127).is_some(),
        }
    }

    #[test]
    fn unusable_scales_are_refused() {
        // How many scales each builder takes.
        let scales = [3, 2, 3, 3, 2, 2, 2, 12, 9, 2, 2, 3, 1, 1, 1, 2, 1, 1];
        for (builder, count) in scales.into_iter().enumerate() {
            assert!(accepted(builder, usize::MAX, 0.0), "builder {builder}");
            for bad in 0..count {
                for value in UNUSABLE {
                    assert!(
                        !accepted(builder, bad, value),
                        "builder {builder}, scale {bad} = {value}"
                    );
                }
                assert!(accepted(builder, bad, f32::MAX), "builder {builder}");
            }
        }
    }

    /// The int8 layer against the real one, over inputs of the whole range: the largest
    /// error in output steps, less what rounding each weight to 1/127 of its output's
    /// largest explains.
    fn largest_dense_error<const IN: usize, const OUT: usize>(
        weights: &[[f32; OUT]; IN],
        biases: &[f32; OUT],
        input: (f32, i32),
        output: (f32, i32),
    ) -> f64 {
        let params = build_dense(weights, biases, input, output, -128, 127).unwrap();
        let mut worst = 0.0f64;
        for step in 0..=255usize {
            let x: [i8; IN] = core::array::from_fn(|i| ((step * (i + 1)) % 256) as u8 as i8);
            let y = params.layer().forward(&x);
            for o in 0..OUT {
                let real: f64 = (0..IN)
                    .map(|i| {
                        f64::from(weights[i][o]) * f64::from(dequantize(x[i], input.0, input.1))
                    })
                    .sum::<f64>()
                    + f64::from(biases[o]);
                let (low, high) = (
                    dequantize(-128, output.0, output.1),
                    dequantize(127, output.0, output.1),
                );
                let held = real.clamp(f64::from(low), f64::from(high));
                let got = f64::from(dequantize(y[o], output.0, output.1));
                let largest = (0..IN).fold(0.0f32, |m, i| m.max(weights[i][o].abs()));
                let rounding: f64 = (0..IN)
                    .map(|i| f64::from(dequantize(x[i], input.0, input.1)).abs())
                    .sum::<f64>()
                    * f64::from(largest)
                    / 254.0;
                worst = worst.max(((got - held).abs() - rounding) / f64::from(output.0));
            }
        }
        worst
    }

    #[test]
    fn dense_layers_from_real_weights() {
        let (input, output) = ((1.0 / 128.0, 5), (1.0 / 40.0, -20));
        // An ordinary output, one with small weights, one of zeros with a bias, one
        // whose bias is far larger than its weights, and one that saturates.
        let weights = [
            [0.7f32, 0.001, 0.0, 1e-9, 9.0],
            [-0.2, -0.0004, 0.0, -1e-9, 5.0],
            [0.4, 0.0007, 0.0, 0.0, -3.0],
        ];
        let error = largest_dense_error(&weights, &[0.3, 0.5, 1.234, -1.5, 0.25], input, output);
        assert!(error < 0.51, "{error} steps");
        // Small weights beside an ordinary bias still use the whole range.
        let params = build_dense(&weights, &[0.5; 5], input, output, -128, 127).unwrap();
        assert_eq!(params.weights[1], [127, -51, 89]);
        // A bias past the output's range, on every side.
        let error = largest_dense_error(&[[0.5f32, -0.5]], &[1e30, -1e30], input, output);
        assert!(error < 0.51, "{error} steps");
    }

    /// The int8 layer of the sums, followed by the table, against the float layer.
    #[test]
    fn a_tanh_layer_becomes_a_dense_layer_and_a_table() {
        let mut layer = crate::Dense::<f32, crate::Linear, 2, 3>::default();
        layer.set_weights(&[[1.5, -0.75, 0.25], [-0.5, 2.0, 1.0]]);
        layer.set_bias_weights(&[0.125, -0.5, 0.75]);
        let inputs =
            || (-10..=10).flat_map(|a| (-10..=10).map(move |b| [a, b].map(|v| v as f32 / 10.0)));

        let (mut input, mut sums) = (RangeObserver::new(), RangeObserver::new());
        for x in inputs() {
            input.observe_all(&x);
            sums.observe_all(&layer.pre_activations(&x));
        }
        let grid =
            |r: &RangeObserver| affine_params_asymmetric(r.min_value, r.max_value, -128, 127);
        let (input, sums) = (grid(&input).unwrap(), grid(&sums).unwrap());
        let output = (1.0 / 128.0, 0);
        let (weights, biases) = (layer.weights(), layer.bias_weights());
        let int8 = build_dense(&weights, &biases, input, sums, -128, 127).unwrap();
        let table = build_tanh_lut(sums.0, sums.1, output.0, output.1).unwrap();

        for x in inputs() {
            let q = int8
                .layer()
                .forward(&x.map(|v| quantize(v, input.0, input.1, -128, 127)));
            for (q, sum) in q.into_iter().zip(layer.pre_activations(&x)) {
                let y = dequantize(crate::int8::apply_lut(q, &table), output.0, output.1);
                assert!((y - sum.tanh()).abs() < 0.03, "{x:?}: {y} for tanh {sum}");
            }
        }
    }

    #[test]
    fn dense_layers_refuse_unusable_values() {
        let build = |w: f32, b: f32, input: (f32, i32), output: (f32, i32)| {
            build_dense(&[[0.5, w], [0.5, 0.5]], &[0.5, b], input, output, -128, 127).is_some()
        };
        let good = (0.5, 3);
        assert!(build(0.5, 0.5, good, good));
        assert!(build(0.0, 0.0, good, good) && build(f32::MAX, f32::MAX, good, good));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!build(bad, 0.5, good, good) && !build(0.5, bad, good, good));
        }
        for bad in UNUSABLE {
            assert!(!build(0.5, 0.5, (bad, 3), good) && !build(0.5, 0.5, good, (bad, 3)));
        }
        for bad in [-129, 128] {
            assert!(!build(0.5, 0.5, (0.5, bad), good) && !build(0.5, 0.5, good, (0.5, bad)));
        }
        // The weight scale that this bias asks for is past the largest f32.
        assert!(!build(0.5, f32::MAX, (1e-30, 0), (1e36, 0)));
        assert!(build_dense(&[[0.5]], &[0.0], good, good, 5, 4).is_none());
    }

    /// Constants of a layer that are no numbers, in every place.
    #[test]
    fn constants_that_are_not_finite_are_refused() {
        for value in [f32::NAN, f32::INFINITY] {
            for place in 0..5 {
                let v = |k: usize| [0.5, if k == place { value } else { 0.5 }];
                let ssm = build_ssm_params(&v(0), &v(1), &v(2), Some(&v(3)), 0.5, 0.5, 0.5);
                assert_eq!(ssm.is_some(), place == 4, "state space {place}");
                let gate = build_selective_gate_params(&v(0), &v(1), 0.5);
                assert_eq!(gate.is_some(), place > 1, "gate {place}");
                let norm = build_batch_norm_params(&v(0), &v(1), &v(2), &v(3), 0.001, 0.5, 0.5);
                // An infinite variance only makes the channel's scale 0.
                let harmless = place == 4 || (place == 3 && value.is_infinite());
                assert_eq!(norm.is_some(), harmless, "batch norm {place}");
            }
        }
        // A variance below zero has no root.
        let one = [1.0f32];
        assert!(build_batch_norm_params(&one, &one, &one, &[-1.0], 0.001, 0.5, 0.5).is_none());
    }

    /// A NaN anywhere in the calibration data or the weights reaches the
    /// functions that refuse it.
    #[test]
    fn a_nan_is_not_lost() {
        for at in 0..3 {
            let mut values = [-1.0f32, 2.0, 0.5];
            values[at] = f32::NAN;
            let mut range = RangeObserver::new();
            range.observe_all(&values);
            let (lo, hi) = (range.min_value, range.max_value);
            assert_eq!(affine_params_asymmetric(lo, hi, -128, 127), None);
            assert_eq!(affine_params_symmetric(lo, hi, 127), None);

            let [first, second] = per_channel_symmetric_scales(&[values, [1.27; 3]], 127);
            assert!(build_requantizer(0.5, first, 0.5, 0, -128, 127).is_none());
            assert!(build_requantizer(0.5, second, 0.5, 0, -128, 127).is_some());

            let (codes, [first, second]) = quantize_int4_per_channel(&[values, [1.4; 3]]);
            assert!(first.is_nan());
            assert_eq!((codes[1], second), ([7; 3], 1.4 / 7.0));
        }
        for hz in [
            [f64::NAN, 20.0, 8000.0],
            [16000.0, f64::NAN, 8000.0],
            [16000.0, 20.0, f64::INFINITY],
        ] {
            assert!(build_mel_filterbank::<16, 2, 18>(hz[0], hz[1], hz[2]).is_none());
        }
        assert!(build_mel_filterbank::<16, 2, 18>(16000.0, 20.0, 8000.0).is_some());
    }

    /// Weights so small that their scale is 0 in an `f32` make a channel of zeros, not
    /// a refused model.
    #[test]
    fn a_channel_of_tiny_weights_is_a_channel_of_zeros() {
        let tiny = [f32::from_bits(1), 0.0];
        let scales = per_channel_symmetric_scales(&[tiny, [1.27, 0.0]], 127);
        assert_eq!(scales, [1.0, 1.27 / 127.0]);
        assert_eq!(quantize(tiny[0], scales[0], 0, -127, 127), 0);
        let (codes, scales) = quantize_int4_per_channel(&[tiny, [0.7, 0.0]]);
        assert_eq!((codes, scales), ([[0, 0], [7, 0]], [1.0, 0.7 / 7.0]));
    }

    #[test]
    fn ranges_without_a_scale_are_refused() {
        let params = affine_params_asymmetric;
        assert_eq!(params(0.0, f32::INFINITY, -128, 127), None);
        assert_eq!(params(f32::NEG_INFINITY, 0.0, -128, 127), None);
        assert_eq!(params(-f32::MAX, f32::MAX, -128, 127), None); // too wide
        assert_eq!(params(0.0, f32::from_bits(1), -128, 127), None); // too narrow
        assert_eq!(params(0.0, 1.0, 127, -128), None);
        assert_eq!(params(0.0, 0.0, -128, 127), Some((1.0, -128)));
        assert_eq!(affine_params_symmetric(0.0, f32::INFINITY, 127), None);
        assert_eq!(affine_params_symmetric(0.0, f32::from_bits(1), 127), None);
        assert_eq!(affine_params_symmetric(0.0, 0.0, 127), Some((1.0, 0)));
    }

    /// Zero points for which `q - zero_point` leaves the `i32` range.
    #[test]
    fn zero_points_at_the_ends_of_i32() {
        assert_eq!(dequantize(127, 1.0, i32::MIN), 2_147_483_648.0);
        // tanh and sigmoid of about -2^31 and 2^31 for every input.
        for (zero_point, tanh, sigmoid) in [(i32::MAX, -100, 0), (i32::MIN, 100, 100)] {
            assert_eq!(
                build_tanh_lut(1.0, zero_point, 0.01, 0).unwrap(),
                [tanh; 256]
            );
            assert_eq!(
                build_sigmoid_lut(1.0, zero_point, 0.01, 0).unwrap(),
                [sigmoid; 256]
            );
        }
        let two_31 = 2_147_483_648.0;
        assert_eq!(
            build_detection_center_table(1.0, i32::MIN, 2.0).unwrap()[255],
            two_31 / 2.0
        );
        assert_eq!(
            build_detection_center_table(1.0, i32::MAX, 2.0).unwrap()[0],
            -two_31 / 2.0
        );
        assert_eq!(
            build_detection_half_size_table(1.0, i32::MIN, two_31 as f32).unwrap()[255],
            0.5 * 1f64.exp()
        );
        assert_eq!(detection_score_threshold(1.0, i32::MIN, 0.0), -128);
        assert_eq!(detection_score_threshold(1.0, i32::MAX, 0.0), 128);
        // The widest output range.
        assert_eq!(
            affine_params_asymmetric(0.0, 4_294_967_296.0, i32::MIN, i32::MAX).unwrap(),
            (1.0, i32::MIN)
        );
    }

    // Known answers from tinymind unit_test/quantization.
    #[test]
    fn quantize_multiplier_cases() {
        assert_eq!(quantize_multiplier(0.0), (0, 0));
        // frexp(1.0) = 0.5 * 2^1.
        assert_eq!(quantize_multiplier(1.0), (1 << 30, -1));
        assert_eq!(quantize_multiplier(0.5), (1 << 30, 0));
        // A mantissa that rounds up to 2^31 is renormalised.
        assert_eq!(quantize_multiplier(1.0 - 1e-10), (1 << 30, -1));
        // The shift stays in -31..=31 (tinymind #247); values from the C++.
        assert_eq!(quantize_multiplier(2f64.powi(-31)), (1 << 30, 30));
        assert_eq!(quantize_multiplier(2f64.powi(-32)), (1 << 30, 31));
        assert_eq!(quantize_multiplier(0.75 * 2f64.powi(-32)), (0, 0));
        assert_eq!(quantize_multiplier(2f64.powi(-40)), (0, 0));
        assert_eq!(quantize_multiplier(1e-12), (0, 0));
        assert_eq!(quantize_multiplier(2f64.powi(30)), (1 << 30, -31));
        assert_eq!(quantize_multiplier(2f64.powi(31)), (1 << 30, -31));
        assert_eq!(
            quantize_multiplier(0.75 * 2f64.powi(32)),
            (1_610_612_736, -31)
        );
        assert_eq!(quantize_multiplier(2f64.powi(40)), (1 << 30, -31));
        assert_eq!(quantize_multiplier(1e15), (1_907_348_633, -31));
        // A ratio below 2^-32 rounds every accumulator to 0, so the output is
        // the zero point; a left shift past 31 saturates exactly as 31 does.
        let rq = |(multiplier, shift)| Requantizer {
            multiplier,
            shift,
            zero_point: 3,
            qmin: -128,
            qmax: 127,
        };
        for acc in [i32::MIN, -1 << 20, -2, -1, 0, 1, 2, 1 << 20, i32::MAX] {
            assert_eq!(rq(quantize_multiplier(2f64.powi(-40))).apply(acc), 3);
            assert_eq!(rq((1 << 30, -41)).apply(acc), rq((1 << 30, -31)).apply(acc));
        }
        let unity = build_requantizer(1.0, 1.0, 1.0, 0, -128, 127).unwrap();
        assert_eq!(unity.apply(42), 42);
        let half = build_requantizer(1.0, 0.5, 1.0, 0, -128, 127).unwrap();
        assert_eq!(half.apply(100), 50);
    }

    #[test]
    fn frexp_matches_c() {
        for (x, m, e) in [
            (1.0, 0.5, 1),
            (0.75, 0.75, 0),
            (3.0, 0.75, 2),
            (-3.0, -0.75, 2),
            (f64::MIN_POSITIVE, 0.5, -1021),
            (f64::MIN_POSITIVE / 4.0, 0.5, -1023),
        ] {
            assert_eq!(frexp(x), (m, e), "frexp({x})");
        }
    }

    #[test]
    fn quantize_rounds_half_away_and_saturates() {
        assert_eq!(quantize(0.5, 1.0, 0, -128, 127), 1);
        assert_eq!(quantize(-0.5, 1.0, 0, -128, 127), -1);
        assert_eq!(quantize(1000.0, 1.0, 0, -128, 127), 127);
        assert_eq!(quantize(-1000.0, 1.0, 0, -128, 127), -128);
        assert_eq!(dequantize(-128, 0.5, -128), 0.0);
    }

    #[test]
    fn range_observer_starts_from_its_first_value() {
        let mut obs = RangeObserver::new();
        assert!(!obs.has_data);
        obs.observe(5.0);
        assert_eq!((obs.min_value, obs.max_value), (5.0, 5.0));
        obs.observe_all(&[7.0, 6.0, 2.5]);
        assert_eq!((obs.min_value, obs.max_value), (2.5, 7.0));
        assert!(obs.has_data);
    }

    #[test]
    fn symmetric_params_cover_the_larger_magnitude() {
        assert_eq!(
            affine_params_symmetric(-4.0, 2.0, 127).unwrap(),
            (4.0 / 127.0, 0)
        );
        assert_eq!(
            affine_params_symmetric(-1.0, 3.0, 127).unwrap(),
            (3.0 / 127.0, 0)
        );
        assert_eq!(affine_params_symmetric(0.0, 0.0, 127).unwrap(), (1.0, 0));
        assert_eq!(affine_params_symmetric(-1.0, 1.0, 0).unwrap(), (1.0, 0));
    }
}
