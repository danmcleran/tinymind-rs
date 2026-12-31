//! Activation tables and the softmax.

use super::error::{CalibrationError, check_scale};
use super::scales::{offset_from, quantize_multiplier, saturate_round_to_i8};
use crate::int8::{LUT_SIZE, QSoftmax, SINGLE_ROUNDING};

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

/// Sigmoid lookup table, `1 / (1 + exp(-x))`. An output grid of scale 1/256 and zero point
/// -128 uses the full int8 range.
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQSigmoidLUT")]
pub fn build_sigmoid_lut(
    input_scale: f32,
    input_zero_point: i32,
    output_scale: f32,
    output_zero_point: i32,
) -> Result<[i8; LUT_SIZE], CalibrationError> {
    check_scale("input_scale", input_scale)?;
    check_scale("output_scale", output_scale)?;
    Ok(build_lut(
        input_scale,
        input_zero_point,
        output_scale,
        output_zero_point,
        |x| 1.0 / (1.0 + (-x).exp()),
    ))
}

/// Tanh lookup table. An output grid of scale 1/128 and zero point 0 uses the full int8
/// range.
///
/// An error for a scale that is not finite and above zero.
///
/// ```
/// use tinymind::int8::apply_lut;
/// use tinymind::int8::calibration::{
///     TANH_LUT_OUTPUT_SCALE, affine_params_asymmetric, build_tanh_lut, quantize,
/// };
///
/// // The layer before the tanh gives sums from -4 to 4.
/// let (scale, zero_point) = affine_params_asymmetric(-4.0, 4.0, -128, 127)?;
/// let table = build_tanh_lut(scale, zero_point, TANH_LUT_OUTPUT_SCALE, 0)?;
///
/// // On the device: a sum of 1.0 as int8, and its tanh, 0.76, in steps of 1/128.
/// let sum = quantize(1.0, scale, zero_point, -128, 127);
/// assert_eq!(apply_lut(sum, &table), 98);
/// # Ok::<(), tinymind::int8::calibration::CalibrationError>(())
/// ```
#[doc(alias = "buildQTanhLUT")]
pub fn build_tanh_lut(
    input_scale: f32,
    input_zero_point: i32,
    output_scale: f32,
    output_zero_point: i32,
) -> Result<[i8; LUT_SIZE], CalibrationError> {
    check_scale("input_scale", input_scale)?;
    check_scale("output_scale", output_scale)?;
    Ok(build_lut(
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
/// An error for a scale that is not finite and above zero.
pub fn build_softmax(input_scale: f64, beta: f64) -> Result<QSoftmax, CalibrationError> {
    check_scale("input_scale", input_scale)?;
    check_scale("beta", beta)?;
    const INPUT_INTEGER_BITS: i32 = 5;
    // TFLite Micro's limit, which depends on how it rounds.
    let max_real_multiplier = ((1i64 << if SINGLE_ROUNDING { 30 } else { 31 }) - 1) as f64;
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
    Ok(QSoftmax {
        input_multiplier,
        input_left_shift,
        diff_min: (max_input_rescaled.floor() as i32).saturating_neg(),
    })
}

/// Output scale of the sigmoid LUTs the recurrent cells read: 1/256, with zero point -128.
/// Build them with `build_sigmoid_lut(lut_input_scale, 0, SIGMOID_LUT_OUTPUT_SCALE, -128)`.
#[doc(alias = "kQLstmSigmoidOutputScale")]
pub const SIGMOID_LUT_OUTPUT_SCALE: f32 = 1.0 / 256.0;

/// Output scale of the tanh LUTs the recurrent cells read: 1/128, with zero point 0. Build
/// them with `build_tanh_lut(lut_input_scale, 0, TANH_LUT_OUTPUT_SCALE, 0)`.
#[doc(alias = "kQLstmTanhOutputScale")]
pub const TANH_LUT_OUTPUT_SCALE: f32 = 1.0 / 128.0;
