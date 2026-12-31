//! Layer normalization, positions and attention.

use super::error::{CalibrationError, check_finite, check_scale};
use super::scales::{quantize_multiplier, round_to_i32, round_to_range};
use crate::int8::Multiplier;
#[cfg(doc)]
use crate::int8::{QLayerNorm1D, QPositionalEncoding1D};

/// Quantize a [`QLayerNorm1D`] `gamma` to Q1.14: `round(gamma * 2^14)`, saturated to `i16`.
/// Fills as many entries as both slices hold.
#[doc(alias = "quantizeLayerNormGamma")]
pub fn quantize_layer_norm_gamma(gamma: &[f32], out: &mut [i16]) {
    for (o, &g) in out.iter_mut().zip(gamma) {
        *o = round_to_range(f64::from(g) * f64::from(1 << 14), -32768, 32767) as i16;
    }
}

/// Quantize a [`QLayerNorm1D`] `beta` to output codes: `round(beta / output_scale)`. Fills
/// as many entries as both slices hold.
///
/// An error for a scale that is not finite and above zero and for a `beta` that is not
/// finite; `out` is then unchanged.
#[doc(alias = "quantizeLayerNormBeta")]
pub fn quantize_layer_norm_beta(
    beta: &[f32],
    output_scale: f32,
    out: &mut [i32],
) -> Result<(), CalibrationError> {
    check_scale("output_scale", output_scale)?;
    check_finite("beta", beta)?;
    for (o, &b) in out.iter_mut().zip(beta) {
        *o = round_to_i32(f64::from(b) / f64::from(output_scale));
    }
    Ok(())
}

/// A [`QLayerNorm1D`]'s `output_multiplier` and `output_shift`: [`quantize_multiplier`] of
/// `1 / (2^28 * output_scale)`, which undoes the Q?.28 of the normalized value times
/// `gamma`.
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQLayerNormOutputParams")]
pub fn build_layer_norm_output_params(output_scale: f32) -> Result<Multiplier, CalibrationError> {
    check_scale("output_scale", output_scale)?;
    Ok(quantize_multiplier(
        1.0 / (f64::from(1u32 << 28) * f64::from(output_scale)),
    ))
}

/// A [`QLayerNorm1D`]'s `epsilon_q`: `round(epsilon / input_scale^2)`, at least 1, so that a
/// constant row never divides by zero, and at most `i32::MAX`.
///
/// An error for a scale that is not finite and above zero and for an `epsilon` that is not
/// finite.
#[doc(alias = "quantizeLayerNormEpsilon")]
pub fn quantize_layer_norm_epsilon(
    epsilon: f32,
    input_scale: f32,
) -> Result<i32, CalibrationError> {
    check_scale("input_scale", input_scale)?;
    check_finite("epsilon", &[epsilon])?;
    let s2 = f64::from(input_scale) * f64::from(input_scale);
    Ok(round_to_range(f64::from(epsilon) / s2, 1, i32::MAX))
}

/// The fixed sinusoidal positional encoding of "Attention Is All You Need" for a
/// [`QPositionalEncoding1D`], in `f32`: `out[pos * dim + 2i] = sin(pos / 10000^(2i / dim))`
/// and `out[pos * dim + 2i + 1] = cos(...)`, for `pos < seq_len` and as many entries as
/// `out` holds. Quantize it onto the table's grid before use.
#[doc(alias = "sinusoidalPositionalTable")]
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

/// The exp table of a LUT softmax over scores on a grid of `input_scale`: entry `i` is
/// `exp((i - 255) * input_scale)` in Q2.30 (`2^30` is 1.0), rounded half away from zero;
/// index it with [`softmax_lut_index`](crate::int8::softmax_lut_index). Used by
/// [`QAttentionSoftmax1D`](crate::int8::QAttentionSoftmax1D) and
/// [`QCausalAttentionSoftmax1D`](crate::int8::QCausalAttentionSoftmax1D).
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQSoftmaxExpLUT")]
pub fn build_softmax_exp_lut(
    input_scale: f32,
) -> Result<[i32; crate::int8::SOFTMAX_EXP_LUT_SIZE], CalibrationError> {
    check_scale("input_scale", input_scale)?;
    let scale = f64::from(1u32 << 30);
    Ok(core::array::from_fn(|idx| {
        let diff = idx as i32 - 255;
        let q = (f64::from(diff) * f64::from(input_scale)).exp() * scale;
        let q = q.clamp(0.0, 2_147_483_647.0);
        q.round() as i32
    }))
}

/// `1 / sqrt(n)`, the factor a softmax attention's score requantizer folds in for a
/// projection width `n`.
#[doc(alias = "qAttentionInvSqrt")]
pub fn attention_inv_sqrt(n: usize) -> f64 {
    1.0 / (n as f64).sqrt()
}
