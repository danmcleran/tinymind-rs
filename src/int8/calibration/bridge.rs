//! Batch normalization and the bridges to and from the Q formats.

use super::error::{CalibrationError, check_finite, check_scale, range_ends};
use super::scales::{quantize_multiplier, round_to_i32};
use crate::int8::bridge::{AffineToQValueIntParams, QValueToAffineIntParams};
use crate::int8::{Multiplier, QBatchNormChannelParams, Quantization};
use crate::qformat::QFormat;
use core::ops::RangeInclusive;

/// One batch-norm channel's scale, `gamma / sqrt(variance + epsilon)`, in
/// `f32` as the C++ builders compute it.
fn batch_norm_scale(gamma: f32, variance: f32, epsilon: f32) -> f32 {
    gamma / (variance + epsilon).sqrt()
}

/// A [`QBatchNorm1D`]'s or [`QBatchNorm2D`]'s per-channel parameters from the float
/// batch-norm constants: channel `c`'s scale `s = gamma / sqrt(variance + epsilon)` (in
/// `f32`), [`quantize_multiplier`] of `s * input_scale / output_scale` (in `f64`), and
/// `bias_addend = round((beta - s * mean) / output_scale)`.
///
/// An error for a scale that is not finite and above zero, and for a channel whose `s` or
/// offset is not finite, as with a negative variance.
///
/// [`QBatchNorm1D`]: crate::int8::QBatchNorm1D
/// [`QBatchNorm2D`]: crate::int8::QBatchNorm2D
#[doc(alias = "buildQBatchNormChannelParams")]
pub fn build_batch_norm_params<const C: usize>(
    gamma: &[f32; C],
    beta: &[f32; C],
    mean: &[f32; C],
    variance: &[f32; C],
    epsilon: f32,
    input_scale: f32,
    output_scale: f32,
) -> Result<[QBatchNormChannelParams; C], CalibrationError> {
    check_scale("input_scale", input_scale)?;
    check_scale("output_scale", output_scale)?;
    let mut params = [QBatchNormChannelParams::default(); C];
    for (c, out) in params.iter_mut().enumerate() {
        let scale = batch_norm_scale(gamma[c], variance[c], epsilon);
        let ratio = f64::from(scale) * f64::from(input_scale) / f64::from(output_scale);
        let Multiplier { multiplier, shift } = quantize_multiplier(ratio);
        let offset = beta[c] - scale * mean[c];
        check_finite("a channel's gamma / sqrt(variance + epsilon)", &[scale])?;
        check_finite("a channel's offset", &[offset])?;
        *out = QBatchNormChannelParams {
            multiplier,
            shift,
            bias_addend: round_to_i32(f64::from(offset) / f64::from(output_scale)),
        };
    }
    Ok(params)
}

/// Fold a batch norm into the convolution before it, in place: with
/// `s = gamma / sqrt(variance + epsilon)` per filter, every weight of filter `f` becomes
/// `w * s` and its bias `(b - mean) * s + beta`, all in `f32`. `weights` holds the `F`
/// filters one after another (OHWI, the layout of the int8 convolutions), so its length
/// must be a multiple of `F`. Pass zero biases for a convolution without them. The folded
/// float weights and biases are then quantized as any others.
///
/// An error for another length, and for a filter whose `s`, `mean` or `beta` is not finite;
/// a negative variance gives such an `s`. Then nothing has changed.
#[doc(alias = "foldBatchNorm")]
pub fn fold_batch_norm<const F: usize>(
    weights: &mut [f32],
    biases: &mut [f32; F],
    gamma: &[f32; F],
    beta: &[f32; F],
    mean: &[f32; F],
    variance: &[f32; F],
    epsilon: f32,
) -> Result<(), CalibrationError> {
    let length = weights.len();
    let per_filter = match length.checked_div(F) {
        Some(n) if n * F == length => n,
        _ => {
            let must_be = "a multiple of the number of filters";
            let argument = "the number of weights";
            return Err(CalibrationError::new(argument, length as f64, must_be));
        }
    };
    let scales: [f32; F] =
        core::array::from_fn(|f| batch_norm_scale(gamma[f], variance[f], epsilon));
    check_finite("a filter's gamma / sqrt(variance + epsilon)", &scales)?;
    check_finite("a filter's mean", mean)?;
    check_finite("a filter's beta", beta)?;
    for (f, &scale) in scales.iter().enumerate() {
        if let Some(filter) = weights.get_mut(f * per_filter..(f + 1) * per_filter) {
            for w in filter {
                *w *= scale;
            }
        }
        biases[f] = (biases[f] - mean[f]) * scale + beta[f];
    }
    Ok(())
}

/// Parameters of the integer bridge from an int8 `grid` into the Q
/// format `Q`: [`quantize_multiplier`] of `scale * 2^FRAC` (in `f64`).
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildAffineToQValueIntParams")]
pub fn build_affine_to_qvalue_int_params<Q: QFormat>(
    grid: Quantization,
) -> Result<AffineToQValueIntParams, CalibrationError> {
    check_scale("grid scale", grid.scale)?;
    let frac = (1u64 << Q::FRAC) as f64;
    let Multiplier { multiplier, shift } = quantize_multiplier(f64::from(grid.scale) * frac);
    Ok(AffineToQValueIntParams {
        multiplier,
        shift,
        zero_point: grid.zero_point,
    })
}

/// Parameters of the integer bridge from the Q format `Q` onto an int8 `grid`, with outputs
/// in `range`: [`quantize_multiplier`] of `1 / (scale * 2^FRAC)` (in `f64`).
///
/// An error for a scale that is not finite and above zero, and for a range that starts
/// above its end.
#[doc(alias = "buildQValueToAffineIntParams")]
pub fn build_qvalue_to_affine_int_params<Q: QFormat>(
    grid: Quantization,
    range: RangeInclusive<i32>,
) -> Result<QValueToAffineIntParams, CalibrationError> {
    check_scale("grid scale", grid.scale)?;
    let (qmin, qmax) = range_ends(range)?;
    let frac = (1u64 << Q::FRAC) as f64;
    let Multiplier { multiplier, shift } =
        quantize_multiplier(1.0 / (f64::from(grid.scale) * frac));
    Ok(QValueToAffineIntParams {
        multiplier,
        shift,
        zero_point: grid.zero_point,
        qmin,
        qmax,
    })
}
