//! Scales, ranges and requantizers: what most layers need.

use super::error::{CalibrationError, check_finite, check_scale, range_ends};
use crate::int8::bridge::limited_to_i8;
use crate::int8::{Multiplier, QAdd, Quantization, Requantizer};
use core::ops::RangeInclusive;

/// C `frexp`: `x = mantissa * 2^exponent` with `|mantissa|` in `[0.5, 1)`.
/// Zero, infinities and NaN come back unchanged with exponent 0.
pub(super) fn frexp(x: f64) -> (f64, i32) {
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
pub(super) fn round_to_range(x: f64, lowest: i32, highest: i32) -> i32 {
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
pub(super) fn round_to_i32(x: f64) -> i32 {
    round_to_range(x, i32::MIN, i32::MAX)
}

/// `q - zero_point` as an `f32`, for a zero point anywhere in `i32`.
pub(super) fn offset_from(q: i32, zero_point: i32) -> f32 {
    (i64::from(q) - i64::from(zero_point)) as f32
}

/// The [`Multiplier`] nearest to a real ratio of scales. Its shift is negative for a ratio
/// of 1 or more. A ratio of 0 gives 0, as does a NaN.
///
/// The shift always lies in `-31..=31`. A ratio below 2^-32 rounds every `i32` accumulator
/// to 0 and gives the multiplier 0 and the shift 0. A ratio of 2^31 or more gets shift -31,
/// which already saturates every non-zero accumulator. An infinite ratio gets the largest
/// multiplier, with its sign, and that shift.
#[doc(alias = "quantizeMultiplier")]
pub fn quantize_multiplier(ratio: f64) -> Multiplier {
    let zero = Multiplier {
        multiplier: 0,
        shift: 0,
    };
    if ratio == 0.0 || ratio.is_nan() {
        return zero;
    }
    if ratio.is_infinite() {
        return Multiplier {
            multiplier: if ratio > 0.0 { i32::MAX } else { -i32::MAX },
            shift: -31,
        };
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
        zero
    } else {
        Multiplier {
            multiplier: q as i32,
            shift: shift.max(-31),
        }
    }
}

/// Build a [`Requantizer`] for `(input_scale * weight_scale) / output.scale`, whose
/// outputs stay in `range` (C++ `buildRequantizer<int8_t>`). A zero point or end of the
/// range that `i8` cannot hold becomes the nearest one it can.
///
/// An error for a scale that is not finite and above zero, and for a range that starts
/// above its end.
///
/// ```
/// use tinymind::int8::Quantization;
/// use tinymind::int8::calibration::build_requantizer;
///
/// let output = Quantization::new(0.25, 0);
/// let requantizer = build_requantizer(0.5, 0.25, output, -128..=127)?;
/// assert_eq!(requantizer.apply(100), 50);
/// let output = Quantization::new(f32::NAN, 0);
/// assert!(build_requantizer(0.5, 0.25, output, -128..=127).is_err());
/// # Ok::<(), tinymind::int8::calibration::CalibrationError>(())
/// ```
pub fn build_requantizer(
    input_scale: f32,
    weight_scale: f32,
    output: Quantization,
    range: RangeInclusive<i32>,
) -> Result<Requantizer, CalibrationError> {
    check_scale("input_scale", input_scale)?;
    check_scale("weight_scale", weight_scale)?;
    check_scale("output scale", output.scale)?;
    let (qmin, qmax) = range_ends(range)?;
    let ratio = (f64::from(input_scale) * f64::from(weight_scale)) / f64::from(output.scale);
    let Multiplier { multiplier, shift } = quantize_multiplier(ratio);
    Ok(Requantizer {
        multiplier,
        shift,
        zero_point: limited_to_i8(output.zero_point),
        qmin: limited_to_i8(qmin),
        qmax: limited_to_i8(qmax),
    })
}

/// A requantizer for a pure rescale, `input_scale / output.scale`, with no
/// weight: for [`QConcat`](crate::int8::QConcat) inputs and anything else that
/// copies values from one grid to another (C++ `buildRescaler`, which is
/// `buildRequantizer` with a weight scale of 1).
///
/// An error for a scale that is not finite and above zero, and for a range that starts
/// above its end.
pub fn build_rescaler(
    input_scale: f32,
    output: Quantization,
    range: RangeInclusive<i32>,
) -> Result<Requantizer, CalibrationError> {
    build_requantizer(input_scale, 1.0, output, range)
}

/// The requantizer of a [`QMul`](crate::int8::QMul): `input_a_scale * input_b_scale /
/// output.scale`, in `f64` from the `f32` scales (C++ `buildQMulRequantizer`;
/// the same ratio as [`build_requantizer`] with the second input's scale as the
/// weight scale).
///
/// An error for a scale that is not finite and above zero, and for a range that starts
/// above its end.
pub fn build_mul_requantizer(
    input_a_scale: f32,
    input_b_scale: f32,
    output: Quantization,
    range: RangeInclusive<i32>,
) -> Result<Requantizer, CalibrationError> {
    check_scale("input_a_scale", input_a_scale)?;
    check_scale("input_b_scale", input_b_scale)?;
    build_requantizer(input_a_scale, input_b_scale, output, range)
}

/// Build a [`QAdd`] for two inputs and an output, with outputs in `range` (C++
/// `buildQAddParams` with its default left shift of 20, TFLite's). Both inputs are
/// rescaled to twice the larger input scale; ratios are formed in `f64` from the `f32`
/// scales, as the C++ does. A zero point or end of the range that `i8` cannot hold becomes
/// the nearest one it can. To fuse a ReLU, start the range at the output's zero point.
///
/// An error for a scale that is not finite and above zero, and for a range that starts
/// above its end.
pub fn build_add(
    input_a: Quantization,
    input_b: Quantization,
    output: Quantization,
    range: RangeInclusive<i32>,
) -> Result<QAdd, CalibrationError> {
    check_scale("input_a scale", input_a.scale)?;
    check_scale("input_b scale", input_b.scale)?;
    check_scale("output scale", output.scale)?;
    let (qmin, qmax) = range_ends(range)?;
    const LEFT_SHIFT: i32 = 20;
    let (a_scale, b_scale) = (input_a.scale, input_b.scale);
    let max_in = if a_scale > b_scale { a_scale } else { b_scale };
    let twice_max = 2.0 * f64::from(max_in);
    let real_a = f64::from(a_scale) / twice_max;
    let real_b = f64::from(b_scale) / twice_max;
    let real_out = twice_max / ((1i64 << LEFT_SHIFT) as f64 * f64::from(output.scale));
    let Multiplier {
        multiplier: input_a_multiplier,
        shift: input_a_shift,
    } = quantize_multiplier(real_a);
    let Multiplier {
        multiplier: input_b_multiplier,
        shift: input_b_shift,
    } = quantize_multiplier(real_b);
    let Multiplier { multiplier, shift } = quantize_multiplier(real_out);
    Ok(QAdd {
        input_a_zero_point: limited_to_i8(input_a.zero_point),
        input_b_zero_point: limited_to_i8(input_b.zero_point),
        left_shift: LEFT_SHIFT,
        input_a_multiplier,
        input_a_shift,
        input_b_multiplier,
        input_b_shift,
        output_requantizer: Requantizer {
            multiplier,
            shift,
            zero_point: limited_to_i8(output.zero_point),
            qmin: limited_to_i8(qmin),
            qmax: limited_to_i8(qmax),
        },
    })
}

/// The symmetric grid, with zero point 0, that covers `[fmin, fmax]`: the scale maps the
/// larger magnitude to `qmax`. A range of zeros, or a `qmax` of 0, gives scale 1.0, and so
/// does a range too narrow for a scale above zero.
///
/// An error for a bound that is not finite, and for a negative `qmax`.
#[doc(alias = "computeAffineParamsSymmetric")]
pub fn affine_params_symmetric(
    fmin: f32,
    fmax: f32,
    qmax: i32,
) -> Result<Quantization, CalibrationError> {
    check_finite("fmin", &[fmin])?;
    check_finite("fmax", &[fmax])?;
    if qmax < 0 {
        return Err(CalibrationError::new("qmax", qmax.into(), "0 or more"));
    }
    let abs_min = if fmin < 0.0 { -fmin } else { fmin };
    let abs_max = if fmax < 0.0 { -fmax } else { fmax };
    let absmax = if abs_min > abs_max { abs_min } else { abs_max };
    if absmax == 0.0 || qmax == 0 {
        return Ok(Quantization::new(1.0, 0));
    }
    Ok(Quantization::new(above_zero(absmax / qmax as f32), 0))
}

/// The running minimum and maximum of the values it has observed, for fitting an
/// activation's scale from calibration inputs. Before any observation the range is
/// `[0, 0]`.
///
/// One NaN among the values makes both ends NaN for good, so that
/// [`affine_params_asymmetric`] and [`affine_params_symmetric`] refuse the range.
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

/// The grid that maps the real range `[fmin, fmax]`, widened to include 0, onto the
/// integers of `range`, with a zero point anywhere in it. An empty real range, or one too
/// narrow for a scale above zero, gives scale 1.0 and the start of `range` as the zero
/// point.
///
/// An error for a bound that is not finite, for a `range` that starts above its end, for
/// `fmin > fmax`, and for a real range too wide for a finite scale. An end of 0 goes with
/// any other end, because the real range is widened to it: `(0.0, -3.0)`, from a ReLU whose
/// inputs were all negative, is the empty range.
///
/// ```
/// use tinymind::int8::Quantization;
/// use tinymind::int8::calibration::affine_params_asymmetric;
///
/// let grid = affine_params_asymmetric(0.0, 255.0, -128..=127);
/// assert_eq!(grid, Ok(Quantization { scale: 1.0, zero_point: -128 }));
/// assert!(affine_params_asymmetric(0.0, f32::NAN, -128..=127).is_err());
/// ```
#[doc(alias = "computeAffineParamsAsymmetric")]
pub fn affine_params_asymmetric(
    fmin: f32,
    fmax: f32,
    range: RangeInclusive<i32>,
) -> Result<Quantization, CalibrationError> {
    check_finite("fmin", &[fmin])?;
    check_finite("fmax", &[fmax])?;
    let (qmin, qmax) = range_ends(range)?;
    if fmin > fmax && fmin != 0.0 && fmax != 0.0 {
        return Err(CalibrationError::new("fmin", fmin.into(), "at most fmax"));
    }
    let fmin = if fmin > 0.0 { 0.0 } else { fmin };
    let fmax = if fmax < 0.0 { 0.0 } else { fmax };
    let qrange = offset_from(qmax, qmin);
    if fmax == fmin || qrange == 0.0 {
        return Ok(Quantization::new(1.0, qmin));
    }
    let scale = (fmax - fmin) / qrange;
    if scale == 0.0 {
        return Ok(Quantization::new(1.0, qmin));
    }
    check_scale("the range's scale", scale)?;
    let zp = f64::from(qmin) - f64::from(fmin) / f64::from(scale);
    Ok(Quantization::new(scale, round_to_range(zp, qmin, qmax)))
}

/// `scale`, or 1.0 for a scale that is too small for an `f32` and became 0: every
/// weight then quantizes to 0, as in a channel of zeros.
fn above_zero(scale: f32) -> f32 {
    if scale == 0.0 { 1.0 } else { scale }
}

/// One symmetric weight scale per output channel, `max |w| / qmax` over each channel's
/// weights, as TFLite quantizes depthwise and convolution weights. A channel of zeros, or a
/// `qmax` of 0, gets scale 1.0, and so does a channel whose weights are too small for a
/// scale above zero. A channel with a NaN, or a negative `qmax`, gets the scale NaN, which
/// the builders refuse.
#[doc(alias = "computePerChannelSymmetricScales")]
pub fn per_channel_symmetric_scales<const C: usize, const N: usize>(
    weights: &[[f32; N]; C],
    qmax: i32,
) -> [f32; C] {
    if qmax < 0 {
        return [f32::NAN; C];
    }
    let mut scales = [1.0f32; C];
    for (scale, channel) in scales.iter_mut().zip(weights) {
        let mut absmax = 0.0f32;
        for &v in channel {
            let a = v.abs();
            // Once `absmax` is a NaN, no comparison replaces it.
            if a > absmax || a.is_nan() {
                absmax = a;
            }
        }
        if absmax.is_nan() || (absmax != 0.0 && qmax > 0) {
            *scale = above_zero(absmax / qmax as f32);
        }
    }
    scales
}

/// Quantize a real value to int8: `round(x / scale) + zero_point`, ties away from zero (as
/// TFLite), saturated to `range` and to `i8` (C++ `quantize<int8_t>`). A NaN gives 0,
/// saturated the same way.
pub fn quantize(x: f32, grid: Quantization, range: RangeInclusive<i32>) -> i8 {
    let q = (f64::from(x) / f64::from(grid.scale)).round() + f64::from(grid.zero_point);
    limited_to_i8(round_to_range(q, *range.start(), *range.end()))
}

/// The real value an int8 stands for: `scale * (q - zero_point)` (C++
/// `dequantize<int8_t>`).
pub fn dequantize(q: i8, grid: Quantization) -> f32 {
    grid.scale * offset_from(i32::from(q), grid.zero_point)
}

/// Round to nearest, ties away from zero, and saturate to int8 (C++
/// `qSaturateRoundToInt8`).
pub(super) fn saturate_round_to_i8(v: f32) -> i8 {
    round_to_range(f64::from(v), -128, 127) as i8
}

/// Int4 weights and their scales, from [`quantize_int4_per_channel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Int4Weights<const C: usize, const N: usize> {
    /// Per channel, the weights in `-7..=7`, one in each byte: pack them with
    /// [`pack_int4`](crate::int8::pack_int4).
    pub codes: [[i8; N]; C],
    /// One scale per channel.
    pub scales: [f32; C],
}

/// Symmetric per-channel int4 quantization of a `[C][N]` float matrix:
/// `scale_c = max_i |w[c][i]| / 7` (in `f32`) and `q = round(w / scale_c)` in `-7..=7`, the
/// symmetric range (-8 is not used). A channel of zeros, or of weights too small for a
/// scale above zero, gets scale 1 and all-zero codes. A channel with a NaN gets the scale
/// NaN, which [`build_requantizer`] refuses.
///
/// ```
/// use tinymind::int8::calibration::quantize_int4_per_channel;
///
/// let weights = quantize_int4_per_channel(&[[3.5, -1.25, 0.5], [0.0; 3]]);
/// assert_eq!(weights.scales, [0.5, 1.0]);
/// assert_eq!(weights.codes, [[7, -3, 1], [0; 3]]); // -2.5 rounds away from zero
/// ```
#[doc(alias = "quantizeInt4PerChannel")]
pub fn quantize_int4_per_channel<const C: usize, const N: usize>(
    weights: &[[f32; N]; C],
) -> Int4Weights<C, N> {
    let mut codes = [[0i8; N]; C];
    let mut scales = [0f32; C];
    for ((row, scale), w) in codes.iter_mut().zip(scales.iter_mut()).zip(weights) {
        let mut largest = 0.0f32;
        for &v in w {
            let a = v.abs();
            // Once `largest` is a NaN, no comparison replaces it.
            if a > largest || a.is_nan() {
                largest = a;
            }
        }
        *scale = above_zero(largest / 7.0);
        for (q, &v) in row.iter_mut().zip(w) {
            // C `lround` on the double quotient, then the clamp to -7..=7.
            *q = (f64::from(v) / f64::from(*scale)).round().clamp(-7.0, 7.0) as i8;
        }
    }
    Int4Weights { codes, scales }
}

/// [`quantize_multiplier`] for a ratio of either sign: the magnitude's, with the multiplier
/// negated for a negative ratio (C++ `signedQuantizeMultiplier`).
pub(super) fn signed_quantize_multiplier(ratio: f64) -> Multiplier {
    let magnitude = if ratio < 0.0 { -ratio } else { ratio };
    let mut scaled = quantize_multiplier(magnitude);
    if ratio < 0.0 {
        // The multiplier is 0 or at least 2^30: no overflow.
        scaled.multiplier = scaled.multiplier.wrapping_neg();
    }
    scaled
}
