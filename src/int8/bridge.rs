//! Conversions between the int8 affine grid and the fixed-point Q formats,
//! ported from tinymind (C++) `cpp/qbridge.hpp`, for models that run some
//! layers in int8 and others in a Q format such as Q8.8.
//!
//! The integer bridge needs no floating point at run time: each direction is
//! one [`Multiplier::apply`](super::Multiplier::apply) with parameters built once on
//! the host ([`calibration::build_affine_to_qvalue_int_params`] and
//! [`calibration::build_qvalue_to_affine_int_params`], feature `std`).
//! Results that leave the target range saturate to it: a Q format's raw
//! range, or the int8 `qmin..=qmax` (and `i8` itself). The float bridge goes through `f32`
//! (no `std` needed), for hosts and cores with a floating-point unit.
//!
//! The affine side is `i8` only, and the C++'s fp16 and bf16 bridges are not
//! ported: stable Rust has no `f16` type.
//!
//! [`calibration::build_affine_to_qvalue_int_params`]: super::calibration::build_affine_to_qvalue_int_params
//! [`calibration::build_qvalue_to_affine_int_params`]: super::calibration::build_qvalue_to_affine_int_params
//!
//! ```
//! use tinymind::Q8_8;
//! use tinymind::int8::bridge::{
//!     AffineToQValueIntParams, QValueToAffineIntParams, affine_to_qvalue_int, qvalue_to_affine_int,
//! };
//!
//! // An int8 grid of scale 1/64 (zero point 0) into Q8.8 (raw = q * 4):
//! // a factor of 4, the Q0.31 multiplier 2^30 (0.5) with a left shift of 3
//! // (shift -3).
//! let to_q = AffineToQValueIntParams { multiplier: 1 << 30, shift: -3, zero_point: 0 };
//! let x: Q8_8 = affine_to_qvalue_int(32, &to_q);
//! assert_eq!(x.raw(), 128); // 0.5
//!
//! // And back: raw / 4, the multiplier 0.5 with a right shift of 1.
//! let to_i8 = QValueToAffineIntParams { multiplier: 1 << 30, shift: 1, zero_point: 0, qmin: -128, qmax: 127 };
//! assert_eq!(qvalue_to_affine_int(x, &to_i8), 32);
//! ```

use super::{Quantization, multiply_by_quantized_multiplier};
use crate::qformat::QFormat;
use core::ops::RangeInclusive;

/// Parameters of the integer bridge from the int8 affine grid into a Q format: the ratio
/// `scale * 2^FRAC` as a Q0.31 `multiplier` and power-of-two `shift`, and the int8 grid's
/// zero point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AffineToQValueIntParams {
    /// Q0.31 multiplier.
    pub multiplier: i32,
    /// Power-of-two shift (positive divides, as in [`super::Requantizer`]).
    pub shift: i32,
    /// The int8 grid's zero point.
    pub zero_point: i32,
}

/// Parameters of the integer bridge from a Q format onto the int8 affine grid: the ratio
/// `1 / (scale * 2^FRAC)` as a Q0.31 `multiplier` and power-of-two `shift`, the grid's zero
/// point and the output range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QValueToAffineIntParams {
    /// Q0.31 multiplier.
    pub multiplier: i32,
    /// Power-of-two shift (positive divides, as in [`super::Requantizer`]).
    pub shift: i32,
    /// The int8 grid's zero point.
    pub zero_point: i32,
    /// Lowest output value.
    pub qmin: i32,
    /// Highest output value.
    pub qmax: i32,
}

/// An int8 value into a Q format: `(q - zero_point)` rescaled to the format's raw word,
/// saturated to its range.
#[doc(alias = "affineToQValueInt")]
pub fn affine_to_qvalue_int<Q: QFormat>(q: i8, params: &AffineToQValueIntParams) -> Q {
    // Held at the end of the range for a zero point near the i32 limits.
    let shifted = i32::from(q).saturating_sub(params.zero_point);
    saturate_raw(multiply_by_quantized_multiplier(
        shifted,
        params.multiplier,
        params.shift,
    ))
}

/// A raw word saturated to the format's range (the C++ bridges' clamp,
/// low bound first), as a value of the format.
pub(crate) fn saturate_raw<Q: QFormat>(raw: i32) -> Q {
    let mut raw = raw;
    if raw < Q::MIN_RAW {
        raw = Q::MIN_RAW;
    }
    if raw > Q::MAX_RAW {
        raw = Q::MAX_RAW;
    }
    Q::from_raw_i32(raw)
}

/// `v`, or the nearest value that `i8` holds (C++ `detail::limitedToStorage`):
/// for limits and zero points that are passed as `i32`.
pub(super) fn limited_to_i8(v: i32) -> i8 {
    v.clamp(-128, 127) as i8
}

/// A Q-format value onto the int8 grid: the raw word rescaled, plus the zero point,
/// saturated to `qmin..=qmax` (the C++ clamps low first, then high, so `qmin > qmax` gives
/// `qmax`) and then to `i8`.
#[doc(alias = "qValueToAffineInt")]
pub fn qvalue_to_affine_int<Q: QFormat>(value: Q, params: &QValueToAffineIntParams) -> i8 {
    let scaled = multiply_by_quantized_multiplier(value.raw_i32(), params.multiplier, params.shift);
    let mut q = scaled.saturating_add(params.zero_point);
    if q < params.qmin {
        q = params.qmin;
    }
    if q > params.qmax {
        q = params.qmax;
    }
    limited_to_i8(q)
}

/// [`affine_to_qvalue_int`] over a buffer; converts as many elements as the shorter slice
/// holds.
#[doc(alias = "affineToQValueIntBuffer")]
pub fn affine_to_qvalue_int_buffer<Q: QFormat>(
    src: &[i8],
    dst: &mut [Q],
    params: &AffineToQValueIntParams,
) {
    for (q, out) in src.iter().zip(dst.iter_mut()) {
        *out = affine_to_qvalue_int(*q, params);
    }
}

/// [`qvalue_to_affine_int`] over a buffer; converts as many elements as the shorter slice
/// holds.
#[doc(alias = "qValueToAffineIntBuffer")]
pub fn qvalue_to_affine_int_buffer<Q: QFormat>(
    src: &[Q],
    dst: &mut [i8],
    params: &QValueToAffineIntParams,
) {
    for (value, out) in src.iter().zip(dst.iter_mut()) {
        *out = qvalue_to_affine_int(*value, params);
    }
}

/// The nearest integer, ties away from zero (C++ `roundFloatToRange` over
/// `int32_t`). Out of the `i32` range the conversion saturates; NaN gives 0.
fn round_float_to_int(x: f32) -> i32 {
    // The sum is itself rounded. Adding 0.5 would take the largest value below
    // 0.5 to 1 and move each odd number from 2^23 to 2^24 by one. With the
    // largest value below 0.5, a half still reaches the next integer and
    // nothing below a half does (C++ `roundWithLargestBelowHalf`).
    const BELOW_HALF: f32 = 0.5 - f32::EPSILON / 4.0;
    if x >= 0.0 {
        (x + BELOW_HALF) as i32
    } else {
        (x - BELOW_HALF) as i32
    }
}

/// `2^-n` by repeated halving (C++ `pow2NegativeFloatBridge`): exact.
fn pow2_neg(n: u32) -> f32 {
    let mut result = 1.0f32;
    for _ in 0..n {
        result *= 0.5;
    }
    result
}

/// An int8 value as a real number: `scale * (q - zero_point)` in `f32`, the difference held
/// at the end of the `i32` range.
#[doc(alias = "affineDequantize")]
pub fn affine_dequantize(q: i8, grid: Quantization) -> f32 {
    grid.scale * i32::from(q).saturating_sub(grid.zero_point) as f32
}

/// A real number onto the int8 grid: `x * (1 / scale)` rounded half away from zero, plus
/// the zero point, saturated to `range` (its start first, then its end) and then to `i8`.
///
/// [`calibration::quantize`](super::calibration::quantize) divides by the scale instead. The
/// two are one step apart for some numbers, because `1 / scale` is itself rounded. Use this
/// one to match tinymind (C++)'s `affineQuantize`.
///
/// ```
/// use tinymind::int8::Quantization;
/// use tinymind::int8::bridge::quantize_by_reciprocal;
///
/// let grid = Quantization::new(0.3, 0);
/// assert_eq!(quantize_by_reciprocal(24.75, grid, -128..=127), 83);
/// # #[cfg(feature = "std")]
/// assert_eq!(tinymind::int8::calibration::quantize(24.75, grid, -128..=127), 82);
/// ```
#[doc(alias = "affineQuantize", alias = "affine_quantize")]
pub fn quantize_by_reciprocal(x: f32, grid: Quantization, range: RangeInclusive<i32>) -> i8 {
    let reciprocal = 1.0 / grid.scale;
    let mut q = round_float_to_int(x * reciprocal).saturating_add(grid.zero_point);
    if q < *range.start() {
        q = *range.start();
    }
    if q > *range.end() {
        q = *range.end();
    }
    limited_to_i8(q)
}

/// A Q-format value as `f32`: the raw word times `2^-FRAC`.
#[doc(alias = "qValueToFloat")]
pub fn qvalue_to_float<Q: QFormat>(value: Q) -> f32 {
    value.raw_i32() as f32 * pow2_neg(Q::FRAC)
}

/// An `f32` into a Q format: `x * 2^FRAC` rounded half away from zero, saturated to the
/// format's range.
#[doc(alias = "floatToQValue")]
pub fn float_to_qvalue<Q: QFormat>(x: f32) -> Q {
    let scale = (1u64 << Q::FRAC) as f32;
    saturate_raw(round_float_to_int(x * scale))
}

/// A Q-format value onto the int8 grid through `f32`.
#[doc(alias = "qValueToAffine")]
pub fn qvalue_to_affine<Q: QFormat>(
    value: Q,
    grid: Quantization,
    range: RangeInclusive<i32>,
) -> i8 {
    quantize_by_reciprocal(qvalue_to_float(value), grid, range)
}

/// An int8 value into a Q format through `f32`.
#[doc(alias = "affineToQValue")]
pub fn affine_to_qvalue<Q: QFormat>(q: i8, grid: Quantization) -> Q {
    float_to_qvalue(affine_dequantize(q, grid))
}

/// [`affine_dequantize`] over a buffer; as many elements as the shorter slice holds, as
/// every buffer form here.
#[doc(alias = "affineDequantizeBuffer")]
pub fn affine_dequantize_buffer(src: &[i8], dst: &mut [f32], grid: Quantization) {
    for (q, out) in src.iter().zip(dst.iter_mut()) {
        *out = affine_dequantize(*q, grid);
    }
}

/// [`quantize_by_reciprocal`] over a buffer.
#[doc(alias = "affineQuantizeBuffer", alias = "affine_quantize_buffer")]
pub fn quantize_by_reciprocal_buffer(
    src: &[f32],
    dst: &mut [i8],
    grid: Quantization,
    range: RangeInclusive<i32>,
) {
    for (x, out) in src.iter().zip(dst.iter_mut()) {
        *out = quantize_by_reciprocal(*x, grid, range.clone());
    }
}

/// [`qvalue_to_float`] over a buffer.
#[doc(alias = "qValueToFloatBuffer")]
pub fn qvalue_to_float_buffer<Q: QFormat>(src: &[Q], dst: &mut [f32]) {
    for (value, out) in src.iter().zip(dst.iter_mut()) {
        *out = qvalue_to_float(*value);
    }
}

/// [`float_to_qvalue`] over a buffer.
#[doc(alias = "floatToQValueBuffer")]
pub fn float_to_qvalue_buffer<Q: QFormat>(src: &[f32], dst: &mut [Q]) {
    for (x, out) in src.iter().zip(dst.iter_mut()) {
        *out = float_to_qvalue(*x);
    }
}

/// [`qvalue_to_affine`] over a buffer.
#[doc(alias = "qValueToAffineBuffer")]
pub fn qvalue_to_affine_buffer<Q: QFormat>(
    src: &[Q],
    dst: &mut [i8],
    grid: Quantization,
    range: RangeInclusive<i32>,
) {
    for (value, out) in src.iter().zip(dst.iter_mut()) {
        *out = qvalue_to_affine(*value, grid, range.clone());
    }
}

/// [`affine_to_qvalue`] over a buffer.
#[doc(alias = "affineToQValueBuffer")]
pub fn affine_to_qvalue_buffer<Q: QFormat>(src: &[i8], dst: &mut [Q], grid: Quantization) {
    for (q, out) in src.iter().zip(dst.iter_mut()) {
        *out = affine_to_qvalue(*q, grid);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Q8_8, Q16_16, QValue, QValueRoundUp, Saturating};

    #[test]
    fn integer_bridge_saturates_to_the_format() {
        // scale 1 into Q8.8: raw = q * 256, which overflows i16 past 127.
        let p = AffineToQValueIntParams {
            multiplier: 1 << 30,
            shift: -9,
            zero_point: -100,
        };
        let x: Q8_8 = affine_to_qvalue_int(100, &p);
        assert_eq!(x.raw(), i16::MAX);
        let y: Q8_8 = affine_to_qvalue_int(-100, &p);
        assert_eq!(y.raw(), 0);
        let z: Q16_16 = affine_to_qvalue_int(100, &p);
        assert_eq!(z.raw(), 51_200); // 200 * 256
        let r: QValueRoundUp<i16, 8> = affine_to_qvalue_int(-128, &p);
        assert_eq!(r.raw(), -28 * 256);
        let s: Saturating<QValue<i16, 8>> = affine_to_qvalue_int(28, &p);
        assert_eq!(s.0.raw(), i16::MAX);
    }

    #[test]
    fn float_bridge_rounds_half_away_from_zero() {
        assert_eq!(float_to_qvalue::<Q8_8>(0.5 / 256.0).raw(), 1);
        assert_eq!(float_to_qvalue::<Q8_8>(-0.5 / 256.0).raw(), -1);
        assert_eq!(float_to_qvalue::<Q8_8>(1000.0).raw(), i16::MAX);
        assert_eq!(float_to_qvalue::<Q8_8>(f32::NAN).raw(), 0);
        assert_eq!(qvalue_to_float(Q8_8::from_raw(-384)), -1.5);
        assert_eq!(
            quantize_by_reciprocal(1.25, Quantization::new(0.5, 3), -128..=127),
            6
        );
        assert_eq!(
            quantize_by_reciprocal(-1.25, Quantization::new(0.5, 3), -128..=127),
            0
        );
        assert_eq!(
            quantize_by_reciprocal(1e9, Quantization::new(0.5, 3), -128..=127),
            127
        );
        assert_eq!(affine_dequantize(-128, Quantization::new(0.25, 2)), -32.5);
    }
}
