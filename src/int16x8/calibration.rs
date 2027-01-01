//! Host-side calibration for the 16x8 layers: turning real scales into their integer
//! parameters and tables. Needs the `std` feature, for `exp` and `tanh`.
//!
//! Run these functions on the host and embed the results as constants. Their
//! documentation names the tinymind (C++) counterparts. The float arithmetic follows the C++ step for step,
//! so the tables match the C++ ones on the same platform.
//!
//! **Unusable values are refused**, as in [`int8::calibration`](crate::int8::calibration):
//! a function that takes a scale returns a
//! [`CalibrationError`] for one that is not finite and above zero.

use super::{LUT_SIZE, QAdd, QSoftmax, Requantizer, Requantizer32};
use crate::int8::Multiplier;
use crate::int8::Quantization;
use crate::int8::calibration::{CalibrationError, check_scale, quantize_multiplier, range_ends};
use crate::int16x8::InputRescale;
use core::ops::RangeInclusive;

/// A [`Requantizer`] for `(input_scale * weight_scale) / output.scale`: the
/// ratio in `f64` from the `f32` scales, as
/// [`int8::calibration::build_requantizer`](crate::int8::calibration::build_requantizer)
/// forms it. TFLite's int16 tensors have zero point 0 and the full range.
///
/// An error for a scale that is not finite and above zero, and for a range that starts
/// above its end. A zero point or end of the range that `i16` cannot hold becomes the
/// nearest one it can.
///
/// ```
/// use tinymind::int8::Quantization;
/// use tinymind::int16x8::calibration::build_requantizer;
///
/// let output = Quantization::new(0.25, 0);
/// let rq = build_requantizer(0.5, 0.25, output, -32768..=32767).unwrap();
/// assert_eq!(rq.apply(1000), 500);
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
        zero_point: limited_to_i16(output.zero_point),
        qmin: limited_to_i16(qmin),
        qmax: limited_to_i16(qmax),
    })
}

/// Build an int16 [`QAdd`] for the grids of its inputs and output (C++
/// `buildQAddParams` with TFLite's int16 left shift of 15): both inputs are
/// rescaled to twice the larger input scale, the ratios formed in `f64` from
/// the `f32` scales.
///
/// An error for a scale that is not finite and above zero, and for a range that starts
/// above its end. A zero point or end of the range that `i16` cannot hold becomes the
/// nearest one it can.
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
    const LEFT_SHIFT: i32 = 15;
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
        input_a_zero_point: limited_to_i16(input_a.zero_point),
        input_b_zero_point: limited_to_i16(input_b.zero_point),
        left_shift: LEFT_SHIFT,
        input_a_multiplier,
        input_a_shift,
        input_b_multiplier,
        input_b_shift,
        output_requantizer: Requantizer32 {
            multiplier,
            shift,
            zero_point: limited_to_i16(output.zero_point),
            qmin: limited_to_i16(qmin),
            qmax: limited_to_i16(qmax),
        },
    })
}

/// `v`, or the nearest value that `i16` holds.
fn limited_to_i16(v: i32) -> i16 {
    v.clamp(i16::MIN.into(), i16::MAX.into()) as i16
}

/// A 513-entry table for [`apply_lut`](super::apply_lut) with `transform(x)`, from the
/// input grid (`input_scale`, `input_zero_point`) to the symmetric int16 output grid of
/// `output_scale`. Entry `i` is the function at the knot `-32768 + 128 i`, less half the
/// linear interpolation's error at the interval's midpoint, as TFLite's `LUTPopulateInt16`
/// does, but with the samples exactly on the knots.
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQLUT16")]
pub fn build_lut(
    input_scale: f64,
    input_zero_point: i32,
    output_scale: f64,
    transform: impl Fn(f64) -> f64,
) -> Result<[i16; LUT_SIZE], CalibrationError> {
    check_scale("input_scale", input_scale)?;
    check_scale("output_scale", output_scale)?;
    const STEPS: i32 = 512;
    let inv = 1.0 / output_scale;
    let knot = |i: i32| input_scale * (f64::from(-32768 + 128 * i) - f64::from(input_zero_point));
    Ok(core::array::from_fn(|i| {
        let i = i as i32;
        let x = knot(i);
        let sample = (transform(x) * inv).round();
        let mut v = sample;
        if i < STEPS {
            let x_next = knot(i + 1);
            let mid_interp = ((transform(x_next) * inv + sample) / 2.0).round();
            let mid = (transform((x + x_next) / 2.0) * inv).round();
            v = sample - ((mid_interp - mid) / 2.0).round();
        }
        v.clamp(-32768.0, 32767.0) as i16
    }))
}

/// The int16 sigmoid table; an output scale of 2^-15 covers `(0, 1)`.
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQSigmoidLUT16")]
pub fn build_sigmoid_lut(
    input_scale: f64,
    input_zero_point: i32,
    output_scale: f64,
) -> Result<[i16; LUT_SIZE], CalibrationError> {
    build_lut(input_scale, input_zero_point, output_scale, |x| {
        1.0 / (1.0 + (-x).exp())
    })
}

/// The int16 tanh table; an output scale of 2^-15 covers `(-1, 1)`.
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQTanhLUT16")]
pub fn build_tanh_lut(
    input_scale: f64,
    input_zero_point: i32,
    output_scale: f64,
) -> Result<[i16; LUT_SIZE], CalibrationError> {
    build_lut(input_scale, input_zero_point, output_scale, f64::tanh)
}

/// TFLite's `LUTPopulateInt16<double>`, operation for operation: 512 samples
/// spaced `(input_max - input_min) / 512` apart, each less half the linear
/// interpolation's error at its midpoint, and a 513th at `input_max` (C++
/// `detail::populateTFLiteLUT16`).
fn populate_tflite_lut(
    input_scale: f64,
    input_zero_point: i32,
    output_scale: f64,
    output_zero_point: i32,
    transform: impl Fn(f64) -> f64,
) -> [i16; LUT_SIZE] {
    let input_min = input_scale * f64::from(-32768 - input_zero_point);
    let input_max = input_scale * f64::from(32767 - input_zero_point);
    let output_min = output_scale * f64::from(-32768 - output_zero_point);
    let output_max = output_scale * f64::from(32767 - output_zero_point);
    let nb_steps = 512;
    let step = (input_max - input_min) / f64::from(nb_steps);
    let half_step = step / 2.0;
    let output_scaling_inv = f64::from(32767 - (-32768) + 1) / (output_max - output_min);
    let mut lut = [0i16; LUT_SIZE];
    for (i, entry) in lut.iter_mut().enumerate().take(nb_steps as usize) {
        let i = i as f64;
        let val = transform(input_min + i * step);
        let val_midpoint = transform(input_min + i * step + half_step);
        let val_next = transform(input_min + (i + 1.0) * step);
        let sample_val = (val * output_scaling_inv).round();
        let midpoint_interp_val =
            ((val_next * output_scaling_inv + (val * output_scaling_inv).round()) / 2.0).round();
        let midpoint_val = (val_midpoint * output_scaling_inv).round();
        let midpoint_err = midpoint_interp_val - midpoint_val;
        let bias = (midpoint_err / 2.0).round();
        *entry = (sample_val - bias).clamp(-32768.0, 32767.0) as i16;
    }
    let last = (transform(input_max) * output_scaling_inv).round();
    lut[nb_steps as usize] = last.clamp(-32768.0, 32767.0) as i16;
    lut
}

/// The two tables of an int16 [`QSoftmax`], from [`build_softmax_luts`] or
/// [`build_softmax_micro_luts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoftmaxLuts {
    /// `exp(x)` over `[-10, 0]`.
    pub exp: [i16; LUT_SIZE],
    /// `1 / (1 + x)` over `[0, 1]`.
    pub reciprocal: [i16; LUT_SIZE],
}

/// [`QSoftmax`]'s two tables, built as TFLite's `SoftmaxPrepare`
/// builds them for an int16 softmax: `exp(x)` over `[-10, 0]` and `1 / (1 + x)` over
/// `[0, 1]`. The layer uses constant copies; this builds them on the host to check those
/// copies.
#[doc(alias = "buildQSoftmaxInt16LUTs")]
pub fn build_softmax_luts() -> SoftmaxLuts {
    let range = f64::from(32767 - (-32768));
    SoftmaxLuts {
        exp: populate_tflite_lut(10.0 / range, 32767, 2.0 / range, 0, f64::exp),
        reciprocal: populate_tflite_lut(1.0 / range, -32768, 2.0 / range, 0, |x| 1.0 / (1.0 + x)),
    }
}

/// TFLite's `LUTPopulateInt16<float>` (C++ `detail::populateTFLiteLUT16`
/// with `FloatT = float`): [`populate_tflite_lut`] with every step in `f32`.
fn populate_tflite_lut_f32(
    input_scale: f32,
    input_zero_point: i32,
    output_scale: f32,
    output_zero_point: i32,
    transform: impl Fn(f32) -> f32,
) -> [i16; LUT_SIZE] {
    let input_min = input_scale * (-32768 - input_zero_point) as f32;
    let input_max = input_scale * (32767 - input_zero_point) as f32;
    let output_min = output_scale * (-32768 - output_zero_point) as f32;
    let output_max = output_scale * (32767 - output_zero_point) as f32;
    let nb_steps = 512usize;
    let step = (input_max - input_min) / nb_steps as f32;
    let half_step = step / 2.0;
    let output_scaling_inv = (32767 - (-32768) + 1) as f32 / (output_max - output_min);
    let mut lut = [0i16; LUT_SIZE];
    for (i, entry) in lut.iter_mut().enumerate().take(nb_steps) {
        let val = transform(input_min + i as f32 * step);
        let val_midpoint = transform(input_min + i as f32 * step + half_step);
        let val_next = transform(input_min + (i + 1) as f32 * step);
        let sample_val = (val * output_scaling_inv).round();
        let midpoint_interp_val =
            ((val_next * output_scaling_inv + (val * output_scaling_inv).round()) / 2.0).round();
        let midpoint_val = (val_midpoint * output_scaling_inv).round();
        let midpoint_err = midpoint_interp_val - midpoint_val;
        let bias = (midpoint_err / 2.0).round();
        *entry = (sample_val - bias).clamp(-32768.0, 32767.0) as i16;
    }
    let last = (transform(input_max) * output_scaling_inv).round();
    lut[nb_steps] = last.clamp(-32768.0, 32767.0) as i16;
    lut
}

/// The tables of [`QSoftmax::forward_micro`], built as TFLite Micro's
/// softmax preparation builds them: [`build_softmax_luts`]'s two functions populated in
/// `f32`. The layer uses constant copies; this builds them on the host to check those
/// copies. Being `f32` with the system's `expf`, the result could depend on the C library;
/// with glibc it equals the copies.
#[doc(alias = "buildQSoftmaxInt16MicroLUTs")]
pub fn build_softmax_micro_luts() -> SoftmaxLuts {
    let range = (32767 - (-32768)) as f32;
    SoftmaxLuts {
        exp: populate_tflite_lut_f32(10.0 / range, 32767, 2.0 / range, 0, f32::exp),
        reciprocal: populate_tflite_lut_f32(1.0 / range, -32768, 2.0 / range, 0, |x| {
            1.0 / (1.0 + x)
        }),
    }
}

/// The 256-entry table behind [`sigmoid_int16`](super::sigmoid_int16) and
/// [`tanh_int16`](super::tanh_int16), regenerated: entry `i` (`i < 255`) is
/// `65536 * sigmoid(i / 24)` less half the linear interpolation's error at the midpoint of
/// `[i, i + 1]`, rounded half up, and entry 255 is 65535. The functions use a constant
/// copy; this checks it.
#[doc(alias = "buildQSigmoidInt16Table")]
pub fn build_sigmoid_int16_table() -> [u16; 256] {
    let logistic = |x: f64| 1.0 / (1.0 + (-x).exp());
    let step = 1.0 / 24.0;
    let mut table = [65535u16; 256];
    for (i, entry) in table.iter_mut().enumerate().take(255) {
        let x = i as f64 * step;
        let at = 65536.0 * logistic(x);
        let next = 65536.0 * logistic(x + step);
        let mid = 65536.0 * logistic(x + step / 2.0);
        let v = (at - ((at + next) / 2.0 - mid) / 2.0 + 0.5).floor();
        *entry = v.min(65535.0) as u16;
    }
    table
}

/// TFLite's `CheckedLog2`: `log2(x)` rounded, and whether `x` is within
/// 1e-3 of that power of two in the log domain, in `f32` as there.
fn checked_log2(x: f32) -> (bool, i32) {
    let x_log2 = x.ln() * (1.0 / 2.0f32.ln());
    let rounded = x_log2.round();
    // The logarithm of 0 or of an infinity is no `i32` (of a NaN it is 0).
    (
        (x_log2 - rounded).abs() < 1e-3,
        rounded.clamp(-1000.0, 1000.0) as i32,
    )
}

/// TFLite Micro's int16 LOGISTIC / TANH preparation (C++
/// `detail::sigmoidInt16Params`): a power-of-two scale whose shift lands in
/// `0..=max_pot_shift` keeps the exact multiplier `3 << shift`; any other
/// gets the multiplier that takes the scale to `1 / (3 * 4096)`, doubled
/// until it exceeds `32767 / 2` and limited to `i32` (0 for a NaN).
fn sigmoid_int16_params(input_scale: f32, max_pot_shift: i32) -> InputRescale {
    let (pot, log2_rounded) = checked_log2(input_scale);
    let pot_shift = (15 - 3) + log2_rounded;
    if pot && (0..=max_pot_shift).contains(&pot_shift) {
        return InputRescale {
            multiplier: 3 << pot_shift,
            shift: 0,
        };
    }
    let mut m = f64::from(input_scale) * 4096.0 * 3.0;
    let mut shift = 0;
    while m <= 32767.0 / 2.0 && shift <= 30 {
        shift += 1;
        m *= 2.0;
    }
    InputRescale {
        multiplier: m as i32,
        shift,
    }
}

/// The [`InputRescale`] of [`sigmoid_int16`](super::sigmoid_int16) for an int16 input of
/// scale `input_scale` (zero point 0), as TFLite Micro prepares its int16 LOGISTIC. Pass
/// the tensor's `f32` scale.
///
/// An error for a scale that is not finite and above zero.
///
/// ```
/// use tinymind::int16x8::InputRescale;
/// use tinymind::int16x8::calibration::build_sigmoid_int16_params;
///
/// let exact = build_sigmoid_int16_params(1.0 / 4096.0).unwrap();
/// assert_eq!(exact, InputRescale { multiplier: 3, shift: 0 });
/// let other = build_sigmoid_int16_params(1.0 / 2048.0).unwrap();
/// assert_eq!(other, InputRescale { multiplier: 24576, shift: 12 });
/// ```
#[doc(alias = "buildQSigmoidInt16Params")]
pub fn build_sigmoid_int16_params(input_scale: f32) -> Result<InputRescale, CalibrationError> {
    check_scale("input_scale", input_scale)?;
    Ok(sigmoid_int16_params(input_scale, 0))
}

/// The [`InputRescale`] of [`tanh_int16`](super::tanh_int16) for an int16 input of scale
/// `input_scale` (zero point 0), as TFLite Micro prepares its int16 TANH.
///
/// An error for a scale that is not finite and above zero.
///
/// ```
/// use tinymind::int16x8::InputRescale;
/// use tinymind::int16x8::calibration::build_tanh_int16_params;
///
/// let exact = build_tanh_int16_params(1.0 / 2048.0).unwrap(); // TANH's exact form
/// assert_eq!(exact, InputRescale { multiplier: 6, shift: 0 });
/// ```
#[doc(alias = "buildQTanhInt16Params")]
pub fn build_tanh_int16_params(input_scale: f32) -> Result<InputRescale, CalibrationError> {
    check_scale("input_scale", input_scale)?;
    Ok(sigmoid_int16_params(input_scale, 1))
}

/// The [`QSoftmax`] for an int16 input of scale `input_scale` (zero point 0) and softmax
/// `beta`, as TFLite computes its parameters: `input_scale * beta / (10 / 65535)`. Pass the
/// `f32` scale and beta widened to `f64`, as TFLite does, to get its multiplier exactly.
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQSoftmaxInt16Params")]
pub fn build_softmax(input_scale: f64, beta: f64) -> Result<QSoftmax, CalibrationError> {
    check_scale("input_scale", input_scale)?;
    check_scale("beta", beta)?;
    let Multiplier {
        multiplier: input_multiplier,
        shift: input_shift,
    } = quantize_multiplier(input_scale * beta / (10.0 / 65535.0));
    Ok(QSoftmax {
        input_multiplier,
        input_shift,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unusable_scales_are_refused() {
        for bad in 0..4 {
            for value in [0.0, -0.5, f32::NAN, f32::INFINITY, 0.5] {
                let s = |k: usize| if k == bad { value } else { 0.5 };
                let wide = |k: usize| f64::from(s(k));
                let all = |scales: usize| bad >= scales || value == 0.5;
                let requantizer =
                    build_requantizer(s(0), s(1), Quantization::new(s(2), 0), -32768..=32767);
                assert_eq!(requantizer.is_ok(), all(3));
                let add = build_add(
                    Quantization::new(s(0), 0),
                    Quantization::new(s(1), 0),
                    Quantization::new(s(2), 0),
                    -32768..=32767,
                );
                assert_eq!(add.is_ok(), all(3));
                assert_eq!(build_lut(wide(0), 0, wide(1), |x| x).is_ok(), all(2));
                assert_eq!(build_sigmoid_lut(wide(0), 0, wide(1)).is_ok(), all(2));
                assert_eq!(build_tanh_lut(wide(0), 0, wide(1)).is_ok(), all(2));
                assert_eq!(build_softmax(wide(0), wide(1)).is_ok(), all(2));
                assert_eq!(build_sigmoid_int16_params(s(0)).is_ok(), all(1));
                assert_eq!(build_tanh_int16_params(s(0)).is_ok(), all(1));
            }
        }
    }

    /// Zero points for which `x - input_zero_point` leaves the `i32` range.
    #[test]
    fn zero_points_at_the_ends_of_i32() {
        let half = |x: f64| x / 2.0;
        let lut = build_lut(1.0, i32::MIN, 65_536.0, half).unwrap();
        assert_eq!((lut[256], lut[512]), (16_384, 16_384));
        let lut = build_lut(1.0, i32::MAX, 65_536.0, half).unwrap();
        assert_eq!((lut[0], lut[256]), (-16_384, -16_384));
    }

    #[test]
    fn softmax_tables_match_the_builder() {
        let SoftmaxLuts { exp, reciprocal } = build_softmax_luts();
        assert_eq!(exp, super::super::softmax_tables::EXP);
        assert_eq!(reciprocal, super::super::softmax_tables::RECIPROCAL);
    }

    #[test]
    fn micro_softmax_tables_match_the_builder() {
        let SoftmaxLuts { exp, reciprocal } = build_softmax_micro_luts();
        assert_eq!(exp, super::super::softmax_tables::EXP);
        assert_eq!(reciprocal, super::super::softmax_tables::RECIPROCAL_MICRO);
        let mut apart =
            (0..LUT_SIZE).filter(|&i| reciprocal[i] != super::super::softmax_tables::RECIPROCAL[i]);
        assert_eq!(
            (apart.next(), apart.next(), apart.next()),
            (Some(160), Some(294), None)
        );
    }

    #[test]
    fn sigmoid_int16_table_matches_the_builder() {
        assert_eq!(
            build_sigmoid_int16_table(),
            super::super::sigmoid_table::SIGMOID_INT16
        );
    }
}
