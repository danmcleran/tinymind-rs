//! Tables of the detection post-processing.

use super::error::{CalibrationError, check_scale};
use super::scales::offset_from;

/// The 256-entry half-size table of one box dimension for
/// [`QDetectionParams`](crate::int8::detection::QDetectionParams): entry `k` is
/// `0.5 * exp(v / size_scale)` for the int8 value `k - 128` dequantized to `f32` as `v`,
/// the quotient and `exp` in `f64`, as TFLite Micro decodes. `size_scale` is TFLite's
/// `h_scale` or `w_scale`.
///
/// An error for a scale that is not finite and above zero.
///
/// ```
/// use tinymind::int8::calibration::build_detection_half_size_table;
///
/// let table = build_detection_half_size_table(0.05, 0, 5.0).unwrap();
/// assert_eq!(table[128], 0.5); // the value 0: 0.5 * exp(0)
/// ```
#[doc(alias = "buildQDetectionHalfSizeTable")]
pub fn build_detection_half_size_table(
    box_scale: f32,
    box_zero_point: i32,
    size_scale: f32,
) -> Result<[f64; 256], CalibrationError> {
    check_scale("box_scale", box_scale)?;
    check_scale("size_scale", size_scale)?;
    Ok(core::array::from_fn(|k| {
        let value = box_scale * offset_from(k as i32 - 128, box_zero_point);
        0.5 * (f64::from(value) / f64::from(size_scale)).exp()
    }))
}

/// The 256-entry center table of one box coordinate for
/// [`QDetectionParams`](crate::int8::detection::QDetectionParams): entry `k` is
/// `v / center_scale` for the int8 value `k - 128` dequantized to `f32` as `v`, the
/// quotient in `f64`. `center_scale` is TFLite's `y_scale` or `x_scale`.
///
/// An error for a scale that is not finite and above zero.
#[doc(alias = "buildQDetectionCenterTable")]
pub fn build_detection_center_table(
    box_scale: f32,
    box_zero_point: i32,
    center_scale: f32,
) -> Result<[f64; 256], CalibrationError> {
    check_scale("box_scale", box_scale)?;
    check_scale("center_scale", center_scale)?;
    Ok(core::array::from_fn(|k| {
        let value = box_scale * offset_from(k as i32 - 128, box_zero_point);
        f64::from(value) / f64::from(center_scale)
    }))
}

/// The smallest int8 score whose dequantized value is at least `threshold` (TFLite keeps
/// scores `>= threshold`), or 128 when none is.
///
/// ```
/// use tinymind::int8::calibration::detection_score_threshold;
///
/// // Scores on the logistic grid (1/256, -128): 0.3 keeps -51 and up.
/// assert_eq!(detection_score_threshold(1.0 / 256.0, -128, 0.3), -51);
/// assert_eq!(detection_score_threshold(1.0 / 256.0, -128, 1.0), 128);
/// ```
#[doc(alias = "qDetectionScoreThreshold")]
pub fn detection_score_threshold(score_scale: f32, score_zero_point: i32, threshold: f32) -> i32 {
    (-128..=127)
        .find(|&v| score_scale * offset_from(v, score_zero_point) >= threshold)
        .unwrap_or(128)
}
