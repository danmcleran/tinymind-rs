//! The grid of an integer tensor.

/// The grid that the integers of a tensor stand on: `real = scale * (q - zero_point)`, as
/// TensorFlow Lite defines it. Both numbers come from the model, or from the range of the
/// tensor's values with
/// [`calibration::affine_params_asymmetric`](super::calibration::affine_params_asymmetric).
///
/// The functions that take one also serve 16-bit tensors, so the zero point is an `i32`.
/// Where the result stores it in a smaller type, one that does not fit is refused or becomes
/// the nearest one that does.
///
/// ```
/// use tinymind::int8::Quantization;
/// use tinymind::int8::calibration::{dequantize, quantize};
///
/// let grid = Quantization::new(0.5, 10);
/// assert_eq!(quantize(-3.0, grid, -128..=127), 4);
/// assert_eq!(dequantize(4, grid), -3.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quantization {
    /// The step from one integer to the next, in real units. Above zero.
    pub scale: f32,
    /// The integer that stands for the real value 0.
    pub zero_point: i32,
}

impl Quantization {
    /// The grid with this scale and zero point.
    pub const fn new(scale: f32, zero_point: i32) -> Self {
        Self { scale, zero_point }
    }
}
