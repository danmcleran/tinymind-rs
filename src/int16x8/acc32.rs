//! 16x8 layers with `i32` biases and accumulators (C++ `QDense`,
//! `QConv2D`, `QConv2DPerChannel` and `QDepthwiseConv2D` with int16
//! activations, int8 weights and an `int32_t` accumulator, requantized by
//! `Requantizer<int32_t, int16_t>`), as TFLite Micro runs a 16x8 model
//! whose file holds int32 biases: the sum `bias + sum (x - zp) * w` in `i32`,
//! then a 32-bit [`Requantizer32`]. The layers of the parent module are the
//! int64 form, TFLite's default for 16x8.
//!
//! Same names, shapes and conventions as those layers, with
//! [`Requantizer32`] for their requantizers and `i32` biases. A sum
//! that does not fit an `i32` is held at the end of the range on its side,
//! where TFLite Micro's wraps and gives a wrong output.

use super::Requantizer32;

/// 16x8 dense layer with an `i32` accumulator, one requantizer for every
/// output (C++ `QDense<int16_t, int8_t, int32_t, int16_t>`).
///
/// ```
/// use tinymind::int16x8::Requantizer32;
/// use tinymind::int16x8::acc32::QDense;
///
/// static WEIGHTS: [[i8; 2]; 1] = [[3, -2]];
/// const RQ: Requantizer32 =
///     Requantizer32 { multiplier: 1 << 30, shift: 0, zero_point: 0, qmin: -32768, qmax: 32767 };
/// let dense: QDense<'_, 2, 1> =
///     QDense { weights: &WEIGHTS, biases: Some(&[100]), input_zero_point: 0, requantizer: RQ };
/// let mut output = [0; 1];
/// dense.forward(&[1000, -500], &mut output);
/// assert_eq!(output, [2050]); // (100 + 3000 + 1000) / 2
/// ```
pub type QDense<'a, const IN: usize, const OUT: usize> = super::QDense<'a, IN, OUT, Requantizer32>;

/// [`QDense`] with one requantizer per output, as TFLite quantizes dense
/// layers.
pub type QDensePerChannel<'a, const IN: usize, const OUT: usize> =
    super::QDensePerChannel<'a, IN, OUT, Requantizer32>;

/// 16x8 2D convolution with an `i32` accumulator, NHWC, one requantizer
/// for every filter (C++ `QConv2D<int16_t, int8_t, int32_t, int16_t>`).
pub type QConv2D<
    'a,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize = 1,
    const SW: usize = 1,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
> = super::QConv2D<'a, C, KH, KW, F, SH, SW, PT, PB, PL, PR, Requantizer32>;

/// [`QConv2D`] with one requantizer per filter, as TFLite quantizes
/// convolutions. A 1x1 kernel is a pointwise convolution.
pub type QConv2DPerChannel<
    'a,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize = 1,
    const SW: usize = 1,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
> = super::QConv2DPerChannel<'a, C, KH, KW, F, SH, SW, PT, PB, PL, PR, Requantizer32>;

/// 16x8 depthwise 2D convolution with an `i32` accumulator, one requantizer
/// per channel (C++ `QDepthwiseConv2D<int16_t, int8_t, int32_t,
/// int16_t>`).
pub type QDepthwiseConv2D<
    'a,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const SH: usize = 1,
    const SW: usize = 1,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
> = super::QDepthwiseConv2D<'a, C, KH, KW, SH, SW, PT, PB, PL, PR, Requantizer32>;
