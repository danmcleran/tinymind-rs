//! Int8 pooling over NHWC tensors, ported from tinymind (C++) `cpp/qpool2d.hpp`.
//! Re-exported from [`int8`](super).
//!
//! Input and output share one scale and zero point: the maximum of the
//! integers is the integer of the maximum, and the mean of `q` rounded to the
//! nearest integer is the mean of the real values on the same grid. No
//! requantizer is needed; follow with one to change the scale.

use core::num::NonZeroU64;

use super::conv::{tap, window_fits};
use super::tta::div_round;

/// `numerator / denominator` rounded half away from zero, 0 for a zero
/// denominator (C++ `detail::roundedDivide`). Total: where the C++ would
/// overflow (a numerator within `denominator / 2` of the `i32` rails) the sum
/// wraps, and `i32::MIN / -1` gives 0.
pub(crate) fn rounded_divide(numerator: i32, denominator: i32) -> i32 {
    let half = denominator / 2;
    let biased = if numerator >= 0 {
        numerator.wrapping_add(half)
    } else {
        numerator.wrapping_sub(half)
    };
    biased.checked_div(denominator).unwrap_or(0)
}

/// A value the pools take: `i8`, or `i16` for the pools of [`int16x8`](crate::int16x8).
pub(crate) trait PoolValue: Copy + Ord + Into<i32> + Into<i64> {
    /// The lowest value.
    const LOWEST: Self;
    /// The most taps whose sum, with half of their count added to round it, always fits an
    /// `i32`: `n * |lowest| + n / 2 <= i32::MAX`.
    const MAX_TAPS: u32;

    /// `v`, cut to this type.
    fn truncate(v: i32) -> Self;

    /// Clamp to `[qmin, qmax]` with two separate tests, as the C++ does: with
    /// `qmin > qmax` the result is `qmax` (and `clamp` would panic).
    #[inline]
    fn saturate(v: i32, (qmin, qmax): (Self, Self)) -> Self {
        let mut v = v;
        if v < qmin.into() {
            v = qmin.into();
        }
        if v > qmax.into() {
            v = qmax.into();
        }
        Self::truncate(v)
    }

    /// Clamp to `[qmin, qmax]` as the C++ padded pool does, `v < qmin ? qmin :
    /// (v > qmax ? qmax : v)`: with `qmin > qmax` a value below `qmin` gives
    /// `qmin`, where [`saturate`](Self::saturate) (the unpadded pools') gives `qmax`.
    /// Results differ only for such an empty range.
    #[inline]
    fn saturate_low_first(v: i32, (qmin, qmax): (Self, Self)) -> Self {
        if v < qmin.into() {
            qmin
        } else if v > qmax.into() {
            qmax
        } else {
            Self::truncate(v)
        }
    }
}

impl PoolValue for i8 {
    const LOWEST: Self = i8::MIN;
    const MAX_TAPS: u32 = 16_711_935;

    #[inline]
    fn truncate(v: i32) -> Self {
        v as i8
    }
}

impl PoolValue for i16 {
    const LOWEST: Self = i16::MIN;
    const MAX_TAPS: u32 = 65_535;

    #[inline]
    fn truncate(v: i32) -> Self {
        v as i16
    }
}

/// Whether every window of a pool holds an input tap: the input has rows and
/// columns, and the padding of each side is below the window's extent on its
/// axis (the C++ asserts both). `padding_h` is (top, bottom), `padding_w` is
/// (left, right).
pub(crate) const fn padding_fits(
    (h, w): (usize, usize),
    (ph, pw): (usize, usize),
    padding_h: (usize, usize),
    padding_w: (usize, usize),
) -> bool {
    h > 0 && w > 0 && padding_h.0 < ph && padding_h.1 < ph && padding_w.0 < pw && padding_w.1 < pw
}

/// The input rows `first..last` under output position `o` of a padded pool:
/// stride `s`, `p` rows of leading padding, a window of `k`, an input of `n`
/// rows (C++ `detail::poolWindow`).
#[inline]
pub(crate) fn pool_window(o: usize, s: usize, p: usize, k: usize, n: usize) -> (usize, usize) {
    let start = o * s; // in padded coordinates
    let first = start.saturating_sub(p);
    let last = (start + k).saturating_sub(p).min(n);
    (first, last)
}

/// Max pooling over `PH` x `PW` windows at strides `SH`, `SW` (default: the
/// window size, non-overlapping), with `PT`, `PB`, `PL` and `PR` rows and
/// columns of padding (default none) (C++ `QMaxPool2D`).
///
/// A padded tap is no tap: the maximum is over the window's input taps, as
/// TFLite's SAME max pooling and ONNX's padded MaxPool take it. The input
/// must have rows and columns, and each padding must be below the window's
/// extent on its axis, so every window holds an input tap.
///
/// ```
/// use tinymind::int8::QMaxPool2D;
///
/// // 3x3 windows at stride 2 with one row and column of padding all round:
/// // TensorFlow's SAME pooling of a 3x3 map, to 2x2.
/// let input = [[[1i8], [2], [3]], [[4], [5], [6]], [[7], [8], [-9]]];
/// let mut output = [[[0i8; 1]; 2]; 2];
/// QMaxPool2D::<3, 3, 2, 2, 1, 1, 1, 1>.forward(&input, &mut output);
/// assert_eq!(output, [[[5], [6]], [[8], [8]]]);
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct QMaxPool2D<
    const PH: usize,
    const PW: usize,
    const SH: usize = PH,
    const SW: usize = PW,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
>;

impl<
    const PH: usize,
    const PW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> QMaxPool2D<PH, PW, SH, SW, PT, PB, PL, PR>
{
    /// One forward pass over an `H` x `W` x `C` input into an `OH` x `OW` x
    /// `C` output, with `OH = (H + PT + PB - PH) / SH + 1` and likewise `OW`
    /// (a compile error otherwise).
    pub fn forward<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
    ) {
        Self::pool(input, output);
    }

    /// The pass, for the int16 pool too.
    pub(crate) fn pool<
        T: PoolValue,
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        input: &[[[T; C]; W]; H],
        output: &mut [[[T; C]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0
                    && padding_fits((H, W), (PH, PW), (PT, PB), (PL, PR))
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QMaxPool2D: the output size does not match the input, window, strides and padding, the padding is not below the window, or the input is empty"
            )
        };
        if PT | PB | PL | PR != 0 {
            Self::forward_padded(input, output);
            return;
        }
        for (oh, out_row) in output.iter_mut().enumerate() {
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                for (c, out) in out_pixel.iter_mut().enumerate() {
                    let mut max = T::LOWEST;
                    for kh in 0..PH {
                        for kw in 0..PW {
                            let x = tap(input, oh * SH + kh, ow * SW + kw, 0, 0);
                            if let Some(&x) = x.and_then(|p| p.get(c)) {
                                max = max.max(x);
                            }
                        }
                    }
                    *out = max;
                }
            }
        }
    }

    /// The padded layer: each window clipped to the input. Starting from
    /// the lowest value instead of the C++'s first tap gives the same maximum, as
    /// every window holds a tap.
    fn forward_padded<
        T: PoolValue,
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        input: &[[[T; C]; W]; H],
        output: &mut [[[T; C]; OW]; OH],
    ) {
        for (oh, out_row) in output.iter_mut().enumerate() {
            let (ih0, ih1) = pool_window(oh, SH, PT, PH, H);
            let rows = input.get(ih0..ih1).unwrap_or(&[]);
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                let (iw0, iw1) = pool_window(ow, SW, PL, PW, W);
                *out_pixel = [T::LOWEST; C];
                for row in rows {
                    for pixel in row.get(iw0..iw1).unwrap_or(&[]) {
                        for (out, &x) in out_pixel.iter_mut().zip(pixel) {
                            *out = (*out).max(x);
                        }
                    }
                }
            }
        }
    }
}

/// Whether a `ph` x `pw` window over an `h` x `w` input averages at most `max`
/// taps, so in 32 bits (C++ `detail::PoolSum`). A padded window can be larger
/// than the input, but never holds more taps than all of it. The limit is a
/// `u32` and the product a `u64`, as the int8 limit does not fit a 16-bit
/// `usize`.
pub(crate) const fn averages_in_32_bits(
    ph: usize,
    h: usize,
    pw: usize,
    w: usize,
    max: u32,
) -> bool {
    let rows = if ph < h { ph } else { h };
    let cols = if pw < w { pw } else { w };
    match (rows as u64).checked_mul(cols as u64) {
        Some(taps) => taps <= max as u64,
        None => false,
    }
}

/// The mean of channel `c` over the pixels `cols.0..cols.1` of `rows`, rounded
/// half away from zero: the average of a window too large for 32 bits, summed
/// and divided in 64. 0 for a window without taps.
pub(crate) fn wide_mean<T: Copy + Into<i64>, const C: usize, const W: usize>(
    rows: &[[[T; C]; W]],
    cols: (usize, usize),
    c: usize,
) -> i32 {
    let mut sum = 0i64;
    let mut taps = 0u64;
    for row in rows {
        for pixel in row.get(cols.0..cols.1).unwrap_or(&[]) {
            if let Some(&x) = pixel.get(c) {
                sum = sum.wrapping_add(x.into());
                taps = taps.wrapping_add(1);
            }
        }
    }
    NonZeroU64::new(taps).map_or(0, |taps| div_round(sum, taps) as i32)
}

/// Average pooling over `PH` x `PW` windows at strides `SH`, `SW` (default: the
/// window size), with `PT`, `PB`, `PL` and `PR` rows and columns of padding
/// (default none): the sum of the window's input taps divided by their
/// count, rounded half away from zero, then clamped to `[qmin, qmax]` (C++
/// `QAvgPool2D`).
///
/// A padded tap is no tap, so a window over the border divides by fewer
/// taps: TFLite Micro's AVERAGE_POOL_2D, and ONNX's AveragePool with
/// `count_include_pad = 0`. Padding as in [`QMaxPool2D`].
///
/// With `qmin > qmax` (an empty range) the result is `qmax` without
/// padding but `qmin` for a padded layer's averages below `qmin`, as the two
/// C++ paths clamp in different orders.
///
/// Any size gives the right average: a window of more than 16,711,935 taps,
/// whose sum could overflow an `i32`, is added up and divided in an `i64`,
/// which is slower on a 32-bit core. The size decides it at compile time, so
/// smaller windows pay nothing.
#[derive(Clone, Copy, Debug)]
pub struct QAvgPool2D<
    const PH: usize,
    const PW: usize,
    const SH: usize = PH,
    const SW: usize = PW,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
> {
    /// Lowest output value.
    pub qmin: i8,
    /// Highest output value.
    pub qmax: i8,
}

impl<
    const PH: usize,
    const PW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> QAvgPool2D<PH, PW, SH, SW, PT, PB, PL, PR>
{
    /// One forward pass; sizes as in [`QMaxPool2D::forward`].
    pub fn forward<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
    ) {
        Self::average(input, output, (self.qmin, self.qmax));
    }

    /// The pass, for the int16 pool too: `range` is the lowest and the highest output.
    pub(crate) fn average<
        T: PoolValue,
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        input: &[[[T; C]; W]; H],
        output: &mut [[[T; C]; OW]; OH],
        range: (T, T),
    ) {
        const {
            assert!(
                C > 0
                    && padding_fits((H, W), (PH, PW), (PT, PB), (PL, PR))
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QAvgPool2D: the output size does not match the input, window, strides and padding, or the layer is invalid"
            )
        };
        if const { !averages_in_32_bits(PH, H, PW, W, T::MAX_TAPS) } {
            Self::forward_wide(input, output, range);
            return;
        }
        if PT | PB | PL | PR != 0 {
            Self::forward_padded(input, output, range);
            return;
        }
        // As the C++ casts the window area to int32_t.
        let area = const { PH.wrapping_mul(PW) as i32 };
        for (oh, out_row) in output.iter_mut().enumerate() {
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                for (c, out) in out_pixel.iter_mut().enumerate() {
                    let mut sum = 0i32;
                    for kh in 0..PH {
                        for kw in 0..PW {
                            let x = tap(input, oh * SH + kh, ow * SW + kw, 0, 0);
                            if let Some(&x) = x.and_then(|p| p.get(c)) {
                                sum = sum.wrapping_add(x.into());
                            }
                        }
                    }
                    *out = T::saturate(rounded_divide(sum, area), range);
                }
            }
        }
    }

    /// The padded layer: each window clipped to the input and divided by its
    /// own tap count.
    fn forward_padded<
        T: PoolValue,
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        input: &[[[T; C]; W]; H],
        output: &mut [[[T; C]; OW]; OH],
        range: (T, T),
    ) {
        for (oh, out_row) in output.iter_mut().enumerate() {
            let (ih0, ih1) = pool_window(oh, SH, PT, PH, H);
            let rows = input.get(ih0..ih1).unwrap_or(&[]);
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                let (iw0, iw1) = pool_window(ow, SW, PL, PW, W);
                // As the C++ casts the tap count to int32_t.
                let count = (rows.len().wrapping_mul(iw1.saturating_sub(iw0))) as i32;
                let mut sums = [0i32; C];
                for row in rows {
                    for pixel in row.get(iw0..iw1).unwrap_or(&[]) {
                        for (sum, &x) in sums.iter_mut().zip(pixel) {
                            *sum = sum.wrapping_add(x.into());
                        }
                    }
                }
                for (out, &sum) in out_pixel.iter_mut().zip(&sums) {
                    *out = T::saturate_low_first(rounded_divide(sum, count), range);
                }
            }
        }
    }

    /// Windows too large to average in 32 bits, clamped as the padded or the
    /// unpadded layer clamps.
    fn forward_wide<
        T: PoolValue,
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        input: &[[[T; C]; W]; H],
        output: &mut [[[T; C]; OW]; OH],
        range: (T, T),
    ) {
        for (oh, out_row) in output.iter_mut().enumerate() {
            // Unpadded, the window lies inside the input (window_fits).
            let (ih0, ih1) = pool_window(oh, SH, PT, PH, H);
            let rows = input.get(ih0..ih1).unwrap_or(&[]);
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                let cols = pool_window(ow, SW, PL, PW, W);
                for (c, out) in out_pixel.iter_mut().enumerate() {
                    let avg = wide_mean(rows, cols, c);
                    *out = if PT | PB | PL | PR != 0 {
                        T::saturate_low_first(avg, range)
                    } else {
                        T::saturate(avg, range)
                    };
                }
            }
        }
    }
}

/// Global average pooling: one value per channel, the mean over every pixel,
/// rounded and clamped as in [`QAvgPool2D`] (C++ `QGlobalAvgPool2D`). Its
/// output can feed a dense head in place of a large flatten-to-dense layer.
/// Any size gives the right average, as there.
#[derive(Clone, Copy, Debug)]
pub struct QGlobalAvgPool2D {
    /// Lowest output value.
    pub qmin: i8,
    /// Highest output value.
    pub qmax: i8,
}

impl QGlobalAvgPool2D {
    /// One forward pass over an `H` x `W` x `C` input.
    pub fn forward<const H: usize, const W: usize, const C: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
    ) -> [i8; C] {
        Self::average(input, (self.qmin, self.qmax))
    }

    /// The pass, for the int16 pool too: `range` is the lowest and the highest output.
    pub(crate) fn average<T: PoolValue, const H: usize, const W: usize, const C: usize>(
        input: &[[[T; C]; W]; H],
        range: (T, T),
    ) -> [T; C] {
        const {
            assert!(
                H > 0 && W > 0 && C > 0,
                "QGlobalAvgPool2D: every size must be above zero"
            )
        };
        if const { !averages_in_32_bits(H, H, W, W, T::MAX_TAPS) } {
            let mut output = [T::LOWEST; C];
            for (c, out) in output.iter_mut().enumerate() {
                *out = T::saturate(wide_mean(input, (0, W), c), range);
            }
            return output;
        }
        let area = const { H.wrapping_mul(W) as i32 };
        // Channel by channel, as the C++ runs it, so no per-channel sums are
        // kept on the stack.
        let mut output = [T::LOWEST; C];
        for (c, out) in output.iter_mut().enumerate() {
            let sum = input
                .iter()
                .flatten()
                .filter_map(|pixel| pixel.get(c))
                .fold(0i32, |sum, &x| sum.wrapping_add(x.into()));
            *out = T::saturate(rounded_divide(sum, area), range);
        }
        output
    }
}
