//! Int8 pooling over NHWC tensors, ported from tinymind (C++) `cpp/qpool2d.hpp`.
//! Re-exported from [`int8`](super).
//!
//! Input and output share one scale and zero point: the maximum of the
//! integers is the integer of the maximum, and the mean of `q` rounded to the
//! nearest integer is the mean of the real values on the same grid. No
//! requantizer is needed; follow with one to change the scale.

use super::conv::{tap, window_fits};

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

/// Clamp to `[qmin, qmax]` with two separate tests, as the C++ does: with
/// `qmin > qmax` the result is `qmax` (and `clamp` would panic).
fn saturate(v: i32, qmin: i8, qmax: i8) -> i8 {
    let mut v = v;
    if v < i32::from(qmin) {
        v = i32::from(qmin);
    }
    if v > i32::from(qmax) {
        v = i32::from(qmax);
    }
    v as i8
}

/// Clamp to `[qmin, qmax]` as the C++ padded pool does, `v < qmin ? qmin :
/// (v > qmax ? qmax : v)`: with `qmin > qmax` a value below `qmin` gives
/// `qmin`, where [`saturate`] (the unpadded pools') gives `qmax`. Results
/// differ only for such an empty range.
fn saturate_low_first(v: i32, qmin: i8, qmax: i8) -> i8 {
    if v < i32::from(qmin) {
        qmin
    } else if v > i32::from(qmax) {
        qmax
    } else {
        v as i8
    }
}

/// Whether a pool's padding is valid: each side below the window's extent
/// on its axis, so every window holds an input tap (the C++ asserts it).
pub(crate) const fn padding_fits(
    ph: usize,
    pw: usize,
    pt: usize,
    pb: usize,
    pl: usize,
    pr: usize,
) -> bool {
    pt < ph && pb < ph && pl < pw && pr < pw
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
/// TFLite's SAME max pooling and ONNX's padded MaxPool take it. Each padding
/// must be below the window's extent on its axis, so every window holds an
/// input tap.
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
        const {
            assert!(
                C > 0
                    && padding_fits(PH, PW, PT, PB, PL, PR)
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QMaxPool2D: the output size does not match the input, window, strides and padding, or the layer is invalid"
            )
        };
        if PT | PB | PL | PR != 0 {
            Self::forward_padded(input, output);
            return;
        }
        for (oh, out_row) in output.iter_mut().enumerate() {
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                for (c, out) in out_pixel.iter_mut().enumerate() {
                    let mut max = i8::MIN;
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
    /// `i8::MIN` instead of the C++'s first tap gives the same maximum, as
    /// every window holds a tap.
    fn forward_padded<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
    ) {
        for (oh, out_row) in output.iter_mut().enumerate() {
            let (ih0, ih1) = pool_window(oh, SH, PT, PH, H);
            let rows = input.get(ih0..ih1).unwrap_or(&[]);
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                let (iw0, iw1) = pool_window(ow, SW, PL, PW, W);
                *out_pixel = [i8::MIN; C];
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

/// The most taps whose int8 sum, with half of their count added to round it,
/// always fits an `i32`: `n * 128 + n / 2 <= i32::MAX`.
const MAX_TAPS: u32 = 16_711_935;

/// Whether `h * w` is at most `max`. The limit is a `u32` and the product a
/// `u64`, as the int8 limit does not fit a 16-bit `usize`.
pub(crate) const fn taps_fit(h: usize, w: usize, max: u32) -> bool {
    match (h as u64).checked_mul(w as u64) {
        Some(taps) => taps <= max as u64,
        None => false,
    }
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
/// A window has at most 16,711,935 taps, or the call does not compile: more
/// could overflow the `i32` sum.
///
/// The largest window compiles, and one more tap does not:
///
/// ```
/// use tinymind::int8::QAvgPool2D;
///
/// static INPUT: [[[i8; 1]; 65537]; 255] = [[[i8::MIN; 1]; 65537]; 255];
/// let mut output = [[[0i8; 1]; 1]; 1];
/// let pool = QAvgPool2D::<255, 65537> { qmin: i8::MIN, qmax: i8::MAX };
/// pool.forward(&INPUT, &mut output);
/// assert_eq!(output, [[[i8::MIN]]]);
/// ```
///
/// ```compile_fail
/// use tinymind::int8::QAvgPool2D;
///
/// static INPUT: [[[i8; 1]; 65281]; 256] = [[[i8::MIN; 1]; 65281]; 256];
/// let mut output = [[[0i8; 1]; 1]; 1];
/// let pool = QAvgPool2D::<256, 65281> { qmin: i8::MIN, qmax: i8::MAX };
/// pool.forward(&INPUT, &mut output);
/// ```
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
        const {
            assert!(
                C > 0
                    && padding_fits(PH, PW, PT, PB, PL, PR)
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QAvgPool2D: the output size does not match the input, window, strides and padding, or the layer is invalid"
            );
            assert!(
                taps_fit(PH, PW, MAX_TAPS),
                "QAvgPool2D: the sum of a window this large could overflow an i32"
            )
        };
        if PT | PB | PL | PR != 0 {
            self.forward_padded(input, output);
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
                                sum = sum.wrapping_add(i32::from(x));
                            }
                        }
                    }
                    *out = saturate(rounded_divide(sum, area), self.qmin, self.qmax);
                }
            }
        }
    }

    /// The padded layer: each window clipped to the input and divided by its
    /// own tap count.
    fn forward_padded<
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
                            *sum = sum.wrapping_add(i32::from(x));
                        }
                    }
                }
                for (out, &sum) in out_pixel.iter_mut().zip(&sums) {
                    *out = saturate_low_first(rounded_divide(sum, count), self.qmin, self.qmax);
                }
            }
        }
    }
}

/// Global average pooling: one value per channel, the mean over every pixel,
/// rounded and clamped as in [`QAvgPool2D`] (C++ `QGlobalAvgPool2D`). Its
/// output can feed a dense head in place of a large flatten-to-dense layer.
/// The input has at most 16,711,935 pixels, or the call does not compile.
///
/// ```
/// use tinymind::int8::QGlobalAvgPool2D;
///
/// static INPUT: [[[i8; 1]; 65537]; 255] = [[[i8::MIN; 1]; 65537]; 255];
/// let pool = QGlobalAvgPool2D { qmin: -128, qmax: 127 };
/// assert_eq!(pool.forward(&INPUT), [i8::MIN]);
/// ```
///
/// ```compile_fail
/// use tinymind::int8::QGlobalAvgPool2D;
///
/// static INPUT: [[[i8; 1]; 65281]; 256] = [[[i8::MIN; 1]; 65281]; 256];
/// let pool = QGlobalAvgPool2D { qmin: -128, qmax: 127 };
/// pool.forward(&INPUT);
/// ```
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
        const {
            assert!(
                H > 0 && W > 0 && C > 0,
                "QGlobalAvgPool2D: every size must be above zero"
            );
            assert!(
                taps_fit(H, W, MAX_TAPS),
                "QGlobalAvgPool2D: the sum of an input this large could overflow an i32"
            )
        };
        let area = const { H.wrapping_mul(W) as i32 };
        // Channel by channel, as the C++ runs it, so no per-channel sums are
        // kept on the stack.
        let mut output = [0i8; C];
        for (c, out) in output.iter_mut().enumerate() {
            let sum = input
                .iter()
                .flatten()
                .filter_map(|pixel| pixel.get(c))
                .fold(0i32, |sum, &x| sum.wrapping_add(i32::from(x)));
            *out = saturate(rounded_divide(sum, area), self.qmin, self.qmax);
        }
        output
    }
}
