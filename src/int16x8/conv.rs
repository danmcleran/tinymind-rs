//! 16x8 convolutions. Re-exported from [`int16x8`](super).

use super::dense::{SUM32_TERMS, bias_of, dot, dot32, dot32_zp0};
use super::requantize::{LayerRequantizer, Requantizer};
use crate::int8::conv::{tap, window_fits};

/// Whether a gathered 16x8 convolution window (zero point 0) runs two output
/// pixels and two filters per pass ([`dot2x2_zp0`]), so each tap and weight
/// loaded serves two products. ARMv6-M keeps one pixel and one filter at a
/// time; it is told apart by its lack of 32-bit atomic instructions, the
/// closest sign stable Rust's `cfg` offers.
/// `--cfg tinymind_armv6m_paths` selects the ARMv6-M form on any target, so
/// the differential fuzzer can check it on the host (see `lib.rs`).
const BLOCKS_2X2: bool = cfg!(all(target_has_atomic = "32", not(tinymind_armv6m_paths)));

/// [`dot32_zp0`] for two windows and two filters at once: the four sums
/// `x0 . w0`, `x1 . w0`, `x0 . w1`, `x1 . w1`, each over at most
/// [`SUM32_TERMS`] terms.
#[inline]
fn dot2x2_zp0(x0: &[i16], x1: &[i16], w0: &[i8], w1: &[i8]) -> [i32; 4] {
    x0.iter().zip(x1).zip(w0.iter().zip(w1)).fold(
        [0i32; 4],
        |[a00, a01, a10, a11], ((&x0, &x1), (&w0, &w1))| {
            let (x0, x1, w0, w1) = (i32::from(x0), i32::from(x1), i32::from(w0), i32::from(w1));
            [
                a00.wrapping_add(x0 * w0),
                a01.wrapping_add(x1 * w0),
                a10.wrapping_add(x0 * w1),
                a11.wrapping_add(x1 * w1),
            ]
        },
    )
}

/// The convolution shared by [`QConv2D`] and [`QConv2DPerChannel`]: filter
/// `f`'s accumulator, tap by tap, with padded taps (the zero point) adding
/// nothing.
#[allow(clippy::too_many_arguments)]
fn conv2d<
    'r,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
    R: LayerRequantizer + 'r,
>(
    input: &[[[i16; C]; W]; H],
    output: &mut [[[i16; F]; OW]; OH],
    weights: &[[[[i8; C]; KW]; KH]; F],
    biases: Option<&[R::Bias; F]>,
    zp: i16,
    stride: (usize, usize),
    pad: (usize, usize),
    requantizer: impl Fn(usize) -> Option<&'r R>,
) {
    let zp = i32::from(zp);
    let output_of =
        |f: usize, sum: i32| requantizer(f).map_or(0, |rq| rq.output(bias_of(biases, f), sum));
    // A window of at most SUM32_TERMS products sums in i32 (exactly). Its
    // taps are gathered once per pixel, the padding as the zero point (which
    // adds nothing), so each filter is one straight dot over its flattened
    // weights.
    if KH * KW * C <= SUM32_TERMS {
        let n = KH * KW * C;
        let mut window = [0i16; SUM32_TERMS];
        let mut window1 = [0i16; SUM32_TERMS];
        let gather = |window: &mut [i16; SUM32_TERMS], oh: usize, ow: usize| {
            let mut taps = window.chunks_exact_mut(C.max(1));
            for kh in 0..KH {
                for kw in 0..KW {
                    if let Some(slot) = taps.next() {
                        match tap(input, oh * stride.0 + kh, ow * stride.1 + kw, pad.0, pad.1) {
                            Some(x) => slot.copy_from_slice(x),
                            None => slot.fill(zp as i16),
                        }
                    }
                }
            }
        };
        for (oh, row) in output.iter_mut().enumerate() {
            // TFLite's int16 grids have zero point 0: two pixels and two
            // filters at a time, so each tap and weight loaded serves two
            // products (see BLOCKS_2X2).
            let pairs = if BLOCKS_2X2 && zp == 0 && F >= 2 {
                OW / 2
            } else {
                0
            };
            let (paired, single) = row.split_at_mut(2 * pairs);
            for (p, pair) in paired.chunks_exact_mut(2).enumerate() {
                let ow = 2 * p;
                gather(&mut window, oh, ow);
                gather(&mut window1, oh, ow + 1);
                let x0 = window.get(..n).unwrap_or(&[]);
                let x1 = window1.get(..n).unwrap_or(&[]);
                let [pixel0, pixel1] = pair else { continue };
                // Filter pairs by index: at opt-level z a zip of
                // `chunks_exact` iterators kept a division by an opaque chunk
                // size, a reachable panic.
                for p in 0..F / 2 {
                    let (f0, f1) = (2 * p, 2 * p + 1);
                    let (Some(w0), Some(w1)) = (weights.get(f0), weights.get(f1)) else {
                        continue;
                    };
                    let w0 = w0.as_flattened().as_flattened();
                    let w1 = w1.as_flattened().as_flattened();
                    let [a00, a01, a10, a11] = dot2x2_zp0(x0, x1, w0, w1);
                    if let Some([y00, y01]) = pixel0.get_mut(f0..f0 + 2) {
                        *y00 = output_of(f0, a00);
                        *y01 = output_of(f1, a10);
                    }
                    if let Some([y10, y11]) = pixel1.get_mut(f0..f0 + 2) {
                        *y10 = output_of(f0, a01);
                        *y11 = output_of(f1, a11);
                    }
                }
                // An odd last filter, one pixel at a time.
                let f = F - 1;
                if F % 2 == 1 {
                    if let (Some(y0), Some(y1), Some(w)) =
                        (pixel0.get_mut(f), pixel1.get_mut(f), weights.get(f))
                    {
                        let w = w.as_flattened().as_flattened();
                        *y0 = output_of(f, dot32_zp0(x0, w));
                        *y1 = output_of(f, dot32_zp0(x1, w));
                    }
                }
            }
            for (i, pixel) in single.iter_mut().enumerate() {
                let ow = 2 * pairs + i;
                gather(&mut window, oh, ow);
                let window = window.get(..n).unwrap_or(&[]);
                for (f, (y, filter)) in pixel.iter_mut().zip(weights).enumerate() {
                    let w = filter.as_flattened().as_flattened();
                    let sum = if zp == 0 {
                        dot32_zp0(window, w)
                    } else {
                        dot32(window, w, zp)
                    };
                    *y = output_of(f, sum);
                }
            }
        }
        return;
    }
    // A larger window: tap by tap, each tap's dot in i32 chunks.
    for (oh, row) in output.iter_mut().enumerate() {
        for (ow, pixel) in row.iter_mut().enumerate() {
            for (f, (y, filter)) in pixel.iter_mut().zip(weights).enumerate() {
                let mut sum = 0i64;
                for (kh, taps) in filter.iter().enumerate() {
                    for (kw, w) in taps.iter().enumerate() {
                        if let Some(x) =
                            tap(input, oh * stride.0 + kh, ow * stride.1 + kw, pad.0, pad.1)
                        {
                            sum = sum.wrapping_add(dot(x, w, zp));
                        }
                    }
                }
                *y = requantizer(f).map_or(0, |rq| rq.output_wide(bias_of(biases, f), sum));
            }
        }
    }
}

macro_rules! conv_layer {
    ($(#[$doc:meta])* $name:ident, $rq_field:ident: $rq_ty:ty, $rq_doc:literal, |$s:ident, $f:ident| $rq:expr, $all:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug)]
        pub struct $name<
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
            R: LayerRequantizer = Requantizer,
        > {
            /// OHWI weights, `[F][KH][KW][C]`.
            pub weights: &'a [[[[i8; C]; KW]; KH]; F],
            /// One bias per filter (`i64`, or `i32` in [`acc32`](super::acc32)), or `None`.
            pub biases: Option<&'a [R::Bias; F]>,
            /// The input tensor's zero point (also the padding's value).
            pub input_zero_point: i16,
            #[doc = $rq_doc]
            pub $rq_field: $rq_ty,
        }

        impl<
            const C: usize,
            const KH: usize,
            const KW: usize,
            const F: usize,
            const SH: usize,
            const SW: usize,
            const PT: usize,
            const PB: usize,
            const PL: usize,
            const PR: usize,
            R: LayerRequantizer,
        > $name<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR, R>
        {
            /// One forward pass: `input` is `[H][W][C]`, `output`
            /// `[OH][OW][F]`, with `OH = (H + PT + PB - KH) / SH + 1` and
            /// likewise `OW`, or the call does not compile.
            pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
                &self,
                input: &[[[i16; C]; W]; H],
                output: &mut [[[i16; F]; OW]; OH],
            ) {
                const {
                    assert!(
                        C > 0
                            && F > 0
                            && window_fits(H, KH, SH, PT, PB, OH)
                            && window_fits(W, KW, SW, PL, PR, OW),
                        "the output size does not match the input, kernel, strides and padding, or the layer is invalid"
                    )
                };
                let $s = self;
                conv2d(
                    input,
                    output,
                    self.weights,
                    self.biases,
                    self.input_zero_point,
                    (SH, SW),
                    (PT, PL),
                    |$f| $rq,
                );
                if let Some(biases) = self.biases {
                    let output = output.as_flattened_mut().as_flattened_mut();
                    R::settle(output, biases, $all);
                }
            }
        }
    };
}

conv_layer!(
    /// 16x8 2D convolution, NHWC, one requantizer for every filter (C++
    /// `QConv2D` with int16 activations): the int8
    /// [`QConv2D`](crate::int8::QConv2D)'s shapes and conventions.
    QConv2D,
    requantizer: R,
    "Rescales each accumulator to the output tensor's grid.",
    |s, _f| Some(&s.requantizer),
    core::slice::from_ref(&s.requantizer)
);

conv_layer!(
    /// [`QConv2D`] with one requantizer per filter, as TFLite quantizes
    /// convolutions. A 1x1 kernel is a pointwise convolution.
    QConv2DPerChannel,
    requantizers: &'a [R; F],
    "`requantizers[f]` rescales filter `f`.",
    |s, f| s.requantizers.get(f),
    s.requantizers
);

/// 16x8 depthwise 2D convolution: one `KH` x `KW` filter per channel,
/// channels not mixed, one requantizer per channel (C++ `QDepthwiseConv2D`
/// with int16 activations): the int8
/// [`QDepthwiseConv2D`](crate::int8::QDepthwiseConv2D)'s shapes and
/// conventions.
#[derive(Clone, Copy, Debug)]
pub struct QDepthwiseConv2D<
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
    R: LayerRequantizer = Requantizer,
> {
    /// `[C][KH][KW]` weights.
    pub weights: &'a [[[i8; KW]; KH]; C],
    /// One bias per channel (`i64`, or `i32` in [`acc32`](super::acc32)), or `None`.
    pub biases: Option<&'a [R::Bias; C]>,
    /// The input tensor's zero point (also the padding's value).
    pub input_zero_point: i16,
    /// `requantizers[c]` rescales channel `c`.
    pub requantizers: &'a [R; C],
}

impl<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
    R: LayerRequantizer,
> QDepthwiseConv2D<'_, C, KH, KW, SH, SW, PT, PB, PL, PR, R>
{
    /// One forward pass: `input` is `[H][W][C]`, `output` `[OH][OW][C]`, with
    /// `OH = (H + PT + PB - KH) / SH + 1` and likewise `OW`, or the call does
    /// not compile.
    pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [[[i16; C]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0 && window_fits(H, KH, SH, PT, PB, OH) && window_fits(W, KW, SW, PL, PR, OW),
                "QDepthwiseConv2D: the output size does not match the input, kernel, strides and padding, or the layer is invalid"
            )
        };
        self.run(input, output);
        if let Some(biases) = self.biases {
            let output = output.as_flattened_mut().as_flattened_mut();
            R::settle(output, biases, self.requantizers);
        }
    }

    /// The pass itself.
    #[inline]
    fn run<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [[[i16; C]; OW]; OH],
    ) {
        let zp = i32::from(self.input_zero_point);
        if KH * KW <= SUM32_TERMS {
            // Each tap looked up once per pixel, every channel summed in i32
            // (a window of at most SUM32_TERMS taps is exact there).
            for (oh, row) in output.iter_mut().enumerate() {
                for (ow, pixel) in row.iter_mut().enumerate() {
                    let mut sums = [0i32; C];
                    for kh in 0..KH {
                        for kw in 0..KW {
                            if let Some(x) = tap(input, oh * SH + kh, ow * SW + kw, PT, PL) {
                                for ((sum, &v), filter) in sums.iter_mut().zip(x).zip(self.weights)
                                {
                                    let w = filter
                                        .get(kh)
                                        .and_then(|t| t.get(kw))
                                        .map_or(0, |&w| i32::from(w));
                                    *sum = sum.wrapping_add((i32::from(v) - zp) * w);
                                }
                            }
                        }
                    }
                    for (c, ((y, sum), rq)) in pixel
                        .iter_mut()
                        .zip(sums)
                        .zip(self.requantizers)
                        .enumerate()
                    {
                        *y = rq.output(bias_of(self.biases, c), sum);
                    }
                }
            }
            return;
        }
        for (oh, row) in output.iter_mut().enumerate() {
            for (ow, pixel) in row.iter_mut().enumerate() {
                for (c, ((y, filter), rq)) in pixel
                    .iter_mut()
                    .zip(self.weights)
                    .zip(self.requantizers)
                    .enumerate()
                {
                    let mut sum = 0i64;
                    for (kh, taps) in filter.iter().enumerate() {
                        for (kw, &w) in taps.iter().enumerate() {
                            if let Some(x) = tap(input, oh * SH + kh, ow * SW + kw, PT, PL) {
                                let x = x.get(c).map_or(zp, |&v| i32::from(v));
                                sum = sum.wrapping_add(i64::from((x - zp) * i32::from(w)));
                            }
                        }
                    }
                    *y = rq.output_wide(bias_of(self.biases, c), sum);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both convolution paths (the gathered window up to 255 taps, tap by
    /// tap above) and both depthwise paths equal a direct i64 sum, with
    /// padding, strides, and zero points 0 and not.
    #[test]
    #[allow(clippy::needless_range_loop)] // the reference indexes as the definition reads
    fn conv_paths_equal_direct_sum() {
        let mut state = 9u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        fn check<const C: usize, const K: usize, const F: usize>(next: &mut impl FnMut() -> u32) {
            const H: usize = 5;
            const OH: usize = 3; // (5 + 1 + 1 - K) / 2 + 1 for K = 3
            let input: [[[i16; C]; H]; H] = core::array::from_fn(|_| {
                core::array::from_fn(|_| core::array::from_fn(|_| (next() >> 16) as i16))
            });
            let weights: [[[[i8; C]; K]; K]; F] = core::array::from_fn(|_| {
                core::array::from_fn(|_| {
                    core::array::from_fn(|_| core::array::from_fn(|_| (next() >> 24) as i8))
                })
            });
            let biases: [i64; F] = core::array::from_fn(|_| i64::from(next() as i32) >> 4);
            let rq = Requantizer {
                multiplier: 1 << 30,
                shift: 20,
                zero_point: 0,
                qmin: i16::MIN,
                qmax: i16::MAX,
            };
            for zp in [0i16, -1234] {
                let layer: QConv2D<'_, C, K, K, F, 2, 2, 1, 1, 1, 1> = QConv2D {
                    weights: &weights,
                    biases: Some(&biases),
                    input_zero_point: zp,
                    requantizer: rq,
                };
                let mut out = [[[0i16; F]; OH]; OH];
                layer.forward(&input, &mut out);
                for (oh, row) in out.iter().enumerate() {
                    for (ow, px) in row.iter().enumerate() {
                        for (f, &y) in px.iter().enumerate() {
                            let mut acc = biases[f];
                            for kh in 0..K {
                                for kw in 0..K {
                                    let (r, c) =
                                        ((oh * 2 + kh) as isize - 1, (ow * 2 + kw) as isize - 1);
                                    if r < 0 || c < 0 || r >= H as isize || c >= H as isize {
                                        continue;
                                    }
                                    for ch in 0..C {
                                        let x = i64::from(input[r as usize][c as usize][ch])
                                            - i64::from(zp);
                                        acc += x * i64::from(weights[f][kh][kw][ch]);
                                    }
                                }
                            }
                            assert_eq!(y, rq.apply(acc), "C {C} zp {zp}");
                        }
                    }
                }
            }
        }
        check::<2, 3, 3>(&mut next); // 18 taps: gathered
        check::<29, 3, 2>(&mut next); // 261 taps: tap by tap
    }
}
