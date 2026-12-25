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

use super::{Requantizer32, SUM32_TERMS, dot, dot32};
use crate::int8::conv::{tap, window_fits};

/// `bias + sum`, held at the ends of `i32`. Only the exact total is held: a
/// partial sum may leave the range and come back.
#[inline]
fn held(bias: i32, sum: i64) -> i32 {
    i64::from(bias)
        .saturating_add(sum)
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// `bias + sum_i (x[i] - zp) * w[i]`, held at the ends of `i32`. Up to
/// [`SUM32_TERMS`] products always fit an `i32` without the bias.
#[inline]
pub(crate) fn dot_held<const N: usize>(bias: i32, x: &[i16; N], w: &[i8; N], zp: i32) -> i32 {
    if N <= SUM32_TERMS {
        bias.saturating_add(dot32(x, w, zp))
    } else {
        held(bias, dot(x, w, zp))
    }
}

/// `biases[i]`, or 0 without biases.
#[inline]
fn bias_of<const N: usize>(biases: Option<&[i32; N]>, i: usize) -> i32 {
    biases.and_then(|b| b.get(i)).copied().unwrap_or(0)
}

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
/// assert_eq!(dense.forward(&[1000, -500]), [2050]); // (100 + 3000 + 1000) / 2
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QDense<'a, const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One `i32` bias per output, or `None`.
    pub biases: Option<&'a [i32; OUT]>,
    /// The input tensor's zero point (TFLite: 0).
    pub input_zero_point: i16,
    /// Rescales each accumulator to the output tensor's grid.
    pub requantizer: Requantizer32,
}

impl<const IN: usize, const OUT: usize> QDense<'_, IN, OUT> {
    /// One forward pass.
    pub fn forward(&self, input: &[i16; IN]) -> [i16; OUT] {
        let zp = i32::from(self.input_zero_point);
        let mut out = [0i16; OUT];
        for (o, (y, w)) in out.iter_mut().zip(self.weights).enumerate() {
            *y = self
                .requantizer
                .apply(dot_held(bias_of(self.biases, o), input, w, zp));
        }
        out
    }
}

/// [`QDense`] with one requantizer per output, as TFLite quantizes dense
/// layers.
#[derive(Clone, Copy, Debug)]
pub struct QDensePerChannel<'a, const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One `i32` bias per output, or `None`.
    pub biases: Option<&'a [i32; OUT]>,
    /// The input tensor's zero point (TFLite: 0).
    pub input_zero_point: i16,
    /// `requantizers[o]` rescales output `o`.
    pub requantizers: &'a [Requantizer32; OUT],
}

impl<const IN: usize, const OUT: usize> QDensePerChannel<'_, IN, OUT> {
    /// One forward pass.
    pub fn forward(&self, input: &[i16; IN]) -> [i16; OUT] {
        let zp = i32::from(self.input_zero_point);
        let mut out = [0i16; OUT];
        for (o, ((y, w), rq)) in out
            .iter_mut()
            .zip(self.weights)
            .zip(self.requantizers)
            .enumerate()
        {
            *y = rq.apply(dot_held(bias_of(self.biases, o), input, w, zp));
        }
        out
    }
}

/// The convolution shared by [`QConv2D`] and [`QConv2DPerChannel`]: filter
/// `f`'s accumulator, tap by tap, with padded taps adding nothing.
#[allow(clippy::too_many_arguments)]
fn conv2d<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
>(
    input: &[[[i16; C]; W]; H],
    output: &mut [[[i16; F]; OW]; OH],
    weights: &[[[[i8; C]; KW]; KH]; F],
    biases: Option<&[i32; F]>,
    zp: i16,
    stride: (usize, usize),
    pad: (usize, usize),
    requantize: impl Fn(usize, i32) -> i16,
) {
    let zp = i32::from(zp);
    for (oh, row) in output.iter_mut().enumerate() {
        for (ow, pixel) in row.iter_mut().enumerate() {
            for (f, (y, filter)) in pixel.iter_mut().zip(weights).enumerate() {
                // A window of at most SUM32_TERMS products sums exactly in
                // `i32`; a larger one adds up its taps in `i64`.
                let (mut short, mut long) = (0i32, 0i64);
                for (kh, taps) in filter.iter().enumerate() {
                    for (kw, w) in taps.iter().enumerate() {
                        if let Some(x) =
                            tap(input, oh * stride.0 + kh, ow * stride.1 + kw, pad.0, pad.1)
                        {
                            if KH * KW * C <= SUM32_TERMS {
                                short = short.wrapping_add(dot32(x, w, zp));
                            } else {
                                long = long.wrapping_add(dot(x, w, zp));
                            }
                        }
                    }
                }
                let bias = bias_of(biases, f);
                let acc = if KH * KW * C <= SUM32_TERMS {
                    bias.saturating_add(short)
                } else {
                    held(bias, long)
                };
                *y = requantize(f, acc);
            }
        }
    }
}

macro_rules! conv_layer {
    ($(#[$doc:meta])* $name:ident, $rq_field:ident: $rq_ty:ty, $rq_doc:literal, |$s:ident, $f:ident| $rq:expr) => {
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
        > {
            /// OHWI weights, `[F][KH][KW][C]`.
            pub weights: &'a [[[[i8; C]; KW]; KH]; F],
            /// One `i32` bias per filter, or `None`.
            pub biases: Option<&'a [i32; F]>,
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
        > $name<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR>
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
                    |$f, acc| $rq.map_or(0, |rq: &Requantizer32| rq.apply(acc)),
                );
            }
        }
    };
}

conv_layer!(
    /// 16x8 2D convolution with an `i32` accumulator, NHWC, one requantizer
    /// for every filter (C++ `QConv2D<int16_t, int8_t, int32_t, int16_t>`):
    /// the parent module's [`QConv2D`](super::QConv2D) with `i32` biases.
    QConv2D,
    requantizer: Requantizer32,
    "Rescales each accumulator to the output tensor's grid.",
    |s, _f| Some(&s.requantizer)
);

conv_layer!(
    /// [`QConv2D`] with one requantizer per filter, as TFLite quantizes
    /// convolutions. A 1x1 kernel is a pointwise convolution.
    QConv2DPerChannel,
    requantizers: &'a [Requantizer32; F],
    "`requantizers[f]` rescales filter `f`.",
    |s, f| s.requantizers.get(f)
);

/// 16x8 depthwise 2D convolution with an `i32` accumulator, one requantizer
/// per channel (C++ `QDepthwiseConv2D<int16_t, int8_t, int32_t,
/// int16_t>`): the parent module's
/// [`QDepthwiseConv2D`](super::QDepthwiseConv2D) with `i32` biases.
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
> {
    /// `[C][KH][KW]` weights.
    pub weights: &'a [[[i8; KW]; KH]; C],
    /// One `i32` bias per channel, or `None`.
    pub biases: Option<&'a [i32; C]>,
    /// The input tensor's zero point (also the padding's value).
    pub input_zero_point: i16,
    /// `requantizers[c]` rescales channel `c`.
    pub requantizers: &'a [Requantizer32; C],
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
> QDepthwiseConv2D<'_, C, KH, KW, SH, SW, PT, PB, PL, PR>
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
        let zp = i32::from(self.input_zero_point);
        for (oh, row) in output.iter_mut().enumerate() {
            for (ow, pixel) in row.iter_mut().enumerate() {
                for (c, ((y, filter), rq)) in pixel
                    .iter_mut()
                    .zip(self.weights)
                    .zip(self.requantizers)
                    .enumerate()
                {
                    let (mut short, mut long) = (0i32, 0i64);
                    for (kh, taps) in filter.iter().enumerate() {
                        for (kw, &w) in taps.iter().enumerate() {
                            if let Some(&x) = tap(input, oh * SH + kh, ow * SW + kw, PT, PL)
                                .and_then(|p| p.get(c))
                            {
                                let product = (i32::from(x) - zp) * i32::from(w);
                                if KH * KW <= SUM32_TERMS {
                                    short = short.wrapping_add(product);
                                } else {
                                    long = long.wrapping_add(i64::from(product));
                                }
                            }
                        }
                    }
                    let bias = bias_of(self.biases, c);
                    *y = rq.apply(if KH * KW <= SUM32_TERMS {
                        bias.saturating_add(short)
                    } else {
                        held(bias, long)
                    });
                }
            }
        }
    }
}
