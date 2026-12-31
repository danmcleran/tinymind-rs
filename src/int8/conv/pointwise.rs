//! The 1x1 convolution.

use crate::int8::conv::{bias_of, folded_bias, prepared};
use crate::int8::{Requantizer, dot_with_zero_point, held_total, weight_sum_fits};

/// `sum w * x` in `i32`, wrapping. With the zero point folded into the bias
/// (see [`folded_bias`]) this is the whole per-output dot product.
#[inline]
fn dot<const N: usize>(x: &[i8; N], w: &[i8; N]) -> i32 {
    x.iter().zip(w).fold(0i32, |acc, (&x, &w)| {
        acc.wrapping_add(i32::from(w) * i32::from(x))
    })
}

/// The body of [`QPointwiseConv2D`] and [`QPointwiseConv2DPerChannel`]: a
/// dense layer applied to every pixel. Filter by filter, as the C++ runs it:
/// each filter's weights, folded bias and requantizer stay in registers or on
/// the stack across the pixels.
pub(super) fn pointwise<'r, const H: usize, const W: usize, const C: usize, const F: usize>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; W]; H],
    weights: &[[i8; C]; F],
    biases: Option<&[i32; F]>,
    zero_point: i8,
    rqs: impl Iterator<Item = &'r Requantizer>,
) {
    if H * W == 1 {
        let pixel = output
            .iter_mut()
            .flatten()
            .next()
            .zip(input.iter().flatten().next());
        if let Some((out_pixel, in_pixel)) = pixel {
            pointwise_pixel(in_pixel, out_pixel, weights, biases, zero_point, rqs);
        }
        return;
    }
    if C < PAIR_MIN_CHANNELS {
        // Short rows: one filter at a time. `C` is a constant, so this is
        // the only loop such a layer compiles.
        for (f, (row, rq)) in weights.iter().zip(rqs).enumerate() {
            let w = *row;
            pointwise_one_filter(input, output, f, &w, bias_of(biases, f), zero_point, rq);
        }
        return;
    }
    // Filters in pairs, two pixels at a time (2x2): each input value loaded
    // serves both filters and each weight both pixels. A pair needs both
    // requantizers in their prepared form; otherwise, and for an odd last
    // filter, filters run one at a time.
    let mut filters = weights.iter().zip(rqs).enumerate();
    while let Some((f0, (row0, rq0))) = filters.next() {
        let w0 = *row0;
        let b0 = bias_of(biases, f0);
        let second = filters.next();
        let fast = prepared(rq0, b0, C)
            .zip(second.and_then(|(f1, (_, rq1))| prepared(rq1, bias_of(biases, f1), C)));
        match (second, fast) {
            (Some((f1, (row1, _))), Some((fast0, fast1))) => {
                let w1 = *row1;
                let bias0 = folded_bias(b0, zero_point, w0);
                let bias1 = folded_bias(bias_of(biases, f1), zero_point, w1);
                pointwise_filter_pair(
                    input,
                    output,
                    (f0, f1),
                    (&w0, &w1),
                    (bias0, bias1),
                    |acc| fast0.apply(acc),
                    |acc| fast1.apply(acc),
                );
            }
            (second, _) => {
                pointwise_one_filter(input, output, f0, &w0, b0, zero_point, rq0);
                if let Some((f1, (row1, rq1))) = second {
                    let w1 = *row1;
                    let b1 = bias_of(biases, f1);
                    pointwise_one_filter(input, output, f1, &w1, b1, zero_point, rq1);
                }
            }
        }
    }
}

/// A pointwise layer on a single pixel, which is a dense layer: one pass,
/// output by output (the folded bias is not worth its sum of the weights).
/// From [`PAIR_MIN_CHANNELS`] input channels on, the input minus its zero
/// point is widened once for every filter and four filters run per pass, so
/// each widened value serves four rows: a streaming model's `step` is mostly
/// such layers (the MLPerf Tiny streaming wake word model's 128-channel ones
/// went from 7.4 to 4.7 cycles per product on the F411, 2026-11-28). Shorter
/// rows keep the per-output loop: on the KWS-shaped network's 16-input dense
/// head the widened form took 27% more cycles on the F411 and 13% on the L031.
#[inline(always)]
fn pointwise_pixel<'r, const C: usize, const F: usize>(
    in_pixel: &[i8; C],
    out_pixel: &mut [i8; F],
    weights: &[[i8; C]; F],
    biases: Option<&[i32; F]>,
    zero_point: i8,
    mut rqs: impl Iterator<Item = &'r Requantizer>,
) {
    if C < PAIR_MIN_CHANNELS {
        let filters = out_pixel.iter_mut().zip(weights).zip(rqs);
        for (f, ((out, row), rq)) in filters.enumerate() {
            let acc =
                bias_of(biases, f).saturating_add(dot_with_zero_point(in_pixel, row, zero_point));
            *out = rq.apply(acc);
        }
        return;
    }
    let x: [i32; C] = core::array::from_fn(|c| {
        in_pixel.get(c).map_or(0, |&v| i32::from(v)) - i32::from(zero_point)
    });
    let mut outs = out_pixel.chunks_exact_mut(4);
    let mut rows = weights.chunks_exact(4);
    let mut f = 0;
    for (out4, rows4) in (&mut outs).zip(&mut rows) {
        let mut acc = [0i32; 4];
        if let [r0, r1, r2, r3] = rows4 {
            for (c, &x) in x.iter().enumerate() {
                let w = |r: &[i8; C]| r.get(c).map_or(0, |&w| i32::from(w));
                acc[0] = acc[0].wrapping_add(w(r0) * x);
                acc[1] = acc[1].wrapping_add(w(r1) * x);
                acc[2] = acc[2].wrapping_add(w(r2) * x);
                acc[3] = acc[3].wrapping_add(w(r3) * x);
            }
        }
        for (out, acc) in out4.iter_mut().zip(acc) {
            if let Some(rq) = rqs.next() {
                *out = rq.apply(bias_of(biases, f).saturating_add(acc));
            }
            f += 1;
        }
    }
    let filters = outs
        .into_remainder()
        .iter_mut()
        .zip(rows.remainder())
        .zip(rqs);
    for ((out, row), rq) in filters {
        let dot = row
            .iter()
            .zip(&x)
            .fold(0i32, |acc, (&w, &x)| acc.wrapping_add(i32::from(w) * x));
        *out = rq.apply(bias_of(biases, f).saturating_add(dot));
        f += 1;
    }
}

/// Shortest input row for which [`pointwise`] runs filters in pairs. Measured
/// on the F411 (2026-11-11): with 8 channels pairs made the KWS-shaped
/// network's pointwise layer 28% slower (L031 9%); with 64 they made the
/// MLPerf DS-CNN 9% faster. Rows of 16 to 32 were not measured, nor 64 on the
/// M0+.
const PAIR_MIN_CHANNELS: usize = 32;

/// One pointwise filter, with the pixel loop once per requantizer form, so
/// neither tests the form per output.
#[inline(always)]
fn pointwise_one_filter<const H: usize, const W: usize, const C: usize, const F: usize>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; W]; H],
    f: usize,
    w: &[i8; C],
    bias: i32,
    zero_point: i8,
    rq: &Requantizer,
) {
    let folded = folded_bias(bias, zero_point, *w);
    match prepared(rq, bias, C) {
        Some(fast) => pointwise_filter(input, output, f, w, folded, |acc| fast.apply(acc)),
        None => pointwise_filter_general(input, output, f, w, (bias, folded), *rq),
    }
}

/// Two pointwise filters over every pixel, two pixels at a time; an odd last
/// pixel runs against both filters alone.
#[inline(always)]
fn pointwise_filter_pair<const H: usize, const W: usize, const C: usize, const F: usize>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; W]; H],
    (f0, f1): (usize, usize),
    (w0, w1): (&[i8; C], &[i8; C]),
    (bias0, bias1): (i32, i32),
    requantize0: impl Fn(i32) -> i8,
    requantize1: impl Fn(i32) -> i8,
) {
    let inputs = input.as_flattened();
    let outputs = output.as_flattened_mut();
    let mut ins = inputs.chunks_exact(2);
    let mut outs = outputs.chunks_exact_mut(2);
    for (out_pair, in_pair) in (&mut outs).zip(&mut ins) {
        if let ([o0, o1], [x0, x1]) = (out_pair, in_pair) {
            let [a00, a01, a10, a11] = dot2x2(x0, x1, w0, w1);
            if let Some(out) = o0.get_mut(f0) {
                *out = requantize0(bias0.wrapping_add(a00));
            }
            if let Some(out) = o1.get_mut(f0) {
                *out = requantize0(bias0.wrapping_add(a01));
            }
            if let Some(out) = o0.get_mut(f1) {
                *out = requantize1(bias1.wrapping_add(a10));
            }
            if let Some(out) = o1.get_mut(f1) {
                *out = requantize1(bias1.wrapping_add(a11));
            }
        }
    }
    for (out_pixel, in_pixel) in outs.into_remainder().iter_mut().zip(ins.remainder()) {
        let (a0, a1) = dot2(in_pixel, w0, w1);
        if let Some(out) = out_pixel.get_mut(f0) {
            *out = requantize0(bias0.wrapping_add(a0));
        }
        if let Some(out) = out_pixel.get_mut(f1) {
            *out = requantize1(bias1.wrapping_add(a1));
        }
    }
}

/// `[sum w0 * x0, sum w0 * x1, sum w1 * x0, sum w1 * x1]`, wrapping: two
/// pixels against two filters.
#[inline(always)]
fn dot2x2<const N: usize>(x0: &[i8; N], x1: &[i8; N], w0: &[i8; N], w1: &[i8; N]) -> [i32; 4] {
    x0.iter().zip(x1).zip(w0.iter().zip(w1)).fold(
        [0i32; 4],
        |[a00, a01, a10, a11], ((&x0, &x1), (&w0, &w1))| {
            let (x0, x1, w0, w1) = (i32::from(x0), i32::from(x1), i32::from(w0), i32::from(w1));
            [
                a00.wrapping_add(w0 * x0),
                a01.wrapping_add(w0 * x1),
                a10.wrapping_add(w1 * x0),
                a11.wrapping_add(w1 * x1),
            ]
        },
    )
}

/// [`pointwise_filter`] for a requantizer without a prepared form, or a bias
/// too large for the sum's headroom: rare, so kept out of line and cold (see `DepthwiseChannel::run_general`).
#[cold]
#[inline(never)]
fn pointwise_filter_general<const H: usize, const W: usize, const C: usize, const F: usize>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; W]; H],
    f: usize,
    w: &[i8; C],
    (bias, folded): (i32, i32),
    rq: Requantizer,
) {
    pointwise_filter(input, output, f, w, folded, |acc| {
        rq.apply(held_total(acc, bias))
    });
}

/// One pointwise filter over every pixel, two pixels at a time: each weight
/// loaded serves both (four would spill registers on a Cortex-M4). Pixels are
/// taken from the flattened rows; an odd last pixel runs alone.
#[inline(always)]
fn pointwise_filter<const H: usize, const W: usize, const C: usize, const F: usize>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; W]; H],
    f: usize,
    w: &[i8; C],
    bias: i32,
    requantize: impl Fn(i32) -> i8,
) {
    let inputs = input.as_flattened();
    let outputs = output.as_flattened_mut();
    let mut ins = inputs.chunks_exact(2);
    let mut outs = outputs.chunks_exact_mut(2);
    for (out_pair, in_pair) in (&mut outs).zip(&mut ins) {
        if let ([o0, o1], [x0, x1]) = (out_pair, in_pair) {
            let (a0, a1) = dot2_pixels(x0, x1, w);
            if let Some(out) = o0.get_mut(f) {
                *out = requantize(bias.wrapping_add(a0));
            }
            if let Some(out) = o1.get_mut(f) {
                *out = requantize(bias.wrapping_add(a1));
            }
        }
    }
    for (out_pixel, in_pixel) in outs.into_remainder().iter_mut().zip(ins.remainder()) {
        if let Some(out) = out_pixel.get_mut(f) {
            *out = requantize(bias.wrapping_add(dot(in_pixel, w)));
        }
    }
}

/// `(sum x0 * w, sum x1 * w)`, wrapping: two pixels against one filter.
#[inline(always)]
fn dot2_pixels<const N: usize>(x0: &[i8; N], x1: &[i8; N], w: &[i8; N]) -> (i32, i32) {
    x0.iter()
        .zip(x1)
        .zip(w)
        .fold((0i32, 0i32), |(a0, a1), ((&x0, &x1), &w)| {
            let w = i32::from(w);
            (
                a0.wrapping_add(w * i32::from(x0)),
                a1.wrapping_add(w * i32::from(x1)),
            )
        })
}

/// `(sum x * w0, sum x * w1)` over the shortest of the three, wrapping: one
/// window against two filters (an odd last filter passes itself twice).
#[inline(always)]
pub(super) fn dot2(x: &[i8], w0: &[i8], w1: &[i8]) -> (i32, i32) {
    x.iter()
        .zip(w0)
        .zip(w1)
        .fold((0i32, 0i32), |(a0, a1), ((&x, &w0), &w1)| {
            let x = i32::from(x);
            (
                a0.wrapping_add(x * i32::from(w0)),
                a1.wrapping_add(x * i32::from(w1)),
            )
        })
}

/// A quantized 1x1 ("pointwise") convolution, the channel-mixing half of a
/// depthwise-separable block, with one requantizer for the whole output (C++
/// `QPointwiseConv2D`). Every pixel goes through the same `C`-to-`F` dense
/// layer; weights are `weights[filter][channel]`.
#[derive(Clone, Copy, Debug)]
pub struct QPointwiseConv2D<'a, const C: usize, const F: usize> {
    /// `weights[f][c]`.
    pub weights: &'a [[i8; C]; F],
    /// One `i32` bias per filter, or `None`.
    pub biases: Option<&'a [i32; F]>,
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// Rescales every accumulator to the output tensor's grid.
    pub requantizer: Requantizer,
}

impl<const C: usize, const F: usize> QPointwiseConv2D<'_, C, F> {
    /// One forward pass over an `H` x `W` x `C` input into an `H` x `W` x `F`
    /// output.
    pub fn forward<const H: usize, const W: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; W]; H],
    ) {
        const {
            assert!(
                H > 0 && W > 0 && C > 0 && F > 0,
                "QPointwiseConv2D: every size must be above zero"
            );
            assert!(
                weight_sum_fits(&[C]),
                "QPointwiseConv2D: too many weights per filter, the i32 sum could overflow (at most 65,793)"
            )
        };
        let rqs = core::iter::repeat(&self.requantizer);
        pointwise(
            input,
            output,
            self.weights,
            self.biases,
            self.input_zero_point,
            rqs,
        );
    }
}

/// [`QPointwiseConv2D`] with one requantizer per filter (C++
/// `QPointwiseConv2DPerChannel`). For a single pixel this is
/// [`QDensePerChannel`](crate::int8::QDensePerChannel).
#[derive(Clone, Copy, Debug)]
pub struct QPointwiseConv2DPerChannel<'a, const C: usize, const F: usize> {
    /// `weights[f][c]`.
    pub weights: &'a [[i8; C]; F],
    /// One `i32` bias per filter, or `None`.
    pub biases: Option<&'a [i32; F]>,
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// `requantizers[f]` rescales filter `f`'s outputs.
    pub requantizers: &'a [Requantizer; F],
}

impl<const C: usize, const F: usize> QPointwiseConv2DPerChannel<'_, C, F> {
    /// One forward pass; see [`QPointwiseConv2D::forward`].
    pub fn forward<const H: usize, const W: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; W]; H],
    ) {
        const {
            assert!(
                H > 0 && W > 0 && C > 0 && F > 0,
                "QPointwiseConv2DPerChannel: every size must be above zero"
            );
            assert!(
                weight_sum_fits(&[C]),
                "QPointwiseConv2DPerChannel: too many weights per filter, the i32 sum could overflow (at most 65,793)"
            )
        };
        let rqs = self.requantizers.iter();
        pointwise(
            input,
            output,
            self.weights,
            self.biases,
            self.input_zero_point,
            rqs,
        );
    }
}
