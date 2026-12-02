//! On-device training of a frozen int8 network: backward passes and sparse
//! SGD updates for the int8 layers (C++ `cpp/qtrain.hpp`).
//!
//! The layers keep their deployed form: int8 weights with one scale per
//! output channel (`s_w[c]`), `i32` biases in units of `s_x * s_w[c]`, and
//! int8 activations. A training step runs the network forward as usual,
//! keeping the int8 activations of the layers it will backpropagate through,
//! then walks back from the loss with deltas held in a [`TrainValue`]: `f32`,
//! `f64`, a [`QValue`], or a
//! [`QValueRoundUp`] (tinymind (C++) generates its
//! fixed-point training code in Q12.20 with rounded products,
//! `QValueRoundUp<i32, 20>`). As everywhere in the crate a delta is `-dL/dz`
//! for a real value `z`, and a parameter moves by `+learning_rate * delta *
//! input`.
//!
//! Every quantity is the real-valued one: the layer is treated as its
//! dequantized self, `W = s_w * W_q` and `b = s_x * s_w * b_q`, so a delta
//! here is the delta float training would see. A step is taken in real units
//! and written back in the parameter's own integer units:
//!
//! ```text
//! b_q[c]    += round(learning_rate * sum delta[c] / (s_x * s_w[c]))
//! W_q[c][i] += round(learning_rate * sum delta[c] * x[i] / s_w[c])
//! ```
//!
//! with `x[i] = s_x * (x_q[i] - x_zero_point)`. In the integer parameter's
//! units this is the step of Quantization-Aware Scaling (Lin et al.,
//! "On-Device Training Under 256KB Memory", 2022): SGD on the integer graph
//! behaves like SGD in float. A step is rounded to nearest, ties away from
//! zero, so a weight step under half an LSB leaves the weight unchanged;
//! weights saturate to `[-127, 127]` and biases to the `i32` range.
//!
//! Which parameters train is the caller's choice (the paper's "sparse
//! update"): the biases alone (no stored input activation is needed for
//! them), the weights of selected layers, or the weights of selected output
//! channels (`channels`).
//!
//! A requantized output is a clamp of the accumulator, and a fused ReLU or
//! ReLU6 is the same clamp. The backward pass treats the clamp as the
//! identity except where it bit: a delta whose output sits on its
//! requantizer's `qmin` or `qmax` is zeroed ([`mask_saturated_deltas`] and
//! its siblings), which is ReLU's derivative for a fused ReLU and the
//! straight-through estimator with a saturation mask otherwise.
//!
//! Within a layer, compute the input deltas before updating the weights
//! (they use the old weights), then update the biases and weights. Each
//! `input_deltas` overwrites its input's deltas, or with `accumulate` adds to
//! them: a tensor that feeds several layers (a residual block's input) takes
//! the sum of their deltas.
//!
//! The passes are associated functions of the forward layer types, which
//! carry the geometry (C++ `QBackward<Layer, ValueType>`): [`QDense`] and
//! [`QDensePerChannel`] (one pixel), [`QPointwiseConv2D`] and
//! [`QPointwiseConv2DPerChannel`], [`QConv2D`] and [`QConv2DPerChannel`]
//! (a 1x1 kernel is a pointwise layer, with the same results), and
//! [`QDepthwiseConv2D`]. The pools have no parameters and only pass deltas
//! down: [`QMaxPool2D`] (to the window's first input equal to the max),
//! [`QAvgPool2D`] and [`QGlobalAvgPool2D`] (shared equally among the
//! window's input taps). The weights, biases and inputs are the caller's
//! arrays, `&mut` where a pass updates them; tensors are NHWC, as in the
//! forward layers.
//!
//! ```
//! use tinymind::int8::QDense;
//! use tinymind::int8::train::QTrainScales;
//!
//! // A 2 -> 1 dense layer with s_x = 0.5 and s_w = 0.25.
//! let mut weights = [[8i8, -4]];
//! let mut biases = [0i32];
//! let input = [3i8, 1]; // zero point 1: x = 0.5 * (2, 0) = (1, 0)
//! let scales = QTrainScales {
//!     input_scale: 0.5f32,
//!     inverse_input_scale: 2.0,
//!     weight_scales: &[0.25],
//!     inverse_weight_scales: &[4.0],
//! };
//! let deltas = [1.0f32];
//!
//! let mut input_deltas = [0.0f32; 2];
//! QDense::<2, 1>::input_deltas(&weights, &scales, &deltas, &mut input_deltas, false);
//! assert_eq!(input_deltas, [2.0, -1.0]); // delta * s_w * W_q
//!
//! QDense::<2, 1>::update_biases(&mut biases, &scales, &deltas, 0.25);
//! assert_eq!(biases, [2]); // 0.25 / (0.5 * 0.25)
//! QDense::<2, 1>::update_weights(&mut weights, &input, 1, &scales, &deltas, 0.25, None);
//! assert_eq!(weights, [[9, -4]]); // 0.25 * 1 * 1 / 0.25 = one LSB on w[0]
//! ```

use super::conv::window_fits;
use super::pool::{padding_fits, pool_window};
use super::{QAvgPool2D, QGlobalAvgPool2D, QMaxPool2D};
use super::{
    QConv2D, QConv2DPerChannel, QDense, QDensePerChannel, QDepthwiseConv2D, QPointwiseConv2D,
    QPointwiseConv2DPerChannel, Requantizer,
};
use crate::qformat::{QValue, QValueRoundUp, Scalar};

pub(crate) mod sealed {
    /// The arithmetic the passes need beyond [`Scalar`](crate::Scalar).
    /// Sealed: the crate implements it for the formats tinymind (C++)
    /// trains in.
    pub trait TrainArith: Copy {
        /// `self * n` (C++ `ValueType * int`).
        fn mul_int(self, n: i32) -> Self;
        /// The integer nearest `self * rhs`, ties away from zero (C++
        /// `QTrainValue::roundProduct`).
        fn round_product(self, rhs: Self) -> i64;
    }
}

/// A value type deltas can be held in: `f32`, `f64`, [`QValue`] or
/// [`QValueRoundUp`] in `i16` or `i32` storage (C++ the `ValueType` of
/// `qtrain.hpp`). Sealed.
pub trait TrainValue: Scalar + sealed::TrainArith {}

/// Clamps a float to `+-2^30` and rounds it to nearest, ties away from zero,
/// as the C++ `QTrainValue<float>::round` does (its conversion is to
/// `int32_t`). NaN gives 0.
macro_rules! impl_train_float {
    ($t:ty) => {
        impl sealed::TrainArith for $t {
            fn mul_int(self, n: i32) -> Self {
                self * n as $t
            }

            fn round_product(self, rhs: Self) -> i64 {
                let value = self * rhs;
                let limit: $t = 1_073_741_824.0;
                if value >= limit {
                    return 1 << 30;
                }
                if value <= -limit {
                    return -(1 << 30);
                }
                if value >= 0.0 {
                    i64::from((value + 0.5) as i32)
                } else {
                    -i64::from((0.5 - value) as i32)
                }
            }
        }

        impl TrainValue for $t {}
    };
}

impl_train_float!(f32);
impl_train_float!(f64);

/// The product of the raw words in `i64`, rounded to an integer: shifted by
/// twice the fractional bits, ties away from zero. A step in a parameter's
/// integer units can exceed the format's range (a bias's units are a tiny
/// real scale), so the product is never stored as a Q value.
macro_rules! impl_train_q {
    ($name:ident, $s:ty) => {
        impl<const FRAC: u32> sealed::TrainArith for $name<$s, FRAC> {
            fn mul_int(self, n: i32) -> Self {
                $name::<$s, FRAC>::mul_int(self, n)
            }

            fn round_product(self, rhs: Self) -> i64 {
                let product = i64::from(self.raw()) * i64::from(rhs.raw());
                let shift = 2 * FRAC;
                let half = 1i64 << (shift - 1);
                if product >= 0 {
                    (product + half) >> shift
                } else {
                    -((half - product) >> shift)
                }
            }
        }

        impl<const FRAC: u32> TrainValue for $name<$s, FRAC> {}
    };
}

impl_train_q!(QValue, i32);
impl_train_q!(QValue, i16);
impl_train_q!(QValueRoundUp, i32);
impl_train_q!(QValueRoundUp, i16);

/// The real scales one layer's backward pass needs, built on the host from
/// the model's float scales (C++ `QTrainScales`). For a per-tensor layer
/// every weight scale is the same. The reciprocals are stored so the target
/// never divides.
#[derive(Clone, Copy, Debug)]
pub struct QTrainScales<'a, V, const C: usize> {
    /// `s_x`, the input tensor's scale.
    pub input_scale: V,
    /// `1 / s_x`.
    pub inverse_input_scale: V,
    /// `s_w[c]`, one per output channel.
    pub weight_scales: &'a [V; C],
    /// `1 / s_w[c]`.
    pub inverse_weight_scales: &'a [V; C],
}

/// `bias += round(step / (s_x * s_w))`, the step in real units, saturated to
/// the `i32` range.
fn step_bias<V: TrainValue>(bias: &mut i32, step: V, inverse_input_scale: V, inverse_weight: V) {
    let per_input = step * inverse_input_scale;
    let value = i64::from(*bias).saturating_add(per_input.round_product(inverse_weight));
    *bias = value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
}

/// `weight += round(step * s_x / s_w)`, saturated to `[-127, 127]`.
fn step_weight<V: TrainValue>(weight: &mut i8, step: V, input_over_weight_scale: V) {
    let value = i64::from(*weight).saturating_add(step.round_product(input_over_weight_scale));
    *weight = value.clamp(-127, 127) as i8;
}

/// Calls `f` with each listed channel below `count`, or with every channel
/// when `channels` is `None`. A listed channel at or past `count` is
/// skipped, as in the C++ since tinymind (C++) #341.
fn for_each_channel(channels: Option<&[u16]>, count: usize, mut f: impl FnMut(usize)) {
    match channels {
        Some(list) => list
            .iter()
            .map(|&c| usize::from(c))
            .filter(|&c| c < count)
            .for_each(f),
        None => (0..count).for_each(&mut f),
    }
}

/// Sets every delta to zero unless `accumulate`.
fn clear<V: TrainValue>(deltas: &mut [V], accumulate: bool) {
    if !accumulate {
        deltas.iter_mut().for_each(|d| *d = V::ZERO);
    }
}

/// Zeroes each delta whose int8 output sits on its channel's clamp: the
/// output and deltas are `[pixels][C]`, one requantizer per channel (C++
/// `qMaskSaturatedDeltas`, per channel). Pixels past the shorter of the two
/// are left alone.
pub fn mask_saturated_deltas_per_channel<V: TrainValue, const C: usize>(
    output: &[[i8; C]],
    requantizers: &[Requantizer; C],
    deltas: &mut [[V; C]],
) {
    for (pixel, d) in output.iter().zip(deltas) {
        for ((&y, rq), d) in pixel.iter().zip(requantizers).zip(d) {
            if y == rq.qmin || y == rq.qmax {
                *d = V::ZERO;
            }
        }
    }
}

/// The same for a per-tensor layer: one requantizer for every output (C++
/// `qMaskSaturatedDeltas`). Outputs past the shorter slice are left alone.
pub fn mask_saturated_deltas<V: TrainValue>(
    output: &[i8],
    requantizer: &Requantizer,
    deltas: &mut [V],
) {
    mask_clamped_deltas(output, requantizer.qmin, requantizer.qmax, deltas);
}

/// The same with the clamp given as bounds: an output equal to `qmin` or
/// `qmax` takes no delta (C++ `qMaskClampedDeltas`). A fused activation's
/// clamp is the same for every channel of a layer, and a standalone ReLU's
/// is `(zero point, 127)`.
pub fn mask_clamped_deltas<V: TrainValue>(output: &[i8], qmin: i8, qmax: i8, deltas: &mut [V]) {
    for (&y, d) in output.iter().zip(deltas) {
        if y == qmin || y == qmax {
            *d = V::ZERO;
        }
    }
}

/// `input_deltas[p][i] = sum_o output_deltas[p][o] * s_w[o] * W_q[o][i]`
/// over the pixels (C++ `QPointwiseBackward::inputDeltas`).
fn pointwise_input_deltas<V: TrainValue, const IN: usize, const OUT: usize>(
    weights: &[[i8; IN]; OUT],
    scales: &QTrainScales<'_, V, OUT>,
    output_deltas: &[[V; OUT]],
    input_deltas: &mut [[V; IN]],
    accumulate: bool,
) {
    for (out, inp) in output_deltas.iter().zip(input_deltas) {
        clear(inp, accumulate);
        for ((&d, &s), row) in out.iter().zip(scales.weight_scales).zip(weights) {
            if d == V::ZERO {
                continue;
            }
            let scaled = d * s;
            for (x, &w) in inp.iter_mut().zip(row) {
                *x += sealed::TrainArith::mul_int(scaled, i32::from(w));
            }
        }
    }
}

/// One SGD step on every bias, the gradient of `b[o]` being the sum of its
/// deltas over `pixels` (C++ `updateBiases`, every layer). `delta(p, o)` is
/// output `o`'s delta at pixel `p`.
fn update_biases_with<V: TrainValue, const N: usize>(
    biases: &mut [i32; N],
    scales: &QTrainScales<'_, V, N>,
    pixels: usize,
    learning_rate: V,
    delta: impl Fn(usize, usize) -> V,
) {
    for (o, (b, &inverse)) in biases
        .iter_mut()
        .zip(scales.inverse_weight_scales)
        .enumerate()
    {
        let mut sum = V::ZERO;
        for p in 0..pixels {
            sum += delta(p, o);
        }
        let step = learning_rate.mul_round_nearest(sum);
        step_bias(b, step, scales.inverse_input_scale, inverse);
    }
}

/// One SGD step on the weights of the listed output channels over the
/// pixels (C++ `QPointwiseBackward::updateWeights`).
#[allow(clippy::too_many_arguments)]
fn pointwise_update_weights<V: TrainValue, const IN: usize, const OUT: usize>(
    weights: &mut [[i8; IN]; OUT],
    input: &[[i8; IN]],
    input_zero_point: i8,
    scales: &QTrainScales<'_, V, OUT>,
    output_deltas: &[[V; OUT]],
    learning_rate: V,
    channels: Option<&[u16]>,
) {
    let zp = i32::from(input_zero_point);
    for_each_channel(channels, OUT, |o| {
        let (Some(row), Some(&inverse)) = (weights.get_mut(o), scales.inverse_weight_scales.get(o))
        else {
            return;
        };
        let factor = scales.input_scale * inverse;
        for (i, w) in row.iter_mut().enumerate() {
            let mut sum = V::ZERO;
            for (out, x) in output_deltas.iter().zip(input) {
                let (Some(&d), Some(&x)) = (out.get(o), x.get(i)) else {
                    continue;
                };
                sum += sealed::TrainArith::mul_int(d, i32::from(x) - zp);
            }
            let step = learning_rate.mul_round_nearest(sum);
            step_weight(w, step, factor);
        }
    });
}

macro_rules! dense_backward {
    ($name:ident) => {
        /// Training (see [`int8::train`](crate::int8::train)).
        impl<const IN: usize, const OUT: usize> $name<'_, IN, OUT> {
            /// `input_deltas[i] = sum_o output_deltas[o] * s_w[o] *
            /// W_q[o][i]`; `output_deltas` already masked. Overwrites
            /// `input_deltas`, or adds to it with `accumulate` (C++
            /// `QPointwiseBackward<V, 1, IN, OUT>::inputDeltas`).
            pub fn input_deltas<V: TrainValue>(
                weights: &[[i8; IN]; OUT],
                scales: &QTrainScales<'_, V, OUT>,
                output_deltas: &[V; OUT],
                input_deltas: &mut [V; IN],
                accumulate: bool,
            ) {
                pointwise_input_deltas(
                    weights,
                    scales,
                    core::slice::from_ref(output_deltas),
                    core::slice::from_mut(input_deltas),
                    accumulate,
                );
            }

            /// One SGD step on every bias.
            pub fn update_biases<V: TrainValue>(
                biases: &mut [i32; OUT],
                scales: &QTrainScales<'_, V, OUT>,
                output_deltas: &[V; OUT],
                learning_rate: V,
            ) {
                update_biases_with(biases, scales, 1, learning_rate, |_, o| {
                    output_deltas.get(o).copied().unwrap_or(V::ZERO)
                });
            }

            /// One SGD step on the weights of the listed outputs, or of
            /// every output when `channels` is `None` (a listed output at
            /// or past `OUT` is skipped). `input` is the layer's int8 input
            /// from the forward pass.
            #[allow(clippy::too_many_arguments)]
            pub fn update_weights<V: TrainValue>(
                weights: &mut [[i8; IN]; OUT],
                input: &[i8; IN],
                input_zero_point: i8,
                scales: &QTrainScales<'_, V, OUT>,
                output_deltas: &[V; OUT],
                learning_rate: V,
                channels: Option<&[u16]>,
            ) {
                pointwise_update_weights(
                    weights,
                    core::slice::from_ref(input),
                    input_zero_point,
                    scales,
                    core::slice::from_ref(output_deltas),
                    learning_rate,
                    channels,
                );
            }
        }
    };
}

dense_backward!(QDense);
dense_backward!(QDensePerChannel);

macro_rules! pointwise_backward {
    ($name:ident) => {
        /// Training (see [`int8::train`](crate::int8::train)): the dense
        /// layer's passes at every pixel (C++ `QPointwiseBackward<V, H * W,
        /// C, F>`).
        impl<const C: usize, const F: usize> $name<'_, C, F> {
            /// Input deltas, as [`QDense::input_deltas`] at every pixel.
            pub fn input_deltas<V: TrainValue, const H: usize, const W: usize>(
                weights: &[[i8; C]; F],
                scales: &QTrainScales<'_, V, F>,
                output_deltas: &[[[V; F]; W]; H],
                input_deltas: &mut [[[V; C]; W]; H],
                accumulate: bool,
            ) {
                pointwise_input_deltas(
                    weights,
                    scales,
                    output_deltas.as_flattened(),
                    input_deltas.as_flattened_mut(),
                    accumulate,
                );
            }

            /// One SGD step on every bias: the gradient of `b[f]` is the sum
            /// of its deltas over the pixels.
            pub fn update_biases<V: TrainValue, const H: usize, const W: usize>(
                biases: &mut [i32; F],
                scales: &QTrainScales<'_, V, F>,
                output_deltas: &[[[V; F]; W]; H],
                learning_rate: V,
            ) {
                let deltas = output_deltas.as_flattened();
                update_biases_with(biases, scales, deltas.len(), learning_rate, |p, f| {
                    deltas
                        .get(p)
                        .and_then(|d| d.get(f))
                        .copied()
                        .unwrap_or(V::ZERO)
                });
            }

            /// One SGD step on the weights of the listed filters, or of every
            /// filter when `channels` is `None`, as
            /// [`QDense::update_weights`] summed over the pixels.
            #[allow(clippy::too_many_arguments)]
            pub fn update_weights<V: TrainValue, const H: usize, const W: usize>(
                weights: &mut [[i8; C]; F],
                input: &[[[i8; C]; W]; H],
                input_zero_point: i8,
                scales: &QTrainScales<'_, V, F>,
                output_deltas: &[[[V; F]; W]; H],
                learning_rate: V,
                channels: Option<&[u16]>,
            ) {
                pointwise_update_weights(
                    weights,
                    input.as_flattened(),
                    input_zero_point,
                    scales,
                    output_deltas.as_flattened(),
                    learning_rate,
                    channels,
                );
            }
        }
    };
}

pointwise_backward!(QPointwiseConv2D);
pointwise_backward!(QPointwiseConv2DPerChannel);

/// The input tap under output `(oh, ow)` and kernel tap `(kh, kw)`, or `None`
/// in the padding.
#[inline(always)]
fn input_tap<const SH: usize, const SW: usize, const PT: usize, const PL: usize>(
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
) -> Option<(usize, usize)> {
    let row = (oh * SH + kh).checked_sub(PT)?;
    let column = (ow * SW + kw).checked_sub(PL)?;
    Some((row, column))
}

macro_rules! conv_backward {
    ($name:ident) => {
        /// Training (see [`int8::train`](crate::int8::train); C++
        /// `QConv2DBackward`).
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
            /// `input_deltas[ih][iw][i]` = the sum over the outputs whose
            /// window covers it and every filter `f` of
            /// `output_deltas[oh][ow][f] * s_w[f] * W_q[f][kh][kw][i]`; a
            /// padded tap takes no delta. Overwrites `input_deltas`, or adds
            /// to it with `accumulate`. Sizes as in `forward`.
            pub fn input_deltas<
                V: TrainValue,
                const H: usize,
                const W: usize,
                const OH: usize,
                const OW: usize,
            >(
                weights: &[[[[i8; C]; KW]; KH]; F],
                scales: &QTrainScales<'_, V, F>,
                output_deltas: &[[[V; F]; OW]; OH],
                input_deltas: &mut [[[V; C]; W]; H],
                accumulate: bool,
            ) {
                const {
                    assert!(
                        window_fits(H, KH, SH, PT, PB, OH) && window_fits(W, KW, SW, PL, PR, OW),
                        "the output size does not match the input, kernel, strides and padding"
                    )
                };
                clear(
                    input_deltas.as_flattened_mut().as_flattened_mut(),
                    accumulate,
                );
                for (oh, row) in output_deltas.iter().enumerate() {
                    for (ow, pixel) in row.iter().enumerate() {
                        for ((&d, &s), filter) in
                            pixel.iter().zip(scales.weight_scales).zip(weights)
                        {
                            if d == V::ZERO {
                                continue;
                            }
                            let scaled = d * s;
                            for (kh, taps) in filter.iter().enumerate() {
                                for (kw, w) in taps.iter().enumerate() {
                                    let Some((r, c)) = input_tap::<SH, SW, PT, PL>(oh, ow, kh, kw)
                                    else {
                                        continue;
                                    };
                                    let Some(x) =
                                        input_deltas.get_mut(r).and_then(|x| x.get_mut(c))
                                    else {
                                        continue;
                                    };
                                    for (x, &w) in x.iter_mut().zip(w) {
                                        *x += sealed::TrainArith::mul_int(scaled, i32::from(w));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            /// One SGD step on every bias: the gradient of `b[f]` is the sum
            /// of the filter's deltas over the output plane.
            pub fn update_biases<V: TrainValue, const OH: usize, const OW: usize>(
                biases: &mut [i32; F],
                scales: &QTrainScales<'_, V, F>,
                output_deltas: &[[[V; F]; OW]; OH],
                learning_rate: V,
            ) {
                let deltas = output_deltas.as_flattened();
                update_biases_with(biases, scales, deltas.len(), learning_rate, |p, f| {
                    deltas
                        .get(p)
                        .and_then(|d| d.get(f))
                        .copied()
                        .unwrap_or(V::ZERO)
                });
            }

            /// One SGD step on the weights of the listed filters, or of every
            /// filter when `channels` is `None` (a listed filter at or past
            /// `F` is skipped). `input` is the layer's int8 input from the
            /// forward pass; a padded tap contributes nothing.
            #[allow(clippy::too_many_arguments)]
            pub fn update_weights<
                V: TrainValue,
                const H: usize,
                const W: usize,
                const OH: usize,
                const OW: usize,
            >(
                weights: &mut [[[[i8; C]; KW]; KH]; F],
                input: &[[[i8; C]; W]; H],
                input_zero_point: i8,
                scales: &QTrainScales<'_, V, F>,
                output_deltas: &[[[V; F]; OW]; OH],
                learning_rate: V,
                channels: Option<&[u16]>,
            ) {
                const {
                    assert!(
                        window_fits(H, KH, SH, PT, PB, OH) && window_fits(W, KW, SW, PL, PR, OW),
                        "the output size does not match the input, kernel, strides and padding"
                    )
                };
                let zp = i32::from(input_zero_point);
                for_each_channel(channels, F, |f| {
                    let (Some(filter), Some(&inverse)) =
                        (weights.get_mut(f), scales.inverse_weight_scales.get(f))
                    else {
                        return;
                    };
                    let factor = scales.input_scale * inverse;
                    for (kh, taps) in filter.iter_mut().enumerate() {
                        for (kw, tap) in taps.iter_mut().enumerate() {
                            for (i, w) in tap.iter_mut().enumerate() {
                                let mut sum = V::ZERO;
                                for (oh, row) in output_deltas.iter().enumerate() {
                                    for (ow, pixel) in row.iter().enumerate() {
                                        let Some((r, c)) =
                                            input_tap::<SH, SW, PT, PL>(oh, ow, kh, kw)
                                        else {
                                            continue;
                                        };
                                        let (Some(&d), Some(&x)) = (
                                            pixel.get(f),
                                            input
                                                .get(r)
                                                .and_then(|x| x.get(c))
                                                .and_then(|x| x.get(i)),
                                        ) else {
                                            continue;
                                        };
                                        sum += sealed::TrainArith::mul_int(d, i32::from(x) - zp);
                                    }
                                }
                                let step = learning_rate.mul_round_nearest(sum);
                                step_weight(w, step, factor);
                            }
                        }
                    }
                });
            }
        }
    };
}

conv_backward!(QConv2D);
conv_backward!(QConv2DPerChannel);

/// Training (see [`int8::train`](crate::int8::train); C++
/// `QDepthwiseBackward`).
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
    /// `input_deltas[ih][iw][c]` = the sum over the outputs whose window
    /// covers it of `output_deltas[oh][ow][c] * s_w[c] * W_q[c][kh][kw]`; a
    /// padded tap takes no delta. Overwrites `input_deltas`, or adds to it
    /// with `accumulate`. Sizes as in `forward`.
    pub fn input_deltas<
        V: TrainValue,
        const H: usize,
        const W: usize,
        const OH: usize,
        const OW: usize,
    >(
        weights: &[[[i8; KW]; KH]; C],
        scales: &QTrainScales<'_, V, C>,
        output_deltas: &[[[V; C]; OW]; OH],
        input_deltas: &mut [[[V; C]; W]; H],
        accumulate: bool,
    ) {
        const {
            assert!(
                window_fits(H, KH, SH, PT, PB, OH) && window_fits(W, KW, SW, PL, PR, OW),
                "the output size does not match the input, kernel, strides and padding"
            )
        };
        clear(
            input_deltas.as_flattened_mut().as_flattened_mut(),
            accumulate,
        );
        for (oh, row) in output_deltas.iter().enumerate() {
            for (ow, pixel) in row.iter().enumerate() {
                for (c, ((&d, &s), filter)) in pixel
                    .iter()
                    .zip(scales.weight_scales)
                    .zip(weights)
                    .enumerate()
                {
                    if d == V::ZERO {
                        continue;
                    }
                    let scaled = d * s;
                    for (kh, taps) in filter.iter().enumerate() {
                        for (kw, &w) in taps.iter().enumerate() {
                            let Some((r, col)) = input_tap::<SH, SW, PT, PL>(oh, ow, kh, kw) else {
                                continue;
                            };
                            if let Some(x) = input_deltas
                                .get_mut(r)
                                .and_then(|x| x.get_mut(col))
                                .and_then(|x| x.get_mut(c))
                            {
                                *x += sealed::TrainArith::mul_int(scaled, i32::from(w));
                            }
                        }
                    }
                }
            }
        }
    }

    /// One SGD step on every bias: the gradient of `b[c]` is the sum of the
    /// channel's deltas over the output plane.
    pub fn update_biases<V: TrainValue, const OH: usize, const OW: usize>(
        biases: &mut [i32; C],
        scales: &QTrainScales<'_, V, C>,
        output_deltas: &[[[V; C]; OW]; OH],
        learning_rate: V,
    ) {
        let deltas = output_deltas.as_flattened();
        update_biases_with(biases, scales, deltas.len(), learning_rate, |p, c| {
            deltas
                .get(p)
                .and_then(|d| d.get(c))
                .copied()
                .unwrap_or(V::ZERO)
        });
    }

    /// One SGD step on the taps of the listed channels, or of every channel
    /// when `channels` is `None` (a listed channel at or past `C` is
    /// skipped). `input` is the layer's int8 input from the forward pass; a
    /// padded tap contributes nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn update_weights<
        V: TrainValue,
        const H: usize,
        const W: usize,
        const OH: usize,
        const OW: usize,
    >(
        weights: &mut [[[i8; KW]; KH]; C],
        input: &[[[i8; C]; W]; H],
        input_zero_point: i8,
        scales: &QTrainScales<'_, V, C>,
        output_deltas: &[[[V; C]; OW]; OH],
        learning_rate: V,
        channels: Option<&[u16]>,
    ) {
        const {
            assert!(
                window_fits(H, KH, SH, PT, PB, OH) && window_fits(W, KW, SW, PL, PR, OW),
                "the output size does not match the input, kernel, strides and padding"
            )
        };
        let zp = i32::from(input_zero_point);
        for_each_channel(channels, C, |c| {
            let (Some(filter), Some(&inverse)) =
                (weights.get_mut(c), scales.inverse_weight_scales.get(c))
            else {
                return;
            };
            let factor = scales.input_scale * inverse;
            for (kh, taps) in filter.iter_mut().enumerate() {
                for (kw, w) in taps.iter_mut().enumerate() {
                    let mut sum = V::ZERO;
                    for (oh, row) in output_deltas.iter().enumerate() {
                        for (ow, pixel) in row.iter().enumerate() {
                            let Some((r, col)) = input_tap::<SH, SW, PT, PL>(oh, ow, kh, kw) else {
                                continue;
                            };
                            let (Some(&d), Some(&x)) = (
                                pixel.get(c),
                                input.get(r).and_then(|x| x.get(col)).and_then(|x| x.get(c)),
                            ) else {
                                continue;
                            };
                            sum += sealed::TrainArith::mul_int(d, i32::from(x) - zp);
                        }
                    }
                    let step = learning_rate.mul_round_nearest(sum);
                    step_weight(w, step, factor);
                }
            }
        });
    }
}

/// Training (see [`int8::train`](crate::int8::train); C++
/// `QMaxPoolBackward`).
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
    /// Passes each output's delta to the first input of its window (row by
    /// row) equal to the output, the input the max came from; the pool keeps
    /// its input's grid, so the delta is unchanged. `input` and `output` are
    /// the forward pass's tensors. Overwrites `input_deltas`, or adds to it
    /// with `accumulate`.
    pub fn input_deltas<
        V: TrainValue,
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        input: &[[[i8; C]; W]; H],
        output: &[[[i8; C]; OW]; OH],
        output_deltas: &[[[V; C]; OW]; OH],
        input_deltas: &mut [[[V; C]; W]; H],
        accumulate: bool,
    ) {
        const {
            assert!(
                padding_fits(PH, PW, PT, PB, PL, PR)
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QMaxPool2D: the output size does not match the input, window, strides and padding"
            )
        };
        clear(
            input_deltas.as_flattened_mut().as_flattened_mut(),
            accumulate,
        );
        for (oh, (out_row, delta_row)) in output.iter().zip(output_deltas).enumerate() {
            let (ih0, ih1) = pool_window(oh, SH, PT, PH, H);
            for (ow, (out, deltas)) in out_row.iter().zip(delta_row).enumerate() {
                let (iw0, iw1) = pool_window(ow, SW, PL, PW, W);
                for (c, (&y, &d)) in out.iter().zip(deltas).enumerate() {
                    'window: for ih in ih0..ih1 {
                        for iw in iw0..iw1 {
                            let at = |t: &[[[i8; C]; W]; H]| {
                                t.get(ih)
                                    .and_then(|t| t.get(iw))
                                    .and_then(|t| t.get(c))
                                    .copied()
                            };
                            if at(input) == Some(y) {
                                if let Some(x) = input_deltas
                                    .get_mut(ih)
                                    .and_then(|x| x.get_mut(iw))
                                    .and_then(|x| x.get_mut(c))
                                {
                                    *x += d;
                                }
                                break 'window;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Shares each output's delta equally among its window's input taps
/// (`delta.div_int(taps)`, C++ `QAvgPoolBackward`).
fn avg_pool_input_deltas<
    V: TrainValue,
    const H: usize,
    const W: usize,
    const C: usize,
    const OH: usize,
    const OW: usize,
>(
    window: (usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
    output_deltas: &[[[V; C]; OW]; OH],
    input_deltas: &mut [[[V; C]; W]; H],
    accumulate: bool,
) {
    clear(
        input_deltas.as_flattened_mut().as_flattened_mut(),
        accumulate,
    );
    for (oh, row) in output_deltas.iter().enumerate() {
        let (ih0, ih1) = pool_window(oh, stride.0, pad.0, window.0, H);
        for (ow, deltas) in row.iter().enumerate() {
            let (iw0, iw1) = pool_window(ow, stride.1, pad.1, window.1, W);
            let taps = ((ih1 - ih0) * (iw1 - iw0)) as i32;
            for (c, &d) in deltas.iter().enumerate() {
                let share = d.div_int(taps);
                for x in input_deltas.get_mut(ih0..ih1).into_iter().flatten() {
                    for x in x.get_mut(iw0..iw1).into_iter().flatten() {
                        if let Some(x) = x.get_mut(c) {
                            *x += share;
                        }
                    }
                }
            }
        }
    }
}

/// Training (see [`int8::train`](crate::int8::train); C++
/// `QAvgPoolBackward`).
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
    /// Shares each output's delta equally among its window's input taps
    /// (padded taps are no taps, as in `forward`); the pool keeps its input's
    /// grid, so the delta is divided by the tap count and nothing else.
    /// Overwrites `input_deltas`, or adds to it with `accumulate`.
    pub fn input_deltas<
        V: TrainValue,
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        output_deltas: &[[[V; C]; OW]; OH],
        input_deltas: &mut [[[V; C]; W]; H],
        accumulate: bool,
    ) {
        const {
            assert!(
                padding_fits(PH, PW, PT, PB, PL, PR)
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QAvgPool2D: the output size does not match the input, window, strides and padding"
            )
        };
        avg_pool_input_deltas(
            (PH, PW),
            (SH, SW),
            (PT, PL),
            output_deltas,
            input_deltas,
            accumulate,
        );
    }
}

/// Training (see [`int8::train`](crate::int8::train)).
impl QGlobalAvgPool2D {
    /// Shares each channel's delta equally among the `H * W` input pixels
    /// (C++ `QAvgPoolBackward` with the whole plane as its window).
    /// Overwrites `input_deltas`, or adds to it with `accumulate`.
    pub fn input_deltas<V: TrainValue, const H: usize, const W: usize, const C: usize>(
        output_deltas: &[V; C],
        input_deltas: &mut [[[V; C]; W]; H],
        accumulate: bool,
    ) {
        const {
            assert!(
                H > 0 && W > 0 && C > 0,
                "QGlobalAvgPool2D: every size must be above zero"
            )
        };
        avg_pool_input_deltas(
            (H, W),
            (1, 1),
            (0, 0),
            core::array::from_ref(core::array::from_ref(output_deltas)),
            input_deltas,
            accumulate,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::sealed::TrainArith;
    use crate::{Q8_8, Q16_16, QValueRoundUp};

    /// `round_product` rounds ties away from zero, as the C++
    /// `QTrainValue::roundProduct` (`(p + half) >> s` for p >= 0, `-((half
    /// - p) >> s)` below); random sweeps never hit an exact tie.
    #[test]
    fn round_product_ties_away_from_zero() {
        // Q16.16: 0.5 x 1.0 and its negation, 2.5 x 1.0, 0.25 x 1.0.
        let q = Q16_16::from_raw;
        assert_eq!(q(32768).round_product(q(65536)), 1);
        assert_eq!(q(-32768).round_product(q(65536)), -1);
        assert_eq!(q(-163_840).round_product(q(65536)), -3);
        assert_eq!(q(16384).round_product(q(65536)), 0);
        assert_eq!(q(-16384).round_product(q(65536)), 0);
        // Q12.20 rounded, Q8.8 and an i16 rounded format.
        let r = QValueRoundUp::<i32, 20>::from_raw;
        assert_eq!(r(-(1 << 19)).round_product(r(1 << 20)), -1);
        assert_eq!(r(3 << 19).round_product(r(-(1 << 20))), -2);
        assert_eq!(Q8_8::from_raw(-128).round_product(Q8_8::from_raw(256)), -1);
        let h = QValueRoundUp::<i16, 8>::from_raw;
        assert_eq!(h(-384).round_product(h(256)), -2);
        // Floats: the same ties, and the clamp at 2^30.
        assert_eq!((-0.5f32).round_product(1.0), -1);
        assert_eq!(0.5f64.round_product(1.0), 1);
        assert_eq!((-2.5f64).round_product(1.0), -3);
        assert_eq!(1e12f64.round_product(1.0), 1 << 30);
        assert_eq!((-1e12f32).round_product(1.0), -(1 << 30));
        assert_eq!(f64::NAN.round_product(1.0), 0);
    }
}
