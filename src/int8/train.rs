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
//! the sum of their deltas. [`add_deltas`] adds the deltas of a layer that only
//! passes them on.
//!
//! In fixed point no delta, sum or step wraps: a wrapped one has the wrong sign
//! and moves the weights away from the target. One that does not fit the
//! format is the nearest value that does. Each layer looks at the size of its
//! deltas once per call, or per output channel for the weights, and where they
//! are small enough that nothing can leave the format it adds them up in the
//! format itself, which gives the same results and takes less time.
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
        /// Whether the type is a float, which holds any sum: the limits below
        /// are then none.
        const FLOAT: bool;
        /// Fractional bits (0 for a float).
        const FRAC: u32;
        /// The largest raw value (0 for a float).
        const LARGEST: u64;
        /// What a sum of deltas times inputs is formed in: `i64` for a Q
        /// format, the type itself for a float.
        type Wide: Copy;
        /// An empty sum.
        const EMPTY: Self::Wide;

        /// `self * n` (C++ `ValueType * int`).
        fn mul_int(self, n: i32) -> Self;
        /// The magnitude in LSBs (0 for a float).
        fn magnitude(self) -> u32;
        /// `self + rhs * n`, limited to the format.
        fn limited_add(self, rhs: Self, n: i32) -> Self;
        /// `sum + self * n`. 2^24 of them with `|n| <= 255` fit (`step_limit`
        /// checks the count).
        fn add_to(self, n: i32, sum: Self::Wide) -> Self::Wide;
        /// The sum, limited to the format.
        fn limited(sum: Self::Wide) -> Self;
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
            const FLOAT: bool = true;
            const FRAC: u32 = 0;
            const LARGEST: u64 = 0;
            type Wide = $t;
            const EMPTY: $t = 0.0;

            fn mul_int(self, n: i32) -> Self {
                self * n as $t
            }

            fn magnitude(self) -> u32 {
                0
            }

            fn limited_add(self, rhs: Self, n: i32) -> Self {
                self + rhs * n as $t
            }

            fn add_to(self, n: i32, sum: $t) -> $t {
                sum + self * n as $t
            }

            fn limited(sum: $t) -> Self {
                sum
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
            const FLOAT: bool = false;
            const FRAC: u32 = FRAC;
            const LARGEST: u64 = <$s>::MAX as u64;
            type Wide = i64;
            const EMPTY: i64 = 0;

            fn mul_int(self, n: i32) -> Self {
                $name::<$s, FRAC>::mul_int(self, n)
            }

            fn magnitude(self) -> u32 {
                i32::from(self.raw()).unsigned_abs()
            }

            fn limited_add(self, rhs: Self, n: i32) -> Self {
                Self::limited(rhs.add_to(n, i64::from(self.raw())))
            }

            fn add_to(self, n: i32, sum: i64) -> i64 {
                sum.wrapping_add(i64::from(self.raw()) * i64::from(n))
            }

            fn limited(sum: i64) -> Self {
                $name::<$s, FRAC>::from_raw(
                    sum.clamp(i64::from(<$s>::MIN), i64::from(<$s>::MAX)) as $s
                )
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

/// How a backward pass adds up deltas (C++ `QTrainDirect` and `QTrainWide`).
/// Both give the same results where [`deltas_fit`] or [`steps_fit`] holds.
pub(crate) trait Sums<V: TrainValue> {
    /// A sum of deltas times inputs.
    type Sum: Copy;
    /// An empty sum.
    const EMPTY: Self::Sum;
    /// `delta * weight_scale`.
    fn scale(delta: V, weight_scale: V) -> V;
    /// `sum + scaled * weight`.
    fn add_tap(sum: V, scaled: V, weight: i32) -> V;
    /// `sum + delta * x`.
    fn add(sum: Self::Sum, delta: V, x: i32) -> Self::Sum;
    /// `learning_rate * sum`, rounded to nearest.
    fn step(learning_rate: V, sum: Self::Sum) -> V;
}

/// Sums in the value type itself: always for a float, and for a Q format
/// where nothing can leave the format.
pub(crate) struct Direct;

impl<V: TrainValue> Sums<V> for Direct {
    type Sum = V;
    const EMPTY: V = V::ZERO;
    fn scale(delta: V, weight_scale: V) -> V {
        delta * weight_scale
    }
    fn add_tap(sum: V, scaled: V, weight: i32) -> V {
        sum + sealed::TrainArith::mul_int(scaled, weight)
    }
    fn add(sum: V, delta: V, x: i32) -> V {
        sum + sealed::TrainArith::mul_int(delta, x)
    }
    fn step(learning_rate: V, sum: V) -> V {
        learning_rate.mul_round_nearest(sum)
    }
}

/// Sums in `i64`, limited to the format.
pub(crate) struct Limited;

impl<V: TrainValue> Sums<V> for Limited {
    type Sum = V::Wide;
    const EMPTY: V::Wide = <V as sealed::TrainArith>::EMPTY;
    fn scale(delta: V, weight_scale: V) -> V {
        delta.limited_product(weight_scale)
    }
    fn add_tap(sum: V, scaled: V, weight: i32) -> V {
        sum.limited_add(scaled, weight)
    }
    fn add(sum: V::Wide, delta: V, x: i32) -> V::Wide {
        delta.add_to(x, sum)
    }
    fn step(learning_rate: V, sum: V::Wide) -> V {
        V::ZERO.limited_step(learning_rate, V::limited(sum))
    }
}

/// The largest magnitude among `values`, in LSBs.
fn largest<'a, V: TrainValue + 'a>(values: impl IntoIterator<Item = &'a V>) -> u64 {
    let of = |most: u32, v: &V| most.max(v.magnitude());
    u64::from(values.into_iter().fold(0, of))
}

/// The largest value, in LSBs, of which `terms` products with an integer of at
/// most `factor` stay within `1 / share` of the format.
const fn most<V: TrainValue>(factor: u64, terms: usize, share: u64) -> u64 {
    let terms = if terms == 0 { 1 } else { terms as u64 };
    V::LARGEST / share / factor / terms
}

/// The limits [`deltas_fit`] checks, for a layer in which `taps` weights read
/// an input: for deltas that are written, and for deltas that are added to
/// others, which may take one half of the format.
pub(crate) const fn delta_limits<V: TrainValue>(taps: usize) -> (u64, u64, u64) {
    (
        most::<V>(128, taps, 1),
        most::<V>(128, taps, 2),
        most::<V>(1, 1, 2),
    )
}

/// Whether no input delta can leave the format on the way: each is a sum of at
/// most `taps` terms `delta * weight_scale * weight`.
pub(crate) fn deltas_fit<V: TrainValue>(
    output_deltas: &[V],
    weight_scales: &[V],
    input_deltas: &[V],
    accumulate: bool,
    limits: (u64, u64, u64),
) -> bool {
    if V::FLOAT {
        return true;
    }
    // One more than the product, for either way of rounding it.
    let scaled = ((largest(output_deltas) * largest(weight_scales)) >> V::FRAC) + 1;
    let (written, added, others) = limits;
    if accumulate {
        scaled <= added && largest(input_deltas) <= others
    } else {
        scaled <= written
    }
}

/// The largest delta [`steps_fit`] allows, for sums over `pixels` outputs.
/// More than 2^24 of them do not compile in fixed point: up to there a sum of
/// raw deltas (at most 2^31) times inputs (at most 255) fits an `i64`.
pub(crate) const fn step_limit<V: TrainValue>(pixels: usize) -> u64 {
    assert!(
        V::FLOAT || pixels <= 1 << 24,
        "training: an output plane may hold at most 2^24 pixels"
    );
    most::<V>(255, pixels, 1)
}

/// Whether no weight step of one output channel can leave the format on the
/// way: each is `learning_rate` times a sum of `delta * (x - zero_point)` over
/// the channel's `deltas`. A learning rate of at most 1 makes no step larger
/// than its sum.
pub(crate) fn steps_fit<'a, V: TrainValue + 'a>(
    deltas: impl IntoIterator<Item = &'a V>,
    learning_rate: V,
    limit: u64,
) -> bool {
    V::FLOAT || (learning_rate.magnitude() <= 1 << V::FRAC && largest(deltas) <= limit)
}

/// `sum[k] += deltas[k]`: the deltas of a tensor that feeds several layers (C++
/// `qAddDeltas`). In fixed point a sum that does not fit is the nearest value
/// that does. Deltas past the shorter of the two are left alone.
///
/// ```
/// use tinymind::Q16_16;
/// use tinymind::int8::train::add_deltas;
///
/// let mut sum = [Q16_16::from_int(1), Q16_16::from_int(30_000)];
/// add_deltas(&[Q16_16::from_int(2), Q16_16::from_int(30_000)], &mut sum);
/// assert_eq!(sum, [Q16_16::from_int(3), Q16_16::from_raw(i32::MAX)]);
/// ```
pub fn add_deltas<V: TrainValue>(deltas: &[V], sum: &mut [V]) {
    for (s, &d) in sum.iter_mut().zip(deltas) {
        *s = s.limited_add(d, 1);
    }
}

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
    let per_input = step.limited_product(inverse_input_scale);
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
    let fits = deltas_fit(
        output_deltas.as_flattened(),
        scales.weight_scales,
        input_deltas.as_flattened(),
        accumulate,
        const { delta_limits::<V>(OUT) },
    );
    if fits {
        pointwise_input_deltas_with::<Direct, V, IN, OUT>(
            weights,
            scales,
            output_deltas,
            input_deltas,
            accumulate,
        );
    } else {
        pointwise_input_deltas_with::<Limited, V, IN, OUT>(
            weights,
            scales,
            output_deltas,
            input_deltas,
            accumulate,
        );
    }
}

/// The loops of [`pointwise_input_deltas`], with the arithmetic it chose.
fn pointwise_input_deltas_with<S: Sums<V>, V: TrainValue, const IN: usize, const OUT: usize>(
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
            let scaled = S::scale(d, s);
            for (x, &w) in inp.iter_mut().zip(row) {
                *x = S::add_tap(*x, scaled, i32::from(w));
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
        let mut sum = <V as sealed::TrainArith>::EMPTY;
        for p in 0..pixels {
            sum = delta(p, o).add_to(1, sum);
        }
        let step = V::ZERO.limited_step(learning_rate, V::limited(sum));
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
    limit: u64,
) {
    for_each_channel(channels, OUT, |o| {
        let (Some(row), Some(&inverse)) = (weights.get_mut(o), scales.inverse_weight_scales.get(o))
        else {
            return;
        };
        let factor = scales.input_scale.limited_product(inverse);
        let deltas = output_deltas.iter().filter_map(|out| out.get(o));
        let fits = steps_fit(deltas, learning_rate, limit);
        if fits {
            pointwise_step_channel::<Direct, V, IN, OUT>(
                row,
                input,
                input_zero_point,
                factor,
                output_deltas,
                learning_rate,
                o,
            );
        } else {
            pointwise_step_channel::<Limited, V, IN, OUT>(
                row,
                input,
                input_zero_point,
                factor,
                output_deltas,
                learning_rate,
                o,
            );
        }
    });
}

/// The step on one output's weights, with the arithmetic
/// [`pointwise_update_weights`] chose.
fn pointwise_step_channel<S: Sums<V>, V: TrainValue, const IN: usize, const OUT: usize>(
    row: &mut [i8; IN],
    input: &[[i8; IN]],
    input_zero_point: i8,
    factor: V,
    output_deltas: &[[V; OUT]],
    learning_rate: V,
    o: usize,
) {
    let zp = i32::from(input_zero_point);
    for (i, w) in row.iter_mut().enumerate() {
        let mut sum = S::EMPTY;
        for (out, x) in output_deltas.iter().zip(input) {
            let (Some(&d), Some(&x)) = (out.get(o), x.get(i)) else {
                continue;
            };
            sum = S::add(sum, d, i32::from(x) - zp);
        }
        step_weight(w, S::step(learning_rate, sum), factor);
    }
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
                    const { step_limit::<V>(1) },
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
                const { step_limit::<V>(H * W) };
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
                    const { step_limit::<V>(H * W) },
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
                let fits = deltas_fit(
                    output_deltas.as_flattened().as_flattened(),
                    scales.weight_scales,
                    input_deltas.as_flattened().as_flattened(),
                    accumulate,
                    const { delta_limits::<V>(F * KH * KW) },
                );
                if fits {
                    Self::input_deltas_with::<Direct, V, H, W, OH, OW>(
                        weights,
                        scales,
                        output_deltas,
                        input_deltas,
                        accumulate,
                    );
                } else {
                    Self::input_deltas_with::<Limited, V, H, W, OH, OW>(
                        weights,
                        scales,
                        output_deltas,
                        input_deltas,
                        accumulate,
                    );
                }
            }

            /// The loops of `input_deltas`, with the arithmetic it chose.
            fn input_deltas_with<
                S: Sums<V>,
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
                            let scaled = S::scale(d, s);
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
                                        *x = S::add_tap(*x, scaled, i32::from(w));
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
                const { step_limit::<V>(OH * OW) };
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
                for_each_channel(channels, F, |f| {
                    let (Some(filter), Some(&inverse)) =
                        (weights.get_mut(f), scales.inverse_weight_scales.get(f))
                    else {
                        return;
                    };
                    let factor = scales.input_scale.limited_product(inverse);
                    let pixels = output_deltas.as_flattened();
                    let fits = steps_fit(
                        pixels.iter().filter_map(|pixel| pixel.get(f)),
                        learning_rate,
                        const { step_limit::<V>(OH * OW) },
                    );
                    if fits {
                        Self::step_channel::<Direct, V, H, W, OH, OW>(
                            filter,
                            input,
                            input_zero_point,
                            factor,
                            output_deltas,
                            learning_rate,
                            f,
                        );
                    } else {
                        Self::step_channel::<Limited, V, H, W, OH, OW>(
                            filter,
                            input,
                            input_zero_point,
                            factor,
                            output_deltas,
                            learning_rate,
                            f,
                        );
                    }
                });
            }

            /// The step on one filter's weights, with the arithmetic
            /// `update_weights` chose.
            fn step_channel<
                S: Sums<V>,
                V: TrainValue,
                const H: usize,
                const W: usize,
                const OH: usize,
                const OW: usize,
            >(
                filter: &mut [[[i8; C]; KW]; KH],
                input: &[[[i8; C]; W]; H],
                input_zero_point: i8,
                factor: V,
                output_deltas: &[[[V; F]; OW]; OH],
                learning_rate: V,
                f: usize,
            ) {
                let zp = i32::from(input_zero_point);
                for (kh, taps) in filter.iter_mut().enumerate() {
                    for (kw, tap) in taps.iter_mut().enumerate() {
                        for (i, w) in tap.iter_mut().enumerate() {
                            let mut sum = S::EMPTY;
                            for (oh, row) in output_deltas.iter().enumerate() {
                                for (ow, pixel) in row.iter().enumerate() {
                                    let Some((r, c)) = input_tap::<SH, SW, PT, PL>(oh, ow, kh, kw)
                                    else {
                                        continue;
                                    };
                                    let (Some(&d), Some(&x)) = (
                                        pixel.get(f),
                                        input.get(r).and_then(|x| x.get(c)).and_then(|x| x.get(i)),
                                    ) else {
                                        continue;
                                    };
                                    sum = S::add(sum, d, i32::from(x) - zp);
                                }
                            }
                            step_weight(w, S::step(learning_rate, sum), factor);
                        }
                    }
                }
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
        let fits = deltas_fit(
            output_deltas.as_flattened().as_flattened(),
            scales.weight_scales,
            input_deltas.as_flattened().as_flattened(),
            accumulate,
            const { delta_limits::<V>(KH * KW) },
        );
        if fits {
            Self::input_deltas_with::<Direct, V, H, W, OH, OW>(
                weights,
                scales,
                output_deltas,
                input_deltas,
                accumulate,
            );
        } else {
            Self::input_deltas_with::<Limited, V, H, W, OH, OW>(
                weights,
                scales,
                output_deltas,
                input_deltas,
                accumulate,
            );
        }
    }

    /// The loops of `input_deltas`, with the arithmetic it chose.
    fn input_deltas_with<
        S: Sums<V>,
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
                    let scaled = S::scale(d, s);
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
                                *x = S::add_tap(*x, scaled, i32::from(w));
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
        const { step_limit::<V>(OH * OW) };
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
        for_each_channel(channels, C, |c| {
            let (Some(filter), Some(&inverse)) =
                (weights.get_mut(c), scales.inverse_weight_scales.get(c))
            else {
                return;
            };
            let factor = scales.input_scale.limited_product(inverse);
            let pixels = output_deltas.as_flattened();
            let fits = steps_fit(
                pixels.iter().filter_map(|pixel| pixel.get(c)),
                learning_rate,
                const { step_limit::<V>(OH * OW) },
            );
            if fits {
                Self::step_channel::<Direct, V, H, W, OH, OW>(
                    filter,
                    input,
                    input_zero_point,
                    factor,
                    output_deltas,
                    learning_rate,
                    c,
                );
            } else {
                Self::step_channel::<Limited, V, H, W, OH, OW>(
                    filter,
                    input,
                    input_zero_point,
                    factor,
                    output_deltas,
                    learning_rate,
                    c,
                );
            }
        });
    }

    /// The step on one channel's weights, with the arithmetic
    /// `update_weights` chose.
    fn step_channel<
        S: Sums<V>,
        V: TrainValue,
        const H: usize,
        const W: usize,
        const OH: usize,
        const OW: usize,
    >(
        filter: &mut [[i8; KW]; KH],
        input: &[[[i8; C]; W]; H],
        input_zero_point: i8,
        factor: V,
        output_deltas: &[[[V; C]; OW]; OH],
        learning_rate: V,
        c: usize,
    ) {
        let zp = i32::from(input_zero_point);
        for (kh, taps) in filter.iter_mut().enumerate() {
            for (kw, w) in taps.iter_mut().enumerate() {
                let mut sum = S::EMPTY;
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
                        sum = S::add(sum, d, i32::from(x) - zp);
                    }
                }
                step_weight(w, S::step(learning_rate, sum), factor);
            }
        }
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
                                    *x = x.limited_add(d, 1);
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
                            *x = x.limited_add(share, 1);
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

/// Doctests of the compile-time limit on the outputs a step sums over
/// (`step_limit`): 4096 x 4096 of them compile, 4096 x 4097 do not in fixed
/// point and do in `f32`. Taking a pass's address is enough to check it, so no
/// tensor of that size is made. Compiled for `cargo test --doc` only.
#[cfg(doctest)]
mod step_limits {
    macro_rules! step_limits {
        ($($name:ident: $pass:literal),* $(,)?) => {$(
            #[doc = concat!(
                "```\nuse tinymind::{Q16_16, int8::*};\n",
                "const OW: usize = 4096;\ntype V = Q16_16;\nlet _ = ", $pass, " as *const ();\n```\n",
                "```\nuse tinymind::int8::*;\n",
                "const OW: usize = 4097;\ntype V = f32;\nlet _ = ", $pass, " as *const ();\n```\n",
                "```compile_fail\nuse tinymind::{Q16_16, int8::*};\n",
                "const OW: usize = 4097;\ntype V = Q16_16;\nlet _ = ", $pass, " as *const ();\n```",
            )]
            struct $name;
        )*};
    }

    step_limits!(
        PointwiseBiases: "QPointwiseConv2D::<1, 1>::update_biases::<V, 4096, OW>",
        PointwiseWeights: "QPointwiseConv2D::<1, 1>::update_weights::<V, 4096, OW>",
        ConvBiases: "QConv2D::<1, 1, 1, 1, 1, 1, 0, 0, 0, 0>::update_biases::<V, 4096, OW>",
        ConvWeights:
            "QConv2D::<1, 1, 1, 1, 1, 1, 0, 0, 0, 0>::update_weights::<V, 4096, OW, 4096, OW>",
        DepthwiseBiases: "QDepthwiseConv2D::<1, 1, 1, 1, 1, 0, 0, 0, 0>::update_biases::<V, 4096, OW>",
        DepthwiseWeights:
            "QDepthwiseConv2D::<1, 1, 1, 1, 1, 0, 0, 0, 0>::update_weights::<V, 4096, OW, 4096, OW>",
    );
}
