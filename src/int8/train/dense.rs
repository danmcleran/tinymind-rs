//! Dense and pointwise layers.

use super::steps::{QTrainScales, clear, for_each_channel, step_weight, update_biases_with};
use super::sums::{
    Direct, Limited, Sums, delta_limits, deltas_fit, exact_delta, step_limit, steps_fit, tap_limit,
};
use super::values::{TrainValue, add_scaled};
use crate::int8::{QDense, QDensePerChannel, QPointwiseConv2D, QPointwiseConv2DPerChannel};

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
        for (out, inp) in output_deltas.iter().zip(input_deltas) {
            clear(inp, accumulate);
            for ((&d, &s), row) in out.iter().zip(scales.weight_scales).zip(weights) {
                if d == V::ZERO {
                    continue;
                }
                let scaled = d * s;
                for (x, &w) in inp.iter_mut().zip(row) {
                    *x = add_scaled(*x, scaled, w);
                }
            }
        }
        return;
    }
    let most = const { tap_limit::<V>(OUT) };
    for (out, inp) in output_deltas.iter().zip(input_deltas) {
        for (i, x) in inp.iter_mut().enumerate() {
            exact_delta(x, accumulate, |start| {
                let taps = out.iter().zip(scales.weight_scales).zip(weights);
                taps.fold(start, |sum, ((d, &s), row)| match row.get(i) {
                    Some(&w) => d.add_tap(s, w, most, sum),
                    None => sum,
                })
            });
        }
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
