//! Convolutions.

use super::steps::{QTrainScales, clear, for_each_channel, step_weight, update_biases_with};
use super::sums::{
    Direct, Limited, Sums, delta_limits, deltas_fit, exact_deltas, output_of, step_limit,
    steps_fit, tap_limit,
};
use super::values::{TrainValue, add_scaled};
use crate::int8::conv::window_fits;
use crate::int8::{QConv2D, QConv2DPerChannel};

/// The input tap under output `(oh, ow)` and kernel tap `(kh, kw)`, or `None`
/// in the padding.
#[inline(always)]
pub(super) fn input_tap<const SH: usize, const SW: usize, const PT: usize, const PL: usize>(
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
                if !fits {
                    let most = const { tap_limit::<V>(F * KH * KW) };
                    exact_deltas(input_deltas, accumulate, |ih, iw, i, mut sum| {
                        for (f, (filter, &s)) in
                            weights.iter().zip(scales.weight_scales).enumerate()
                        {
                            for (kh, taps) in filter.iter().enumerate() {
                                let row =
                                    output_of(ih + PT, kh, SH).and_then(|oh| output_deltas.get(oh));
                                let Some(row) = row else {
                                    continue;
                                };
                                for (kw, tap) in taps.iter().enumerate() {
                                    let pixel =
                                        output_of(iw + PL, kw, SW).and_then(|ow| row.get(ow));
                                    if let (Some(d), Some(&w)) =
                                        (pixel.and_then(|p| p.get(f)), tap.get(i))
                                    {
                                        sum = d.add_tap(s, w, most, sum);
                                    }
                                }
                            }
                        }
                        sum
                    });
                    return;
                }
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
                                        *x = add_scaled(*x, scaled, w);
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
