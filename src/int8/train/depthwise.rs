//! Depthwise convolutions.

use super::conv::input_tap;
use super::steps::{QTrainScales, clear, for_each_channel, step_weight, update_biases_with};
use super::sums::{
    Direct, Limited, Sums, delta_limits, deltas_fit, exact_deltas, output_of, step_limit,
    steps_fit, tap_limit,
};
use super::values::{TrainValue, add_scaled};
use crate::int8::QDepthwiseConv2D;
use crate::int8::conv::window_fits;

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
        if !fits {
            let most = const { tap_limit::<V>(KH * KW) };
            exact_deltas(input_deltas, accumulate, |ih, iw, c, mut sum| {
                let (Some(filter), Some(&s)) = (weights.get(c), scales.weight_scales.get(c)) else {
                    return sum;
                };
                for (kh, taps) in filter.iter().enumerate() {
                    let row = output_of(ih + PT, kh, SH).and_then(|oh| output_deltas.get(oh));
                    let Some(row) = row else {
                        continue;
                    };
                    for (kw, &w) in taps.iter().enumerate() {
                        let pixel = output_of(iw + PL, kw, SW).and_then(|ow| row.get(ow));
                        if let Some(d) = pixel.and_then(|p| p.get(c)) {
                            sum = d.add_tap(s, w, most, sum);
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
                                *x = add_scaled(*x, scaled, w);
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
