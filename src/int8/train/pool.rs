//! Pools.

use super::steps::clear;
use super::sums::{exact_deltas, output_of, pool_deltas_fit, windows_per_input};
use super::values::TrainValue;
use crate::int8::conv::window_fits;
use crate::int8::pool::{padding_fits, pool_window};
use crate::int8::{QAvgPool2D, QGlobalAvgPool2D, QMaxPool2D};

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
                padding_fits((H, W), (PH, PW), (PT, PB), (PL, PR))
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QMaxPool2D: the output size does not match the input, window, strides and padding, or the input is empty"
            )
        };
        let windows = const { windows_per_input((PH, PW), (SH, SW), (OH, OW)) };
        let fits = pool_deltas_fit(
            output_deltas.as_flattened().as_flattened(),
            input_deltas.as_flattened().as_flattened(),
            accumulate,
            windows,
        );
        // The input of output `(oh, ow, c)`'s window that takes its delta.
        let taken = |oh: usize, ow: usize, c: usize, y: i8| {
            let (ih0, ih1) = pool_window(oh, SH, PT, PH, H);
            let (iw0, iw1) = pool_window(ow, SW, PL, PW, W);
            let mut taps = (ih0..ih1).flat_map(|ih| (iw0..iw1).map(move |iw| (ih, iw)));
            taps.find(|&(ih, iw)| {
                let pixel = input.get(ih).and_then(|x| x.get(iw));
                pixel.and_then(|x| x.get(c)) == Some(&y)
            })
        };
        if !fits {
            exact_deltas(input_deltas, accumulate, |ih, iw, c, sum| {
                pool_outputs((ih + PT, iw + PL), (PH, PW), (SH, SW)).fold(sum, |sum, (oh, ow)| {
                    let y = output
                        .get(oh)
                        .and_then(|y| y.get(ow))
                        .and_then(|y| y.get(c));
                    let d = output_deltas
                        .get(oh)
                        .and_then(|d| d.get(ow))
                        .and_then(|d| d.get(c));
                    match (y, d) {
                        (Some(&y), Some(d)) if taken(oh, ow, c, y) == Some((ih, iw)) => {
                            d.add_to(1, sum)
                        }
                        _ => sum,
                    }
                })
            });
            return;
        }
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
                                    *x = x.limited_add(d);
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

/// The outputs `(row, column)` whose windows read the input at `position` (its
/// row and column plus the leading padding), and some past the last ones.
fn pool_outputs(
    position: (usize, usize),
    window: (usize, usize),
    stride: (usize, usize),
) -> impl Iterator<Item = (usize, usize)> {
    let axis = move |position: usize, window: usize, stride: usize| {
        (0..window).filter_map(move |tap| output_of(position, tap, stride))
    };
    axis(position.0, window.0, stride.0)
        .flat_map(move |oh| axis(position.1, window.1, stride.1).map(move |ow| (oh, ow)))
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
    windows: usize,
    output_deltas: &[[[V; C]; OW]; OH],
    input_deltas: &mut [[[V; C]; W]; H],
    accumulate: bool,
) {
    let share_of = |oh: usize, ow: usize, c: usize| {
        let (ih0, ih1) = pool_window(oh, stride.0, pad.0, window.0, H);
        let (iw0, iw1) = pool_window(ow, stride.1, pad.1, window.1, W);
        let d = output_deltas
            .get(oh)
            .and_then(|d| d.get(ow))
            .and_then(|d| d.get(c));
        d.map(|d| d.div_int(((ih1 - ih0) * (iw1 - iw0)) as i32))
    };
    let fits = pool_deltas_fit(
        output_deltas.as_flattened().as_flattened(),
        input_deltas.as_flattened().as_flattened(),
        accumulate,
        windows,
    );
    if !fits {
        exact_deltas(input_deltas, accumulate, |ih, iw, c, sum| {
            pool_outputs((ih + pad.0, iw + pad.1), window, stride).fold(sum, |sum, (oh, ow)| {
                share_of(oh, ow, c).map_or(sum, |share| share.add_to(1, sum))
            })
        });
        return;
    }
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
                            *x = x.limited_add(share);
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
                padding_fits((H, W), (PH, PW), (PT, PB), (PL, PR))
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QAvgPool2D: the output size does not match the input, window, strides and padding, or the input is empty"
            )
        };
        avg_pool_input_deltas(
            (PH, PW),
            (SH, SW),
            (PT, PL),
            const { windows_per_input((PH, PW), (SH, SW), (OH, OW)) },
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
            const { windows_per_input((H, W), (1, 1), (1, 1)) },
            core::array::from_ref(core::array::from_ref(output_deltas)),
            input_deltas,
            accumulate,
        );
    }
}
