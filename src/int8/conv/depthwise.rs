//! The depthwise convolution.

#[cfg(doc)]
use super::standard::QConv2D;
use crate::int8::conv::{Window, bias_of, folded_bias, prepared, tap, window_fits};
use crate::int8::{Requantizer, held_total, weight_sum_fits};

/// A quantized depthwise 2D convolution: one `KH` x `KW` filter per channel,
/// channels never mixed, one requantizer per channel as TFLite requires (C++
/// `QDepthwiseConv2D`).
///
/// Weights are `weights[channel][row][column]`; strides and padding as in
/// [`QConv2D`]. The output has the input's `C` channels.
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
    /// `weights[c][kh][kw]`.
    pub weights: &'a [[[i8; KW]; KH]; C],
    /// One `i32` bias per channel, or `None`.
    pub biases: Option<&'a [i32; C]>,
    /// The input tensor's zero point, which also fills the padding.
    pub input_zero_point: i8,
    /// `requantizers[c]` rescales channel `c`.
    pub requantizers: &'a [Requantizer; C],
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
    /// One forward pass over an `H` x `W` x `C` input into an `OH` x `OW` x
    /// `C` output; `OH` and `OW` as in [`QConv2D::forward`].
    ///
    /// Channel by channel, as tinymind (C++) runs it: each channel's taps, its
    /// bias folded with the zero point (`bias - zp * sum w`) and its prepared
    /// requantizer stay put across the pixels. With one output pixel (a
    /// window over the whole input, as every depthwise layer of a streaming
    /// `step` has) the fold would read the weights a second time for one sum,
    /// so each input has the zero point subtracted instead (tinymind (C++)
    /// #326). The `i32` sums are the same integers as the per-tap form,
    /// modulo 2^32.
    pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0 && window_fits(H, KH, SH, PT, PB, OH) && window_fits(W, KW, SW, PL, PR, OW),
                "QDepthwiseConv2D: the output size does not match the input, kernel, strides and padding, or the layer is invalid"
            );
            assert!(
                weight_sum_fits(&[KH, KW]),
                "QDepthwiseConv2D: too many weights per channel, the i32 sum could overflow (at most 65,793)"
            )
        };
        let window = Window {
            stride_h: SH,
            stride_w: SW,
            pad_top: PT,
            pad_left: PL,
            padded: PT + PB + PL + PR != 0,
        };
        let zero_point = self.input_zero_point;
        let channels = self.weights.iter().zip(self.requantizers);
        for (c, (taps, rq)) in channels.enumerate() {
            let taps = *taps;
            let bias = bias_of(self.biases, c);
            // One output pixel: no fold, the zero point comes off each input.
            let folded = if OH * OW == 1 {
                bias
            } else {
                folded_bias(bias, zero_point, taps.iter().flatten().copied())
            };
            let k = DepthwiseChannel {
                c,
                taps: &taps,
                bias,
                folded,
                zero_point,
                window,
            };
            // The pixel loop once per requantizer form, as the C++ writes it.
            match prepared(rq, bias, KH * KW) {
                Some(fast) => k.run(input, output, |acc| fast.apply(acc)),
                None => k.run_general(input, output, *rq),
            }
        }
    }
}

/// One depthwise channel: its taps, its bias as given and folded with the
/// zero point (see [`folded_bias`]; with one output pixel, the bias as
/// given).
struct DepthwiseChannel<'t, const KH: usize, const KW: usize> {
    c: usize,
    taps: &'t [[i8; KW]; KH],
    bias: i32,
    folded: i32,
    zero_point: i8,
    window: Window,
}

impl<const KH: usize, const KW: usize> DepthwiseChannel<'_, KH, KW> {
    /// [`run`](Self::run) for a requantizer without a prepared form (a
    /// scale ratio of 0.25 or more, a negative multiplier) or a bias too large
    /// for the sum's headroom: rare, so kept out of line and cold, which keeps the common loop's code from doubling.
    #[cold]
    #[inline(never)]
    fn run_general<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
        rq: Requantizer,
    ) {
        self.run(input, output, |acc| rq.apply(held_total(acc, self.bias)));
    }

    /// Every output pixel of this channel. A window wholly inside the input
    /// reads its rows and pixels as slices and runs a plain multiply-accumulate
    /// on the folded bias; one that reaches into the padding takes the
    /// general form, skipping the padded taps.
    #[inline(always)]
    fn run<const H: usize, const W: usize, const C: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
        requantize: impl Fn(i32) -> i8,
    ) {
        let Window {
            stride_h,
            stride_w,
            pad_top,
            pad_left,
            padded,
        } = self.window;
        let c = self.c;
        for (oh, out_row) in output.iter_mut().enumerate() {
            let top = oh * stride_h;
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                let left = ow * stride_w;
                let rows = top.checked_sub(pad_top).and_then(|r| input.get(r..r + KH));
                let column = left.checked_sub(pad_left).filter(|&col| col + KW <= W);
                let acc = match (rows, column) {
                    (Some(rows), Some(col)) if OH * OW == 1 => {
                        // One output pixel: the bias is not folded, so the
                        // zero point comes off each input.
                        let zp = i32::from(self.zero_point);
                        let mut acc = self.folded;
                        for (row, tap_row) in rows.iter().zip(self.taps) {
                            if let Some(pixels) = row.get(col..col + KW) {
                                for (pixel, &w) in pixels.iter().zip(tap_row) {
                                    if let Some(&x) = pixel.get(c) {
                                        acc = acc.wrapping_add(i32::from(w) * (i32::from(x) - zp));
                                    }
                                }
                            }
                        }
                        acc
                    }
                    (Some(rows), Some(col)) => {
                        let mut acc = self.folded;
                        for (row, tap_row) in rows.iter().zip(self.taps) {
                            if let Some(pixels) = row.get(col..col + KW) {
                                for (pixel, &w) in pixels.iter().zip(tap_row) {
                                    if let Some(&x) = pixel.get(c) {
                                        acc = acc.wrapping_add(i32::from(w) * i32::from(x));
                                    }
                                }
                            }
                        }
                        acc
                    }
                    // Unreachable without padding (every window lies inside
                    // the input); this arm keeps the general path out of an
                    // unpadded layer's code.
                    _ if !padded => self.folded,
                    _ => {
                        let zp = i32::from(self.zero_point);
                        let mut acc = self.bias;
                        for (kh, tap_row) in self.taps.iter().enumerate() {
                            for (kw, &w) in tap_row.iter().enumerate() {
                                let pixel = tap(input, top + kh, left + kw, pad_top, pad_left);
                                if let Some(&x) = pixel.and_then(|p| p.get(c)) {
                                    acc = acc.wrapping_add(i32::from(w) * (i32::from(x) - zp));
                                }
                            }
                        }
                        acc
                    }
                };
                if let Some(out) = out_pixel.get_mut(c) {
                    *out = requantize(acc);
                }
            }
        }
    }
}
