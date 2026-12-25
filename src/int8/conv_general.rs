//! The general and transposed int8 convolutions, ported from tinymind (C++)
//! `cpp/qconvgeneral.hpp` and `cpp/qconvtranspose2d.hpp`: dilation, groups,
//! depth multipliers and upsampling, the cases the fast convolution layers
//! leave out. Re-exported from [`int8`](super).
//!
//! Both compute each output as one requantized sum, `bias + sum of (x - zp)
//! * w` over the taps that land on an input pixel, with one dot product of
//! contiguous channels per tap. They have none of the fast layers' blocking,
//! so use [`QConv2DPerChannel`](super::QConv2DPerChannel) or
//! [`QDepthwiseConv2D`](super::QDepthwiseConv2D) for what those can run.

use super::conv::tap;
use super::{Requantizer, dot_with_zero_point, weight_sum_fits};

/// `dilation * (kernel - 1) + 1`, the extent of a dilated kernel, or `None`
/// for a zero kernel or dilation or an overflow.
const fn extent(kernel: usize, dilation: usize) -> Option<usize> {
    if kernel == 0 || dilation == 0 {
        return None;
    }
    match dilation.checked_mul(kernel - 1) {
        Some(span) => span.checked_add(1),
        None => None,
    }
}

/// Whether an `out`-long output is what a kernel of `extent` at `stride`
/// makes over `input` padded by `before` and `after`.
const fn dilated_window_fits(
    input: usize,
    kernel: usize,
    dilation: usize,
    stride: usize,
    before: usize,
    after: usize,
    out: usize,
) -> bool {
    match extent(kernel, dilation) {
        Some(e) => super::conv::window_fits(input, e, stride, before, after, out),
        None => false,
    }
}

/// `a * b == c`, without overflowing.
const fn product_is(a: usize, b: usize, c: usize) -> bool {
    match a.checked_mul(b) {
        Some(p) => p == c,
        None => false,
    }
}

/// A general quantized 2D convolution with dilation and groups (C++
/// `QConv2DGeneral`, TFLite Micro's reference int8 CONV_2D, which takes both
/// natively).
///
/// The input has `C = GC * G` channels in `G` groups of `GC`; the `F`
/// filters form `G` groups of `F / G`, and filter `f` reads the `GC`
/// channels of group `f / (F / G)`. Weights are `weights[f][kh][kw][gc]`
/// (OHWI, the group's channels only), one requantizer per filter, padding
/// holds the input zero point. Tap (`kh`, `kw`) of output pixel (`oh`, `ow`)
/// reads padded position (`oh * SH + kh * DH`, `ow * SW + kw * DW`).
///
/// - `G = 1` with a dilation above 1 is a dilated (atrous) convolution.
/// - `G = C` with `GC = 1` and `F = M * C` is a depthwise convolution with
///   depth multiplier `M`: output channel `c * M + m` from input channel `c`.
/// - Anything between is a grouped convolution.
///
/// The output has `(H + PT + PB - E) / SH + 1` rows, `E = DH * (KH - 1) + 1`
/// being the dilated kernel's extent, and likewise columns; another size, or
/// `C`, `F` or `G` that do not divide as above, does not compile.
///
/// ```
/// use tinymind::int8::{QConv2DGeneral, Requantizer};
///
/// // A 3x3 kernel dilated by 2 (a 5x5 extent) over a 5x5 single-channel
/// // input: one output, the sum of the nine taps two apart.
/// const RQ: Requantizer = Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 };
/// static WEIGHTS: [[[[i8; 1]; 3]; 3]; 1] = [[[[1]; 3]; 3]];
/// static RQS: [Requantizer; 1] = [RQ];
/// let conv: QConv2DGeneral<'_, 1, 3, 3, 1, 1, 1, 0, 0, 0, 0, 2, 2> = QConv2DGeneral {
///     weights: &WEIGHTS,
///     biases: None,
///     input_zero_point: 0,
///     requantizers: &RQS,
/// };
/// let mut input = [[[0i8; 1]; 5]; 5];
/// for (r, row) in input.iter_mut().enumerate() {
///     for (c, pixel) in row.iter_mut().enumerate() {
///         pixel[0] = (r * 5 + c) as i8; // 0..24
///     }
/// }
/// let mut output = [[[0i8; 1]; 1]; 1];
/// conv.forward(&input, &mut output);
/// // Rows 0, 2, 4 and columns 0, 2, 4: 0+2+4 + 10+12+14 + 20+22+24.
/// assert_eq!(output[0][0][0], 108);
/// ```
///
/// Groups that do not divide the input's channels do not compile:
///
/// ```compile_fail
/// # use tinymind::int8::{QConv2DGeneral, Requantizer};
/// # const RQ: Requantizer = Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 };
/// static WEIGHTS: [[[[i8; 2]; 1]; 1]; 2] = [[[[1; 2]]]; 2];
/// static RQS: [Requantizer; 2] = [RQ; 2];
/// // Two groups of two channels: the input needs 4 channels, not 3.
/// let conv: QConv2DGeneral<'_, 2, 1, 1, 2, 1, 1, 0, 0, 0, 0, 1, 1, 2> = QConv2DGeneral {
///     weights: &WEIGHTS, biases: None, input_zero_point: 0, requantizers: &RQS,
/// };
/// let input = [[[0i8; 3]; 2]; 2];
/// let mut output = [[[0i8; 2]; 2]; 2];
/// conv.forward(&input, &mut output);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QConv2DGeneral<
    'a,
    const GC: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize = 1,
    const SW: usize = 1,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
    const DH: usize = 1,
    const DW: usize = 1,
    const G: usize = 1,
> {
    /// `weights[f][kh][kw][gc]`: filter `f`'s taps over its group's `GC`
    /// channels.
    pub weights: &'a [[[[i8; GC]; KW]; KH]; F],
    /// One `i32` bias per filter, or `None`.
    pub biases: Option<&'a [i32; F]>,
    /// The input tensor's zero point, which also fills the padding.
    pub input_zero_point: i8,
    /// `requantizers[f]` rescales filter `f`'s outputs.
    pub requantizers: &'a [Requantizer; F],
}

impl<
    const GC: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
    const DH: usize,
    const DW: usize,
    const G: usize,
> QConv2DGeneral<'_, GC, KH, KW, F, SH, SW, PT, PB, PL, PR, DH, DW, G>
{
    /// One forward pass over an `H` x `W` x `C` input (`C = GC * G`) into an
    /// `OH` x `OW` x `F` output.
    pub fn forward<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; OW]; OH],
    ) {
        const {
            assert!(
                GC > 0
                    && G > 0
                    && F > 0
                    && F % G == 0
                    && product_is(GC, G, C)
                    && dilated_window_fits(H, KH, DH, SH, PT, PB, OH)
                    && dilated_window_fits(W, KW, DW, SW, PL, PR, OW),
                "QConv2DGeneral: the channels, filters and groups do not divide, or the output size does not match the input, dilated kernel, strides and padding"
            );
            assert!(
                weight_sum_fits(&[KH, KW, GC]),
                "QConv2DGeneral: too many weights per filter, the i32 sum could overflow (at most 65,793)"
            )
        };
        let filters_per_group = const { F / G };
        let zp = self.input_zero_point;
        for (oh, out_row) in output.iter_mut().enumerate() {
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                let filters = out_pixel
                    .iter_mut()
                    .zip(self.weights)
                    .zip(self.requantizers);
                for (f, ((out, filter), rq)) in filters.enumerate() {
                    let channel0 = (f / filters_per_group) * GC;
                    let bias = self.biases.map_or(0, |b| b.get(f).copied().unwrap_or(0));
                    let mut acc = 0i32;
                    for (kh, taps) in filter.iter().enumerate() {
                        for (kw, w) in taps.iter().enumerate() {
                            let x = tap(input, oh * SH + kh * DH, ow * SW + kw * DW, PT, PL)
                                .and_then(|pixel| pixel.get(channel0..))
                                .and_then(|group| group.first_chunk::<GC>());
                            if let Some(x) = x {
                                acc = acc.wrapping_add(dot_with_zero_point(x, w, zp));
                            }
                        }
                    }
                    *out = rq.apply(bias.saturating_add(acc));
                }
            }
        }
    }
}

/// A transposed (fractionally strided) quantized 2D convolution, the
/// upsampling layer of decoders and segmentation heads (C++
/// `QConvTranspose2D`, TFLite's TRANSPOSE_CONV, ONNX's ConvTranspose).
///
/// Input pixel (`iy`, `ix`) reaches output pixel (`iy * SH - PT + ky`, `ix *
/// SW - PL + kx`) through tap (`ky`, `kx`); taps that land outside the
/// output are dropped. Weights are `weights[f][ky][kx][c]` (OHWI, TFLite's
/// layout), one requantizer per filter. The output's size is the caller's,
/// any `OH` by `OW`, as TFLite takes it from an operand and ONNX from its
/// padding and `output_padding`.
///
/// TFLite Micro scatters every input pixel into an `i32` buffer of the whole
/// output; this layer gathers instead: each output sums, over the taps whose
/// source falls on an input pixel, one dot product of the `C` channels. The
/// sums are the same, so the results are TFLite's, with no scratch buffer.
///
/// ```
/// use tinymind::int8::{QConvTranspose2D, Requantizer};
///
/// // A 2x2 kernel at stride 2 doubles a 2x2 map to 4x4: each input pixel
/// // fills its own 2x2 block, scaled by the tap.
/// const RQ: Requantizer = Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 };
/// static WEIGHTS: [[[[i8; 1]; 2]; 2]; 1] = [[[[1], [2]], [[3], [4]]]];
/// static RQS: [Requantizer; 1] = [RQ];
/// let up: QConvTranspose2D<'_, 1, 2, 2, 1, 2, 2> = QConvTranspose2D {
///     weights: &WEIGHTS,
///     biases: None,
///     input_zero_point: 0,
///     requantizers: &RQS,
/// };
/// let input = [[[1i8], [10]], [[-1], [0]]];
/// let mut output = [[[0i8; 1]; 4]; 4];
/// up.forward(&input, &mut output);
/// assert_eq!(output[0], [[1], [2], [10], [20]]);
/// assert_eq!(output[3], [[-3], [-4], [0], [0]]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QConvTranspose2D<
    'a,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize = 1,
    const SW: usize = 1,
    const PT: usize = 0,
    const PL: usize = 0,
> {
    /// `weights[f][ky][kx][c]`.
    pub weights: &'a [[[[i8; C]; KW]; KH]; F],
    /// One `i32` bias per filter, or `None`.
    pub biases: Option<&'a [i32; F]>,
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// `requantizers[f]` rescales filter `f`'s outputs.
    pub requantizers: &'a [Requantizer; F],
}

/// The input index a tap at `kernel` reaches output position `out` from, at
/// `stride` with `pad` leading padding, if there is one below `size`.
#[inline]
fn source(out: usize, pad: usize, kernel: usize, stride: usize, size: usize) -> Option<usize> {
    let d = (out + pad).checked_sub(kernel)?;
    if d.checked_rem(stride)? != 0 {
        return None;
    }
    let i = d.checked_div(stride)?;
    (i < size).then_some(i)
}

impl<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PL: usize,
> QConvTranspose2D<'_, C, KH, KW, F, SH, SW, PT, PL>
{
    /// One forward pass over an `H` x `W` x `C` input into an `OH` x `OW` x
    /// `F` output. Every size and both strides must be above zero (a compile
    /// error otherwise).
    pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; OW]; OH],
    ) {
        const {
            assert!(
                SH > 0 && SW > 0 && H > 0 && W > 0 && C > 0 && F > 0 && OH > 0 && OW > 0,
                "QConvTranspose2D: every size and both strides must be above zero"
            );
            assert!(
                weight_sum_fits(&[KH.div_ceil(SH), KW.div_ceil(SW), C]),
                "QConvTranspose2D: too many weights per filter, the i32 sum could overflow (at most 65,793)"
            )
        };
        let zp = self.input_zero_point;
        for (oy, out_row) in output.iter_mut().enumerate() {
            for (ox, out_pixel) in out_row.iter_mut().enumerate() {
                let filters = out_pixel
                    .iter_mut()
                    .zip(self.weights)
                    .zip(self.requantizers);
                for (f, ((out, filter), rq)) in filters.enumerate() {
                    let bias = self.biases.map_or(0, |b| b.get(f).copied().unwrap_or(0));
                    let mut acc = 0i32;
                    for (ky, taps) in filter.iter().enumerate() {
                        let Some(row) = source(oy, PT, ky, SH, H).and_then(|iy| input.get(iy))
                        else {
                            continue;
                        };
                        for (kx, w) in taps.iter().enumerate() {
                            if let Some(x) = source(ox, PL, kx, SW, W).and_then(|ix| row.get(ix)) {
                                acc = acc.wrapping_add(dot_with_zero_point(x, w, zp));
                            }
                        }
                    }
                    *out = rq.apply(bias.saturating_add(acc));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{QConv2DPerChannel, QDepthwiseConv2D};
    use super::*;

    struct Lcg(u32);

    impl Lcg {
        fn i8(&mut self) -> i8 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 24) as u8 as i8
        }
        fn fill<const N: usize>(&mut self) -> [i8; N] {
            core::array::from_fn(|_| self.i8())
        }
    }

    fn rq(i: usize) -> Requantizer {
        Requantizer {
            multiplier: (1 << 30) + (i as i32) * 12_345,
            shift: 7 + (i % 3) as i32,
            zero_point: (i as i8).wrapping_mul(7),
            qmin: -128,
            qmax: 127,
        }
    }

    /// Undilated with one group, the general layer is `QConv2DPerChannel`.
    #[test]
    fn one_group_equals_per_channel() {
        let rng = &mut Lcg(3);
        let weights: [[[[i8; 3]; 3]; 3]; 4] = core::array::from_fn(|_| {
            core::array::from_fn(|_| core::array::from_fn(|_| rng.fill()))
        });
        let biases: [i32; 4] = [100, -2000, 0, 77_777];
        let rqs: [Requantizer; 4] = core::array::from_fn(rq);
        let input: [[[i8; 3]; 6]; 5] =
            core::array::from_fn(|_| core::array::from_fn(|_| rng.fill()));
        let general: QConv2DGeneral<'_, 3, 3, 3, 4, 2, 1, 1, 0, 0, 1> = QConv2DGeneral {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: -5,
            requantizers: &rqs,
        };
        let plain: QConv2DPerChannel<'_, 3, 3, 3, 4, 2, 1, 1, 0, 0, 1> = QConv2DPerChannel {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: -5,
            requantizers: &rqs,
        };
        let (mut a, mut b) = ([[[0i8; 4]; 5]; 2], [[[0i8; 4]; 5]; 2]);
        general.forward(&input, &mut a);
        plain.forward(&input, &mut b);
        assert_eq!(a, b);
    }

    /// One filter per channel in `C` groups is `QDepthwiseConv2D`.
    #[test]
    fn channel_groups_equal_depthwise() {
        let rng = &mut Lcg(9);
        let taps: [[[i8; 3]; 3]; 5] =
            core::array::from_fn(|_| core::array::from_fn(|_| rng.fill()));
        let general_weights: [[[[i8; 1]; 3]; 3]; 5] = core::array::from_fn(|c| {
            core::array::from_fn(|kh| core::array::from_fn(|kw| [taps[c][kh][kw]]))
        });
        let rqs: [Requantizer; 5] = core::array::from_fn(rq);
        let input: [[[i8; 5]; 7]; 6] =
            core::array::from_fn(|_| core::array::from_fn(|_| rng.fill()));
        let general: QConv2DGeneral<'_, 1, 3, 3, 5, 1, 2, 1, 1, 1, 1, 1, 1, 5> = QConv2DGeneral {
            weights: &general_weights,
            biases: None,
            input_zero_point: 12,
            requantizers: &rqs,
        };
        let depthwise: QDepthwiseConv2D<'_, 5, 3, 3, 1, 2, 1, 1, 1, 1> = QDepthwiseConv2D {
            weights: &taps,
            biases: None,
            input_zero_point: 12,
            requantizers: &rqs,
        };
        let (mut a, mut b) = ([[[0i8; 5]; 4]; 6], [[[0i8; 5]; 4]; 6]);
        general.forward(&input, &mut a);
        depthwise.forward(&input, &mut b);
        assert_eq!(a, b);
    }

    /// The gathered transposed convolution equals TFLite Micro's scatter into
    /// an `i32` buffer of the whole output, written out directly.
    #[test]
    fn transpose_gathers_what_tflite_scatters() {
        const H: usize = 3;
        const W: usize = 4;
        const C: usize = 2;
        const F: usize = 3;
        const OH: usize = 8;
        const OW: usize = 9;
        let rng = &mut Lcg(17);
        let weights: [[[[i8; C]; 3]; 4]; F] = core::array::from_fn(|_| {
            core::array::from_fn(|_| core::array::from_fn(|_| rng.fill()))
        });
        let biases = [5i32, -600, 1234];
        let rqs: [Requantizer; F] = core::array::from_fn(rq);
        let input: [[[i8; C]; W]; H] =
            core::array::from_fn(|_| core::array::from_fn(|_| rng.fill()));
        let zp = -3i8;
        let layer: QConvTranspose2D<'_, C, 4, 3, F, 3, 2, 2, 1> = QConvTranspose2D {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: zp,
            requantizers: &rqs,
        };
        let mut gathered = [[[0i8; F]; OW]; OH];
        layer.forward(&input, &mut gathered);
        // Scatter: every input pixel into every output it reaches.
        let mut acc = [[[0i32; F]; OW]; OH];
        for (iy, row) in input.iter().enumerate() {
            for (ix, pixel) in row.iter().enumerate() {
                for (f, filter) in weights.iter().enumerate() {
                    for (ky, taps) in filter.iter().enumerate() {
                        for (kx, w) in taps.iter().enumerate() {
                            let oy = (iy * 3 + ky) as isize - 2;
                            let ox = (ix * 2 + kx) as isize - 1;
                            if (0..OH as isize).contains(&oy) && (0..OW as isize).contains(&ox) {
                                let dot: i32 = pixel
                                    .iter()
                                    .zip(w)
                                    .map(|(&x, &w)| i32::from(w) * (i32::from(x) - i32::from(zp)))
                                    .sum();
                                acc[oy as usize][ox as usize][f] += dot;
                            }
                        }
                    }
                }
            }
        }
        for (oy, row) in acc.iter().enumerate() {
            for (ox, pixel) in row.iter().enumerate() {
                for (f, &a) in pixel.iter().enumerate() {
                    assert_eq!(
                        gathered[oy][ox][f],
                        rqs[f].apply(biases[f] + a),
                        "({oy}, {ox}, {f})"
                    );
                }
            }
        }
    }
}
