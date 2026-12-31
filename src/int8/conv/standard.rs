//! The convolution over all channels.

use super::pointwise::dot2;
use crate::int8::conv::{Window, bias_of, folded_bias, prepared, tap, window_fits};
use crate::int8::{
    Requantizer, bias_never_overflows, dot_with_zero_point, held_total, weight_sum_fits,
};
use core::hint::black_box;

// The bodies of `QConv2D` and `QConv2DPerChannel` (`conv2d_gather`,
// `conv2d_band`) take `rqs` yielding filter `f`'s requantizer as its `f`-th
// item (the per-tensor layer repeats one). Both compute `acc = bias + sum
// over the window of w * (x - zero_point)`; a padded tap holds the zero
// point, as TFLite pads, so it adds nothing. tinymind (C++) gathers patches,
// tiles rows and pairs filters for speed; those add the same products, and
// `i32` sums wrap the same in any order.

/// The convolution for layers with fewer than [`BAND_MIN_CHANNELS`] input
/// channels (a stem over one channel): per output pixel the window is gathered once
/// into `win`, the padding filled with the zero point, so every filter runs a
/// plain multiply-accumulate against it with the zero point folded into its
/// bias (a padded tap then adds `w * zp - w * zp = 0`).
/// Filters run in pairs, so each window value loaded serves two. Same `i32`
/// sums modulo 2^32.
#[allow(clippy::too_many_arguments)]
fn conv2d_gather<
    'r,
    const H: usize,
    const W: usize,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const OH: usize,
    const OW: usize,
>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; OW]; OH],
    weights: &[[[[i8; C]; KW]; KH]; F],
    biases: Option<&[i32; F]>,
    zero_point: i8,
    rqs: impl Iterator<Item = &'r Requantizer> + Clone,
    window: Window,
) {
    let folded: [i32; F] = core::array::from_fn(|f| {
        let taps = weights
            .get(f)
            .into_iter()
            .flatten()
            .flatten()
            .flatten()
            .copied();
        folded_bias(bias_of(biases, f), zero_point, taps)
    });
    let requantize = |f: usize, acc: i32| rqs.clone().nth(f).map_or(0, |rq| rq.apply(acc));
    let mut win = [[[zero_point; C]; KW]; KH];
    for (oh, out_row) in output.iter_mut().enumerate() {
        let top = oh * window.stride_h;
        for (ow, out_pixel) in out_row.iter_mut().enumerate() {
            let left = ow * window.stride_w;
            for (kh, win_row) in win.iter_mut().enumerate() {
                for (kw, taps) in win_row.iter_mut().enumerate() {
                    *taps = *tap(input, top + kh, left + kw, window.pad_top, window.pad_left)
                        .unwrap_or(&[zero_point; C]);
                }
            }
            let x = win.as_flattened().as_flattened();
            let mut f = 0;
            while f + 1 < F {
                if let (Some(w0), Some(w1)) = (weights.get(f), weights.get(f + 1)) {
                    let (a0, a1) = dot2(
                        x,
                        w0.as_flattened().as_flattened(),
                        w1.as_flattened().as_flattened(),
                    );
                    let b0 = folded.get(f).copied().unwrap_or(0);
                    let b1 = folded.get(f + 1).copied().unwrap_or(0);
                    if let Some(out) = out_pixel.get_mut(f) {
                        *out = requantize(f, b0.wrapping_add(a0));
                    }
                    if let Some(out) = out_pixel.get_mut(f + 1) {
                        *out = requantize(f + 1, b1.wrapping_add(a1));
                    }
                }
                f += 2;
            }
            if let (Some(wf), Some(out), Some(&b)) =
                (weights.get(f), out_pixel.get_mut(f), folded.get(f))
            {
                let wf = wf.as_flattened().as_flattened();
                let (a, _) = dot2(x, wf, wf);
                *out = requantize(f, b.wrapping_add(a));
            }
        }
    }
    // Checked after the loops, once per filter: one more instruction per output
    // there kept LLVM from unrolling a constant layer (the int4 digits model
    // took 13% longer on a Cortex-M7).
    for (f, (filter, rq)) in weights.iter().zip(rqs).enumerate() {
        let bias = bias_of(biases, f);
        if !bias_never_overflows(bias, KH * KW * C) {
            conv2d_large_bias(input, output, f, filter, bias, zero_point, rq, window);
        }
    }
}

/// Filter `f`'s outputs again, tap by tap, for a bias that can take a sum out
/// of `i32`: the output is held at the end of the range on its side. Rare, so
/// kept out of line and cold.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn conv2d_large_bias<
    const H: usize,
    const W: usize,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const OH: usize,
    const OW: usize,
>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; OW]; OH],
    f: usize,
    filter: &[[[i8; C]; KW]; KH],
    bias: i32,
    zero_point: i8,
    rq: &Requantizer,
    window: Window,
) {
    for (oh, out_row) in output.iter_mut().enumerate() {
        for (ow, out_pixel) in out_row.iter_mut().enumerate() {
            let (top, left) = (oh * window.stride_h, ow * window.stride_w);
            let mut sum = 0i32;
            for (kh, taps) in filter.iter().enumerate() {
                for (kw, w) in taps.iter().enumerate() {
                    if let Some(x) =
                        tap(input, top + kh, left + kw, window.pad_top, window.pad_left)
                    {
                        sum = sum.wrapping_add(dot_with_zero_point(x, w, zero_point));
                    }
                }
            }
            if let Some(out) = out_pixel.get_mut(f) {
                *out = rq.apply(bias.saturating_add(sum));
            }
        }
    }
}

/// Input channels from which [`QConv2D`] and [`QConv2DPerChannel`] take
/// [`conv2d_band`]. With fewer (a stem over one or a few channels) the window
/// is too short to pair, and reading each window once for all filters wins.
const BAND_MIN_CHANNELS: usize = 2;

/// `acc + sum x[i] * w[i]` over the shorter of the two rows, wrapping. Written
/// as pairs of products added to one accumulator: on Cortex-M cores with the
/// DSP extension (M4, M7, M33), LLVM's Arm parallel-DSP pass turns each pair
/// of adjacent `i16` products into one `SMLAD`, whose sum wraps like
/// `wrapping_add`.
#[inline(always)]
fn dot16(mut acc: i32, x: &[i16], w: &[i16]) -> i32 {
    let n = x.len().min(w.len());
    let mut i = 0;
    while i + 1 < n && i + 1 < x.len() && i + 1 < w.len() {
        let p0 = i32::from(x[i]) * i32::from(w[i]);
        let p1 = i32::from(x[i + 1]) * i32::from(w[i + 1]);
        acc = acc.wrapping_add(p0).wrapping_add(p1);
        i += 2;
    }
    if let (Some(&x), Some(&w)) = (x.get(i), w.get(i)) {
        if i < n {
            acc = acc.wrapping_add(i32::from(x) * i32::from(w));
        }
    }
    acc
}

/// Products per pass of [`dot16_blocks`].
const BLOCK: usize = 8;

/// Whether windows run in [`dot16_blocks`]: everywhere but on ARMv6-M, which has
/// no `SMLAD`. It is told apart by its lack of 32-bit atomic instructions, the
/// closest sign stable Rust's `cfg` offers. `--cfg tinymind_armv6m_paths` selects
/// the ARMv6-M form on any target, so the differential fuzzer can check it on the
/// host (see `lib.rs`), and `--cfg tinymind_unrolled_rows` selects it for builds
/// that raise LLVM's load limit (`-C
/// llvm-args=-arm-parallel-dsp-load-limit=512`), where whole rows pair better.
const BLOCKS: bool = cfg!(all(
    target_has_atomic = "32",
    not(tinymind_armv6m_paths),
    not(tinymind_unrolled_rows)
));

/// [`dot16`] of two rows of the same length, eight products at a time, the most
/// that LLVM's parallel-DSP pass pairs in one basic block (16 loads). LLVM
/// unrolls the loop, whose length it knows, and would merge the passes into one
/// block; `blocks`, that length hidden by the caller, keeps a branch between
/// them, and the empty `black_box` (no instruction) keeps LLVM from moving code
/// across. A plain index, because at `opt-level = "z"` the iterator adaptors'
/// `next` stays a call per pass.
#[inline(always)]
fn dot16_blocks(mut acc: i32, x: &[i16], w: &[i16], blocks: usize) -> i32 {
    let p = |x: i16, w: i16| i32::from(x) * i32::from(w);
    let whole = (x.len() / BLOCK).min(w.len() / BLOCK);
    let mut b = 0;
    while b < whole && b < blocks {
        let at = b * BLOCK..b * BLOCK + BLOCK;
        let (Some(&[x0, x1, x2, x3, x4, x5, x6, x7]), Some(&[w0, w1, w2, w3, w4, w5, w6, w7])) =
            (x.get(at.clone()), w.get(at))
        else {
            break;
        };
        acc = acc.wrapping_add(p(x0, w0)).wrapping_add(p(x1, w1));
        acc = acc.wrapping_add(p(x2, w2)).wrapping_add(p(x3, w3));
        acc = acc.wrapping_add(p(x4, w4)).wrapping_add(p(x5, w5));
        acc = acc.wrapping_add(p(x6, w6)).wrapping_add(p(x7, w7));
        b += 1;
        black_box(());
    }
    let (x8, w8) = (x.chunks_exact(BLOCK), w.chunks_exact(BLOCK));
    dot16(acc, x8.remainder(), w8.remainder())
}

/// The convolution for layers with several input channels, in 16 bits: per output
/// row, the `KH` input rows it reads are widened once into `band` as `x -
/// zero_point` (`i16`), and per filter its weights into `wide`; each window
/// inside the input is then `KH` dot products over contiguous `KW * C`
/// elements ([`dot16`], [`dot16_blocks`]). Windows reaching into the padding add
/// only the taps inside the input.
/// Widening costs one pass over the rows and over the weights per output row,
/// small against the `OW * KH * KW * C` products per filter; the scratch is
/// `2 * KH * (W + KW) * C` bytes of stack. Same `i32` sums modulo 2^32.
#[allow(clippy::too_many_arguments)]
fn conv2d_band<
    'r,
    const H: usize,
    const W: usize,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const OH: usize,
    const OW: usize,
>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; OW]; OH],
    weights: &[[[[i8; C]; KW]; KH]; F],
    biases: Option<&[i32; F]>,
    zero_point: i8,
    rqs: impl Iterator<Item = &'r Requantizer> + Clone,
    window: Window,
) {
    let mut band = [[[0i16; C]; W]; KH];
    let mut valid = [false; KH];
    let mut wide = [[[0i16; C]; KW]; KH];
    let zp = i16::from(zero_point);
    let blocks = black_box(KW * C / BLOCK);
    for (oh, out_row) in output.iter_mut().enumerate() {
        let top = oh * window.stride_h;
        for (kh, (band_row, ok)) in band.iter_mut().zip(valid.iter_mut()).enumerate() {
            let row = (top + kh)
                .checked_sub(window.pad_top)
                .and_then(|r| input.get(r));
            *ok = row.is_some();
            if let Some(row) = row {
                for (b, &x) in band_row
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(row.as_flattened())
                {
                    *b = i16::from(x) - zp;
                }
            }
        }
        for (f, (filter, rq)) in weights.iter().zip(rqs.clone()).enumerate() {
            for (wide_row, filter_row) in wide.iter_mut().zip(filter) {
                for (w16, &w) in wide_row
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(filter_row.as_flattened())
                {
                    *w16 = i16::from(w);
                }
            }
            let rows = BandRows {
                band: &band,
                valid: &valid,
                wide: &wide,
                blocks,
                bias: bias_of(biases, f),
                window,
            };
            match prepared(rq, rows.bias, KH * KW * C) {
                Some(fast) => rows.run(out_row, f, |acc| fast.apply(acc)),
                None => rows.run_general(out_row, f, rq),
            }
        }
    }
}

/// One output row of one filter in [`conv2d_band`].
struct BandRows<'t, const W: usize, const C: usize, const KH: usize, const KW: usize> {
    band: &'t [[[i16; C]; W]; KH],
    valid: &'t [bool; KH],
    wide: &'t [[[i16; C]; KW]; KH],
    /// `KW * C / BLOCK`, hidden from LLVM (see [`dot16_blocks`]).
    blocks: usize,
    bias: i32,
    window: Window,
}

impl<const W: usize, const C: usize, const KH: usize, const KW: usize> BandRows<'_, W, C, KH, KW> {
    /// The row for a requantizer without a prepared form, out of line and
    /// tap by tap (the same sums as `run`, in less code): rare, so small.
    #[cold]
    #[inline(never)]
    fn run_general<const F: usize, const OW: usize>(
        &self,
        out_row: &mut [[i8; F]; OW],
        f: usize,
        rq: &Requantizer,
    ) {
        for (ow, pixel) in out_row.iter_mut().enumerate() {
            let acc = self.edge(ow * self.window.stride_w);
            if let Some(out) = pixel.get_mut(f) {
                *out = rq.apply(held_total(acc, self.bias));
            }
        }
    }

    /// `bias + sum over the window` from column `c0`, for windows inside the
    /// input's columns.
    #[inline(always)]
    fn interior(&self, c0: usize) -> i32 {
        let mut acc = self.bias;
        for ((band_row, &ok), wide_row) in self.band.iter().zip(self.valid).zip(self.wide) {
            if let (true, Some(xs)) = (ok, band_row.get(c0..c0 + KW)) {
                acc = dot16(acc, xs.as_flattened(), wide_row.as_flattened());
            }
        }
        acc
    }

    /// [`interior`](Self::interior) with [`dot16_blocks`]. Out of line, which
    /// leaves it the registers.
    #[inline(never)]
    fn interior_blocks(&self, c0: usize) -> i32 {
        let mut acc = self.bias;
        for ((band_row, &ok), wide_row) in self.band.iter().zip(self.valid).zip(self.wide) {
            if let (true, Some(xs)) = (ok, band_row.get(c0..c0 + KW)) {
                let (xs, ws) = (xs.as_flattened(), wide_row.as_flattened());
                acc = dot16_blocks(acc, xs, ws, self.blocks);
            }
        }
        acc
    }

    /// [`edge`](Self::edge) with [`dot16_blocks`] over the columns inside the
    /// input: `columns` of them, the window's first `skip` lying in the padding.
    /// A function of its own, as with one for both kinds of window the
    /// interior ones, the most, are slower.
    #[inline(never)]
    fn edge_blocks(&self, left: usize) -> i32 {
        let first = left.saturating_sub(self.window.pad_left);
        let skip = self.window.pad_left.saturating_sub(left);
        let columns = KW.saturating_sub(skip).min(W.saturating_sub(first));
        let mut acc = self.bias;
        for ((band_row, &ok), wide_row) in self.band.iter().zip(self.valid).zip(self.wide) {
            if let (true, Some(xs), Some(ws)) = (
                ok,
                band_row.get(first..first + columns),
                wide_row.get(skip..skip + columns),
            ) {
                acc = dot16_blocks(acc, xs.as_flattened(), ws.as_flattened(), self.blocks);
            }
        }
        acc
    }

    /// `bias + sum over the window` at padded column `left`, tap by tap: for
    /// windows reaching into the padding.
    #[inline(always)]
    fn edge(&self, left: usize) -> i32 {
        let mut acc = self.bias;
        for ((band_row, &ok), wide_row) in self.band.iter().zip(self.valid).zip(self.wide) {
            if !ok {
                continue;
            }
            for (kw, taps) in wide_row.iter().enumerate() {
                let x = (left + kw)
                    .checked_sub(self.window.pad_left)
                    .and_then(|c| band_row.get(c));
                if let Some(x) = x {
                    acc = dot16(acc, x, taps);
                }
            }
        }
        acc
    }

    #[inline(always)]
    fn run<const F: usize, const OW: usize>(
        &self,
        out_row: &mut [[i8; F]; OW],
        f: usize,
        requantize: impl Fn(i32) -> i8,
    ) {
        let pad_left = self.window.pad_left;
        for (ow, pixel) in out_row.iter_mut().enumerate() {
            let left = ow * self.window.stride_w;
            let interior = left
                .checked_sub(pad_left)
                .and_then(|c| self.band[0].get(c..c + KW).map(|_| c));
            let acc = match interior {
                Some(c0) if BLOCKS && KW * C >= BLOCK => self.interior_blocks(c0),
                None if BLOCKS && KW * C >= BLOCK => self.edge_blocks(left),
                Some(c0) => self.interior(c0),
                None => self.edge(left),
            };
            if let Some(out) = pixel.get_mut(f) {
                *out = requantize(acc);
            }
        }
    }
}

/// The forward pass of [`QConv2D`] and [`QConv2DPerChannel`]. `rqs` gives each filter's
/// requantizer. Inlined, so that a layer known at compile time stays known here.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn conv2d<
    'r,
    const H: usize,
    const W: usize,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const OH: usize,
    const OW: usize,
>(
    input: &[[[i8; C]; W]; H],
    output: &mut [[[i8; F]; OW]; OH],
    weights: &[[[[i8; C]; KW]; KH]; F],
    biases: Option<&[i32; F]>,
    zero_point: i8,
    rqs: impl Iterator<Item = &'r Requantizer> + Clone,
    window: Window,
) {
    if C >= BAND_MIN_CHANNELS {
        conv2d_band(input, output, weights, biases, zero_point, rqs, window);
    } else {
        conv2d_gather(input, output, weights, biases, zero_point, rqs, window);
    }
}

/// A quantized 2D convolution with one requantizer for the whole output (C++
/// `QConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT,
/// PB, PL, PR>`).
///
/// `C` input channels, a `KH` x `KW` kernel, `F` filters, strides `SH` and
/// `SW` (default 1) and padding `PT`, `PB`, `PL`, `PR` rows and columns
/// (default 0, VALID). Weights are `weights[filter][row][column][channel]`
/// (OHWI, as TFLite stores them), symmetric int8; biases are in the
/// accumulator's scale. The layer borrows them, so they can live in flash.
///
/// ```
/// use tinymind::int8::{QConv2D, Requantizer};
///
/// // Two 2x2 filters over a 3x3 single-channel input: a 2x2x2 output.
/// static WEIGHTS: [[[[i8; 1]; 2]; 2]; 2] = [[[[1], [1]], [[1], [1]]], [[[1], [0]], [[0], [-1]]]];
/// let conv: QConv2D<'_, 1, 2, 2, 2> = QConv2D {
///     weights: &WEIGHTS,
///     biases: None,
///     input_zero_point: 0,
///     requantizer: Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 },
/// };
/// let input = [[[1], [2], [3]], [[4], [5], [6]], [[7], [8], [9]]];
/// let mut output = [[[0i8; 2]; 2]; 2];
/// conv.forward(&input, &mut output);
/// // The sum of each window, and its top-left minus bottom-right.
/// assert_eq!(output, [[[12, -4], [16, -4]], [[24, -4], [28, -4]]]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QConv2D<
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
    /// `weights[f][kh][kw][c]`.
    pub weights: &'a [[[[i8; C]; KW]; KH]; F],
    /// One `i32` bias per filter, or `None`.
    pub biases: Option<&'a [i32; F]>,
    /// The input tensor's zero point, which also fills the padding.
    pub input_zero_point: i8,
    /// Rescales every accumulator to the output tensor's grid.
    pub requantizer: Requantizer,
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
> QConv2D<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR>
{
    /// One forward pass over an `H` x `W` x `C` input into an `OH` x `OW` x
    /// `F` output. `OH` and `OW` must be what the kernel, strides and padding
    /// produce (a compile error otherwise).
    pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0
                    && F > 0
                    && window_fits(H, KH, SH, PT, PB, OH)
                    && window_fits(W, KW, SW, PL, PR, OW),
                "QConv2D: the output size does not match the input, kernel, strides and padding, or the layer is invalid"
            );
            assert!(
                weight_sum_fits(&[KH, KW, C]),
                "QConv2D: too many weights per filter, the i32 sum could overflow (at most 65,793)"
            )
        };
        let window = Window {
            stride_h: SH,
            stride_w: SW,
            pad_top: PT,
            pad_left: PL,
            padded: PT + PB + PL + PR != 0,
        };
        let rqs = core::iter::repeat(&self.requantizer);
        let (weights, biases) = (self.weights, self.biases);
        conv2d(
            input,
            output,
            weights,
            biases,
            self.input_zero_point,
            rqs,
            window,
        );
    }
}

/// [`QConv2D`] with one requantizer per filter, the per-channel weight quantization TFLite
/// applies to convolutions.
#[derive(Clone, Copy, Debug)]
pub struct QConv2DPerChannel<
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
    /// `weights[f][kh][kw][c]`.
    pub weights: &'a [[[[i8; C]; KW]; KH]; F],
    /// One `i32` bias per filter, or `None`.
    pub biases: Option<&'a [i32; F]>,
    /// The input tensor's zero point, which also fills the padding.
    pub input_zero_point: i8,
    /// `requantizers[f]` rescales filter `f`'s outputs.
    pub requantizers: &'a [Requantizer; F],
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
> QConv2DPerChannel<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR>
{
    /// One forward pass; see [`QConv2D::forward`].
    pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0
                    && F > 0
                    && window_fits(H, KH, SH, PT, PB, OH)
                    && window_fits(W, KW, SW, PL, PR, OW),
                "QConv2DPerChannel: the output size does not match the input, kernel, strides and padding, or the layer is invalid"
            );
            assert!(
                weight_sum_fits(&[KH, KW, C]),
                "QConv2DPerChannel: too many weights per filter, the i32 sum could overflow (at most 65,793)"
            )
        };
        let window = Window {
            stride_h: SH,
            stride_w: SW,
            pad_top: PT,
            pad_left: PL,
            padded: PT + PB + PL + PR != 0,
        };
        let rqs = self.requantizers.iter();
        let (weights, biases) = (self.weights, self.biases);
        conv2d(
            input,
            output,
            weights,
            biases,
            self.input_zero_point,
            rqs,
            window,
        );
    }
}
