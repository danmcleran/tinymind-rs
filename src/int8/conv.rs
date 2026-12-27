//! Int8 convolutions over NHWC tensors, ported from tinymind (C++)
//! `cpp/qconv2d.hpp`, `cpp/qdepthwiseconv2d.hpp` and `cpp/qpointwiseconv2d.hpp`.
//! Re-exported from [`int8`](super); the conventions are in its module docs.

use core::hint::black_box;

use super::{
    FastRequantizer, Requantizer, bias_never_overflows, dot_with_zero_point, held_total,
    weight_sum_fits,
};

/// Whether `out` is the size a window of `kernel` at `stride` produces over
/// `input` padded by `before` and `after`, `(input + before + after - kernel)
/// / stride + 1`, on a valid layer: stride and kernel above zero, kernel no
/// larger than the padded input. Every layer checks it at compile time.
pub(crate) const fn window_fits(
    input: usize,
    kernel: usize,
    stride: usize,
    before: usize,
    after: usize,
    out: usize,
) -> bool {
    let Some(padded) = input.checked_add(before) else {
        return false;
    };
    let Some(padded) = padded.checked_add(after) else {
        return false;
    };
    stride > 0 && kernel > 0 && padded >= kernel && (padded - kernel) / stride + 1 == out
}

/// The input element at padded position (`row`, `column`), or `None` in the
/// padding.
#[inline]
pub(crate) fn tap<T, const W: usize, const H: usize>(
    input: &[[T; W]; H],
    row: usize,
    column: usize,
    pad_top: usize,
    pad_left: usize,
) -> Option<&T> {
    let r = row.checked_sub(pad_top)?;
    let c = column.checked_sub(pad_left)?;
    input.get(r)?.get(c)
}

/// `biases[i]`, or 0 without biases.
#[inline]
fn bias_of<const N: usize>(biases: Option<&[i32; N]>, i: usize) -> i32 {
    biases.map_or(0, |b| b.get(i).copied().unwrap_or(0))
}

/// The prepared requantizer of a filter whose output sums always fit an `i32`;
/// `None` sends the filter to its general form, which holds a sum that a very
/// large bias takes out of range ([`held_total`]).
#[inline]
fn prepared(rq: &Requantizer, bias: i32, products: usize) -> Option<FastRequantizer> {
    FastRequantizer::new(rq).filter(|_| bias_never_overflows(bias, products))
}

/// A window's strides and its padding before the first row and column.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    pub(crate) stride_h: usize,
    pub(crate) stride_w: usize,
    pub(crate) pad_top: usize,
    pub(crate) pad_left: usize,
    /// Any padding at all. Without it every window lies inside the input, so
    /// a layer needs no code for windows that reach into the padding.
    pub(crate) padded: bool,
}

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
        if C >= BAND_MIN_CHANNELS {
            conv2d_band(
                input,
                output,
                self.weights,
                self.biases,
                self.input_zero_point,
                rqs,
                window,
            );
        } else {
            conv2d_gather(
                input,
                output,
                self.weights,
                self.biases,
                self.input_zero_point,
                rqs,
                window,
            );
        }
    }
}

/// [`QConv2D`] with one requantizer per filter, the per-channel weight
/// quantization TFLite applies to convolutions (C++ `QConv2DPerChannel`).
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
        if C >= BAND_MIN_CHANNELS {
            conv2d_band(
                input,
                output,
                self.weights,
                self.biases,
                self.input_zero_point,
                rqs,
                window,
            );
        } else {
            conv2d_gather(
                input,
                output,
                self.weights,
                self.biases,
                self.input_zero_point,
                rqs,
                window,
            );
        }
    }
}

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

/// `sum w * x` in `i32`, wrapping. With the zero point folded into the bias
/// (see [`folded_bias`]) this is the whole per-output dot product.
#[inline]
fn dot<const N: usize>(x: &[i8; N], w: &[i8; N]) -> i32 {
    x.iter().zip(w).fold(0i32, |acc, (&x, &w)| {
        acc.wrapping_add(i32::from(w) * i32::from(x))
    })
}

/// `bias - zero_point * sum w`: since `sum w * (x - zp) == sum w * x - zp *
/// sum w`, a filter whose taps all read the input (no padding) can run a plain
/// multiply-accumulate. `i32` arithmetic wraps, so the two forms are equal
/// modulo 2^32, as the C++'s are.
#[inline]
fn folded_bias(bias: i32, zero_point: i8, weights: impl IntoIterator<Item = i8>) -> i32 {
    let sum = weights
        .into_iter()
        .fold(0i32, |s, w| s.wrapping_add(i32::from(w)));
    bias.wrapping_sub(i32::from(zero_point).wrapping_mul(sum))
}

/// The body of [`QPointwiseConv2D`] and [`QPointwiseConv2DPerChannel`]: a
/// dense layer applied to every pixel. Filter by filter, as the C++ runs it:
/// each filter's weights, folded bias and requantizer stay in registers or on
/// the stack across the pixels.
fn pointwise<'r, const H: usize, const W: usize, const C: usize, const F: usize>(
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
/// too large for the sum's headroom: rare, so kept out of line and cold (see [`DepthwiseChannel::run_general`]).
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
fn dot2(x: &[i8], w0: &[i8], w1: &[i8]) -> (i32, i32) {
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
/// [`QDensePerChannel`](super::QDensePerChannel).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::int8::QDensePerChannel;

    /// xorshift64*: the test's own deterministic draws.
    struct Draws(u64);

    impl Draws {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn i8(&mut self) -> i8 {
            (self.next() >> 56) as u8 as i8
        }
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() >> 1) as i64 % (hi - lo + 1)
        }
    }

    /// A pointwise layer on one pixel computes what the dense layer does on
    /// that pixel's channels (the C++'s pointwise layer, which the dense one
    /// ports): the widened four-filter path from 32 channels on included,
    /// with remainders of every length.
    fn one_pixel_equals_dense<const C: usize, const F: usize>(seed: u64) {
        let mut d = Draws(seed);
        for trial in 0..64 {
            let weights: [[i8; C]; F] = core::array::from_fn(|_| core::array::from_fn(|_| d.i8()));
            let biases: [i32; F] = core::array::from_fn(|_| d.range(-40_000, 40_000) as i32);
            let rqs: [Requantizer; F] = core::array::from_fn(|_| Requantizer {
                multiplier: d.range(1 << 30, (1 << 31) - 1) as i32,
                shift: d.range(-2, 14) as i32,
                zero_point: d.i8(),
                qmin: d.range(-128, 0) as i8,
                qmax: d.range(0, 127) as i8,
            });
            let zero_point = d.i8();
            let input: [i8; C] = core::array::from_fn(|_| d.i8());
            let with_bias = trial % 3 != 0;
            let dense = QDensePerChannel {
                weights: &weights,
                biases: with_bias.then_some(&biases),
                input_zero_point: zero_point,
                requantizers: &rqs,
            };
            let pointwise = QPointwiseConv2DPerChannel {
                weights: &weights,
                biases: with_bias.then_some(&biases),
                input_zero_point: zero_point,
                requantizers: &rqs,
            };
            let mut out = [[[0i8; F]; 1]; 1];
            pointwise.forward(&[[input]], &mut out);
            assert_eq!(
                out[0][0],
                dense.forward(&input),
                "C={C} F={F} trial {trial}"
            );
        }
    }

    #[test]
    fn one_pixel_pointwise_equals_dense() {
        one_pixel_equals_dense::<8, 3>(1);
        one_pixel_equals_dense::<31, 5>(2);
        one_pixel_equals_dense::<32, 1>(3);
        one_pixel_equals_dense::<32, 4>(4);
        one_pixel_equals_dense::<33, 5>(5);
        one_pixel_equals_dense::<40, 7>(6);
        one_pixel_equals_dense::<128, 9>(7);
        one_pixel_equals_dense::<128, 32>(8);
    }

    /// A depthwise layer with one output pixel (its window covers the whole
    /// input; the zero point comes off each input, tinymind (C++) #326)
    /// computes `bias + sum w * (x - zp)` through each channel's requantizer,
    /// also with a negative-multiplier requantizer (the general path).
    fn one_output_depthwise<const KH: usize, const KW: usize, const C: usize>(seed: u64) {
        let mut d = Draws(seed);
        for trial in 0..64 {
            let weights: [[[i8; KW]; KH]; C] = core::array::from_fn(|_| {
                core::array::from_fn(|_| core::array::from_fn(|_| d.i8()))
            });
            let biases: [i32; C] = core::array::from_fn(|_| d.range(-40_000, 40_000) as i32);
            let rqs: [Requantizer; C] = core::array::from_fn(|c| Requantizer {
                multiplier: if c == 1 && trial % 2 == 0 {
                    -(d.range(1 << 30, (1 << 31) - 1) as i32)
                } else {
                    d.range(1 << 30, (1 << 31) - 1) as i32
                },
                shift: d.range(-2, 14) as i32,
                zero_point: d.i8(),
                qmin: d.range(-128, 0) as i8,
                qmax: d.range(0, 127) as i8,
            });
            let zero_point = d.i8();
            let input: [[[i8; C]; KW]; KH] = core::array::from_fn(|_| {
                core::array::from_fn(|_| core::array::from_fn(|_| d.i8()))
            });
            let with_bias = trial % 3 != 0;
            let layer: QDepthwiseConv2D<'_, C, KH, KW> = QDepthwiseConv2D {
                weights: &weights,
                biases: with_bias.then_some(&biases),
                input_zero_point: zero_point,
                requantizers: &rqs,
            };
            let mut out = [[[0i8; C]; 1]; 1];
            layer.forward(&input, &mut out);
            for c in 0..C {
                let mut acc = if with_bias { biases[c] } else { 0 };
                for kh in 0..KH {
                    for kw in 0..KW {
                        acc = acc.wrapping_add(
                            i32::from(weights[c][kh][kw])
                                * (i32::from(input[kh][kw][c]) - i32::from(zero_point)),
                        );
                    }
                }
                assert_eq!(
                    out[0][0][c],
                    rqs[c].apply(acc),
                    "{KH}x{KW} C={C} trial {trial} channel {c}"
                );
            }
        }
    }

    #[test]
    fn one_output_depthwise_is_the_direct_sum() {
        one_output_depthwise::<3, 1, 4>(1);
        one_output_depthwise::<1, 5, 7>(2);
        one_output_depthwise::<3, 3, 16>(3);
        one_output_depthwise::<10, 1, 2>(4);
    }
}
