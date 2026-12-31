//! 16x8 quantized inference, ported from tinymind (C++) v19.0's int16 paths
//! (`cpp/qaffine.hpp`, `cpp/qdense.hpp`, `cpp/qconv2d.hpp`,
//! `cpp/qdepthwiseconv2d.hpp`, `cpp/qpointwiseconv2d.hpp`, `cpp/qpool2d.hpp`,
//! `cpp/qadd.hpp`, `cpp/qactivations.hpp`, `cpp/qsoftmax_fixedpoint.hpp`):
//! TFLite's 16x8 scheme, int16 activations with int8 weights.
//!
//! Activations are `i16` with twice int8's resolution, for twice the
//! activation RAM; weights stay `i8` (symmetric, zero point 0) and biases and
//! accumulators are `i64`, as in TFLite and TFLite Micro. A layer computes
//! `acc[o] = bias[o] + sum_i weight[o][i] * (input[i] - input_zero_point)` in
//! `i64`, then a 64-bit [`Requantizer`] rescales it to the output's `i16`
//! grid exactly as TFLite's 64-bit `MultiplyByQuantizedMultiplier` does.
//! TFLite requires int16 tensors to have zero point 0; these layers accept
//! any. [`QAdd`] and the layers of [`acc32`] rescale in 32 bits and round
//! twice, as TFLite Micro did by default until 2026-12-16 (see the
//! [`int8`](crate::int8#equivalence-with-tinymind-c) module).
//!
//! The dense, convolution, depthwise, pooling and addition layers have
//! the [`int8`](crate::int8) layers' names, shapes and conventions (NHWC
//! nested arrays, kernel, strides and padding as const parameters, output
//! sizes checked at compile time; a pointwise convolution is a 1x1
//! [`QConv2D`] or [`QConv2DPerChannel`]): an int8 model made of them becomes
//! a 16x8 one by changing the activation type, the bias type and the
//! requantizers, with no recalibration of the weights. The weight layers
//! here take `i64` biases (TFLite's default for 16x8); [`acc32`] has the
//! same layers with `i32` biases and accumulators, for a model whose file
//! holds int32 biases. [`QAdd`] adds two
//! int16 tensors (TFLite's int16 ADD), [`apply_lut`] runs TFLite's 513-entry
//! interpolated int16 table for sigmoid or tanh, [`sigmoid_int16`] and
//! [`tanh_int16`] are TFLite Micro's own int16 LOGISTIC and TANH
//! (`qSigmoidInt16` / `qTanhInt16` of tinymind (C++) v22.0), and [`QSoftmax`] is
//! TFLite's int16 softmax, bit for bit ([`QSoftmax::forward_micro`]: TFLite
//! Micro's). `calibration` (feature `std`) builds the parameters from float
//! scales.

use crate::int8::conv::{tap, window_fits};
use crate::int8::pool::{
    averages_in_32_bits, padding_fits, pool_window, rounded_divide, wide_mean,
};
use crate::int8::{
    multiply_by_quantized_multiplier, rounding_high_mul_divide_by_pot, saturating_shl,
};

pub mod acc32;
#[cfg(feature = "std")]
pub mod calibration;
mod sigmoid_table;
mod softmax_tables;

/// Rescales an `i64` accumulator to int16 storage (C++ `Requantizer<int64_t,
/// int16_t>`), exactly as TFLite's 64-bit `MultiplyByQuantizedMultiplier`
/// does, then adds the zero point and saturates to `[qmin, qmax]`:
///
/// ```text
/// m16    = multiplier < 0x7FFF0000 ? (multiplier + 2^15) >> 16 : 0x7FFF
/// scaled = (acc * m16 + 2^(14 + shift)) >> (15 + shift)
/// ```
///
/// The Q0.31 multiplier is reduced to Q0.15, so the product fits 64 bits for
/// any `|acc| < 2^47`, with one rounding. `shift` has the int8
/// [`Requantizer`](crate::int8::Requantizer)'s sign (positive divides).
/// TFLite's contract is `multiplier >= 0`, `-7 <= shift <= 31`, `|acc| <
/// 2^47` and a scaled value that fits `i32`; outside it the result is
/// defined: `acc` is clamped to `[-2^47, 2^47 - 1]`, `shift` to `-14..=47`,
/// and a scaled value beyond `i32` saturates before the zero point is added.
/// With `qmin > qmax` the result is `qmax`.
///
/// ```
/// use tinymind::int16x8::Requantizer;
///
/// // A ratio of 1/2: multiplier 2^30 (0.5 in Q0.31), shift 0.
/// let rq = Requantizer { multiplier: 1 << 30, shift: 0, zero_point: 0, qmin: -32768, qmax: 32767 };
/// assert_eq!(rq.apply(1000), 500);
/// assert_eq!(rq.apply(-3), -1); // -1.5 rounds half up
/// assert_eq!(rq.apply(1 << 40), 32767);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requantizer {
    /// Q0.31 fixed-point multiplier, normally in `[2^30, 2^31)`.
    pub multiplier: i32,
    /// Power-of-two exponent: positive divides, negative multiplies.
    pub shift: i32,
    /// Output tensor zero point (TFLite: 0).
    pub zero_point: i16,
    /// Lowest output value.
    pub qmin: i16,
    /// Highest output value.
    pub qmax: i16,
}

impl Requantizer {
    /// The scaled accumulator before the zero point: TFLite's 64-bit
    /// `MultiplyByQuantizedMultiplier`, saturated to `i32`.
    pub(crate) fn scale(&self, acc: i64) -> i32 {
        const LIMIT: i64 = 1 << 47;
        let x = acc.clamp(-LIMIT, LIMIT - 1);
        let s = self.shift.clamp(-14, 47);
        let reduced = if self.multiplier < 0x7FFF_0000 {
            ((i64::from(self.multiplier) + (1 << 15)) >> 16) as i32
        } else {
            0x7FFF
        };
        let total = (15 + s) as u32; // 1..=62
        // |x * reduced| < 2^62 and the rounding term is at most 2^61: no
        // overflow. An accumulator that fits an i32 (as one under 256
        // products does) needs one 32x32 -> 64 multiply (`smull`).
        let product = match i32::try_from(x) {
            Ok(x32) => i64::from(x32) * i64::from(reduced),
            Err(_) => x * i64::from(reduced),
        };
        let v = product + (1i64 << (total - 1));
        let q = v >> total;
        q.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }

    /// [`scale`](Self::scale) in 32-bit arithmetic, for an accumulator in
    /// `i32`, a multiplier `>= 0` and a total shift `t = 15 + shift` in
    /// `16..=47`, or `None` outside that. The 16-bit multiplier `r < 2^15`
    /// times `acc = ah * 2^16 + al` (`al` in `[0, 2^16)`) is `A * 2^16 + B`
    /// with `A = ah * r` and `B = al * r` both in 32 bits, and
    /// `floor((A * 2^16 + B + 2^(t-1)) / 2^t)` is `(A + 2^(t-17) + (B >>
    /// 16)) >> (t - 16)` for `t >= 17` (`(A + ((B + 2^15) >> 16))` for `t =
    /// 16`): nested floors, every sum below 2^31. The same value as
    /// `scale`, without the 64-bit multiply and shift ARMv6-M has to call
    /// library routines for.
    #[inline]
    pub(crate) fn scale_split(&self, acc: i32) -> Option<i32> {
        let t = 15 + self.shift.clamp(-14, 47);
        if self.multiplier < 0 || !(16..=47).contains(&t) {
            return None;
        }
        // (m + 2^15) >> 16 without 64 bits: m >= 0, so no overflow below
        // 0x7FFF_0000, and the reduced multiplier saturates at 0x7FFF above.
        let r = if self.multiplier < 0x7FFF_0000 {
            (self.multiplier >> 16) + i32::from(self.multiplier & 0xFFFF >= 0x8000)
        } else {
            0x7FFF
        };
        let high = (acc >> 16) * r;
        let low = (acc & 0xFFFF) as u32 * r as u32;
        let (high_round, low_round) = if t >= 17 {
            (1i32 << (t - 17), 0u32)
        } else {
            (0, 1u32 << 15)
        };
        Some((high + high_round + ((low + low_round) >> 16) as i32) >> (t - 16))
    }

    /// [`apply`](Self::apply) for an accumulator in `i32` through
    /// [`FastRequantizer`], or `None` where it has no such form.
    #[inline]
    pub(crate) fn apply_wide(&self, acc: i32) -> Option<i16> {
        FastRequantizer::new(self).map(|q| q.apply(acc))
    }

    /// Rescale `acc`, add the zero point and saturate to `[qmin, qmax]`.
    pub fn apply(&self, acc: i64) -> i16 {
        // An accumulator in i32 takes a 32-bit form, which gives the same
        // value: on ARMv6-M (the only target without 32-bit atomics among
        // Cortex-M), which has no 32x32 -> 64 multiply, the split form; on
        // the others one 32x32 -> 64 multiply.
        if let Ok(a) = i32::try_from(acc) {
            if SPLIT_MULTIPLY {
                if let Some(scaled) = self.scale_split(a) {
                    return self.finish(scaled);
                }
            } else if let Some(y) = self.apply_wide(a) {
                return y;
            }
        }
        self.apply_general(acc)
    }

    /// [`apply`](Self::apply) through [`scale`](Self::scale) alone, the
    /// reference the 32-bit forms are checked against. Out of line and cold:
    /// a layer's accumulators nearly always take a 32-bit form, and inlined
    /// after each of them this 64-bit path crowded the registers of the
    /// kernels' output loops.
    #[cold]
    #[inline(never)]
    pub(crate) fn apply_general(&self, acc: i64) -> i16 {
        self.finish(self.scale(acc))
    }

    /// A scaled accumulator plus the zero point, saturated to `[qmin, qmax]`.
    #[inline]
    fn finish(&self, scaled: i32) -> i16 {
        // |zero_point|, |qmin| and |qmax| are below 2^16, so clamping to
        // +-2^30 first keeps the sum in i32 and changes no result.
        let rail = 1 << 30;
        let v = scaled.clamp(-rail, rail) + i32::from(self.zero_point);
        clamp16(v, self.qmin, self.qmax)
    }
}

/// A [`Requantizer`] prepared for accumulators in `i32` (C++
/// `FastRequantizer64::applyWide`): for a multiplier `>= 0` and a shift in
/// `1..=17` (a total shift `t = 15 + shift` in `16..=32`). With `M = m16 *
/// 2^(32 - t)` (below 2^31), the high word of `acc * M + 2^31` is
/// `floor((acc * m16 + 2^(t-1)) / 2^t)`, below 2^30 in magnitude, so none of
/// [`Requantizer::scale`]'s saturations applies; the zero point rides in the
/// high word of the nudge. One 32x32 -> 64 multiply in place of the 64-bit
/// rounding shift.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastRequantizer {
    multiplier: i32,
    nudge: u64,
    qmin: i16,
    qmax: i16,
}

impl FastRequantizer {
    /// The prepared form of `rq`, or `None` where it has none.
    #[inline]
    pub(crate) fn new(rq: &Requantizer) -> Option<Self> {
        if rq.multiplier < 0 || !(1..=17).contains(&rq.shift) {
            return None;
        }
        let m16 = if rq.multiplier < 0x7FFF_0000 {
            (rq.multiplier >> 16) + i32::from(rq.multiplier & 0xFFFF >= 0x8000)
        } else {
            0x7FFF
        };
        Some(Self {
            multiplier: m16 << (17 - rq.shift),
            nudge: (u64::from(i32::from(rq.zero_point) as u32) << 32) | 0x8000_0000,
            qmin: rq.qmin,
            qmax: rq.qmax,
        })
    }

    /// [`Requantizer::apply`] of `acc`.
    #[inline]
    pub(crate) fn apply(&self, acc: i32) -> i16 {
        let v = ((i64::from(acc) * i64::from(self.multiplier)) as u64).wrapping_add(self.nudge);
        clamp16((v >> 32) as u32 as i32, self.qmin, self.qmax)
    }
}

/// `v` saturated to `[qmin, qmax]` with two `if`s, so `qmin > qmax` gives
/// `qmax` (as the C++) rather than a panic.
#[inline]
fn clamp16(v: i32, qmin: i16, qmax: i16) -> i16 {
    let mut v = v;
    if v < i32::from(qmin) {
        v = i32::from(qmin);
    }
    if v > i32::from(qmax) {
        v = i32::from(qmax);
    }
    v as i16
}

/// Rescales an `i32` sum to int16 storage (C++ `Requantizer<int32_t,
/// int16_t>`): the int8 [`Requantizer`](crate::int8::Requantizer)'s
/// arithmetic with int16 bounds. [`QAdd`]'s output uses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requantizer32 {
    /// Q0.31 fixed-point multiplier, normally in `[2^30, 2^31)`.
    pub multiplier: i32,
    /// Power-of-two exponent: positive divides, negative multiplies. Above 31
    /// every sum scales to 0; below -31 the result is that of -31.
    pub shift: i32,
    /// Output tensor zero point (TFLite: 0).
    pub zero_point: i16,
    /// Lowest output value.
    pub qmin: i16,
    /// Highest output value.
    pub qmax: i16,
}

impl Requantizer32 {
    /// Rescale `acc`, add the zero point and saturate to `[qmin, qmax]`.
    pub fn apply(&self, acc: i32) -> i16 {
        let scaled = if self.multiplier >= 0 && (2..=31).contains(&self.shift) {
            rounding_high_mul_divide_by_pot(acc, self.multiplier, self.shift)
        } else {
            let rail = 1 << 30;
            multiply_by_quantized_multiplier(acc, self.multiplier, self.shift).clamp(-rail, rail)
        };
        clamp16(scaled + i32::from(self.zero_point), self.qmin, self.qmax)
    }
}

/// Whether [`Requantizer::apply`] takes the split 32-bit form
/// ([`Requantizer::scale_split`]) rather than [`FastRequantizer`]: on ARMv6-M (no
/// 32x32 -> 64 multiply), told apart by its lack of 32-bit atomics, the one
/// cfg that differs between thumbv6m and thumbv7em.
/// `--cfg tinymind_armv6m_paths` selects the ARMv6-M form on any target, so
/// the differential fuzzer can check it on the host (see `lib.rs`).
const SPLIT_MULTIPLY: bool = cfg!(any(not(target_has_atomic = "32"), tinymind_armv6m_paths));

/// Products that sum exactly in an `i32`: an int16 value less an int16 zero
/// point times an int8 weight is below 2^23 in magnitude (65,535 x 128), and
/// 255 of them stay below 2^31. Summing that many in `i32` before adding to
/// the `i64` accumulator gives the same result as adding each to it, for a
/// third of the work on a 32-bit core.
const SUM32_TERMS: usize = 255;

/// `sum_i (x[i] - zp) * w[i]` in `i32`, for at most [`SUM32_TERMS`] terms
/// (more would wrap).
#[inline]
fn dot32(x: &[i16], w: &[i8], zp: i32) -> i32 {
    let mut acc = 0i32;
    for (&v, &wi) in x.iter().zip(w) {
        acc = acc.wrapping_add((i32::from(v) - zp) * i32::from(wi));
    }
    acc
}

/// [`dot32`] for a zero point of 0.
#[inline]
fn dot32_zp0(x: &[i16], w: &[i8]) -> i32 {
    let mut acc = 0i32;
    for (&v, &wi) in x.iter().zip(w) {
        acc = acc.wrapping_add(i32::from(v) * i32::from(wi));
    }
    acc
}

/// Whether a gathered 16x8 convolution window (zero point 0) runs two output
/// pixels and two filters per pass ([`dot2x2_zp0`]), so each tap and weight
/// loaded serves two products. ARMv6-M keeps one pixel and one filter at a
/// time; it is told apart by its lack of 32-bit atomic instructions, the
/// closest sign stable Rust's `cfg` offers.
/// `--cfg tinymind_armv6m_paths` selects the ARMv6-M form on any target, so
/// the differential fuzzer can check it on the host (see `lib.rs`).
const BLOCKS_2X2: bool = cfg!(all(target_has_atomic = "32", not(tinymind_armv6m_paths)));

/// [`dot32_zp0`] for two windows and two filters at once: the four sums
/// `x0 . w0`, `x1 . w0`, `x0 . w1`, `x1 . w1`, each over at most
/// [`SUM32_TERMS`] terms.
#[inline]
fn dot2x2_zp0(x0: &[i16], x1: &[i16], w0: &[i8], w1: &[i8]) -> [i32; 4] {
    x0.iter().zip(x1).zip(w0.iter().zip(w1)).fold(
        [0i32; 4],
        |[a00, a01, a10, a11], ((&x0, &x1), (&w0, &w1))| {
            let (x0, x1, w0, w1) = (i32::from(x0), i32::from(x1), i32::from(w0), i32::from(w1));
            [
                a00.wrapping_add(x0 * w0),
                a01.wrapping_add(x1 * w0),
                a10.wrapping_add(x0 * w1),
                a11.wrapping_add(x1 * w1),
            ]
        },
    )
}

/// `sum_i (x[i] - zp) * w[i]` in `i64`, [`SUM32_TERMS`] products at a time
/// in `i32`.
#[inline]
fn dot(x: &[i16], w: &[i8], zp: i32) -> i64 {
    let mut acc = 0i64;
    for (xs, ws) in x.chunks(SUM32_TERMS).zip(w.chunks(SUM32_TERMS)) {
        acc = acc.wrapping_add(i64::from(dot32(xs, ws, zp)));
    }
    acc
}

/// `biases[i]`, or 0 without biases.
#[inline]
fn bias_of<const N: usize>(biases: Option<&[i64; N]>, i: usize) -> i64 {
    biases.and_then(|b| b.get(i)).copied().unwrap_or(0)
}

/// The outputs of every channel whose bias is beyond 2^62, from the bias
/// alone. The loops add in wrapping `i64`: a weight sum is far below 2^62 (a
/// product is below 2^23), so only such a bias can overflow, and beside it the
/// sum does not count. Done after the loops, once per bias, because one more
/// instruction per output there kept LLVM from unrolling a constant layer (the
/// digits model took 9% longer on a Cortex-M7). Such a bias is never in `i32`,
/// so it needs only the requantizer's 64-bit form. One out-of-line copy for
/// every layer, which is why the sizes are values: inlined into each layer it
/// took 2 KB of a Cortex-M0+ image. `output` is held flat, one value per bias
/// at a time; `requantizers` is one per bias, or a single one for all.
#[inline(never)]
fn settle_far_biases(output: &mut [i16], biases: &[i64], requantizers: &[Requantizer]) {
    for (f, &bias) in biases.iter().enumerate() {
        // The top two bits differ only beyond 2^62.
        if bias ^ (bias << 1) < 0 {
            let y = requantizers
                .get(f)
                .or(requantizers.first())
                .map_or(0, |rq| rq.apply_general(bias));
            for pixel in output.chunks_exact_mut(biases.len().max(1)) {
                if let Some(out) = pixel.get_mut(f) {
                    *out = y;
                }
            }
        }
    }
}

/// 16x8 dense layer, one requantizer for every output (C++ `QDense` with
/// int16 input and output, int8 weights and an int64 accumulator).
///
/// ```
/// use tinymind::int16x8::{QDense, Requantizer};
///
/// static WEIGHTS: [[i8; 2]; 1] = [[3, -2]];
/// const RQ: Requantizer = Requantizer { multiplier: 1 << 30, shift: 0, zero_point: 0, qmin: -32768, qmax: 32767 };
/// let dense: QDense<'_, 2, 1> =
///     QDense { weights: &WEIGHTS, biases: Some(&[100]), input_zero_point: 0, requantizer: RQ };
/// assert_eq!(dense.forward(&[1000, -500]), [2050]); // (100 + 3000 + 1000) / 2
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QDense<'a, const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One `i64` bias per output, or `None`.
    pub biases: Option<&'a [i64; OUT]>,
    /// The input tensor's zero point (TFLite: 0).
    pub input_zero_point: i16,
    /// Rescales each accumulator to the output tensor's grid.
    pub requantizer: Requantizer,
}

impl<const IN: usize, const OUT: usize> QDense<'_, IN, OUT> {
    /// One forward pass.
    pub fn forward(&self, input: &[i16; IN]) -> [i16; OUT] {
        let zp = i32::from(self.input_zero_point);
        let mut out = [0i16; OUT];
        for (o, (y, w)) in out.iter_mut().zip(self.weights).enumerate() {
            *y = self
                .requantizer
                .apply(bias_of(self.biases, o).wrapping_add(dot(input, w, zp)));
        }
        if let Some(biases) = self.biases {
            settle_far_biases(&mut out, biases, core::slice::from_ref(&self.requantizer));
        }
        out
    }
}

/// [`QDense`] with one requantizer per output, as TFLite quantizes dense
/// layers.
#[derive(Clone, Copy, Debug)]
pub struct QDensePerChannel<'a, const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One `i64` bias per output, or `None`.
    pub biases: Option<&'a [i64; OUT]>,
    /// The input tensor's zero point (TFLite: 0).
    pub input_zero_point: i16,
    /// `requantizers[o]` rescales output `o`.
    pub requantizers: &'a [Requantizer; OUT],
}

impl<const IN: usize, const OUT: usize> QDensePerChannel<'_, IN, OUT> {
    /// One forward pass.
    pub fn forward(&self, input: &[i16; IN]) -> [i16; OUT] {
        let zp = i32::from(self.input_zero_point);
        let mut out = [0i16; OUT];
        for (o, ((y, w), rq)) in out
            .iter_mut()
            .zip(self.weights)
            .zip(self.requantizers)
            .enumerate()
        {
            *y = rq.apply(bias_of(self.biases, o).wrapping_add(dot(input, w, zp)));
        }
        if let Some(biases) = self.biases {
            settle_far_biases(&mut out, biases, self.requantizers);
        }
        out
    }
}

/// The convolution shared by [`QConv2D`] and [`QConv2DPerChannel`]: filter
/// `f`'s accumulator, tap by tap, with padded taps (the zero point) adding
/// nothing.
#[allow(clippy::too_many_arguments)]
fn conv2d<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
>(
    input: &[[[i16; C]; W]; H],
    output: &mut [[[i16; F]; OW]; OH],
    weights: &[[[[i8; C]; KW]; KH]; F],
    biases: Option<&[i64; F]>,
    zp: i16,
    stride: (usize, usize),
    pad: (usize, usize),
    requantize: impl Fn(usize, i64) -> i16,
) {
    let zp = i32::from(zp);
    // A window of at most SUM32_TERMS products sums in i32 (exactly). Its
    // taps are gathered once per pixel, the padding as the zero point (which
    // adds nothing), so each filter is one straight dot over its flattened
    // weights.
    if KH * KW * C <= SUM32_TERMS {
        let n = KH * KW * C;
        let mut window = [0i16; SUM32_TERMS];
        let mut window1 = [0i16; SUM32_TERMS];
        let gather = |window: &mut [i16; SUM32_TERMS], oh: usize, ow: usize| {
            let mut taps = window.chunks_exact_mut(C.max(1));
            for kh in 0..KH {
                for kw in 0..KW {
                    if let Some(slot) = taps.next() {
                        match tap(input, oh * stride.0 + kh, ow * stride.1 + kw, pad.0, pad.1) {
                            Some(x) => slot.copy_from_slice(x),
                            None => slot.fill(zp as i16),
                        }
                    }
                }
            }
        };
        for (oh, row) in output.iter_mut().enumerate() {
            // TFLite's int16 grids have zero point 0: two pixels and two
            // filters at a time, so each tap and weight loaded serves two
            // products (see BLOCKS_2X2).
            let pairs = if BLOCKS_2X2 && zp == 0 && F >= 2 {
                OW / 2
            } else {
                0
            };
            let (paired, single) = row.split_at_mut(2 * pairs);
            for (p, pair) in paired.chunks_exact_mut(2).enumerate() {
                let ow = 2 * p;
                gather(&mut window, oh, ow);
                gather(&mut window1, oh, ow + 1);
                let x0 = window.get(..n).unwrap_or(&[]);
                let x1 = window1.get(..n).unwrap_or(&[]);
                let [pixel0, pixel1] = pair else { continue };
                // Filter pairs by index: at opt-level z a zip of
                // `chunks_exact` iterators kept a division by an opaque chunk
                // size, a reachable panic.
                for p in 0..F / 2 {
                    let (f0, f1) = (2 * p, 2 * p + 1);
                    let (Some(w0), Some(w1)) = (weights.get(f0), weights.get(f1)) else {
                        continue;
                    };
                    let w0 = w0.as_flattened().as_flattened();
                    let w1 = w1.as_flattened().as_flattened();
                    let [a00, a01, a10, a11] = dot2x2_zp0(x0, x1, w0, w1);
                    let (b0, b1) = (bias_of(biases, f0), bias_of(biases, f1));
                    if let Some([y00, y01]) = pixel0.get_mut(f0..f0 + 2) {
                        *y00 = requantize(f0, b0.wrapping_add(i64::from(a00)));
                        *y01 = requantize(f1, b1.wrapping_add(i64::from(a10)));
                    }
                    if let Some([y10, y11]) = pixel1.get_mut(f0..f0 + 2) {
                        *y10 = requantize(f0, b0.wrapping_add(i64::from(a01)));
                        *y11 = requantize(f1, b1.wrapping_add(i64::from(a11)));
                    }
                }
                // An odd last filter, one pixel at a time.
                let f = F - 1;
                if F % 2 == 1 {
                    if let (Some(y0), Some(y1), Some(w)) =
                        (pixel0.get_mut(f), pixel1.get_mut(f), weights.get(f))
                    {
                        let w = w.as_flattened().as_flattened();
                        let b = bias_of(biases, f);
                        *y0 = requantize(f, b.wrapping_add(i64::from(dot32_zp0(x0, w))));
                        *y1 = requantize(f, b.wrapping_add(i64::from(dot32_zp0(x1, w))));
                    }
                }
            }
            for (i, pixel) in single.iter_mut().enumerate() {
                let ow = 2 * pairs + i;
                gather(&mut window, oh, ow);
                let window = window.get(..n).unwrap_or(&[]);
                for (f, (y, filter)) in pixel.iter_mut().zip(weights).enumerate() {
                    let w = filter.as_flattened().as_flattened();
                    let sum = if zp == 0 {
                        dot32_zp0(window, w)
                    } else {
                        dot32(window, w, zp)
                    };
                    *y = requantize(f, bias_of(biases, f).wrapping_add(i64::from(sum)));
                }
            }
        }
        return;
    }
    // A larger window: tap by tap, each tap's dot in i32 chunks.
    for (oh, row) in output.iter_mut().enumerate() {
        for (ow, pixel) in row.iter_mut().enumerate() {
            for (f, (y, filter)) in pixel.iter_mut().zip(weights).enumerate() {
                let mut acc = bias_of(biases, f);
                for (kh, taps) in filter.iter().enumerate() {
                    for (kw, w) in taps.iter().enumerate() {
                        if let Some(x) =
                            tap(input, oh * stride.0 + kh, ow * stride.1 + kw, pad.0, pad.1)
                        {
                            acc = acc.wrapping_add(dot(x, w, zp));
                        }
                    }
                }
                *y = requantize(f, acc);
            }
        }
    }
}

macro_rules! conv_layer {
    ($(#[$doc:meta])* $name:ident, $rq_field:ident: $rq_ty:ty, $rq_doc:literal, |$s:ident, $f:ident| $rq:expr, $all:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug)]
        pub struct $name<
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
            /// OHWI weights, `[F][KH][KW][C]`.
            pub weights: &'a [[[[i8; C]; KW]; KH]; F],
            /// One `i64` bias per filter, or `None`.
            pub biases: Option<&'a [i64; F]>,
            /// The input tensor's zero point (also the padding's value).
            pub input_zero_point: i16,
            #[doc = $rq_doc]
            pub $rq_field: $rq_ty,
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
        > $name<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR>
        {
            /// One forward pass: `input` is `[H][W][C]`, `output`
            /// `[OH][OW][F]`, with `OH = (H + PT + PB - KH) / SH + 1` and
            /// likewise `OW`, or the call does not compile.
            pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
                &self,
                input: &[[[i16; C]; W]; H],
                output: &mut [[[i16; F]; OW]; OH],
            ) {
                const {
                    assert!(
                        C > 0
                            && F > 0
                            && window_fits(H, KH, SH, PT, PB, OH)
                            && window_fits(W, KW, SW, PL, PR, OW),
                        "the output size does not match the input, kernel, strides and padding, or the layer is invalid"
                    )
                };
                let $s = self;
                conv2d(
                    input,
                    output,
                    self.weights,
                    self.biases,
                    self.input_zero_point,
                    (SH, SW),
                    (PT, PL),
                    |$f, acc| $rq.map_or(0, |rq: &Requantizer| rq.apply(acc)),
                );
                if let Some(biases) = self.biases {
                    let output = output.as_flattened_mut().as_flattened_mut();
                    settle_far_biases(output, biases, $all);
                }
            }
        }
    };
}

conv_layer!(
    /// 16x8 2D convolution, NHWC, one requantizer for every filter (C++
    /// `QConv2D` with int16 activations): the int8
    /// [`QConv2D`](crate::int8::QConv2D)'s shapes and conventions.
    QConv2D,
    requantizer: Requantizer,
    "Rescales each accumulator to the output tensor's grid.",
    |s, _f| Some(&s.requantizer),
    core::slice::from_ref(&s.requantizer)
);

conv_layer!(
    /// [`QConv2D`] with one requantizer per filter, as TFLite quantizes
    /// convolutions. A 1x1 kernel is a pointwise convolution.
    QConv2DPerChannel,
    requantizers: &'a [Requantizer; F],
    "`requantizers[f]` rescales filter `f`.",
    |s, f| s.requantizers.get(f),
    s.requantizers
);

/// 16x8 depthwise 2D convolution: one `KH` x `KW` filter per channel,
/// channels not mixed, one requantizer per channel (C++ `QDepthwiseConv2D`
/// with int16 activations): the int8
/// [`QDepthwiseConv2D`](crate::int8::QDepthwiseConv2D)'s shapes and
/// conventions.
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
    /// `[C][KH][KW]` weights.
    pub weights: &'a [[[i8; KW]; KH]; C],
    /// One `i64` bias per channel, or `None`.
    pub biases: Option<&'a [i64; C]>,
    /// The input tensor's zero point (also the padding's value).
    pub input_zero_point: i16,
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
    /// One forward pass: `input` is `[H][W][C]`, `output` `[OH][OW][C]`, with
    /// `OH = (H + PT + PB - KH) / SH + 1` and likewise `OW`, or the call does
    /// not compile.
    pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [[[i16; C]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0 && window_fits(H, KH, SH, PT, PB, OH) && window_fits(W, KW, SW, PL, PR, OW),
                "QDepthwiseConv2D: the output size does not match the input, kernel, strides and padding, or the layer is invalid"
            )
        };
        self.run(input, output);
        if let Some(biases) = self.biases {
            let output = output.as_flattened_mut().as_flattened_mut();
            settle_far_biases(output, biases, self.requantizers);
        }
    }

    /// The pass itself, in wrapping `i64`.
    #[inline]
    fn run<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [[[i16; C]; OW]; OH],
    ) {
        let zp = i32::from(self.input_zero_point);
        if KH * KW <= SUM32_TERMS {
            // Each tap looked up once per pixel, every channel summed in i32
            // (a window of at most SUM32_TERMS taps is exact there).
            for (oh, row) in output.iter_mut().enumerate() {
                for (ow, pixel) in row.iter_mut().enumerate() {
                    let mut sums = [0i32; C];
                    for kh in 0..KH {
                        for kw in 0..KW {
                            if let Some(x) = tap(input, oh * SH + kh, ow * SW + kw, PT, PL) {
                                for ((sum, &v), filter) in sums.iter_mut().zip(x).zip(self.weights)
                                {
                                    let w = filter
                                        .get(kh)
                                        .and_then(|t| t.get(kw))
                                        .map_or(0, |&w| i32::from(w));
                                    *sum = sum.wrapping_add((i32::from(v) - zp) * w);
                                }
                            }
                        }
                    }
                    for (c, ((y, sum), rq)) in pixel
                        .iter_mut()
                        .zip(sums)
                        .zip(self.requantizers)
                        .enumerate()
                    {
                        *y = rq.apply(bias_of(self.biases, c).wrapping_add(i64::from(sum)));
                    }
                }
            }
            return;
        }
        for (oh, row) in output.iter_mut().enumerate() {
            for (ow, pixel) in row.iter_mut().enumerate() {
                for (c, ((y, filter), rq)) in pixel
                    .iter_mut()
                    .zip(self.weights)
                    .zip(self.requantizers)
                    .enumerate()
                {
                    let mut acc = bias_of(self.biases, c);
                    // A window of at most SUM32_TERMS taps sums in i32
                    // (exactly); a larger one adds each tap to the i64.
                    let mut window = 0i32;
                    for (kh, taps) in filter.iter().enumerate() {
                        for (kw, &w) in taps.iter().enumerate() {
                            if let Some(x) = tap(input, oh * SH + kh, ow * SW + kw, PT, PL) {
                                let x = x.get(c).map_or(zp, |&v| i32::from(v));
                                let p = (x - zp) * i32::from(w);
                                if KH * KW <= SUM32_TERMS {
                                    window = window.wrapping_add(p);
                                } else {
                                    acc = acc.wrapping_add(i64::from(p));
                                }
                            }
                        }
                    }
                    *y = rq.apply(acc.wrapping_add(i64::from(window)));
                }
            }
        }
    }
}

/// 16x8 max pooling over `PH` x `PW` windows (C++ `QMaxPool2D` with int16
/// storage): the int8 [`QMaxPool2D`](crate::int8::QMaxPool2D)'s shapes and
/// padding (`PT`, `PB`, `PL`, `PR`, default none; a padded tap is no tap), in
/// the input's scale.
#[derive(Clone, Copy, Debug, Default)]
pub struct QMaxPool2D<
    const PH: usize,
    const PW: usize,
    const SH: usize = PH,
    const SW: usize = PW,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
>;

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
    /// One forward pass: `output` is `[(H + PT + PB - PH) / SH + 1][(W + PL +
    /// PR - PW) / SW + 1][C]`, or the call does not compile. The input must
    /// have rows and columns, and each padding must be below the window's
    /// extent on its axis, so every window holds an input tap.
    pub fn forward<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [[[i16; C]; OW]; OH],
    ) {
        const {
            assert!(
                padding_fits((H, W), (PH, PW), (PT, PB), (PL, PR))
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QMaxPool2D: the output size does not match the input, window, strides and padding, the padding is not below the window, or the input is empty"
            )
        };
        for (oh, row) in output.iter_mut().enumerate() {
            for (ow, pixel) in row.iter_mut().enumerate() {
                for (c, y) in pixel.iter_mut().enumerate() {
                    // Starting from i16::MIN instead of the C++'s first tap
                    // gives the same maximum: every window holds a tap.
                    let mut best = i16::MIN;
                    for kh in 0..PH {
                        for kw in 0..PW {
                            if let Some(&v) = tap(input, oh * SH + kh, ow * SW + kw, PT, PL)
                                .and_then(|x| x.get(c))
                            {
                                best = best.max(v);
                            }
                        }
                    }
                    *y = best;
                }
            }
        }
    }
}

/// Clamp to `[qmin, qmax]` with two separate tests, as the C++ unpadded
/// pools do: with `qmin > qmax` the result is `qmax`.
fn saturate_pool(v: i32, qmin: i16, qmax: i16) -> i16 {
    let mut v = v;
    if v < i32::from(qmin) {
        v = i32::from(qmin);
    }
    if v > i32::from(qmax) {
        v = i32::from(qmax);
    }
    v as i16
}

/// The most taps whose int16 sum, with half of their count added to round it,
/// always fits an `i32`: `n * 32768 + n / 2 <= i32::MAX`.
const MAX_POOL_TAPS: u32 = 65_535;

/// The clamp of a padded average pool, which tests `qmin` first and stops
/// there, as the C++ does: with `qmin > qmax` a value below `qmin` gives
/// `qmin`, where [`saturate_pool`] gives `qmax`.
fn saturate_pool_low_first(v: i32, qmin: i16, qmax: i16) -> i16 {
    if v < i32::from(qmin) {
        qmin
    } else if v > i32::from(qmax) {
        qmax
    } else {
        v as i16
    }
}

/// 16x8 average pooling over `PH` x `PW` windows (C++ `QAvgPool2D<int16_t,
/// int32_t>`): the int8 [`QAvgPool2D`](crate::int8::QAvgPool2D)'s shapes,
/// padding and rounding (the sum of the window's input taps divided by
/// their count, rounded half away from zero, clamped to `[qmin,
/// qmax]`), in the input's scale. TFLite Micro's int16 AVERAGE_POOL_2D.
///
/// With `qmin > qmax` (an empty range) the result is `qmax` without padding
/// but `qmin` for a padded layer's averages below `qmin`, as the two C++
/// paths clamp in different orders.
///
/// Any size gives the right average: a window of more than 65,535 taps, whose
/// sum could overflow an `i32`, is added up and divided in an `i64`, which is
/// slower on a 32-bit core. The size decides it at compile time, so smaller
/// windows pay nothing. tinymind (C++) does the
/// same with an `int64_t` accumulator.
///
/// ```
/// use tinymind::int16x8::QAvgPool2D;
///
/// let input = [[[1000i16], [-3000]], [[2001], [0]]];
/// let mut output = [[[0i16; 1]; 1]; 1];
/// QAvgPool2D::<2, 2> { qmin: -32768, qmax: 32767 }.forward(&input, &mut output);
/// assert_eq!(output, [[[0]]]); // 1 / 4 rounds to 0
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QAvgPool2D<
    const PH: usize,
    const PW: usize,
    const SH: usize = PH,
    const SW: usize = PW,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
> {
    /// Lowest output value.
    pub qmin: i16,
    /// Highest output value.
    pub qmax: i16,
}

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
    /// One forward pass: `input` is `[H][W][C]`, `output` `[OH][OW][C]`, with
    /// `OH = (H + PT + PB - PH) / SH + 1` and likewise `OW`, or the call does
    /// not compile.
    pub fn forward<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [[[i16; C]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0
                    && padding_fits((H, W), (PH, PW), (PT, PB), (PL, PR))
                    && window_fits(H, PH, SH, PT, PB, OH)
                    && window_fits(W, PW, SW, PL, PR, OW),
                "QAvgPool2D: the output size does not match the input, window, strides and padding, or the layer is invalid"
            )
        };
        let padded = PT | PB | PL | PR != 0;
        let wide = const { !averages_in_32_bits(PH, H, PW, W, MAX_POOL_TAPS) };
        for (oh, out_row) in output.iter_mut().enumerate() {
            // Unpadded, the window lies inside the input (window_fits).
            let (ih0, ih1) = pool_window(oh, SH, PT, PH, H);
            let rows = input.get(ih0..ih1).unwrap_or(&[]);
            for (ow, out_pixel) in out_row.iter_mut().enumerate() {
                let (iw0, iw1) = pool_window(ow, SW, PL, PW, W);
                if wide {
                    for (c, out) in out_pixel.iter_mut().enumerate() {
                        let avg = wide_mean(rows, (iw0, iw1), c);
                        *out = if padded {
                            saturate_pool_low_first(avg, self.qmin, self.qmax)
                        } else {
                            saturate_pool(avg, self.qmin, self.qmax)
                        };
                    }
                    continue;
                }
                // Unpadded, the C++ divides by the window's area cast to
                // int32_t; padded, by the clipped window's tap count.
                let count = if padded {
                    (rows.len().wrapping_mul(iw1.saturating_sub(iw0))) as i32
                } else {
                    const { PH.wrapping_mul(PW) as i32 }
                };
                let mut sums = [0i32; C];
                for row in rows {
                    for pixel in row.get(iw0..iw1).unwrap_or(&[]) {
                        for (sum, &x) in sums.iter_mut().zip(pixel) {
                            *sum = sum.wrapping_add(i32::from(x));
                        }
                    }
                }
                for (out, &sum) in out_pixel.iter_mut().zip(&sums) {
                    let avg = rounded_divide(sum, count);
                    *out = if padded {
                        saturate_pool_low_first(avg, self.qmin, self.qmax)
                    } else {
                        saturate_pool(avg, self.qmin, self.qmax)
                    };
                }
            }
        }
    }
}

/// 16x8 global average pooling: one value per channel, the mean over every
/// pixel, rounded and clamped as in [`QAvgPool2D`] (C++
/// `QGlobalAvgPool2D<int16_t, int32_t>`). Any size gives the right average, as
/// there.
#[derive(Clone, Copy, Debug)]
pub struct QGlobalAvgPool2D {
    /// Lowest output value.
    pub qmin: i16,
    /// Highest output value.
    pub qmax: i16,
}

impl QGlobalAvgPool2D {
    /// One forward pass over an `H` x `W` x `C` input.
    pub fn forward<const H: usize, const W: usize, const C: usize>(
        &self,
        input: &[[[i16; C]; W]; H],
    ) -> [i16; C] {
        const {
            assert!(
                H > 0 && W > 0 && C > 0,
                "QGlobalAvgPool2D: every size must be above zero"
            )
        };
        if const { !averages_in_32_bits(H, H, W, W, MAX_POOL_TAPS) } {
            let mut output = [0i16; C];
            for (c, out) in output.iter_mut().enumerate() {
                *out = saturate_pool(wide_mean(input, (0, W), c), self.qmin, self.qmax);
            }
            return output;
        }
        let area = const { H.wrapping_mul(W) as i32 };
        let mut sums = [0i32; C];
        for pixel in input.iter().flatten() {
            for (sum, &x) in sums.iter_mut().zip(pixel) {
                *sum = sum.wrapping_add(i32::from(x));
            }
        }
        sums.map(|sum| saturate_pool(rounded_divide(sum, area), self.qmin, self.qmax))
    }
}

/// One [`QAdd`] input's rescaling, `multiply_by_quantized_multiplier((q -
/// zp) << left_shift, m, e)`, as one rounding (C++ `FastAddInputWide`): with
/// `x2 = (q - zp) << (left_shift + 1)`, the two roundings of the reference
/// compose into the high word of `x2 * m + 2^31 + 2^32 * (2^(e-1) - [x2 <
/// 0])`, shifted right by `e`. Valid for `m >= 0`, `0 <= e <= 31`, `0 <=
/// left_shift <= 29` and `x2` in `i32` for every int16 `q`, which TFLite's
/// int16 ADD (zero points 0, left shift 15) meets; the product and nudge stay
/// inside 64 bits there. The unit test `fast_add_input_equals_reference`
/// compares it with the reference over every int16 input.
#[derive(Clone, Copy, Debug)]
struct FastAddInput {
    zero_point: i32,
    left_shift2: u32,
    multiplier: i32,
    nudge_high: u32,
    negative_step: u32,
    shift: u32,
    /// `Some(left_shift - 1)` when the rescaling is exactly a halving
    /// (zero point 0, multiplier 2^30, shift 0, left shift at least 1):
    /// then it is `q << (left_shift - 1)`, nothing to round.
    half: Option<u32>,
}

impl FastAddInput {
    fn new(zero_point: i16, left_shift: i32, multiplier: i32, shift: i32) -> Option<Self> {
        if multiplier < 0 || !(0..=31).contains(&shift) || !(0..=29).contains(&left_shift) {
            return None;
        }
        let zp = i64::from(zero_point);
        let scale = 1i64 << (left_shift + 1);
        let lowest = (i64::from(i16::MIN) - zp) * scale;
        let highest = (i64::from(i16::MAX) - zp) * scale;
        if lowest < i64::from(i32::MIN) || highest > i64::from(i32::MAX) {
            return None;
        }
        let half = (zero_point == 0 && multiplier == 1 << 30 && shift == 0 && left_shift >= 1)
            .then(|| (left_shift - 1) as u32);
        Some(FastAddInput {
            zero_point: zp as i32,
            left_shift2: (left_shift + 1) as u32,
            multiplier,
            nudge_high: if shift > 0 { 1 << (shift - 1) } else { 0 },
            negative_step: u32::from(shift > 0),
            shift: shift as u32,
            half,
        })
    }

    /// The shift that rescales this input exactly, if it is a halving.
    fn half_shift(&self) -> Option<u32> {
        self.half
    }

    #[inline]
    fn apply(&self, q: i16) -> i32 {
        // In range by construction: (q - zp) << (left_shift + 1) fits i32.
        let x2 = (i32::from(q) - self.zero_point).wrapping_shl(self.left_shift2);
        let negative = ((x2 as u32) >> 31) & self.negative_step;
        let nudge = (u64::from(self.nudge_high.wrapping_sub(negative)) << 32) | 0x8000_0000;
        let v = nudge.wrapping_add((i64::from(x2) * i64::from(self.multiplier)) as u64);
        ((v >> 32) as u32 as i32) >> (self.shift & 31)
    }
}

/// Element-wise addition of two int16 tensors with their own scales and
/// zero points (C++ `QAdd` with int16 storage; TFLite's int16 ADD, whose
/// `left_shift` is 15): the int8 [`QAdd`](crate::int8::QAdd)'s arithmetic
/// with an [`Requantizer32`] onto the int16 output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QAdd {
    /// Zero point of the first input (TFLite: 0).
    pub input_a_zero_point: i16,
    /// Zero point of the second input (TFLite: 0).
    pub input_b_zero_point: i16,
    /// Left shift applied to each input less its zero point before
    /// rescaling (TFLite: 15). A negative one is treated as 0; a shifted
    /// value beyond `i32` saturates.
    pub left_shift: i32,
    /// Q0.31 multiplier rescaling the first input to the common scale.
    pub input_a_multiplier: i32,
    /// Shift for `input_a_multiplier` (positive divides).
    pub input_a_shift: i32,
    /// Q0.31 multiplier rescaling the second input to the common scale.
    pub input_b_multiplier: i32,
    /// Shift for `input_b_multiplier`.
    pub input_b_shift: i32,
    /// Rescales the `i32` sum, which saturates, to the output.
    pub output_requantizer: Requantizer32,
}

impl QAdd {
    /// `out = a + b` element by element; the three tensors have the same
    /// shape (`[i16; N]`, `[[i16; C]; W]` or `[[[i16; C]; W]; H]`).
    pub fn forward<T: Tensor>(&self, a: &T, b: &T, out: &mut T) {
        self.add_elements(
            out.as_flat_mut()
                .iter_mut()
                .zip(a.as_flat())
                .zip(b.as_flat())
                .map(|((o, &x), &y)| (o, x, y)),
        );
    }

    /// `a = a + b` element by element: [`forward`](Self::forward) with its
    /// result written over the first input, as tinymind (C++)'s generated
    /// models run an addition whose first input dies there. Each element is
    /// read before it is written, so the result equals `forward`'s.
    pub fn forward_in_place<T: Tensor>(&self, a: &mut T, b: &T) {
        self.add_elements(a.as_flat_mut().iter_mut().zip(b.as_flat()).map(|(o, &y)| {
            let x = *o;
            (o, x, y)
        }));
    }

    /// `b = a + b` element by element: [`forward`](Self::forward) with its
    /// result written over the second input.
    pub fn forward_in_place_b<T: Tensor>(&self, a: &T, b: &mut T) {
        self.add_elements(b.as_flat_mut().iter_mut().zip(a.as_flat()).map(|(o, &x)| {
            let y = *o;
            (o, x, y)
        }));
    }

    /// The loop over (output slot, a, b) triples all three forms share.
    /// When both inputs' rescalings have a fast form ([`FastAddInput`],
    /// TFLite's int16 ADD always does), each is one 32x32 -> 64 multiply,
    /// or one shift for the input TFLite halves exactly; otherwise the
    /// reference arithmetic. The results are the same.
    #[inline(never)]
    fn add_elements<'o>(&self, elements: impl Iterator<Item = (&'o mut i16, i16, i16)>) {
        let rq = self.output_requantizer;
        let a = FastAddInput::new(
            self.input_a_zero_point,
            self.left_shift,
            self.input_a_multiplier,
            self.input_a_shift,
        );
        let b = FastAddInput::new(
            self.input_b_zero_point,
            self.left_shift,
            self.input_b_multiplier,
            self.input_b_shift,
        );
        if let (Some(a), Some(b)) = (a, b) {
            match (a.half_shift(), b.half_shift()) {
                (_, Some(hb)) => {
                    for (o, x, y) in elements {
                        *o = rq.apply(a.apply(x).wrapping_add(i32::from(y) << hb));
                    }
                }
                (Some(ha), None) => {
                    for (o, x, y) in elements {
                        *o = rq.apply((i32::from(x) << ha).wrapping_add(b.apply(y)));
                    }
                }
                (None, None) => {
                    for (o, x, y) in elements {
                        *o = rq.apply(a.apply(x).wrapping_add(b.apply(y)));
                    }
                }
            }
            return;
        }
        self.add_elements_reference(elements);
    }

    /// TFLite's arithmetic for any parameters. The two rescaled inputs can
    /// each lie anywhere in `i32`, so their sum stops at its ends, as
    /// `int8::QAdd`'s does. Inputs with a fast form are within 2^30, and
    /// their sum always fits.
    fn add_elements_reference<'o>(&self, elements: impl Iterator<Item = (&'o mut i16, i16, i16)>) {
        let shift = self.left_shift.max(0).unsigned_abs();
        let scale = |x: i16, zp: i16, m: i32, s: i32| {
            multiply_by_quantized_multiplier(
                saturating_shl(i32::from(x) - i32::from(zp), shift),
                m,
                s,
            )
        };
        for (o, x, y) in elements {
            let sa = scale(
                x,
                self.input_a_zero_point,
                self.input_a_multiplier,
                self.input_a_shift,
            );
            let sb = scale(
                y,
                self.input_b_zero_point,
                self.input_b_multiplier,
                self.input_b_shift,
            );
            *o = self.output_requantizer.apply(sa.saturating_add(sb));
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// An int16 tensor [`QAdd`] can add: `[i16; N]`, `[[i16; C]; W]` or
/// `[[[i16; C]; W]; H]`. Sealed.
pub trait Tensor: sealed::Sealed {
    /// The elements in memory order.
    fn as_flat(&self) -> &[i16];
    /// The elements in memory order, mutable.
    fn as_flat_mut(&mut self) -> &mut [i16];
}

impl<const N: usize> sealed::Sealed for [i16; N] {}
impl<const N: usize> Tensor for [i16; N] {
    fn as_flat(&self) -> &[i16] {
        self
    }
    fn as_flat_mut(&mut self) -> &mut [i16] {
        self
    }
}

impl<const W: usize, const C: usize> sealed::Sealed for [[i16; C]; W] {}
impl<const W: usize, const C: usize> Tensor for [[i16; C]; W] {
    fn as_flat(&self) -> &[i16] {
        self.as_flattened()
    }
    fn as_flat_mut(&mut self) -> &mut [i16] {
        self.as_flattened_mut()
    }
}

impl<const H: usize, const W: usize, const C: usize> sealed::Sealed for [[[i16; C]; W]; H] {}
impl<const H: usize, const W: usize, const C: usize> Tensor for [[[i16; C]; W]; H] {
    fn as_flat(&self) -> &[i16] {
        self.as_flattened().as_flattened()
    }
    fn as_flat_mut(&mut self) -> &mut [i16] {
        self.as_flattened_mut().as_flattened_mut()
    }
}

/// Entries in an int16 activation table: 512 base values and one more for
/// the slope of the last interval.
pub const LUT_SIZE: usize = 513;

/// Two's-complement wrap to `i16`, as TFLite's int16 arithmetic does.
#[inline]
fn wrap16(v: i32) -> i32 {
    i32::from(v as i16)
}

/// Look up an int16 input in a 513-entry table (C++ `qApplyLUT16`, TFLite's
/// `LUTLookup`): the top 9 bits of the input pick an interval, the low 7
/// interpolate along it, rounding half up, with TFLite's int16 wrap of the
/// slope. `calibration::build_sigmoid_lut` and `build_tanh_lut` build
/// tables.
///
/// ```
/// use tinymind::int16x8::{apply_lut, LUT_SIZE};
///
/// // The identity table: entry i holds the input at its knot, -32768 + 128 i.
/// let lut: [i16; LUT_SIZE] = core::array::from_fn(|i| (-32768 + 128 * i as i32).min(32767) as i16);
/// assert_eq!(apply_lut(1234, &lut), 1234);
/// ```
pub fn apply_lut(x: i16, lut: &[i16; LUT_SIZE]) -> i16 {
    let biased = (i32::from(x) + 32768) as u32;
    let index = (biased >> 7) as usize; // 0..=511
    let offset = (biased & 0x7F) as i32;
    let base = lut.get(index).copied().map_or(0, i32::from);
    let next = lut.get(index + 1).copied().map_or(0, i32::from);
    let slope = wrap16(next - base);
    let delta = (slope * offset + 64) >> 7;
    wrap16(base + delta) as i16
}

/// The rescaled input of [`sigmoid_int16`] and [`tanh_int16`] (C++
/// `detail::sigmoidInt16Input`): `x * multiplier`, rounded half up and
/// shifted right by `shift`, where a shift outside `0..=31` counts as the nearer
/// end. The product of an `i16` and a multiplier below 2^15 fits an `i32`, with
/// the rounding term of any such shift; other multipliers take 64 bits.
#[inline]
fn sigmoid_int16_input(x: i16, multiplier: i32, shift: i32) -> i32 {
    if !(0..=32767).contains(&multiplier) || !(0..=31).contains(&shift) {
        return sigmoid_int16_input_wide(x, multiplier, shift);
    }
    let round = if shift > 0 { 1i32 << (shift - 1) } else { 0 };
    // `>>` on i32 is arithmetic: the floor the C++ writes out by hand.
    (i32::from(x) * multiplier).wrapping_add(round) >> shift
}

/// [`sigmoid_int16_input`] for any multiplier and shift (C++
/// `detail::sigmoidInt16InputWide`): exact, and limited to `i32::MAX` either
/// way, far past the end of the table.
#[inline(never)]
fn sigmoid_int16_input_wide(x: i16, multiplier: i32, shift: i32) -> i32 {
    let shift = shift.clamp(0, 31) as u32;
    let round = if shift > 0 { 1i64 << (shift - 1) } else { 0 };
    let scaled = (i64::from(x) * i64::from(multiplier)).wrapping_add(round) >> shift;
    let limit = i64::from(i32::MAX);
    scaled.max(-limit).min(limit) as i32
}

/// int16 sigmoid, bit-exact with TFLite Micro's int16 LOGISTIC
/// (`reference_integer_ops::Logistic`; C++ `qSigmoidInt16`): input zero
/// point 0, output scale 2^-15 and zero point 0. The input is rescaled by
/// (`multiplier`, `shift`) so that 2^9 steps are 1/24, its magnitude
/// interpolated in a 256-entry sigmoid table with the low 9 bits, and the
/// sign folded back in. `multiplier` and `shift` come from
/// `calibration::build_sigmoid_int16_params`. Any multiplier works, also one
/// whose product with `x` overflows TFLite Micro's `i32` (an input scale above
/// about 5.3); a shift outside `0..=31` counts as the nearer end.
///
/// ```
/// use tinymind::int16x8::sigmoid_int16;
///
/// // Input scale 2^-12 (8 / 32768), TFLite Micro's exact form: multiplier 3, shift 0.
/// assert_eq!(sigmoid_int16(0, 3, 0), 16384); // sigmoid(0) = 1/2
/// assert_eq!(sigmoid_int16(32767, 3, 0), 32757); // sigmoid(8) = 0.99966
/// assert_eq!(sigmoid_int16(-32768, 3, 0), 11); // sigmoid(-8) = 0.00034
/// ```
pub fn sigmoid_int16(x: i16, multiplier: i32, shift: i32) -> i16 {
    let input = sigmoid_int16_input(x, multiplier, shift);
    let magnitude = input.unsigned_abs();
    let index = (magnitude >> 9) as usize;
    let table = &sigmoid_table::SIGMOID_INT16;
    // Interpolates while index < 255 (index + 1 in the table), else the limit.
    let result = match (table.get(index), table.get(index + 1)) {
        (Some(&a), Some(&b)) => (u32::from(a) << 9).wrapping_add(
            (magnitude & 0x1FF).wrapping_mul(u32::from(b).wrapping_sub(u32::from(a))),
        ),
        _ => 0x7FFF << 10,
    };
    let result = if input >= 0 {
        result.wrapping_add(1 << 9)
    } else {
        (1u32 << 25).wrapping_sub(result).wrapping_add((1 << 9) - 1)
    };
    (result >> 10) as i16
}

/// int16 tanh, bit-exact with TFLite Micro's int16 TANH
/// (`reference_integer_ops::Tanh`; C++ `qTanhInt16`), from
/// [`sigmoid_int16`]'s table through `tanh(x) = 2 sigmoid(2x) - 1`: input zero
/// point 0, output scale 2^-15 and zero point 0, (`multiplier`, `shift`) from
/// `calibration::build_tanh_int16_params`, with [`sigmoid_int16`]'s range.
///
/// ```
/// use tinymind::int16x8::tanh_int16;
///
/// // Input scale 2^-11, TFLite Micro's exact form for TANH: multiplier 6, shift 0.
/// assert_eq!(tanh_int16(0, 6, 0), 0);
/// assert_eq!(tanh_int16(-32768, 6, 0), -32767); // tanh(-16)
/// assert_eq!(tanh_int16(1, 6, 0), 16); // tanh(2^-11) = 2^-11
/// ```
pub fn tanh_int16(x: i16, multiplier: i32, shift: i32) -> i16 {
    let input = sigmoid_int16_input(x, multiplier, shift);
    let magnitude = input.unsigned_abs();
    let index = (magnitude >> 8) as usize;
    let table = &sigmoid_table::SIGMOID_INT16;
    // At most 0xFFFF << 8, so the signed forms below stay inside i32.
    let result = match (table.get(index), table.get(index + 1)) {
        (Some(&a), Some(&b)) => (u32::from(a) << 8)
            .wrapping_add((magnitude & 0xFF).wrapping_mul(u32::from(b).wrapping_sub(u32::from(a))))
            as i32,
        _ => 0xFFFF << 8,
    };
    let result = if input >= 0 {
        result.wrapping_sub(1 << 23).wrapping_add(1 << 7)
    } else {
        result.wrapping_neg().wrapping_add((1 << 23) + (1 << 7) - 1)
    };
    // An arithmetic shift: the floor (the negative branch can go below 0).
    (result >> 8) as i16
}

/// int16 softmax over a row, bit-exact with TFLite's int16 SOFTMAX
/// (`reference_ops::SoftmaxInt16`; C++ `QSoftmaxInt16`): int16 input with
/// zero point 0, int16 output on `[0, 1)` with scale 2^-15 and zero point 0.
/// For each element `d = x - max` is rescaled by (`input_multiplier`,
/// `input_shift`) so that -65535 maps to -10, looked up in TFLite's exp
/// table over `[-10, 0]`, and multiplied by the reciprocal of the row's sum
/// from TFLite's `1 / (1 + x)` table; both tables are constants of the
/// crate. `calibration::build_softmax` derives the two parameters.
/// [`forward_micro`](Self::forward_micro) is TFLite Micro's int16 SOFTMAX
/// instead (C++ `QSoftmaxInt16` with `QSoftmaxInt16MicroTables`), whose
/// reciprocal table, built in float, differs in two entries.
///
/// ```
/// use tinymind::int16x8::QSoftmax;
///
/// // Input scale 10 / 65535 (beta 1): multiplier 2^30 with shift -1 is 1.0.
/// let softmax = QSoftmax { input_multiplier: 1 << 30, input_shift: -1 };
/// let mut out = [0i16; 2];
/// softmax.forward(&[0, 0], &mut out);
/// assert_eq!(out, [16384, 16384]); // one half each
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QSoftmax {
    /// Q0.31 multiplier of `input_scale * beta / (10 / 65535)`, at least 0; a
    /// negative one counts as 0, which gives every value the same share.
    pub input_multiplier: i32,
    /// Its shift (positive divides; TFLite's `input_left_shift` is
    /// `-input_shift`).
    pub input_shift: i32,
}

impl QSoftmax {
    /// The softmax of one row of `N` values into `output`, `N` in
    /// `1..65536` (checked at compile time).
    pub fn forward<const N: usize>(&self, input: &[i16; N], output: &mut [i16; N]) {
        self.forward_with(input, output, &softmax_tables::RECIPROCAL);
    }

    /// The softmax of one row as TFLite Micro computes it (C++
    /// `QSoftmaxInt16<Rows, N, QSoftmaxInt16MicroTables>`): the same
    /// parameters and exp table as [`forward`](Self::forward), and TFLite
    /// Micro's reciprocal table, which it builds in float (entries 160 and
    /// 294 one step apart from TFLite's). The TFLite importer uses it for a
    /// 16x8 model, so that model matches TFLite Micro bit for bit.
    pub fn forward_micro<const N: usize>(&self, input: &[i16; N], output: &mut [i16; N]) {
        self.forward_with(input, output, &softmax_tables::RECIPROCAL_MICRO);
    }

    #[inline(always)]
    fn forward_with<const N: usize>(
        &self,
        input: &[i16; N],
        output: &mut [i16; N],
        reciprocal_table: &[i16; LUT_SIZE],
    ) {
        const { assert!(N > 0 && N < 65536, "a row of 1 to 65535 values") };
        let max = input.iter().copied().max().map_or(0, i32::from);
        let multiplier = self.input_multiplier.max(0);
        let mut sum = 0i32;
        for (e, &x) in output.iter_mut().zip(input) {
            let scaled =
                multiply_by_quantized_multiplier(i32::from(x) - max, multiplier, self.input_shift);
            // x - max <= 0, so scaled <= 0 and adding 32767 cannot overflow.
            let centred = scaled.saturating_add(32767).max(-32768);
            *e = apply_lut(centred as i16, &softmax_tables::EXP);
            sum = sum.wrapping_add(i32::from(*e));
        }
        // The row's maximum contributes the table's top entry, 32767, so the
        // sum is at least that and headroom_plus_one is at most 17.
        let headroom_plus_one = (sum as u32).leading_zeros().clamp(1, 30);
        let shifted =
            (((sum as u32) << (headroom_plus_one - 1)).wrapping_add(1 << 13) >> 14) as i32;
        let centred_sum = (shifted - ((1 << 15) + (1 << 16))).clamp(-32768, 32767);
        let reciprocal = i32::from(apply_lut(centred_sum as i16, reciprocal_table));
        let right_shift = 31 - headroom_plus_one;
        let round = 1i32 << (right_shift - 1);
        for y in output.iter_mut() {
            let v = (i32::from(*y) * reciprocal).wrapping_add(round) >> right_shift;
            *y = v.clamp(0, 32767) as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fast input rescaling equals the reference's for every int16
    /// input, over TFLite's int16 parameters and random ones in its domain,
    /// and the exact halving equals it too.
    #[test]
    fn fast_add_input_equals_reference() {
        let reference = |q: i16, zp: i16, ls: i32, m: i32, sh: i32| {
            multiply_by_quantized_multiplier(
                saturating_shl(i32::from(q) - i32::from(zp), ls.max(0).unsigned_abs()),
                m,
                sh,
            )
        };
        let mut state = 5u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let fixed = [(0i16, 15, 1 << 30, 0), (0, 15, i32::MAX, 31), (0, 15, 0, 5)];
        let cases: [(i16, i32, i32, i32); 43] = core::array::from_fn(|i| {
            if let Some(&c) = fixed.get(i) {
                return c;
            }
            let ls = (next() % 16) as i32;
            let zp = if next() % 2 == 0 {
                0
            } else {
                ((next() >> 16) as i16) >> (ls + 1)
            };
            (zp, ls, (next() >> 1) as i32, (next() % 32) as i32)
        });
        let mut fast = 0;
        for (zp, ls, m, sh) in cases {
            let Some(f) = FastAddInput::new(zp, ls, m, sh) else {
                continue;
            };
            fast += 1;
            for q in i16::MIN..=i16::MAX {
                let want = reference(q, zp, ls, m, sh);
                assert_eq!(f.apply(q), want, "q {q} zp {zp} ls {ls} m {m} sh {sh}");
                if let Some(h) = f.half_shift() {
                    assert_eq!(i32::from(q) << h, want, "half q {q} ls {ls}");
                }
            }
        }
        assert!(fast >= 30, "{fast} cases in the fast domain");
    }

    /// Two rescaled inputs whose sum is past `i32` stop at its end, in all
    /// three forms; the wrapped sum gave -1 and -12768.
    #[test]
    fn add_saturates_the_sum() {
        let add = QAdd {
            input_a_zero_point: 0,
            input_b_zero_point: 0,
            left_shift: 16,
            input_a_multiplier: i32::MAX,
            input_a_shift: 0,
            input_b_multiplier: i32::MAX,
            input_b_shift: 0,
            output_requantizer: Requantizer32 {
                multiplier: 1 << 30,
                shift: 16,
                zero_point: 0,
                qmin: i16::MIN,
                qmax: i16::MAX,
            },
        };
        let x = [32767i16, 20000, -32768];
        let want = [16384i16, 16384, -16384];
        let mut y = [0i16; 3];
        add.forward(&x, &x, &mut y);
        assert_eq!(y, want);
        let mut a = x;
        add.forward_in_place(&mut a, &x);
        assert_eq!(a, want);
        let mut b = x;
        add.forward_in_place_b(&x, &mut b);
        assert_eq!(b, want);
    }

    /// The prepared requantizer ([`FastRequantizer`]) equals the 64-bit form
    /// wherever it applies: shifts around its range, multipliers, zero
    /// points and bounds at the edges and random, accumulators at the edges
    /// and random.
    #[test]
    fn wide_apply_equals_general() {
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut fast = 0u32;
        for shift in -2..=20 {
            for k in 0..40 {
                let multiplier = match k {
                    0 => 0,
                    1 => 1,
                    2 => 0x7FFF_7FFF,
                    3 => 0x7FFF_0000,
                    4 => i32::MAX,
                    5 => 1 << 30,
                    6 => -5,
                    7 => 0x0000_8000,
                    _ => (next() >> 1) as i32,
                };
                let zero_point = match k % 4 {
                    0 => 0,
                    1 => i16::MIN,
                    2 => i16::MAX,
                    _ => next() as i16,
                };
                let (qmin, qmax) = match k % 3 {
                    0 => (i16::MIN, i16::MAX),
                    1 => (-100, 3000),
                    _ => (next() as i16, next() as i16),
                };
                let rq = Requantizer {
                    multiplier,
                    shift,
                    zero_point,
                    qmin,
                    qmax,
                };
                for j in 0..300 {
                    let acc = match j {
                        0 => i32::MIN,
                        1 => i32::MAX,
                        2 => 0,
                        3 => -1,
                        4 => 0xFFFF,
                        5 => -0x10000,
                        _ => next() as i32 >> (next() % 32),
                    };
                    if let Some(y) = rq.apply_wide(acc) {
                        assert_eq!(
                            y,
                            rq.apply_general(i64::from(acc)),
                            "acc {acc} m {multiplier} shift {shift} zp {zero_point}"
                        );
                        fast += 1;
                    }
                }
            }
        }
        assert!(fast > 100_000, "{fast}");
    }

    /// The 32-bit requantizer form equals the 64-bit one wherever it applies:
    /// every shift, multipliers at the edges and random ones, accumulators
    /// at the edges and random ones.
    #[test]
    fn split_scale_equals_scale() {
        let mut state = 3u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut checked = 0u32;
        for shift in -16..=50 {
            for k in 0..40 {
                let multiplier = match k {
                    0 => 0,
                    1 => 1,
                    2 => 0x7FFF_7FFF,
                    3 => 0x7FFF_0000,
                    4 => i32::MAX,
                    5 => 1 << 30,
                    6 => -5,
                    _ => (next() >> 1) as i32,
                };
                let rq = Requantizer {
                    multiplier,
                    shift,
                    zero_point: 0,
                    qmin: i16::MIN,
                    qmax: i16::MAX,
                };
                for j in 0..200 {
                    let acc = match j {
                        0 => i32::MIN,
                        1 => i32::MAX,
                        2 => 0,
                        3 => -1,
                        4 => 0xFFFF,
                        5 => -0x10000,
                        _ => next() as i32 >> (next() % 32),
                    };
                    if let Some(v) = rq.scale_split(acc) {
                        assert_eq!(
                            v,
                            rq.scale(i64::from(acc)),
                            "acc {acc} m {multiplier} shift {shift}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100_000, "{checked}");
    }

    /// Both convolution paths (the gathered window up to 255 taps, tap by
    /// tap above) and both depthwise paths equal a direct i64 sum, with
    /// padding, strides, and zero points 0 and not.
    #[test]
    #[allow(clippy::needless_range_loop)] // the reference indexes as the definition reads
    fn conv_paths_equal_direct_sum() {
        let mut state = 9u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        fn check<const C: usize, const K: usize, const F: usize>(next: &mut impl FnMut() -> u32) {
            const H: usize = 5;
            const OH: usize = 3; // (5 + 1 + 1 - K) / 2 + 1 for K = 3
            let input: [[[i16; C]; H]; H] = core::array::from_fn(|_| {
                core::array::from_fn(|_| core::array::from_fn(|_| (next() >> 16) as i16))
            });
            let weights: [[[[i8; C]; K]; K]; F] = core::array::from_fn(|_| {
                core::array::from_fn(|_| {
                    core::array::from_fn(|_| core::array::from_fn(|_| (next() >> 24) as i8))
                })
            });
            let biases: [i64; F] = core::array::from_fn(|_| i64::from(next() as i32) >> 4);
            let rq = Requantizer {
                multiplier: 1 << 30,
                shift: 20,
                zero_point: 0,
                qmin: i16::MIN,
                qmax: i16::MAX,
            };
            for zp in [0i16, -1234] {
                let layer: QConv2D<'_, C, K, K, F, 2, 2, 1, 1, 1, 1> = QConv2D {
                    weights: &weights,
                    biases: Some(&biases),
                    input_zero_point: zp,
                    requantizer: rq,
                };
                let mut out = [[[0i16; F]; OH]; OH];
                layer.forward(&input, &mut out);
                for (oh, row) in out.iter().enumerate() {
                    for (ow, px) in row.iter().enumerate() {
                        for (f, &y) in px.iter().enumerate() {
                            let mut acc = biases[f];
                            for kh in 0..K {
                                for kw in 0..K {
                                    let (r, c) =
                                        ((oh * 2 + kh) as isize - 1, (ow * 2 + kw) as isize - 1);
                                    if r < 0 || c < 0 || r >= H as isize || c >= H as isize {
                                        continue;
                                    }
                                    for ch in 0..C {
                                        let x = i64::from(input[r as usize][c as usize][ch])
                                            - i64::from(zp);
                                        acc += x * i64::from(weights[f][kh][kw][ch]);
                                    }
                                }
                            }
                            assert_eq!(y, rq.apply(acc), "C {C} zp {zp}");
                        }
                    }
                }
            }
        }
        check::<2, 3, 3>(&mut next); // 18 taps: gathered
        check::<29, 3, 2>(&mut next); // 261 taps: tap by tap
    }

    /// Both in-place additions equal `forward`.
    #[test]
    fn in_place_add_equals_forward() {
        let mut state = 11u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for _ in 0..16 {
            let add = QAdd {
                input_a_zero_point: (next() >> 24) as u8 as i8 as i16,
                input_b_zero_point: (next() >> 24) as u8 as i8 as i16,
                left_shift: 15,
                input_a_multiplier: (1 << 30) + (next() >> 2) as i32,
                input_a_shift: (next() % 4) as i32,
                input_b_multiplier: (1 << 30) + (next() >> 2) as i32,
                input_b_shift: (next() % 4) as i32,
                output_requantizer: Requantizer32 {
                    multiplier: (1 << 30) + (next() >> 2) as i32,
                    shift: (next() % 20) as i32,
                    zero_point: 0,
                    qmin: -32768,
                    qmax: 32767,
                },
            };
            let a: [[i16; 3]; 5] =
                core::array::from_fn(|_| core::array::from_fn(|_| (next() >> 16) as i16));
            let b: [[i16; 3]; 5] =
                core::array::from_fn(|_| core::array::from_fn(|_| (next() >> 16) as i16));
            let mut sum = [[0i16; 3]; 5];
            add.forward(&a, &b, &mut sum);
            let mut in_a = a;
            add.forward_in_place(&mut in_a, &b);
            assert_eq!(in_a, sum);
            let mut in_b = b;
            add.forward_in_place_b(&a, &mut in_b);
            assert_eq!(in_b, sum);
        }
    }
}
