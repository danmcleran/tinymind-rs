//! Forward-only test-time adaptation of int8 convolutions, ported from
//! tinymind (C++) `cpp/qtta.hpp`; the method is described on [`QTtaAdapter`].

use core::num::{NonZeroU32, NonZeroU64};

use super::Requantizer;
use super::conv::{QConv2DPerChannel, QDepthwiseConv2D, QPointwiseConv2DPerChannel, window_fits};

/// Per-channel clean-data statistics of a layer's int32 accumulator, as
/// [`QTtaCalibrator`] measures them: `mean_q16` is the mean of per-frame
/// means with 16 fractional bits, `var_q8` the mean of per-frame variances
/// with 8 fractional bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QTtaTargets<const CH: usize> {
    /// Mean of the per-frame means, Q16.
    pub mean_q16: [i64; CH],
    /// Mean of the per-frame variances, Q8.
    pub var_q8: [i64; CH],
}

impl<const CH: usize> QTtaTargets<CH> {
    /// All zero.
    pub const fn new() -> Self {
        Self {
            mean_q16: [0; CH],
            var_q8: [0; CH],
        }
    }
}

impl<const CH: usize> Default for QTtaTargets<CH> {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) mod sealed {
    use super::Requantizer;

    /// How to recompute one channel's accumulator at one output pixel.
    pub trait Kernel<const CH: usize> {
        const INPUT_CHANNELS: usize;
        const KH: usize;
        const KW: usize;
        const SH: usize;
        const SW: usize;
        const PT: usize;
        const PB: usize;
        const PL: usize;
        const PR: usize;
        /// The layer's requantizers and biases.
        fn parameters(&self) -> (&[Requantizer; CH], Option<&[i32; CH]>);
        /// `bias + sum (x - zp) w` of `channel` at output (`oh`, `ow`) of a
        /// `h` x `w` input held flat, held at the ends of `i32` as the
        /// layer's own is.
        #[allow(clippy::too_many_arguments)]
        fn accumulate(
            &self,
            input: &[i8],
            h: usize,
            w: usize,
            oh: usize,
            ow: usize,
            channel: usize,
            bias: i32,
        ) -> i32;
    }
}

/// A layer [`QTtaAdapter`] and [`QTtaCalibrator`] can observe, with `CH`
/// output channels: [`QConv2DPerChannel`], [`QDepthwiseConv2D`] and
/// [`QPointwiseConv2DPerChannel`]. Sealed: the crate implements it.
pub trait TtaLayer<const CH: usize>: sealed::Kernel<CH> {}

/// One input tap's flat offset at padded position (`row`, `column`), or
/// `None` in the padding.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tap_offset(
    row: usize,
    column: usize,
    pad_top: usize,
    pad_left: usize,
    h: usize,
    w: usize,
    channels: usize,
) -> Option<usize> {
    let r = row.checked_sub(pad_top)?;
    let c = column.checked_sub(pad_left)?;
    if r >= h || c >= w {
        return None;
    }
    r.checked_mul(w)?.checked_add(c)?.checked_mul(channels)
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
> sealed::Kernel<F> for QConv2DPerChannel<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR>
{
    const INPUT_CHANNELS: usize = C;
    const KH: usize = KH;
    const KW: usize = KW;
    const SH: usize = SH;
    const SW: usize = SW;
    const PT: usize = PT;
    const PB: usize = PB;
    const PL: usize = PL;
    const PR: usize = PR;

    fn parameters(&self) -> (&[Requantizer; F], Option<&[i32; F]>) {
        (self.requantizers, self.biases)
    }

    fn accumulate(
        &self,
        input: &[i8],
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
        channel: usize,
        bias: i32,
    ) -> i32 {
        let zero_point = i32::from(self.input_zero_point);
        let mut acc = 0i32;
        let Some(filter) = self.weights.get(channel) else {
            return bias;
        };
        for (kh, row) in filter.iter().enumerate() {
            for (kw, taps) in row.iter().enumerate() {
                let Some(start) = tap_offset(oh * SH + kh, ow * SW + kw, PT, PL, h, w, C) else {
                    continue;
                };
                let Some(x) = input.get(start..) else {
                    continue;
                };
                for (&x, &w) in x.iter().zip(taps) {
                    acc = acc.wrapping_add((i32::from(x) - zero_point) * i32::from(w));
                }
            }
        }
        bias.saturating_add(acc)
    }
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
> TtaLayer<F> for QConv2DPerChannel<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR>
{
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
> sealed::Kernel<C> for QDepthwiseConv2D<'_, C, KH, KW, SH, SW, PT, PB, PL, PR>
{
    const INPUT_CHANNELS: usize = C;
    const KH: usize = KH;
    const KW: usize = KW;
    const SH: usize = SH;
    const SW: usize = SW;
    const PT: usize = PT;
    const PB: usize = PB;
    const PL: usize = PL;
    const PR: usize = PR;

    fn parameters(&self) -> (&[Requantizer; C], Option<&[i32; C]>) {
        (self.requantizers, self.biases)
    }

    fn accumulate(
        &self,
        input: &[i8],
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
        channel: usize,
        bias: i32,
    ) -> i32 {
        let zero_point = i32::from(self.input_zero_point);
        let mut acc = 0i32;
        let Some(kernel) = self.weights.get(channel) else {
            return bias;
        };
        for (kh, row) in kernel.iter().enumerate() {
            for (kw, &weight) in row.iter().enumerate() {
                let Some(x) = tap_offset(oh * SH + kh, ow * SW + kw, PT, PL, h, w, C)
                    .and_then(|start| start.checked_add(channel))
                    .and_then(|index| input.get(index))
                else {
                    continue;
                };
                acc = acc.wrapping_add((i32::from(*x) - zero_point) * i32::from(weight));
            }
        }
        bias.saturating_add(acc)
    }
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
> TtaLayer<C> for QDepthwiseConv2D<'_, C, KH, KW, SH, SW, PT, PB, PL, PR>
{
}

impl<const C: usize, const F: usize> sealed::Kernel<F> for QPointwiseConv2DPerChannel<'_, C, F> {
    const INPUT_CHANNELS: usize = C;
    const KH: usize = 1;
    const KW: usize = 1;
    const SH: usize = 1;
    const SW: usize = 1;
    const PT: usize = 0;
    const PB: usize = 0;
    const PL: usize = 0;
    const PR: usize = 0;

    fn parameters(&self) -> (&[Requantizer; F], Option<&[i32; F]>) {
        (self.requantizers, self.biases)
    }

    fn accumulate(
        &self,
        input: &[i8],
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
        channel: usize,
        bias: i32,
    ) -> i32 {
        let zero_point = i32::from(self.input_zero_point);
        let mut acc = 0i32;
        let (Some(start), Some(weights)) =
            (tap_offset(oh, ow, 0, 0, h, w, C), self.weights.get(channel))
        else {
            return bias;
        };
        let Some(x) = input.get(start..) else {
            return bias;
        };
        for (&x, &w) in x.iter().zip(weights) {
            acc = acc.wrapping_add((i32::from(x) - zero_point) * i32::from(w));
        }
        bias.saturating_add(acc)
    }
}

impl<const C: usize, const F: usize> TtaLayer<F> for QPointwiseConv2DPerChannel<'_, C, F> {}

/// The most output pixels a frame's statistics take: the sum of so many
/// deviations, each below 2^32 in magnitude, fits an `i64`.
const MAX_SAMPLES: u64 = 1 << 31;

/// Whether `STEP` samples at least two of the `OH` x `OW` output pixels
/// (one has no variance), and at most [`MAX_SAMPLES`].
const fn samples_fit(oh: usize, ow: usize, step: usize) -> bool {
    match oh.checked_mul(ow) {
        Some(pixels) => {
            step > 0 && pixels.div_ceil(step) >= 2 && pixels.div_ceil(step) as u64 <= MAX_SAMPLES
        }
        None => false,
    }
}

/// How many of the `OH` x `OW` output pixels `STEP` samples, for sizes that
/// [`samples_fit`] accepts.
const fn samples(oh: usize, ow: usize, step: usize) -> NonZeroU32 {
    let step = if step > 0 { step } else { 1 };
    match NonZeroU32::new(oh.saturating_mul(ow).div_ceil(step) as u32) {
        Some(count) => count,
        None => NonZeroU32::MIN,
    }
}

/// Whether a `C`-channel `H` x `W` input gives the layer an `OH` x `OW`
/// output.
const fn geometry_fits<
    L: TtaLayer<CH>,
    const CH: usize,
    const C: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
>() -> bool {
    C == L::INPUT_CHANNELS
        && window_fits(H, L::KH, L::SH, L::PT, L::PB, OH)
        && window_fits(W, L::KW, L::SW, L::PL, L::PR, OW)
}

/// `x * 2^-k` rounded half away from zero.
pub(crate) fn shift_round(x: i64, k: u32) -> i64 {
    if k == 0 {
        return x;
    }
    let half = 1u64.checked_shl(k - 1).unwrap_or(0);
    let m = x
        .unsigned_abs()
        .wrapping_add(half)
        .checked_shr(k)
        .unwrap_or(0) as i64;
    if x < 0 { m.wrapping_neg() } else { m }
}

/// `n / d` rounded half away from zero.
pub(crate) fn div_round(n: i64, d: NonZeroU64) -> i64 {
    let m = (n.unsigned_abs().wrapping_add(d.get() / 2) / d) as i64;
    if n < 0 { m.wrapping_neg() } else { m }
}

/// `floor(sqrt(x))`, bit by bit: no division.
pub(crate) fn sqrt_u64(mut x: u64) -> u64 {
    let mut root = 0u64;
    let mut bit = 1u64 << 62;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        if x >= root + bit {
            x -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

fn saturate_i32(x: i64) -> i32 {
    if x > i64::from(i32::MAX) {
        i32::MAX
    } else if x < i64::from(i32::MIN) {
        i32::MIN
    } else {
        x as i32
    }
}

/// The ends of `i32`, Q16.
const LOWEST_MEAN_Q16: i64 = (i32::MIN as i64) * 65536;
const HIGHEST_MEAN_Q16: i64 = (i32::MAX as i64) * 65536;

/// A Q16 mean limited to those `i32` accumulators can have.
const fn limit_mean(mean_q16: i64) -> i64 {
    if mean_q16 > HIGHEST_MEAN_Q16 {
        HIGHEST_MEAN_Q16
    } else if mean_q16 < LOWEST_MEAN_Q16 {
        LOWEST_MEAN_Q16
    } else {
        mean_q16
    }
}

/// Limits statistics to the nearest a channel can have: means within `i32`,
/// no negative variance. Out of line and on slices, so adapters share one
/// copy.
#[inline(never)]
const fn limit_statistics(mut mean_q16: &mut [i64], mut var_q8: &mut [i64]) {
    while let (Some((mean, means)), Some((var, variances))) =
        (mean_q16.split_first_mut(), var_q8.split_first_mut())
    {
        *mean = limit_mean(*mean);
        if *var < 0 {
            *var = 0;
        }
        (mean_q16, var_q8) = (means, variances);
    }
}

/// A frame's number of sampled pixels, as a divisor: `x / count` and `x %
/// count`.
pub(crate) trait Count: Copy {
    fn get(self) -> u64;
    fn divide(self, x: u64) -> (u64, u64);
}

/// `2^k` pixels. On Cortex-M0+ a 64-bit division takes several hundred
/// cycles, and most output grids sample a power of two.
#[derive(Clone, Copy)]
pub(crate) struct PowerOfTwo(pub(crate) u32);

impl Count for PowerOfTwo {
    #[inline(always)]
    fn get(self) -> u64 {
        1 << (self.0 & 63)
    }
    #[inline(always)]
    fn divide(self, x: u64) -> (u64, u64) {
        (x >> (self.0 & 63), x & (self.get() - 1))
    }
}

impl Count for NonZeroU64 {
    #[inline(always)]
    fn get(self) -> u64 {
        NonZeroU64::get(self)
    }
    #[inline(always)]
    fn divide(self, x: u64) -> (u64, u64) {
        (x / self, x % self)
    }
}

/// The quotient of `carries * 2^64 + squares - whole * factor` by `count`,
/// less its lower 32 bits, and what is left of the dividend. The difference
/// is not negative and the quotient fits 64 bits. Only a sum of squares of
/// 2^64 or more gets here, so this is out of line.
#[cold]
#[inline(never)]
fn wide_quotient<N: Count>(
    squares: u64,
    carries: u32,
    whole: u32,
    factor: u64,
    count: N,
) -> (u64, u64) {
    let low_product = u64::from(whole) * (factor & 0xFFFF_FFFF);
    let high_product = u64::from(whole) * (factor >> 32) + (low_product >> 32);
    let product = u64::from(whole).wrapping_mul(factor);
    let (difference, borrow) = squares.overflowing_sub(product);
    let over = u64::from(carries)
        .wrapping_sub(high_product >> 32)
        .wrapping_sub(u64::from(borrow));
    let high = (over << 32).wrapping_add(difference >> 32);
    let (quotient, rest) = count.divide(high);
    (quotient << 32, (rest << 32) | (difference & 0xFFFF_FFFF))
}

/// The mean (Q16) and variance (Q8) of `count` deviations, each below 2^32 in
/// magnitude, from their sum and the sum of their squares, which is `carries *
/// 2^64 + squares`. `count` is at most [`MAX_SAMPLES`]. The variance is right
/// to two units of Q8 however far the mean is from 0, and `i64::MAX` when it
/// does not fit. Out of line, so every layer shares one copy for the powers of two
/// and one for the other counts.
#[inline(never)]
pub(crate) fn mean_and_variance<N: Count>(
    sum: i64,
    squares: u64,
    carries: u32,
    count: N,
) -> (i64, i64) {
    let half = count.get() / 2;
    // The mean's magnitude: whole + part / count, or in Q16
    // whole * 2^16 + part_q16.
    let sum_mag = sum.unsigned_abs();
    let (whole, part) = count.divide(sum_mag);
    let whole = whole as u32;
    let (part_q16, _) = count.divide(part * 65536 + half);
    let mean_mag = (u64::from(whole) * 65536 + part_q16) as i64;
    let mean_q16 = if sum < 0 { -mean_mag } else { mean_mag };

    // Squares around whole instead of 0: their sum is smaller by
    // whole * factor, exactly.
    let factor = sum_mag.wrapping_add(part);
    let (high, around) = if carries == 0 {
        (
            0,
            squares.wrapping_sub(u64::from(whole).wrapping_mul(factor)),
        )
    } else {
        wide_quotient(squares, carries, whole, factor, count)
    };
    let (low, rest) = count.divide(around);
    let square = high.wrapping_add(low);

    // From a mean square of 2^55 on, the variance does not fit in Q8.
    if square >= 1 << 55 {
        return (mean_q16, i64::MAX);
    }

    // The variance is that mean square less (part / count)^2.
    let square_q8 = square * 256 + count.divide(rest * 256 + half).0;
    let part_q8 = (part_q16 * part_q16 + (1 << 23)) >> 24;
    let variance = square_q8.saturating_sub(part_q8);
    (mean_q16, i64::try_from(variance).unwrap_or(i64::MAX))
}

/// One channel's statistics over one frame: the mean of the sampled
/// accumulators (Q16) and their variance (Q8). `center` is any value near the
/// mean; deviations from it are what get squared. It is limited to `i32`, as
/// the accumulators are, so a deviation is below 2^32 in magnitude.
#[allow(clippy::too_many_arguments)]
fn frame_statistics<
    L: TtaLayer<CH>,
    const CH: usize,
    const OH: usize,
    const OW: usize,
    const STEP: usize,
>(
    layer: &L,
    input: &[i8],
    h: usize,
    w: usize,
    channel: usize,
    bias: i32,
    center: i64,
) -> (i64, i64) {
    let center = i64::from(saturate_i32(center));
    let mut sum = 0i64;
    let mut squares = 0u64;
    let mut carries = 0u32; // of 2^64 out of squares
    let pixels = OH.saturating_mul(OW);
    let mut p = 0;
    while p < pixels {
        let oh = p.checked_div(OW).unwrap_or(0);
        let ow = p.checked_rem(OW).unwrap_or(0);
        let d = i64::from(layer.accumulate(input, h, w, oh, ow, channel, bias)) - center;
        sum = sum.wrapping_add(d);
        let m = u64::from(d.unsigned_abs() as u32);
        let (total, carry) = squares.overflowing_add(m * m);
        squares = total;
        carries = carries.wrapping_add(u32::from(carry));
        p = p.saturating_add(STEP.max(1));
    }
    let count = const { samples(OH, OW, STEP) };
    let (mean_dev_q16, var_q8) = if const { samples(OH, OW, STEP).is_power_of_two() } {
        mean_and_variance(sum, squares, carries, PowerOfTwo(count.trailing_zeros()))
    } else {
        mean_and_variance(sum, squares, carries, NonZeroU64::from(count))
    };
    (center * 65536 + mean_dev_q16, var_q8)
}

/// Smallest adapted scale, Q16: 1/16.
const MIN_SCALE_Q16: u64 = 1 << 12;
/// Largest adapted scale, Q16: 8.
const MAX_SCALE_Q16: u64 = 8 << 16;

/// `a = sqrt(target_var / running_var)` in Q16, clamped to
/// [`MIN_SCALE_Q16`, `MAX_SCALE_Q16`]; 0 when the target variance is not
/// positive.
pub(crate) fn scale_q16(target_var: i64, running_var: i64) -> u64 {
    if target_var <= 0 {
        return 0;
    }
    let mut num = target_var as u64;
    let mut den = if running_var > 0 {
        running_var as u64
    } else {
        0
    };
    // Keep num << 32 inside u64.
    while num >= 1 << 30 {
        num >>= 1;
        den >>= 1;
    }
    // a >= 8: the clamp decides. This also rules out den == 0.
    let Some(d) = NonZeroU64::new(den).filter(|_| den > num >> 6) else {
        return MAX_SCALE_Q16;
    };
    let a = sqrt_u64(((num << 32) + den / 2) / d);
    a.clamp(MIN_SCALE_Q16, MAX_SCALE_Q16)
}

/// One channel's adapted requantizer and bias: the source multiplier times
/// `a` (Q16), renormalized, and `bias + target_mean / a - running_mean`.
/// Out of line, so a model with several adapted layers holds one copy.
#[inline(never)]
pub(crate) fn adapt_channel(
    source: &Requantizer,
    source_bias: i32,
    a: u64,
    target_mean_q16: i64,
    running_mean_q16: i64,
) -> (Requantizer, i32) {
    let mut adapted = *source;
    let Some(a) = NonZeroU64::new(a) else {
        return (adapted, source_bias);
    };
    if source.multiplier <= 0 {
        return (adapted, source_bias);
    }
    // multiplier * a, renormalized into [2^30, 2^31) with the shift adjusted
    // to match: a Q16 product kept at 47 bits until the final rounding.
    let mut product = (source.multiplier as u64).wrapping_mul(a.get());
    if product == 0 {
        return (adapted, source_bias);
    }
    let mut shift = source.shift;
    while product >= 1 << 47 {
        product = (product >> 1) + (product & 1);
        shift = shift.saturating_sub(1);
    }
    while product < 1 << 46 {
        product <<= 1;
        shift = shift.saturating_add(1);
    }
    let mut multiplier = (product + (1 << 15)) >> 16;
    if multiplier == 1 << 31 {
        multiplier >>= 1;
        shift = shift.saturating_sub(1);
    }
    if shift > 31 {
        adapted.multiplier = 0;
        adapted.shift = 0;
    } else {
        adapted.multiplier = multiplier as i32;
        adapted.shift = shift.max(-31);
    }

    // bias' = bias + target_mean / a - running_mean, Q16 until the end.
    let target_mean_q16 = limit_mean(target_mean_q16);
    let tm = target_mean_q16.unsigned_abs();
    let scaled_mag = (tm / a)
        .wrapping_mul(65536)
        .wrapping_add(((tm % a).wrapping_mul(65536).wrapping_add(a.get() / 2)) / a);
    let scaled_q16 = if target_mean_q16 < 0 {
        (scaled_mag as i64).wrapping_neg()
    } else {
        scaled_mag as i64
    };
    let delta = shift_round(scaled_q16.wrapping_sub(running_mean_q16), 16);
    (
        adapted,
        saturate_i32(i64::from(source_bias).saturating_add(delta)),
    )
}

/// Measures a layer's clean-data targets (tinymind (C++) `QTTACalibrator`):
/// [`observe`](Self::observe) once per clean frame with the layer on its
/// source requantizers and biases; [`targets`](Self::targets) then holds the
/// averages over every frame seen. `CH` is the layer's output channel count,
/// `OH` x `OW` its output grid and `STEP` the pixel step, the adapter's.
/// Unless `STEP` samples from 2 to 2^31 of the output pixels, it does not
/// compile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QTtaCalibrator<const CH: usize, const OH: usize, const OW: usize, const STEP: usize = 1>
{
    /// The averages so far.
    pub targets: QTtaTargets<CH>,
    /// Frames observed (saturates at `u32::MAX`).
    pub frames: u32,
}

impl<const CH: usize, const OH: usize, const OW: usize, const STEP: usize>
    QTtaCalibrator<CH, OH, OW, STEP>
{
    /// No frames yet.
    pub const fn new() -> Self {
        const {
            assert!(
                samples_fit(OH, OW, STEP),
                "QTtaCalibrator: STEP must sample 2 to 2^31 output pixels"
            )
        };
        Self {
            targets: QTtaTargets::new(),
            frames: 0,
        }
    }

    /// Forgets every frame.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Folds one clean frame, the input `layer` is about to receive, into the
    /// targets.
    pub fn observe<L: TtaLayer<CH>, const C: usize, const H: usize, const W: usize>(
        &mut self,
        layer: &L,
        input: &[[[i8; C]; W]; H],
    ) {
        const {
            assert!(
                geometry_fits::<L, CH, C, H, W, OH, OW>() && samples_fit(OH, OW, STEP),
                "QTtaCalibrator: the input does not give the layer an OH x OW output"
            )
        };
        self.frames = self.frames.saturating_add(1);
        let frames = NonZeroU64::new(u64::from(self.frames)).unwrap_or(NonZeroU64::MIN);
        let flat = input.as_flattened().as_flattened();
        let biases = layer.parameters().1;
        for (c, (mean, var)) in self
            .targets
            .mean_q16
            .iter_mut()
            .zip(self.targets.var_q8.iter_mut())
            .enumerate()
        {
            let bias = biases.and_then(|b| b.get(c)).copied().unwrap_or(0);
            let center = if self.frames == 1 {
                i64::from(bias)
            } else {
                shift_round(*mean, 16)
            };
            let (frame_mean, frame_var) =
                frame_statistics::<L, CH, OH, OW, STEP>(layer, flat, H, W, c, bias, center);
            // Running average: avg += (x - avg) / n.
            *mean = mean.wrapping_add(div_round(frame_mean.wrapping_sub(*mean), frames));
            *var = var.wrapping_add(div_round(frame_var.wrapping_sub(*var), frames));
        }
    }
}

impl<const CH: usize, const OH: usize, const OW: usize, const STEP: usize> Default
    for QTtaCalibrator<CH, OH, OW, STEP>
{
    fn default() -> Self {
        Self::new()
    }
}

/// Adapts one layer at test time (tinymind (C++) `QTTAAdapter`): per-channel
/// statistic recalibration in the manner of FORGE (Rehan et al., "FORGE:
/// Forward-Only Test-Time Adaptation for Integer-Only Vision Models on
/// Microcontrollers", TMLR 2026), entirely in integer arithmetic. `CH` is the
/// layer's output channel count, `OH` x `OW` its output grid and `STEP` the
/// pixel step. Unless `STEP` samples from 2 to 2^31 of the output pixels, it
/// does not compile.
///
/// A convolution whose batch normalization was folded into it no longer
/// renormalizes its output when the input distribution moves (a sensor's
/// gain or offset drifts, the lighting changes). Adaptation keeps a running
/// per-channel mean and variance of the layer's int32 accumulator (bias
/// included, before the requantizer clamps it, so a fused ReLU does not bias
/// them) and maps it back onto the statistics the channel had on clean data:
/// `acc' = a (acc - running_mean) + target_mean` with `a = sqrt(target_var /
/// running_var)`, clamped to `[1/16, 8]`. That map folds exactly into each
/// channel's requantizer and bias, so the layer then runs its usual kernel on
/// the adapted parameters; nothing in its forward pass changes.
///
/// The statistics come from a separate scalar pass over every `STEP`-th
/// output pixel, roughly `1/STEP` of the layer's multiply-accumulates while
/// adapting. The targets are measured on clean frames by [`QTtaCalibrator`]
/// (on the host or on the device) with the same estimator, so a clean stream
/// leaves the layer where it was.
///
/// Supported layers ([`TtaLayer`]): [`QConv2DPerChannel`],
/// [`QDepthwiseConv2D`] and [`QPointwiseConv2DPerChannel`] (one requantizer
/// per channel, what the importers emit for TFLite and ONNX models).
///
/// ```
/// use tinymind::int8::{QPointwiseConv2DPerChannel, QTtaAdapter, QTtaCalibrator, Requantizer};
///
/// static WEIGHTS: [[i8; 2]; 2] = [[3, -1], [2, 5]];
/// static BIASES: [i32; 2] = [10, -4];
/// const RQ: Requantizer =
///     Requantizer { multiplier: 1 << 30, shift: 3, zero_point: 0, qmin: -128, qmax: 127 };
/// static REQUANTIZERS: [Requantizer; 2] = [RQ; 2];
/// static LAYER: QPointwiseConv2DPerChannel<2, 2> = QPointwiseConv2DPerChannel {
///     weights: &WEIGHTS,
///     biases: Some(&BIASES),
///     input_zero_point: 0,
///     requantizers: &REQUANTIZERS,
/// };
///
/// // Once, on clean frames (the output grid, 2 x 2, is a parameter).
/// let mut calibrator = QTtaCalibrator::<2, 2, 2>::new();
/// calibrator.observe(&LAYER, &[[[4, -3], [1, 2]], [[-5, 6], [0, 3]]]);
/// let targets = calibrator.targets;
///
/// // On the device: momentum 2^-7.
/// let mut tta = QTtaAdapter::<2, 2, 2>::new(LAYER.requantizers, LAYER.biases, &targets, 7);
/// let frame = [[[8, -6], [2, 4]], [[-10, 12], [0, 6]]]; // the same scene, twice the gain
/// tta.observe(&LAYER, &frame);
/// tta.update();
/// let adapted = QPointwiseConv2DPerChannel {
///     requantizers: &tta.requantizers,
///     biases: Some(&tta.biases),
///     ..LAYER
/// };
/// let mut output = [[[0i8; 2]; 2]; 2];
/// adapted.forward(&frame, &mut output);
/// ```
///
/// Observe the layers in forward order, each on the input it is about to
/// receive: a layer's statistics are those of its source parameters, so
/// adapting it changes only what the following layers see. Adaptation can
/// hurt a stream that has not shifted; FORGE gates it on whether it raises
/// the classifier's mean confidence over a first window of frames.
///
/// Do not observe frames from a faulty sensor. The adapter cannot tell a stuck
/// or saturated sensor from one that has drifted: it folds the bad frames into
/// its running statistics and adapts to them, and the first good frames
/// afterwards run on those parameters, until enough of them have been observed.
/// Check the frame first ([`QTimeStats`](super::QTimeStats) shows how for a
/// window of samples) and skip [`observe`](Self::observe) and
/// [`update`](Self::update) when it fails; the statistics and parameters then
/// stay as they are. [`reset`](Self::reset) returns to the source parameters.
///
/// Numeric range: the accumulators may take any `i32` value, whatever the
/// channel's running mean. A variance of 2^55 or more, a standard deviation
/// of about 1.9 * 10^8, does not fit `var_q8` and is held at `i64::MAX`. A
/// channel whose target variance is not positive (a dead channel), or whose
/// source multiplier is not, keeps its source parameters. An accumulator, or
/// an adapted bias, past the range of `i32` is held at the end of it.
///
/// The adapter holds the adapted [`requantizers`](Self::requantizers) and
/// [`biases`](Self::biases); run a copy of the layer that points at them
/// (`QConv2DPerChannel { requantizers: &tta.requantizers, biases:
/// Some(&tta.biases), ..LAYER }`), so the layer itself can stay in flash.
#[derive(Clone, Copy, Debug)]
pub struct QTtaAdapter<'a, const CH: usize, const OH: usize, const OW: usize, const STEP: usize = 1>
{
    /// The adapted requantizers the layer's copy runs on.
    pub requantizers: [Requantizer; CH],
    /// The adapted biases the layer's copy runs on.
    pub biases: [i32; CH],
    /// Running means of the accumulators, Q16.
    pub mean_q16: [i64; CH],
    /// Running variances of the accumulators, Q8.
    pub var_q8: [i64; CH],
    source_requantizers: &'a [Requantizer; CH],
    source_biases: Option<&'a [i32; CH]>,
    targets: &'a QTtaTargets<CH>,
    momentum_shift: u32,
}

impl<'a, const CH: usize, const OH: usize, const OW: usize, const STEP: usize>
    QTtaAdapter<'a, CH, OH, OW, STEP>
{
    /// Smallest adapted scale `a`, Q16: 1/16.
    pub const MIN_SCALE_Q16: u64 = MIN_SCALE_Q16;
    /// Largest adapted scale `a`, Q16: 8.
    pub const MAX_SCALE_Q16: u64 = MAX_SCALE_Q16;

    /// An adapter on the layer's source `requantizers` and `biases` (`None`:
    /// all zero) and the clean `targets`, with running-statistics momentum
    /// `2^-momentum_shift` (clamped to 30), reset: the adapted parameters
    /// are the source ones and the running statistics the targets, a mean
    /// outside `i32` or a negative variance as the nearest a channel can
    /// have.
    pub const fn new(
        requantizers: &'a [Requantizer; CH],
        biases: Option<&'a [i32; CH]>,
        targets: &'a QTtaTargets<CH>,
        momentum_shift: u32,
    ) -> Self {
        const {
            assert!(
                samples_fit(OH, OW, STEP),
                "QTtaAdapter: STEP must sample 2 to 2^31 output pixels"
            )
        };
        let QTtaTargets {
            mut mean_q16,
            mut var_q8,
        } = *targets;
        limit_statistics(&mut mean_q16, &mut var_q8);
        Self {
            requantizers: *requantizers,
            biases: match biases {
                Some(b) => *b,
                None => [0; CH],
            },
            mean_q16,
            var_q8,
            source_requantizers: requantizers,
            source_biases: biases,
            targets,
            momentum_shift: if momentum_shift > 30 {
                30
            } else {
                momentum_shift
            },
        }
    }

    /// The running-statistics momentum, `2^-momentum_shift`.
    pub const fn momentum_shift(&self) -> u32 {
        self.momentum_shift
    }

    /// Source parameters back in place; running statistics back to the
    /// targets, limited as in [`new`](Self::new).
    pub fn reset(&mut self) {
        *self = Self::new(
            self.source_requantizers,
            self.source_biases,
            self.targets,
            self.momentum_shift,
        );
    }

    /// Folds one frame into the running statistics. `input` is what the
    /// layer is about to receive; the accumulators are those of the source
    /// biases, whatever the layer's copy currently uses.
    pub fn observe<L: TtaLayer<CH>, const C: usize, const H: usize, const W: usize>(
        &mut self,
        layer: &L,
        input: &[[[i8; C]; W]; H],
    ) {
        const {
            assert!(
                geometry_fits::<L, CH, C, H, W, OH, OW>() && samples_fit(OH, OW, STEP),
                "QTtaAdapter: the input does not give the layer an OH x OW output"
            )
        };
        let flat = input.as_flattened().as_flattened();
        let shift = self.momentum_shift;
        for (c, (mean, var)) in self
            .mean_q16
            .iter_mut()
            .zip(self.var_q8.iter_mut())
            .enumerate()
        {
            let bias = self
                .source_biases
                .and_then(|b| b.get(c))
                .copied()
                .unwrap_or(0);
            let (frame_mean, frame_var) = frame_statistics::<L, CH, OH, OW, STEP>(
                layer,
                flat,
                H,
                W,
                c,
                bias,
                shift_round(*mean, 16),
            );
            *mean = mean.wrapping_add(shift_round(frame_mean.wrapping_sub(*mean), shift));
            *var = var.wrapping_add(shift_round(frame_var.wrapping_sub(*var), shift));
        }
    }

    /// Recomputes every channel's requantizer and bias from the running
    /// statistics.
    pub fn update(&mut self) {
        for c in 0..CH {
            let (Some(source), Some(target_mean), Some(running_mean), Some(rq), Some(bias)) = (
                self.source_requantizers.get(c),
                self.targets.mean_q16.get(c),
                self.mean_q16.get(c),
                self.requantizers.get_mut(c),
                self.biases.get_mut(c),
            ) else {
                continue;
            };
            let source_bias = self
                .source_biases
                .and_then(|b| b.get(c))
                .copied()
                .unwrap_or(0);
            let a = scale_q16(
                self.targets.var_q8.get(c).copied().unwrap_or(0),
                self.var_q8.get(c).copied().unwrap_or(0),
            );
            (*rq, *bias) = adapt_channel(source, source_bias, a, *target_mean, *running_mean);
        }
    }

    /// The adapted scale `a = sqrt(target_var / running_var)` of channel `c`,
    /// Q16, clamped to [`MIN_SCALE_Q16`](Self::MIN_SCALE_Q16),
    /// [`MAX_SCALE_Q16`](Self::MAX_SCALE_Q16); 0 for a channel left on its
    /// source parameters (or past the last channel).
    pub fn scale_q16(&self, c: usize) -> u64 {
        match (self.targets.var_q8.get(c), self.var_q8.get(c)) {
            (Some(&target), Some(&running)) => scale_q16(target, running),
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqrt_is_the_floor() {
        // Every value below 5000, the edges, and 200,000 values spread over
        // every bit width (a 64-bit functional proof does not finish in Kani).
        let mut state = 0x5EED_0027_u64;
        let random = (0..200_000).map(move |_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> (state % 64)
        });
        let edges = [
            u64::MAX,
            u64::MAX - 1,
            1 << 62,
            (1 << 62) - 1,
            1 << 63,
            u64::from(u32::MAX) * u64::from(u32::MAX),
        ];
        for x in (0..5000u64).chain(edges).chain(random) {
            let r = sqrt_u64(x);
            assert!(u128::from(r) * u128::from(r) <= u128::from(x), "{x}");
            assert!(u128::from(r + 1) * u128::from(r + 1) > u128::from(x), "{x}");
        }
    }

    #[test]
    fn rounding_is_half_away_from_zero() {
        assert_eq!(shift_round(3, 1), 2);
        assert_eq!(shift_round(-3, 1), -2);
        assert_eq!(shift_round(-2, 2), -1);
        assert_eq!(shift_round(5, 0), 5);
        assert_eq!(shift_round(i64::MIN, 16), -(1 << 47));
        let three = NonZeroU64::new(3).unwrap();
        assert_eq!(div_round(-5, three), -2);
        assert_eq!(div_round(4, three), 1);
    }

    /// The mean and variance of the deviations against exact ones: with n
    /// values, the variance is (n * sum of squares - sum^2) / n^2. Returns the
    /// variance and whether the sum of squares needed a carry.
    fn check_mean_and_variance(deviations: &[i64]) -> (i64, bool) {
        let n = deviations.len() as i128;
        let mut squares = 0u64;
        let mut carries = 0;
        for d in deviations {
            let (total, carry) = squares.overflowing_add(d.unsigned_abs() * d.unsigned_abs());
            squares = total;
            carries += u32::from(carry);
        }
        let sum: i64 = deviations.iter().sum();
        let count = NonZeroU32::new(deviations.len() as u32).unwrap();
        let (mean_q16, var_q8) = mean_and_variance(sum, squares, carries, NonZeroU64::from(count));
        if count.is_power_of_two() {
            let shift = PowerOfTwo(count.trailing_zeros());
            assert_eq!(
                mean_and_variance(sum, squares, carries, shift),
                (mean_q16, var_q8)
            );
        }

        let exact_sum = i128::from(sum);
        let mean_error = i128::from(mean_q16) * n - exact_sum * 65536;
        assert!(2 * mean_error.abs() <= n, "mean of {deviations:?}");

        let exact_squares: i128 = deviations.iter().map(|&d| i128::from(d).pow(2)).sum();
        let whole = exact_sum.abs() / n;
        // The mean square around the mean's whole part decides what fits.
        let around = exact_squares - whole * (exact_sum.abs() + exact_sum.abs() % n);
        if around / n >= 1 << 55 {
            assert_eq!(var_q8, i64::MAX, "{deviations:?}");
        } else {
            let numerator = n * exact_squares - exact_sum * exact_sum;
            // A unit of Q8 is n^2 / 256; two units are allowed.
            let error = i128::from(var_q8) * n * n - 256 * numerator;
            assert!(error.abs() <= 2 * n * n, "variance of {deviations:?}");
        }
        (var_q8, carries > 0)
    }

    #[test]
    fn mean_and_variance_are_exact_to_two_units() {
        let most = i64::from(u32::MAX);
        assert_eq!(check_mean_and_variance(&[most]), (0, false));
        assert_eq!(check_mean_and_variance(&[-most; 2]), (0, true));
        // Half of the values at each end: the largest variance.
        let ends: [i64; 1000] = core::array::from_fn(|i| if i < 500 { most } else { 0 });
        assert_eq!(check_mean_and_variance(&ends), (i64::MAX, true));
        // Either side of the largest variance that fits: +-s, s^2 = 2^55.
        assert_eq!(
            check_mean_and_variance(&[189_812_531, -189_812_531]).0,
            189_812_531 * 189_812_531 * 256
        );
        assert_eq!(
            check_mean_and_variance(&[189_812_532, -189_812_532]).0,
            i64::MAX
        );

        // Spreads and distances of every size, on both sides of 0.
        let mut state = 0x5EED_0451_u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> 30
        };
        let (mut carried, mut held) = (0, 0);
        for distance_bits in 0..=32 {
            for spread_bits in 0..=32 {
                for n in [2, 3, 7, 16, 22, 67, 202] {
                    let distance = (1i64 << distance_bits) - 1;
                    let sign = if draw() % 2 == 0 { 1 } else { -1 };
                    let mut deviations = [0i64; 202];
                    for d in &mut deviations[..n] {
                        *d = sign * (distance - (draw() % (1 << spread_bits)) as i64);
                    }
                    let (var, carry) = check_mean_and_variance(&deviations[..n]);
                    carried += u32::from(carry);
                    held += u32::from(var == i64::MAX);
                }
            }
        }
        assert!(carried > 300 && held > 300, "{carried} {held}");
    }

    /// A frame of two pixels, all `first` and all `second`, over `C` inputs
    /// with weights of 127 and no bias; the target variance after `frames` of
    /// them.
    fn target_variance<const C: usize>(first: i8, second: i8, zero_point: i8, frames: u32) -> i64 {
        let weights = [[127i8; C]];
        let requantizers = [Requantizer {
            multiplier: 1 << 30,
            shift: 10,
            zero_point: 0,
            qmin: -128,
            qmax: 127,
        }];
        let layer = QPointwiseConv2DPerChannel::<C, 1> {
            weights: &weights,
            biases: None,
            input_zero_point: zero_point,
            requantizers: &requantizers,
        };
        let mut calibrator = QTtaCalibrator::<1, 1, 2>::new();
        for _ in 0..frames {
            calibrator.observe(&layer, &[[[first; C], [second; C]]]);
        }
        calibrator.targets.var_q8[0]
    }

    #[test]
    fn a_mean_far_from_the_bias_keeps_its_variance() {
        // Accumulators of 1,295,400 and 955,040: 0 before 0.6.3.
        assert_eq!(target_variance::<40>(127, 60, -128, 1), 7_414_075_494_400);
        assert_eq!(target_variance::<40>(127, 60, -128, 10), 7_414_075_494_400);
        // 200,787,000 and 192,913,000: the mean square is over 2^55, the
        // variance is not.
        assert_eq!(
            target_variance::<6200>(127, 117, -128, 1),
            3_967_992_064_000_000
        );
        assert_eq!(target_variance::<6200>(127, 127, -128, 1), 0);
        // +-209,677,000, a variance that does not fit: i64::MIN before 0.6.3.
        assert_eq!(target_variance::<13000>(127, -127, 0, 1), i64::MAX);
        assert_eq!(target_variance::<13000>(127, -127, 0, 3), i64::MAX);
    }

    #[test]
    fn targets_outside_a_channel_are_limited() {
        let requantizers = [Requantizer {
            multiplier: 1 << 30,
            shift: 10,
            zero_point: 0,
            qmin: -128,
            qmax: 127,
        }; 3];
        let targets = QTtaTargets {
            mean_q16: [i64::MAX, i64::MIN, 77],
            var_q8: [1000, i64::MIN, -1],
        };
        let mut tta = QTtaAdapter::<3, 1, 2>::new(&requantizers, None, &targets, 0);
        for _ in 0..2 {
            assert_eq!(tta.mean_q16, [HIGHEST_MEAN_Q16, LOWEST_MEAN_Q16, 77]);
            assert_eq!(tta.var_q8, [1000, 0, 0]);
            tta.mean_q16 = [0; 3];
            tta.update();
            // As far as a mean within i32 can move it, not further.
            assert_eq!(tta.biases, [i32::MAX, 0, 0]);
            tta.reset();
        }
    }
}
