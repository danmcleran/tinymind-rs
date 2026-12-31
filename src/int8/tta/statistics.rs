//! Mean and variance of a channel, exact and total.

use super::kernel::{TtaLayer, geometry_fits};
use crate::int8::Requantizer;
use crate::int8::tta::{
    MAX_SCALE_Q16, MIN_SCALE_Q16, QTtaAdapter, QTtaCalibrator, QTtaTargets, adapt_channel,
    scale_q16,
};
use core::num::{NonZeroU32, NonZeroU64};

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

pub(super) fn saturate_i32(x: i64) -> i32 {
    if x > i64::from(i32::MAX) {
        i32::MAX
    } else if x < i64::from(i32::MIN) {
        i32::MIN
    } else {
        x as i32
    }
}

/// The ends of `i32`, Q16.
pub(super) const LOWEST_MEAN_Q16: i64 = (i32::MIN as i64) * 65536;
pub(super) const HIGHEST_MEAN_Q16: i64 = (i32::MAX as i64) * 65536;

/// A Q16 mean limited to those `i32` accumulators can have.
pub(super) const fn limit_mean(mean_q16: i64) -> i64 {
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
