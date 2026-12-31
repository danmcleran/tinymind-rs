//! Rescaling of 16x8 sums to int16. Re-exported from [`int16x8`](super).

use crate::int8::{SINGLE_ROUNDING, multiply_by_quantized_multiplier, rescale_common};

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
pub(crate) fn clamp16(v: i32, qmin: i16, qmax: i16) -> i16 {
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
/// arithmetic with int16 bounds. [`QAdd`](super::QAdd)'s output uses it.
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
            rescale_common::<SINGLE_ROUNDING>(acc, self.multiplier, self.shift)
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

/// How the sums of a 16x8 weight layer become its outputs, which also decides the type of
/// its biases: [`Requantizer`] for `i64` biases and sums (TFLite's default) or
/// [`Requantizer32`] for `i32` ones (the layers of [`acc32`](super::acc32)). Sealed.
///
/// A layer hands over the sum without the bias, which is exact in both cases.
pub trait LayerRequantizer: Copy + sealed::Sealed {
    /// The type of the layer's biases.
    type Bias: Copy + Default + core::fmt::Debug;

    /// The output for a sum of at most `SUM32_TERMS` products.
    #[doc(hidden)]
    fn output(&self, bias: Self::Bias, sum: i32) -> i16;

    /// The output for a sum of any length.
    #[doc(hidden)]
    fn output_wide(&self, bias: Self::Bias, sum: i64) -> i16;

    /// Called once after a layer has run, with its outputs, one value per bias at a time:
    /// what [`output`](Self::output) does not do for a bias near the end of its type.
    /// `requantizers` holds one per bias, or a single one for all.
    #[doc(hidden)]
    fn settle(outputs: &mut [i16], biases: &[Self::Bias], requantizers: &[Self]);
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Requantizer {}
    impl Sealed for super::Requantizer32 {}
}

/// Sums wrap in `i64`. Only a bias beyond 2^62 can make them, and
/// `settle_far_biases` computes its outputs again.
impl LayerRequantizer for Requantizer {
    type Bias = i64;

    #[inline]
    fn output(&self, bias: i64, sum: i32) -> i16 {
        self.apply(bias.wrapping_add(i64::from(sum)))
    }

    #[inline]
    fn output_wide(&self, bias: i64, sum: i64) -> i16 {
        self.apply(bias.wrapping_add(sum))
    }

    #[inline]
    fn settle(outputs: &mut [i16], biases: &[i64], requantizers: &[Self]) {
        settle_far_biases(outputs, biases, requantizers);
    }
}

/// The exact total is held at the ends of `i32`, where TFLite Micro's wraps.
impl LayerRequantizer for Requantizer32 {
    type Bias = i32;

    #[inline]
    fn output(&self, bias: i32, sum: i32) -> i16 {
        self.apply(bias.saturating_add(sum))
    }

    #[inline]
    fn output_wide(&self, bias: i32, sum: i64) -> i16 {
        self.apply(held(bias, sum))
    }

    #[inline]
    fn settle(_: &mut [i16], _: &[i32], _: &[Self]) {}
}

/// `bias + sum`, held at the ends of `i32`. Only the exact total is held: a
/// partial sum may leave the range and come back.
#[inline]
pub(crate) fn held(bias: i32, sum: i64) -> i32 {
    i64::from(bias)
        .saturating_add(sum)
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
