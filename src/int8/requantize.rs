//! Rescaling a sum to 8 bits: the gemmlowp operations and `Requantizer`.

/// Saturating rounding doubling high multiply: `(a * b + 2^30) >> 31`, the Q0.31 multiply
/// of gemmlowp and TFLite, with `i32::MIN * i32::MIN` saturated to `i32::MAX`.
#[doc(alias = "saturatingRoundingDoublingHighMul")]
pub fn saturating_rounding_doubling_high_mul(a: i32, b: i32) -> i32 {
    let overflow = a == i32::MIN && b == i32::MIN;
    // |a * b| <= 2^62, so adding 2^30 cannot overflow i64.
    let ab = i64::from(a) * i64::from(b);
    let high = ((ab + (1i64 << 30)) >> 31) as i32;
    if overflow { i32::MAX } else { high }
}

/// `x / 2^exponent`, rounded to nearest with gemmlowp's tie rule. An `exponent` of zero or
/// less returns `x`; the documented range ends at 31, and larger exponents are treated as
/// 31.
#[doc(alias = "roundingDivideByPOT")]
pub fn rounding_divide_by_pot(x: i32, exponent: i32) -> i32 {
    if exponent <= 0 {
        return x;
    }
    let exponent = exponent.min(31) as u32;
    let mask = ((1u32 << exponent) - 1) as i32;
    let remainder = x & mask;
    let threshold = (mask >> 1) + i32::from(x < 0);
    (x >> exponent) + i32::from(remainder > threshold)
}

/// `rounding_divide_by_pot(saturating_rounding_doubling_high_mul(x, multiplier),
/// exponent)` in one 64-bit rounding (C++ `roundingHighMulDivideByPOT`). Only
/// valid for `multiplier >= 0` and `2 <= exponent <= 31`, which
/// [`Requantizer::apply`] checks before calling it; the two forms then agree bit
/// for bit (a Kani proof checks that).
pub(crate) fn rounding_high_mul_divide_by_pot(x: i32, multiplier: i32, exponent: i32) -> i32 {
    // nudge = 2^(30+e) + 2^30 - [x < 0] * 2^31, assembled from 32-bit halves.
    let negative = (x as u32) >> 31;
    let nudge_high = (1u32 << (exponent - 2)).wrapping_sub(negative);
    let nudge_low = (negative << 31) | 0x4000_0000;
    let nudge = (u64::from(nudge_high) << 32) | u64::from(nudge_low);
    // The sum is formed modulo 2^64; its true value fits i64.
    let v = nudge.wrapping_add((i64::from(x) * i64::from(multiplier)) as u64);
    ((v >> 32) as u32 as i32) >> (exponent - 1)
}

/// Rescale an `i32` by a Q0.31 `multiplier` and a power-of-two `shift`, without
/// zero point or saturation to storage (gemmlowp's "MultiplyByQuantizedMultiplier",
/// C++ `multiplyByQuantizedMultiplier`). A negative `shift` left-shifts `x` first,
/// saturating to the `i32` range; a positive one divides the product with
/// rounding. Any shift is allowed: one above 31 rounds every `x` to 0, and one
/// below -31 gives what -31 gives.
pub fn multiply_by_quantized_multiplier(x: i32, multiplier: i32, shift: i32) -> i32 {
    let left_shift = if shift < 0 { shift.unsigned_abs() } else { 0 };
    let right_shift = shift.max(0);

    let shifted = if left_shift > 30 {
        // Any non-zero x saturates; 2^31 itself is not representable.
        if x > 0 {
            i32::MAX
        } else if x < 0 {
            i32::MIN
        } else {
            0
        }
    } else if left_shift > 0 {
        // x * 2^left_shift fits i32 exactly when x lies in
        // [-2^(31 - left_shift), 2^(31 - left_shift) - 1].
        let limit = i32::MAX >> left_shift;
        if x > limit {
            i32::MAX
        } else if x < -limit - 1 {
            i32::MIN
        } else {
            x * (1 << left_shift)
        }
    } else {
        x
    };

    let scaled = saturating_rounding_doubling_high_mul(shifted, multiplier);
    if right_shift > 31 {
        0
    } else {
        rounding_divide_by_pot(scaled, right_shift)
    }
}

/// `x * 2^n`, saturated to the `i32` range, for [`QAdd`]: the left shift in
/// [`multiply_by_quantized_multiplier`].
pub(crate) fn saturating_shl(x: i32, n: u32) -> i32 {
    if n > 30 {
        // Any non-zero x saturates; 2^31 itself is not representable.
        if x > 0 {
            i32::MAX
        } else if x < 0 {
            i32::MIN
        } else {
            0
        }
    } else if n > 0 {
        // x * 2^n fits i32 exactly when x lies in [-2^(31 - n), 2^(31 - n) - 1].
        let limit = i32::MAX >> n;
        if x > limit {
            i32::MAX
        } else if x < -limit - 1 {
            i32::MIN
        } else {
            x * (1 << n)
        }
    } else {
        x
    }
}

/// Rescales an `i32` accumulator to int8 storage (C++ `Requantizer<int32_t,
/// int8_t>`).
///
/// `multiplier` (Q0.31) and `shift` encode the ratio
/// `input_scale * weight_scale / output_scale`, and a negative `shift` means the
/// ratio is above one. `zero_point` is the output tensor's, and the result
/// saturates to `[qmin, qmax]` (usually `[-128, 127]`; raise `qmin` to the zero
/// point to fuse a ReLU). Build one from float scales with
/// `calibration::build_requantizer` on the host (`std` feature), or write the
/// five integers out as constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requantizer {
    /// Q0.31 fixed-point multiplier, normally in `[2^30, 2^31)`.
    pub multiplier: i32,
    /// Power-of-two exponent: positive divides, negative multiplies.
    /// `calibration::quantize_multiplier` returns one in `-31..=31`; above that
    /// every accumulator scales to 0, and below it the result is that of -31.
    pub shift: i32,
    /// Output tensor zero point.
    pub zero_point: i8,
    /// Lowest output value.
    pub qmin: i8,
    /// Highest output value.
    pub qmax: i8,
}

impl Requantizer {
    /// Rescale `acc`, add the zero point and saturate to `[qmin, qmax]`.
    pub fn apply(&self, acc: i32) -> i8 {
        let scaled = if self.one_rounding() {
            // The common case (a scale ratio below 0.25): one rounding, equal to
            // the two-step form below bit for bit.
            rounding_high_mul_divide_by_pot(acc, self.multiplier, self.shift)
        } else {
            // This path can reach the i32 rails, where adding the zero point
            // would overflow; clamping to +-2^30 first gives the same final
            // result for int8 storage.
            let rail = 1 << 30;
            multiply_by_quantized_multiplier(acc, self.multiplier, self.shift).clamp(-rail, rail)
        };
        self.add_zero_point_and_clamp(scaled)
    }

    /// True when [`apply`](Self::apply) takes its one-rounding path: a
    /// non-negative multiplier and a shift in `2..=31` (a scale ratio below
    /// 0.25), as in nearly every imported layer (C++ `oneRounding`).
    #[inline]
    pub(crate) fn one_rounding(&self) -> bool {
        self.multiplier >= 0 && (2..=31).contains(&self.shift)
    }

    /// [`apply`](Self::apply) for a requantizer with [`one_rounding`] true:
    /// the same result without the general path's code (C++
    /// `applyOneRounding`). Dense layers check every requantizer once and then
    /// run a loop that calls only this, so the general path does not hold
    /// registers in their output loop (on the Cortex-M0+, whose instructions
    /// mostly reach eight registers, it made the dot product spill). The shift
    /// is masked so that a call outside that contract stays total.
    ///
    /// [`one_rounding`]: Self::one_rounding
    #[inline]
    pub(crate) fn apply_one_rounding(&self, acc: i32) -> i8 {
        let shift = 2 + (self.shift.wrapping_sub(2) & 31).min(29);
        self.add_zero_point_and_clamp(rounding_high_mul_divide_by_pot(acc, self.multiplier, shift))
    }

    /// Add the zero point to a rescaled accumulator and saturate.
    #[inline]
    fn add_zero_point_and_clamp(&self, scaled: i32) -> i8 {
        let mut with_zp = scaled + i32::from(self.zero_point);
        // Two separate tests, as in the C++: with qmin > qmax the result is
        // qmax (and `clamp` would panic).
        if with_zp < i32::from(self.qmin) {
            with_zp = i32::from(self.qmin);
        }
        if with_zp > i32::from(self.qmax) {
            with_zp = i32::from(self.qmax);
        }
        with_zp as i8
    }
}

/// [`Requantizer::apply`] with the work that does not depend on the
/// accumulator done once (C++ `detail::FastRequantizer`): on the fused path
/// the output zero point folds into the rounding nudge. The C++ form takes
/// only the full int8 range; this one also takes the narrower ranges of a fused
/// ReLU, saturating in `apply`'s order. Layers prepare one per filter
/// and run their pixel loop once per form. A Kani proof checks it equals
/// `apply` for every accumulator wherever [`FastRequantizer::new`] accepts the
/// requantizer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastRequantizer {
    multiplier: i32,
    nudge_high: u32,
    high_shift: u32,
    qmin: i32,
    qmax: i32,
}

impl FastRequantizer {
    /// The fast form, or `None` where `apply` must take its general path: a
    /// negative multiplier, a shift outside `2..=31`, or a zero-point term
    /// above 2^29 (which could carry out of the nudge's high word).
    pub(crate) fn new(rq: &Requantizer) -> Option<Self> {
        if rq.multiplier < 0 || !(2..=31).contains(&rq.shift) {
            return None;
        }
        let zp_term = i64::from(rq.zero_point) * (1i64 << (rq.shift - 1));
        if zp_term.abs() > 1 << 29 {
            return None;
        }
        Some(FastRequantizer {
            multiplier: rq.multiplier,
            nudge_high: ((1i64 << (rq.shift - 2)) + zp_term) as u32,
            high_shift: (rq.shift - 1) as u32,
            qmin: rq.qmin.into(),
            qmax: rq.qmax.into(),
        })
    }

    /// `rq.apply(acc)` for the requantizer this was prepared from.
    #[inline]
    pub(crate) fn apply(&self, acc: i32) -> i8 {
        let negative = (acc as u32) >> 31;
        let high = self.nudge_high.wrapping_sub(negative);
        let low = (negative << 31) | 0x4000_0000;
        let nudge = (u64::from(high) << 32) | u64::from(low);
        let v = nudge.wrapping_add((i64::from(acc) * i64::from(self.multiplier)) as u64);
        let mut r = ((v >> 32) as u32 as i32) >> (self.high_shift & 31);
        // Two tests in `apply`'s order: with qmin > qmax the result is qmax.
        if r < self.qmin {
            r = self.qmin;
        }
        if r > self.qmax {
            r = self.qmax;
        }
        r as i8
    }
}

/// Whether an `i32` holds any sum of `sizes[0] * sizes[1] * ..` products of an
/// `i8` weight and an `i8` input less its zero point: 65,793 of them, each at
/// most 128 * 255 in size. Every layer that adds up such products in an `i32`
/// asserts it at compile time.
pub(crate) const fn weight_sum_fits(sizes: &[usize]) -> bool {
    let mut products = 1usize;
    let mut i = 0;
    while i < sizes.len() {
        products = match products.checked_mul(sizes[i]) {
            Some(n) => n,
            None => return false,
        };
        i += 1;
    }
    products <= (i32::MAX / (128 * 255)) as usize
}

/// A layer's output sum, `bias` plus the weight sum, held at the ends of
/// `i32`: `total` is the same sum, but wrapped. The weight sum on its own
/// always fits (see [`weight_sum_fits`]), so it is what `total` differs from
/// `bias` by, and only adding a very large bias can leave the range.
#[inline]
pub(crate) fn held_total(total: i32, bias: i32) -> i32 {
    bias.saturating_add(total.wrapping_sub(bias))
}

/// Whether `bias` plus any sum of `products` weight products fits an `i32`, so
/// that the total needs no [`held_total`]. True of every bias a converted
/// model has in practice; one test per filter instead of one per output.
#[inline]
pub(crate) fn bias_never_overflows(bias: i32, products: usize) -> bool {
    let largest = products.saturating_mul(128 * 255).min(i32::MAX as usize) as u32;
    bias.unsigned_abs() <= i32::MAX as u32 - largest
}
