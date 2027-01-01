//! Uncertainty gating for int8 and int16 classifiers, ported from
//! tinymind (C++)'s `cpp/quncertainty.hpp`: decide from a model's own output
//! whether to act on a prediction or to abstain. Integer arithmetic,
//! constant memory, no allocation.
//!
//! - [`margin_uncertainty`]: the gap between the two largest logits, turned
//!   around so that a larger score is less certain.
//! - [`max_prob_uncertainty`]: the largest softmax probability, turned
//!   around the same way.
//! - [`QScoreHistogram`]: counts scores on clean data and gives the
//!   split-conformal threshold for a chosen abstention rate.
//! - [`QStreamingQuantile`]: tracks a quantile of the scores seen so far, one
//!   score at a time.
//! - [`QAbstentionGate`]: compares a score with a threshold and keeps a moving
//!   average of how often it abstains; a rate well above the chosen one
//!   means the inputs have drifted.
//! - [`QTemporalUncertainty`]: how much the output and a feature vector
//!   change over the last four frames, combined with the confidence by a
//!   logistic map fitted on the host (`tools/uncertainty`), as a score in
//!   `0..=255`.
//!
//! [`log2_q16`], [`sigmoid_q16`], [`entropy_q16`], [`jensen_shannon_q16`]
//! and [`cosine_drift_q16`] are the integer pieces the temporal score is
//! built from.
//!
//! The functions that look at an output return a [`Prediction`]: the class and how unsure
//! it is. Scores are unsigned and larger means less certain: `0..=255` for int8
//! values (`u8`), `0..=65535` for int16 (`u16`). Rates and fractions are Q16
//! (65536 = 1).
//!
//! Two ways to set the threshold:
//!
//! - A fixed threshold from clean calibration data ([`QScoreHistogram`]).
//!   With calibration and test frames exchangeable, at most the chosen
//!   fraction of clean test frames is rejected. Under a distribution shift
//!   the abstention rate climbs above it, which is itself the drift signal.
//! - A tracked threshold ([`QStreamingQuantile`]). It follows the scores the
//!   device sees, so the abstention rate stays near the chosen budget
//!   whatever the drift.
//!
//! ```
//! use tinymind::int8::uncertainty::{QAbstentionGate, QScoreHistogram, margin_uncertainty};
//!
//! // Clean calibration frames: logits with a clear winner.
//! let mut histogram: QScoreHistogram = QScoreHistogram::new();
//! for gap in 60i32..160 {
//!     let frame = margin_uncertainty(&[(gap - 128) as i8, -128, -128]);
//!     histogram.add(frame.uncertainty.into());
//! }
//! // Abstain on at most a tenth of clean frames.
//! let mut gate = QAbstentionGate::new(histogram.conformal_threshold(6554), 6, 0).unwrap();
//! let prediction = margin_uncertainty(&[10i8, 9, -100]);
//! assert_eq!(prediction.class, 0);
//! assert!(gate.abstain(prediction.uncertainty.into())); // a near tie: abstain
//! ```

use crate::setting::SettingError;

/// The values a score is taken from: `i8` (scores `u8`) or `i16` (scores
/// `u16`). Sealed.
pub trait UncertaintyValue: Copy + sealed::Sealed {
    /// The score type: `u8` for `i8` values, `u16` for `i16`.
    type Score: Copy + Into<u32>;
    /// The largest value, 127 or 32767.
    const STORAGE_MAX: i32;
    /// The largest score, 255 or 65535.
    const SCORE_MAX: i32;
    /// Zero.
    const ZERO: Self;
    #[doc(hidden)]
    fn widen(self) -> i32;
    #[doc(hidden)]
    fn score(value: i32) -> Self::Score;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
}

impl UncertaintyValue for i8 {
    type Score = u8;
    const STORAGE_MAX: i32 = 127;
    const SCORE_MAX: i32 = 255;
    const ZERO: Self = 0;
    fn widen(self) -> i32 {
        i32::from(self)
    }
    fn score(value: i32) -> u8 {
        value as u8
    }
}

impl UncertaintyValue for i16 {
    type Score = u16;
    const STORAGE_MAX: i32 = 32767;
    const SCORE_MAX: i32 = 65535;
    const ZERO: Self = 0;
    fn widen(self) -> i32 {
        i32::from(self)
    }
    fn score(value: i32) -> u16 {
        value as u16
    }
}

/// The class that a classifier's output names, and how unsure it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prediction<U> {
    /// The index of the first largest value.
    pub class: usize,
    /// The score, larger for a less certain output. From
    /// [`QTemporalUncertainty::observe`] it is the four features that a score is made of.
    pub uncertainty: U,
}

/// The logit-gap score and the predicted class: `SCORE_MAX` minus the gap between the two
/// largest logits, so 0 when one logit is as far ahead of the rest as the storage allows
/// and `SCORE_MAX` on a tie. The logits must share one grid, as a layer's outputs do. The
/// class is the index of the first largest. With fewer than two logits there is no
/// runner-up: the score is 0.
#[doc(alias = "qMarginUncertainty")]
pub fn margin_uncertainty<T: UncertaintyValue>(logits: &[T]) -> Prediction<T::Score> {
    let none = Prediction {
        class: 0,
        uncertainty: T::score(0),
    };
    let Some((&first, rest)) = logits.split_first() else {
        return none;
    };
    let mut best = first.widen();
    let mut second = -T::STORAGE_MAX - 1;
    let mut best_index = 0;
    for (i, &v) in rest.iter().enumerate() {
        let v = v.widen();
        if v > best {
            second = best;
            best = v;
            best_index = i + 1;
        } else if v > second {
            second = v;
        }
    }
    if rest.is_empty() {
        return none;
    }
    Prediction {
        class: best_index,
        uncertainty: T::score(T::SCORE_MAX - (best - second)),
    }
}

/// The probability score and the predicted class: `STORAGE_MAX` minus the largest
/// probability, so 0 when the top class holds the largest value the storage has. On
/// TFLite's int8 softmax grid (scale 1/256, zero point -128) the score is
/// `255 - 256 p_max`; on its int16 grid (scale 1/32768, zero point 0)
/// `32767 - 32768 p_max`, so the int16 score uses only `0..=32767`. The class is the index
/// of the first largest. Empty input gives class 0 and score 0.
#[doc(alias = "qMaxProbUncertainty")]
pub fn max_prob_uncertainty<T: UncertaintyValue>(probabilities: &[T]) -> Prediction<T::Score> {
    let mut best = -T::STORAGE_MAX - 1;
    let mut best_index = 0;
    for (i, &v) in probabilities.iter().enumerate() {
        let v = v.widen();
        if v > best {
            best = v;
            best_index = i;
        }
    }
    let score = if probabilities.is_empty() {
        0
    } else {
        T::STORAGE_MAX - best
    };
    Prediction {
        class: best_index,
        uncertainty: T::score(score),
    }
}

/// The count types of a [`QScoreHistogram`]: `u8`, `u16` or `u32`. Sealed.
pub trait ScoreCount: Copy + Into<u64> + count_sealed::Sealed {
    #[doc(hidden)]
    const ZERO: Self;
    #[doc(hidden)]
    const MAX: Self;
    #[doc(hidden)]
    fn increment(self) -> Self;
}

mod count_sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
}

macro_rules! score_count {
    ($($t:ty),*) => {$(
        impl ScoreCount for $t {
            const ZERO: Self = 0;
            const MAX: Self = <$t>::MAX;
            fn increment(self) -> Self {
                self.wrapping_add(1)
            }
        }
    )*};
}
score_count!(u8, u16, u32);

/// A histogram of scores in `0..BINS` (a larger score is counted in the last bin), for
/// choosing a threshold on clean data. A score whose bin already holds the count type's
/// largest value is dropped, and so is one past `2^32 - 1` in all, so the counts and the
/// total always agree. 256 bins of `u16` take 512 bytes, enough for an int8 score on the
/// device. `BINS` must be in `2..=65536` (a compile error otherwise).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QScoreHistogram<const BINS: usize = 256, C: ScoreCount = u16> {
    counts: [C; BINS],
    total: u32,
}

impl<const BINS: usize, C: ScoreCount> Default for QScoreHistogram<BINS, C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const BINS: usize, C: ScoreCount> QScoreHistogram<BINS, C> {
    /// An empty histogram.
    pub const fn new() -> Self {
        const {
            assert!(
                BINS >= 2 && BINS <= 65536,
                "QScoreHistogram needs 2 to 65536 bins"
            )
        };
        Self {
            counts: [C::ZERO; BINS],
            total: 0,
        }
    }

    /// Forget every score.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Count one score.
    pub fn add(&mut self, score: u32) {
        let bin = (score as usize).min(BINS - 1);
        if let Some(count) = self.counts.get_mut(bin) {
            let full: u64 = C::MAX.into();
            if (*count).into() != full && self.total != u32::MAX {
                *count = count.increment();
                self.total += 1;
            }
        }
    }

    /// The count of each score.
    pub fn counts(&self) -> &[C; BINS] {
        &self.counts
    }

    /// The number of scores counted.
    pub fn total(&self) -> u32 {
        self.total
    }

    /// The split-conformal threshold for abstaining on at most a fraction
    /// `alpha_q16` (Q16) of clean frames: the k-th smallest calibration
    /// score, `k = ceil((n + 1)(1 - alpha))`. Abstain when a score is above
    /// it. With exchangeable frames the chance that a clean test frame
    /// scores above it is at most alpha. With too few scores for that alpha
    /// (k > n) the threshold is `BINS`, above every score: never abstain.
    pub fn conformal_threshold(&self, alpha_q16: u32) -> u32 {
        let keep: u64 = if alpha_q16 >= 65536 {
            0
        } else {
            u64::from(65536 - alpha_q16)
        };
        let total = u64::from(self.total);
        let k = ((total + 1) * keep + 65535) >> 16;
        if k == 0 {
            return 0;
        }
        if k > total {
            return BINS as u32;
        }
        let mut seen = 0u64;
        for (i, &count) in self.counts.iter().enumerate() {
            seen += count.into();
            if seen >= k {
                return i as u32;
            }
        }
        BINS as u32
    }
}

/// A running estimate of the score that a fraction of scores lies above, updated one score
/// at a time by the stochastic quantile rule: up by `step (1 - exceed)` when a score is
/// above the estimate, down by `step exceed` otherwise. At the fixed point a fraction
/// `exceed` of the scores are above it. The estimate has 8 fractional bits. A larger step
/// follows a change faster and wanders more. Seed it with a threshold from clean data. The
/// `default()` tracker stays at 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QStreamingQuantile {
    estimate: i32,
    up: i32,
    down: i32,
    ceiling: i32,
}

impl QStreamingQuantile {
    /// A tracker that starts at the threshold `seed` and lets a fraction `exceed_q16 / 65536`
    /// of the scores pass it. `step_q8` is in scores with 8 fractional bits, so 256 moves by
    /// up to one score a frame; `max_score` is the largest score, 255 for `i8` values.
    ///
    /// An error unless `exceed_q16 <= 65536`, `1 <= step_q8 <= 65536` and
    /// `seed <= max_score <= 65535`.
    #[doc(alias = "init")]
    pub const fn new(
        seed: u32,
        exceed_q16: u32,
        step_q8: u32,
        max_score: u32,
    ) -> Result<Self, SettingError> {
        if exceed_q16 > 65536 {
            return Err(SettingError::ExceedFraction);
        }
        if step_q8 == 0 || step_q8 > 65536 {
            return Err(SettingError::QuantileStep);
        }
        if max_score > 65535 {
            return Err(SettingError::LargestScore);
        }
        if seed > max_score {
            return Err(SettingError::QuantileSeed);
        }
        let step = step_q8 as u64;
        Ok(Self {
            estimate: (seed << 8) as i32,
            up: ((step * (65536 - exceed_q16) as u64 + 32768) >> 16) as i32,
            down: ((step * exceed_q16 as u64 + 32768) >> 16) as i32,
            ceiling: (max_score << 8) as i32,
        })
    }

    /// Move the estimate for one score.
    pub fn update(&mut self, score: u32) {
        let s = (score.min(65535) << 8) as i32;
        if s > self.estimate {
            self.estimate = self.estimate.wrapping_add(self.up);
            if self.estimate > self.ceiling {
                self.estimate = self.ceiling;
            }
        } else {
            self.estimate = self.estimate.wrapping_sub(self.down);
            if self.estimate < 0 {
                self.estimate = 0;
            }
        }
    }

    /// The estimate rounded down to a whole score.
    pub fn threshold(&self) -> u32 {
        (self.estimate as u32) >> 8
    }

    /// The estimate, in scores with 8 fractional bits.
    pub fn estimate_q8(&self) -> i32 {
        self.estimate
    }
}

/// Abstain when a score is above a threshold, and keep an exponential moving average of the
/// abstention rate, Q16, with weight `2^-rate_shift` on each new frame (6 averages over
/// roughly 64 frames). A clean-data threshold with a rate well above its alpha means the
/// inputs have drifted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QAbstentionGate {
    threshold: u32,
    rate_q16: u32,
    rate_shift: u32,
}

/// Threshold 0, rate 0 and rate shift 6.
impl Default for QAbstentionGate {
    fn default() -> Self {
        Self {
            threshold: 0,
            rate_q16: 0,
            rate_shift: 6,
        }
    }
}

impl QAbstentionGate {
    /// A gate with this threshold, rate shift and starting rate. An error unless
    /// `rate_shift <= 16` and `initial_rate_q16 <= 65536`.
    #[doc(alias = "init")]
    pub const fn new(
        threshold: u32,
        rate_shift: u32,
        initial_rate_q16: u32,
    ) -> Result<Self, SettingError> {
        if rate_shift > 16 {
            return Err(SettingError::RateShift);
        }
        if initial_rate_q16 > 65536 {
            return Err(SettingError::InitialRate);
        }
        Ok(Self {
            threshold,
            rate_q16: initial_rate_q16,
            rate_shift,
        })
    }

    /// True to abstain. Updates the moving average: each step moves it by
    /// the distance to its target divided by `2^rate_shift`, rounded up, so
    /// a run of equal frames takes it all the way to 0 or to 65536.
    pub fn abstain(&mut self, score: u32) -> bool {
        let out = score > self.threshold;
        let round = (1u32 << self.rate_shift) - 1;
        if out {
            self.rate_q16 += ((65536 - self.rate_q16) + round) >> self.rate_shift;
        } else {
            self.rate_q16 -= (self.rate_q16 + round) >> self.rate_shift;
        }
        out
    }

    /// The threshold.
    pub fn threshold(&self) -> u32 {
        self.threshold
    }

    /// Change the threshold, keeping the rate.
    pub fn set_threshold(&mut self, threshold: u32) {
        self.threshold = threshold;
    }

    /// The moving average of the abstention rate, Q16.
    pub fn rate_q16(&self) -> u32 {
        self.rate_q16
    }
}

/// `log2(1 + k / 64)` in Q16, k = 0..63.
const LOG2_MANTISSA_Q16: [u16; 64] = [
    0, 1466, 2909, 4331, 5732, 7112, 8473, 9814, 11136, 12440, 13727, 14996, 16248, 17484, 18704,
    19909, 21098, 22272, 23433, 24579, 25711, 26830, 27936, 29029, 30109, 31178, 32234, 33279,
    34312, 35334, 36346, 37346, 38336, 39316, 40286, 41246, 42196, 43137, 44068, 44990, 45904,
    46809, 47705, 48593, 49472, 50344, 51207, 52063, 52911, 53751, 54584, 55410, 56229, 57040,
    57845, 58643, 59434, 60219, 60997, 61769, 62534, 63294, 64047, 64794,
];

/// `65536 / (1 + exp(-k / 4))`, k = 0..32.
const SIGMOID_Q16: [u16; 33] = [
    32768, 36843, 40793, 44511, 47911, 50941, 53581, 55834, 57724, 59287, 60565, 61598, 62428,
    63090, 63615, 64030, 64357, 64614, 64816, 64974, 65097, 65194, 65269, 65328, 65374, 65410,
    65438, 65459, 65476, 65489, 65500, 65508, 65514,
];

/// `log2(x)` in Q16 for `x >= 1` (0 for 0): the exponent from the leading bit and the
/// mantissa by linear interpolation in a 65-entry table. The error is below 4 in Q16
/// (6.2e-5 in log2).
#[doc(alias = "qLog2Q16")]
pub fn log2_q16(x: u64) -> u32 {
    if x <= 1 {
        return 0;
    }
    let e = 63 - x.leading_zeros();
    // Normalize to y in [2^40, 2^41): 40 fractional bits.
    let y = if e >= 40 {
        x >> (e - 40)
    } else {
        x << (40 - e)
    };
    let f = y - (1u64 << 40);
    // f < 2^40, so the mask keeps the index as it is.
    let index = ((f >> 34) & 63) as usize;
    let rest = ((f >> 18) & 0xFFFF) as u32;
    let lo = u32::from(LOG2_MANTISSA_Q16[index]);
    let hi = LOG2_MANTISSA_Q16
        .get(index + 1)
        .map_or(65536, |&v| u32::from(v));
    (e << 16) + lo + (((hi - lo) * rest + 32768) >> 16)
}

/// A zero point held in `-2^20..=2^20`, far beyond any grid's: a value less the
/// zero point is then below 2^21, its square below 2^42, and a sum of up to
/// 2^20 of them fits an `i64`. The values are at most `i16`, so from that far
/// away they are all alike, there and beyond.
fn held_zero_point(zero_point: i32) -> i32 {
    zero_point.clamp(-(1 << 20), 1 << 20)
}

/// Values less the zero point (clamped at 0) as masses summing to about
/// 65536, rounded to nearest; returns their sum, 0 when every value is at
/// or below the zero point.
fn normalize_masses<T: UncertaintyValue, const N: usize>(
    values: &[T; N],
    zero_point: i32,
    masses: &mut [u32; N],
) -> u32 {
    let zero_point = held_zero_point(zero_point);
    let mut total = 0u64;
    for &v in values {
        let v = v.widen() - zero_point;
        total += if v > 0 { v as u64 } else { 0 };
    }
    let Some(total) = core::num::NonZeroU64::new(total) else {
        return 0;
    };
    let half = total.get() >> 1;
    let mut sum = 0u32;
    for (m, &v) in masses.iter_mut().zip(values) {
        let v = v.widen() - zero_point;
        let a = if v > 0 { v as u64 } else { 0 };
        *m = (((a << 16) + half) / total) as u32;
        sum = sum.wrapping_add(*m);
    }
    sum
}

/// The entropy of a mass vector in bits, Q16: `log2(A)
/// - sum(a log2 a) / A` for masses summing to `total` = A. 0 when A is 0.
#[doc(alias = "qEntropyQ16")]
pub fn entropy_q16(masses: &[u32], total: u32) -> u32 {
    let Some(divisor) = core::num::NonZeroU64::new(u64::from(total)) else {
        return 0;
    };
    let log_total = u64::from(log2_q16(u64::from(total)));
    let mut sum = 0u64;
    for &m in masses {
        sum = sum.wrapping_add(u64::from(m) * u64::from(log2_q16(u64::from(m))));
    }
    let mean = sum.wrapping_add(u64::from(total >> 1)) / divisor;
    if mean >= log_total {
        0
    } else {
        (log_total - mean) as u32
    }
}

/// The Jensen-Shannon divergence between two probability vectors in bits, Q16: 0 for
/// identical distributions, 65536 for ones with no class in common. Each vector is read as
/// its values less the zero point (negative ones as 0) over their sum, so a softmax output
/// works as stored: zero point -128 on TFLite's int8 grid, 0 on its int16 grid. `scratch`
/// holds the masses (the C++'s `3 * n` scratch). When either vector has no mass the
/// divergence is 0.
#[doc(alias = "qJensenShannonQ16")]
pub fn jensen_shannon_q16<T: UncertaintyValue, const N: usize>(
    p: &[T; N],
    q: &[T; N],
    zero_point: i32,
    scratch: &mut [[u32; N]; 3],
) -> u32 {
    let [a, b, m] = scratch;
    let total_a = normalize_masses(p, zero_point, a);
    let total_b = normalize_masses(q, zero_point, b);
    if total_a == 0 || total_b == 0 {
        return 0;
    }
    for ((m, &a), &b) in m.iter_mut().zip(a.iter()).zip(b.iter()) {
        *m = a.wrapping_add(b);
    }
    let mixed = i64::from(entropy_q16(m, total_a.wrapping_add(total_b)));
    let own = (i64::from(entropy_q16(a, total_a)) + i64::from(entropy_q16(b, total_b)) + 1) >> 1;
    let jsd = mixed - own;
    jsd.clamp(0, 65536) as u32
}

/// How far apart two feature vectors point: `(1 - cos) / 2` in Q16, 0 for the same
/// direction, 32768 at right angles, 65536 for opposite ones. Values are read less the zero
/// point. When a vector is all zero point the drift is 32768, or 0 when both are. A zero
/// point beyond 2^20 on either side counts as 2^20, here and in [`jensen_shannon_q16`];
/// more than 2^20 values do not compile.
#[doc(alias = "qCosineDriftQ16")]
pub fn cosine_drift_q16<T: UncertaintyValue, const N: usize>(
    a: &[T; N],
    b: &[T; N],
    zero_point: i32,
) -> u32 {
    const { assert!(N <= 1 << 20, "cosine_drift_q16 takes at most 2^20 values") };
    let zero_point = i64::from(held_zero_point(zero_point));
    let mut dot = 0i64;
    let mut norm_a = 0u64;
    let mut norm_b = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        let x = i64::from(x.widen()) - zero_point;
        let y = i64::from(y.widen()) - zero_point;
        dot = dot.wrapping_add(x.wrapping_mul(y));
        norm_a = norm_a.wrapping_add(x.wrapping_mul(x) as u64);
        norm_b = norm_b.wrapping_add(y.wrapping_mul(y) as u64);
    }
    if norm_a == 0 || norm_b == 0 {
        return if norm_a == norm_b { 0 } else { 32768 };
    }
    // Keep the product of the norms inside 62 bits.
    while norm_a >= 1 << 31 || norm_b >= 1 << 31 {
        norm_a >>= 2;
        norm_b >>= 2;
        dot /= 4;
    }
    // Scale the product up by 4^k into [2^60, 2^62) so the square root keeps
    // its precision; the dot product follows by 2^k. Both norms are at
    // least 1 here unless the shifts above emptied one, so k stays below 31.
    let mut product = norm_a * norm_b;
    let mut k = 0u32;
    while product != 0 && product < 1 << 60 {
        product <<= 2;
        k += 1;
    }
    let length = product.isqrt() as i64;
    let cos = dot
        .wrapping_mul(1i64 << k.min(62))
        .wrapping_mul(65536)
        .checked_div(length)
        .unwrap_or(0)
        .clamp(-65536, 65536);
    ((65536 - cos) >> 1) as u32
}

/// The logistic function of `z_q12` (Q12, 4096 is 1) in Q16, by linear interpolation in a
/// table at steps of 1/4 up to `|z| = 8` and its value at 8 beyond. The error is below
/// 1e-3; exactly antisymmetric: `s(-z) = 65536 - s(z)`.
#[doc(alias = "qSigmoidQ16")]
pub fn sigmoid_q16(z_q12: i32) -> u32 {
    let magnitude = z_q12.unsigned_abs();
    let s = if magnitude >= 32 << 10 {
        u32::from(SIGMOID_Q16[32])
    } else {
        let index = ((magnitude >> 10) as usize).min(31);
        let rest = magnitude & 1023;
        let lo = u32::from(SIGMOID_Q16[index]);
        let hi = u32::from(SIGMOID_Q16[index + 1]);
        lo + (((hi - lo) * rest + 512) >> 10)
    };
    if z_q12 < 0 { 65536 - s } else { s }
}

/// The four features of one frame, each Q16 in `0..=65536`.
#[doc(alias = "Scores")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QTemporalScores {
    /// Jensen-Shannon divergence from the frames 1, 2 and 4 back.
    pub disagreement: u32,
    /// Cosine drift of the feature vector at the same lags.
    pub drift: u32,
    /// How often the predicted class differs at those lags.
    pub flips: u32,
    /// 1 - the largest probability, or the caller's single-frame score.
    pub confidence: u32,
}

/// The temporal uncertainty score, in the manner of TCUQ: how much a classifier's output
/// and features change across the last few frames, combined with how sure the current frame
/// is, by a logistic map fitted on the host (`tools/uncertainty`). Four features, each Q16
/// ([`QTemporalScores`]):
///
/// - disagreement: Jensen-Shannon divergence between this frame's
///   probabilities and those 1, 2 and 4 frames back;
/// - drift: cosine drift of the feature vector at the same lags (0 when `F`
///   is 0);
/// - flips: how often the predicted class differs at those lags;
/// - confidence: 1 - the largest probability, or a single-frame score the
///   caller passes instead (see [`observe`](Self::observe)).
///
/// Lags 1, 2 and 4 are weighted 4, 2 and 1; while fewer than four frames
/// are held only the lags present count, and on the first frame the three
/// temporal features are 0. The score is `round(255 sigmoid(z))`, with
/// `z = bias + sum(weight * feature)` and weights and bias Q12, so it plugs into
/// [`QScoreHistogram`] and [`QAbstentionGate`] like the single-frame scores.
/// Without a fitted combiner the weights are 2 and the bias -4.
///
/// Probabilities are a softmax output as stored (`T` is `i8` or `i16`, with
/// its zero point); features any layer output of the same type with its
/// zero point. `C` must be 2 to 65,536 (a compile error otherwise): the classes
/// of earlier frames are kept in 16 bits.
#[derive(Clone, Debug)]
pub struct QTemporalUncertainty<const C: usize, const F: usize = 0, T: UncertaintyValue = i8> {
    probabilities: [[T; C]; 4],
    features: [[T; F]; 4],
    predicted: [u16; 4],
    scratch: [[u32; C]; 3],
    held: usize,
    newest: usize,
    probability_zero_point: i32,
    feature_zero_point: i32,
    weights_q12: [i32; 4],
    bias_q12: i32,
}

impl<const C: usize, const F: usize, T: UncertaintyValue> Default
    for QTemporalUncertainty<C, F, T>
{
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl<const C: usize, const F: usize, T: UncertaintyValue> QTemporalUncertainty<C, F, T> {
    const LAGS: [usize; 3] = [1, 2, 4];
    const LAG_WEIGHTS: [u32; 3] = [4, 2, 1];

    /// An empty tracker for probabilities and features on these zero
    /// points, with the default combiner (weights 2, bias -4).
    pub const fn new(probability_zero_point: i32, feature_zero_point: i32) -> Self {
        const {
            assert!(
                C >= 2 && C <= 65536,
                "QTemporalUncertainty needs 2 to 65536 classes (indices are 16-bit)"
            )
        };
        Self {
            probabilities: [[T::ZERO; C]; 4],
            features: [[T::ZERO; F]; 4],
            predicted: [0; 4],
            scratch: [[0; C]; 3],
            held: 0,
            newest: 0,
            probability_zero_point,
            feature_zero_point,
            weights_q12: [2 * 4096; 4],
            bias_q12: -4 * 4096,
        }
    }

    /// Set new zero points, the default combiner and an empty history.
    pub fn init(&mut self, probability_zero_point: i32, feature_zero_point: i32) {
        *self = Self::new(probability_zero_point, feature_zero_point);
    }

    /// A combiner from the host fitter: Q12 weights for disagreement,
    /// drift, flips and confidence, and the bias.
    pub fn set_combiner(&mut self, weights_q12: [i32; 4], bias_q12: i32) {
        self.weights_q12 = weights_q12;
        self.bias_q12 = bias_q12;
    }

    /// Forget the history (a new stream).
    pub fn reset(&mut self) {
        self.held = 0;
        self.newest = 0;
        self.scratch = [[0; C]; 3];
        self.predicted = [0; 4];
        self.probabilities = [[T::ZERO; C]; 4];
        self.features = [[T::ZERO; F]; 4];
    }

    /// The four features of this frame against the frames held, and the
    /// first largest probability's index; then this frame joins the
    /// history. `features` may be `None` (drift then counts 0).
    /// `confidence_q16`, when given, replaces `1 - p_max` as the confidence
    /// feature (clamped to 65536): pass a sharper single-frame score, such
    /// as the logit margin `margin_uncertainty(logits).uncertainty * 257` for int8
    /// logits; a softmax on the int8 grid saturates near `p_max = 1`. (The
    /// C++ takes `0xFFFFFFFF` to mean "none"; here that is `None`.)
    pub fn observe(
        &mut self,
        probabilities: &[T; C],
        features: Option<&[T; F]>,
        confidence_q16: Option<u32>,
    ) -> Prediction<QTemporalScores> {
        let zero_point = held_zero_point(self.probability_zero_point);
        let mut best = probabilities.first().map_or(0, |v| v.widen());
        let mut best_index = 0;
        let mut total = 0i64;
        for (i, &v) in probabilities.iter().enumerate() {
            let v = v.widen();
            if v > best {
                best = v;
                best_index = i;
            }
            let mass = v - zero_point;
            total += i64::from(mass.max(0));
        }
        let best_mass = i64::from((best - zero_point).max(0));

        let confidence = match (confidence_q16, core::num::NonZeroU64::new(total as u64)) {
            (Some(c), _) => c.min(65536),
            (None, None) => 65536,
            (None, Some(divisor)) => {
                (((total - best_mass) as u64)
                    .wrapping_mul(65536)
                    .wrapping_add(divisor.get() >> 1)
                    / divisor) as u32
            }
        };

        let mut disagreement = 0u64;
        let mut drift = 0u64;
        let mut flips = 0u64;
        let mut weight_sum = 0u32;
        for (&lag, &w) in Self::LAGS.iter().zip(&Self::LAG_WEIGHTS) {
            if lag > self.held {
                break;
            }
            let slot = (self.newest + 4 - (lag - 1)) % 4;
            weight_sum += w;
            disagreement += u64::from(w)
                * u64::from(jensen_shannon_q16(
                    probabilities,
                    &self.probabilities[slot],
                    zero_point,
                    &mut self.scratch,
                ));
            if let (Some(features), true) = (features, F != 0) {
                drift += u64::from(w)
                    * u64::from(cosine_drift_q16(
                        features,
                        &self.features[slot],
                        self.feature_zero_point,
                    ));
            }
            if usize::from(self.predicted[slot]) != best_index {
                flips += u64::from(w) * 65536;
            }
        }
        let mean = |sum: u64| match core::num::NonZeroU64::new(u64::from(weight_sum)) {
            Some(divisor) => ((sum + (divisor.get() >> 1)) / divisor) as u32,
            None => 0,
        };
        let scores = QTemporalScores {
            disagreement: mean(disagreement),
            drift: mean(drift),
            flips: mean(flips),
            confidence,
        };

        self.newest = if self.held == 0 {
            0
        } else {
            (self.newest + 1) % 4
        };
        self.probabilities[self.newest] = *probabilities;
        if let Some(features) = features {
            self.features[self.newest] = *features;
        }
        self.predicted[self.newest] = best_index as u16;
        if self.held < 4 {
            self.held += 1;
        }
        Prediction {
            class: best_index,
            uncertainty: scores,
        }
    }

    /// The combiner's logit for a set of features, Q12, rounded half away
    /// from zero and clamped to `-(2^31 - 1)..=2^31 - 1`. A feature above
    /// 65536 (1 in Q16) counts as 65536.
    pub fn logit_q12(&self, s: &QTemporalScores) -> i32 {
        let features = [s.disagreement, s.drift, s.flips, s.confidence];
        let mut sum = 0i64;
        for (&w, &f) in self.weights_q12.iter().zip(&features) {
            // A feature is at most 1, so a term is at most 2^47.
            sum += i64::from(w) * i64::from(f.min(65536));
        }
        let scaled = if sum >= 0 {
            (sum + 32768) >> 16
        } else {
            -((-sum + 32768) >> 16)
        };
        (scaled + i64::from(self.bias_q12)).clamp(-0x7FFF_FFFF, 0x7FFF_FFFF) as i32
    }

    /// The score in `0..=255`: larger is less certain.
    pub fn score(&self, s: &QTemporalScores) -> u8 {
        ((sigmoid_q16(self.logit_q12(s)) * 255 + 32768) >> 16) as u8
    }

    /// [`observe`](Self::observe) then [`score`](Self::score): the score and
    /// the predicted class.
    pub fn update(
        &mut self,
        probabilities: &[T; C],
        features: Option<&[T; F]>,
        confidence_q16: Option<u32>,
    ) -> Prediction<u8> {
        let Prediction { class, uncertainty } =
            self.observe(probabilities, features, confidence_q16);
        Prediction {
            class,
            uncertainty: self.score(&uncertainty),
        }
    }

    /// The frames held, `0..=4`.
    pub fn held(&self) -> usize {
        self.held
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_out_of_range_are_refused() {
        let quantile = |seed, exceed, step, max| QStreamingQuantile::new(seed, exceed, step, max);
        assert!(quantile(65535, 65536, 65536, 65535).is_ok());
        assert!(quantile(0, 0, 1, 0).is_ok());
        assert_eq!(quantile(256, 0, 1, 255), Err(SettingError::QuantileSeed));
        assert_eq!(
            quantile(0, 65537, 1, 255),
            Err(SettingError::ExceedFraction)
        );
        assert_eq!(quantile(0, 0, 0, 255), Err(SettingError::QuantileStep));
        assert_eq!(quantile(0, 0, 65537, 255), Err(SettingError::QuantileStep));
        assert_eq!(quantile(0, 0, 1, 65536), Err(SettingError::LargestScore));

        assert!(QAbstentionGate::new(u32::MAX, 16, 65536).is_ok());
        assert_eq!(QAbstentionGate::new(0, 17, 0), Err(SettingError::RateShift));
        assert_eq!(
            QAbstentionGate::new(0, 0, 65537),
            Err(SettingError::InitialRate)
        );
    }

    #[test]
    fn log2_is_within_4_of_the_exact_value() {
        let mut x = 2u64;
        while x < u64::MAX / 3 {
            for v in [x - 1, x, x + 1, x + x / 3] {
                let exact = (v as f64).log2() * 65536.0;
                let got = f64::from(log2_q16(v));
                assert!((got - exact).abs() < 4.0, "{v}: {got} vs {exact}");
            }
            x = x * 3 / 2 + 1;
        }
    }

    #[test]
    fn sigmoid_is_antisymmetric_and_close() {
        for z in -40_000..=40_000 {
            assert_eq!(sigmoid_q16(z) + sigmoid_q16(-z), 65536, "{z}");
            let exact = 65536.0 / (1.0 + (-f64::from(z) / 4096.0).exp());
            assert!((f64::from(sigmoid_q16(z)) - exact).abs() < 66.0, "{z}");
        }
    }

    #[test]
    fn divergences_at_their_ends() {
        let mut scratch = [[0u32; 4]; 3];
        let p = [127i8, -128, -128, -128];
        let q = [-128i8, 127, -128, -128];
        assert_eq!(jensen_shannon_q16(&p, &p, -128, &mut scratch), 0);
        assert_eq!(jensen_shannon_q16(&p, &q, -128, &mut scratch), 65536);
        let a = [10i8, 20, 30];
        let b = [-10i8, -20, -30];
        assert_eq!(cosine_drift_q16(&a, &a, 0), 0);
        assert_eq!(cosine_drift_q16(&a, &b, 0), 65536);
        assert_eq!(cosine_drift_q16(&[1i8, 0], &[0i8, 1], 0), 32768);
        assert_eq!(cosine_drift_q16(&[0i8, 0], &[0i8, 0], 0), 0);
    }

    /// The C++ never returns for these: the reduction empties b's norm and
    /// its scaling loop runs forever. Here the drift is 32768, as for a
    /// vector at the zero point.
    #[test]
    fn cosine_with_a_norm_emptied_by_the_reduction() {
        let a = [32767i16, 32767, 32767];
        let b = [1i16, 0, 0];
        assert_eq!(cosine_drift_q16(&a, &b, 0), 32768);
    }

    #[test]
    fn a_reset_tracker_equals_a_new_one() {
        let frames: [[i8; 3]; 5] = [
            [100, -100, -128],
            [-100, 100, -128],
            [0, 0, 0],
            [127, -128, 50],
            [-128, -128, 127],
        ];
        let features: [[i8; 2]; 5] = [[1, 2], [3, -4], [0, 0], [-5, 6], [7, 7]];
        let mut used: QTemporalUncertainty<3, 2> = QTemporalUncertainty::new(-128, 0);
        for (p, f) in frames.iter().zip(&features) {
            used.update(p, Some(f), None);
        }
        used.reset();
        let mut fresh: QTemporalUncertainty<3, 2> = QTemporalUncertainty::new(-128, 0);
        for (p, f) in frames.iter().zip(&features) {
            assert_eq!(
                used.observe(p, Some(f), Some(1000)),
                fresh.observe(p, Some(f), Some(1000))
            );
        }
        assert_eq!(fresh.held(), 4);
    }
}
