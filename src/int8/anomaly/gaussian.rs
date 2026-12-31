//! Gaussian detectors, with a diagonal and a full covariance.

use super::kmeans::SQUARE_IN_32_BITS;
use crate::int8::anomaly::check;

/// Mixture of `K` diagonal Gaussians over `F` int8 features, scored by hard
/// assignment (C++ `QDiagGaussianAnomaly`):
///
/// ```text
/// score(x) = min over k of sum_f (x_f - mu_kf)^2 / (2 sigma_kf^2) + b_k
/// b_k      = -ln(pi_k) + sum_f ln(sqrt(2 pi) sigma_kf)
/// ```
///
/// which is the negative log-likelihood of `x` under its most likely component
/// (an upper bound on the mixture's negative log-likelihood), in nats, Q8
/// (1/256 nat), saturated to the `i32` range. The variances are of the
/// real-valued features, so `b_k` is the real density's normalizer; the
/// quadratic term is the same in any units.
/// [`calibration::build_diag_gaussian_anomaly`](crate::int8::calibration::build_diag_gaussian_anomaly)
/// makes all three tables from a float fit (for example scikit-learn's
/// `GaussianMixture` with `covariance_type="diag"`).
///
/// ```
/// use tinymind::int8::QDiagGaussianAnomaly;
///
/// // One component, one feature: mean 0, sigma 1 LSB (precision 2^24 / 2),
/// // bias 0.
/// let model: QDiagGaussianAnomaly<'_, 1, 1> =
///     QDiagGaussianAnomaly { means: &[[0]], precision: &[[1 << 23]], bias: &[0] };
/// assert_eq!(model.score(&[0]), 0);
/// assert_eq!(model.score(&[2]), 2 * 256); // 2^2 / 2 nats
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QDiagGaussianAnomaly<'a, const F: usize, const K: usize> {
    /// Component means on the features' int8 grid.
    pub means: &'a [[i8; F]; K],
    /// `2^24 / (2 sigma^2)` per component and feature, sigma in LSBs (Q24 of
    /// `1 / (2 sigma^2)`; a variance of 1/512 LSB^2 is the smallest it can
    /// hold).
    pub precision: &'a [[u32; F]; K],
    /// `b_k` per component in Q8.
    pub bias: &'a [i32; K],
}

impl<const F: usize, const K: usize> QDiagGaussianAnomaly<'_, F, K> {
    /// The score of `x` in Q8 nats (see the type's documentation).
    pub fn score(&self, x: &[i8; F]) -> i32 {
        const { check::<F, K>() };
        let mut best = i64::MAX;
        for ((mu, p), &b) in self.means.iter().zip(self.precision).zip(self.bias) {
            // Q24; each term is below 2^48, so F <= 65,536 terms fit.
            let mut quadratic = 0u64;
            for ((&v, &m), &pf) in x.iter().zip(mu).zip(p) {
                let d = i32::from(v) - i32::from(m);
                quadratic = quadratic.wrapping_add(u64::from((d * d) as u32) * u64::from(pf));
            }
            // To Q8, rounded; at most 2^48 after the shift.
            let value = (quadratic.wrapping_add(32768) >> 16) as i64 + i64::from(b);
            best = best.min(value);
        }
        best.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }
}

/// Whether [`QGaussianAnomaly::score`] works through the whitening matrix
/// two rows at a time. Both forms give the same results. On a Cortex-M4F the
/// pairs pay (32 features: 5,332 cycles against 6,113 one row at a time; a
/// Cortex-M7 2,501 against 2,801), since each feature loaded serves two
/// products; on a Cortex-M0+, with eight low registers, they cost (12,678
/// against 12,039). ARMv6-M is told apart by its lack of 32-bit atomic
/// instructions, the closest sign stable Rust's `cfg` offers.
/// `--cfg tinymind_armv6m_paths` selects the ARMv6-M form on any target, so
/// the differential fuzzer can check it on the host (see `lib.rs`).
pub(super) const TWO_ROWS: bool = cfg!(all(target_has_atomic = "32", not(tinymind_armv6m_paths)));

/// `min(z^2, 2^54)`, from 16-bit halves (`HALVES`) or as one 64-bit product;
/// the same result either way. Below the cap `|z| < 2^27`, so each of the
/// three products of halves fits 32 bits: on a Cortex-M0+, whose 64-bit
/// product is a library call, four scores over 32 features take 43,463 cycles
/// against 50,808, and four over 9 features 7,591 against 9,843 (the
/// features' int8 map included).
#[inline(always)]
pub(crate) fn capped_square_as<const HALVES: bool>(z: i32) -> u64 {
    const CAP: u64 = 1 << 54;
    if HALVES {
        let m = z.unsigned_abs();
        if m >= 1 << 27 {
            return CAP;
        }
        let (high, low) = (m >> 16, m & 0xFFFF);
        (u64::from(high * high) << 32) + (u64::from(2 * high * low) << 16) + u64::from(low * low)
    } else {
        let z = i64::from(z);
        ((z * z) as u64).min(CAP)
    }
}

/// Mixture of `K` Gaussians with full covariance matrices over `F` int8
/// features, scored by hard assignment like [`QDiagGaussianAnomaly`] (C++
/// `QGaussianAnomaly`):
///
/// ```text
/// score(x) = min over k of |W_k (x - mu_k)|^2 / 2 + b_k
/// b_k      = -ln(pi_k) + ln(det(2 pi Sigma_k)) / 2
/// ```
///
/// `W_k` is the inverse of the lower-triangular Cholesky factor of `Sigma_k`
/// (`Sigma_k = L L^T`, `W_k = L^-1`), so `|W_k d|^2 = d^T Sigma_k^-1 d`, the
/// squared Mahalanobis distance. The score is in nats, Q8 (1/256 nat),
/// saturated to the `i32` range.
///
/// `W` is the number of entries in a lower triangle, `F * (F + 1) / 2`,
/// checked at compile time (stable Rust cannot compute it from `F` in the
/// type). Per component, `z_i = sum_j W'_ij x_j - offset_i` (`W'` the stored
/// `i16` row) fits `i32`, each `z_i^2` is capped at 2^54 so that the sum
/// cannot overflow, and the sum is rounded to Q8 by one shift. Cost per
/// component: `W` multiply-adds and `F` squares; storage 2 bytes per
/// whitening entry plus 4 bytes per feature.
/// [`calibration::build_gaussian_anomaly`](crate::int8::calibration::build_gaussian_anomaly)
/// makes the tables from a float fit (for example scikit-learn's
/// `GaussianMixture` with `covariance_type="full"`).
///
/// ```
/// use tinymind::int8::QGaussianAnomaly;
///
/// // One component, one feature: mean 0, sigma 1 LSB, so W = 1, stored as
/// // 2^14 (shift 2 * 14 - 7); bias 0.
/// let model: QGaussianAnomaly<'_, 1, 1, 1> = QGaussianAnomaly {
///     whitening: &[[1 << 14]],
///     offset: &[[0]],
///     shift: &[21],
///     bias: &[0],
/// };
/// assert_eq!(model.score(&[0]), 0);
/// assert_eq!(model.score(&[2]), 2 * 256); // 2^2 / 2 nats
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QGaussianAnomaly<'a, const F: usize, const K: usize, const W: usize> {
    /// Per component, the lower triangle of `W_k` row by row (row `i` holds
    /// its `i + 1` entries), all scaled by `2^s_k`, with `W` in 1/LSB.
    pub whitening: &'a [[i16; W]; K],
    /// Per component and feature, `round(sum_j W'_ij mu_j)` with `mu` in LSBs
    /// on the grid (`real / scale + zero_point`), within ±2^30: the mean is
    /// never rounded to the grid.
    pub offset: &'a [[i32; F]; K],
    /// Per component, `2 s_k - 7`, which takes `sum_i z_i^2` to Q8 of the
    /// quadratic term; at least 1.
    pub shift: &'a [u8; K],
    /// `b_k` per component in Q8.
    pub bias: &'a [i32; K],
}

impl<const F: usize, const K: usize, const W: usize> QGaussianAnomaly<'_, F, K, W> {
    /// The score of `x` in Q8 nats (see the type's documentation).
    pub fn score(&self, x: &[i8; F]) -> i32 {
        self.score_rows::<TWO_ROWS, SQUARE_IN_32_BITS>(x)
    }

    /// [`score`](Self::score), two rows of the whitening matrix at a time or
    /// one; the same result either way (both are tested on the host).
    pub(crate) fn score_rows<const TWO: bool, const HALVES: bool>(&self, x: &[i8; F]) -> i32 {
        const {
            assert!(F > 0, "at least one feature");
            assert!(K > 0, "at least one component");
            // |sum_j W'_ij x_j| <= 32768 * 128 * F < 2^30.
            assert!(F <= 255, "too many features for a 32-bit row sum");
            assert!(W == F * (F + 1) / 2, "W must be F * (F + 1) / 2");
        };
        let mut best = i64::MAX;
        let components = self.whitening.iter().zip(self.offset);
        for ((whitening, offset), (&s, &b)) in components.zip(self.shift.iter().zip(self.bias)) {
            let mut sum = 0u64;
            let mut add = |acc: i32, o: i32| {
                // With an offset outside ±2^30 the difference can wrap, to a
                // value still 2^30 or more from 0, whose square is capped as
                // the true one's would be.
                sum = sum.wrapping_add(capped_square_as::<HALVES>(acc.wrapping_sub(o)));
            };
            // Rows i and i + 1 together, so each feature loaded serves two
            // products (row i + 1 has one entry more); on ARMv6-M one row at
            // a time (`TWO`, see `TWO_ROWS`).
            let mut rest: &[i16] = whitening;
            let mut i = 0;
            while TWO && i + 1 < F {
                let (r0, tail) = rest.split_at_checked(i + 1).unwrap_or((rest, &[]));
                let (r1, tail) = tail.split_at_checked(i + 2).unwrap_or((tail, &[]));
                rest = tail;
                let (mut a0, mut a1) = (0i32, 0i32);
                for ((&w0, &w1), &v) in r0.iter().zip(r1).zip(x) {
                    a0 = a0.wrapping_add(i32::from(w0) * i32::from(v));
                    a1 = a1.wrapping_add(i32::from(w1) * i32::from(v));
                }
                let last = r1.get(i + 1).map_or(0, |&w| i32::from(w));
                a1 = a1.wrapping_add(last * x.get(i + 1).map_or(0, |&v| i32::from(v)));
                add(a0, offset.get(i).copied().unwrap_or(0));
                add(a1, offset.get(i + 1).copied().unwrap_or(0));
                i += 2;
            }
            while i < F {
                let (row, tail) = rest.split_at_checked(i + 1).unwrap_or((rest, &[]));
                rest = tail;
                let acc = row.iter().zip(x).fold(0i32, |acc, (&w, &v)| {
                    acc.wrapping_add(i32::from(w) * i32::from(v))
                });
                add(acc, offset.get(i).copied().unwrap_or(0));
                i += 1;
            }
            // (sum + 2^(s-1)) >> s, without overflowing the addition; a
            // shift past 64 bits (outside the contract) gives 0.
            let quadratic = match s {
                0 => sum,
                _ => (sum.checked_shr(u32::from(s) - 1).unwrap_or(0) + 1) >> 1,
            };
            // At most 255 * 2^54 < 2^62: fits i64.
            best = best.min((quadratic as i64).wrapping_add(i64::from(b)));
        }
        best.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }
}
