//! Anomaly scores for int8 feature vectors, ported from tinymind (C++)
//! `cpp/qanomaly.hpp`: how far a sample sits from the "normal" data a model
//! was fitted to.
//!
//! - [`QKMeansAnomaly`]: the distance to the nearest of `K` centroids, in units
//!   of that cluster's mean squared radius.
//! - [`QKMeansAnomalyTrainer`]: learns those centroids, the feature weights and
//!   the radii on the device, one sample at a time, with no float and no
//!   buffered data.
//! - [`QDiagGaussianAnomaly`]: the negative log-likelihood under a mixture of
//!   `K` diagonal Gaussians (hard assignment: the best component), fitted on
//!   the host and built by
//!   [`calibration::build_diag_gaussian_anomaly`](super::calibration::build_diag_gaussian_anomaly)
//!   (`std` feature).
//! - [`QGaussianAnomaly`]: the same with full covariance matrices, built by
//!   [`calibration::build_gaussian_anomaly`](super::calibration::build_gaussian_anomaly):
//!   it also sees a sample that breaks the correlations between features
//!   while each feature stays in its usual range.
//! - [`QReconstructionError`]: how far an autoencoder's output is from its
//!   input, the root mean squared error between the two, each on its own int8
//!   or int16 grid. The importers write one into the module they generate
//!   with `reconstruction=True`, and
//!   [`calibration::build_reconstruction_error`](super::calibration::build_reconstruction_error)
//!   makes one from two grids.
//!
//! For the first four, the features are any int8 vector on a fixed affine grid: log-mel bands
//! from [`QLogMelSpectrogram`](super::QLogMelSpectrogram) requantized to int8,
//! an int8 network's embedding, or quantized sensor readings. A higher score
//! is more anomalous; a deployment compares it with a threshold chosen on
//! normal data (for example the largest score seen on held-out normal samples
//! times a margin). Integer arithmetic only.

use super::features::isqrt32;

/// Checks the C++ `static_assert`s: at least one feature and one cluster, and
/// few enough features that a weighted distance fits 64 bits.
const fn check<const F: usize, const K: usize>() {
    assert!(F > 0, "at least one feature");
    assert!(K > 0, "at least one cluster or component");
    assert!(F <= 65536, "too many features for a 64-bit distance");
}

/// `sum_f w_f (a_f - b_f)^2`, or the unweighted sum when `w` is `None`.
fn weighted_squared_distance<const F: usize>(
    a: &[i8; F],
    b: &[i8; F],
    w: Option<&[u16; F]>,
) -> u64 {
    match w {
        None => {
            // At most 65,536 features of 255^2: below 2^32.
            let mut plain = 0u32;
            for (&x, &c) in a.iter().zip(b) {
                let d = i32::from(x) - i32::from(c);
                plain = plain.wrapping_add((d * d) as u32);
            }
            u64::from(plain)
        }
        Some(w) => {
            let mut sum = 0u64;
            for ((&x, &c), &wf) in a.iter().zip(b).zip(w) {
                let d = i32::from(x) - i32::from(c);
                sum = sum.wrapping_add(u64::from((d * d) as u32) * u64::from(wf));
            }
            sum
        }
    }
}

/// Whether squares come from 32-bit products only, here and in
/// [`QGaussianAnomaly::score`] ([`capped_square_as`]). Both forms give the
/// same results. In [`QKMeansAnomalyTrainer::learn`] a term is `x * 256 - c` with an
/// int8 `x` and an i16 `c`, so `|d| <= 65,535` and `d * d < 2^32`. ARMv6-M
/// has no 32x32 -> 64 multiply (a 64-bit product is a library call), so
/// there the square of `|d|` in a `u32` takes the learning step from 29,009
/// to 11,450 cycles on a Cortex-M0+; on Armv7-M the absolute value costs
/// more than the `smlal` it replaces (Cortex-M4F 2,509 against 2,774,
/// Cortex-M7 1,274 against 1,661). ARMv6-M is told apart as for
/// [`TWO_ROWS`].
/// `--cfg tinymind_armv6m_paths` selects the ARMv6-M form on any target, so
/// the differential fuzzer can check it on the host (see `lib.rs`).
const SQUARE_IN_32_BITS: bool = cfg!(any(not(target_has_atomic = "32"), tinymind_armv6m_paths));

/// The square of one learning-step distance term `d` (`|d| <= 65,535`).
#[inline(always)]
fn learn_square(d: i32) -> u64 {
    learn_square_as::<SQUARE_IN_32_BITS>(d)
}

/// [`learn_square`] in either form, so the host tests can compare them.
#[inline(always)]
pub(crate) fn learn_square_as<const IN_32_BITS: bool>(d: i32) -> u64 {
    if IN_32_BITS {
        let m = d.unsigned_abs();
        u64::from(m.wrapping_mul(m))
    } else {
        // One 32x32 -> 64 multiply (`smull`/`smlal`), as tinymind (C++) #383.
        (i64::from(d) * i64::from(d)) as u64
    }
}

/// `(d2 * inv) >> 24` without overflowing 64 bits: exact while `d2` fits 32
/// bits, and to 16 bits of `d2` beyond that, where the score is huge.
pub(crate) fn normalize_distance(d2: u64, inv: u32) -> u64 {
    if d2 <= u64::from(u32::MAX) {
        (d2 * u64::from(inv)) >> 24
    } else {
        ((d2 >> 16).wrapping_mul(u64::from(inv))) >> 8
    }
}

/// `round(a / b)` for `b > 0`, ties away from zero. A divisor that is not
/// positive (never passed) gives 0 instead of panicking. Exact while
/// `|a| + b / 2` fits an `i32`; past that (never passed) the sum saturates,
/// and the result can be one or more too close to zero.
pub(crate) fn rounded_divide(a: i32, b: i32) -> i32 {
    if b <= 0 {
        return 0;
    }
    if a >= 0 {
        a.saturating_add(b / 2) / b
    } else {
        -(a.saturating_neg().saturating_add(b / 2) / b)
    }
}

/// K-means anomaly score over `F` int8 features and `K` clusters (C++
/// `QKMeansAnomaly`).
///
/// ```text
/// score(x) = min over clusters k of |x - c_k|_w^2 / r_k^2, in Q8
/// ```
///
/// `|v|_w^2 = sum_f w_f v_f^2` is a squared distance with a weight per feature
/// (all weights 1 when `feature_weight` is `None`). The trainer sets `w_f`
/// inversely to how much feature `f` varies within the clusters of normal
/// data, which makes the distance a diagonal Mahalanobis distance: a feature
/// that is normally steady counts for more when it moves than one that
/// normally swings. `r_k^2` is cluster `k`'s mean squared radius, so a typical
/// member of a cluster scores about 256 and a sample twice as far from every
/// centroid as that cluster's typical member scores about 1024. Normalizing by
/// the radius lets a tight cluster and a loose one share one threshold.
///
/// [`score`](Self::score) returns `i32::MAX` if no cluster is in use. The
/// tables can live in flash, or in a [`QKMeansAnomalyTrainer`] that learned
/// them ([`QKMeansAnomalyTrainer::model`]).
///
/// ```
/// use tinymind::int8::QKMeansAnomaly;
///
/// // Two clusters over two features, each with mean squared radius 4 LSB^2.
/// static CENTROIDS: [[i8; 2]; 2] = [[0, 0], [100, 100]];
/// static INV_RADIUS_SQ: [u32; 2] = [1 << 30, 1 << 30]; // 2^32 / 4
/// let model: QKMeansAnomaly<'_, 2, 2> =
///     QKMeansAnomaly { centroids: &CENTROIDS, inv_radius_sq: &INV_RADIUS_SQ, feature_weight: None };
/// assert_eq!(model.score(&[2, 0]), 256); // a typical member: 4 / 4 in Q8
/// assert_eq!(model.score(&[98, 96]), 5 * 256); // 20 / 4
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QKMeansAnomaly<'a, const F: usize, const K: usize> {
    /// `K` centroids on the features' int8 grid.
    pub centroids: &'a [[i8; F]; K],
    /// `floor(2^32 / r_k^2)` per cluster, with `r_k^2` in the units of the
    /// weighted distance (LSB^2 times the weights); 0 marks a cluster that is
    /// not in use.
    pub inv_radius_sq: &'a [u32; K],
    /// One weight per feature (any fixed point; the trainer uses Q8), or
    /// `None` for an unweighted distance.
    pub feature_weight: Option<&'a [u16; F]>,
}

impl<const F: usize, const K: usize> QKMeansAnomaly<'_, F, K> {
    /// The anomaly score of `x` in Q8 (see the type's documentation),
    /// saturated to `i32::MAX`.
    pub fn score(&self, x: &[i8; F]) -> i32 {
        const { check::<F, K>() };
        let mut best = u64::MAX;
        for (c, &inv) in self.centroids.iter().zip(self.inv_radius_sq) {
            if inv == 0 {
                continue;
            }
            let d2 = weighted_squared_distance(x, c, self.feature_weight);
            best = best.min(normalize_distance(d2, inv));
        }
        i32::try_from(best).unwrap_or(i32::MAX)
    }
}

/// Learns a [`QKMeansAnomaly`] from normal samples on the device, one sample
/// at a time, in two phases (C++ `QKMeansAnomalyTrainer`):
///
/// - [`learn`](Self::learn): online (MacQueen) k-means. The first `K` samples
///   seed the centroids; after that each sample moves its nearest centroid by
///   `(x - c) / n`, `n` the number of samples that centroid has absorbed. Once
///   `n` reaches the cap set by [`set_maximum_count`](Self::set_maximum_count),
///   the step stays `1 / cap`: the centroid becomes a moving average that
///   follows slow drift. The centroids are kept in Q8 (`i16`), so steps far
///   below one LSB still accumulate. `learn` also measures how much each
///   feature varies around its centroid (from samples whose centroid has
///   absorbed at least 8), which sets the feature weights.
/// - [`calibrate`](Self::calibrate): the first call rounds the centroids to
///   int8, sets the feature weights and freezes both; every call adds the
///   weighted `|x - c|^2` to the nearest cluster's radius estimate. Calibrate
///   on normal samples not used in `learn` for an honest radius, or on the
///   same ones.
///
/// Feature weights: `w_f = 256 * mean_g(v_g) / v_f` in Q8, clamped to
/// `1..=65535`, where `v_f` is feature `f`'s mean squared deviation from its
/// centroid during learning.
/// [`set_feature_weighting(false)`](Self::set_feature_weighting) before
/// calibrating gives the plain Euclidean distance instead.
///
/// [`model`](Self::model) then gives the [`QKMeansAnomaly`], borrowing this
/// object. A cluster that no calibration sample reached is left out of the
/// score. Passing the learning data several times through `learn` brings
/// online k-means closer to batch k-means; one pass is enough for a
/// stationary signal.
///
/// Two measurements end before their 64-bit sums can overflow, after
/// `u32::MAX / F` samples (134 million for 32 features): the feature weights
/// take their variances from that many learned samples, and a cluster's radius
/// stops changing after that many calibration samples. The centroids keep
/// learning. (In the C++ a template parameter, `MaximumSamples`, can lower
/// the limit.)
///
/// RAM: `3 * K * F` bytes, plus 18 bytes per cluster and 10 per feature.
///
/// ```
/// use tinymind::int8::QKMeansAnomalyTrainer;
///
/// let mut trainer = QKMeansAnomalyTrainer::<2, 1>::new();
/// for i in 0..64i8 {
///     trainer.learn(&[i % 4, -(i % 4)]); // normal: a small wobble around (1.5, -1.5)
/// }
/// for i in 0..16i8 {
///     trainer.calibrate(&[i % 4, -(i % 4)]);
/// }
/// let model = trainer.model();
/// assert!(model.score(&[1, -1]) < 512);
/// assert!(model.score(&[40, -40]) > 100 * 256);
/// ```
#[derive(Clone, Debug)]
pub struct QKMeansAnomalyTrainer<const F: usize, const K: usize> {
    residual_sum: [u64; F],
    residual_count: u32,
    weight: [u16; F],
    centroid_q8: [[i16; F]; K],
    centroid: [[i8; F]; K],
    sum_squared_distance: [u64; K],
    calibration_count: [u32; K],
    inverse_radius_squared: [u32; K],
    count: [u16; K],
    maximum_count: u16,
    seeded: usize,
    frozen: bool,
    weighting: bool,
}

#[cfg(kani)]
impl<const F: usize, const K: usize> QKMeansAnomalyTrainer<F, K> {
    /// A trainer in any state the public methods can leave it in: every field
    /// symbolic, the cap at least 1, at most `K` clusters seeded, counts
    /// within the cap.
    pub(crate) fn any_state() -> Self {
        let t = QKMeansAnomalyTrainer {
            residual_sum: kani::any(),
            residual_count: kani::any(),
            weight: kani::any(),
            centroid_q8: kani::any(),
            centroid: kani::any(),
            sum_squared_distance: kani::any(),
            calibration_count: kani::any(),
            inverse_radius_squared: kani::any(),
            count: kani::any(),
            maximum_count: kani::any(),
            seeded: kani::any(),
            frozen: kani::any(),
            weighting: kani::any(),
        };
        kani::assume(t.maximum_count >= 1 && t.seeded <= K);
        kani::assume(t.count.iter().all(|&c| c <= t.maximum_count));
        t
    }

    /// The residual sums and how many samples are in them.
    pub(crate) fn residuals(&self) -> (&[u64; F], u32) {
        (&self.residual_sum, self.residual_count)
    }

    /// Cluster `k`'s sum of squared distances and its number of samples.
    pub(crate) fn distances(&self, k: usize) -> (u64, u32) {
        (self.sum_squared_distance[k], self.calibration_count[k])
    }

    pub(crate) fn is_frozen(&self) -> bool {
        self.frozen
    }
}

impl<const F: usize, const K: usize> Default for QKMeansAnomalyTrainer<F, K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const F: usize, const K: usize> QKMeansAnomalyTrainer<F, K> {
    /// How many samples a sum over samples and features can take (C++
    /// `SafeSampleCount`): one squared difference, weighted or in Q16, is
    /// below 2^32. `check` holds `F` to at most 65,536.
    pub(crate) const SAFE_SAMPLES: u32 = {
        check::<F, K>();
        u32::MAX / F as u32
    };

    /// A trainer with nothing learned, feature weighting on and the step cap
    /// at `u16::MAX`.
    pub const fn new() -> Self {
        const { check::<F, K>() };
        QKMeansAnomalyTrainer {
            residual_sum: [0; F],
            residual_count: 0,
            weight: [256; F],
            centroid_q8: [[0; F]; K],
            centroid: [[0; F]; K],
            sum_squared_distance: [0; K],
            calibration_count: [0; K],
            inverse_radius_squared: [0; K],
            count: [0; K],
            maximum_count: u16::MAX,
            seeded: 0,
            frozen: false,
            weighting: true,
        }
    }

    /// Forget everything learned and calibrated. The step cap and the
    /// weighting setting are kept.
    pub fn reset(&mut self) {
        *self = QKMeansAnomalyTrainer {
            maximum_count: self.maximum_count,
            weighting: self.weighting,
            ..Self::new()
        };
    }

    /// Weight the features (the default) or use the plain Euclidean distance.
    /// Takes effect in [`calibrate`](Self::calibrate) and [`model`](Self::model).
    pub fn set_feature_weighting(&mut self, enabled: bool) {
        self.weighting = enabled;
    }

    /// Cap the number of samples a centroid counts (0 is taken as 1): once a
    /// centroid has absorbed `count`, each new sample moves it by
    /// `(x - c) / count`, a moving average.
    pub fn set_maximum_count(&mut self, count: u16) {
        self.maximum_count = count.max(1);
    }

    /// One online k-means step on a normal sample (see the type's
    /// documentation). Does nothing once [`calibrate`](Self::calibrate) has
    /// been called.
    pub fn learn(&mut self, x: &[i8; F]) {
        self.learn_up_to(x, Self::SAFE_SAMPLES);
    }

    /// [`learn`](Self::learn) with the limit of the measurements as an
    /// argument, for the tests.
    #[inline(always)]
    fn learn_up_to(&mut self, x: &[i8; F], maximum_samples: u32) {
        if self.frozen {
            return;
        }
        if let Some(seed) = self.centroid_q8.get_mut(self.seeded) {
            for (c, &v) in seed.iter_mut().zip(x) {
                *c = i16::from(v) * 256;
            }
            if let Some(n) = self.count.get_mut(self.seeded) {
                *n = 1;
            }
            self.seeded += 1;
            return;
        }

        let mut nearest = 0;
        let mut best = u64::MAX;
        for (k, c) in self.centroid_q8.iter().enumerate() {
            let mut d2 = 0u64;
            for (&v, &cf) in x.iter().zip(c) {
                d2 = d2.wrapping_add(learn_square(i32::from(v) * 256 - i32::from(cf)));
            }
            if d2 < best {
                best = d2;
                nearest = k;
            }
        }

        let (Some(count), Some(centroid)) = (
            self.count.get_mut(nearest),
            self.centroid_q8.get_mut(nearest),
        ) else {
            return;
        };
        let settled = (*count >= 8) & (self.residual_count < maximum_samples);
        if *count < self.maximum_count {
            *count += 1;
        }
        let n = i32::from(*count);
        for ((c, &v), sum) in centroid.iter_mut().zip(x).zip(self.residual_sum.iter_mut()) {
            let residual = i32::from(v) * 256 - i32::from(*c);
            if settled {
                // Q16 LSB^2, below 2^32: `maximum_samples` of them fit.
                *sum = sum.wrapping_add((i64::from(residual) * i64::from(residual)) as u64);
            }
            // Between c and x * 256, so within i16.
            *c = (i32::from(*c) + rounded_divide(residual, n)) as i16;
        }
        self.residual_count = self.residual_count.wrapping_add(u32::from(settled));
    }

    /// Add a normal sample to the radius estimate of its nearest cluster. The
    /// first call freezes the centroids and the feature weights (see the
    /// type's documentation).
    pub fn calibrate(&mut self, x: &[i8; F]) {
        self.calibrate_up_to(x, Self::SAFE_SAMPLES);
    }

    /// [`calibrate`](Self::calibrate) with the limit as an argument, for the
    /// tests.
    #[inline(always)]
    fn calibrate_up_to(&mut self, x: &[i8; F], maximum_samples: u32) {
        if !self.frozen {
            self.freeze();
        }
        let weights = if self.weighting {
            Some(&self.weight)
        } else {
            None
        };
        let mut nearest = None;
        let mut best = u64::MAX;
        for (k, c) in self.centroid.iter().enumerate().take(self.seeded) {
            let d2 = weighted_squared_distance(x, c, weights);
            if d2 < best || nearest.is_none() {
                best = d2;
                nearest = Some(k);
            }
        }
        let Some(k) = nearest else {
            return;
        };
        let (Some(sum), Some(count), Some(inverse)) = (
            self.sum_squared_distance.get_mut(k),
            self.calibration_count.get_mut(k),
            self.inverse_radius_squared.get_mut(k),
        ) else {
            return;
        };
        if *count >= maximum_samples {
            return;
        }
        // Each distance is below 2^32 * F: `maximum_samples` of them fit.
        *sum = sum.wrapping_add(best);
        *count = count.wrapping_add(1);
        // r^2 = ceil(mean |x - c|^2), at least 1 LSB^2; the count is not 0.
        let n = u64::from(*count);
        let Some(radius_squared) = sum.wrapping_add(n.wrapping_sub(1)).checked_div(n) else {
            return;
        };
        let inv = (1u64 << 32) / radius_squared.max(1);
        *inverse = u32::try_from(inv).unwrap_or(u32::MAX);
    }

    /// The learned model, borrowing this trainer's tables. Before the first
    /// [`calibrate`](Self::calibrate) every cluster is out of use and the
    /// score is `i32::MAX`.
    pub fn model(&self) -> QKMeansAnomaly<'_, F, K> {
        QKMeansAnomaly {
            centroids: &self.centroid,
            inv_radius_sq: &self.inverse_radius_squared,
            feature_weight: if self.weighting {
                Some(&self.weight)
            } else {
                None
            },
        }
    }

    /// How many clusters have been seeded (at most `K`).
    pub fn seeded_clusters(&self) -> usize {
        self.seeded
    }

    /// How many learning samples each centroid has absorbed (capped by
    /// [`set_maximum_count`](Self::set_maximum_count)).
    pub fn learn_counts(&self) -> &[u16; K] {
        &self.count
    }

    /// How many calibration samples each cluster's radius is measured from (at
    /// most `u32::MAX / F`).
    pub fn calibration_counts(&self) -> &[u32; K] {
        &self.calibration_count
    }

    /// The int8 centroids (all zero before the first
    /// [`calibrate`](Self::calibrate)).
    pub fn centroids(&self) -> &[[i8; F]; K] {
        &self.centroid
    }

    /// The feature weights in Q8 (all 256 before the first
    /// [`calibrate`](Self::calibrate), or if no sample settled).
    pub fn feature_weights(&self) -> &[u16; F] {
        &self.weight
    }

    fn freeze(&mut self) {
        for (c, q8) in self.centroid.iter_mut().zip(&self.centroid_q8) {
            for (v, &q) in c.iter_mut().zip(q8) {
                *v = rounded_divide(i32::from(q), 256).clamp(-128, 127) as i8;
            }
        }
        if self.residual_count > 0 {
            let mut total = 0u64;
            for &s in &self.residual_sum {
                total = total.wrapping_add(s);
            }
            // w_f = 256 * (total / F) / sum_f, the residual count cancelling.
            let mean_variance = total / F as u64;
            for (w, &sum) in self.weight.iter_mut().zip(&self.residual_sum) {
                // Scale numerator and denominator down together until the
                // numerator times 256 fits 64 bits.
                let mut numerator = mean_variance;
                let mut denominator = sum;
                while numerator > (u64::MAX >> 9) {
                    numerator >>= 1;
                    denominator >>= 1;
                }
                // Each is below 2^63.
                let q = match (numerator * 256)
                    .wrapping_add(denominator / 2)
                    .checked_div(denominator)
                {
                    Some(q) => q.clamp(1, 65535),
                    None => 65535,
                };
                *w = q as u16;
            }
        }
        self.frozen = true;
    }
}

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
/// [`calibration::build_diag_gaussian_anomaly`](super::calibration::build_diag_gaussian_anomaly)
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
const TWO_ROWS: bool = cfg!(all(target_has_atomic = "32", not(tinymind_armv6m_paths)));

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
/// [`calibration::build_gaussian_anomaly`](super::calibration::build_gaussian_anomaly)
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

mod sealed {
    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
}

/// The values a [`QReconstructionError`] compares: `i8`, or `i16` for a 16x8
/// model (C++ `ReconstructionTraits`). Sealed.
pub trait ReconstructionValue: Copy + sealed::Sealed {
    /// The left shift that takes a mean of squared differences to one whose
    /// root is the score.
    #[doc(hidden)]
    const SCORE_SHIFT: u32;
    /// How many squared differences always add up within a `u64`.
    #[doc(hidden)]
    const SAFE_COUNT: u64;
    /// The squared difference of one input and one output value.
    #[doc(hidden)]
    fn squared_difference(self, output: Self, model: &QReconstructionError<Self>) -> u64;
}

impl ReconstructionValue for i8 {
    /// From a mean in Q8 to one in Q16, whose root is in Q8.
    const SCORE_SHIFT: u32 = 8;
    const SAFE_COUNT: u64 = 1 << 33;

    /// Kept to 1/16 of an output step, at most 255 * 8 * 16 + 255 * 16 =
    /// 36,720, so its square fits 32 bits. The product is at most 255 * 2^23
    /// ([`QReconstructionError::squared_error`] holds the multiplier in its
    /// range), and 2^15 more for the rounding still fits `i32`.
    #[inline(always)]
    fn squared_difference(self, output: i8, model: &QReconstructionError<i8>) -> u64 {
        let x = i32::from(self) - i32::from(model.input_zero_point);
        let y = (i32::from(output) - i32::from(model.output_zero_point)) * 16;
        let e = (x.wrapping_mul(model.multiplier).wrapping_add(1 << 15) >> 16) - y;
        u64::from((e * e) as u32)
    }
}

impl ReconstructionValue for i16 {
    const SCORE_SHIFT: u32 = 0;
    const SAFE_COUNT: u64 = 1 << 25;

    /// In whole output steps, at most 65,535 * 9, so a square is below 2^39
    /// and the product needs 64 bits.
    #[inline(always)]
    fn squared_difference(self, output: i16, model: &QReconstructionError<i16>) -> u64 {
        let x = i64::from(i32::from(self) - i32::from(model.input_zero_point));
        let y = i32::from(output) - i32::from(model.output_zero_point);
        let e = ((x * i64::from(model.multiplier) + (1 << 19)) >> 20) as i32 - y;
        (i64::from(e) * i64::from(e)) as u64
    }
}

/// Reconstruction error of an autoencoder (C++ `QReconstructionError`). A
/// network trained to copy normal data through a narrow layer copies an
/// anomaly badly, so the distance between its input and its output is an
/// anomaly score:
///
/// ```text
/// score = floor(sqrt(mean over i of e_i^2))
/// e_i   = (input_scale / output_scale) (x_i - zx) - (y_i - zy)
/// ```
///
/// the root mean squared error in steps of the output's grid: in 1/256 of a
/// step for `T = i8`, in whole steps for `T = i16`, and 65,535 when it is
/// larger. The input and the output are quantized on different grids, so the
/// raw values cannot be subtracted: `multiplier` brings the input onto the
/// output's grid first.
///
/// The score is a monotone function of the mean squared error, so it ranks
/// samples as the mean squared error does, up to rounding. It fits
/// [`QScoreHistogram`](super::uncertainty::QScoreHistogram), after a right
/// shift that leaves as many bins as the device can hold, and
/// [`QAbstentionGate`](super::uncertainty::QAbstentionGate).
///
/// [`calibration::build_reconstruction_error`](super::calibration::build_reconstruction_error)
/// makes one from the two grids, and the importers write it into the
/// generated module with `reconstruction=True`.
///
/// ```
/// use tinymind::int8::QReconstructionError;
///
/// // The input's step is twice the output's: the multiplier is 2 in Q20.
/// let model = QReconstructionError { multiplier: 2 << 20, input_zero_point: -10i8, output_zero_point: 7 };
/// let input = [-10, 0, -30]; // 0, 20 and -40 output steps
/// assert_eq!(model.score(&input, &[7, 27, -33]), 0); // a perfect copy
/// assert_eq!(model.score(&input, &[10, 30, -36]), 3 * 256); // off by 3 steps
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QReconstructionError<T: ReconstructionValue = i8> {
    /// `round(2^20 input_scale / output_scale)`, in `[1, 2^23]`; a value
    /// outside counts as the nearer end.
    pub multiplier: i32,
    /// The input grid's zero point.
    pub input_zero_point: T,
    /// The output grid's zero point.
    pub output_zero_point: T,
}

impl<T: ReconstructionValue> QReconstructionError<T> {
    /// The sum of `e_i^2` over the values of `input` and `output`, in 1/256
    /// of a squared output step (`i8`) or squared output steps (`i16`). If
    /// the slices differ in length, the longer one's extra values are
    /// ignored. `u64::MAX` if the sum does not fit, which only a slice of more
    /// than 2^25 `i16` or 2^33 `i8` values can reach.
    pub fn squared_error(&self, input: &[T], output: &[T]) -> u64 {
        self.add_squared_error(0, input, output)
    }

    /// `total` plus the [`squared_error`](Self::squared_error) of `input` and
    /// `output`, or `u64::MAX` if that does not fit.
    ///
    /// To score a clip of several windows by its mean squared error, start
    /// from 0, pass each window's total on to the next call, and the last one
    /// with the number of values to [`score_total`](Self::score_total). A total
    /// of `u64::MAX` scores 65535, so a clip has no length limit.
    ///
    /// ```
    /// use tinymind::int8::QReconstructionError;
    ///
    /// type Error = QReconstructionError<i8>;
    /// let model = Error { multiplier: 1 << 20, input_zero_point: 0, output_zero_point: 0 };
    /// let windows = [([1, 2], [4, 2]), ([5, 0], [5, 3])]; // off by 3, 0, 0 and 3
    /// let mut total = 0;
    /// for (input, output) in &windows {
    ///     total = model.add_squared_error(total, input, output);
    /// }
    /// assert_eq!(Error::score_total(total, 4), 543); // the root of 18 / 4, in 1/256
    /// ```
    pub fn add_squared_error(&self, total: u64, input: &[T], output: &[T]) -> u64 {
        // One comparison per call instead of one per value. With a 32-bit
        // `usize` it is always true for `i8`, and the other path is not built.
        let safe = T::SAFE_COUNT.min(usize::MAX as u64) as usize;
        if input.len().min(output.len()) <= safe {
            total.saturating_add(self.sum_of_squares(input, output))
        } else {
            self.add_squared_error_in_blocks(total, input, output, safe)
        }
    }

    /// [`add_squared_error`](Self::add_squared_error) of any number of values,
    /// checking the total after every `block` of them (at most
    /// `T::SAFE_COUNT`).
    #[inline(never)]
    fn add_squared_error_in_blocks(
        &self,
        total: u64,
        input: &[T],
        output: &[T],
        block: usize,
    ) -> u64 {
        let block = block.max(1);
        let blocks = input.chunks(block).zip(output.chunks(block));
        blocks.fold(total, |total, (x, y)| {
            total.saturating_add(self.sum_of_squares(x, y))
        })
    }

    /// The sum of `e_i^2` of at most `T::SAFE_COUNT` values.
    fn sum_of_squares(&self, input: &[T], output: &[T]) -> u64 {
        let model = Self {
            multiplier: self.multiplier.clamp(1, 1 << 23),
            ..*self
        };
        let pairs = input.iter().zip(output);
        pairs.fold(0, |sum: u64, (&x, &y)| {
            sum.wrapping_add(x.squared_difference(y, &model))
        })
    }

    /// [`score_total`](Self::score_total) for up to `u32::MAX` values.
    pub fn score_sum(sum: u64, count: u32) -> u16 {
        Self::score_total(sum, u64::from(count))
    }

    /// The score of `count` values whose
    /// [`add_squared_error`](Self::add_squared_error) adds up to `total` (C++
    /// `score(sum, count)`); 0 when `count` is 0.
    #[inline]
    pub fn score_total(total: u64, count: u64) -> u16 {
        let (mut sum, mut count) = (total, count);
        if count > u64::from(u32::MAX) {
            if sum == u64::MAX {
                return u16::MAX;
            }
            // Halving both until the count fits 32 bits keeps their quotient.
            let halvings = 32 - count.leading_zeros();
            sum >>= halvings;
            count >>= halvings;
        }
        if sum >= count << (32 - T::SCORE_SHIFT) {
            return if count == 0 { 0 } else { u16::MAX };
        }
        // The mean is below 2^32, so its root fits 16 bits.
        let mean = (sum << T::SCORE_SHIFT).checked_div(count);
        isqrt32(mean.unwrap_or(0) as u32).0 as u16
    }

    /// The score of one input and the output the network gave for it (see the
    /// type's documentation); 0 for empty slices.
    pub fn score(&self, input: &[T], output: &[T]) -> u16 {
        let count = input.len().min(output.len()) as u64;
        Self::score_total(self.squared_error(input, output), count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learn_square_forms_agree() {
        // Every term the learning step can form: x * 256 - c for an int8 x
        // and an i16 c.
        for d in -65_535..=65_535 {
            assert_eq!(
                learn_square_as::<true>(d),
                learn_square_as::<false>(d),
                "d = {d}"
            );
        }
        assert_eq!(learn_square_as::<true>(-65_535), 4_294_836_225);
    }

    #[test]
    fn rounded_divide_ties_away_from_zero() {
        assert_eq!(rounded_divide(5, 2), 3);
        assert_eq!(rounded_divide(-5, 2), -3);
        assert_eq!(rounded_divide(4, 3), 1);
        assert_eq!(rounded_divide(-4, 3), -1);
        assert_eq!(rounded_divide(-128 * 256, 256), -128);
        assert_eq!(rounded_divide(7, 0), 0);
    }

    #[test]
    fn normalize_distance_switches_form_above_32_bits() {
        assert_eq!(normalize_distance(1 << 20, 1 << 24), 1 << 20);
        let big = (1u64 << 40) + 12345;
        assert_eq!(normalize_distance(big, 1 << 24), (big >> 16) << 16);
    }

    #[test]
    fn capped_square_forms_agree() {
        let mut values = std::vec![0, i32::MIN, i32::MAX];
        for bit in 0..31 {
            for delta in [-2, -1, 0, 1, 2] {
                values.push((1i32 << bit).wrapping_add(delta));
            }
        }
        // Every low half under a few high halves, and a spread over all.
        for low in 0..=0xFFFF {
            values.extend([low, (1234 << 16) | low, (2047 << 16) | low]);
        }
        values.extend((0..200_000i64).map(|i| (i * 21_473 - (1 << 31)) as i32));
        for z in values.into_iter().flat_map(|z| [z, z.wrapping_neg()]) {
            let exact = (i128::from(z) * i128::from(z)).min(1 << 54) as u64;
            assert_eq!(capped_square_as::<true>(z), exact, "halves, z = {z}");
            assert_eq!(capped_square_as::<false>(z), exact, "product, z = {z}");
        }
    }

    /// The two-row form (Armv7-M and the host) and the one-row form
    /// (ARMv6-M) give the same scores, the cap and the saturation included.
    #[test]
    fn full_gaussian_row_forms_agree() {
        fn check<const F: usize, const W: usize>(state: &mut u64) {
            let mut next = || {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (*state >> 32) as u32
            };
            for trial in 0..40 {
                let big = trial % 4 == 0;
                let whitening: [[i16; W]; 2] = core::array::from_fn(|_| {
                    core::array::from_fn(|_| {
                        if big {
                            next() as i16
                        } else {
                            next() as i16 >> 4
                        }
                    })
                });
                let offset: [[i32; F]; 2] = core::array::from_fn(|_| {
                    core::array::from_fn(|_| (next() as i32) >> if big { 1 } else { 12 })
                });
                let shift = [(next() % 40) as u8, (next() % 40) as u8];
                let bias = [next() as i32 >> 8, next() as i32];
                let model = QGaussianAnomaly {
                    whitening: &whitening,
                    offset: &offset,
                    shift: &shift,
                    bias: &bias,
                };
                for _ in 0..8 {
                    let x: [i8; F] = core::array::from_fn(|_| next() as i8);
                    assert_eq!(
                        model.score_rows::<true, false>(&x),
                        model.score_rows::<false, true>(&x),
                        "F {F} trial {trial}"
                    );
                }
            }
        }
        let mut state = 0x5EED;
        check::<1, 1>(&mut state);
        check::<2, 3>(&mut state);
        check::<5, 15>(&mut state);
        check::<32, 528>(&mut state);
        check::<33, 561>(&mut state);
    }

    /// The C++ unit test's hand-computed values.
    #[test]
    fn reconstruction_total_in_blocks() {
        let model = QReconstructionError {
            multiplier: 1 << 23,
            input_zero_point: i16::MAX,
            output_zero_point: i16::MIN,
        };
        let x: std::vec::Vec<i16> = (0..100).map(|i| (i - 50) * 600).collect();
        let y: std::vec::Vec<i16> = x.iter().rev().map(|v| v / 3).collect();
        let whole = model.squared_error(&x, &y);
        assert!(whole > 1 << 40);
        for block in [0, 1, 7, 99, 100, 101, usize::MAX] {
            for total in [0, 12_345, u64::MAX - whole] {
                let blocks = model.add_squared_error_in_blocks(total, &x, &y, block);
                assert_eq!(blocks, total + whole, "block {block}");
                assert_eq!(model.add_squared_error(total, &x, &y), total + whole);
            }
            for total in [u64::MAX - whole + 1, u64::MAX] {
                let blocks = model.add_squared_error_in_blocks(total, &x, &y, block);
                assert_eq!(blocks, u64::MAX, "block {block}");
                assert_eq!(model.add_squared_error(total, &x, &y), u64::MAX);
            }
        }
        // The largest square, times the count that is said to be safe.
        let largest = model.squared_error(&[i16::MIN], &[i16::MAX]);
        assert!(largest.checked_mul(i16::SAFE_COUNT).is_some());
        let model = QReconstructionError {
            multiplier: 1 << 23,
            input_zero_point: 127i8,
            output_zero_point: -128,
        };
        let largest = model.squared_error(&[-128], &[127]);
        assert!(largest.checked_mul(i8::SAFE_COUNT).is_some());
        // Counts beyond 32 bits: the mean, not the count, sets the score.
        type Int16 = QReconstructionError<i16>;
        assert_eq!(Int16::score_total(9 << 33, 1 << 33), 3);
        assert_eq!(Int16::score_total(u64::MAX - 1, u64::MAX), 1);
        assert_eq!(Int16::score_total(u64::MAX, u64::MAX), u16::MAX);
        assert_eq!(Int16::score_total(u64::MAX, 0), 0);
    }

    /// tinymind (C++)'s
    /// `qanomaly_kmeans_trainer_stops_measuring_at_its_limit`, with the
    /// numbers its trainers give.
    #[test]
    fn trainer_stops_measuring_at_its_limit() {
        type Trainer = QKMeansAnomalyTrainer<2, 1>;
        assert_eq!(QKMeansAnomalyTrainer::<32, 1>::SAFE_SAMPLES, 134_217_727);
        let run = |maximum: u32| {
            let mut t = Trainer::new();
            // Feature 0 swings for the first 100 measured samples, feature 1
            // after.
            for i in 0..108 + 1000 {
                let sign = if i % 2 == 0 { 1 } else { -1 };
                let x = if i < 108 { [40, 2] } else { [2, 40] };
                t.learn_up_to(&x.map(|v| v * sign), maximum);
            }
            for _ in 0..100 {
                t.calibrate_up_to(&[1, 0], maximum);
            }
            let before = t.model().score(&[100, 100]);
            for _ in 0..50 {
                t.calibrate_up_to(&[100, 100], maximum);
            }
            let after = t.model().score(&[100, 100]);
            let counts = (t.learn_counts()[0], t.calibration_counts()[0]);
            (counts, *t.feature_weights(), before, after)
        };
        assert_eq!(
            run(100),
            ((1108, 100), [128, 51330], 1029160000, 1029160000)
        );
        assert_eq!(
            run(Trainer::SAFE_SAMPLES),
            ((1108, 150), [1348, 141], 2827774, 767)
        );
    }

    /// tinymind (C++)'s `qanomaly_gaussian_tables_out_of_range`.
    #[test]
    fn gaussian_tables_out_of_range() {
        let inside = ((1u64 << 27) - 1).pow(2);
        let near = (1 << 22) - (1 << 27);
        let cap = 1 << 54;
        for (offset, square) in [
            (i32::MIN, cap),
            (i32::MAX, cap),
            (near, cap),
            (near + 1, inside),
        ] {
            let score = |shift: u8| {
                let model = QGaussianAnomaly::<1, 1, 1> {
                    whitening: &[[i16::MIN]],
                    offset: &[[offset]],
                    shift: &[shift],
                    bias: &[5],
                };
                model.score(&[-128])
            };
            assert_eq!(score(30), ((square + (1 << 29)) >> 30) as i32 + 5);
            assert_eq!([63, 64, 65, 255].map(score), [5; 4]);
        }
    }

    #[test]
    fn reconstruction_error_exact_values() {
        type Int8 = QReconstructionError<i8>;
        let same = Int8 {
            multiplier: 1 << 20,
            input_zero_point: 3,
            output_zero_point: 3,
        };
        // Errors 3, 0, 4, 0: mean square 25 / 4.
        let (x, y) = ([10, -20, 30, 127], [13, -20, 26, 127]);
        assert_eq!(same.squared_error(&x, &y), 25 * 256);
        assert_eq!(same.score(&x, &y), 640);
        assert_eq!(same.score(&x, &x), 0);
        // Only the common length counts.
        assert_eq!(same.score(&x, &y[..1]), 3 * 256);
        assert_eq!(same.score(&x, &[]), 0);
        assert_eq!(same.score(&[], &[]), 0);

        // The largest int8 error, and the saturation around 256 steps.
        let widest = Int8 {
            multiplier: 1 << 23,
            input_zero_point: 127,
            output_zero_point: -128,
        };
        assert_eq!(widest.squared_error(&[-128], &[127]), 36_720 * 36_720);
        assert_eq!(widest.score(&[-128], &[127]), u16::MAX);
        assert_eq!(Int8::score_sum((3 << 24) - 1, 3), u16::MAX);
        assert_eq!(Int8::score_sum(3 * 65_535 * 65_535 / 256, 3), 65_534);
        assert_eq!(Int8::score_sum(u64::MAX, u32::MAX), u16::MAX);
        assert_eq!(Int8::score_sum(u64::MAX, 0), 0);

        let wide = QReconstructionError {
            multiplier: 1 << 23,
            input_zero_point: i16::MAX,
            output_zero_point: i16::MIN,
        };
        let largest = 65_535u64 * 9;
        assert_eq!(
            wide.squared_error(&[i16::MIN], &[i16::MAX]),
            largest * largest
        );
        assert_eq!(QReconstructionError::<i16>::score_sum(1 << 32, 1), u16::MAX);
        assert_eq!(
            QReconstructionError::<i16>::score_sum((1 << 32) - 1, 1),
            u16::MAX
        );
        assert_eq!(QReconstructionError::<i16>::score_sum(99, 1), 9);
    }

    #[test]
    fn unused_clusters_are_skipped() {
        let model: QKMeansAnomaly<'_, 1, 2> = QKMeansAnomaly {
            centroids: &[[0], [10]],
            inv_radius_sq: &[0, 1 << 24],
            feature_weight: None,
        };
        // Cluster 0 is closer but out of use; cluster 1's r^2 is 256.
        assert_eq!(model.score(&[0]), 100);
        let none: QKMeansAnomaly<'_, 1, 1> = QKMeansAnomaly {
            centroids: &[[0]],
            inv_radius_sq: &[0],
            feature_weight: None,
        };
        assert_eq!(none.score(&[0]), i32::MAX);
    }

    #[test]
    fn trainer_before_calibration_scores_max() {
        let mut t = QKMeansAnomalyTrainer::<3, 2>::new();
        t.learn(&[1, 2, 3]);
        assert_eq!(t.seeded_clusters(), 1);
        assert_eq!(t.model().score(&[1, 2, 3]), i32::MAX);
        t.reset();
        assert_eq!(t.seeded_clusters(), 0);
    }
}
