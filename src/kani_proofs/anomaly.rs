//! The anomaly scores and the k-means trainer (`int8::anomaly`).

use crate::int8::anomaly::kmeans::{normalize_distance, rounded_divide};
use crate::int8::{
    QDiagGaussianAnomaly, QGaussianAnomaly, QKMeansAnomaly, QKMeansAnomalyTrainer,
    QReconstructionError,
};

/// The normalized distance never overflows: below 2^32 it is
/// `(d2 * inv) >> 24`, above it `((d2 >> 16) * inv) >> 8`, both computed
/// exactly (for the weighted distances a score can produce, below 2^48).
#[kani::proof]
fn normalize_distance_is_exact() {
    let (d2, inv): (u64, u32) = (kani::any(), kani::any());
    kani::assume(d2 < 1 << 48);
    let exact = if d2 <= u64::from(u32::MAX) {
        (u128::from(d2) * u128::from(inv)) >> 24
    } else {
        (u128::from(d2 >> 16) * u128::from(inv)) >> 8
    };
    assert!(u128::from(normalize_distance(d2, inv)) == exact);
}

#[kani::proof]
#[kani::unwind(3)]
fn kmeans_score_never_panics() {
    let centroids: [[i8; 2]; 2] = kani::any();
    let inv: [u32; 2] = kani::any();
    let weights: [u16; 2] = kani::any();
    let model = QKMeansAnomaly {
        centroids: &centroids,
        inv_radius_sq: &inv,
        feature_weight: if kani::any() { Some(&weights) } else { None },
    };
    let x: [i8; 2] = kani::any();
    let score = model.score(&x);
    assert!(score >= 0);
}

/// `learn` from any reachable state never panics or overflows (the
/// centroid update stays within `i16`: see `trainer_step_stays_between`).
#[kani::proof]
#[kani::unwind(3)]
fn trainer_learn_never_panics() {
    let mut t = QKMeansAnomalyTrainer::<2, 2>::any_state();
    let x: [i8; 2] = kani::any();
    t.learn(&x);
}

/// The sums behind the feature weights and the radii never wrap: in any
/// state in which each is below its count times 2^32, and no count is
/// above the limit, that stays so after a learn and a calibration step,
/// and at the limit the sums still fit `u64`.
#[kani::proof]
#[kani::unwind(3)]
fn trainer_sums_stay_below_their_counts() {
    const F: u64 = 2;
    const SAFE: u32 = QKMeansAnomalyTrainer::<2, 1>::SAFE_SAMPLES;
    assert!((u64::from(SAFE) * F).checked_mul(1 << 32).is_some());
    let within = |t: &QKMeansAnomalyTrainer<2, 1>| {
        let (residuals, n) = t.residuals();
        let (distances, m) = t.distances(0);
        n <= SAFE
            && m <= SAFE
            && residuals.iter().all(|&s| s <= u64::from(n) << 32)
            && distances <= (u64::from(m) * F) << 32
    };
    let mut t = QKMeansAnomalyTrainer::<2, 1>::any_state();
    kani::assume(within(&t));
    let x: [i8; 2] = kani::any();
    if kani::any() {
        t.learn(&x);
    } else {
        kani::assume(t.is_frozen());
        t.calibrate(&x);
    }
    assert!(within(&t));
}

/// A pixel coordinate is the exact one, or `u32::MAX` if it is larger.
#[kani::proof]
fn fomo_pixels_are_exact_or_the_largest() {
    let (c, cells): (u16, u32) = (kani::any(), kani::any());
    let exact = (u128::from(c) * u128::from(cells) + 128) / 256;
    assert!(u128::from(crate::int8::fomo_to_pixels(c, cells)) == exact.min(u128::from(u32::MAX)));
}

/// `calibrate` (and the freeze on its first call) from any reachable
/// state never panics or overflows, and neither does the model it gives.
/// One feature and one cluster: the freeze's 64-bit divisions make a
/// larger trainer slow to check.
#[kani::proof]
#[kani::unwind(11)]
fn trainer_calibrate_never_panics() {
    let mut t = QKMeansAnomalyTrainer::<1, 1>::any_state();
    let x: [i8; 1] = kani::any();
    t.calibrate(&x);
    let y: [i8; 1] = kani::any();
    t.model().score(&y);
}

/// The step's bound: `|round(r / n)| <= |r|` for every residual a learn
/// step can see and every count, so `c + step` stays between `c` and
/// `x * 256`.
#[kani::proof]
fn trainer_step_stays_between() {
    let (x, c, n): (i8, i16, u16) = (kani::any(), kani::any(), kani::any());
    kani::assume(n >= 1);
    let residual = i32::from(x) * 256 - i32::from(c);
    let next = i32::from(c) + rounded_divide(residual, i32::from(n));
    let target = i32::from(x) * 256;
    assert!(next >= i32::from(c).min(target) && next <= i32::from(c).max(target));
}

#[kani::proof]
#[kani::unwind(3)]
fn gaussian_score_never_panics() {
    let means: [[i8; 2]; 2] = kani::any();
    let precision: [[u32; 2]; 2] = kani::any();
    let bias: [i32; 2] = kani::any();
    let model = QDiagGaussianAnomaly {
        means: &means,
        precision: &precision,
        bias: &bias,
    };
    let x: [i8; 2] = kani::any();
    model.score(&x);
}

/// The full-covariance score never panics, for any tables (shifts past
/// 64 bits included) and sample.
#[kani::proof]
#[kani::unwind(4)]
fn full_gaussian_score_never_panics() {
    let whitening: [[i16; 3]; 2] = kani::any();
    let offset: [[i32; 2]; 2] = kani::any();
    let shift: [u8; 2] = kani::any();
    let bias: [i32; 2] = kani::any();
    let model = QGaussianAnomaly {
        whitening: &whitening,
        offset: &offset,
        shift: &shift,
        bias: &bias,
    };
    let x: [i8; 2] = kani::any();
    model.score(&x);
}

/// The square from 16-bit halves (the ARMv6-M form) never overflows a
/// 32-bit product and stays within its cap, for every `z`. (That it is
/// exact is a unit test: the equality did not finish in 8 minutes here.)
#[kani::proof]
fn capped_square_from_halves_never_panics() {
    let z: i32 = kani::any();
    assert!(crate::int8::anomaly::gaussian::capped_square_as::<true>(z) <= 1 << 54);
}

/// One feature, one component: the score is `min(z^2, 2^54)` rounded
/// half up by the shift (any shift below 64), plus the bias, saturated
/// (spec in i128).
#[kani::proof]
#[kani::unwind(2)]
fn full_gaussian_score_rounds_and_caps() {
    let (w, o, s, b, x): (i16, i32, u8, i32, i8) = (
        kani::any(),
        kani::any(),
        kani::any(),
        kani::any(),
        kani::any(),
    );
    kani::assume(s < 64);
    let model = QGaussianAnomaly {
        whitening: &[[w]],
        offset: &[[o]],
        shift: &[s],
        bias: &[b],
    };
    let z = i128::from(w) * i128::from(x) - i128::from(o);
    let capped = (z * z).min(1 << 54);
    let quadratic = if s == 0 {
        capped
    } else {
        (capped + (1 << (s - 1))) >> s
    };
    let spec = (quadratic + i128::from(b)).clamp(i128::from(i32::MIN), i128::from(i32::MAX));
    assert!(i128::from(model.score(&[x])) == spec);
}

/// The int8 reconstruction error's 32-bit arithmetic is exact: for every
/// multiplier (held in its documented range) and any grids and values, its square is that of
/// the difference computed in `i64`, and at most 36,720^2.
#[kani::proof]
#[kani::unwind(2)]
fn reconstruction_square_is_exact_int8() {
    let (x, y): (i8, i8) = (kani::any(), kani::any());
    let model = QReconstructionError {
        multiplier: kani::any(),
        input_zero_point: kani::any(),
        output_zero_point: kani::any(),
    };
    let multiplier = i64::from(model.multiplier.clamp(1, 1 << 23));
    let scaled = (i64::from(x) - i64::from(model.input_zero_point)) * multiplier;
    let e = ((scaled + (1 << 15)) >> 16) - 16 * (i64::from(y) - i64::from(model.output_zero_point));
    assert!(e.abs() <= 36_720);
    assert!(model.squared_error(&[x], &[y]) == (e * e) as u64);
}

/// The error never panics for any total before it, multiplier (out of its
/// range too), grids, values and lengths up to 2, int8 and int16. `score`
/// is this and `score_total`, which the next proof covers.
#[kani::proof]
#[kani::unwind(4)]
fn reconstruction_error_never_panics() {
    let x: [i8; 2] = kani::any();
    let n: usize = kani::any();
    kani::assume(n <= 2);
    let narrow = QReconstructionError {
        multiplier: kani::any(),
        input_zero_point: kani::any(),
        output_zero_point: kani::any(),
    };
    narrow.add_squared_error(kani::any(), &x, &kani::any::<[i8; 2]>()[..n]);
    let y: [i16; 2] = kani::any();
    let wide = QReconstructionError {
        multiplier: kani::any(),
        input_zero_point: kani::any(),
        output_zero_point: kani::any(),
    };
    wide.add_squared_error(kani::any(), &kani::any::<[i16; 2]>()[..n], &y);
}

/// Any total and 64-bit count give a score without panicking; a mean past
/// the range saturates, and no values score 0.
#[kani::proof]
#[kani::unwind(17)]
fn reconstruction_score_total_saturates() {
    let (total, count): (u64, u64) = (kani::any(), kani::any());
    let score = QReconstructionError::<i8>::score_total(total, count);
    if count == 0 {
        assert!(score == 0);
    } else if total == u64::MAX && count > u64::from(u32::MAX)
        || count <= u64::from(u32::MAX) && total >> 24 >= count
    {
        assert!(score == u16::MAX);
    }
    QReconstructionError::<i16>::score_total(total, count);
}
