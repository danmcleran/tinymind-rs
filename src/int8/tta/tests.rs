use super::statistics::{
    HIGHEST_MEAN_Q16, LOWEST_MEAN_Q16, PowerOfTwo, div_round, mean_and_variance, shift_round,
    sqrt_u64,
};
use crate::int8::Requantizer;
use crate::int8::conv::QPointwiseConv2DPerChannel;
use crate::int8::tta::QTtaAdapter;
use crate::int8::tta::QTtaCalibrator;
use crate::int8::tta::QTtaTargets;
use core::num::NonZeroU32;
use core::num::NonZeroU64;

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
