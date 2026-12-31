use super::gaussian::capped_square_as;
use super::kmeans::{learn_square_as, normalize_distance, rounded_divide};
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

/// A feature that keeps one value while the trainer learns counts as varying by the rounding
/// to int8, 1/12 LSB^2, so one step in it does not look like a fault. The numbers are those
/// of tinymind (C++).
#[test]
fn a_constant_feature_counts_as_varying_by_the_rounding() {
    for (swing, weights, score) in [(1, [2373, 197], 1283), (2, [9305, 193], 1284)] {
        let mut trainer = QKMeansAnomalyTrainer::<4, 1>::new();
        let sample = |i: i32| {
            let v = if i % 2 == 0 { swing } else { -swing };
            [10, v, v, v]
        };
        (0..2000).for_each(|i| trainer.learn(&sample(i)));
        (0..2000).for_each(|i| trainer.calibrate(&sample(i)));
        let [constant, moving, ..] = *trainer.feature_weights();
        assert_eq!([constant, moving], weights);
        // One step in the constant feature; it scored 29,382 before the limit.
        assert_eq!(trainer.model().score(&[11, swing, swing, swing]), score);
    }
    // Nothing varies: every feature counts the same.
    let mut still = QKMeansAnomalyTrainer::<4, 1>::new();
    (0..100).for_each(|_| still.learn(&[1, 2, 3, 4]));
    still.calibrate(&[1, 2, 3, 4]);
    assert_eq!(still.feature_weights(), &[256; 4]);
}
