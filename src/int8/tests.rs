use super::dense::{dense_outputs, dot_with_zero_point};
use super::softmax::{exp_on_negative_values, one_over_one_plus_x};
use super::*;

/// What `run` writes, into an array that is not zero: a layer must not read its output.
fn output<T: Copy + From<i8>, const N: usize>(run: impl FnOnce(&mut [T; N])) -> [T; N] {
    let mut output = [T::from(0x55); N];
    run(&mut output);
    output
}

/// Four rows at a time give each output the sum one row at a time does,
/// on both sides of the input count from which they are used and for every
/// remainder of the output count.
#[test]
fn dense_four_rows_match_one_row() {
    fn check<const IN: usize, const OUT: usize>(state: &mut u32) {
        let mut byte = || {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*state >> 24) as i8
        };
        for _ in 0..8 {
            let input: [i8; IN] = core::array::from_fn(|_| byte());
            let weights: [[i8; IN]; OUT] =
                core::array::from_fn(|_| core::array::from_fn(|_| byte()));
            let biases: [i32; OUT] = core::array::from_fn(|_| i32::from(byte()) << 20);
            let zero_point = byte();
            for biases in [None, Some(&biases)] {
                // Every bit of the sum, through the output and its index.
                for shift in [0, 8, 16, 24] {
                    let take = |o: usize, acc: i32| (acc >> shift) as i8 ^ o as i8;
                    let expect: [i8; OUT] = core::array::from_fn(|o| {
                        let dot = dot_with_zero_point(&input, &weights[o], zero_point);
                        take(o, biases.map_or(0, |b| b[o]).wrapping_add(dot))
                    });
                    let four = output(|y| {
                        dense_outputs::<true, IN, OUT>(
                            &input, &weights, biases, zero_point, take, y,
                        )
                    });
                    let one = output(|y| {
                        dense_outputs::<false, IN, OUT>(
                            &input, &weights, biases, zero_point, take, y,
                        )
                    });
                    assert_eq!(four, expect, "{IN} x {OUT}, four rows");
                    assert_eq!(one, expect, "{IN} x {OUT}, one row");
                }
            }
        }
    }
    let mut state = 7;
    check::<15, 8>(&mut state);
    check::<16, 3>(&mut state);
    check::<16, 4>(&mut state);
    check::<17, 5>(&mut state);
    check::<33, 10>(&mut state);
    check::<64, 7>(&mut state);
}

/// The dense layers take the one-rounding loop only when every
/// requantizer allows it; a layer with one general-path requantizer must
/// still give `apply`'s results on every output.
#[test]
fn dense_requantizer_forms() {
    const IN: usize = 5;
    const OUT: usize = 4;
    let weights: [[i8; IN]; OUT] =
        core::array::from_fn(|o| core::array::from_fn(|i| (o as i8 * 37 - i as i8 * 29) | 1));
    let biases: [i32; OUT] = [1000, -2000, 300, -40];
    let input: [i8; IN] = [-128, -3, 0, 77, 127];
    let fast = Requantizer {
        multiplier: 1_518_500_250,
        shift: 9,
        zero_point: -5,
        qmin: -128,
        qmax: 127,
    };
    // A ratio of 2 (shift -1): the general, saturating path.
    let general = Requantizer {
        multiplier: 1 << 30,
        shift: -1,
        zero_point: 3,
        qmin: -100,
        qmax: 90,
    };
    let expect = |rqs: &[Requantizer; OUT]| -> [i8; OUT] {
        core::array::from_fn(|o| {
            rqs[o].apply(biases[o].wrapping_add(dot_with_zero_point(&input, &weights[o], -7)))
        })
    };
    for rqs in [[fast; OUT], [fast, fast, general, fast], [general; OUT]] {
        let layer = QDensePerChannel {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: -7,
            requantizers: &rqs,
        };
        assert_eq!(
            output(|y| layer.forward(&input, y)),
            expect(&rqs),
            "{rqs:?}"
        );
    }
    for rq in [fast, general] {
        let layer = QDense {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: -7,
            requantizer: rq,
        };
        assert_eq!(
            output(|y| layer.forward(&input, y)),
            expect(&[rq; OUT]),
            "{rq:?}"
        );
    }
    assert!(fast.one_rounding() && !general.one_rounding());
}

/// About 1.0 in Q0.31.
const Q31_ONE: i32 = i32::MAX;

fn i8_requant(multiplier: i32, shift: i32, zero_point: i8) -> Requantizer {
    Requantizer {
        multiplier,
        shift,
        zero_point,
        qmin: -128,
        qmax: 127,
    }
}

// Known answers from tinymind unit_test/quantization.
#[test]
fn high_mul_saturates_min_squared() {
    assert_eq!(
        saturating_rounding_doubling_high_mul(i32::MIN, i32::MIN),
        i32::MAX
    );
}

#[test]
fn rounding_divide_by_pot_cases() {
    assert_eq!(rounding_divide_by_pot(1234, 0), 1234);
    assert_eq!(rounding_divide_by_pot(-1234, 0), -1234);
    assert_eq!(rounding_divide_by_pot(1234, -3), 1234);
    for (x, expected) in [
        (8, 1),
        (11, 1),
        (12, 2),
        (15, 2),
        (-8, -1),
        (-12, -2),
        (-11, -1),
        (-13, -2),
    ] {
        assert_eq!(rounding_divide_by_pot(x, 3), expected, "{x} / 8");
    }
}

/// Both kinds of rounding against their definitions in 128 bits, whichever one the build
/// uses: every shift, ties, both signs of value and multiplier, and the ends of `i32`.
#[test]
fn both_roundings_match_their_definitions() {
    fn twice(x: i32, m: i32, e: i32) -> i128 {
        let high = i128::from(saturating_rounding_doubling_high_mul(x, m));
        // Nearest, a tie away from zero.
        let half = 1i128 << (e - 1);
        if high >= 0 {
            (high + half) >> e
        } else {
            -((-high + half) >> e)
        }
    }
    let ends = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
    let mut state = 1u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 32) as u32 as i32
    };
    let (mut ties, mut differences) = (0, 0);
    for e in 1..=31 {
        let mut check = |x: i32, m: i32| {
            let sum = i128::from(x) * i128::from(m) + (1i128 << (30 + e));
            let once = sum >> (31 + e);
            ties += usize::from(sum & ((1i128 << (31 + e)) - 1) == 0);
            assert_eq!(
                i128::from(multiply_as::<true>(x, m, e)),
                once,
                "{x} {m} {e}"
            );
            let double = twice(x, m, e);
            assert_eq!(
                i128::from(multiply_as::<false>(x, m, e)),
                double,
                "{x} {m} {e}"
            );
            assert!((once - double).abs() <= 1);
            differences += usize::from(once != double);
            let rq = Requantizer {
                multiplier: m,
                shift: e,
                zero_point: 3,
                qmin: -128,
                qmax: 127,
            };
            let to_i8 = |v: i128| (v + 3).clamp(-128, 127) as i8;
            assert_eq!(rq.apply_as::<true>(x), to_i8(once));
            assert_eq!(rq.apply_as::<false>(x), to_i8(double));
            if let Some(fast) = FastRequantizer::new(&rq) {
                assert_eq!(fast.apply_as::<true>(x), to_i8(once));
                assert_eq!(fast.apply_as::<false>(x), to_i8(double));
            }
        };
        for x in ends {
            for m in ends.into_iter().chain([1 << 30, -(1 << 30)]) {
                check(x, m);
            }
        }
        // Odd multiples of one half: x * 2^30 / 2^(31 + e) with x = k * 2^e.
        for k in [-5, -3, -1, 1, 3, 5] {
            if let Some(x) = i32::checked_mul(k, 1i32.wrapping_shl(e as u32)) {
                check(x, 1 << 30);
            }
        }
        for _ in 0..2000 {
            check(next(), next());
            check(next() >> 12, next() | 1 << 30);
        }
    }
    assert!(
        ties > 150 && differences > 1000,
        "{ties} ties, {differences} differences"
    );
    for s in (-40..=0).chain([32, 40]) {
        for x in ends {
            let (once, double) = (
                multiply_as::<true>(x, 1 << 30, s),
                multiply_as::<false>(x, 1 << 30, s),
            );
            assert_eq!(once, double);
        }
    }
}

#[test]
fn requantizer_known_answers() {
    let identity = i8_requant(Q31_ONE, 0, 0);
    assert_eq!(
        [identity.apply(0), identity.apply(50), identity.apply(-50)],
        [0, 50, -50]
    );
    assert_eq!([identity.apply(1000), identity.apply(-1000)], [127, -128]);
    let halve = i8_requant(Q31_ONE, 1, 0);
    assert_eq!(
        [halve.apply(100), halve.apply(-100), halve.apply(0)],
        [50, -50, 0]
    );
    let double = i8_requant(Q31_ONE, -1, 0);
    assert_eq!([double.apply(30), double.apply(-30)], [60, -60]);
    let zp = i8_requant(Q31_ONE, 0, 10);
    assert_eq!(
        [
            zp.apply(0),
            zp.apply(50),
            zp.apply(-50),
            zp.apply(200),
            zp.apply(-200)
        ],
        [10, 60, -40, 127, -128]
    );
}

/// tinymind (C++)'s `requantizer_saturating_path_at_int32_rails`, int8 part: the
/// saturating path's +-2^30 clamp gives the exact result, the rescaled value
/// plus the zero point clamped in i64.
#[test]
fn requantizer_saturating_path_at_rails() {
    let accs = [
        i32::MIN,
        i32::MIN + 1,
        -(1 << 30) - 1,
        -(1 << 30),
        -(1 << 30) + 1,
        -70000,
        -1,
        0,
        1,
        70000,
        (1 << 30) - 1,
        1 << 30,
        (1 << 30) + 1,
        i32::MAX - 1,
        i32::MAX,
    ];
    let multipliers = [0, 1, 1 << 30, Q31_ONE, -1, i32::MIN];
    let zero_points: [i8; 5] = [-128, -127, 0, 126, 127];
    let bounds: [[i8; 2]; 4] = [[-128, 127], [0, 127], [-128, 0], [0, 0]];
    let mut cases = 0;
    for shift in -31..=1 {
        for multiplier in multipliers {
            for zero_point in zero_points {
                for [qmin, qmax] in bounds {
                    let rq = Requantizer {
                        multiplier,
                        shift,
                        zero_point,
                        qmin,
                        qmax,
                    };
                    for acc in accs {
                        let sum =
                            i64::from(multiply_by_quantized_multiplier(acc, multiplier, shift))
                                + i64::from(zero_point);
                        let expected = sum.clamp(i64::from(qmin), i64::from(qmax));
                        assert_eq!(i64::from(rq.apply(acc)), expected);
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 10_000);
}

#[test]
fn dense_known_answers() {
    let unit = i8_requant(Q31_ONE, 0, 0);
    let w1 = [[1, 1]];
    let layer = QDense {
        weights: &w1,
        biases: Some(&[0]),
        input_zero_point: 0,
        requantizer: unit,
    };
    assert_eq!(output(|y| layer.forward(&[3, 5], y)), [8]);
    let w2 = [[2, 1], [-1, 3]];
    let layer = QDense {
        weights: &w2,
        biases: Some(&[0, 0]),
        input_zero_point: 0,
        requantizer: unit,
    };
    assert_eq!(output(|y| layer.forward(&[1, 2], y)), [4, 5]);
    let layer = QDense {
        weights: &w1,
        biases: Some(&[10]),
        input_zero_point: 0,
        requantizer: unit,
    };
    assert_eq!(output(|y| layer.forward(&[3, 5], y)), [18]);
    let w3 = [[2]];
    let layer = QDense {
        weights: &w3,
        biases: None,
        input_zero_point: 0,
        requantizer: unit,
    };
    assert_eq!(output(|y| layer.forward(&[4], y)), [8]);
}

#[test]
fn per_channel_dense_matches_dense_with_shared_requantizer() {
    let rq = Requantizer {
        multiplier: 1_200_000_000,
        shift: 6,
        zero_point: -3,
        qmin: -128,
        qmax: 127,
    };
    let weights = [[12, -7, 100], [-128, 5, 9]];
    let biases = [1000, -2000];
    let input = [-128, 0, 77];
    let shared = QDense {
        weights: &weights,
        biases: Some(&biases),
        input_zero_point: -5,
        requantizer: rq,
    };
    let per_channel = QDensePerChannel {
        weights: &weights,
        biases: Some(&biases),
        input_zero_point: -5,
        requantizers: &[rq, rq],
    };
    assert_eq!(
        output(|y| per_channel.forward(&input, y)),
        output(|y| shared.forward(&input, y))
    );
    // A different requantizer on output 1 changes only output 1.
    let other = Requantizer { shift: 4, ..rq };
    let mixed = QDensePerChannel {
        requantizers: &[rq, other],
        ..per_channel
    };
    let (a, b) = (
        output(|y| mixed.forward(&input, y)),
        output(|y| shared.forward(&input, y)),
    );
    assert_eq!(a[0], b[0]);
    assert_ne!(a[1], b[1]);
}

#[test]
fn activations() {
    assert_eq!([qrelu(-5, 0), qrelu(5, 0), qrelu(-128, -10)], [0, 5, -10]);
    assert_eq!(
        [qrelu6(-5, 0, 60), qrelu6(30, 0, 60), qrelu6(100, 0, 60)],
        [0, 30, 60]
    );
    assert_eq!(
        [lut_index(-128), lut_index(0), lut_index(127)],
        [0, 128, 255]
    );
    let mut lut = [0i8; LUT_SIZE];
    for (i, v) in lut.iter_mut().enumerate() {
        *v = (i as i32 - 128) as i8;
    }
    assert_eq!(apply_lut(-7, &lut), -7);
}

/// Every fraction the Taylor step of `exp_on_negative_values` can see (its
/// result depends on `a` only through `a mod 2^24`), with overflow checks on
/// in this debug build: none of its plain additions overflows. Also exp(0)
/// is 1 and the result never increases as `a` falls.
#[test]
fn softmax_exp_every_fraction() {
    let mut previous = exp_on_negative_values(0);
    assert_eq!(previous, i32::MAX);
    for a in (-(1 << 24)..0).rev() {
        let e = exp_on_negative_values(a);
        assert!(
            e > 0 && e <= previous,
            "exp({a}) = {e}, previous {previous}"
        );
        previous = e;
    }
    // Accuracy against f64 at whole and fractional points in Q5.26.
    for a in [-(1 << 26), -(3 << 24), -(5 << 26) - 12_345, -(31 << 26)] {
        let got = f64::from(exp_on_negative_values(a)) / 2f64.powi(31);
        let want = (f64::from(a) / 2f64.powi(26)).exp();
        // gemmlowp (and so TFLite) is accurate to about 1e-7 here.
        assert!((got - want).abs() < 1e-6, "exp({a}): {got} vs {want}");
    }
}

/// `one_over_one_plus_x` across its domain [0, 1) in Q0.31, against f64.
#[test]
fn softmax_reciprocal() {
    for a in (0..i32::MAX).step_by(4093).chain([i32::MAX]) {
        let got = f64::from(one_over_one_plus_x(a)) / 2f64.powi(31);
        let want = 1.0 / (1.0 + f64::from(a) / 2f64.powi(31));
        assert!((got - want).abs() < 1e-8, "1/(1+{a}): {got} vs {want}");
    }
}

#[test]
fn softmax_basics() {
    // Params for input scale 0.1, beta 1 (TFLite Micro computes these).
    let softmax = QSoftmax {
        input_multiplier: 1_717_986_918,
        input_left_shift: 23,
        diff_min: -248,
    };
    // One logit: probability 1, which saturates to 127.
    assert_eq!(output(|y| softmax.forward(&[5], y)), [127]);
    // Order is kept, and the probabilities sum to about 1 (256 steps).
    let y = output(|y| softmax.forward(&[10, 20, 30], y));
    assert!(y[0] < y[1] && y[1] < y[2]);
    let total: i32 = y.iter().map(|&v| i32::from(v) + 128).sum();
    assert!((254..=258).contains(&total), "{y:?}");
    // A logit at or below diff_min from the maximum gets exactly 0.
    assert_eq!(output(|y| softmax.forward(&[127, -128], y))[1], -128);
}
