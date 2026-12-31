//! Kani proofs: properties checked for *every* input, not a sample. Run with
//! `scripts/kani.sh` in the repository (setup: `cargo install --locked kani-verifier`, then `cargo kani setup`). Compiled only under `cfg(kani)`.
//!
//! Every harness also gets Kani's built-in checks for free: no panic, no
//! arithmetic overflow, no out-of-range shift, no out-of-bounds index.
//!
//! The specifications avoid the operations they check. "Wraps" is stated as a
//! congruence modulo 2^bits; "floors" and "truncates towards zero" are stated as
//! inequalities on a remainder, with the exact quotient as a free (`kani::any`)
//! variable constrained to be the only value that satisfies them. That keeps a
//! proof from restating the implementation, and keeps division (expensive for
//! the solver) out of the specification.

use crate::activation::{Activation, Relu, Sigmoid, Tanh};
use crate::lut::{SIGMOID_Q8_8, SIGMOID_Q16_16, TANH_Q8_8, TANH_Q16_16};
use crate::qformat::{Q8_8, Q16_16};

/// `x ≡ y (mod 2^bits)`.
fn congruent(x: i64, y: i64, bits: u32) -> bool {
    (x.wrapping_sub(y)).rem_euclid(1i64 << bits) == 0
}

/// Proofs for one format, generated per storage type and fractional-bit count.
macro_rules! format_proofs {
    ($module:ident, $s:ty, $frac:expr) => {
        mod $module {
            use super::congruent;
            use crate::qformat::{QValue, QValueRoundUp, Saturating, Scalar};

            type Q = QValue<$s, $frac>;
            type R = QValueRoundUp<$s, $frac>;
            const FRAC: u32 = $frac;
            const BITS: u32 = <$s>::BITS;

            fn any() -> Q {
                Q::from_raw(kani::any())
            }

            fn wide(q: Q) -> i64 {
                i64::from(q.raw())
            }

            fn bound_for_sign(a: Q) -> i64 {
                if a.raw() > 0 {
                    i64::from(<$s>::MAX)
                } else if a.raw() < 0 {
                    i64::from(<$s>::MIN)
                } else {
                    0
                }
            }

            #[kani::proof]
            fn add_and_sub_wrap() {
                let (a, b) = (any(), any());
                let mut c = a;
                c += b;
                assert!(congruent(wide(a + b), wide(a) + wide(b), BITS));
                assert!(congruent(wide(c), wide(a) + wide(b), BITS));
                assert!(congruent(wide(a - b), wide(a) - wide(b), BITS));
            }

            /// TruncatePolicy: the exact product floored to the format's
            /// resolution, then wrapped.
            #[kani::proof]
            fn mul_floors_then_wraps() {
                let (a, b) = (any(), any());
                // In i128 so the specification itself cannot overflow.
                let p = i128::from(wide(a)) * i128::from(wide(b));
                // f is the floor of p / 2^FRAC: the only integer with
                // f * 2^FRAC <= p < (f + 1) * 2^FRAC.
                let f: i64 = kani::any();
                let scaled = i128::from(f) * (1i128 << FRAC);
                kani::assume(scaled <= p && p - scaled < (1i128 << FRAC));
                assert!(congruent(wide(a * b), f, BITS));
            }

            /// `mul_round_toward_zero` (C++ `multiplyRoundTowardZero`): the
            /// exact product rounded toward zero to the format's resolution,
            /// then wrapped; the `Scalar` method is the same function.
            #[kani::proof]
            fn mul_round_toward_zero_then_wraps() {
                let (a, b) = (any(), any());
                let p = i128::from(wide(a)) * i128::from(wide(b));
                // z is p / 2^FRAC rounded toward zero: for p >= 0 the integer
                // with z * 2^FRAC <= p < (z + 1) * 2^FRAC, for p < 0 the one
                // with (z - 1) * 2^FRAC < p <= z * 2^FRAC.
                let z: i64 = kani::any();
                let scaled = i128::from(z) * (1i128 << FRAC);
                if p >= 0 {
                    kani::assume(scaled <= p && p - scaled < (1i128 << FRAC));
                } else {
                    kani::assume(p <= scaled && scaled - p < (1i128 << FRAC));
                }
                let r = a.mul_round_toward_zero(b);
                assert!(congruent(wide(r), z, BITS));
                assert!(<Q as Scalar>::mul_round_toward_zero(a, b) == r);
            }

            /// `mul_round_nearest` (C++ `multiplyRoundNearest`): the exact
            /// product rounded to nearest, ties away from zero, to the
            /// format's resolution, then wrapped; the `Scalar` method is the
            /// same function.
            #[kani::proof]
            fn mul_round_nearest_then_wraps() {
                let (a, b) = (any(), any());
                let p = i128::from(wide(a)) * i128::from(wide(b));
                // n is p / 2^FRAC rounded to nearest, ties away from zero:
                // |p - n * 2^FRAC| <= 2^(FRAC - 1), and a tie (equality)
                // takes the n further from zero, the one with p's sign.
                let n: i64 = kani::any();
                let scaled = i128::from(n) * (1i128 << FRAC);
                let half = 1i128 << (FRAC - 1);
                if p >= 0 {
                    kani::assume(p - half < scaled && scaled <= p + half);
                } else {
                    kani::assume(p - half <= scaled && scaled < p + half);
                }
                let r = a.mul_round_nearest(b);
                assert!(congruent(wide(r), n, BITS));
                assert!(<Q as Scalar>::mul_round_nearest(a, b) == r);
            }

            /// Division never panics, for any operands (Kani's built-in overflow
            /// and divide-by-zero checks; no functional specification).
            #[kani::proof]
            fn div_never_panics() {
                let _ = any() / any();
                let _ = any().div_int(kani::any());
            }

            /// `from_int(n)` is n * 2^FRAC wrapped (the fixed part truncated).
            #[kani::proof]
            fn from_int_scales_then_wraps() {
                let n: i32 = kani::any();
                assert!(congruent(
                    wide(Q::from_int(n)),
                    i64::from(n) * (1i64 << FRAC),
                    BITS
                ));
            }

            /// `pow2_neg(n)` is 2^-n in the format: 2^(FRAC - n) raw, zero once
            /// 2^-n is below the resolution, and the largest value for a 2^0
            /// that does not fit (Q1.15, Q1.31).
            #[kani::proof]
            fn pow2_neg_is_exact_or_zero() {
                let n: u32 = kani::any();
                let r = wide(Q::pow2_neg(n));
                if n > FRAC {
                    assert!(r == 0);
                } else {
                    assert!(r == (1i64 << (FRAC - n)).min(i64::from(<$s>::MAX)));
                }
            }

            #[kani::proof]
            fn zero_tolerance_matches_definition() {
                let a = any();
                let tolerance = 1i64 << if FRAC > 7 { FRAC - 7 } else { 1 };
                assert!(a.is_within_zero_tolerance() == (wide(a).abs() < tolerance));
            }

            #[kani::proof]
            fn comparisons_are_on_the_raw_value() {
                let (a, b) = (any(), any());
                assert!((a < b) == (a.raw() < b.raw()));
                assert!((a == b) == (a.raw() == b.raw()));
            }

            /// `QValueRoundUp` (C++ RoundUpPolicy): the exact product rounded
            /// to nearest, ties up, then wrapped.
            #[kani::proof]
            fn round_up_mul_rounds_half_up_then_wraps() {
                let (a, b) = (any(), any());
                let (ra, rb) = (R::from_raw(a.raw()), R::from_raw(b.raw()));
                let p = i128::from(wide(a)) * i128::from(wide(b));
                // n is p / 2^FRAC rounded to nearest, ties up:
                // n * 2^FRAC - half <= p < n * 2^FRAC + half.
                let n: i64 = kani::any();
                let scaled = i128::from(n) * (1i128 << FRAC);
                let half = 1i128 << (FRAC - 1);
                kani::assume(scaled - half <= p && p < scaled + half);
                assert!(congruent(i64::from((ra * rb).raw()), n, BITS));
            }

            /// `mul_int` (C++ `QValue * int`) is the exact product wrapped,
            /// in both types.
            #[kani::proof]
            fn mul_int_wraps() {
                let a = any();
                let n: i32 = kani::any();
                let r = a.mul_int(n);
                assert!(congruent(wide(r), wide(a) * i64::from(n), BITS));
                assert!(R::from_raw(a.raw()).mul_int(n).raw() == r.raw());
            }

            /// The exact value clamped to the storage type (MinMaxSaturatePolicy).
            fn clamped(x: i128) -> i64 {
                x.clamp(i128::from(<$s>::MIN), i128::from(<$s>::MAX)) as i64
            }

            /// `Saturating`: sums and `mul_int` are the exact result clamped,
            /// in both rounding types; division and `div_int` never panic.
            #[kani::proof]
            fn saturating_sums_clamp() {
                let (a, b) = (any(), any());
                let n: i32 = kani::any();
                let (sa, sb) = (Saturating(a), Saturating(b));
                let (wa, wb) = (i128::from(wide(a)), i128::from(wide(b)));
                assert!(wide((sa + sb).0) == clamped(wa + wb));
                let mut c = sa;
                c += sb;
                assert!(wide(c.0) == clamped(wa + wb));
                assert!(wide((sa - sb).0) == clamped(wa - wb));
                assert!(wide(sa.mul_int(n).0) == clamped(wa * i128::from(n)));
                let (ra, rb) = (Saturating(R::from_raw(a.raw())), Saturating(R::from_raw(b.raw())));
                assert!(i64::from((ra - rb).0.raw()) == clamped(wa - wb));
                let _ = sa / sb;
                let _ = sa.div_int(n);
                let _ = ra / rb;
            }

            /// `Saturating` products: the exact product rounded (floored,
            /// half up for `QValueRoundUp`, toward zero, to nearest with ties
            /// away), then clamped; the `Scalar` methods are the same functions.
            #[kani::proof]
            fn saturating_products_round_then_clamp() {
                let (a, b) = (any(), any());
                let (sa, sb) = (Saturating(a), Saturating(b));
                let p = i128::from(wide(a)) * i128::from(wide(b));
                let one = 1i128 << FRAC;
                let half = 1i128 << (FRAC - 1);
                // f: floor; u: half up; z: toward zero; n: nearest, ties away.
                let (f, u, z, n): (i64, i64, i64, i64) =
                    (kani::any(), kani::any(), kani::any(), kani::any());
                let (fs, us, zs, ns) = (
                    i128::from(f) * one,
                    i128::from(u) * one,
                    i128::from(z) * one,
                    i128::from(n) * one,
                );
                kani::assume(fs <= p && p - fs < one);
                kani::assume(us - half <= p && p < us + half);
                if p >= 0 {
                    kani::assume(zs <= p && p - zs < one);
                    kani::assume(p - half < ns && ns <= p + half);
                } else {
                    kani::assume(p <= zs && zs - p < one);
                    kani::assume(p - half <= ns && ns < p + half);
                }
                assert!(wide((sa * sb).0) == clamped(f.into()));
                let (ra, rb) = (Saturating(R::from_raw(a.raw())), Saturating(R::from_raw(b.raw())));
                assert!(i64::from((ra * rb).0.raw()) == clamped(u.into()));
                let tz = sa.mul_round_toward_zero(sb);
                assert!(wide(tz.0) == clamped(z.into()));
                assert!(<Saturating<Q> as Scalar>::mul_round_toward_zero(sa, sb) == tz);
                let tn = sa.mul_round_nearest(sb);
                assert!(wide(tn.0) == clamped(n.into()));
                assert!(<Saturating<Q> as Scalar>::mul_round_nearest(sa, sb) == tn);
            }

            /// The training step's `round_product` (C++
            /// `QTrainValue::roundProduct`): the raw words' product over
            /// 2^(2 FRAC), rounded to nearest, ties away from zero, in both
            /// types.
            #[kani::proof]
            fn round_product_rounds_half_away() {
                use crate::int8::train::sealed::TrainArith;
                let (a, b) = (any(), any());
                let p = i128::from(wide(a)) * i128::from(wide(b));
                let n: i64 = kani::any();
                let scaled = i128::from(n) * (1i128 << (2 * FRAC));
                let half = 1i128 << (2 * FRAC - 1);
                if p >= 0 {
                    kani::assume(p - half < scaled && scaled <= p + half);
                } else {
                    kani::assume(p - half <= scaled && scaled < p + half);
                }
                assert!(a.round_product(b) == n);
                assert!(R::from_raw(a.raw()).round_product(R::from_raw(b.raw())) == n);
            }
        }
    };
}

format_proofs!(q16_16, i32, 16);
format_proofs!(q8_8, i16, 8);
// Formats at the edges of the storage width: no fractional room, no integer room.
format_proofs!(q31_1, i32, 1);
format_proofs!(q1_31, i32, 31);
format_proofs!(q15_1, i16, 1);
format_proofs!(q1_15, i16, 15);

/// `Saturating::div_int` on `i16` storage: the exact quotient rounded toward
/// zero, then clamped; by zero, the bound for the dividend's sign (0 for 0).
/// One format stands for all, since the function does not use `FRAC`. On `i32`
/// storage the solver runs out of time on the division, so there only
/// `saturating_sums_clamp`'s "never panics" is proved.
macro_rules! saturating_div_int_proof {
    ($name:ident, $q:ident) => {
        #[kani::proof]
        fn $name() {
            use crate::qformat::{Saturating, $q};
            let x: i16 = kani::any();
            let n: i32 = kani::any();
            let r = Saturating($q::<i16, 8>::from_raw(x)).div_int(n).0.raw();
            if n == 0 {
                let bound = match x {
                    1.. => i16::MAX,
                    0 => 0,
                    _ => i16::MIN,
                };
                assert!(r == bound);
            } else if x == i16::MIN && n == -1 {
                // The only quotient that does not fit.
                assert!(r == i16::MAX);
            } else if n.unsigned_abs() > 1 << 15 {
                // Larger than any dividend.
                assert!(r == 0);
            } else {
                // r is x / n rounded toward zero: the only integer whose
                // remainder is smaller than n and has x's sign (or is 0).
                let x = i32::from(x);
                let rem = x - i32::from(r) * n;
                assert!(rem.abs() < n.abs());
                assert!(rem == 0 || (rem < 0) == (x < 0));
            }
        }
    };
}

saturating_div_int_proof!(saturating_div_int_i16, QValue);
saturating_div_int_proof!(saturating_div_int_round_up_i16, QValueRoundUp);

/// For every input, a table activation returns a value between its first and
/// last table entries (interpolation never overshoots), and the derivative
/// formula does not panic.
macro_rules! activation_proofs {
    ($name:ident, $q:ty, $s:ty, $act:ty, $table:expr) => {
        #[kani::proof]
        fn $name() {
            let x = <$q>::from_raw(kani::any());
            let y = <$act>::activate(x).raw();
            let first = $table[0] as $s;
            let last = $table[$table.len() - 1] as $s;
            assert!(first <= y && y <= last);
            let _ = <$act>::derivative(<$q>::from_raw(kani::any()));
        }
    };
}

activation_proofs!(tanh_q16_16_in_range, Q16_16, i32, Tanh, TANH_Q16_16);
activation_proofs!(
    sigmoid_q16_16_in_range,
    Q16_16,
    i32,
    Sigmoid,
    SIGMOID_Q16_16
);
activation_proofs!(tanh_q8_8_in_range, Q8_8, i16, Tanh, TANH_Q8_8);
activation_proofs!(sigmoid_q8_8_in_range, Q8_8, i16, Sigmoid, SIGMOID_Q8_8);

/// ReLU: max(0, x), derivative 0 or 1, for every input in both formats.
#[kani::proof]
fn relu_definition() {
    let x = Q16_16::from_raw(kani::any());
    let y = Relu::activate(x);
    assert!(y.raw() == x.raw().max(0));
    let d = Relu::derivative(y);
    assert!(d == Q16_16::ZERO || d == Q16_16::ONE);
    let x = Q8_8::from_raw(kani::any());
    assert!(Relu::activate(x).raw() == x.raw().max(0));
}

/// Int8 affine inference (`crate::int8`).
mod int8 {
    use crate::int8::{
        LUT_SIZE, QDense, QDensePerChannel, QSoftmax, Requantizer, apply_lut, bias_never_overflows,
        dense_outputs, dot_rows4, dot_with_zero_point, exp_on_negative_values, held_total,
        multiply_by_quantized_multiplier, one_over_one_plus_x, rounding_divide_by_pot,
        rounding_high_mul_divide_by_pot, saturating_shl, weight_sum_fits,
    };

    /// gemmlowp's two roundings, written as tinymind (C++)'s unit test writes them:
    /// the high multiply with a sign-dependent nudge and a division that
    /// truncates towards zero, then the remainder/threshold divide.
    fn two_step(x: i32, m: i32, e: i32) -> i32 {
        let h = if x == i32::MIN && m == i32::MIN {
            i32::MAX
        } else {
            let ab = i64::from(x) * i64::from(m);
            let nudge: i64 = if ab >= 0 { 1 << 30 } else { 1 - (1 << 30) };
            ((ab + nudge) / (1i64 << 31)) as i32
        };
        let mask = ((1u32 << e) - 1) as i32;
        let threshold = (mask >> 1) + i32::from(h < 0);
        (h >> e) + i32::from((h & mask) > threshold)
    }

    /// The requantizer's fused single-rounding path equals the two-step form
    /// wherever it is used (multiplier >= 0, 2 <= shift <= 31).
    #[kani::proof]
    fn fused_requantize_matches_two_step() {
        let (x, m, e): (i32, i32, i32) = (kani::any(), kani::any(), kani::any());
        kani::assume(m >= 0 && (2..=31).contains(&e));
        assert!(rounding_high_mul_divide_by_pot(x, m, e) == two_step(x, m, e));
    }

    /// The building blocks and the requantizer never panic, for any field
    /// values, including shifts far outside the documented range.
    #[kani::proof]
    fn requantizer_never_panics() {
        let (x, m, s): (i32, i32, i32) = (kani::any(), kani::any(), kani::any());
        let _ = rounding_divide_by_pot(x, s);
        let scaled = multiply_by_quantized_multiplier(x, m, s);
        // Past 31 to the right everything scales to 0.
        if s > 31 {
            assert!(scaled == 0);
        }
        let rq = Requantizer {
            multiplier: m,
            shift: s,
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        };
        let y = rq.apply(x);
        // With qmin <= qmax the result is inside the bounds, and it is the
        // zero point itself where everything scales to 0.
        if rq.qmin <= rq.qmax {
            assert!(rq.qmin <= y && y <= rq.qmax);
            if s > 31 {
                assert!(y == rq.zero_point.clamp(rq.qmin, rq.qmax));
            }
        }
    }

    /// The left shift in `multiply_by_quantized_multiplier` and `QAdd`:
    /// `x * 2^n` saturated to the `i32` range, for every `x` and every `n` up
    /// to 40 (each `n` above 31 takes the same branch as 31). The spec is in
    /// i128, where the product cannot overflow.
    #[kani::proof]
    fn saturating_shl_saturates() {
        let (x, n): (i32, u32) = (kani::any(), kani::any());
        kani::assume(n <= 40);
        let exact = i128::from(x) << n;
        let want = exact.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32;
        assert!(saturating_shl(x, n) == want);
    }

    /// A wrapped total becomes the exact one held at the ends of `i32`, for
    /// every bias and every weight sum of a layer that compiles.
    #[kani::proof]
    fn held_total_is_the_exact_sum_held() {
        let (bias, sum): (i32, i32) = (kani::any(), kani::any());
        let largest = 65_793 * 128 * 255;
        kani::assume((-largest..=largest).contains(&i64::from(sum)));
        let exact = i64::from(bias) + i64::from(sum);
        let want = exact.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        assert!(held_total(bias.wrapping_add(sum), bias) == want);
    }

    /// A bias that passes the once-per-filter test never takes a sum of that
    /// many products out of the `i32` range.
    #[kani::proof]
    fn a_bias_with_headroom_never_overflows() {
        let (bias, sum, products): (i32, i32, usize) = (kani::any(), kani::any(), kani::any());
        kani::assume(weight_sum_fits(&[products]));
        let largest = products as i64 * 128 * 255;
        kani::assume((-largest..=largest).contains(&i64::from(sum)));
        if bias_never_overflows(bias, products) {
            assert!(bias.checked_add(sum).is_some());
        }
    }

    /// Multiplication, padding and concatenation never panic, for any
    /// parameters and inputs.
    #[kani::proof]
    #[kani::unwind(4)]
    fn compose_never_panics() {
        let mul = crate::int8::QMul {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            requantizer: Requantizer {
                multiplier: kani::any(),
                shift: kani::any(),
                zero_point: kani::any(),
                qmin: kani::any(),
                qmax: kani::any(),
            },
        };
        let (a, b): ([i8; 2], [i8; 2]) = (kani::any(), kani::any());
        let mut y = [0i8; 2];
        mul.forward(&a, &b, &mut y);
        let x: [[[i8; 1]; 1]; 1] = kani::any();
        let mut padded = [[[0i8; 1]; 2]; 2];
        crate::int8::QPad2D::<1, 0, 0, 1> {
            pad_value: kani::any(),
        }
        .forward(&x, &mut padded);
        let concat = crate::int8::QConcat {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            requantizer_a: mul.requantizer,
            requantizer_b: Requantizer {
                multiplier: kani::any(),
                shift: kani::any(),
                zero_point: kani::any(),
                qmin: kani::any(),
                qmax: kani::any(),
            },
        };
        let xb: [[[i8; 2]; 1]; 1] = kani::any();
        let mut joined = [[[0i8; 3]; 1]; 1];
        concat.forward(&x, &xb, &mut joined);
        let mut widened = [[[0i8; 4]; 2]; 2];
        crate::int8::QPad2D::<1, 0, 0, 1, 2, 1> {
            pad_value: kani::any(),
        }
        .forward_channels(&x, &mut widened);
    }

    /// The broadcasting layers, their in-place forms, `QMul`'s in-place forms
    /// and the concatenation slices never panic, for any parameters and
    /// inputs.
    #[kani::proof]
    #[kani::unwind(5)]
    fn broadcast_never_panics() {
        let add = crate::int8::QAddBroadcast {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            left_shift: kani::any(),
            input_a_multiplier: kani::any(),
            input_a_shift: kani::any(),
            input_b_multiplier: kani::any(),
            input_b_shift: kani::any(),
            output_requantizer: any_requantizer(),
        };
        let mut a: [[i8; 2]; 2] = kani::any();
        let b: [i8; 2] = kani::any();
        let mut y = [[0i8; 2]; 2];
        add.forward(&a, &b, &mut y);
        add.forward_in_place(&mut a, &b);
        let mul = crate::int8::QMulBroadcast {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            requantizer: any_requantizer(),
        };
        let scalar: [i8; 1] = kani::any();
        mul.forward(&a, &scalar, &mut y);
        mul.forward_in_place(&mut a, &scalar);
        let plain = crate::int8::QMul {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            requantizer: any_requantizer(),
        };
        let mut c: [i8; 2] = kani::any();
        let mut d: [i8; 2] = kani::any();
        plain.forward_in_place(&mut c, &d);
        plain.forward_in_place_b(&c, &mut d);
        let x: [[[i8; 1]; 2]; 1] = kani::any();
        let mut joined = [[[0i8; 3]; 2]; 1];
        crate::int8::QConcatSlice::<0>.forward(&x, &mut joined);
        let xb: [[[i8; 2]; 2]; 1] = kani::any();
        crate::int8::QConcatSliceRequantized::<1> {
            input_zero_point: kani::any(),
            requantizer: any_requantizer(),
        }
        .forward(&xb, &mut joined);
    }

    fn any_requantizer() -> Requantizer {
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    /// One step of a 1-input, 2-unit int8 LSTM cell with cell state `C`, for
    /// any weights, biases, LUTs, multipliers, shifts, zero points, bounds,
    /// input and state: it never panics, and with `cell_qmin <= cell_qmax` the
    /// new cell state lies within them.
    fn lstm_step<C: crate::int8::CellStorage + kani::Arbitrary + PartialOrd>() {
        let (w_in, w_rec, biases): ([[[i8; 1]; 2]; 4], [[[i8; 2]; 2]; 4], [[i32; 2]; 4]) =
            (kani::any(), kani::any(), kani::any());
        let (sigmoid, tanh, tanh_cell): ([i8; 256], [i8; 256], [i8; 256]) =
            (kani::any(), kani::any(), kani::any());
        let cell = crate::int8::QLstmCell::<'_, 1, 2, C> {
            input_weights: &w_in,
            recurrent_weights: &w_rec,
            biases: &biases,
            input_zero_point: kani::any(),
            hidden_zero_point: kani::any(),
            cell_zero_point: kani::any(),
            input_to_lut_multiplier: kani::any(),
            input_to_lut_shift: kani::any(),
            recurrent_to_lut_multiplier: kani::any(),
            recurrent_to_lut_shift: kani::any(),
            sigmoid_lut: &sigmoid,
            tanh_lut: &tanh,
            f_times_c_multiplier: kani::any(),
            f_times_c_shift: kani::any(),
            i_times_g_multiplier: kani::any(),
            i_times_g_shift: kani::any(),
            cell_qmin: kani::any(),
            cell_qmax: kani::any(),
            cell_to_tanh_multiplier: kani::any(),
            cell_to_tanh_shift: kani::any(),
            tanh_cell_lut: &tanh_cell,
            output_requantizer: any_requantizer(),
        };
        let x: [i8; 1] = kani::any();
        let mut h: [i8; 2] = kani::any();
        let mut c: [C; 2] = kani::any();
        cell.forward(&x, &mut h, &mut c);
        if cell.cell_qmin <= cell.cell_qmax {
            assert!(
                c.iter()
                    .all(|v| cell.cell_qmin <= *v && *v <= cell.cell_qmax)
            );
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn lstm_int8_cell_never_panics() {
        lstm_step::<i8>();
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn lstm_int16_cell_never_panics() {
        lstm_step::<i16>();
    }

    /// One step of a 1-input, 2-unit int8 GRU cell, for any weights, biases,
    /// LUTs, multipliers, shifts, zero points, bounds, input and state: it
    /// never panics, and with `output_qmin <= output_qmax` the new hidden state
    /// lies within them.
    #[kani::proof]
    #[kani::unwind(5)]
    fn gru_cell_never_panics() {
        let (w_in, w_rec, biases): ([[[i8; 1]; 2]; 3], [[[i8; 2]; 2]; 3], [[i32; 2]; 3]) =
            (kani::any(), kani::any(), kani::any());
        let (sigmoid, tanh): ([i8; 256], [i8; 256]) = (kani::any(), kani::any());
        let cell = crate::int8::QGruCell::<'_, 1, 2> {
            input_weights: &w_in,
            recurrent_weights: &w_rec,
            biases: &biases,
            input_zero_point: kani::any(),
            hidden_zero_point: kani::any(),
            input_to_lut_multiplier: kani::any(),
            input_to_lut_shift: kani::any(),
            recurrent_to_lut_multiplier: kani::any(),
            recurrent_to_lut_shift: kani::any(),
            sigmoid_lut: &sigmoid,
            tanh_lut: &tanh,
            r_times_h_multiplier: kani::any(),
            r_times_h_shift: kani::any(),
            one_minus_z_times_n_multiplier: kani::any(),
            one_minus_z_times_n_shift: kani::any(),
            z_times_h_multiplier: kani::any(),
            z_times_h_shift: kani::any(),
            output_qmin: kani::any(),
            output_qmax: kani::any(),
        };
        let x: [i8; 1] = kani::any();
        let mut h: [i8; 2] = kani::any();
        cell.forward(&x, &mut h);
        if cell.output_qmin <= cell.output_qmax {
            assert!(
                h.iter()
                    .all(|v| cell.output_qmin <= *v && *v <= cell.output_qmax)
            );
        }
    }

    /// The subtractions (plain, in place, broadcast both ways) and PReLU never
    /// panic, for any parameters and inputs.
    #[kani::proof]
    #[kani::unwind(5)]
    fn sub_and_prelu_never_panic() {
        let sub = crate::int8::QSub {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            left_shift: kani::any(),
            input_a_multiplier: kani::any(),
            input_a_shift: kani::any(),
            input_b_multiplier: kani::any(),
            input_b_shift: kani::any(),
            output_requantizer: any_requantizer(),
        };
        let mut a: [i8; 2] = kani::any();
        let mut b: [i8; 2] = kani::any();
        let mut y = [0i8; 2];
        sub.forward(&a, &b, &mut y);
        sub.forward_in_place(&mut a, &b);
        sub.forward_in_place_b(&a, &mut b);
        let reversed = crate::int8::QSubBroadcast::<true> {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            left_shift: kani::any(),
            input_a_multiplier: kani::any(),
            input_a_shift: kani::any(),
            input_b_multiplier: kani::any(),
            input_b_shift: kani::any(),
            output_requantizer: any_requantizer(),
        };
        let scalar: [i8; 1] = kani::any();
        reversed.forward(&a, &scalar, &mut y);
        reversed.forward_in_place(&mut a, &scalar);
        let prelu = crate::int8::QPRelu {
            input_zero_point: kani::any(),
            alpha_zero_point: kani::any(),
            positive: any_requantizer(),
            negative: any_requantizer(),
        };
        let x: [[i8; 2]; 2] = kani::any();
        let alpha: [i8; 2] = kani::any();
        let mut z = [[0i8; 2]; 2];
        prelu.forward(&x, &alpha, &mut z);
        let mut w = x;
        prelu.forward_in_place(&mut w, &alpha);
    }

    /// REDUCE_MAX gives each column's maximum, ARG_MAX the first row holding
    /// it, and MAXIMUM / MINIMUM the larger / smaller operand, for every
    /// input (a 3 x 2 reduction, a broadcast pair).
    #[kani::proof]
    #[kani::unwind(4)]
    fn reductions_find_the_maximum() {
        let x: [[[i8; 2]; 3]; 1] = kani::any();
        let mut m = [[0i8; 2]; 1];
        let mut idx = [[0i8; 2]; 1];
        crate::int8::QReduceMax.forward(&x, &mut m);
        crate::int8::QArgMax.forward(&x, &mut idx);
        let i: usize = kani::any();
        kani::assume(i < 2);
        let col = [x[0][0][i], x[0][1][i], x[0][2][i]];
        let r = idx[0][i] as usize;
        assert!(r < 3);
        assert!(col.iter().all(|&v| v <= m[0][i]));
        assert_eq!(col[r], m[0][i]);
        assert!(col[..r].iter().all(|&v| v < m[0][i]));
        let (a, b): ([i8; 2], [i8; 1]) = (kani::any(), kani::any());
        let (mut hi, mut lo) = ([0i8; 2], [0i8; 2]);
        crate::int8::QMinMaxBroadcast::<true>.forward(&a, &b, &mut hi);
        crate::int8::QMinMaxBroadcast::<false>.forward(&a, &b, &mut lo);
        let j: usize = kani::any();
        kani::assume(j < 2);
        assert!(hi[j] >= a[j] && hi[j] >= b[0] && (hi[j] == a[j] || hi[j] == b[0]));
        assert!(lo[j] <= a[j] && lo[j] <= b[0] && (lo[j] == a[j] || lo[j] == b[0]));
    }

    /// TRANSPOSE moves every element to its permuted place, for every input
    /// (2 x 3 x 1 x 2 by permutation 3, 0, 2, 1: output (i0, i1, i2, i3) is
    /// input (i1, i3, i2, i0)).
    #[kani::proof]
    #[kani::unwind(4)]
    fn transpose_moves_each_element() {
        let x: [i8; 12] = kani::any();
        let mut y = [0i8; 12];
        crate::int8::QTranspose::<2, 3, 1, 2, 3, 0, 2, 1>.forward(&x, &mut y);
        let (i0, i1, i3): (usize, usize, usize) = (kani::any(), kani::any(), kani::any());
        kani::assume(i0 < 2 && i1 < 2 && i3 < 3);
        assert_eq!(y[(i0 * 2 + i1) * 3 + i3], x[(i1 * 3 + i3) * 2 + i0]);
    }

    /// Bilinear resizing keeps a constant map constant under every option,
    /// upsampling and downsampling: the four Q10 x Q10 weights always sum to
    /// 2^20, even where half-pixel centres extrapolate.
    #[kani::proof]
    #[kani::unwind(7)]
    fn bilinear_keeps_a_constant_map() {
        let v: i8 = kani::any();
        let x = [[[v]; 2]; 3];
        let mut up = [[[0i8; 1]; 3]; 2];
        crate::int8::QResizeBilinear2D::<false, false>.forward(&x, &mut up);
        let mut aligned = up;
        crate::int8::QResizeBilinear2D::<true, false>.forward(&x, &mut aligned);
        let mut half = up;
        crate::int8::QResizeBilinear2D::<false, true>.forward(&x, &mut half);
        for out in [up, aligned, half] {
            assert!(out.as_flattened().iter().all(|p| p[0] == v));
        }
    }

    /// Nearest-neighbour resizing with any index tables (out of range
    /// included) and batched products with any parameters, both operands
    /// transposed and the left one broadcast, never panic.
    #[kani::proof]
    #[kani::unwind(4)]
    fn resize_and_matmul_never_panic() {
        let x: [[[i8; 1]; 2]; 2] = kani::any();
        let (rows, columns): ([u16; 3], [u16; 2]) = (kani::any(), kani::any());
        let mut y = [[[0i8; 1]; 2]; 3];
        crate::int8::QResizeNearest2D {
            rows: &rows,
            columns: &columns,
        }
        .forward(&x, &mut y);
        let mm = crate::int8::QBatchMatMul::<true, true> {
            lhs_zero_point: kani::any(),
            rhs_zero_point: kani::any(),
            output_requantizer: any_requantizer(),
        };
        let lhs: [[[i8; 2]; 3]; 1] = kani::any();
        let rhs: [[[i8; 3]; 1]; 2] = kani::any();
        let mut p = [[[0i8; 1]; 2]; 2];
        mm.forward(&lhs, &rhs, &mut p);
    }

    /// The elementwise addition never panics, for any parameters and inputs,
    /// shifts far outside the documented range included.
    #[kani::proof]
    fn add_never_panics() {
        let add = crate::int8::QAdd {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            left_shift: kani::any(),
            input_a_multiplier: kani::any(),
            input_a_shift: kani::any(),
            input_b_multiplier: kani::any(),
            input_b_shift: kani::any(),
            output_requantizer: Requantizer {
                multiplier: kani::any(),
                shift: kani::any(),
                zero_point: kani::any(),
                qmin: kani::any(),
                qmax: kani::any(),
            },
        };
        let (a, b): ([i8; 1], [i8; 1]) = (kani::any(), kani::any());
        let mut y = [0i8; 1];
        add.forward(&a, &b, &mut y);
    }

    /// Both in-place additions never panic, for any parameters and inputs.
    /// (Their equality with `forward` is the unit test
    /// `every_form_equals_forward`: a symbolic proof of it ran past 25
    /// minutes, two copies of the 32x32 multiply.)
    #[kani::proof]
    fn add_in_place_never_panics() {
        let add = crate::int8::QAdd {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            left_shift: kani::any(),
            input_a_multiplier: kani::any(),
            input_a_shift: kani::any(),
            input_b_multiplier: kani::any(),
            input_b_shift: kani::any(),
            output_requantizer: Requantizer {
                multiplier: kani::any(),
                shift: kani::any(),
                zero_point: kani::any(),
                qmin: kani::any(),
                qmax: kani::any(),
            },
        };
        let (mut a, mut b): ([i8; 1], [i8; 1]) = (kani::any(), kani::any());
        if kani::any() {
            add.forward_in_place(&mut a, &b);
        } else {
            add.forward_in_place_b(&a, &mut b);
        }
    }

    /// A dense layer never panics, for any weights, biases, inputs and
    /// requantizer.
    #[kani::proof]
    fn dense_never_panics() {
        let weights: [[i8; 3]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let with_bias: bool = kani::any();
        let layer = QDense {
            weights: &weights,
            biases: if with_bias { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizer: Requantizer {
                multiplier: kani::any(),
                shift: kani::any(),
                zero_point: kani::any(),
                qmin: kani::any(),
                qmax: kani::any(),
            },
        };
        let input: [i8; 3] = kani::any();
        let _ = layer.forward(&input);
    }

    /// The per-channel dense layer never panics either.
    #[kani::proof]
    fn dense_per_channel_never_panics() {
        let weights: [[i8; 3]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let requantizers: [Requantizer; 2] = [
            Requantizer {
                multiplier: kani::any(),
                shift: kani::any(),
                zero_point: kani::any(),
                qmin: kani::any(),
                qmax: kani::any(),
            },
            Requantizer {
                multiplier: kani::any(),
                shift: kani::any(),
                zero_point: kani::any(),
                qmin: kani::any(),
                qmax: kani::any(),
            },
        ];
        let layer = QDensePerChannel {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [i8; 3] = kani::any();
        let _ = layer.forward(&input);
    }

    /// Four rows at a time give the four rows' dot products.
    #[kani::proof]
    fn dot_rows4_is_four_dot_products() {
        let x: [i8; 2] = kani::any();
        let w: [[i8; 2]; 4] = kani::any();
        let zero_point: i8 = kani::any();
        let sums = dot_rows4(&x, [&w[0], &w[1], &w[2], &w[3]], zero_point);
        for (o, sum) in sums.iter().enumerate() {
            assert!(*sum == dot_with_zero_point(&x, &w[o], zero_point));
        }
    }

    /// The dense layers' output loop never panics with four rows at a time
    /// and a remainder, for any weights, biases and inputs.
    #[kani::proof]
    fn dense_four_rows_never_panics() {
        let weights: [[i8; 16]; 5] = kani::any();
        let biases: [i32; 5] = kani::any();
        let input: [i8; 16] = kani::any();
        let biases = if kani::any() { Some(&biases) } else { None };
        let _ =
            dense_outputs::<true, 16, 5>(&input, &weights, biases, kani::any(), |_, acc| acc as i8);
    }

    /// The softmax's exponential and reciprocal never panic, for any input,
    /// in or out of their domains.
    #[kani::proof]
    fn softmax_parts_never_panic() {
        let _ = exp_on_negative_values(kani::any());
        let _ = one_over_one_plus_x(kani::any());
    }

    /// The softmax layer never panics, for any parameters and logits.
    #[kani::proof]
    fn softmax_never_panics() {
        let softmax = QSoftmax {
            input_multiplier: kani::any(),
            input_left_shift: kani::any(),
            diff_min: kani::any(),
        };
        let input: [i8; 2] = kani::any();
        let _ = softmax.forward(&input);
    }

    #[kani::proof]
    fn lut_never_panics() {
        let lut: [i8; LUT_SIZE] = [0; LUT_SIZE];
        let _ = apply_lut(kani::any(), &lut);
    }
}

/// Trees: the walk, the ensemble and the validity checks never panic, for any
/// pool (indices in or out of range, cycles), root, class, base score and input.
mod tree {
    use crate::tree::{QCompactTree, QCompactTreeNode, QDecisionTree, QGbdt, QTreeNode, walk_tree};

    fn any_node() -> QTreeNode<i8> {
        QTreeNode {
            feature: kani::any(),
            threshold: kani::any(),
            left: kani::any(),
            right: kani::any(),
            leaf_value: kani::any(),
        }
    }

    #[kani::proof]
    #[kani::unwind(7)]
    fn walk_never_panics() {
        let nodes = [any_node(), any_node(), any_node(), any_node()];
        let x: [i8; 2] = kani::any();
        let max_nodes: usize = kani::any();
        kani::assume(max_nodes <= 6);
        let _ = walk_tree(&nodes, kani::any(), &x, max_nodes);
        let tree = QDecisionTree::<'_, i8, 4, 2>::new(&nodes);
        let _ = (tree.predict(&x), tree.is_valid());
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn ensemble_never_panics() {
        let nodes = [any_node(), any_node(), any_node()];
        let roots: [i16; 2] = kani::any();
        let classes: [i16; 2] = kani::any();
        let base: [i32; 2] = kani::any();
        let gbdt = QGbdt::<'_, i8, 2, 2, 3, 2> {
            nodes: &nodes,
            tree_root: &roots,
            tree_class: &classes,
            base_score: if kani::any() { Some(&base) } else { None },
        };
        let x: [i8; 2] = kani::any();
        let _ = (gbdt.forward(&x), gbdt.predict(&x), gbdt.is_valid());
    }

    fn any_packed() -> QCompactTreeNode<u8, i8, u8> {
        QCompactTreeNode {
            feature: kani::any(),
            threshold: kani::any(),
            left: kani::any(),
            right: kani::any(),
        }
    }

    /// A packed tree never panics and every walk ends, for any table (back
    /// edges included) and root; and a table `is_valid` accepts always ends at
    /// one of its leaves, as the C++ table does.
    #[kani::proof]
    #[kani::unwind(5)]
    fn compact_walk_never_panics() {
        let nodes = [any_packed(), any_packed(), any_packed()];
        let leaves: [i8; 3] = kani::any();
        let tree = QCompactTree::<'_, u8, i8, u8, i8, 3, 3, 2> {
            nodes: &nodes,
            leaves: &leaves,
            root: kani::any(),
        };
        let x: [i8; 2] = kani::any();
        let v = tree.predict(&x);
        if tree.is_valid() {
            assert!(leaves.iter().any(|&l| i32::from(l) == v));
        }
    }
}

/// Q-learning: no panic for any Q values, rates, exploration percentage,
/// states, actions and rewards, whatever the environment returns (more valid
/// actions than `ACTIONS`, random integers out of range).
mod qlearn {
    use crate::activation::{Linear, Relu};
    use crate::neuralnet::MultilayerPerceptron;
    use crate::qformat::Q8_8;
    use crate::qlearn::{Environment, Experience, QLearner, QNetwork, QTable, QValues};

    struct AnyEnvironment;

    impl Environment<3> for AnyEnvironment {
        fn valid_actions(&self, _state: usize, actions: &mut [usize; 3]) -> usize {
            *actions = kani::any();
            kani::any()
        }

        fn random_int(&mut self, _min: usize, _max: usize) -> usize {
            kani::any()
        }
    }

    fn any_q8_8() -> Q8_8 {
        Q8_8::from_raw(kani::any())
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn qlearner_never_panics() {
        let table = QTable::<Q8_8, 2, 3>::from_values([
            [any_q8_8(), any_q8_8(), any_q8_8()],
            [any_q8_8(), any_q8_8(), any_q8_8()],
        ]);
        let mut q = QLearner::<Q8_8, AnyEnvironment, 2, 3, _>::with_q_values(
            AnyEnvironment,
            table,
            any_q8_8(),
            any_q8_8(),
            kani::any(),
        );
        if kani::any() {
            q.start_new_episode();
        }
        let _ = q.take_action(kani::any());
        q.update_from_experience(&Experience {
            state: kani::any(),
            action: kani::any(),
            reward: any_q8_8(),
            new_state: kani::any(),
        });
        let _ = q.take_action(kani::any());
    }

    fn encode(state: usize) -> [Q8_8; 1] {
        [Q8_8::from_raw(state as i16)]
    }

    /// The deep Q-network's reads and its training step never panic, for any
    /// weights, rates, states, actions (in or out of range), targets and
    /// refresh interval (1 input, 1 hidden neuron, 2 actions).
    #[kani::proof]
    #[kani::unwind(4)]
    fn qnetwork_never_panics() {
        let mut net = MultilayerPerceptron::<Q8_8, Relu, Linear, 1, 1, 2>::new(any_q8_8);
        net.set_learning_rate(any_q8_8());
        net.set_momentum_rate(any_q8_8());
        net.set_acceleration_rate(any_q8_8());
        let mut q = QNetwork::new(net, encode, kani::any());
        let _ = q.q_value(kani::any(), kani::any());
        let _ = q.future_q_value(kani::any(), kani::any());
        q.set_q_value(kani::any(), kani::any(), any_q8_8());
        q.set_q_value(kani::any(), kani::any(), any_q8_8());
        let _ = q.future_q_value(kani::any(), kani::any());
    }
}

/// Int8 convolutions and pooling: no panic for any weights, biases, inputs,
/// zero points and requantizers, with windows reaching into padding on every
/// side; the pooling divide rounds half away from zero.
mod conv {
    use crate::int8::add::FastAddInput;
    use crate::int8::pool::{rounded_divide, wide_mean};
    use crate::int8::{
        FastRequantizer, QAvgPool2D, QConv2D, QConv2DGeneral, QConv2DPerChannel, QConvTranspose2D,
        QDepthwiseConv2D, QGlobalAvgPool2D, QMaxPool2D, QPointwiseConv2D,
        QPointwiseConv2DPerChannel, Requantizer, rounding_divide_by_pot, saturating_shl,
    };

    fn any_requantizer() -> Requantizer {
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    /// A 2x2 kernel over a 2x2 input, stride 2 down with one row of padding
    /// on top, stride 1 across with one column on the right: two outputs,
    /// each with taps in the padding.
    #[kani::proof]
    #[kani::unwind(6)]
    fn conv_never_panics() {
        let weights: [[[[i8; 1]; 2]; 2]; 1] = kani::any();
        let biases: [i32; 1] = kani::any();
        let layer: QConv2D<'_, 1, 2, 2, 1, 2, 1, 1, 0, 0, 1> = QConv2D {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizer: any_requantizer(),
        };
        let input: [[[i8; 1]; 2]; 2] = kani::any();
        let mut output = [[[0i8; 1]; 2]; 1];
        layer.forward(&input, &mut output);
    }

    /// Two input channels, so the layer takes its 16-bit band path: a 2x2
    /// kernel over a 2x2 input padded on the bottom and the left, so one
    /// window lies inside the input and the others reach into the padding.
    #[kani::proof]
    #[kani::unwind(6)]
    fn conv_band_never_panics() {
        let weights: [[[[i8; 2]; 2]; 2]; 1] = kani::any();
        let biases: [i32; 1] = kani::any();
        let requantizers = [any_requantizer()];
        let layer: QConv2DPerChannel<'_, 2, 2, 2, 1, 1, 1, 0, 1, 1, 0> = QConv2DPerChannel {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 2]; 2]; 2] = kani::any();
        let mut output = [[[0i8; 1]; 2]; 2];
        layer.forward(&input, &mut output);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn conv_per_channel_never_panics() {
        let weights: [[[[i8; 1]; 2]; 2]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let layer: QConv2DPerChannel<'_, 1, 2, 2, 2, 1, 1, 0, 1, 1, 0> = QConv2DPerChannel {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 1]; 1]; 1] = kani::any();
        let mut output = [[[0i8; 2]; 1]; 1];
        layer.forward(&input, &mut output);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn depthwise_never_panics() {
        let weights: [[[i8; 2]; 2]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let layer: QDepthwiseConv2D<'_, 2, 2, 2, 1, 1, 1, 0, 0, 1> = QDepthwiseConv2D {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 2]; 1]; 1] = kani::any();
        let mut output = [[[0i8; 2]; 1]; 1];
        layer.forward(&input, &mut output);
    }

    /// A depthwise window over the whole input (one output pixel, no
    /// padding): the path that subtracts the zero point per tap.
    #[kani::proof]
    #[kani::unwind(4)]
    fn one_output_depthwise_never_panics() {
        let weights: [[[i8; 2]; 2]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let layer: QDepthwiseConv2D<'_, 2, 2, 2> = QDepthwiseConv2D {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 2]; 2]; 2] = kani::any();
        let mut output = [[[0i8; 2]; 1]; 1];
        layer.forward(&input, &mut output);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn pointwise_never_panics() {
        let weights: [[i8; 2]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let input: [[[i8; 2]; 1]; 1] = kani::any();
        let mut output = [[[0i8; 2]; 1]; 1];
        let layer = QPointwiseConv2D {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizer: any_requantizer(),
        };
        layer.forward(&input, &mut output);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn pointwise_per_channel_never_panics() {
        let weights: [[i8; 2]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let input: [[[i8; 2]; 1]; 1] = kani::any();
        let mut output = [[[0i8; 2]; 1]; 1];
        let requantizers = [any_requantizer(), any_requantizer()];
        let layer = QPointwiseConv2DPerChannel {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        layer.forward(&input, &mut output);
    }

    /// The filter-pair path needs rows of `PAIR_MIN_CHANNELS` (32); three
    /// pixels also reach its odd last pixel. (The odd last filter runs the
    /// one-filter path the harnesses above cover.)
    #[kani::proof]
    #[kani::unwind(34)]
    fn pointwise_pairs_never_panic() {
        let weights: [[i8; 32]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let input: [[[i8; 32]; 1]; 3] = kani::any();
        let mut output = [[[0i8; 2]; 1]; 3];
        let requantizers = [any_requantizer(), any_requantizer()];
        let layer = QPointwiseConv2DPerChannel {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        layer.forward(&input, &mut output);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn pools_never_panic() {
        let input: [[[i8; 1]; 3]; 2] = kani::any();
        let mut output = [[[0i8; 1]; 2]; 1];
        QMaxPool2D::<2, 2, 1, 1>.forward(&input, &mut output);
        let avg = QAvgPool2D::<2, 2, 1, 1> {
            qmin: kani::any(),
            qmax: kani::any(),
        };
        avg.forward(&input, &mut output);
        let global = QGlobalAvgPool2D {
            qmin: kani::any(),
            qmax: kani::any(),
        };
        let _ = global.forward(&input);
    }

    /// Two groups of one channel, a 2x2 kernel dilated by 2 down, padding on
    /// the top and the right: taps in the padding and both groups' channels.
    #[kani::proof]
    #[kani::unwind(6)]
    fn conv_general_never_panics() {
        let weights: [[[[i8; 1]; 2]; 2]; 2] = kani::any();
        let biases: [i32; 2] = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let layer: QConv2DGeneral<'_, 1, 2, 2, 2, 1, 1, 1, 0, 0, 1, 2, 1, 2> = QConv2DGeneral {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 2]; 2]; 2] = kani::any();
        let mut output = [[[0i8; 2]; 2]; 1];
        layer.forward(&input, &mut output);
    }

    /// Stride 2 down and 1 across with a padding row on top, into an output
    /// with rows no tap reaches.
    #[kani::proof]
    #[kani::unwind(6)]
    fn conv_transpose_never_panics() {
        let weights: [[[[i8; 2]; 2]; 2]; 1] = kani::any();
        let biases: [i32; 1] = kani::any();
        let requantizers = [any_requantizer()];
        let layer: QConvTranspose2D<'_, 2, 2, 2, 1, 2, 1, 1, 0> = QConvTranspose2D {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 2]; 1]; 2] = kani::any();
        let mut output = [[[0i8; 1]; 2]; 4];
        layer.forward(&input, &mut output);
    }

    /// Padded max and average pools: windows clipped at the top-left and the
    /// bottom-right, every range (qmin > qmax included).
    #[kani::proof]
    #[kani::unwind(4)]
    fn padded_pools_never_panic() {
        let input: [[[i8; 1]; 2]; 2] = kani::any();
        let mut output = [[[0i8; 1]; 2]; 2];
        QMaxPool2D::<2, 2, 1, 1, 1, 0, 0, 1>.forward(&input, &mut output);
        let avg = QAvgPool2D::<2, 2, 1, 1, 1, 0, 0, 1> {
            qmin: kani::any(),
            qmax: kani::any(),
        };
        avg.forward(&input, &mut output);
    }

    /// The one-rounding form of an input of `QAdd` (tinymind (C++)'s
    /// `FastAddInput`) gives exactly the two-step rescaling's result, for every
    /// input and all parameters it accepts. The two steps are written out so
    /// that their product `x * multiplier` is half the doubled one, which is
    /// even: two separate multiplications are far harder to compare. (143 s;
    /// 265 s with the default solver.)
    #[kani::proof]
    #[kani::solver(kissat)]
    fn fast_add_input_matches_two_steps() {
        let (zero_point, x): (i8, i8) = (kani::any(), kani::any());
        let (left_shift, multiplier, shift): (i32, i32, i32) =
            (kani::any(), kani::any(), kani::any());
        if let Some(fast) = FastAddInput::new(zero_point, left_shift, multiplier, shift) {
            let difference = i32::from(x) - i32::from(zero_point);
            let shifted = saturating_shl(difference, left_shift.max(0).unsigned_abs());
            // The left shift did not saturate, and doubling cannot overflow.
            assert!(shifted.abs() <= 1 << 29);
            let product = i64::from(shifted * 2) * i64::from(multiplier) / 2;
            let high = ((product + (1 << 30)) >> 31) as i32;
            assert!(fast.apply(x) == rounding_divide_by_pot(high, shift));
        }
    }

    /// The prepared requantizer the conv layers use (tinymind (C++)'s
    /// `FastRequantizer`) gives exactly `Requantizer::apply`'s result, for every
    /// accumulator and every requantizer it accepts.
    #[kani::proof]
    fn fast_requantizer_matches_apply() {
        let rq = any_requantizer();
        if let Some(fast) = FastRequantizer::new(&rq) {
            let acc: i32 = kani::any();
            assert!(fast.apply(acc) == rq.apply(acc));
        }
    }

    /// The one-rounding form the dense layers run when every requantizer
    /// allows it gives exactly `Requantizer::apply`'s result, for every
    /// accumulator; for any other requantizer it never panics.
    #[kani::proof]
    fn apply_one_rounding_matches_apply() {
        let rq = any_requantizer();
        let acc: i32 = kani::any();
        let r = rq.apply_one_rounding(acc);
        if rq.one_rounding() {
            assert!(r == rq.apply(acc));
        }
    }

    /// `wide_mean` over any columns of a small map, in range or not: the mean
    /// of the taps rounded half away from zero, 0 without taps.
    #[kani::proof]
    #[kani::unwind(4)]
    fn wide_mean_rounds_half_away() {
        let rows: [[[i16; 1]; 3]; 1] = kani::any();
        let (first, last): (usize, usize) = (kani::any(), kani::any());
        let r = i64::from(wide_mean(&rows, (first, last), 0));
        let (mut sum, mut taps) = (0i64, 0i64);
        if first <= last && last <= 3 {
            for (w, pixel) in rows[0].iter().enumerate() {
                if first <= w && w < last {
                    sum += i64::from(pixel[0]);
                    taps += 1;
                }
            }
        }
        let error = r * taps - sum;
        assert!(2 * error.abs() <= taps);
        if taps == 0 {
            assert_eq!(r, 0);
        } else if 2 * error.abs() == taps {
            assert!((r * taps).abs() > sum.abs());
        }
        assert_eq!(wide_mean(&rows, (0, 3), 1), 0); // no such channel
    }

    /// Total for every numerator and denominator.
    #[kani::proof]
    fn rounded_divide_never_panics() {
        let _ = rounded_divide(kani::any(), kani::any());
    }

    /// For a positive denominator and a numerator the bias cannot push past
    /// the `i32` rails, the result is the nearest integer to `n / d`, ties
    /// away from zero.
    #[kani::proof]
    fn rounded_divide_rounds_half_away() {
        let (n, d): (i32, i32) = (kani::any(), kani::any());
        kani::assume(d > 0 && i64::from(n).abs() <= i64::from(i32::MAX - d / 2));
        let r = i64::from(rounded_divide(n, d));
        let (n, d) = (i64::from(n), i64::from(d));
        let error = r * d - n;
        assert!(2 * error.abs() <= d);
        if 2 * error.abs() == d {
            assert!((r * d).abs() > n.abs());
        }
    }
}

/// LSTM, Elman and GRU networks: no panic for any weights, rates, clipping
/// range, inputs and targets, over two steps with training and a reset (one
/// input, one cell or neuron, one output in Q8.8, Elman and GRU also in
/// round-up Q8.8; every loop is over the network's const sizes).
mod recurrent {
    use crate::activation::{Sigmoid, Tanh};
    use crate::qformat::{Q8_8, QValueRoundUp};
    use crate::recurrent::{ElmanNetwork, GruNetwork, LstmNetwork};

    fn any_q8_8() -> Q8_8 {
        Q8_8::from_raw(kani::any())
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn lstm_never_panics() {
        let mut nn = LstmNetwork::<Q8_8, Tanh, Sigmoid, 1, 1, 1>::new(any_q8_8);
        nn.set_learning_rate(any_q8_8());
        nn.set_momentum_rate(any_q8_8());
        nn.set_acceleration_rate(any_q8_8());
        if kani::any() {
            nn.set_gradient_clip(Some((any_q8_8(), any_q8_8())));
        }
        nn.feed_forward(&[any_q8_8()]);
        nn.train(&[any_q8_8()]);
        if kani::any() {
            nn.reset_state();
        }
        nn.feed_forward(&[any_q8_8()]);
        let _ = (nn.calculate_error(&[any_q8_8()]), nn.learned_values());
    }

    /// Two steps of an Elman network over any value type with `any`.
    fn elman_steps<V>(any: fn() -> V)
    where
        V: crate::qformat::Scalar,
        Tanh: crate::activation::Activation<V>,
        Sigmoid: crate::activation::Activation<V>,
    {
        let mut nn = ElmanNetwork::<V, Tanh, Sigmoid, 1, 1, 1>::new(any);
        nn.set_learning_rate(any());
        nn.set_momentum_rate(any());
        nn.set_acceleration_rate(any());
        if kani::any() {
            nn.set_gradient_clip(Some((any(), any())));
        }
        nn.feed_forward(&[any()]);
        nn.train(&[any()]);
        if kani::any() {
            nn.reset_state();
        }
        nn.feed_forward(&[any()]);
        let _ = (nn.calculate_error(&[any()]), nn.learned_values());
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn elman_never_panics() {
        elman_steps(any_q8_8);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn elman_round_up_never_panics() {
        elman_steps(|| QValueRoundUp::<i16, 8>::from_raw(kani::any()));
    }

    /// Two steps of a GRU network over any value type with `any`.
    fn gru_steps<V>(any: fn() -> V)
    where
        V: crate::qformat::Scalar,
        Tanh: crate::activation::Activation<V>,
        Sigmoid: crate::activation::Activation<V>,
    {
        let mut nn = GruNetwork::<V, Sigmoid, 1, 1, 1>::new(any);
        nn.set_learning_rate(any());
        nn.set_momentum_rate(any());
        nn.set_acceleration_rate(any());
        if kani::any() {
            nn.set_gradient_clip(Some((any(), any())));
        }
        nn.feed_forward(&[any()]);
        nn.train(&[any()]);
        if kani::any() {
            nn.reset_state();
        }
        nn.feed_forward(&[any()]);
        let _ = (nn.calculate_error(&[any()]), nn.learned_values());
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn gru_never_panics() {
        gru_steps(any_q8_8);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn gru_round_up_never_panics() {
        gru_steps(|| QValueRoundUp::<i16, 8>::from_raw(kani::any()));
    }
}

/// The quantized FFT: the Q1.15 multiply floors, the saturation clamps, and the
/// transforms (complex and real-input) never panic or overflow for any samples and any twiddle tables
/// (`-32768` included), which the built-in overflow checks cover; magnitudes
/// saturate only at the both-rails bin.
mod fft {
    use crate::int8::fft::{q15_mul, saturate_i16};
    use crate::int8::{QFft1D, QRFft1D};

    /// `q15_mul(a, b)` is `floor(a * b / 2^15)`: the only `q` with
    /// `q * 2^15 <= a * b < (q + 1) * 2^15`.
    #[kani::proof]
    fn q15_mul_floors() {
        let (a, b): (i16, i16) = (kani::any(), kani::any());
        let p = i64::from(a) * i64::from(b);
        let q = i64::from(q15_mul(i32::from(a), i32::from(b)));
        assert!(q * 32768 <= p && p < (q + 1) * 32768);
    }

    #[kani::proof]
    fn saturate_i16_clamps() {
        let v: i32 = kani::any();
        let s = i32::from(saturate_i16(v));
        assert!(s == v.max(-32768).min(32767));
    }

    fn any_fft_4<'a>(c: &'a [i16; 2], s: &'a [i16; 2]) -> QFft1D<'a, 4, 2> {
        QFft1D {
            twiddle_cos: c,
            twiddle_sin: s,
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn fft_forward_never_panics() {
        let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
        let (mut re, mut im): ([i16; 4], [i16; 4]) = (kani::any(), kani::any());
        any_fft_4(&c, &s).forward(&mut re, &mut im);
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn fft_inverse_never_panics() {
        let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
        let (mut re, mut im): ([i16; 4], [i16; 4]) = (kani::any(), kani::any());
        any_fft_4(&c, &s).inverse(&mut re, &mut im);
    }

    /// Skipping the saturation when both products fit in `i16` (the
    /// Cortex-M0+ form) gives exactly the saturating form's results, for any
    /// samples and any twiddle: one butterfly (N = 2), which every butterfly
    /// of every length runs.
    #[kani::proof]
    #[kani::unwind(3)]
    fn fft_saturation_skip_is_exact() {
        let (c, s): ([i16; 1], [i16; 1]) = (kani::any(), kani::any());
        let fft: QFft1D<'_, 2, 1> = QFft1D {
            twiddle_cos: &c,
            twiddle_sin: &s,
        };
        let (re, im): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
        let (mut r0, mut i0) = (re, im);
        fft.transform::<true, false>(&mut r0, &mut i0);
        let (mut r1, mut i1) = (re, im);
        fft.transform::<true, true>(&mut r1, &mut i1);
        // Element by element: `==` on arrays is a memcmp loop.
        assert!(r0[0] == r1[0] && r0[1] == r1[1] && i0[0] == i1[0] && i0[1] == i1[1]);
    }

    /// The real FFT never panics or overflows for any samples and any
    /// twiddles: N = 4 (one fused first stage, a split bin that is its own
    /// mirror) and N = 8 (an inner stage after the fused one, a split pair).
    #[kani::proof]
    #[kani::unwind(5)]
    fn rfft_forward_never_panics_4() {
        let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
        let input: [i16; 4] = kani::any();
        let fft: QRFft1D<'_, 4, 2> = QRFft1D {
            twiddle_cos: &c,
            twiddle_sin: &s,
        };
        let (mut re, mut im) = ([0i16; 3], [0i16; 3]);
        fft.forward(&input, &mut re, &mut im);
        assert!(im[0] == 0 && im[2] == 0);
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn rfft_forward_never_panics_8() {
        let (c, s): ([i16; 4], [i16; 4]) = (kani::any(), kani::any());
        let input: [i16; 8] = kani::any();
        let fft: QRFft1D<'_, 8, 4> = QRFft1D {
            twiddle_cos: &c,
            twiddle_sin: &s,
        };
        let (mut re, mut im) = ([0i16; 5], [0i16; 5]);
        fft.forward(&input, &mut re, &mut im);
    }

    /// The fused first stage's `(a ± b) >> 2` fits in `i16` for any two
    /// samples, so its plain casts lose nothing.
    #[kani::proof]
    fn rfft_first_stage_fits() {
        let (a, b): (i16, i16) = (kani::any(), kani::any());
        let (a, b) = (i32::from(a), i32::from(b));
        for v in [(a + b) >> 2, (a - b) >> 2] {
            assert!(v >= -32768 && v <= 32767);
        }
    }

    /// `magnitude_squared` is `min(r^2 + i^2, i32::MAX)`, spec in i128.
    #[kani::proof]
    #[kani::unwind(3)]
    fn fft_magnitude_saturates() {
        let t = [32767i16];
        let fft: QFft1D<'_, 2, 1> = QFft1D {
            twiddle_cos: &t,
            twiddle_sin: &t,
        };
        let (re, im): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
        let mut m = [0i32; 2];
        fft.magnitude_squared(&re, &im, &mut m);
        for i in 0..2 {
            let exact =
                i128::from(re[i]) * i128::from(re[i]) + i128::from(im[i]) * i128::from(im[i]);
            assert!(i128::from(m[i]) == exact.min(i128::from(i32::MAX)));
        }
    }
}

/// The fine-tuning heads: the softmax's exp stays in [0, 1] for every
/// non-positive argument and is 0 at or below -6; the softmax's probabilities
/// stay in [0, 1] for any two logits; the dense head (both losses)
/// and the prototype head never panic for any parameters, inputs, classes
/// (out of range too), rates and caps, and no class count exceeds the cap.
/// The prototype head's step and distances are exact however far apart two
/// values are, up to the format's largest distance.
mod head {
    use crate::head::{
        DenseHead, Distance, ManhattanDistance, PrototypeHead, SoftmaxCrossEntropyLoss, SoftmaxExp,
        SquaredErrorLoss, SquaredEuclideanDistance,
    };
    use crate::qformat::{Q8_8, Q16_16, Scalar};

    fn any_q8_8() -> Q8_8 {
        Q8_8::from_raw(kani::any())
    }

    #[kani::proof]
    fn softmax_exp_in_unit_range() {
        let x = Q16_16::from_raw(kani::any());
        kani::assume(x <= Q16_16::ZERO);
        let y = x.softmax_exp();
        assert!(y >= Q16_16::ZERO && y <= Q16_16::ONE);
        if x <= Q16_16::from_int(-6) {
            assert!(y == Q16_16::ZERO);
        }
        let x = any_q8_8();
        kani::assume(x <= Q8_8::ZERO);
        let y = x.softmax_exp();
        assert!(y >= Q8_8::ZERO && y <= Q8_8::ONE);
        if x <= Q8_8::from_int(-6) {
            assert!(y == Q8_8::ZERO);
        }
    }

    /// The softmax of any two logits, however far apart: probabilities in
    /// [0, 1], and the larger logit's is not the smaller one.
    #[kani::proof]
    #[kani::unwind(4)]
    fn softmax_probabilities_in_unit_range() {
        let z = [any_q8_8(), any_q8_8()];
        let p = SoftmaxCrossEntropyLoss::probabilities(&z);
        for v in p {
            assert!(v >= Q8_8::ZERO && v <= Q8_8::ONE);
        }
        if z[0] > z[1] {
            assert!(p[0] >= p[1]);
        }
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn dense_head_never_panics() {
        let mut head = DenseHead::<Q8_8, 2, 2>::from_weights(
            [[any_q8_8(), any_q8_8()], [any_q8_8(), any_q8_8()]],
            [any_q8_8(), any_q8_8()],
        );
        let input = [any_q8_8(), any_q8_8()];
        let mut deltas = [Q8_8::ZERO; 2];
        let _ = head.train_class(&input, kani::any(), any_q8_8(), Some(&mut deltas));
        let _ = head.predict(&input);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn dense_head_squared_error_never_panics() {
        let mut head = DenseHead::<Q8_8, 2, 2, SquaredErrorLoss>::from_weights(
            [[any_q8_8(), any_q8_8()], [any_q8_8(), any_q8_8()]],
            [any_q8_8(), any_q8_8()],
        );
        let input = [any_q8_8(), any_q8_8()];
        let targets = [any_q8_8(), any_q8_8()];
        let _ = head.train(&input, &targets, any_q8_8(), None);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn prototype_head_never_panics_and_caps_counts() {
        let mut head = PrototypeHead::<Q8_8, 2, 2, ManhattanDistance>::new();
        head.set_prototype(kani::any(), &[any_q8_8(), any_q8_8()], kani::any());
        head.set_maximum_count(kani::any());
        head.set_prototype(kani::any(), &[any_q8_8(), any_q8_8()], kani::any());
        head.learn(&[any_q8_8(), any_q8_8()], kani::any());
        head.learn(&[any_q8_8(), any_q8_8()], kani::any());
        if kani::any() {
            head.forget(kani::any());
        }
        let query = [any_q8_8(), any_q8_8()];
        let predicted = head.predict(&query);
        assert!(predicted <= 2);
        let _ = head.distance(&query, kani::any());
        assert!(head.maximum_count() >= 1);
        assert!(head.count(0) <= head.maximum_count() && head.count(1) <= head.maximum_count());
    }

    /// A prototype moves by the exact `(input - prototype) / count`, truncated
    /// toward zero, for any two values: also when they are too far apart for
    /// their difference to fit Q8.8.
    #[kani::proof]
    fn prototype_moves_by_the_exact_step_q8_8() {
        let (from, to) = (any_q8_8(), any_q8_8());
        let count: u16 = kani::any();
        kani::assume(count >= 1);
        let moved = i32::from(from.move_toward(to, count).raw());
        let difference = i32::from(to.raw()) - i32::from(from.raw());
        assert!(moved == i32::from(from.raw()) + difference / i32::from(count));
    }

    /// The error that training follows is the exact `target - output`, or the
    /// nearest end of Q8.8 when that does not fit.
    #[kani::proof]
    fn limited_difference_is_exact_or_the_nearest_end_q8_8() {
        let (target, output) = (any_q8_8(), any_q8_8());
        let exact = i32::from(target.raw()) - i32::from(output.raw());
        let expected = exact.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        assert!(i32::from(target.limited_difference(output).raw()) == expected);
    }

    /// The mean squared error is exact, or Q8.8's largest value when it does
    /// not fit, also when only the sum of the squares does not.
    #[kani::proof]
    #[kani::unwind(3)]
    fn mean_squared_error_is_exact_or_the_largest_q8_8() {
        let (a, b) = ([any_q8_8(), any_q8_8()], [any_q8_8(), any_q8_8()]);
        let mut squares = 0i64;
        for i in 0..2 {
            let difference = i64::from(a[i].raw()) - i64::from(b[i].raw());
            squares += (difference * difference) >> 8;
        }
        let error = Scalar::mean_squared_error(&a, &b);
        assert!(i64::from(error.raw()) == (squares / 2).min(i64::from(i16::MAX)));
    }

    /// A logit's sum is exact, so two of them compare as the true logits do,
    /// and the logit is that sum or the nearest end of Q8.8.
    #[kani::proof]
    #[kani::unwind(3)]
    fn limited_dot_is_exact_or_the_nearest_end_q8_8() {
        let start = any_q8_8();
        let (a, b) = ([any_q8_8(), any_q8_8()], [any_q8_8(), any_q8_8()]);
        let product = |i: usize| (i32::from(a[i].raw()) * i32::from(b[i].raw())) >> 8;
        // Three values below 2^23 each.
        let exact = i64::from(i32::from(start.raw()) + product(0) + product(1));
        let pairs = a.iter().copied().zip(b.iter().copied());
        let dot = Q8_8::dot_sum::<2>(start, pairs);
        assert!(dot.0 == exact && dot.1.raw() == 0);
        let expected = exact.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
        assert!(i64::from(Q8_8::from_dot_sum(dot).raw()) == expected);
    }

    /// `delta * input` of an SGD step is the floored product, or the nearest
    /// end of Q8.8.
    #[kani::proof]
    fn limited_product_is_exact_or_the_nearest_end_q8_8() {
        let (a, b) = (any_q8_8(), any_q8_8());
        let exact = (i64::from(a.raw()) * i64::from(b.raw())) >> 8;
        let expected = exact.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
        assert!(i64::from(a.limited_product(b).raw()) == expected);
    }

    /// A parameter moves by `rate * gradient` rounded to nearest, ties away
    /// from zero, and stops at the ends of Q8.8.
    #[kani::proof]
    fn limited_step_is_exact_or_the_nearest_end_q8_8() {
        let (parameter, rate, gradient) = (any_q8_8(), any_q8_8(), any_q8_8());
        let product = i64::from(rate.raw()) * i64::from(gradient.raw());
        let magnitude = (product.abs() + 128) >> 8;
        let change = if product < 0 { -magnitude } else { magnitude };
        let expected =
            (i64::from(parameter.raw()) + change).clamp(i64::from(i16::MIN), i64::from(i16::MAX));
        assert!(i64::from(parameter.limited_step(rate, gradient).raw()) == expected);
    }

    /// Both distances are exact, or Q8.8's largest value when they do not fit.
    #[kani::proof]
    #[kani::unwind(3)]
    fn prototype_distances_are_exact_or_the_largest_q8_8() {
        let (a, b) = ([any_q8_8(), any_q8_8()], [any_q8_8(), any_q8_8()]);
        let (mut squares, mut magnitudes) = (0i64, 0i64);
        for i in 0..2 {
            let difference = i64::from(a[i].raw()) - i64::from(b[i].raw());
            squares += (difference * difference) >> 8;
            magnitudes += difference.abs();
        }
        let largest = i64::from(i16::MAX);
        let squared = SquaredEuclideanDistance::distance(&a, &b);
        assert!(i64::from(squared.raw()) == squares.min(largest));
        let manhattan = ManhattanDistance::distance(&a, &b);
        assert!(i64::from(manhattan.raw()) == magnitudes.min(largest));
    }
}

/// The training controls (`crate::training`).
mod training {
    use crate::neuralnet::Connection;
    use crate::qformat::{Q8_8, Q16_16, Scalar};
    use crate::training::{EarlyStopping, ScheduledSampling, StepDecay, decay_weights};

    /// Weight decay with lambda 0 leaves every weight as it is, for any
    /// learning rate: `WeightDecay::new(opt, 0)` trains exactly as `opt`
    /// alone, as the C++ `NullWeightDecayPolicy` does.
    #[kani::proof]
    fn zero_weight_decay_is_identity_q16_16() {
        let w = Q16_16::from_raw(kani::any());
        let lr = Q16_16::from_raw(kani::any());
        let mut c = [Connection {
            weight: w,
            ..Connection::default()
        }];
        decay_weights(&mut c, lr * Q16_16::ZERO);
        assert!(c[0].weight == w);
    }

    #[kani::proof]
    fn zero_weight_decay_is_identity_q8_8() {
        let w = Q8_8::from_raw(kani::any());
        let lr = Q8_8::from_raw(kani::any());
        let mut c = [Connection {
            weight: w,
            ..Connection::default()
        }];
        decay_weights(&mut c, lr * Q8_8::ZERO);
        assert!(c[0].weight == w);
    }

    /// The schedule never panics, returns the rate or the rate times the
    /// factor, and the count it keeps never reaches the interval (or is 0).
    #[kani::proof]
    fn step_decay_never_panics() {
        let mut s = StepDecay::new(kani::any(), Q16_16::from_raw(kani::any()));
        s.count = kani::any();
        let before = s.count;
        let rate = Q16_16::from_raw(kani::any());
        let next = s.step(rate);
        if s.count == 0 {
            assert!(next == rate * s.factor);
        } else {
            assert!(next == rate && s.count == before + 1 && s.count < s.interval);
        }
    }

    /// Early stopping never panics, and says stop only when the count has
    /// reached the patience.
    #[kani::proof]
    fn early_stopping_never_panics() {
        let mut e = EarlyStopping::new(kani::any());
        e.counter = kani::any();
        if kani::any() {
            e.best = Some(Q8_8::from_raw(kani::any()));
        }
        for _ in 0..3 {
            let stop = e.should_stop(Q8_8::from_raw(kani::any()));
            assert!(!stop || e.counter >= e.patience);
            assert!(e.best.is_some());
        }
    }

    /// Scheduled sampling never panics for any window and step, returns one
    /// of its two inputs, the true one at step 0, makes no draw once the
    /// window is over, and stepping never passes the end of the window.
    #[kani::proof]
    #[kani::unwind(11)]
    fn scheduled_sampling_never_panics() {
        let mut s = ScheduledSampling::new(kani::any());
        s.current_step = kani::any();
        kani::assume(s.current_step <= s.total_decay_steps);
        let roll: u32 = kani::any();
        let mut drew = false;
        let picked = s.select_input(1u8, 2u8, || {
            drew = true;
            roll
        });
        assert!(picked == 1 || picked == 2);
        assert!(drew == (s.current_step < s.total_decay_steps));
        assert!(!drew || s.current_step > 0 || picked == 1);
        if !drew {
            assert!(picked == 2);
        }
        s.step();
        assert!(s.current_step <= s.total_decay_steps);
    }
}

/// The anomaly scores and the k-means trainer (`int8::anomaly`).
mod anomaly {
    use crate::int8::anomaly::{normalize_distance, rounded_divide};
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
        assert!(
            u128::from(crate::int8::fomo_to_pixels(c, cells)) == exact.min(u128::from(u32::MAX))
        );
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
        assert!(crate::int8::anomaly::capped_square_as::<true>(z) <= 1 << 54);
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
        let e =
            ((scaled + (1 << 15)) >> 16) - 16 * (i64::from(y) - i64::from(model.output_zero_point));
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
}

/// The log-mel front end (`int8::mel`).
mod mel {
    use crate::int8::mel::{log2_q30, natural_log_from_log2_q30};
    use crate::int8::{QLogMelSpectrogram, QMelWorkspace, QMfcc};

    /// `log2_q30(x)` has integer part `floor(log2 x)` and a fraction in
    /// `[0, 2^30]`, for every nonzero `x`.
    #[kani::proof]
    fn log2_q30_brackets() {
        let x: u64 = kani::any();
        kani::assume(x != 0);
        let msb = i64::from(63 - x.leading_zeros());
        let l = log2_q30(x);
        assert!(l >= msb << 30 && l <= (msb + 1) << 30);
    }

    /// The natural log never overflows over the arguments `forward` can pass
    /// (a 64-bit energy's log2 plus offsets between -134 and 0, in Q30).
    #[kani::proof]
    fn natural_log_never_overflows() {
        let l: i64 = kani::any();
        kani::assume(l > -(200i64 << 30) && l < (200i64 << 30));
        natural_log_from_log2_q30::<0>(l);
        natural_log_from_log2_q30::<8>(l);
        natural_log_from_log2_q30::<14>(l);
    }

    /// One frame of four samples through any tables, band layout (bands that
    /// reach past the bins and past the weights included), pre-emphasis,
    /// floor and samples, then the MFCCs: never a panic or an overflow.
    #[kani::proof]
    #[kani::unwind(6)]
    fn log_mel_never_panics() {
        let window: [i16; 4] = kani::any();
        let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
        let start: [u16; 2] = kani::any();
        let length: [u16; 2] = kani::any();
        let weights: [u16; 3] = kani::any();
        let used: usize = kani::any();
        kani::assume(used <= 3);
        let mel: QLogMelSpectrogram<'_, 4, 2, 2> = QLogMelSpectrogram {
            window: &window,
            twiddle_cos: &c,
            twiddle_sin: &s,
            band_start: &start,
            band_length: &length,
            weights: &weights[..used],
            preemphasis: kani::any(),
            log_floor: kani::any(),
        };
        let frame: [i16; 4] = kani::any();
        let mut ws = QMelWorkspace::<4, 3>::new();
        let mut out = [0i16; 2];
        mel.forward(&frame, kani::any(), &mut out, &mut ws);
        let dct: [[i16; 2]; 2] = kani::any();
        let mut coeffs = [0i32; 2];
        QMfcc { dct: &dct }.forward(&out, &mut coeffs);
    }
}

/// The sensor features (`int8::features`).
mod features {
    use crate::int8::features::{div_frac, isqrt64, round_div_signed, round_sqrt_from_quarter};
    use crate::int8::{QBandEnergies, QMelWorkspace, QTimeStats, bands_from_edges};

    /// The helpers are total: any arguments, a zero divisor included.
    #[kani::proof]
    #[kani::unwind(18)]
    fn helpers_never_panic() {
        isqrt64(kani::any());
        round_sqrt_from_quarter(kani::any());
        round_div_signed(kani::any(), kani::any());
    }

    /// The long division, for up to four fractional bits.
    #[kani::proof]
    #[kani::unwind(6)]
    fn div_frac_never_panics() {
        let frac: u32 = kani::any();
        kani::assume(frac <= 4);
        div_frac(kani::any(), kani::any(), frac);
    }

    /// Two samples of -8 to 7 in Q0: no panic, no overflow, and the extremes'
    /// outputs as defined. (Samples of every size take the solver past five
    /// minutes; the sweep and the unit tests, built with overflow checks,
    /// cover the rails and the longest window.)
    #[kani::proof]
    #[kani::unwind(36)]
    fn time_stats_never_panics() {
        let x: [i16; 2] = kani::any();
        kani::assume(x[0] >= -8 && x[0] < 8 && x[1] >= -8 && x[1] < 8);
        let r = QTimeStats::<2, 0>::forward(&x);
        assert!(r.peak_to_peak == (i32::from(x[0]) - i32::from(x[1])).abs());
        assert!(r.zero_crossings <= 1);
    }

    /// One frame of four samples through any tables, band layout and summary
    /// range (past the bins included), floor and samples: never a panic or
    /// an overflow, and a band never reads below the floor.
    #[kani::proof]
    #[kani::unwind(11)]
    fn band_energies_never_panics() {
        let window: [i16; 4] = kani::any();
        let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
        let (start, length): ([u16; 2], [u16; 2]) = bands_from_edges(&kani::any::<[u16; 3]>());
        let bands: QBandEnergies<'_, 4, 2, 2> = QBandEnergies {
            window: &window,
            twiddle_cos: &c,
            twiddle_sin: &s,
            band_start: &start,
            band_length: &length,
            first_bin: kani::any(),
            last_bin: kani::any(),
            log_floor: kani::any(),
        };
        let mut ws = QMelWorkspace::<4, 3>::new();
        let mut out = [0i16; 2];
        let summary = bands.forward(&kani::any(), &mut out, &mut ws);
        assert!(out[0] >= bands.log_floor && out[1] >= bands.log_floor);
        assert!(summary.broadband >= bands.log_floor);
    }
}

/// The packed int4 layers (`int8::int4`).
mod int4 {
    use crate::int8::{QConv2DInt4, QDenseInt4, QDepthwiseConv2DInt4, Requantizer, unpack_int4};

    fn any_requantizer() -> Requantizer {
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    /// Both nibbles of any byte decode to their two's-complement 4-bit values.
    #[kani::proof]
    fn int4_nibbles_sign_extend() {
        let b: u8 = kani::any();
        let packed = [b];
        assert!(unpack_int4(&packed, 0) == Some(((b << 4) as i8) >> 4));
        assert!(unpack_int4(&packed, 1) == Some((b as i8) >> 4));
        assert!(unpack_int4(&packed, 2).is_none());
    }

    /// Three inputs and two outputs, so the second row starts mid-byte.
    #[kani::proof]
    #[kani::unwind(4)]
    fn int4_dense_never_panics() {
        let weights: [u8; 3] = kani::any();
        let biases: [i32; 2] = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let layer: QDenseInt4<'_, 3, 2, 3> = QDenseInt4 {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [i8; 3] = kani::any();
        layer.forward(&input);
    }

    /// conv_never_panics' layer with packed weights (unpacked onto the stack).
    #[kani::proof]
    #[kani::unwind(6)]
    fn int4_conv_never_panics() {
        let weights: [u8; 2] = kani::any();
        let biases: [i32; 1] = kani::any();
        let requantizers = [any_requantizer()];
        let layer: QConv2DInt4<'_, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, 1> = QConv2DInt4 {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 1]; 2]; 2] = kani::any();
        let mut output = [[[0i8; 1]; 2]; 1];
        layer.forward(&input, &mut output);
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn int4_depthwise_never_panics() {
        let weights: [u8; 4] = kani::any();
        let biases: [i32; 2] = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let layer: QDepthwiseConv2DInt4<'_, 2, 2, 2, 4, 1, 1, 1, 0, 0, 1> = QDepthwiseConv2DInt4 {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 2]; 2]; 2] = kani::any();
        let mut output = [[[0i8; 2]; 2]; 2];
        layer.forward(&input, &mut output);
    }
}

/// The 16x8 layers (`int16x8`).
mod int16x8 {
    use crate::int16x8::dense::{dot, dot32};
    use crate::int16x8::requantize::{LayerRequantizer, held};
    use crate::int16x8::{
        LUT_SIZE, QAdd, QAvgPool2D, QConv2DPerChannel, QDense, QDepthwiseConv2D, QGlobalAvgPool2D,
        QMaxPool2D, QSoftmax, Requantizer, Requantizer32, acc32, apply_lut, sigmoid_int16,
        tanh_int16,
    };

    /// The 16x8 max pool never panics for any input, unpadded or with padding
    /// on two sides (windows at the corners reach into it).
    #[kani::proof]
    #[kani::unwind(4)]
    fn max_pool16_never_panics() {
        let input: [[[i16; 1]; 2]; 2] = kani::any();
        let mut output = [[[0i16; 1]; 2]; 2];
        QMaxPool2D::<1, 1>.forward(&input, &mut output);
        QMaxPool2D::<2, 2, 1, 1, 1, 0, 0, 1>.forward(&input, &mut output);
    }

    fn any_requantizer() -> Requantizer {
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    /// The int16 average pools (v22.0), unpadded and padded (windows that
    /// reach into the padding), and the global one, for any input and range.
    #[kani::proof]
    #[kani::unwind(5)]
    fn avg_pool16_never_panics() {
        let input: [[[i16; 1]; 2]; 2] = kani::any();
        let (qmin, qmax) = (kani::any(), kani::any());
        let mut output = [[[0i16; 1]; 2]; 2];
        QAvgPool2D::<1, 1> { qmin, qmax }.forward(&input, &mut output);
        QAvgPool2D::<2, 2, 1, 1, 1, 0, 0, 1> { qmin, qmax }.forward(&input, &mut output);
        let _ = QGlobalAvgPool2D { qmin, qmax }.forward(&input);
    }

    fn any_requantizer32() -> Requantizer32 {
        Requantizer32 {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    /// The `i32`-accumulator layers' sum is the exact one, held at the ends of
    /// `i32`, for any bias, zero point, inputs and weights, through both ways to an output:
    /// a window that sums in `i32` and a longer one, which sums in `i64`.
    #[kani::proof]
    #[kani::unwind(5)]
    fn acc32_sum_is_the_exact_sum_held() {
        let (bias, zp): (i32, i16) = (kani::any(), kani::any());
        let (x, w): ([i16; 3], [i8; 3]) = (kani::any(), kani::any());
        let mut exact = 0;
        for (&x, &w) in x.iter().zip(&w) {
            exact += (i64::from(x) - i64::from(zp)) * i64::from(w);
        }
        let sum = dot32(&x, &w, i32::from(zp));
        assert!(i64::from(sum) == exact);
        assert!(dot(&x, &w, i32::from(zp)) == exact);
        let total = held(bias, exact);
        // A ratio of 1, so that the output is the total, saturated to `i16`.
        let rq = Requantizer32 {
            multiplier: 1 << 30,
            shift: -1,
            zero_point: 0,
            qmin: i16::MIN,
            qmax: i16::MAX,
        };
        let expected = total.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        assert!(i32::from(rq.output(bias, sum)) == expected);
        assert!(i32::from(rq.output_wide(bias, exact)) == expected);
        let exact = i64::from(bias) + exact;
        assert!(i64::from(total) == exact.clamp(i64::from(i32::MIN), i64::from(i32::MAX)));
    }

    /// The `i32`-accumulator layers (v22.0): dense, a padded convolution and
    /// a padded depthwise one, every field symbolic.
    #[kani::proof]
    #[kani::unwind(5)]
    fn acc32_layers_never_panic() {
        let dw: [[i8; 2]; 1] = kani::any();
        let db: [i32; 1] = kani::any();
        let dense: acc32::QDense<'_, 2, 1> = acc32::QDense {
            weights: &dw,
            biases: if kani::any() { Some(&db) } else { None },
            input_zero_point: kani::any(),
            requantizer: any_requantizer32(),
        };
        let _ = dense.forward(&kani::any());
        let cw: [[[[i8; 1]; 2]; 2]; 1] = kani::any();
        let rqs = [any_requantizer32()];
        let conv: acc32::QConv2DPerChannel<'_, 1, 2, 2, 1, 2, 1, 1, 0, 0, 1> =
            acc32::QConv2DPerChannel {
                weights: &cw,
                biases: if kani::any() { Some(&db) } else { None },
                input_zero_point: kani::any(),
                requantizers: &rqs,
            };
        let input: [[[i16; 1]; 2]; 2] = kani::any();
        let mut out1 = [[[0i16; 1]; 2]; 1];
        conv.forward(&input, &mut out1);
        let ww: [[[i8; 2]; 2]; 1] = kani::any();
        let depthwise: acc32::QDepthwiseConv2D<'_, 1, 2, 2, 1, 1, 1, 0, 0, 1> =
            acc32::QDepthwiseConv2D {
                weights: &ww,
                biases: if kani::any() { Some(&db) } else { None },
                input_zero_point: kani::any(),
                requantizers: &rqs,
            };
        let mut out2 = [[[0i16; 1]; 2]; 2];
        depthwise.forward(&input, &mut out2);
    }

    /// The requantizer's 32-bit form (ARMv6-M) never overflows or panics,
    /// for any accumulator, multiplier and shift: every partial product and
    /// sum stays inside 32 bits, as its derivation says. (Its equality with
    /// the 64-bit form is the unit test `split_scale_equals_scale` and the
    /// M0 device sweep: a symbolic equality proof ran past 25 minutes.)
    #[kani::proof]
    fn split_scale_never_overflows() {
        let rq = any_requantizer();
        let acc: i32 = kani::any();
        let _ = rq.scale_split(acc);
    }

    /// The 2x2-blocked gathered convolution (two filters, two output
    /// columns, zero point 0) never panics, an odd last filter included.
    #[kani::proof]
    #[kani::unwind(6)]
    fn conv16_blocks_never_panic() {
        let weights: [[[[i8; 1]; 1]; 2]; 3] = kani::any();
        let biases: [i64; 3] = kani::any();
        let requantizers = [any_requantizer(), any_requantizer(), any_requantizer()];
        let layer: QConv2DPerChannel<'_, 1, 2, 1, 3, 1, 1, 0, 0, 0, 0> = QConv2DPerChannel {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: 0,
            requantizers: &requantizers,
        };
        let input: [[[i16; 1]; 3]; 2] = kani::any();
        let mut output = [[[0i16; 3]; 3]; 1];
        layer.forward(&input, &mut output);
    }

    /// The 64-bit requantizer never panics or overflows, for any fields and
    /// accumulator, and lands in `[qmin, qmax]` (in `qmax` when `qmin > qmax`).
    #[kani::proof]
    fn requantizer64_stays_in_range() {
        let rq = any_requantizer();
        let y = rq.apply(kani::any());
        if rq.qmin <= rq.qmax {
            assert!(y >= rq.qmin && y <= rq.qmax);
        } else {
            assert!(y == rq.qmax);
        }
    }

    /// The table lookup never panics for any table and input, and an
    /// interval's knot reads its entry exactly.
    #[kani::proof]
    fn lut16_never_panics() {
        let lut: [i16; LUT_SIZE] = kani::any();
        let x: i16 = kani::any();
        let y = apply_lut(x, &lut);
        if (i32::from(x) + 32768) % 128 == 0 {
            assert!(y == lut[((i32::from(x) + 32768) / 128) as usize]);
        }
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn softmax16_never_panics() {
        let softmax = QSoftmax {
            input_multiplier: kani::any(),
            input_shift: kani::any(),
        };
        let x: [i16; 2] = kani::any();
        let mut y = [0i16; 2];
        softmax.forward(&x, &mut y);
        assert!(y.iter().all(|&v| v >= 0));
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn softmax16_micro_never_panics() {
        let softmax = QSoftmax {
            input_multiplier: kani::any(),
            input_shift: kani::any(),
        };
        let x: [i16; 2] = kani::any();
        let mut y = [0i16; 2];
        softmax.forward_micro(&x, &mut y);
        assert!(y.iter().all(|&v| v >= 0));
    }

    /// TFLite Micro's int16 LOGISTIC and TANH never panic for any input and
    /// parameters, the sigmoid is in [0, 32767] and tanh never -32768.
    #[kani::proof]
    fn sigmoid_tanh_int16_never_panic() {
        let x: i16 = kani::any();
        let multiplier: i32 = kani::any();
        let shift: i32 = kani::any();
        let s = sigmoid_int16(x, multiplier, shift);
        let t = tanh_int16(x, multiplier, shift);
        assert!(s >= 0);
        assert!(t >= -32767);
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn add16_never_panics() {
        let add = QAdd {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            left_shift: kani::any(),
            input_a_multiplier: kani::any(),
            input_a_shift: kani::any(),
            input_b_multiplier: kani::any(),
            input_b_shift: kani::any(),
            output_requantizer: Requantizer32 {
                multiplier: kani::any(),
                shift: kani::any(),
                zero_point: kani::any(),
                qmin: kani::any(),
                qmax: kani::any(),
            },
        };
        let (a, b): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
        let mut y = [0i16; 2];
        add.forward(&a, &b, &mut y);
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn dense16_never_panics() {
        let weights: [[i8; 2]; 1] = kani::any();
        let biases: [i64; 1] = kani::any();
        let layer: QDense<'_, 2, 1> = QDense {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizer: any_requantizer(),
        };
        layer.forward(&kani::any());
    }

    /// A 2x2 kernel over a 2x2 input, padded so that windows reach into the
    /// padding.
    #[kani::proof]
    #[kani::unwind(6)]
    fn conv16_never_panics() {
        let weights: [[[[i8; 1]; 2]; 2]; 1] = kani::any();
        let biases: [i64; 1] = kani::any();
        let requantizers = [any_requantizer()];
        let layer: QConv2DPerChannel<'_, 1, 2, 2, 1, 2, 1, 1, 0, 0, 1> = QConv2DPerChannel {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i16; 1]; 2]; 2] = kani::any();
        let mut output = [[[0i16; 1]; 2]; 1];
        layer.forward(&input, &mut output);
    }

    #[kani::proof]
    #[kani::unwind(3)]
    fn depthwise16_never_panics() {
        let weights: [[[i8; 2]; 2]; 1] = kani::any();
        let requantizers = [any_requantizer()];
        let layer: QDepthwiseConv2D<'_, 1, 2, 2, 1, 1, 1, 0, 0, 1> = QDepthwiseConv2D {
            weights: &weights,
            biases: None,
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i16; 1]; 2]; 2] = kani::any();
        let mut output = [[[0i16; 1]; 2]; 2];
        layer.forward(&input, &mut output);
    }
}

/// Palettized weights (tinymind (C++) v21.0's `qpalette.hpp`).
mod palette {
    use crate::int8::{
        Palette, QConv2DPalettized, QDensePalettized, QDepthwiseConv2DPalettized, Requantizer,
        palette_index,
    };

    fn any_requantizer() -> Requantizer {
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    /// Every index of every width in any two bytes is the stream's bits read
    /// one at a time from the top of byte 0 (the C++ unit test's reference),
    /// and an index past the stream is `None`.
    #[kani::proof]
    #[kani::unwind(8)]
    fn palette_index_reads_the_big_endian_stream() {
        let packed: [u8; 2] = kani::any();
        let bits: usize = kani::any();
        let k: usize = kani::any();
        kani::assume((1..=7).contains(&bits) && k < 16);
        let got = palette_index(&packed, bits, k);
        if (k + 1) * bits <= 16 {
            let mut want = 0u8;
            for j in 0..bits {
                let bit = k * bits + j;
                want = (want << 1) | ((packed[bit / 8] >> (7 - bit % 8)) & 1);
            }
            assert!(got == Some(want));
        } else {
            assert!(got.is_none());
        }
    }

    /// The dense layer never panics for any indices, tables (shorter than the
    /// indices reach included), table stride, table mode, biases and
    /// requantizers. One proof per layer: with all three in one, Kani's own
    /// process needed 9 GB for the solver's output.
    #[kani::proof]
    #[kani::unwind(10)]
    fn palette_dense_never_panics() {
        let values: [i8; 5] = kani::any();
        let stride: usize = kani::any();
        let per_channel: bool = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let biases: [i32; 2] = kani::any();
        // Three inputs, two outputs, 3-bit indices: the second row starts mid-byte.
        let dense_indices: [u8; 3] = kani::any();
        let dense: QDensePalettized<'_, 3, 2, 3, 3> = QDensePalettized {
            weights: Palette {
                indices: &dense_indices,
                values: &values,
                table_stride: stride,
                per_channel,
            },
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let x: [i8; 3] = kani::any();
        let _ = dense.forward(&x);
    }

    /// Nor does the convolution.
    #[kani::proof]
    #[kani::unwind(10)]
    fn palette_conv_never_panics() {
        let values: [i8; 5] = kani::any();
        let stride: usize = kani::any();
        let per_channel: bool = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let biases: [i32; 2] = kani::any();
        // Two 1x2 filters over one channel, 2-bit indices, a padded column.
        let conv_indices: [u8; 1] = kani::any();
        let conv: QConv2DPalettized<'_, 1, 1, 2, 2, 2, 1, 1, 1, 0, 0, 1, 0> = QConv2DPalettized {
            weights: Palette {
                indices: &conv_indices,
                values: &values,
                table_stride: stride,
                per_channel,
            },
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let input: [[[i8; 1]; 1]; 1] = kani::any();
        let mut output = [[[0i8; 2]; 1]; 1];
        conv.forward(&input, &mut output);
    }

    /// Nor does the depthwise convolution.
    #[kani::proof]
    #[kani::unwind(10)]
    fn palette_depthwise_never_panics() {
        let values: [i8; 5] = kani::any();
        let stride: usize = kani::any();
        let per_channel: bool = kani::any();
        let requantizers = [any_requantizer(), any_requantizer()];
        let biases: [i32; 2] = kani::any();
        // Two channels of 1x2 taps, 5-bit indices.
        let dw_indices: [u8; 3] = kani::any();
        let dw: QDepthwiseConv2DPalettized<'_, 2, 1, 2, 5, 3, 1, 1, 0, 0, 1, 0> =
            QDepthwiseConv2DPalettized {
                weights: Palette {
                    indices: &dw_indices,
                    values: &values,
                    table_stride: stride,
                    per_channel,
                },
                biases: if kani::any() { Some(&biases) } else { None },
                input_zero_point: kani::any(),
                requantizers: &requantizers,
            };
        let map: [[[i8; 2]; 1]; 1] = kani::any();
        let mut out = [[[0i8; 2]; 1]; 1];
        dw.forward(&map, &mut out);
    }
}

mod weight_blob {
    use crate::int8::Requantizer;
    use crate::int8::weight_blob::{
        check_weight_blob, crc32, i16_array, i32_array, read_f32, read_i8, read_i32,
        read_requantizer, requantizer_array, u8_array, view_i8,
    };

    /// The checks never panic, for any bytes, length (up to 40), layout hash
    /// and payload size, and accept only a blob whose payload fits in it.
    #[kani::proof]
    #[kani::unwind(41)]
    fn check_weight_blob_never_panics() {
        let blob: [i8; 40] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 40);
        let bytes = blob.get(..len).unwrap_or(&[]);
        if let Ok(header) = check_weight_blob(bytes, kani::any(), kani::any()) {
            assert!(32 + header.payload_size as usize <= len);
        }
    }

    /// The field decoders never panic, for any bytes and any offset.
    #[kani::proof]
    #[kani::unwind(13)]
    fn decoders_never_panic() {
        let payload: [i8; 12] = kani::any();
        let at: usize = kani::any();
        let _ = read_i32(&payload, at, kani::any(), kani::any());
        let _ = read_i8(&payload, at);
        let _ = read_f32(&payload, at);
        let _ = i32_array::<2>(&payload, at);
        let _ = i16_array::<3>(&payload, at);
        let _ = u8_array::<3>(&payload, at);
        let _ = view_i8::<4>(&payload, at);
        let _ = requantizer_array::<1>(&payload, at);
        if let Some(rq) = read_requantizer(&payload, at) {
            let Requantizer {
                multiplier,
                shift,
                qmin,
                qmax,
                ..
            } = rq;
            assert!(multiplier >= 0 && (-31..=31).contains(&shift) && qmin <= qmax);
        }
    }

    /// The table-driven CRC-32 equals the bit-by-bit definition (reflected
    /// polynomial 0xEDB88320, initial and final inversion).
    #[kani::proof]
    #[kani::unwind(9)]
    fn crc32_is_the_bitwise_crc() {
        let data: [u8; 2] = kani::any();
        let mut crc = !0u32;
        for &b in &data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        assert_eq!(crc32(&data), !crc);
    }
}

/// On-device training (`crate::int8::train`) in Q12.20 with rounded
/// products, the format tinymind (C++) generates training code in.
mod train {
    use crate::QValueRoundUp;
    use crate::int8::train::{
        Direct, Limited, QTrainScales, Sums, add_scaled, delta_limits, deltas_fit,
        sealed::TrainArith, step_limit, steps_fit, tap_limit,
    };
    use crate::int8::{
        QAvgPool2D, QConv2DPerChannel, QDense, QDepthwiseConv2D, QGlobalAvgPool2D, QMaxPool2D,
    };

    // The passes' indexing does not depend on the value type, and their
    // arithmetic is proven per format above (`round_up_mul_*`, `mul_int_*`,
    // `round_product_*`), so these use the narrowest format and the smallest
    // shapes that reach every path: with Q12.20 and 2x2 windows the depthwise
    // and pools harness ran an hour of symex and then out of memory, and a
    // 2x2 convolution in Q8.8 ran past 10 minutes.
    type V = QValueRoundUp<i16, 8>;

    fn v() -> V {
        V::from_raw(kani::any())
    }

    fn channels<const N: usize>(list: &[u16; N]) -> Option<&[u16]> {
        if kani::any() { Some(list) } else { None }
    }

    /// Where a layer finds its deltas small enough, summing an input's delta in
    /// the format gives what the exact sum gives: two taps, any weights,
    /// scales and, when accumulating, delta to add to.
    #[kani::proof]
    fn train_direct_deltas_equal_exact_ones() {
        let (d, s, w) = ([v(), v()], [v(), v()], [0i8; 2].map(|_| kani::any()));
        let (before, accumulate) = (v(), kani::any());
        kani::assume(deltas_fit(
            &d,
            &s,
            &[before],
            accumulate,
            delta_limits::<V>(2),
        ));
        let mut direct = if accumulate { before } else { V::ZERO };
        let mut exact = i64::from(direct.raw());
        for k in 0..2 {
            direct = add_scaled(direct, d[k] * s[k], w[k]);
            exact = d[k].add_tap(s[k], w[k], const { tap_limit::<V>(2) }, exact);
        }
        assert_eq!(direct, V::limited(exact));
    }

    /// A term of an exact input delta takes at most its share of the `i64`, in
    /// the format whose products are largest (`Q30.2`, of 32 bits), so that the
    /// sum of as many as `tap_limit` was given cannot overflow: any delta,
    /// scale and weight.
    #[kani::proof]
    fn train_exact_terms_fit() {
        type Q = crate::QValue<i32, 2>;
        const MOST: i64 = tap_limit::<Q>(3);
        const { assert!(MOST > 0 && MOST * 128 * 3 <= 1 << 62) };
        let (d, s) = (Q::from_raw(kani::any()), Q::from_raw(kani::any()));
        let term = d.add_tap(s, kani::any(), MOST, 0);
        assert!((-128 * MOST..=128 * MOST).contains(&term));
    }

    /// The same for a weight's step: a sum over two outputs, any inputs and
    /// learning rate.
    #[kani::proof]
    fn train_direct_steps_equal_limited_ones() {
        let (d, rate) = ([v(), v()], v());
        kani::assume(steps_fit(&d, rate, step_limit::<V>(2)));
        let mut direct = <Direct as Sums<V>>::EMPTY;
        let mut limited = <Limited as Sums<V>>::EMPTY;
        for delta in d {
            // An input less its zero point.
            let x: i32 = kani::any();
            kani::assume((-255..=255).contains(&x));
            direct = Direct::add(direct, delta, x);
            limited = <Limited as Sums<V>>::add(limited, delta, x);
        }
        assert_eq!(
            <Direct as Sums<V>>::step(rate, direct),
            <Limited as Sums<V>>::step(rate, limited)
        );
    }

    /// Dense: every pass, any values, scales and channel lists (listed
    /// channels in or out of range).
    #[kani::proof]
    #[kani::unwind(3)]
    fn train_dense_never_panics() {
        let (ws, iws) = ([v(), v()], [v(), v()]);
        let scales = QTrainScales {
            input_scale: v(),
            inverse_input_scale: v(),
            weight_scales: &ws,
            inverse_weight_scales: &iws,
        };
        let list: [u16; 2] = kani::any();
        let mut w: [[i8; 2]; 2] = kani::any();
        let mut b: [i32; 2] = kani::any();
        let d = [v(), v()];
        let mut id = [v(), v()];
        QDense::<2, 2>::input_deltas(&w, &scales, &d, &mut id, kani::any());
        QDense::<2, 2>::update_biases(&mut b, &scales, &d, v());
        let x: [i8; 2] = kani::any();
        QDense::<2, 2>::update_weights(&mut w, &x, kani::any(), &scales, &d, v(), channels(&list));
    }

    /// A per-channel convolution whose window hangs over the top padding:
    /// 2x1 input, 2x1 kernel, one filter, every filter updated. With a
    /// channel list (even a fixed one) `update_weights` took 6 to 8 minutes
    /// and 14 GB, against 16 s without; the list path is `for_each_channel`,
    /// proven in the dense harness, and panic-never runs the
    /// convolution with a list.
    #[kani::proof]
    #[kani::unwind(3)]
    fn train_conv_never_panics() {
        let (ws, iws) = ([v()], [v()]);
        let scales = QTrainScales {
            input_scale: v(),
            inverse_input_scale: v(),
            weight_scales: &ws,
            inverse_weight_scales: &iws,
        };
        let mut b: [i32; 1] = kani::any();
        type Conv = QConv2DPerChannel<'static, 1, 2, 1, 1, 1, 1, 1, 0, 0, 0>;
        let mut w: [[[[i8; 1]; 1]; 2]; 1] = kani::any();
        let d = [[[v()]], [[v()]]];
        let mut id = [[[v()]], [[v()]]];
        Conv::input_deltas(&w, &scales, &d, &mut id, kani::any());
        Conv::update_biases(&mut b, &scales, &d, v());
        let input: [[[i8; 1]; 1]; 2] = kani::any();
        Conv::update_weights(&mut w, &input, kani::any(), &scales, &d, v(), None);
    }

    /// A depthwise convolution with the same overhanging window, every channel
    /// updated: with a channel list it took 7 minutes and 11 GB. The list path
    /// is `for_each_channel`, proven in the dense harness, and panic-never runs
    /// this layer with a list.
    #[kani::proof]
    #[kani::unwind(3)]
    fn train_depthwise_never_panics() {
        let (ws, iws) = ([v()], [v()]);
        let scales = QTrainScales {
            input_scale: v(),
            inverse_input_scale: v(),
            weight_scales: &ws,
            inverse_weight_scales: &iws,
        };
        let mut b: [i32; 1] = kani::any();
        type Dw = QDepthwiseConv2D<'static, 1, 2, 1, 1, 1, 1, 0, 0, 0>;
        let mut w: [[[i8; 1]; 2]; 1] = kani::any();
        let d = [[[v()]], [[v()]]];
        let mut id = [[[v()]], [[v()]]];
        Dw::input_deltas(&w, &scales, &d, &mut id, kani::any());
        Dw::update_biases(&mut b, &scales, &d, v());
        let input: [[[i8; 1]; 1]; 2] = kani::any();
        Dw::update_weights(&mut w, &input, kani::any(), &scales, &d, v(), None);
    }

    /// Padded max and average pools and the global average pool.
    #[kani::proof]
    #[kani::unwind(5)]
    fn train_pools_never_panic() {
        let input: [[[i8; 1]; 2]; 2] = kani::any();
        let output: [[[i8; 1]; 2]; 2] = kani::any();
        let d = [[[v()], [v()]], [[v()], [v()]]];
        let mut id = [[[v()], [v()]], [[v()], [v()]]];
        QMaxPool2D::<2, 2, 1, 1, 1, 0, 0, 1>::input_deltas(
            &input,
            &output,
            &d,
            &mut id,
            kani::any(),
        );
        QAvgPool2D::<2, 2, 1, 1, 1, 0, 0, 1>::input_deltas(&d, &mut id, kani::any());
        QGlobalAvgPool2D::input_deltas(&[v()], &mut id, kani::any());
    }

    /// The input that two windows of a pool share takes the exact sum of what
    /// they give it, limited once: any deltas, inputs and outputs.
    #[kani::proof]
    #[kani::unwind(5)]
    fn train_overlapping_pools_sum_exactly() {
        let d = [[[v()], [v()]]];
        let before = v();
        let accumulate = kani::any();
        let start = if accumulate {
            i64::from(before.raw())
        } else {
            0
        };
        let raw = |k: usize| i64::from(d[0][k][0].raw());

        let mut id = [[[V::ZERO], [before], [V::ZERO]]];
        QAvgPool2D::<1, 2, 1, 1>::input_deltas(&d, &mut id, accumulate);
        assert_eq!(id[0][1][0], V::limited(start + raw(0) / 2 + raw(1) / 2));

        let input: [[[i8; 1]; 3]; 1] = kani::any();
        let output: [[[i8; 1]; 2]; 1] = kani::any();
        let (x, y) = (input[0].map(|x| x[0]), output[0].map(|y| y[0]));
        // The first input equal to the output takes the delta.
        let first = if x[0] != y[0] && x[1] == y[0] {
            raw(0)
        } else {
            0
        };
        let second = if x[1] == y[1] { raw(1) } else { 0 };
        let mut id = [[[V::ZERO], [before], [V::ZERO]]];
        QMaxPool2D::<1, 2, 1, 1>::input_deltas(&input, &output, &d, &mut id, accumulate);
        assert_eq!(id[0][1][0], V::limited(start + first + second));
    }
}

/// TFLite's int8 sequence layers (`int8::sequence`).
mod sequence {
    use crate::int8::sequence::add_zero_point;
    use crate::int8::{QLstmSequence, QSlice, QSvdf, SvdfState};

    /// A slice copies exactly its window: every output value is the input's
    /// at the offset along the axis (2 x 5 x 2 -> 2 x 3 x 2 from 1).
    #[kani::proof]
    #[kani::unwind(6)]
    fn slice_copies_its_window() {
        let x: [[[i8; 2]; 5]; 2] = kani::any();
        let mut y = [[[0i8; 2]; 3]; 2];
        QSlice::<1>.forward(&x, &mut y);
        let (o, a, i): (usize, usize, usize) = (kani::any(), kani::any(), kani::any());
        kani::assume(o < 2 && a < 3 && i < 2);
        assert_eq!(y[o][a][i], x[o][a + 1][i]);
    }

    /// One step of a 1-input, 2-unit integer LSTM, every field, input and state
    /// symbolic: it never panics (the C++ sums it wraps would be UB).
    #[kani::proof]
    #[kani::unwind(5)]
    fn lstm_sequence_step_never_panics() {
        let (wx, wh, b): ([[[i8; 1]; 2]; 4], [[[i8; 2]; 2]; 4], [[i32; 2]; 4]) =
            (kani::any(), kani::any(), kani::any());
        let layer = QLstmSequence::<'_, 1, 2> {
            input_weights: &wx,
            recurrent_weights: &wh,
            biases: &b,
            input_zero_point: kani::any(),
            hidden_zero_point: kani::any(),
            input_multipliers: kani::any(),
            input_shifts: kani::any(),
            recurrent_multipliers: kani::any(),
            recurrent_shifts: kani::any(),
            forget_cell_multiplier: kani::any(),
            forget_cell_shift: kani::any(),
            input_cell_multiplier: kani::any(),
            input_cell_shift: kani::any(),
            cell_tanh_multiplier: kani::any(),
            cell_tanh_shift: kani::any(),
            output_multiplier: kani::any(),
            output_shift: kani::any(),
            cell_clip: kani::any(),
        };
        let x: [i8; 1] = kani::any();
        let mut h: [i8; 2] = kani::any();
        let mut c: [i16; 2] = kani::any();
        layer.step(&x, &mut h, &mut c);
        if layer.cell_clip > 0 {
            assert!(
                c.iter()
                    .all(|&v| -layer.cell_clip <= i32::from(v) && i32::from(v) <= layer.cell_clip)
            );
        }
    }

    /// One frame of a 1-input, 1-unit, rank-2, memory-2 SVDF, every field,
    /// input and state symbolic.
    fn svdf_frame<S: SvdfState + kani::Arbitrary>() {
        let (wf, wt, b): ([[i8; 1]; 2], [[S; 2]; 2], [i32; 1]) =
            (kani::any(), kani::any(), kani::any());
        let layer = QSvdf::<'_, S, 1, 1, 2, 2, 2> {
            feature_weights: &wf,
            time_weights: &wt,
            biases: &b,
            input_zero_point: kani::any(),
            state_zero_point: kani::any(),
            output_zero_point: kani::any(),
            feature_multiplier: kani::any(),
            feature_shift: kani::any(),
            output_multiplier: kani::any(),
            output_shift: kani::any(),
        };
        let x: [i8; 1] = kani::any();
        let mut state: [[S; 2]; 2] = kani::any();
        let mut y = [0i8; 1];
        layer.forward(&x, &mut state, &mut y);
        layer.reset(&mut state);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn svdf_int8_state_never_panics() {
        svdf_frame::<i8>();
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn svdf_int16_state_never_panics() {
        svdf_frame::<i16>();
    }

    /// An SVDF's output is its rescaled sum plus the zero point, saturated to
    /// `i8`, for every rescaled sum, the ends of the `i32` range included.
    #[kani::proof]
    fn svdf_output_saturates() {
        let (scaled, zero_point): (i32, i8) = (kani::any(), kani::any());
        let exact = i64::from(scaled) + i64::from(zero_point);
        assert!(i64::from(add_zero_point(scaled, zero_point)) == exact.clamp(-128, 127));
    }
}

mod ssm {
    use crate::int8::{QSelectiveStateSpace1D, QStateSpace1D, SsmCoefficients};

    fn any_coefficients() -> SsmCoefficients<1> {
        SsmCoefficients {
            multiplier: kani::any(),
            shift: kani::any(),
        }
    }

    /// One step of each state-space layer (one channel), every coefficient,
    /// zero point, input and state symbolic: neither panics (the C++ sums it
    /// wraps would be UB), and with qmin <= qmax the output stays in range.
    #[kani::proof]
    #[kani::unwind(3)]
    fn ssm_steps_never_panic() {
        let (a, b, c, d, g) = (
            any_coefficients(),
            any_coefficients(),
            any_coefficients(),
            any_coefficients(),
            any_coefficients(),
        );
        let bias: [i32; 1] = kani::any();
        let (izp, ozp, qmin, qmax): (i8, i8, i8, i8) =
            (kani::any(), kani::any(), kani::any(), kani::any());
        let skip: bool = kani::any();
        let x: [i8; 1] = kani::any();
        let mut s: [i32; 1] = kani::any();
        let mut y = [0i8; 1];
        if kani::any() {
            QStateSpace1D {
                input_zero_point: izp,
                output_zero_point: ozp,
                qmin,
                qmax,
                a: &a,
                b: &b,
                c: &c,
                d: skip.then_some(&d),
            }
            .step(&x, &mut s, &mut y);
        } else {
            QSelectiveStateSpace1D {
                input_zero_point: izp,
                output_zero_point: ozp,
                qmin,
                qmax,
                a: &a,
                b: &b,
                c: &c,
                d: skip.then_some(&d),
                gate: &g,
                gate_bias: &bias,
            }
            .step(&x, &mut s, &mut y);
        }
        if qmin <= qmax {
            assert!(qmin <= y[0] && y[0] <= qmax);
        }
    }
}

mod tta {
    use crate::int8::tta::{
        PowerOfTwo, adapt_channel, div_round, mean_and_variance, scale_q16, shift_round,
    };
    use crate::int8::{
        QPointwiseConv2DPerChannel, QTtaAdapter, QTtaCalibrator, QTtaTargets, Requantizer,
    };

    fn any_requantizer() -> Requantizer {
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    /// `shift_round` is `x * 2^-k` rounded half away from zero, for every x
    /// and every shift the adapter uses (momentum up to 30, and 16).
    #[kani::proof]
    fn shift_round_is_exact() {
        let x: i64 = kani::any();
        let k: u32 = kani::any();
        kani::assume(k <= 30);
        let m = i128::from(x).unsigned_abs();
        let rounded = if k == 0 { m } else { (m + (1 << (k - 1))) >> k } as i128;
        let spec = if x < 0 { -rounded } else { rounded };
        assert_eq!(i128::from(shift_round(x, k)), spec);
    }

    /// `div_round` is `n / d` rounded half away from zero, for every `i32` `n`
    /// and every `u16` `d` above 0. The calibrator can pass wider values, which
    /// this doesn't cover. The specification bounds the remainder, so it needs
    /// no division.
    #[kani::proof]
    fn div_round_rounds_half_away() {
        let (n, d): (i32, u16) = (kani::any(), kani::any());
        let Some(divisor) = core::num::NonZeroU64::new(u64::from(d)) else {
            return;
        };
        let r = div_round(i64::from(n), divisor);
        let (n, d) = (i64::from(n), i64::from(d));
        assert!(r.abs() <= 1 << 32); // so that the products below fit
        let error = r * d - n;
        assert!(2 * error.abs() <= d);
        if 2 * error.abs() == d {
            assert!((r * d).abs() > n.abs());
        }
    }

    /// A frame's mean and variance, for any sums over 2^0 to 2^31 pixels: no
    /// step overflows, and the variance is never negative.
    #[kani::proof]
    fn mean_and_variance_never_overflow() {
        let k: u32 = kani::any();
        kani::assume(k <= 31);
        let (_, var) = mean_and_variance(kani::any(), kani::any(), kani::any(), PowerOfTwo(k));
        assert!(var >= 0);
    }

    /// The same over 3 pixels, a count that is divided by.
    #[kani::proof]
    fn mean_and_variance_never_overflow_dividing() {
        let count = core::num::NonZeroU64::new(3).unwrap();
        let (_, var) = mean_and_variance(kani::any(), kani::any(), kani::any(), count);
        assert!(var >= 0);
    }

    /// Two deviations of the same size and sign have no variance, and the
    /// mean is theirs, whatever the distance.
    #[kani::proof]
    fn equal_deviations_have_no_variance() {
        let m: u32 = kani::any();
        let square = u64::from(m) * u64::from(m);
        let (squares, carry) = square.overflowing_add(square);
        let sum = 2 * i64::from(m);
        let (mean, var) = mean_and_variance(sum, squares, u32::from(carry), PowerOfTwo(1));
        assert_eq!((mean, var), (i64::from(m) * 65536, 0));
    }

    /// The adapted scale is 0 exactly for a non-positive target variance and
    /// otherwise lies in [1/16, 8], for any variances.
    #[kani::proof]
    #[kani::unwind(35)]
    fn scale_stays_in_range() {
        let target: i64 = kani::any();
        let running: i64 = kani::any();
        let a = scale_q16(target, running);
        if target <= 0 {
            assert_eq!(a, 0);
        } else {
            assert!((1 << 12..=8 << 16).contains(&a));
        }
    }

    /// One channel's update, for any source requantizer, bias, means and
    /// scale the adapter can produce: the multiplier is renormalized into
    /// [2^30, 2^31) with a shift in [-31, 31] (or 0 and 0 past 31), and a
    /// channel with no scale or a non-positive multiplier keeps its source.
    #[kani::proof]
    #[kani::unwind(66)]
    fn adapted_channel_is_normalized() {
        let source = any_requantizer();
        let bias: i32 = kani::any();
        let a: u64 = kani::any();
        kani::assume(a == 0 || (1 << 12..=8 << 16).contains(&a));
        let (rq, b) = adapt_channel(&source, bias, a, kani::any(), kani::any());
        assert_eq!(
            (rq.zero_point, rq.qmin, rq.qmax),
            (source.zero_point, source.qmin, source.qmax)
        );
        if a == 0 || source.multiplier <= 0 {
            assert_eq!(
                (rq.multiplier, rq.shift, b),
                (source.multiplier, source.shift, bias)
            );
        } else {
            assert!(
                (rq.multiplier == 0 && rq.shift == 0)
                    || ((1 << 30..=i32::MAX).contains(&rq.multiplier)
                        && (-31..=31).contains(&rq.shift))
            );
        }
    }

    /// A calibrator frame, then an adapter's observe, update and reset on a
    /// 1-channel pointwise layer over 2 pixels, every value symbolic: none
    /// panics (the C++ sums it wraps would be UB).
    #[kani::proof]
    #[kani::unwind(66)]
    fn adapter_never_panics() {
        let weights: [[i8; 1]; 1] = kani::any();
        let biases: [i32; 1] = kani::any();
        let requantizers = [any_requantizer()];
        let layer = QPointwiseConv2DPerChannel::<1, 1> {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
        let x: [[[i8; 1]; 1]; 2] = kani::any();
        let mut calibrator = QTtaCalibrator::<1, 2, 1>::new();
        calibrator.frames = kani::any();
        calibrator.targets = QTtaTargets {
            mean_q16: kani::any(),
            var_q8: kani::any(),
        };
        calibrator.observe(&layer, &x);
        let targets = QTtaTargets {
            mean_q16: kani::any(),
            var_q8: kani::any(),
        };
        let mut tta =
            QTtaAdapter::<1, 2, 1>::new(layer.requantizers, layer.biases, &targets, kani::any());
        tta.mean_q16 = kani::any();
        tta.var_q8 = kani::any();
        tta.observe(&layer, &x);
        tta.update();
        tta.reset();
        // The targets as the nearest a channel can have.
        assert!(i32::try_from(tta.mean_q16[0] >> 16).is_ok());
        assert!(tta.var_q8[0] >= 0);
    }
}

mod fomo {
    use crate::int8::{QFomoDecoder, QFomoDetection, QFomoWorkspace};

    /// The FOMO decoder never panics on a 2 x 2 grid of three classes for any
    /// scores, threshold, minimum group size and connectivity, and what it
    /// returns is well formed: at most `MAX` detections, strongest first, each
    /// of a foreground class, 1 to 4 cells, a centroid inside the grid and a
    /// score at least the threshold.
    #[kani::proof]
    #[kani::unwind(6)]
    fn fomo_decoder_never_panics() {
        let scores: [[[i8; 3]; 2]; 2] = kani::any();
        let decoder = QFomoDecoder::<2, 2, 3, 2> {
            threshold: kani::any(),
            min_cells: kani::any(),
            connect_diagonals: kani::any(),
        };
        let mut found = [QFomoDetection::default(); 2];
        let mut work = QFomoWorkspace::new();
        let n = decoder.decode(&scores, &mut found, &mut work);
        assert!(n <= 2);
        for d in &found[..n] {
            assert!(d.class_index == 1 || d.class_index == 2);
            assert!(d.cells >= 1 && d.cells <= 4 && d.cells >= decoder.min_cells);
            assert!(d.y < 512 && d.x < 512);
            assert!(d.score >= decoder.threshold);
        }
        if n == 2 {
            assert!(found[0].score >= found[1].score);
        }
    }
}

mod microfrontend {
    use crate::int8::microfrontend::{
        QSignalInt8Output, QSignalNoiseReductionParams, QSignalRfft16, signal_filter_bank_log,
        signal_pcan, signal_spectral_subtraction, signal_sqrt32, signal_sqrt64, signal_window,
    };

    /// Both square roots never panic for any input. That they round is a
    /// unit test (every input below 200,000 and both edges of every root):
    /// the multiplying spec is too slow here.
    #[kani::proof]
    #[kani::unwind(33)]
    fn square_roots_never_panic() {
        let _ = signal_sqrt32(kani::any());
        let _ = signal_sqrt64(kani::any());
    }

    /// The other per-frame steps never panic for any input, parameters and
    /// table (the PCAN and log steps read their tables through `get`).
    #[kani::proof]
    #[kani::unwind(4)]
    fn signal_steps_never_panic() {
        let frame: [i16; 3] = kani::any();
        let window: [i16; 2] = kani::any();
        let mut windowed = [0i16; 3];
        signal_window(&frame, &window, kani::any(), &mut windowed);
        let p = QSignalNoiseReductionParams {
            smoothing: kani::any(),
            one_minus_smoothing: kani::any(),
            alternate_smoothing: kani::any(),
            alternate_one_minus_smoothing: kani::any(),
            min_signal_remaining: kani::any(),
            smoothing_bits: kani::any(),
            spectral_subtraction_bits: kani::any(),
            clamping: kani::any(),
        };
        let input: [u32; 2] = kani::any();
        let mut noise: [u32; 2] = kani::any();
        let mut reduced = [0u32; 2];
        signal_spectral_subtraction(&p, &input, &mut reduced, &mut noise);
        let table: [i16; 6] = kani::any();
        let length: usize = kani::any_where(|&n: &usize| n <= 6);
        signal_pcan(&table[..length], kani::any(), &noise, &mut reduced);
        let mut log = [0i16; 2];
        signal_filter_bank_log(&reduced, kani::any(), kani::any(), &mut log);
        let output = QSignalInt8Output {
            mul: kani::any(),
            add: kani::any(),
            div: kani::any(),
            offset: kani::any(),
            low: kani::any(),
            high: kani::any(),
        };
        let _ = output.apply(kani::any());
    }

    /// The 8-point real FFT (one radix-4 stage and the real split) never
    /// panics for any samples and any twiddles, tables of any length.
    #[kani::proof]
    #[kani::unwind(6)]
    fn rfft16_never_panics() {
        let twiddles: [[i16; 2]; 4] = kani::any();
        let super_twiddles: [[i16; 2]; 2] = kani::any();
        let t: usize = kani::any_where(|&n: &usize| n <= 4);
        let s: usize = kani::any_where(|&n: &usize| n <= 2);
        let fft = QSignalRfft16::<8, 4> {
            twiddles: &twiddles[..t],
            super_twiddles: &super_twiddles[..s],
        };
        let input: [i16; 8] = kani::any();
        let mut spectrum = [[0i16; 2]; 5];
        let mut scratch = [[0i16; 2]; 4];
        fft.apply(&input, &mut spectrum, &mut scratch);
    }
}

mod uncertainty {
    use crate::int8::uncertainty::{
        QAbstentionGate, QScoreHistogram, QStreamingQuantile, log2_q16, margin_uncertainty,
        max_prob_uncertainty, sigmoid_q16,
    };

    /// For any 0 to 4 int8 logits: the class is the first largest, the
    /// margin score is 255 less the gap to the runner-up (0 below two
    /// logits), the probability score 127 less the largest.
    #[kani::proof]
    #[kani::unwind(6)]
    fn scores_follow_their_definitions() {
        let values: [i8; 4] = kani::any();
        let n: usize = kani::any_where(|&n: &usize| n <= 4);
        let v = &values[..n];
        let (m, pm) = margin_uncertainty(v);
        let (p, pp) = max_prob_uncertainty(v);
        assert_eq!(pm, pp);
        if n == 0 {
            assert!(m == 0 && p == 0 && pm == 0);
            return;
        }
        let best = v[pm];
        for (i, &x) in v.iter().enumerate() {
            assert!(x < best || (x == best && i >= pm));
        }
        assert_eq!(i32::from(p), 127 - i32::from(best));
        if n == 1 {
            assert_eq!(m, 0);
            return;
        }
        let mut second = i8::MIN;
        for (i, &x) in v.iter().enumerate() {
            if i != pm && x > second {
                second = x;
            }
        }
        assert_eq!(i32::from(m), 255 - (i32::from(best) - i32::from(second)));
    }

    /// The histogram's counts always sum to its total and its threshold
    /// is at most the bin count; the quantile estimate stays in [0, the
    /// largest score]; the gate's rate stays in [0, 65536]. Any arguments.
    #[kani::proof]
    #[kani::unwind(6)]
    fn gates_stay_in_range() {
        let mut hist: QScoreHistogram<4, u8> = QScoreHistogram::new();
        for _ in 0..3 {
            hist.add(kani::any());
        }
        let sum: u32 = hist.counts().iter().map(|&c| u32::from(c)).sum();
        assert_eq!(sum, hist.total());
        assert!(hist.conformal_threshold(kani::any()) <= 4);

        let mut q = QStreamingQuantile::new();
        let max_score: u32 = kani::any();
        if q.init(kani::any(), kani::any(), kani::any(), max_score) {
            q.update(kani::any());
            q.update(kani::any());
            assert!(q.estimate_q8() >= 0);
            assert!(q.threshold() <= max_score);
        }

        let mut gate = QAbstentionGate::new();
        let _ = gate.init(kani::any(), kani::any(), kani::any());
        let _ = gate.abstain(kani::any());
        let _ = gate.abstain(kani::any());
        assert!(gate.rate_q16() <= 65536);
    }

    /// log2 never panics and stays below 64 in Q16; the logistic map is
    /// exactly antisymmetric and in [0, 65536].
    #[kani::proof]
    fn log2_and_sigmoid() {
        let x: u64 = kani::any();
        assert!(log2_q16(x) <= 64 << 16);
        let z: i32 = kani::any_where(|&z: &i32| z != i32::MIN);
        let s = sigmoid_q16(z);
        assert!(s <= 65536);
        assert_eq!(s + sigmoid_q16(-z), 65536);
    }
}

/// The transformer building blocks: the inverse square root is the
/// saturated `2^44 / floor(sqrt(x * 2^28))`; layer norm, the embedding and
/// the positional encoding never panic for any parameters, tokens and inputs
/// (the C++ sums they wrap would be UB, and an out-of-range token reads out
/// of bounds there).
mod transformer {
    use crate::int8::{
        QAdd, QEmbedding, QLayerNorm1D, QPositionalEncoding1D, Requantizer, inv_sqrt_q30,
    };

    /// In range for every input, saturated at 0; the value itself is checked
    /// against the C++ by the transformer sweep (edges and 4,000 random inputs)
    /// and `sqrt_u64` is the exact floor by its unit test.
    #[kani::proof]
    #[kani::unwind(34)]
    fn inv_sqrt_q30_never_panics() {
        let x: u32 = kani::any();
        let r = inv_sqrt_q30(x);
        assert!(r <= 0x7FFF_FFFF);
        if x == 0 {
            assert!(r == 0x7FFF_FFFF);
        }
    }

    fn any_requantizer() -> Requantizer {
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    /// One row of three features, every parameter and input symbolic.
    #[kani::proof]
    #[kani::unwind(34)]
    fn layer_norm_never_panics() {
        let gamma: [i16; 3] = kani::any();
        let beta: [i32; 3] = kani::any();
        let ln = QLayerNorm1D::<'_, 1, 3> {
            gamma: &gamma,
            beta: &beta,
            epsilon_q: kani::any(),
            output_multiplier: kani::any(),
            output_shift: kani::any(),
            output_zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        };
        let input: [[i8; 3]; 1] = kani::any();
        let mut output = [[0i8; 3]; 1];
        ln.forward(&input, &mut output);
        if ln.qmin <= ln.qmax {
            for &y in &output[0] {
                assert!(ln.qmin <= y && y <= ln.qmax);
            }
        }
    }

    /// Any tokens (negative and past the table too) with or without a
    /// requantizer, of which every one is in the table exactly when `forward`
    /// says so, and a positional encoding with any adder.
    #[kani::proof]
    #[kani::unwind(6)]
    fn embedding_and_positional_never_panic() {
        let table: [[i8; 2]; 2] = kani::any();
        let emb = QEmbedding {
            table: &table,
            requantizer: if kani::any() {
                Some(any_requantizer())
            } else {
                None
            },
        };
        let tokens: [i32; 3] = kani::any();
        let mut rows = [[0i8; 2]; 2];
        let known = emb.forward(&tokens, &mut rows);
        assert_eq!(known, tokens[..2].iter().all(|&t| t == 0 || t == 1));

        let pe = QPositionalEncoding1D {
            table: &table,
            adder: QAdd {
                input_a_zero_point: kani::any(),
                input_b_zero_point: kani::any(),
                left_shift: kani::any(),
                input_a_multiplier: kani::any(),
                input_a_shift: kani::any(),
                input_b_multiplier: kani::any(),
                input_b_shift: kani::any(),
                output_requantizer: any_requantizer(),
            },
        };
        let input: [[i8; 2]; 2] = kani::any();
        let mut output = [[0i8; 2]; 2];
        pe.forward(&input, &mut output);
    }
}

/// The self-attention layers never panic for any weights, biases, zero
/// points, requantizers, exp tables, states and caches; with an ordered
/// output range their outputs stay in it. One position, feature and
/// projection each (every requantizer application is a symbolic 64-bit
/// multiply; a first draft with 2x1x2 shapes ran past 25 minutes).
mod attention {
    use crate::int8::{
        QAttention1D, QAttentionScratch, QAttentionSoftmax1D, QAttentionSoftmaxScratch,
        QCausalAttention1D, QCausalAttentionSoftmax1D, QCausalSoftmaxScratch, QLinearKvState,
        QMultiHeadLinearAttention1D, QSoftmaxKvCache, Requantizer,
    };

    fn any_requantizer() -> Requantizer {
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        }
    }

    fn in_range(y: i8, rq: &Requantizer) {
        if rq.qmin <= rq.qmax {
            assert!(rq.qmin <= y && y <= rq.qmax);
        }
    }

    fn any_linear<'a>(
        weights: &'a [[[i8; 1]; 1]; 3],
        biases: &'a [[i32; 1]; 3],
    ) -> QAttention1D<'a, 1, 1, 1> {
        QAttention1D {
            weights,
            biases: if kani::any() { Some(biases) } else { None },
            input_zero_point: kani::any(),
            q_zero_point: kani::any(),
            k_zero_point: kani::any(),
            v_zero_point: kani::any(),
            kv_zero_point: kani::any(),
            q_requantizer: any_requantizer(),
            k_requantizer: any_requantizer(),
            v_requantizer: any_requantizer(),
            kv_requantizer: any_requantizer(),
            output_requantizer: any_requantizer(),
        }
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn linear_attention_never_panics() {
        let weights = kani::any();
        let biases = kani::any();
        let a = any_linear(&weights, &biases);
        let mut scratch = QAttentionScratch::<1, 1>::new();
        let mut y = [[0i8; 1]; 1];
        a.forward(&kani::any(), &mut scratch, &mut y);
        in_range(y[0][0], &a.output_requantizer);
    }

    /// One causal step from any state; the running sum is the exact one, held
    /// at the ends of `i32`.
    #[kani::proof]
    #[kani::unwind(4)]
    fn causal_attention_never_panics() {
        let weights = kani::any();
        let biases = kani::any();
        let l = any_linear(&weights, &biases);
        let c = QCausalAttention1D::<'_, 1, 1, 1> {
            weights: l.weights,
            biases: l.biases,
            input_zero_point: l.input_zero_point,
            q_zero_point: l.q_zero_point,
            k_zero_point: l.k_zero_point,
            v_zero_point: l.v_zero_point,
            kv_zero_point: l.kv_zero_point,
            q_requantizer: l.q_requantizer,
            k_requantizer: l.k_requantizer,
            v_requantizer: l.v_requantizer,
            kv_requantizer: l.kv_requantizer,
            output_requantizer: l.output_requantizer,
        };
        let mut state = QLinearKvState::<1> { kv: kani::any() };
        let before = i64::from(state.kv[0][0]);
        let mut one = QAttentionScratch::<1, 1>::new();
        let mut o = [0i8; 1];
        c.step(&kani::any(), &mut state, &mut one, &mut o);
        let k = i64::from(one.k[0][0]) - i64::from(c.k_zero_point);
        let v = i64::from(one.v[0][0]) - i64::from(c.v_zero_point);
        let sum = (before + k * v).clamp(i64::from(i32::MIN), i64::from(i32::MAX));
        assert!(i64::from(state.kv[0][0]) == sum);
        in_range(o[0], &c.output_requantizer);
    }

    /// Two heads (fixed requantizers: the heads are the linear layer above;
    /// what is new is the column copy).
    #[kani::proof]
    #[kani::unwind(4)]
    fn multi_head_never_panics() {
        let weights: [[[i8; 1]; 1]; 3] = kani::any();
        let rq = Requantizer {
            multiplier: 1 << 30,
            shift: 1,
            zero_point: 0,
            qmin: -128,
            qmax: 127,
        };
        let head = QAttention1D::<'_, 1, 1, 1> {
            weights: &weights,
            biases: None,
            input_zero_point: kani::any(),
            q_zero_point: kani::any(),
            k_zero_point: kani::any(),
            v_zero_point: kani::any(),
            kv_zero_point: kani::any(),
            q_requantizer: rq,
            k_requantizer: rq,
            v_requantizer: rq,
            kv_requantizer: rq,
            output_requantizer: rq,
        };
        let m = QMultiHeadLinearAttention1D::<'_, 1, 1, 1, 2, 2> {
            heads: [head, head],
        };
        let mut scratch = QAttentionScratch::<1, 1>::new();
        let mut ho = [[0i8; 1]; 1];
        let mut y = [[0i8; 2]; 1];
        m.forward(&kani::any(), &mut scratch, &mut ho, &mut y);
        assert!(y[0][0] == y[0][1] && y[0][0] == ho[0][0]);
    }

    /// Softmax attention with any exp table, and one causal step over a
    /// two-row cache holding any number of rows (full included).
    #[kani::proof]
    #[kani::unwind(4)]
    fn softmax_attention_never_panics() {
        let weights: [[[i8; 1]; 1]; 3] = kani::any();
        let biases: [[i32; 1]; 3] = kani::any();
        let lut: [i32; 256] = kani::any();
        let a = QAttentionSoftmax1D::<'_, 1, 1, 1> {
            weights: &weights,
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            q_zero_point: kani::any(),
            k_zero_point: kani::any(),
            v_zero_point: kani::any(),
            attn_zero_point: kani::any(),
            q_requantizer: any_requantizer(),
            k_requantizer: any_requantizer(),
            v_requantizer: any_requantizer(),
            score_requantizer: any_requantizer(),
            softmax_exp_lut: &lut,
            attn_qmin: kani::any(),
            attn_qmax: kani::any(),
            output_requantizer: any_requantizer(),
        };
        let mut scratch = QAttentionSoftmaxScratch::<1, 1>::new();
        let mut y = [[0i8; 1]; 1];
        a.forward(&kani::any(), &mut scratch, &mut y);
        if a.attn_qmin <= a.attn_qmax {
            let w = scratch.attn[0][0];
            assert!(a.attn_qmin <= w && w <= a.attn_qmax);
        }
        in_range(y[0][0], &a.output_requantizer);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn causal_softmax_never_panics() {
        let weights: [[[i8; 1]; 1]; 3] = kani::any();
        let lut: [i32; 256] = kani::any();
        let c = QCausalAttentionSoftmax1D::<'_, 1, 1, 1, 2> {
            weights: &weights,
            biases: None,
            input_zero_point: kani::any(),
            q_zero_point: kani::any(),
            k_zero_point: kani::any(),
            v_zero_point: kani::any(),
            attn_zero_point: kani::any(),
            q_requantizer: any_requantizer(),
            k_requantizer: any_requantizer(),
            v_requantizer: any_requantizer(),
            score_requantizer: any_requantizer(),
            softmax_exp_lut: &lut,
            attn_qmin: kani::any(),
            attn_qmax: kani::any(),
            output_requantizer: any_requantizer(),
        };
        let mut cache = QSoftmaxKvCache::<2, 1>::new();
        let stale: u8 = kani::any();
        kani::assume(stale <= 2);
        for _ in 0..stale {
            let _ = cache.append(&kani::any(), &kani::any());
        }
        let mut one = QCausalSoftmaxScratch::<1, 1, 2>::new();
        let mut o = [0i8; 1];
        c.step(&kani::any(), &mut cache, &mut one, &mut o);
        in_range(o[0], &c.output_requantizer);
        assert!(cache.len() <= 2 && !cache.is_empty());
    }

    /// Linear cross-attention: prefill from one memory row, then one query.
    #[kani::proof]
    #[kani::unwind(4)]
    fn cross_attention_never_panics() {
        let weights = kani::any();
        let biases = kani::any();
        let l = any_linear(&weights, &biases);
        let c = crate::int8::QCrossAttention1D::<'_, 1, 1, 1, 1> {
            weights: l.weights,
            biases: l.biases,
            q_input_zero_point: kani::any(),
            kv_input_zero_point: kani::any(),
            q_zero_point: l.q_zero_point,
            k_zero_point: l.k_zero_point,
            v_zero_point: l.v_zero_point,
            kv_zero_point: l.kv_zero_point,
            q_requantizer: l.q_requantizer,
            k_requantizer: l.k_requantizer,
            v_requantizer: l.v_requantizer,
            kv_requantizer: l.kv_requantizer,
            output_requantizer: l.output_requantizer,
        };
        let mut scratch = crate::int8::QCrossAttentionScratch::<1, 1, 1>::new();
        let mut y = [[0i8; 1]; 1];
        c.forward(&kani::any(), &kani::any(), &mut scratch, &mut y);
        in_range(y[0][0], &c.output_requantizer);
    }

    /// Softmax cross-attention: a query against a two-row cache holding any
    /// number of rows (empty included), then a one-row prefill.
    #[kani::proof]
    #[kani::unwind(4)]
    fn cross_softmax_never_panics() {
        let weights: [[[i8; 1]; 1]; 3] = kani::any();
        let lut: [i32; 256] = kani::any();
        let c = crate::int8::QCrossAttentionSoftmax1D::<'_, 1, 2, 1, 1> {
            weights: &weights,
            biases: None,
            q_input_zero_point: kani::any(),
            kv_input_zero_point: kani::any(),
            q_zero_point: kani::any(),
            k_zero_point: kani::any(),
            v_zero_point: kani::any(),
            attn_zero_point: kani::any(),
            q_requantizer: any_requantizer(),
            k_requantizer: any_requantizer(),
            v_requantizer: any_requantizer(),
            score_requantizer: any_requantizer(),
            softmax_exp_lut: &lut,
            attn_qmin: kani::any(),
            attn_qmax: kani::any(),
            output_requantizer: any_requantizer(),
        };
        let mut cache = QSoftmaxKvCache::<2, 1>::new();
        let rows: u8 = kani::any();
        kani::assume(rows <= 2);
        for _ in 0..rows {
            let _ = cache.append(&kani::any(), &kani::any());
        }
        let (mut q, mut score, mut attn, mut o) = ([0i8; 1], [0i8; 2], [0i8; 2], [0i8; 1]);
        c.query(&kani::any(), &cache, &mut q, &mut score, &mut attn, &mut o);
        in_range(o[0], &c.output_requantizer);
        c.prefill(&kani::any(), &mut cache);
        assert!(cache.len() == 2);
    }
}

mod bridge {
    use crate::int8::bridge::{
        AffineToQValueIntParams, QValueToAffineIntParams, affine_to_qvalue_int, float_to_qvalue,
        qvalue_to_affine_int, saturate_raw,
    };
    use crate::int8::{QBatchNorm1D, QBatchNorm2D, QBatchNormChannelParams};
    use crate::qformat::sealed::QFormatRaw;
    use crate::{Q8_8, Q16_16, QFormat, QValue, Saturating};

    /// Both integer bridges for one format, every parameter and input
    /// symbolic: neither panics, and the int8 value stays within
    /// `qmin..=qmax`, each limited to `i8`, when that range is ordered. That the Q value is
    /// clamped, not wrapped, is `saturate_raw_clamps` (with the rescale
    /// spelled out here too, each harness took 240-330 s).
    fn bridges_stay_in_range<Q: QFormat>() {
        let to_q = AffineToQValueIntParams {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
        };
        let _: Q = affine_to_qvalue_int(kani::any(), &to_q);
        let to_i8 = QValueToAffineIntParams {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        };
        let q = qvalue_to_affine_int(Q::from_raw_i32(kani::any()), &to_i8);
        if to_i8.qmin <= to_i8.qmax {
            let held = |v: i32| v.clamp(-128, 127);
            assert!(held(to_i8.qmin) <= i32::from(q) && i32::from(q) <= held(to_i8.qmax));
        }
    }

    /// The bridges' clamp into a 16-bit format, for any raw word: the value
    /// is the word clamped to the format's range, not wrapped into it.
    #[kani::proof]
    fn saturate_raw_clamps() {
        let raw: i32 = kani::any();
        let v: Q8_8 = saturate_raw(raw);
        assert!(v.raw_i32() == raw.clamp(Q8_8::MIN_RAW, Q8_8::MAX_RAW));
        let w: QValue<i16, 15> = saturate_raw(raw);
        assert!(w.raw_i32() == raw.clamp(-32768, 32767));
    }

    /// `f32` to Q31.1 for every float: the nearest integer to `2x`, ties away
    /// from zero, limited to the format, and 0 for a NaN. In `f64` every
    /// comparison here is exact.
    #[kani::proof]
    fn float_to_qvalue_rounds_to_nearest() {
        let x: f32 = kani::any();
        let raw = float_to_qvalue::<QValue<i32, 1>>(x).raw();
        let exact = f64::from(x) * 2.0;
        if x.is_nan() {
            assert!(raw == 0);
        } else if exact >= 2_147_483_648.0 {
            assert!(raw == i32::MAX);
        } else if exact <= -2_147_483_648.0 {
            assert!(raw == i32::MIN);
        } else {
            let past = f64::from(raw) - exact;
            // A tie is rounded away from zero, so `raw` lies past it there.
            assert!(if exact >= 0.0 {
                -0.5 < past && past <= 0.5
            } else {
                -0.5 <= past && past < 0.5
            });
        }
    }

    #[kani::proof]
    fn integer_bridges_stay_in_range_q8_8() {
        bridges_stay_in_range::<Q8_8>();
    }

    #[kani::proof]
    fn integer_bridges_stay_in_range_q16_16() {
        bridges_stay_in_range::<Q16_16>();
    }

    #[kani::proof]
    fn integer_bridges_stay_in_range_saturating_q16_16() {
        bridges_stay_in_range::<Saturating<Q16_16>>();
    }

    /// Batch norm (one channel, both forms), every parameter and input
    /// symbolic: never panics (the C++ sums it wraps would be UB), and with
    /// qmin <= qmax the output stays in range.
    #[kani::proof]
    #[kani::unwind(3)]
    fn batch_norm_never_panics() {
        let params = [QBatchNormChannelParams {
            multiplier: kani::any(),
            shift: kani::any(),
            bias_addend: kani::any(),
        }];
        let (input_zero_point, output_zero_point, qmin, qmax): (i8, i8, i8, i8) =
            (kani::any(), kani::any(), kani::any(), kani::any());
        let x: i8 = kani::any();
        let y = if kani::any() {
            let mut y = [[0i8; 1]; 1];
            QBatchNorm1D {
                params: &params,
                input_zero_point,
                output_zero_point,
                qmin,
                qmax,
            }
            .forward(&[[x]], &mut y);
            y[0][0]
        } else {
            let mut y = [[[0i8; 1]; 1]; 1];
            QBatchNorm2D {
                params: &params,
                input_zero_point,
                output_zero_point,
                qmin,
                qmax,
            }
            .forward(&[[[x]]], &mut y);
            y[0][0][0]
        };
        if qmin <= qmax {
            assert!(qmin <= y && y <= qmax);
        }
    }
}
