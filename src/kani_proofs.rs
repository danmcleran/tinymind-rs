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

mod anomaly;
mod attention;
mod bridge;
mod conv;
mod features;
mod fft;
mod fomo;
mod head;
mod int16x8;
mod int4;
mod int8;
mod mel;
mod microfrontend;
mod palette;
mod qlearn;
mod recurrent;
mod sequence;
mod ssm;
mod sums;
mod train;
mod training;
mod transformer;
mod tree;
mod tta;
mod uncertainty;
mod weight_blob;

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
                use crate::int8::train::values::sealed::TrainArith;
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
