//! The exact sums of the networks and heads, and the products and the weight change of a
//! training step: sums are added up and compared exactly, and every result is the exact
//! one rounded to nearest, ties away from zero, or the nearest end of the format.

use crate::qformat::{ExactSum, Q8_8, Q16_16, Scalar, WideSum};

/// `exact / 2^frac` rounded to nearest, ties away from zero, and limited to `min..=max`.
fn nearest(exact: i128, frac: u32, min: i128, max: i128) -> i128 {
    let magnitude = (exact.abs() + (1 << (frac - 1))) >> frac;
    let whole = if exact < 0 { -magnitude } else { magnitude };
    whole.clamp(min, max)
}

/// The sum after any number of terms up to 2^32, each of them at most 2^62 in magnitude.
fn any_wide_sum() -> WideSum {
    let sum = WideSum {
        high: kani::any(),
        low: kani::any(),
    };
    kani::assume(sum.high.unsigned_abs() <= 1 << 62 && sum.low <= u64::MAX - u64::from(u32::MAX));
    sum
}

fn exact(sum: WideSum) -> i128 {
    (i128::from(sum.high) << 32) + i128::from(sum.low)
}

/// Adding a term changes the sum by exactly that, and two sums compare as the exact
/// values do. The term is any `i64`: a product of two `i32`, or a value times 2^FRAC.
#[kani::proof]
fn wide_sum_adds_and_compares_exactly() {
    let (first, second) = (any_wide_sum(), any_wide_sum());
    assert!((first < second) == (exact(first) < exact(second)));
    assert!((first == second) == (exact(first) == exact(second)));
    let term: i64 = kani::any();
    assert!(exact(first.plus(term)) == exact(first) + i128::from(term));
    let value = Q16_16::from_raw(kani::any());
    let mut sum = first;
    sum.add(value);
    assert!(exact(sum) == exact(first) + (i128::from(value.raw()) << 16));
}

/// The value of any sum in Q16.16.
#[kani::proof]
fn wide_sum_rounds_to_nearest_q16_16() {
    let sum = any_wide_sum();
    let value: Q16_16 = sum.value();
    let expected = nearest(exact(sum), 16, i32::MIN.into(), i32::MAX.into());
    assert!(i128::from(value.raw()) == expected);
}

/// The value of any sum in Q8.8, of 2^32 terms too.
#[kani::proof]
fn sum_rounds_to_nearest_q8_8() {
    let sum: i64 = kani::any();
    kani::assume(sum.unsigned_abs() <= 1 << 62);
    let value: Q8_8 = sum.value();
    let expected = nearest(sum.into(), 8, i16::MIN.into(), i16::MAX.into());
    assert!(i128::from(value.raw()) == expected);
}

/// A gradient or delta: one product.
#[kani::proof]
fn nearest_product_is_the_nearest_value_q8_8() {
    let [a, b] = [(); 2].map(|()| Q8_8::from_raw(kani::any()));
    let exact = i32::from(a.raw()) * i32::from(b.raw());
    let expected = nearest(exact.into(), 8, i16::MIN.into(), i16::MAX.into());
    assert!(i128::from(a.nearest_product(b).raw()) == expected);
}

/// The change of a weight: the step to nearest, both momentum terms toward zero, and the
/// sum of the three limited once. The new weight stops at the ends of the format.
#[kani::proof]
fn momentum_step_is_exact_q8_8() {
    let values: [i16; 7] = kani::any();
    let [
        rate,
        momentum,
        acceleration,
        gradient,
        current,
        previous,
        weight,
    ] = values.map(Q8_8::from_raw);
    let step = Q8_8::momentum_step((rate, momentum, acceleration), gradient, current, previous);
    let product = |a: Q8_8, b: Q8_8| i32::from(a.raw()) * i32::from(b.raw());
    let first = product(rate, gradient);
    let magnitude = (first.abs() + 128) >> 8;
    let change = if first < 0 { -magnitude } else { magnitude }
        + product(momentum, current) / 256
        + product(acceleration, previous) / 256;
    let limited = |raw: i32| raw.clamp(i16::MIN.into(), i16::MAX.into());
    assert!(i32::from(step.raw()) == limited(change));
    let moved = i32::from(weight.raw()) + i32::from(step.raw());
    assert!(i32::from(weight.limited_sum(step).raw()) == limited(moved));
}

/// Nothing overflows in Q16.16 either, whatever the values.
#[kani::proof]
fn training_products_never_panic_q16_16() {
    let values: [i32; 6] = kani::any();
    let [a, b, c, d, e, f] = values.map(Q16_16::from_raw);
    let _ = a.nearest_product(b);
    let _ = a.limited_sum(b);
    let _ = Q16_16::momentum_step((a, b, c), d, e, f);
}
