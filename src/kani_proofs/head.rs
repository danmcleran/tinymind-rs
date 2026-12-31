//! The fine-tuning heads: the softmax's exp stays in [0, 1] for every
//! non-positive argument and is 0 at or below -6; the softmax's probabilities
//! stay in [0, 1] for any two logits; the dense head (both losses)
//! and the prototype head never panic for any parameters, inputs, classes
//! (out of range too), rates and caps, and no class count exceeds the cap.
//! The prototype head's step and distances are exact however far apart two
//! values are, up to the format's largest distance.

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
