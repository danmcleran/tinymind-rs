//! On-device training (`crate::int8::train`) in Q12.20 with rounded
//! products, the format tinymind (C++) generates training code in.

use crate::QValueRoundUp;
use crate::int8::train::QTrainScales;
use crate::int8::train::sums::{
    Direct, Limited, Sums, delta_limits, deltas_fit, step_limit, steps_fit, tap_limit,
};
use crate::int8::train::values::{add_scaled, sealed::TrainArith};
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
    QMaxPool2D::<2, 2, 1, 1, 1, 0, 0, 1>::input_deltas(&input, &output, &d, &mut id, kani::any());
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
