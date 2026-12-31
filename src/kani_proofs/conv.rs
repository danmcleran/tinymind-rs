//! Int8 convolutions and pooling: no panic for any weights, biases, inputs,
//! zero points and requantizers, with windows reaching into padding on every
//! side; the pooling divide rounds half away from zero.

use crate::int8::add::FastAddInput;
use crate::int8::pool::{rounded_divide, wide_mean};
use crate::int8::{
    FastRequantizer, QAvgPool2D, QConv2D, QConv2DGeneral, QConv2DPerChannel, QConvTranspose2D,
    QDepthwiseConv2D, QGlobalAvgPool2D, QMaxPool2D, QPointwiseConv2D, QPointwiseConv2DPerChannel,
    Requantizer, rounding_divide_by_pot, saturating_shl,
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
    global.forward(&input, &mut [0; 1]);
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
    let (left_shift, multiplier, shift): (i32, i32, i32) = (kani::any(), kani::any(), kani::any());
    if let Some(fast) = FastAddInput::new(zero_point, left_shift, multiplier, shift) {
        let difference = i32::from(x) - i32::from(zero_point);
        let shifted = saturating_shl(difference, left_shift.max(0).unsigned_abs());
        // The left shift did not saturate, and doubling cannot overflow.
        assert!(shifted.abs() <= 1 << 29);
        let product = i64::from(shifted * 2) * i64::from(multiplier) / 2;
        let high = ((product + (1 << 30)) >> 31) as i32;
        assert!(fast.apply_as::<false>(x) == rounding_divide_by_pot(high, shift));
    }
}

/// The same with one rounding: the nearest value of the shifted input times
/// `multiplier / 2^(31 + shift)`, a tie going up. (The doubled product and twice the
/// rounding term, for the reason above.)
#[kani::proof]
#[kani::solver(kissat)]
fn fast_add_input_rounds_once() {
    let (zero_point, x): (i8, i8) = (kani::any(), kani::any());
    let (left_shift, multiplier, shift): (i32, i32, i32) = (kani::any(), kani::any(), kani::any());
    if let Some(fast) = FastAddInput::new(zero_point, left_shift, multiplier, shift) {
        let difference = i32::from(x) - i32::from(zero_point);
        let shifted = saturating_shl(difference, left_shift.max(0).unsigned_abs());
        let doubled = i64::from(shifted * 2) * i64::from(multiplier);
        let nearest = (doubled + (1i64 << (31 + shift))) >> (32 + shift);
        assert!(i64::from(fast.apply_as::<true>(x)) == nearest);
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
        assert!(fast.apply_as::<false>(acc) == rq.apply_as::<false>(acc));
    }
}

/// The same with one rounding.
#[kani::proof]
fn fast_requantizer_matches_apply_with_one_rounding() {
    let rq = any_requantizer();
    if let Some(fast) = FastRequantizer::new(&rq) {
        let acc: i32 = kani::any();
        assert!(fast.apply_as::<true>(acc) == rq.apply_as::<true>(acc));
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
