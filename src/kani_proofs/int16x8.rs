//! The 16x8 layers (`int16x8`).

use crate::int16x8::dense::{dot, dot32};
use crate::int16x8::requantize::{LayerRequantizer, held};
use crate::int16x8::{
    InputRescale, LUT_SIZE, QAdd, QAvgPool2D, QConv2DPerChannel, QDense, QDepthwiseConv2D,
    QGlobalAvgPool2D, QMaxPool2D, QSoftmax, Requantizer, Requantizer32, acc32, apply_lut,
    sigmoid_int16, tanh_int16,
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

/// The int16 average pools, unpadded and padded (windows that
/// reach into the padding), and the global one, for any input and range.
#[kani::proof]
#[kani::unwind(5)]
fn avg_pool16_never_panics() {
    let input: [[[i16; 1]; 2]; 2] = kani::any();
    let (qmin, qmax) = (kani::any(), kani::any());
    let mut output = [[[0i16; 1]; 2]; 2];
    QAvgPool2D::<1, 1> { qmin, qmax }.forward(&input, &mut output);
    QAvgPool2D::<2, 2, 1, 1, 1, 0, 0, 1> { qmin, qmax }.forward(&input, &mut output);
    QGlobalAvgPool2D { qmin, qmax }.forward(&input, &mut [0; 1]);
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

/// The `i32`-accumulator layers: dense, a padded convolution and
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
    dense.forward(&kani::any(), &mut [0; 1]);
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
    let rescale = InputRescale {
        multiplier: kani::any(),
        shift: kani::any(),
    };
    let s = sigmoid_int16(x, rescale);
    let t = tanh_int16(x, rescale);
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
    layer.forward(&kani::any(), &mut [0; 1]);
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
