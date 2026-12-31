use super::*;
use crate::int8::QDensePerChannel;
use crate::int8::Requantizer;

/// xorshift64*: the test's own deterministic draws.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn i8(&mut self) -> i8 {
        (self.next() >> 56) as u8 as i8
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() >> 1) as i64 % (hi - lo + 1)
    }
}

/// What `run` writes, into an array that is not zero: a layer must not read its output.
fn output<T: Copy + From<i8>, const N: usize>(run: impl FnOnce(&mut [T; N])) -> [T; N] {
    let mut output = [T::from(0x55); N];
    run(&mut output);
    output
}

/// A pointwise layer on one pixel computes what the dense layer does on
/// that pixel's channels (the C++'s pointwise layer, which the dense one
/// ports): the widened four-filter path from 32 channels on included,
/// with remainders of every length.
fn one_pixel_equals_dense<const C: usize, const F: usize>(seed: u64) {
    let mut d = Draws(seed);
    for trial in 0..64 {
        let weights: [[i8; C]; F] = core::array::from_fn(|_| core::array::from_fn(|_| d.i8()));
        let biases: [i32; F] = core::array::from_fn(|_| d.range(-40_000, 40_000) as i32);
        let rqs: [Requantizer; F] = core::array::from_fn(|_| Requantizer {
            multiplier: d.range(1 << 30, (1 << 31) - 1) as i32,
            shift: d.range(-2, 14) as i32,
            zero_point: d.i8(),
            qmin: d.range(-128, 0) as i8,
            qmax: d.range(0, 127) as i8,
        });
        let zero_point = d.i8();
        let input: [i8; C] = core::array::from_fn(|_| d.i8());
        let with_bias = trial % 3 != 0;
        let dense = QDensePerChannel {
            weights: &weights,
            biases: with_bias.then_some(&biases),
            input_zero_point: zero_point,
            requantizers: &rqs,
        };
        let pointwise = QPointwiseConv2DPerChannel {
            weights: &weights,
            biases: with_bias.then_some(&biases),
            input_zero_point: zero_point,
            requantizers: &rqs,
        };
        let mut out = [[[0i8; F]; 1]; 1];
        pointwise.forward(&[[input]], &mut out);
        assert_eq!(
            out[0][0],
            output(|y| dense.forward(&input, y)),
            "C={C} F={F} trial {trial}"
        );
    }
}

#[test]
fn one_pixel_pointwise_equals_dense() {
    one_pixel_equals_dense::<8, 3>(1);
    one_pixel_equals_dense::<31, 5>(2);
    one_pixel_equals_dense::<32, 1>(3);
    one_pixel_equals_dense::<32, 4>(4);
    one_pixel_equals_dense::<33, 5>(5);
    one_pixel_equals_dense::<40, 7>(6);
    one_pixel_equals_dense::<128, 9>(7);
    one_pixel_equals_dense::<128, 32>(8);
}

/// A depthwise layer with one output pixel (its window covers the whole
/// input; the zero point comes off each input, tinymind (C++) #326)
/// computes `bias + sum w * (x - zp)` through each channel's requantizer,
/// also with a negative-multiplier requantizer (the general path).
fn one_output_depthwise<const KH: usize, const KW: usize, const C: usize>(seed: u64) {
    let mut d = Draws(seed);
    for trial in 0..64 {
        let weights: [[[i8; KW]; KH]; C] =
            core::array::from_fn(|_| core::array::from_fn(|_| core::array::from_fn(|_| d.i8())));
        let biases: [i32; C] = core::array::from_fn(|_| d.range(-40_000, 40_000) as i32);
        let rqs: [Requantizer; C] = core::array::from_fn(|c| Requantizer {
            multiplier: if c == 1 && trial % 2 == 0 {
                -(d.range(1 << 30, (1 << 31) - 1) as i32)
            } else {
                d.range(1 << 30, (1 << 31) - 1) as i32
            },
            shift: d.range(-2, 14) as i32,
            zero_point: d.i8(),
            qmin: d.range(-128, 0) as i8,
            qmax: d.range(0, 127) as i8,
        });
        let zero_point = d.i8();
        let input: [[[i8; C]; KW]; KH] =
            core::array::from_fn(|_| core::array::from_fn(|_| core::array::from_fn(|_| d.i8())));
        let with_bias = trial % 3 != 0;
        let layer: QDepthwiseConv2D<'_, C, KH, KW> = QDepthwiseConv2D {
            weights: &weights,
            biases: with_bias.then_some(&biases),
            input_zero_point: zero_point,
            requantizers: &rqs,
        };
        let mut out = [[[0i8; C]; 1]; 1];
        layer.forward(&input, &mut out);
        for c in 0..C {
            let mut acc = if with_bias { biases[c] } else { 0 };
            for kh in 0..KH {
                for kw in 0..KW {
                    acc = acc.wrapping_add(
                        i32::from(weights[c][kh][kw])
                            * (i32::from(input[kh][kw][c]) - i32::from(zero_point)),
                    );
                }
            }
            assert_eq!(
                out[0][0][c],
                rqs[c].apply(acc),
                "{KH}x{KW} C={C} trial {trial} channel {c}"
            );
        }
    }
}

#[test]
fn one_output_depthwise_is_the_direct_sum() {
    one_output_depthwise::<3, 1, 4>(1);
    one_output_depthwise::<1, 5, 7>(2);
    one_output_depthwise::<3, 3, 16>(3);
    one_output_depthwise::<10, 1, 2>(4);
}
