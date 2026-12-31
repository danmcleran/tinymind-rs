//! Dense layers.

use super::requantize::{Requantizer, weight_sum_fits};

/// `sum_i w[i] * (x[i] - zero_point)` in `i32` (C++
/// `dotProductWithZeroPoint`, scalar path), for no more products than always
/// fit.
pub(crate) fn dot_with_zero_point<const N: usize>(x: &[i8; N], w: &[i8; N], zero_point: i8) -> i32 {
    const {
        assert!(
            weight_sum_fits(&[N]),
            "too many inputs: the i32 sum could overflow (at most 65,793)"
        )
    };
    x.iter().zip(w).fold(0i32, |acc, (&x, &w)| {
        acc.wrapping_add(i32::from(w) * (i32::from(x) - i32::from(zero_point)))
    })
}

/// Whether the dense layers work through their weights four rows at a time
/// ([`dense_outputs`]). Both forms give the same outputs. On a Cortex-M4F and
/// a Cortex-M7 the four rows pay: the digits MLP went from 19,149 to 14,257
/// and from 7,837 to 5,665 cycles. ARMv6-M, whose eight low registers cannot
/// hold four sums and five pointers, keeps one row at a time. It is told
/// apart by its lack of 32-bit atomic instructions, the closest sign stable
/// Rust's `cfg` offers. `--cfg tinymind_armv6m_paths` selects the ARMv6-M
/// form on any target, so the differential fuzzer can check it on the host
/// (see `lib.rs`).
const FOUR_ROWS: bool = cfg!(all(target_has_atomic = "32", not(tinymind_armv6m_paths)));

/// Fewest inputs for which four rows at a time are used (as the C++'s
/// `DotRows4`): with 8 inputs they made an autoencoder's 8 x 48 layer slower
/// on both cores.
const FOUR_ROWS_MIN_INPUTS: usize = 16;

/// Every output of a dense layer: `requantize(o, sum)` of output `o`'s bias
/// and dot product. With `FOUR`, the outputs are computed four at a time, so
/// each input is read, and has the zero point subtracted, once for four rows.
#[inline(always)]
pub(crate) fn dense_outputs<const FOUR: bool, const IN: usize, const OUT: usize>(
    input: &[i8; IN],
    weights: &[[i8; IN]; OUT],
    biases: Option<&[i32; OUT]>,
    zero_point: i8,
    requantize: impl Fn(usize, i32) -> i8,
    output: &mut [i8; OUT],
) {
    const {
        assert!(
            weight_sum_fits(&[IN]),
            "too many inputs: the i32 sum could overflow (at most 65,793)"
        )
    };
    let bias = |o: usize| biases.map_or(0, |b| b.get(o).copied().unwrap_or(0));
    let (mut outs, mut rows) = (&mut output[..], &weights[..]);
    let mut o = 0;
    if FOUR && IN >= FOUR_ROWS_MIN_INPUTS {
        let mut outs4 = outs.chunks_exact_mut(4);
        let mut rows4 = rows.chunks_exact(4);
        for (out4, w) in (&mut outs4).zip(&mut rows4) {
            if let [w0, w1, w2, w3] = w {
                let sums = dot_rows4(input, [w0, w1, w2, w3], zero_point);
                for (out, sum) in out4.iter_mut().zip(sums) {
                    *out = requantize(o, bias(o).saturating_add(sum));
                    o += 1;
                }
            }
        }
        rows = rows4.remainder();
        outs = outs4.into_remainder();
    }
    for (out, row) in outs.iter_mut().zip(rows) {
        let sum = dot_with_zero_point(input, row, zero_point);
        *out = requantize(o, bias(o).saturating_add(sum));
        o += 1;
    }
}

/// The [`dot_with_zero_point`] of `x` with each of four weight rows (C++ `DotRows4`).
#[inline(always)]
pub(crate) fn dot_rows4<const N: usize>(x: &[i8; N], w: [&[i8; N]; 4], zero_point: i8) -> [i32; 4] {
    let [w0, w1, w2, w3] = w;
    let [mut a0, mut a1, mut a2, mut a3] = [0i32; 4];
    for ((((&x, &w0), &w1), &w2), &w3) in x.iter().zip(w0).zip(w1).zip(w2).zip(w3) {
        let x = i32::from(x) - i32::from(zero_point);
        a0 = a0.wrapping_add(i32::from(w0) * x);
        a1 = a1.wrapping_add(i32::from(w1) * x);
        a2 = a2.wrapping_add(i32::from(w2) * x);
        a3 = a3.wrapping_add(i32::from(w3) * x);
    }
    [a0, a1, a2, a3]
}

/// A quantized fully connected layer with `IN` int8 inputs and `OUT` int8
/// outputs (C++ `QDense<int8_t, int8_t, int32_t, int8_t, IN, OUT>`).
///
/// The layer borrows its weights and biases, so they can live in flash as
/// `static` or `const` data. Weights are `weights[output][input]` (row-major,
/// as PyTorch and TFLite store them), symmetric int8. Biases are in the
/// accumulator's scale (`input_scale * weight_scale`); `None` means no bias.
#[derive(Clone, Copy, Debug)]
pub struct QDense<'a, const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One `i32` bias per output, or `None`.
    pub biases: Option<&'a [i32; OUT]>,
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// Rescales each accumulator to the output tensor's grid.
    pub requantizer: Requantizer,
}

impl<const IN: usize, const OUT: usize> QDense<'_, IN, OUT> {
    /// One forward pass.
    pub fn forward(&self, input: &[i8; IN], output: &mut [i8; OUT]) {
        let rq = &self.requantizer;
        if rq.one_rounding() {
            self.forward_with(input, |acc| rq.apply_one_rounding(acc), output);
        } else {
            self.forward_with(input, |acc| rq.apply(acc), output);
        }
    }

    /// The output loop, with the requantizer's form chosen once by `forward`.
    #[inline(always)]
    fn forward_with(
        &self,
        input: &[i8; IN],
        requantize: impl Fn(i32) -> i8,
        output: &mut [i8; OUT],
    ) {
        dense_outputs::<FOUR_ROWS, IN, OUT>(
            input,
            self.weights,
            self.biases,
            self.input_zero_point,
            |_, acc| requantize(acc),
            output,
        );
    }
}

/// A quantized fully connected layer with one [`Requantizer`] per output: the
/// per-channel weight quantization TFLite applies to dense layers by default
/// (C++ `QPointwiseConv2DPerChannel` over a 1x1 input, which is a dense layer).
/// Otherwise the same as [`QDense`].
#[derive(Clone, Copy, Debug)]
pub struct QDensePerChannel<'a, const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One `i32` bias per output, or `None`.
    pub biases: Option<&'a [i32; OUT]>,
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// `requantizers[o]` rescales output `o`.
    pub requantizers: &'a [Requantizer; OUT],
}

impl<const IN: usize, const OUT: usize> QDensePerChannel<'_, IN, OUT> {
    /// One forward pass.
    pub fn forward(&self, input: &[i8; IN], output: &mut [i8; OUT]) {
        if self.requantizers.iter().all(Requantizer::one_rounding) {
            self.forward_with(input, Requantizer::apply_one_rounding, output);
        } else {
            self.forward_with(input, Requantizer::apply, output);
        }
    }

    /// The output loop, with the requantizers' form chosen once by `forward`.
    #[inline(always)]
    fn forward_with(
        &self,
        input: &[i8; IN],
        requantize: impl Fn(&Requantizer, i32) -> i8,
        output: &mut [i8; OUT],
    ) {
        dense_outputs::<FOUR_ROWS, IN, OUT>(
            input,
            self.weights,
            self.biases,
            self.input_zero_point,
            |o, acc| self.requantizers.get(o).map_or(0, |rq| requantize(rq, acc)),
            output,
        );
    }
}
