//! 16x8 dense layers and the dot products of all 16x8 weight layers. The layers are
//! re-exported from [`int16x8`](super).

use super::requantize::{LayerRequantizer, Requantizer};

/// Products that sum exactly in an `i32`: an int16 value less an int16 zero
/// point times an int8 weight is below 2^23 in magnitude (65,535 x 128), and
/// 255 of them stay below 2^31. Summing that many in `i32` before adding to
/// the `i64` accumulator gives the same result as adding each to it, for a
/// third of the work on a 32-bit core.
pub(crate) const SUM32_TERMS: usize = 255;

/// `sum_i (x[i] - zp) * w[i]` in `i32`, for at most [`SUM32_TERMS`] terms
/// (more would wrap).
#[inline]
pub(crate) fn dot32(x: &[i16], w: &[i8], zp: i32) -> i32 {
    let mut acc = 0i32;
    for (&v, &wi) in x.iter().zip(w) {
        acc = acc.wrapping_add((i32::from(v) - zp) * i32::from(wi));
    }
    acc
}

/// [`dot32`] for a zero point of 0.
#[inline]
pub(crate) fn dot32_zp0(x: &[i16], w: &[i8]) -> i32 {
    let mut acc = 0i32;
    for (&v, &wi) in x.iter().zip(w) {
        acc = acc.wrapping_add(i32::from(v) * i32::from(wi));
    }
    acc
}

/// `sum_i (x[i] - zp) * w[i]` in `i64`, [`SUM32_TERMS`] products at a time
/// in `i32`.
#[inline]
pub(crate) fn dot(x: &[i16], w: &[i8], zp: i32) -> i64 {
    let mut acc = 0i64;
    for (xs, ws) in x.chunks(SUM32_TERMS).zip(w.chunks(SUM32_TERMS)) {
        acc = acc.wrapping_add(i64::from(dot32(xs, ws, zp)));
    }
    acc
}

/// `biases[i]`, or 0 without biases.
#[inline]
pub(crate) fn bias_of<B: Copy + Default, const N: usize>(biases: Option<&[B; N]>, i: usize) -> B {
    biases.and_then(|b| b.get(i)).copied().unwrap_or_default()
}

/// The pass of both dense layers: `requantizers` holds one per output, or a single one
/// for all, and `requantizer` picks an output's from them.
///
/// It returns a copy, where the convolutions' returns a reference. Each form was
/// the faster and smaller one in its place on a Cortex-M0+ and a Cortex-M4.
#[inline]
fn dense<const IN: usize, const OUT: usize, R: LayerRequantizer>(
    input: &[i16; IN],
    weights: &[[i8; IN]; OUT],
    biases: Option<&[R::Bias; OUT]>,
    input_zero_point: i16,
    requantizers: &[R],
    requantizer: impl Fn(usize) -> Option<R>,
    output: &mut [i16; OUT],
) {
    let zp = i32::from(input_zero_point);
    for (o, (y, w)) in output.iter_mut().zip(weights).enumerate() {
        let bias = bias_of(biases, o);
        if let Some(rq) = requantizer(o) {
            *y = if IN <= SUM32_TERMS {
                rq.output(bias, dot32(input, w, zp))
            } else {
                rq.output_wide(bias, dot(input, w, zp))
            };
        }
    }
    if let Some(biases) = biases {
        R::settle(output, biases, requantizers);
    }
}

/// 16x8 dense layer, one requantizer for every output (C++ `QDense` with
/// int16 input and output, int8 weights and an int64 accumulator).
///
/// ```
/// use tinymind::int16x8::{QDense, Requantizer};
///
/// static WEIGHTS: [[i8; 2]; 1] = [[3, -2]];
/// const RQ: Requantizer = Requantizer { multiplier: 1 << 30, shift: 0, zero_point: 0, qmin: -32768, qmax: 32767 };
/// let dense: QDense<'_, 2, 1> =
///     QDense { weights: &WEIGHTS, biases: Some(&[100]), input_zero_point: 0, requantizer: RQ };
/// let mut output = [0; 1];
/// dense.forward(&[1000, -500], &mut output);
/// assert_eq!(output, [2050]); // (100 + 3000 + 1000) / 2
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QDense<'a, const IN: usize, const OUT: usize, R: LayerRequantizer = Requantizer> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One bias per output (`i64`, or `i32` in [`acc32`](super::acc32)), or `None`.
    pub biases: Option<&'a [R::Bias; OUT]>,
    /// The input tensor's zero point (TFLite: 0).
    pub input_zero_point: i16,
    /// Rescales each accumulator to the output tensor's grid.
    pub requantizer: R,
}

impl<const IN: usize, const OUT: usize, R: LayerRequantizer> QDense<'_, IN, OUT, R> {
    /// One forward pass.
    pub fn forward(&self, input: &[i16; IN], output: &mut [i16; OUT]) {
        dense(
            input,
            self.weights,
            self.biases,
            self.input_zero_point,
            core::slice::from_ref(&self.requantizer),
            |_| Some(self.requantizer),
            output,
        );
    }
}

/// [`QDense`] with one requantizer per output, as TFLite quantizes dense
/// layers.
#[derive(Clone, Copy, Debug)]
pub struct QDensePerChannel<
    'a,
    const IN: usize,
    const OUT: usize,
    R: LayerRequantizer = Requantizer,
> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One bias per output (`i64`, or `i32` in [`acc32`](super::acc32)), or `None`.
    pub biases: Option<&'a [R::Bias; OUT]>,
    /// The input tensor's zero point (TFLite: 0).
    pub input_zero_point: i16,
    /// `requantizers[o]` rescales output `o`.
    pub requantizers: &'a [R; OUT],
}

impl<const IN: usize, const OUT: usize, R: LayerRequantizer> QDensePerChannel<'_, IN, OUT, R> {
    /// One forward pass.
    pub fn forward(&self, input: &[i16; IN], output: &mut [i16; OUT]) {
        dense(
            input,
            self.weights,
            self.biases,
            self.input_zero_point,
            self.requantizers,
            |o| self.requantizers.get(o).copied(),
            output,
        );
    }
}
