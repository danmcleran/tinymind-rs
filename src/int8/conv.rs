//! Int8 convolutions over NHWC tensors, ported from tinymind (C++)
//! `cpp/qconv2d.hpp`, `cpp/qdepthwiseconv2d.hpp` and `cpp/qpointwiseconv2d.hpp`.
//! Re-exported from [`int8`](super); the conventions are in its module docs.

#[cfg(doc)]
use crate::int8::held_total;
use crate::int8::{FastRequantizer, Requantizer, bias_never_overflows};

mod depthwise;
mod pointwise;
mod standard;
#[cfg(test)]
mod tests;

pub use depthwise::QDepthwiseConv2D;
pub use pointwise::{QPointwiseConv2D, QPointwiseConv2DPerChannel};
pub use standard::{QConv2D, QConv2DPerChannel};

/// Whether `out` is the size a window of `kernel` at `stride` produces over
/// `input` padded by `before` and `after`, `(input + before + after - kernel)
/// / stride + 1`, on a valid layer: stride and kernel above zero, kernel no
/// larger than the padded input. Every layer checks it at compile time.
pub(crate) const fn window_fits(
    input: usize,
    kernel: usize,
    stride: usize,
    before: usize,
    after: usize,
    out: usize,
) -> bool {
    let Some(padded) = input.checked_add(before) else {
        return false;
    };
    let Some(padded) = padded.checked_add(after) else {
        return false;
    };
    stride > 0 && kernel > 0 && padded >= kernel && (padded - kernel) / stride + 1 == out
}

/// The input element at padded position (`row`, `column`), or `None` in the
/// padding.
#[inline]
pub(crate) fn tap<T, const W: usize, const H: usize>(
    input: &[[T; W]; H],
    row: usize,
    column: usize,
    pad_top: usize,
    pad_left: usize,
) -> Option<&T> {
    let r = row.checked_sub(pad_top)?;
    let c = column.checked_sub(pad_left)?;
    input.get(r)?.get(c)
}

/// `biases[i]`, or 0 without biases.
#[inline]
fn bias_of<const N: usize>(biases: Option<&[i32; N]>, i: usize) -> i32 {
    biases.map_or(0, |b| b.get(i).copied().unwrap_or(0))
}

/// The prepared requantizer of a filter whose output sums always fit an `i32`;
/// `None` sends the filter to its general form, which holds a sum that a very
/// large bias takes out of range ([`held_total`]).
#[inline]
fn prepared(rq: &Requantizer, bias: i32, products: usize) -> Option<FastRequantizer> {
    FastRequantizer::new(rq).filter(|_| bias_never_overflows(bias, products))
}

/// A window's strides and its padding before the first row and column.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    pub(crate) stride_h: usize,
    pub(crate) stride_w: usize,
    pub(crate) pad_top: usize,
    pub(crate) pad_left: usize,
    /// Any padding at all. Without it every window lies inside the input, so
    /// a layer needs no code for windows that reach into the padding.
    pub(crate) padded: bool,
}

/// `bias - zero_point * sum w`: since `sum w * (x - zp) == sum w * x - zp *
/// sum w`, a filter whose taps all read the input (no padding) can run a plain
/// multiply-accumulate. `i32` arithmetic wraps, so the two forms are equal
/// modulo 2^32, as the C++'s are.
#[inline]
fn folded_bias(bias: i32, zero_point: i8, weights: impl IntoIterator<Item = i8>) -> i32 {
    let sum = weights
        .into_iter()
        .fold(0i32, |s, w| s.wrapping_add(i32::from(w)));
    bias.wrapping_sub(i32::from(zero_point).wrapping_mul(sum))
}
