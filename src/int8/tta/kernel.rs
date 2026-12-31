//! The layers that can be adapted: their sums at sampled pixels.

use crate::int8::Requantizer;
use crate::int8::conv::{
    QConv2DPerChannel, QDepthwiseConv2D, QPointwiseConv2DPerChannel, window_fits,
};
#[cfg(doc)]
use crate::int8::tta::{QTtaAdapter, QTtaCalibrator};

pub(crate) mod sealed {
    use crate::int8::Requantizer;

    /// How to recompute one channel's accumulator at one output pixel.
    pub trait Kernel<const CH: usize> {
        const INPUT_CHANNELS: usize;
        const KH: usize;
        const KW: usize;
        const SH: usize;
        const SW: usize;
        const PT: usize;
        const PB: usize;
        const PL: usize;
        const PR: usize;
        /// The layer's requantizers and biases.
        fn parameters(&self) -> (&[Requantizer; CH], Option<&[i32; CH]>);
        /// `bias + sum (x - zp) w` of `channel` at output (`oh`, `ow`) of a
        /// `h` x `w` input held flat, held at the ends of `i32` as the
        /// layer's own is.
        #[allow(clippy::too_many_arguments)]
        fn accumulate(
            &self,
            input: &[i8],
            h: usize,
            w: usize,
            oh: usize,
            ow: usize,
            channel: usize,
            bias: i32,
        ) -> i32;
    }
}

/// A layer [`QTtaAdapter`] and [`QTtaCalibrator`] can observe, with `CH`
/// output channels: [`QConv2DPerChannel`], [`QDepthwiseConv2D`] and
/// [`QPointwiseConv2DPerChannel`]. Sealed: the crate implements it.
pub trait TtaLayer<const CH: usize>: sealed::Kernel<CH> {}

/// One input tap's flat offset at padded position (`row`, `column`), or
/// `None` in the padding.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tap_offset(
    row: usize,
    column: usize,
    pad_top: usize,
    pad_left: usize,
    h: usize,
    w: usize,
    channels: usize,
) -> Option<usize> {
    let r = row.checked_sub(pad_top)?;
    let c = column.checked_sub(pad_left)?;
    if r >= h || c >= w {
        return None;
    }
    r.checked_mul(w)?.checked_add(c)?.checked_mul(channels)
}

impl<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> sealed::Kernel<F> for QConv2DPerChannel<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR>
{
    const INPUT_CHANNELS: usize = C;
    const KH: usize = KH;
    const KW: usize = KW;
    const SH: usize = SH;
    const SW: usize = SW;
    const PT: usize = PT;
    const PB: usize = PB;
    const PL: usize = PL;
    const PR: usize = PR;

    fn parameters(&self) -> (&[Requantizer; F], Option<&[i32; F]>) {
        (self.requantizers, self.biases)
    }

    fn accumulate(
        &self,
        input: &[i8],
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
        channel: usize,
        bias: i32,
    ) -> i32 {
        let zero_point = i32::from(self.input_zero_point);
        let mut acc = 0i32;
        let Some(filter) = self.weights.get(channel) else {
            return bias;
        };
        for (kh, row) in filter.iter().enumerate() {
            for (kw, taps) in row.iter().enumerate() {
                let Some(start) = tap_offset(oh * SH + kh, ow * SW + kw, PT, PL, h, w, C) else {
                    continue;
                };
                let Some(x) = input.get(start..) else {
                    continue;
                };
                for (&x, &w) in x.iter().zip(taps) {
                    acc = acc.wrapping_add((i32::from(x) - zero_point) * i32::from(w));
                }
            }
        }
        bias.saturating_add(acc)
    }
}

impl<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> TtaLayer<F> for QConv2DPerChannel<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR>
{
}

impl<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> sealed::Kernel<C> for QDepthwiseConv2D<'_, C, KH, KW, SH, SW, PT, PB, PL, PR>
{
    const INPUT_CHANNELS: usize = C;
    const KH: usize = KH;
    const KW: usize = KW;
    const SH: usize = SH;
    const SW: usize = SW;
    const PT: usize = PT;
    const PB: usize = PB;
    const PL: usize = PL;
    const PR: usize = PR;

    fn parameters(&self) -> (&[Requantizer; C], Option<&[i32; C]>) {
        (self.requantizers, self.biases)
    }

    fn accumulate(
        &self,
        input: &[i8],
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
        channel: usize,
        bias: i32,
    ) -> i32 {
        let zero_point = i32::from(self.input_zero_point);
        let mut acc = 0i32;
        let Some(kernel) = self.weights.get(channel) else {
            return bias;
        };
        for (kh, row) in kernel.iter().enumerate() {
            for (kw, &weight) in row.iter().enumerate() {
                let Some(x) = tap_offset(oh * SH + kh, ow * SW + kw, PT, PL, h, w, C)
                    .and_then(|start| start.checked_add(channel))
                    .and_then(|index| input.get(index))
                else {
                    continue;
                };
                acc = acc.wrapping_add((i32::from(*x) - zero_point) * i32::from(weight));
            }
        }
        bias.saturating_add(acc)
    }
}

impl<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> TtaLayer<C> for QDepthwiseConv2D<'_, C, KH, KW, SH, SW, PT, PB, PL, PR>
{
}

impl<const C: usize, const F: usize> sealed::Kernel<F> for QPointwiseConv2DPerChannel<'_, C, F> {
    const INPUT_CHANNELS: usize = C;
    const KH: usize = 1;
    const KW: usize = 1;
    const SH: usize = 1;
    const SW: usize = 1;
    const PT: usize = 0;
    const PB: usize = 0;
    const PL: usize = 0;
    const PR: usize = 0;

    fn parameters(&self) -> (&[Requantizer; F], Option<&[i32; F]>) {
        (self.requantizers, self.biases)
    }

    fn accumulate(
        &self,
        input: &[i8],
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
        channel: usize,
        bias: i32,
    ) -> i32 {
        let zero_point = i32::from(self.input_zero_point);
        let mut acc = 0i32;
        let (Some(start), Some(weights)) =
            (tap_offset(oh, ow, 0, 0, h, w, C), self.weights.get(channel))
        else {
            return bias;
        };
        let Some(x) = input.get(start..) else {
            return bias;
        };
        for (&x, &w) in x.iter().zip(weights) {
            acc = acc.wrapping_add((i32::from(x) - zero_point) * i32::from(w));
        }
        bias.saturating_add(acc)
    }
}

impl<const C: usize, const F: usize> TtaLayer<F> for QPointwiseConv2DPerChannel<'_, C, F> {}

/// Whether a `C`-channel `H` x `W` input gives the layer an `OH` x `OW`
/// output.
pub(super) const fn geometry_fits<
    L: TtaLayer<CH>,
    const CH: usize,
    const C: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
>() -> bool {
    C == L::INPUT_CHANNELS
        && window_fits(H, L::KH, L::SH, L::PT, L::PB, OH)
        && window_fits(W, L::KW, L::SW, L::PL, L::PR, OW)
}
