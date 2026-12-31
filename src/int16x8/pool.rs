//! 16x8 pooling: the passes of the int8 pools, on int16 values. Re-exported from
//! [`int16x8`](super).

use crate::int8;

/// 16x8 max pooling over `PH` x `PW` windows (C++ `QMaxPool2D` with int16
/// storage): the int8 [`QMaxPool2D`](crate::int8::QMaxPool2D)'s shapes and
/// padding (`PT`, `PB`, `PL`, `PR`, default none; a padded tap is no tap), in
/// the input's scale.
#[derive(Clone, Copy, Debug, Default)]
pub struct QMaxPool2D<
    const PH: usize,
    const PW: usize,
    const SH: usize = PH,
    const SW: usize = PW,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
>;

impl<
    const PH: usize,
    const PW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> QMaxPool2D<PH, PW, SH, SW, PT, PB, PL, PR>
{
    /// One forward pass: `output` is `[(H + PT + PB - PH) / SH + 1][(W + PL +
    /// PR - PW) / SW + 1][C]`, or the call does not compile. The input must
    /// have rows and columns, and each padding must be below the window's
    /// extent on its axis, so every window holds an input tap.
    pub fn forward<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [[[i16; C]; OW]; OH],
    ) {
        int8::QMaxPool2D::<PH, PW, SH, SW, PT, PB, PL, PR>::pool(input, output);
    }
}

/// 16x8 average pooling over `PH` x `PW` windows (C++ `QAvgPool2D<int16_t,
/// int32_t>`): the int8 [`QAvgPool2D`](crate::int8::QAvgPool2D)'s shapes,
/// padding and rounding (the sum of the window's input taps divided by
/// their count, rounded half away from zero, clamped to `[qmin,
/// qmax]`), in the input's scale. TFLite Micro's int16 AVERAGE_POOL_2D.
///
/// With `qmin > qmax` (an empty range) the result is `qmax` without padding
/// but `qmin` for a padded layer's averages below `qmin`, as the two C++
/// paths clamp in different orders.
///
/// Any size gives the right average: a window of more than 65,535 taps, whose
/// sum could overflow an `i32`, is added up and divided in an `i64`, which is
/// slower on a 32-bit core. The size decides it at compile time, so smaller
/// windows pay nothing. tinymind (C++) does the
/// same with an `int64_t` accumulator.
///
/// ```
/// use tinymind::int16x8::QAvgPool2D;
///
/// let input = [[[1000i16], [-3000]], [[2001], [0]]];
/// let mut output = [[[0i16; 1]; 1]; 1];
/// QAvgPool2D::<2, 2> { qmin: -32768, qmax: 32767 }.forward(&input, &mut output);
/// assert_eq!(output, [[[0]]]); // 1 / 4 rounds to 0
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QAvgPool2D<
    const PH: usize,
    const PW: usize,
    const SH: usize = PH,
    const SW: usize = PW,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
> {
    /// Lowest output value.
    pub qmin: i16,
    /// Highest output value.
    pub qmax: i16,
}

impl<
    const PH: usize,
    const PW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> QAvgPool2D<PH, PW, SH, SW, PT, PB, PL, PR>
{
    /// One forward pass: `input` is `[H][W][C]`, `output` `[OH][OW][C]`, with
    /// `OH = (H + PT + PB - PH) / SH + 1` and likewise `OW`, or the call does
    /// not compile.
    pub fn forward<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [[[i16; C]; OW]; OH],
    ) {
        int8::QAvgPool2D::<PH, PW, SH, SW, PT, PB, PL, PR>::average(
            input,
            output,
            (self.qmin, self.qmax),
        );
    }
}

/// 16x8 global average pooling: one value per channel, the mean over every
/// pixel, rounded and clamped as in [`QAvgPool2D`] (C++
/// `QGlobalAvgPool2D<int16_t, int32_t>`). Any size gives the right average, as
/// there.
#[derive(Clone, Copy, Debug)]
pub struct QGlobalAvgPool2D {
    /// Lowest output value.
    pub qmin: i16,
    /// Highest output value.
    pub qmax: i16,
}

impl QGlobalAvgPool2D {
    /// One forward pass over an `H` x `W` x `C` input.
    pub fn forward<const H: usize, const W: usize, const C: usize>(
        &self,
        input: &[[[i16; C]; W]; H],
        output: &mut [i16; C],
    ) {
        int8::QGlobalAvgPool2D::average(input, output, (self.qmin, self.qmax));
    }
}
