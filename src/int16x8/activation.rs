//! 16x8 lookup tables, sigmoid, tanh and softmax. Re-exported from [`int16x8`](super).

use super::{sigmoid_table, softmax_tables};
use crate::int8::multiply_by_quantized_multiplier;

/// Entries in an int16 activation table: 512 base values and one more for
/// the slope of the last interval.
pub const LUT_SIZE: usize = 513;

/// Two's-complement wrap to `i16`, as TFLite's int16 arithmetic does.
#[inline]
fn wrap16(v: i32) -> i32 {
    i32::from(v as i16)
}

/// Look up an int16 input in a 513-entry table (C++ `qApplyLUT16`, TFLite's
/// `LUTLookup`): the top 9 bits of the input pick an interval, the low 7
/// interpolate along it, rounding half up, with TFLite's int16 wrap of the
/// slope. `calibration::build_sigmoid_lut` and `build_tanh_lut` build
/// tables.
///
/// ```
/// use tinymind::int16x8::{apply_lut, LUT_SIZE};
///
/// // The identity table: entry i holds the input at its knot, -32768 + 128 i.
/// let lut: [i16; LUT_SIZE] = core::array::from_fn(|i| (-32768 + 128 * i as i32).min(32767) as i16);
/// assert_eq!(apply_lut(1234, &lut), 1234);
/// ```
pub fn apply_lut(x: i16, lut: &[i16; LUT_SIZE]) -> i16 {
    let biased = (i32::from(x) + 32768) as u32;
    let index = (biased >> 7) as usize; // 0..=511
    let offset = (biased & 0x7F) as i32;
    let base = lut.get(index).copied().map_or(0, i32::from);
    let next = lut.get(index + 1).copied().map_or(0, i32::from);
    let slope = wrap16(next - base);
    let delta = (slope * offset + 64) >> 7;
    wrap16(base + delta) as i16
}

/// What [`sigmoid_int16`] and [`tanh_int16`] multiply their input by, `multiplier * 2^-shift`,
/// to bring it to their tables' grid. It comes from
/// `calibration::build_sigmoid_int16_params` or `build_tanh_int16_params`.
///
/// This is not an [`int8::Multiplier`](crate::int8::Multiplier): there the multiplier is a
/// fraction, here it is an integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputRescale {
    /// The integer factor.
    pub multiplier: i32,
    /// How many times the product is halved, from 0 to 31. One outside counts as the nearer
    /// end.
    pub shift: i32,
}

/// The rescaled input of [`sigmoid_int16`] and [`tanh_int16`] (C++
/// `detail::sigmoidInt16Input`): `x * multiplier`, rounded half up and
/// shifted right by `shift`, where a shift outside `0..=31` counts as the nearer
/// end. The product of an `i16` and a multiplier below 2^15 fits an `i32`, with
/// the rounding term of any such shift; other multipliers take 64 bits.
#[inline]
fn sigmoid_int16_input(x: i16, rescale: InputRescale) -> i32 {
    let InputRescale { multiplier, shift } = rescale;
    if !(0..=32767).contains(&multiplier) || !(0..=31).contains(&shift) {
        return sigmoid_int16_input_wide(x, multiplier, shift);
    }
    let round = if shift > 0 { 1i32 << (shift - 1) } else { 0 };
    // `>>` on i32 is arithmetic: the floor the C++ writes out by hand.
    (i32::from(x) * multiplier).wrapping_add(round) >> shift
}

/// [`sigmoid_int16_input`] for any multiplier and shift (C++
/// `detail::sigmoidInt16InputWide`): exact, and limited to `i32::MAX` either
/// way, far past the end of the table.
#[inline(never)]
fn sigmoid_int16_input_wide(x: i16, multiplier: i32, shift: i32) -> i32 {
    let shift = shift.clamp(0, 31) as u32;
    let round = if shift > 0 { 1i64 << (shift - 1) } else { 0 };
    let scaled = (i64::from(x) * i64::from(multiplier)).wrapping_add(round) >> shift;
    let limit = i64::from(i32::MAX);
    scaled.max(-limit).min(limit) as i32
}

/// int16 sigmoid, bit-exact with TFLite Micro's int16 LOGISTIC
/// (`reference_integer_ops::Logistic`; C++ `qSigmoidInt16`): input zero
/// point 0, output scale 2^-15 and zero point 0. The input is rescaled by
/// `rescale` so that 2^9 steps are 1/24, its magnitude
/// interpolated in a 256-entry sigmoid table with the low 9 bits, and the
/// sign folded back in. `rescale` comes from
/// `calibration::build_sigmoid_int16_params`. Any multiplier works, also one
/// whose product with `x` overflows TFLite Micro's `i32` (an input scale above
/// about 5.3); a shift outside `0..=31` counts as the nearer end.
///
/// ```
/// use tinymind::int16x8::{InputRescale, sigmoid_int16};
///
/// // Input scale 2^-12 (8 / 32768), TFLite Micro's exact form.
/// let rescale = InputRescale { multiplier: 3, shift: 0 };
/// assert_eq!(sigmoid_int16(0, rescale), 16384); // sigmoid(0) = 1/2
/// assert_eq!(sigmoid_int16(32767, rescale), 32757); // sigmoid(8) = 0.99966
/// assert_eq!(sigmoid_int16(-32768, rescale), 11); // sigmoid(-8) = 0.00034
/// ```
pub fn sigmoid_int16(x: i16, rescale: InputRescale) -> i16 {
    let input = sigmoid_int16_input(x, rescale);
    let magnitude = input.unsigned_abs();
    let index = (magnitude >> 9) as usize;
    let table = &sigmoid_table::SIGMOID_INT16;
    // Interpolates while index < 255 (index + 1 in the table), else the limit.
    let result = match (table.get(index), table.get(index + 1)) {
        (Some(&a), Some(&b)) => (u32::from(a) << 9).wrapping_add(
            (magnitude & 0x1FF).wrapping_mul(u32::from(b).wrapping_sub(u32::from(a))),
        ),
        _ => 0x7FFF << 10,
    };
    let result = if input >= 0 {
        result.wrapping_add(1 << 9)
    } else {
        (1u32 << 25).wrapping_sub(result).wrapping_add((1 << 9) - 1)
    };
    (result >> 10) as i16
}

/// int16 tanh, bit-exact with TFLite Micro's int16 TANH
/// (`reference_integer_ops::Tanh`; C++ `qTanhInt16`), from
/// [`sigmoid_int16`]'s table through `tanh(x) = 2 sigmoid(2x) - 1`: input zero
/// point 0, output scale 2^-15 and zero point 0, `rescale` from
/// `calibration::build_tanh_int16_params`, with [`sigmoid_int16`]'s range.
///
/// ```
/// use tinymind::int16x8::{InputRescale, tanh_int16};
///
/// // Input scale 2^-11, TFLite Micro's exact form for TANH.
/// let rescale = InputRescale { multiplier: 6, shift: 0 };
/// assert_eq!(tanh_int16(0, rescale), 0);
/// assert_eq!(tanh_int16(-32768, rescale), -32767); // tanh(-16)
/// assert_eq!(tanh_int16(1, rescale), 16); // tanh(2^-11) = 2^-11
/// ```
pub fn tanh_int16(x: i16, rescale: InputRescale) -> i16 {
    let input = sigmoid_int16_input(x, rescale);
    let magnitude = input.unsigned_abs();
    let index = (magnitude >> 8) as usize;
    let table = &sigmoid_table::SIGMOID_INT16;
    // At most 0xFFFF << 8, so the signed forms below stay inside i32.
    let result = match (table.get(index), table.get(index + 1)) {
        (Some(&a), Some(&b)) => (u32::from(a) << 8)
            .wrapping_add((magnitude & 0xFF).wrapping_mul(u32::from(b).wrapping_sub(u32::from(a))))
            as i32,
        _ => 0xFFFF << 8,
    };
    let result = if input >= 0 {
        result.wrapping_sub(1 << 23).wrapping_add(1 << 7)
    } else {
        result.wrapping_neg().wrapping_add((1 << 23) + (1 << 7) - 1)
    };
    // An arithmetic shift: the floor (the negative branch can go below 0).
    (result >> 8) as i16
}

/// int16 softmax over a row, bit-exact with TFLite's int16 SOFTMAX
/// (`reference_ops::SoftmaxInt16`; C++ `QSoftmaxInt16`): int16 input with
/// zero point 0, int16 output on `[0, 1)` with scale 2^-15 and zero point 0.
/// For each element `d = x - max` is rescaled by (`input_multiplier`,
/// `input_shift`) so that -65535 maps to -10, looked up in TFLite's exp
/// table over `[-10, 0]`, and multiplied by the reciprocal of the row's sum
/// from TFLite's `1 / (1 + x)` table; both tables are constants of the
/// crate. `calibration::build_softmax` derives the two parameters.
/// [`forward_micro`](Self::forward_micro) is TFLite Micro's int16 SOFTMAX
/// instead (C++ `QSoftmaxInt16` with `QSoftmaxInt16MicroTables`), whose
/// reciprocal table, built in float, differs in two entries.
///
/// ```
/// use tinymind::int16x8::QSoftmax;
///
/// // Input scale 10 / 65535 (beta 1): multiplier 2^30 with shift -1 is 1.0.
/// let softmax = QSoftmax { input_multiplier: 1 << 30, input_shift: -1 };
/// let mut out = [0i16; 2];
/// softmax.forward(&[0, 0], &mut out);
/// assert_eq!(out, [16384, 16384]); // one half each
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QSoftmax {
    /// Q0.31 multiplier of `input_scale * beta / (10 / 65535)`, at least 0; a
    /// negative one counts as 0, which gives every value the same share.
    pub input_multiplier: i32,
    /// Its shift (positive divides; TFLite's `input_left_shift` is
    /// `-input_shift`).
    pub input_shift: i32,
}

impl QSoftmax {
    /// The softmax of one row of `N` values into `output`, `N` in
    /// `1..65536` (checked at compile time).
    pub fn forward<const N: usize>(&self, input: &[i16; N], output: &mut [i16; N]) {
        self.forward_with(input, output, &softmax_tables::RECIPROCAL);
    }

    /// The softmax of one row as TFLite Micro computes it (C++
    /// `QSoftmaxInt16<Rows, N, QSoftmaxInt16MicroTables>`): the same
    /// parameters and exp table as [`forward`](Self::forward), and TFLite
    /// Micro's reciprocal table, which it builds in float (entries 160 and
    /// 294 one step apart from TFLite's). The TFLite importer uses it for a
    /// 16x8 model, so that model matches TFLite Micro bit for bit.
    pub fn forward_micro<const N: usize>(&self, input: &[i16; N], output: &mut [i16; N]) {
        self.forward_with(input, output, &softmax_tables::RECIPROCAL_MICRO);
    }

    #[inline(always)]
    fn forward_with<const N: usize>(
        &self,
        input: &[i16; N],
        output: &mut [i16; N],
        reciprocal_table: &[i16; LUT_SIZE],
    ) {
        const { assert!(N > 0 && N < 65536, "a row of 1 to 65535 values") };
        let max = input.iter().copied().max().map_or(0, i32::from);
        let multiplier = self.input_multiplier.max(0);
        let mut sum = 0i32;
        for (e, &x) in output.iter_mut().zip(input) {
            let scaled =
                multiply_by_quantized_multiplier(i32::from(x) - max, multiplier, self.input_shift);
            // x - max <= 0, so scaled <= 0 and adding 32767 cannot overflow.
            let centred = scaled.saturating_add(32767).max(-32768);
            *e = apply_lut(centred as i16, &softmax_tables::EXP);
            sum = sum.wrapping_add(i32::from(*e));
        }
        // The row's maximum contributes the table's top entry, 32767, so the
        // sum is at least that and headroom_plus_one is at most 17.
        let headroom_plus_one = (sum as u32).leading_zeros().clamp(1, 30);
        let shifted =
            (((sum as u32) << (headroom_plus_one - 1)).wrapping_add(1 << 13) >> 14) as i32;
        let centred_sum = (shifted - ((1 << 15) + (1 << 16))).clamp(-32768, 32767);
        let reciprocal = i32::from(apply_lut(centred_sum as i16, reciprocal_table));
        let right_shift = 31 - headroom_plus_one;
        let round = 1i32 << (right_shift - 1);
        for y in output.iter_mut() {
            let v = (i32::from(*y) * reciprocal).wrapping_add(round) >> right_shift;
            *y = v.clamp(0, 32767) as i16;
        }
    }
}
