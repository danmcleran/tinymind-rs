//! The reconstruction error of an autoencoder.

use crate::int8::features::isqrt32;

mod sealed {
    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
}

/// The values a [`QReconstructionError`] compares: `i8`, or `i16` for a 16x8 model. Sealed.
#[doc(alias = "ReconstructionTraits")]
pub trait ReconstructionValue: Copy + sealed::Sealed {
    /// The left shift that takes a mean of squared differences to one whose
    /// root is the score.
    #[doc(hidden)]
    const SCORE_SHIFT: u32;
    /// How many squared differences always add up within a `u64`.
    #[doc(hidden)]
    const SAFE_COUNT: u64;
    /// The values this type holds, for an error message.
    #[doc(hidden)]
    const HOLDS: &'static str;
    /// `value`, if this type holds it.
    #[doc(hidden)]
    fn from_i32(value: i32) -> Option<Self>;
    /// The squared difference of one input and one output value.
    #[doc(hidden)]
    fn squared_difference(self, output: Self, model: &QReconstructionError<Self>) -> u64;
}

impl ReconstructionValue for i8 {
    /// From a mean in Q8 to one in Q16, whose root is in Q8.
    const SCORE_SHIFT: u32 = 8;
    const SAFE_COUNT: u64 = 1 << 33;
    const HOLDS: &'static str = "from -128 to 127";

    fn from_i32(value: i32) -> Option<Self> {
        Self::try_from(value).ok()
    }

    /// Kept to 1/16 of an output step, at most 255 * 8 * 16 + 255 * 16 =
    /// 36,720, so its square fits 32 bits. The product is at most 255 * 2^23
    /// ([`QReconstructionError::squared_error`] holds the multiplier in its
    /// range), and 2^15 more for the rounding still fits `i32`.
    #[inline(always)]
    fn squared_difference(self, output: i8, model: &QReconstructionError<i8>) -> u64 {
        let x = i32::from(self) - i32::from(model.input_zero_point);
        let y = (i32::from(output) - i32::from(model.output_zero_point)) * 16;
        let e = (x.wrapping_mul(model.multiplier).wrapping_add(1 << 15) >> 16) - y;
        u64::from((e * e) as u32)
    }
}

impl ReconstructionValue for i16 {
    const SCORE_SHIFT: u32 = 0;
    const SAFE_COUNT: u64 = 1 << 25;
    const HOLDS: &'static str = "from -32768 to 32767";

    fn from_i32(value: i32) -> Option<Self> {
        Self::try_from(value).ok()
    }

    /// In whole output steps, at most 65,535 * 9, so a square is below 2^39
    /// and the product needs 64 bits.
    #[inline(always)]
    fn squared_difference(self, output: i16, model: &QReconstructionError<i16>) -> u64 {
        let x = i64::from(i32::from(self) - i32::from(model.input_zero_point));
        let y = i32::from(output) - i32::from(model.output_zero_point);
        let e = ((x * i64::from(model.multiplier) + (1 << 19)) >> 20) as i32 - y;
        (i64::from(e) * i64::from(e)) as u64
    }
}

/// Reconstruction error of an autoencoder. A network trained to copy normal data through a
/// narrow layer copies an anomaly badly, so the distance between its input and its output
/// is an anomaly score:
///
/// ```text
/// score = floor(sqrt(mean over i of e_i^2))
/// e_i   = (input_scale / output_scale) (x_i - zx) - (y_i - zy)
/// ```
///
/// the root mean squared error in steps of the output's grid: in 1/256 of a
/// step for `T = i8`, in whole steps for `T = i16`, and 65,535 when it is
/// larger. The input and the output are quantized on different grids, so the
/// raw values cannot be subtracted: `multiplier` brings the input onto the
/// output's grid first.
///
/// The score is a monotone function of the mean squared error, so it ranks
/// samples as the mean squared error does, up to rounding. It fits
/// [`QScoreHistogram`](crate::int8::uncertainty::QScoreHistogram), after a right
/// shift that leaves as many bins as the device can hold, and
/// [`QAbstentionGate`](crate::int8::uncertainty::QAbstentionGate).
///
/// [`calibration::build_reconstruction_error`](crate::int8::calibration::build_reconstruction_error)
/// makes one from the two grids, and the importers write it into the
/// generated module with `reconstruction=True`.
///
/// ```
/// use tinymind::int8::QReconstructionError;
///
/// // The input's step is twice the output's: the multiplier is 2 in Q20.
/// let model = QReconstructionError { multiplier: 2 << 20, input_zero_point: -10i8, output_zero_point: 7 };
/// let input = [-10, 0, -30]; // 0, 20 and -40 output steps
/// assert_eq!(model.score(&input, &[7, 27, -33]), 0); // a perfect copy
/// assert_eq!(model.score(&input, &[10, 30, -36]), 3 * 256); // off by 3 steps
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QReconstructionError<T: ReconstructionValue = i8> {
    /// `round(2^20 input_scale / output_scale)`, in `[1, 2^23]`; a value
    /// outside counts as the nearer end.
    pub multiplier: i32,
    /// The input grid's zero point.
    pub input_zero_point: T,
    /// The output grid's zero point.
    pub output_zero_point: T,
}

impl<T: ReconstructionValue> QReconstructionError<T> {
    /// The sum of `e_i^2` over the values of `input` and `output`, in 1/256
    /// of a squared output step (`i8`) or squared output steps (`i16`). If
    /// the slices differ in length, the longer one's extra values are
    /// ignored. `u64::MAX` if the sum does not fit, which only a slice of more
    /// than 2^25 `i16` or 2^33 `i8` values can reach.
    pub fn squared_error(&self, input: &[T], output: &[T]) -> u64 {
        self.add_squared_error(0, input, output)
    }

    /// `total` plus the [`squared_error`](Self::squared_error) of `input` and
    /// `output`, or `u64::MAX` if that does not fit.
    ///
    /// To score a clip of several windows by its mean squared error, start
    /// from 0, pass each window's total on to the next call, and the last one
    /// with the number of values to [`score_total`](Self::score_total). A total
    /// of `u64::MAX` scores 65535, so a clip has no length limit.
    ///
    /// ```
    /// use tinymind::int8::QReconstructionError;
    ///
    /// type Error = QReconstructionError<i8>;
    /// let model = Error { multiplier: 1 << 20, input_zero_point: 0, output_zero_point: 0 };
    /// let windows = [([1, 2], [4, 2]), ([5, 0], [5, 3])]; // off by 3, 0, 0 and 3
    /// let mut total = 0;
    /// for (input, output) in &windows {
    ///     total = model.add_squared_error(total, input, output);
    /// }
    /// assert_eq!(Error::score_total(total, 4), 543); // the root of 18 / 4, in 1/256
    /// ```
    pub fn add_squared_error(&self, total: u64, input: &[T], output: &[T]) -> u64 {
        // One comparison per call instead of one per value. With a 32-bit
        // `usize` it is always true for `i8`, and the other path is not built.
        let safe = T::SAFE_COUNT.min(usize::MAX as u64) as usize;
        if input.len().min(output.len()) <= safe {
            total.saturating_add(self.sum_of_squares(input, output))
        } else {
            self.add_squared_error_in_blocks(total, input, output, safe)
        }
    }

    /// [`add_squared_error`](Self::add_squared_error) of any number of values,
    /// checking the total after every `block` of them (at most
    /// `T::SAFE_COUNT`).
    #[inline(never)]
    pub(super) fn add_squared_error_in_blocks(
        &self,
        total: u64,
        input: &[T],
        output: &[T],
        block: usize,
    ) -> u64 {
        let block = block.max(1);
        let blocks = input.chunks(block).zip(output.chunks(block));
        blocks.fold(total, |total, (x, y)| {
            total.saturating_add(self.sum_of_squares(x, y))
        })
    }

    /// The sum of `e_i^2` of at most `T::SAFE_COUNT` values.
    fn sum_of_squares(&self, input: &[T], output: &[T]) -> u64 {
        let model = Self {
            multiplier: self.multiplier.clamp(1, 1 << 23),
            ..*self
        };
        let pairs = input.iter().zip(output);
        pairs.fold(0, |sum: u64, (&x, &y)| {
            sum.wrapping_add(x.squared_difference(y, &model))
        })
    }

    /// [`score_total`](Self::score_total) for up to `u32::MAX` values.
    pub fn score_sum(sum: u64, count: u32) -> u16 {
        Self::score_total(sum, u64::from(count))
    }

    /// The score of `count` values whose
    /// [`add_squared_error`](Self::add_squared_error) adds up to `total` (C++
    /// `score(sum, count)`); 0 when `count` is 0.
    #[inline]
    pub fn score_total(total: u64, count: u64) -> u16 {
        let (mut sum, mut count) = (total, count);
        if count > u64::from(u32::MAX) {
            if sum == u64::MAX {
                return u16::MAX;
            }
            // Halving both until the count fits 32 bits keeps their quotient.
            let halvings = 32 - count.leading_zeros();
            sum >>= halvings;
            count >>= halvings;
        }
        if sum >= count << (32 - T::SCORE_SHIFT) {
            return if count == 0 { 0 } else { u16::MAX };
        }
        // The mean is below 2^32, so its root fits 16 bits.
        let mean = (sum << T::SCORE_SHIFT).checked_div(count);
        isqrt32(mean.unwrap_or(0) as u32).0 as u16
    }

    /// The score of one input and the output the network gave for it (see the
    /// type's documentation); 0 for empty slices.
    pub fn score(&self, input: &[T], output: &[T]) -> u16 {
        let count = input.len().min(output.len()) as u64;
        Self::score_total(self.squared_error(input, output), count)
    }
}
