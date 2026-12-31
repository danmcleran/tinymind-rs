//! The number formats that training runs in.

#[cfg(doc)]
use super::sums::deltas_fit;
use crate::qformat::{QValue, QValueRoundUp, Scalar};

pub(crate) mod sealed {
    /// The arithmetic the passes need beyond [`Scalar`](crate::Scalar).
    /// Sealed: the crate implements it for the formats tinymind (C++)
    /// trains in.
    pub trait TrainArith: Copy {
        /// Whether the type is a float, which holds any sum: the limits below
        /// are then none.
        const FLOAT: bool;
        /// Fractional bits (0 for a float).
        const FRAC: u32;
        /// The largest raw value (0 for a float).
        const LARGEST: u64;
        /// What a sum of deltas times inputs is formed in: `i64` for a Q
        /// format, the type itself for a float.
        type Wide: Copy;
        /// An empty sum.
        const EMPTY: Self::Wide;

        /// `self * n` (C++ `ValueType * int`).
        fn mul_int(self, n: i32) -> Self;
        /// The magnitude in LSBs (0 for a float).
        fn magnitude(self) -> u32;
        /// `self + rhs`, limited to the format.
        fn limited_add(self, rhs: Self) -> Self;
        /// `sum + self * n`. 2^24 of them with `|n| <= 255` fit (`step_limit`
        /// checks the count).
        fn add_to(self, n: i32, sum: Self::Wide) -> Self::Wide;
        /// `sum + self * weight_scale * weight`: the product with the scale is
        /// rounded as `*` rounds it and may leave the format, but goes no
        /// further than `most` LSBs (C++ `QTrainWide::tap`). As many of them as
        /// `most` was made for (`tap_limit`) fit, with one more value.
        fn add_tap(self, weight_scale: Self, weight: i8, most: i64, sum: Self::Wide) -> Self::Wide;
        /// The sum, limited to the format.
        fn limited(sum: Self::Wide) -> Self;
        /// The integer nearest `self * rhs`, ties away from zero (C++
        /// `QTrainValue::roundProduct`).
        fn round_product(self, rhs: Self) -> i64;
    }
}

/// A value type deltas can be held in: `f32`, `f64`, [`QValue`] or
/// [`QValueRoundUp`] in `i16` or `i32` storage (C++ the `ValueType` of
/// `qtrain.hpp`). Sealed.
pub trait TrainValue: Scalar + sealed::TrainArith {}

/// Clamps a float to `+-2^30` and rounds it to nearest, ties away from zero,
/// as the C++ `QTrainValue<float>::round` does (its conversion is to
/// `int32_t`). NaN gives 0.
macro_rules! impl_train_float {
    ($t:ty) => {
        impl sealed::TrainArith for $t {
            const FLOAT: bool = true;
            const FRAC: u32 = 0;
            const LARGEST: u64 = 0;
            type Wide = $t;
            const EMPTY: $t = 0.0;

            fn mul_int(self, n: i32) -> Self {
                self * n as $t
            }

            fn magnitude(self) -> u32 {
                0
            }

            fn limited_add(self, rhs: Self) -> Self {
                self + rhs
            }

            fn add_to(self, n: i32, sum: $t) -> $t {
                sum + self * n as $t
            }

            fn add_tap(self, weight_scale: Self, weight: i8, _most: i64, sum: $t) -> $t {
                sum + self * weight_scale * <$t>::from(weight)
            }

            fn limited(sum: $t) -> Self {
                sum
            }

            fn round_product(self, rhs: Self) -> i64 {
                let value = self * rhs;
                let limit: $t = 1_073_741_824.0;
                if value >= limit {
                    return 1 << 30;
                }
                if value <= -limit {
                    return -(1 << 30);
                }
                // Not 0.5, since the sum is itself rounded: see
                // `round_float_to_int` in `bridge.rs`.
                let below_half = 0.5 - <$t>::EPSILON / 4.0;
                if value >= 0.0 {
                    i64::from((value + below_half) as i32)
                } else {
                    -i64::from((below_half - value) as i32)
                }
            }
        }

        impl TrainValue for $t {}
    };
}

impl_train_float!(f32);
impl_train_float!(f64);

/// The product of the raw words in `i64`, rounded to an integer: shifted by
/// twice the fractional bits, ties away from zero. A step in a parameter's
/// integer units can exceed the format's range (a bias's units are a tiny
/// real scale), so the product is never stored as a Q value.
macro_rules! impl_train_q {
    ($name:ident, $s:ty) => {
        impl<const FRAC: u32> sealed::TrainArith for $name<$s, FRAC> {
            const FLOAT: bool = false;
            const FRAC: u32 = FRAC;
            const LARGEST: u64 = <$s>::MAX as u64;
            type Wide = i64;
            const EMPTY: i64 = 0;

            fn mul_int(self, n: i32) -> Self {
                $name::<$s, FRAC>::mul_int(self, n)
            }

            fn magnitude(self) -> u32 {
                i32::from(self.raw()).unsigned_abs()
            }

            fn limited_add(self, rhs: Self) -> Self {
                Self::limited(i64::from(self.raw()) + i64::from(rhs.raw()))
            }

            fn add_to(self, n: i32, sum: i64) -> i64 {
                sum.wrapping_add(i64::from(self.raw()) * i64::from(n))
            }

            fn add_tap(self, weight_scale: Self, weight: i8, most: i64, sum: i64) -> i64 {
                // Not `clamp`, which panics on a negative `most`.
                let scaled = self.product_rounded(weight_scale).min(most).max(-most);
                sum.wrapping_add(scaled.wrapping_mul(i64::from(weight)))
            }

            fn limited(sum: i64) -> Self {
                $name::<$s, FRAC>::from_raw(
                    sum.clamp(i64::from(<$s>::MIN), i64::from(<$s>::MAX)) as $s
                )
            }

            fn round_product(self, rhs: Self) -> i64 {
                let product = i64::from(self.raw()) * i64::from(rhs.raw());
                let shift = 2 * FRAC;
                let half = 1i64 << (shift - 1);
                if product >= 0 {
                    (product + half) >> shift
                } else {
                    -((half - product) >> shift)
                }
            }
        }

        impl<const FRAC: u32> TrainValue for $name<$s, FRAC> {}
    };
}

impl_train_q!(QValue, i32);
impl_train_q!(QValue, i16);
impl_train_q!(QValueRoundUp, i32);
impl_train_q!(QValueRoundUp, i16);

/// `sum + scaled * weight` in the value type itself: for a float, and for a Q
/// format where [`deltas_fit`] holds (C++ `QTrainDirect::addTap`).
#[inline(always)]
pub(crate) fn add_scaled<V: TrainValue>(sum: V, scaled: V, weight: i8) -> V {
    sum + sealed::TrainArith::mul_int(scaled, i32::from(weight))
}
