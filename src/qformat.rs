//! Signed fixed-point Q-format arithmetic, ported from tinymind (C++) `cpp/qformat.hpp`.
//!
//! | Type | What it does |
//! |---|---|
//! | [`QValue`] | The default: products are rounded down, and results that do not fit wrap (C++ `TruncatePolicy`, `WrapPolicy`) |
//! | [`Q16_16`], [`Q8_8`] | `QValue<i32, 16>` and `QValue<i16, 8>`, the usual formats |
//! | [`QValueRoundUp`] | Products are rounded to nearest, ties up (C++ `RoundUpPolicy`). Most of tinymind (C++)'s recurrent examples and its generated fixed-point training code use it |
//! | [`Saturating`] | Wraps either of them: results that do not fit are held at the format's limits (C++ `MinMaxSaturatePolicy`) |
//!
//! Two traits name them in generic code:
//!
//! - [`Scalar`] is the value type of every network: these formats, `f32` and `f64`.
//!   ([`Fixed`] is its deprecated name, up to 0.1.5.)
//! - [`QFormat`] is any of these formats, for the functions of
//!   [`int8::bridge`](crate::int8::bridge).
//!
//! The C++ picks the storage type from the number of bits. Stable Rust cannot compute a
//! type that way, so the storage type is a parameter here: `QValue<i32, 16>` is Q16.16.
//! Products and quotients use the wider type that the C++ uses (`i64` for `i32`, `i32`
//! for `i16`).

use core::fmt;
use core::ops::{Add, AddAssign, Div, Mul, Sub};

mod display;

/// A signed fixed-point value stored in `S` (`i16` or `i32`) with `FRAC`
/// fractional bits.
///
/// The derived `PartialOrd`/`Ord` compare the raw integer, which is exactly what
/// the C++ comparison operators do (they compare `getValue()`).
///
/// `FRAC` must be at least 1 and less than the storage width; anything else is a
/// compile-time error wherever the format's arithmetic is used:
///
/// ```compile_fail
/// // 40 fractional bits do not fit in i32 storage.
/// let x = tinymind::QValue::<i32, 40>::default();
/// let _ = x.to_f64();
/// ```
///
/// A format without an integer bit besides the sign, such as Q1.15
/// (`QValue<i16, 15>`), holds values from -1.0 to just below 1.0. It works for
/// arithmetic, but not where a 1.0 is needed, as for the bias of a network or
/// the limit of a learning rate:
///
/// ```compile_fail
/// let one = tinymind::QValue::<i16, 15>::ONE;
/// ```
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QValue<S, const FRAC: u32>(S);

/// [`QValue`] with tinymind (C++)'s `RoundUpPolicy`: the product of `*` is
/// rounded to nearest, ties up (toward positive infinity), instead of
/// floored. Every other operation, constant and conversion is the
/// [`QValue`] one.
///
/// C++ `QValue<FixedBits, FractionalBits, true, RoundUpPolicy>`. The
/// training code tinymind (C++) generates for fixed-point deltas uses
/// Q12.20 in this form (`QValueRoundUp<i32, 20>`), see
/// [`int8::train`](crate::int8::train).
///
/// ```
/// use tinymind::{QValue, QValueRoundUp};
///
/// // 3 LSBs x 0.5 is 1.5 LSBs: rounded up to 2, floored to 1.
/// let a = QValueRoundUp::<i32, 20>::from_raw(3);
/// let half = QValueRoundUp::<i32, 20>::from_raw(1 << 19);
/// assert_eq!((a * half).raw(), 2);
/// assert_eq!((QValue::<i32, 20>::from_raw(3) * QValue::<i32, 20>::from_raw(1 << 19)).raw(), 1);
/// ```
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QValueRoundUp<S, const FRAC: u32>(S);

/// A Q format with tinymind (C++)'s `MinMaxSaturatePolicy`: addition,
/// subtraction, multiplication, division, [`mul_int`](Saturating::mul_int),
/// [`div_int`](Saturating::div_int) and the SGD products clamp a result that
/// does not fit to the storage type's minimum or maximum instead of wrapping
/// it. The inner value is the public field, as in [`core::num::Saturating`].
///
/// C++ `QValue<FixedBits, FractionalBits, true, RoundingPolicy,
/// MinMaxSaturatePolicy>` is `Saturating<QValue<S, FRAC>>` for
/// `TruncatePolicy` and `Saturating<QValueRoundUp<S, FRAC>>` for
/// `RoundUpPolicy`. As in the C++, a product is clamped to the bounds scaled
/// by `2^FRAC` before it is rounded, a quotient after it is truncated, and a
/// quotient by zero is the bound for the dividend's sign (0 for 0 / 0), as
/// under wrapping. Construction (`from_int`, `from_raw`), comparisons,
/// [`Sqrt`] and the constants are the inner format's: the C++ policy does not
/// take part in them either.
///
/// It implements [`Scalar`], so every network runs in it if the format can
/// represent 1.0 (not Q1.15 or Q1.31), and
/// [`Tanh`](crate::Tanh) and [`Sigmoid`](crate::Sigmoid) are implemented for
/// `Saturating<Q16_16>` and `Saturating<Q8_8>` (the lookup's interpolation
/// runs in saturating arithmetic, as the C++'s does).
///
/// ```
/// use tinymind::{Q8_8, Saturating};
///
/// // 100.0 * 2.0 does not fit Q8.8: it clamps to the largest value,
/// // where plain Q8.8 wraps to -56.0.
/// let x = Saturating(Q8_8::from_int(100)) * Saturating(Q8_8::from_int(2));
/// assert_eq!(x.0.raw(), i16::MAX);
/// assert_eq!(Q8_8::from_int(100) * Q8_8::from_int(2), Q8_8::from_int(-56));
///
/// // Sums clamp too, toward the bound the addend moves to.
/// let low = Saturating(Q8_8::from_int(-120)) - Saturating(Q8_8::from_int(20));
/// assert_eq!(low.0.raw(), i16::MIN);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Saturating<Q>(pub Q);

/// Q16.16: 16 integer bits (including sign), 16 fractional bits, `i32` storage.
pub type Q16_16 = QValue<i32, 16>;

/// Q8.8: 8 integer bits (including sign), 8 fractional bits, `i16` storage.
pub type Q8_8 = QValue<i16, 8>;

/// Prints the value, not the stored integer: `Q8_8::from_raw(384)` prints `1.5`.
///
/// Every digit is printed, or as many as a precision asks for (31 at most), rounded as an
/// `f64` is. This uses integers alone: on a Cortex-M it takes 2 to 3 KB of flash, less than
/// 1 KB more than printing an `i32`, where printing an `f64` takes 16 to 18 KB.
///
/// ```
/// use tinymind::Q8_8;
///
/// let x = Q8_8::from_f64(0.1); // the nearest value: 26 / 256
/// assert_eq!(format!("{x} {x:.3} {}", x.raw()), "0.1015625 0.102 26");
/// ```
impl<S: Copy + Into<i64>, const FRAC: u32> fmt::Display for QValue<S, FRAC> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display::fmt_value(self.0.into(), FRAC, f)
    }
}

/// `QValue(1.5)`.
impl<S: Copy + Into<i64>, const FRAC: u32> fmt::Debug for QValue<S, FRAC> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "QValue({self})")
    }
}

/// Prints the value, as [`QValue`] does.
impl<S: Copy + Into<i64>, const FRAC: u32> fmt::Display for QValueRoundUp<S, FRAC> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display::fmt_value(self.0.into(), FRAC, f)
    }
}

/// `QValueRoundUp(1.5)`.
impl<S: Copy + Into<i64>, const FRAC: u32> fmt::Debug for QValueRoundUp<S, FRAC> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "QValueRoundUp({self})")
    }
}

/// Prints the inner value.
impl<Q: fmt::Display> fmt::Display for Saturating<Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// A network's value type: the arithmetic a network needs from the numbers it
/// computes with. This is the Rust counterpart of the implicit "ValueType
/// concept" that the C++ templates rely on: in C++ a missing operator is a
/// template instantiation error, here it is a trait-bound error at the call
/// site.
///
/// Implemented for the [`QValue`] formats and for `f32` and `f64`: the networks
/// run in fixed point or in floating point, as tinymind (C++)'s do when
/// instantiated with a Q format, `float` or `double`. Called `Fixed` up to
/// 0.1.5; that name remains as a deprecated alias ([`Fixed`]). Sealed: only this crate
/// implements it.
pub trait Scalar:
    sealed::Sealed
    + Copy
    + Default
    + PartialOrd
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    /// 0.0
    const ZERO: Self;
    /// 1.0. Using it does not compile in a Q format that cannot represent 1.0
    /// (Q1.15, Q1.31).
    const ONE: Self;
    /// The value nearest to `x`: ties go away from zero in the Q formats, to even in
    /// `f32`. The Q formats give their nearest end for an `x` outside their range, and 0
    /// for a NaN.
    ///
    /// ```
    /// use tinymind::{Q8_8, Saturating, Scalar};
    ///
    /// fn mean<V: Scalar>(values: &[V; 2]) -> f64 {
    ///     (values[0].to_f64() + values[1].to_f64()) / 2.0
    /// }
    /// assert_eq!(mean(&[f32::from_f64(1.0), f32::from_f64(2.0)]), 1.5);
    /// assert_eq!(mean(&[Q8_8::from_f64(1.0), Q8_8::from_f64(2.0)]), 1.5);
    /// assert_eq!(Saturating::<Q8_8>::from_f64(-0.5).to_f64(), -0.5);
    /// ```
    fn from_f64(x: f64) -> Self;
    /// The value as an `f64`, which holds every one exactly.
    fn to_f64(self) -> f64;
    /// `2^-n`. For `n = 0` in a Q format that cannot represent 1.0, the largest value.
    fn pow2_neg(n: u32) -> Self;
    /// Divide by a whole number (C++ `operator/=(int)`).
    fn div_int(self, n: i32) -> Self;
    /// `self * rhs` rounded toward zero (C++ `multiplyRoundTowardZero`), used
    /// for SGD's momentum and acceleration terms so that a delta weight no
    /// gradient refreshes decays to exactly 0. The default is `self * rhs`,
    /// right for floating point; the Q formats round their product toward
    /// zero instead of flooring it.
    fn mul_round_toward_zero(self, rhs: Self) -> Self {
        self * rhs
    }
    /// `self * rhs` rounded to nearest, ties away from zero (C++
    /// `multiplyRoundNearest`), used for SGD's step `learning rate *
    /// gradient`, so that steps smaller than the format's resolution do not
    /// all drift one way. The default is `self * rhs`, right for floating
    /// point; the Q formats round their product to nearest instead of
    /// flooring it.
    fn mul_round_nearest(self, rhs: Self) -> Self {
        self * rhs
    }

    // What `head::PrototypeHead` computes with. Two values of a Q format can be
    // further apart than the format can express, and a sum of squares leaves a
    // narrow format much sooner, so the Q formats take differences as unsigned
    // magnitudes and add distances up in the `u64` of a `(u64, Self)`, whose
    // other half stays 0. The defaults, for floating point, use the type's own
    // operators and leave the `u64` at 0. Comparing two such sums with `<`
    // compares the half in use. Hidden: not part of the documented API.

    /// `sum_i (a[i] - b[i])^2`.
    #[doc(hidden)]
    fn squared_distance_sum<const N: usize>(a: &[Self; N], b: &[Self; N]) -> (u64, Self) {
        let mut sum = Self::ZERO;
        for (&x, &y) in a.iter().zip(b) {
            let difference = x - y;
            sum += difference * difference;
        }
        (0, sum)
    }
    /// `sum_i |a[i] - b[i]|`.
    #[doc(hidden)]
    fn absolute_distance_sum<const N: usize>(a: &[Self; N], b: &[Self; N]) -> (u64, Self) {
        let mut sum = Self::ZERO;
        for (&x, &y) in a.iter().zip(b) {
            let difference = x - y;
            sum += if difference < Self::ZERO {
                Self::ZERO - difference
            } else {
                difference
            };
        }
        (0, sum)
    }
    /// The sum as a value: the format's largest one if it does not fit.
    #[doc(hidden)]
    fn from_distance_sum(sum: (u64, Self)) -> Self {
        sum.1
    }
    /// `self + (to - self) / count`, the quotient truncated toward zero.
    #[doc(hidden)]
    fn move_toward(self, to: Self, count: u16) -> Self {
        self + (to - self).div_int(i32::from(count))
    }
    /// `sum_i (targets[i] - outputs[i])^2 / N`, truncated; the format's
    /// largest value if it does not fit (C++ `MeanSquaredErrorCalculator`).
    #[doc(hidden)]
    fn mean_squared_error<const N: usize>(targets: &[Self; N], outputs: &[Self; N]) -> Self {
        let mut error = Self::ZERO;
        for (&target, &output) in targets.iter().zip(outputs) {
            let delta = target - output;
            error += delta * delta;
        }
        if N > 1 {
            error = error.div_int(N as i32);
        }
        error
    }
    /// `self - rhs`, or the nearest value the format has if that does not fit
    /// (C++ `LimitedDifference`). For an error that training follows: wrapped,
    /// it has the wrong sign, and the weights move away from the target.
    #[doc(hidden)]
    fn limited_difference(self, rhs: Self) -> Self {
        self - rhs
    }

    // Every weighted sum of the networks and of `head::DenseHead`, and the
    // products and sums of a training step (C++ `ExactSum`, `LimitedProduct`,
    // `LimitedAddition`, `MomentumStep`, `LimitedStep`).

    /// A sum of products of two values. In a Q format it is exact: no product is
    /// rounded and no partial sum can overflow. Only the finished sum is rounded,
    /// to nearest, and limited to the format.
    #[doc(hidden)]
    type Sum: ExactSum<Self>;
    /// The sum of nothing.
    #[doc(hidden)]
    const EMPTY_SUM: Self::Sum = <Self::Sum as ExactSum<Self>>::ZERO;

    /// `self * rhs` rounded to nearest, or the nearest value the format has.
    #[doc(hidden)]
    fn nearest_product(self, rhs: Self) -> Self {
        self * rhs
    }
    /// `self + rhs`, or the nearest value the format has.
    #[doc(hidden)]
    fn limited_sum(self, rhs: Self) -> Self {
        self + rhs
    }
    /// `rate * gradient + momentum * current + acceleration * previous`, the
    /// change of a weight. In a Q format the first product rounds to nearest, the
    /// other two toward zero, so that they die out, and the sum is limited to the
    /// format.
    #[doc(hidden)]
    fn momentum_step(
        (rate, momentum, acceleration): (Self, Self, Self),
        gradient: Self,
        current: Self,
        previous: Self,
    ) -> Self {
        rate * gradient + momentum * current + acceleration * previous
    }
    /// `self * rhs`, rounded as `*` rounds it, or the nearest value the format has.
    #[doc(hidden)]
    fn limited_product(self, rhs: Self) -> Self {
        self * rhs
    }
    /// `self + rate * gradient`, the product rounded as
    /// [`mul_round_nearest`](Self::mul_round_nearest) rounds it, or the
    /// nearest value the format has.
    #[doc(hidden)]
    fn limited_step(self, rate: Self, gradient: Self) -> Self {
        self + rate.mul_round_nearest(gradient)
    }

    // The steps of the adaptive optimizers, weight decay and Q-learning (C++
    // `RoundedOnce`). The Q formats form each at full width, round it to
    // nearest once, ties away from zero, and give the nearest value the format
    // has. With `*` alone, every product of a step is floored: a small negative
    // one becomes a whole -1 LSB, a small positive one 0.

    /// `self * b * c`.
    #[doc(hidden)]
    fn product_of_three(self, b: Self, c: Self) -> Self {
        self * b * c
    }
    /// `self * b / divisor`. In a Q format a divisor of 0 or less gives the end
    /// of the format that a very small positive one would.
    #[doc(hidden)]
    fn product_over(self, b: Self, divisor: Self) -> Self {
        self * b / divisor
    }
    /// `self + a * b`.
    #[doc(hidden)]
    fn plus_product(self, a: Self, b: Self) -> Self {
        self + a * b
    }
    /// `self + rate * (to - self)` for a rate from 0 to 1; a Q format takes one
    /// outside that range as its nearer end.
    #[doc(hidden)]
    fn blend(self, to: Self, rate: Self) -> Self {
        (Self::ONE - rate) * self + rate * to
    }
}

/// The name of [`Scalar`] up to 0.1.5, kept so that bounds written `V: Fixed`
/// still compile. Every [`Scalar`] is a `Fixed`; implement [`Scalar`] instead.
/// `Fixed` has no items of its own, so paths that name them through it
/// (`<V as Fixed>::ONE`, `Fixed::div_int(..)`) must name [`Scalar`].
///
/// ```
/// # #![allow(deprecated)]
/// use tinymind::{Fixed, Q16_16};
///
/// // Code written against 0.1.5 keeps compiling (with a deprecation warning).
/// fn one<V: Fixed>() -> V {
///     V::ONE
/// }
/// assert_eq!(one::<Q16_16>(), Q16_16::ONE);
/// assert_eq!(one::<f64>(), 1.0);
/// ```
#[deprecated(
    since = "0.2.0",
    note = "renamed to `Scalar`, which covers f32 and f64 as well as the Q formats"
)]
pub trait Fixed: Scalar {}

#[allow(deprecated)]
impl<T: Scalar> Fixed for T {}

/// `f32` and `f64` as network value types. `pow2_neg` builds the power of two
/// exactly; `div_int` divides by the integer converted to the float type, as
/// the C++ `value /= n` does.
macro_rules! impl_fixed_float {
    ($t:ty) => {
        impl sealed::Sealed for $t {}

        impl Scalar for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            type Sum = $t;

            fn from_f64(x: f64) -> Self {
                x as $t
            }

            fn to_f64(self) -> f64 {
                self.into()
            }

            fn pow2_neg(n: u32) -> Self {
                let mut x: $t = 1.0;
                for _ in 0..n.min(1100) {
                    x *= 0.5;
                }
                x
            }

            fn div_int(self, n: i32) -> Self {
                self / (n as $t)
            }
        }
    };
}

impl_fixed_float!(f32);
impl_fixed_float!(f64);

/// Square root of a non-negative value: integer Newton iteration on `raw << FRAC` in the
/// wide type, which gives the floor of the exact root in raw units. Zero and negative
/// values give zero. The Adam and RMSprop optimizers use it.
#[doc(alias = "SquareRootApproximation")]
pub trait Sqrt {
    /// `floor(sqrt(self))` in this format; 0 for `self <= 0`.
    fn sqrt(self) -> Self;
}

/// Generates everything that depends on the storage type: `$s` is the storage,
/// `$wide` the C++ `MultiplicationResultFullWidthValueType` /
/// `DivisionResultFullWidthValueType` for it (twice the width), `$uwide` its
/// unsigned counterpart.
macro_rules! impl_qvalue {
    ($name:ident, $round_up:literal, $s:ty, $wide:ty, $uwide:ty, $sum:ty) => {
        impl<const FRAC: u32> $name<$s, FRAC> {
            /// Compile-time format check, evaluated once per instantiated format.
            /// The C++ library does the same job with `static_assert`. Every method
            /// whose arithmetic depends on `FRAC` evaluates it, so an invalid format
            /// such as `QValue<i32, 40>` fails to compile wherever it is used, even
            /// when the value came from `Default`.
            const FORMAT_OK: () = assert!(
                FRAC >= 1 && FRAC < <$s>::BITS,
                "QValue needs at least 1 fractional bit and fewer than the storage width"
            );

            /// Number of fractional bits (`FRAC`).
            pub const FRACTIONAL_BITS: u32 = FRAC;
            /// Number of integer bits, including the sign bit (storage width - `FRAC`).
            pub const FIXED_BITS: u32 = <$s>::BITS - FRAC;
            /// 0.0
            pub const ZERO: Self = Self::from_raw(0);
            /// 1.0. Using it does not compile when `FRAC` is one less than the
            /// storage width (Q1.15, Q1.31): there are no integer bits besides
            /// the sign, and the bit pattern of 1.0 is -1.0. The networks, the
            /// optimizers and [`QLearner`](crate::qlearn::QLearner) use it, so
            /// they do not compile in such a format either (C++
            /// `Constants<ValueType>::one()`).
            pub const ONE: Self = {
                assert!(
                    FRAC + 1 < <$s>::BITS,
                    "this Q format cannot represent 1: it needs an integer bit besides the sign"
                );
                Self::from_int(1)
            };

            /// Build from raw LSBs (C++ `QValue(FullWidthFieldType)` / `setValue(raw)`).
            pub const fn from_raw(raw: $s) -> Self {
                let () = Self::FORMAT_OK;
                Self(raw)
            }

            /// Build from a whole number (C++ `QValue(fixedPart, 0)`). The fixed part
            /// is truncated to `FIXED_BITS`, as the C++ `fromParts` does, which is the
            /// same as shifting left and letting the high bits fall off: in Q8.8, 200
            /// becomes -56.
            pub const fn from_int(n: i32) -> Self {
                let () = Self::FORMAT_OK;
                Self(((n as u32) << FRAC) as $s)
            }

            /// `2^-n`, used for tinymind (C++)'s default learning/momentum/acceleration rates.
            ///
            /// For `n > FRAC`, `2^-n` is below the format's resolution and the result
            /// is [`ZERO`](Self::ZERO): the value truncated to the format, as
            /// TruncatePolicy rounds every other result. `pow2_neg(0)` is 1.0, or
            /// the largest value in a format that cannot represent 1.0 (Q1.15, Q1.31).
            pub const fn pow2_neg(n: u32) -> Self {
                if n > FRAC {
                    return Self::from_raw(0);
                }
                if n == 0 && FRAC + 1 == <$s>::BITS {
                    return Self::from_raw(<$s>::MAX);
                }
                Self::from_raw((1 as $s) << (FRAC - n))
            }

            /// Raw LSBs.
            #[doc(alias = "getValue")]
            pub const fn raw(self) -> $s {
                self.0
            }

            /// Real-number view, computed as the C++ example does: `raw / 2^FRAC` in `f64`.
            pub fn to_f64(self) -> f64 {
                let () = Self::FORMAT_OK;
                f64::from(self.0) / f64::from(1u32 << FRAC)
            }

            /// The value of this format nearest to `x`, ties away from zero. Input outside
            /// the format's range saturates, and a NaN gives 0.
            ///
            /// ```
            /// use tinymind::Q8_8;
            ///
            /// assert_eq!(Q8_8::from_f64(0.1).raw(), 26); // 25.6 / 256
            /// assert_eq!(Q8_8::from_f64_trunc(0.1).raw(), 25);
            /// ```
            pub fn from_f64(x: f64) -> Self {
                let scaled = x * f64::from(1u32 << FRAC);
                // The cast cuts the fraction off, which is exact for a value this small.
                let whole = scaled as $s;
                let fraction = scaled - f64::from(whole);
                Self::from_raw(if fraction >= 0.5 {
                    whole.saturating_add(1)
                } else if fraction <= -0.5 {
                    whole.saturating_sub(1)
                } else {
                    whole
                })
            }

            /// [`from_f64`](Self::from_f64) truncated toward zero instead of rounded: what
            /// tinymind (C++)'s `ValueConverter<double, QValue>` gives.
            pub fn from_f64_trunc(x: f64) -> Self {
                Self::from_raw((x * f64::from(1u32 << FRAC)) as $s)
            }

            /// `self * rhs` with the product rounded toward zero instead of floored: the same
            /// widening and wrap to the storage width as `*`. SGD uses it for the momentum and
            /// acceleration terms: floored, `0.5 * (-1 LSB)` stays -1 LSB, so a delta weight no
            /// gradient refreshes would never decay.
            #[doc(alias = "multiplyRoundTowardZero")]
            pub fn mul_round_toward_zero(self, rhs: Self) -> Self {
                let () = Self::FORMAT_OK;
                let product = <$wide>::from(self.0) * <$wide>::from(rhs.0);
                // Toward zero without a branch: a negative product gets
                // 2^FRAC - 1 added before the flooring shift. |product| <=
                // 2^(2 * storage bits - 2), so the sum cannot overflow.
                let bias = (product >> (<$wide>::BITS - 1)) & ((1 << FRAC) - 1);
                Self(((product + bias) >> FRAC) as $s)
            }

            /// `self * rhs` with the product rounded to nearest, ties away from zero, instead of
            /// floored: the same widening and wrap to the storage width as `*`. SGD uses it for the
            /// step `learning rate * gradient`: floored, a step smaller than one LSB is 0 when
            /// positive but a whole -1 LSB when negative, so weights with small gradients drift
            /// down.
            #[doc(alias = "multiplyRoundNearest")]
            pub fn mul_round_nearest(self, rhs: Self) -> Self {
                let () = Self::FORMAT_OK;
                let product = <$wide>::from(self.0) * <$wide>::from(rhs.0);
                // Half away from zero without a branch: adding half and then
                // flooring rounds half up, which is right for a positive
                // product; a negative one also gets the sign word, -1, added,
                // which turns its ties down (away from zero) and leaves every
                // other value where half up puts it. Kani proves it for every
                // input. |product| <= 2^(2 * storage bits - 2), so the sum
                // cannot overflow.
                let sign = product >> (<$wide>::BITS - 1);
                Self(((product + (1 << (FRAC - 1)) + sign) >> FRAC) as $s)
            }

            /// Multiply by a whole number (C++ `QValue * int`, `operator*=(int)`):
            /// exact in `i64`, then wrapped to the storage width.
            pub const fn mul_int(self, n: i32) -> Self {
                Self((self.0 as i64 * n as i64) as $s)
            }

            /// Divide by a whole number, truncating toward zero (C++
            /// `QValue::operator/=(int)`). This is *not* the same as dividing by
            /// `QValue::from_int(n)`.
            pub const fn div_int(self, n: i32) -> Self {
                if n == 0 {
                    return Self::div_by_zero(self.0);
                }
                // C++ applyInteger works in int64 for every format up to 32 bits.
                Self((self.0 as i64 / n as i64) as $s)
            }

            /// `(self - rhs)^2` in raw units, exact until the format's rounding
            /// drops the extra fractional bits (C++ `PrototypeArithmetic::square`
            /// of `magnitude`).
            fn squared_difference(self, rhs: Self) -> u64 {
                let () = Self::FORMAT_OK;
                let magnitude = <$uwide>::from(self.0.abs_diff(rhs.0));
                // A magnitude has the storage width, so its square fits.
                let product = magnitude * magnitude;
                // Above a quarter of its range the C++ product is too large for
                // the rounding policy's signed type, and is floored instead.
                let half: $uwide = if $round_up && product <= <$uwide>::MAX >> 2 {
                    1 << (FRAC - 1)
                } else {
                    0
                };
                u64::from((product + half) >> FRAC)
            }

            /// The sum of [`squared_difference`](Self::squared_difference)
            /// over `N` pairs, or `u64::MAX` if it does not fit (C++
            /// `PrototypeArithmetic::squaredDistance`).
            fn squared_distance<const N: usize>(pairs: impl Iterator<Item = (Self, Self)>) -> u64 {
                let largest = u64::from(<$uwide>::MAX >> FRAC);
                let mut sum = 0u64;
                for (x, y) in pairs {
                    let square = x.squared_difference(y);
                    // Decided at compile time: in Q16.16 no sum of up to
                    // 65,536 squares can leave a u64.
                    sum = if N as u64 <= u64::MAX / largest {
                        sum.wrapping_add(square)
                    } else {
                        sum.saturating_add(square)
                    };
                }
                sum
            }

            /// The sum of the magnitudes of the differences, in raw units (C++
            /// `PrototypeArithmetic::absoluteDistance`). It would take 2^32
            /// pairs to leave a u64.
            fn absolute_distance(pairs: impl Iterator<Item = (Self, Self)>) -> u64 {
                let mut sum = 0u64;
                for (x, y) in pairs {
                    sum = sum.saturating_add(u64::from(x.0.abs_diff(y.0)));
                }
                sum
            }

            /// The largest value not above `sum` raw units (C++
            /// `PrototypeArithmetic::narrow`).
            fn from_distance(sum: u64) -> Self {
                Self::from_raw(sum.min(<$s>::MAX as u64) as $s)
            }

            /// `self + (to - self) / count`, truncated toward zero, also when
            /// `to - self` does not fit the format. The result lies between the
            /// two (C++ `PrototypeArithmetic::moveToward`).
            fn toward(self, to: Self, count: u16) -> Self {
                let distance = u32::from(self.0.abs_diff(to.0));
                let step = distance.checked_div(u32::from(count)).unwrap_or(0) as $s;
                Self(if to.0 > self.0 {
                    self.0.wrapping_add(step)
                } else {
                    self.0.wrapping_sub(step)
                })
            }

            /// C++ `ZeroToleranceCalculator`: true when `|raw| < 1 << (FRAC - 7)` for
            /// formats with more than 7 fractional bits (512 LSBs for Q16.16, 2 for
            /// Q8.8), else `|raw| < 2`.
            pub const fn is_within_zero_tolerance(self) -> bool {
                let () = Self::FORMAT_OK;
                let shift = if FRAC > 7 { FRAC - 7 } else { 1 };
                let tolerance = (1 as $s) << shift;
                self.0 == 0 || (self.0 < tolerance && self.0 > -tolerance)
            }

            /// The nearest value the format has.
            #[inline(always)]
            fn limited(raw: $wide) -> Self {
                // One comparison for a value that fits.
                let narrow = raw as $s;
                if <$wide>::from(narrow) == raw {
                    Self(narrow)
                } else if raw < 0 {
                    Self(<$s>::MIN)
                } else {
                    Self(<$s>::MAX)
                }
            }

            /// `self * rhs` in LSBs, rounded as `*` rounds it but not wrapped: it
            /// may be past the format.
            #[inline(always)]
            pub(crate) fn product_rounded(self, rhs: Self) -> i64 {
                let () = Self::FORMAT_OK;
                let half: $wide = if $round_up { 1 << (FRAC - 1) } else { 0 };
                let product = <$wide>::from(self.0) * <$wide>::from(rhs.0);
                i64::from((product + half) >> FRAC)
            }

            /// `self * rhs`, rounded as `*` rounds it and then limited to the
            /// format instead of wrapped.
            #[inline(always)]
            fn product_limited(self, rhs: Self) -> Self {
                // It fits: the product's own type holds the shifted product.
                Self::limited(self.product_rounded(rhs) as $wide)
            }

            /// `self * rhs` rounded to nearest, ties away from zero, and limited to
            /// the format.
            #[inline(always)]
            fn product_nearest(self, rhs: Self) -> Self {
                Self(0).step_limited(self, rhs)
            }

            /// `Scalar::momentum_step` (C++ `MomentumStep`). Never inlined: every
            /// weight of every layer is updated by it.
            #[inline(always)]
            fn step_with_momentum(
                (rate, momentum, acceleration): (Self, Self, Self),
                gradient: Self,
                current: Self,
                previous: Self,
            ) -> Self {
                let () = Self::FORMAT_OK;
                // Three products shifted by two bits or more always fit the wide
                // type. With one fractional bit each is limited first.
                let term = |shifted: $wide| {
                    if FRAC >= 2 {
                        shifted
                    } else {
                        <$wide>::from(Self::limited(shifted).0)
                    }
                };
                let toward_zero = |a: Self, b: Self| {
                    let product = <$wide>::from(a.0) * <$wide>::from(b.0);
                    // As in `mul_round_toward_zero`.
                    let bias = (product >> (<$wide>::BITS - 1)) & ((1 << FRAC) - 1);
                    term((product + bias) >> FRAC)
                };
                let product = <$wide>::from(rate.0) * <$wide>::from(gradient.0);
                let sign = product >> (<$wide>::BITS - 1);
                let nearest = term((product + (1 << (FRAC - 1)) + sign) >> FRAC);
                Self::limited(
                    nearest + toward_zero(momentum, current) + toward_zero(acceleration, previous),
                )
            }

            /// `self + rate * gradient`, the product rounded to nearest (as in
            /// `mul_round_nearest`) and the sum limited to the format.
            #[inline(always)]
            fn step_limited(self, rate: Self, gradient: Self) -> Self {
                let () = Self::FORMAT_OK;
                let product = <$wide>::from(rate.0) * <$wide>::from(gradient.0);
                // -1 for a negative product: ties go away from zero. For a zero
                // product it may be either; the change is 0 both ways.
                let sign = (rate.0 ^ gradient.0) >> (<$s>::BITS - 1);
                let half = (1 << (FRAC - 1)) + sign;
                let change = (product + <$wide>::from(half)) >> FRAC;
                // |change| <= 2^(2 * storage bits - 3): one more value fits.
                Self::limited(<$wide>::from(self.0) + change)
            }

            /// `magnitude` LSBs with a sign, or the nearer end of the format.
            fn with_sign(magnitude: $uwide, negative: bool) -> Self {
                if negative {
                    // The smallest value's magnitude is one above the largest value's.
                    let word = magnitude.min(<$uwide>::from(<$s>::MIN.unsigned_abs()));
                    Self((0 as $s).wrapping_sub(word as $s))
                } else {
                    Self(magnitude.min(<$s>::MAX as $uwide) as $s)
                }
            }

            /// `Scalar::product_of_three` (C++ `RoundedOnce::product`).
            fn exact_product_of_three(self, b: Self, c: Self) -> Self {
                let () = Self::FORMAT_OK;
                // Far above every format's range, with room for the sums below.
                const LARGEST: $uwide = <$uwide>::MAX >> 2;
                let one: $uwide = 1 << FRAC;
                let first =
                    <$uwide>::from(self.0.unsigned_abs()) * <$uwide>::from(b.0.unsigned_abs());
                let factor = <$uwide>::from(c.0.unsigned_abs());
                let negative = (self.0 ^ b.0 ^ c.0) < 0;
                // The first product is split at the binary point, because the product of three
                // words does not fit. Each part times `factor` does, unless the result is far
                // outside the format.
                let (whole, rest) = (first >> FRAC, first & (one - 1));
                let result = if factor > one && whole > LARGEST / factor {
                    LARGEST
                } else {
                    (whole * factor + ((rest * factor) >> FRAC) + (one >> 1)) >> FRAC
                };
                Self::with_sign(result, negative)
            }

            /// `Scalar::product_over` (C++ `RoundedOnce::productOver`).
            fn exact_product_over(self, b: Self, divisor: Self) -> Self {
                let () = Self::FORMAT_OK;
                let product =
                    <$uwide>::from(self.0.unsigned_abs()) * <$uwide>::from(b.0.unsigned_abs());
                if product == 0 {
                    return Self(0);
                }
                let by = <$uwide>::from(divisor.0.max(0).unsigned_abs());
                let quotient = (product + (by >> 1)).checked_div(by);
                Self::with_sign(quotient.unwrap_or(<$uwide>::MAX), (self.0 ^ b.0) < 0)
            }

            /// `Scalar::blend` (C++ `RoundedOnce::blend`): an average, so that the
            /// difference, which may not fit the format, is never formed.
            fn exact_blend(self, to: Self, rate: Self) -> Self {
                let () = Self::FORMAT_OK;
                let one: $wide = 1 << FRAC;
                let weight = <$wide>::from(rate.0).clamp(0, one);
                let sum = (one - weight) * <$wide>::from(self.0) + weight * <$wide>::from(to.0);
                // To nearest, ties away from zero, as in `mul_round_nearest`.
                let sign = sum >> (<$wide>::BITS - 1);
                Self::limited((sum + (one >> 1) + sign) >> FRAC)
            }

            /// The bound a quotient by zero saturates to: max for a positive dividend,
            /// min for a negative one, 0 for 0 (C++ `WrapPolicy` division case).
            const fn div_by_zero(dividend: $s) -> Self {
                if dividend > 0 {
                    Self(<$s>::MAX)
                } else if dividend < 0 {
                    Self(<$s>::MIN)
                } else {
                    Self(0)
                }
            }
        }

        impl<const FRAC: u32> Add for $name<$s, FRAC> {
            type Output = Self;
            fn add(self, rhs: Self) -> Self {
                // C++ adds in the unsigned counterpart to get defined wrap-around;
                // Rust says what it means directly.
                Self(self.0.wrapping_add(rhs.0))
            }
        }

        impl<const FRAC: u32> AddAssign for $name<$s, FRAC> {
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }

        impl<const FRAC: u32> Sub for $name<$s, FRAC> {
            type Output = Self;
            fn sub(self, rhs: Self) -> Self {
                Self(self.0.wrapping_sub(rhs.0))
            }
        }

        impl<const FRAC: u32> Mul for $name<$s, FRAC> {
            type Output = Self;
            fn mul(self, rhs: Self) -> Self {
                let () = Self::FORMAT_OK;
                // Widen, truncate (arithmetic shift right floors toward -inf), then
                // wrap back to the storage width.
                let product = <$wide>::from(self.0) * <$wide>::from(rhs.0);
                // RoundUpPolicy adds the half-LSB bit back in before the
                // shift, which is adding half: ties go up. |product| <=
                // 2^(2 * storage bits - 2), so the sum cannot overflow.
                let half: $wide = if $round_up { 1 << (FRAC - 1) } else { 0 };
                Self(((product + half) >> FRAC) as $s)
            }
        }

        impl<const FRAC: u32> Div for $name<$s, FRAC> {
            type Output = Self;
            fn div(self, rhs: Self) -> Self {
                let () = Self::FORMAT_OK;
                if rhs.0 == 0 {
                    return Self::div_by_zero(self.0);
                }
                // Scale the dividend up by 2^FRAC in the wide type, divide
                // (truncating toward zero, like C++), then wrap back.
                let dividend = <$wide>::from(self.0) * ((1 as $wide) << FRAC);
                Self((dividend / <$wide>::from(rhs.0)) as $s)
            }
        }

        impl<const FRAC: u32> Sqrt for $name<$s, FRAC> {
            fn sqrt(self) -> Self {
                let () = Self::FORMAT_OK;
                if self.0 <= 0 {
                    return Self(0);
                }
                // n < 2^(storage bits - 1 + FRAC), so it and every sum below fit
                // the wide type, and x stays >= 1.
                let n = <$wide>::from(self.0) << FRAC;
                let mut x = n;
                let mut y = (x + 1) / 2;
                while y < x {
                    x = y;
                    // x >= 1 here, but the compiler cannot prove it; the
                    // fallback is unreachable and keeps the function panic-free.
                    y = (x + n.checked_div(x).unwrap_or(0)) / 2;
                }
                // n < 2^(2 * storage bits - 2), so the root is below 2^(storage
                // bits - 1) and the narrowing (the C++ static_cast) never truncates.
                Self(x as $s)
            }
        }

        impl<const FRAC: u32> Saturating<$name<$s, FRAC>> {
            /// 0.0
            pub const ZERO: Self = Saturating($name::<$s, FRAC>::ZERO);
            /// 1.0, the inner format's [`ONE`]($name::ONE), which does not
            /// compile in Q1.15 and Q1.31.
            pub const ONE: Self = Saturating($name::<$s, FRAC>::ONE);

            /// An exact product clamped to the format's bounds scaled by
            /// `2^FRAC`, as the C++ multiplication does before its rounding
            /// policy shifts it. The scaled bounds fit the wide type: at most
            /// `2^(2 * storage bits - 2)` in magnitude.
            const fn clamp_product(p: $wide) -> $wide {
                let scale = (1 as $wide) << FRAC;
                let lo = (<$s>::MIN as $wide) * scale;
                let hi = (<$s>::MAX as $wide) * scale;
                if p < lo {
                    lo
                } else if p > hi {
                    hi
                } else {
                    p
                }
            }

            /// An exact value clamped to the storage type.
            const fn clamp_to_storage(v: i64) -> Self {
                let v = if v < <$s>::MIN as i64 {
                    <$s>::MIN
                } else if v > <$s>::MAX as i64 {
                    <$s>::MAX
                } else {
                    v as $s
                };
                Saturating($name::<$s, FRAC>(v))
            }

            /// The exact product of the raw words, clamped.
            fn clamped_product(self, rhs: Self) -> $wide {
                let () = $name::<$s, FRAC>::FORMAT_OK;
                Self::clamp_product(<$wide>::from(self.0.0) * <$wide>::from(rhs.0.0))
            }

            /// Multiply by a whole number (C++ `QValue * int`): exact in
            /// `i64`, then clamped to the storage type.
            pub const fn mul_int(self, n: i32) -> Self {
                Self::clamp_to_storage(self.0.0 as i64 * n as i64)
            }

            /// Divide by a whole number, truncating toward zero (C++
            /// `QValue::operator/=(int)`), then clamp (only `MIN / -1` can
            /// overflow). A zero divisor gives the bound for the dividend's
            /// sign, 0 for 0.
            pub const fn div_int(self, n: i32) -> Self {
                if n == 0 {
                    return Saturating($name::<$s, FRAC>::div_by_zero(self.0.0));
                }
                Self::clamp_to_storage(self.0.0 as i64 / n as i64)
            }

            /// `self * rhs` with the clamped product rounded toward zero (C++
            /// `multiplyRoundTowardZero` under `MinMaxSaturatePolicy`).
            pub fn mul_round_toward_zero(self, rhs: Self) -> Self {
                let product = self.clamped_product(rhs);
                // As in the wrapping form; the clamped product is no larger.
                let bias = (product >> (<$wide>::BITS - 1)) & ((1 << FRAC) - 1);
                Saturating($name::<$s, FRAC>(((product + bias) >> FRAC) as $s))
            }

            /// `self * rhs` with the clamped product rounded to nearest, ties
            /// away from zero (C++ `multiplyRoundNearest` under
            /// `MinMaxSaturatePolicy`).
            pub fn mul_round_nearest(self, rhs: Self) -> Self {
                let product = self.clamped_product(rhs);
                let sign = product >> (<$wide>::BITS - 1);
                Saturating($name::<$s, FRAC>(
                    ((product + (1 << (FRAC - 1)) + sign) >> FRAC) as $s,
                ))
            }
        }

        impl<const FRAC: u32> Add for Saturating<$name<$s, FRAC>> {
            type Output = Self;
            fn add(self, rhs: Self) -> Self {
                Saturating($name(self.0.0.saturating_add(rhs.0.0)))
            }
        }

        impl<const FRAC: u32> AddAssign for Saturating<$name<$s, FRAC>> {
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }

        impl<const FRAC: u32> Sub for Saturating<$name<$s, FRAC>> {
            type Output = Self;
            fn sub(self, rhs: Self) -> Self {
                Saturating($name(self.0.0.saturating_sub(rhs.0.0)))
            }
        }

        impl<const FRAC: u32> Mul for Saturating<$name<$s, FRAC>> {
            type Output = Self;
            fn mul(self, rhs: Self) -> Self {
                let product = self.clamped_product(rhs);
                // The format's rounding after the clamp, as in the C++; the
                // rounded bound is the storage bound, so the narrowing is exact.
                let half: $wide = if $round_up { 1 << (FRAC - 1) } else { 0 };
                Saturating($name(((product + half) >> FRAC) as $s))
            }
        }

        impl<const FRAC: u32> Div for Saturating<$name<$s, FRAC>> {
            type Output = Self;
            fn div(self, rhs: Self) -> Self {
                let () = $name::<$s, FRAC>::FORMAT_OK;
                if rhs.0.0 == 0 {
                    return Saturating($name::<$s, FRAC>::div_by_zero(self.0.0));
                }
                // |dividend| <= 2^(2 * storage bits - 2): the wide division
                // cannot overflow, and its quotient fits i64.
                let dividend = <$wide>::from(self.0.0) * ((1 as $wide) << FRAC);
                Self::clamp_to_storage((dividend / <$wide>::from(rhs.0.0)) as i64)
            }
        }

        /// The inner format's square root: the C++ approximation narrows
        /// without the policy, and the root of a non-negative value never
        /// exceeds the format's maximum except in Q1.15 and Q1.31.
        impl<const FRAC: u32> Sqrt for Saturating<$name<$s, FRAC>> {
            fn sqrt(self) -> Self {
                Saturating(self.0.sqrt())
            }
        }

        impl<const FRAC: u32> sealed::Sealed for Saturating<$name<$s, FRAC>> {}

        impl<const FRAC: u32> Scalar for Saturating<$name<$s, FRAC>> {
            const ZERO: Self = Self::ZERO;
            const ONE: Self = Self::ONE;
            fn from_f64(x: f64) -> Self {
                Saturating(<$name<$s, FRAC>>::from_f64(x))
            }

            fn to_f64(self) -> f64 {
                self.0.to_f64()
            }

            fn pow2_neg(n: u32) -> Self {
                Saturating($name::<$s, FRAC>::pow2_neg(n))
            }
            fn div_int(self, n: i32) -> Self {
                self.div_int(n)
            }
            fn mul_round_toward_zero(self, rhs: Self) -> Self {
                self.mul_round_toward_zero(rhs)
            }
            fn mul_round_nearest(self, rhs: Self) -> Self {
                self.mul_round_nearest(rhs)
            }
            // The C++ head uses the format's rounding here, but not its
            // saturation: none of these results can leave the format.
            fn squared_distance_sum<const N: usize>(a: &[Self; N], b: &[Self; N]) -> (u64, Self) {
                let pairs = a.iter().zip(b).map(|(x, y)| (x.0, y.0));
                let sum = $name::<$s, FRAC>::squared_distance::<N>(pairs);
                (sum, Self::ZERO)
            }
            fn absolute_distance_sum<const N: usize>(a: &[Self; N], b: &[Self; N]) -> (u64, Self) {
                let pairs = a.iter().zip(b).map(|(x, y)| (x.0, y.0));
                let sum = $name::<$s, FRAC>::absolute_distance(pairs);
                (sum, Self::ZERO)
            }
            fn from_distance_sum(sum: (u64, Self)) -> Self {
                Saturating($name::<$s, FRAC>::from_distance(sum.0))
            }
            fn move_toward(self, to: Self, count: u16) -> Self {
                Saturating(self.0.toward(to.0, count))
            }
            // The C++ sums and steps do not use the format's saturation
            // either: they limit once, at the end.
            type Sum = $sum;
            fn nearest_product(self, rhs: Self) -> Self {
                Saturating(self.0.product_nearest(rhs.0))
            }
            // `limited_sum` is the default: `+` saturates here.
            fn momentum_step(
                rates: (Self, Self, Self),
                gradient: Self,
                current: Self,
                previous: Self,
            ) -> Self {
                let rates = (rates.0.0, rates.1.0, rates.2.0);
                Saturating($name::<$s, FRAC>::step_with_momentum(
                    rates, gradient.0, current.0, previous.0,
                ))
            }
            fn limited_product(self, rhs: Self) -> Self {
                Saturating(self.0.product_limited(rhs.0))
            }
            fn limited_step(self, rate: Self, gradient: Self) -> Self {
                Saturating(self.0.step_limited(rate.0, gradient.0))
            }
            fn product_of_three(self, b: Self, c: Self) -> Self {
                Saturating(self.0.exact_product_of_three(b.0, c.0))
            }
            fn product_over(self, b: Self, divisor: Self) -> Self {
                Saturating(self.0.exact_product_over(b.0, divisor.0))
            }
            fn plus_product(self, a: Self, b: Self) -> Self {
                Saturating(self.0.step_limited(a.0, b.0))
            }
            fn blend(self, to: Self, rate: Self) -> Self {
                Saturating(self.0.exact_blend(to.0, rate.0))
            }
            // `limited_difference` is the default: `-` saturates here.
            fn mean_squared_error<const N: usize>(
                targets: &[Self; N],
                outputs: &[Self; N],
            ) -> Self {
                let (sum, _) = Self::squared_distance_sum(targets, outputs);
                Self::from_distance_sum((sum / (N as u64).max(1), Self::ZERO))
            }
        }

        impl<const FRAC: u32> sealed::Sealed for $name<$s, FRAC> {}

        impl<const FRAC: u32> Scalar for $name<$s, FRAC> {
            const ZERO: Self = Self::ZERO;
            const ONE: Self = Self::ONE;
            fn from_f64(x: f64) -> Self {
                // The method of the type, not this one.
                <$name<$s, FRAC>>::from_f64(x)
            }

            fn to_f64(self) -> f64 {
                <$name<$s, FRAC>>::to_f64(self)
            }

            fn pow2_neg(n: u32) -> Self {
                Self::pow2_neg(n)
            }
            fn div_int(self, n: i32) -> Self {
                self.div_int(n)
            }
            fn mul_round_toward_zero(self, rhs: Self) -> Self {
                self.mul_round_toward_zero(rhs)
            }
            fn mul_round_nearest(self, rhs: Self) -> Self {
                self.mul_round_nearest(rhs)
            }
            fn squared_distance_sum<const N: usize>(a: &[Self; N], b: &[Self; N]) -> (u64, Self) {
                let pairs = a.iter().copied().zip(b.iter().copied());
                (Self::squared_distance::<N>(pairs), Self::ZERO)
            }
            fn absolute_distance_sum<const N: usize>(a: &[Self; N], b: &[Self; N]) -> (u64, Self) {
                let pairs = a.iter().copied().zip(b.iter().copied());
                (Self::absolute_distance(pairs), Self::ZERO)
            }
            fn from_distance_sum(sum: (u64, Self)) -> Self {
                Self::from_distance(sum.0)
            }
            fn move_toward(self, to: Self, count: u16) -> Self {
                self.toward(to, count)
            }
            fn mean_squared_error<const N: usize>(
                targets: &[Self; N],
                outputs: &[Self; N],
            ) -> Self {
                let (sum, _) = Self::squared_distance_sum(targets, outputs);
                Self::from_distance_sum((sum / (N as u64).max(1), Self::ZERO))
            }
            fn limited_difference(self, rhs: Self) -> Self {
                Self(self.0.saturating_sub(rhs.0))
            }
            type Sum = $sum;
            fn nearest_product(self, rhs: Self) -> Self {
                self.product_nearest(rhs)
            }
            fn limited_sum(self, rhs: Self) -> Self {
                Self(self.0.saturating_add(rhs.0))
            }
            fn momentum_step(
                rates: (Self, Self, Self),
                gradient: Self,
                current: Self,
                previous: Self,
            ) -> Self {
                Self::step_with_momentum(rates, gradient, current, previous)
            }
            fn limited_product(self, rhs: Self) -> Self {
                self.product_limited(rhs)
            }
            fn limited_step(self, rate: Self, gradient: Self) -> Self {
                self.step_limited(rate, gradient)
            }
            fn product_of_three(self, b: Self, c: Self) -> Self {
                self.exact_product_of_three(b, c)
            }
            fn product_over(self, b: Self, divisor: Self) -> Self {
                self.exact_product_over(b, divisor)
            }
            fn plus_product(self, a: Self, b: Self) -> Self {
                self.step_limited(a, b)
            }
            fn blend(self, to: Self, rate: Self) -> Self {
                self.exact_blend(to, rate)
            }
        }
    };
}

/// A fixed-point Q format: [`QValue`] and [`QValueRoundUp`] with `i16` or
/// `i32` storage, and [`Saturating`] over either. tinymind (C++)'s
/// `QValue` template with any rounding and saturation policy.
///
/// The bound of the bridges between Q formats and the int8 affine grid
/// ([`int8::bridge`](crate::int8::bridge)), which need a format's raw word,
/// fractional bits and range. Sealed: it cannot be implemented outside the
/// crate.
pub trait QFormat: Scalar + sealed::QFormatRaw {}

pub(crate) mod sealed {
    /// Implemented for the types that are a [`Scalar`](super::Scalar).
    pub trait Sealed {}

    /// The raw view of a Q format (C++ `getValue`, `NumberOfFractionalBits`,
    /// `QFormatMinValue`, `QFormatMaxValue` and the raw constructor).
    pub trait QFormatRaw: Copy {
        /// Fractional bits.
        const FRAC: u32;
        /// The smallest raw word, widened.
        const MIN_RAW: i32;
        /// The largest raw word, widened.
        const MAX_RAW: i32;
        /// The raw word, widened.
        fn raw_i32(self) -> i32;
        /// From a raw word in `MIN_RAW..=MAX_RAW` (narrowed with `as`).
        fn from_raw_i32(raw: i32) -> Self;
    }
}

/// A sum of products of two `V` (C++ `ExactSum`), for fewer than 2^33 terms.
/// Each layer refuses more at compile time (`sum_fits`).
/// The Q formats add the full products up exactly; `f32` and `f64` in their own
/// type, in the order of the calls. Comparing two sums compares the exact values.
#[doc(hidden)]
pub trait ExactSum<V>: Copy + PartialOrd {
    /// The empty sum.
    const ZERO: Self;
    /// The sum of `v` alone. For a float that is `v` itself, and not `0 + v`, which
    /// turns -0 into 0.
    fn starting_at(v: V) -> Self {
        let mut sum = Self::ZERO;
        sum.add(v);
        sum
    }
    /// Adds `a * b`.
    fn add_product(&mut self, a: V, b: V);
    /// Adds `v`.
    fn add(&mut self, v: V);
    /// Adds another sum.
    fn merge(&mut self, other: Self);
    /// The sum rounded to nearest, ties away from zero, or the nearest value the
    /// format has.
    fn value(self) -> V;
}

/// The sum of products of two `i32`, which can need 95 bits: the products' upper and
/// lower words are added up apart. One sum of 96 bits would be smaller, but for it LLVM
/// does every multiplication twice on a Cortex-M4. 2^32 terms fit.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct WideSum {
    /// In units of 2^32.
    pub(crate) high: i64,
    pub(crate) low: u64,
}

/// Whether a layer's number of terms fits the sums above, with every term at the end of
/// its range and a second layer as large in the same sum. Checked at compile time where
/// the sums are formed.
pub(crate) const fn sum_fits(terms: usize) -> bool {
    terms as u64 <= u32::MAX as u64
}

use sealed::QFormatRaw;

impl WideSum {
    #[inline(always)]
    pub(crate) fn plus(self, term: i64) -> Self {
        Self {
            high: self.high.wrapping_add(i64::from((term >> 32) as i32)),
            low: self.low.wrapping_add(u64::from(term as u32)),
        }
    }

    /// The same sum with a lower part below 2^32, which makes it unique.
    #[inline(always)]
    fn carried(self) -> (i64, u32) {
        let high = self.high.wrapping_add((self.low >> 32) as i64);
        (high, self.low as u32)
    }

    /// The sum in units of `2^FRAC`, rounded to nearest, ties away from zero, and
    /// limited to `i32`. Never inlined: every layer would carry its own copy.
    #[inline(never)]
    fn rounded<V: QFormatRaw>(self) -> i32 {
        let negative = self.carried().0 < 0;
        let half = (1i64 << (V::FRAC - 1)) - i64::from(negative);
        let (high, low) = self.plus(half).carried();
        // The result's 32 bits. What is above them has to be their sign.
        let narrow = ((low >> V::FRAC) | ((high as u32) << (32 - V::FRAC))) as i32;
        if high >> V::FRAC == i64::from(narrow >> 31) {
            narrow
        } else if negative {
            i32::MIN
        } else {
            i32::MAX
        }
    }
}

impl PartialEq for WideSum {
    fn eq(&self, other: &Self) -> bool {
        self.carried() == other.carried()
    }
}

impl PartialOrd for WideSum {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.carried().partial_cmp(&other.carried())
    }
}

/// The sums of the formats with `i32` storage.
impl<V: QFormatRaw> ExactSum<V> for WideSum {
    const ZERO: Self = Self { high: 0, low: 0 };

    #[inline(always)]
    fn add_product(&mut self, a: V, b: V) {
        *self = self.plus(i64::from(a.raw_i32()) * i64::from(b.raw_i32()));
    }

    #[inline(always)]
    fn add(&mut self, v: V) {
        *self = self.plus(i64::from(v.raw_i32()) << V::FRAC);
    }

    #[inline(always)]
    fn merge(&mut self, other: Self) {
        self.high = self.high.wrapping_add(other.high);
        self.low = self.low.wrapping_add(other.low);
    }

    #[inline(always)]
    fn value(self) -> V {
        V::from_raw_i32(self.rounded::<V>())
    }
}

/// `sum` in units of `2^FRAC`, rounded to nearest, ties away from zero, and limited
/// to `i16`. Never inlined, as above.
#[inline(never)]
fn rounded_to_i16<V: QFormatRaw>(sum: i64) -> i16 {
    let whole = (sum + (1i64 << (V::FRAC - 1)) + (sum >> 63)) >> V::FRAC;
    // One comparison for a value that fits.
    let narrow = whole as i16;
    if i64::from(narrow) == whole {
        narrow
    } else if whole < 0 {
        i16::MIN
    } else {
        i16::MAX
    }
}

/// The sums of the formats with `i16` storage: a product has at most 2^30 in
/// magnitude.
impl<V: QFormatRaw> ExactSum<V> for i64 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn add_product(&mut self, a: V, b: V) {
        *self += i64::from(a.raw_i32()) * i64::from(b.raw_i32());
    }

    #[inline(always)]
    fn add(&mut self, v: V) {
        *self += i64::from(v.raw_i32()) << V::FRAC;
    }

    #[inline(always)]
    fn merge(&mut self, other: Self) {
        *self += other;
    }

    #[inline(always)]
    fn value(self) -> V {
        V::from_raw_i32(i32::from(rounded_to_i16::<V>(self)))
    }
}

macro_rules! impl_float_sum {
    ($($t:ty)*) => {$(
        impl ExactSum<$t> for $t {
            const ZERO: Self = 0.0;
            fn starting_at(v: $t) -> Self {
                v
            }
            fn add_product(&mut self, a: $t, b: $t) {
                *self += a * b;
            }
            fn add(&mut self, v: $t) {
                *self += v;
            }
            fn merge(&mut self, other: Self) {
                *self += other;
            }
            fn value(self) -> $t {
                self
            }
        }
    )*};
}
impl_float_sum!(f32 f64);

macro_rules! impl_qformat {
    ($name:ident, $s:ty) => {
        impl<const FRAC: u32> sealed::QFormatRaw for $name<$s, FRAC> {
            const FRAC: u32 = FRAC;
            const MIN_RAW: i32 = <$s>::MIN as i32;
            const MAX_RAW: i32 = <$s>::MAX as i32;
            fn raw_i32(self) -> i32 {
                i32::from(self.raw())
            }
            fn from_raw_i32(raw: i32) -> Self {
                Self::from_raw(raw as $s)
            }
        }
        impl<const FRAC: u32> QFormat for $name<$s, FRAC> {}

        impl<const FRAC: u32> sealed::QFormatRaw for Saturating<$name<$s, FRAC>> {
            const FRAC: u32 = FRAC;
            const MIN_RAW: i32 = <$s>::MIN as i32;
            const MAX_RAW: i32 = <$s>::MAX as i32;
            fn raw_i32(self) -> i32 {
                i32::from(self.0.raw())
            }
            fn from_raw_i32(raw: i32) -> Self {
                Saturating($name::<$s, FRAC>::from_raw(raw as $s))
            }
        }
        impl<const FRAC: u32> QFormat for Saturating<$name<$s, FRAC>> {}
    };
}

impl_qvalue!(QValue, false, i32, i64, u64, WideSum);
impl_qvalue!(QValue, false, i16, i32, u32, i64);
impl_qvalue!(QValueRoundUp, true, i32, i64, u64, WideSum);
impl_qvalue!(QValueRoundUp, true, i16, i32, u32, i64);
impl_qformat!(QValue, i32);
impl_qformat!(QValue, i16);
impl_qformat!(QValueRoundUp, i32);
impl_qformat!(QValueRoundUp, i16);

#[cfg(test)]
mod tests {
    use super::*;

    /// `sqrt` is the floor of the exact root of `raw << FRAC`: r*r <= n < (r+1)^2.
    fn check_floor_root(raw: i64, frac: u32, root: i64) {
        let n = raw << frac;
        assert!(
            root * root <= n && (root + 1) * (root + 1) > n,
            "raw {raw}: root {root}"
        );
    }

    #[test]
    fn sqrt_every_q8_8_value() {
        for raw in i16::MIN..=i16::MAX {
            let r = i64::from(Q8_8::from_raw(raw).sqrt().raw());
            if raw <= 0 {
                assert_eq!(r, 0);
            } else {
                check_floor_root(i64::from(raw), 8, r);
            }
        }
        assert_eq!(Q8_8::from_int(4).sqrt(), Q8_8::from_int(2));
    }

    #[test]
    fn sqrt_q16_16_sample_and_edges() {
        let mut x: u32 = 1;
        let edges = [1, 2, 3, 65_535, 65_536, 65_537, i32::MAX - 1, i32::MAX];
        for raw in edges.into_iter().chain((0..100_000).map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 1) as i32
        })) {
            check_floor_root(
                i64::from(raw),
                16,
                i64::from(Q16_16::from_raw(raw).sqrt().raw()),
            );
        }
        assert_eq!(Q16_16::from_int(9).sqrt(), Q16_16::from_int(3));
        assert_eq!(Q16_16::from_int(-9).sqrt(), Q16_16::ZERO);
        // Formats with one integer bit: the root of a value near 1 is near 1, and
        // rounded down it still fits, so the narrowing never truncates.
        let _ = QValue::<i32, 31>::from_raw(i32::MAX).sqrt();
        let _ = QValue::<i16, 15>::from_raw(i16::MAX).sqrt();
    }

    #[test]
    fn constants() {
        assert_eq!(Q16_16::ONE.raw(), 65536);
        assert_eq!(Q16_16::from_int(-1).raw(), -65536);
        assert_eq!(Q16_16::pow2_neg(2).raw(), 16384);
        assert_eq!(Q8_8::ONE.raw(), 256);
        assert_eq!(Q8_8::from_int(-1).raw(), -256);
        assert_eq!(Q8_8::pow2_neg(4).raw(), 16);
        assert_eq!((Q8_8::FIXED_BITS, Q8_8::FRACTIONAL_BITS), (8, 8));
    }

    #[test]
    fn from_int_truncates_the_fixed_part() {
        // tinymind's own example (qformat.hpp, applyInteger comment): Q8.8 200 -> -56.
        assert_eq!(Q8_8::from_int(200), Q8_8::from_int(-56));
        assert_eq!(Q8_8::from_int(127).raw(), 127 * 256);
    }

    #[test]
    fn multiply_truncates_toward_negative_infinity() {
        // -1 LSB * 0.5 = -0.5 LSB, which an arithmetic shift floors to -1 LSB.
        let r = Q16_16::from_raw(-1) * Q16_16::pow2_neg(1);
        assert_eq!(r.raw(), -1);
        let r = Q16_16::from_raw(1) * Q16_16::pow2_neg(1);
        assert_eq!(r.raw(), 0);
        assert_eq!((Q8_8::from_raw(-1) * Q8_8::pow2_neg(1)).raw(), -1);
        assert_eq!((Q8_8::from_raw(1) * Q8_8::pow2_neg(1)).raw(), 0);
    }

    #[test]
    fn multiply_wraps_to_the_storage_width() {
        // 100.0 * 2.0 = 200.0 does not fit Q8.8; the product wraps to -56.0.
        let r = Q8_8::from_int(100) * Q8_8::from_int(2);
        assert_eq!(r, Q8_8::from_int(-56));
    }

    #[test]
    fn divide_truncates_toward_zero_and_saturates_on_zero() {
        assert_eq!((Q16_16::from_raw(-3) / Q16_16::from_int(2)).raw(), -1);
        assert_eq!((Q16_16::ONE / Q16_16::ZERO).raw(), i32::MAX);
        assert_eq!((Q16_16::from_int(-1) / Q16_16::ZERO).raw(), i32::MIN);
        assert_eq!((Q16_16::ZERO / Q16_16::ZERO).raw(), 0);
        assert_eq!((Q8_8::from_raw(-3) / Q8_8::from_int(2)).raw(), -1);
        assert_eq!((Q8_8::ONE / Q8_8::ZERO).raw(), i16::MAX);
        assert_eq!((Q8_8::from_int(-1) / Q8_8::ZERO).raw(), i16::MIN);
        assert_eq!(Q8_8::ONE.div_int(0).raw(), i16::MAX);
    }

    #[test]
    fn pow2_neg_range() {
        assert_eq!(Q16_16::pow2_neg(16).raw(), 1);
        assert_eq!(Q16_16::pow2_neg(0), Q16_16::ONE);
        assert_eq!(Q8_8::pow2_neg(8).raw(), 1);
        // 1.0 does not fit in Q1.15 and Q1.31: the largest value, not -1.0.
        assert_eq!(QValue::<i16, 15>::pow2_neg(0).raw(), i16::MAX);
        assert_eq!(QValue::<i32, 31>::pow2_neg(0).raw(), i32::MAX);
        assert_eq!(QValue::<i16, 15>::pow2_neg(1).raw(), 1 << 14);
        assert_eq!(QValue::<i16, 14>::pow2_neg(0).raw(), 1 << 14);
    }

    #[test]
    fn pow2_neg_below_resolution_truncates_to_zero() {
        for n in [17, 20, 32, 63, 64, u32::MAX] {
            assert_eq!(
                Q16_16::pow2_neg(core::hint::black_box(n)),
                Q16_16::ZERO,
                "n = {n}"
            );
        }
        assert_eq!(Q8_8::pow2_neg(9), Q8_8::ZERO);
    }

    #[test]
    fn add_wraps() {
        let r = Q16_16::from_raw(i32::MAX) + Q16_16::from_raw(1);
        assert_eq!(r.raw(), i32::MIN);
        let r = Q8_8::from_raw(i16::MAX) + Q8_8::from_raw(1);
        assert_eq!(r.raw(), i16::MIN);
    }

    #[test]
    fn zero_tolerance() {
        assert!(Q16_16::from_raw(511).is_within_zero_tolerance());
        assert!(Q16_16::from_raw(-511).is_within_zero_tolerance());
        assert!(!Q16_16::from_raw(512).is_within_zero_tolerance());
        assert!(Q8_8::from_raw(1).is_within_zero_tolerance());
        assert!(Q8_8::from_raw(-1).is_within_zero_tolerance());
        assert!(!Q8_8::from_raw(2).is_within_zero_tolerance());
        assert!(!Q8_8::from_raw(-2).is_within_zero_tolerance());
    }
}
