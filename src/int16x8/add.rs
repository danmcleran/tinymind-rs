//! 16x8 addition. Re-exported from [`int16x8`](super).

use super::requantize::Requantizer32;
use crate::int8::{SINGLE_ROUNDING, multiply_by_quantized_multiplier, saturating_shl};

/// One [`QAdd`] input's rescaling, `multiply_by_quantized_multiplier((q -
/// zp) << left_shift, m, e)`, as one rounding (C++ `FastAddInputWide`): with
/// `x2 = (q - zp) << (left_shift + 1)`, the two roundings of the reference
/// compose into the high word of `x2 * m + 2^31 + 2^32 * (2^(e-1) - [x2 <
/// 0])`, shifted right by `e`. Valid for `m >= 0`, `0 <= e <= 31`, `0 <=
/// left_shift <= 29` and `x2` in `i32` for every int16 `q`, which TFLite's
/// int16 ADD (zero points 0, left shift 15) meets; the product and nudge stay
/// inside 64 bits there. The unit test `fast_add_input_equals_reference`
/// compares it with the reference over every int16 input.
#[derive(Clone, Copy, Debug)]
struct FastAddInput {
    zero_point: i32,
    left_shift2: u32,
    multiplier: i32,
    nudge_high: u32,
    negative_step: u32,
    shift: u32,
    /// `Some(left_shift - 1)` when the rescaling is exactly a halving
    /// (zero point 0, multiplier 2^30, shift 0, left shift at least 1):
    /// then it is `q << (left_shift - 1)`, nothing to round.
    half: Option<u32>,
}

impl FastAddInput {
    fn new(zero_point: i16, left_shift: i32, multiplier: i32, shift: i32) -> Option<Self> {
        if multiplier < 0 || !(0..=31).contains(&shift) || !(0..=29).contains(&left_shift) {
            return None;
        }
        let zp = i64::from(zero_point);
        let scale = 1i64 << (left_shift + 1);
        let lowest = (i64::from(i16::MIN) - zp) * scale;
        let highest = (i64::from(i16::MAX) - zp) * scale;
        if lowest < i64::from(i32::MIN) || highest > i64::from(i32::MAX) {
            return None;
        }
        let half = (zero_point == 0 && multiplier == 1 << 30 && shift == 0 && left_shift >= 1)
            .then(|| (left_shift - 1) as u32);
        Some(FastAddInput {
            zero_point: zp as i32,
            left_shift2: (left_shift + 1) as u32,
            multiplier,
            nudge_high: if shift > 0 { 1 << (shift - 1) } else { 0 },
            negative_step: u32::from(shift > 0),
            shift: shift as u32,
            half,
        })
    }

    /// The shift that rescales this input exactly, if it is a halving.
    fn half_shift(&self) -> Option<u32> {
        self.half
    }

    #[inline]
    fn apply(&self, q: i16) -> i32 {
        self.apply_as::<SINGLE_ROUNDING>(q)
    }

    /// [`apply`](Self::apply) with one rounding (`ONCE`) or two.
    #[inline(always)]
    fn apply_as<const ONCE: bool>(&self, q: i16) -> i32 {
        // In range by construction: (q - zp) << (left_shift + 1) fits i32.
        let x2 = (i32::from(q) - self.zero_point).wrapping_shl(self.left_shift2);
        let nudge = if ONCE {
            // No sign term, and a low word (one half) only without a shift.
            (u64::from(self.nudge_high) << 32) | u64::from((self.negative_step ^ 1) << 31)
        } else {
            let negative = ((x2 as u32) >> 31) & self.negative_step;
            (u64::from(self.nudge_high.wrapping_sub(negative)) << 32) | 0x8000_0000
        };
        let v = nudge.wrapping_add((i64::from(x2) * i64::from(self.multiplier)) as u64);
        ((v >> 32) as u32 as i32) >> (self.shift & 31)
    }
}

/// Element-wise addition of two int16 tensors with their own scales and
/// zero points (C++ `QAdd` with int16 storage; TFLite's int16 ADD, whose
/// `left_shift` is 15): the int8 [`QAdd`](crate::int8::QAdd)'s arithmetic
/// with an [`Requantizer32`] onto the int16 output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QAdd {
    /// Zero point of the first input (TFLite: 0).
    pub input_a_zero_point: i16,
    /// Zero point of the second input (TFLite: 0).
    pub input_b_zero_point: i16,
    /// Left shift applied to each input less its zero point before
    /// rescaling (TFLite: 15). A negative one is treated as 0; a shifted
    /// value beyond `i32` saturates.
    pub left_shift: i32,
    /// Q0.31 multiplier rescaling the first input to the common scale.
    pub input_a_multiplier: i32,
    /// Shift for `input_a_multiplier` (positive divides).
    pub input_a_shift: i32,
    /// Q0.31 multiplier rescaling the second input to the common scale.
    pub input_b_multiplier: i32,
    /// Shift for `input_b_multiplier`.
    pub input_b_shift: i32,
    /// Rescales the `i32` sum, which saturates, to the output.
    pub output_requantizer: Requantizer32,
}

impl QAdd {
    /// `out = a + b` element by element; the three tensors have the same
    /// shape (`[i16; N]`, `[[i16; C]; W]` or `[[[i16; C]; W]; H]`).
    pub fn forward<T: Tensor>(&self, a: &T, b: &T, out: &mut T) {
        self.add_elements(
            out.as_flat_mut()
                .iter_mut()
                .zip(a.as_flat())
                .zip(b.as_flat())
                .map(|((o, &x), &y)| (o, x, y)),
        );
    }

    /// `a = a + b` element by element: [`forward`](Self::forward) with its
    /// result written over the first input, as tinymind (C++)'s generated
    /// models run an addition whose first input dies there. Each element is
    /// read before it is written, so the result equals `forward`'s.
    pub fn forward_in_place<T: Tensor>(&self, a: &mut T, b: &T) {
        self.add_elements(a.as_flat_mut().iter_mut().zip(b.as_flat()).map(|(o, &y)| {
            let x = *o;
            (o, x, y)
        }));
    }

    /// `b = a + b` element by element: [`forward`](Self::forward) with its
    /// result written over the second input.
    pub fn forward_in_place_b<T: Tensor>(&self, a: &T, b: &mut T) {
        self.add_elements(b.as_flat_mut().iter_mut().zip(a.as_flat()).map(|(o, &x)| {
            let y = *o;
            (o, x, y)
        }));
    }

    /// The loop over (output slot, a, b) triples all three forms share.
    /// When both inputs' rescalings have a fast form ([`FastAddInput`],
    /// TFLite's int16 ADD always does), each is one 32x32 -> 64 multiply,
    /// or one shift for the input TFLite halves exactly; otherwise the
    /// reference arithmetic. The results are the same.
    #[inline(never)]
    fn add_elements<'o>(&self, elements: impl Iterator<Item = (&'o mut i16, i16, i16)>) {
        let rq = self.output_requantizer;
        let a = FastAddInput::new(
            self.input_a_zero_point,
            self.left_shift,
            self.input_a_multiplier,
            self.input_a_shift,
        );
        let b = FastAddInput::new(
            self.input_b_zero_point,
            self.left_shift,
            self.input_b_multiplier,
            self.input_b_shift,
        );
        if let (Some(a), Some(b)) = (a, b) {
            match (a.half_shift(), b.half_shift()) {
                (_, Some(hb)) => {
                    for (o, x, y) in elements {
                        *o = rq.apply(a.apply(x).wrapping_add(i32::from(y) << hb));
                    }
                }
                (Some(ha), None) => {
                    for (o, x, y) in elements {
                        *o = rq.apply((i32::from(x) << ha).wrapping_add(b.apply(y)));
                    }
                }
                (None, None) => {
                    for (o, x, y) in elements {
                        *o = rq.apply(a.apply(x).wrapping_add(b.apply(y)));
                    }
                }
            }
            return;
        }
        self.add_elements_reference(elements);
    }

    /// TFLite's arithmetic for any parameters. The two rescaled inputs can
    /// each lie anywhere in `i32`, so their sum stops at its ends, as
    /// `int8::QAdd`'s does. Inputs with a fast form are within 2^30, and
    /// their sum always fits.
    fn add_elements_reference<'o>(&self, elements: impl Iterator<Item = (&'o mut i16, i16, i16)>) {
        let shift = self.left_shift.max(0).unsigned_abs();
        let scale = |x: i16, zp: i16, m: i32, s: i32| {
            multiply_by_quantized_multiplier(
                saturating_shl(i32::from(x) - i32::from(zp), shift),
                m,
                s,
            )
        };
        for (o, x, y) in elements {
            let sa = scale(
                x,
                self.input_a_zero_point,
                self.input_a_multiplier,
                self.input_a_shift,
            );
            let sb = scale(
                y,
                self.input_b_zero_point,
                self.input_b_multiplier,
                self.input_b_shift,
            );
            *o = self.output_requantizer.apply(sa.saturating_add(sb));
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// An int16 tensor [`QAdd`] can add: `[i16; N]`, `[[i16; C]; W]` or
/// `[[[i16; C]; W]; H]`. Sealed.
pub trait Tensor: sealed::Sealed {
    /// The elements in memory order.
    fn as_flat(&self) -> &[i16];
    /// The elements in memory order, mutable.
    fn as_flat_mut(&mut self) -> &mut [i16];
}

impl<const N: usize> sealed::Sealed for [i16; N] {}
impl<const N: usize> Tensor for [i16; N] {
    fn as_flat(&self) -> &[i16] {
        self
    }
    fn as_flat_mut(&mut self) -> &mut [i16] {
        self
    }
}

impl<const W: usize, const C: usize> sealed::Sealed for [[i16; C]; W] {}
impl<const W: usize, const C: usize> Tensor for [[i16; C]; W] {
    fn as_flat(&self) -> &[i16] {
        self.as_flattened()
    }
    fn as_flat_mut(&mut self) -> &mut [i16] {
        self.as_flattened_mut()
    }
}

impl<const H: usize, const W: usize, const C: usize> sealed::Sealed for [[[i16; C]; W]; H] {}
impl<const H: usize, const W: usize, const C: usize> Tensor for [[[i16; C]; W]; H] {
    fn as_flat(&self) -> &[i16] {
        self.as_flattened().as_flattened()
    }
    fn as_flat_mut(&mut self) -> &mut [i16] {
        self.as_flattened_mut().as_flattened_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::int8::multiply_as;

    /// The fast input rescaling equals the reference's for every int16
    /// input, over TFLite's int16 parameters and random ones in its domain,
    /// and the exact halving equals it too.
    #[test]
    fn fast_add_input_equals_reference() {
        let shifted = |q: i16, zp: i16, ls: i32| {
            saturating_shl(i32::from(q) - i32::from(zp), ls.max(0).unsigned_abs())
        };
        let mut state = 5u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let fixed = [(0i16, 15, 1 << 30, 0), (0, 15, i32::MAX, 31), (0, 15, 0, 5)];
        let cases: [(i16, i32, i32, i32); 43] = core::array::from_fn(|i| {
            if let Some(&c) = fixed.get(i) {
                return c;
            }
            let ls = (next() % 16) as i32;
            let zp = if next() % 2 == 0 {
                0
            } else {
                ((next() >> 16) as i16) >> (ls + 1)
            };
            (zp, ls, (next() >> 1) as i32, (next() % 32) as i32)
        });
        let mut fast = 0;
        for (zp, ls, m, sh) in cases {
            let Some(f) = FastAddInput::new(zp, ls, m, sh) else {
                continue;
            };
            fast += 1;
            for q in i16::MIN..=i16::MAX {
                let x = shifted(q, zp, ls);
                let want = multiply_as::<false>(x, m, sh);
                let case = (q, zp, ls, m, sh);
                assert_eq!(f.apply_as::<false>(q), want, "two roundings, {case:?}");
                let once = multiply_as::<true>(x, m, sh);
                assert_eq!(f.apply_as::<true>(q), once, "one rounding, {case:?}");
                // What the layer calls rounds as this build does.
                let default = multiply_by_quantized_multiplier(x, m, sh);
                assert_eq!(f.apply(q), default, "as built, {case:?}");
                if let Some(h) = f.half_shift() {
                    assert_eq!(i32::from(q) << h, want, "half q {q} ls {ls}");
                }
            }
        }
        assert!(fast >= 30, "{fast} cases in the fast domain");
    }

    /// Two rescaled inputs whose sum is past `i32` stop at its end, in all
    /// three forms; the wrapped sum gave -1 and -12768.
    #[test]
    fn add_saturates_the_sum() {
        let add = QAdd {
            input_a_zero_point: 0,
            input_b_zero_point: 0,
            left_shift: 16,
            input_a_multiplier: i32::MAX,
            input_a_shift: 0,
            input_b_multiplier: i32::MAX,
            input_b_shift: 0,
            output_requantizer: Requantizer32 {
                multiplier: 1 << 30,
                shift: 16,
                zero_point: 0,
                qmin: i16::MIN,
                qmax: i16::MAX,
            },
        };
        let x = [32767i16, 20000, -32768];
        let want = [16384i16, 16384, -16384];
        let mut y = [0i16; 3];
        add.forward(&x, &x, &mut y);
        assert_eq!(y, want);
        let mut a = x;
        add.forward_in_place(&mut a, &x);
        assert_eq!(a, want);
        let mut b = x;
        add.forward_in_place_b(&x, &mut b);
        assert_eq!(b, want);
    }

    /// Both in-place additions equal `forward`.
    #[test]
    fn in_place_add_equals_forward() {
        let mut state = 11u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for _ in 0..16 {
            let add = QAdd {
                input_a_zero_point: (next() >> 24) as u8 as i8 as i16,
                input_b_zero_point: (next() >> 24) as u8 as i8 as i16,
                left_shift: 15,
                input_a_multiplier: (1 << 30) + (next() >> 2) as i32,
                input_a_shift: (next() % 4) as i32,
                input_b_multiplier: (1 << 30) + (next() >> 2) as i32,
                input_b_shift: (next() % 4) as i32,
                output_requantizer: Requantizer32 {
                    multiplier: (1 << 30) + (next() >> 2) as i32,
                    shift: (next() % 20) as i32,
                    zero_point: 0,
                    qmin: -32768,
                    qmax: 32767,
                },
            };
            let a: [[i16; 3]; 5] =
                core::array::from_fn(|_| core::array::from_fn(|_| (next() >> 16) as i16));
            let b: [[i16; 3]; 5] =
                core::array::from_fn(|_| core::array::from_fn(|_| (next() >> 16) as i16));
            let mut sum = [[0i16; 3]; 5];
            add.forward(&a, &b, &mut sum);
            let mut in_a = a;
            add.forward_in_place(&mut in_a, &b);
            assert_eq!(in_a, sum);
            let mut in_b = b;
            add.forward_in_place_b(&a, &mut in_b);
            assert_eq!(in_b, sum);
        }
    }
}
