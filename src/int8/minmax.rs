//! Int8 MAXIMUM / MINIMUM, REDUCE_MAX and ARG_MAX, ported from
//! tinymind (C++) `cpp/qminmax.hpp`. Re-exported from [`int8`](super).
//!
//! None of these rescales: TFLite requires MAXIMUM, MINIMUM and REDUCE_MAX's
//! inputs and output to share one grid, so the result is the largest or
//! smallest stored value, which is the largest or smallest real one. ARG_MAX
//! writes indices, the lowest among equal maxima, as TFLite does.
//!
//! The reductions take their input as `[OUTER][AXIS][INNER]`: a reduction
//! over any contiguous run of axes of an NHWC tensor has that form. Over the
//! height and width of an `H` x `W` x `C` map (a global max pool) `OUTER` is
//! 1, `AXIS` is `H * W` and `INNER` is `C`; over the channels `OUTER` is
//! `H * W`, `AXIS` is `C` and `INNER` is 1.

use super::Tensor;
use super::add::broadcasts;

/// Elementwise maximum (`MAXIMUM` true) or minimum (false) of `a`, which
/// holds `N` values, and `b`, which holds `NB`, `NB` dividing `N`: `a[i]`
/// meets `b[i % NB]`, so `b` may be a tensor of `a`'s size, a scalar or one
/// value per channel (C++ `QMinMaxBroadcast`, TFLite MAXIMUM and MINIMUM).
/// Both operands and the output share one grid.
///
/// ```
/// use tinymind::int8::QMinMaxBroadcast;
///
/// let mut y = [[0i8; 2]; 2];
/// QMinMaxBroadcast::<true>.forward(&[[-5i8, 9], [3, -1]], &[0i8, 4], &mut y);
/// assert_eq!(y, [[0, 9], [3, 4]]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QMinMaxBroadcast<const MAXIMUM: bool>;

impl<const MAXIMUM: bool> QMinMaxBroadcast<MAXIMUM> {
    #[inline]
    fn pick(x: i8, y: i8) -> i8 {
        if MAXIMUM { x.max(y) } else { x.min(y) }
    }

    /// `out[i] = max(a[i], b[i % NB])` (or the minimum). `out` has `a`'s
    /// type; `b`'s size must divide `a`'s (a compile error otherwise).
    pub fn forward<A: Tensor, B: Tensor>(&self, a: &A, b: &B, out: &mut A) {
        const {
            assert!(
                broadcasts(A::LEN, B::LEN),
                "QMinMaxBroadcast: b's size must divide a's"
            )
        };
        for ((o, &x), &y) in out
            .as_flat_mut()
            .iter_mut()
            .zip(a.as_flat())
            .zip(b.as_flat().iter().cycle())
        {
            *o = Self::pick(x, y);
        }
    }

    /// [`forward`](Self::forward) written over `a`.
    pub fn forward_in_place<A: Tensor, B: Tensor>(&self, a: &mut A, b: &B) {
        const {
            assert!(
                broadcasts(A::LEN, B::LEN),
                "QMinMaxBroadcast: b's size must divide a's"
            )
        };
        for (o, &y) in a.as_flat_mut().iter_mut().zip(b.as_flat().iter().cycle()) {
            *o = Self::pick(*o, y);
        }
    }

    /// [`forward`](Self::forward) of two tensors of one type, written over
    /// `b` (a generated model's plan may give the output either input's
    /// bytes).
    pub fn forward_in_place_b<T: Tensor>(&self, a: &T, b: &mut T) {
        for (o, &x) in b.as_flat_mut().iter_mut().zip(a.as_flat()) {
            *o = Self::pick(x, *o);
        }
    }
}

/// The maximum over the middle axis of an `[OUTER][AXIS][INNER]` tensor
/// (C++ `QReduceMax`, TFLite REDUCE_MAX): `out[o][i]` is the largest of
/// `input[o][r][i]`. The output keeps the input's grid.
///
/// ```
/// use tinymind::int8::QReduceMax;
///
/// // A global max pool of a 2 x 2 x 2 map, viewed as [1][4][2].
/// let mut y = [[0i8; 2]; 1];
/// QReduceMax.forward(&[[[1i8, -3], [7, 2], [-8, 5], [0, 0]]], &mut y);
/// assert_eq!(y, [[7, 5]]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QReduceMax;

impl QReduceMax {
    /// Reduce `input`'s middle axis into `output`. `AXIS` and `INNER` must
    /// be above 0 (a compile error otherwise).
    pub fn forward<const OUTER: usize, const AXIS: usize, const INNER: usize>(
        &self,
        input: &[[[i8; INNER]; AXIS]; OUTER],
        output: &mut [[i8; INNER]; OUTER],
    ) {
        const {
            assert!(
                AXIS > 0 && INNER > 0,
                "QReduceMax: every extent must be positive"
            )
        };
        for (out, block) in output.iter_mut().zip(input) {
            *out = [i8::MIN; INNER];
            for row in block {
                for (o, &v) in out.iter_mut().zip(row) {
                    *o = (*o).max(v);
                }
            }
        }
    }
}

/// The index of the maximum along the middle axis of an
/// `[OUTER][AXIS][INNER]` tensor (C++ `QArgMax`, TFLite ARG_MAX), the lowest
/// index among equal maxima, written as `i8`: `AXIS` must be at most 128 (a
/// compile error otherwise).
///
/// ```
/// use tinymind::int8::QArgMax;
///
/// // The class of each of two rows of logits; ties go to the first.
/// let mut y = [[0i8; 1]; 2];
/// QArgMax.forward(&[[[3i8], [9], [9]], [[-1], [-5], [-2]]], &mut y);
/// assert_eq!(y, [[1], [0]]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QArgMax;

impl QArgMax {
    /// Write the index of each maximum into `output`.
    pub fn forward<const OUTER: usize, const AXIS: usize, const INNER: usize>(
        &self,
        input: &[[[i8; INNER]; AXIS]; OUTER],
        output: &mut [[i8; INNER]; OUTER],
    ) {
        const {
            assert!(
                AXIS > 0 && AXIS <= 128 && INNER > 0,
                "QArgMax: the axis must hold 1 to 128 values"
            )
        };
        for (out, block) in output.iter_mut().zip(input) {
            let mut best = [i8::MIN; INNER];
            *out = [0; INNER];
            for (r, row) in block.iter().enumerate() {
                for ((o, b), &v) in out.iter_mut().zip(best.iter_mut()).zip(row) {
                    // The first row always wins, so a row of i8::MIN gives 0.
                    if r == 0 || v > *b {
                        *b = v;
                        *o = r as i8;
                    }
                }
            }
        }
    }
}
