//! Data movement without arithmetic, ported from tinymind (C++)
//! `cpp/qlayout.hpp`: one slice along an axis (TFLite's SLICE, STRIDED_SLICE
//! with unit strides, and each output of SPLIT / SPLIT_V) and a 4-D
//! transpose (TRANSPOSE). Nothing is
//! rescaled: TFLite copies the stored values, so input and output share a
//! grid. Generic over the element type (`i8` or `i16`). Re-exported from
//! [`int8`](super).

/// One slice along an axis (C++ `QSlice`): the input viewed as
/// `[OUTER][AXIS][INNER]`, the output `[OUTER][LEN][INNER]` taken from
/// `OFFSET` along the axis. Any contiguous slice along one axis of an N-D
/// tensor has this form: `OUTER` is the product of the dimensions before the
/// axis, `INNER` the product of those after it. A SPLIT into k pieces is k of
/// these over the same input. `OFFSET + LEN` must not pass the axis (a
/// compile error otherwise).
///
/// ```
/// use tinymind::int8::QSlice;
///
/// // The last of three time steps of two features, as a Keras LSTM without
/// // `return_sequences` reads its output: [1][3][2] -> [1][1][2].
/// let x = [[[1i8, 2], [3, 4], [5, 6]]];
/// let mut y = [[[0i8; 2]; 1]; 1];
/// QSlice::<2>.forward(&x, &mut y);
/// assert_eq!(y, [[[5, 6]]]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QSlice<const OFFSET: usize>;

impl<const OFFSET: usize> QSlice<OFFSET> {
    /// Copy the slice of `input` into `output`.
    pub fn forward<
        T: Copy,
        const OUTER: usize,
        const AXIS: usize,
        const INNER: usize,
        const LEN: usize,
    >(
        &self,
        input: &[[[T; INNER]; AXIS]; OUTER],
        output: &mut [[[T; INNER]; LEN]; OUTER],
    ) {
        const {
            assert!(
                INNER > 0 && LEN > 0 && OFFSET <= AXIS && LEN <= AXIS - OFFSET,
                "QSlice: the slice must lie inside the axis"
            )
        };
        for (out, rows) in output.iter_mut().zip(input) {
            for (o, row) in out.iter_mut().zip(rows.iter().skip(OFFSET)) {
                *o = *row;
            }
        }
    }
}

/// A 4-D transpose (C++ `QTranspose`, TFLite TRANSPOSE) of a tensor of
/// dimensions `D0 x D1 x D2 x D3` stored flat: output dimension `k` is input
/// dimension `Pk`, so `out[i0][i1][i2][i3]` is the input element whose index
/// along dimension `Pk` is `ik`. A tensor of lower rank is padded with
/// leading 1s and its permutation with the identity on them. `P0..P3` must
/// be a permutation of `0..3` and `N` the product of the dimensions (a
/// compile error otherwise). Generic over the element type.
///
/// ```
/// use tinymind::int8::QTranspose;
///
/// // A 2x3 matrix transposed: dimensions 1x1x2x3, permutation 0, 1, 3, 2.
/// let x = [1i8, 2, 3, 4, 5, 6];
/// let mut y = [0i8; 6];
/// QTranspose::<1, 1, 2, 3, 0, 1, 3, 2>.forward(&x, &mut y);
/// assert_eq!(y, [1, 4, 2, 5, 3, 6]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QTranspose<
    const D0: usize,
    const D1: usize,
    const D2: usize,
    const D3: usize,
    const P0: usize,
    const P1: usize,
    const P2: usize,
    const P3: usize,
>;

impl<
    const D0: usize,
    const D1: usize,
    const D2: usize,
    const D3: usize,
    const P0: usize,
    const P1: usize,
    const P2: usize,
    const P3: usize,
> QTranspose<D0, D1, D2, D3, P0, P1, P2, P3>
{
    /// Copy `input` into `output` with its dimensions permuted.
    pub fn forward<T: Copy, const N: usize>(&self, input: &[T; N], output: &mut [T; N]) {
        const {
            assert!(
                P0 < 4
                    && P1 < 4
                    && P2 < 4
                    && P3 < 4
                    && P0 != P1
                    && P0 != P2
                    && P0 != P3
                    && P1 != P2
                    && P1 != P3
                    && P2 != P3,
                "QTranspose: P0..P3 must be a permutation of 0..3"
            );
            assert!(
                D0 > 0 && D1 > 0 && D2 > 0 && D3 > 0,
                "QTranspose: every dimension must be positive"
            );
            assert!(
                match D0.checked_mul(D1) {
                    Some(a) => match a.checked_mul(D2) {
                        Some(b) => match b.checked_mul(D3) {
                            Some(c) => c == N,
                            None => false,
                        },
                        None => false,
                    },
                    None => false,
                },
                "QTranspose: N must be D0 * D1 * D2 * D3"
            );
        };
        let dims = [D0, D1, D2, D3];
        // The input step of each output dimension.
        let strides = [D1 * D2 * D3, D2 * D3, D3, 1];
        let (n0, n1, n2) = (dims[P0], dims[P1], dims[P2]);
        let (s0, s1, s2, s3) = (strides[P0], strides[P1], strides[P2], strides[P3]);
        let mut out = output.iter_mut();
        for i0 in 0..n0 {
            for i1 in 0..n1 {
                for i2 in 0..n2 {
                    let base = i0 * s0 + i1 * s1 + i2 * s2;
                    let row = input.iter().skip(base).step_by(s3);
                    for (o, &v) in out.by_ref().zip(row).take(dims[P3]) {
                        *o = v;
                    }
                }
            }
        }
    }
}
