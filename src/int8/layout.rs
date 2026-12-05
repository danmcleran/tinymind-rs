//! Data movement without arithmetic, ported from tinymind (C++)
//! `cpp/qlayout.hpp`: one slice along an axis (TFLite's SLICE, STRIDED_SLICE
//! with unit strides, and each output of SPLIT / SPLIT_V). Nothing is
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
