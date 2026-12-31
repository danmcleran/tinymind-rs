//! Int8 batched matrix multiply of two activations, ported from
//! tinymind (C++) `cpp/qbatchmatmul.hpp`: TFLite's BATCH_MATMUL (the `Q K^T` and
//! `weights V` products of an attention layer). Re-exported from
//! [`int8`](super).

use super::Requantizer;

/// `out[b][i][j] = requantize(sum_k (lhs[b][i][k] - lhs_zero_point) *
/// (rhs[b][k][j] - rhs_zero_point))` (C++ `QBatchMatMul`, TFLite
/// BATCH_MATMUL), one requantizer for `scale_lhs * scale_rhs / scale_out`
/// with the output zero point and range: TensorFlow Lite Micro's reference
/// kernel, bit for bit (TensorFlow Lite Micro built to round the same way, see the
/// [`int8`](crate::int8#equivalence-with-tinymind-c) module).
///
/// `ADJ_X`: `lhs` is stored transposed, `[b][k][i]`; `ADJ_Y`: `rhs` is
/// stored transposed, `[b][j][k]`. The sizes come from the arrays: `lhs` is
/// `[LB][M][K]` (`[LB][K][M]` with `ADJ_X`), `rhs` `[RB][K][N]` (`[RB][N][K]`
/// with `ADJ_Y`) and the output `[B][M][N]`; each operand holds `B`
/// matrices or one, which every batch reads (TFLite's broadcast of a batch
/// dimension of 1). Sizes that do not agree, or `K` above 33,025 (where the
/// `i32` sum could overflow), are a compile error.
///
/// ```
/// use tinymind::int8::{QBatchMatMul, Requantizer};
///
/// // [1 2; 3 4] x [5 6; 7 8] = [19 22; 43 50], halved.
/// let layer = QBatchMatMul::<false, false> {
///     lhs_zero_point: 0,
///     rhs_zero_point: 0,
///     output_requantizer: Requantizer { multiplier: 1 << 30, shift: 0, zero_point: 0, qmin: -128, qmax: 127 },
/// };
/// let mut y = [[[0i8; 2]; 2]; 1];
/// layer.forward(&[[[1, 2], [3, 4]]], &[[[5, 6], [7, 8]]], &mut y);
/// assert_eq!(y, [[[10, 11], [22, 25]]]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QBatchMatMul<const ADJ_X: bool = false, const ADJ_Y: bool = false> {
    /// Zero point of the left operand.
    pub lhs_zero_point: i8,
    /// Zero point of the right operand.
    pub rhs_zero_point: i8,
    /// Rescales each sum to the output.
    pub output_requantizer: Requantizer,
}

impl<const ADJ_X: bool, const ADJ_Y: bool> QBatchMatMul<ADJ_X, ADJ_Y> {
    /// Multiply each batch's matrices into `output`.
    pub fn forward<
        const LB: usize,
        const LO: usize,
        const LI: usize,
        const RB: usize,
        const RO: usize,
        const RI: usize,
        const B: usize,
        const M: usize,
        const N: usize,
    >(
        &self,
        lhs: &[[[i8; LI]; LO]; LB],
        rhs: &[[[i8; RI]; RO]; RB],
        output: &mut [[[i8; N]; M]; B],
    ) {
        const {
            let (m, k) = if ADJ_X { (LI, LO) } else { (LO, LI) };
            let (kr, n) = if ADJ_Y { (RI, RO) } else { (RO, RI) };
            assert!(
                B > 0 && M > 0 && N > 0 && k > 0,
                "QBatchMatMul: every dimension must be positive"
            );
            assert!(
                m == M && n == N && k == kr,
                "QBatchMatMul: the operands' sizes do not agree with the output's"
            );
            assert!(
                (LB == B || LB == 1) && (RB == B || RB == 1),
                "QBatchMatMul: each operand holds every batch or one"
            );
            assert!(k <= 33025, "QBatchMatMul: the i32 sum could overflow");
        };
        let zl = i32::from(self.lhs_zero_point);
        let zr = i32::from(self.rhs_zero_point);
        // Element (i, k) of lhs and (k, j) of rhs, as strides into each
        // matrix read flat.
        let k_len = if ADJ_X { LO } else { LI };
        let (li, lk) = if ADJ_X { (1, M) } else { (k_len, 1) };
        let (rk, rj) = if ADJ_Y { (1, k_len) } else { (N, 1) };
        for (b, out) in output.iter_mut().enumerate() {
            let (Some(l), Some(r)) = (
                lhs.get(if LB == 1 { 0 } else { b }),
                rhs.get(if RB == 1 { 0 } else { b }),
            ) else {
                continue;
            };
            let (l, r) = (l.as_flattened(), r.as_flattened());
            for (i, row) in out.iter_mut().enumerate() {
                for (j, o) in row.iter_mut().enumerate() {
                    let mut acc = 0i32;
                    for k in 0..k_len {
                        let x = l.get(i * li + k * lk).map_or(0, |&v| i32::from(v) - zl);
                        let y = r.get(k * rk + j * rj).map_or(0, |&v| i32::from(v) - zr);
                        acc = acc.wrapping_add(x.wrapping_mul(y));
                    }
                    *o = self.output_requantizer.apply(acc);
                }
            }
        }
    }
}
