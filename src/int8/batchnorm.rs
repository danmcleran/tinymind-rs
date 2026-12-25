//! Standalone int8 batch normalization, ported from tinymind (C++)
//! `cpp/qbatchnorm.hpp`.
//!
//! A batch norm that follows a convolution is better folded into it on the
//! host ([`calibration::fold_batch_norm`](super::calibration::fold_batch_norm)),
//! which costs nothing at run time. These layers are for the ones that
//! cannot be folded (after a pool, between two operations that are not
//! convolutions): a per-channel affine map, one multiply and one add per
//! element.

use super::multiply_by_quantized_multiplier;

/// One channel's batch-norm parameters (C++ `QBatchNormChannelParams`): the
/// channel's scale `gamma / sqrt(variance + epsilon)` times the input scale
/// over the output scale as a Q0.31 `multiplier` and power-of-two `shift`,
/// and its offset `beta - scale * mean` on the output grid (`bias_addend`).
/// Built on the host by
/// [`calibration::build_batch_norm_params`](super::calibration::build_batch_norm_params).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QBatchNormChannelParams {
    /// Q0.31 multiplier.
    pub multiplier: i32,
    /// Power-of-two shift (positive divides, as in [`super::Requantizer`]).
    pub shift: i32,
    /// The channel's offset on the output grid.
    pub bias_addend: i32,
}

/// `saturate(mult_shift(x - zp_in) + bias_addend + zp_out)` for one element.
/// The sum is held at the ends of `i32`, where the C++ `int32_t` sum would be
/// undefined.
fn normalize(x: i8, p: &QBatchNormChannelParams, zp_in: i32, zp_out: i32, lo: i32, hi: i32) -> i8 {
    let centered = i32::from(x) - zp_in;
    let scaled = multiply_by_quantized_multiplier(centered, p.multiplier, p.shift);
    let mut v = scaled.saturating_add(p.bias_addend).saturating_add(zp_out);
    if v < lo {
        v = lo;
    }
    if v > hi {
        v = hi;
    }
    v as i8
}

/// Normalize every row of `C` channels.
fn normalize_rows<const C: usize>(
    params: &[QBatchNormChannelParams; C],
    zero_points: (i8, i8),
    range: (i8, i8),
    input: &[[i8; C]],
    output: &mut [[i8; C]],
) {
    let (zp_in, zp_out) = (i32::from(zero_points.0), i32::from(zero_points.1));
    let (lo, hi) = (i32::from(range.0), i32::from(range.1));
    for (row_in, row_out) in input.iter().zip(output.iter_mut()) {
        for ((x, y), p) in row_in.iter().zip(row_out.iter_mut()).zip(params) {
            *y = normalize(*x, p, zp_in, zp_out, lo, hi);
        }
    }
}

/// Batch normalization over an NHWC tensor of `C` channels (C++
/// `QBatchNorm2D`): `output = saturate(mult_shift(input - input_zero_point) +
/// bias_addend + output_zero_point)` with channel `c`'s parameters. The
/// height and width come from the arrays.
///
/// ```
/// use tinymind::int8::{QBatchNorm2D, QBatchNormChannelParams};
///
/// // Channel 0 halves (2^30 = 0.5 in Q0.31), channel 1 keeps its value
/// // and adds 10.
/// static PARAMS: [QBatchNormChannelParams; 2] = [
///     QBatchNormChannelParams { multiplier: 1 << 30, shift: 0, bias_addend: 0 },
///     QBatchNormChannelParams { multiplier: 1 << 30, shift: -1, bias_addend: 10 },
/// ];
/// let bn = QBatchNorm2D { params: &PARAMS, input_zero_point: 0, output_zero_point: 0, qmin: -128, qmax: 127 };
/// let mut out = [[[0i8; 2]; 1]; 1];
/// bn.forward(&[[[40, 40]]], &mut out);
/// assert_eq!(out, [[[20, 50]]]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QBatchNorm2D<'a, const C: usize> {
    /// Per-channel parameters.
    pub params: &'a [QBatchNormChannelParams; C],
    /// The input's zero point.
    pub input_zero_point: i8,
    /// The output's zero point.
    pub output_zero_point: i8,
    /// Lowest output value.
    pub qmin: i8,
    /// Highest output value.
    pub qmax: i8,
}

impl<const C: usize> QBatchNorm2D<'_, C> {
    /// Normalize `input` into `output`.
    pub fn forward<const H: usize, const W: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; W]; H],
    ) {
        const {
            assert!(
                C > 0 && H > 0 && W > 0,
                "QBatchNorm2D needs a non-empty tensor"
            )
        };
        for (rows_in, rows_out) in input.iter().zip(output.iter_mut()) {
            normalize_rows(
                self.params,
                (self.input_zero_point, self.output_zero_point),
                (self.qmin, self.qmax),
                rows_in,
                rows_out,
            );
        }
    }
}

/// Batch normalization over `[length][C]` rows (C++ `QBatchNorm1D`), for a
/// batch norm after the spatial axes have been pooled away; the same
/// arithmetic as [`QBatchNorm2D`].
#[derive(Clone, Copy, Debug)]
pub struct QBatchNorm1D<'a, const C: usize> {
    /// Per-channel parameters.
    pub params: &'a [QBatchNormChannelParams; C],
    /// The input's zero point.
    pub input_zero_point: i8,
    /// The output's zero point.
    pub output_zero_point: i8,
    /// Lowest output value.
    pub qmin: i8,
    /// Highest output value.
    pub qmax: i8,
}

impl<const C: usize> QBatchNorm1D<'_, C> {
    /// Normalize `input` into `output`.
    pub fn forward<const L: usize>(&self, input: &[[i8; C]; L], output: &mut [[i8; C]; L]) {
        const { assert!(C > 0 && L > 0, "QBatchNorm1D needs a non-empty tensor") };
        normalize_rows(
            self.params,
            (self.input_zero_point, self.output_zero_point),
            (self.qmin, self.qmax),
            input,
            output,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_and_two_dimensional_forms_agree() {
        let params = [
            QBatchNormChannelParams {
                multiplier: 1_500_000_000,
                shift: 1,
                bias_addend: -7,
            },
            QBatchNormChannelParams {
                multiplier: 1_100_000_000,
                shift: -2,
                bias_addend: 300,
            },
            QBatchNormChannelParams {
                multiplier: -900_000_000,
                shift: 0,
                bias_addend: 3,
            },
        ];
        let input: [[[i8; 3]; 4]; 2] = core::array::from_fn(|h| {
            core::array::from_fn(|w| {
                core::array::from_fn(|c| ((h * 53 + w * 31 + c * 17) as i32 * 7 - 128) as i8)
            })
        });
        let two = QBatchNorm2D {
            params: &params,
            input_zero_point: -3,
            output_zero_point: 5,
            qmin: -100,
            qmax: 90,
        };
        let one = QBatchNorm1D {
            params: &params,
            input_zero_point: -3,
            output_zero_point: 5,
            qmin: -100,
            qmax: 90,
        };
        let mut out2 = [[[0i8; 3]; 4]; 2];
        two.forward(&input, &mut out2);
        let flat: [[i8; 3]; 8] = core::array::from_fn(|i| input[i / 4][i % 4]);
        let mut out1 = [[0i8; 3]; 8];
        one.forward(&flat, &mut out1);
        for i in 0..8 {
            assert_eq!(out1[i], out2[i / 4][i % 4]);
        }
        // The direct formula, element by element.
        for (x, y) in flat.iter().zip(&out1) {
            for c in 0..3 {
                let p = params[c];
                let v =
                    multiply_by_quantized_multiplier(i32::from(x[c]) + 3, p.multiplier, p.shift)
                        + p.bias_addend
                        + 5;
                assert_eq!(i32::from(y[c]), v.clamp(-100, 90));
            }
        }
    }
}
