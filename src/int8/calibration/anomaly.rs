//! The Gaussian detectors and the reconstruction error.

use super::error::{CalibrationError, check_finite, check_scale, zero_point};
use super::scales::{round_to_i32, round_to_range};
use crate::int8::{
    QDiagGaussianAnomaly, QGaussianAnomaly, QReconstructionError, Quantization, ReconstructionValue,
};

/// The tables of a [`QDiagGaussianAnomaly`], from [`build_diag_gaussian_anomaly`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiagGaussianParams<const F: usize, const K: usize> {
    /// The means of each component on the features' int8 grid.
    pub means: [[i8; F]; K],
    /// `2^24 / (2 sigma^2)` per component and feature, sigma in LSBs.
    pub precision: [[u32; F]; K],
    /// One bias per component, in Q8.
    pub bias: [i32; K],
}

impl<const F: usize, const K: usize> DiagGaussianParams<F, K> {
    /// The detector, borrowing these tables.
    pub fn model(&self) -> QDiagGaussianAnomaly<'_, F, K> {
        QDiagGaussianAnomaly {
            means: &self.means,
            precision: &self.precision,
            bias: &self.bias,
        }
    }
}

/// The tables of a [`QGaussianAnomaly`], from [`build_gaussian_anomaly`].
/// `W = F * (F + 1) / 2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussianParams<const F: usize, const K: usize, const W: usize> {
    /// Per component, the lower triangle of its whitening matrix, row by row.
    pub whitening: [[i16; W]; K],
    /// Per component and feature, the whitened mean.
    pub offset: [[i32; F]; K],
    /// Per component, the shift that takes the sum of squares to Q8.
    pub shift: [u8; K],
    /// One bias per component, in Q8.
    pub bias: [i32; K],
}

impl<const F: usize, const K: usize, const W: usize> GaussianParams<F, K, W> {
    /// The detector, borrowing these tables.
    pub fn model(&self) -> QGaussianAnomaly<'_, F, K, W> {
        QGaussianAnomaly {
            whitening: &self.whitening,
            offset: &self.offset,
            shift: &self.shift,
            bias: &self.bias,
        }
    }
}

/// Build [`QDiagGaussianAnomaly`] tables from a float fit. An error if the fit has no usable tables: `input`'s
/// scale is not a positive finite number, a weight is negative, infinite or a NaN, a mean is not
/// finite on the grid, a floored variance is not a positive finite number, or
/// `min_variance_lsb2` is a NaN. A weight of 0 gives a component that never wins.
///
/// - `means`, `variances`: per component and feature, in the features' real
///   units (scikit-learn: `means_` and `covariances_` with
///   `covariance_type="diag"`)
/// - `weights`: the mixture weights `pi_k` (`weights_`)
/// - `input`: the features' int8 grid
/// - `min_variance_lsb2`: floor on every variance in LSB^2, so a feature that
///   barely moved in the fit does not dominate the score (0.25, half an LSB,
///   is a reasonable floor)
///
/// Means are rounded onto the grid (so a mean is off by up to half an LSB);
/// the bias uses the floored variances.
///
/// ```
/// use tinymind::int8::Quantization;
/// use tinymind::int8::calibration::build_diag_gaussian_anomaly;
///
/// let grid = Quantization::new(0.1, 0);
/// let params =
///     build_diag_gaussian_anomaly(&[[0.5]], &[[0.01]], &[1.0], grid, 0.25).unwrap();
/// assert_eq!(params.means, [[5]]);
/// assert_eq!(params.precision, [[8388608]]); // variance 1 LSB^2
/// let model = params.model();
/// assert_eq!(model.score(&[5]) - model.score(&[7]), -2 * 256);
/// // A fit that failed:
/// assert!(build_diag_gaussian_anomaly(&[[0.5]], &[[0.01]], &[f64::NAN], grid, 0.25).is_err());
/// ```
#[doc(alias = "buildQDiagGaussianAnomaly")]
pub fn build_diag_gaussian_anomaly<const F: usize, const K: usize>(
    means: &[[f64; F]; K],
    variances: &[[f64; F]; K],
    weights: &[f64; K],
    input: Quantization,
    min_variance_lsb2: f64,
) -> Result<DiagGaussianParams<F, K>, CalibrationError> {
    let pi = core::f64::consts::PI;
    let scale = f64::from(input.scale);
    check_scale("input scale", input.scale)?;
    if min_variance_lsb2.is_nan() {
        return Err(CalibrationError::new(
            "min_variance_lsb2",
            f64::NAN,
            "a number",
        ));
    }
    check_mixture_weights(weights)?;
    let mut means_out = [[0i8; F]; K];
    let mut precision_out = [[0u32; F]; K];
    let mut bias_out = [0i32; K];
    for k in 0..K {
        let mut b = -weights[k].ln();
        for f in 0..F {
            let mean_lsb = means[k][f] / scale;
            let mut variance_lsb = variances[k][f] / (scale * scale);
            if variance_lsb < min_variance_lsb2 {
                variance_lsb = min_variance_lsb2;
            }
            check_finite("a mean in steps of the grid", &[mean_lsb])?;
            check_scale("a floored variance in LSB^2", variance_lsb)?;
            let q = mean_lsb.round() + f64::from(input.zero_point);
            means_out[k][f] = round_to_range(q, -128, 127) as i8;
            let p = (16_777_216.0 / (2.0 * variance_lsb)).round();
            precision_out[k][f] = p.clamp(1.0, 4_294_967_295.0) as u32;

            b += 0.5 * (2.0 * pi * variance_lsb * scale * scale).ln();
        }
        bias_out[k] = round_to_i32(b * 256.0);
    }
    Ok(DiagGaussianParams {
        means: means_out,
        precision: precision_out,
        bias: bias_out,
    })
}

/// Build [`QGaussianAnomaly`] tables from a float fit. An error if a regularized covariance is not
/// positive definite and finite, a whitening matrix needs a scale below 2^4 (a variance
/// below about 2^-22 LSB^2), `input`'s scale is not a positive finite number, a weight is
/// negative, infinite or a NaN, or a mean is not finite on the grid or makes an offset
/// overflow an `f64`. A weight of 0 gives a component that never wins.
///
/// - `means`: per component and feature, in the features' real units
///   (scikit-learn: `means_` with `covariance_type="full"`)
/// - `covariances`: per component, the `F x F` covariance matrix in real
///   units squared (`covariances_`); only the lower triangles are read
/// - `weights`: the mixture weights `pi_k` (`weights_`)
/// - `input`: the features' int8 grid
/// - `regularization_lsb2`: added to every variance, in LSB^2, before the
///   factorization, so a direction the fit barely saw moving does not
///   dominate the score (scikit-learn's `reg_covar`, in grid units).
///   Features that sum to a constant leave the covariance singular and need
///   it; 0.01 is a reasonable value for int8 features.
///
/// Each `W_k` is scaled by `2^s_k`, the largest power of two (up to 2^30)
/// that keeps all of its entries in `i16`; a mean far off the grid has its
/// offsets clamped to ±2^30. `W` is `F * (F + 1) / 2`.
///
/// ```
/// use tinymind::int8::Quantization;
/// use tinymind::int8::calibration::build_gaussian_anomaly;
///
/// // Two features that move together: x1 = x0 plus a little noise.
/// let params = build_gaussian_anomaly::<2, 1, 3>(
///     &[[0.0, 0.0]],
///     &[[[1.0, 0.99], [0.99, 1.0]]],
///     &[1.0],
///     Quantization::new(0.1, 0),
///     0.01,
/// )
/// .unwrap();
/// let model = params.model();
/// // Both features 10 LSB up is usual; one up and one down is not (about
/// // 100 nats more: 10 sqrt(2) LSB across a direction with variance 1 LSB^2).
/// let (usual, unusual) = (model.score(&[10, 10]), model.score(&[10, -10]));
/// assert!(unusual - usual > 95 * 256);
/// ```
#[doc(alias = "buildQGaussianAnomaly")]
pub fn build_gaussian_anomaly<const F: usize, const K: usize, const W: usize>(
    means: &[[f64; F]; K],
    covariances: &[[[f64; F]; F]; K],
    weights: &[f64; K],
    input: Quantization,
    regularization_lsb2: f64,
) -> Result<GaussianParams<F, K, W>, CalibrationError> {
    const { assert!(W == F * (F + 1) / 2, "W must be F * (F + 1) / 2") };
    let pi = core::f64::consts::PI;
    let scale = f64::from(input.scale);
    check_scale("input scale", input.scale)?;
    check_mixture_weights(weights)?;
    let at = |i: usize, j: usize| i * (i + 1) / 2 + j;
    let pow2 = |s: i32| f64::from_bits(((1023 + s) as u64) << 52);
    let mut whitening_out = [[0i16; W]; K];
    let mut offset_out = [[0i32; F]; K];
    let mut shift_out = [0u8; K];
    let mut bias_out = [0i32; K];
    // Packed lower triangles: L in LSB units, its inverse in 1/LSB.
    let mut l = [0f64; W];
    let mut inv = [0f64; W];
    for k in 0..K {
        let sigma = &covariances[k];
        // Cholesky, Sigma / scale^2 + reg I = L L^T.
        let mut log_determinant = 0.0; // of the covariance in real units
        for i in 0..F {
            for j in 0..=i {
                let mut v = sigma[i][j] / (scale * scale);
                if i == j {
                    v += regularization_lsb2;
                }
                for m in 0..j {
                    v -= l[at(i, m)] * l[at(j, m)];
                }
                if i == j {
                    check_scale("a pivot of a regularized covariance", v)?;
                    l[at(i, i)] = v.sqrt();
                    log_determinant += (v * scale * scale).ln();
                } else {
                    l[at(i, j)] = v / l[at(j, j)];
                }
            }
        }
        // W = L^-1, lower triangular, by forward substitution per column.
        for j in 0..F {
            inv[at(j, j)] = 1.0 / l[at(j, j)];
            for i in j + 1..F {
                let mut v = 0.0;
                for m in j..i {
                    v += l[at(i, m)] * inv[at(m, j)];
                }
                inv[at(i, j)] = -v / l[at(i, i)];
            }
        }
        // One scale for the whole matrix: the largest power of two (up to
        // 2^30) that keeps every entry in i16.
        let mut largest = 0.0f64;
        for &e in &inv {
            if e.abs() > largest {
                largest = e.abs();
            }
        }
        let mut s = 30;
        while s >= 4 && (largest * pow2(s)).round() > 32767.0 {
            s -= 1;
        }
        if s < 4 {
            let must_be = "small enough for 16 bits: the variance is too small";
            let argument = "a whitening entry";
            return Err(CalibrationError::new(argument, largest, must_be));
        }
        for i in 0..F {
            let mut o = 0.0;
            for j in 0..=i {
                let q = (inv[at(i, j)] * pow2(s)).round();
                whitening_out[k][at(i, j)] = q as i16;
                o += q * (means[k][j] / scale + f64::from(input.zero_point));
            }
            // Every mean enters the row of its own feature, whose diagonal
            // entry may have rounded to 0: 0 times infinity is a NaN.
            check_finite("an offset", &[o])?;
            let limit = 1 << 30;
            offset_out[k][i] = round_to_range(o, -limit, limit);
        }
        shift_out[k] = (2 * s - 7) as u8;
        let b = -weights[k].ln() + 0.5 * (F as f64 * (2.0 * pi).ln() + log_determinant);
        bias_out[k] = round_to_i32(b * 256.0);
    }
    Ok(GaussianParams {
        whitening: whitening_out,
        offset: offset_out,
        shift: shift_out,
        bias: bias_out,
    })
}

/// Build a [`QReconstructionError`] from the grids of an autoencoder's input and output.
///
/// An error when a scale is not a positive finite number, when `T` cannot hold a zero
/// point, when the input's
/// scale is more than 8 times the output's (the output cannot then cover the
/// input's range, so the network cannot copy it), or when it is less than
/// 2^-21 of it.
///
/// ```
/// use tinymind::int8::Quantization;
/// use tinymind::int8::calibration::build_reconstruction_error;
///
/// // Pixels on a 1/255 grid, and a sigmoid's 1/256 grid.
/// let pixels = Quantization::new(1.0 / 255.0, -128);
/// let sigmoid = Quantization::new(1.0 / 256.0, -128);
/// let model = build_reconstruction_error::<i8>(pixels, sigmoid).unwrap();
/// assert_eq!(model.multiplier, 1_052_688);
/// // 254 / 255 is 254.996 output steps, which the sigmoid writes as 255.
/// assert_eq!(model.score(&[-128, 126], &[-128, 127]), 0);
/// let coarse = Quantization::new(1.0, 0);
/// assert!(build_reconstruction_error::<i8>(coarse, sigmoid).is_err()); // 256 to 1
/// ```
#[doc(alias = "buildQReconstructionError")]
pub fn build_reconstruction_error<T: ReconstructionValue>(
    input: Quantization,
    output: Quantization,
) -> Result<QReconstructionError<T>, CalibrationError> {
    check_scale("input scale", input.scale)?;
    check_scale("output scale", output.scale)?;
    let input_zero_point = zero_point("input zero point", input.zero_point)?;
    let output_zero_point = zero_point("output zero point", output.zero_point)?;
    let m = (1_048_576.0 * f64::from(input.scale) / f64::from(output.scale) + 0.5).floor();
    if !(1.0..=8_388_608.0).contains(&m) {
        let ratio = f64::from(input.scale) / f64::from(output.scale);
        let argument = "input scale / output scale";
        return Err(CalibrationError::new(argument, ratio, "from 2^-21 to 8"));
    }
    Ok(QReconstructionError {
        multiplier: m as i32,
        input_zero_point,
        output_zero_point,
    })
}

/// An error for the first mixture weight that is negative or not finite.
fn check_mixture_weights(weights: &[f64]) -> Result<(), CalibrationError> {
    match weights.iter().find(|&&w| !(w >= 0.0 && w.is_finite())) {
        Some(&w) => Err(CalibrationError::new(
            "weights",
            w,
            "finite and not negative",
        )),
        None => Ok(()),
    }
}
