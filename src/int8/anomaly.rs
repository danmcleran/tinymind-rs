//! Anomaly scores for int8 feature vectors, ported from tinymind (C++)
//! `cpp/qanomaly.hpp`: how far a sample sits from the "normal" data a model
//! was fitted to.
//!
//! - [`QKMeansAnomaly`]: the distance to the nearest of `K` centroids, in units
//!   of that cluster's mean squared radius.
//! - [`QKMeansAnomalyTrainer`]: learns those centroids, the feature weights and
//!   the radii on the device, one sample at a time, with no float and no
//!   buffered data.
//! - [`QDiagGaussianAnomaly`]: the negative log-likelihood under a mixture of
//!   `K` diagonal Gaussians (hard assignment: the best component), fitted on
//!   the host and built by
//!   [`calibration::build_diag_gaussian_anomaly`](super::calibration::build_diag_gaussian_anomaly)
//!   (`std` feature).
//! - [`QGaussianAnomaly`]: the same with full covariance matrices, built by
//!   [`calibration::build_gaussian_anomaly`](super::calibration::build_gaussian_anomaly):
//!   it also sees a sample that breaks the correlations between features
//!   while each feature stays in its usual range.
//! - [`QReconstructionError`]: how far an autoencoder's output is from its
//!   input, the root mean squared error between the two, each on its own int8
//!   or int16 grid. The importers write one into the module they generate
//!   with `reconstruction=True`, and
//!   [`calibration::build_reconstruction_error`](super::calibration::build_reconstruction_error)
//!   makes one from two grids.
//!
//! For the first four, the features are any int8 vector on a fixed affine grid: log-mel bands
//! from [`QLogMelSpectrogram`](super::QLogMelSpectrogram) requantized to int8,
//! an int8 network's embedding, or quantized sensor readings. A higher score
//! is more anomalous; a deployment compares it with a threshold chosen on
//! normal data (for example the largest score seen on held-out normal samples
//! times a margin). Integer arithmetic only.

pub(crate) mod gaussian;
pub(crate) mod kmeans;
mod reconstruction;
#[cfg(test)]
mod tests;

pub use gaussian::{QDiagGaussianAnomaly, QGaussianAnomaly};
pub use kmeans::{QKMeansAnomaly, QKMeansAnomalyTrainer};
pub use reconstruction::{QReconstructionError, ReconstructionValue};

/// Checks the C++ `static_assert`s: at least one feature and one cluster, and
/// few enough features that a weighted distance fits 64 bits.
const fn check<const F: usize, const K: usize>() {
    assert!(F > 0, "at least one feature");
    assert!(K > 0, "at least one cluster or component");
    assert!(F <= 65536, "too many features for a 64-bit distance");
}
