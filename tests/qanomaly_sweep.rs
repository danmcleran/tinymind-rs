// QKMeansAnomaly, QKMeansAnomalyTrainer, QDiagGaussianAnomaly,
// QGaussianAnomaly, QReconstructionError and
// calibration::build_diag_gaussian_anomaly / build_gaussian_anomaly /
// build_reconstruction_error against tinymind (C++)
// (cpp/qanomaly.hpp): scores on direct random tables, the trainer's state and
// scores after clustered streams (step caps, weighting on and off, the edge
// cases), both Gaussian scores on random and on built tables, and int8 and
// int16 reconstruction errors up to their saturation.
// tests/golden/qanomaly/stdout.txt is the output of
// scripts/cpp/anomaly_sweep.cpp (scripts/compare-with-cpp.sh rebuilds it and
// checks the golden is current); this file computes the same lines.
// The sweep itself is in tests/sweeps/qanomaly.rs, which bench/ also runs on
// Cortex-M.

#[path = "sweeps/qanomaly.rs"]
mod qanomaly;

use tinymind::int8::Quantization;
use tinymind::int8::calibration::{
    build_diag_gaussian_anomaly, build_gaussian_anomaly, build_reconstruction_error,
};

struct Host;

impl qanomaly::Calibrate for Host {
    fn full_gaussian<const F: usize, const K: usize, const W: usize>(
        &mut self,
        means: &[[f64; F]; K],
        covariances: &[[[f64; F]; F]; K],
        weights: &[f64; K],
        scale: f32,
        zero_point: i32,
        regularization: f64,
    ) -> Option<qanomaly::FullGaussian<F, K, W>> {
        build_gaussian_anomaly(
            means,
            covariances,
            weights,
            Quantization::new(scale, zero_point),
            regularization,
        )
        .ok()
        .map(|p| (p.whitening, p.offset, p.shift, p.bias))
    }

    fn builds(&self) -> bool {
        true
    }

    fn gaussian<const F: usize, const K: usize>(
        &mut self,
        means: &[[f64; F]; K],
        variances: &[[f64; F]; K],
        weights: &[f64; K],
        scale: f32,
        zero_point: i32,
        floor: f64,
    ) -> Option<qanomaly::Gaussian<F, K>> {
        build_diag_gaussian_anomaly(
            means,
            variances,
            weights,
            Quantization::new(scale, zero_point),
            floor,
        )
        .ok()
        .map(|p| (p.means, p.precision, p.bias))
    }
}

#[test]
fn anomaly_sweep_matches_cpp() {
    let mut out = String::new();
    qanomaly::run(&mut out, &mut Host);
    qanomaly::reconstruction_builds(&mut out, |a, b| {
        let narrow = build_reconstruction_error::<i8>(
            Quantization::new(a, i8::MIN.into()),
            Quantization::new(b, i8::MAX.into()),
        )
        .ok()
        .map(|m| m.multiplier);
        let wide = build_reconstruction_error::<i16>(
            Quantization::new(a, i16::MIN.into()),
            Quantization::new(b, i16::MAX.into()),
        )
        .ok()
        .map(|m| m.multiplier);
        assert_eq!(narrow, wide);
        narrow
    });
    let golden = include_str!("golden/qanomaly/stdout.txt");
    for (n, (got, want)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "line {}", n + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}
