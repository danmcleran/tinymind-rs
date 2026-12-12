// The features workload of tinymind (C++)'s on-board benchmark
// (benchmarks/tier1_onboard: log-mel, MFCC, k-means and both Gaussian scores,
// k-means learning) on the host: every table this crate's calibration builds
// (the window, twiddles, mel filters, DCT, the k-means model a device would
// learn and calibrate, the Gaussian mixture, the full-covariance Gaussian)
// must equal the one tinymind
// (C++)'s gen_tables.cpp wrote, and every workload hash must equal its hash.
// tests/golden/features/tables.h is gen_tables.cpp's output, unchanged
// (scripts/compare-with-cpp.sh rebuilds it and checks the golden is
// current); bench/src/features.rs runs the same workload on the boards from
// that header's tables.

#[path = "sweeps/features_bench.rs"]
mod features_bench;

use features_bench::*;
use tinymind::int8::calibration::{
    build_dct_matrix, build_diag_gaussian_anomaly, build_fft_twiddles, build_gaussian_anomaly,
    build_hann_window, build_mel_filterbank,
};

/// The values of `static const <type> <name>[n] = {...};` in the golden.
fn array(header: &str, name: &str) -> Vec<i64> {
    let line = header
        .lines()
        .find(|l| l.contains(&format!(" {name}[")))
        .unwrap_or_else(|| panic!("{name} not in the golden"));
    let body = line.split('{').nth(1).unwrap().split('}').next().unwrap();
    body.split(',').map(|v| v.trim().parse().unwrap()).collect()
}

fn hash(header: &str, name: &str) -> u32 {
    let line = header
        .lines()
        .find(|l| l.starts_with(&format!("#define {name} ")))
        .unwrap_or_else(|| panic!("{name} not in the golden"));
    u32::from_str_radix(
        line.rsplit(' ')
            .next()
            .unwrap()
            .trim_start_matches("0x")
            .trim_end_matches('u'),
        16,
    )
    .unwrap()
}

fn same<T: Copy + Into<i64>>(header: &str, name: &str, ours: &[T]) {
    let ours: Vec<i64> = ours.iter().map(|&v| v.into()).collect();
    assert_eq!(ours, array(header, name), "{name}");
}

#[test]
fn features_tables_and_hashes_match_cpp() {
    let header = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/features/tables.h"
    ))
    .unwrap();

    // Log-mel front end: 256 samples at 3.2 kHz, 32 bands from 5 to 1600 Hz.
    let window = build_hann_window::<MEL_N>(true);
    let (cos, sin) = build_fft_twiddles::<MEL_N, HALF>();
    let fb = build_mel_filterbank::<MEL_N, BANDS, { 2 * BINS }>(3200.0, 5.0, 1600.0).unwrap();
    let dct = build_dct_matrix::<BANDS, COEFFS>();
    same(&header, "kWindow", &window);
    same(&header, "kTwCos", &cos);
    same(&header, "kTwSin", &sin);
    same(&header, "kBandStart", &fb.band_start);
    same(&header, "kBandLength", &fb.band_length);
    same(&header, "kMelWeights", fb.weights());
    same(&header, "kDct", dct.as_flattened());
    let mel: Mel<'_> = Mel {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &fb.band_start,
        band_length: &fb.band_length,
        weights: fb.weights(),
        preemphasis: PREEMPHASIS,
        log_floor: -32768,
    };
    let mfcc: Mfcc<'_> = Mfcc { dct: &dct };

    // k-means, trained and calibrated as a device would.
    let mut trainer = Box::new(Trainer::new());
    for s in 0..400 {
        trainer.learn(&make_features(1000 + s));
    }
    for s in 0..200 {
        trainer.calibrate(&make_features(5000 + s));
    }
    let centroids = *trainer.centroids();
    let inv = *trainer.model().inv_radius_sq;
    let weights = *trainer.feature_weights();
    same(&header, "kCentroids", centroids.as_flattened());
    same(&header, "kInvRadius", &inv);
    same(&header, "kFeatureWeight", &weights);
    let km: KMeans<'_> = KMeans {
        centroids: &centroids,
        inv_radius_sq: &inv,
        feature_weight: Some(&weights),
    };

    // A diagonal Gaussian mixture over the first COMPONENTS clusters.
    let means: [[f64; FEATURES]; COMPONENTS] =
        core::array::from_fn(|k| core::array::from_fn(|f| ((k * 37 + f * 11) % 160) as f64 - 80.0));
    let (g_means, g_precision, g_bias) = build_diag_gaussian_anomaly(
        &means,
        &[[85.0; FEATURES]; COMPONENTS],
        &[1.0 / COMPONENTS as f64; COMPONENTS],
        1.0,
        0,
        0.25,
    );
    same(&header, "kGaussMeans", g_means.as_flattened());
    same(&header, "kGaussPrecision", g_precision.as_flattened());
    same(&header, "kGaussBias", &g_bias);
    let gauss: Gaussian<'_> = Gaussian {
        means: &g_means,
        precision: &g_precision,
        bias: &g_bias,
    };

    // A full-covariance Gaussian fitted to the trainer's learning samples
    // (the population covariance, accumulated in gen_tables.cpp's order).
    let n = 400u32;
    let mut mean = [[0f64; FEATURES]; 1];
    let mut cov = Box::new([[[0f64; FEATURES]; FEATURES]; 1]);
    for s in 0..n {
        let x = make_features(1000 + s);
        for i in 0..FEATURES {
            mean[0][i] += f64::from(x[i]) / f64::from(n);
            for j in 0..FEATURES {
                cov[0][i][j] += f64::from(x[i]) * f64::from(x[j]) / f64::from(n);
            }
        }
    }
    for i in 0..FEATURES {
        for j in 0..FEATURES {
            cov[0][i][j] -= mean[0][i] * mean[0][j];
        }
    }
    let (f_whitening, f_offset, f_shift, f_bias) =
        build_gaussian_anomaly::<FEATURES, 1, WHITENING>(&mean, &cov, &[1.0], 1.0, 0, 0.01)
            .expect("the covariance is positive definite");
    same(&header, "kFullWhitening", f_whitening.as_flattened());
    same(&header, "kFullOffset", f_offset.as_flattened());
    same(&header, "kFullShift", &f_shift);
    same(&header, "kFullBias", &f_bias);
    let full: FullGaussian<'_> = FullGaussian {
        whitening: &f_whitening,
        offset: &f_offset,
        shift: &f_shift,
        bias: &f_bias,
    };

    let mut ws = Box::new(Workspace::new());
    let mut frame = [0i16; MEL_N];
    let [mel_hash, mfcc_hash] = hash_mel(&mel, &mfcc, &mut ws, &mut frame);
    let [kmeans_hash, gaussian_hash, full_hash] = hash_scores(&km, &gauss, &full);
    assert_eq!(mel_hash, hash(&header, "HASH_MEL"), "mel");
    assert_eq!(mfcc_hash, hash(&header, "HASH_MFCC"), "mfcc");
    assert_eq!(kmeans_hash, hash(&header, "HASH_KMEANS"), "kmeans");
    assert_eq!(gaussian_hash, hash(&header, "HASH_GAUSSIAN"), "gaussian");
    assert_eq!(
        full_hash,
        hash(&header, "HASH_FULL_GAUSSIAN"),
        "full gaussian"
    );

    // The board's learning sequence: warm up, then 33 learn() calls.
    trainer_warmup(&mut trainer);
    for r in 0..33u32 {
        run_learn(&mut trainer, &make_features(1 + r % FRAMES as u32));
    }
    assert_eq!(hash_trainer(&trainer), hash(&header, "HASH_LEARN"), "learn");
}
