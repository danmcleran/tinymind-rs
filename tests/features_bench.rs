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
// that header's tables. The same for its faults workload (IMG=faults, the
// vibration_faults example's front ends and classifiers) and
// bench/src/faults.rs.

#[path = "sweeps/faults_bench.rs"]
mod faults_bench;
#[path = "sweeps/features_bench.rs"]
mod features_bench;

use faults_bench::*;
use features_bench::*;
use tinymind::int8::Quantization;
use tinymind::int8::bands_from_edges;
use tinymind::int8::calibration::{
    build_band_edges_from_hz, build_dct_matrix, build_diag_gaussian_anomaly, build_fft_twiddles,
    build_gaussian_anomaly, build_hann_window, build_mel_filterbank, hz_to_mel, mel_to_hz,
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
        Quantization::new(1.0, 0),
        0.25,
    )
    .unwrap();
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
        build_gaussian_anomaly::<FEATURES, 1, WHITENING>(
            &mean,
            &cov,
            &[1.0],
            Quantization::new(1.0, 0),
            0.01,
        )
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

/// A fault classifier's tables, as gen_tables.cpp's `fitFaultClassifier`
/// builds them: the int8 map from the spread of the inputs, and one
/// full-covariance Gaussian per condition fitted to synthetic samples.
struct Fitted<const F: usize, const W: usize> {
    center: [i32; F],
    gain: [i32; F],
    whitening: [[i16; W]; CLASSES],
    offset: [[i32; F]; CLASSES],
    shift: [[u8; 1]; CLASSES],
    bias: [[i32; 1]; CLASSES],
}

impl<const F: usize, const W: usize> Fitted<F, W> {
    fn new(raw: &[[i32; F]; FRAMES]) -> Self {
        let mut fitted = Fitted {
            center: [0; F],
            gain: [0; F],
            whitening: [[0; W]; CLASSES],
            offset: [[0; F]; CLASSES],
            shift: [[0; 1]; CLASSES],
            bias: [[0; 1]; CLASSES],
        };
        for f in 0..F {
            let (mut sum, mut sum_squares) = (0.0, 0.0);
            for x in raw {
                let v = f64::from(x[f]);
                sum += v;
                sum_squares += v * v;
            }
            let mean = sum / FRAMES as f64;
            let sd = (sum_squares / FRAMES as f64 - mean * mean).max(1.0).sqrt();
            fitted.center[f] = mean.round() as i32;
            fitted.gain[f] = (65536.0 * 24.0 / sd).round() as i32;
        }
        let mut state = 12345u32;
        for c in 0..CLASSES {
            let n = 300.0;
            let mut mean = [[0.0f64; F]; 1];
            let mut covariance = [[[0.0f64; F]; F]; 1];
            for _ in 0..300 {
                let x: [f64; F] = core::array::from_fn(|f| {
                    let centre = ((c * 37 + f * 11) % 160) as f64 / 2.0 - 40.0;
                    centre + f64::from((lcg(&mut state) >> 27) as i32 - 16)
                });
                for a in 0..F {
                    mean[0][a] += x[a] / n;
                    for b in 0..F {
                        covariance[0][a][b] += x[a] * x[b] / n;
                    }
                }
            }
            for a in 0..F {
                for b in 0..F {
                    covariance[0][a][b] -= mean[0][a] * mean[0][b];
                }
            }
            let (whitening, offset, shift, bias) = build_gaussian_anomaly::<F, 1, W>(
                &mean,
                &covariance,
                &[1.0],
                Quantization::new(1.0, 0),
                1.0 / 12.0,
            )
            .expect("the covariance is positive definite");
            fitted.whitening[c] = whitening[0];
            fitted.offset[c] = offset[0];
            fitted.shift[c] = shift;
            fitted.bias[c] = bias;
        }
        fitted
    }

    fn classifier(&self) -> FaultClassifier<'_, F, W> {
        FaultClassifier {
            center: &self.center,
            gain: &self.gain,
            whitening: &self.whitening,
            offset: &self.offset,
            shift: &self.shift,
            bias: &self.bias,
        }
    }

    fn same(&self, header: &str, prefix: &str) {
        same(header, &format!("{prefix}Center"), &self.center);
        same(header, &format!("{prefix}Gain"), &self.gain);
        same(
            header,
            &format!("{prefix}Whitening"),
            self.whitening.as_flattened(),
        );
        same(
            header,
            &format!("{prefix}Offset"),
            self.offset.as_flattened(),
        );
        same(header, &format!("{prefix}Shift"), self.shift.as_flattened());
        same(header, &format!("{prefix}Bias"), self.bias.as_flattened());
    }
}

#[test]
fn faults_tables_and_hashes_match_cpp() {
    let header = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/features/tables.h"
    ))
    .unwrap();

    // The front ends share the window and twiddles, which the features test
    // checks; none has pre-emphasis.
    let window = build_hann_window::<MEL_N>(true);
    let (cos, sin) = build_fft_twiddles::<MEL_N, HALF>();
    let wide = build_mel_filterbank::<MEL_N, BANDS, { 2 * BINS }>(3200.0, 5.0, 1600.0).unwrap();
    let mel: Mel<'_> = Mel {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &wide.band_start,
        band_length: &wide.band_length,
        weights: wide.weights(),
        preemphasis: 0,
        log_floor: -32768,
    };
    let fb = build_mel_filterbank::<MEL_N, MEL_NARROW, { 2 * BINS }>(3200.0, 5.0, 1600.0).unwrap();
    same(&header, "kNarrowStart", &fb.band_start);
    same(&header, "kNarrowLength", &fb.band_length);
    same(&header, "kNarrowWeights", fb.weights());
    let narrow: MelNarrow<'_> = MelNarrow {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &fb.band_start,
        band_length: &fb.band_length,
        weights: fb.weights(),
        preemphasis: 0,
        log_floor: -32768,
    };

    // 8 rectangular bands with mel-spaced edges; the last takes the Nyquist
    // bin too.
    let (low, high) = (hz_to_mel(5.0), hz_to_mel(1600.0));
    let hz: [f64; FAULT_BANDS + 1] =
        core::array::from_fn(|j| mel_to_hz(low + (high - low) * j as f64 / FAULT_BANDS as f64));
    let mut edges = build_band_edges_from_hz::<MEL_N, { FAULT_BANDS + 1 }>(3200.0, &hz).unwrap();
    edges[FAULT_BANDS] = BINS as u16;
    let (band_start, band_length) = bands_from_edges(&edges);
    same(&header, "kFaultBandStart", &band_start);
    same(&header, "kFaultBandLength", &band_length);
    let bands: Bands<'_> = Bands {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &band_start,
        band_length: &band_length,
        first_bin: 1,
        last_bin: HALF as u16,
        log_floor: -32768,
    };

    let mut ws = Box::new(Workspace::new());
    let mut frame = [0i16; MEL_N];
    let mut raw_mel = [[0i32; BANDS]; FRAMES];
    let mut raw_bands = [[0i32; BAND_FEATURES]; FRAMES];
    let [mel32, mel8] = hash_fault_mels(&mel, &narrow, &mut ws, &mut frame, &mut raw_mel);
    let [energies, stats] = hash_fault_bands(&bands, &mut ws, &mut frame, &mut raw_bands);
    assert_eq!(mel32, hash(&header, "HASH_FAULT_MEL32"), "mel, 32 bands");
    assert_eq!(mel8, hash(&header, "HASH_FAULT_MEL8"), "mel, 8 bands");
    assert_eq!(energies, hash(&header, "HASH_FAULT_BANDS"), "band energies");
    assert_eq!(stats, hash(&header, "HASH_FAULT_STATS"), "time statistics");

    let of_bands = Fitted::<BAND_FEATURES, 45>::new(&raw_bands);
    of_bands.same(&header, "kBandCls");
    let classifier = of_bands.classifier();
    let h = hash_classes(
        raw_bands
            .iter()
            .map(|x| run_band_classifier(&classifier, x)),
    );
    assert_eq!(h, hash(&header, "HASH_FAULT_BAND_CLS"), "9 features");
    let of_mel = Fitted::<BANDS, 528>::new(&raw_mel);
    of_mel.same(&header, "kMelCls");
    let classifier = of_mel.classifier();
    let h = hash_classes(raw_mel.iter().map(|x| run_mel_classifier(&classifier, x)));
    assert_eq!(h, hash(&header, "HASH_FAULT_MEL_CLS"), "32 features");
}
