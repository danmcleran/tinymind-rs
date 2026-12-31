//! The vibration fault example's program, shared by
//! `examples/vibration_faults.rs` and `tests/vibration_faults_golden.rs`
//! (which runs it in-process against the C++ goldens). Port of tinymind (C++)
//! `examples/vibration_faults/vibration_faults.cpp`.
//!
//! The synthetic machine of the `vibration_anomaly` example runs normally or
//! with one of three faults: an outer-race bearing defect, imbalance, or
//! mechanical looseness. Each machine of a fleet draws its own running speed,
//! harmonic mix, bearing geometry, structural resonance, noise floor and
//! load. A classifier is trained on four machines and tested on four others;
//! each 256-sample frame (hop 128) is given one of the four conditions.
//!
//! Five feature sets are compared, all computed with integer arithmetic:
//!
//! - `logmel32`: [`QLogMelSpectrogram`] with 32 bands, less the frame's mean
//!   band (the front end of `vibration_anomaly`)
//! - `logmel8`: the same with 8 bands
//! - `bands`: [`QBandEnergies`], 8 rectangular bands with mel-spaced edges
//!   less the broadband energy, and the spectral centroid
//! - `stats`: [`QTimeStats`]'s crest factor, skewness, excess kurtosis and
//!   zero crossings
//! - `bands+stats`: both
//!
//! Each is used as computed ("absolute") and less the machine's own baseline
//! ("baseline"), the mean of each feature over 30 s of normal running at
//! commissioning. An affine map fitted to the training frames takes each
//! feature to int8, and one full-covariance Gaussian per condition
//! ([`QGaussianAnomaly`]) scores the frame: the lowest score wins, a quadratic
//! discriminant in integer arithmetic.

use std::f64::consts::PI;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::int8::calibration::{
    CalibrationError, MelFilterbank, build_band_edges_from_hz, build_fft_twiddles,
    build_gaussian_anomaly, build_hann_window, build_mel_filterbank, hz_to_mel, mel_to_hz,
};
use tinymind::int8::{
    QBandEnergies, QGaussianAnomaly, QLogMelSpectrogram, QMelWorkspace, QTimeStats, Quantization,
    bands_from_edges,
};

#[allow(dead_code)]
#[path = "std_random.rs"]
mod std_random;
use std_random::{Mt19937, NormalF64, canonical_f64};

const RATE: f64 = 3200.0;
const N: usize = 256;
const HALF: usize = N / 2;
const BINS: usize = N / 2 + 1;
const HOP: usize = 128;
const MEL_WIDE: usize = 32;
const MEL_NARROW: usize = 8;
const BANDS: usize = 8;
const CLASSES: usize = 4;
/// Machines in the training fleet, and in the test fleet.
const MACHINES: u32 = 4;
/// int8 steps per standard deviation of a feature over the training frames.
const STEPS_PER_SIGMA: f64 = 24.0;
/// The fleets reported when none is asked for. The band counts were chosen on
/// five others (seeds 1001 to 5001).
pub const DEFAULT_FLEETS: [u32; 5] = [11, 211, 411, 611, 811];

// Every frame's features, one flat vector: the 32 log-mel bands less their
// mean, the 8 log-mel bands less theirs (Q8 nats), the 8 band energies less
// the broadband energy (Q8 nats), the centroid (Q8 bins), the crest factor,
// skewness and kurtosis (Q8) and the zero crossings.
const MEL_WIDE_AT: usize = 0;
const MEL_NARROW_AT: usize = MEL_WIDE_AT + MEL_WIDE;
const BANDS_AT: usize = MEL_NARROW_AT + MEL_NARROW;
const STATS_AT: usize = BANDS_AT + BANDS + 1;
const STATS: usize = 4;
const RAW: usize = STATS_AT + STATS;

struct FeatureSet {
    name: &'static str,
    first: usize,
    count: usize,
}

const SETS: usize = 5;
const SET: [FeatureSet; SETS] = [
    FeatureSet {
        name: "logmel32",
        first: MEL_WIDE_AT,
        count: MEL_WIDE,
    },
    FeatureSet {
        name: "logmel8",
        first: MEL_NARROW_AT,
        count: MEL_NARROW,
    },
    FeatureSet {
        name: "bands",
        first: BANDS_AT,
        count: BANDS + 1,
    },
    FeatureSet {
        name: "stats",
        first: STATS_AT,
        count: STATS,
    },
    FeatureSet {
        name: "bands+stats",
        first: BANDS_AT,
        count: BANDS + 1 + STATS,
    },
];

const MODES: usize = 2;
const MODE_NAME: [&str; MODES] = ["absolute", "baseline"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Condition {
    Normal = 0,
    Bearing = 1,
    Imbalance = 2,
    Looseness = 3,
}
use Condition::{Bearing, Imbalance, Looseness, Normal};

const CONDITION_NAME: [&str; CLASSES] = ["normal", "bearing", "imbalance", "looseness"];
/// The classes that are faults.
const FAULTS: std::ops::Range<usize> = 1..CLASSES;

/// A stretch of a run: condition, seconds, severity at its start and end.
type Segment = (Condition, f64, f64, f64);

// Every run starts with 30 s of normal running at commissioning (segment 0),
// which gives the machine's baseline and is not scored.

/// Training run: faults from 20% to full severity.
const TRAIN: [Segment; 7] = [
    (Normal, 30.0, 0.0, 0.0),
    (Normal, 60.0, 0.0, 0.0),
    (Bearing, 90.0, 0.2, 1.0),
    (Normal, 15.0, 0.0, 0.0),
    (Imbalance, 90.0, 0.2, 1.0),
    (Normal, 15.0, 0.0, 0.0),
    (Looseness, 90.0, 0.2, 1.0),
];

/// Test run: faults from nothing to full severity.
const TEST: [Segment; 7] = [
    (Normal, 30.0, 0.0, 0.0),
    (Normal, 60.0, 0.0, 0.0),
    (Bearing, 60.0, 0.0, 1.0),
    (Normal, 30.0, 0.0, 0.0),
    (Imbalance, 60.0, 0.0, 1.0),
    (Normal, 30.0, 0.0, 0.0),
    (Looseness, 60.0, 0.0, 1.0),
];

/// The machine of `vibration_anomaly`, with the parameters that differ from
/// one machine to the next drawn from its seed.
struct Machine {
    rng: Mt19937,
    gauss: NormalF64,
    /// Hz.
    nominal_speed: f64,
    harmonic: [f64; 4],
    harmonic_phase: [f64; 4],
    loose_phase: [f64; 13],
    /// Impacts per revolution.
    impact_ratio: f64,
    resonance_hz: f64,
    damping: f64,
    noise: f64,
    phase: f64,
    speed: f64,
    load_db: f64,
    ring: f64,
    ring_prev: f64,
    impact_phase: f64,
}

impl Machine {
    fn new(seed: u32) -> Self {
        let mut rng = Mt19937::new(seed);
        // `std::uniform_real_distribution<double>(0, 1)`. The fields below
        // are evaluated in order, which is the C++ constructor's draw order.
        let mut unit = || canonical_f64(&mut rng);
        let nominal_speed = 20.0 + 20.0 * unit();
        let harmonic = [
            1.0,
            0.2 + 0.3 * unit(),
            0.05 + 0.2 * unit(),
            0.03 + 0.09 * unit(),
        ];
        let harmonic_phase = core::array::from_fn(|_| 2.0 * PI * unit());
        let loose_phase = core::array::from_fn(|_| 2.0 * PI * unit());
        let impact_ratio = 3.0 + 2.0 * unit();
        let resonance_hz = 600.0 + 600.0 * unit();
        let damping = 0.97 + 0.02 * unit();
        let noise = 0.02 + 0.06 * unit();
        let load_db = -6.0 + 12.0 * unit();
        Machine {
            rng,
            gauss: NormalF64::new(0.0, 1.0),
            nominal_speed,
            harmonic,
            harmonic_phase,
            loose_phase,
            impact_ratio,
            resonance_hz,
            damping,
            noise,
            phase: 0.0,
            speed: nominal_speed,
            load_db,
            ring: 0.0,
            ring_prev: 0.0,
            impact_phase: 0.0,
        }
    }

    fn next(&mut self, condition: Condition, severity: f64) -> i16 {
        // Slow random walks of speed and load.
        self.speed += 0.0005 * self.gauss.sample(&mut self.rng);
        self.speed = self
            .speed
            .clamp(self.nominal_speed - 1.5, self.nominal_speed + 1.5);
        self.load_db += 0.002 * self.gauss.sample(&mut self.rng);
        self.load_db = self.load_db.clamp(-6.0, 6.0);

        self.phase += 2.0 * PI * self.speed / RATE;
        if self.phase > 4.0 * PI {
            self.phase -= 4.0 * PI;
        }
        let phase = self.phase;
        let mut s = 0.0;
        for (h, (&size, &offset)) in self.harmonic.iter().zip(&self.harmonic_phase).enumerate() {
            let grow = if h == 0 && condition == Imbalance {
                1.0 + 2.0 * severity
            } else {
                1.0
            };
            s += grow * size * ((h + 1) as f64 * phase + offset).sin();
        }
        if condition == Looseness {
            s += 0.25 * severity * (0.5 * phase + self.loose_phase[0]).sin();
            for (h, &offset) in self.loose_phase.iter().enumerate().skip(5) {
                s += 0.12 * severity * (h as f64 * phase + offset).sin();
            }
        }
        // Outer-race defect: impacts at impact_ratio times the shaft speed
        // ring a damped structural resonance.
        let mut impact = 0.0;
        if condition == Bearing {
            self.impact_phase += self.impact_ratio * self.speed / RATE;
            if self.impact_phase >= 1.0 {
                self.impact_phase -= 1.0;
                impact = 4.0 * severity;
            }
        }
        let omega = 2.0 * PI * self.resonance_hz / RATE;
        let r = self.damping;
        let next_ring = 2.0 * r * omega.cos() * self.ring - r * r * self.ring_prev + impact;
        self.ring_prev = self.ring;
        self.ring = next_ring;
        s += 0.3 * self.ring;
        s += self.noise * self.gauss.sample(&mut self.rng);

        let amplitude = 10f64.powf((self.load_db - 20.0) / 20.0) * 32767.0 / 2.0;
        (s * amplitude).round().clamp(-32768.0, 32767.0) as i16
    }
}

/// The front ends' host-built tables and their scratch.
struct FrontEnds {
    window: [i16; N],
    twiddle_cos: [i16; HALF],
    twiddle_sin: [i16; HALF],
    wide: MelFilterbank<MEL_WIDE, { 2 * BINS }>,
    narrow: MelFilterbank<MEL_NARROW, { 2 * BINS }>,
    edges: [u16; BANDS + 1],
    band_start: [u16; BANDS],
    band_length: [u16; BANDS],
    workspace: QMelWorkspace<N, BINS>,
}

/// `log_mel` less its mean band.
fn less_mean(log_mel: &[i16], out: &mut [i32]) {
    let mean = log_mel.iter().map(|&v| i32::from(v)).sum::<i32>() / log_mel.len() as i32;
    for (o, &v) in out.iter_mut().zip(log_mel) {
        *o = i32::from(v) - mean;
    }
}

impl FrontEnds {
    fn new() -> Self {
        let (twiddle_cos, twiddle_sin) = build_fft_twiddles::<N, HALF>();
        // Rectangular bands with mel-spaced edges from 5 to 1,600 Hz: the
        // last band takes the Nyquist bin too.
        let (low, high) = (hz_to_mel(5.0), hz_to_mel(1600.0));
        let hz: [f64; BANDS + 1] =
            core::array::from_fn(|j| mel_to_hz(low + (high - low) * j as f64 / BANDS as f64));
        let mut edges =
            build_band_edges_from_hz::<N, { BANDS + 1 }>(RATE, &hz).expect("the edges increase");
        edges[BANDS] = BINS as u16;
        let (band_start, band_length) = bands_from_edges(&edges);
        FrontEnds {
            window: build_hann_window::<N>(true),
            twiddle_cos,
            twiddle_sin,
            wide: build_mel_filterbank::<N, MEL_WIDE, { 2 * BINS }>(RATE, 5.0, 1600.0)
                .expect("2 * BINS weights always suffice"),
            narrow: build_mel_filterbank::<N, MEL_NARROW, { 2 * BINS }>(RATE, 5.0, 1600.0)
                .expect("2 * BINS weights always suffice"),
            edges,
            band_start,
            band_length,
            workspace: QMelWorkspace::new(),
        }
    }

    fn log_mel<const B: usize>(
        &mut self,
        frame: &[i16; N],
        bank: fn(&Self) -> &MelFilterbank<B, { 2 * BINS }>,
        out: &mut [i32],
    ) {
        let mut workspace = std::mem::take(&mut self.workspace);
        let bank = bank(self);
        let mel: QLogMelSpectrogram<'_, N, HALF, B> = QLogMelSpectrogram {
            window: &self.window,
            twiddle_cos: &self.twiddle_cos,
            twiddle_sin: &self.twiddle_sin,
            band_start: &bank.band_start,
            band_length: &bank.band_length,
            weights: bank.weights(),
            preemphasis: 0,
            log_floor: -32768,
        };
        let mut log_mel = [0i16; B];
        mel.forward(frame, 0, &mut log_mel, &mut workspace);
        less_mean(&log_mel, out);
        self.workspace = workspace;
    }

    fn compute(&mut self, frame: &[i16; N]) -> [i32; RAW] {
        let mut raw = [0i32; RAW];
        self.log_mel(frame, |f| &f.wide, &mut raw[MEL_WIDE_AT..MEL_NARROW_AT]);
        self.log_mel(frame, |f| &f.narrow, &mut raw[MEL_NARROW_AT..BANDS_AT]);

        let bands: QBandEnergies<'_, N, HALF, BANDS> = QBandEnergies {
            window: &self.window,
            twiddle_cos: &self.twiddle_cos,
            twiddle_sin: &self.twiddle_sin,
            band_start: &self.band_start,
            band_length: &self.band_length,
            first_bin: 1,
            last_bin: HALF as u16,
            log_floor: -32768,
        };
        let mut energy = [0i16; BANDS];
        let summary = bands.forward(frame, &mut energy, &mut self.workspace);
        for (o, &e) in raw[BANDS_AT..].iter_mut().zip(&energy) {
            *o = i32::from(e) - i32::from(summary.broadband);
        }
        raw[BANDS_AT + BANDS] = summary.centroid as i32;

        let stats = QTimeStats::<N>::forward(frame);
        raw[STATS_AT..].copy_from_slice(&[
            stats.crest,
            stats.skewness,
            stats.kurtosis,
            stats.zero_crossings as i32,
        ]);
        raw
    }
}

struct Frame {
    machine: u32,
    time: f64,
    condition: Condition,
    severity: f64,
    commissioning: bool,
    /// As computed, and less the machine's baseline.
    raw: [[i32; RAW]; MODES],
}

/// Runs one machine through a schedule and returns its frames. A frame is
/// kept only when its 256 samples all come from one segment, so that its
/// label is unambiguous. The baseline is the rounded mean of each feature
/// over the commissioning frames, as a device would keep it.
fn run_machine(seed: u32, segments: &[Segment], fronts: &mut FrontEnds) -> Vec<Frame> {
    let mut frames = Vec::new();
    let mut machine = Machine::new(seed);
    let mut buffer = [0i16; N];
    let mut filled = 0;
    let mut since_frame = 0;
    let mut time = 0.0;
    for (index, &(condition, seconds, from, to)) in segments.iter().enumerate() {
        let samples = (seconds * RATE) as usize;
        for n in 0..samples {
            let severity = from + (to - from) * n as f64 / samples as f64;
            let x = machine.next(condition, severity);
            time += 1.0 / RATE;
            if filled < N {
                buffer[filled] = x;
                filled += 1;
            } else {
                buffer.copy_within(1.., 0);
                buffer[N - 1] = x;
            }
            if filled < N {
                continue;
            }
            since_frame += 1;
            if since_frame < HOP {
                continue;
            }
            since_frame = 0;
            if n + 1 < N {
                continue;
            }
            frames.push(Frame {
                machine: seed,
                time,
                condition,
                severity,
                commissioning: index == 0,
                raw: [fronts.compute(&buffer), [0; RAW]],
            });
        }
    }
    let mut sum = [0i64; RAW];
    let mut baseline_frames = 0;
    for f in frames.iter().filter(|f| f.commissioning) {
        for (s, &v) in sum.iter_mut().zip(&f.raw[0]) {
            *s += i64::from(v);
        }
        baseline_frames += 1;
    }
    let baseline = sum.map(|s| (s as f64 / f64::from(baseline_frames)).round() as i32);
    for f in &mut frames {
        f.raw[1] = core::array::from_fn(|m| f.raw[0][m] - baseline[m]);
    }
    frames
}

/// One condition's Gaussian: whitening triangle, offsets, shift and bias.
type Gaussian<const F: usize, const W: usize> = ([[i16; W]; 1], [[i32; F]; 1], [u8; 1], [i32; 1]);

/// A feature set's int8 map, `clamp(round((raw - center) * gain / 2^16))`,
/// and one full-covariance Gaussian per condition. `W = F * (F + 1) / 2`.
struct Classifier<const F: usize, const W: usize> {
    center: [i32; F],
    gain: [i32; F],
    gaussians: Vec<Gaussian<F, W>>,
}

impl<const F: usize, const W: usize> Classifier<F, W> {
    /// Flash for the int8 map and the four Gaussians.
    const TABLE_BYTES: usize = F * 8 + CLASSES * (W * 2 + F * 4 + 1 + 4);

    fn quantize(&self, raw: &[i32]) -> [i8; F] {
        core::array::from_fn(|f| {
            let scaled = i64::from(raw[f] - self.center[f]) * i64::from(self.gain[f]);
            ((scaled + 32768) >> 16).clamp(-128, 127) as i8
        })
    }

    /// The condition with the lowest score (the first on a tie).
    fn classify(&self, q: &[i8; F]) -> usize {
        let (mut best, mut best_score) = (0, i32::MAX);
        for (c, (whitening, offset, shift, bias)) in self.gaussians.iter().enumerate() {
            let score = QGaussianAnomaly::<F, 1, W> {
                whitening,
                offset,
                shift,
                bias,
            }
            .score(q);
            if score < best_score {
                (best, best_score) = (c, score);
            }
        }
        best
    }

    /// Fits the map and the Gaussians to `frames` (float, on the host);
    /// `None` if a condition's covariance is not positive definite.
    fn fit(frames: &[Frame], first: usize, mode: usize) -> Result<Self, CalibrationError> {
        // Centre and spread of each feature over every training frame.
        let (mut sum, mut sum_squares) = ([0f64; F], [0f64; F]);
        for frame in frames {
            for (f, &raw) in frame.raw[mode][first..first + F].iter().enumerate() {
                let v = f64::from(raw);
                sum[f] += v;
                sum_squares[f] += v * v;
            }
        }
        let n = frames.len() as f64;
        let (mut center, mut gain) = ([0i32; F], [0i32; F]);
        for f in 0..F {
            let mean = sum[f] / n;
            let sd = (sum_squares[f] / n - mean * mean).max(1e-12).sqrt();
            center[f] = mean.round() as i32;
            gain[f] = (65536.0 * STEPS_PER_SIGMA / sd)
                .min(2_147_483_647.0)
                .round() as i32;
        }
        let mut classifier = Classifier {
            center,
            gain,
            gaussians: Vec::new(),
        };

        // One Gaussian per condition, fitted to its int8 features.
        for c in 0..CLASSES {
            let mut mean = [[0f64; F]; 1];
            let mut covariance = [[[0f64; F]; F]; 1];
            let mut count = 0usize;
            for frame in frames.iter().filter(|f| f.condition as usize == c) {
                let q = classifier.quantize(&frame.raw[mode][first..first + F]);
                for a in 0..F {
                    mean[0][a] += f64::from(q[a]);
                    for b in 0..F {
                        covariance[0][a][b] += f64::from(q[a]) * f64::from(q[b]);
                    }
                }
                count += 1;
            }
            for m in &mut mean[0] {
                *m /= count as f64;
            }
            for a in 0..F {
                for b in 0..F {
                    covariance[0][a][b] =
                        covariance[0][a][b] / count as f64 - mean[0][a] * mean[0][b];
                }
            }
            // 1/12 LSB^2, the variance of rounding to the int8 grid.
            classifier.gaussians.push(build_gaussian_anomaly(
                &mean,
                &covariance,
                &[1.0],
                Quantization::new(1.0, 0),
                1.0 / 12.0,
            )?);
        }
        Ok(classifier)
    }
}

/// Fits a feature set's classifier and predicts every test frame; also its
/// tables' size in bytes.
fn evaluate<const F: usize, const W: usize>(
    set: &FeatureSet,
    mode: usize,
    train: &[Frame],
    test: &[Frame],
) -> Result<(Vec<usize>, usize), CalibrationError> {
    let classifier = Classifier::<F, W>::fit(train, set.first, mode)?;
    let predicted = test
        .iter()
        .map(|f| {
            let raw = &f.raw[mode][set.first..set.first + F];
            classifier.classify(&classifier.quantize(raw))
        })
        .collect();
    Ok((predicted, Classifier::<F, W>::TABLE_BYTES))
}

const fn triangle(f: usize) -> usize {
    f * (f + 1) / 2
}

fn evaluate_set(
    s: usize,
    mode: usize,
    train: &[Frame],
    test: &[Frame],
) -> Result<(Vec<usize>, usize), CalibrationError> {
    const B: usize = BANDS + 1;
    const BS: usize = BANDS + 1 + STATS;
    let set = &SET[s];
    match s {
        0 => evaluate::<MEL_WIDE, { triangle(MEL_WIDE) }>(set, mode, train, test),
        1 => evaluate::<MEL_NARROW, { triangle(MEL_NARROW) }>(set, mode, train, test),
        2 => evaluate::<B, { triangle(B) }>(set, mode, train, test),
        3 => evaluate::<STATS, { triangle(STATS) }>(set, mode, train, test),
        _ => evaluate::<BS, { triangle(BS) }>(set, mode, train, test),
    }
}

/// Severity bins for the fault frames of the test run.
const BINS_OF_SEVERITY: usize = 4;

/// One feature set's results on one fleet.
#[derive(Clone, Default)]
struct Metrics {
    /// Recall on normal running.
    normal: f64,
    /// Recall on each fault by severity bin.
    recall: [[f64; BINS_OF_SEVERITY]; CLASSES],
    /// Mean recall over normal running and the faults at 25% or more.
    balanced: f64,
    /// `[true][predicted]`, normal running and faults at half severity or more.
    confusion: [[usize; CLASSES]; CLASSES],
}

impl Metrics {
    fn new(test: &[Frame], predicted: &[usize]) -> Self {
        // (correct, frames) per condition and bin, and at 25% or more; normal
        // running counts in `above`.
        let mut binned = [[(0usize, 0usize); BINS_OF_SEVERITY]; CLASSES];
        let mut above = [(0usize, 0usize); CLASSES];
        let mut out = Metrics::default();
        for (frame, &p) in test.iter().zip(predicted) {
            let c = frame.condition as usize;
            let tally = |t: &mut (usize, usize)| {
                t.0 += usize::from(p == c);
                t.1 += 1;
            };
            if c != 0 {
                let bin = (frame.severity * BINS_OF_SEVERITY as f64) as usize;
                tally(&mut binned[c][bin.min(BINS_OF_SEVERITY - 1)]);
            }
            if c == 0 || frame.severity >= 0.25 {
                tally(&mut above[c]);
            }
            if c == 0 || frame.severity >= 0.5 {
                out.confusion[c][p] += 1;
            }
        }
        let ratio = |(correct, frames): (usize, usize)| correct as f64 / frames as f64;
        out.normal = ratio(above[0]);
        let mut sum = out.normal;
        for c in FAULTS {
            out.recall[c] = binned[c].map(ratio);
            sum += ratio(above[c]);
        }
        out.balanced = sum / CLASSES as f64;
        out
    }
}

/// Every mode's and set's results, the sets' table sizes, and the numbers of
/// training and test frames.
struct Fleet {
    metrics: [[Metrics; SETS]; MODES],
    table_bytes: [usize; SETS],
    train_frames: usize,
    test_frames: usize,
}

/// Trains on machines `seed` to `seed + 3`, tests on `seed + 100` to
/// `seed + 103`. Writes one row per test frame to `csv`, if given.
fn run_fleet(seed: u32, fronts: &mut FrontEnds, csv: Option<&mut dyn Write>) -> io::Result<Fleet> {
    let (mut train, mut test) = (Vec::new(), Vec::new());
    for m in 0..MACHINES {
        train.extend(run_machine(seed.wrapping_add(m), &TRAIN, fronts));
        let run = run_machine(seed.wrapping_add(100 + m), &TEST, fronts);
        test.extend(run.into_iter().filter(|f| !f.commissioning));
    }

    let mut fleet = Fleet {
        metrics: Default::default(),
        table_bytes: [0; SETS],
        train_frames: train.len(),
        test_frames: test.len(),
    };
    let mut predicted: [[Vec<usize>; SETS]; MODES] = Default::default();
    for (mode, sets) in predicted.iter_mut().enumerate() {
        for (s, out) in sets.iter_mut().enumerate() {
            (*out, fleet.table_bytes[s]) =
                evaluate_set(s, mode, &train, &test).map_err(|error| {
                    io::Error::other(format!("a class covariance of {}: {error}", SET[s].name))
                })?;
            fleet.metrics[mode][s] = Metrics::new(&test, out);
        }
    }

    if let Some(csv) = csv {
        write!(csv, "machine,time_s,condition,severity")?;
        for mode in MODE_NAME {
            for set in &SET {
                write!(csv, ",{}_{mode}", set.name)?;
            }
        }
        writeln!(csv)?;
        for (i, f) in test.iter().enumerate() {
            let condition = CONDITION_NAME[f.condition as usize];
            write!(
                csv,
                "{},{:.3},{condition},{:.4}",
                f.machine, f.time, f.severity
            )?;
            for p in predicted.iter().flatten() {
                write!(csv, ",{}", CONDITION_NAME[p[i]])?;
            }
            writeln!(csv)?;
        }
    }
    Ok(fleet)
}

/// Runs the example on the given fleets: writes `vibration_faults.csv` (the
/// first fleet's test frames), `vibration_faults_summary.csv` and
/// `vibration_faults_confusion.csv` into `out_dir` and the C++ example's
/// report to `stdout`.
pub fn run(out_dir: &Path, fleets: &[u32], stdout: &mut impl Write) -> io::Result<()> {
    let create = |name: &str| File::create(out_dir.join(name)).map(BufWriter::new);
    let mut csv = create("vibration_faults.csv")?;
    let mut summary = create("vibration_faults_summary.csv")?;
    let mut confusion = create("vibration_faults_confusion.csv")?;

    let mut fronts = FrontEnds::new();
    write!(stdout, "band edges (FFT bins):")?;
    for e in fronts.edges {
        write!(stdout, " {e}")?;
    }
    writeln!(stdout)?;

    let mut results: Vec<Fleet> = Vec::new();
    writeln!(
        summary,
        "fleet,mode,set,features,condition,severity_bin,recall"
    )?;
    for (k, &seed) in fleets.iter().enumerate() {
        let fleet = run_fleet(seed, &mut fronts, (k == 0).then_some(&mut csv as _))?;
        let last = MACHINES - 1;
        write!(
            stdout,
            "fleet {seed}: trained on machines {seed} to {} ({} frames), tested on {} to {} ({} frames); \
             balanced accuracy with the baseline:",
            seed.wrapping_add(last),
            fleet.train_frames,
            seed.wrapping_add(100),
            seed.wrapping_add(100 + last),
            fleet.test_frames
        )?;
        for (set, m) in SET.iter().zip(&fleet.metrics[1]) {
            write!(stdout, " {} {:.1}%", set.name, 100.0 * m.balanced)?;
        }
        writeln!(stdout)?;
        for (mode, sets) in MODE_NAME.iter().zip(&fleet.metrics) {
            for (set, m) in SET.iter().zip(sets) {
                let row = format!("{seed},{mode},{},{}", set.name, set.count);
                writeln!(summary, "{row},normal,all,{:.4}", m.normal)?;
                for c in FAULTS {
                    for (b, recall) in m.recall[c].iter().enumerate() {
                        writeln!(summary, "{row},{},{b},{recall:.4}", CONDITION_NAME[c])?;
                    }
                }
                writeln!(summary, "{row},balanced,25-100,{:.4}", m.balanced)?;
            }
        }
        results.push(fleet);
    }

    writeln!(
        stdout,
        "\nmean over {} fleet{}: recall on normal running, and on each fault by severity; balanced = mean\n\
         recall over normal running and the faults at 25% of full severity or more (worst fleet in\n\
         brackets)",
        results.len(),
        if results.len() == 1 { "" } else { "s" }
    )?;
    writeln!(
        stdout,
        "{:<8} {:<11} {:>4} {:>7} {:<9} {:>7} {:>7} {:>7} {:>7} {:>9} {:>7}",
        "mode",
        "set",
        "feat",
        "normal",
        "fault",
        "0-25%",
        "25-50%",
        "50-75%",
        "75-100%",
        "balanced",
        "(worst)"
    )?;
    writeln!(confusion, "mode,set,true,predicted,frames")?;
    let n = results.len() as f64;
    for (mode, mode_name) in MODE_NAME.iter().enumerate() {
        for (s, set) in SET.iter().enumerate() {
            // The fleets' mean (each term divided first, as the C++), the
            // worst fleet, and the summed confusion.
            let mut mean = Metrics::default();
            let mut worst = 1.0f64;
            for m in results.iter().map(|fleet| &fleet.metrics[mode][s]) {
                mean.normal += m.normal / n;
                mean.balanced += m.balanced / n;
                worst = worst.min(m.balanced);
                for c in 0..CLASSES {
                    for b in 0..BINS_OF_SEVERITY {
                        mean.recall[c][b] += m.recall[c][b] / n;
                    }
                    for q in 0..CLASSES {
                        mean.confusion[c][q] += m.confusion[c][q];
                    }
                }
            }
            let row = format!("{mode_name},{},{}", set.name, set.count);
            writeln!(summary, "mean,{row},normal,all,{:.4}", mean.normal)?;
            for c in FAULTS {
                if c == Bearing as usize {
                    write!(
                        stdout,
                        "{mode_name:<8} {:<11} {:>4} {:>6.1}%",
                        set.name,
                        set.count,
                        100.0 * mean.normal
                    )?;
                } else {
                    write!(stdout, "{:<8} {:<11} {:>4} {:>7}", "", "", "", "")?;
                }
                write!(stdout, " {:<9}", CONDITION_NAME[c])?;
                for (b, &recall) in mean.recall[c].iter().enumerate() {
                    writeln!(summary, "mean,{row},{},{b},{recall:.4}", CONDITION_NAME[c])?;
                    write!(stdout, " {:>6.1}%", 100.0 * recall)?;
                }
                if c == Looseness as usize {
                    write!(
                        stdout,
                        " {:>8.1}% ({:>4.1}%)",
                        100.0 * mean.balanced,
                        100.0 * worst
                    )?;
                }
                writeln!(stdout)?;
            }
            writeln!(summary, "mean,{row},balanced,25-100,{:.4}", mean.balanced)?;
            writeln!(summary, "worst,{row},balanced,25-100,{worst:.4}")?;
            for (truth, counts) in CONDITION_NAME.iter().zip(&mean.confusion) {
                for (predicted, count) in CONDITION_NAME.iter().zip(counts) {
                    writeln!(
                        confusion,
                        "{mode_name},{},{truth},{predicted},{count}",
                        set.name
                    )?;
                }
            }
        }
    }
    write!(stdout, "classifier tables (int8 map and four Gaussians):")?;
    if let Some(fleet) = results.first() {
        for (s, (set, bytes)) in SET.iter().zip(fleet.table_bytes).enumerate() {
            let end = if s + 1 < SETS { "," } else { "\n" };
            write!(stdout, " {} {bytes} bytes{end}", set.name)?;
        }
    }
    csv.flush()?;
    summary.flush()?;
    confusion.flush()
}
