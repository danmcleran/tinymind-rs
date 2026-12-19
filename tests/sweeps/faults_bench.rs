// The faults workload of tinymind (C++)'s benchmarks/tier1_onboard
// (tier1_common.hpp, IMG=faults): the vibration_faults example's front ends (a
// 256-sample log-mel frame with 32 and with 8 bands, 8 rectangular bands with
// the spectral summary, the time-domain statistics) and its classifier (an
// int8 map, then one full-covariance Gaussian per condition) over 9 and over
// 32 features, on the same synthetic frames and with the same hashes. Shared
// by tests/features_bench.rs (on the host, with tables this crate builds) and
// bench/src/faults.rs (on the boards, with the golden's tables). no_std and
// allocation-free.

use tinymind::int8::{
    QBandEnergies, QGaussianAnomaly, QLogMelSpectrogram, QSpectralSummary, QTimeStats,
    QTimeStatsResult,
};

use super::features_bench::{
    BANDS, FNV_OFFSET, FRAMES, HALF, MEL_N, Mel, Workspace, fnv, make_frame, run_mel,
};

pub const MEL_NARROW: usize = 8;
pub const FAULT_BANDS: usize = 8;
pub const CLASSES: usize = 4;
pub const BAND_FEATURES: usize = FAULT_BANDS + 1;

pub type MelNarrow<'a> = QLogMelSpectrogram<'a, MEL_N, HALF, MEL_NARROW>;
pub type Bands<'a> = QBandEnergies<'a, MEL_N, HALF, FAULT_BANDS>;

/// An int8 map and one Gaussian per condition; `W = F * (F + 1) / 2`.
pub struct FaultClassifier<'a, const F: usize, const W: usize> {
    pub center: &'a [i32; F],
    pub gain: &'a [i32; F],
    pub whitening: &'a [[i16; W]; CLASSES],
    pub offset: &'a [[i32; F]; CLASSES],
    pub shift: &'a [[u8; 1]; CLASSES],
    pub bias: &'a [[i32; 1]; CLASSES],
}

pub type BandClassifier<'a> = FaultClassifier<'a, BAND_FEATURES, 45>;
pub type MelClassifier<'a> = FaultClassifier<'a, BANDS, 528>;

impl<const F: usize, const W: usize> FaultClassifier<'_, F, W> {
    /// The condition with the lowest score, the largest likelihood.
    #[inline(always)]
    fn classify(&self, raw: &[i32; F]) -> i32 {
        let mut q = [0i8; F];
        for (q, (&raw, (&center, &gain))) in q
            .iter_mut()
            .zip(raw.iter().zip(self.center.iter().zip(self.gain)))
        {
            let scaled = i64::from(raw.wrapping_sub(center)) * i64::from(gain);
            *q = (scaled.wrapping_add(32768) >> 16).clamp(-128, 127) as i8;
        }
        let gaussians = self.whitening.iter().zip(self.offset);
        let biases = self.shift.iter().zip(self.bias);
        let (mut best, mut best_score) = (0, i32::MAX);
        for (c, ((whitening, offset), (shift, bias))) in gaussians.zip(biases).enumerate() {
            let score = QGaussianAnomaly::<F, 1, W> {
                whitening: core::array::from_ref(whitening),
                offset: core::array::from_ref(offset),
                shift,
                bias,
            }
            .score(&q);
            if score < best_score {
                (best, best_score) = (c as i32, score);
            }
        }
        best
    }
}

#[inline(never)]
pub fn run_mel_narrow(
    mel: &MelNarrow<'_>,
    frame: &[i16; MEL_N],
    log_mel: &mut [i16; MEL_NARROW],
    ws: &mut Workspace,
) {
    mel.forward(frame, 0, log_mel, ws);
}

#[inline(never)]
pub fn run_bands(
    bands: &Bands<'_>,
    frame: &[i16; MEL_N],
    energy: &mut [i16; FAULT_BANDS],
    ws: &mut Workspace,
) -> QSpectralSummary {
    bands.forward(frame, energy, ws)
}

#[inline(never)]
pub fn run_time_stats(frame: &[i16; MEL_N]) -> QTimeStatsResult {
    QTimeStats::<MEL_N>::forward(frame)
}

#[inline(never)]
pub fn run_band_classifier(c: &BandClassifier<'_>, raw: &[i32; BAND_FEATURES]) -> i32 {
    c.classify(raw)
}

#[inline(never)]
pub fn run_mel_classifier(c: &MelClassifier<'_>, raw: &[i32; BANDS]) -> i32 {
    c.classify(raw)
}

/// The band energies less the broadband energy, then the centroid.
pub fn band_features(
    energy: &[i16; FAULT_BANDS],
    summary: &QSpectralSummary,
) -> [i32; BAND_FEATURES] {
    core::array::from_fn(|m| match energy.get(m) {
        Some(&e) => i32::from(e) - i32::from(summary.broadband),
        None => summary.centroid as i32,
    })
}

/// The log-mel bands less their mean.
pub fn mel_features(log_mel: &[i16; BANDS]) -> [i32; BANDS] {
    let mean = log_mel.iter().map(|&v| i32::from(v)).sum::<i32>() / BANDS as i32;
    log_mel.map(|v| i32::from(v) - mean)
}

/// The 32-band and 8-band log-mel hashes, and the 32-feature classifier's
/// inputs (part of C++ `hashFaults`).
#[inline(never)]
pub fn hash_fault_mels(
    mel: &Mel<'_>,
    narrow: &MelNarrow<'_>,
    ws: &mut Workspace,
    frame: &mut [i16; MEL_N],
    raw: &mut [[i32; BANDS]; FRAMES],
) -> [u32; 2] {
    let mut h = [FNV_OFFSET; 2];
    for (s, raw) in raw.iter_mut().enumerate() {
        make_frame(frame, s as u32 + 1);
        let mut log_mel = [0i16; BANDS];
        run_mel(mel, frame, &mut log_mel, ws);
        h[0] = fnv(h[0], log_mel.map(i16::to_le_bytes));
        *raw = mel_features(&log_mel);
        let mut log_narrow = [0i16; MEL_NARROW];
        run_mel_narrow(narrow, frame, &mut log_narrow, ws);
        h[1] = fnv(h[1], log_narrow.map(i16::to_le_bytes));
    }
    h
}

/// The bands' and the time statistics' hashes, and the 9-feature classifier's
/// inputs (part of C++ `hashFaults`).
#[inline(never)]
pub fn hash_fault_bands(
    bands: &Bands<'_>,
    ws: &mut Workspace,
    frame: &mut [i16; MEL_N],
    raw: &mut [[i32; BAND_FEATURES]; FRAMES],
) -> [u32; 2] {
    let mut h = [FNV_OFFSET; 2];
    for (s, raw) in raw.iter_mut().enumerate() {
        make_frame(frame, s as u32 + 1);
        let mut energy = [0i16; FAULT_BANDS];
        let summary = run_bands(bands, frame, &mut energy, ws);
        h[0] = fnv(h[0], energy.map(i16::to_le_bytes));
        h[0] = fnv(h[0], [summary.broadband.to_le_bytes()]);
        h[0] = fnv(h[0], [summary.peak_bin.to_le_bytes()]);
        h[0] = fnv(h[0], [summary.centroid.to_le_bytes()]);
        *raw = band_features(&energy, &summary);
        let r = run_time_stats(frame);
        let fields = [
            r.mean,
            r.rms,
            r.stddev,
            r.peak,
            r.peak_to_peak,
            r.crest,
            r.skewness,
            r.kurtosis,
            r.zero_crossings as i32,
        ];
        h[1] = fnv(h[1], fields.map(i32::to_le_bytes));
    }
    h
}

/// A classifier's hash over its inputs.
pub fn hash_classes(classes: impl Iterator<Item = i32>) -> u32 {
    classes.fold(FNV_OFFSET, |h, c| fnv(h, [c.to_le_bytes()]))
}
