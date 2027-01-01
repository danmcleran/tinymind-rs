// QLogMelSpectrogram, QMfcc and calibration::build_hann_window,
// build_mel_filterbank and build_dct_matrix against tinymind (C++)
// (cpp/qmel.hpp): frame lengths 4 to 1024, band counts that leave bands
// empty, output Q formats 0, 8 and 14, log floors from -32768 to 32767; ten
// integer test signals with pre-emphasis off and on; then random tables; then
// Hann windows of one to three samples and the filter tables of the largest FFT
// they can describe.
// tests/golden/mel/stdout.txt is the output of scripts/cpp/mel_sweep.cpp
// (scripts/compare-with-cpp.sh rebuilds it and checks the golden is
// current); this file computes the same lines.
// The sweep itself is in tests/sweeps/mel.rs, which bench/ also runs on
// Cortex-M.

#[path = "sweeps/mel.rs"]
mod mel;

use std::fmt::Write;
use tinymind::int8::calibration::{
    FftTwiddles, build_dct_matrix, build_fft_twiddles, build_hann_window, build_mel_filterbank,
};

struct Host;

impl mel::Calibrate for Host {
    fn twiddles<const N: usize, const HALF: usize>(&mut self) -> ([i16; HALF], [i16; HALF]) {
        let FftTwiddles { cos, sin } = build_fft_twiddles::<N, HALF>();
        (cos, sin)
    }

    fn tables<const N: usize, const BANDS: usize, const COEFFS: usize, const CAP: usize>(
        &mut self,
        periodic: bool,
        sample_rate: f64,
        f_min: f64,
        f_max: f64,
    ) -> Option<mel::Tables<N, BANDS, COEFFS, CAP>> {
        let fb = build_mel_filterbank::<N, BANDS, CAP>(sample_rate, f_min, f_max).ok()?;
        Some(mel::Tables {
            window: build_hann_window::<N>(periodic),
            band_start: fb.band_start,
            band_length: fb.band_length,
            weights: fb.weight_storage,
            used: fb.len,
            // The C++ reports 0 from a call with too little room; here that is an error.
            short: build_mel_filterbank::<N, BANDS, 1>(sample_rate, f_min, f_max)
                .map_or(0, |f| f.len),
            dct: build_dct_matrix::<BANDS, COEFFS>(),
        })
    }
}

fn short_window<const N: usize>(out: &mut String) {
    write!(out, "hann {N}:").unwrap();
    for (p, s) in build_hann_window::<N>(true)
        .iter()
        .zip(build_hann_window::<N>(false))
    {
        write!(out, " {p},{s}").unwrap();
    }
    writeln!(out).unwrap();
}

/// 131,069 points give 65,535 bins, the most that the `u16` tables describe.
fn largest_filterbank<const BANDS: usize>(out: &mut String, f_min: f64, f_max: f64) {
    let hash = |xs: &[u16]| {
        xs.iter()
            .flat_map(|x| x.to_le_bytes())
            .fold(0x811C_9DC5u32, |h, b| {
                (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
            })
    };
    let fb = build_mel_filterbank::<131_069, BANDS, 131_070>(16000.0, f_min, f_max).unwrap();
    writeln!(
        out,
        "largest {BANDS} used={} last={},{} start={:08x} length={:08x} weights={:08x}",
        fb.len,
        fb.band_start[BANDS - 1],
        fb.band_length[BANDS - 1],
        hash(&fb.band_start),
        hash(&fb.band_length),
        hash(fb.weights()),
    )
    .unwrap();
}

#[test]
fn mel_sweep_matches_cpp() {
    let mut out = String::new();
    mel::run(&mut out, &mut Host);
    short_window::<1>(&mut out);
    short_window::<2>(&mut out);
    short_window::<3>(&mut out);
    largest_filterbank::<1>(&mut out, 0.0, 16000.0);
    largest_filterbank::<8>(&mut out, 20.0, 8000.0);
    let golden = include_str!("golden/mel/stdout.txt");
    for (n, (got, want)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "line {}", n + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}
