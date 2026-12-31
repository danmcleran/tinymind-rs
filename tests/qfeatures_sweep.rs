// QTimeStats, QBandEnergies, bands_from_edges and the calibration builders
// build_band_edges_from_hz and build_log_spaced_band_edges against tinymind
// (C++) (cpp/qfeatures.hpp): time statistics over windows of 2 to 16,384
// samples in Q0 to Q14, band energies over frames of 4 to 1,024 with built
// and random tables, and the edge builders over a grid of ranges.
// tests/golden/qfeatures/stdout.txt is the output of
// scripts/cpp/qfeatures_sweep.cpp (scripts/compare-with-cpp.sh rebuilds it
// and checks the golden is current); this file computes the same lines.
// The part that needs no libm is in tests/sweeps/qfeatures.rs, which bench/
// also runs on Cortex-M.

#[path = "sweeps/qfeatures.rs"]
mod qfeatures;

use std::fmt::Write;

use qfeatures::{List, Rng, hash, run_frames};
use tinymind::int8::calibration::{
    FftTwiddles, build_band_edges_from_hz, build_fft_twiddles, build_hann_window,
    build_log_spaced_band_edges,
};
use tinymind::int8::{BandTable, QBandEnergies, bands_from_edges};

struct Host;

impl qfeatures::Calibrate for Host {
    fn twiddles<const N: usize, const HALF: usize>(&mut self) -> ([i16; HALF], [i16; HALF]) {
        let FftTwiddles { cos, sin } = build_fft_twiddles::<N, HALF>();
        (cos, sin)
    }
}

fn built<
    const N: usize,
    const HALF: usize,
    const BINS: usize,
    const BANDS: usize,
    const EDGES: usize,
    const FRAC: u32,
>(
    out: &mut String,
    rng: &mut Rng,
    name: &str,
    (first_bin, last_bin): (u16, u16),
    log_floor: i16,
) {
    let window = build_hann_window::<N>(true);
    let FftTwiddles { cos, sin } = build_fft_twiddles::<N, HALF>();
    let edges = build_log_spaced_band_edges::<EDGES>(1, BINS as u16).unwrap();
    let BandTable { start, length }: BandTable<BANDS> = bands_from_edges(&edges);
    writeln!(
        out,
        "tables {name} start={:08x} length={:08x}",
        hash(start.map(u16::to_le_bytes)),
        hash(length.map(u16::to_le_bytes))
    )
    .unwrap();
    let layer: QBandEnergies<'_, N, HALF, BANDS, FRAC> = QBandEnergies {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &start,
        band_length: &length,
        first_bin,
        last_bin,
        log_floor,
    };
    run_frames::<N, HALF, BINS, BANDS, FRAC>(out, rng, name, &layer);
}

fn log_spaced<const EDGES: usize>(out: &mut String) {
    let bands = EDGES as u32 - 1;
    let mut first = 1;
    while first < 40 {
        let mut end = first + bands;
        while end < 60000 {
            let edges = build_log_spaced_band_edges::<EDGES>(first as u16, end as u16).unwrap();
            writeln!(out, "log {}", List(&edges, EDGES)).unwrap();
            end = end * 3 + 1;
        }
        // One bin short of a bin per band: the C++ leaves it to the caller.
        assert!(
            build_log_spaced_band_edges::<EDGES>(first as u16, (first + bands - 1) as u16).is_err()
        );
        first = first * 2 + 1;
    }
}

fn from_hz<const N: usize>(out: &mut String, rate: f64) {
    let hz = [
        -5.0, 0.0, 10.0, 12.5, 12.6, 99.9, 100.0, 1600.0, 1600.1, 99999.0,
    ];
    let edges = build_band_edges_from_hz::<N, 10>(rate, &hz).unwrap();
    let BandTable { start, length }: BandTable<9> = bands_from_edges(&edges);
    writeln!(out, "hz {}", List(&edges, 10)).unwrap();
    writeln!(out, "start {}", List(&start, 9)).unwrap();
    writeln!(out, "length {}", List(&length, 9)).unwrap();
}

#[test]
fn qfeatures_sweep_matches_cpp() {
    let mut out = String::new();
    let mut rng = Rng::new();
    qfeatures::run(&mut out, &mut rng, &mut Host);

    built::<4, 2, 3, 2, 3, 8>(&mut out, &mut rng, "n4", (0, 2), -32768);
    built::<64, 32, 33, 10, 11, 8>(&mut out, &mut rng, "n64", (1, 32), -1500);
    built::<256, 128, 129, 8, 9, 8>(&mut out, &mut rng, "n256", (1, 128), -32768);
    built::<256, 128, 129, 32, 33, 0>(&mut out, &mut rng, "n256-q0", (5, 60), -128);
    built::<512, 256, 257, 16, 17, 14>(&mut out, &mut rng, "n512-q14", (0, 256), -32768);
    built::<1024, 512, 513, 20, 21, 8>(&mut out, &mut rng, "n1024", (2, 511), 32767);

    log_spaced::<2>(&mut out);
    log_spaced::<4>(&mut out);
    log_spaced::<9>(&mut out);
    log_spaced::<34>(&mut out);
    from_hz::<256>(&mut out, 3200.0);
    from_hz::<1024>(&mut out, 44100.0);
    from_hz::<4>(&mut out, 8.0);
    qfeatures::uneven_edges(&mut out);

    let golden = include_str!("golden/qfeatures/stdout.txt");
    for (n, (got, want)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "line {}", n + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}
