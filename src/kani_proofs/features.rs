//! The sensor features (`int8::features`).

use crate::int8::features::{div_frac, isqrt64, round_div_signed, round_sqrt_from_quarter};
use crate::int8::{BandTable, QBandEnergies, QMelWorkspace, QTimeStats, bands_from_edges};

/// The helpers are total: any arguments, a zero divisor included.
#[kani::proof]
#[kani::unwind(18)]
fn helpers_never_panic() {
    isqrt64(kani::any());
    round_sqrt_from_quarter(kani::any());
    round_div_signed(kani::any(), kani::any());
}

/// The long division, for up to four fractional bits.
#[kani::proof]
#[kani::unwind(6)]
fn div_frac_never_panics() {
    let frac: u32 = kani::any();
    kani::assume(frac <= 4);
    div_frac(kani::any(), kani::any(), frac);
}

/// Two samples of -8 to 7 in Q0: no panic, no overflow, and the extremes'
/// outputs as defined. (Samples of every size take the solver past five
/// minutes; the sweep and the unit tests, built with overflow checks,
/// cover the rails and the longest window.)
#[kani::proof]
#[kani::unwind(36)]
fn time_stats_never_panics() {
    let x: [i16; 2] = kani::any();
    kani::assume(x[0] >= -8 && x[0] < 8 && x[1] >= -8 && x[1] < 8);
    let r = QTimeStats::<2, 0>::forward(&x);
    assert!(r.peak_to_peak == (i32::from(x[0]) - i32::from(x[1])).abs());
    assert!(r.zero_crossings <= 1);
}

/// One frame of four samples through any tables, band layout and summary
/// range (past the bins included), floor and samples: never a panic or
/// an overflow, and a band never reads below the floor.
#[kani::proof]
#[kani::unwind(11)]
fn band_energies_never_panics() {
    let window: [i16; 4] = kani::any();
    let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
    let BandTable { start, length }: BandTable<2> = bands_from_edges(&kani::any::<[u16; 3]>());
    let bands: QBandEnergies<'_, 4, 2, 2> = QBandEnergies {
        window: &window,
        twiddle_cos: &c,
        twiddle_sin: &s,
        band_start: &start,
        band_length: &length,
        first_bin: kani::any(),
        last_bin: kani::any(),
        log_floor: kani::any(),
    };
    let mut ws = QMelWorkspace::<4, 3>::new();
    let mut out = [0i16; 2];
    let summary = bands.forward(&kani::any(), &mut out, &mut ws);
    assert!(out[0] >= bands.log_floor && out[1] >= bands.log_floor);
    assert!(summary.broadband >= bands.log_floor);
}
