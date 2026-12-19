//! The faults workload of tinymind (C++)'s `benchmarks/tier1_onboard`
//! (`IMG=faults`): the `vibration_faults` example's front ends and
//! classifier, on `tests/sweeps/faults_bench.rs`. The tables are tinymind
//! (C++)'s (tests/golden/features/tables.h, which tests/features_bench.rs
//! checks this crate's calibration reproduces), and each workload's hash over
//! its 8 inputs must equal the one gen_tables.cpp printed. Timed as the C++
//! times it: frames regenerated outside the timed region, 33 runs cycling
//! through the 8 inputs, the median reported.
//!
//! Feature `faults` runs everything (one image, as the C++); `faults-mel` and
//! `faults-bands` hold the log-mel front ends with the 32-feature classifier
//! and the bands, the time statistics and the 9-feature classifier.

use core::fmt::Write;
use core::hint::black_box;

use crate::board::{self, Uart};
use crate::{REPS, median};

#[allow(dead_code)]
#[path = "../../tests/sweeps/faults_bench.rs"]
mod faults_bench;
#[allow(dead_code)]
#[path = "../../tests/sweeps/features_bench.rs"]
mod features_bench;
use faults_bench::*;
#[cfg(feature = "faults-mel")]
use features_bench::{BANDS, Mel, run_mel};
use features_bench::{FRAMES, MEL_N, Workspace, make_frame};

#[allow(dead_code)]
mod tables {
    include!(concat!(env!("OUT_DIR"), "/features_tables.rs"));
}
use tables::*;

#[cfg(feature = "faults-mel")]
static MEL: Mel<'static> = Mel {
    window: &WINDOW,
    twiddle_cos: &TW_COS,
    twiddle_sin: &TW_SIN,
    band_start: &BAND_START,
    band_length: &BAND_LENGTH,
    weights: &MEL_WEIGHTS,
    preemphasis: 0,
    log_floor: -32768,
};
#[cfg(feature = "faults-mel")]
static NARROW: MelNarrow<'static> = MelNarrow {
    window: &WINDOW,
    twiddle_cos: &TW_COS,
    twiddle_sin: &TW_SIN,
    band_start: &NARROW_START,
    band_length: &NARROW_LENGTH,
    weights: &NARROW_WEIGHTS,
    preemphasis: 0,
    log_floor: -32768,
};
#[cfg(feature = "faults-mel")]
static MEL_CLASSIFIER: MelClassifier<'static> = FaultClassifier {
    center: &MEL_CLS_CENTER,
    gain: &MEL_CLS_GAIN,
    whitening: &MEL_CLS_WHITENING,
    offset: &MEL_CLS_OFFSET,
    shift: &MEL_CLS_SHIFT,
    bias: &MEL_CLS_BIAS,
};
#[cfg(feature = "faults-bands")]
static BAND_ENERGIES: Bands<'static> = Bands {
    window: &WINDOW,
    twiddle_cos: &TW_COS,
    twiddle_sin: &TW_SIN,
    band_start: &FAULT_BAND_START,
    band_length: &FAULT_BAND_LENGTH,
    first_bin: 1,
    last_bin: MEL_N as u16 / 2,
    log_floor: -32768,
};
#[cfg(feature = "faults-bands")]
static BAND_CLASSIFIER: BandClassifier<'static> = FaultClassifier {
    center: &BAND_CLS_CENTER,
    gain: &BAND_CLS_GAIN,
    whitening: &BAND_CLS_WHITENING,
    offset: &BAND_CLS_OFFSET,
    shift: &BAND_CLS_SHIFT,
    bias: &BAND_CLS_BIAS,
};

fn report(out: &mut Uart, name: &str, t: [u32; REPS], matched: bool) {
    let (min, med, max) = median(t);
    let _ = writeln!(
        out,
        "{name}_min={min}\n{name}_med={med}\n{name}_max={max}\n{name}_match={}",
        u32::from(matched)
    );
}

/// Times `f` over the frames, regenerating each outside the timed region.
#[inline(always)]
fn time_frames(frame: &mut [i16; MEL_N], mut f: impl FnMut(&[i16; MEL_N])) -> [u32; REPS] {
    core::array::from_fn(|r| {
        make_frame(frame, 1 + (r % FRAMES) as u32);
        let a = board::cycles();
        f(frame);
        board::cycles().wrapping_sub(a)
    })
}

/// Times a classifier over its inputs.
#[inline(always)]
fn time_classes<const F: usize>(
    raw: &[[i32; F]; FRAMES],
    f: impl Fn(&[i32; F]) -> i32,
) -> [u32; REPS] {
    core::array::from_fn(|r| {
        let x = &raw[r % FRAMES];
        let a = board::cycles();
        black_box(f(x));
        board::cycles().wrapping_sub(a)
    })
}

pub fn run(out: &mut Uart) {
    let _ = writeln!(out, "name=faults\nframe={MEL_N}");
    let mut ws = Workspace::new();
    let mut frame = [0i16; MEL_N];
    #[cfg(feature = "faults-mel")]
    run_mels(out, &mut ws, &mut frame);
    #[cfg(feature = "faults-bands")]
    run_band_workloads(out, &mut ws, &mut frame);
}

#[cfg(feature = "faults-mel")]
#[inline(never)]
fn run_mels(out: &mut Uart, ws: &mut Workspace, frame: &mut [i16; MEL_N]) {
    let mut raw = [[0i32; BANDS]; FRAMES];
    let h = hash_fault_mels(&MEL, &NARROW, ws, frame, &mut raw);
    let mut log_mel = [0i16; BANDS];
    let t = time_frames(frame, |x| run_mel(black_box(&MEL), x, &mut log_mel, ws));
    report(out, "logmel_256x32", t, h[0] == HASH_FAULT_MEL32);
    let mut narrow = [0i16; MEL_NARROW];
    let t = time_frames(frame, |x| {
        run_mel_narrow(black_box(&NARROW), x, &mut narrow, ws)
    });
    report(out, "logmel_256x8", t, h[1] == HASH_FAULT_MEL8);
    black_box((&log_mel, &narrow));

    let h = hash_classes(raw.iter().map(|x| run_mel_classifier(&MEL_CLASSIFIER, x)));
    let t = time_classes(&raw, |x| run_mel_classifier(black_box(&MEL_CLASSIFIER), x));
    report(out, "classify_32x4", t, h == HASH_FAULT_MEL_CLS);
}

#[cfg(feature = "faults-bands")]
#[inline(never)]
fn run_band_workloads(out: &mut Uart, ws: &mut Workspace, frame: &mut [i16; MEL_N]) {
    let mut raw = [[0i32; BAND_FEATURES]; FRAMES];
    let h = hash_fault_bands(&BAND_ENERGIES, ws, frame, &mut raw);
    let mut energy = [0i16; FAULT_BANDS];
    let t = time_frames(frame, |x| {
        black_box(run_bands(black_box(&BAND_ENERGIES), x, &mut energy, ws));
    });
    report(out, "bands_256x8", t, h[0] == HASH_FAULT_BANDS);
    let t = time_frames(frame, |x| {
        black_box(run_time_stats(x));
    });
    report(out, "timestats_256", t, h[1] == HASH_FAULT_STATS);

    let h = hash_classes(raw.iter().map(|x| run_band_classifier(&BAND_CLASSIFIER, x)));
    let t = time_classes(&raw, |x| {
        run_band_classifier(black_box(&BAND_CLASSIFIER), x)
    });
    report(out, "classify_9x4", t, h == HASH_FAULT_BAND_CLS);
}
