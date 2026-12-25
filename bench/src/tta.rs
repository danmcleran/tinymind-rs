//! The test-time adaptation workload of tinymind (C++)'s
//! `benchmarks/tier1_onboard` (#357): the adaptive digits model
//! (examples/common/onnx_digits_adapt_model.rs, its four convolutions
//! adapted, pixel step 4) on the 8 test digits of gen_tables.cpp
//! (tests/golden/features/tables.h). The board calibrates on the clean
//! digits, and its targets must equal the host's (`kTtaTargets`); it then
//! adapts to a drifted copy of them (a sensor reading 0.75 x + 0.1), and
//! the outputs over three passes must hash to `HASH_TTA`. Timed as the C++
//! times it, on the drifted digits: `forward` (`digits_int8`), `calibrate`
//! on the clean ones, and `forward_adapted` observing every frame and none.
//! The helpers are tests/sweeps/tta_bench.rs, which tests/tta_bench.rs
//! checks on the host. With `tta-small` (the L031, whose 32 KB of flash
//! holds `forward_adapted` alone, as the C++'s `TTA_BOARD_SMALL`) the targets
//! come from the host's calibration and only `forward_adapted` is timed.

use core::fmt::Write;
use core::hint::black_box;

use crate::REPS;
use crate::board::{self, Uart};

#[allow(dead_code)]
mod tables {
    include!(concat!(env!("OUT_DIR"), "/features_tables.rs"));
}

#[path = "../../examples/common/onnx_digits_reference.rs"]
mod reference;

#[path = "../../examples/common/onnx_digits_adapt_model.rs"]
mod model;

#[path = "../../tests/sweeps/tta_bench.rs"]
mod tta_bench;

use tta_bench::*;

/// Median (with minimum and maximum) of `REPS` timings by insertion sort, as
/// bench/src/digits.rs (`sort_unstable` is 4 KB of code on the M0+).
#[inline(never)]
fn median(mut t: [u32; REPS]) -> (u32, u32, u32) {
    for i in 1..t.len() {
        let mut j = i;
        while j > 0 && t[j - 1] > t[j] {
            t.swap(j - 1, j);
            j -= 1;
        }
    }
    (t[0], t[REPS / 2], t[REPS - 1])
}

/// The plain forward on the adaptive model (C++ `runDigitsInt8`).
#[cfg(not(feature = "tta-small"))]
#[inline(never)]
fn run_forward(x: &model::Input, arena: &mut model::Arena) -> model::Output {
    model::forward(x, arena)
}

fn report(out: &mut Uart, name: &str, t: [u32; REPS], matched: bool) {
    let (min, med, max) = median(t);
    // Without a `{}` of a string, as main.rs's board name.
    for (what, value) in [
        ("_min=", min),
        ("_med=", med),
        ("_max=", max),
        ("_match=", u32::from(matched)),
    ] {
        crate::put(out, name);
        crate::put(out, what);
        let _ = writeln!(out, "{value}");
    }
}

/// Each static is taken once.
const ONCE: &str = "once";

/// The host's targets, in flash (the L031 image).
#[cfg(feature = "tta-small")]
static TARGETS: model::AdaptationTargets = targets_from_words(&tables::TTA_TARGETS);

pub fn run(out: &mut Uart) {
    let pixels = &tables::DIGIT_PIXELS;
    // The arena and the frames are statics, as the C++'s (`gArena`, `gIn`,
    // `gDrift`): on the stack the L031 image needed more than its 8 KB.
    const NO_FRAMES: [model::Input; FRAMES] = [[[[0; 1]; 8]; 8]; FRAMES];
    #[cfg(not(feature = "tta-small"))]
    let clean = cortex_m::singleton!(: [model::Input; FRAMES] = NO_FRAMES).expect(ONCE);
    let drifted = cortex_m::singleton!(: [model::Input; FRAMES] = NO_FRAMES).expect(ONCE);
    for (s, x) in drifted.iter_mut().enumerate() {
        *x = drift_input(&digits_input(&pixels[s]));
        #[cfg(not(feature = "tta-small"))]
        {
            clean[s] = digits_input(&pixels[s]);
        }
    }
    let arena = cortex_m::singleton!(: model::Arena = [0; model::ARENA_BYTES]).expect(ONCE);
    #[cfg(not(feature = "tta-small"))]
    let mut calib = model::Calibration::new();

    // The board's own calibration must reproduce the host's targets.
    #[cfg(not(feature = "tta-small"))]
    let targets = calibrate_digits(pixels, arena, &mut calib);
    #[cfg(not(feature = "tta-small"))]
    let targets_match = target_words(&targets) == tables::TTA_TARGETS;
    #[cfg(feature = "tta-small")]
    let targets = &TARGETS;
    #[cfg(feature = "tta-small")]
    let targets_match = true;
    // The adapted outputs over three drifted passes, against the host's; the
    // adaptation then carries on in the timed runs.
    let mut adapt = model::init_adaptation(&targets, MOMENTUM_SHIFT);
    let h = hash_digits_adapted(pixels, arena, &mut adapt);
    let matched = targets_match && h == tables::HASH_TTA;

    let mut t = [0u32; REPS];
    #[cfg(not(feature = "tta-small"))]
    {
        black_box(run_forward(black_box(&drifted[0]), arena));
        for (r, slot) in t.iter_mut().enumerate() {
            let x = black_box(&drifted[r % FRAMES]);
            let a = board::cycles();
            let y = run_forward(x, arena);
            *slot = board::cycles().wrapping_sub(a);
            black_box(y);
        }
        report(out, "digits_int8", t, matched);
        for (r, slot) in t.iter_mut().enumerate() {
            let x = black_box(&clean[r % FRAMES]);
            let a = board::cycles();
            let y = run_calibrate(&mut calib, x, arena);
            *slot = board::cycles().wrapping_sub(a);
            black_box(y);
        }
        report(out, "digits_calibrate", t, matched);
    }
    for observe in [true, false] {
        for (r, slot) in t.iter_mut().enumerate() {
            let x = black_box(&drifted[r % FRAMES]);
            let a = board::cycles();
            let y = run_adapted(&mut adapt, x, arena, black_box(observe));
            *slot = board::cycles().wrapping_sub(a);
            black_box(y);
        }
        let name = if observe {
            "digits_adapted"
        } else {
            "digits_adapted_unobserved"
        };
        report(out, name, t, matched);
    }
    let _ = writeln!(
        out,
        "targets_match={}\nadapt_ram={}\ntargets_ram={}",
        u32::from(targets_match),
        core::mem::size_of_val(&adapt),
        core::mem::size_of::<model::AdaptationTargets>(),
    );
    #[cfg(not(feature = "tta-small"))]
    let _ = writeln!(out, "calib_ram={}", core::mem::size_of_val(&calib));
}
