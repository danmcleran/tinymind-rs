// The test-time adaptation workload of tinymind (C++)'s on-board benchmark
// (benchmarks/tier1_onboard, #357): the adaptive digits model
// (examples/common/onnx_digits_adapt_model.rs, pixel step 4) calibrated on
// the 8 clean test digits, then adapted to a drifted copy of them. Ported
// from its tier1_common.hpp (`driftInput8`, `calibrateDigits`,
// `hashDigitsAdapted`); shared by tests/tta_bench.rs, which checks the
// targets and the hash against gen_tables.cpp's (tests/golden/features/
// tables.h), and bench/src/tta.rs, which times it on the boards. The
// including module provides `model` (the adaptive digits module) and
// `reference` (onnx_digits_reference.rs).

#![allow(dead_code)]

use super::model::{self, Adaptation, AdaptationTargets, Arena, Calibration, Input, Output};
use super::reference::PIXEL_TO_INPUT;
use tinymind::int8::QTtaTargets;

/// gen_tables.cpp's test digits (C++ `kFrames`).
pub const FRAMES: usize = 8;

/// A test digit (pixels 0..16) on the model's input grid (C++
/// `digitsInput8`).
pub fn digits_input(pixels: &[u8; 64]) -> Input {
    core::array::from_fn(|r| {
        core::array::from_fn(|c| [PIXEL_TO_INPUT[usize::from(pixels[r * 8 + c])]])
    })
}

/// A drifted sensor: the pixel intensity x in [0, 1] read as 0.75 x + 0.1,
/// on the input grid (scale 1/255, zero point -128) (C++ `driftInput8`).
pub fn drift_input(x: &Input) -> Input {
    x.map(|row| {
        row.map(|[v]| {
            let v = ((i32::from(v) + 128) * 3 + 2) / 4 + 26 - 128;
            [v.min(127) as i8]
        })
    })
}

/// One calibration frame (C++ `runDigitsCalibrate`, `noinline` there too).
#[inline(never)]
pub fn run_calibrate(calib: &mut Calibration, x: &Input, arena: &mut Arena) -> Output {
    model::calibrate(calib, x, arena)
}

/// One adapted frame, observing it or not (C++ `runDigitsAdapted`: one copy
/// for both forms).
#[inline(never)]
pub fn run_adapted(
    adapt: &mut Adaptation<'_>,
    x: &Input,
    arena: &mut Arena,
    observe: bool,
) -> Output {
    model::forward_adapted(adapt, x, arena, observe)
}

/// The clean-data targets: [`model::calibrate`] over the clean frames (C++
/// `calibrateDigits`).
pub fn calibrate_digits(
    pixels: &[[u8; 64]; FRAMES],
    arena: &mut Arena,
    calib: &mut Calibration,
) -> AdaptationTargets {
    model::reset_calibration(calib);
    for p in pixels {
        run_calibrate(calib, &digits_input(p), arena);
    }
    model::calibration_targets(calib)
}

/// FNV-1a over the outputs' bytes (C++ `t1::fnv`).
pub fn fnv(mut h: u32, out: &Output) -> u32 {
    for &v in out {
        h = (h ^ u32::from(v as u8)).wrapping_mul(16_777_619);
    }
    h
}

/// The momentum `adapt` starts with: 2^-3 (C++ `initAdaptation(.., 3u)`).
pub const MOMENTUM_SHIFT: u32 = 3;

/// Hash [`model::forward_adapted`]'s outputs over three passes of the
/// drifted frames, every other frame observed, from `adapt` as
/// [`model::init_adaptation`] with [`MOMENTUM_SHIFT`] left it (C++
/// `hashDigitsAdapted`, which initialises it too). The adaptation carries on
/// in the timed runs.
pub fn hash_digits_adapted(
    pixels: &[[u8; 64]; FRAMES],
    arena: &mut Arena,
    adapt: &mut Adaptation<'_>,
) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for s in 0..3 * FRAMES {
        let x = drift_input(&digits_input(&pixels[s % FRAMES]));
        h = fnv(h, &run_adapted(adapt, &x, arena, s % 2 == 0));
    }
    h
}

/// The targets as the C++ struct's int64 words, in memory order (C++
/// `kTtaTargets`, a memcpy of `ModelAdaptationTargets`).
pub fn target_words(t: &AdaptationTargets) -> [i64; 80] {
    let mut w = [0i64; 80];
    let parts: [&[i64]; 8] = [
        &t.c1_conv.mean_q16,
        &t.c1_conv.var_q8,
        &t.c2_conv.mean_q16,
        &t.c2_conv.var_q8,
        &t.dw_conv.mean_q16,
        &t.dw_conv.var_q8,
        &t.pw_conv.mean_q16,
        &t.pw_conv.var_q8,
    ];
    let mut n = 0;
    for p in parts {
        for &v in p {
            w[n] = v;
            n += 1;
        }
    }
    w
}

/// The targets from the C++ struct's int64 words ([`target_words`]
/// reversed), at compile time: the L031 image keeps the host's in flash, as
/// the C++'s takes them from the host.
pub const fn targets_from_words(w: &[i64; 80]) -> AdaptationTargets {
    const fn fill<const N: usize>(dst: &mut [i64; N], w: &[i64; 80], at: usize) -> usize {
        let mut i = 0;
        while i < N {
            dst[i] = w[at + i];
            i += 1;
        }
        at + N
    }
    let mut t = AdaptationTargets {
        c1_conv: QTtaTargets::new(),
        c2_conv: QTtaTargets::new(),
        dw_conv: QTtaTargets::new(),
        pw_conv: QTtaTargets::new(),
    };
    let mut at = 0;
    at = fill(&mut t.c1_conv.mean_q16, w, at);
    at = fill(&mut t.c1_conv.var_q8, w, at);
    at = fill(&mut t.c2_conv.mean_q16, w, at);
    at = fill(&mut t.c2_conv.var_q8, w, at);
    at = fill(&mut t.dw_conv.mean_q16, w, at);
    at = fill(&mut t.dw_conv.var_q8, w, at);
    at = fill(&mut t.pw_conv.mean_q16, w, at);
    fill(&mut t.pw_conv.var_q8, w, at);
    t
}
