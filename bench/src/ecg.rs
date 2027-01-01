//! The heartbeat classifier of tinymind (C++)'s framework comparison
//! (`benchmarks/framework_comparison_f411`, `SUITE=ecg`): the generated model
//! of the `tflite_ecg_int8` example (720 bytes of weights, a 480-byte arena).
//! The model is the module `tools/import_tflite/example_ecg.py` generates,
//! which `tests/tflite_ecg_golden.rs` checks against the C++ example; the
//! inputs are its 60 heartbeats (`data/ecg_beats.bin`), or the first 12 on the
//! L031, whose flash is short, as in the C++. The hash of the outputs must
//! equal that of TFLite Micro's. Timed as the C++ times it: 33
//! calls cycling through the beats, the median reported.

use core::fmt::Write;
use core::hint::black_box;

use crate::board::{self, Uart};
use crate::{REPS, median};

#[path = "../../examples/common/tflite_ecg_model.rs"]
#[allow(dead_code)]
mod model;
#[path = "../../examples/common/tflite_ecg_reference.rs"]
mod reference;

const INPUTS: usize = reference::INPUTS;
/// N, S and V take turns, so a multiple of three holds as many of each.
const BEATS: usize = if cfg!(feature = "l031") {
    12
} else {
    reference::BEATS
};

/// The beats this image holds: the others stay out of its flash.
static INPUT: [model::Input; BEATS] = {
    let all = include_bytes!("../../data/ecg_beats.bin");
    assert!(all.len() == reference::BEATS * INPUTS);
    let mut beats: [model::Input; BEATS] = [[[[0; 1]; INPUTS]; 1]; BEATS];
    let mut i = 0;
    while i < BEATS * INPUTS {
        beats[i / INPUTS][0][i % INPUTS][0] = all[i] as i8;
        i += 1;
    }
    beats
};

/// FNV-1a over int8 outputs (C++ `be_hash`).
const fn fnv(mut h: u32, outputs: &[i8], count: usize) -> u32 {
    let mut i = 0;
    while i < count {
        h = (h ^ outputs[i] as u8 as u32).wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

const SEED: u32 = 0x811C_9DC5;
/// The hash of TFLite Micro's outputs for these beats, computed when the image
/// is built, as the C++ does.
const EXPECT_HASH: u32 = fnv(SEED, &reference::TFLM, BEATS * reference::CLASSES);

/// The timed call (C++ `be_invoke`, `noinline` there too).
#[inline(never)]
fn infer(x: &model::Input, y: &mut model::Output, arena: &mut model::Arena) {
    *y = model::forward(x, arena);
}

pub fn run(out: &mut Uart) {
    let _ = writeln!(
        out,
        "name=ecg\narena_bytes={}\nweight_bytes={}",
        model::ARENA_BYTES,
        model::WEIGHT_BYTES
    );
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let mut y: model::Output = [0; reference::CLASSES];
    infer(black_box(&INPUT[0]), &mut y, &mut arena); // warm-up
    let (min, med, max) = median(core::array::from_fn::<_, REPS, _>(|r| {
        // From SRAM, as the C++ harness loads each beat before the timed call.
        let x = INPUT[r % BEATS];
        let a = board::cycles();
        infer(black_box(&x), &mut y, &mut arena);
        board::cycles().wrapping_sub(a)
    }));
    let _ = writeln!(
        out,
        "infer_min={min}\ninfer_med={med}\ninfer_max={max}\nn_test={BEATS}"
    );
    let mut h = SEED;
    for x in &INPUT {
        infer(x, &mut y, &mut arena);
        h = fnv(h, &y, y.len());
    }
    let _ = writeln!(
        out,
        "hash=0x{h:08X}\nexpect_hash=0x{EXPECT_HASH:08X}\nhash_match={}",
        u32::from(h == EXPECT_HASH)
    );
    #[cfg(feature = "ecg-profile")]
    profile(out, &mut arena);
}

/// Cycles per layer, from the generated model's hook, in an image of its own,
/// so that the timing above is of the plain model. The layers stay inlined into
/// `forward_with_hook`, so one layer's count can include work the compiler moved.
#[cfg(feature = "ecg-profile")]
#[inline(never)]
fn profile(out: &mut Uart, arena: &mut model::Arena) {
    struct Profile {
        start: u32,
        cycles: [u32; model::LAYER_NAMES.len()],
    }
    impl model::Hook for Profile {
        fn before(&mut self, _layer: usize) {
            self.start = board::cycles();
        }
        fn after(&mut self, layer: usize, _output: &[i8]) {
            self.cycles[layer] = board::cycles().wrapping_sub(self.start);
        }
    }
    let mut hook = Profile {
        start: 0,
        cycles: [0; model::LAYER_NAMES.len()],
    };
    let x = INPUT[0];
    black_box(model::forward_with_hook(black_box(&x), arena, &mut hook));
    for (name, cycles) in model::LAYER_NAMES.iter().zip(hook.cycles) {
        let _ = writeln!(out, "layer.{name}={cycles}");
    }
}
