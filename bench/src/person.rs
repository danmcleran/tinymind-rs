//! TFLite Micro's person detection model (MobileNet v1, 96x96x1 -> 2), int8,
//! through tools/import_tflite's TFLite importer (bench/src/gen, not
//! committed: the model is Apache-2.0, the TensorFlow Authors), F411 only, as
//! tinymind (C++)'s `SUITE=person` (v26.0). One arena plan per image, as the
//! C++ images: feature `person` the default plan (convolutions and pools write
//! over an input that dies with them), `person-all` with `overlap="all"`
//! (depthwise and pointwise layers too, in one-row bands), `person-rows` with
//! `row_stream=True` (the first 12 layers run as one row-streamed stage, each
//! inner activation kept as a window of rows). Timed as tinymind (C++)'s
//! `be_tinymind_person.cpp`: `forward` on each of make_person.py's 4 seeded
//! random inputs, the arena a static (the C++'s global); the output hash over
//! the 4 inputs must equal tinymind (C++)'s (`TM_PERSON_HASH`) under every
//! plan.
//!
//! Generate first: `python3 -I tools/import_tflite/mlperf.py person --out
//! bench/src/gen/person.rs --out-all bench/src/gen/person_all.rs --out-rows
//! bench/src/gen/person_rows.rs --data bench/src/gen/person_data.rs`.

use core::fmt::Write;
use core::hint::black_box;

use crate::board::{self, Uart};
use crate::{REPS, median};

#[path = "gen/person_data.rs"]
mod data;
#[cfg(not(any(feature = "person-all", feature = "person-rows")))]
#[path = "gen/person.rs"]
mod model;
#[cfg(feature = "person-all")]
#[path = "gen/person_all.rs"]
mod model;
#[cfg(feature = "person-rows")]
#[path = "gen/person_rows.rs"]
mod model;
use data::*;

#[cfg(not(any(feature = "person-all", feature = "person-rows")))]
const PLAN: &str = "default";
#[cfg(feature = "person-all")]
const PLAN: &str = "overlap-all";
#[cfg(feature = "person-rows")]
const PLAN: &str = "row-stream";

const ONCE: &str = "run once";

#[inline(never)]
fn forward(x: &model::Input, arena: &mut model::Arena) -> model::Output {
    model::forward(x, arena)
}

fn fnv(h: u32, out: &model::Output) -> u32 {
    out.as_flattened().as_flattened().iter().fold(h, |h, &v| {
        (h ^ u32::from(v as u8)).wrapping_mul(0x0100_0193)
    })
}

pub fn run(out: &mut Uart) {
    let _ = writeln!(out, "name=person\nplan={PLAN}");
    let arena = cortex_m::singleton!(: model::Arena = [0; model::ARENA_BYTES]).expect(ONCE);

    black_box(forward(black_box(&X[0]), arena)); // warm-up
    let mut t = [0u32; REPS];
    for (r, slot) in t.iter_mut().enumerate() {
        let x = black_box(&X[r % N_TEST]);
        let a = board::cycles();
        black_box(forward(x, arena));
        *slot = board::cycles().wrapping_sub(a);
    }
    let (min, med, max) = median(t);
    let _ = writeln!(
        out,
        "forward_min={min}\nforward_med={med}\nforward_max={max}"
    );

    // Cycles per layer of one forward, through the generated hook (a
    // separate run: the hook's own reads add a few cycles per layer). A
    // row-streamed stage runs whole inside its first layer's slot.
    struct Profile {
        start: u32,
        cycles: [u32; model::LAYER_NAMES.len()],
    }
    impl model::Hook for Profile {
        fn before(&mut self, _layer: usize) {
            self.start = board::cycles();
        }
        fn after(&mut self, layer: usize, _output: &[i8]) {
            if let Some(c) = self.cycles.get_mut(layer) {
                *c = board::cycles().wrapping_sub(self.start);
            }
        }
    }
    let mut profile = Profile {
        start: 0,
        cycles: [0; model::LAYER_NAMES.len()],
    };
    black_box(model::forward_with_hook(&X[0], arena, &mut profile));
    for (name, c) in model::LAYER_NAMES.iter().zip(profile.cycles) {
        let _ = writeln!(out, "layer_{name}={c}");
    }

    // tinymind's FNV-1a hash over every output byte of the 4 inputs.
    let h = X
        .iter()
        .fold(0x811C_9DC5u32, |h, x| fnv(h, &forward(x, arena)));
    let _ = writeln!(
        out,
        "n_test={N_TEST}\narena_bytes={}\nhash=0x{h:08X}\nexpect_hash=0x{EXPECT_HASH:08X}\nhash_match={}",
        model::ARENA_BYTES,
        u32::from(h == EXPECT_HASH)
    );
}
