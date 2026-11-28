//! The MLPerf Tiny streaming wake word model (MLPerf Tiny v1.3), int8, through
//! tools/import_tflite's TFLite importer (bench/src/gen, not committed: the
//! model is Apache-2.0, MLCommons), feature `mlperf-sww`, F411 only. Two
//! modules from the one .tflite file: `forward` over the whole 30-frame window
//! (the reference firmware runs it every 32 ms) and `step`, which takes one new
//! 40-value frame and keeps, between calls, the frames each layer still needs.
//! Timed as tinymind (C++)'s `be_tinymind_sww.cpp`: `forward` on each of
//! make_mlperf.py's 8 windows of seeded quiet frames; `step` on each window's
//! newest frame, after an untimed `reset` and replay of the frames before it.
//! The output hash over the 8 windows must equal tinymind (C++)'s
//! (`TM_MLPERF_SWW_HASH`), for both.
//!
//! Generate first: `python3 -I tools/import_tflite/mlperf.py sww --out
//! bench/src/gen/mlperf_sww.rs --out-stream bench/src/gen/mlperf_sww_stream.rs
//! --data bench/src/gen/mlperf_sww_data.rs`.

use core::fmt::Write;
use core::hint::black_box;

use crate::board::{self, Uart};
use crate::{REPS, median};

#[path = "gen/mlperf_sww_data.rs"]
mod data;
#[path = "gen/mlperf_sww.rs"]
mod model;
#[path = "gen/mlperf_sww_stream.rs"]
mod stream;
use data::*;

/// Window `s`: frames `s .. s + WINDOW_FRAMES`.
fn window(s: usize) -> model::Input {
    let mut x: model::Input = [[[0; stream::FRAME_SIZE]; 1]; stream::WINDOW_FRAMES];
    x.as_flattened_mut()
        .as_flattened_mut()
        .copy_from_slice(FRAMES[s..s + stream::WINDOW_FRAMES].as_flattened());
    x
}

#[inline(never)]
fn forward(x: &model::Input, arena: &mut model::Arena) -> model::Output {
    model::forward(x, arena)
}

#[inline(never)]
fn step(
    frame: &stream::Frame,
    state: &mut stream::State,
    arena: &mut stream::Arena,
) -> stream::Output {
    stream::step(frame, state, arena)
}

/// Reset `state` and step through the frames before window `s`'s newest
/// (untimed); returns that newest frame's index.
fn replay(s: usize, state: &mut stream::State, arena: &mut stream::Arena) -> usize {
    stream::reset(state);
    let newest = stream::WINDOW_FRAMES - 1 + s;
    for frame in &FRAMES[..newest] {
        black_box(step(frame, state, arena));
    }
    newest
}

fn fnv(h: u32, out: &[i8]) -> u32 {
    out.iter().fold(h, |h, &v| {
        (h ^ u32::from(v as u8)).wrapping_mul(0x0100_0193)
    })
}

pub fn run(out: &mut Uart) {
    let _ = writeln!(out, "name=mlperf-sww");
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let mut state: stream::State = [0; stream::STATE_BYTES];
    let mut stream_arena: stream::Arena = [0; stream::ARENA_BYTES];

    let windows: [model::Input; N_TEST] = core::array::from_fn(window);
    black_box(forward(black_box(&windows[0]), &mut arena)); // warm-up
    let mut t = [0u32; REPS];
    for (r, slot) in t.iter_mut().enumerate() {
        let x = black_box(&windows[r % N_TEST]);
        let a = board::cycles();
        black_box(forward(x, &mut arena));
        *slot = board::cycles().wrapping_sub(a);
    }
    let (min, med, max) = median(t);
    let _ = writeln!(
        out,
        "forward_min={min}\nforward_med={med}\nforward_max={max}"
    );

    let mut t = [0u32; REPS];
    for (r, slot) in t.iter_mut().enumerate() {
        let newest = replay(r % N_TEST, &mut state, &mut stream_arena);
        let frame = black_box(&FRAMES[newest]);
        let a = board::cycles();
        black_box(step(frame, &mut state, &mut stream_arena));
        *slot = board::cycles().wrapping_sub(a);
    }
    let (min, med, max) = median(t);
    let _ = writeln!(out, "step_min={min}\nstep_med={med}\nstep_max={max}");

    // Cycles per layer of one step, through the generated hook (a separate,
    // untimed-above run: the hook's own reads add a few cycles per layer).
    struct Profile {
        start: u32,
        cycles: [u32; stream::LAYER_NAMES.len()],
    }
    impl stream::Hook for Profile {
        fn before(&mut self, _layer: usize) {
            self.start = board::cycles();
        }
        fn after(&mut self, layer: usize, _output: &[i8]) {
            if let Some(c) = self.cycles.get_mut(layer) {
                *c = board::cycles().wrapping_sub(self.start);
            }
        }
    }
    let newest = replay(0, &mut state, &mut stream_arena);
    let mut profile = Profile {
        start: 0,
        cycles: [0; stream::LAYER_NAMES.len()],
    };
    black_box(stream::step_with_hook(
        &FRAMES[newest],
        &mut state,
        &mut stream_arena,
        &mut profile,
    ));
    for (name, c) in stream::LAYER_NAMES.iter().zip(profile.cycles) {
        let _ = writeln!(out, "step_layer_{name}={c}");
    }

    // Every window, both ways: tinymind's FNV-1a hash over every output byte.
    let (mut hf, mut hs) = (0x811C_9DC5u32, 0x811C_9DC5u32);
    stream::reset(&mut state);
    for (f, frame) in FRAMES.iter().enumerate() {
        let y = step(frame, &mut state, &mut stream_arena);
        if f + 1 >= stream::WINDOW_FRAMES {
            hs = fnv(hs, &y);
        }
    }
    for x in &windows {
        hf = fnv(hf, &forward(x, &mut arena));
    }
    let _ = writeln!(
        out,
        "n_test={N_TEST}\nstate_bytes={}\nstream_arena_bytes={}\nwhole_arena_bytes={}",
        stream::STATE_BYTES,
        stream::ARENA_BYTES,
        model::ARENA_BYTES
    );
    let _ = writeln!(
        out,
        "forward_hash=0x{hf:08X}\nstep_hash=0x{hs:08X}\nexpect_hash=0x{EXPECT_HASH:08X}\nhash_match={}",
        u32::from(hf == EXPECT_HASH && hs == EXPECT_HASH)
    );
}
