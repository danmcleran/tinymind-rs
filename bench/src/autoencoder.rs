//! The autoencoder workload of tinymind (C++)'s `benchmarks/tier1_onboard`
//! (`IMG=autoencoder`): the generated model of the
//! `tflite_autoencoder_digits_int8` example (64-48-8-48-64 and a sigmoid, in a
//! 112-byte arena) and its anomaly score, `model_reconstruction_error`
//! (`QReconstructionError` over 64 int8 values). The model is the module
//! `tools/import_tflite/example_autoencoder.py` generates, which
//! `tests/tflite_autoencoder_digits_golden.rs` checks against the C++ example;
//! the inputs are the 8 test digits of tinymind (C++)'s gen_tables.cpp
//! (tests/golden/features/tables.h), and the hashes of the outputs and of the
//! scores over them must equal the ones it printed. Timed as the C++ times
//! it: 33 calls cycling through the 8 inputs, the median reported.

use core::fmt::Write;
use core::hint::black_box;

use crate::board::{self, Uart};
use crate::{REPS, median};

#[path = "../../examples/common/tflite_autoencoder_digits_model.rs"]
#[allow(dead_code)]
mod model;
#[path = "../../examples/common/tflite_autoencoder_digits_reference.rs"]
mod reference;
#[allow(dead_code)]
mod tables {
    include!(concat!(env!("OUT_DIR"), "/features_tables.rs"));
}

const FRAMES: usize = 8;

/// The timed calls (C++ `runAutoencoder` and `runReconstructionError`,
/// `noinline` there too).
#[inline(never)]
fn run_model(x: &model::Input, y: &mut model::Output, arena: &mut model::Arena) {
    *y = model::forward(x, arena);
}

#[inline(never)]
fn run_error(x: &model::Input, y: &model::Output) -> u16 {
    model::model_reconstruction_error(x, y)
}

/// FNV-1a (C++ `t1::fnv`).
fn fnv(h: u32, bytes: impl IntoIterator<Item = u8>) -> u32 {
    bytes
        .into_iter()
        .fold(h, |h, b| (h ^ u32::from(b)).wrapping_mul(16_777_619))
}

fn report(out: &mut Uart, name: &str, t: [u32; REPS], matched: bool) {
    let (min, med, max) = median(t);
    let _ = writeln!(
        out,
        "{name}_min={min}\n{name}_med={med}\n{name}_max={max}\n{name}_match={}",
        u32::from(matched)
    );
}

pub fn run(out: &mut Uart) {
    let _ = writeln!(
        out,
        "name=autoencoder\narena_bytes={}\nweight_bytes={}",
        model::ARENA_BYTES,
        model::WEIGHT_BYTES
    );
    let inputs: [model::Input; FRAMES] = core::array::from_fn(|s| {
        tables::DIGIT_PIXELS[s].map(|p| reference::PIXEL_TO_INPUT[usize::from(p)])
    });
    let mut outputs: [model::Output; FRAMES] = [[0; 64]; FRAMES];
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let (mut h_outputs, mut h_scores) = (2_166_136_261u32, 2_166_136_261u32);
    for (x, y) in inputs.iter().zip(&mut outputs) {
        run_model(x, y, &mut arena);
        h_outputs = fnv(h_outputs, y.iter().map(|&v| v as u8));
        h_scores = fnv(h_scores, run_error(x, y).to_le_bytes());
    }

    let t = core::array::from_fn(|r| {
        let (x, y) = (&inputs[r % FRAMES], &mut outputs[r % FRAMES]);
        let a = board::cycles();
        run_model(black_box(x), y, &mut arena);
        board::cycles().wrapping_sub(a)
    });
    report(
        out,
        "autoencoder_int8",
        t,
        h_outputs == tables::HASH_AUTOENCODER,
    );

    let t = core::array::from_fn(|r| {
        let (x, y) = (&inputs[r % FRAMES], &outputs[r % FRAMES]);
        let a = board::cycles();
        black_box(run_error(black_box(x), black_box(y)));
        board::cycles().wrapping_sub(a)
    });
    report(
        out,
        "reconstruction_error_64",
        t,
        h_scores == tables::HASH_RECONSTRUCTION,
    );
}
