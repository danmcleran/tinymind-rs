//! The model workloads of tinymind (C++)'s `benchmarks/tier1_onboard`: the
//! generated model of its `examples/onnx_digits_int8` in four variants,
//! int8, every weight layer on packed int4 weights, every weight layer on
//! 3-bit palettized weights, and int16 activations with int8 weights (16x8),
//! and the 30-layer MobileNetV3 of its `examples/tflite_mobilenet_v3_int8`,
//! each running in the arena tinymind (C++)'s planner gives it. The models
//! are the modules the importers generate from those examples' ONNX and
//! TFLite models (examples/common/onnx_digits_* and
//! tflite_mobilenet_v3_model.rs, which tests/onnx_digits_golden.rs and
//! tests/tflite_mobilenet_v3_golden.rs check against the C++ examples), and
//! the inputs the 8 test digits of tinymind (C++)'s gen_tables.cpp
//! (tests/golden/features/tables.h). Each workload's output hash over those
//! digits must equal the one gen_tables.cpp printed (for the MobileNetV3,
//! the hash of TensorFlow Lite Micro's outputs). Timed as the C++ times it:
//! one untimed call, then 33 calls cycling through the 8 inputs, the median
//! reported. One image per model (features `digits-int8`, `digits-int4`,
//! `digits-palette`, `digits-16x8`, `digits-blob`, `mnv3`), as the C++ builds
//! one per group. `digits-blob` is the int8 model's code with every trained
//! value bound at run time from its weight blob in flash (gen_tables.cpp's
//! `kDigitsBlob`, tinymind (C++)'s blob): its outputs hash as the int8
//! model's, and the bind (both CRCs, every field decoded and checked) is
//! timed too.

use core::fmt::Write;
use core::hint::black_box;

use crate::REPS;
use crate::board::{self, Uart};

/// Median (with minimum and maximum) of `REPS` timings, as `crate::median`,
/// by insertion sort: `sort_unstable` brings 4 KB of code onto the M0+, and
/// without it the palettized model fits the L031's 32 KB at opt-level 3.
/// The timings are taken before it runs, so it moves no figure.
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

#[allow(dead_code)]
mod tables {
    include!(concat!(env!("OUT_DIR"), "/features_tables.rs"));
}

#[cfg(not(feature = "mnv3"))]
#[allow(dead_code)]
#[path = "../../examples/common/onnx_digits_reference.rs"]
mod reference;
#[cfg(feature = "mnv3")]
#[allow(dead_code)]
#[path = "../../examples/common/tflite_mobilenet_v3_reference.rs"]
mod reference;

#[cfg(feature = "digits-int8")]
#[path = "../../examples/common/onnx_digits_model.rs"]
mod model;
#[cfg(feature = "digits-int8")]
const NAME: &str = "digits_int8";
#[cfg(feature = "digits-int8")]
const HASH: u32 = tables::HASH_INT8;

#[cfg(feature = "digits-int4")]
#[path = "../../examples/common/onnx_digits_int4_model.rs"]
mod model;
#[cfg(feature = "digits-int4")]
const NAME: &str = "digits_int4";
#[cfg(feature = "digits-int4")]
const HASH: u32 = tables::HASH_INT4;

#[cfg(feature = "digits-palette")]
#[path = "../../examples/common/onnx_digits_palette_model.rs"]
mod model;
#[cfg(feature = "digits-palette")]
const NAME: &str = "digits_palette";
#[cfg(feature = "digits-palette")]
const HASH: u32 = tables::HASH_PALETTE;

#[cfg(feature = "digits-blob")]
#[path = "../../examples/common/onnx_digits_blob_model.rs"]
mod model;
#[cfg(feature = "digits-blob")]
const NAME: &str = "digits_blob";
#[cfg(feature = "digits-blob")]
const HASH: u32 = tables::HASH_INT8;
/// The blob, as the `&[i8]` the module binds.
#[cfg(feature = "digits-blob")]
static BLOB: [i8; tables::DIGITS_BLOB.len()] =
    tinymind::int8::weight_blob::blob_from_bytes(&tables::DIGITS_BLOB);

#[cfg(feature = "mnv3")]
#[path = "../../examples/common/tflite_mobilenet_v3_model.rs"]
mod model;
#[cfg(feature = "mnv3")]
const NAME: &str = "mnv3";
#[cfg(feature = "mnv3")]
const HASH: u32 = tables::HASH_MNV3;

#[cfg(feature = "digits-16x8")]
#[path = "../../examples/common/onnx_digits_16x8_model.rs"]
mod model;
#[cfg(feature = "digits-16x8")]
const NAME: &str = "digits_16x8";
#[cfg(feature = "digits-16x8")]
const HASH: u32 = tables::HASH_16X8;

/// A test digit on the model's input grid (C++ `digitsInput8` /
/// `digitsInput16`, and `mnv3::kPixelToInput` for the MobileNetV3).
fn input(pixels: &[u8; 64]) -> model::Input {
    core::array::from_fn(|r| {
        core::array::from_fn(|c| {
            let p = usize::from(pixels[r * 8 + c]);
            #[cfg(not(feature = "digits-16x8"))]
            let v = reference::PIXEL_TO_INPUT[p];
            #[cfg(feature = "digits-16x8")]
            let v = reference::PIXEL_TO_INPUT16[p];
            [v]
        })
    })
}

/// The timed call (C++ `runDigits*`, `noinline` there too).
#[cfg(not(feature = "digits-blob"))]
#[inline(never)]
fn run_one(x: &model::Input, arena: &mut model::Arena) -> model::Output {
    model::forward(x, arena)
}

/// The timed call of the blob image, with the bound params (C++
/// `runDigitsBlob`).
#[cfg(feature = "digits-blob")]
#[inline(never)]
fn run_one(
    params: &model::Params<'_>,
    x: &model::Input,
    arena: &mut model::Arena,
) -> model::Output {
    model::forward(params, x, arena)
}

/// The bind: both CRCs, then every field decoded and checked (C++
/// `bindBlob`, `noinline` there too).
#[cfg(feature = "digits-blob")]
#[inline(never)]
fn bind() -> Result<model::Params<'static>, tinymind::int8::weight_blob::WeightBlobError> {
    model::bind_weights(black_box(&BLOB))
}

/// Time the bind as the C++ does (one untimed call, then `REPS` timed), report
/// it, and return the bound params.
#[cfg(feature = "digits-blob")]
fn bind_timed(out: &mut Uart) -> model::Params<'static> {
    let mut bound = bind();
    let mut t = [0u32; REPS];
    for slot in t.iter_mut() {
        let a = board::cycles();
        bound = black_box(bind());
        *slot = board::cycles().wrapping_sub(a);
    }
    let (min, med, max) = median(t);
    let _ = writeln!(
        out,
        "digits_blob_bind_min={min}\ndigits_blob_bind_med={med}\ndigits_blob_bind_max={max}\n\
         digits_blob_bind_match={}\nblob_bytes={}\nparams_ram={}",
        u32::from(bound.is_ok()),
        BLOB.len(),
        core::mem::size_of::<model::Params<'static>>()
    );
    match bound {
        Ok(params) => params,
        Err(_) => panic!("the digits blob does not bind"),
    }
}

/// FNV-1a over the outputs' bytes, little end first (C++ `t1::fnv`).
fn fnv(mut h: u32, out: &model::Output) -> u32 {
    for &v in out {
        let mut u = v as u32;
        for _ in 0..core::mem::size_of_val(&v) {
            h = (h ^ (u & 0xFF)).wrapping_mul(16_777_619);
            u >>= 8;
        }
    }
    h
}

pub fn run(out: &mut Uart) {
    let _ = writeln!(
        out,
        "name={NAME}\narena_bytes={}\nweight_bytes={}",
        model::ARENA_BYTES,
        model::WEIGHT_BYTES
    );
    let inputs: [model::Input; 8] = core::array::from_fn(|s| input(&tables::DIGIT_PIXELS[s]));
    #[cfg(not(feature = "digits-16x8"))]
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    #[cfg(feature = "digits-16x8")]
    let mut arena: model::Arena = [0; model::ARENA_BYTES / 2];
    #[cfg(not(feature = "digits-blob"))]
    let run_one = run_one;
    #[cfg(feature = "digits-blob")]
    let params = bind_timed(out);
    #[cfg(feature = "digits-blob")]
    let run_one = |x: &model::Input, arena: &mut model::Arena| run_one(&params, x, arena);
    let mut h = 2_166_136_261u32;
    for x in &inputs {
        h = fnv(h, &run_one(x, &mut arena));
    }
    let mut t = [0u32; REPS];
    black_box(run_one(black_box(&inputs[0]), &mut arena));
    for (r, slot) in t.iter_mut().enumerate() {
        let x = black_box(&inputs[r % inputs.len()]);
        let a = board::cycles();
        let y = run_one(x, &mut arena);
        *slot = board::cycles().wrapping_sub(a);
        black_box(y);
    }
    let (min, med, max) = median(t);
    let _ = writeln!(
        out,
        "{NAME}_min={min}\n{NAME}_med={med}\n{NAME}_max={max}\n{NAME}_match={}",
        u32::from(h == HASH)
    );
}
