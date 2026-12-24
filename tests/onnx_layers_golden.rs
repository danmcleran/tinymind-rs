// Golden test for the ONNX importer's modules of tinymind (C++) v21.0's
// records: general and transposed convolutions, padded pools, broadcast and
// constant adds and multiplications, channel concatenation and the
// hard-swish / hard-sigmoid tables.
//
// tests/onnx_layers/ holds what tools/import_onnx/example_layers.py writes for
// five models (tools/import_onnx/models/{se,dilgroup,tconv,pools,bcadd}.onnx),
// one with int16 activations (maxpools_16x8, from maxpools.onnx) and, since
// tinymind (C++) v22.0, two with GELU (gelu, gelu_qop: exact and tanh forms),
// and since v24.0 seven of its element-wise, layout, MatMul and ReduceMax
// records (elt0-2, layout, layout_qop, attention, attention_qop; arena form
// only, which those records need, three in blob form too), and since v25.0
// two ending in a softmax over each cell's classes (fomo, fomo_qop: FOMO's
// per-cell class map), and since v26.0 four whose first layers run as one
// row-streamed stage (pools_rows, pools_rows6, maxpools_rows5, cnn_rows;
// arena form only, each required to give its plain model's outputs where
// one is here, and forward_layer's), and since v28.0 an autoencoder with its
// reconstruction error (ae, and ae_16x8 with int16 activations), and two with
// ELU (elu, elu_qop: alpha 1 and 0.5; tinymind (C++) #412): each in the
// importer's default form (`<model>.rs`, a buffer per shape on
// the stack) and its arena form (`<model>_arena.rs`). For 16 inputs per model
// the test runs both, requires the same output, and prints the output and,
// through the arena form's hook, the size, number of distinct values and
// FNV-1a hash (over each value's little-endian bytes) of every layer's output.
//
// tests/golden/onnx_layers/stdout.txt is the output of
// scripts/cpp/onnx_layers.cpp: the same models through the onnx_<model>.hpp
// that tinymind (C++)'s own code generator writes, every layer traced through
// its forward()'s hook (scripts/compare-with-cpp.sh rebuilds and diffs it).
//
// The arena modules view the arena with `as_chunks`, which needs Rust 1.88;
// the crate's MSRV job skips this test.

use std::collections::BTreeSet;
use std::fmt::Write;

mod common;

#[path = "onnx_layers/bcadd.rs"]
mod bcadd;
#[path = "onnx_layers/bcadd_arena.rs"]
mod bcadd_arena;
#[path = "onnx_layers/dilgroup.rs"]
mod dilgroup;
#[path = "onnx_layers/dilgroup_arena.rs"]
mod dilgroup_arena;
#[path = "onnx_layers/gelu.rs"]
mod gelu;
#[path = "onnx_layers/gelu_arena.rs"]
mod gelu_arena;
#[path = "onnx_layers/gelu_qop.rs"]
mod gelu_qop;
#[path = "onnx_layers/gelu_qop_arena.rs"]
mod gelu_qop_arena;
#[path = "onnx_layers/maxpools_16x8.rs"]
mod maxpools_16x8;
#[path = "onnx_layers/maxpools_16x8_arena.rs"]
mod maxpools_16x8_arena;
#[path = "onnx_layers/pools.rs"]
mod pools;
#[path = "onnx_layers/pools_arena.rs"]
mod pools_arena;
#[path = "onnx_layers/se.rs"]
mod se;
#[path = "onnx_layers/se_arena.rs"]
mod se_arena;
#[path = "onnx_layers/tconv.rs"]
mod tconv;
#[path = "onnx_layers/tconv_arena.rs"]
mod tconv_arena;

// The int8 models' weight-blob forms (`weights_blob`), each with the blob the
// importer wrote for it, and the pools model palettized too.
#[path = "onnx_layers/bcadd_blob.rs"]
mod bcadd_blob;
#[path = "onnx_layers/dilgroup_blob.rs"]
mod dilgroup_blob;
#[path = "onnx_layers/gelu_blob.rs"]
mod gelu_blob;
#[path = "onnx_layers/pools_blob.rs"]
mod pools_blob;
#[path = "onnx_layers/pools_palette_blob.rs"]
mod pools_palette_blob;
#[path = "onnx_layers/se_blob.rs"]
mod se_blob;

// tinymind (C++) v24.0's records: arena form only, and three blob forms.
#[path = "onnx_layers/ae.rs"]
mod ae;
#[path = "onnx_layers/ae_16x8.rs"]
mod ae_16x8;
#[path = "onnx_layers/ae_16x8_arena.rs"]
mod ae_16x8_arena;
#[path = "onnx_layers/ae_arena.rs"]
mod ae_arena;
#[path = "onnx_layers/attention_arena.rs"]
mod attention_arena;
#[path = "onnx_layers/attention_blob.rs"]
mod attention_blob;
#[path = "onnx_layers/attention_qop_arena.rs"]
mod attention_qop_arena;
#[path = "../examples/common/imported_onnx_cnn_model.rs"]
mod cnn;
#[path = "onnx_layers/cnn_rows_arena.rs"]
mod cnn_rows_arena;
#[path = "onnx_layers/elt0_arena.rs"]
mod elt0_arena;
#[path = "onnx_layers/elt1_arena.rs"]
mod elt1_arena;
#[path = "onnx_layers/elt1_blob.rs"]
mod elt1_blob;
#[path = "onnx_layers/elt2_arena.rs"]
mod elt2_arena;
#[path = "onnx_layers/elu.rs"]
mod elu;
#[path = "onnx_layers/elu_arena.rs"]
mod elu_arena;
#[path = "onnx_layers/elu_blob.rs"]
mod elu_blob;
#[path = "onnx_layers/elu_qop.rs"]
mod elu_qop;
#[path = "onnx_layers/elu_qop_arena.rs"]
mod elu_qop_arena;
#[path = "onnx_layers/fomo.rs"]
mod fomo;
#[path = "onnx_layers/fomo_arena.rs"]
mod fomo_arena;
#[path = "onnx_layers/fomo_qop.rs"]
mod fomo_qop;
#[path = "onnx_layers/fomo_qop_arena.rs"]
mod fomo_qop_arena;
#[path = "onnx_layers/layout_arena.rs"]
mod layout_arena;
#[path = "onnx_layers/layout_blob.rs"]
mod layout_blob;
#[path = "onnx_layers/layout_qop_arena.rs"]
mod layout_qop_arena;
#[path = "onnx_layers/maxpools_rows5_arena.rs"]
mod maxpools_rows5_arena;
#[path = "onnx_layers/pools_rows6_arena.rs"]
mod pools_rows6_arena;
#[path = "onnx_layers/pools_rows_arena.rs"]
mod pools_rows_arena;

#[path = "onnx_layers/tconv_blob.rs"]
mod tconv_blob;

use tinymind::int8::weight_blob::blob_from_bytes;

/// The inputs' generator: scripts/cpp/onnx_layers.cpp's (and
/// examples/common/imported_onnx_driver.rs's).
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 24
    }
}

/// Sample `s` of a model whose input zero point is `zp`: even samples span
/// the whole int8 range, odd ones stay within 48 steps of the zero point.
fn fill(rng: &mut Lcg, s: usize, zp: i8, x: &mut [i8]) {
    for v in x {
        let r = rng.next();
        *v = if s % 2 == 0 {
            (r as i32 - 128) as i8
        } else {
            (i32::from(zp) + (r % 97) as i32 - 48).clamp(-128, 127) as i8
        };
    }
}

/// Sample `s` of a 16x8 model (input zero point 0): even samples span the
/// whole int16 range, odd ones stay within 2,000 steps of 0.
fn fill16(rng: &mut Lcg, s: usize, x: &mut [i16]) {
    for v in x {
        let r = (rng.next() << 8) | rng.next();
        *v = if s % 2 == 0 {
            (r as i32 - 32768) as i16
        } else {
            ((r % 4001) as i32 - 2000) as i16
        };
    }
}

/// One line per layer, as the C++ program's hook prints them.
struct Trace(String);

impl Trace {
    fn layer<T: Copy + Into<i32>>(&mut self, layer: usize, out: &[T], bytes: usize) {
        let mut hash = 0x811C_9DC5u32;
        let mut seen = BTreeSet::new();
        for &v in out {
            let v: i32 = v.into();
            for b in 0..bytes {
                hash = (hash ^ ((v >> (8 * b)) as u32 & 0xFF)).wrapping_mul(0x0100_0193);
            }
            seen.insert(v);
        }
        writeln!(
            self.0,
            "  layer {layer} n={} distinct={} hash=0x{hash:08x}",
            out.len(),
            seen.len()
        )
        .unwrap();
    }
}

impl maxpools_16x8_arena::Hook for Trace {
    fn after(&mut self, layer: usize, output: &[i16]) {
        self.layer(layer, output, 2);
    }
}

/// One int8 model in both forms: its header line, then for 16 inputs its
/// output and every layer's trace through the arena form's hook.
macro_rules! run_model {
    ($rng:ident, $out:ident, $m:ident, $arena:ident) => {{
        let rng = &mut *$rng;
        let out = &mut *$out;
        let name = concat!("onnx_", stringify!($m));
        writeln!(
            out,
            "{name} input zero_point={} scale=0x{:08x} arena={} weights={}",
            $m::INPUT_ZERO_POINT,
            $m::INPUT_SCALE.to_bits(),
            $arena::ARENA_BYTES,
            $arena::WEIGHT_BYTES
        )
        .unwrap();
        assert_eq!($m::INPUT_ZERO_POINT, $arena::INPUT_ZERO_POINT);
        let mut arena = [0i8; $arena::ARENA_BYTES];
        for s in 0..16 {
            let mut x = $m::Input::default();
            fill(
                rng,
                s,
                $m::INPUT_ZERO_POINT,
                x.as_flattened_mut().as_flattened_mut(),
            );
            let mut trace = Trace(String::new());
            let y = $arena::forward_with_hook(&x, &mut arena, &mut trace);
            assert_eq!(
                $m::forward(&x),
                y,
                "{name} {s}: the stack and arena forms differ"
            );
            let v: Vec<String> = y.iter().map(i8::to_string).collect();
            writeln!(out, "{name} {s}: {}", v.join(" ")).unwrap();
            out.push_str(&trace.0);
        }
    }};
}

macro_rules! models {
    ($($m:ident, $arena:ident;)* ; $($m2:ident, $arena2:ident;)* ; $($m3:ident, $arena3:ident;)*) => {
        $(impl $arena::Hook for Trace {
            fn after(&mut self, layer: usize, output: &[i8]) {
                self.layer(layer, output, 1);
            }
        })*

        $(impl $arena2::Hook for Trace {
            fn after(&mut self, layer: usize, output: &[i8]) {
                self.layer(layer, output, 1);
            }
        })*

        $(impl $arena3::Hook for Trace {
            fn after(&mut self, layer: usize, output: &[i8]) {
                self.layer(layer, output, 1);
            }
        })*

        fn run() -> String {
            let mut rng = Lcg(1);
            let mut out = run_plain(&mut rng);
            run_blobs(&mut rng, &mut out);
            run_after(&mut rng, &mut out);
            run_arena_only(&mut rng, &mut out);
            run_blobs_v24(&mut rng, &mut out);
            run_cells(&mut rng, &mut out);
            run_rows(&mut rng, &mut out);
            run_reconstruction(&mut rng, &mut out);
            run_blobs_elu(&mut rng, &mut out);
            run_last(&mut rng, &mut out);
            out
        }

        /// The models added after the blob ones (tinymind (C++) v22.0's
        /// GELU), so the earlier lines of the golden stay as they were.
        fn run_after(rng: &mut Lcg, out: &mut String) {
            $(run_model!(rng, out, $m2, $arena2);)*
        }

        /// tinymind (C++) #412's ELU models, last for the same reason.
        fn run_last(rng: &mut Lcg, out: &mut String) {
            $(run_model!(rng, out, $m3, $arena3);)*
        }

        fn run_plain(rng: &mut Lcg) -> String {
            let mut text = String::new();
            let out = &mut text;
            $(run_model!(rng, out, $m, $arena);)*
            // The 16x8 model (int16 activations), after the int8 ones.
            let (m, name) = (&maxpools_16x8::INPUT_SCALE, "onnx_maxpools_16x8");
            writeln!(
                out,
                "{name} input zero_point={} scale=0x{:08x} arena={} weights={}",
                maxpools_16x8::INPUT_ZERO_POINT,
                m.to_bits(),
                maxpools_16x8_arena::ARENA_BYTES,
                maxpools_16x8_arena::WEIGHT_BYTES
            )
            .unwrap();
            let mut arena = [0i16; maxpools_16x8_arena::ARENA_BYTES / 2];
            for s in 0..16 {
                let mut x = maxpools_16x8::Input::default();
                fill16(rng, s, x.as_flattened_mut().as_flattened_mut());
                let mut trace = Trace(String::new());
                let y = maxpools_16x8_arena::forward_with_hook(&x, &mut arena, &mut trace);
                assert_eq!(maxpools_16x8::forward(&x), y, "{name} {s}: the stack and arena forms differ");
                let v: Vec<String> = y.iter().map(i16::to_string).collect();
                writeln!(out, "{name} {s}: {}", v.join(" ")).unwrap();
                out.push_str(&trace.0);
            }
            text
        }
    };
}

/// Each blob model: bind its blob and run it as the others, the input grid
/// from the bound params; the header line also gives the layout hash and
/// payload size.
/// Models only the arena form takes (tinymind (C++) v24.0's records): the
/// input grid from the arena module, no stack form to compare with.
macro_rules! arena_models {
    ($($arena:ident;)*) => {
        $(impl $arena::Hook for Trace {
            fn after(&mut self, layer: usize, output: &[i8]) {
                self.layer(layer, output, 1);
            }
        })*

        fn run_arena_only(rng: &mut Lcg, out: &mut String) {
            $({
                let name = concat!("onnx_", stringify!($arena)).trim_end_matches("_arena");
                writeln!(
                    out,
                    "{name} input zero_point={} scale=0x{:08x} arena={} weights={}",
                    $arena::INPUT_ZERO_POINT,
                    $arena::INPUT_SCALE.to_bits(),
                    $arena::ARENA_BYTES,
                    $arena::WEIGHT_BYTES
                )
                .unwrap();
                let mut arena = [0i8; $arena::ARENA_BYTES];
                for s in 0..16 {
                    let mut x = $arena::Input::default();
                    fill(rng, s, $arena::INPUT_ZERO_POINT, x.as_flattened_mut().as_flattened_mut());
                    let mut trace = Trace(String::new());
                    let y = $arena::forward_with_hook(&x, &mut arena, &mut trace);
                    assert_eq!($arena::forward(&x, &mut arena), y, "{name} {s}: forward differs from the hooked run");
                    let v: Vec<String> = y.iter().map(i8::to_string).collect();
                    writeln!(out, "{name} {s}: {}", v.join(" ")).unwrap();
                    out.push_str(&trace.0);
                }
            })*
        }
    };
}

macro_rules! blobs {
    ($run:ident; $($m:ident, $file:literal;)*) => {
        $(impl $m::Hook for Trace {
            fn after(&mut self, layer: usize, output: &[i8]) {
                self.layer(layer, output, 1);
            }
        })*

        fn $run(rng: &mut Lcg, out: &mut String) {
            $({
                static BLOB: [i8; $m::BLOB_SIZE] =
                    blob_from_bytes(include_bytes!(concat!("onnx_layers/", $file)));
                let params = $m::bind_weights(&BLOB).expect(concat!($file, " binds"));
                let name = concat!("onnx_", stringify!($m));
                writeln!(
                    out,
                    "{name} input zero_point={} scale=0x{:08x} arena={} weights={} layout=0x{:08x} payload={}",
                    params.input_zero_point,
                    params.input_scale.to_bits(),
                    $m::ARENA_BYTES,
                    $m::WEIGHT_BYTES,
                    $m::LAYOUT_HASH,
                    $m::BLOB_PAYLOAD_SIZE
                )
                .unwrap();
                let zp = i8::try_from(params.input_zero_point).unwrap();
                let mut arena = [0i8; $m::ARENA_BYTES];
                for s in 0..16 {
                    let mut x = $m::Input::default();
                    fill(rng, s, zp, x.as_flattened_mut().as_flattened_mut());
                    let mut trace = Trace(String::new());
                    let y = $m::forward_with_hook(&params, &x, &mut arena, &mut trace);
                    let v: Vec<String> = y.iter().map(i8::to_string).collect();
                    writeln!(out, "{name} {s}: {}", v.join(" ")).unwrap();
                    out.push_str(&trace.0);
                }
            })*
        }
    };
}

blobs! {
    run_blobs;
    se_blob, "se_blob.bin";
    dilgroup_blob, "dilgroup_blob.bin";
    tconv_blob, "tconv_blob.bin";
    pools_blob, "pools_blob.bin";
    bcadd_blob, "bcadd_blob.bin";
    pools_palette_blob, "pools_palette_blob.bin";
    gelu_blob, "gelu_blob.bin";
}

blobs! {
    run_blobs_v24;
    elt1_blob, "elt1_blob.bin";
    layout_blob, "layout_blob.bin";
    attention_blob, "attention_blob.bin";
}

blobs! {
    run_blobs_elu;
    elu_blob, "elu_blob.bin";
}

arena_models! {
    elt0_arena;
    elt1_arena;
    elt2_arena;
    layout_arena;
    layout_qop_arena;
    attention_arena;
    attention_qop_arena;
}

models! {
    se, se_arena;
    dilgroup, dilgroup_arena;
    tconv, tconv_arena;
    pools, pools_arena;
    bcadd, bcadd_arena;
    ;
    gelu, gelu_arena;
    gelu_qop, gelu_qop_arena;
    ;
    elu, elu_arena;
    elu_qop, elu_qop_arena;
}

/// Models whose output is a map (tinymind (C++) v25.0's per-cell softmax,
/// FOMO's), in both forms, after the others: as `run_model!`, the output
/// printed flat (NHWC).
macro_rules! cell_models {
    ($($m:ident, $arena:ident;)*) => {
        $(impl $arena::Hook for Trace {
            fn after(&mut self, layer: usize, output: &[i8]) {
                self.layer(layer, output, 1);
            }
        })*

        fn run_cells(rng: &mut Lcg, out: &mut String) {
            $({
                let name = concat!("onnx_", stringify!($m));
                writeln!(
                    out,
                    "{name} input zero_point={} scale=0x{:08x} arena={} weights={}",
                    $m::INPUT_ZERO_POINT,
                    $m::INPUT_SCALE.to_bits(),
                    $arena::ARENA_BYTES,
                    $arena::WEIGHT_BYTES
                )
                .unwrap();
                assert_eq!($m::INPUT_ZERO_POINT, $arena::INPUT_ZERO_POINT);
                let mut arena = [0i8; $arena::ARENA_BYTES];
                for s in 0..16 {
                    let mut x = $m::Input::default();
                    fill(rng, s, $m::INPUT_ZERO_POINT, x.as_flattened_mut().as_flattened_mut());
                    let mut trace = Trace(String::new());
                    let y = $arena::forward_with_hook(&x, &mut arena, &mut trace);
                    assert_eq!($m::forward(&x), y, "{name} {s}: the stack and arena forms differ");
                    let v: Vec<String> = y.as_flattened().as_flattened().iter().map(i8::to_string).collect();
                    writeln!(out, "{name} {s}: {}", v.join(" ")).unwrap();
                    out.push_str(&trace.0);
                }
            })*
        }
    };
}

cell_models! {
    fomo, fomo_arena;
    fomo_qop, fomo_qop_arena;
}

/// Autoencoders (tinymind (C++) v28.0's reconstruction error), in both
/// forms, after the others: as `run_model!`, the output printed flat (NHWC),
/// then each input's `model_reconstruction_error`.
macro_rules! autoencoders {
    ($($m:ident, $arena:ident, $t:ty, $fill:expr;)*) => {
        $(impl $arena::Hook for Trace {
            fn after(&mut self, layer: usize, output: &[$t]) {
                self.layer(layer, output, size_of::<$t>());
            }
        })*

        fn run_reconstruction(rng: &mut Lcg, out: &mut String) {
            $({
                let name = concat!("onnx_", stringify!($m));
                assert_eq!($m::RECONSTRUCTION, $arena::RECONSTRUCTION);
                writeln!(
                    out,
                    "{name} input zero_point={} scale=0x{:08x} arena={} weights={} reconstruction={},{},{}",
                    $m::INPUT_ZERO_POINT,
                    $m::INPUT_SCALE.to_bits(),
                    $arena::ARENA_BYTES,
                    $arena::WEIGHT_BYTES,
                    $m::RECONSTRUCTION.multiplier,
                    $m::RECONSTRUCTION.input_zero_point,
                    $m::RECONSTRUCTION.output_zero_point
                )
                .unwrap();
                let mut arena: $arena::Arena = [0; _];
                for s in 0..16 {
                    let mut x = $m::Input::default();
                    $fill(rng, s, $m::INPUT_ZERO_POINT, x.as_flattened_mut().as_flattened_mut());
                    let mut trace = Trace(String::new());
                    let y = $arena::forward_with_hook(&x, &mut arena, &mut trace);
                    assert_eq!($m::forward(&x), y, "{name} {s}: the stack and arena forms differ");
                    let score = $m::model_reconstruction_error(&x, &y);
                    assert_eq!($arena::model_reconstruction_error(&x, &y), score);
                    let v: Vec<String> = y.as_flattened().as_flattened().iter().map(<$t>::to_string).collect();
                    writeln!(out, "{name} {s}: {}", v.join(" ")).unwrap();
                    out.push_str(&trace.0);
                    writeln!(out, "  reconstruction error {score}").unwrap();
                }
            })*
        }
    };
}

autoencoders! {
    ae, ae_arena, i8, fill;
    ae_16x8, ae_16x8_arena, i16, |rng: &mut Lcg, s, _, x: &mut [i16]| fill16(rng, s, x);
}

/// Row-streamed models (tinymind (C++) v26.0's row_stream), after the
/// others: the arena form only, each run also layer by layer through
/// `forward_layer`, and against the plain model when there is one here (the
/// stage changes where values live, not what they are).
macro_rules! rows_models {
    ($($arena:ident, $plain:expr;)*) => {
        $(impl $arena::Hook for Trace {
            fn after(&mut self, layer: usize, output: &[i8]) {
                self.layer(layer, output, 1);
            }
        })*

        fn run_rows(rng: &mut Lcg, out: &mut String) {
            $({
                let name = concat!("onnx_", stringify!($arena)).trim_end_matches("_arena");
                let plain: Option<fn(&$arena::Input) -> $arena::Output> = $plain;
                writeln!(
                    out,
                    "{name} input zero_point={} scale=0x{:08x} arena={} weights={}",
                    $arena::INPUT_ZERO_POINT,
                    $arena::INPUT_SCALE.to_bits(),
                    $arena::ARENA_BYTES,
                    $arena::WEIGHT_BYTES
                )
                .unwrap();
                assert!($arena::ROW_STREAM_LAYERS >= 2);
                let mut arena = [0i8; $arena::ARENA_BYTES];
                for s in 0..16 {
                    let mut x = $arena::Input::default();
                    fill(rng, s, $arena::INPUT_ZERO_POINT, x.as_flattened_mut().as_flattened_mut());
                    let mut trace = Trace(String::new());
                    let y = $arena::forward_with_hook(&x, &mut arena, &mut trace);
                    if let Some(plain) = plain {
                        assert_eq!(plain(&x), y, "{name} {s}: the stage changes the output");
                    }
                    let mut layered = $arena::Output::default();
                    let mut arena2 = [0x5Ai8; $arena::ARENA_BYTES];
                    for layer in 0..$arena::LAYER_NAMES.len() {
                        $arena::forward_layer(layer, &x, &mut arena2, &mut layered);
                    }
                    assert_eq!(layered, y, "{name} {s}: forward_layer");
                    let v: Vec<String> = y.iter().map(i8::to_string).collect();
                    writeln!(out, "{name} {s}: {}", v.join(" ")).unwrap();
                    out.push_str(&trace.0);
                }
            })*
        }
    };
}

rows_models! {
    pools_rows_arena, Some(pools::forward);
    pools_rows6_arena, Some(pools::forward);
    maxpools_rows5_arena, None;
    cnn_rows_arena, Some(cnn::forward);
}

#[test]
fn onnx_layers_match_cpp_golden() {
    let golden = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/onnx_layers/stdout.txt"
    ))
    .unwrap();
    common::assert_same("onnx_layers stdout.txt", run().as_bytes(), &golden);
}
