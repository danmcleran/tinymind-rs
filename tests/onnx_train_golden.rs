// Golden test for the ONNX importer's trainable modules (tinymind (C++)
// v23.0's trainable= option: on-device training through
// `tinymind::int8::train`).
//
// tests/onnx_train/ holds what tools/import_onnx/example_train.py writes for
// seven cases: tools/import_onnx/models/pools.onnx trained in f64 and in
// Q12.20 (round half up), tinymind (C++)'s onnx_digits_int8 model (a residual
// Add) trained in f32 and in Q12.20, its tflite_digits_int8 model (through
// tools/import_tflite: an Add, a max pool and TFLite's MEAN) in f64 from
// softmax cross-entropy, tools/import_onnx/models/mlp.onnx's last Linear
// trained in Q16.16 from softmax cross-entropy, and a residual network built
// from records, in Q16.16 with a sum of two layers' deltas past its ends. For each case the
// test runs four steps (an input from an LCG, `forward` over the trainable
// params, the logits' deltas, `backward`) and prints the FNV-1a hash (over
// each value's little-endian bytes; a float by its bits, a QValue by its raw
// word) of the output, of the whole delta scratch, and of every trained array.
//
// tests/golden/onnx_train/stdout.txt is the output of
// scripts/cpp/onnx_train.cpp: the same steps through the train_<case>.hpp that
// tinymind (C++)'s own code generator writes (scripts/compare-with-cpp.sh
// rebuilds and diffs it).
//
// The arena modules view the arena with `as_chunks`, which needs Rust 1.88;
// the crate's MSRV job skips this test.

use std::fmt::Write;

use tinymind::QValueRoundUp;

mod common;

#[path = "onnx_train/digits_float.rs"]
mod digits_float;
#[path = "onnx_train/digits_q12_20.rs"]
mod digits_q12_20;
#[path = "onnx_train/mlp_q16_16.rs"]
mod mlp_q16_16;
#[path = "onnx_train/pools_double.rs"]
mod pools_double;
#[path = "onnx_train/pools_q12_20.rs"]
mod pools_q12_20;
#[path = "onnx_train/residual_q16_16.rs"]
mod residual_q16_16;
#[path = "onnx_train/tflite_digits_double.rs"]
mod tflite_digits_double;

/// The C++ program's LCG (its top byte).
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 24
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Integer arrays, hashed value by value as the C++ hashes their bytes.
trait Ints {
    fn feed(&self, h: u64) -> u64;
}

impl Ints for i8 {
    fn feed(&self, h: u64) -> u64 {
        fnv(h, &self.to_le_bytes())
    }
}

impl Ints for i32 {
    fn feed(&self, h: u64) -> u64 {
        fnv(h, &self.to_le_bytes())
    }
}

impl<T: Ints, const N: usize> Ints for [T; N] {
    fn feed(&self, h: u64) -> u64 {
        self.iter().fold(h, |h, x| x.feed(h))
    }
}

fn hash_ints<T: Ints>(x: &T) -> u64 {
    x.feed(FNV_OFFSET)
}

/// An input of any shape: zeroed, then filled value by value in NHWC order.
trait Input: Sized {
    fn zero() -> Self;
    fn fill(&mut self, next: &mut impl FnMut() -> i8);
}

impl Input for i8 {
    fn zero() -> Self {
        0
    }
    fn fill(&mut self, next: &mut impl FnMut() -> i8) {
        *self = next();
    }
}

impl<T: Input, const N: usize> Input for [T; N] {
    fn zero() -> Self {
        core::array::from_fn(|_| T::zero())
    }
    fn fill(&mut self, next: &mut impl FnMut() -> i8) {
        for x in self.iter_mut() {
            x.fill(next);
        }
    }
}

/// The value types: r / 2^shift exactly, and the bytes the C++ hashes.
trait Value: Copy {
    fn from_shifted(r: i32, shift: u32) -> Self;
    fn feed(&self, h: u64) -> u64;
}

impl Value for f32 {
    fn from_shifted(r: i32, shift: u32) -> Self {
        r as f32 / (1i32 << shift) as f32
    }
    fn feed(&self, h: u64) -> u64 {
        fnv(h, &self.to_le_bytes())
    }
}

impl Value for f64 {
    fn from_shifted(r: i32, shift: u32) -> Self {
        f64::from(r) / f64::from(1i32 << shift)
    }
    fn feed(&self, h: u64) -> u64 {
        fnv(h, &self.to_le_bytes())
    }
}

impl<const F: u32> Value for QValueRoundUp<i32, F> {
    fn from_shifted(r: i32, shift: u32) -> Self {
        Self::from_raw(r * (1 << (F - shift)))
    }
    fn feed(&self, h: u64) -> u64 {
        fnv(h, &self.raw().to_le_bytes())
    }
}

fn hash_values<V: Value>(x: &[V]) -> u64 {
    x.iter().fold(FNV_OFFSET, |h, v| v.feed(h))
}

/// The logits' deltas: drawn (r / 2^shift), or softmax cross-entropy.
enum Logits {
    Drawn(u32),
    Softmax,
}

/// One case, as the C++ program's RUN_CASE: `$lr` is the learning rate's
/// shift, the fields are (layer, kind, `Trainable` member).
macro_rules! run_case {
    ($out:expr, $rng:expr, $m:ident, $logits:expr, $lr:expr, [$(($layer:literal, $kind:literal, $field:ident)),* $(,)?]) => {{
        use $m as m;
        type V = m::TrainValue;
        let out: &mut String = $out;
        let rng: &mut Lcg = $rng;
        let name = stringify!($m);
        writeln!(
            out,
            "{name} arena={} deltas={} trained={} first={} logits={}",
            m::ARENA_BYTES,
            m::DELTA_SIZE,
            m::TRAINABLE_BYTES,
            m::TRAIN_FIRST_LAYER,
            m::LOGIT_LAYER
        )
        .unwrap();
        let mut params = m::Trainable::new();
        let mut arena: m::Arena = [0; m::ARENA_BYTES];
        let mut deltas = [<V as Value>::from_shifted(0, 0); m::DELTA_SIZE];
        let mut input = <m::Input as Input>::zero();
        let draw = |rng: &mut Lcg, input: &mut m::Input| {
            input.fill(&mut || (rng.next() as i32 - 128) as i8);
        };
        for step in 0..4 {
            draw(rng, &mut input);
            let output = m::forward(&params, &input, &mut arena);
            match $logits {
                Logits::Drawn(shift) => {
                    for d in deltas.iter_mut().take(m::LOGIT_SIZE) {
                        *d = <V as Value>::from_shifted(rng.next() as i32 - 128, shift);
                    }
                }
                Logits::Softmax => softmax_deltas!($m, &output, step % m::LOGIT_SIZE, &mut deltas),
            }
            m::backward(&mut params, &input, &output, &arena, &mut deltas, <V as Value>::from_shifted(1, $lr));
            write!(
                out,
                "{name} step {step} out={:016x} d={:016x}",
                hash_ints(&output),
                hash_values(&deltas)
            )
            .unwrap();
            $(write!(out, " {}.{}={:016x}", $layer, $kind, hash_ints(&params.$field)).unwrap();)*
            writeln!(out).unwrap();
        }
        draw(rng, &mut input);
        let output = m::forward(&params, &input, &mut arena);
        writeln!(out, "{name} trained out={:016x}", hash_ints(&output)).unwrap();
    }};
}

/// `cross_entropy_deltas` exists only in a softmax model's module.
macro_rules! softmax_deltas {
    (mlp_q16_16, $output:expr, $label:expr, $deltas:expr) => {
        mlp_q16_16::cross_entropy_deltas($output, $label, $deltas)
    };
    (tflite_digits_double, $output:expr, $label:expr, $deltas:expr) => {
        tflite_digits_double::cross_entropy_deltas($output, $label, $deltas)
    };
    ($m:ident, $output:expr, $label:expr, $deltas:expr) => {
        unreachable!("{} has no softmax", stringify!($m))
    };
}

#[test]
fn trainable_modules_match_cpp() {
    let mut out = String::new();
    let mut rng = Lcg(1);
    run_case!(
        &mut out,
        &mut rng,
        pools_double,
        Logits::Drawn(6),
        4,
        [
            (0, "biases", c_conv_biases),
            (4, "biases", pw_conv_biases),
            (4, "weights", pw_conv_weights),
            (6, "biases", f_gemm_biases),
            (6, "weights", f_gemm_weights),
        ]
    );
    run_case!(
        &mut out,
        &mut rng,
        pools_q12_20,
        Logits::Drawn(7),
        5,
        [
            (0, "biases", c_conv_biases),
            (4, "biases", pw_conv_biases),
            (4, "weights", pw_conv_weights),
            (6, "biases", f_gemm_biases),
            (6, "weights", f_gemm_weights),
        ]
    );
    run_case!(
        &mut out,
        &mut rng,
        digits_float,
        Logits::Drawn(9),
        8,
        [
            (0, "biases", c1_conv_biases),
            (1, "biases", c2_conv_biases),
            (1, "weights", c2_conv_weights),
            (4, "biases", dw_conv_biases),
            (5, "biases", pw_conv_biases),
            (5, "weights", pw_conv_weights),
            (6, "biases", fc_gemm_biases),
            (6, "weights", fc_gemm_weights),
        ]
    );
    run_case!(
        &mut out,
        &mut rng,
        digits_q12_20,
        Logits::Drawn(9),
        8,
        [
            (0, "biases", c1_conv_biases),
            (1, "biases", c2_conv_biases),
            (1, "weights", c2_conv_weights),
            (4, "biases", dw_conv_biases),
            (5, "biases", pw_conv_biases),
            (5, "weights", pw_conv_weights),
            (6, "biases", fc_gemm_biases),
            (6, "weights", fc_gemm_weights),
        ]
    );
    run_case!(
        &mut out,
        &mut rng,
        tflite_digits_double,
        Logits::Softmax,
        8,
        [
            (0, "biases", conv0_biases),
            (1, "biases", dwconv1_biases),
            (5, "biases", conv5_biases),
            (5, "weights", conv5_weights),
            (7, "biases", fc7_biases),
            (7, "weights", fc7_weights),
        ]
    );
    run_case!(
        &mut out,
        &mut rng,
        mlp_q16_16,
        Logits::Softmax,
        8,
        [(2, "biases", f_gemm_biases), (2, "weights", f_gemm_weights),]
    );
    run_case!(
        &mut out,
        &mut rng,
        residual_q16_16,
        Logits::Drawn(0),
        9,
        [
            (0, "biases", first_biases),
            (0, "weights", first_weights),
            (3, "biases", last_biases),
            (3, "weights", last_weights),
        ]
    );
    common::assert_same(
        "onnx_train",
        out.as_bytes(),
        include_bytes!("golden/onnx_train/stdout.txt"),
    );
}
