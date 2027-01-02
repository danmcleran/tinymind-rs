// Golden test for the importers' adaptive modules (tinymind (C++) v24.0's
// adapt= option: test-time adaptation through `tinymind::int8::QTtaAdapter`).
//
// tests/onnx_adapt/ holds what tools/import_onnx/example_adapt.py writes for
// five cases: tools/import_onnx/models/pools.onnx (a 3x3 and a pointwise
// convolution adapted, every second output pixel sampled), its gelu_qop.onnx
// (per-tensor convolutions, adapted with a requantizer per channel; and its
// middle convolution, which the arena plan overlaps with its input), and
// tinymind (C++)'s onnx_digits_int8 and tflite_digits_int8 models (a 3x3, a
// depthwise and a pointwise or 3x3 convolution adapted; the TFLite one through
// tools/import_tflite). For each case the test runs four clean frames through
// `calibrate` and `forward`, prints the calibration targets, runs eight
// drifting frames through `forward` and `forward_adapted` (observing all but
// every fourth) with each adapter's requantizers, biases and running
// statistics, then `reset_adaptation` and one frame without observing. Every
// line holds FNV-1a hashes over each value's little-endian bytes.
//
// tests/golden/onnx_adapt/stdout.txt is the output of
// scripts/cpp/onnx_adapt.cpp: the same frames through the adapt_<case>.hpp
// that tinymind (C++)'s own code generator writes (scripts/compare-with-cpp.sh
// rebuilds and diffs it).
//
// The arena modules view the arena with `as_chunks`, which needs Rust 1.88;
// the crate's MSRV job skips this test.

use std::fmt::Write;

use tinymind::int8::Requantizer;

#[path = "onnx_adapt/digits.rs"]
mod digits;
#[path = "onnx_adapt/gelu.rs"]
mod gelu;
#[path = "onnx_adapt/gelu_mid.rs"]
mod gelu_mid;
#[path = "onnx_adapt/pools.rs"]
mod pools;
#[path = "onnx_adapt/tflite_digits.rs"]
mod tflite_digits;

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

fn hash_i8(x: &[i8]) -> u64 {
    x.iter().fold(FNV_OFFSET, |h, v| fnv(h, &v.to_le_bytes()))
}

fn hash_i32(x: &[i32]) -> u64 {
    x.iter().fold(FNV_OFFSET, |h, v| fnv(h, &v.to_le_bytes()))
}

fn hash_i64(x: &[i64]) -> u64 {
    x.iter().fold(FNV_OFFSET, |h, v| fnv(h, &v.to_le_bytes()))
}

fn hash_requantizers(r: &[Requantizer]) -> u64 {
    r.iter().fold(FNV_OFFSET, |h, r| {
        fnv(fnv(h, &r.multiplier.to_le_bytes()), &r.shift.to_le_bytes())
    })
}

/// An input of any shape, filled value by value in NHWC order.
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

/// The C++ program's drifting frame value: half the range, offset by +40.
fn drift(r: i32) -> i8 {
    (r / 2 + 40).clamp(-128, 127) as i8
}

macro_rules! run_case {
    ($out:expr, $lcg:expr, $m:ident, [$($field:ident),+]) => {{
        use $m as m;
        let out: &mut String = $out;
        let lcg: &mut Lcg = $lcg;
        let name = stringify!($m);
        writeln!(
            out,
            "{name} arena={} adapted={} step={}",
            m::ARENA_BYTES,
            m::ADAPTED_LAYERS.len(),
            m::ADAPT_PIXEL_STEP
        )
        .unwrap();
        let mut arena: m::Arena = [0x5A; m::ARENA_BYTES];
        let mut calib = m::Calibration::new();
        m::reset_calibration(&mut calib);
        let mut input = <m::Input as Input>::zero();
        for f in 0..4 {
            input.fill(&mut || (lcg.next() as i32 - 128) as i8);
            let cal = m::calibrate(&mut calib, &input, &mut arena);
            let fwd = m::forward(&input, &mut arena);
            writeln!(
                out,
                "{name} cal {f} out={:016x} fwd={:016x}",
                hash_i8(&cal),
                hash_i8(&fwd)
            )
            .unwrap();
        }
        let targets = m::calibration_targets(&calib);
        let mut k = 0;
        $(
            writeln!(
                out,
                "{name} target {} mean={:016x} var={:016x}",
                m::ADAPTED_LAYERS[k],
                hash_i64(&targets.$field.mean_q16),
                hash_i64(&targets.$field.var_q8)
            )
            .unwrap();
            k += 1;
        )+
        let _ = k;
        let mut adapt = m::init_adaptation(&targets, 2);
        for f in 0..8 {
            input.fill(&mut || drift(lcg.next() as i32 - 128));
            let observe = f % 4 != 3;
            let plain = m::forward(&input, &mut arena);
            let adapted = m::forward_adapted(&mut adapt, &input, &mut arena, observe);
            write!(
                out,
                "{name} drift {f} observe={} plain={:016x} adapted={:016x}",
                u8::from(observe),
                hash_i8(&plain),
                hash_i8(&adapted)
            )
            .unwrap();
            let mut k = 0;
            $(
                write!(
                    out,
                    " {}={:016x}/{:016x}/{:016x}/{:016x}",
                    m::ADAPTED_LAYERS[k],
                    hash_requantizers(&adapt.$field.requantizers),
                    hash_i32(&adapt.$field.biases),
                    hash_i64(&adapt.$field.mean_q16),
                    hash_i64(&adapt.$field.var_q8)
                )
                .unwrap();
                k += 1;
            )+
            let _ = k;
            writeln!(out).unwrap();
        }
        m::reset_adaptation(&mut adapt);
        input.fill(&mut || drift(lcg.next() as i32 - 128));
        let adapted = m::forward_adapted(&mut adapt, &input, &mut arena, false);
        let plain = m::forward(&input, &mut arena);
        assert_eq!(adapted, plain, "{name}: a reset adaptation runs the shipped model");
        writeln!(
            out,
            "{name} reset adapted={:016x} plain={:016x}",
            hash_i8(&adapted),
            hash_i8(&plain)
        )
        .unwrap();
    }};
}

#[test]
fn adaptive_modules_match_cpp() {
    let mut out = String::new();
    let mut lcg = Lcg(1);
    run_case!(&mut out, &mut lcg, pools, [c_conv, pw_conv]);
    run_case!(&mut out, &mut lcg, gelu, [a_conv_quant, c_conv_quant]);
    run_case!(&mut out, &mut lcg, gelu_mid, [b_conv_quant]);
    run_case!(&mut out, &mut lcg, digits, [c1_conv, dw_conv, pw_conv]);
    run_case!(&mut out, &mut lcg, tflite_digits, [conv0, dwconv1, conv5]);
    let golden = include_str!("golden/onnx_adapt/stdout.txt");
    for (i, (a, b)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(a, b, "line {}", i + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}
