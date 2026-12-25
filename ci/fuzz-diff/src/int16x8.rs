//! The Rust half of `harness/fuzz_int16x8.cpp`: the same input decoded the
//! same way, through `tinymind::int16x8` (and its `acc32` layers),
//! `tinymind::int8::QSoftmax`, `QLstmSequence` and `QSvdf`. The input
//! layout, the configuration table and the C++ contract the decoding keeps
//! to are described in the C++ file's header; `CONFIGS` below lists the
//! same configurations in the same order.
//!
//! After the part both halves share (whose outputs go into the digest), the
//! Rust half runs the configuration again on the same bytes read without the
//! C++ contract: raw multipliers, shifts over -128..=127 plus `i32::MIN` and
//! `i32::MAX`, biases and time weights over their whole range, inputs not
//! narrowed, zero points of any `i32` where the field is one, negative
//! softmax multipliers and positive `diff_min`. The C++ is undefined there;
//! the Rust must wrap or saturate and never panic (this crate builds with
//! overflow checks on and `panic = "abort"`). `QAdd` runs `forward`,
//! `forward_in_place` or `forward_in_place_b` as a byte picks, all of which
//! the C++'s `forward` must match.

use crate::fuzz_harness::Digest;
use crate::reader::{Mode, Reader};
use tinymind::int8::{
    QLstmSequence, QSoftmax as QSoftmax8, QSvdf, multiply_by_quantized_multiplier,
};
use tinymind::int16x8::{
    LUT_SIZE, QAdd, QAvgPool2D, QConv2D, QConv2DPerChannel, QDense, QDensePerChannel,
    QDepthwiseConv2D, QGlobalAvgPool2D, QMaxPool2D, QSoftmax, Requantizer, Requantizer32, acc32,
    apply_lut, sigmoid_int16, tanh_int16,
};

fn emit_u32(d: &mut Digest, v: u32) {
    d.bytes(&v.to_le_bytes());
}

fn emit16(d: &mut Digest, v: &[i16]) {
    emit_u32(d, v.len() as u32);
    for &x in v {
        d.bytes(&x.to_le_bytes());
    }
}

fn emit8(d: &mut Digest, v: &[i8]) {
    emit_u32(d, v.len() as u32);
    for &x in v {
        d.bytes(&[x as u8]);
    }
}

/// Every byte value as a shift: -128..=127, and both `i32` extremes.
fn wide_shift(s: u8) -> i32 {
    match s {
        0x7F => i32::MAX,
        0x80 => i32::MIN,
        _ => i32::from(s as i8),
    }
}

/// `pairMultiplier` in the C++ harness (Contract), or the raw value (Wide).
fn pair_multiplier(m: u32, s: u8, mode: Mode) -> i32 {
    match mode {
        Mode::Contract if s & 0x80 == 0 => (0x4000_0000 | (m >> 2)) as i32,
        _ => m as i32,
    }
}

/// `pairShift` in the C++ harness (Contract), or [`wide_shift`].
fn pair_shift(s: u8, mode: Mode) -> i32 {
    match mode {
        Mode::Contract => i32::from((s & 0x7F) % 63) - 31,
        Mode::Wide => wide_shift(s),
    }
}

/// The 12 bytes of a requantizer: (multiplier, shift, zero point, qmin,
/// qmax), the shift decoded by `shift`.
fn rq_fields(r: &mut Reader, mode: Mode, shift: fn(u8, Mode) -> i32) -> (i32, i32, i16, i16, i16) {
    let m = r.u32();
    let s = r.u8();
    let zero_point = r.i16();
    let range = r.u8();
    let lo = r.i16();
    let hi = r.i16();
    let multiplier = match mode {
        Mode::Contract if range & 4 == 0 => (0x4000_0000 | (m >> 2)) as i32,
        _ => m as i32,
    };
    let (qmin, qmax) = match range % 4 {
        0 => (i16::MIN, i16::MAX),
        1 => (zero_point, i16::MAX),
        _ => (lo, hi),
    };
    (multiplier, shift(s, mode), zero_point, qmin, qmax)
}

trait ReadRq: Copy {
    fn read(r: &mut Reader, mode: Mode) -> Self;
}

impl ReadRq for Requantizer {
    fn read(r: &mut Reader, mode: Mode) -> Self {
        // Defined in the C++ for every shift: it clamps it.
        let (multiplier, shift, zero_point, qmin, qmax) =
            rq_fields(r, mode, |s, mode| match mode {
                Mode::Contract => i32::from(s as i8),
                Mode::Wide => wide_shift(s),
            });
        Requantizer {
            multiplier,
            shift,
            zero_point,
            qmin,
            qmax,
        }
    }
}

impl ReadRq for Requantizer32 {
    fn read(r: &mut Reader, mode: Mode) -> Self {
        let (multiplier, shift, zero_point, qmin, qmax) = rq_fields(r, mode, pair_shift);
        Requantizer32 {
            multiplier,
            shift,
            zero_point,
            qmin,
            qmax,
        }
    }
}

const BIAS64_LIMIT: i64 = 1 << 62;
const BIAS32_LIMIT: i32 = 1 << 29;

trait Bias: Copy + Default {
    fn read(r: &mut Reader, mode: Mode) -> Self;
}

impl Bias for i64 {
    fn read(r: &mut Reader, mode: Mode) -> Self {
        let raw = r.u64();
        let s = r.u8();
        let v = (raw as i64) >> (s % 64);
        match mode {
            Mode::Contract => v.clamp(-BIAS64_LIMIT, BIAS64_LIMIT),
            Mode::Wide => v,
        }
    }
}

impl Bias for i32 {
    fn read(r: &mut Reader, mode: Mode) -> Self {
        let raw = r.u32();
        let s = r.u8();
        let v = (raw as i32) >> (s % 32);
        match mode {
            Mode::Contract => v.clamp(-BIAS32_LIMIT, BIAS32_LIMIT),
            Mode::Wide => v,
        }
    }
}

fn biases<B: Bias, const N: usize>(r: &mut Reader, mode: Mode) -> [B; N] {
    core::array::from_fn(|_| B::read(r, mode))
}

fn requantizers<Q: ReadRq, const N: usize>(r: &mut Reader, mode: Mode) -> [Q; N] {
    core::array::from_fn(|_| Q::read(r, mode))
}

/// `inputShift` in the C++ harness: bits the int32-accumulator layers'
/// inputs and zero point lose inside the contract.
const fn input_shift(taps: usize) -> u32 {
    let mut s = 0;
    while (taps as u64) << (22 - s) > 1 << 29 {
        s += 1;
    }
    s
}

/// The flags byte, the zero point and the input of a layer with weights,
/// narrowed by `s` bits inside the contract.
fn narrow(v: i16, s: u32, mode: Mode) -> i16 {
    match mode {
        Mode::Contract => v >> s,
        Mode::Wide => v,
    }
}

fn fill_narrow(r: &mut Reader, out: &mut [i16], s: u32, mode: Mode) {
    for v in out {
        *v = narrow(r.i16(), s, mode);
    }
}

/// One configuration: decodes its part of the input, runs it and emits.
type Config = fn(&mut Reader, Mode, &mut Digest);

/// Output size of a window over one axis.
const fn out(n: usize, pad: usize, extent: usize, stride: usize) -> usize {
    (n + pad - extent) / stride + 1
}

fn rq64_ops(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let n = usize::from(r.u8() % 32) + 1;
    emit_u32(d, n as u32);
    for _ in 0..n {
        let rq = Requantizer::read(r, mode);
        let raw = r.u64();
        let s = r.u8();
        emit16(d, &[rq.apply((raw as i64) >> (s % 64))]);
    }
}

fn rq32_ops(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let n = usize::from(r.u8() % 32) + 1;
    emit_u32(d, n as u32);
    for _ in 0..n {
        let rq = Requantizer32::read(r, mode);
        let raw = r.u32();
        let s = r.u8();
        emit16(d, &[rq.apply((raw as i32) >> (s % 32))]);
    }
}

macro_rules! dense {
    ($ty:ty, $rq:ty, $b:ty, $n:literal, $field:ident, $in:literal, $out:literal) => {
        |r, mode, d| {
            let s = if size_of::<$b>() == 8 { 0 } else { input_shift($in) };
            let use_biases = r.u8() & 1 != 0;
            let zp = narrow(r.i16(), s, mode);
            let rqs = requantizers::<$rq, $n>(r, mode);
            let b = biases::<$b, $out>(r, mode);
            let mut weights = [[0i8; $in]; $out];
            r.fill(weights.as_flattened_mut());
            let mut x = [0i16; $in];
            fill_narrow(r, &mut x, s, mode);
            let layer: $ty = <$ty>::new_for_fuzz(&weights, use_biases.then_some(&b), zp, dense!(@rq $field, rqs));
            emit16(d, &layer.forward(&x));
        }
    };
    (@rq requantizer, $rqs:ident) => {
        $rqs[0]
    };
    (@rq requantizers, $rqs:ident) => {
        &$rqs
    };
}

/// Struct literals for the layer types, which differ only in the bias and
/// requantizer types: one constructor each, so the macros above stay one.
trait NewForFuzz<'a, W: 'a, B: 'a, R> {
    fn new_for_fuzz(weights: &'a W, biases: Option<&'a B>, zp: i16, rq: R) -> Self;
}

macro_rules! new_for_fuzz {
    ($ty:ident < $($g:ident),* >, $w:ty, $b:ty, $field:ident: $r:ty) => {
        impl<'a, $(const $g: usize),*> NewForFuzz<'a, $w, $b, $r> for $ty<'a, $($g),*> {
            fn new_for_fuzz(weights: &'a $w, biases: Option<&'a $b>, zp: i16, rq: $r) -> Self {
                $ty {
                    weights,
                    biases,
                    input_zero_point: zp,
                    $field: rq,
                }
            }
        }
    };
}

new_for_fuzz!(QDense<IN, OUT>, [[i8; IN]; OUT], [i64; OUT], requantizer: Requantizer);
new_for_fuzz!(QDensePerChannel<IN, OUT>, [[i8; IN]; OUT], [i64; OUT], requantizers: &'a [Requantizer; OUT]);
mod acc32_new {
    use super::NewForFuzz;
    use tinymind::int16x8::Requantizer32;
    use tinymind::int16x8::acc32::{QDense, QDensePerChannel};
    new_for_fuzz!(QDense<IN, OUT>, [[i8; IN]; OUT], [i32; OUT], requantizer: Requantizer32);
    new_for_fuzz!(QDensePerChannel<IN, OUT>, [[i8; IN]; OUT], [i32; OUT], requantizers: &'a [Requantizer32; OUT]);
}

macro_rules! conv {
    ($ty:ident, $rq:ty, $b:ty, $n:literal, $field:ident, $h:literal, $w:literal, $c:literal, $kh:literal,
     $kw:literal, $sh:literal, $sw:literal, $f:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, mode, d| {
            let s = if size_of::<$b>() == 8 { 0 } else { input_shift($kh * $kw * $c) };
            let use_biases = r.u8() & 1 != 0;
            let zp = narrow(r.i16(), s, mode);
            let rqs = requantizers::<$rq, $n>(r, mode);
            let b = biases::<$b, $f>(r, mode);
            let mut weights = [[[[0i8; $c]; $kw]; $kh]; $f];
            r.fill(weights.as_flattened_mut().as_flattened_mut().as_flattened_mut());
            let mut x = [[[0i16; $c]; $w]; $h];
            fill_narrow(r, x.as_flattened_mut().as_flattened_mut(), s, mode);
            let layer: $ty<'_, $c, $kh, $kw, $f, $sh, $sw, $pt, $pb, $pl, $pr> = $ty {
                weights: &weights,
                biases: use_biases.then_some(&b),
                input_zero_point: zp,
                $field: dense!(@rq $field, rqs),
            };
            let mut y = [[[0i16; $f]; out($w, $pl + $pr, $kw, $sw)]; out($h, $pt + $pb, $kh, $sh)];
            layer.forward(&x, &mut y);
            emit16(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! depthwise {
    ($ty:ident, $rq:ty, $b:ty, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal,
     $sw:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, mode, d| {
            let s = if size_of::<$b>() == 8 {
                0
            } else {
                input_shift($kh * $kw)
            };
            let use_biases = r.u8() & 1 != 0;
            let zp = narrow(r.i16(), s, mode);
            let rqs = requantizers::<$rq, $c>(r, mode);
            let b = biases::<$b, $c>(r, mode);
            let mut weights = [[[0i8; $kw]; $kh]; $c];
            r.fill(weights.as_flattened_mut().as_flattened_mut());
            let mut x = [[[0i16; $c]; $w]; $h];
            fill_narrow(r, x.as_flattened_mut().as_flattened_mut(), s, mode);
            let layer: $ty<'_, $c, $kh, $kw, $sh, $sw, $pt, $pb, $pl, $pr> = $ty {
                weights: &weights,
                biases: use_biases.then_some(&b),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let mut y = [[[0i16; $c]; out($w, $pl + $pr, $kw, $sw)]; out($h, $pt + $pb, $kh, $sh)];
            layer.forward(&x, &mut y);
            emit16(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! max_pool {
    ($h:literal, $w:literal, $c:literal, $ph:literal, $pw:literal, $sh:literal, $sw:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, _, d| {
            let mut x = [[[0i16; $c]; $w]; $h];
            r.fill_i16(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i16; $c]; out($w, $pl + $pr, $pw, $sw)]; out($h, $pt + $pb, $ph, $sh)];
            QMaxPool2D::<$ph, $pw, $sh, $sw, $pt, $pb, $pl, $pr>.forward(&x, &mut y);
            emit16(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! avg_pool {
    ($h:literal, $w:literal, $c:literal, $ph:literal, $pw:literal, $sh:literal, $sw:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, _, d| {
            let qmin = r.i16();
            let qmax = r.i16();
            let mut x = [[[0i16; $c]; $w]; $h];
            r.fill_i16(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i16; $c]; out($w, $pl + $pr, $pw, $sw)]; out($h, $pt + $pb, $ph, $sh)];
            let layer: QAvgPool2D<$ph, $pw, $sh, $sw, $pt, $pb, $pl, $pr> =
                QAvgPool2D { qmin, qmax };
            layer.forward(&x, &mut y);
            emit16(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! global_avg_pool {
    ($h:literal, $w:literal, $c:literal) => {
        |r, _, d| {
            let qmin = r.i16();
            let qmax = r.i16();
            let mut x = [[[0i16; $c]; $w]; $h];
            r.fill_i16(x.as_flattened_mut().as_flattened_mut());
            emit16(d, &QGlobalAvgPool2D { qmin, qmax }.forward(&x));
        }
    };
}

/// The tensor shapes `QAdd` runs on (arrays past 32 elements have no
/// `Default`).
trait Zeroed: tinymind::int16x8::Tensor {
    fn zeroed() -> Self;
}

impl Zeroed for [i16; 257] {
    fn zeroed() -> Self {
        [0; 257]
    }
}

impl Zeroed for [[i16; 3]; 5] {
    fn zeroed() -> Self {
        [[0; 3]; 5]
    }
}

impl Zeroed for [[[i16; 4]; 3]; 2] {
    fn zeroed() -> Self {
        [[[0; 4]; 3]; 2]
    }
}

/// `QAdd` on a tensor of type `T`.
fn add<T: Zeroed>(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let mut zp_a = r.i16();
    let mut zp_b = r.i16();
    let ls = r.u8();
    let left_shift = match mode {
        Mode::Contract => {
            let ls = i32::from(ls % 16);
            if ls == 15 {
                zp_a = 0;
                zp_b = 0;
            }
            ls
        }
        Mode::Wide => wide_shift(ls),
    };
    let ma = r.u32();
    let sa = r.u8();
    let mb = r.u32();
    let sb = r.u8();
    let input_shift = |s: u8| match mode {
        Mode::Contract => i32::from((s & 0x7F) % 32),
        Mode::Wide => wide_shift(s),
    };
    let layer = QAdd {
        input_a_zero_point: zp_a,
        input_b_zero_point: zp_b,
        left_shift,
        input_a_multiplier: pair_multiplier(ma, sa, mode),
        input_a_shift: input_shift(sa),
        input_b_multiplier: pair_multiplier(mb, sb, mode),
        input_b_shift: input_shift(sb),
        output_requantizer: Requantizer32::read(r, mode),
    };
    let form = r.u8() % 3;
    let mut a = T::zeroed();
    let mut b = T::zeroed();
    r.fill_i16(a.as_flat_mut());
    r.fill_i16(b.as_flat_mut());
    match form {
        0 => {
            let mut y = T::zeroed();
            layer.forward(&a, &b, &mut y);
            emit16(d, y.as_flat());
        }
        1 => {
            layer.forward_in_place(&mut a, &b);
            emit16(d, a.as_flat());
        }
        _ => {
            layer.forward_in_place_b(&a, &mut b);
            emit16(d, b.as_flat());
        }
    }
}

fn lut(r: &mut Reader, _: Mode, d: &mut Digest) {
    let mut table = [0i16; LUT_SIZE];
    r.fill_i16(&mut table);
    let n = usize::from(r.u8() % 64) + 1;
    emit_u32(d, n as u32);
    for _ in 0..n {
        emit16(d, &[apply_lut(r.i16(), &table)]);
    }
}

fn activations(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let n = usize::from(r.u8() % 64) + 1;
    emit_u32(d, n as u32);
    for _ in 0..n {
        let kind = r.u8();
        let x = r.i16();
        let m = r.u32();
        let s = r.u8();
        let (multiplier, shift) = match mode {
            Mode::Contract => (i32::from(m as i16).max(-32767), i32::from(s % 31)),
            Mode::Wide => (m as i32, wide_shift(s)),
        };
        let y = if kind & 1 != 0 {
            tanh_int16(x, multiplier, shift)
        } else {
            sigmoid_int16(x, multiplier, shift)
        };
        emit16(d, &[y]);
    }
}

fn softmax16<const N: usize>(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let m = r.u32();
    let s = r.u8();
    let softmax = match mode {
        Mode::Contract => QSoftmax {
            input_multiplier: (m & 0x7FFF_FFFF) as i32,
            input_shift: pair_shift(s, mode),
        },
        Mode::Wide => QSoftmax {
            input_multiplier: m as i32,
            input_shift: wide_shift(s),
        },
    };
    let micro = r.u8() & 1 != 0;
    let mut x = [0i16; N];
    r.fill_i16(&mut x);
    let mut y = [0i16; N];
    if micro {
        softmax.forward_micro(&x, &mut y);
    } else {
        softmax.forward(&x, &mut y);
    }
    emit16(d, &y);
}

fn softmax8<const N: usize>(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let m = r.u32();
    let ls = r.u8();
    let dm = r.u32();
    let softmax = match mode {
        Mode::Contract => QSoftmax8 {
            input_multiplier: (m & 0x7FFF_FFFF) as i32,
            input_left_shift: i32::from(ls % 24),
            diff_min: if dm & 0x8000_0000 != 0 {
                -((dm & 0x7FFF_FFFF) as i32)
            } else {
                -((dm & 0x1FF) as i32)
            },
        },
        Mode::Wide => QSoftmax8 {
            input_multiplier: m as i32,
            input_left_shift: wide_shift(ls),
            diff_min: dm as i32,
        },
    };
    let mut x = [0i8; N];
    r.fill(&mut x);
    emit8(d, &softmax.forward(&x));
}

const MAX_FRAMES: usize = 8;

fn lstm<const I: usize, const H: usize>(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let mut wx = [[[0i8; I]; H]; 4];
    let mut wh = [[[0i8; H]; H]; 4];
    r.fill(wx.as_flattened_mut().as_flattened_mut());
    r.fill(wh.as_flattened_mut().as_flattened_mut());
    let mut b = [[0i32; H]; 4];
    for v in b.as_flattened_mut() {
        let raw = r.u32() as i32;
        *v = match mode {
            Mode::Contract => raw.clamp(-(1 << 30), 1 << 30),
            Mode::Wide => raw,
        };
    }
    let input_zero_point = r.i8();
    let hidden_zero_point = r.i8();
    let mut input_multipliers = [0; 4];
    let mut input_shifts = [0; 4];
    let mut recurrent_multipliers = [0; 4];
    let mut recurrent_shifts = [0; 4];
    for g in 0..4 {
        let m = r.u32();
        let s = r.u8();
        let rm = r.u32();
        let rs = r.u8();
        input_multipliers[g] = pair_multiplier(m, s, mode);
        input_shifts[g] = pair_shift(s, mode);
        recurrent_multipliers[g] = pair_multiplier(rm, rs, mode);
        recurrent_shifts[g] = pair_shift(rs, mode);
    }
    let mut pair = || {
        let m = r.u32();
        let s = r.u8();
        (m, s)
    };
    let (fm, fs) = pair();
    let (im, is) = pair();
    let (tm, ts) = pair();
    let (om, os) = pair();
    let (cell_tanh_multiplier, cell_tanh_shift) = match mode {
        Mode::Contract => (i32::from(tm as i16).max(-32767), i32::from(ts % 31)),
        Mode::Wide => (tm as i32, wide_shift(ts)),
    };
    let output_shift = match mode {
        Mode::Contract => i32::from((os & 0x7F) % 32),
        Mode::Wide => wide_shift(os),
    };
    let layer = QLstmSequence::<I, H> {
        input_weights: &wx,
        recurrent_weights: &wh,
        biases: &b,
        input_zero_point,
        hidden_zero_point,
        input_multipliers,
        input_shifts,
        recurrent_multipliers,
        recurrent_shifts,
        forget_cell_multiplier: pair_multiplier(fm, fs, mode),
        forget_cell_shift: pair_shift(fs, mode),
        input_cell_multiplier: pair_multiplier(im, is, mode),
        input_cell_shift: pair_shift(is, mode),
        cell_tanh_multiplier,
        cell_tanh_shift,
        output_multiplier: pair_multiplier(om, os, mode),
        output_shift,
        cell_clip: r.u32() as i32,
    };
    let from_input = r.u8() & 1 != 0;
    let frames = usize::from(r.u8()) % MAX_FRAMES + 1;
    let mut hidden = [0i8; H];
    let mut cell = [0i16; H];
    r.fill(&mut hidden);
    r.fill_i16(&mut cell);
    let mut x = [[0i8; I]; MAX_FRAMES];
    r.fill(
        x.as_flattened_mut()
            .get_mut(..frames * I)
            .unwrap_or(&mut []),
    );

    let mut y = [[0i8; H]; 3];
    let first: &[[i8; I]; 3] = x.first_chunk().unwrap_or(&[[0; I]; 3]);
    layer.forward(first, &mut y);
    emit8(d, y.as_flattened());

    if !from_input {
        layer.reset(&mut hidden, &mut cell);
    }
    for frame in x.iter().take(frames) {
        layer.step(frame, &mut hidden, &mut cell);
        emit8(d, &hidden);
        emit16(d, &cell);
    }
}

/// An SVDF state type and how the harness reads it.
trait State: tinymind::int8::SvdfState + Default {
    const WIDE: bool;
    fn read(r: &mut Reader) -> i32;
    fn narrow(v: i32) -> Self;
    fn widen(self) -> i16;
}

impl State for i16 {
    const WIDE: bool = true;
    fn read(r: &mut Reader) -> i32 {
        i32::from(r.i16())
    }
    fn narrow(v: i32) -> Self {
        v as i16
    }
    fn widen(self) -> i16 {
        self
    }
}

impl State for i8 {
    const WIDE: bool = false;
    fn read(r: &mut Reader) -> i32 {
        i32::from(r.i8())
    }
    fn narrow(v: i32) -> Self {
        v as i8
    }
    fn widen(self) -> i16 {
        i16::from(self)
    }
}

fn svdf<
    S: State,
    const I: usize,
    const U: usize,
    const R: usize,
    const M: usize,
    const F: usize,
>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let mut wf = [[0i8; I]; F];
    r.fill(wf.as_flattened_mut());
    let mut wt = [[S::default(); M]; F];
    for w in wt.as_flattened_mut() {
        *w = S::narrow(S::read(r));
    }
    let mut b = [0i32; U];
    for v in &mut b {
        *v = r.u32() as i32;
    }
    let input_zero_point = r.i8();
    let szp = r.u32();
    let state_zero_point = match mode {
        // An `i16` state has no zero point; the C++ would use the field.
        Mode::Contract if S::WIDE => 0,
        Mode::Contract => i32::from(szp as i8),
        Mode::Wide => szp as i32,
    };
    let output_zero_point = r.i8();
    let fm = r.u32();
    let fs = r.u8();
    let om = r.u32();
    let os = r.u8();
    let layer = QSvdf::<S, I, U, R, M, F> {
        feature_weights: &wf,
        time_weights: &wt,
        biases: &b,
        input_zero_point,
        state_zero_point,
        output_zero_point,
        feature_multiplier: pair_multiplier(fm, fs, mode),
        feature_shift: pair_shift(fs, mode),
        output_multiplier: pair_multiplier(om, os, mode),
        output_shift: pair_shift(os, mode),
    };
    let from_input = r.u8() & 1 != 0;
    let frames = usize::from(r.u8()) % MAX_FRAMES + 1;
    let mut state = [[S::default(); M]; F];
    for v in state.as_flattened_mut() {
        *v = S::narrow(S::read(r));
    }
    if !from_input {
        layer.reset(&mut state);
    }
    for _ in 0..frames {
        let mut x = [0i8; I];
        r.fill(&mut x);
        let mut y = [0i8; U];
        layer.forward(&x, &mut state, &mut y);
        // `leaveOutHeld` in the C++ harness: the layer has already stored the
        // held entry, so only the outputs are left out here.
        if mode == Mode::Contract {
            let (low, high) = if S::WIDE {
                (-32768, 32767)
            } else {
                (-128, 127)
            };
            for (u, (y, &bias)) in y.iter_mut().zip(&b).enumerate() {
                let mut fits = true;
                let mut sum = i64::from(bias);
                for f in u * R..(u + 1) * R {
                    let products = x.iter().zip(&wf[f]);
                    let acc = products
                        .map(|(&x, &w)| (i32::from(x) - i32::from(input_zero_point)) * i32::from(w))
                        .sum();
                    let v = multiply_by_quantized_multiplier(
                        acc,
                        layer.feature_multiplier,
                        layer.feature_shift,
                    );
                    fits &= (low..=high).contains(&(v.clamp(low, high) + state_zero_point));
                    for (&s, &w) in state[f].iter().zip(&wt[f]) {
                        let value = i32::from(s.widen()) - state_zero_point;
                        sum += i64::from(w.widen()) * i64::from(value);
                    }
                }
                if !fits || i32::try_from(sum).is_err() {
                    *y = 0;
                }
            }
        }
        emit8(d, &y);
        let mut wide = [[0i16; M]; F];
        for (w, &s) in wide.as_flattened_mut().iter_mut().zip(state.as_flattened()) {
            *w = s.widen();
        }
        emit16(d, wide.as_flattened());
    }
}

/// `kConfigs` in `harness/fuzz_int16x8.cpp`, in the same order.
#[rustfmt::skip]
const CONFIGS: &[Config] = &[
    rq64_ops,
    rq32_ops,
    //                                                                  IN OUT
    dense!(QDense<'_, 1, 1>, Requantizer, i64, 1, requantizer,           1,  1),
    dense!(QDense<'_, 7, 5>, Requantizer, i64, 1, requantizer,           7,  5),
    dense!(QDense<'_, 64, 10>, Requantizer, i64, 1, requantizer,        64, 10),
    dense!(QDense<'_, 300, 3>, Requantizer, i64, 1, requantizer,       300,  3),
    dense!(QDensePerChannel<'_, 1, 1>, Requantizer, i64, 1, requantizers,     1,  1),
    dense!(QDensePerChannel<'_, 16, 10>, Requantizer, i64, 10, requantizers, 16, 10),
    dense!(QDensePerChannel<'_, 33, 5>, Requantizer, i64, 5, requantizers,   33,  5),
    //                                                      H   W   C  KH  KW SH SW  F PT PB PL PR
    conv!(QConv2D, Requantizer, i64, 1, requantizer,           5,  6,  3,  3,  3, 1, 1, 4, 1, 1, 1, 1),
    conv!(QConv2DPerChannel, Requantizer, i64, 4, requantizers, 5,  6,  3,  3,  3, 1, 1, 4, 1, 1, 1, 1),
    conv!(QConv2D, Requantizer, i64, 1, requantizer,           7,  7,  1,  3,  2, 2, 1, 3, 2, 0, 1, 1),
    conv!(QConv2DPerChannel, Requantizer, i64, 3, requantizers, 7,  7,  1,  3,  2, 2, 1, 3, 2, 0, 1, 1),
    conv!(QConv2D, Requantizer, i64, 1, requantizer,           4,  4,  9,  1,  1, 1, 1, 5, 0, 0, 0, 0),
    conv!(QConv2DPerChannel, Requantizer, i64, 5, requantizers, 4,  4,  9,  1,  1, 1, 1, 5, 0, 0, 0, 0),
    conv!(QConv2D, Requantizer, i64, 1, requantizer,           6,  5,  2,  2,  3, 2, 2, 6, 0, 1, 2, 0),
    conv!(QConv2DPerChannel, Requantizer, i64, 6, requantizers, 6,  5,  2,  2,  3, 2, 2, 6, 0, 1, 2, 0),
    conv!(QConv2D, Requantizer, i64, 1, requantizer,           7,  7,  2,  3,  3, 1, 1, 3, 0, 0, 0, 0),
    conv!(QConv2DPerChannel, Requantizer, i64, 3, requantizers, 7,  7,  2,  3,  3, 1, 1, 3, 0, 0, 0, 0),
    conv!(QConv2D, Requantizer, i64, 1, requantizer,           2,  2,  1,  2,  2, 1, 1, 2, 2, 2, 2, 2),
    conv!(QConv2DPerChannel, Requantizer, i64, 2, requantizers, 2,  2,  1,  2,  2, 1, 1, 2, 2, 2, 2, 2),
    conv!(QConv2DPerChannel, Requantizer, i64, 3, requantizers, 5, 17,  3,  5, 17, 1, 1, 3, 0, 0, 0, 0),
    conv!(QConv2DPerChannel, Requantizer, i64, 2, requantizers, 4,  4, 16,  4,  4, 1, 1, 2, 0, 0, 0, 0),
    conv!(QConv2D, Requantizer, i64, 1, requantizer,           9,  9,  4,  9,  9, 1, 1, 2, 0, 0, 0, 0),
    //                                                   H   W  C  KH  KW SH SW PT PB PL PR
    depthwise!(QDepthwiseConv2D, Requantizer, i64,        6,  5, 3,  3,  3, 1, 1, 1, 1, 1, 1),
    depthwise!(QDepthwiseConv2D, Requantizer, i64,        8,  8, 4,  5,  5, 2, 1, 2, 2, 0, 1),
    depthwise!(QDepthwiseConv2D, Requantizer, i64,        3,  3, 4,  3,  3, 1, 1, 0, 0, 0, 0),
    depthwise!(QDepthwiseConv2D, Requantizer, i64,       15, 17, 1, 15, 17, 1, 1, 0, 0, 0, 0),
    depthwise!(QDepthwiseConv2D, Requantizer, i64,       16, 16, 1, 16, 16, 1, 1, 0, 0, 0, 0),
    depthwise!(QDepthwiseConv2D, Requantizer, i64,       17, 18, 2, 17, 17, 1, 1, 0, 0, 1, 1),
    //        H  W  C PH PW SH SW PT PB PL PR
    max_pool!(6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0),
    max_pool!(7, 5, 2, 3, 2, 2, 1, 0, 0, 0, 0),
    max_pool!(7, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1),
    max_pool!(6, 9, 3, 3, 3, 2, 2, 0, 1, 0, 1),
    max_pool!(5, 4, 2, 2, 3, 1, 1, 1, 0, 2, 0),
    avg_pool!(6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0),
    avg_pool!(7, 5, 2, 3, 2, 2, 1, 0, 0, 0, 0),
    avg_pool!(7, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1),
    avg_pool!(6, 9, 3, 3, 3, 2, 2, 0, 1, 0, 1),
    avg_pool!(5, 4, 2, 2, 3, 1, 1, 1, 0, 2, 0),
    //               H   W  C
    global_avg_pool!( 4,  5, 3),
    global_avg_pool!( 1,  1, 6),
    global_avg_pool!(16, 16, 2),
    // int32 accumulators
    dense!(acc32::QDense<'_, 7, 5>, Requantizer32, i32, 1, requantizer,                7,  5),
    dense!(acc32::QDense<'_, 300, 3>, Requantizer32, i32, 1, requantizer,            300,  3),
    dense!(acc32::QDensePerChannel<'_, 1, 1>, Requantizer32, i32, 1, requantizers,     1,  1),
    dense!(acc32::QDensePerChannel<'_, 16, 10>, Requantizer32, i32, 10, requantizers, 16, 10),
    conv!(QConv2D32, Requantizer32, i32, 1, requantizer,           5, 6, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1),
    conv!(QConv2DPerChannel32, Requantizer32, i32, 4, requantizers, 5, 6, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1),
    conv!(QConv2D32, Requantizer32, i32, 1, requantizer,           7, 7, 1, 3, 2, 2, 1, 3, 2, 0, 1, 1),
    conv!(QConv2DPerChannel32, Requantizer32, i32, 2, requantizers, 9, 9, 4, 9, 9, 1, 1, 2, 0, 0, 0, 0),
    depthwise!(QDepthwiseConv2D32, Requantizer32, i32,  6,  5, 3,  3,  3, 1, 1, 1, 1, 1, 1),
    depthwise!(QDepthwiseConv2D32, Requantizer32, i32, 17, 18, 2, 17, 17, 1, 1, 0, 0, 1, 1),
    add::<[i16; 257]>,
    add::<[[i16; 3]; 5]>,
    add::<[[[i16; 4]; 3]; 2]>,
    lut,
    activations,
    softmax16::<1>,
    softmax16::<2>,
    softmax16::<10>,
    softmax16::<300>,
    softmax8::<1>,
    softmax8::<2>,
    softmax8::<10>,
    softmax8::<100>,
    softmax8::<511>,
    lstm::<1, 1>,
    lstm::<3, 4>,
    lstm::<6, 10>,
    lstm::<10, 8>,
    lstm::<16, 16>,
    //     S    I  U  R  M  F
    svdf::<i16,  1, 1, 1, 1, 1>,
    svdf::<i16, 12, 5, 2, 6, 10>,
    svdf::<i16, 40, 8, 1, 8, 8>,
    svdf::<i16,  7, 3, 3, 4, 9>,
    svdf::<i8,   1, 1, 1, 1, 1>,
    svdf::<i8,  12, 5, 2, 6, 10>,
    svdf::<i8,  40, 8, 1, 8, 8>,
    svdf::<i8,   7, 3, 3, 4, 9>,
];

use acc32::{
    QConv2D as QConv2D32, QConv2DPerChannel as QConv2DPerChannel32,
    QDepthwiseConv2D as QDepthwiseConv2D32,
};

/// `fuzz_int16x8.cpp`'s digest of `data`.
pub fn input(data: &[u8]) -> u64 {
    let mut d = Digest::new();
    let [selector, rest @ ..] = data else {
        return d.0;
    };
    let config = usize::from(*selector) % CONFIGS.len();
    emit_u32(&mut d, CONFIGS.len() as u32);
    emit_u32(&mut d, config as u32);
    CONFIGS[config](&mut Reader::new(rest), Mode::Contract, &mut d);

    // Outside the digest: the same bytes without the C++ contract. Only a
    // panic (an overflow or an index) can fail it.
    CONFIGS[config](&mut Reader::new(rest), Mode::Wide, &mut Digest::new());
    d.0
}
