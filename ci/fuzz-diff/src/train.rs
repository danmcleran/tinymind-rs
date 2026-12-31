//! The Rust half of `harness/fuzz_train.cpp`: the same input decoded the
//! same way, through `tinymind::int8::train`, the test-time adapter
//! (`int8::tta`) and the anomaly scores and trainer (`int8::anomaly`). The
//! input layout, the contract and the configuration table are described in
//! the C++ file's header; `CONFIGS` below lists the same configurations in
//! the same order.
//!
//! After the part both halves share (whose outputs go into the digest), the
//! Rust half decodes the same bytes again without the C++ contract
//! (`Mode::Wide`): float deltas, scales and rates as raw bits (NaN and
//! infinities included), masks over outputs shorter than the deltas,
//! adaptation targets and momentum shifts over their whole range,
//! requantizer shifts at `i32::MIN` and `i32::MAX`, Gaussian offsets and
//! shifts and reconstruction multipliers outside their documented range, and
//! builders given raw doubles.
//! The C++ is undefined there; the Rust must never panic.

use crate::fuzz_harness::Digest;
use crate::reader::{Mode, Reader};
use tinymind::int8::calibration::{
    build_diag_gaussian_anomaly, build_gaussian_anomaly, build_reconstruction_error,
};
use tinymind::int8::train::{
    QTrainScales, TrainValue, mask_clamped_deltas, mask_saturated_deltas,
    mask_saturated_deltas_per_channel,
};
use tinymind::int8::{
    QAvgPool2D, QConv2D, QConv2DPerChannel, QDense, QDensePerChannel, QDepthwiseConv2D,
    QDiagGaussianAnomaly, QGaussianAnomaly, QGlobalAvgPool2D, QKMeansAnomaly,
    QKMeansAnomalyTrainer, QMaxPool2D, QPointwiseConv2D, QPointwiseConv2DPerChannel,
    QReconstructionError, QTtaAdapter, QTtaCalibrator, Quantization, ReconstructionValue,
    Requantizer, TtaLayer,
};
use tinymind::{Q8_8, Q16_16, QValueRoundUp, Scalar};

type Q16 = Q16_16;
type Q12R = QValueRoundUp<i32, 20>;
type Q8 = Q8_8;

fn emit_u32(d: &mut Digest, v: u32) {
    d.bytes(&v.to_le_bytes());
}

fn emit_u64(d: &mut Digest, v: u64) {
    d.bytes(&v.to_le_bytes());
}

fn emit_i8s(d: &mut Digest, v: &[i8]) {
    for &x in v {
        emit_u32(d, i32::from(x) as u32);
    }
}

fn emit_i32s(d: &mut Digest, v: &[i32]) {
    for &x in v {
        emit_u32(d, x as u32);
    }
}

/// What a value read as 4 bytes stands for: its range differs by role.
#[derive(Clone, Copy)]
enum Role {
    Delta,
    Scale,
    Inverse,
    Rate,
}

/// A delta type: how the harness reads and emits it.
trait Val: TrainValue {
    fn read(r: &mut Reader, role: Role, mode: Mode) -> Self;
    fn emit(self, d: &mut Digest);
}

macro_rules! float_val {
    ($t:ty) => {
        fn read(r: &mut Reader, role: Role, mode: Mode) -> Self {
            let w = r.u32();
            if mode == Mode::Wide {
                return <$t>::from(f32::from_bits(w));
            }
            match role {
                Role::Delta => <$t>::from(w as i16) / 1024.0,
                Role::Scale => ((w & 0xFFFF) + 1) as $t / 65536.0,
                Role::Inverse => ((w & 0xFFFF) + 1) as $t / 16.0,
                Role::Rate => <$t>::from(w as i16) / 4096.0,
            }
        }
    };
}

impl Val for f32 {
    float_val!(f32);

    fn emit(self, d: &mut Digest) {
        emit_u32(
            d,
            if self.is_nan() {
                0x7FC0_0000
            } else {
                self.to_bits()
            },
        );
    }
}

impl Val for f64 {
    float_val!(f64);

    fn emit(self, d: &mut Digest) {
        let bits = if self.is_nan() {
            0x7FF8_0000_0000_0000
        } else {
            self.to_bits()
        };
        emit_u64(d, bits);
    }
}

/// A QValue's raw word, whatever the mode: its arithmetic is total.
macro_rules! q_val {
    ($t:ty, $s:ty) => {
        impl Val for $t {
            fn read(r: &mut Reader, _: Role, _: Mode) -> Self {
                <$t>::from_raw(r.u32() as $s)
            }

            fn emit(self, d: &mut Digest) {
                emit_u32(d, i32::from(self.raw()) as u32);
            }
        }
    };
}

q_val!(Q16, i32);
q_val!(Q12R, i32);
q_val!(Q8, i16);

fn emit_values<V: Val>(d: &mut Digest, v: &[V]) {
    for &x in v {
        x.emit(d);
    }
}

/// `s_x`, `1 / s_x`, then per channel `s_w` and `1 / s_w`.
struct Scales<V, const C: usize> {
    input: V,
    inverse_input: V,
    weights: [V; C],
    inverse_weights: [V; C],
}

impl<V: Val, const C: usize> Scales<V, C> {
    fn read(r: &mut Reader, mode: Mode) -> Self {
        let input = V::read(r, Role::Scale, mode);
        let inverse_input = V::read(r, Role::Inverse, mode);
        let mut weights = [V::ZERO; C];
        let mut inverse_weights = [V::ZERO; C];
        for (w, i) in weights.iter_mut().zip(inverse_weights.iter_mut()) {
            *w = V::read(r, Role::Scale, mode);
            *i = V::read(r, Role::Inverse, mode);
        }
        Scales {
            input,
            inverse_input,
            weights,
            inverse_weights,
        }
    }

    fn get(&self) -> QTrainScales<'_, V, C> {
        QTrainScales {
            input_scale: self.input,
            inverse_input_scale: self.inverse_input,
            weight_scales: &self.weights,
            inverse_weight_scales: &self.inverse_weights,
        }
    }
}

fn read_biases<const C: usize>(r: &mut Reader) -> [i32; C] {
    core::array::from_fn(|_| r.u32() as i32)
}

/// A mask's clamp: only `qmin` and `qmax` matter.
fn clamp(qmin: i8, qmax: i8) -> Requantizer {
    Requantizer {
        multiplier: 0,
        shift: 0,
        zero_point: 0,
        qmin,
        qmax,
    }
}

/// The outputs a mask reads; wide, a prefix of them (any length up to all).
fn mask_outputs(r: &mut Reader, mode: Mode, count: usize) -> Vec<i8> {
    let mut output = vec![0i8; count];
    r.fill(&mut output);
    if mode == Mode::Wide {
        output.truncate(usize::from(r.u8()) % (count + 1));
    }
    output
}

/// One step's learning rate and channel list, after its deltas were read
/// and masked.
struct Step<V> {
    rate: V,
    list: [u16; 4],
    count: usize,
    listed: bool,
}

impl<V> Step<V> {
    fn channels(&self) -> Option<&[u16]> {
        self.listed.then(|| &self.list[..self.count])
    }
}

/// Reads a step: flags, the rate, the deltas (`[pixels][C]`), the mask and
/// the channel list, and masks the deltas.
fn read_step<V: Val, const C: usize>(r: &mut Reader, mode: Mode, deltas: &mut [[V; C]]) -> Step<V> {
    let flags = r.u8();
    let rate = V::read(r, Role::Rate, mode);
    for v in deltas.as_flattened_mut() {
        *v = V::read(r, Role::Delta, mode);
    }
    let pixels = deltas.len();
    match flags & 3 {
        1 => {
            let rqs: [Requantizer; C] = core::array::from_fn(|_| {
                let qmin = r.i8();
                clamp(qmin, r.i8())
            });
            let flat = mask_outputs(r, Mode::Contract, pixels * C);
            let mut output = vec![[0i8; C]; pixels];
            output.as_flattened_mut().copy_from_slice(&flat);
            if mode == Mode::Wide {
                output.truncate(usize::from(r.u8()) % (pixels + 1));
            }
            mask_saturated_deltas_per_channel(&output, &rqs, deltas);
        }
        2 => {
            let qmin = r.i8();
            let rq = clamp(qmin, r.i8());
            let output = mask_outputs(r, mode, pixels * C);
            mask_saturated_deltas(&output, &rq, deltas.as_flattened_mut());
        }
        3 => {
            let qmin = r.i8();
            let qmax = r.i8();
            let output = mask_outputs(r, mode, pixels * C);
            mask_clamped_deltas(&output, qmin, qmax, deltas.as_flattened_mut());
        }
        _ => {}
    }
    let listed = flags & 4 != 0;
    let mut list = [0u16; 4];
    let mut count = 0;
    if listed {
        count = usize::from(r.u8() % 5);
        for v in &mut list[..count] {
            *v = r.u16();
        }
    }
    Step {
        rate,
        list,
        count,
        listed,
    }
}

type Config = fn(&mut Reader, Mode, &mut Digest);

/// Output size of a window over one axis (the layers' const assert).
const fn out(n: usize, pad: usize, extent: usize, stride: usize) -> usize {
    (n + pad - extent) / stride + 1
}

macro_rules! dense {
    ($ty:ident, $v:ty, $in:literal, $out:literal) => {
        |r, mode, d| {
            type V = $v;
            type L<'a> = $ty<'a, $in, $out>;
            let zp = r.i8();
            let scales = Scales::<V, $out>::read(r, mode);
            let scales = scales.get();
            let mut weights = [[0i8; $in]; $out];
            r.fill(weights.as_flattened_mut());
            let mut biases = read_biases::<$out>(r);
            let mut input = [0i8; $in];
            r.fill(&mut input);
            for _ in 0..r.u8() % 4 + 1 {
                let mut deltas = [<V as Scalar>::ZERO; $out];
                let step = read_step(r, mode, core::slice::from_mut(&mut deltas));
                let mut once = [<V as Scalar>::ZERO; $in];
                L::input_deltas(&weights, &scales, &deltas, &mut once, false);
                let mut twice = once;
                L::input_deltas(&weights, &scales, &deltas, &mut twice, true);
                L::update_biases(&mut biases, &scales, &deltas, step.rate);
                L::update_weights(
                    &mut weights,
                    &input,
                    zp,
                    &scales,
                    &deltas,
                    step.rate,
                    step.channels(),
                );
                emit_values(d, &once);
                emit_values(d, &twice);
                emit_i32s(d, &biases);
                emit_i8s(d, weights.as_flattened());
            }
        }
    };
}

macro_rules! pointwise {
    ($ty:ident, $v:ty, $h:literal, $w:literal, $c:literal, $f:literal) => {
        |r, mode, d| {
            type V = $v;
            type L<'a> = $ty<'a, $c, $f>;
            let zp = r.i8();
            let scales = Scales::<V, $f>::read(r, mode);
            let scales = scales.get();
            let mut weights = [[0i8; $c]; $f];
            r.fill(weights.as_flattened_mut());
            let mut biases = read_biases::<$f>(r);
            let mut input = [[[0i8; $c]; $w]; $h];
            r.fill(input.as_flattened_mut().as_flattened_mut());
            for _ in 0..r.u8() % 4 + 1 {
                let mut deltas = [[[<V as Scalar>::ZERO; $f]; $w]; $h];
                let step = read_step(r, mode, deltas.as_flattened_mut());
                let mut once = [[[<V as Scalar>::ZERO; $c]; $w]; $h];
                L::input_deltas(&weights, &scales, &deltas, &mut once, false);
                let mut twice = once;
                L::input_deltas(&weights, &scales, &deltas, &mut twice, true);
                L::update_biases(&mut biases, &scales, &deltas, step.rate);
                L::update_weights(
                    &mut weights,
                    &input,
                    zp,
                    &scales,
                    &deltas,
                    step.rate,
                    step.channels(),
                );
                emit_values(d, once.as_flattened().as_flattened());
                emit_values(d, twice.as_flattened().as_flattened());
                emit_i32s(d, &biases);
                emit_i8s(d, weights.as_flattened());
            }
        }
    };
}

macro_rules! conv {
    ($ty:ident, $v:ty, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal,
     $sw:literal, $f:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, mode, d| {
            type V = $v;
            type L<'a> = $ty<'a, $c, $kh, $kw, $f, $sh, $sw, $pt, $pb, $pl, $pr>;
            const OH: usize = out($h, $pt + $pb, $kh, $sh);
            const OW: usize = out($w, $pl + $pr, $kw, $sw);
            let zp = r.i8();
            let scales = Scales::<V, $f>::read(r, mode);
            let scales = scales.get();
            let mut weights = [[[[0i8; $c]; $kw]; $kh]; $f];
            r.fill(
                weights
                    .as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut(),
            );
            let mut biases = read_biases::<$f>(r);
            let mut input = [[[0i8; $c]; $w]; $h];
            r.fill(input.as_flattened_mut().as_flattened_mut());
            for _ in 0..r.u8() % 4 + 1 {
                let mut deltas = [[[<V as Scalar>::ZERO; $f]; OW]; OH];
                let step = read_step(r, mode, deltas.as_flattened_mut());
                let mut once = [[[<V as Scalar>::ZERO; $c]; $w]; $h];
                L::input_deltas(&weights, &scales, &deltas, &mut once, false);
                let mut twice = once;
                L::input_deltas(&weights, &scales, &deltas, &mut twice, true);
                L::update_biases(&mut biases, &scales, &deltas, step.rate);
                L::update_weights(
                    &mut weights,
                    &input,
                    zp,
                    &scales,
                    &deltas,
                    step.rate,
                    step.channels(),
                );
                emit_values(d, once.as_flattened().as_flattened());
                emit_values(d, twice.as_flattened().as_flattened());
                emit_i32s(d, &biases);
                emit_i8s(d, weights.as_flattened().as_flattened().as_flattened());
            }
        }
    };
}

macro_rules! depthwise {
    ($v:ty, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal,
     $sw:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, mode, d| {
            type V = $v;
            type L<'a> = QDepthwiseConv2D<'a, $c, $kh, $kw, $sh, $sw, $pt, $pb, $pl, $pr>;
            const OH: usize = out($h, $pt + $pb, $kh, $sh);
            const OW: usize = out($w, $pl + $pr, $kw, $sw);
            let zp = r.i8();
            let scales = Scales::<V, $c>::read(r, mode);
            let scales = scales.get();
            let mut weights = [[[0i8; $kw]; $kh]; $c];
            r.fill(weights.as_flattened_mut().as_flattened_mut());
            let mut biases = read_biases::<$c>(r);
            let mut input = [[[0i8; $c]; $w]; $h];
            r.fill(input.as_flattened_mut().as_flattened_mut());
            for _ in 0..r.u8() % 4 + 1 {
                let mut deltas = [[[<V as Scalar>::ZERO; $c]; OW]; OH];
                let step = read_step(r, mode, deltas.as_flattened_mut());
                let mut once = [[[<V as Scalar>::ZERO; $c]; $w]; $h];
                L::input_deltas(&weights, &scales, &deltas, &mut once, false);
                let mut twice = once;
                L::input_deltas(&weights, &scales, &deltas, &mut twice, true);
                L::update_biases(&mut biases, &scales, &deltas, step.rate);
                L::update_weights(
                    &mut weights,
                    &input,
                    zp,
                    &scales,
                    &deltas,
                    step.rate,
                    step.channels(),
                );
                emit_values(d, once.as_flattened().as_flattened());
                emit_values(d, twice.as_flattened().as_flattened());
                emit_i32s(d, &biases);
                emit_i8s(d, weights.as_flattened().as_flattened());
            }
        }
    };
}

/// Reads output deltas, a role-`Delta` value each.
fn read_deltas<V: Val>(r: &mut Reader, mode: Mode, deltas: &mut [V]) {
    for v in deltas {
        *v = V::read(r, Role::Delta, mode);
    }
}

macro_rules! max_pool {
    ($v:ty, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal,
     $sw:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, mode, d| {
            type V = $v;
            type P = QMaxPool2D<$kh, $kw, $sh, $sw, $pt, $pb, $pl, $pr>;
            const OH: usize = out($h, $pt + $pb, $kh, $sh);
            const OW: usize = out($w, $pl + $pr, $kw, $sw);
            let mut input = [[[0i8; $c]; $w]; $h];
            r.fill(input.as_flattened_mut().as_flattened_mut());
            let mut output = [[[0i8; $c]; OW]; OH];
            if r.u8() & 1 != 0 {
                P::default().forward(&input, &mut output);
            } else {
                r.fill(output.as_flattened_mut().as_flattened_mut());
            }
            for _ in 0..r.u8() % 4 + 1 {
                let mut deltas = [[[<V as Scalar>::ZERO; $c]; OW]; OH];
                read_deltas(r, mode, deltas.as_flattened_mut().as_flattened_mut());
                let mut once = [[[<V as Scalar>::ZERO; $c]; $w]; $h];
                P::input_deltas(&input, &output, &deltas, &mut once, false);
                let mut twice = once;
                P::input_deltas(&input, &output, &deltas, &mut twice, true);
                emit_values(d, once.as_flattened().as_flattened());
                emit_values(d, twice.as_flattened().as_flattened());
            }
        }
    };
}

macro_rules! avg_pool {
    ($v:ty, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal,
     $sw:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, mode, d| {
            type V = $v;
            type P = QAvgPool2D<$kh, $kw, $sh, $sw, $pt, $pb, $pl, $pr>;
            const OH: usize = out($h, $pt + $pb, $kh, $sh);
            const OW: usize = out($w, $pl + $pr, $kw, $sw);
            for _ in 0..r.u8() % 4 + 1 {
                let mut deltas = [[[<V as Scalar>::ZERO; $c]; OW]; OH];
                read_deltas(r, mode, deltas.as_flattened_mut().as_flattened_mut());
                let mut once = [[[<V as Scalar>::ZERO; $c]; $w]; $h];
                P::input_deltas(&deltas, &mut once, false);
                let mut twice = once;
                P::input_deltas(&deltas, &mut twice, true);
                emit_values(d, once.as_flattened().as_flattened());
                emit_values(d, twice.as_flattened().as_flattened());
            }
        }
    };
}

/// The C++ side's average pool with a window as large as the input.
macro_rules! global_pool {
    ($v:ty, $h:literal, $w:literal, $c:literal) => {
        |r, mode, d| {
            type V = $v;
            for _ in 0..r.u8() % 4 + 1 {
                let mut deltas = [<V as Scalar>::ZERO; $c];
                read_deltas(r, mode, &mut deltas);
                let mut once = [[[<V as Scalar>::ZERO; $c]; $w]; $h];
                QGlobalAvgPool2D::input_deltas(&deltas, &mut once, false);
                let mut twice = once;
                QGlobalAvgPool2D::input_deltas(&deltas, &mut twice, true);
                emit_values(d, once.as_flattened().as_flattened());
                emit_values(d, twice.as_flattened().as_flattened());
            }
        }
    };
}

/// `fuzz_layers.cpp`'s requantizer. Wide, the shift is the byte as an
/// `i8`, or `i32::MIN` (0xFF) and `i32::MAX` (0xFE).
fn read_rq(r: &mut Reader, mode: Mode) -> Requantizer {
    let m = r.u32();
    let s = r.u8();
    let zero_point = r.i8();
    let range = r.u8();
    let lo = r.i8();
    let hi = r.i8();
    let (multiplier, shift) = match mode {
        Mode::Contract => (
            if s & 0x80 != 0 {
                m as i32
            } else {
                (0x4000_0000 | (m >> 2)) as i32
            },
            i32::from((s & 0x7F) % 63) - 31,
        ),
        Mode::Wide => (
            m as i32,
            match s {
                0xFF => i32::MIN,
                0xFE => i32::MAX,
                _ => i32::from(s as i8),
            },
        ),
    };
    let (qmin, qmax) = match range % 4 {
        0 => (-128, 127),
        1 => (zero_point, 127),
        _ => (lo, hi),
    };
    Requantizer {
        multiplier,
        shift,
        zero_point,
        qmin,
        qmax,
    }
}

/// Any `i32`: a sum past the range is held at its end on both sides.
fn tta_biases<const N: usize>(r: &mut Reader) -> [i32; N] {
    core::array::from_fn(|_| r.u32() as i32)
}

/// The calibration frames, the targets and the adapted frames, after the
/// layer was read.
#[allow(clippy::too_many_arguments)]
fn tta_run<
    L: TtaLayer<CH>,
    const CH: usize,
    const OH: usize,
    const OW: usize,
    const STEP: usize,
    const C: usize,
    const H: usize,
    const W: usize,
>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
    layer: &L,
    rqs: &[Requantizer; CH],
    biases: Option<&[i32; CH]>,
) {
    let mut input = Box::new([[[0i8; C]; W]; H]);
    let mut calibrator = QTtaCalibrator::<CH, OH, OW, STEP>::new();
    for _ in 0..r.u8() % 4 {
        r.fill(input.as_flattened_mut().as_flattened_mut());
        calibrator.observe(layer, &input);
        emit_u32(d, calibrator.frames);
        for (&m, &v) in calibrator
            .targets
            .mean_q16
            .iter()
            .zip(&calibrator.targets.var_q8)
        {
            emit_u64(d, m as u64);
            emit_u64(d, v as u64);
        }
    }
    let mut targets = calibrator.targets;
    if r.u8() & 1 != 0 {
        for (m, v) in targets.mean_q16.iter_mut().zip(targets.var_q8.iter_mut()) {
            match mode {
                Mode::Contract => {
                    *m = i64::from(r.u32() as i32) * 1024;
                    let variance = u64::from(r.u32());
                    *v = (variance << (r.u8() % 24)) as i64;
                }
                Mode::Wide => {
                    *m = r.u64() as i64;
                    *v = r.u64() as i64;
                }
            }
        }
    }
    let momentum = match mode {
        Mode::Contract => u32::from(r.u8()),
        Mode::Wide => r.u32(),
    };
    let mut adapter = QTtaAdapter::<CH, OH, OW, STEP>::new(rqs, biases, &targets, momentum);
    emit_u32(d, adapter.momentum_shift());
    for _ in 0..r.u8() % 6 + 1 {
        let flags = r.u8();
        r.fill(input.as_flattened_mut().as_flattened_mut());
        if flags & 1 != 0 {
            adapter.reset();
        }
        adapter.observe(layer, &input);
        if flags & 2 != 0 {
            adapter.update();
        }
        for c in 0..CH {
            let rq = adapter.requantizers[c];
            emit_u32(d, rq.multiplier as u32);
            emit_u32(d, rq.shift as u32);
            emit_u32(d, i32::from(rq.zero_point) as u32);
            emit_u32(d, i32::from(rq.qmin) as u32);
            emit_u32(d, i32::from(rq.qmax) as u32);
            emit_u32(d, adapter.biases[c] as u32);
            emit_u64(d, adapter.mean_q16[c] as u64);
            emit_u64(d, adapter.var_q8[c] as u64);
            emit_u64(d, adapter.scale_q16(c));
        }
    }
}

macro_rules! tta_conv {
    ($step:literal, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal,
     $sw:literal, $f:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, mode, d| {
            const OH: usize = out($h, $pt + $pb, $kh, $sh);
            const OW: usize = out($w, $pl + $pr, $kw, $sw);
            let zp = r.i8();
            let rqs: [Requantizer; $f] = core::array::from_fn(|_| read_rq(r, mode));
            let use_biases = r.u8() & 1 != 0;
            let biases = tta_biases::<$f>(r);
            let mut weights = [[[[0i8; $c]; $kw]; $kh]; $f];
            r.fill(
                weights
                    .as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut(),
            );
            let biases = use_biases.then_some(&biases);
            let layer = QConv2DPerChannel::<'_, $c, $kh, $kw, $f, $sh, $sw, $pt, $pb, $pl, $pr> {
                weights: &weights,
                biases,
                input_zero_point: zp,
                requantizers: &rqs,
            };
            tta_run::<_, $f, OH, OW, $step, $c, $h, $w>(r, mode, d, &layer, &rqs, biases);
        }
    };
}

macro_rules! tta_depthwise {
    ($step:literal, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal,
     $sw:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, mode, d| {
            const OH: usize = out($h, $pt + $pb, $kh, $sh);
            const OW: usize = out($w, $pl + $pr, $kw, $sw);
            let zp = r.i8();
            let rqs: [Requantizer; $c] = core::array::from_fn(|_| read_rq(r, mode));
            let use_biases = r.u8() & 1 != 0;
            let biases = tta_biases::<$c>(r);
            let mut weights = [[[0i8; $kw]; $kh]; $c];
            r.fill(weights.as_flattened_mut().as_flattened_mut());
            let biases = use_biases.then_some(&biases);
            let layer = QDepthwiseConv2D::<'_, $c, $kh, $kw, $sh, $sw, $pt, $pb, $pl, $pr> {
                weights: &weights,
                biases,
                input_zero_point: zp,
                requantizers: &rqs,
            };
            tta_run::<_, $c, OH, OW, $step, $c, $h, $w>(r, mode, d, &layer, &rqs, biases);
        }
    };
}

macro_rules! tta_pointwise {
    ($step:literal, $h:literal, $w:literal, $c:literal, $f:literal) => {
        |r, mode, d| {
            let zp = r.i8();
            let rqs: [Requantizer; $f] = core::array::from_fn(|_| read_rq(r, mode));
            let use_biases = r.u8() & 1 != 0;
            let biases = tta_biases::<$f>(r);
            let mut weights = [[0i8; $c]; $f];
            r.fill(weights.as_flattened_mut());
            let biases = use_biases.then_some(&biases);
            let layer = QPointwiseConv2DPerChannel::<'_, $c, $f> {
                weights: &weights,
                biases,
                input_zero_point: zp,
                requantizers: &rqs,
            };
            tta_run::<_, $f, $h, $w, $step, $c, $h, $w>(r, mode, d, &layer, &rqs, biases);
        }
    };
}

/// Samples scored by a model: the count (byte, % 8 + 1), then `F` int8 each.
fn score_samples<const F: usize>(r: &mut Reader, d: &mut Digest, score: impl Fn(&[i8; F]) -> i32) {
    for _ in 0..r.u8() % 8 + 1 {
        let mut x = [0i8; F];
        r.fill(&mut x);
        emit_u32(d, score(&x) as u32);
    }
}

fn kmeans<const F: usize, const K: usize>(r: &mut Reader, _: Mode, d: &mut Digest) {
    let mut centroids = [[0i8; F]; K];
    r.fill(centroids.as_flattened_mut());
    let inverse: [u32; K] = core::array::from_fn(|_| r.u32());
    let weighted = r.u8() & 1 != 0;
    let mut weights = [0u16; F];
    if weighted {
        for w in &mut weights {
            *w = r.u16();
        }
    }
    let model = QKMeansAnomaly {
        centroids: &centroids,
        inv_radius_sq: &inverse,
        feature_weight: weighted.then_some(&weights),
    };
    score_samples(r, d, |x| model.score(x));
}

fn trainer<const F: usize, const K: usize>(r: &mut Reader, _: Mode, d: &mut Digest) {
    let mut t = Box::new(QKMeansAnomalyTrainer::<F, K>::new());
    for _ in 0..r.u8() % 48 {
        let kind = r.u8();
        let mut x = [0i8; F];
        r.fill(&mut x);
        let parameter = r.u16();
        match kind % 8 {
            0..=2 => t.learn(&x),
            3 => {
                t.calibrate(&x);
                emit_u32(d, t.model().score(&x) as u32);
            }
            4 => t.set_feature_weighting(parameter & 1 != 0),
            5 => t.set_maximum_count(parameter),
            6 => t.reset(),
            _ => {
                emit_u32(d, t.seeded_clusters() as u32);
                for k in 0..K {
                    emit_u32(d, u32::from(t.learn_counts()[k]));
                    emit_u32(d, t.calibration_counts()[k]);
                    emit_i8s(d, &t.centroids()[k]);
                }
                for &w in t.feature_weights() {
                    emit_u32(d, u32::from(w));
                }
                emit_u32(d, t.model().score(&x) as u32);
            }
        }
    }
}

fn diag<const F: usize, const K: usize>(r: &mut Reader, _: Mode, d: &mut Digest) {
    let mut means = [[0i8; F]; K];
    r.fill(means.as_flattened_mut());
    let mut precision = [[0u32; F]; K];
    for p in precision.as_flattened_mut() {
        *p = r.u32();
    }
    let bias: [i32; K] = core::array::from_fn(|_| r.u32() as i32);
    let model = QDiagGaussianAnomaly {
        means: &means,
        precision: &precision,
        bias: &bias,
    };
    score_samples(r, d, |x| model.score(x));
}

fn gaussian<const F: usize, const K: usize, const W: usize>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let mut whitening = [[0i16; W]; K];
    r.fill_i16(whitening.as_flattened_mut());
    let mut offset = [[0i32; F]; K];
    for o in offset.as_flattened_mut() {
        let v = r.u32() as i32;
        *o = match mode {
            Mode::Contract => v.clamp(-(1 << 30), 1 << 30),
            Mode::Wide => v,
        };
    }
    let shift: [u8; K] = core::array::from_fn(|_| match mode {
        Mode::Contract => r.u8() % 65,
        Mode::Wide => r.u8(),
    });
    let bias: [i32; K] = core::array::from_fn(|_| r.u32() as i32);
    let model = QGaussianAnomaly {
        whitening: &whitening,
        offset: &offset,
        shift: &shift,
        bias: &bias,
    };
    score_samples(r, d, |x| model.score(x));
}

/// A builder's double: inside the contract an integer over a power of two
/// (`signed`: int16, else uint16 + 1), wide any bits.
fn fit_value(r: &mut Reader, mode: Mode, signed: bool, divisor: f64) -> f64 {
    match mode {
        Mode::Contract if signed => f64::from(r.i16()) / divisor,
        Mode::Contract => f64::from(u32::from(r.u16()) + 1) / divisor,
        Mode::Wide => f64::from_bits(r.u64()),
    }
}

/// Mixture weights, scale, zero point and the floor or regularization.
fn fit_tail<const K: usize>(r: &mut Reader, mode: Mode, divisor: f64) -> ([f64; K], f32, i32, f64) {
    let weights: [f64; K] = core::array::from_fn(|_| match mode {
        Mode::Contract => f64::from(u32::from(r.u8()) + 1) / 256.0,
        Mode::Wide => f64::from_bits(r.u64()),
    });
    let (scale, zero_point, last) = match mode {
        Mode::Contract => {
            let scale = (u32::from(r.u16()) + 1) as f32 / 4096.0;
            let zero_point = i32::from(r.i8());
            (scale, zero_point, f64::from(r.u8()) / divisor)
        }
        Mode::Wide => {
            let scale = f32::from_bits(r.u32());
            let zero_point = r.u32() as i32;
            (scale, zero_point, f64::from_bits(r.u64()))
        }
    };
    (weights, scale, zero_point, last)
}

fn diag_build<const F: usize, const K: usize>(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let mut means = [[0f64; F]; K];
    for v in means.as_flattened_mut() {
        *v = fit_value(r, mode, true, 64.0);
    }
    let mut variances = [[0f64; F]; K];
    for v in variances.as_flattened_mut() {
        *v = fit_value(r, mode, false, 1024.0);
    }
    let (weights, scale, zero_point, floor) = fit_tail::<K>(r, mode, 64.0);
    let Ok((means_out, precision, bias)) = build_diag_gaussian_anomaly(
        &means,
        &variances,
        &weights,
        Quantization::new(scale, zero_point),
        floor,
    ) else {
        return;
    };
    emit_i8s(d, means_out.as_flattened());
    for &p in precision.as_flattened() {
        emit_u32(d, p);
    }
    emit_i32s(d, &bias);
    let model = QDiagGaussianAnomaly {
        means: &means_out,
        precision: &precision,
        bias: &bias,
    };
    score_samples(r, d, |x| model.score(x));
}

fn gaussian_build<const F: usize, const K: usize, const W: usize>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let mut means = [[0f64; F]; K];
    for v in means.as_flattened_mut() {
        *v = fit_value(r, mode, true, 64.0);
    }
    let mut covariances = [[[0f64; F]; F]; K];
    for v in covariances.as_flattened_mut().as_flattened_mut() {
        *v = fit_value(r, mode, true, 256.0);
    }
    let (weights, scale, zero_point, regularization) = fit_tail::<K>(r, mode, 256.0);
    let built = build_gaussian_anomaly::<F, K, W>(
        &means,
        &covariances,
        &weights,
        Quantization::new(scale, zero_point),
        regularization,
    );
    emit_u32(d, u32::from(built.is_ok()));
    let Ok((whitening, offset, shift, bias)) = built else {
        return;
    };
    for &w in whitening.as_flattened() {
        emit_u32(d, i32::from(w) as u32);
    }
    emit_i32s(d, offset.as_flattened());
    for &s in &shift {
        emit_u32(d, u32::from(s));
    }
    emit_i32s(d, &bias);
    let model = QGaussianAnomaly {
        whitening: &whitening,
        offset: &offset,
        shift: &shift,
        bias: &bias,
    };
    score_samples(r, d, |x| model.score(x));
}

fn reconstruction<T: ReconstructionValue + Into<i32>, const N: usize>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
    read: impl Fn(&mut Reader) -> T,
) {
    let word = r.u32();
    let model = QReconstructionError {
        multiplier: match mode {
            Mode::Contract => (word % (1 << 23)) as i32 + 1,
            Mode::Wide => word as i32,
        },
        input_zero_point: read(r),
        output_zero_point: read(r),
    };
    let x: [T; N] = core::array::from_fn(|_| read(r));
    let y: [T; N] = core::array::from_fn(|_| read(r));
    emit_u64(d, model.squared_error(&x, &y));
    emit_u32(d, u32::from(model.score(&x, &y)));
    let sum = r.u64();
    let count = r.u32();
    let score = QReconstructionError::<T>::score_sum(sum, count);
    emit_u32(d, u32::from(score));
    let [a, b] = [r.u32(), r.u32()].map(f32::from_bits);
    let built = build_reconstruction_error::<T>(
        Quantization::new(a, model.input_zero_point.into()),
        Quantization::new(b, model.output_zero_point.into()),
    );
    emit_u32(d, built.map_or(0, |m| m.multiplier as u32));
    let count = r.u64();
    let total = model.add_squared_error(sum, &x, &y);
    emit_u64(d, total);
    let score = QReconstructionError::<T>::score_total(total, count);
    emit_u32(d, u32::from(score));
}

#[rustfmt::skip]
const CONFIGS: &[Config] = &[
    //                       V   IN OUT
    dense!(QDense,           f32, 12, 5),
    dense!(QDensePerChannel, Q16,  7, 3),
    dense!(QDense,           Q12R, 1, 1),
    dense!(QDensePerChannel, f64, 33, 4),
    //                                    V  H  W  C  F
    pointwise!(QPointwiseConv2DPerChannel, Q8, 3, 4, 6, 5),
    pointwise!(QPointwiseConv2D,          f32, 2, 2, 4, 3),
    //                         V   H  W  C KH KW SH SW  F PT PB PL PR
    conv!(QConv2D,           f32,  6, 7, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1),
    conv!(QConv2DPerChannel, Q12R, 7, 6, 2, 3, 2, 2, 1, 3, 1, 0, 0, 1),
    conv!(QConv2D,           Q16,  4, 4, 1, 2, 2, 1, 1, 2, 0, 0, 0, 0),
    conv!(QConv2DPerChannel, f64,  5, 5, 2, 3, 3, 2, 2, 3, 1, 1, 1, 1),
    //           V  H  W  C KH KW SH SW PT PB PL PR
    depthwise!(f32, 6, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1),
    depthwise!(Q16, 7, 7, 3, 3, 3, 2, 2, 0, 1, 1, 0),
    depthwise!(Q8,  4, 4, 2, 2, 2, 1, 1, 0, 0, 0, 0),
    //          V   H  W  C KH KW SH SW PT PB PL PR
    max_pool!(f32,  6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0),
    max_pool!(Q16,  5, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1),
    avg_pool!(f64,  6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0),
    avg_pool!(Q12R, 5, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1),
    //            V   H  W  C
    global_pool!(f32, 4, 3, 5),
    global_pool!(Q8,  2, 2, 3),
    //       STEP H  W  C KH KW SH SW  F PT PB PL PR
    tta_conv!(  1, 6, 6, 2, 3, 3, 1, 1, 3, 0, 0, 0, 0),
    tta_conv!(  4, 5, 7, 3, 3, 2, 2, 1, 2, 1, 1, 0, 1),
    //            STEP H  W  C KH KW SH SW PT PB PL PR
    tta_depthwise!(  2, 5, 5, 3, 3, 3, 1, 1, 1, 1, 1, 1),
    tta_depthwise!(  3, 4, 4, 2, 2, 2, 2, 2, 0, 0, 0, 0),
    //            STEP H  W  C  F
    tta_pointwise!(  3, 3, 3, 4, 2),
    tta_pointwise!(  1, 1, 2, 8, 5),
    //      F  K
    kmeans::<4, 3>,
    kmeans::<16, 5>,
    trainer::<3, 2>,
    trainer::<8, 4>,
    trainer::<1, 3>,
    diag::<5, 2>,
    diag::<1, 1>,
    //        F  K   W
    gaussian::<3, 2,  6>,
    gaussian::<6, 1, 21>,
    diag_build::<4, 2>,
    gaussian_build::<3, 2,  6>,
    gaussian_build::<5, 1, 15>,
    |r, mode, d| reconstruction::<i8,  9>(r, mode, d, |r| r.i8()),
    |r, mode, d| reconstruction::<i16, 6>(r, mode, d, |r| r.i16()),
];

/// `fuzz_train.cpp`'s digest of `data`.
pub fn input(data: &[u8]) -> u64 {
    let mut d = Digest::new();
    let [selector, rest @ ..] = data else {
        return d.0;
    };
    let config = usize::from(*selector) % CONFIGS.len();
    d.bytes(&(CONFIGS.len() as u32).to_le_bytes());
    d.bytes(&(config as u32).to_le_bytes());
    CONFIGS[config](&mut Reader::new(rest), Mode::Contract, &mut d);

    // Outside the digest: the same bytes without the C++ contract. Only a
    // panic can fail it.
    CONFIGS[config](&mut Reader::new(rest), Mode::Wide, &mut Digest::new());
    d.0
}
