// On-device training (`int8::train`) and the Q arithmetic it adds
// (`QValueRoundUp`, `mul_int`) against tinymind (C++) v23.0's
// `cpp/qtrain.hpp` and `cpp/qformat.hpp`. tests/golden/qtrain/stdout.txt is
// the output of scripts/cpp/qtrain_sweep.cpp (scripts/compare-with-cpp.sh
// rebuilds it and diffs it with the golden); this test draws the same
// inputs from the same generator, runs the Rust passes and prints the same
// lines. Each layer case runs four masked steps (input deltas, again with
// accumulate, biases, then the weights of all, two or one channel) in f64,
// f32, Q16.16 and Q12.20 with rounded products. The "limit" cases run them in
// those two Q formats and in Q8.8 (floored and rounded) on values of any size,
// where sums, products and steps pass the ends of the format; the "overlap"
// cases do it with pools whose windows share inputs, and the "back" cases take
// sums out of the format and back into it.

mod common;

use std::fmt::Write;

use tinymind::int8::train::{
    QTrainScales, TrainValue, add_deltas, mask_clamped_deltas, mask_saturated_deltas,
    mask_saturated_deltas_per_channel,
};
use tinymind::int8::{
    QAvgPool2D, QConv2DPerChannel, QDense, QDensePerChannel, QDepthwiseConv2D, QGlobalAvgPool2D,
    QMaxPool2D, QPointwiseConv2D, Requantizer,
};
use tinymind::{Q8_8, Q16_16, QValue, QValueRoundUp};

const GOLDEN: &str = include_str!("golden/qtrain/stdout.txt");

type Q12R = QValueRoundUp<i32, 20>;
type Q8R = QValueRoundUp<i16, 8>;
type Q28 = QValue<i32, 4>;

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn pick(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }
    fn i8(&mut self) -> i8 {
        (self.pick(256) as i32 - 128) as i8
    }
}

/// The C++ `wideRaw`: an end of the storage, or a value of at most `bits`
/// bits, of either sign.
fn wide_raw(rng: &mut Lcg, storage_bits: u32, bits: u32) -> i32 {
    let largest = (1i64 << (storage_bits - 1)) - 1;
    let kind = rng.pick(16);
    if kind == 0 {
        return largest as i32;
    }
    if kind == 1 {
        return (-largest - 1) as i32;
    }
    let word = rng.next();
    let magnitude = (word >> (32 - 1 - rng.pick(bits))) as i32;
    if kind & 1 != 0 { -magnitude } else { magnitude }
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xCBF2_9CE4_8422_2325)
    }
    fn bytes(&mut self, bits: u64, count: usize) {
        for b in 0..count {
            self.0 = (self.0 ^ ((bits >> (8 * b)) & 0xFF)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
}

/// A delta type as the C++ program converts and prints it.
trait Val: TrainValue {
    const NAME: &'static str;
    const BYTES: usize;
    fn of(x: f64) -> Self;
    fn bits(self) -> u64;
    /// A value of any size, at most `bits_lost` bits short of the storage's
    /// (Q formats only).
    fn wide(_rng: &mut Lcg, _bits_lost: u32) -> Self {
        unreachable!("the limit cases run in Q formats")
    }
}

impl Val for f64 {
    const NAME: &'static str = "f64";
    const BYTES: usize = 8;
    fn of(x: f64) -> Self {
        x
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

impl Val for f32 {
    const NAME: &'static str = "f32";
    const BYTES: usize = 4;
    fn of(x: f64) -> Self {
        x as f32
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

macro_rules! impl_val_q {
    ($q:ty, $s:ty, $name:literal) => {
        impl Val for $q {
            const NAME: &'static str = $name;
            const BYTES: usize = 4;
            fn of(x: f64) -> Self {
                <$q>::from_f64_trunc(x)
            }
            fn bits(self) -> u64 {
                u64::from(i32::from(self.raw()) as u32)
            }
            fn wide(rng: &mut Lcg, bits_lost: u32) -> Self {
                let bits = <$s>::BITS;
                <$q>::from_raw(wide_raw(rng, bits, bits - 1 - bits_lost) as $s)
            }
        }
    };
}

impl_val_q!(Q16_16, i32, "q16.16");
impl_val_q!(Q12R, i32, "q12.20r");
impl_val_q!(Q8_8, i16, "q8.8");
impl_val_q!(Q8R, i16, "q8.8r");
impl_val_q!(Q28, i32, "q28.4");

fn hash_values<V: Val>(v: &[V]) -> u64 {
    let mut f = Fnv::new();
    v.iter().for_each(|x| f.bytes(x.bits(), V::BYTES));
    f.0
}

fn hash_weights(w: &[i8]) -> u64 {
    let mut f = Fnv::new();
    w.iter().for_each(|&x| f.bytes(u64::from(x as u8), 1));
    f.0
}

fn hash_biases(b: &[i32]) -> u64 {
    let mut f = Fnv::new();
    b.iter().for_each(|&x| f.bytes(u64::from(x as u32), 4));
    f.0
}

/// An element type (not an array), so `Flat` has one impl per array.
trait Leaf: Copy {}
impl Leaf for i8 {}
impl<V: Val> Leaf for V {}

/// Nested arrays seen flat.
trait Flat<T: Leaf> {
    fn filled(z: T) -> Self;
    fn flat(&self) -> &[T];
    fn flat_mut(&mut self) -> &mut [T];
}

impl<T: Leaf, const A: usize> Flat<T> for [T; A] {
    fn filled(z: T) -> Self {
        [z; A]
    }
    fn flat(&self) -> &[T] {
        self
    }
    fn flat_mut(&mut self) -> &mut [T] {
        self
    }
}

impl<T: Leaf, const A: usize, const B: usize> Flat<T> for [[T; A]; B] {
    fn filled(z: T) -> Self {
        [[z; A]; B]
    }
    fn flat(&self) -> &[T] {
        self.as_flattened()
    }
    fn flat_mut(&mut self) -> &mut [T] {
        self.as_flattened_mut()
    }
}

impl<T: Leaf, const A: usize, const B: usize, const C: usize> Flat<T> for [[[T; A]; B]; C] {
    fn filled(z: T) -> Self {
        [[[z; A]; B]; C]
    }
    fn flat(&self) -> &[T] {
        self.as_flattened().as_flattened()
    }
    fn flat_mut(&mut self) -> &mut [T] {
        self.as_flattened_mut().as_flattened_mut()
    }
}

impl<T: Leaf, const A: usize, const B: usize, const C: usize, const D: usize> Flat<T>
    for [[[[T; A]; B]; C]; D]
{
    fn filled(z: T) -> Self {
        [[[[z; A]; B]; C]; D]
    }
    fn flat(&self) -> &[T] {
        self.as_flattened().as_flattened().as_flattened()
    }
    fn flat_mut(&mut self) -> &mut [T] {
        self.as_flattened_mut()
            .as_flattened_mut()
            .as_flattened_mut()
    }
}

/// `limit`: values of any size, in half the draws all up to 15 bits shorter.
fn draw_deltas<V: Val>(rng: &mut Lcg, limit: bool, deltas: &mut [V]) {
    let bits_lost = if limit && rng.pick(2) == 0 {
        rng.pick(4 * size_of::<V>() as u32)
    } else {
        0
    };
    for d in deltas {
        *d = if rng.pick(4) == 0 {
            V::of(0.0)
        } else if limit {
            V::wide(rng, bits_lost)
        } else {
            V::of((f64::from(rng.pick(4096)) - 2048.0) / 1024.0)
        };
    }
}

fn draw_output(rng: &mut Lcg, qmin: i8, qmax: i8) -> i8 {
    match rng.pick(4) {
        0 => qmin,
        1 => qmax,
        _ => rng.i8(),
    }
}

fn draw_requantizer(rng: &mut Lcg) -> Requantizer {
    let qmin = (rng.pick(32) as i32 - 128) as i8;
    let qmax = (127 - rng.pick(32) as i32) as i8;
    Requantizer {
        multiplier: 0,
        shift: 0,
        zero_point: 0,
        qmin,
        qmax,
    }
}

fn mask_per_channel<V: Val, const CH: usize>(rng: &mut Lcg, deltas: &mut [[V; CH]]) {
    let rqs: [Requantizer; CH] = core::array::from_fn(|_| draw_requantizer(rng));
    let mut output = vec![[0x55i8; CH]; deltas.len()];
    for pixel in &mut output {
        for (y, rq) in pixel.iter_mut().zip(&rqs) {
            *y = draw_output(rng, rq.qmin, rq.qmax);
        }
    }
    mask_saturated_deltas_per_channel(&output, &rqs, deltas);
}

fn mask_one<V: Val>(rng: &mut Lcg, deltas: &mut [V], per_tensor: bool) {
    let rq = draw_requantizer(rng);
    let output: Vec<i8> = (0..deltas.len())
        .map(|_| draw_output(rng, rq.qmin, rq.qmax))
        .collect();
    if per_tensor {
        mask_saturated_deltas(&output, &rq, deltas);
    } else {
        mask_clamped_deltas(&output, rq.qmin, rq.qmax, deltas);
    }
}

fn step_channels(step: usize, channels: usize) -> Option<Vec<u16>> {
    match step {
        // Out-of-range entries (the count, 65535) are skipped on both sides
        // (tinymind #341), so these steps equal the in-range lists alone.
        1 => Some(vec![(channels - 1) as u16, channels as u16, 0]),
        2 => Some(vec![(channels / 2) as u16, u16::MAX]),
        _ => None,
    }
}

/// The scales, drawn after the input zero point.
struct Scales<V, const CH: usize> {
    input: V,
    inverse_input: V,
    weight: [V; CH],
    inverse_weight: [V; CH],
}

impl<V: Val, const CH: usize> Scales<V, CH> {
    fn draw(rng: &mut Lcg, limit: bool) -> Self {
        let input_scale = 0.002 + 0.00006 * f64::from(rng.pick(1000));
        let mut weight = [V::ZERO; CH];
        let mut inverse_weight = [V::ZERO; CH];
        for (w, i) in weight.iter_mut().zip(&mut inverse_weight) {
            let s = 0.001 + 0.00002 * f64::from(rng.pick(1000));
            *w = V::of(s);
            *i = V::of(1.0 / s);
        }
        let mut input = V::of(input_scale);
        let mut inverse_input = V::of(1.0 / input_scale);
        if limit {
            input = V::wide(rng, 4);
            inverse_input = V::wide(rng, 2);
            for (w, i) in weight.iter_mut().zip(&mut inverse_weight) {
                *w = V::wide(rng, 4);
                *i = V::wide(rng, 2);
            }
        }
        Scales {
            input,
            inverse_input,
            weight,
            inverse_weight,
        }
    }
    fn view(&self) -> QTrainScales<'_, V, CH> {
        QTrainScales {
            input_scale: self.input,
            inverse_input_scale: self.inverse_input,
            weight_scales: &self.weight,
            inverse_weight_scales: &self.inverse_weight,
        }
    }
}

type InputDeltas<'f, V, const CH: usize, Wt, Dt, Idt> =
    &'f dyn Fn(&Wt, &QTrainScales<'_, V, CH>, &Dt, &mut Idt, bool);
type UpdateBiases<'f, V, const CH: usize, Dt> =
    &'f dyn Fn(&mut [i32; CH], &QTrainScales<'_, V, CH>, &Dt, V);
type UpdateWeights<'f, V, const CH: usize, Wt, It, Dt> =
    &'f dyn Fn(&mut Wt, &It, i8, &QTrainScales<'_, V, CH>, &Dt, V, Option<&[u16]>);

/// A layer with parameters, as the C++ `runLayer`. `per_tensor` masks with
/// one requantizer (dense), else one per channel (`Dt` is then pixels of
/// `CH` deltas).
#[allow(clippy::too_many_arguments)]
fn run_layer<
    V: Val,
    const CH: usize,
    Wt: Flat<i8>,
    It: Flat<i8>,
    Dt: Flat<V>,
    Idt: Flat<V> + Clone,
>(
    out: &mut String,
    name: &str,
    (limit, round): (bool, u32),
    seed: u32,
    learning_rate: f64,
    per_tensor: bool,
    input_deltas: InputDeltas<'_, V, CH, Wt, Dt, Idt>,
    update_biases: UpdateBiases<'_, V, CH, Dt>,
    update_weights: UpdateWeights<'_, V, CH, Wt, It, Dt>,
) {
    let mut rng = Lcg(seed + round);
    let zp = rng.i8();
    let scales = Scales::<V, CH>::draw(&mut rng, limit);
    let mut weights = Wt::filled(0);
    for w in weights.flat_mut() {
        *w = (rng.pick(255) as i32 - 127) as i8;
    }
    let mut biases = [0i32; CH];
    for b in &mut biases {
        *b = rng.pick(1 << 21) as i32 - (1 << 20);
    }
    let mut input = It::filled(0);
    for x in input.flat_mut() {
        *x = rng.i8();
    }
    let rate = if limit {
        V::wide(&mut rng, 1)
    } else {
        V::of(learning_rate)
    };
    let mut deltas = Dt::filled(V::ZERO);
    let mut once = Idt::filled(V::of(99.0));
    for step in 0..if limit { 3 } else { 4 } {
        draw_deltas(&mut rng, limit, deltas.flat_mut());
        if per_tensor {
            mask_one(&mut rng, deltas.flat_mut(), true);
        } else {
            // as_chunks_mut needs Rust 1.88; the tests also run on the MSRV.
            let mut pixels: Vec<[V; CH]> = deltas
                .flat()
                .chunks_exact(CH)
                .map(|p| p.try_into().unwrap())
                .collect();
            mask_per_channel(&mut rng, &mut pixels);
            deltas.flat_mut().copy_from_slice(pixels.as_flattened());
        }
        input_deltas(&weights, &scales.view(), &deltas, &mut once, false);
        let mut twice = once.clone();
        input_deltas(&weights, &scales.view(), &deltas, &mut twice, true);
        update_biases(&mut biases, &scales.view(), &deltas, rate);
        let channels = step_channels(step, CH);
        update_weights(
            &mut weights,
            &input,
            zp,
            &scales.view(),
            &deltas,
            rate,
            channels.as_deref(),
        );
        let (o, t) = (once.flat(), twice.flat());
        writeln!(
            out,
            "{name} {} t={step} in={:016x} in2={:016x} b={:016x} w={:016x} d0={:x} d1={:x} dn={:x} b0={} bn={}",
            V::NAME,
            hash_values(o),
            hash_values(t),
            hash_biases(&biases),
            hash_weights(weights.flat()),
            o[0].bits(),
            o[1].bits(),
            o[o.len() - 1].bits(),
            biases[0],
            biases[CH - 1],
        )
        .unwrap();
    }
}

fn print_pool<V: Val>(out: &mut String, name: &str, step: usize, once: &[V], twice: &[V]) {
    writeln!(
        out,
        "{name} {} t={step} in={:016x} in2={:016x} d0={:x} dn={:x}",
        V::NAME,
        hash_values(once),
        hash_values(twice),
        once[0].bits(),
        once[once.len() - 1].bits(),
    )
    .unwrap();
}

/// tinymind (C++) `detail::poolWindow`.
fn pool_window(o: usize, s: usize, p: usize, k: usize, n: usize) -> (usize, usize) {
    let start = o * s;
    (
        start.saturating_sub(p),
        (start + k).saturating_sub(p).min(n),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_max_pool<
    V: Val,
    const H: usize,
    const W: usize,
    const C: usize,
    const OH: usize,
    const OW: usize,
    const KH: usize,
    const KW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
>(
    out: &mut String,
    name: &str,
    (limit, round): (bool, u32),
    seed: u32,
) {
    let mut rng = Lcg(seed + round);
    let mut input = [[[0i8; C]; W]; H];
    for x in input.flat_mut() {
        *x = (rng.pick(8) as i32 - 4) as i8;
    }
    let mut output = [[[0x55i8; C]; OW]; OH];
    for (oh, row) in output.iter_mut().enumerate() {
        let (ih0, ih1) = pool_window(oh, SH, PT, KH, H);
        for (ow, pixel) in row.iter_mut().enumerate() {
            let (iw0, iw1) = pool_window(ow, SW, PL, KW, W);
            for (c, y) in pixel.iter_mut().enumerate() {
                let mut m = -128i8;
                for r in &input[ih0..ih1] {
                    for x in &r[iw0..iw1] {
                        m = m.max(x[c]);
                    }
                }
                *y = m;
            }
        }
    }
    let mut deltas = [[[V::ZERO; C]; OW]; OH];
    let mut once = [[[V::of(99.0); C]; W]; H];
    for step in 0..4 {
        draw_deltas(&mut rng, limit, deltas.flat_mut());
        QMaxPool2D::<KH, KW, SH, SW, PT, PB, PL, PR>::input_deltas(
            &input, &output, &deltas, &mut once, false,
        );
        let mut twice = once;
        QMaxPool2D::<KH, KW, SH, SW, PT, PB, PL, PR>::input_deltas(
            &input, &output, &deltas, &mut twice, true,
        );
        print_pool(out, name, step, once.flat(), twice.flat());
    }
}

/// An average pool's input-delta pass over flat output deltas.
type AvgPool<'f, V, const H: usize, const W: usize, const C: usize, const O: usize> =
    &'f dyn Fn(&[V; O], &mut [[[V; C]; W]; H], bool);

fn run_avg_pool<V: Val, const H: usize, const W: usize, const C: usize, const O: usize>(
    out: &mut String,
    name: &str,
    (limit, round): (bool, u32),
    seed: u32,
    pool: AvgPool<'_, V, H, W, C, O>,
) {
    let mut rng = Lcg(seed + round);
    let mut deltas = [V::ZERO; O];
    let mut once = [[[V::of(99.0); C]; W]; H];
    for step in 0..4 {
        draw_deltas(&mut rng, limit, &mut deltas);
        mask_one(&mut rng, &mut deltas, false);
        pool(&deltas, &mut once, false);
        let mut twice = once;
        pool(&deltas, &mut twice, true);
        print_pool(out, name, step, once.flat(), twice.flat());
    }
}

/// Views `O` flat deltas as `[[[V; C]; OW]; OH]`.
fn shaped<V: Val, const C: usize, const OW: usize, const OH: usize, const O: usize>(
    flat: &[V; O],
) -> [[[V; C]; OW]; OH] {
    let mut shaped = [[[flat[0]; C]; OW]; OH];
    shaped.flat_mut().copy_from_slice(flat);
    shaped
}

fn run_layers<V: Val>(out: &mut String, round: (bool, u32)) {
    run_layer::<V, 5, [[i8; 12]; 5], [i8; 12], [V; 5], [V; 12]>(
        out,
        "dense12x5",
        round,
        0x7124_A001,
        0.01,
        true,
        &|w, s, d, i, a| QDense::<12, 5>::input_deltas(w, s, d, i, a),
        &|b, s, d, r| QDense::<12, 5>::update_biases(b, s, d, r),
        &|w, x, zp, s, d, r, c| QDense::<12, 5>::update_weights(w, x, zp, s, d, r, c),
    );
    run_layer::<V, 3, [[i8; 7]; 3], [i8; 7], [V; 3], [V; 7]>(
        out,
        "dense7x3_big",
        round,
        0x7124_A002,
        4.0,
        true,
        &|w, s, d, i, a| QDensePerChannel::<7, 3>::input_deltas(w, s, d, i, a),
        &|b, s, d, r| QDensePerChannel::<7, 3>::update_biases(b, s, d, r),
        &|w, x, zp, s, d, r, c| QDensePerChannel::<7, 3>::update_weights(w, x, zp, s, d, r, c),
    );
    // Pointwise through its own type here; the 1x1 convolution form is
    // checked against it in pointwise_equals_1x1_convolution.
    run_layer::<V, 5, [[i8; 6]; 5], [[[i8; 6]; 4]; 3], [[[V; 5]; 4]; 3], [[[V; 6]; 4]; 3]>(
        out,
        "pw3x4x6x5",
        round,
        0x7124_A003,
        0.01,
        false,
        &|w, s, d, i, a| QPointwiseConv2D::<6, 5>::input_deltas(w, s, d, i, a),
        &|b, s, d, r| QPointwiseConv2D::<6, 5>::update_biases(b, s, d, r),
        &|w, x, zp, s, d, r, c| QPointwiseConv2D::<6, 5>::update_weights(w, x, zp, s, d, r, c),
    );
    type Conv1 = QConv2DPerChannel<'static, 3, 3, 3, 4, 1, 1, 1, 1, 1, 1>;
    run_layer::<V, 4, [[[[i8; 3]; 3]; 3]; 4], [[[i8; 3]; 7]; 6], [[[V; 4]; 7]; 6], [[[V; 3]; 7]; 6]>(
        out,
        "conv6x7x3_k3p1",
        round,
        0x7124_A004,
        0.01,
        false,
        &|w, s, d, i, a| Conv1::input_deltas(w, s, d, i, a),
        &|b, s, d, r| Conv1::update_biases(b, s, d, r),
        &|w, x, zp, s, d, r, c| Conv1::update_weights(w, x, zp, s, d, r, c),
    );
    type Conv2 = tinymind::int8::QConv2D<'static, 2, 3, 2, 3, 2, 1, 1, 0, 0, 1>;
    run_layer::<V, 3, [[[[i8; 2]; 2]; 3]; 3], [[[i8; 2]; 6]; 7], [[[V; 3]; 6]; 3], [[[V; 2]; 6]; 7]>(
        out,
        "conv7x6x2_k3x2s2x1",
        round,
        0x7124_A005,
        0.02,
        false,
        &|w, s, d, i, a| Conv2::input_deltas(w, s, d, i, a),
        &|b, s, d, r| Conv2::update_biases(b, s, d, r),
        &|w, x, zp, s, d, r, c| Conv2::update_weights(w, x, zp, s, d, r, c),
    );
    type Dw1 = QDepthwiseConv2D<'static, 4, 3, 3, 1, 1, 1, 1, 1, 1>;
    run_layer::<V, 4, [[[i8; 3]; 3]; 4], [[[i8; 4]; 5]; 6], [[[V; 4]; 5]; 6], [[[V; 4]; 5]; 6]>(
        out,
        "dw6x5x4_k3p1",
        round,
        0x7124_A006,
        0.01,
        false,
        &|w, s, d, i, a| Dw1::input_deltas(w, s, d, i, a),
        &|b, s, d, r| Dw1::update_biases(b, s, d, r),
        &|w, x, zp, s, d, r, c| Dw1::update_weights(w, x, zp, s, d, r, c),
    );
    type Dw2 = QDepthwiseConv2D<'static, 3, 3, 3, 2, 2, 0, 1, 1, 0>;
    run_layer::<V, 3, [[[i8; 3]; 3]; 3], [[[i8; 3]; 7]; 7], [[[V; 3]; 3]; 3], [[[V; 3]; 7]; 7]>(
        out,
        "dw7x7x3_k3s2",
        round,
        0x7124_A007,
        2.0,
        false,
        &|w, s, d, i, a| Dw2::input_deltas(w, s, d, i, a),
        &|b, s, d, r| Dw2::update_biases(b, s, d, r),
        &|w, x, zp, s, d, r, c| Dw2::update_weights(w, x, zp, s, d, r, c),
    );
    run_max_pool::<V, 6, 6, 3, 3, 3, 2, 2, 2, 2, 0, 0, 0, 0>(
        out,
        "max6x6x3_k2",
        round,
        0x7124_A008,
    );
    run_max_pool::<V, 5, 5, 2, 3, 3, 3, 3, 2, 2, 1, 1, 1, 1>(
        out,
        "max5x5x2_k3s2p1",
        round,
        0x7124_A009,
    );
    run_avg_pool::<V, 6, 6, 3, 27>(out, "avg6x6x3_k2", round, 0x7124_A00A, &|d, i, a| {
        QAvgPool2D::<2, 2>::input_deltas(&shaped::<V, 3, 3, 3, 27>(d), i, a)
    });
    run_avg_pool::<V, 5, 5, 2, 18>(out, "avg5x5x2_k3s2p1", round, 0x7124_A00B, &|d, i, a| {
        QAvgPool2D::<3, 3, 2, 2, 1, 1, 1, 1>::input_deltas(&shaped::<V, 2, 3, 3, 18>(d), i, a)
    });
    run_avg_pool::<V, 4, 3, 5, 5>(out, "gap4x3x5", round, 0x7124_A00C, &|d, i, a| {
        QGlobalAvgPool2D::input_deltas(d, i, a)
    });
}

/// The C++ `runEdge`: every weight 127, every weight scale 1 and one delta for
/// all outputs, as large as an input read by `share` taps could take: with
/// more taps the sum passes the end of the format. Then a step on weights of 0
/// from deltas as large as `share` output pixels could take, every input 255
/// above the zero point; the scales turn the largest step into 64.
macro_rules! run_edge {
    ($out:expr, $name:literal, $v:ty, $layer:ty, $channels:literal, $w:expr, $x:expr, $id:expr, $d:expr) => {{
        type V = $v;
        let largest = i64::from(V::from_f64_trunc(1e9).raw());
        let raw = |r: i64| V::from_raw(r.try_into().unwrap());
        let scales = QTrainScales {
            input_scale: V::ONE,
            inverse_input_scale: V::ONE,
            weight_scales: &[V::ONE; $channels],
            inverse_weight_scales: &[raw(128); $channels],
        };
        for share in 1..=6 {
            let d = $d(raw(largest / 128 / share - 1));
            let mut once = $id(V::ZERO);
            <$layer>::input_deltas(&$w(127i8), &scales, &d, &mut once, false);
            let mut twice = once;
            <$layer>::input_deltas(&$w(127i8), &scales, &d, &mut twice, true);
            let d = $d(raw(largest / 255 / share));
            let mut weights = $w(0i8);
            <$layer>::update_weights(&mut weights, &$x(127i8), -128, &scales, &d, V::ONE, None);
            let (o, t) = (Flat::<V>::flat(&once), Flat::<V>::flat(&twice));
            writeln!(
                $out,
                "edge {} {} share={share} in={:016x} in2={:016x} mid={} mid2={} w={:016x} w0={}",
                $name,
                V::NAME,
                hash_values(o),
                hash_values(t),
                o[o.len() / 2].raw(),
                t[t.len() / 2].raw(),
                hash_weights(weights.flat()),
                weights.flat()[0],
            )
            .unwrap();
        }
    }};
}

macro_rules! run_edges {
    ($out:expr, $v:ty) => {{
        run_edge!(
            $out,
            "pw1x2x2x3",
            $v,
            QPointwiseConv2D<'_, 2, 3>,
            3,
            |w| [[w; 2]; 3],
            |x| [[[x; 2]; 2]; 1],
            |v| [[[v; 2]; 2]; 1],
            |d| [[[d; 3]; 2]; 1]
        );
        run_edge!(
            $out,
            "conv3x3x2_k2",
            $v,
            QConv2DPerChannel<'_, 2, 2, 2, 3>,
            3,
            |w| [[[[w; 2]; 2]; 2]; 3],
            |x| [[[x; 2]; 3]; 3],
            |v| [[[v; 2]; 3]; 3],
            |d| [[[d; 3]; 2]; 2]
        );
        run_edge!(
            $out,
            "dw3x3x2_k2",
            $v,
            QDepthwiseConv2D<'_, 2, 2, 2>,
            2,
            |w| [[[w; 2]; 2]; 2],
            |x| [[[x; 2]; 3]; 3],
            |v| [[[v; 2]; 3]; 3],
            |d| [[[d; 2]; 2]; 2]
        );
        // One tap per window: each input takes its whole delta, twice.
        run_avg_pool::<$v, 3, 3, 2, 18>($out, "avg3x3x2_k1", (true, 0), 0x7124_A00D, &|d, i, a| {
            QAvgPool2D::<1, 1>::input_deltas(&shaped::<$v, 2, 3, 3, 18>(d), i, a)
        });
    }};
}

/// Pools whose windows share inputs, as the C++ `runOverlaps`.
fn run_overlaps<V: Val>(out: &mut String, round: u32) {
    let round = (true, round);
    run_max_pool::<V, 4, 5, 2, 3, 4, 2, 2, 1, 1, 0, 0, 0, 0>(
        out,
        "max4x5x2_k2s1",
        round,
        0x7124_A00E,
    );
    run_max_pool::<V, 6, 7, 2, 3, 2, 3, 4, 2, 3, 1, 1, 1, 1>(
        out,
        "max6x7x2_k3x4s2x3p1",
        round,
        0x7124_A00F,
    );
    run_avg_pool::<V, 4, 5, 2, 24>(out, "avg4x5x2_k2s1", round, 0x7124_A010, &|d, i, a| {
        QAvgPool2D::<2, 2, 1, 1>::input_deltas(&shaped::<V, 2, 4, 3, 24>(d), i, a)
    });
    run_avg_pool::<V, 6, 7, 2, 12>(
        out,
        "avg6x7x2_k3x4s2x3p1",
        round,
        0x7124_A011,
        &|d, i, a| {
            QAvgPool2D::<3, 4, 2, 3, 1, 1, 1, 1>::input_deltas(&shaped::<V, 2, 2, 3, 12>(d), i, a)
        },
    );
    run_avg_pool::<V, 1, 5, 1, 3>(out, "avg1x5x1_k1x3s1", round, 0x7124_A012, &|d, i, a| {
        QAvgPool2D::<1, 3, 1, 1>::input_deltas(&shaped::<V, 1, 3, 1, 3>(d), i, a)
    });
}

/// One input under three taps whose deltas take the sum out of the format and
/// back, as the C++ `runBacks`: written, then added to the largest value.
macro_rules! run_backs {
    ($out:expr, $v:ty) => {{
        type V = $v;
        let raw = |r: i64| V::from_raw(r.try_into().unwrap());
        let largest = i64::from(V::from_f64_trunc(1e30).raw());
        let (smallest, one) = (-largest - 1, i64::from(V::ONE.raw()));
        let large = largest / 4 * 3;
        let (back, ends) = ([large, large, -large], [smallest, smallest / 2, 1]);
        let bounded = [smallest, smallest / 11, 1];
        let (same, mixed) = ([1i8, 1, 1], [1i8, -1, 1]);
        let mut show = |name: &str, once: &[V], twice: &[V]| {
            write!($out, "back {name} {}", V::NAME).unwrap();
            once.iter()
                .for_each(|v| write!($out, " {}", v.raw()).unwrap());
            write!($out, " +").unwrap();
            twice
                .iter()
                .for_each(|v| write!($out, " {}", v.raw()).unwrap());
            writeln!($out).unwrap();
        };
        for (name, d, scale, w) in [
            ("dense", back, one, same),
            ("dense_scaled", back, 2 * one, mixed),
            ("dense_ends", ends, smallest, mixed),
            ("dense_extremes", ends, smallest, [-128, 127, 127]),
            ("dense_bounded", bounded, smallest, mixed),
        ] {
            let s = [raw(scale); 3];
            let scales = QTrainScales {
                input_scale: s[0],
                inverse_input_scale: s[0],
                weight_scales: &s,
                inverse_weight_scales: &s,
            };
            let (w, d) = (w.map(|w| [w]), d.map(raw));
            let (mut once, mut twice) = ([V::ZERO], [raw(largest)]);
            QDense::<1, 3>::input_deltas(&w, &scales, &d, &mut once, false);
            QDense::<1, 3>::input_deltas(&w, &scales, &d, &mut twice, true);
            show(name, &once, &twice);
        }
        for (depthwise, name, d, scale, w) in [
            (false, "conv", back, one, same),
            (false, "conv_ends", ends, smallest, mixed),
            (false, "conv_bounded", bounded, smallest, mixed),
            (true, "dw", back, one, same),
            (true, "dw_ends", ends, smallest, mixed),
            (true, "dw_bounded", bounded, smallest, mixed),
        ] {
            let s = [raw(scale)];
            let scales = QTrainScales {
                input_scale: s[0],
                inverse_input_scale: s[0],
                weight_scales: &s,
                inverse_weight_scales: &s,
            };
            let d = [d.map(|d| [raw(d)])];
            let (mut once, mut twice) = ([[[V::ZERO]; 5]], [[[raw(largest)]; 5]]);
            if depthwise {
                type Dw = QDepthwiseConv2D<'static, 1, 1, 3>;
                Dw::input_deltas(&[[w]], &scales, &d, &mut once, false);
                Dw::input_deltas(&[[w]], &scales, &d, &mut twice, true);
            } else {
                type Conv = QConv2DPerChannel<'static, 1, 1, 3, 1>;
                let w = [[w.map(|w| [w])]];
                Conv::input_deltas(&w, &scales, &d, &mut once, false);
                Conv::input_deltas(&w, &scales, &d, &mut twice, true);
            }
            show(name, once.flat(), twice.flat());
        }
        let (input, output) = ([[[0i8], [0], [5], [0], [0]]], [[[5i8]; 3]]);
        for size in [largest / 100, largest / 10 * 3, largest / 5 * 3, large] {
            let d = [[size, size, -size].map(|d| [raw(d)])];
            for half in 1..=2 {
                let start = [[[raw(largest / half)]; 5]];
                let (mut once, mut twice) = ([[[V::ZERO]; 5]], start);
                QMaxPool2D::<1, 3, 1, 1>::input_deltas(&input, &output, &d, &mut once, false);
                QMaxPool2D::<1, 3, 1, 1>::input_deltas(&input, &output, &d, &mut twice, true);
                show("max", once.flat(), twice.flat());
                twice = start;
                QAvgPool2D::<1, 3, 1, 1>::input_deltas(&d, &mut once, false);
                QAvgPool2D::<1, 3, 1, 1>::input_deltas(&d, &mut twice, true);
                show("avg", once.flat(), twice.flat());
            }
        }
    }};
}

/// Adding deltas to deltas (`add_deltas`, C++ `qAddDeltas`).
fn run_add_deltas<V: Val>(out: &mut String, limit: bool, seed: u32) {
    let mut rng = Lcg(seed);
    let mut deltas = [V::ZERO; 64];
    let mut sum = [V::ZERO; 64];
    draw_deltas(&mut rng, limit, &mut sum);
    for step in 0..4 {
        draw_deltas(&mut rng, limit, &mut deltas);
        add_deltas(&deltas, &mut sum);
        writeln!(
            out,
            "add_deltas {} t={step} sum={:016x} s0={:x} sn={:x}",
            V::NAME,
            hash_values(&sum),
            sum[0].bits(),
            sum[63].bits(),
        )
        .unwrap();
    }
}

macro_rules! run_multiply {
    ($out:expr, $name:literal, $seed:expr, $q:ty, $raw:ty, $frac:expr) => {{
        let bits = <$raw>::BITS;
        let lo = -(1i64 << (bits - 1));
        let hi = (1i64 << (bits - 1)) - 1;
        let half = 1i64 << ($frac - 1);
        let mut values = vec![
            lo,
            lo + 1,
            -half - 1,
            -half,
            -3,
            -1,
            0,
            1,
            3,
            half,
            half + 1,
            hi - 1,
            hi,
        ];
        let mut rng = Lcg($seed);
        for _ in 0..200 {
            values.push(i64::from(rng.next() as $raw));
        }
        let mut product = Fnv::new();
        let mut integer = Fnv::new();
        write!($out, "{} mul", $name).unwrap();
        let mut shown = 0;
        for &a in &values {
            for &b in &values {
                let p = <$q>::from_raw(a as $raw) * <$q>::from_raw(b as $raw);
                let raw = i32::from(p.raw()) as u32;
                product.bytes(u64::from(raw), 4);
                if shown < 8 && a != 0 && b != 0 && (a & 1) != 0 {
                    write!($out, " {}", raw as i32).unwrap();
                    shown += 1;
                }
            }
            for n in [0, 1, -1, 3, -7, 1000, -32768, i32::MAX, i32::MIN] {
                let p = <$q>::from_raw(a as $raw).mul_int(n);
                integer.bytes(u64::from(i32::from(p.raw()) as u32), 4);
            }
        }
        writeln!($out, " hash={:016x} int={:016x}", product.0, integer.0).unwrap();
    }};
}

/// A bias step of `-x`, with every scale 1: `x` rounded to the nearest
/// integer, as the C++ `runRounding`.
macro_rules! run_rounding {
    ($out:expr, $v:ty) => {{
        let rounded_step = |x: $v| {
            let scales = QTrainScales {
                input_scale: 1.0,
                inverse_input_scale: 1.0,
                weight_scales: &[1.0; 1],
                inverse_weight_scales: &[1.0; 1],
            };
            let mut bias = [0];
            QDense::<1, 1>::update_biases::<$v>(&mut bias, &scales, &[-x], 1.0);
            bias[0]
        };
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for whole in (0..1 << 24).step_by(4093) {
            let half = whole as $v + 0.5;
            let below = <$v>::from_bits(half.to_bits() - 1);
            let above = <$v>::from_bits(half.to_bits() + 1);
            for sign in [1.0, -1.0] {
                for x in [whole as $v, half, below, above] {
                    for byte in rounded_step(sign * x).to_le_bytes() {
                        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                    }
                }
            }
        }
        write!($out, "rounding {} hash={hash:016x} edges", <$v>::NAME).unwrap();
        let below_half = <$v>::from_bits((0.5 as $v).to_bits() - 1);
        for x in [
            below_half,
            0.5,
            1.5,
            8_388_607.0,
            8_388_609.0,
            16_777_215.0,
            1e20,
            <$v>::INFINITY,
            <$v>::NAN,
        ] {
            write!($out, " {} {}", rounded_step(x), rounded_step(-x)).unwrap();
        }
        writeln!($out).unwrap();
    }};
}

fn sweep() -> String {
    let mut out = String::new();
    run_multiply!(out, "q12.20r", 0x5EED_0101, QValueRoundUp<i32, 20>, i32, 20);
    run_multiply!(out, "q16.16r", 0x5EED_0102, QValueRoundUp<i32, 16>, i32, 16);
    run_multiply!(out, "q8.8r", 0x5EED_0103, QValueRoundUp<i16, 8>, i16, 8);
    run_multiply!(out, "q1.15r", 0x5EED_0104, QValueRoundUp<i16, 15>, i16, 15);
    run_multiply!(out, "q16.16", 0x5EED_0105, QValue<i32, 16>, i32, 16);
    run_multiply!(out, "q8.8", 0x5EED_0106, QValue<i16, 8>, i16, 8);
    run_layers::<f64>(&mut out, (false, 0));
    run_layers::<f32>(&mut out, (false, 0));
    run_layers::<Q16_16>(&mut out, (false, 0));
    run_layers::<Q12R>(&mut out, (false, 0));

    run_add_deltas::<f64>(&mut out, false, 0x7124_B001);
    run_add_deltas::<f32>(&mut out, false, 0x7124_B002);
    out.push_str("limit\n");
    for round in 0..3 {
        run_layers::<Q16_16>(&mut out, (true, 0x1000 * (4 * round + 1)));
        run_layers::<Q12R>(&mut out, (true, 0x1000 * (4 * round + 2)));
        run_layers::<Q8_8>(&mut out, (true, 0x1000 * (4 * round + 3)));
        run_layers::<Q8R>(&mut out, (true, 0x1000 * (4 * round + 4)));
    }
    run_add_deltas::<Q16_16>(&mut out, true, 0x7124_B003);
    run_add_deltas::<Q12R>(&mut out, true, 0x7124_B004);
    run_add_deltas::<Q8_8>(&mut out, true, 0x7124_B005);
    run_add_deltas::<Q8R>(&mut out, true, 0x7124_B006);
    run_edges!(&mut out, Q16_16);
    run_edges!(&mut out, Q12R);
    run_edges!(&mut out, Q8_8);
    run_edges!(&mut out, Q8R);
    out.push_str("overlap\n");
    for round in 0..3 {
        run_overlaps::<Q16_16>(&mut out, 0x1000 * (4 * round + 1));
        run_overlaps::<Q12R>(&mut out, 0x1000 * (4 * round + 2));
        run_overlaps::<Q8_8>(&mut out, 0x1000 * (4 * round + 3));
        run_overlaps::<Q8R>(&mut out, 0x1000 * (4 * round + 4));
    }
    run_backs!(&mut out, Q16_16);
    run_backs!(&mut out, Q12R);
    run_backs!(&mut out, Q8_8);
    run_backs!(&mut out, Q8R);
    run_backs!(&mut out, Q28);
    run_rounding!(&mut out, f64);
    run_rounding!(&mut out, f32);
    out
}

#[test]
fn training_matches_cpp() {
    common::assert_same("qtrain stdout.txt", sweep().as_bytes(), GOLDEN.as_bytes());
}

/// A pointwise layer and the 1x1 convolution of the same weights train
/// identically (the C++ uses QPointwiseBackward for both forms).
#[test]
fn pointwise_equals_1x1_convolution() {
    fn check<V: Val>() {
        let mut rng = Lcg(0xC0DE_0001);
        let scales = Scales::<V, 5>::draw(&mut rng, false);
        let mut flat = [[0i8; 6]; 5];
        for w in flat.flat_mut() {
            *w = rng.i8().max(-127);
        }
        let mut conv: [[[[i8; 6]; 1]; 1]; 5] = core::array::from_fn(|f| [[flat[f]]]);
        let mut input = [[[0i8; 6]; 4]; 3];
        for x in input.flat_mut() {
            *x = rng.i8();
        }
        let mut deltas = [[[V::ZERO; 5]; 4]; 3];
        draw_deltas(&mut rng, false, deltas.flat_mut());
        let (mut a, mut b) = ([[[V::ZERO; 6]; 4]; 3], [[[V::ZERO; 6]; 4]; 3]);
        type Pw = QPointwiseConv2D<'static, 6, 5>;
        type Conv = QConv2DPerChannel<'static, 6, 1, 1, 5>;
        Pw::input_deltas(&flat, &scales.view(), &deltas, &mut a, false);
        Conv::input_deltas(&conv, &scales.view(), &deltas, &mut b, false);
        assert_eq!(hash_values(a.flat()), hash_values(b.flat()));
        let rate = V::of(0.5);
        Pw::update_weights(&mut flat, &input, 3, &scales.view(), &deltas, rate, None);
        Conv::update_weights(&mut conv, &input, 3, &scales.view(), &deltas, rate, None);
        assert_eq!(flat.flat(), conv.flat());
        assert_ne!(flat.flat(), [[0i8; 6]; 5].flat());
    }
    check::<f64>();
    check::<f32>();
    check::<Q16_16>();
    check::<Q12R>();
}
