// tinymind (C++)'s standalone int8 batch norm, its builders and the bridges
// between the int8 affine grid and the Q formats. tests/golden/bridge/stdout.txt
// is the output of scripts/cpp/bridge_sweep.cpp, which draws the same inputs
// from the same generator, in the same order; scripts/compare-with-cpp.sh
// rebuilds it and checks the golden is current. See that program for what
// the cases cover.

#![cfg(feature = "std")]

use std::fmt::Write as _;

use tinymind::int8::bridge::{
    AffineToQValueIntParams, QValueToAffineIntParams, affine_dequantize, affine_dequantize_buffer,
    affine_quantize, affine_quantize_buffer, affine_to_qvalue, affine_to_qvalue_buffer,
    affine_to_qvalue_int, affine_to_qvalue_int_buffer, float_to_qvalue, float_to_qvalue_buffer,
    qvalue_to_affine, qvalue_to_affine_buffer, qvalue_to_affine_int, qvalue_to_affine_int_buffer,
    qvalue_to_float, qvalue_to_float_buffer,
};
use tinymind::int8::calibration::{
    build_affine_to_qvalue_int_params, build_batch_norm_params, build_qvalue_to_affine_int_params,
    fold_batch_norm,
};
use tinymind::int8::{QBatchNorm1D, QBatchNorm2D, QBatchNormChannelParams, Quantization};
use tinymind::{Q8_8, Q16_16, QFormat, QValue, QValueRoundUp, Saturating};

/// The state, and the C++ `gLimit`: whether to draw the "limit" cases.
struct Rng(u32, bool);

impl Rng {
    /// The C++ `nearEnd`: within 2^0 to 2^(bits - 1) of an end of `i32`.
    fn near_end(&mut self, bits: u32) -> i32 {
        let high = self.draw(2) != 0;
        let below = self.draw(bits);
        let within = self.draw(1 << below) as i32;
        if high {
            i32::MAX - within
        } else {
            i32::MIN + within
        }
    }
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn draw(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
    fn real(&mut self, n: i32) -> f32 {
        self.range(-n, n) as f32 / 1000.0
    }
    fn scale(&mut self) -> f32 {
        self.range(1, 200_000) as f32 / 100_000.0
    }
    fn shifted_range(&mut self, lo: i32, hi: i32, max_shift: i32) -> i32 {
        let v = self.range(lo, hi);
        let k = self.range(0, max_shift);
        v >> k
    }
    fn scale_over(&mut self, n: i32) -> f32 {
        let s = self.scale();
        let d = self.range(1, n);
        s / d as f32
    }
    fn random_word(&mut self) -> i32 {
        let w = self.next() as i32;
        let k = self.range(0, 31);
        w >> k
    }
    /// A Q0.31 multiplier in [2^30, 2^31 - 1] with a random sign.
    fn multiplier(&mut self) -> i32 {
        let m = if self.1 && self.draw(4) == 0 {
            i32::MAX // its rescale reaches the end of `i32` by itself
        } else {
            self.range(1 << 30, 0x7FFF_FFFF)
        };
        if self.draw(2) == 0 { m } else { -m }
    }
}

/// FNV-1a over 32-bit words.
struct Hash(u64);

impl Hash {
    fn new() -> Self {
        Hash(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, v: u32) {
        for i in 0..4 {
            self.0 ^= u64::from((v >> (8 * i)) & 0xFF);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn add_i(&mut self, v: i32) {
        self.add(v as u32);
    }
}

/// The formats under test, with the raw view the sweep needs.
trait Format: QFormat {
    const LO: i32;
    const HI: i32;
    const FRAC_BITS: u32;
    fn word(self) -> i32;
    /// From a raw word, narrowed as the C++ `static_cast<Raw>`.
    fn new(raw: i32) -> Self;
}

macro_rules! impl_format {
    ($t:ty, $s:ty, $frac:expr, |$v:ident| $get:expr, |$r:ident| $make:expr) => {
        impl Format for $t {
            const LO: i32 = <$s>::MIN as i32;
            const HI: i32 = <$s>::MAX as i32;
            const FRAC_BITS: u32 = $frac;
            fn word($v) -> i32 {
                i32::from($get)
            }
            fn new($r: i32) -> Self {
                $make
            }
        }
    };
}

impl_format!(Q8_8, i16, 8, |self| self.raw(), |r| Q8_8::from_raw(
    r as i16
));
impl_format!(Q16_16, i32, 16, |self| self.raw(), |r| Q16_16::from_raw(r));
impl_format!(QValue<i16, 15>, i16, 15, |self| self.raw(), |r| QValue::<i16, 15>::from_raw(r as i16));
impl_format!(QValue<i32, 8>, i32, 8, |self| self.raw(), |r| QValue::<i32, 8>::from_raw(r));
impl_format!(QValueRoundUp<i16, 8>, i16, 8, |self| self.raw(), |r| QValueRoundUp::<i16, 8>::from_raw(r as i16));
impl_format!(Saturating<Q16_16>, i32, 16, |self| self.0.raw(), |r| {
    Saturating(Q16_16::from_raw(r))
});

struct Channels<const C: usize> {
    params: [QBatchNormChannelParams; C],
    zp_in: i8,
    zp_out: i8,
    qmin: i8,
    qmax: i8,
}

fn channel_params<const C: usize>(rng: &mut Rng, trial: i32) -> Channels<C> {
    let zp_in = rng.range(-128, 127) as i8;
    let mut zp_out = rng.range(-128, 127) as i8;
    let (mut qmin, mut qmax) = (-128i8, 127i8);
    let mut params = [QBatchNormChannelParams::default(); C];
    if trial == 0 {
        let (mut gamma, mut beta, mut mean, mut variance) =
            ([0f32; C], [0f32; C], [0f32; C], [0f32; C]);
        for c in 0..C {
            gamma[c] = rng.real(1500);
            beta[c] = rng.real(200);
            mean[c] = rng.real(200);
            variance[c] = rng.range(500, 4000) as f32 / 1000.0;
        }
        let eps = rng.range(1, 1000) as f32 / 100_000.0;
        let out_scale = rng.range(1000, 10000) as f32 / 100_000.0;
        let in_scale = out_scale * rng.range(10, 60) as f32 / 100.0;
        params = build_batch_norm_params(&gamma, &beta, &mean, &variance, eps, in_scale, out_scale)
            .unwrap();
        return Channels {
            params,
            zp_in,
            zp_out,
            qmin,
            qmax,
        };
    }
    for p in &mut params {
        p.multiplier = rng.multiplier();
        if rng.1 {
            p.shift = rng.range(-31, 3);
            p.bias_addend = if rng.draw(4) != 0 {
                rng.near_end(24)
            } else {
                rng.range(-60, 60)
            };
        } else if trial == 3 {
            p.shift = -31;
            p.bias_addend = 0;
        } else if rng.draw(4) == 0 {
            p.shift = rng.range(-15, 31);
            p.bias_addend = rng.shifted_range(-(1 << 29), 1 << 29, 29);
        } else {
            p.shift = rng.range(-1, 3);
            p.bias_addend = rng.range(-60, 60);
        }
    }
    if trial == 2 {
        qmin = rng.range(-128, 127) as i8;
        qmax = rng.range(-128, 127) as i8;
    }
    if trial == 3 && !rng.1 {
        zp_out = 0;
    }
    Channels {
        params,
        zp_in,
        zp_out,
        qmin,
        qmax,
    }
}

fn report(out: &mut String, name: &str, trial: i32, values: &[i8], qmin: i8, qmax: i8) {
    let mut h = Hash::new();
    let mut rails = 0;
    for &v in values {
        h.add_i(i32::from(v));
        if v == qmin || v == qmax {
            rails += 1;
        }
    }
    writeln!(
        out,
        "{name} trial={trial} n={} rails={rails} hash={:016x}",
        values.len(),
        h.0
    )
    .unwrap();
}

fn batch_norm_2d<const H: usize, const W: usize, const C: usize>(
    rng: &mut Rng,
    out: &mut String,
    name: &str,
) {
    for trial in i32::from(rng.1)..4 {
        let ch = channel_params::<C>(rng, trial);
        let bn = QBatchNorm2D {
            params: &ch.params,
            input_zero_point: ch.zp_in,
            output_zero_point: ch.zp_out,
            qmin: ch.qmin,
            qmax: ch.qmax,
        };
        let mut input = [[[0i8; C]; W]; H];
        for x in input.iter_mut().flatten().flatten() {
            *x = rng.range(-128, 127) as i8;
        }
        let mut output = [[[0x55i8; C]; W]; H];
        bn.forward(&input, &mut output);
        let flat: Vec<i8> = output.iter().flatten().flatten().copied().collect();
        report(out, name, trial, &flat, ch.qmin, ch.qmax);
    }
}

fn batch_norm_1d<const L: usize, const C: usize>(rng: &mut Rng, out: &mut String, name: &str) {
    for trial in i32::from(rng.1)..4 {
        let ch = channel_params::<C>(rng, trial);
        let bn = QBatchNorm1D {
            params: &ch.params,
            input_zero_point: ch.zp_in,
            output_zero_point: ch.zp_out,
            qmin: ch.qmin,
            qmax: ch.qmax,
        };
        let mut input = [[0i8; C]; L];
        for x in input.iter_mut().flatten() {
            *x = rng.range(-128, 127) as i8;
        }
        let mut output = [[0x55i8; C]; L];
        bn.forward(&input, &mut output);
        let flat: Vec<i8> = output.iter().flatten().copied().collect();
        report(out, name, trial, &flat, ch.qmin, ch.qmax);
    }
}

fn fold_case<const F: usize>(rng: &mut Rng, out: &mut String, per_filter: usize) {
    let mut w: Vec<f32> = (0..F * per_filter).map(|_| rng.real(1500)).collect();
    let with_bias = rng.draw(2) == 0;
    let (mut b, mut gamma, mut beta, mut mean, mut variance) =
        ([0f32; F], [0f32; F], [0f32; F], [0f32; F], [0f32; F]);
    for f in 0..F {
        b[f] = rng.real(500);
        gamma[f] = rng.real(3000);
        beta[f] = rng.real(1000);
        mean[f] = rng.real(1000);
        variance[f] = rng.range(0, 5000) as f32 / 1000.0;
    }
    let eps = rng.range(1, 1000) as f32 / 100_000.0;
    let mut biases = if with_bias { b } else { [0.0; F] };
    assert!(fold_batch_norm(
        &mut w,
        &mut biases,
        &gamma,
        &beta,
        &mean,
        &variance,
        eps
    ));
    let mut h = Hash::new();
    for x in &w {
        h.add(x.to_bits());
    }
    let b_bits: Vec<String> = biases
        .iter()
        .map(|x| format!("{:08x}", x.to_bits()))
        .collect();
    writeln!(
        out,
        "fold {F}x{per_filter} bias={} w={:016x} b={}",
        i32::from(with_bias),
        h.0,
        b_bits.join(",")
    )
    .unwrap();
}

fn builders(rng: &mut Rng, out: &mut String) {
    for i in 0..60 {
        let mut gamma = rng.real(4000);
        if i % 10 == 0 {
            gamma = 0.0;
        }
        let beta = rng.real(3000);
        let mean = rng.real(3000);
        let variance = if i % 7 == 0 {
            0.0
        } else {
            rng.range(0, 9000) as f32 / 1000.0
        };
        let eps = rng.range(1, 1000) as f32 / 100_000.0;
        let in_scale = rng.scale_over(1000);
        let out_scale = if i % 3 == 0 {
            rng.range(1, 10) as f32 * 1e-8
        } else {
            rng.scale_over(1000)
        };
        let [p] = build_batch_norm_params(
            &[gamma],
            &[beta],
            &[mean],
            &[variance],
            eps,
            in_scale,
            out_scale,
        )
        .unwrap();
        writeln!(
            out,
            "bn-params {i} m={} s={} b={}",
            p.multiplier, p.shift, p.bias_addend
        )
        .unwrap();
    }
    fold_case::<1>(rng, out, 1);
    fold_case::<1>(rng, out, 9);
    fold_case::<4>(rng, out, 1);
    fold_case::<8>(rng, out, 27);
    fold_case::<16>(rng, out, 3);
    fold_case::<3>(rng, out, 50);
}

fn all_int8() -> [i8; 256] {
    core::array::from_fn(|k| (k as i32 - 128) as i8)
}

fn bridges<Q: Format>(rng: &mut Rng, out: &mut String, name: &str) {
    let all = all_int8();
    for i in 0..20 {
        let s = rng.scale_over(10);
        let zp = rng.range(-128, 127);
        let to_q = build_affine_to_qvalue_int_params::<Q>(Quantization::new(s, zp)).unwrap();
        let (mut qmin, mut qmax) = (-128, 127);
        if i % 5 == 4 {
            qmin = rng.range(-128, 127);
            qmax = rng.range(-128, 127);
        }
        // The builder refuses `qmin` above `qmax`, which the bridge takes.
        let mut to_i8 =
            build_qvalue_to_affine_int_params::<Q>(Quantization::new(s, zp), -128..=127).unwrap();
        (to_i8.qmin, to_i8.qmax) = (qmin, qmax);
        let mut qs = [Q::new(0); 256];
        if i % 2 == 0 {
            affine_to_qvalue_int_buffer(&all, &mut qs, &to_q);
        }
        let mut hq = Hash::new();
        let mut sat = 0;
        for k in 0..256 {
            let v = if i % 2 == 0 {
                qs[k]
            } else {
                affine_to_qvalue_int::<Q>(all[k], &to_q)
            };
            let raw = v.word();
            hq.add_i(raw);
            if raw == Q::LO || raw == Q::HI {
                sat += 1;
            }
        }
        let mut src = vec![
            Q::new(Q::LO),
            Q::new(Q::HI),
            Q::new(0),
            Q::new(1),
            Q::new(-1),
        ];
        for _ in 5..2005 {
            src.push(Q::new(rng.random_word()));
        }
        let mut outs = vec![0i8; 2005];
        if i % 2 == 1 {
            qvalue_to_affine_int_buffer(&src, &mut outs, &to_i8);
        }
        let mut hi8 = Hash::new();
        for k in 0..2005 {
            let o = if i % 2 == 1 {
                outs[k]
            } else {
                qvalue_to_affine_int(src[k], &to_i8)
            };
            hi8.add_i(i32::from(o));
        }
        writeln!(
            out,
            "{name} int built {i} toQ={},{},{} toI8={},{},{},{},{} sat={sat} q={:016x} i8={:016x}",
            to_q.multiplier,
            to_q.shift,
            to_q.zero_point,
            to_i8.multiplier,
            to_i8.shift,
            to_i8.zero_point,
            to_i8.qmin,
            to_i8.qmax,
            hq.0,
            hi8.0
        )
        .unwrap();
    }

    let frac = Q::FRAC_BITS as i32;
    for i in 0..12 {
        let multiplier = rng.multiplier();
        let shift = if i % 4 == 0 {
            rng.range(-31, 31)
        } else {
            rng.range(-frac - 3, 3 - frac)
        };
        let to_q = AffineToQValueIntParams {
            multiplier,
            shift,
            zero_point: rng.range(-1000, 1000),
        };
        let multiplier = rng.multiplier();
        let (shift, zero_point) = if i % 3 == 0 {
            (rng.range(-31, 0), 0)
        } else {
            let shift = rng.range(1, 31);
            (shift, rng.range(-200, 200))
        };
        let qmin = rng.range(-128, 127);
        let qmax = if i % 4 == 3 {
            rng.range(-128, 127)
        } else {
            127
        };
        let to_i8 = QValueToAffineIntParams {
            multiplier,
            shift,
            zero_point,
            qmin,
            qmax,
        };
        let mut hq = Hash::new();
        for &q in &all {
            hq.add_i(affine_to_qvalue_int::<Q>(q, &to_q).word());
        }
        let mut hi8 = Hash::new();
        for _ in 0..500 {
            let v = Q::new(rng.random_word());
            hi8.add_i(i32::from(qvalue_to_affine_int(v, &to_i8)));
        }
        writeln!(
            out,
            "{name} int random {i} q={:016x} i8={:016x}",
            hq.0, hi8.0
        )
        .unwrap();
    }

    let limit = 1i32 << (30 - frac);
    let xs: Vec<f32> = (0..600)
        .map(|_| {
            let whole = rng.shifted_range(-limit + 1, limit - 1, 30 - frac);
            whole as f32 + rng.range(-1000, 1000) as f32 / 1000.0
        })
        .collect();
    let edges = [
        0.0f32, -0.0, 0.5, -0.5, 1.0, -1.0, 0.25, 0.75, -0.75, 127.99, -128.5, 1000.0, -1000.0,
    ];
    let mut qs = vec![Q::new(0); 600];
    float_to_qvalue_buffer(&xs, &mut qs);
    let mut hf = Hash::new();
    for v in &qs {
        hf.add_i(v.word());
    }
    let e: Vec<String> = edges
        .iter()
        .map(|&x| float_to_qvalue::<Q>(x).word().to_string())
        .collect();
    writeln!(
        out,
        "{name} float->q hash={:016x} edges={}",
        hf.0,
        e.join(",")
    )
    .unwrap();
    let mut raws = vec![Q::new(Q::LO), Q::new(Q::HI)];
    for _ in 2..400 {
        raws.push(Q::new(rng.random_word()));
    }
    let mut fs = vec![0f32; 400];
    qvalue_to_float_buffer(&raws, &mut fs);
    let mut hb = Hash::new();
    for (f, r) in fs.iter().zip(&raws) {
        hb.add(f.to_bits());
        hb.add(qvalue_to_float(*r).to_bits());
    }
    writeln!(
        out,
        "{name} q->float hash={:016x} min={:08x} max={:08x}",
        hb.0,
        fs[0].to_bits(),
        fs[1].to_bits()
    )
    .unwrap();
    for i in 0..6 {
        let s = rng.scale_over(100);
        let zp = rng.range(-128, 127);
        let (qmin, qmax) = if i == 5 { (20, -20) } else { (-128, 127) };
        let mut hc = Hash::new();
        let mut through = vec![Q::new(0); 256];
        affine_to_qvalue_buffer(&all, &mut through, Quantization::new(s, zp));
        for (t, &q) in through.iter().zip(&all) {
            hc.add_i(t.word());
            hc.add_i(affine_to_qvalue::<Q>(q, Quantization::new(s, zp)).word());
        }
        let one = (1i32 << frac) - 1;
        let small: Vec<Q> = (0..200).map(|_| Q::new(rng.range(-one, one))).collect();
        let mut back = vec![0i8; 200];
        qvalue_to_affine_buffer(&small, &mut back, Quantization::new(s, zp), qmin..=qmax);
        for (b, v) in back.iter().zip(&small) {
            hc.add_i(i32::from(*b));
            hc.add_i(i32::from(qvalue_to_affine(
                *v,
                Quantization::new(s, zp),
                qmin..=qmax,
            )));
        }
        writeln!(out, "{name} float compose {i} hash={:016x}", hc.0).unwrap();
    }
}

fn affine_float(rng: &mut Rng, out: &mut String) {
    let all = all_int8();
    for i in 0..30 {
        let s = rng.scale_over(1000);
        let zp = rng.range(-128, 127);
        let (mut qmin, mut qmax) = (-128, 127);
        if i % 6 == 5 {
            qmin = rng.range(-128, 127);
            qmax = rng.range(-128, 127);
        }
        let xs: Vec<f32> = (0..300)
            .map(|k| {
                if k % 2 == 0 {
                    s * (rng.range(-300_000, 300_000) as f32 / 1000.0)
                } else {
                    s * (rng.range(-300, 300) as f32 + 0.5)
                }
            })
            .collect();
        let mut qs = vec![0i8; 300];
        affine_quantize_buffer(&xs, &mut qs, Quantization::new(s, zp), qmin..=qmax);
        let mut h = Hash::new();
        for (q, &x) in qs.iter().zip(&xs) {
            h.add_i(i32::from(*q));
            h.add_i(i32::from(affine_quantize(
                x,
                Quantization::new(s, zp),
                qmin..=qmax,
            )));
        }
        let mut back = [0f32; 256];
        affine_dequantize_buffer(&all, &mut back, Quantization::new(s, zp));
        for (b, &q) in back.iter().zip(&all) {
            h.add(b.to_bits());
            h.add(affine_dequantize(q, Quantization::new(s, zp)).to_bits());
        }
        writeln!(
            out,
            "affine {i} s={:08x} zp={zp} range={qmin}..{qmax} hash={:016x}",
            s.to_bits(),
            h.0
        )
        .unwrap();
    }
}

/// The C++ `limitBridge`.
fn limit_bridge<Q: Format>(rng: &mut Rng, out: &mut String, name: &str) {
    for i in 0..12 {
        let params = QValueToAffineIntParams {
            multiplier: rng.multiplier(),
            shift: rng.range(-31, 3),
            zero_point: if i % 2 == 0 {
                rng.near_end(24)
            } else {
                rng.range(-1000, 1000)
            },
            qmin: -128,
            qmax: 127,
        };
        let mut h = Hash::new();
        for _ in 0..500 {
            let v = Q::new(rng.random_word());
            h.add_i(i32::from(qvalue_to_affine_int(v, &params)));
        }
        writeln!(out, "{name} {i} i8={:016x}", h.0).unwrap();
    }
}

/// `x` and the floats next to it.
fn neighbour(x: f32, step: i32) -> f32 {
    f32::from_bits(x.to_bits().wrapping_add_signed(step))
}

/// Rounding to the nearest integer, as the C++ `rounding`: whole numbers up to
/// 2^24, the halves above them, the floats next to those halves and the
/// negatives of all.
fn rounding<Q: Format>(out: &mut String, name: &str) {
    let step = 1.0 / (1u32 << Q::FRAC_BITS) as f32;
    let (mut to_q, mut to_i8) = (Hash::new(), Hash::new());
    for whole in (0..1 << 24).step_by(4093) {
        let half = whole as f32 + 0.5;
        for (sign, zp) in [(1.0, -whole), (-1.0, whole)] {
            for x in [whole as f32, half, neighbour(half, -1), neighbour(half, 1)] {
                let x = sign * x;
                to_q.add_i(float_to_qvalue::<Q>(x * step).word());
                to_i8.add_i(i32::from(affine_quantize(
                    x,
                    Quantization::new(1.0, zp),
                    -128..=127,
                )));
            }
        }
    }
    let edges = [
        neighbour(0.5, -1),
        0.5,
        1.5,
        neighbour(1.5, -1),
        8_388_607.0,
        8_388_609.0,
        16_777_215.0,
    ];
    let e: Vec<String> = edges
        .iter()
        .flat_map(|&x| [x, -x])
        .map(|x| float_to_qvalue::<Q>(x * step).word().to_string())
        .collect();
    writeln!(
        out,
        "rounding {name} q={:016x} i8={:016x} edges={}",
        to_q.0,
        to_i8.0,
        e.join(",")
    )
    .unwrap();
}

#[test]
fn bridge_sweep_matches_cpp() {
    let mut rng = Rng(0xB71D_6E01, false);
    let mut out = String::new();
    batch_norm_2d::<1, 1, 1>(&mut rng, &mut out, "bn2d 1x1x1");
    batch_norm_2d::<2, 3, 4>(&mut rng, &mut out, "bn2d 2x3x4");
    batch_norm_2d::<5, 5, 16>(&mut rng, &mut out, "bn2d 5x5x16");
    batch_norm_2d::<3, 7, 33>(&mut rng, &mut out, "bn2d 3x7x33");
    batch_norm_1d::<1, 1>(&mut rng, &mut out, "bn1d 1x1");
    batch_norm_1d::<8, 3>(&mut rng, &mut out, "bn1d 8x3");
    batch_norm_1d::<40, 64>(&mut rng, &mut out, "bn1d 40x64");
    builders(&mut rng, &mut out);
    bridges::<Q8_8>(&mut rng, &mut out, "q8.8");
    bridges::<Q16_16>(&mut rng, &mut out, "q16.16");
    bridges::<QValue<i16, 15>>(&mut rng, &mut out, "q1.15");
    bridges::<QValue<i32, 8>>(&mut rng, &mut out, "q24.8");
    bridges::<QValueRoundUp<i16, 8>>(&mut rng, &mut out, "q8.8r");
    bridges::<Saturating<Q16_16>>(&mut rng, &mut out, "q16.16s");
    affine_float(&mut rng, &mut out);

    // Sums past the ends of `i32`.
    rng.1 = true;
    batch_norm_2d::<2, 3, 4>(&mut rng, &mut out, "limit bn2d 2x3x4");
    batch_norm_2d::<5, 5, 16>(&mut rng, &mut out, "limit bn2d 5x5x16");
    batch_norm_1d::<8, 3>(&mut rng, &mut out, "limit bn1d 8x3");
    batch_norm_1d::<40, 64>(&mut rng, &mut out, "limit bn1d 40x64");
    limit_bridge::<Q8_8>(&mut rng, &mut out, "limit q8.8");
    limit_bridge::<Q16_16>(&mut rng, &mut out, "limit q16.16");

    rounding::<Q16_16>(&mut out, "q16.16");
    rounding::<QValue<i32, 8>>(&mut out, "q24.8");

    let golden = include_str!("golden/bridge/stdout.txt");
    for (n, (got, want)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "line {}", n + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}
