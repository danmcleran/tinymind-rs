// Values outside what tinymind (C++)'s layers used to ask of their callers:
// token ids outside an embedding's vocabulary, additions and subtractions with
// any left shift, multiplier and input left shift, the int8 softmax with any
// shift, any radius and any input scale, requantizers with any shift, the
// int8 and int16 softmax with any multiplier, shift and radius, and output
// zero points and bounds that `i8` cannot hold.
// tests/golden/stated_limits/stdout.txt is the output of
// scripts/cpp/stated_limits_sweep.cpp, which draws the same inputs from the
// same generator, in the same order; scripts/compare-with-cpp.sh rebuilds it
// and checks the golden is current. See that program for what the cases cover.

#![cfg(feature = "std")]

use std::fmt::Write as _;

use tinymind::int8::bridge::{affine_quantize, qvalue_to_affine, qvalue_to_affine_int};
use tinymind::int8::calibration::{
    build_mul_requantizer, build_qvalue_to_affine_int_params, build_requantizer, build_rescaler,
    build_softmax, quantize,
};
use tinymind::int8::{
    QAdd, QAddBroadcast, QEmbedding, QSoftmax, QSub, QSubBroadcast, Requantizer,
    multiply_by_quantized_multiplier,
};
use tinymind::int16x8::{QSoftmax as QSoftmax16, Requantizer32};
use tinymind::{Q8_8, Q16_16, QFormat};

struct Rng(u32);

impl Rng {
    fn draw(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
    fn i8(&mut self) -> i8 {
        self.range(-128, 127) as i8
    }
    fn i32(&mut self) -> i32 {
        let high = self.draw(1 << 16);
        ((high << 16) | self.draw(1 << 16)) as i32
    }
    /// A shift: usual, a little outside, or far outside.
    fn shift(&mut self) -> i32 {
        match self.draw(8) {
            0 => self.i32(),
            1 => i32::MIN,
            2 => i32::MAX,
            _ => self.range(-3, 34),
        }
    }
    /// An output zero point or bound: `i8`'s own ends and those of other types,
    /// near them, or anywhere.
    fn bound(&mut self) -> i32 {
        const ENDS: [i32; 10] = [
            i32::MIN,
            -32768,
            -129,
            -128,
            0,
            127,
            128,
            255,
            32767,
            i32::MAX,
        ];
        match self.draw(4) {
            0 => self.i32(),
            1 => self.range(-300, 300),
            _ => ENDS[self.draw(10) as usize],
        }
    }
    fn requantizer(&mut self) -> Requantizer {
        Requantizer {
            multiplier: self.range(1 << 30, i32::MAX - 1),
            shift: self.range(-35, 31),
            zero_point: self.i8(),
            qmin: self.range(-128, 0) as i8,
            qmax: self.range(0, 127) as i8,
        }
    }
}

fn fnv(h: u32, bytes: &[i8]) -> u32 {
    bytes.iter().fold(h, |h, &v| {
        (h ^ u32::from(v as u8)).wrapping_mul(0x0100_0193)
    })
}

const SEED: u32 = 0x811C_9DC5;

fn embedding<const V: usize, const E: usize>(rng: &mut Rng, cases: usize, out: &mut String) {
    for c in 0..cases {
        let mut table = [[0i8; E]; V];
        table.iter_mut().flatten().for_each(|x| *x = rng.i8());
        let rq = rng.requantizer();
        let requantize = rng.draw(2) == 0;
        let kinds = if rng.draw(3) == 0 { 1 } else { 6 };
        let tokens: [i32; 12] = std::array::from_fn(|_| match rng.draw(kinds) {
            1 => V as i32,
            2 => -1,
            3 if rng.draw(2) == 0 => i32::MIN,
            3 => i32::MAX,
            4 => rng.i32(),
            _ => rng.draw(V as u32) as i32,
        });
        let layer = QEmbedding {
            table: &table,
            requantizer: requantize.then_some(rq),
        };
        let mut rows = [[99i8; E]; 12];
        let known = layer.forward(&tokens, &mut rows);
        writeln!(
            out,
            "embedding v={V} e={E} case={c} rq={} known={} hash=0x{:08X}",
            u8::from(requantize),
            u8::from(known),
            fnv(SEED, rows.as_flattened())
        )
        .unwrap();
    }
}

fn sums(rng: &mut Rng, cases: usize, out: &mut String) {
    for c in 0..cases {
        let (za, zb) = (rng.i8(), rng.i8());
        let left_shift = rng.shift();
        let mut input = || {
            let multiplier = if rng.draw(2) == 0 {
                rng.range(1 << 30, i32::MAX - 1)
            } else {
                rng.i32()
            };
            (multiplier, rng.range(-40, 31))
        };
        let (ma, sa) = input();
        let (mb, sb) = input();
        let mut rq = rng.requantizer();
        if rng.draw(2) == 0 {
            rq.shift = rng.range(22, 25);
        }
        let (mut a, mut b) = ([0i8; 256], [0i8; 256]);
        for (x, y) in a.iter_mut().zip(b.iter_mut()) {
            *x = rng.i8();
            *y = rng.i8();
        }
        macro_rules! layer {
            ($($name:tt)+) => {
                $($name)+ {
                    input_a_zero_point: za,
                    input_b_zero_point: zb,
                    left_shift,
                    input_a_multiplier: ma,
                    input_a_shift: sa,
                    input_b_multiplier: mb,
                    input_b_shift: sb,
                    output_requantizer: rq,
                }
            };
        }
        // 256 values go through the layers' tables, 37 do not.
        let small_a: &[i8; 37] = a[..37].try_into().unwrap();
        let small_b: &[i8; 37] = b[..37].try_into().unwrap();
        let wide_b: &[i8; 8] = b[..8].try_into().unwrap();
        macro_rules! hash {
            ($n:literal, $layer:expr, $a:expr, $b:expr) => {{
                let mut y = [0i8; $n];
                $layer.forward($a, $b, &mut y);
                fnv(SEED, &y)
            }};
        }
        writeln!(
            out,
            "sum {c} zp={za},{zb} ls={left_shift} a={ma},{sa} b={mb},{sb} rq={},{} \
             add=0x{:08X},0x{:08X},0x{:08X} sub=0x{:08X},0x{:08X},0x{:08X},0x{:08X}",
            rq.multiplier,
            rq.shift,
            hash!(256, layer!(QAdd), &a, &b),
            hash!(37, layer!(QAdd), small_a, small_b),
            hash!(256, layer!(QAddBroadcast), &a, wide_b),
            hash!(256, layer!(QSub), &a, &b),
            hash!(37, layer!(QSub), small_a, small_b),
            hash!(256, layer!(QSubBroadcast::<false>), &a, wide_b),
            hash!(256, layer!(QSubBroadcast::<true>), &a, wide_b),
        )
        .unwrap();
    }
}

fn softmax_rows<const N: usize>(rng: &mut Rng, softmax: &QSoftmax, h: u32) -> u32 {
    (0..8).fold(h, |h, r| {
        let input: [i8; N] = std::array::from_fn(|_| {
            if r % 2 == 0 {
                rng.i8()
            } else {
                rng.range(90, 93) as i8
            }
        });
        fnv(h, &softmax.forward(&input))
    })
}

fn softmax_hash(rng: &mut Rng, softmax: &QSoftmax) -> u32 {
    let h = softmax_rows::<1>(rng, softmax, SEED);
    let h = softmax_rows::<4>(rng, softmax, h);
    softmax_rows::<33>(rng, softmax, h)
}

fn softmax_fields(rng: &mut Rng, cases: usize, out: &mut String) {
    for c in 0..cases {
        let input_multiplier = if rng.draw(2) == 0 {
            rng.range(1 << 30, i32::MAX - 1)
        } else {
            rng.i32() & i32::MAX
        };
        let input_left_shift = rng.shift();
        let diff_min = match rng.draw(4) {
            0 => i32::MIN,
            1 => rng.range(-3, 0),
            2 => rng.range(-255, 0),
            _ => rng.i32() | i32::MIN,
        };
        let softmax = QSoftmax {
            input_multiplier,
            input_left_shift,
            diff_min,
        };
        let h = softmax_hash(rng, &softmax);
        writeln!(
            out,
            "softmax {c} fields={input_multiplier},{input_left_shift},{diff_min} hash=0x{h:08X}"
        )
        .unwrap();
    }
}

fn softmax_scales(rng: &mut Rng, out: &mut String) {
    let special = [
        0.0,
        -0.5,
        f64::from_bits(1),
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
        7.450580596923828e-9, // 2^-27: the multiplier is 0.5
        7.450580596923827e-9, // the f64 below it
    ];
    for c in 0..8 + 90 {
        let scale = match special.get(c) {
            Some(&scale) => scale,
            None => (1.0 + f64::from(rng.draw(8)) / 8.0) * 2f64.powi(c as i32 - 8 - 60),
        };
        let beta = if rng.draw(3) == 0 { 2.5 } else { 1.0 };
        let softmax = build_softmax(scale, beta);
        let h = if softmax.input_multiplier < 0 {
            0
        } else {
            softmax_hash(rng, &softmax)
        };
        writeln!(
            out,
            "scale {c} beta={} params={},{},{} hash=0x{h:08X}",
            u8::from(beta > 2.0),
            softmax.input_multiplier,
            softmax.input_left_shift,
            softmax.diff_min
        )
        .unwrap();
    }
}

fn requantizers(rng: &mut Rng, cases: usize, out: &mut String) {
    for c in 0..cases {
        let multiplier = if rng.draw(2) == 0 {
            rng.range(1 << 30, i32::MAX)
        } else {
            rng.i32()
        };
        let shift = if rng.draw(2) == 0 {
            rng.range(29, 34)
        } else {
            rng.shift()
        };
        let zero_point = rng.i8();
        let rq = Requantizer {
            multiplier,
            shift,
            zero_point,
            qmin: rng.range(-128, 0) as i8,
            qmax: rng.range(0, 127) as i8,
        };
        let rq16 = Requantizer32 {
            multiplier,
            shift,
            zero_point: i16::from(zero_point) * 200,
            qmin: i16::MIN,
            qmax: i16::MAX,
        };
        write!(out, "rq {c} m={multiplier} s={shift}:").unwrap();
        for i in 0..8 {
            let acc = match [i32::MIN, i32::MAX, -1, 1].get(i) {
                Some(&end) => end,
                None => rng.i32(),
            };
            write!(
                out,
                " {},{},{}",
                multiply_by_quantized_multiplier(acc, multiplier, shift),
                rq.apply(acc),
                rq16.apply(acc)
            )
            .unwrap();
        }
        out.push('\n');
    }
}

fn softmax16_rows<const N: usize>(
    rng: &mut Rng,
    forward: impl Fn(&[i16; N], &mut [i16; N]),
    h: u32,
) -> u32 {
    (0..4).fold(h, |h, r| {
        let input: [i16; N] = std::array::from_fn(|_| {
            if r % 2 == 0 {
                rng.range(-32768, 32767) as i16
            } else {
                rng.range(32000, 32100) as i16
            }
        });
        let mut output = [0; N];
        forward(&input, &mut output);
        output
            .iter()
            .fold(h, |h, y| fnv(h, &y.to_le_bytes().map(|b| b as i8)))
    })
}

fn softmax_any(rng: &mut Rng, cases: usize, out: &mut String) {
    for c in 0..cases {
        let input_multiplier = match rng.draw(4) {
            0 => rng.range(-1, 1),
            1 => i32::MIN,
            _ => rng.i32(),
        };
        let input_left_shift = rng.shift();
        let diff_min = match rng.draw(4) {
            0 => i32::MAX,
            1 => rng.range(-2, 2),
            2 => rng.range(-255, 255),
            _ => rng.i32(),
        };
        let softmax = QSoftmax {
            input_multiplier,
            input_left_shift,
            diff_min,
        };
        let h = softmax_hash(rng, &softmax);
        let input_shift = rng.shift();
        let softmax16 = QSoftmax16 {
            input_multiplier,
            input_shift,
        };
        let h16 = softmax16_rows::<4>(rng, |x, y| softmax16.forward(x, y), SEED);
        let h16 = softmax16_rows::<33>(rng, |x, y| softmax16.forward_micro(x, y), h16);
        writeln!(
            out,
            "any {c} fields={input_multiplier},{input_left_shift},{diff_min} hash=0x{h:08X} int16={input_shift},0x{h16:08X}"
        )
        .unwrap();
    }
}

fn bridged_outputs<Q: QFormat>(
    rng: &mut Rng,
    out: &mut String,
    name: &str,
    from_raw: fn(i32) -> Q,
    [zp, qmin, qmax]: [i32; 3],
) {
    let p = build_qvalue_to_affine_int_params::<Q>(0.25, zp, qmin, qmax);
    write!(out, " {name}=").unwrap();
    for _ in 0..4 {
        let v = from_raw(rng.range(-32768, 32767));
        let float = qvalue_to_affine(v, 0.25, zp, qmin, qmax);
        write!(out, "{},{float};", qvalue_to_affine_int(v, &p)).unwrap();
    }
}

fn output_bounds(rng: &mut Rng, cases: usize, out: &mut String) {
    for c in 0..cases {
        let (zp, qmin, qmax) = (rng.bound(), rng.bound(), rng.bound());
        write!(out, "bounds {c} in={zp},{qmin},{qmax}").unwrap();
        for (name, r) in [
            (
                "requantizer",
                build_requantizer(0.5, 0.25, 0.75, zp, qmin, qmax),
            ),
            ("rescaler", build_rescaler(0.5, 0.75, zp, qmin, qmax)),
            (
                "mul",
                build_mul_requantizer(0.5, 0.25, 0.75, zp, qmin, qmax),
            ),
        ] {
            write!(
                out,
                " {name}={},{},{},{},{}",
                r.multiplier, r.shift, r.zero_point, r.qmin, r.qmax
            )
            .unwrap();
        }
        out.push_str(" quantize=");
        for _ in 0..4 {
            let x = rng.range(-2000, 2000) as f32 / 8.0;
            let (q, a) = (
                quantize(x, 0.5, zp, qmin, qmax),
                affine_quantize(x, 0.5, zp, qmin, qmax),
            );
            write!(out, "{q},{a};").unwrap();
        }
        let bounds = [zp, qmin, qmax];
        bridged_outputs(rng, out, "q8.8", |raw| Q8_8::from_raw(raw as i16), bounds);
        bridged_outputs(rng, out, "q16.16", Q16_16::from_raw, bounds);
        out.push('\n');
    }
}

#[test]
fn stated_limits_sweep_matches_cpp() {
    let mut rng = Rng(0x1141_7501);
    let mut out = String::new();
    embedding::<5, 4>(&mut rng, 24, &mut out);
    embedding::<16, 8>(&mut rng, 24, &mut out);
    embedding::<1, 3>(&mut rng, 12, &mut out);
    sums(&mut rng, 400, &mut out);
    softmax_fields(&mut rng, 200, &mut out);
    softmax_scales(&mut rng, &mut out);
    requantizers(&mut rng, 200, &mut out);
    softmax_any(&mut rng, 300, &mut out);
    output_bounds(&mut rng, 300, &mut out);

    let golden = include_str!("golden/stated_limits/stdout.txt");
    let differ: Vec<String> = out
        .lines()
        .zip(golden.lines())
        .filter(|(ours, theirs)| ours != theirs)
        .map(|(ours, theirs)| format!("  Rust {ours}\n  C++  {theirs}"))
        .collect();
    assert!(
        differ.is_empty(),
        "{} lines differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
    assert_eq!(out.lines().count(), golden.lines().count());
}
