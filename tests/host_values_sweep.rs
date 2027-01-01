// Real values that the integer they are converted to cannot hold, in the
// host-side builders and the float bridges: large values, infinities, NaNs,
// scales of 0 and zero points anywhere in `i32`.
// tests/golden/host_values/stdout.txt is the output of
// scripts/cpp/host_values_sweep.cpp, which draws the same inputs from the same
// generator, in the same order; scripts/compare-with-cpp.sh rebuilds it and
// checks the golden is current. See that program for what the cases cover.

#![cfg(feature = "std")]

use std::fmt::Write as _;
use tinymind::int8::Multiplier;
use tinymind::int8::Quantization;

use tinymind::int8::bridge::{
    affine_dequantize, affine_to_qvalue, affine_to_qvalue_int, float_to_qvalue,
    quantize_by_reciprocal, qvalue_to_affine, qvalue_to_affine_int,
};
use tinymind::int8::calibration::{
    DiagGaussianParams, GaussianParams, Int4Weights, RangeObserver, SelectiveGateParams,
    affine_params_asymmetric, affine_params_symmetric, build_affine_to_qvalue_int_params,
    build_batch_norm_params, build_diag_gaussian_anomaly, build_gaussian_anomaly,
    build_layer_norm_output_params, build_qvalue_to_affine_int_params, build_requantizer,
    build_selective_gate_params, build_sigmoid_lut, build_softmax_exp_lut, build_ssm_params,
    build_tanh_lut, dequantize, per_channel_symmetric_scales, quantize, quantize_gate_biases,
    quantize_int4_per_channel, quantize_layer_norm_beta, quantize_layer_norm_epsilon,
    quantize_layer_norm_gamma, quantize_multiplier,
};
use tinymind::int16x8::calibration::build_lut;
use tinymind::{Q8_8, Q16_16, QFormat, QValue};

const SPECIAL: [f32; 12] = [
    0.0,
    -0.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    f32::MAX,
    f32::MIN,
    f32::from_bits(1),
    2_147_483_648.0,
    -2_147_483_648.0,
    2_147_483_520.0,
    0.5,
];

struct Rng(u32);

impl Rng {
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
    /// The C++ `wideReal`.
    fn wide_real(&mut self) -> f32 {
        match self.draw(4) {
            0 => SPECIAL[self.draw(12) as usize],
            1 => {
                let word = self.next();
                let exponent = self.draw(255);
                f32::from_bits((word & 0x807F_FFFF) | (exponent << 23))
            }
            2 => {
                let x = self.range(1 << 22, 1 << 23) as f32 * 512.0;
                if self.draw(2) == 0 { x } else { -x }
            }
            _ => self.range(-1_000_000, 1_000_000) as f32 / 1000.0,
        }
    }
    /// The C++ `wideScale`.
    fn wide_scale(&mut self) -> f32 {
        if self.draw(2) == 0 {
            self.range(1, 200_000) as f32 / 100_000.0
        } else {
            self.wide_real().abs()
        }
    }
    /// The C++ `wideInt`: anywhere in `i32`, half near its ends.
    fn wide_int(&mut self) -> i32 {
        if self.draw(2) == 0 {
            let high = self.draw(2) != 0;
            let below = self.draw(12);
            let within = self.draw(1 << below) as i32;
            if high {
                i32::MAX - within
            } else {
                i32::MIN + within
            }
        } else {
            let w = self.next() as i32;
            let k = self.range(0, 31);
            w >> k
        }
    }
    fn wide_reals<const N: usize>(&mut self) -> [f32; N] {
        core::array::from_fn(|_| self.wide_real())
    }
}

/// The bits of `x`, one pattern for every NaN.
fn bits(x: f32) -> u32 {
    if x.is_nan() { 0x7FC0_0000 } else { x.to_bits() }
}

/// FNV-1a over 32-bit words.
struct Hash(u64, u32);

impl Hash {
    fn new() -> Self {
        Hash(0xcbf2_9ce4_8422_2325, 0)
    }
    fn add(&mut self, v: u32) {
        for i in 0..4 {
            self.0 ^= u64::from((v >> (8 * i)) & 0xFF);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn add_i(&mut self, v: impl Into<i32>) {
        self.add(v.into() as u32);
    }
    /// A case that the builder refuses: marked in the hash, and counted.
    fn refuse(&mut self) {
        self.add(0xDEAD);
        self.1 += 1;
    }
    fn print(self, out: &mut String, name: &str) {
        if self.1 > 0 {
            writeln!(out, "{name} {:016x} refused={}", self.0, self.1).unwrap();
        } else {
            writeln!(out, "{name} {:016x}", self.0).unwrap();
        }
    }
}

fn edges(out: &mut String) {
    let ratios = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.0,
        1e300,
        -1e300,
        1e-300,
    ];
    for (i, ratio) in ratios.into_iter().enumerate() {
        let Multiplier {
            multiplier: m,
            shift: s,
        } = quantize_multiplier(ratio);
        writeln!(out, "edge multiplier {i} {m} {s}").unwrap();
    }
    for (i, x) in SPECIAL.into_iter().enumerate() {
        writeln!(
            out,
            "edge {i} quantize {} affine {} q8.8 {} q16.16 {} epsilon {}",
            quantize(x, Quantization::new(0.1, 7), -128..=127),
            quantize_by_reciprocal(x, Quantization::new(0.1, 7), -128..=127),
            float_to_qvalue::<Q8_8>(x).raw(),
            float_to_qvalue::<Q16_16>(x).raw(),
            quantize_layer_norm_epsilon(1.0, x).map_or("refused".into(), |e| e.to_string())
        )
        .unwrap();
    }
    writeln!(
        out,
        "edge dequantize {:08x} {:08x} {:08x} {:08x}",
        bits(dequantize(127, Quantization::new(1.0, i32::MIN))),
        bits(dequantize(-128, Quantization::new(1.0, i32::MAX))),
        bits(affine_dequantize(127, Quantization::new(1.0, i32::MIN))),
        bits(affine_dequantize(-128, Quantization::new(1.0, i32::MAX)))
    )
    .unwrap();
}

fn grids(rng: &mut Rng, out: &mut String) {
    let mut h = Hash::new();
    for _ in 0..4000 {
        let a = rng.wide_real();
        let b = rng.wide_real();
        let wide = f64::from(a) * f64::from(b);
        let ratio = match rng.draw(3) {
            0 => wide,
            1 => wide * wide,
            _ => f64::from(a),
        };
        let Multiplier {
            multiplier: m,
            shift: s,
        } = quantize_multiplier(ratio);
        h.add_i(m);
        h.add_i(s);
    }
    h.print(out, "multiplier");

    let mut h = Hash::new();
    for _ in 0..1000 {
        let input = rng.wide_scale();
        let weight = rng.wide_scale();
        let output = rng.wide_scale();
        let zp = rng.range(-128, 127);
        let Ok(r) = build_requantizer(input, weight, Quantization::new(output, zp), -128..=127)
        else {
            h.refuse();
            continue;
        };
        h.add_i(r.multiplier);
        h.add_i(r.shift);
        h.add_i(r.zero_point);
    }
    h.print(out, "requantizer");

    let mut h = Hash::new();
    for _ in 0..2000 {
        let lo = rng.wide_real();
        let hi = rng.wide_real();
        let Ok(Quantization { scale, zero_point }) = affine_params_asymmetric(lo, hi, -128..=127)
        else {
            h.refuse();
            continue;
        };
        h.add(bits(scale));
        h.add_i(zero_point);
    }
    h.print(out, "affine_params");

    // Reversed and empty ranges, real and quantized.
    let mut h = Hash::new();
    let ends = [0.0, -0.0, 1.0, -1.0, 3.0, -3.0, 1e-45, f32::NAN];
    let steps = [-128, 0, 127, 1, i32::MIN, i32::MAX];
    for lo in ends {
        for hi in ends {
            for qmin in steps {
                for qmax in steps {
                    match affine_params_asymmetric(lo, hi, qmin..=qmax) {
                        Ok(Quantization { scale, zero_point }) => {
                            h.add(bits(scale));
                            h.add_i(zero_point);
                        }
                        Err(_) => h.refuse(),
                    }
                }
                let [scale] = per_channel_symmetric_scales(&[[lo, hi]], qmin);
                h.add(bits(scale));
                match affine_params_symmetric(lo, hi, qmin) {
                    Ok(grid) => h.add(bits(grid.scale)),
                    Err(_) => h.refuse(),
                }
            }
        }
    }
    h.print(out, "affine_ends");

    let mut h = Hash::new();
    for _ in 0..8000 {
        let x = rng.wide_real();
        let scale = rng.wide_scale();
        let zp = rng.wide_int();
        let a = rng.range(-128, 127);
        let b = rng.range(-128, 127);
        let (lo, hi) = if rng.draw(2) == 0 {
            (-128, 127)
        } else {
            (a, b)
        };
        h.add_i(quantize(x, Quantization::new(scale, zp), lo..=hi));
        h.add_i(quantize_by_reciprocal(
            x,
            Quantization::new(scale, zp),
            lo..=hi,
        ));
    }
    h.print(out, "quantize");

    let mut h = Hash::new();
    for _ in 0..4000 {
        let q = rng.range(-128, 127) as i8;
        let scale = rng.wide_scale();
        let zp = rng.wide_int();
        h.add(bits(dequantize(q, Quantization::new(scale, zp))));
        h.add(bits(affine_dequantize(q, Quantization::new(scale, zp))));
    }
    h.print(out, "dequantize");

    let mut h = Hash::new();
    for _ in 0..60 {
        let input = rng.range(1, 200_000) as f32 / 1_000_000.0;
        let zp_in = rng.range(-128, 127);
        let output = rng.wide_scale();
        let zp_out = rng.wide_int();
        let sigmoid = build_sigmoid_lut(
            Quantization::new(input, zp_in),
            Quantization::new(output, zp_out),
        );
        let tanh = build_tanh_lut(
            Quantization::new(input, zp_in),
            Quantization::new(output, zp_out),
        );
        assert_eq!(sigmoid.is_err(), tanh.is_err());
        let (Ok(sigmoid), Ok(tanh)) = (sigmoid, tanh) else {
            h.refuse();
            continue;
        };
        for v in sigmoid {
            h.add_i(v);
        }
        for v in tanh {
            h.add_i(v);
        }
    }
    h.print(out, "lut");
}

fn layers(rng: &mut Rng, out: &mut String) {
    let mut h = Hash::new();
    for _ in 0..400 {
        let real: [f32; 12] = rng.wide_reals();
        let scale = rng.wide_scale();
        let lstm: [[f32; 3]; 4] =
            core::array::from_fn(|g| core::array::from_fn(|k| real[g * 3 + k]));
        let gru: [[f32; 4]; 3] =
            core::array::from_fn(|g| core::array::from_fn(|k| real[g * 4 + k]));
        for v in quantize_gate_biases(&lstm, scale).into_iter().flatten() {
            h.add_i(v);
        }
        for v in quantize_gate_biases(&gru, scale).into_iter().flatten() {
            h.add_i(v);
        }
    }
    h.print(out, "gate_biases");

    let mut h = Hash::new();
    for _ in 0..400 {
        let real: [f32; 8] = rng.wide_reals();
        let scale = rng.wide_scale();
        let epsilon = rng.wide_real();
        let mut gamma = [0i16; 8];
        let mut beta = [0i32; 8];
        quantize_layer_norm_gamma(&real, &mut gamma);
        for g in gamma {
            h.add_i(g);
        }
        if quantize_layer_norm_beta(&real, scale, &mut beta).is_ok() {
            for b in beta {
                h.add_i(b);
            }
        } else {
            h.refuse();
        }
        if let Ok(Multiplier {
            multiplier: m,
            shift: s,
        }) = build_layer_norm_output_params(scale)
        {
            h.add_i(m);
            h.add_i(s);
        } else {
            h.refuse();
        }
        match quantize_layer_norm_epsilon(epsilon, scale) {
            Ok(e) => h.add_i(e),
            Err(_) => h.refuse(),
        }
    }
    h.print(out, "layer_norm");

    let mut h = Hash::new();
    for _ in 0..400 {
        let real: [[f32; 3]; 4] = core::array::from_fn(|_| rng.wide_reals());
        let x = rng.wide_scale();
        let s = rng.wide_scale();
        let y = rng.wide_scale();
        if let Ok(p) = build_ssm_params(&real[0], &real[1], &real[2], Some(&real[3]), x, s, y) {
            for k in [p.a, p.b, p.c, p.d.unwrap()] {
                for (m, sh) in k.multiplier.into_iter().zip(k.shift) {
                    h.add_i(m);
                    h.add_i(sh);
                }
            }
        } else {
            h.refuse();
        }
        let Ok(SelectiveGateParams { gate, bias }) =
            build_selective_gate_params(&real[0], &real[1], x)
        else {
            h.refuse();
            continue;
        };
        for k in 0..3 {
            h.add_i(gate.multiplier[k]);
            h.add_i(gate.shift[k]);
            h.add_i(bias[k]);
        }
    }
    h.print(out, "state_space");

    let mut h = Hash::new();
    for _ in 0..400 {
        let real: [[f32; 3]; 4] = core::array::from_fn(|_| rng.wide_reals());
        let input = rng.wide_scale();
        let output = rng.wide_scale();
        let Ok(params) =
            build_batch_norm_params(&real[0], &real[1], &real[2], &real[3], 0.001, input, output)
        else {
            h.refuse();
            continue;
        };
        for p in params {
            h.add_i(p.multiplier);
            h.add_i(p.shift);
            h.add_i(p.bias_addend);
        }
    }
    h.print(out, "batch_norm");

    let mut h = Hash::new();
    for _ in 0..400 {
        let means: [f32; 4] = rng.wide_reals();
        let scale = rng.range(1, 200_000) as f32 / 100_000.0;
        let zp = rng.range(-128, 127);
        let built = build_diag_gaussian_anomaly(
            &[means.map(f64::from)],
            &[[1.0; 4]],
            &[1.0],
            Quantization::new(scale, zp),
            0.25,
        );
        h.add(u32::from(built.is_ok()));
        for v in built.iter().flat_map(|params| params.means[0]) {
            h.add_i(v);
        }
    }
    h.print(out, "gaussian_means");
}

/// What the sweep needs of a format beside [`QFormat`].
trait Format: QFormat {
    fn word(self) -> i32;
    fn from_f64_trunc(x: f64) -> Self;
}

macro_rules! impl_format {
    ($($t:ty),*) => {$(
        impl Format for $t {
            fn word(self) -> i32 {
                i32::from(self.raw())
            }
            fn from_f64_trunc(x: f64) -> Self {
                Self::from_f64_trunc(x)
            }
        }
    )*};
}

impl_format!(Q8_8, Q16_16, QValue<i16, 15>, QValue<i32, 8>);

fn formats<Q: Format>(rng: &mut Rng, out: &mut String, name: &str) {
    let mut h = Hash::new();
    for _ in 0..4000 {
        let x = rng.wide_real();
        let scale = rng.wide_scale();
        let zp = rng.wide_int();
        let q = rng.range(-128, 127) as i8;
        let v: Q = float_to_qvalue(x);
        h.add_i(v.word());
        h.add_i(affine_to_qvalue::<Q>(q, Quantization::new(scale, zp)).word());
        h.add_i(qvalue_to_affine(
            v,
            Quantization::new(scale, zp),
            -128..=127,
        ));
        h.add_i(Q::from_f64_trunc(f64::from(x) * f64::from(scale)).word());
        let to_q = build_affine_to_qvalue_int_params::<Q>(Quantization::new(scale, zp));
        let to_i8 =
            build_qvalue_to_affine_int_params::<Q>(Quantization::new(scale, zp), -128..=127);
        assert_eq!(to_q.is_err(), to_i8.is_err());
        let (Ok(to_q), Ok(to_i8)) = (to_q, to_i8) else {
            h.refuse();
            continue;
        };
        h.add_i(to_q.multiplier);
        h.add_i(to_q.shift);
        h.add_i(affine_to_qvalue_int::<Q>(q, &to_q).word());
        h.add_i(to_i8.multiplier);
        h.add_i(to_i8.shift);
        h.add_i(qvalue_to_affine_int(v, &to_i8));
    }
    h.print(out, name);
}

/// The C++ `diagFit`.
fn diag_fit(v: &[f64; 12], h: &mut Hash) -> bool {
    let built = build_diag_gaussian_anomaly(
        &[[v[0], v[1]], [v[2], v[3]]],
        &[[v[4], v[5]], [v[6], v[7]]],
        &[v[8], v[9]],
        Quantization::new(v[10] as f32, 3),
        v[11],
    );
    h.add(u32::from(built.is_ok()));
    let Ok(DiagGaussianParams {
        means,
        precision,
        bias,
    }) = built
    else {
        return false;
    };
    for (&m, &p) in means.as_flattened().iter().zip(precision.as_flattened()) {
        h.add_i(m);
        h.add(p);
    }
    for b in bias {
        h.add_i(b);
    }
    true
}

/// The C++ `fullFit`.
fn full_fit(v: &[f64; 16], h: &mut Hash) -> bool {
    let built = build_gaussian_anomaly::<2, 2, 3>(
        &[[v[0], v[1]], [v[2], v[3]]],
        &[[[v[4], v[5]], [v[6], v[7]]], [[v[8], v[9]], [v[10], v[11]]]],
        &[v[12], v[13]],
        Quantization::new(v[14] as f32, 3),
        v[15],
    );
    h.add(u32::from(built.is_ok()));
    let Ok(GaussianParams {
        whitening,
        offset,
        shift,
        bias,
    }) = built
    else {
        return false;
    };
    for &w in whitening.as_flattened() {
        h.add_i(w);
    }
    for &o in offset.as_flattened() {
        h.add_i(o);
    }
    for (s, b) in shift.into_iter().zip(bias) {
        h.add(u32::from(s));
        h.add_i(b);
    }
    true
}

/// The C++ `fits`: each place of a good fit with each special value, then
/// random fits with a few wide values.
fn fits<const N: usize>(
    rng: &mut Rng,
    out: &mut String,
    name: &str,
    good: [f64; N],
    build: fn(&[f64; N], &mut Hash) -> bool,
) {
    let special = [
        0.0,
        -0.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1e30,
        -1e30,
        1e300,
        1e-9,
        1e-30,
        1e-300,
    ];
    for i in 0..N {
        let mut h = Hash::new();
        write!(out, "{name} place {i} accepts ").unwrap();
        for s in special {
            let mut v = good;
            v[i] = s;
            write!(out, "{}", u8::from(build(&v, &mut h))).unwrap();
        }
        writeln!(out, " {:016x}", h.0).unwrap();
    }
    let mut h = Hash::new();
    let mut accepted = 0;
    for _ in 0..4000 {
        let v = good.map(|g| {
            let factor = f64::from(rng.range(50, 150)) / 100.0;
            if rng.draw(16) == 0 {
                f64::from(rng.wide_real())
            } else {
                g * factor
            }
        });
        accepted += u32::from(build(&v, &mut h));
    }
    writeln!(out, "{name} random accepted={accepted} {:016x}", h.0).unwrap();
}

fn builders(rng: &mut Rng, out: &mut String) {
    let diag = [
        0.5, -1.0, 2.0, 0.0, 0.04, 0.09, 0.25, 1.0, 0.4, 0.6, 0.1, 0.25,
    ];
    fits(rng, out, "diag_gaussian", diag, diag_fit);
    let full = [
        0.5, -1.0, 2.0, 0.0, 0.04, 0.01, 0.01, 0.09, 0.25, -0.1, -0.1, 1.0, 0.4, 0.6, 0.1, 0.01,
    ];
    fits(rng, out, "gaussian", full, full_fit);

    let mut h = Hash::new();
    for _ in 0..1000 {
        let w: [[f32; 4]; 2] = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                if rng.draw(2) == 0 {
                    rng.wide_real()
                } else {
                    rng.range(-1000, 1000) as f32 / 256.0
                }
            })
        });
        let Int4Weights { codes, scales } = quantize_int4_per_channel(&w);
        for (codes, scale) in codes.into_iter().zip(scales) {
            for c in codes {
                h.add_i(c);
            }
            h.add(bits(scale));
        }
    }
    h.print(out, "int4");

    let mut h = Hash::new();
    for _ in 0..200 {
        let Ok(table) = build_softmax_exp_lut(rng.wide_real()) else {
            h.refuse();
            continue;
        };
        for v in table {
            h.add_i(v);
        }
    }
    h.print(out, "softmax_exp");

    let mut h = Hash::new();
    for _ in 0..200 {
        let input = f64::from(rng.wide_real());
        let zp = rng.range(-32768, 32767);
        let output = f64::from(rng.wide_real());
        let Ok(table) = build_lut(input, zp, output, |x| x) else {
            h.refuse();
            continue;
        };
        for v in table {
            h.add_i(v);
        }
    }
    h.print(out, "lut16");
}

/// Ranges and weight scales, with NaNs and values so small that a scale would be 0.
fn ranges(rng: &mut Rng, out: &mut String) {
    let (mut observed, mut symmetric, mut channels) = (Hash::new(), Hash::new(), Hash::new());
    for _ in 0..4000 {
        let w: [[f32; 4]; 2] = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                let kind = rng.draw(8);
                let x = rng.wide_real();
                let tiny = rng.range(-9, 9) as f32 * f32::from_bits(1);
                if kind < 2 { x } else { tiny }
            })
        });
        let qmax = if rng.draw(8) == 0 {
            rng.range(-1, 1)
        } else {
            127
        };
        let mut range = RangeObserver::new();
        range.observe_all(&w[0]);
        let (lo, hi) = (range.min_value, range.max_value);
        observed.add(bits(lo));
        observed.add(bits(hi));
        for (h, fitted) in [
            (&mut observed, affine_params_asymmetric(lo, hi, -128..=127)),
            (&mut symmetric, affine_params_symmetric(lo, hi, 127)),
        ] {
            match fitted {
                Ok(Quantization { scale, zero_point }) => {
                    h.add(bits(scale));
                    h.add_i(zero_point);
                }
                Err(_) => h.refuse(),
            }
        }
        for scale in per_channel_symmetric_scales(&w, qmax) {
            channels.add(bits(scale));
        }
    }
    observed.print(out, "observed_range");
    symmetric.print(out, "symmetric");
    channels.print(out, "channel_scales");
}

#[test]
fn host_values_sweep_matches_cpp() {
    let mut rng = Rng(0x4057_17A1);
    let mut out = String::new();
    edges(&mut out);
    grids(&mut rng, &mut out);
    layers(&mut rng, &mut out);
    formats::<Q8_8>(&mut rng, &mut out, "q8.8");
    formats::<Q16_16>(&mut rng, &mut out, "q16.16");
    formats::<QValue<i16, 15>>(&mut rng, &mut out, "q1.15");
    formats::<QValue<i32, 8>>(&mut rng, &mut out, "q24.8");
    builders(&mut rng, &mut out);
    ranges(&mut rng, &mut out);

    let golden = include_str!("golden/host_values/stdout.txt");
    let differing: Vec<_> = out
        .lines()
        .zip(golden.lines())
        .filter(|(got, want)| got != want)
        .collect();
    assert!(differing.is_empty(), "(got, want): {differing:#?}");
    assert_eq!(out.lines().count(), golden.lines().count());
}
