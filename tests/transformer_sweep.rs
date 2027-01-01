// tinymind (C++)'s transformer building blocks: the inverse square root and
// layer norm (cpp/qlayernorm.hpp), the token embedding (cpp/qembedding.hpp),
// the positional encoding (cpp/qpositional.hpp) and their host builders.
// tests/golden/transformer/stdout.txt is the output of
// scripts/cpp/transformer_sweep.cpp, which draws the same inputs from the same
// generator, in the same order; scripts/compare-with-cpp.sh rebuilds it and
// checks the golden is current. See that program for what the cases cover.

#![cfg(feature = "std")]

use std::fmt::Write as _;

use tinymind::int8::calibration::{
    build_add, build_layer_norm_output_params, quantize_layer_norm_beta,
    quantize_layer_norm_epsilon, quantize_layer_norm_gamma, sinusoidal_positional_table,
};
use tinymind::int8::{
    Multiplier, QEmbedding, QLayerNorm1D, QPositionalEncoding1D, Quantization, Requantizer,
    inv_sqrt_q30,
};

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
        lo.wrapping_add(self.draw(hi.wrapping_sub(lo).wrapping_add(1) as u32) as i32)
    }
    fn i8(&mut self, lo: i32, hi: i32) -> i8 {
        self.range(lo, hi) as i8
    }
    /// A positive scale in [0.00125, 0.25].
    fn scale(&mut self) -> f32 {
        self.range(50, 10000) as f32 / 40000.0
    }
}

/// FNV-1a over 32-bit words, little-endian bytes (the C++ `Hash`).
struct Hash(u64);

impl Hash {
    fn new() -> Self {
        Hash(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, v: u32) {
        for b in v.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn add_i8(&mut self, v: i8) {
        self.add(i32::from(v) as u32);
    }
}

fn inv_sqrt(rng: &mut Rng, out: &mut String) {
    let mut edges = vec![0u32, 0xFFFF_FFFF, 0xFFFF_FFFE];
    for k in (0..32).step_by(3) {
        let p = 1u32 << k;
        edges.push(p);
        edges.push(p + 1);
        if p > 1 {
            edges.push(p - 1);
        }
    }
    for x in edges {
        writeln!(out, "inv_sqrt x={x} r={}", inv_sqrt_q30(x)).unwrap();
    }
    let mut h = Hash::new();
    for _ in 0..4000 {
        let x = if rng.draw(2) == 0 {
            rng.draw(4096)
        } else {
            rng.next()
        };
        h.add(x);
        h.add(inv_sqrt_q30(x));
    }
    writeln!(out, "inv_sqrt random hash={:016x}", h.0).unwrap();
}

fn layer_norm<const R: usize, const F: usize>(
    rng: &mut Rng,
    cases: usize,
    saturating: bool,
    out: &mut String,
) {
    for c in 0..cases {
        let mut gamma = [0i16; F];
        let mut beta = [0i32; F];
        for i in 0..F {
            gamma[i] = rng.range(-32768, 32767) as i16;
            beta[i] = if rng.1 && rng.draw(4) != 0 {
                rng.near_end(24)
            } else if saturating {
                0
            } else if rng.draw(4) == 0 {
                rng.range(-(1 << 29) + 1, (1 << 29) - 1)
            } else {
                rng.range(-100, 100)
            };
        }
        let epsilon_q = match rng.draw(4) {
            0 => rng.range(-50, 0),
            1 => rng.range(1, 8),
            2 => rng.range(1, 100_000),
            _ => rng.range(0x7FFF_0000, 0x7FFF_FFFF),
        };
        let output_multiplier = rng.range(1 << 30, 0x7FFF_FFFF);
        let output_shift = if rng.1 {
            rng.range(-31, 12)
        } else if saturating {
            rng.range(-3, 0)
        } else if rng.draw(4) == 0 {
            rng.range(1, 31)
        } else {
            rng.range(20, 26)
        };
        let output_zero_point = if saturating { 0 } else { rng.i8(-128, 127) };
        let (qmin, qmax) = match rng.draw(8) {
            0 => {
                let q = rng.i8(-128, 127);
                (q, q)
            }
            1 => (rng.i8(-10, 127), rng.i8(-128, 10)),
            2 | 3 => (rng.i8(-128, 0), rng.i8(0, 127)),
            _ => (-128, 127),
        };
        let ln = QLayerNorm1D {
            gamma: &gamma,
            beta: &beta,
            epsilon_q,
            output_multiplier,
            output_shift,
            output_zero_point,
            qmin,
            qmax,
        };
        let mut input = [[0i8; F]; R];
        for row in &mut input {
            let kind = rng.draw(6);
            let constant = rng.i8(-128, 127);
            let at = rng.draw(F as u32) as usize;
            let far = rng.i8(-128, 127);
            for (i, x) in row.iter_mut().enumerate() {
                *x = match kind {
                    0 => constant,
                    5 => {
                        if i == at {
                            far
                        } else {
                            constant
                        }
                    }
                    1 => {
                        if rng.draw(2) == 0 {
                            -128
                        } else {
                            127
                        }
                    }
                    // C++ `int8_t(constant + range(-2, 2) / 2)`: int division,
                    // then a wrapping narrow.
                    2 => (i32::from(constant) + rng.range(-2, 2) / 2) as i8,
                    _ => rng.i8(-128, 127),
                };
            }
        }
        let mut output = [[0x55i8; F]; R];
        ln.forward(&input, &mut output);
        let mut h = Hash::new();
        let mut clamped = 0;
        for &y in output.iter().flatten() {
            h.add_i8(y);
            clamped += i32::from(y == qmin || y == qmax);
        }
        writeln!(
            out,
            "layernorm r={R} f={F}{} case={c} eps={epsilon_q} m={output_multiplier} s={output_shift} zp={output_zero_point} range={qmin}..{qmax} out={} clamped={clamped} hash={:016x}",
            if saturating { " saturating" } else { "" },
            output[0][0],
            h.0
        )
        .unwrap();
    }
}

fn embedding<const V: usize, const E: usize>(rng: &mut Rng, cases: usize, out: &mut String) {
    for c in 0..cases {
        let mut table = [[0i8; E]; V];
        for x in table.iter_mut().flatten() {
            *x = rng.i8(-128, 127);
        }
        let rq = Requantizer {
            multiplier: rng.range(1 << 30, 0x7FFF_FFFF),
            shift: rng.range(-31, 31),
            zero_point: rng.i8(-128, 127),
            qmin: rng.i8(-128, 0),
            qmax: rng.i8(0, 127),
        };
        let requantize = rng.draw(2) == 0;
        let emb = QEmbedding {
            table: &table,
            requantizer: requantize.then_some(rq),
        };
        let len = rng.draw(13) as usize;
        let tokens: Vec<i32> = (0..len).map(|_| rng.draw(V as u32) as i32).collect();
        let mut output = [[0i8; E]; 12]; // rows without a token stay as they are
        emb.forward(&tokens, &mut output).unwrap();
        let mut h = Hash::new();
        for &y in output.iter().flatten() {
            h.add_i8(y);
        }
        writeln!(
            out,
            "embedding v={V} e={E} case={c} rq={} len={len} hash={:016x}",
            u8::from(requantize),
            h.0
        )
        .unwrap();
    }
}

fn positional<const S: usize, const E: usize>(rng: &mut Rng, cases: usize, out: &mut String) {
    for c in 0..cases {
        let (sa, sb, so) = (rng.scale(), rng.scale(), rng.scale());
        let (za, zb, zo) = (
            rng.range(-128, 127),
            rng.range(-128, 127),
            rng.range(-128, 127),
        );
        let (qmin, qmax) = (rng.range(-128, 0), rng.range(0, 127));
        let adder = build_add(
            Quantization::new(sa, za),
            Quantization::new(sb, zb),
            Quantization::new(so, zo),
            qmin..=qmax,
        )
        .unwrap();
        let mut table = [[0i8; E]; S];
        let mut input = [[0i8; E]; S];
        for (t, x) in table.iter_mut().flatten().zip(input.iter_mut().flatten()) {
            *t = rng.i8(-128, 127);
            *x = rng.i8(-128, 127);
        }
        let pe = QPositionalEncoding1D {
            table: &table,
            adder,
        };
        let mut output = [[0x55i8; E]; S];
        pe.forward(&input, &mut output);
        let mut h = Hash::new();
        for &y in output.iter().flatten() {
            h.add_i8(y);
        }
        let rq = adder.output_requantizer;
        writeln!(
            out,
            "positional s={S} e={E} case={c} a={}/{} b={}/{} out={}/{} hash={:016x}",
            adder.input_a_multiplier,
            adder.input_a_shift,
            adder.input_b_multiplier,
            adder.input_b_shift,
            rq.multiplier,
            rq.shift,
            h.0
        )
        .unwrap();
    }
}

fn builders(rng: &mut Rng, out: &mut String) {
    for c in 0..40 {
        let mut g = [0f32; 4];
        let mut b = [0f32; 4];
        for i in 0..4 {
            g[i] = rng.range(-300_000, 300_000) as f32 / 100_000.0;
            b[i] = rng.range(-200_000, 200_000) as f32 / 1000.0;
        }
        let (mut gq, mut bq) = ([0i16; 4], [0i32; 4]);
        let so = rng.scale();
        quantize_layer_norm_gamma(&g, &mut gq);
        quantize_layer_norm_beta(&b, so, &mut bq).unwrap();
        let Multiplier {
            multiplier: m,
            shift: s,
        } = build_layer_norm_output_params(so).unwrap();
        let (eps, si) = match rng.draw(4) {
            0 => (1e-5, rng.scale()),
            1 => (rng.range(0, 1000) as f32 / 1000.0, rng.scale()),
            2 => (1e-5, 0.0),
            _ => (0.5, -rng.scale()),
        };
        let e = match quantize_layer_norm_epsilon(eps, si) {
            Ok(e) => e.to_string(),
            Err(_) => "refused".into(),
        };
        writeln!(
            out,
            "builders case={c} gamma={},{},{},{} beta={},{},{},{} out={m}/{s} eps={e}",
            gq[0], gq[1], gq[2], gq[3], bq[0], bq[1], bq[2], bq[3]
        )
        .unwrap();
    }
    let mut table = vec![0f32; 128 * 64];
    for (seq, dim) in [(1, 1), (4, 8), (16, 64), (7, 5), (50, 3), (128, 32)] {
        let n = seq * dim;
        sinusoidal_positional_table(seq, dim, &mut table);
        let mut h = Hash::new();
        for x in &table[..n] {
            h.add(x.to_bits());
        }
        writeln!(
            out,
            "sinusoidal seq={seq} dim={dim} last={:08x} hash={:016x}",
            table[n - 1].to_bits(),
            h.0
        )
        .unwrap();
    }
}

#[test]
fn transformer_blocks_match_cpp() {
    let mut rng = Rng(0x7A5F_0C31, false);
    let mut out = String::new();
    inv_sqrt(&mut rng, &mut out);
    layer_norm::<1, 1>(&mut rng, 8, false, &mut out);
    layer_norm::<1, 2>(&mut rng, 12, false, &mut out);
    layer_norm::<2, 3>(&mut rng, 16, false, &mut out);
    layer_norm::<3, 8>(&mut rng, 20, false, &mut out);
    layer_norm::<4, 16>(&mut rng, 20, false, &mut out);
    layer_norm::<2, 32>(&mut rng, 16, false, &mut out);
    layer_norm::<1, 64>(&mut rng, 12, false, &mut out);
    layer_norm::<5, 7>(&mut rng, 16, false, &mut out);
    layer_norm::<2, 8>(&mut rng, 10, true, &mut out);
    layer_norm::<1, 33>(&mut rng, 6, true, &mut out);
    embedding::<5, 4>(&mut rng, 8, &mut out);
    embedding::<16, 8>(&mut rng, 8, &mut out);
    embedding::<3, 1>(&mut rng, 6, &mut out);
    embedding::<1, 3>(&mut rng, 4, &mut out);
    positional::<4, 8>(&mut rng, 8, &mut out);
    positional::<1, 1>(&mut rng, 4, &mut out);
    positional::<6, 3>(&mut rng, 6, &mut out);
    builders(&mut rng, &mut out);

    // Sums past the ends of `i32`.
    rng.1 = true;
    out.push_str("limit\n");
    layer_norm::<1, 1>(&mut rng, 6, false, &mut out);
    layer_norm::<3, 8>(&mut rng, 16, false, &mut out);
    layer_norm::<2, 32>(&mut rng, 10, false, &mut out);

    let golden = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/transformer/stdout.txt"
    ))
    .unwrap();
    for (n, (ours, theirs)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(ours, theirs, "line {}", n + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}

/// A token outside the table gets the code for 0 and makes `forward` return
/// false; the rows around it are still written.
#[test]
fn out_of_range_tokens_get_the_code_for_zero() {
    let table = [[1i8, 2], [3, 4]];
    let emb = QEmbedding {
        table: &table,
        requantizer: None,
    };
    let mut output = [[9i8; 2]; 4];
    assert!(emb.forward(&[1, -1, 2, 0], &mut output).is_err());
    assert_eq!(output, [[3, 4], [0, 0], [0, 0], [1, 2]]);
    assert!(emb.forward(&[1, 0], &mut output).is_ok());
}
