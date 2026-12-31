// tinymind (C++)'s int8 self-attention layers (cpp/qattention1d.hpp,
// cpp/qattention_softmax.hpp, cpp/qcausalattention1d.hpp,
// cpp/qcausalattention_softmax.hpp, cpp/qkvcache.hpp, cpp/qmha.hpp), its
// cross-attention layers (cpp/qcrossattention.hpp) and their builders. tests/golden/attention/stdout.txt is the output of
// scripts/cpp/attention_sweep.cpp, which draws the same inputs from the same
// generator, in the same order; scripts/compare-with-cpp.sh rebuilds it and
// checks the golden is current. See that program for what the cases cover.

#![cfg(feature = "std")]

use std::fmt::Write as _;

use tinymind::int8::calibration::{attention_inv_sqrt, build_softmax_exp_lut, quantize_multiplier};
use tinymind::int8::{
    QAttention1D, QAttentionScratch, QAttentionSoftmax1D, QAttentionSoftmaxScratch,
    QCausalAttention1D, QCausalAttentionSoftmax1D, QCausalSoftmaxScratch, QCrossAttention1D,
    QCrossAttentionScratch, QCrossAttentionSoftmax1D, QCrossSoftmaxScratch, QLinearKvState,
    QMultiHeadLinearAttention1D, QSoftmaxKvCache, Requantizer, SOFTMAX_EXP_LUT_SIZE,
};

fn fixed_requantizer(shift: i32, qmin: i8, qmax: i8) -> Requantizer {
    Requantizer {
        multiplier: i32::MAX,
        shift,
        zero_point: 0,
        qmin,
        qmax,
    }
}

/// 40,000 tokens with the projections at their ends (see the C++ program).
fn causal_long(up: bool, out: &mut String) {
    let (high, low) = if up { (127, -128) } else { (-128, 127) };
    let mut a = QCausalAttention1D::<1, 1, 1> {
        weights: &[[[1]]; 3],
        biases: None,
        input_zero_point: 0,
        q_zero_point: 0,
        k_zero_point: -128,
        v_zero_point: low,
        kv_zero_point: 0,
        q_requantizer: fixed_requantizer(0, 1, 1),
        k_requantizer: fixed_requantizer(0, 127, 127),
        v_requantizer: fixed_requantizer(0, high, high),
        kv_requantizer: fixed_requantizer(24, -128, 127),
        output_requantizer: fixed_requantizer(0, -128, 127),
    };
    let mut state = QLinearKvState::new();
    let mut scratch = QAttentionScratch::new();
    let mut y = [0x55i8; 1];
    let mut h = Hash::new();
    let up = i32::from(up);
    for t in 1..=40_000 {
        if t == 39_999 {
            a.v_zero_point = high;
            a.v_requantizer = fixed_requantizer(0, low, low);
        }
        a.step(&[0], &mut state, &mut scratch, &mut y);
        h.bytes(&y);
        h.words(&state.kv[0]);
        if t == 1 || (33_024..=33_027).contains(&t) || t >= 39_998 {
            let (kv, y) = (state.kv[0][0], y[0]);
            writeln!(out, "causal_long up={up} t={t} state={kv} out={y}").unwrap();
        }
    }
    writeln!(out, "causal_long up={up} hash={:016x}", h.0).unwrap();
}

/// The `K^T V` sum of a sequence too long for an `i32` (the C++ refuses the
/// length): held at the end of the range, and exact below it.
#[test]
fn long_sequences_hold_the_kv_sum_in_range() {
    const N: usize = 33_026;
    fn kv(input: &[[i8; 1]; N], v_zero_point: i8, shift: i32) -> [i8; 2] {
        let any = |shift| fixed_requantizer(shift, -128, 127);
        let a = QAttention1D::<N, 1, 1> {
            weights: &[[[1]]; 3],
            biases: None,
            input_zero_point: 0,
            q_zero_point: 0,
            k_zero_point: -128,
            v_zero_point,
            kv_zero_point: 0,
            q_requantizer: any(0),
            k_requantizer: fixed_requantizer(0, 127, 127),
            v_requantizer: any(0),
            kv_requantizer: any(shift),
            output_requantizer: any(0),
        };
        let mut scratch = QAttentionScratch::new();
        a.forward(input, &mut scratch, &mut [[0; 1]; N]);
        let c = QCrossAttention1D::<1, N, 1, 1> {
            weights: a.weights,
            biases: None,
            q_input_zero_point: 0,
            kv_input_zero_point: 0,
            q_zero_point: 0,
            k_zero_point: a.k_zero_point,
            v_zero_point,
            kv_zero_point: 0,
            q_requantizer: a.q_requantizer,
            k_requantizer: a.k_requantizer,
            v_requantizer: a.v_requantizer,
            kv_requantizer: a.kv_requantizer,
            output_requantizer: a.output_requantizer,
        };
        let (mut k, mut v, mut cross) = ([[0; 1]; N], [[0; 1]; N], [[0; 1]; 1]);
        c.prefill(input, &mut k, &mut v, &mut cross);
        [scratch.kv[0][0], cross[0][0]]
    }
    // 33,026 * 255 * 255 = 2,147,515,650, past i32::MAX by 32,003.
    assert_eq!(kv(&[[127]; N], -128, 24), [127, 127]);
    assert_eq!(kv(&[[-128]; N], 127, 24), [-128, -128]);
    // Half the rows cancel the other half but for two: 2 * 255 * 127 / 2^11 is 31.6.
    let mut mixed = [[127i8]; N];
    mixed[..N / 2 - 1].fill([-127]);
    assert_eq!(kv(&mixed, 0, 11), [32, 32]);
}

/// The sums behind a softmax score (over the projection) and an output entry
/// (over the attended rows) when they are too long for an `i32`: held at the
/// end of the range. Every query, key, value and weight is at one end of the
/// range and its zero point at the other, so each product is 255 * 255. For
/// the weights that takes an `attn_qmin` above the zero point: a softmax's
/// weights add up to 512 at most, for any number of rows.
#[test]
fn long_softmax_sums_stay_in_range() {
    const N: usize = 33_026;
    let end = |q: i8| fixed_requantizer(0, q, q);
    let lut = build_softmax_exp_lut(0.1).unwrap();
    let shifted = fixed_requantizer(24, -128, 127);

    /// The three layers with the same parameters, `P` wide over `R` rows; the
    /// self-attention over one row (its scores are `S x S`).
    fn run<const P: usize, const R: usize>(
        lut: &[i32; SOFTMAX_EXP_LUT_SIZE],
        ends: [Requantizer; 3],
        shifted: Requantizer,
    ) -> [[i8; 2]; 3] {
        let [q_requantizer, k_requantizer, v_requantizer] = ends;
        let weights = Box::new([[[1i8; P]; 1]; 3]);
        let (mut q, mut out) = ([0i8; P], [0i8; P]);
        let mut cache = Box::new(QSoftmaxKvCache::<R, P>::new());
        let cross = QCrossAttentionSoftmax1D::<1, R, 1, P> {
            weights: &weights,
            biases: None,
            q_input_zero_point: 0,
            kv_input_zero_point: 0,
            q_zero_point: -128,
            k_zero_point: -128,
            v_zero_point: -128,
            attn_zero_point: -128,
            q_requantizer,
            k_requantizer,
            v_requantizer,
            score_requantizer: shifted,
            softmax_exp_lut: lut,
            attn_qmin: 127,
            attn_qmax: 127,
            output_requantizer: shifted,
        };
        let (mut score, mut attn) = ([0i8; R], [0i8; R]);
        cross.prefill(&[[0]; R], &mut cache);
        cross.query(&[0], &cache, &mut q, &mut score, &mut attn, &mut out);
        let crossed = [score[0], out[0]];
        // The cache is full: the token attends to its R rows.
        let causal = QCausalAttentionSoftmax1D::<1, 1, P, R> {
            weights: &weights,
            biases: None,
            input_zero_point: 0,
            q_zero_point: -128,
            k_zero_point: -128,
            v_zero_point: -128,
            attn_zero_point: -128,
            q_requantizer,
            k_requantizer,
            v_requantizer,
            score_requantizer: shifted,
            softmax_exp_lut: lut,
            attn_qmin: 127,
            attn_qmax: 127,
            output_requantizer: shifted,
        };
        let mut scratch = QCausalSoftmaxScratch::new();
        causal.step(&[0], &mut cache, &mut scratch, &mut out);
        let stepped = [scratch.score[0], out[0]];
        let own = QAttentionSoftmax1D::<1, 1, P> {
            weights: &weights,
            biases: None,
            input_zero_point: 0,
            q_zero_point: -128,
            k_zero_point: -128,
            v_zero_point: -128,
            attn_zero_point: -128,
            q_requantizer,
            k_requantizer,
            v_requantizer,
            score_requantizer: shifted,
            softmax_exp_lut: lut,
            attn_qmin: 127,
            attn_qmax: 127,
            output_requantizer: shifted,
        };
        let mut scratch = QAttentionSoftmaxScratch::new();
        own.forward(&[[0]], &mut scratch, std::array::from_mut(&mut out));
        [crossed, stepped, [scratch.score[0][0], out[0]]]
    }
    let ends = [end(127); 3];
    // One product is 255 * 255, which the shift of 24 rounds to 0; N of them
    // are past i32::MAX by 32,003, and one less than N still fits.
    assert_eq!(run::<N, 1>(&lut, ends, shifted), [[127, 0]; 3]);
    let rows = run::<1, N>(&lut, ends, shifted);
    assert_eq!(rows[..2], [[0, 127]; 2]);
    assert_eq!(run::<{ N - 1 }, 1>(&lut, ends, shifted), [[127, 0]; 3]);
}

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
    fn rows<const N: usize>(&mut self, count: usize) -> Vec<[i8; N]> {
        (0..count)
            .map(|_| core::array::from_fn(|_| self.i8(-128, 127)))
            .collect()
    }

    /// The C++ `requantizer`: calibrated for accumulators of magnitude
    /// `expected`, or wild.
    fn requantizer(
        &mut self,
        expected: f64,
        zp: i8,
        qmin: i8,
        qmax: i8,
        wild: bool,
    ) -> Requantizer {
        if wild {
            return Requantizer {
                multiplier: self.range(1 << 30, 0x7FFF_FFFF),
                shift: self.range(1, 24),
                zero_point: self.i8(-128, 127),
                qmin: self.i8(-128, 127),
                qmax: self.i8(-128, 127),
            };
        }
        let jitter = f64::from(self.range(50, 200)) / 100.0;
        let (multiplier, shift) = quantize_multiplier(48.0 / expected * jitter);
        Requantizer {
            multiplier,
            shift,
            zero_point: zp,
            qmin,
            qmax,
        }
    }

    fn exp_lut(&mut self, wild: bool, zero_table: bool) -> [i32; SOFTMAX_EXP_LUT_SIZE] {
        if zero_table {
            return [0; SOFTMAX_EXP_LUT_SIZE];
        }
        if !wild {
            let score_scale = self.range(1, 200) as f32 / 400.0;
            return build_softmax_exp_lut(score_scale).unwrap();
        }
        let zero = self.draw(4) == 0;
        core::array::from_fn(|_| {
            if zero || self.draw(4) == 0 {
                0
            } else {
                self.range(1, 1 << 30)
            }
        })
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
    fn bytes<'x>(&mut self, values: impl IntoIterator<Item = &'x i8>) {
        for &v in values {
            self.add(i32::from(v) as u32);
        }
    }
    fn words<'x>(&mut self, values: impl IntoIterator<Item = &'x i32>) {
        for &v in values {
            self.add(v as u32);
        }
    }
}

fn rails<'x>(values: impl IntoIterator<Item = &'x i8>) -> usize {
    values
        .into_iter()
        .filter(|&&v| v == -128 || v == 127)
        .count()
}

fn proj_acc(e: usize) -> f64 {
    5500.0 * (e as f64).sqrt()
}

fn prod_acc(n: usize) -> f64 {
    2300.0 * (n as f64).sqrt()
}

/// The C++ `Common`: weights, biases and zero points.
struct Common<const E: usize, const P: usize> {
    weights: [[[i8; P]; E]; 3],
    biases: [[i32; P]; 3],
    in_zp: i8,
    q_zp: i8,
    k_zp: i8,
    v_zp: i8,
}

impl<const E: usize, const P: usize> Common<E, P> {
    fn draw(rng: &mut Rng) -> Self {
        let weights = core::array::from_fn(|_| {
            core::array::from_fn(|_| core::array::from_fn(|_| rng.i8(-128, 127)))
        });
        let biases = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                if rng.1 && rng.draw(4) != 0 {
                    rng.near_end(20)
                } else {
                    rng.range(-20000, 20000)
                }
            })
        });
        Common {
            weights,
            biases,
            in_zp: rng.i8(-128, 127),
            q_zp: rng.i8(-30, 30),
            k_zp: rng.i8(-30, 30),
            v_zp: rng.i8(-30, 30),
        }
    }
}

fn first<const S: usize, const E: usize>(rows: &[[i8; E]]) -> [[i8; E]; S] {
    core::array::from_fn(|t| rows[t])
}

fn rq_text(r: &Requantizer) -> String {
    format!(
        "{}/{}/{}/{}/{}",
        r.multiplier, r.shift, r.zero_point, r.qmin, r.qmax
    )
}

/// One trial's linear-attention layer (shared by the linear, causal and
/// multi-head cases, whose draws are the same).
fn linear_layer<'a, const S: usize, const E: usize, const P: usize>(
    rng: &mut Rng,
    c: &'a Common<E, P>,
    trial: u32,
) -> QAttention1D<'a, S, E, P> {
    let wild = trial == 2;
    let kv_zero_point = rng.i8(-30, 30);
    let q_requantizer = rng.requantizer(proj_acc(E), c.q_zp, c.q_zp, 127, wild);
    let k_requantizer = rng.requantizer(proj_acc(E), c.k_zp, c.k_zp, 127, wild);
    let v_requantizer = rng.requantizer(proj_acc(E), c.v_zp, -128, 127, wild);
    let kv_requantizer = rng.requantizer(prod_acc(S), kv_zero_point, -128, 127, wild);
    let out_zp = rng.i8(-30, 30);
    let output_requantizer = rng.requantizer(prod_acc(P), out_zp, -128, 127, wild);
    QAttention1D {
        weights: &c.weights,
        biases: (trial != 1).then_some(&c.biases),
        input_zero_point: c.in_zp,
        q_zero_point: c.q_zp,
        k_zero_point: c.k_zp,
        v_zero_point: c.v_zp,
        kv_zero_point,
        q_requantizer,
        k_requantizer,
        v_requantizer,
        kv_requantizer,
        output_requantizer,
    }
}

fn linear<const S: usize, const E: usize, const P: usize>(rng: &mut Rng, out: &mut String) {
    for trial in 0..3 {
        let c = Common::<E, P>::draw(rng);
        let a = linear_layer::<S, E, P>(rng, &c, trial);
        let input: [[i8; E]; S] = first(&rng.rows::<E>(S));
        let mut scratch = QAttentionScratch::<S, P>::new();
        let mut y = [[0x55i8; P]; S];
        a.forward(&input, &mut scratch, &mut y);
        let mut h = Hash::new();
        h.bytes(y.iter().flatten());
        let mut hs = Hash::new();
        for m in [&scratch.q, &scratch.k, &scratch.v] {
            hs.bytes(m.iter().flatten());
        }
        hs.bytes(scratch.kv.iter().flatten());
        writeln!(
            out,
            "linear s={S} e={E} p={P} trial={trial} out_rq={} out0={} rails={} hash={:016x} scratch={:016x}",
            rq_text(&a.output_requantizer),
            y[0][0],
            rails(y.iter().flatten()),
            h.0,
            hs.0
        )
        .unwrap();
    }
}

/// The draws of a softmax layer after its `Common`.
struct SoftmaxParts {
    attn_zero_point: i8,
    rq: [Requantizer; 4],
    lut: [i32; SOFTMAX_EXP_LUT_SIZE],
    attn_qmin: i8,
    attn_qmax: i8,
    output: Requantizer,
}

fn softmax_parts<const E: usize, const P: usize>(
    rng: &mut Rng,
    c: &Common<E, P>,
    trial: u32,
) -> SoftmaxParts {
    let (wild, zero_table) = (trial == 2 || trial == 4, trial == 3);
    let attn_zero_point = if wild || zero_table {
        rng.i8(-128, 127)
    } else {
        -128
    };
    let mut q = rng.requantizer(proj_acc(E), c.q_zp, -128, 127, wild);
    let mut k = rng.requantizer(proj_acc(E), c.k_zp, -128, 127, wild);
    let v = rng.requantizer(proj_acc(E), c.v_zp, -128, 127, wild);
    let score_zp = rng.i8(-30, 30);
    let mut score = rng.requantizer(prod_acc(P), score_zp, -128, 127, wild);
    for r in [&mut q, &mut k, &mut score] {
        (r.qmin, r.qmax) = (-128, 127);
    }
    let lut = rng.exp_lut(wild, zero_table);
    let attn_qmin = if trial == 2 { rng.i8(-128, 127) } else { -128 };
    let attn_qmax = if trial == 2 { rng.i8(-128, 127) } else { 127 };
    let out_zp = rng.i8(-30, 30);
    let output = rng.requantizer(12000.0, out_zp, -128, 127, wild);
    SoftmaxParts {
        attn_zero_point,
        rq: [q, k, v, score],
        lut,
        attn_qmin,
        attn_qmax,
        output,
    }
}

fn softmax<const S: usize, const E: usize, const P: usize>(rng: &mut Rng, out: &mut String) {
    for trial in 0..5 {
        let c = Common::<E, P>::draw(rng);
        let s = softmax_parts(rng, &c, trial);
        let a = QAttentionSoftmax1D::<S, E, P> {
            weights: &c.weights,
            biases: (trial != 1).then_some(&c.biases),
            input_zero_point: c.in_zp,
            q_zero_point: c.q_zp,
            k_zero_point: c.k_zp,
            v_zero_point: c.v_zp,
            attn_zero_point: s.attn_zero_point,
            q_requantizer: s.rq[0],
            k_requantizer: s.rq[1],
            v_requantizer: s.rq[2],
            score_requantizer: s.rq[3],
            softmax_exp_lut: &s.lut,
            attn_qmin: s.attn_qmin,
            attn_qmax: s.attn_qmax,
            output_requantizer: s.output,
        };
        let input: [[i8; E]; S] = first(&rng.rows::<E>(S));
        let mut scratch = QAttentionSoftmaxScratch::<S, P>::new();
        let mut y = [[0x55i8; P]; S];
        a.forward(&input, &mut scratch, &mut y);
        let (mut h, mut hs, mut ha, mut hl) = (Hash::new(), Hash::new(), Hash::new(), Hash::new());
        h.bytes(y.iter().flatten());
        for m in [&scratch.q, &scratch.k, &scratch.v] {
            hs.bytes(m.iter().flatten());
        }
        hs.bytes(scratch.score.iter().flatten());
        ha.bytes(scratch.attn.iter().flatten());
        hl.words(&s.lut);
        writeln!(
            out,
            "softmax s={S} e={E} p={P} trial={trial} lut={:016x} attn0={} out0={} rails={} hash={:016x} attn={:016x} scratch={:016x}",
            hl.0,
            scratch.attn[0][0],
            y[0][0],
            rails(y.iter().flatten()),
            h.0,
            ha.0,
            hs.0
        )
        .unwrap();
    }
}

fn causal_linear<const S: usize, const E: usize, const P: usize>(rng: &mut Rng, out: &mut String) {
    const EXTRA: usize = 4;
    for trial in 0..3 {
        let c = Common::<E, P>::draw(rng);
        let l = linear_layer::<S, E, P>(rng, &c, trial);
        let a = QCausalAttention1D::<S, E, P> {
            weights: l.weights,
            biases: l.biases,
            input_zero_point: l.input_zero_point,
            q_zero_point: l.q_zero_point,
            k_zero_point: l.k_zero_point,
            v_zero_point: l.v_zero_point,
            kv_zero_point: l.kv_zero_point,
            q_requantizer: l.q_requantizer,
            k_requantizer: l.k_requantizer,
            v_requantizer: l.v_requantizer,
            kv_requantizer: l.kv_requantizer,
            output_requantizer: l.output_requantizer,
        };
        let rows = rng.rows::<E>(S + EXTRA);
        let mut state = QLinearKvState::<P> {
            kv: core::array::from_fn(|_| {
                core::array::from_fn(|_| rng.range(-1_000_000, 1_000_000))
            }),
        };
        let mut scratch = QAttentionScratch::<S, P>::new();
        let mut y = [[0x55i8; P]; S];
        a.forward(&first(&rows), &mut state, &mut scratch, &mut y);
        let (mut h, mut hs, mut hst) = (Hash::new(), Hash::new(), Hash::new());
        h.bytes(y.iter().flatten());
        for m in [&scratch.q, &scratch.k, &scratch.v] {
            hs.bytes(m.iter().flatten());
        }
        hs.bytes(scratch.kv.iter().flatten());
        hst.words(state.kv.iter().flatten());

        let mut s2 = QLinearKvState::<P>::new();
        let mut one = QAttentionScratch::<1, P>::new();
        let mut o1 = [0i8; P];
        let mut agree = true;
        let mut hx = Hash::new();
        for (t, x) in rows.iter().enumerate() {
            a.step(x, &mut s2, &mut one, &mut o1);
            if t < S {
                agree &= o1 == y[t];
            } else {
                hx.bytes(&o1);
            }
        }
        hx.words(s2.kv.iter().flatten());
        hx.bytes(one.kv.iter().flatten());
        writeln!(
            out,
            "causal s={S} e={E} p={P} trial={trial} out0={} rails={} hash={:016x} scratch={:016x} state={:016x} agree={} extra={:016x}",
            y[0][0],
            rails(y.iter().flatten()),
            h.0,
            hs.0,
            hst.0,
            u8::from(agree),
            hx.0
        )
        .unwrap();
    }
}

fn causal_softmax<const S: usize, const E: usize, const P: usize, const MAX: usize>(
    rng: &mut Rng,
    out: &mut String,
) {
    let extra = MAX - S + 2;
    for trial in 0..5 {
        let c = Common::<E, P>::draw(rng);
        let s = softmax_parts(rng, &c, trial);
        let a = QCausalAttentionSoftmax1D::<S, E, P, MAX> {
            weights: &c.weights,
            biases: (trial != 1).then_some(&c.biases),
            input_zero_point: c.in_zp,
            q_zero_point: c.q_zp,
            k_zero_point: c.k_zp,
            v_zero_point: c.v_zp,
            attn_zero_point: s.attn_zero_point,
            q_requantizer: s.rq[0],
            k_requantizer: s.rq[1],
            v_requantizer: s.rq[2],
            score_requantizer: s.rq[3],
            softmax_exp_lut: &s.lut,
            attn_qmin: s.attn_qmin,
            attn_qmax: s.attn_qmax,
            output_requantizer: s.output,
        };
        let rows = rng.rows::<E>(S + extra);
        let mut cache = QSoftmaxKvCache::<MAX, P>::new();
        let stale = rng.range(0, MAX as i32);
        for _ in 0..stale {
            let k: [i8; P] = core::array::from_fn(|_| rng.i8(-128, 127));
            let v: [i8; P] = core::array::from_fn(|_| rng.i8(-128, 127));
            let _ = cache.append(&k, &v);
        }
        let mut scratch = QCausalSoftmaxScratch::<S, P, MAX>::new();
        let mut y = [[0x55i8; P]; S];
        a.forward(&first(&rows), &mut cache, &mut scratch, &mut y);
        let (mut h, mut hs, mut hc) = (Hash::new(), Hash::new(), Hash::new());
        h.bytes(y.iter().flatten());
        for m in [&scratch.q, &scratch.k, &scratch.v] {
            hs.bytes(m.iter().flatten());
        }
        hs.bytes(&scratch.score);
        hs.bytes(&scratch.attn);
        hc.bytes(cache.k.iter().flatten());
        hc.bytes(cache.v.iter().flatten());
        let len = cache.len();

        let mut c2 = QSoftmaxKvCache::<MAX, P>::new();
        let mut one = QCausalSoftmaxScratch::<1, P, MAX>::new();
        let mut o1 = [0i8; P];
        let mut agree = true;
        let mut hx = Hash::new();
        for (t, x) in rows.iter().enumerate() {
            a.step(x, &mut c2, &mut one, &mut o1);
            if t < S {
                agree &= o1 == y[t];
            } else {
                hx.bytes(&o1);
            }
        }
        hx.bytes(c2.k.iter().flatten());
        hx.bytes(c2.v.iter().flatten());
        hx.bytes(&one.score);
        hx.bytes(&one.attn);
        let full = c2.append(&one.k[0], &one.v[0]).unwrap_or(MAX);
        writeln!(
            out,
            "causal_softmax s={S} e={E} p={P} max={MAX} trial={trial} out0={} rails={} hash={:016x} scratch={:016x} cache={:016x} len={len} agree={} extra={:016x} len2={} full={full}",
            y[0][0],
            rails(y.iter().flatten()),
            h.0,
            hs.0,
            hc.0,
            u8::from(agree),
            hx.0,
            c2.len()
        )
        .unwrap();
    }
}

fn mha<const S: usize, const E: usize, const D: usize, const H: usize, const TOTAL: usize>(
    rng: &mut Rng,
    out: &mut String,
) {
    for trial in 0..3 {
        let mut commons = Vec::with_capacity(H);
        let mut parts = Vec::with_capacity(H);
        for _ in 0..H {
            let c = Common::<E, D>::draw(rng);
            // The layer borrows `c`, so draw its parameters through a
            // temporary and rebuild it below.
            let l = linear_layer::<S, E, D>(rng, &c, trial);
            parts.push((
                l.kv_zero_point,
                [
                    l.q_requantizer,
                    l.k_requantizer,
                    l.v_requantizer,
                    l.kv_requantizer,
                    l.output_requantizer,
                ],
            ));
            commons.push(c);
        }
        let m = QMultiHeadLinearAttention1D::<S, E, D, H, TOTAL> {
            heads: core::array::from_fn(|h| {
                let (c, (kv_zero_point, rq)) = (&commons[h], parts[h]);
                QAttention1D {
                    weights: &c.weights,
                    biases: (trial != 1).then_some(&c.biases),
                    input_zero_point: c.in_zp,
                    q_zero_point: c.q_zp,
                    k_zero_point: c.k_zp,
                    v_zero_point: c.v_zp,
                    kv_zero_point,
                    q_requantizer: rq[0],
                    k_requantizer: rq[1],
                    v_requantizer: rq[2],
                    kv_requantizer: rq[3],
                    output_requantizer: rq[4],
                }
            }),
        };
        let input: [[i8; E]; S] = first(&rng.rows::<E>(S));
        let mut scratch = QAttentionScratch::<S, D>::new();
        let mut head_out = [[0i8; D]; S];
        let mut y = [[0x55i8; TOTAL]; S];
        m.forward(&input, &mut scratch, &mut head_out, &mut y);
        let (mut h, mut hs) = (Hash::new(), Hash::new());
        h.bytes(y.iter().flatten());
        for mat in [&scratch.q, &scratch.k, &scratch.v] {
            hs.bytes(mat.iter().flatten());
        }
        hs.bytes(scratch.kv.iter().flatten());
        hs.bytes(head_out.iter().flatten());
        writeln!(
            out,
            "mha s={S} e={E} d={D} h={H} trial={trial} out0={} rails={} hash={:016x} scratch={:016x}",
            y[0][0],
            rails(y.iter().flatten()),
            h.0,
            hs.0
        )
        .unwrap();
    }
}

fn builders(rng: &mut Rng, out: &mut String) {
    for c in 0..40 {
        let scale = match rng.draw(4) {
            0 => rng.range(1, 1000) as f32 / 100_000.0,
            1 => rng.range(1, 1000) as f32 / 1000.0,
            2 => rng.range(1, 100) as f32 / 10.0,
            _ => 0.0,
        };
        let Ok(lut) = build_softmax_exp_lut(scale) else {
            writeln!(out, "exp_lut case={c} refused").unwrap();
            continue;
        };
        let mut h = Hash::new();
        h.words(&lut);
        writeln!(
            out,
            "exp_lut case={c} first={} mid={} last={} hash={:016x}",
            lut[0], lut[128], lut[255], h.0
        )
        .unwrap();
    }
    let mut h = Hash::new();
    for n in 1..=300 {
        let u = attention_inv_sqrt(n).to_bits();
        h.add(u as u32);
        h.add((u >> 32) as u32);
    }
    writeln!(out, "inv_sqrt hash={:016x}", h.0).unwrap();
}

fn cross_linear<const DEC: usize, const ENC: usize, const E: usize, const P: usize>(
    rng: &mut Rng,
    out: &mut String,
) {
    for trial in 0..3 {
        let c = Common::<E, P>::draw(rng);
        let kv_input_zero_point = rng.i8(-128, 127);
        // The same draws as a self-attention layer over the memory.
        let l = linear_layer::<ENC, E, P>(rng, &c, trial);
        let a = QCrossAttention1D::<DEC, ENC, E, P> {
            weights: l.weights,
            biases: l.biases,
            q_input_zero_point: c.in_zp,
            kv_input_zero_point,
            q_zero_point: l.q_zero_point,
            k_zero_point: l.k_zero_point,
            v_zero_point: l.v_zero_point,
            kv_zero_point: l.kv_zero_point,
            q_requantizer: l.q_requantizer,
            k_requantizer: l.k_requantizer,
            v_requantizer: l.v_requantizer,
            kv_requantizer: l.kv_requantizer,
            output_requantizer: l.output_requantizer,
        };
        let dec = rng.rows::<E>(DEC + 1);
        let memory: [[i8; E]; ENC] = first(&rng.rows::<E>(ENC));
        let mut scratch = QCrossAttentionScratch::<DEC, ENC, P>::new();
        let mut y = [[0x55i8; P]; DEC];
        a.forward(&first(&dec), &memory, &mut scratch, &mut y);
        let (mut q1, mut o1) = ([0i8; P], [0i8; P]);
        a.query(&dec[DEC], &scratch.kv, &mut q1, &mut o1);
        let (mut h, mut hs, mut hx) = (Hash::new(), Hash::new(), Hash::new());
        h.bytes(y.iter().flatten());
        hs.bytes(scratch.q.iter().flatten());
        hs.bytes(scratch.k.iter().flatten());
        hs.bytes(scratch.v.iter().flatten());
        hs.bytes(scratch.kv.iter().flatten());
        hx.bytes(&q1);
        hx.bytes(&o1);
        writeln!(
            out,
            "cross dec={DEC} enc={ENC} e={E} p={P} trial={trial} out_rq={} out0={} rails={} hash={:016x} scratch={:016x} extra={:016x}",
            rq_text(&a.output_requantizer),
            y[0][0],
            rails(y.iter().flatten()),
            h.0,
            hs.0,
            hx.0
        )
        .unwrap();
    }
}

fn cross_softmax<const DEC: usize, const ENC: usize, const E: usize, const P: usize>(
    rng: &mut Rng,
    out: &mut String,
) {
    for trial in 0..5 {
        let c = Common::<E, P>::draw(rng);
        let kv_input_zero_point = rng.i8(-128, 127);
        let s = softmax_parts(rng, &c, trial);
        let a = QCrossAttentionSoftmax1D::<DEC, ENC, E, P> {
            weights: &c.weights,
            biases: (trial != 1).then_some(&c.biases),
            q_input_zero_point: c.in_zp,
            kv_input_zero_point,
            q_zero_point: c.q_zp,
            k_zero_point: c.k_zp,
            v_zero_point: c.v_zp,
            attn_zero_point: s.attn_zero_point,
            q_requantizer: s.rq[0],
            k_requantizer: s.rq[1],
            v_requantizer: s.rq[2],
            score_requantizer: s.rq[3],
            softmax_exp_lut: &s.lut,
            attn_qmin: s.attn_qmin,
            attn_qmax: s.attn_qmax,
            output_requantizer: s.output,
        };
        let dec = rng.rows::<E>(DEC + 1);
        let memory: [[i8; E]; ENC] = first(&rng.rows::<E>(ENC));
        let mut cache = QSoftmaxKvCache::<ENC, P>::new();
        let stale = rng.range(0, ENC as i32);
        for _ in 0..stale {
            let k: [i8; P] = core::array::from_fn(|_| rng.i8(-128, 127));
            let v: [i8; P] = core::array::from_fn(|_| rng.i8(-128, 127));
            let _ = cache.append(&k, &v);
        }
        let mut scratch = QCrossSoftmaxScratch::<DEC, ENC, P>::new();
        let mut y = [[0x55i8; P]; DEC];
        a.forward(&first(&dec), &memory, &mut cache, &mut scratch, &mut y);
        let (mut h, mut hs, mut hc) = (Hash::new(), Hash::new(), Hash::new());
        h.bytes(y.iter().flatten());
        hs.bytes(scratch.q.iter().flatten());
        hs.bytes(&scratch.score);
        hs.bytes(&scratch.attn);
        hc.bytes(cache.k.iter().flatten());
        hc.bytes(cache.v.iter().flatten());
        let mut partial = QSoftmaxKvCache::<ENC, P>::new();
        let part = rng.range(0, ENC as i32);
        for row in 0..part as usize {
            let _ = partial.append(&cache.k[row], &cache.v[row]);
        }
        let (mut q1, mut o1) = ([0i8; P], [0i8; P]);
        let QCrossSoftmaxScratch { score, attn, .. } = &mut scratch;
        a.query(&dec[DEC], &partial, &mut q1, score, attn, &mut o1);
        let mut hx = Hash::new();
        hx.bytes(&q1);
        hx.bytes(&scratch.score);
        hx.bytes(&scratch.attn);
        hx.bytes(&o1);
        writeln!(
            out,
            "cross_softmax dec={DEC} enc={ENC} e={E} p={P} trial={trial} attn0={} out0={} rails={} hash={:016x} scratch={:016x} cache={:016x} len={} part={part} extra={:016x}",
            scratch.attn[0],
            y[0][0],
            rails(y.iter().flatten()),
            h.0,
            hs.0,
            hc.0,
            cache.len(),
            hx.0
        )
        .unwrap();
    }
}

#[test]
fn attention_matches_cpp() {
    let mut rng = Rng(0xA77E_0001, false);
    let mut out = String::new();
    let r = &mut rng;
    let o = &mut out;
    linear::<1, 1, 1>(r, o);
    linear::<4, 8, 4>(r, o);
    linear::<3, 5, 7>(r, o);
    linear::<8, 16, 8>(r, o);
    linear::<6, 3, 5>(r, o);
    linear::<16, 4, 2>(r, o);
    softmax::<1, 8, 4>(r, o);
    softmax::<4, 4, 4>(r, o);
    softmax::<3, 2, 8>(r, o);
    softmax::<8, 3, 2>(r, o);
    softmax::<16, 8, 8>(r, o);
    softmax::<5, 7, 3>(r, o);
    causal_linear::<1, 1, 1>(r, o);
    causal_linear::<4, 8, 4>(r, o);
    causal_linear::<7, 5, 3>(r, o);
    causal_linear::<16, 4, 6>(r, o);
    causal_softmax::<1, 2, 2, 1>(r, o);
    causal_softmax::<4, 8, 4, 4>(r, o);
    causal_softmax::<5, 3, 6, 7>(r, o);
    causal_softmax::<12, 4, 3, 12>(r, o);
    causal_softmax::<3, 5, 2, 4>(r, o);
    mha::<2, 4, 2, 2, 4>(r, o);
    mha::<3, 3, 4, 2, 8>(r, o);
    mha::<1, 6, 2, 3, 6>(r, o);
    mha::<4, 2, 3, 2, 6>(r, o);
    mha::<8, 8, 4, 4, 16>(r, o);
    builders(r, o);
    cross_linear::<1, 1, 1, 1>(r, o);
    cross_linear::<4, 6, 8, 4>(r, o);
    cross_linear::<3, 5, 2, 7>(r, o);
    cross_linear::<8, 3, 16, 8>(r, o);
    cross_linear::<2, 16, 4, 2>(r, o);
    cross_softmax::<1, 1, 1, 1>(r, o);
    cross_softmax::<1, 1, 8, 4>(r, o);
    cross_softmax::<4, 6, 4, 4>(r, o);
    cross_softmax::<3, 8, 2, 8>(r, o);
    cross_softmax::<8, 3, 3, 2>(r, o);
    cross_softmax::<5, 16, 8, 8>(r, o);
    cross_softmax::<2, 7, 7, 3>(r, o);
    causal_long(true, o);
    causal_long(false, o);

    // Projections whose sums pass the ends of `i32`.
    r.1 = true;
    o.push_str("limit\n");
    linear::<4, 8, 4>(r, o);
    linear::<8, 16, 8>(r, o);
    softmax::<4, 4, 4>(r, o);
    softmax::<16, 8, 8>(r, o);
    causal_linear::<4, 8, 4>(r, o);
    causal_softmax::<4, 8, 4, 4>(r, o);
    mha::<3, 3, 4, 2, 8>(r, o);
    cross_linear::<4, 6, 8, 4>(r, o);
    cross_softmax::<4, 6, 4, 4>(r, o);

    let golden = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/attention/stdout.txt"
    ))
    .unwrap();
    for (n, (ours, theirs)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(ours, theirs, "line {}", n + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
    assert!(!out.contains("agree=0"), "step() and forward() disagree");
}
