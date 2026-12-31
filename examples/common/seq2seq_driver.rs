//! The int8 encoder-decoder transformer examples' program, shared by
//! `examples/seq2seq_int8.rs`, `examples/seq2seq_softmax_int8.rs` and
//! `tests/transformer_examples_golden.rs` (which runs it in-process against
//! the C++ goldens). Port of tinymind (C++) `examples/seq2seq_int8` and
//! `examples/seq2seq_softmax_int8`.
//!
//! Source tokens go through an encoder block (linear attention) into a
//! memory; target tokens through a decoder block: causal self-attention,
//! cross-attention to the memory, a feed-forward network, each behind a
//! layer norm and a residual add. The decoder's attention is linear or
//! softmax. The causal self-attention also runs one token at a time from
//! an empty state or cache, which must reproduce the full-sequence pass
//! byte for byte. The same model runs in float as a reference.

use std::io::{self, Write};
use std::path::Path;

use tinymind::int8::calibration::{
    RangeObserver, affine_params_asymmetric, attention_inv_sqrt, build_add, build_requantizer,
    build_softmax_exp_lut, dequantize, quantize_multiplier, sinusoidal_positional_table,
};
use tinymind::int8::{
    QAdd, QAttention1D, QAttentionScratch, QCausalAttention1D, QCausalAttentionSoftmax1D,
    QCausalSoftmaxScratch, QCrossAttention1D, QCrossAttentionScratch, QCrossAttentionSoftmax1D,
    QCrossSoftmaxScratch, QDense, QEmbedding, QLayerNorm1D, QLinearKvState, QPositionalEncoding1D,
    QSoftmaxKvCache, Requantizer, SOFTMAX_EXP_LUT_SIZE, qrelu,
};

#[path = "transformer_parts.rs"]
mod parts;

use parts::{
    AttentionWeights, DenseWeights, Grid, LN_EPS, LayerNormTables, add, dense, grid, kv_matrix,
    layer_norm, linear_attention, max_abs_diff, projections, quantize_all, query_kv, range_line,
    relu, rows, softmax_rows, wave,
};

/// Shared source and target vocabulary.
const VOCAB: usize = 16;
/// Source (encoder) sequence length.
const SENC: usize = 6;
/// Target (decoder) sequence length.
const SDEC: usize = 6;
/// Model width (= the attention projection width).
const E: usize = 8;
/// Feed-forward inner width.
const F: usize = 16;
/// Source/target pairs.
const NUM_INPUTS: usize = 6;

const ENC: usize = SENC * E;
const DEC: usize = SDEC * E;

/// The grid of the int8 softmax's attention weights: 1/256, zero point -128.
const ATTN_PROB_SCALE: f32 = 1.0 / 256.0;

/// The decoder's attention.
// Each example binary constructs one variant.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq)]
pub enum Attention {
    /// Linear (ReLU-kernel), `seq2seq_int8`.
    Linear,
    /// Softmax, `seq2seq_softmax_int8`.
    Softmax,
}

impl Attention {
    fn name(self) -> &'static str {
        match self {
            Attention::Linear => "seq2seq_int8",
            Attention::Softmax => "seq2seq_softmax_int8",
        }
    }
}

/// The real weights (layer norms with gamma 1 and beta 0; zero biases but
/// the softmax decoder's attention biases).
struct Weights {
    e_attn: Vec<f32>,
    e_ff1: Vec<f32>,
    e_ff2: Vec<f32>,
    d_self: Vec<f32>,
    d_self_b: Vec<f32>,
    d_cross: Vec<f32>,
    d_cross_b: Vec<f32>,
    d_ff1: Vec<f32>,
    d_ff2: Vec<f32>,
    gamma: Vec<f32>,
    zeros: Vec<f32>,
}

impl Weights {
    fn new(attention: Attention) -> Self {
        let (d_self_b, d_cross_b) = match attention {
            Attention::Linear => (vec![0.0; 3 * E], vec![0.0; 3 * E]),
            // Nonzero so the softmax-weighted values do not cancel.
            Attention::Softmax => (
                (0..3 * E)
                    .map(|i| 0.03f32 * ((i % 3) as i32 - 1) as f32)
                    .collect(),
                (0..3 * E)
                    .map(|i| 0.04f32 * ((i % 3) as i32 + 1) as f32)
                    .collect(),
            ),
        };
        Weights {
            e_attn: wave(3 * E * E, 0.18, 7.0, false),
            e_ff1: wave(F * E, 0.22, 5.0, true),
            e_ff2: wave(E * F, 0.20, 11.0, false),
            d_self: wave(3 * E * E, 0.17, 8.0, false),
            d_self_b,
            d_cross: wave(3 * E * E, 0.16, 6.0, true),
            d_cross_b,
            d_ff1: wave(F * E, 0.21, 7.0, true),
            d_ff2: wave(E * F, 0.19, 9.0, false),
            gamma: vec![1.0; E],
            // Long enough for every zero bias (3 * E attention, F, E).
            zeros: vec![0.0; 3 * E],
        }
    }

    fn ln(&self, input: &[f32], out: &mut [f32]) {
        layer_norm(input, &self.gamma, &self.zeros[..E], LN_EPS, E, out);
    }

    /// Dense, ReLU, dense (zero biases).
    fn ffn(&self, w1: &[f32], w2: &[f32], input: &[f32], ff1: &mut [f32], ff2: &mut [f32]) {
        dense(input, w1, &self.zeros[..F], E, F, ff1);
        relu(ff1);
        dense(ff1, w2, &self.zeros[..E], F, E, ff2);
    }
}

/// Every observed tensor.
#[derive(Default)]
struct Obs {
    emb: RangeObserver,
    pe: RangeObserver,
    pd: RangeObserver,
    xe: RangeObserver,
    xd: RangeObserver,
    eln1: RangeObserver,
    eq: RangeObserver,
    ek: RangeObserver,
    ev: RangeObserver,
    ekv: RangeObserver,
    eatt: RangeObserver,
    eskip: RangeObserver,
    eln2: RangeObserver,
    eff1: RangeObserver,
    eff2: RangeObserver,
    mem: RangeObserver,
    dln1: RangeObserver,
    dsq: RangeObserver,
    dsk: RangeObserver,
    dsv: RangeObserver,
    /// Linear: the self-attention's `K^T V`; softmax: its scores.
    ds4: RangeObserver,
    dself: RangeObserver,
    dskip1: RangeObserver,
    dln2: RangeObserver,
    dcq: RangeObserver,
    dck: RangeObserver,
    dcv: RangeObserver,
    /// Linear: the cross-attention's `K^T V`; softmax: its scores.
    dc4: RangeObserver,
    dcross: RangeObserver,
    dskip2: RangeObserver,
    dln3: RangeObserver,
    dff1: RangeObserver,
    dff2: RangeObserver,
    dout: RangeObserver,
}

/// Float causal linear attention: `K^T V` grows one row at a time.
fn causal_linear_attention(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32]) {
    let n = x.len();
    let (mut q, mut k, mut v) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    projections(x, w, b, E, true, &mut q, &mut k, &mut v);
    let mut kv = [0.0f32; E * E];
    for t in 0..n / E {
        for i in 0..E {
            for j in 0..E {
                kv[i * E + j] += k[t * E + i] * v[t * E + j];
            }
        }
        for j in 0..E {
            let mut a = 0.0f32;
            for i in 0..E {
                a += q[t * E + i] * kv[i * E + j];
            }
            y[t * E + j] = a;
        }
    }
}

/// The decoder's float attention: Q from `x`'s rows, K and V from `kv_rows`
/// (`x` itself for self-attention, causal; the memory for cross-attention),
/// observing Q, K, V and `K^T V` (linear) or the scores (softmax).
#[allow(clippy::too_many_arguments)]
fn decoder_attention(
    attention: Attention,
    causal: bool,
    x: &[f32],
    kv_rows: &[f32],
    w: &[f32],
    b: &[f32],
    y: &mut [f32],
    obs: [&mut RangeObserver; 4],
) {
    let linear = attention == Attention::Linear;
    let (n, m) = (x.len(), kv_rows.len());
    let (mut q, mut k, mut v) = (vec![0.0; n], vec![0.0; m], vec![0.0; m]);
    // Each row's projections are independent: Q from `x`, K and V from
    // `kv_rows` (the other two of each call are discarded).
    projections(
        x,
        w,
        b,
        E,
        linear,
        &mut q,
        &mut vec![0.0; n],
        &mut vec![0.0; n],
    );
    projections(kv_rows, w, b, E, linear, &mut vec![0.0; m], &mut k, &mut v);
    let [oq, ok, ov, o4] = obs;
    oq.observe_all(&q);
    ok.observe_all(&k);
    ov.observe_all(&v);
    if linear {
        let mut kv = vec![0.0; E * E];
        kv_matrix(&k, &v, E, &mut kv);
        o4.observe_all(&kv);
        if causal {
            causal_linear_attention(x, w, b, y);
        } else {
            query_kv(&q, &kv, E, y);
        }
    } else {
        softmax_rows(&q, &k, &v, E, causal, y, o4);
    }
}

/// The decoder's int8 self-attention.
enum SelfAttn<'a> {
    Linear(QCausalAttention1D<'a, SDEC, E, E>),
    Softmax(QCausalAttentionSoftmax1D<'a, SDEC, E, E>),
}

/// The decoder's int8 cross-attention.
enum CrossAttn<'a> {
    Linear(QCrossAttention1D<'a, SDEC, SENC, E, E>),
    Softmax(QCrossAttentionSoftmax1D<'a, SDEC, SENC, E, E>),
}

impl SelfAttn<'_> {
    /// The full-sequence pass and the token-by-token decode.
    fn run(&self, input: &[[i8; E]; SDEC]) -> ([[i8; E]; SDEC], [[i8; E]; SDEC]) {
        let (mut full, mut incr) = ([[0i8; E]; SDEC], [[0i8; E]; SDEC]);
        match self {
            SelfAttn::Linear(a) => {
                a.forward(
                    input,
                    &mut QLinearKvState::new(),
                    &mut QAttentionScratch::new(),
                    &mut full,
                );
                let mut state = QLinearKvState::new();
                let mut scratch = QAttentionScratch::new();
                for (x, o) in input.iter().zip(incr.iter_mut()) {
                    a.step(x, &mut state, &mut scratch, o);
                }
            }
            SelfAttn::Softmax(a) => {
                let mut cache = QSoftmaxKvCache::new();
                a.forward(
                    input,
                    &mut cache,
                    &mut QCausalSoftmaxScratch::new(),
                    &mut full,
                );
                let mut cache = QSoftmaxKvCache::new();
                let mut scratch = QCausalSoftmaxScratch::new();
                for (x, o) in input.iter().zip(incr.iter_mut()) {
                    a.step(x, &mut cache, &mut scratch, o);
                }
            }
        }
        (full, incr)
    }
}

impl CrossAttn<'_> {
    fn forward(&self, decoder: &[[i8; E]; SDEC], memory: &[[i8; E]; SENC]) -> [[i8; E]; SDEC] {
        let mut out = [[0i8; E]; SDEC];
        match self {
            CrossAttn::Linear(a) => a.forward(
                decoder,
                memory,
                &mut QCrossAttentionScratch::new(),
                &mut out,
            ),
            CrossAttn::Softmax(a) => a.forward(
                decoder,
                memory,
                &mut QSoftmaxKvCache::new(),
                &mut QCrossSoftmaxScratch::new(),
                &mut out,
            ),
        }
        out
    }
}

/// An int8 feed-forward network: dense, ReLU, dense.
struct Ffn<'a> {
    ff1: QDense<'a, E, F>,
    ff2: QDense<'a, F, E>,
}

impl Ffn<'_> {
    fn new<'a>(
        w1: &'a DenseWeights<E, F>,
        w2: &'a DenseWeights<F, E>,
        input: Grid,
        mid: Grid,
        out: Grid,
    ) -> Ffn<'a> {
        Ffn {
            ff1: QDense {
                weights: &w1.weights,
                biases: Some(&ZERO_F),
                input_zero_point: input.1 as i8,
                requantizer: build_requantizer(input.0, w1.scale, mid.0, mid.1, mid.1, 127)
                    .expect("usable scales"),
            },
            ff2: QDense {
                weights: &w2.weights,
                biases: Some(&ZERO_E),
                input_zero_point: mid.1 as i8,
                requantizer: build_requantizer(mid.0, w2.scale, out.0, out.1, -128, 127)
                    .expect("usable scales"),
            },
        }
    }

    fn forward<const S: usize>(&self, input: &[[i8; E]; S]) -> [[i8; E]; S] {
        let zp = self.ff1.requantizer.zero_point;
        let mut out = [[0i8; E]; S];
        for (x, o) in input.iter().zip(out.iter_mut()) {
            let mut mid = [0i8; F];
            self.ff1.forward(x, &mut mid);
            for v in &mut mid {
                *v = qrelu(*v, zp);
            }
            self.ff2.forward(&mid, o);
        }
        out
    }
}

/// Zero biases, as the C++ passes them (arrays of zeros, not null).
static ZERO_ATTN: [[i32; E]; 3] = [[0; E]; 3];
static ZERO_F: [i32; F] = [0; F];
static ZERO_E: [i32; E] = [0; E];

/// The softmax attention's score requantizer: `(s_q s_k / s_score) /
/// sqrt(E)` (computed in `f64` as the C++).
fn score_requantizer(q: Grid, k: Grid, score: Grid) -> Requantizer {
    let ratio = (f64::from(q.0) * f64::from(k.0)) / f64::from(score.0) * attention_inv_sqrt(E);
    let (multiplier, shift) = quantize_multiplier(ratio);
    Requantizer {
        multiplier,
        shift,
        zero_point: 0,
        qmin: -128,
        qmax: 127,
    }
}

/// Attention biases in `input scale * weight scale` units, rounded in `f32`
/// as the C++ (`lround` of a `float` quotient).
fn attention_biases(b: &[f32], scales: [f32; 3]) -> [[i32; E]; 3] {
    core::array::from_fn(|g| {
        core::array::from_fn(|p| (b[g * E + p] / scales[g]).round() as i64 as i32)
    })
}

/// Run the example. With `golden`, `out` gets the C++ example's `--golden`
/// dump instead of its report. Returns whether the checks passed.
pub fn run(
    attention: Attention,
    out_dir: &Path,
    golden: bool,
    out: &mut impl Write,
) -> io::Result<bool> {
    let linear = attention == Attention::Linear;
    let emb_table: Vec<f32> = (0..VOCAB * E)
        .map(|i| {
            let t = i as f32 / (VOCAB * E) as f32;
            0.6f32 * (9.0f32 * t).sin() + 0.1f32 * (2.0f32 * t).cos()
        })
        .collect();
    let (mut pos_enc, mut pos_dec) = (vec![0.0f32; ENC], vec![0.0f32; DEC]);
    sinusoidal_positional_table(SENC, E, &mut pos_enc);
    sinusoidal_positional_table(SDEC, E, &mut pos_dec);
    let w = Weights::new(attention);
    let src: Vec<[i32; SENC]> = (0..NUM_INPUTS)
        .map(|s| core::array::from_fn(|t| ((s * SENC + t * 3 + 1) % VOCAB) as i32))
        .collect();
    let tgt: Vec<[i32; SDEC]> = (0..NUM_INPUTS)
        .map(|s| core::array::from_fn(|t| ((s * SDEC + t * 5 + 2) % VOCAB) as i32))
        .collect();
    let embed = |ids: &[i32]| -> Vec<f32> {
        ids.iter()
            .flat_map(|&tok| &emb_table[tok as usize * E..(tok as usize + 1) * E])
            .copied()
            .collect()
    };

    let mut o = Obs::default();
    o.pe.observe_all(&pos_enc);
    o.pd.observe_all(&pos_dec);
    let mut float_out = Vec::with_capacity(NUM_INPUTS);
    for (src_ids, tgt_ids) in src.iter().zip(&tgt) {
        let src_emb = embed(src_ids);
        let (mut xe, mut xd) = (vec![0.0; ENC], vec![0.0; DEC]);
        add(&src_emb, &pos_enc, &mut xe);
        add(&embed(tgt_ids), &pos_dec, &mut xd);
        o.emb.observe_all(&src_emb);
        o.xe.observe_all(&xe);
        o.xd.observe_all(&xd);

        // Encoder block -> memory.
        let (mut eln1, mut eatt, mut eskip, mut eln2) = (
            vec![0.0; ENC],
            vec![0.0; ENC],
            vec![0.0; ENC],
            vec![0.0; ENC],
        );
        let (mut eff1, mut eff2, mut mem) = (vec![0.0; SENC * F], vec![0.0; ENC], vec![0.0; ENC]);
        w.ln(&xe, &mut eln1);
        {
            let (mut q, mut k, mut v, mut kv) = (
                vec![0.0; ENC],
                vec![0.0; ENC],
                vec![0.0; ENC],
                vec![0.0; E * E],
            );
            projections(
                &eln1,
                &w.e_attn,
                &w.zeros[..3 * E],
                E,
                true,
                &mut q,
                &mut k,
                &mut v,
            );
            kv_matrix(&k, &v, E, &mut kv);
            o.eq.observe_all(&q);
            o.ek.observe_all(&k);
            o.ev.observe_all(&v);
            o.ekv.observe_all(&kv);
        }
        linear_attention(&eln1, &w.e_attn, &w.zeros[..3 * E], E, &mut eatt);
        add(&eatt, &xe, &mut eskip);
        w.ln(&eskip, &mut eln2);
        w.ffn(&w.e_ff1, &w.e_ff2, &eln2, &mut eff1, &mut eff2);
        add(&eskip, &eff2, &mut mem);
        for (ob, b) in [
            (&mut o.eln1, &eln1),
            (&mut o.eatt, &eatt),
            (&mut o.eskip, &eskip),
            (&mut o.eln2, &eln2),
            (&mut o.eff1, &eff1),
            (&mut o.eff2, &eff2),
            (&mut o.mem, &mem),
        ] {
            ob.observe_all(b);
        }

        // Decoder block.
        let (mut dln1, mut dself, mut dskip1) = (vec![0.0; DEC], vec![0.0; DEC], vec![0.0; DEC]);
        let (mut dln2, mut dcross, mut dskip2) = (vec![0.0; DEC], vec![0.0; DEC], vec![0.0; DEC]);
        let (mut dln3, mut dff1) = (vec![0.0; DEC], vec![0.0; SDEC * F]);
        let (mut dff2, mut dout) = (vec![0.0; DEC], vec![0.0; DEC]);
        w.ln(&xd, &mut dln1);
        let self_obs = [&mut o.dsq, &mut o.dsk, &mut o.dsv, &mut o.ds4];
        decoder_attention(
            attention,
            true,
            &dln1,
            &dln1,
            &w.d_self,
            &w.d_self_b,
            &mut dself,
            self_obs,
        );
        add(&dself, &xd, &mut dskip1);
        w.ln(&dskip1, &mut dln2);
        let cross_obs = [&mut o.dcq, &mut o.dck, &mut o.dcv, &mut o.dc4];
        decoder_attention(
            attention,
            false,
            &dln2,
            &mem,
            &w.d_cross,
            &w.d_cross_b,
            &mut dcross,
            cross_obs,
        );
        add(&dcross, &dskip1, &mut dskip2);
        w.ln(&dskip2, &mut dln3);
        w.ffn(&w.d_ff1, &w.d_ff2, &dln3, &mut dff1, &mut dff2);
        add(&dskip2, &dff2, &mut dout);
        for (ob, b) in [
            (&mut o.dln1, &dln1),
            (&mut o.dself, &dself),
            (&mut o.dskip1, &dskip1),
            (&mut o.dln2, &dln2),
            (&mut o.dcross, &dcross),
            (&mut o.dskip2, &dskip2),
            (&mut o.dln3, &dln3),
            (&mut o.dff1, &dff1),
            (&mut o.dff2, &dff2),
            (&mut o.dout, &dout),
        ] {
            ob.observe_all(b);
        }
        float_out.push(dout);
    }

    let relu_grid = |ob: &RangeObserver| {
        affine_params_asymmetric(0.0, ob.max_value, -128, 127).expect("usable scales")
    };
    // The linear attention's Q' and K' follow a ReLU; the softmax's do not.
    let attn_grid = |ob: &RangeObserver| if linear { relu_grid(ob) } else { grid(ob) };
    let (p_emb, p_pe, p_pd, p_xe, p_xd) = (
        grid(&o.emb),
        grid(&o.pe),
        grid(&o.pd),
        grid(&o.xe),
        grid(&o.xd),
    );
    let (p_eln1, p_eq, p_ek, p_ev, p_ekv) = (
        grid(&o.eln1),
        relu_grid(&o.eq),
        relu_grid(&o.ek),
        grid(&o.ev),
        grid(&o.ekv),
    );
    let (p_eatt, p_eskip, p_eln2) = (grid(&o.eatt), grid(&o.eskip), grid(&o.eln2));
    let (p_eff1, p_eff2, p_mem) = (relu_grid(&o.eff1), grid(&o.eff2), grid(&o.mem));
    let (p_dln1, p_dsq, p_dsk, p_dsv, p_ds4) = (
        grid(&o.dln1),
        attn_grid(&o.dsq),
        attn_grid(&o.dsk),
        grid(&o.dsv),
        grid(&o.ds4),
    );
    let (p_dself, p_dskip1) = (grid(&o.dself), grid(&o.dskip1));
    let (p_dln2, p_dcq, p_dck, p_dcv, p_dc4) = (
        grid(&o.dln2),
        attn_grid(&o.dcq),
        attn_grid(&o.dck),
        grid(&o.dcv),
        grid(&o.dc4),
    );
    let (p_dcross, p_dskip2) = (grid(&o.dcross), grid(&o.dskip2));
    let (p_dln3, p_dff1, p_dff2, p_dout) = (
        grid(&o.dln3),
        relu_grid(&o.dff1),
        grid(&o.dff2),
        grid(&o.dout),
    );

    let q_emb_table: [[i8; E]; VOCAB] = rows(&quantize_all(&emb_table, p_emb));
    let qembed = QEmbedding {
        table: &q_emb_table,
        requantizer: None,
    };
    let q_pos_enc: [[i8; E]; SENC] = rows(&quantize_all(&pos_enc, p_pe));
    let q_pos_dec: [[i8; E]; SDEC] = rows(&quantize_all(&pos_dec, p_pd));
    let qpe = QPositionalEncoding1D {
        table: &q_pos_enc,
        adder: build_add(p_emb, p_pe, p_xe, -128, 127).expect("usable scales"),
    };
    let qpd = QPositionalEncoding1D {
        table: &q_pos_dec,
        adder: build_add(p_emb, p_pd, p_xd, -128, 127).expect("usable scales"),
    };

    let e_attn = AttentionWeights::<E>::new(&w.e_attn);
    let d_self = AttentionWeights::<E>::new(&w.d_self);
    let d_cross = AttentionWeights::<E>::new(&w.d_cross);
    let (e_ff1, e_ff2) = (DenseWeights::new(&w.e_ff1), DenseWeights::new(&w.e_ff2));
    let (d_ff1, d_ff2) = (DenseWeights::new(&w.d_ff1), DenseWeights::new(&w.d_ff2));
    let [ds_q, ds_k, ds_v] = d_self.scales;
    let [dc_q, dc_k, dc_v] = d_cross.scales;
    let d_self_b = if linear {
        ZERO_ATTN
    } else {
        attention_biases(
            &w.d_self_b,
            [p_dln1.0 * ds_q, p_dln1.0 * ds_k, p_dln1.0 * ds_v],
        )
    };
    let d_cross_b = if linear {
        ZERO_ATTN
    } else {
        attention_biases(
            &w.d_cross_b,
            [p_dln2.0 * dc_q, p_mem.0 * dc_k, p_mem.0 * dc_v],
        )
    };
    let lut = |g: Grid| -> [i32; SOFTMAX_EXP_LUT_SIZE] {
        if linear {
            [0; SOFTMAX_EXP_LUT_SIZE]
        } else {
            build_softmax_exp_lut(g.0).expect("usable scales")
        }
    };
    let (self_lut, cross_lut) = (lut(p_ds4), lut(p_dc4));

    let ln = |p_out: Grid| LayerNormTables::<E>::new(&w.gamma, &w.zeros[..E], p_out.0);
    let (t_eln1, t_eln2) = (ln(p_eln1), ln(p_eln2));
    let (t_dln1, t_dln2, t_dln3) = (ln(p_dln1), ln(p_dln2), ln(p_dln3));
    let q_eln1: QLayerNorm1D<SENC, E> = t_eln1.layer(p_xe.0, p_eln1);
    let q_eln2: QLayerNorm1D<SENC, E> = t_eln2.layer(p_eskip.0, p_eln2);
    let q_dln1: QLayerNorm1D<SDEC, E> = t_dln1.layer(p_xd.0, p_dln1);
    let q_dln2: QLayerNorm1D<SDEC, E> = t_dln2.layer(p_dskip1.0, p_dln2);
    let q_dln3: QLayerNorm1D<SDEC, E> = t_dln3.layer(p_dskip2.0, p_dln3);

    let [e_q, e_k, e_v] = e_attn.scales;
    let q_eattn = QAttention1D::<SENC, E, E> {
        weights: &e_attn.weights,
        biases: Some(&ZERO_ATTN),
        input_zero_point: p_eln1.1 as i8,
        q_zero_point: p_eq.1 as i8,
        k_zero_point: p_ek.1 as i8,
        v_zero_point: p_ev.1 as i8,
        kv_zero_point: p_ekv.1 as i8,
        q_requantizer: build_requantizer(p_eln1.0, e_q, p_eq.0, p_eq.1, p_eq.1, 127)
            .expect("usable scales"),
        k_requantizer: build_requantizer(p_eln1.0, e_k, p_ek.0, p_ek.1, p_ek.1, 127)
            .expect("usable scales"),
        v_requantizer: build_requantizer(p_eln1.0, e_v, p_ev.0, p_ev.1, -128, 127)
            .expect("usable scales"),
        kv_requantizer: build_requantizer(p_ek.0, p_ev.0, p_ekv.0, p_ekv.1, -128, 127)
            .expect("usable scales"),
        output_requantizer: build_requantizer(p_eq.0, p_ekv.0, p_eatt.0, p_eatt.1, -128, 127)
            .expect("usable scales"),
    };
    let q_effn = Ffn::new(&e_ff1, &e_ff2, p_eln2, p_eff1, p_eff2);
    let q_eadd1: QAdd = build_add(p_eatt, p_xe, p_eskip, -128, 127).expect("usable scales");
    let q_eadd2: QAdd = build_add(p_eskip, p_eff2, p_mem, -128, 127).expect("usable scales");

    // The linear forms' Q' and K' requantizers clamp at the zero point (a
    // fused ReLU); the softmax forms' use the whole range.
    let floor = |g: Grid| if linear { g.1 } else { -128 };
    let q_dself = if linear {
        SelfAttn::Linear(QCausalAttention1D {
            weights: &d_self.weights,
            biases: Some(&d_self_b),
            input_zero_point: p_dln1.1 as i8,
            q_zero_point: p_dsq.1 as i8,
            k_zero_point: p_dsk.1 as i8,
            v_zero_point: p_dsv.1 as i8,
            kv_zero_point: p_ds4.1 as i8,
            q_requantizer: build_requantizer(p_dln1.0, ds_q, p_dsq.0, p_dsq.1, floor(p_dsq), 127)
                .expect("usable scales"),
            k_requantizer: build_requantizer(p_dln1.0, ds_k, p_dsk.0, p_dsk.1, floor(p_dsk), 127)
                .expect("usable scales"),
            v_requantizer: build_requantizer(p_dln1.0, ds_v, p_dsv.0, p_dsv.1, -128, 127)
                .expect("usable scales"),
            kv_requantizer: build_requantizer(p_dsk.0, p_dsv.0, p_ds4.0, p_ds4.1, -128, 127)
                .expect("usable scales"),
            output_requantizer: build_requantizer(
                p_dsq.0, p_ds4.0, p_dself.0, p_dself.1, -128, 127,
            )
            .expect("usable scales"),
        })
    } else {
        SelfAttn::Softmax(QCausalAttentionSoftmax1D {
            weights: &d_self.weights,
            biases: Some(&d_self_b),
            input_zero_point: p_dln1.1 as i8,
            q_zero_point: p_dsq.1 as i8,
            k_zero_point: p_dsk.1 as i8,
            v_zero_point: p_dsv.1 as i8,
            attn_zero_point: -128,
            q_requantizer: build_requantizer(p_dln1.0, ds_q, p_dsq.0, p_dsq.1, -128, 127)
                .expect("usable scales"),
            k_requantizer: build_requantizer(p_dln1.0, ds_k, p_dsk.0, p_dsk.1, -128, 127)
                .expect("usable scales"),
            v_requantizer: build_requantizer(p_dln1.0, ds_v, p_dsv.0, p_dsv.1, -128, 127)
                .expect("usable scales"),
            score_requantizer: score_requantizer(p_dsq, p_dsk, p_ds4),
            softmax_exp_lut: &self_lut,
            attn_qmin: -128,
            attn_qmax: 127,
            output_requantizer: build_requantizer(
                ATTN_PROB_SCALE,
                p_dsv.0,
                p_dself.0,
                p_dself.1,
                -128,
                127,
            )
            .expect("usable scales"),
        })
    };
    let q_dcross = if linear {
        CrossAttn::Linear(QCrossAttention1D {
            weights: &d_cross.weights,
            biases: Some(&d_cross_b),
            q_input_zero_point: p_dln2.1 as i8,
            kv_input_zero_point: p_mem.1 as i8,
            q_zero_point: p_dcq.1 as i8,
            k_zero_point: p_dck.1 as i8,
            v_zero_point: p_dcv.1 as i8,
            kv_zero_point: p_dc4.1 as i8,
            q_requantizer: build_requantizer(p_dln2.0, dc_q, p_dcq.0, p_dcq.1, floor(p_dcq), 127)
                .expect("usable scales"),
            k_requantizer: build_requantizer(p_mem.0, dc_k, p_dck.0, p_dck.1, floor(p_dck), 127)
                .expect("usable scales"),
            v_requantizer: build_requantizer(p_mem.0, dc_v, p_dcv.0, p_dcv.1, -128, 127)
                .expect("usable scales"),
            kv_requantizer: build_requantizer(p_dck.0, p_dcv.0, p_dc4.0, p_dc4.1, -128, 127)
                .expect("usable scales"),
            output_requantizer: build_requantizer(
                p_dcq.0, p_dc4.0, p_dcross.0, p_dcross.1, -128, 127,
            )
            .expect("usable scales"),
        })
    } else {
        CrossAttn::Softmax(QCrossAttentionSoftmax1D {
            weights: &d_cross.weights,
            biases: Some(&d_cross_b),
            q_input_zero_point: p_dln2.1 as i8,
            kv_input_zero_point: p_mem.1 as i8,
            q_zero_point: p_dcq.1 as i8,
            k_zero_point: p_dck.1 as i8,
            v_zero_point: p_dcv.1 as i8,
            attn_zero_point: -128,
            q_requantizer: build_requantizer(p_dln2.0, dc_q, p_dcq.0, p_dcq.1, -128, 127)
                .expect("usable scales"),
            k_requantizer: build_requantizer(p_mem.0, dc_k, p_dck.0, p_dck.1, -128, 127)
                .expect("usable scales"),
            v_requantizer: build_requantizer(p_mem.0, dc_v, p_dcv.0, p_dcv.1, -128, 127)
                .expect("usable scales"),
            score_requantizer: score_requantizer(p_dcq, p_dck, p_dc4),
            softmax_exp_lut: &cross_lut,
            attn_qmin: -128,
            attn_qmax: 127,
            output_requantizer: build_requantizer(
                ATTN_PROB_SCALE,
                p_dcv.0,
                p_dcross.0,
                p_dcross.1,
                -128,
                127,
            )
            .expect("usable scales"),
        })
    };
    let q_dffn = Ffn::new(&d_ff1, &d_ff2, p_dln3, p_dff1, p_dff2);
    let q_dadd1 = build_add(p_dself, p_xd, p_dskip1, -128, 127).expect("usable scales");
    let q_dadd2 = build_add(p_dcross, p_dskip1, p_dskip2, -128, 127).expect("usable scales");
    let q_dadd3 = build_add(p_dskip2, p_dff2, p_dout, -128, 127).expect("usable scales");

    let mut worst_err = 0.0f32;
    let mut mismatches = 0usize;
    let mut all_out = Vec::with_capacity(NUM_INPUTS);
    for (s, (src_ids, tgt_ids)) in src.iter().zip(&tgt).enumerate() {
        // Encoder.
        let mut q_emb_e = [[0i8; E]; SENC];
        let known = qembed.forward(src_ids, &mut q_emb_e);
        assert!(known, "a token outside the vocabulary");
        let mut q_xe = [[0i8; E]; SENC];
        qpe.forward(&q_emb_e, &mut q_xe);
        let mut q_eln1b = [[0i8; E]; SENC];
        q_eln1.forward(&q_xe, &mut q_eln1b);
        let mut q_eatt = [[0i8; E]; SENC];
        q_eattn.forward(&q_eln1b, &mut QAttentionScratch::new(), &mut q_eatt);
        let mut q_eskip = [[0i8; E]; SENC];
        q_eadd1.forward(&q_eatt, &q_xe, &mut q_eskip);
        let mut q_eln2b = [[0i8; E]; SENC];
        q_eln2.forward(&q_eskip, &mut q_eln2b);
        let q_eff2b = q_effn.forward(&q_eln2b);
        let mut q_mem = [[0i8; E]; SENC];
        q_eadd2.forward(&q_eskip, &q_eff2b, &mut q_mem);

        // Decoder.
        let mut q_emb_d = [[0i8; E]; SDEC];
        let known = qembed.forward(tgt_ids, &mut q_emb_d);
        assert!(known, "a token outside the vocabulary");
        let mut q_xd = [[0i8; E]; SDEC];
        qpd.forward(&q_emb_d, &mut q_xd);
        let mut q_dln1b = [[0i8; E]; SDEC];
        q_dln1.forward(&q_xd, &mut q_dln1b);
        let (full, incr) = q_dself.run(&q_dln1b);
        mismatches += full
            .iter()
            .flatten()
            .zip(incr.iter().flatten())
            .filter(|(a, b)| a != b)
            .count();
        let mut q_dskip1 = [[0i8; E]; SDEC];
        q_dadd1.forward(&full, &q_xd, &mut q_dskip1);
        let mut q_dln2b = [[0i8; E]; SDEC];
        q_dln2.forward(&q_dskip1, &mut q_dln2b);
        let q_dcross_out = q_dcross.forward(&q_dln2b, &q_mem);
        let mut q_dskip2 = [[0i8; E]; SDEC];
        q_dadd2.forward(&q_dcross_out, &q_dskip1, &mut q_dskip2);
        let mut q_dln3b = [[0i8; E]; SDEC];
        q_dln3.forward(&q_dskip2, &mut q_dln3b);
        let q_dff2b = q_dffn.forward(&q_dln3b);
        let mut q_dout = [[0i8; E]; SDEC];
        q_dadd3.forward(&q_dskip2, &q_dff2b, &mut q_dout);

        let flat = parts::flat(&q_dout);
        let deq: Vec<f32> = flat
            .iter()
            .map(|&q| dequantize(q, p_dout.0, p_dout.1))
            .collect();
        let err = max_abs_diff(&deq, &float_out[s]);
        if err > worst_err {
            worst_err = err;
        }
        if s == 0 {
            let path = out_dir.join(format!("{}.csv", attention.name()));
            parts::write_csv(&path, &float_out[0], &deq)?;
        }
        all_out.push(flat);
    }
    let cache_equiv = mismatches == 0;

    if golden {
        writeln!(out, "# {} golden output", attention.name())?;
        writeln!(
            out,
            "# samples={NUM_INPUTS} cells={DEC} cache_equiv={}",
            u8::from(cache_equiv)
        )?;
        parts::write_samples(out, &all_out)?;
        return Ok(true);
    }

    let out_range = o.dout.max_value - o.dout.min_value;
    let equal = if cache_equiv {
        "YES (byte-identical)"
    } else {
        "NO"
    };
    if linear {
        writeln!(
            out,
            "Int8 encoder-decoder (seq2seq) transformer vs float reference"
        )?;
        writeln!(
            out,
            "  vocab={VOCAB}  src_seq={SENC}  tgt_seq={SDEC}  model={E}  ffn={F}"
        )?;
        writeln!(out, "{}", range_line("memory", &o.mem, p_mem))?;
        writeln!(out, "{}", range_line("output", &o.dout, p_dout))?;
        writeln!(
            out,
            "  KV-cache incremental decode == full-sequence: {equal}"
        )?;
    } else {
        writeln!(
            out,
            "Int8 seq2seq transformer with SOFTMAX decoder attention vs float"
        )?;
        writeln!(
            out,
            "  vocab={VOCAB}  src={SENC}  tgt={SDEC}  model={E}  ffn={F}"
        )?;
        writeln!(
            out,
            "  output range: [{:+.3}, {:+.3}]  scale={:.5} zp={}",
            o.dout.min_value, o.dout.max_value, p_dout.0, p_dout.1
        )?;
        writeln!(
            out,
            "  growing-cache incremental decode == full-sequence: {equal}"
        )?;
    }
    if !cache_equiv {
        writeln!(
            out,
            "  FAIL: {mismatches} / {} self-attention cells diverged",
            NUM_INPUTS * DEC
        )?;
    }
    writeln!(
        out,
        "  worst seq2seq max-abs err: {worst_err:.5}   ({:.1}% of output range)",
        100.0f32 * worst_err / (out_range + 1e-6f32)
    )?;
    // Softmax compounds more int8 stages than the linear variant.
    let percent = if linear { 40 } else { 50 };
    let tol = percent as f32 / 100.0 * out_range;
    if !cache_equiv || worst_err > tol {
        writeln!(out, "FAIL")?;
        return Ok(false);
    }
    writeln!(out, "PASS (tolerance {tol:.5}, {percent}% of range)")?;
    Ok(true)
}
