//! The int8 transformer encoder stack examples' program, shared by
//! `examples/transformer_encoder_stack_int8.rs`,
//! `examples/transformer_encoder_stack_softmax_int8.rs` and
//! `tests/transformer_examples_golden.rs` (which runs it in-process against
//! the C++ goldens). Port of tinymind (C++)
//! `examples/transformer_encoder_stack_int8` and
//! `examples/transformer_encoder_stack_softmax_int8`, which differ only in
//! the blocks' attention.
//!
//! Token ids go through an int8 embedding table and a sinusoidal positional
//! encoding, then two encoder blocks (layer norm, attention, residual add,
//! layer norm, a ReLU feed-forward network, residual add). The same stack
//! runs in float as a reference; every activation tensor is calibrated on
//! eight synthetic token sequences, and the int8 output is compared after
//! dequantization.

use std::io::{self, Write};
use std::path::Path;

use tinymind::int8::calibration::{
    RangeObserver, affine_params_asymmetric, attention_inv_sqrt, build_add, build_requantizer,
    build_softmax_exp_lut, dequantize, quantize_multiplier, sinusoidal_positional_table,
};
use tinymind::int8::{
    QAdd, QAttention1D, QAttentionScratch, QAttentionSoftmax1D, QAttentionSoftmaxScratch, QDense,
    QEmbedding, QLayerNorm1D, QPositionalEncoding1D, Requantizer, SOFTMAX_EXP_LUT_SIZE, qrelu,
};

#[path = "transformer_parts.rs"]
mod parts;

use parts::{
    AttentionWeights, DenseWeights, Grid, LN_EPS, LayerNormTables, add, dense, grid, kv_matrix,
    layer_norm, linear_attention, max_abs_diff, projections, quantize_all, range_line, relu, rows,
    softmax_attention, sym_scale, wave,
};

/// Token vocabulary.
const VOCAB: usize = 16;
/// Sequence length.
const S: usize = 8;
/// Embedding width (= the attention's projection width).
const E: usize = 8;
/// Feed-forward inner width.
const F: usize = 16;
/// Stacked encoder blocks.
const NUM_BLOCKS: usize = 2;
/// Calibration and test sequences.
const NUM_INPUTS: usize = 8;

const XE: usize = S * E;
const XF: usize = S * F;

/// The grid of the int8 softmax's attention weights: 1/256, zero point -128.
const ATTN_PROB_SCALE: f32 = 1.0 / 256.0;

/// Which attention the blocks use.
// Each example binary constructs one variant.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq)]
pub enum Attention {
    /// Linear (ReLU-kernel) attention, `transformer_encoder_stack_int8`.
    Linear,
    /// Softmax attention, `transformer_encoder_stack_softmax_int8`.
    Softmax,
}

impl Attention {
    fn name(self) -> &'static str {
        match self {
            Attention::Linear => "transformer_encoder_stack_int8",
            Attention::Softmax => "transformer_encoder_stack_softmax_int8",
        }
    }
}

/// One block's float weights (layer norms with gamma 1 and beta 0; zero
/// biases), distinct per block.
struct BlockWeights {
    gamma: Vec<f32>,
    beta: Vec<f32>,
    w_attn: Vec<f32>,
    b_attn: Vec<f32>,
    w_ff1: Vec<f32>,
    b_ff1: Vec<f32>,
    w_ff2: Vec<f32>,
    b_ff2: Vec<f32>,
}

impl BlockWeights {
    fn new(b: usize) -> Self {
        let seed = 1.0f32 + 0.5f32 * b as f32;
        BlockWeights {
            gamma: vec![1.0; E],
            beta: vec![0.0; E],
            w_attn: wave(3 * E * E, 0.18, 7.0 + seed, false),
            b_attn: vec![0.0; 3 * E],
            w_ff1: wave(F * E, 0.22, 5.0 + seed, true),
            b_ff1: vec![0.0; F],
            w_ff2: wave(E * F, 0.20, 11.0 + seed, false),
            b_ff2: vec![0.0; E],
        }
    }

    /// The float block, observing each intermediate tensor in `obs` (ln1,
    /// attention, skip, ln2, ff1, ff2, output); returns the output.
    fn forward(&self, attention: Attention, input: &[f32], obs: &mut [RangeObserver]) -> Vec<f32> {
        let (mut ln1, mut attn, mut skip1) = (vec![0.0; XE], vec![0.0; XE], vec![0.0; XE]);
        let (mut ln2, mut ff1, mut ff2) = (vec![0.0; XE], vec![0.0; XF], vec![0.0; XE]);
        let mut out = vec![0.0; XE];
        layer_norm(input, &self.gamma, &self.beta, LN_EPS, E, &mut ln1);
        match attention {
            Attention::Linear => linear_attention(&ln1, &self.w_attn, &self.b_attn, E, &mut attn),
            Attention::Softmax => {
                softmax_attention(&ln1, &self.w_attn, &self.b_attn, E, &mut attn, None)
            }
        }
        add(&attn, input, &mut skip1);
        layer_norm(&skip1, &self.gamma, &self.beta, LN_EPS, E, &mut ln2);
        dense(&ln2, &self.w_ff1, &self.b_ff1, E, F, &mut ff1);
        relu(&mut ff1);
        dense(&ff1, &self.w_ff2, &self.b_ff2, F, E, &mut ff2);
        add(&skip1, &ff2, &mut out);
        for (o, b) in obs
            .iter_mut()
            .zip([&ln1, &attn, &skip1, &ln2, &ff1, &ff2, &out])
        {
            o.observe_all(b);
        }
        out
    }

    /// The attention's inner tensors for calibration: linear Q, K (after
    /// the ReLU), V and `K^T V`; softmax Q, K, V and the scaled scores.
    fn observe_inner(&self, attention: Attention, input: &[f32], obs: &mut [RangeObserver]) {
        let mut ln1 = vec![0.0f32; XE];
        layer_norm(input, &self.gamma, &self.beta, LN_EPS, E, &mut ln1);
        let (mut q, mut k, mut v) = (vec![0.0; XE], vec![0.0; XE], vec![0.0; XE]);
        let last = match attention {
            Attention::Linear => {
                let mut kv = vec![0.0; E * E];
                projections(
                    &ln1,
                    &self.w_attn,
                    &self.b_attn,
                    E,
                    true,
                    &mut q,
                    &mut k,
                    &mut v,
                );
                kv_matrix(&k, &v, E, &mut kv);
                kv
            }
            Attention::Softmax => {
                let (mut y, mut scores) = (vec![0.0; XE], vec![0.0; S * S]);
                let observed = Some((&mut q[..], &mut k[..], &mut v[..], &mut scores[..]));
                softmax_attention(&ln1, &self.w_attn, &self.b_attn, E, &mut y, observed);
                scores
            }
        };
        for (o, b) in obs.iter_mut().zip([&q, &k, &v, &last]) {
            o.observe_all(b);
        }
    }
}

/// One block's quantized tables, which its int8 layers borrow.
struct BlockTables {
    attn: AttentionWeights<E>,
    ff1: DenseWeights<E, F>,
    ff2: DenseWeights<F, E>,
    ln1: LayerNormTables<E>,
    ln2: LayerNormTables<E>,
    exp_lut: [i32; SOFTMAX_EXP_LUT_SIZE],
}

/// One block's grids.
struct BlockGrids {
    input: Grid,
    ln1: Grid,
    attn: Grid,
    skip1: Grid,
    ln2: Grid,
    ff1: Grid,
    ff2: Grid,
    out: Grid,
}

enum QAttn<'a> {
    Linear(QAttention1D<'a, S, E, E>),
    Softmax(QAttentionSoftmax1D<'a, S, E, E>),
}

/// One int8 block.
struct QBlock<'a> {
    ln1: QLayerNorm1D<'a, S, E>,
    attn: QAttn<'a>,
    add1: QAdd,
    ln2: QLayerNorm1D<'a, S, E>,
    ff1: QDense<'a, E, F>,
    ff2: QDense<'a, F, E>,
    add2: QAdd,
}

/// Zero biases, as the C++ passes them (arrays of zeros, not null).
static ATTN_BIASES: [[i32; E]; 3] = [[0; E]; 3];
static FF1_BIASES: [i32; F] = [0; F];
static FF2_BIASES: [i32; E] = [0; E];

impl<'a> QBlock<'a> {
    fn new(
        attention: Attention,
        t: &'a BlockTables,
        g: &BlockGrids,
        inner: &[RangeObserver; 4],
    ) -> Self {
        let [wq_scale, wk_scale, wv_scale] = t.attn.scales;
        let [q, k, v, last] = inner;
        let attn = match attention {
            Attention::Linear => {
                // Linear: Q' and K' follow a ReLU, so their grids start at 0.
                let p_q =
                    affine_params_asymmetric(0.0, q.max_value, -128, 127).expect("usable scales");
                let p_k =
                    affine_params_asymmetric(0.0, k.max_value, -128, 127).expect("usable scales");
                let (p_v, p_kv) = (grid(v), grid(last));
                QAttn::Linear(QAttention1D {
                    weights: &t.attn.weights,
                    biases: Some(&ATTN_BIASES),
                    input_zero_point: g.ln1.1 as i8,
                    q_zero_point: p_q.1 as i8,
                    k_zero_point: p_k.1 as i8,
                    v_zero_point: p_v.1 as i8,
                    kv_zero_point: p_kv.1 as i8,
                    q_requantizer: build_requantizer(g.ln1.0, wq_scale, p_q.0, p_q.1, p_q.1, 127)
                        .expect("usable scales"),
                    k_requantizer: build_requantizer(g.ln1.0, wk_scale, p_k.0, p_k.1, p_k.1, 127)
                        .expect("usable scales"),
                    v_requantizer: build_requantizer(g.ln1.0, wv_scale, p_v.0, p_v.1, -128, 127)
                        .expect("usable scales"),
                    kv_requantizer: build_requantizer(p_k.0, p_v.0, p_kv.0, p_kv.1, -128, 127)
                        .expect("usable scales"),
                    output_requantizer: build_requantizer(
                        p_q.0, p_kv.0, g.attn.0, g.attn.1, -128, 127,
                    )
                    .expect("usable scales"),
                })
            }
            Attention::Softmax => {
                let (qs, ks, vs) = (sym_scale(q), sym_scale(k), sym_scale(v));
                let score_scale = sym_scale(last);
                let ratio = (f64::from(qs) * f64::from(ks)) / f64::from(score_scale)
                    * attention_inv_sqrt(E);
                let (multiplier, shift) = quantize_multiplier(ratio);
                QAttn::Softmax(QAttentionSoftmax1D {
                    weights: &t.attn.weights,
                    biases: Some(&ATTN_BIASES),
                    input_zero_point: g.ln1.1 as i8,
                    q_zero_point: 0,
                    k_zero_point: 0,
                    v_zero_point: 0,
                    attn_zero_point: -128,
                    q_requantizer: build_requantizer(g.ln1.0, wq_scale, qs, 0, -128, 127)
                        .expect("usable scales"),
                    k_requantizer: build_requantizer(g.ln1.0, wk_scale, ks, 0, -128, 127)
                        .expect("usable scales"),
                    v_requantizer: build_requantizer(g.ln1.0, wv_scale, vs, 0, -128, 127)
                        .expect("usable scales"),
                    score_requantizer: Requantizer {
                        multiplier,
                        shift,
                        zero_point: 0,
                        qmin: -128,
                        qmax: 127,
                    },
                    softmax_exp_lut: &t.exp_lut,
                    attn_qmin: -128,
                    attn_qmax: 127,
                    output_requantizer: build_requantizer(
                        ATTN_PROB_SCALE,
                        vs,
                        g.attn.0,
                        g.attn.1,
                        -128,
                        127,
                    )
                    .expect("usable scales"),
                })
            }
        };
        QBlock {
            ln1: t.ln1.layer::<S>(g.input.0, g.ln1),
            attn,
            add1: build_add(g.attn, g.input, g.skip1, -128, 127).expect("usable scales"),
            ln2: t.ln2.layer::<S>(g.skip1.0, g.ln2),
            ff1: QDense {
                weights: &t.ff1.weights,
                biases: Some(&FF1_BIASES),
                input_zero_point: g.ln2.1 as i8,
                requantizer: build_requantizer(
                    g.ln2.0,
                    t.ff1.scale,
                    g.ff1.0,
                    g.ff1.1,
                    g.ff1.1,
                    127,
                )
                .expect("usable scales"),
            },
            ff2: QDense {
                weights: &t.ff2.weights,
                biases: Some(&FF2_BIASES),
                input_zero_point: g.ff1.1 as i8,
                requantizer: build_requantizer(g.ff1.0, t.ff2.scale, g.ff2.0, g.ff2.1, -128, 127)
                    .expect("usable scales"),
            },
            add2: build_add(g.skip1, g.ff2, g.out, -128, 127).expect("usable scales"),
        }
    }

    fn forward(&self, input: &[[i8; E]; S], output: &mut [[i8; E]; S]) {
        let mut ln1 = [[0i8; E]; S];
        self.ln1.forward(input, &mut ln1);
        let mut attn = [[0i8; E]; S];
        match &self.attn {
            QAttn::Linear(a) => a.forward(&ln1, &mut QAttentionScratch::new(), &mut attn),
            QAttn::Softmax(a) => a.forward(&ln1, &mut QAttentionSoftmaxScratch::new(), &mut attn),
        }
        let mut skip1 = [[0i8; E]; S];
        self.add1.forward(&attn, input, &mut skip1);
        let mut ln2 = [[0i8; E]; S];
        self.ln2.forward(&skip1, &mut ln2);
        let mut ff1 = [[0i8; F]; S];
        for (row, o) in ln2.iter().zip(ff1.iter_mut()) {
            *o = self.ff1.forward(row);
        }
        let zp = self.ff1.requantizer.zero_point;
        for v in ff1.iter_mut().flatten() {
            *v = qrelu(*v, zp);
        }
        let mut ff2 = [[0i8; E]; S];
        for (row, o) in ff1.iter().zip(ff2.iter_mut()) {
            *o = self.ff2.forward(row);
        }
        self.add2.forward(&skip1, &ff2, output);
    }
}

/// Run the example. With `golden`, `out` gets the C++ example's `--golden`
/// dump instead of its report. Returns whether the error check passed.
pub fn run(
    attention: Attention,
    out_dir: &Path,
    golden: bool,
    out: &mut impl Write,
) -> io::Result<bool> {
    let emb_table: Vec<f32> = (0..VOCAB * E)
        .map(|i| {
            let t = i as f32 / (VOCAB * E) as f32;
            0.6f32 * (9.0f32 * t).sin() + 0.1f32 * (2.0f32 * t).cos()
        })
        .collect();
    let mut pos_table = vec![0.0f32; XE];
    sinusoidal_positional_table(S, E, &mut pos_table);
    let blocks: Vec<BlockWeights> = (0..NUM_BLOCKS).map(BlockWeights::new).collect();
    let tokens: Vec<[i32; S]> = (0..NUM_INPUTS)
        .map(|s| core::array::from_fn(|t| ((s * S + t * 3 + 1) % VOCAB) as i32))
        .collect();

    let (mut obs_emb, mut obs_pos, mut obs_x0) = (
        RangeObserver::new(),
        RangeObserver::new(),
        RangeObserver::new(),
    );
    // Per block: ln1, attention, skip, ln2, ff1, ff2, output; then the
    // attention's four inner tensors.
    let mut obs = [[RangeObserver::new(); 7]; NUM_BLOCKS];
    let mut obs_inner = [[RangeObserver::new(); 4]; NUM_BLOCKS];
    obs_pos.observe_all(&pos_table);
    let mut float_outputs = Vec::with_capacity(NUM_INPUTS);
    for seq in &tokens {
        let emb: Vec<f32> = seq
            .iter()
            .flat_map(|&tok| &emb_table[tok as usize * E..(tok as usize + 1) * E])
            .copied()
            .collect();
        obs_emb.observe_all(&emb);
        let mut x = vec![0.0f32; XE];
        add(&emb, &pos_table, &mut x);
        obs_x0.observe_all(&x);
        for (b, w) in blocks.iter().enumerate() {
            let y = w.forward(attention, &x, &mut obs[b]);
            w.observe_inner(attention, &x, &mut obs_inner[b]);
            x = y;
        }
        float_outputs.push(x);
    }

    let p_emb = grid(&obs_emb);
    let p_pos = grid(&obs_pos);
    let p_x0 = grid(&obs_x0);
    let q_emb_table: [[i8; E]; VOCAB] = rows(&quantize_all(&emb_table, p_emb));
    let qembed = QEmbedding {
        table: &q_emb_table,
        requantizer: None,
    };
    let q_pos_table: [[i8; E]; S] = rows(&quantize_all(&pos_table, p_pos));
    let qpos = QPositionalEncoding1D {
        table: &q_pos_table,
        adder: build_add(p_emb, p_pos, p_x0, -128, 127).expect("usable scales"),
    };

    let mut grids = Vec::with_capacity(NUM_BLOCKS);
    let mut tables = Vec::with_capacity(NUM_BLOCKS);
    for (b, w) in blocks.iter().enumerate() {
        let [ln1, attn, skip1, ln2, ff1, ff2, blk_out] = &obs[b];
        let g = BlockGrids {
            input: if b == 0 { p_x0 } else { grid(&obs[b - 1][6]) },
            ln1: grid(ln1),
            attn: grid(attn),
            skip1: grid(skip1),
            ln2: grid(ln2),
            ff1: grid(ff1),
            ff2: grid(ff2),
            out: grid(blk_out),
        };
        tables.push(BlockTables {
            attn: AttentionWeights::new(&w.w_attn),
            ff1: DenseWeights::new(&w.w_ff1),
            ff2: DenseWeights::new(&w.w_ff2),
            ln1: LayerNormTables::new(&w.gamma, &w.beta, g.ln1.0),
            ln2: LayerNormTables::new(&w.gamma, &w.beta, g.ln2.0),
            exp_lut: match attention {
                Attention::Linear => [0; SOFTMAX_EXP_LUT_SIZE],
                Attention::Softmax => {
                    build_softmax_exp_lut(sym_scale(&obs_inner[b][3])).expect("usable scales")
                }
            },
        });
        grids.push(g);
    }
    let qblocks: Vec<QBlock> = (0..NUM_BLOCKS)
        .map(|b| QBlock::new(attention, &tables[b], &grids[b], &obs_inner[b]))
        .collect();
    let p_final = grids[NUM_BLOCKS - 1].out;

    let mut all_q_out = Vec::with_capacity(NUM_INPUTS);
    let mut worst_err = 0.0f32;
    for (s, seq) in tokens.iter().enumerate() {
        let mut q_emb = [[0i8; E]; S];
        let known = qembed.forward(seq, &mut q_emb);
        assert!(known, "a token outside the vocabulary");
        let mut q_x = [[0i8; E]; S];
        qpos.forward(&q_emb, &mut q_x);
        for qb in &qblocks {
            let mut next = [[0i8; E]; S];
            qb.forward(&q_x, &mut next);
            q_x = next;
        }
        let flat = parts::flat(&q_x);
        let deq: Vec<f32> = flat
            .iter()
            .map(|&q| dequantize(q, p_final.0, p_final.1))
            .collect();
        let err = max_abs_diff(&deq, &float_outputs[s]);
        if err > worst_err {
            worst_err = err;
        }
        if s == 0 {
            let path = out_dir.join(format!("{}.csv", attention.name()));
            parts::write_csv(&path, &float_outputs[0], &deq)?;
        }
        all_q_out.push(flat);
    }

    if golden {
        writeln!(out, "# {} golden output", attention.name())?;
        writeln!(out, "# blocks={NUM_BLOCKS} samples={NUM_INPUTS} cells={XE}")?;
        parts::write_samples(out, &all_q_out)?;
        return Ok(true);
    }

    let obs_final = &obs[NUM_BLOCKS - 1][6];
    let out_range = obs_final.max_value - obs_final.min_value;
    match attention {
        Attention::Linear => writeln!(out, "Transformer encoder STACK int8 vs float reference")?,
        Attention::Softmax => writeln!(
            out,
            "Transformer encoder STACK (softmax attention) int8 vs float"
        )?,
    }
    writeln!(
        out,
        "  vocab={VOCAB}  seq={S}  embed={E}  ffn={F}  blocks={NUM_BLOCKS}"
    )?;
    writeln!(out, "{}", range_line("embed ", &obs_emb, p_emb))?;
    if attention == Attention::Linear {
        writeln!(out, "{}", range_line("pos   ", &obs_pos, p_pos))?;
    }
    writeln!(out, "{}", range_line("stk in", &obs_x0, p_x0))?;
    writeln!(out, "{}", range_line("output", obs_final, p_final))?;
    writeln!(
        out,
        "  worst stack max-abs err: {worst_err:.5}   ({:.1}% of output range)",
        100.0f32 * worst_err / (out_range + 1e-6f32)
    )?;
    let percent = match attention {
        Attention::Linear => 40,
        Attention::Softmax => 50,
    };
    parts::check(out, worst_err, out_range, percent)
}
