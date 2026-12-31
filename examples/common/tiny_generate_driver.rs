//! The int8 autoregressive generation example's program, shared by
//! `examples/tiny_generate_int8.rs` and `tests/transformer_examples_golden.rs`
//! (which runs it in-process against the C++ goldens). Port of tinymind (C++)
//! `examples/tiny_generate_int8/tiny_generate_int8.cpp`.
//!
//! A decoder-only nano language model generates one token at a time: each
//! token goes through an embedding, a positional add, causal linear
//! self-attention by `step` (the whole history is one fixed `E x E` state),
//! a feed-forward network and a vocabulary head; the arg-max is fed back.
//! The weights make it a "+1 counter". The same model runs in float, and the
//! int8 greedy decode must pick at least 90% of the float tokens.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::int8::calibration::{
    RangeObserver, affine_params_asymmetric, build_add, build_requantizer,
    sinusoidal_positional_table,
};
use tinymind::int8::{
    QAttentionScratch, QCausalAttention1D, QDense, QEmbedding, QLinearKvState, qrelu,
};

#[path = "transformer_parts.rs"]
mod parts;

use parts::{
    AttentionWeights, DenseWeights, LN_EPS, LayerNormTables, grid, layer_norm, quantize_all, rows,
    wave,
};

/// Token vocabulary.
const VOCAB: usize = 8;
/// Model width (= the attention projection width).
const E: usize = 8;
/// Feed-forward inner width.
const F: usize = 16;
/// Seed tokens per prompt.
const PROMPT: usize = 2;
/// Tokens generated after the prompt.
const GEN: usize = 12;
/// Steps per prompt.
const MAXLEN: usize = PROMPT + GEN;
/// The seed prompts.
const PROMPTS: [[usize; PROMPT]; 4] = [[1, 5], [3, 6], [7, 2], [4, 0]];

/// The real weights: one-hot embeddings, a small positional table, small
/// attention and FFN weights (zero biases, layer norms with gamma 1 and
/// beta 0) and a shift-by-one head, so the model predicts token + 1.
struct Weights {
    emb: Vec<f32>,
    pos: Vec<f32>,
    w_attn: Vec<f32>,
    w1: Vec<f32>,
    w2: Vec<f32>,
    w_head: Vec<f32>,
    gamma: Vec<f32>,
    zeros: Vec<f32>,
}

impl Weights {
    fn new() -> Self {
        let mut emb = vec![0.0f32; VOCAB * E];
        for tk in 0..VOCAB {
            emb[tk * E + tk] = 1.0;
        }
        let mut pos = vec![0.0f32; MAXLEN * E];
        sinusoidal_positional_table(MAXLEN, E, &mut pos);
        for p in &mut pos {
            *p *= 0.06f32;
        }
        let mut w_head = vec![0.0f32; VOCAB * E];
        for c in 0..VOCAB {
            w_head[c * E + (c + VOCAB - 1) % VOCAB] = 1.0;
        }
        Weights {
            emb,
            pos,
            w_attn: wave(3 * E * E, 0.04, 8.0, false),
            w1: wave(F * E, 0.05, 6.0, true),
            w2: wave(E * F, 0.05, 10.0, false),
            w_head,
            gamma: vec![1.0; E],
            // Long enough for every zero bias (3 * E attention, F, E, VOCAB).
            zeros: vec![0.0; 3 * E],
        }
    }
}

/// Every observed tensor.
#[derive(Default)]
struct Obs {
    x: RangeObserver,
    ln1: RangeObserver,
    q: RangeObserver,
    k: RangeObserver,
    v: RangeObserver,
    kv: RangeObserver,
    attn: RangeObserver,
    skip1: RangeObserver,
    ln2: RangeObserver,
    ff1: RangeObserver,
    ff2: RangeObserver,
    h: RangeObserver,
    logit: RangeObserver,
}

/// First index of the largest value.
fn argmax<T: PartialOrd>(x: &[T]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate().skip(1) {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

/// One float decode step with the running `K^T V` state; returns the
/// predicted next token.
fn float_step(
    w: &Weights,
    kv: &mut [f32; E * E],
    token: usize,
    pos: usize,
    obs: &mut Obs,
) -> usize {
    let x: Vec<f32> = (0..E)
        .map(|e| w.emb[token * E + e] + w.pos[pos * E + e])
        .collect();
    let beta = &w.zeros[..E];
    let mut ln1 = [0.0f32; E];
    layer_norm(&x, &w.gamma, beta, LN_EPS, E, &mut ln1);
    let (mut q, mut k, mut v) = ([0.0f32; E], [0.0f32; E], [0.0f32; E]);
    parts::projections(&ln1, &w.w_attn, &w.zeros, E, true, &mut q, &mut k, &mut v);
    for i in 0..E {
        for j in 0..E {
            kv[i * E + j] += k[i] * v[j];
        }
    }
    let mut attn = [0.0f32; E];
    parts::query_kv(&q, kv, E, &mut attn);
    let mut skip1 = [0.0f32; E];
    parts::add(&attn, &x, &mut skip1);
    let mut ln2 = [0.0f32; E];
    layer_norm(&skip1, &w.gamma, beta, LN_EPS, E, &mut ln2);
    let mut ff1 = [0.0f32; F];
    parts::dense(&ln2, &w.w1, &w.zeros, E, F, &mut ff1);
    parts::relu(&mut ff1);
    let mut ff2 = [0.0f32; E];
    parts::dense(&ff1, &w.w2, &w.zeros, F, E, &mut ff2);
    let mut h = [0.0f32; E];
    parts::add(&skip1, &ff2, &mut h);
    let mut logits = [0.0f32; VOCAB];
    parts::dense(&h, &w.w_head, &w.zeros, E, VOCAB, &mut logits);
    for (o, b) in [
        (&mut obs.x, &x[..]),
        (&mut obs.ln1, &ln1),
        (&mut obs.q, &q),
        (&mut obs.k, &k),
        (&mut obs.v, &v),
        (&mut obs.kv, &kv[..]),
        (&mut obs.attn, &attn),
        (&mut obs.skip1, &skip1),
        (&mut obs.ln2, &ln2),
        (&mut obs.ff1, &ff1),
        (&mut obs.ff2, &ff2),
        (&mut obs.h, &h),
        (&mut obs.logit, &logits),
    ] {
        o.observe_all(b);
    }
    argmax(&logits)
}

/// Generate from every prompt with `step(token, position) -> prediction`
/// (position 0 starts a prompt: the step resets its state there); returns
/// the `GEN` generated tokens of each prompt.
fn generate(mut step: impl FnMut(usize, usize) -> usize) -> Vec<[usize; GEN]> {
    PROMPTS
        .iter()
        .map(|prompt| {
            let mut out = [0usize; GEN];
            let mut token = prompt[0];
            for t in 0..MAXLEN {
                let pred = step(token, t);
                let next = if t + 1 < PROMPT { prompt[t + 1] } else { pred };
                if t + 1 >= PROMPT && t + 1 - PROMPT < GEN {
                    out[t + 1 - PROMPT] = next;
                }
                token = next;
            }
            out
        })
        .collect()
}

/// Run the example. With `golden`, `out` gets the C++ example's `--golden`
/// dump instead of its report. Returns whether the token check passed.
pub fn run(out_dir: &Path, golden: bool, out: &mut impl Write) -> io::Result<bool> {
    let w = Weights::new();

    let mut obs = Obs::default();
    let mut kv = [0.0f32; E * E];
    let float_gen = generate(|token, pos| {
        if pos == 0 {
            kv = [0.0; E * E];
        }
        float_step(&w, &mut kv, token, pos, &mut obs)
    });

    let relu_grid = |o: &RangeObserver| {
        affine_params_asymmetric(0.0, o.max_value, -128, 127).expect("usable scales")
    };
    // The embedding and positional tables share the input grid.
    let p_x = grid(&obs.x);
    let (p_ln1, p_q, p_k, p_v, p_kv) = (
        grid(&obs.ln1),
        relu_grid(&obs.q),
        relu_grid(&obs.k),
        grid(&obs.v),
        grid(&obs.kv),
    );
    let (p_attn, p_skip1, p_ln2) = (grid(&obs.attn), grid(&obs.skip1), grid(&obs.ln2));
    let (p_ff1, p_ff2, p_h, p_logit) = (
        relu_grid(&obs.ff1),
        grid(&obs.ff2),
        grid(&obs.h),
        grid(&obs.logit),
    );

    let q_emb: [[i8; E]; VOCAB] = rows(&quantize_all(&w.emb, p_x));
    let q_pos: [[i8; E]; MAXLEN] = rows(&quantize_all(&w.pos, p_x));
    let qembed = QEmbedding {
        table: &q_emb,
        requantizer: None,
    };
    let attn_w = AttentionWeights::<E>::new(&w.w_attn);
    let [wq, wk, wv] = attn_w.scales;
    let ff1_w = DenseWeights::<E, F>::new(&w.w1);
    let ff2_w = DenseWeights::<F, E>::new(&w.w2);
    let head_w = DenseWeights::<E, VOCAB>::new(&w.w_head);
    // The head's biases are zero in any units.
    let zero_attn = [[0i32; E]; 3];
    let (zero_f, zero_e, zero_v) = ([0i32; F], [0i32; E], [0i32; VOCAB]);

    let q_posadd = build_add(p_x, p_x, p_x, -128, 127).expect("usable scales");
    let ln1_t = LayerNormTables::<E>::new(&w.gamma, &w.zeros[..E], p_ln1.0);
    let ln2_t = LayerNormTables::<E>::new(&w.gamma, &w.zeros[..E], p_ln2.0);
    let q_ln1 = ln1_t.layer::<1>(p_x.0, p_ln1);
    let q_ln2 = ln2_t.layer::<1>(p_skip1.0, p_ln2);
    let q_attn = QCausalAttention1D::<MAXLEN, E, E> {
        weights: &attn_w.weights,
        biases: Some(&zero_attn),
        input_zero_point: p_ln1.1 as i8,
        q_zero_point: p_q.1 as i8,
        k_zero_point: p_k.1 as i8,
        v_zero_point: p_v.1 as i8,
        kv_zero_point: p_kv.1 as i8,
        q_requantizer: build_requantizer(p_ln1.0, wq, p_q.0, p_q.1, p_q.1, 127)
            .expect("usable scales"),
        k_requantizer: build_requantizer(p_ln1.0, wk, p_k.0, p_k.1, p_k.1, 127)
            .expect("usable scales"),
        v_requantizer: build_requantizer(p_ln1.0, wv, p_v.0, p_v.1, -128, 127)
            .expect("usable scales"),
        kv_requantizer: build_requantizer(p_k.0, p_v.0, p_kv.0, p_kv.1, -128, 127)
            .expect("usable scales"),
        output_requantizer: build_requantizer(p_q.0, p_kv.0, p_attn.0, p_attn.1, -128, 127)
            .expect("usable scales"),
    };
    let q_add1 = build_add(p_attn, p_x, p_skip1, -128, 127).expect("usable scales");
    let q_add2 = build_add(p_skip1, p_ff2, p_h, -128, 127).expect("usable scales");
    let q_ff1 = QDense::<E, F> {
        weights: &ff1_w.weights,
        biases: Some(&zero_f),
        input_zero_point: p_ln2.1 as i8,
        requantizer: build_requantizer(p_ln2.0, ff1_w.scale, p_ff1.0, p_ff1.1, p_ff1.1, 127)
            .expect("usable scales"),
    };
    let q_ff2 = QDense::<F, E> {
        weights: &ff2_w.weights,
        biases: Some(&zero_e),
        input_zero_point: p_ff1.1 as i8,
        requantizer: build_requantizer(p_ff1.0, ff2_w.scale, p_ff2.0, p_ff2.1, -128, 127)
            .expect("usable scales"),
    };
    let q_head = QDense::<E, VOCAB> {
        weights: &head_w.weights,
        biases: Some(&zero_v),
        input_zero_point: p_h.1 as i8,
        requantizer: build_requantizer(p_h.0, head_w.scale, p_logit.0, p_logit.1, -128, 127)
            .expect("usable scales"),
    };

    let mut state = QLinearKvState::<E>::new();
    let mut scratch = QAttentionScratch::<1, E>::new();
    let int8_gen = generate(|token, t| {
        if t == 0 {
            state.reset();
        }
        {
            let mut emb = [[0i8; E]; 1];
            let known = qembed.forward(&[token as i32], &mut emb);
            assert!(known, "a token outside the vocabulary");
            let mut x = [[0i8; E]; 1];
            q_posadd.forward(&emb[0], &q_pos[t], &mut x[0]);
            let mut ln1 = [[0i8; E]; 1];
            q_ln1.forward(&x, &mut ln1);
            let mut attn = [[0i8; E]; 1];
            q_attn.step(&ln1[0], &mut state, &mut scratch, &mut attn[0]);
            let mut skip1 = [[0i8; E]; 1];
            q_add1.forward(&attn, &x, &mut skip1);
            let mut ln2 = [[0i8; E]; 1];
            q_ln2.forward(&skip1, &mut ln2);
            let mut ff1 = [0i8; F];
            q_ff1.forward(&ln2[0], &mut ff1);
            for v in &mut ff1 {
                *v = qrelu(*v, q_ff1.requantizer.zero_point);
            }
            let mut ff2 = [0i8; E];
            q_ff2.forward(&ff1, &mut ff2);
            let mut h = [0i8; E];
            q_add2.forward(&skip1[0], &ff2, &mut h);
            let mut logits = [0i8; VOCAB];
            q_head.forward(&h, &mut logits);
            argmax(&logits)
        }
    });
    let total = PROMPTS.len() * GEN;
    let matches = float_gen
        .iter()
        .flatten()
        .zip(int8_gen.iter().flatten())
        .filter(|(a, b)| a == b)
        .count();

    let mut csv = BufWriter::new(File::create(out_dir.join("tiny_generate_int8.csv"))?);
    writeln!(csv, "index,float,int8")?;
    for (i, (f, q)) in float_gen
        .iter()
        .flatten()
        .zip(int8_gen.iter().flatten())
        .enumerate()
    {
        writeln!(csv, "{i},{f},{q}")?;
    }
    csv.flush()?;

    if golden {
        writeln!(out, "# tiny_generate_int8 golden output")?;
        writeln!(
            out,
            "# prompts={} gen={GEN} token_match={matches}/{total}",
            PROMPTS.len()
        )?;
        for (p, g) in PROMPTS.iter().zip(&int8_gen) {
            write!(out, "prompt {} {} ->", p[0], p[1])?;
            for t in g {
                write!(out, " {t}")?;
            }
            writeln!(out)?;
        }
        return Ok(true);
    }

    writeln!(
        out,
        "Tiny autoregressive generation in int8 (decoder-only nano-LM)"
    )?;
    writeln!(
        out,
        "  vocab={VOCAB}  model={E}  ffn={F}  prompt={PROMPT}  generate={GEN}"
    )?;
    writeln!(
        out,
        "  KV state: {E} x {E} int32 (fixed -- independent of sequence length)"
    )?;
    for ((p, f), q) in PROMPTS.iter().zip(&float_gen).zip(&int8_gen) {
        write!(out, "  prompt [{} {}] -> float:", p[0], p[1])?;
        for t in f {
            write!(out, " {t}")?;
        }
        write!(out, "\n{:18} int8 :", "")?;
        for t in q {
            write!(out, " {t}")?;
        }
        writeln!(out)?;
    }
    writeln!(
        out,
        "  int8 greedy decode reproduces {matches} / {total} float tokens ({:.1}%)",
        100.0f32 * matches as f32 / total as f32
    )?;
    if matches < total * 9 / 10 {
        writeln!(out, "FAIL: only {matches} / {total} tokens matched")?;
        return Ok(false);
    }
    writeln!(out, "PASS")?;
    Ok(true)
}
