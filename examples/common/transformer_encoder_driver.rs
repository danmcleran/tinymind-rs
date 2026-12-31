//! The int8 transformer encoder example's program, shared by
//! `examples/transformer_encoder_int8.rs` and
//! `tests/transformer_examples_golden.rs` (which runs it in-process against
//! the C++ goldens). Port of tinymind (C++)
//! `examples/transformer_encoder_int8/transformer_encoder_int8.cpp`.
//!
//! One encoder block (layer norm, linear attention, residual add, layer norm,
//! a two-layer ReLU feed-forward network, residual add) runs in float as a
//! reference, every activation tensor is calibrated on eight synthetic
//! inputs, and the same block runs in int8; the output is compared after
//! dequantization.

use std::io::{self, Write};
use std::path::Path;

use tinymind::int8::calibration::{
    RangeObserver, affine_params_asymmetric, build_add, build_requantizer, dequantize,
};
use tinymind::int8::{QAttention1D, QAttentionScratch, QDense, qrelu};

#[path = "transformer_parts.rs"]
mod parts;

use parts::{
    AttentionWeights, DenseWeights, LN_EPS, LayerNormTables, add, dense, grid, kv_matrix,
    layer_norm, linear_attention, max_abs_diff, projections, quantize_all, range_line, relu, rows,
    wave,
};

/// Sequence length.
const S: usize = 4;
/// Embedding width (= the attention's projection width).
const E: usize = 8;
/// Feed-forward inner width.
const F: usize = 16;
/// Calibration and test inputs.
const NUM_INPUTS: usize = 8;

const XE: usize = S * E;
const XF: usize = S * F;

/// The real weights (layer norms with gamma 1 and beta 0; zero biases).
struct Model {
    w_attn: Vec<f32>,
    b_attn: Vec<f32>,
    w_ff1: Vec<f32>,
    b_ff1: Vec<f32>,
    w_ff2: Vec<f32>,
    b_ff2: Vec<f32>,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

/// One block's float intermediates.
struct Trace {
    ln1: Vec<f32>,
    attn: Vec<f32>,
    skip1: Vec<f32>,
    ln2: Vec<f32>,
    ff1: Vec<f32>,
    ff2: Vec<f32>,
    out: Vec<f32>,
}

impl Model {
    fn new() -> Self {
        Model {
            w_attn: wave(3 * E * E, 0.18, 7.0, false),
            b_attn: vec![0.0; 3 * E],
            w_ff1: wave(F * E, 0.22, 5.0, true),
            b_ff1: vec![0.0; F],
            w_ff2: wave(E * F, 0.20, 11.0, false),
            b_ff2: vec![0.0; E],
            gamma: vec![1.0; E],
            beta: vec![0.0; E],
        }
    }

    fn forward(&self, input: &[f32]) -> Trace {
        let mut t = Trace {
            ln1: vec![0.0; XE],
            attn: vec![0.0; XE],
            skip1: vec![0.0; XE],
            ln2: vec![0.0; XE],
            ff1: vec![0.0; XF],
            ff2: vec![0.0; XE],
            out: vec![0.0; XE],
        };
        layer_norm(input, &self.gamma, &self.beta, LN_EPS, E, &mut t.ln1);
        linear_attention(&t.ln1, &self.w_attn, &self.b_attn, E, &mut t.attn);
        add(&t.attn, input, &mut t.skip1);
        layer_norm(&t.skip1, &self.gamma, &self.beta, LN_EPS, E, &mut t.ln2);
        dense(&t.ln2, &self.w_ff1, &self.b_ff1, E, F, &mut t.ff1);
        relu(&mut t.ff1);
        dense(&t.ff1, &self.w_ff2, &self.b_ff2, F, E, &mut t.ff2);
        add(&t.skip1, &t.ff2, &mut t.out);
        t
    }
}

/// Run the example. With `golden`, `out` gets the C++ example's `--golden`
/// dump instead of its report. Returns whether the error check passed.
pub fn run(out_dir: &Path, golden: bool, out: &mut impl Write) -> io::Result<bool> {
    let model = Model::new();

    let inputs: Vec<Vec<f32>> = (0..NUM_INPUTS)
        .map(|s| {
            (0..XE)
                .map(|i| {
                    let phase = (s * XE + i) as f32 * 0.21f32;
                    0.8f32 * phase.sin() + 0.2f32 * ((i % 5) as i32 - 2) as f32
                })
                .collect()
        })
        .collect();

    let mut obs = [RangeObserver::new(); 8];
    let [
        obs_in,
        obs_ln1,
        obs_attn,
        obs_skip1,
        obs_ln2,
        obs_ff1,
        obs_ff2,
        obs_out,
    ] = &mut obs;
    let mut float_outputs = Vec::with_capacity(NUM_INPUTS);
    for x in &inputs {
        let t = model.forward(x);
        obs_in.observe_all(x);
        obs_ln1.observe_all(&t.ln1);
        obs_attn.observe_all(&t.attn);
        obs_skip1.observe_all(&t.skip1);
        obs_ln2.observe_all(&t.ln2);
        obs_ff1.observe_all(&t.ff1);
        obs_ff2.observe_all(&t.ff2);
        obs_out.observe_all(&t.out);
        float_outputs.push(t.out);
    }
    let p_in = grid(obs_in);
    let p_ln1 = grid(obs_ln1);
    let p_attn = grid(obs_attn);
    let p_skip1 = grid(obs_skip1);
    let p_ln2 = grid(obs_ln2);
    let p_ff1 = grid(obs_ff1);
    let p_ff2 = grid(obs_ff2);
    let p_out = grid(obs_out);

    // The attention's inner ranges, from the projections of each input's
    // first layer norm.
    let mut inner = [RangeObserver::new(); 4];
    for x in &inputs {
        let mut ln1 = vec![0.0f32; XE];
        layer_norm(x, &model.gamma, &model.beta, LN_EPS, E, &mut ln1);
        let (mut q, mut k, mut v) = (vec![0.0; XE], vec![0.0; XE], vec![0.0; XE]);
        let mut kv = vec![0.0; E * E];
        projections(
            &ln1,
            &model.w_attn,
            &model.b_attn,
            E,
            true,
            &mut q,
            &mut k,
            &mut v,
        );
        kv_matrix(&k, &v, E, &mut kv);
        for (o, b) in inner.iter_mut().zip([&q, &k, &v, &kv]) {
            o.observe_all(b);
        }
    }
    let [obs_q, obs_k, obs_v, obs_kv] = &inner;
    let p_q = affine_params_asymmetric(0.0, obs_q.max_value, -128, 127).expect("usable scales");
    let p_k = affine_params_asymmetric(0.0, obs_k.max_value, -128, 127).expect("usable scales");
    let p_v = grid(obs_v);
    let p_kv = grid(obs_kv);

    let attn_w = AttentionWeights::<E>::new(&model.w_attn);
    let [wq_scale, wk_scale, wv_scale] = attn_w.scales;
    let bias = |g: usize, w_scale: f32| -> [i32; E] {
        core::array::from_fn(|p| {
            let b = model.b_attn[g * E + p];
            (f64::from(b) / (f64::from(p_ln1.0) * f64::from(w_scale))).round() as i64 as i32
        })
    };
    let qb_attn = [bias(0, wq_scale), bias(1, wk_scale), bias(2, wv_scale)];
    let ff1_w = DenseWeights::<E, F>::new(&model.w_ff1);
    let ff2_w = DenseWeights::<F, E>::new(&model.w_ff2);
    let qb_ff1 = [0i32; F];
    let qb_ff2 = [0i32; E];

    let ln1_t = LayerNormTables::<E>::new(&model.gamma, &model.beta, p_ln1.0);
    let ln2_t = LayerNormTables::<E>::new(&model.gamma, &model.beta, p_ln2.0);
    let qln1 = ln1_t.layer::<S>(p_in.0, p_ln1);
    let qln2 = ln2_t.layer::<S>(p_skip1.0, p_ln2);
    let qattn = QAttention1D::<S, E, E> {
        weights: &attn_w.weights,
        biases: Some(&qb_attn),
        input_zero_point: p_ln1.1 as i8,
        q_zero_point: p_q.1 as i8,
        k_zero_point: p_k.1 as i8,
        v_zero_point: p_v.1 as i8,
        kv_zero_point: p_kv.1 as i8,
        q_requantizer: build_requantizer(p_ln1.0, wq_scale, p_q.0, p_q.1, p_q.1, 127)
            .expect("usable scales"),
        k_requantizer: build_requantizer(p_ln1.0, wk_scale, p_k.0, p_k.1, p_k.1, 127)
            .expect("usable scales"),
        v_requantizer: build_requantizer(p_ln1.0, wv_scale, p_v.0, p_v.1, -128, 127)
            .expect("usable scales"),
        kv_requantizer: build_requantizer(p_k.0, p_v.0, p_kv.0, p_kv.1, -128, 127)
            .expect("usable scales"),
        output_requantizer: build_requantizer(p_q.0, p_kv.0, p_attn.0, p_attn.1, -128, 127)
            .expect("usable scales"),
    };
    let qadd1 = build_add(p_attn, p_in, p_skip1, -128, 127).expect("usable scales");
    let qff1 = QDense::<E, F> {
        weights: &ff1_w.weights,
        biases: Some(&qb_ff1),
        input_zero_point: p_ln2.1 as i8,
        requantizer: build_requantizer(p_ln2.0, ff1_w.scale, p_ff1.0, p_ff1.1, p_ff1.1, 127)
            .expect("usable scales"),
    };
    let qff2 = QDense::<F, E> {
        weights: &ff2_w.weights,
        biases: Some(&qb_ff2),
        input_zero_point: p_ff1.1 as i8,
        requantizer: build_requantizer(p_ff1.0, ff2_w.scale, p_ff2.0, p_ff2.1, -128, 127)
            .expect("usable scales"),
    };
    let qadd2 = build_add(p_skip1, p_ff2, p_out, -128, 127).expect("usable scales");

    let mut scratch = QAttentionScratch::<S, E>::new();
    let mut all_q_out = Vec::with_capacity(NUM_INPUTS);
    let mut worst_err = 0.0f32;
    for (s, x) in inputs.iter().enumerate() {
        let q_in: [[i8; E]; S] = rows(&quantize_all(x, p_in));
        let mut q_ln1 = [[0i8; E]; S];
        qln1.forward(&q_in, &mut q_ln1);
        let mut q_attn = [[0i8; E]; S];
        qattn.forward(&q_ln1, &mut scratch, &mut q_attn);
        let mut q_skip1 = [[0i8; E]; S];
        qadd1.forward(&q_attn, &q_in, &mut q_skip1);
        let mut q_ln2 = [[0i8; E]; S];
        qln2.forward(&q_skip1, &mut q_ln2);
        let mut q_ff1 = [[0i8; F]; S];
        for (row, o) in q_ln2.iter().zip(q_ff1.iter_mut()) {
            *o = qff1.forward(row);
        }
        for v in q_ff1.iter_mut().flatten() {
            *v = qrelu(*v, p_ff1.1 as i8);
        }
        let mut q_ff2 = [[0i8; E]; S];
        for (row, o) in q_ff1.iter().zip(q_ff2.iter_mut()) {
            *o = qff2.forward(row);
        }
        let mut q_out = [[0i8; E]; S];
        qadd2.forward(&q_skip1, &q_ff2, &mut q_out);
        let flat = parts::flat(&q_out);

        let deq: Vec<f32> = flat
            .iter()
            .map(|&q| dequantize(q, p_out.0, p_out.1))
            .collect();
        let err = max_abs_diff(&deq, &float_outputs[s]);
        if err > worst_err {
            worst_err = err;
        }
        if s == 0 {
            let path = out_dir.join("transformer_encoder_int8.csv");
            parts::write_csv(&path, &float_outputs[0], &deq)?;
        }
        all_q_out.push(flat);
    }

    if golden {
        writeln!(out, "# transformer_encoder_int8 golden output")?;
        writeln!(out, "# samples={NUM_INPUTS} cells={XE}")?;
        parts::write_samples(out, &all_q_out)?;
        return Ok(true);
    }

    let out_range = obs_out.max_value - obs_out.min_value;
    writeln!(out, "Transformer encoder int8 vs float reference")?;
    for (name, o, p) in [
        ("input ", &*obs_in, p_in),
        ("ln1   ", &*obs_ln1, p_ln1),
        ("attn  ", &*obs_attn, p_attn),
        ("skip1 ", &*obs_skip1, p_skip1),
        ("ln2   ", &*obs_ln2, p_ln2),
        ("ff1   ", &*obs_ff1, p_ff1),
        ("ff2   ", &*obs_ff2, p_ff2),
        ("output", &*obs_out, p_out),
    ] {
        writeln!(out, "{}", range_line(name, o, p))?;
    }
    writeln!(
        out,
        "  worst block max-abs err: {worst_err:.5}   ({:.1}% of output range)",
        100.0f32 * worst_err / (out_range + 1e-6f32)
    )?;
    parts::check(out, worst_err, out_range, 40)
}
