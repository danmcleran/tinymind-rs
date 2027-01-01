//! Pieces shared by the int8 transformer examples' drivers (ports of
//! tinymind (C++) `examples/transformer_encoder_int8`,
//! `transformer_encoder_stack_int8`, `transformer_encoder_stack_softmax_int8`,
//! `seq2seq_int8`, `seq2seq_softmax_int8` and `tiny_generate_int8`): the float
//! reference operations, weight quantization and the int8 layer builders
//! those programs repeat. Each float operation follows the C++ loop and
//! expression order in `f32`, so the float references match bit for bit.
//! Tensors are flat row-major slices; the row count comes from the length.

#![allow(dead_code)]

use tinymind::int8::Multiplier;
use tinymind::int8::QLayerNorm1D;
use tinymind::int8::Quantization;
use tinymind::int8::calibration::{
    RangeObserver, affine_params_asymmetric, build_layer_norm_output_params, quantize,
    quantize_layer_norm_beta, quantize_layer_norm_epsilon, quantize_layer_norm_gamma,
};

/// Layer norm's epsilon in every example.
pub const LN_EPS: f32 = 1e-3;

/// `amp * sin(freq * i / n)` (or `cos`) for `i` in `0..n`: the examples'
/// deterministic weights.
pub fn wave(n: usize, amp: f32, freq: f32, cos: bool) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = i as f32 / n as f32;
            amp * if cos {
                (freq * t).cos()
            } else {
                (freq * t).sin()
            }
        })
        .collect()
}

/// Float layer norm over each row of `e` values (C++ `floatLayerNorm`).
pub fn layer_norm(input: &[f32], gamma: &[f32], beta: &[f32], eps: f32, e: usize, out: &mut [f32]) {
    for (row, out_row) in input.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
        let mut m = 0.0f32;
        for &x in row {
            m += x;
        }
        m /= e as f32;
        let mut v = 0.0f32;
        for &x in row {
            let d = x - m;
            v += d * d;
        }
        v /= e as f32;
        let inv = 1.0f32 / (v + eps).sqrt();
        for (i, o) in out_row.iter_mut().enumerate() {
            *o = gamma[i] * (row[i] - m) * inv + beta[i];
        }
    }
}

/// The attention's Q, K and V projections of each row of `x` (`e` wide; `w`
/// is `[W_q, W_k, W_v]`, each `e x e` input-major, `b` their biases). With
/// `relu`, Q and K go through a ReLU (the linear attention's kernel).
#[allow(clippy::too_many_arguments)]
pub fn projections(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    e: usize,
    relu: bool,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
) {
    let (wq, wk, wv) = (&w[..e * e], &w[e * e..2 * e * e], &w[2 * e * e..]);
    let (bq, bk, bv) = (&b[..e], &b[e..2 * e], &b[2 * e..]);
    for t in 0..x.len() / e {
        for p in 0..e {
            let (mut aq, mut ak, mut av) = (bq[p], bk[p], bv[p]);
            for i in 0..e {
                aq += wq[i * e + p] * x[t * e + i];
                ak += wk[i * e + p] * x[t * e + i];
                av += wv[i * e + p] * x[t * e + i];
            }
            if relu {
                q[t * e + p] = if aq < 0.0 { 0.0 } else { aq };
                k[t * e + p] = if ak < 0.0 { 0.0 } else { ak };
            } else {
                q[t * e + p] = aq;
                k[t * e + p] = ak;
            }
            v[t * e + p] = av;
        }
    }
}

/// `K^T V` over every row of `k` and `v` (`e x e`).
pub fn kv_matrix(k: &[f32], v: &[f32], e: usize, kv: &mut [f32]) {
    let rows = k.len() / e;
    for i in 0..e {
        for j in 0..e {
            let mut a = 0.0f32;
            for t in 0..rows {
                a += k[t * e + i] * v[t * e + j];
            }
            kv[i * e + j] = a;
        }
    }
}

/// `y = q (K^T V)` row by row.
pub fn query_kv(q: &[f32], kv: &[f32], e: usize, y: &mut [f32]) {
    for t in 0..q.len() / e {
        for j in 0..e {
            let mut a = 0.0f32;
            for i in 0..e {
                a += q[t * e + i] * kv[i * e + j];
            }
            y[t * e + j] = a;
        }
    }
}

/// Float linear (ReLU-kernel) attention (C++ `floatLinearAttention`).
pub fn linear_attention(x: &[f32], w: &[f32], b: &[f32], e: usize, y: &mut [f32]) {
    let n = x.len();
    let (mut q, mut k, mut v, mut kv) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; e * e]);
    projections(x, w, b, e, true, &mut q, &mut k, &mut v);
    kv_matrix(&k, &v, e, &mut kv);
    query_kv(&q, &kv, e, y);
}

/// Where `softmax_attention` writes its q, k and v projections and scaled
/// scores.
pub type Observed<'a> = (&'a mut [f32], &'a mut [f32], &'a mut [f32], &'a mut [f32]);

/// Float softmax attention over all rows (C++ `floatSoftmaxAttention`). The
/// projections and the scaled scores (`s x s`) go to `observed` if given.
pub fn softmax_attention(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    e: usize,
    y: &mut [f32],
    observed: Option<Observed<'_>>,
) {
    let n = x.len();
    let s = n / e;
    let (mut q, mut k, mut v) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    projections(x, w, b, e, false, &mut q, &mut k, &mut v);
    let inv_sqrt_p = 1.0f32 / (e as f32).sqrt();
    let mut scores = vec![0.0f32; s * s];
    for t in 0..s {
        for u in 0..s {
            let mut a = 0.0f32;
            for p in 0..e {
                a += q[t * e + p] * k[u * e + p];
            }
            scores[t * s + u] = a * inv_sqrt_p;
        }
    }
    let mut probs = vec![0.0f32; s];
    for t in 0..s {
        let row = &scores[t * s..(t + 1) * s];
        let mut mx = row[0];
        for &r in &row[1..] {
            if r > mx {
                mx = r;
            }
        }
        let mut denom = 0.0f32;
        for (p, &r) in probs.iter_mut().zip(row) {
            *p = (r - mx).exp();
            denom += *p;
        }
        for p in probs.iter_mut() {
            *p /= denom;
        }
        for j in 0..e {
            let mut a = 0.0f32;
            for (u, &p) in probs.iter().enumerate() {
                a += p * v[u * e + j];
            }
            y[t * e + j] = a;
        }
    }
    if let Some((oq, ok, ov, os)) = observed {
        oq.copy_from_slice(&q);
        ok.copy_from_slice(&k);
        ov.copy_from_slice(&v);
        os.copy_from_slice(&scores);
    }
}

/// Float dense layer on every row; `w` is `(out_dim, in_dim)` row-major.
pub fn dense(input: &[f32], w: &[f32], b: &[f32], in_dim: usize, out_dim: usize, out: &mut [f32]) {
    for t in 0..input.len() / in_dim {
        for o in 0..out_dim {
            let mut a = b[o];
            for i in 0..in_dim {
                a += w[o * in_dim + i] * input[t * in_dim + i];
            }
            out[t * out_dim + o] = a;
        }
    }
}

pub fn relu(x: &mut [f32]) {
    for v in x {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

pub fn add(a: &[f32], b: &[f32], y: &mut [f32]) {
    for ((y, &a), &b) in y.iter_mut().zip(a).zip(b) {
        *y = a + b;
    }
}

pub fn absmax(b: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for &v in b {
        let a = if v < 0.0 { -v } else { v };
        if a > m {
            m = a;
        }
    }
    m
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for (&p, &q) in a.iter().zip(b) {
        let d = (p - q).abs();
        if d > m {
            m = d;
        }
    }
    m
}

/// Symmetric int8 weights, clamped to +-127 (C++ `quantizeSymToI8`).
pub fn quantize_sym(src: &[f32], scale: f32) -> Vec<i8> {
    src.iter()
        .map(|&x| {
            (f64::from(x) / f64::from(scale))
                .round()
                .clamp(-127.0, 127.0) as i8
        })
        .collect()
}

/// A symmetric scale (zero point 0) from an observed range, floored so an
/// all-zero tensor still gives a finite multiplier (C++ `symScale` applied
/// to the larger magnitude, as the examples write it).
pub fn sym_scale(o: &RangeObserver) -> f32 {
    let absmax = if o.max_value > -o.min_value {
        o.max_value
    } else {
        -o.min_value
    };
    let a = if absmax > 1e-6f32 { absmax } else { 1e-6f32 };
    a / 127.0
}

/// The asymmetric int8 grid of an observed range.
pub fn grid(o: &RangeObserver) -> Quantization {
    affine_params_asymmetric(o.min_value, o.max_value, -128..=127).unwrap()
}

/// Quantize a flat buffer onto a grid (C++ `quantizeBuffer`).
pub fn quantize_all(src: &[f32], g: Quantization) -> Vec<i8> {
    src.iter().map(|&x| quantize(x, g, -128..=127)).collect()
}

/// `N` rows of `C` from a flat buffer.
pub fn rows<T: Copy + Default, const C: usize, const N: usize>(flat: &[T]) -> [[T; C]; N] {
    core::array::from_fn(|r| core::array::from_fn(|c| flat[r * C + c]))
}

/// A flat copy of nested rows.
pub fn flat<T: Copy, const C: usize>(rows: &[[T; C]]) -> Vec<T> {
    rows.iter().flatten().copied().collect()
}

/// Quantized layer-norm parameters: gamma (Q1.14) and beta on the output grid.
pub struct LayerNormTables<const E: usize> {
    pub gamma: [i16; E],
    pub beta: [i32; E],
}

impl<const E: usize> LayerNormTables<E> {
    pub fn new(gamma: &[f32], beta: &[f32], output_scale: f32) -> Self {
        let mut t = LayerNormTables {
            gamma: [0; E],
            beta: [0; E],
        };
        quantize_layer_norm_gamma(gamma, &mut t.gamma);
        quantize_layer_norm_beta(beta, output_scale, &mut t.beta).unwrap();
        t
    }

    /// The layer from an input grid's scale to `out`.
    pub fn layer<const S: usize>(
        &self,
        input_scale: f32,
        out: Quantization,
    ) -> QLayerNorm1D<'_, S, E> {
        let Multiplier {
            multiplier: output_multiplier,
            shift: output_shift,
        } = build_layer_norm_output_params(out.scale).unwrap();
        QLayerNorm1D {
            gamma: &self.gamma,
            beta: &self.beta,
            epsilon_q: quantize_layer_norm_epsilon(LN_EPS, input_scale).unwrap(),
            output_multiplier,
            output_shift,
            output_zero_point: out.zero_point as i8,
            qmin: -128,
            qmax: 127,
        }
    }
}

/// The attention's quantized weights `[W_q, W_k, W_v]` and their scales.
pub struct AttentionWeights<const E: usize> {
    pub weights: [[[i8; E]; E]; 3],
    pub scales: [f32; 3],
}

impl<const E: usize> AttentionWeights<E> {
    pub fn new(w: &[f32]) -> Self {
        let mut weights = [[[0i8; E]; E]; 3];
        let mut scales = [0.0f32; 3];
        for (g, (wg, sg)) in weights.iter_mut().zip(&mut scales).enumerate() {
            let slab = &w[g * E * E..(g + 1) * E * E];
            *sg = absmax(slab) / 127.0;
            *wg = rows::<i8, E, E>(&quantize_sym(slab, *sg));
        }
        AttentionWeights { weights, scales }
    }
}

/// A dense layer's quantized weights (`OUT x IN`) and scale.
pub struct DenseWeights<const IN: usize, const OUT: usize> {
    pub weights: [[i8; IN]; OUT],
    pub scale: f32,
}

impl<const IN: usize, const OUT: usize> DenseWeights<IN, OUT> {
    pub fn new(w: &[f32]) -> Self {
        let scale = absmax(w) / 127.0;
        DenseWeights {
            weights: rows::<i8, IN, OUT>(&quantize_sym(w, scale)),
            scale,
        }
    }
}

/// The C++ report line `  <name>  range: [min, max]  scale=.. zp=..`.
pub fn range_line(name: &str, o: &RangeObserver, g: Quantization) -> String {
    format!(
        "  {name}  range: [{:+.3}, {:+.3}]  scale={:.5} zp={}",
        o.min_value, o.max_value, g.scale, g.zero_point
    )
}

/// The CSV of the first sample: index, float, dequantized int8.
pub fn write_csv(path: &std::path::Path, float: &[f32], int8: &[f32]) -> std::io::Result<()> {
    use std::io::Write;
    let mut csv = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(csv, "index,float,int8")?;
    for (i, (&f, &d)) in float.iter().zip(int8).enumerate() {
        writeln!(csv, "{i},{f:.6},{d:.6}")?;
    }
    csv.flush()
}

/// The golden dump's `sample N: ...` lines.
pub fn write_samples(out: &mut impl std::io::Write, samples: &[Vec<i8>]) -> std::io::Result<()> {
    for (s, q) in samples.iter().enumerate() {
        write!(out, "sample {s}:")?;
        for v in q {
            write!(out, " {v}")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

/// The PASS/FAIL line against a tolerance of `percent` of the output range
/// (`percent / 100` rounds to the same `f32` as the C++ literal).
pub fn check(
    out: &mut impl std::io::Write,
    worst_err: f32,
    out_range: f32,
    percent: u32,
) -> std::io::Result<bool> {
    let tol = percent as f32 / 100.0 * out_range;
    if worst_err > tol {
        writeln!(out, "FAIL: error {worst_err:.5} > tolerance {tol:.5}")?;
        return Ok(false);
    }
    writeln!(out, "PASS (tolerance {tol:.5}, {percent}% of range)")?;
    Ok(true)
}

/// Float softmax attention of each query row over the key rows (all of
/// them, or with `causal` only rows `0..=t`), scores scaled by `1/sqrt(e)`
/// and observed one by one in `scores`. As the seq2seq examples write it:
/// the running maximum starts at -1e30 and each weight is `score / sum`.
pub fn softmax_rows(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    e: usize,
    causal: bool,
    y: &mut [f32],
    scores: &mut RangeObserver,
) {
    let inv_sqrt = 1.0f32 / (e as f32).sqrt();
    let mut sc = vec![0.0f32; k.len() / e];
    for t in 0..q.len() / e {
        let n = if causal { t + 1 } else { k.len() / e };
        let mut m = -1e30f32;
        for (j, s) in sc.iter_mut().enumerate().take(n) {
            let mut a = 0.0f32;
            for p in 0..e {
                a += q[t * e + p] * k[j * e + p];
            }
            *s = a * inv_sqrt;
            scores.observe(*s);
            if *s > m {
                m = *s;
            }
        }
        let mut sum = 0.0f32;
        for s in sc.iter_mut().take(n) {
            *s = (*s - m).exp();
            sum += *s;
        }
        for p in 0..e {
            let mut a = 0.0f32;
            for (j, &s) in sc.iter().enumerate().take(n) {
                a += (s / sum) * v[j * e + p];
            }
            y[t * e + p] = a;
        }
    }
}
