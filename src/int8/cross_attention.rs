//! Int8 cross-attention (encoder-decoder), ported from tinymind (C++)
//! `cpp/qcrossattention.hpp`. Re-exported from [`int8`](super).
//!
//! A decoder query stream attends to a fixed encoder memory, with no causal
//! mask. The keys and values depend only on the memory, so they are
//! prefilled once; each decoder token then costs one query projection and
//! one attention read. A sum that the C++ would overflow is held at the ends of
//! the `i32` range; within the C++ contract the results are identical.

use super::Requantizer;
use super::attention::{
    QSoftmaxKvCache, SOFTMAX_EXP_LUT_SIZE, centered_sum, column, lut_softmax, project,
};

/// Linear (ReLU-kernel) cross-attention (C++ `QCrossAttention1D`): the
/// encoder keys and values collapse into one `P x P` matrix `K^T V` at
/// [`prefill`](Self::prefill), and each decoder row is one `Q' (K^T V)` read
/// ([`query`](Self::query)).
///
/// `weights` is `[W_q, W_k, W_v]`, each `E x P`: `W_q` projects decoder
/// rows, `W_k` and `W_v` encoder rows (encoder and decoder share the model
/// width `E`). The decoder and the memory each have their own input zero
/// point. As in [`QAttention1D`](super::QAttention1D), a ReLU on the query
/// and key projections is folded into their requantizers' `qmin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QCrossAttention1D<'a, const DEC: usize, const ENC: usize, const E: usize, const P: usize>
{
    /// `[W_q, W_k, W_v]`.
    pub weights: &'a [[[i8; P]; E]; 3],
    /// `[b_q, b_k, b_v]`, or none (C++ `nullptr`).
    pub biases: Option<&'a [[i32; P]; 3]>,
    /// Zero point of the decoder rows.
    pub q_input_zero_point: i8,
    /// Zero point of the encoder memory.
    pub kv_input_zero_point: i8,
    /// Zero point of the projected queries.
    pub q_zero_point: i8,
    /// Zero point of the projected keys.
    pub k_zero_point: i8,
    /// Zero point of the projected values.
    pub v_zero_point: i8,
    /// Zero point of the requantized `K^T V` matrix.
    pub kv_zero_point: i8,
    /// Query projection onto its grid (`qmin = q_zero_point` folds a ReLU).
    pub q_requantizer: Requantizer,
    /// Key projection onto its grid (`qmin = k_zero_point` folds a ReLU).
    pub k_requantizer: Requantizer,
    /// Value projection onto its grid.
    pub v_requantizer: Requantizer,
    /// `K^T V` onto its grid.
    pub kv_requantizer: Requantizer,
    /// Each output onto the output grid.
    pub output_requantizer: Requantizer,
}

/// Scratch for [`QCrossAttention1D::forward`]: the projected decoder
/// queries, the encoder keys and values, and the requantized `K^T V`
/// matrix, caller-owned (C++ `q_scratch`, `k_scratch`, `v_scratch`, `kv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QCrossAttentionScratch<const DEC: usize, const ENC: usize, const P: usize> {
    /// Projected queries, one row per decoder position.
    pub q: [[i8; P]; DEC],
    /// Projected keys, one row per encoder position.
    pub k: [[i8; P]; ENC],
    /// Projected values, one row per encoder position.
    pub v: [[i8; P]; ENC],
    /// `K^T V`, requantized.
    pub kv: [[i8; P]; P],
}

impl<const DEC: usize, const ENC: usize, const P: usize> QCrossAttentionScratch<DEC, ENC, P> {
    /// All zeros.
    pub const fn new() -> Self {
        Self {
            q: [[0; P]; DEC],
            k: [[0; P]; ENC],
            v: [[0; P]; ENC],
            kv: [[0; P]; P],
        }
    }
}

impl<const DEC: usize, const ENC: usize, const P: usize> Default
    for QCrossAttentionScratch<DEC, ENC, P>
{
    fn default() -> Self {
        Self::new()
    }
}

/// The C++ static_asserts: every dimension non-zero.
const fn dims_ok(dec: usize, enc: usize, e: usize, p: usize) -> bool {
    dec > 0 && enc > 0 && e > 0 && p > 0
}

/// Weights and biases of one projection of `[W_q, W_k, W_v]`.
fn part<'w, const E: usize, const P: usize>(
    weights: &'w [[[i8; P]; E]; 3],
    biases: Option<&'w [[i32; P]; 3]>,
    g: usize,
) -> (Option<&'w [[i8; P]; E]>, Option<&'w [i32; P]>) {
    (weights.get(g), biases.and_then(|b| b.get(g)))
}

impl<const DEC: usize, const ENC: usize, const E: usize, const P: usize>
    QCrossAttention1D<'_, DEC, ENC, E, P>
{
    const CHECK: () = assert!(dims_ok(DEC, ENC, E, P), "every dimension must be > 0");

    /// Project the encoder `memory` into keys `k` and values `v`, and fill
    /// `kv` with their requantized `K^T V`. Run once per encoder output,
    /// then [`query`](Self::query) each decoder token.
    pub fn prefill(
        &self,
        memory: &[[i8; E]; ENC],
        k: &mut [[i8; P]; ENC],
        v: &mut [[i8; P]; ENC],
        kv: &mut [[i8; P]; P],
    ) {
        const { Self::CHECK };
        let (w_k, b_k) = part(self.weights, self.biases, 1);
        let (w_v, b_v) = part(self.weights, self.biases, 2);
        if let (Some(w_k), Some(w_v)) = (w_k, w_v) {
            for (m, (k_row, v_row)) in memory.iter().zip(k.iter_mut().zip(v.iter_mut())) {
                project(
                    m,
                    self.kv_input_zero_point,
                    w_k,
                    b_k,
                    &self.k_requantizer,
                    k_row,
                );
                project(
                    m,
                    self.kv_input_zero_point,
                    w_v,
                    b_v,
                    &self.v_requantizer,
                    v_row,
                );
            }
        }
        let k_zp = i32::from(self.k_zero_point);
        let v_zp = i32::from(self.v_zero_point);
        for (i, kv_row) in kv.iter_mut().enumerate() {
            for (j, out) in kv_row.iter_mut().enumerate() {
                let acc = centered_sum::<ENC>(column(k.iter(), i), k_zp, column(v.iter(), j), v_zp);
                *out = self.kv_requantizer.apply(acc);
            }
        }
    }

    /// Cross-attend one decoder row `x` against the prefilled `kv`, writing
    /// its projected query to `q` and its output to `out`.
    pub fn query(&self, x: &[i8; E], kv: &[[i8; P]; P], q: &mut [i8; P], out: &mut [i8; P]) {
        const { Self::CHECK };
        let (w_q, b_q) = part(self.weights, self.biases, 0);
        if let Some(w_q) = w_q {
            project(x, self.q_input_zero_point, w_q, b_q, &self.q_requantizer, q);
        }
        let q_zp = i32::from(self.q_zero_point);
        let kv_zp = i32::from(self.kv_zero_point);
        for (j, o) in out.iter_mut().enumerate() {
            let acc = centered_sum::<P>(q.iter(), q_zp, column(kv.iter(), j), kv_zp);
            *o = self.output_requantizer.apply(acc);
        }
    }

    /// Prefill from `memory`, then cross-attend every row of `decoder`.
    pub fn forward(
        &self,
        decoder: &[[i8; E]; DEC],
        memory: &[[i8; E]; ENC],
        scratch: &mut QCrossAttentionScratch<DEC, ENC, P>,
        output: &mut [[i8; P]; DEC],
    ) {
        let QCrossAttentionScratch { q, k, v, kv } = scratch;
        self.prefill(memory, k, v, kv);
        for (x, (q_row, o_row)) in decoder.iter().zip(q.iter_mut().zip(output.iter_mut())) {
            self.query(x, kv, q_row, o_row);
        }
    }
}

/// Softmax cross-attention (C++ `QCrossAttentionSoftmax1D`):
/// [`prefill`](Self::prefill) fills a [`QSoftmaxKvCache`] with the encoder
/// keys and values, and each decoder row scores against every cached row,
/// takes the softmax through the exp table (no mask) and reads the values
/// ([`query`](Self::query)).
///
/// Fields as [`QCrossAttention1D`]'s, with the score, attention and exp
/// table of [`QAttentionSoftmax1D`](super::QAttentionSoftmax1D).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QCrossAttentionSoftmax1D<
    'a,
    const DEC: usize,
    const ENC: usize,
    const E: usize,
    const P: usize,
> {
    /// `[W_q, W_k, W_v]`.
    pub weights: &'a [[[i8; P]; E]; 3],
    /// `[b_q, b_k, b_v]`, or none (C++ `nullptr`).
    pub biases: Option<&'a [[i32; P]; 3]>,
    /// Zero point of the decoder rows.
    pub q_input_zero_point: i8,
    /// Zero point of the encoder memory.
    pub kv_input_zero_point: i8,
    /// Zero point of the projected queries.
    pub q_zero_point: i8,
    /// Zero point of the projected keys.
    pub k_zero_point: i8,
    /// Zero point of the projected values.
    pub v_zero_point: i8,
    /// Zero point of the attention weights.
    pub attn_zero_point: i8,
    /// Query projection onto its grid.
    pub q_requantizer: Requantizer,
    /// Key projection onto its grid.
    pub k_requantizer: Requantizer,
    /// Value projection onto its grid.
    pub v_requantizer: Requantizer,
    /// Scores onto the score grid (`1 / sqrt(P)` folded in).
    pub score_requantizer: Requantizer,
    /// `exp` of each score difference in Q2.30, from
    /// `calibration::build_softmax_exp_lut`.
    pub softmax_exp_lut: &'a [i32; SOFTMAX_EXP_LUT_SIZE],
    /// Lowest attention weight.
    pub attn_qmin: i8,
    /// Highest attention weight.
    pub attn_qmax: i8,
    /// Each output onto the output grid.
    pub output_requantizer: Requantizer,
}

/// Scratch for [`QCrossAttentionSoftmax1D::forward`]: the projected decoder
/// queries and one row of scores and attention weights (reused for every
/// decoder row), caller-owned (C++ `q_scratch`, `score_scratch`,
/// `attn_scratch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QCrossSoftmaxScratch<const DEC: usize, const ENC: usize, const P: usize> {
    /// Projected queries, one row per decoder position.
    pub q: [[i8; P]; DEC],
    /// The last decoder row's scores against the cached keys.
    pub score: [i8; ENC],
    /// The last decoder row's attention weights.
    pub attn: [i8; ENC],
}

impl<const DEC: usize, const ENC: usize, const P: usize> QCrossSoftmaxScratch<DEC, ENC, P> {
    /// All zeros.
    pub const fn new() -> Self {
        Self {
            q: [[0; P]; DEC],
            score: [0; ENC],
            attn: [0; ENC],
        }
    }
}

impl<const DEC: usize, const ENC: usize, const P: usize> Default
    for QCrossSoftmaxScratch<DEC, ENC, P>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const DEC: usize, const ENC: usize, const E: usize, const P: usize>
    QCrossAttentionSoftmax1D<'_, DEC, ENC, E, P>
{
    const CHECK: () = assert!(dims_ok(DEC, ENC, E, P), "every dimension must be > 0");

    /// Reset `cache` and fill it with the keys and values of every row of
    /// the encoder `memory`. Run once per encoder output, then
    /// [`query`](Self::query) each decoder token.
    pub fn prefill(&self, memory: &[[i8; E]; ENC], cache: &mut QSoftmaxKvCache<ENC, P>) {
        const { Self::CHECK };
        cache.reset();
        let (w_k, b_k) = part(self.weights, self.biases, 1);
        let (w_v, b_v) = part(self.weights, self.biases, 2);
        if let (Some(w_k), Some(w_v)) = (w_k, w_v) {
            for m in memory {
                let mut k = [0i8; P];
                let mut v = [0i8; P];
                project(
                    m,
                    self.kv_input_zero_point,
                    w_k,
                    b_k,
                    &self.k_requantizer,
                    &mut k,
                );
                project(
                    m,
                    self.kv_input_zero_point,
                    w_v,
                    b_v,
                    &self.v_requantizer,
                    &mut v,
                );
                // ENC rows into a cache of ENC rows: never full.
                let _ = cache.append(&k, &v);
            }
        }
    }

    /// Cross-attend one decoder row `x` against every row in `cache` (no
    /// mask), writing its projected query to `q`, its scores and attention
    /// weights to the first `cache.len()` entries of `score` and `attn`, and
    /// its output to `out`. An empty cache gives `out` the output
    /// requantizer's value of 0.
    pub fn query(
        &self,
        x: &[i8; E],
        cache: &QSoftmaxKvCache<ENC, P>,
        q: &mut [i8; P],
        score: &mut [i8; ENC],
        attn: &mut [i8; ENC],
        out: &mut [i8; P],
    ) {
        const { Self::CHECK };
        let (w_q, b_q) = part(self.weights, self.biases, 0);
        if let Some(w_q) = w_q {
            project(x, self.q_input_zero_point, w_q, b_q, &self.q_requantizer, q);
        }
        let (keys, values) = cache.rows();
        let n = keys.len();
        let q_zp = i32::from(self.q_zero_point);
        let k_zp = i32::from(self.k_zero_point);
        for (s, key) in score.iter_mut().zip(keys) {
            *s = self
                .score_requantizer
                .apply(centered_sum::<P>(q.iter(), q_zp, key, k_zp));
        }
        let a_zp = i32::from(self.attn_zero_point);
        lut_softmax(
            score.get(..n).unwrap_or(&[]),
            self.softmax_exp_lut,
            a_zp,
            i32::from(self.attn_qmin),
            i32::from(self.attn_qmax),
            attn,
        );
        let v_zp = i32::from(self.v_zero_point);
        for (p, o) in out.iter_mut().enumerate() {
            let acc =
                centered_sum::<ENC>(attn.get(..n).unwrap_or(&[]), a_zp, column(values, p), v_zp);
            *o = self.output_requantizer.apply(acc);
        }
    }

    /// Prefill `cache` from `memory`, then cross-attend every row of
    /// `decoder`.
    pub fn forward(
        &self,
        decoder: &[[i8; E]; DEC],
        memory: &[[i8; E]; ENC],
        cache: &mut QSoftmaxKvCache<ENC, P>,
        scratch: &mut QCrossSoftmaxScratch<DEC, ENC, P>,
        output: &mut [[i8; P]; DEC],
    ) {
        self.prefill(memory, cache);
        let QCrossSoftmaxScratch { q, score, attn } = scratch;
        for (x, (q_row, o_row)) in decoder.iter().zip(q.iter_mut().zip(output.iter_mut())) {
            self.query(x, cache, q_row, score, attn, o_row);
        }
    }
}
