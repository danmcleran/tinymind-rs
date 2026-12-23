//! Int8 self-attention, ported from tinymind (C++) `cpp/qattention1d.hpp`,
//! `cpp/qattention_softmax.hpp`, `cpp/qcausalattention1d.hpp`,
//! `cpp/qcausalattention_softmax.hpp`, `cpp/qkvcache.hpp` and `cpp/qmha.hpp`.
//! Re-exported from [`int8`](super).
//!
//! Every layer projects an `[[i8; E]; S]` sequence through three weight
//! matrices (`[W_q, W_k, W_v]`, each `[[i8; P]; E]`: input feature outer,
//! projection feature inner, as the C++ lays them out) into query, key and
//! value rows on their own grids. Sums are `i32`. The `K^T V` sum of the
//! linear layers, which grows with the sequence, is held at the ends of `i32`;
//! the others wrap where the C++ would overflow (undefined behaviour there).
//! Within the C++ contract the results are identical.

use super::Requantizer;

/// Number of entries in a softmax exp table (C++ `kQSoftmaxExpLUTSize`).
pub const SOFTMAX_EXP_LUT_SIZE: usize = 256;

/// Index of `q_in - q_max` in a softmax exp table (C++ `qSoftmaxLUTIndex`):
/// the difference clamped to `[-255, 0]`, plus 255.
pub fn softmax_lut_index(q_in: i32, q_max: i32) -> usize {
    // `max`/`min`, not `clamp`: at opt-level z `clamp` stays out of line
    // with its `min <= max` assertion, a reachable panic.
    #[allow(clippy::manual_clamp)]
    let diff = q_in.saturating_sub(q_max).max(-255).min(0);
    (diff + 255) as usize
}

/// One query, key and value projection: `[W_q, W_k, W_v]` and optional
/// `[b_q, b_k, b_v]`, requantized per projection.
struct Projection<'p, const E: usize, const P: usize> {
    weights: &'p [[[i8; P]; E]; 3],
    biases: Option<&'p [[i32; P]; 3]>,
    input_zero_point: i8,
    requantizers: [&'p Requantizer; 3],
}

impl<const E: usize, const P: usize> Projection<'_, E, P> {
    /// Project one input row into `q`, `k` and `v` (C++ `project`).
    fn row(&self, x: &[i8; E], q: &mut [i8; P], k: &mut [i8; P], v: &mut [i8; P]) {
        let biases = self.biases.map(|b| [&b[0], &b[1], &b[2]]);
        for (g, ((out, w), rq)) in [q, k, v]
            .into_iter()
            .zip(self.weights)
            .zip(self.requantizers)
            .enumerate()
        {
            let b = biases.and_then(|b| b.get(g).copied());
            project(x, self.input_zero_point, w, b, rq, out);
        }
    }
}

/// One projection of one row: `bias + sum_e (x[e] - zp) * w[e]`, wrapping,
/// requantized into `out`.
pub(super) fn project<const E: usize, const P: usize>(
    x: &[i8; E],
    zero_point: i8,
    weights: &[[i8; P]; E],
    bias: Option<&[i32; P]>,
    requantizer: &Requantizer,
    out: &mut [i8; P],
) {
    let zp = i32::from(zero_point);
    let mut acc = bias.copied().unwrap_or([0; P]);
    // Wrapping sums, so the order of the terms does not matter; zips rather
    // than indices keep the loops free of bounds checks.
    for (&xe, w_row) in x.iter().zip(weights) {
        let xv = i32::from(xe).wrapping_sub(zp);
        for (a, &w) in acc.iter_mut().zip(w_row) {
            *a = a.wrapping_add(i32::from(w).wrapping_mul(xv));
        }
    }
    for (o, &a) in out.iter_mut().zip(&acc) {
        *o = requantizer.apply(a);
    }
}

/// Column `j` of `rows` (empty past the row length; `get` keeps the
/// callers free of panic paths when nothing is inlined).
pub(super) fn column<'x, const P: usize>(
    rows: impl IntoIterator<Item = &'x [i8; P]>,
    j: usize,
) -> impl Iterator<Item = &'x i8> {
    rows.into_iter().filter_map(move |r| r.get(j))
}

/// `sum_i (a[i] - a_zp) * (b[i] - b_zp)`, wrapping.
pub(super) fn dot_centered<'x>(
    a: impl IntoIterator<Item = &'x i8>,
    a_zp: i32,
    b: impl IntoIterator<Item = &'x i8>,
    b_zp: i32,
) -> i32 {
    a.into_iter().zip(b).fold(0i32, |acc, (&x, &y)| {
        let x = i32::from(x).wrapping_sub(a_zp);
        let y = i32::from(y).wrapping_sub(b_zp);
        acc.wrapping_add(x.wrapping_mul(y))
    })
}

/// One entry of `K^T V` over `N` rows: [`dot_centered`] of two columns. A
/// term is at most 255 * 255 in size, so 33,025 of them always fit an `i32`;
/// past that the sum is an `i64`, clamped to `i32` at the end. The C++ refuses
/// that length for an `int32_t` accumulator.
pub(super) fn kv_sum<'x, const N: usize>(
    k: impl IntoIterator<Item = &'x i8>,
    k_zp: i32,
    v: impl IntoIterator<Item = &'x i8>,
    v_zp: i32,
) -> i32 {
    if N <= 33_025 {
        return dot_centered(k, k_zp, v, v_zp);
    }
    let sum = k.into_iter().zip(v).fold(0i64, |acc, (&x, &y)| {
        let x = i32::from(x).wrapping_sub(k_zp);
        let y = i32::from(y).wrapping_sub(v_zp);
        acc.wrapping_add(i64::from(x.wrapping_mul(y)))
    });
    sum.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// The softmax of one score row through an exp table (the C++ loop shared
/// by `QSoftmax1D` and the softmax attention layers): each entry's table
/// value over the row's sum, on a 1/256 grid, plus `zero_point`, clamped to
/// `[lo, hi]`; a row whose table values sum to 0 or less gives the zero
/// point everywhere.
pub(super) fn lut_softmax(
    scores: &[i8],
    lut: &[i32; SOFTMAX_EXP_LUT_SIZE],
    zero_point: i32,
    lo: i32,
    hi: i32,
    out: &mut [i8],
) {
    let clamp = |q: i32| {
        let mut q = q;
        if q < lo {
            q = lo;
        }
        if q > hi {
            q = hi;
        }
        q as i8
    };
    let max_q = scores.iter().map(|&s| i32::from(s)).max().unwrap_or(0);
    // `get`: the index is always in range, but at opt-level z the index
    // function may stay out of line, and a plain index kept a panic path.
    let entry = |s: i8| {
        lut.get(softmax_lut_index(i32::from(s), max_q))
            .map_or(0, |&v| i64::from(v))
    };
    let sum: i64 = scores.iter().map(|&s| entry(s)).sum();
    if sum <= 0 {
        for o in out.iter_mut().take(scores.len()) {
            *o = clamp(zero_point);
        }
        return;
    }
    let half_sum = sum >> 1;
    for (o, &s) in out.iter_mut().zip(scores) {
        let numerator = (entry(s) << 8) + half_sum;
        let scaled = numerator.checked_div(sum).unwrap_or(0) as i32;
        *o = clamp(scaled.wrapping_add(zero_point));
    }
}

/// Scratch for [`QAttention1D`], [`QMultiHeadLinearAttention1D`] and
/// [`QCausalAttention1D`]: the projected rows and the requantized `K^T V`
/// matrix, caller-owned (C++ `q_scratch`, `k_scratch`, `v_scratch`,
/// `kv_scratch`) so one buffer serves several heads and layers. A
/// [`QCausalAttention1D::step`] takes the one-row form, `S = 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QAttentionScratch<const S: usize, const P: usize> {
    /// Query rows, on the query grid.
    pub q: [[i8; P]; S],
    /// Key rows, on the key grid.
    pub k: [[i8; P]; S],
    /// Value rows, on the value grid.
    pub v: [[i8; P]; S],
    /// `K^T V`, on the intermediate grid.
    pub kv: [[i8; P]; P],
}

impl<const S: usize, const P: usize> QAttentionScratch<S, P> {
    /// Zeroed scratch.
    pub const fn new() -> Self {
        Self {
            q: [[0; P]; S],
            k: [[0; P]; S],
            v: [[0; P]; S],
            kv: [[0; P]; P],
        }
    }
}

impl<const S: usize, const P: usize> Default for QAttentionScratch<S, P> {
    fn default() -> Self {
        Self::new()
    }
}

/// Linear self-attention with a ReLU kernel feature map (C++
/// `QAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, S, E, P>`):
///
/// ```text
/// Q' = relu(X W_q + b_q)    K' = relu(X W_k + b_k)    V = X W_v + b_v
/// KV = K'^T V               Y  = Q' KV
/// ```
///
/// No softmax, so the cost is `O(S E P + S P^2)` rather than quadratic in
/// the sequence. The ReLU on `Q'` and `K'` is folded into their
/// requantizers (`qmin` equal to the zero point). Each product is
/// requantized onto the next stage's grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QAttention1D<'a, const S: usize, const E: usize, const P: usize> {
    /// `[W_q, W_k, W_v]`, each `[[i8; P]; E]`.
    pub weights: &'a [[[i8; P]; E]; 3],
    /// `[b_q, b_k, b_v]` on each projection's accumulator scale, or `None`
    /// for bias-free projections.
    pub biases: Option<&'a [[i32; P]; 3]>,
    /// Zero point of the input.
    pub input_zero_point: i8,
    /// Zero point of `Q'`.
    pub q_zero_point: i8,
    /// Zero point of `K'`.
    pub k_zero_point: i8,
    /// Zero point of `V`.
    pub v_zero_point: i8,
    /// Zero point of `KV`.
    pub kv_zero_point: i8,
    /// `X W_q` onto the `Q'` grid (`qmin = q_zero_point` folds the ReLU).
    pub q_requantizer: Requantizer,
    /// `X W_k` onto the `K'` grid (`qmin = k_zero_point` folds the ReLU).
    pub k_requantizer: Requantizer,
    /// `X W_v` onto the `V` grid.
    pub v_requantizer: Requantizer,
    /// `K'^T V` onto the `KV` grid.
    pub kv_requantizer: Requantizer,
    /// `Q' KV` onto the output grid.
    pub output_requantizer: Requantizer,
}

impl<const S: usize, const E: usize, const P: usize> QAttention1D<'_, S, E, P> {
    fn projection(&self) -> Projection<'_, E, P> {
        Projection {
            weights: self.weights,
            biases: self.biases,
            input_zero_point: self.input_zero_point,
            requantizers: [
                &self.q_requantizer,
                &self.k_requantizer,
                &self.v_requantizer,
            ],
        }
    }

    /// Attend over `input`, writing `output`; `scratch` holds the
    /// projections and `KV` afterwards.
    pub fn forward(
        &self,
        input: &[[i8; E]; S],
        scratch: &mut QAttentionScratch<S, P>,
        output: &mut [[i8; P]; S],
    ) {
        let proj = self.projection();
        let rows = scratch.q.iter_mut().zip(&mut scratch.k).zip(&mut scratch.v);
        for (x, ((q, k), v)) in input.iter().zip(rows) {
            proj.row(x, q, k, v);
        }
        let k_zp = i32::from(self.k_zero_point);
        let v_zp = i32::from(self.v_zero_point);
        for (i, kv_row) in scratch.kv.iter_mut().enumerate() {
            for (j, kv) in kv_row.iter_mut().enumerate() {
                let acc = kv_sum::<S>(column(&scratch.k, i), k_zp, column(&scratch.v, j), v_zp);
                *kv = self.kv_requantizer.apply(acc);
            }
        }
        let q_zp = i32::from(self.q_zero_point);
        let kv_zp = i32::from(self.kv_zero_point);
        for (q_row, o_row) in scratch.q.iter().zip(output.iter_mut()) {
            for (j, o) in o_row.iter_mut().enumerate() {
                let acc = dot_centered(q_row, q_zp, column(&scratch.kv, j), kv_zp);
                *o = self.output_requantizer.apply(acc);
            }
        }
    }
}

/// Several [`QAttention1D`] heads side by side (C++
/// `QMultiHeadLinearAttention1D<.., S, E, HD, H>`): head `h`'s output fills
/// columns `h * HD .. (h + 1) * HD` of each output row. `TOTAL` is `HD * H`
/// (checked at compile time; stable Rust cannot compute it from the other
/// parameters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QMultiHeadLinearAttention1D<
    'a,
    const S: usize,
    const E: usize,
    const HD: usize,
    const H: usize,
    const TOTAL: usize,
> {
    /// The heads, each with its own weights and requantizers.
    pub heads: [QAttention1D<'a, S, E, HD>; H],
}

impl<const S: usize, const E: usize, const HD: usize, const H: usize, const TOTAL: usize>
    QMultiHeadLinearAttention1D<'_, S, E, HD, H, TOTAL>
{
    const CHECK: () = assert!(
        H > 0 && matches!(HD.checked_mul(H), Some(n) if n == TOTAL),
        "QMultiHeadLinearAttention1D needs H > 0 and TOTAL == HD * H"
    );

    /// Run every head over `input` in turn (sharing `scratch` and
    /// `head_output`) and stack their outputs into `output`.
    pub fn forward(
        &self,
        input: &[[i8; E]; S],
        scratch: &mut QAttentionScratch<S, HD>,
        head_output: &mut [[i8; HD]; S],
        output: &mut [[i8; TOTAL]; S],
    ) {
        const { Self::CHECK };
        for (h, head) in self.heads.iter().enumerate() {
            head.forward(input, scratch, head_output);
            let start = h * HD;
            for (out_row, src) in output.iter_mut().zip(head_output.iter()) {
                if let Some(dst) = out_row.get_mut(start..start + HD) {
                    dst.copy_from_slice(src);
                }
            }
        }
    }
}

/// Scratch for [`QAttentionSoftmax1D`]: the projected rows, the scores and
/// the attention weights (C++ `q_scratch` .. `attn_scratch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QAttentionSoftmaxScratch<const S: usize, const P: usize> {
    /// Query rows, on the query grid.
    pub q: [[i8; P]; S],
    /// Key rows, on the key grid.
    pub k: [[i8; P]; S],
    /// Value rows, on the value grid.
    pub v: [[i8; P]; S],
    /// Scaled scores `Q K^T / sqrt(P)`, on the score grid.
    pub score: [[i8; S]; S],
    /// Softmax of each score row.
    pub attn: [[i8; S]; S],
}

impl<const S: usize, const P: usize> QAttentionSoftmaxScratch<S, P> {
    /// Zeroed scratch.
    pub const fn new() -> Self {
        Self {
            q: [[0; P]; S],
            k: [[0; P]; S],
            v: [[0; P]; S],
            score: [[0; S]; S],
            attn: [[0; S]; S],
        }
    }
}

impl<const S: usize, const P: usize> Default for QAttentionSoftmaxScratch<S, P> {
    fn default() -> Self {
        Self::new()
    }
}

/// Standard (softmax) self-attention (C++ `QAttentionSoftmax1D<int8_t, ..,
/// S, E, P>`):
///
/// ```text
/// Q = X W_q + b_q    K = X W_k + b_k    V = X W_v + b_v
/// A = softmax(Q K^T / sqrt(P))          Y = A V
/// ```
///
/// The `1 / sqrt(P)` factor lives in `score_requantizer`. The softmax runs
/// through a 256-entry exp table (`calibration::build_softmax_exp_lut`)
/// onto a 1/256 grid with zero point `attn_zero_point` (TFLite's -128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QAttentionSoftmax1D<'a, const S: usize, const E: usize, const P: usize> {
    /// `[W_q, W_k, W_v]`, each `[[i8; P]; E]`.
    pub weights: &'a [[[i8; P]; E]; 3],
    /// `[b_q, b_k, b_v]`, or `None` for bias-free projections.
    pub biases: Option<&'a [[i32; P]; 3]>,
    /// Zero point of the input.
    pub input_zero_point: i8,
    /// Zero point of `Q`.
    pub q_zero_point: i8,
    /// Zero point of `K`.
    pub k_zero_point: i8,
    /// Zero point of `V`.
    pub v_zero_point: i8,
    /// Zero point of the attention weights (the softmax output).
    pub attn_zero_point: i8,
    /// `X W_q` onto the `Q` grid.
    pub q_requantizer: Requantizer,
    /// `X W_k` onto the `K` grid.
    pub k_requantizer: Requantizer,
    /// `X W_v` onto the `V` grid.
    pub v_requantizer: Requantizer,
    /// `Q K^T` onto the score grid, `1 / sqrt(P)` folded in.
    pub score_requantizer: Requantizer,
    /// Exp table of the score grid.
    pub softmax_exp_lut: &'a [i32; SOFTMAX_EXP_LUT_SIZE],
    /// Lowest attention weight.
    pub attn_qmin: i8,
    /// Highest attention weight.
    pub attn_qmax: i8,
    /// `A V` onto the output grid.
    pub output_requantizer: Requantizer,
}

impl<const S: usize, const E: usize, const P: usize> QAttentionSoftmax1D<'_, S, E, P> {
    /// Attend over `input`, writing `output`; `scratch` holds the
    /// projections, scores and attention weights afterwards.
    pub fn forward(
        &self,
        input: &[[i8; E]; S],
        scratch: &mut QAttentionSoftmaxScratch<S, P>,
        output: &mut [[i8; P]; S],
    ) {
        let proj = Projection {
            weights: self.weights,
            biases: self.biases,
            input_zero_point: self.input_zero_point,
            requantizers: [
                &self.q_requantizer,
                &self.k_requantizer,
                &self.v_requantizer,
            ],
        };
        let rows = scratch.q.iter_mut().zip(&mut scratch.k).zip(&mut scratch.v);
        for (x, ((q, k), v)) in input.iter().zip(rows) {
            proj.row(x, q, k, v);
        }
        let q_zp = i32::from(self.q_zero_point);
        let k_zp = i32::from(self.k_zero_point);
        for (q_row, s_row) in scratch.q.iter().zip(scratch.score.iter_mut()) {
            for (s, k_row) in s_row.iter_mut().zip(&scratch.k) {
                *s = self
                    .score_requantizer
                    .apply(dot_centered(q_row, q_zp, k_row, k_zp));
            }
        }
        let a_zp = i32::from(self.attn_zero_point);
        for (s_row, a_row) in scratch.score.iter().zip(scratch.attn.iter_mut()) {
            lut_softmax(
                s_row,
                self.softmax_exp_lut,
                a_zp,
                i32::from(self.attn_qmin),
                i32::from(self.attn_qmax),
                a_row,
            );
        }
        let v_zp = i32::from(self.v_zero_point);
        for (a_row, o_row) in scratch.attn.iter().zip(output.iter_mut()) {
            for (p, o) in o_row.iter_mut().enumerate() {
                let acc = dot_centered(a_row, a_zp, column(&scratch.v, p), v_zp);
                *o = self.output_requantizer.apply(acc);
            }
        }
    }
}

/// The running `K'^T V` sum of [`QCausalAttention1D`] (C++
/// `QLinearKVState<int32_t, P>`): `kv[i][j]` is the sum over the
/// positions seen so far of `(K'[s][i] - k_zp) * (V[s][j] - v_zp)`. Its size
/// does not grow with the sequence.
///
/// The sum itself has no bound, as a sequence has no fixed end: projections
/// at their extremes fill an `i32` after 33,025 tokens. Each token's term is
/// therefore added with saturation, so an entry stays at the end of its range
/// instead of changing sign, and a stream can run for any number of tokens
/// without a [`reset`](Self::reset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QLinearKvState<const P: usize> {
    /// The accumulator.
    pub kv: [[i32; P]; P],
}

impl<const P: usize> QLinearKvState<P> {
    /// An empty state.
    pub const fn new() -> Self {
        Self { kv: [[0; P]; P] }
    }

    /// Zero the accumulator to start a new sequence.
    pub fn reset(&mut self) {
        self.kv = [[0; P]; P];
    }
}

impl<const P: usize> Default for QLinearKvState<P> {
    fn default() -> Self {
        Self::new()
    }
}

/// Linear causal self-attention (C++ `QCausalAttention1D<.., S, E, P>`):
/// [`QAttention1D`] in which position `t` attends only to positions up to
/// `t`, which for a linear attention is a running sum of the `K'^T V` outer
/// products ([`QLinearKvState`]). [`step`](Self::step) folds one token in
/// and emits its row (the decode primitive, constant memory per token);
/// [`forward`](Self::forward) resets the state and steps over a sequence,
/// byte for byte the same as that many `step` calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QCausalAttention1D<'a, const S: usize, const E: usize, const P: usize> {
    /// `[W_q, W_k, W_v]`, each `[[i8; P]; E]`.
    pub weights: &'a [[[i8; P]; E]; 3],
    /// `[b_q, b_k, b_v]`, or `None` for bias-free projections.
    pub biases: Option<&'a [[i32; P]; 3]>,
    /// Zero point of the input.
    pub input_zero_point: i8,
    /// Zero point of `Q'`.
    pub q_zero_point: i8,
    /// Zero point of `K'`.
    pub k_zero_point: i8,
    /// Zero point of `V`.
    pub v_zero_point: i8,
    /// Zero point of the requantized `KV`.
    pub kv_zero_point: i8,
    /// `X W_q` onto the `Q'` grid (`qmin = q_zero_point` folds the ReLU).
    pub q_requantizer: Requantizer,
    /// `X W_k` onto the `K'` grid (`qmin = k_zero_point` folds the ReLU).
    pub k_requantizer: Requantizer,
    /// `X W_v` onto the `V` grid.
    pub v_requantizer: Requantizer,
    /// The running `K'^T V` onto the `KV` grid.
    pub kv_requantizer: Requantizer,
    /// `Q' KV` onto the output grid.
    pub output_requantizer: Requantizer,
}

impl<const S: usize, const E: usize, const P: usize> QCausalAttention1D<'_, S, E, P> {
    #[allow(clippy::too_many_arguments)]
    fn step_rows(
        &self,
        x: &[i8; E],
        state: &mut QLinearKvState<P>,
        q: &mut [i8; P],
        k: &mut [i8; P],
        v: &mut [i8; P],
        kv: &mut [[i8; P]; P],
        out: &mut [i8; P],
    ) {
        Projection {
            weights: self.weights,
            biases: self.biases,
            input_zero_point: self.input_zero_point,
            requantizers: [
                &self.q_requantizer,
                &self.k_requantizer,
                &self.v_requantizer,
            ],
        }
        .row(x, q, k, v);
        let k_zp = i32::from(self.k_zero_point);
        let v_zp = i32::from(self.v_zero_point);
        for ((acc_row, kv_row), &ki) in state.kv.iter_mut().zip(kv.iter_mut()).zip(k.iter()) {
            let ki = i32::from(ki).wrapping_sub(k_zp);
            for ((acc, r), &vj) in acc_row.iter_mut().zip(kv_row.iter_mut()).zip(v.iter()) {
                let vj = i32::from(vj).wrapping_sub(v_zp);
                *acc = acc.saturating_add(ki.wrapping_mul(vj));
                *r = self.kv_requantizer.apply(*acc);
            }
        }
        let q_zp = i32::from(self.q_zero_point);
        let kv_zp = i32::from(self.kv_zero_point);
        for (j, o) in out.iter_mut().enumerate() {
            let acc = dot_centered(q.iter(), q_zp, column(kv.iter(), j), kv_zp);
            *o = self.output_requantizer.apply(acc);
        }
    }

    /// Fold one token `x` into `state` and write its output row. Call
    /// `state.reset()` before the first token of a sequence, which may have any
    /// number of tokens (see [`QLinearKvState`]).
    pub fn step(
        &self,
        x: &[i8; E],
        state: &mut QLinearKvState<P>,
        scratch: &mut QAttentionScratch<1, P>,
        out: &mut [i8; P],
    ) {
        let QAttentionScratch { q, k, v, kv } = scratch;
        self.step_rows(x, state, &mut q[0], &mut k[0], &mut v[0], kv, out);
    }

    /// Reset `state` and step over the whole of `input`.
    pub fn forward(
        &self,
        input: &[[i8; E]; S],
        state: &mut QLinearKvState<P>,
        scratch: &mut QAttentionScratch<S, P>,
        output: &mut [[i8; P]; S],
    ) {
        state.reset();
        let QAttentionScratch { q, k, v, kv } = scratch;
        for ((((x, o), q), k), v) in input
            .iter()
            .zip(output.iter_mut())
            .zip(q.iter_mut())
            .zip(k.iter_mut())
            .zip(v.iter_mut())
        {
            self.step_rows(x, state, q, k, v, kv, o);
        }
    }
}

/// The key and value rows a softmax decoder keeps (C++
/// `QSoftmaxKVCache<int8_t, MAX, P>`): `length` rows are valid, and a step
/// appends one. Once full, [`append`](Self::append) writes nothing, so a
/// runaway decode stops at `MAX` rows instead of overrunning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QSoftmaxKvCache<const MAX: usize, const P: usize> {
    /// Cached key rows.
    pub k: [[i8; P]; MAX],
    /// Cached value rows.
    pub v: [[i8; P]; MAX],
    length: usize,
}

impl<const MAX: usize, const P: usize> QSoftmaxKvCache<MAX, P> {
    /// An empty cache.
    pub const fn new() -> Self {
        Self {
            k: [[0; P]; MAX],
            v: [[0; P]; MAX],
            length: 0,
        }
    }

    /// Forget every row (the rows themselves stay as they were).
    pub fn reset(&mut self) {
        self.length = 0;
    }

    /// Number of valid rows.
    pub fn len(&self) -> usize {
        self.length
    }

    /// Whether no row is cached.
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Whether `MAX` rows are cached.
    pub fn is_full(&self) -> bool {
        self.length >= MAX
    }

    /// Append one key and value row and return its slot, or `None` when the
    /// cache is full (the C++ returns `MaxSeq`).
    pub fn append(&mut self, k: &[i8; P], v: &[i8; P]) -> Option<usize> {
        let slot = self.length;
        let (k_slot, v_slot) = (self.k.get_mut(slot)?, self.v.get_mut(slot)?);
        *k_slot = *k;
        *v_slot = *v;
        self.length += 1;
        Some(slot)
    }

    /// The valid key and value rows.
    pub(super) fn rows(&self) -> (&[[i8; P]], &[[i8; P]]) {
        let n = self.length.min(MAX);
        (
            self.k.get(..n).unwrap_or(&[]),
            self.v.get(..n).unwrap_or(&[]),
        )
    }
}

impl<const MAX: usize, const P: usize> Default for QSoftmaxKvCache<MAX, P> {
    fn default() -> Self {
        Self::new()
    }
}

/// Scratch for [`QCausalAttentionSoftmax1D`]: the projected rows of the
/// tokens stepped and one row of scores and attention weights, reused per
/// step. A [`step`](QCausalAttentionSoftmax1D::step) takes the one-row
/// form, `S = 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QCausalSoftmaxScratch<const S: usize, const P: usize, const MAX: usize> {
    /// Query rows, on the query grid.
    pub q: [[i8; P]; S],
    /// Key rows, on the key grid.
    pub k: [[i8; P]; S],
    /// Value rows, on the value grid.
    pub v: [[i8; P]; S],
    /// Scores of the last step against each cached key.
    pub score: [i8; MAX],
    /// Softmax of those scores.
    pub attn: [i8; MAX],
}

impl<const S: usize, const P: usize, const MAX: usize> QCausalSoftmaxScratch<S, P, MAX> {
    /// Zeroed scratch.
    pub const fn new() -> Self {
        Self {
            q: [[0; P]; S],
            k: [[0; P]; S],
            v: [[0; P]; S],
            score: [0; MAX],
            attn: [0; MAX],
        }
    }
}

impl<const S: usize, const P: usize, const MAX: usize> Default
    for QCausalSoftmaxScratch<S, P, MAX>
{
    fn default() -> Self {
        Self::new()
    }
}

/// Softmax causal self-attention (C++ `QCausalAttentionSoftmax1D<.., S, E,
/// P, MAX>`): [`QAttentionSoftmax1D`] with a lower-triangular mask. Softmax
/// cannot fold the past into a fixed state, so the keys and values stay in
/// a [`QSoftmaxKvCache`] of up to `MAX` rows (at least `S`, checked at
/// compile time). [`step`](Self::step) appends a token and attends over the
/// cache, itself included; [`forward`](Self::forward) resets the cache and
/// steps over a sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QCausalAttentionSoftmax1D<
    'a,
    const S: usize,
    const E: usize,
    const P: usize,
    const MAX: usize = S,
> {
    /// `[W_q, W_k, W_v]`, each `[[i8; P]; E]`.
    pub weights: &'a [[[i8; P]; E]; 3],
    /// `[b_q, b_k, b_v]`, or `None` for bias-free projections.
    pub biases: Option<&'a [[i32; P]; 3]>,
    /// Zero point of the input.
    pub input_zero_point: i8,
    /// Zero point of `Q`.
    pub q_zero_point: i8,
    /// Zero point of `K`.
    pub k_zero_point: i8,
    /// Zero point of `V`.
    pub v_zero_point: i8,
    /// Zero point of the attention weights (the softmax output).
    pub attn_zero_point: i8,
    /// `X W_q` onto the `Q` grid.
    pub q_requantizer: Requantizer,
    /// `X W_k` onto the `K` grid.
    pub k_requantizer: Requantizer,
    /// `X W_v` onto the `V` grid.
    pub v_requantizer: Requantizer,
    /// `Q K^T` onto the score grid, `1 / sqrt(P)` folded in.
    pub score_requantizer: Requantizer,
    /// Exp table of the score grid.
    pub softmax_exp_lut: &'a [i32; SOFTMAX_EXP_LUT_SIZE],
    /// Lowest attention weight.
    pub attn_qmin: i8,
    /// Highest attention weight.
    pub attn_qmax: i8,
    /// `A V` onto the output grid.
    pub output_requantizer: Requantizer,
}

impl<const S: usize, const E: usize, const P: usize, const MAX: usize>
    QCausalAttentionSoftmax1D<'_, S, E, P, MAX>
{
    const CHECK: () = assert!(
        MAX >= S,
        "QCausalAttentionSoftmax1D needs MAX >= S (the cache must hold a forward pass)"
    );

    #[allow(clippy::too_many_arguments)]
    fn step_rows(
        &self,
        x: &[i8; E],
        cache: &mut QSoftmaxKvCache<MAX, P>,
        q: &mut [i8; P],
        k: &mut [i8; P],
        v: &mut [i8; P],
        score: &mut [i8; MAX],
        attn: &mut [i8; MAX],
        out: &mut [i8; P],
    ) {
        Projection {
            weights: self.weights,
            biases: self.biases,
            input_zero_point: self.input_zero_point,
            requantizers: [
                &self.q_requantizer,
                &self.k_requantizer,
                &self.v_requantizer,
            ],
        }
        .row(x, q, k, v);
        let _ = cache.append(k, v);
        let (keys, values) = cache.rows();
        let n = keys.len();
        let q_zp = i32::from(self.q_zero_point);
        let k_zp = i32::from(self.k_zero_point);
        for (s, key) in score.iter_mut().zip(keys) {
            *s = self
                .score_requantizer
                .apply(dot_centered(q.iter(), q_zp, key, k_zp));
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
            let acc = dot_centered(attn.get(..n).unwrap_or(&[]), a_zp, column(values, p), v_zp);
            *o = self.output_requantizer.apply(acc);
        }
    }

    /// Append token `x` to `cache` and write its output row, attending over
    /// every cached position. Call `cache.reset()` before the first token of
    /// a sequence; once the cache is full, the token is scored against the
    /// `MAX` cached rows without being added.
    pub fn step(
        &self,
        x: &[i8; E],
        cache: &mut QSoftmaxKvCache<MAX, P>,
        scratch: &mut QCausalSoftmaxScratch<1, P, MAX>,
        out: &mut [i8; P],
    ) {
        const { Self::CHECK };
        let QCausalSoftmaxScratch {
            q,
            k,
            v,
            score,
            attn,
        } = scratch;
        self.step_rows(x, cache, &mut q[0], &mut k[0], &mut v[0], score, attn, out);
    }

    /// Reset `cache` and step over the whole of `input`.
    pub fn forward(
        &self,
        input: &[[i8; E]; S],
        cache: &mut QSoftmaxKvCache<MAX, P>,
        scratch: &mut QCausalSoftmaxScratch<S, P, MAX>,
        output: &mut [[i8; P]; S],
    ) {
        const { Self::CHECK };
        cache.reset();
        let QCausalSoftmaxScratch {
            q,
            k,
            v,
            score,
            attn,
        } = scratch;
        for ((((x, o), q), k), v) in input
            .iter()
            .zip(output.iter_mut())
            .zip(q.iter_mut())
            .zip(k.iter_mut())
            .zip(v.iter_mut())
        {
            self.step_rows(x, cache, q, k, v, score, attn, o);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_index_clamps() {
        assert_eq!(softmax_lut_index(5, 5), 255);
        assert_eq!(softmax_lut_index(-128, 127), 0);
        assert_eq!(softmax_lut_index(6, 5), 255);
        assert_eq!(softmax_lut_index(0, 10), 245);
        assert_eq!(softmax_lut_index(i32::MIN, i32::MAX), 0);
    }

    #[test]
    fn cache_stops_when_full() {
        let mut cache = QSoftmaxKvCache::<2, 1>::new();
        assert_eq!(cache.append(&[1], &[2]), Some(0));
        assert_eq!(cache.append(&[3], &[4]), Some(1));
        assert!(cache.is_full());
        assert_eq!(cache.append(&[5], &[6]), None);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.k, [[1], [3]]);
        cache.reset();
        assert!(cache.is_empty());
    }
}
