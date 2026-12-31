//! The self-attention layers never panic for any weights, biases, zero
//! points, requantizers, exp tables, states and caches; with an ordered
//! output range their outputs stay in it. One position, feature and
//! projection each (every requantizer application is a symbolic 64-bit
//! multiply; a first draft with 2x1x2 shapes ran past 25 minutes).

use crate::int8::{
    QAttention1D, QAttentionScratch, QAttentionSoftmax1D, QAttentionSoftmaxScratch,
    QCausalAttention1D, QCausalAttentionSoftmax1D, QCausalSoftmaxScratch, QLinearKvState,
    QMultiHeadLinearAttention1D, QSoftmaxKvCache, Requantizer,
};

fn any_requantizer() -> Requantizer {
    Requantizer {
        multiplier: kani::any(),
        shift: kani::any(),
        zero_point: kani::any(),
        qmin: kani::any(),
        qmax: kani::any(),
    }
}

fn in_range(y: i8, rq: &Requantizer) {
    if rq.qmin <= rq.qmax {
        assert!(rq.qmin <= y && y <= rq.qmax);
    }
}

fn any_linear<'a>(
    weights: &'a [[[i8; 1]; 1]; 3],
    biases: &'a [[i32; 1]; 3],
) -> QAttention1D<'a, 1, 1, 1> {
    QAttention1D {
        weights,
        biases: if kani::any() { Some(biases) } else { None },
        input_zero_point: kani::any(),
        q_zero_point: kani::any(),
        k_zero_point: kani::any(),
        v_zero_point: kani::any(),
        kv_zero_point: kani::any(),
        q_requantizer: any_requantizer(),
        k_requantizer: any_requantizer(),
        v_requantizer: any_requantizer(),
        kv_requantizer: any_requantizer(),
        output_requantizer: any_requantizer(),
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn linear_attention_never_panics() {
    let weights = kani::any();
    let biases = kani::any();
    let a = any_linear(&weights, &biases);
    let mut scratch = QAttentionScratch::<1, 1>::new();
    let mut y = [[0i8; 1]; 1];
    a.forward(&kani::any(), &mut scratch, &mut y);
    in_range(y[0][0], &a.output_requantizer);
}

/// One causal step from any state; the running sum is the exact one, held
/// at the ends of `i32`.
#[kani::proof]
#[kani::unwind(4)]
fn causal_attention_never_panics() {
    let weights = kani::any();
    let biases = kani::any();
    let l = any_linear(&weights, &biases);
    let c = QCausalAttention1D::<'_, 1, 1, 1> {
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
    let mut state = QLinearKvState::<1> { kv: kani::any() };
    let before = i64::from(state.kv[0][0]);
    let mut one = QAttentionScratch::<1, 1>::new();
    let mut o = [0i8; 1];
    c.step(&kani::any(), &mut state, &mut one, &mut o);
    let k = i64::from(one.k[0][0]) - i64::from(c.k_zero_point);
    let v = i64::from(one.v[0][0]) - i64::from(c.v_zero_point);
    let sum = (before + k * v).clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    assert!(i64::from(state.kv[0][0]) == sum);
    in_range(o[0], &c.output_requantizer);
}

/// Two heads (fixed requantizers: the heads are the linear layer above;
/// what is new is the column copy).
#[kani::proof]
#[kani::unwind(4)]
fn multi_head_never_panics() {
    let weights: [[[i8; 1]; 1]; 3] = kani::any();
    let rq = Requantizer {
        multiplier: 1 << 30,
        shift: 1,
        zero_point: 0,
        qmin: -128,
        qmax: 127,
    };
    let head = QAttention1D::<'_, 1, 1, 1> {
        weights: &weights,
        biases: None,
        input_zero_point: kani::any(),
        q_zero_point: kani::any(),
        k_zero_point: kani::any(),
        v_zero_point: kani::any(),
        kv_zero_point: kani::any(),
        q_requantizer: rq,
        k_requantizer: rq,
        v_requantizer: rq,
        kv_requantizer: rq,
        output_requantizer: rq,
    };
    let m = QMultiHeadLinearAttention1D::<'_, 1, 1, 1, 2, 2> {
        heads: [head, head],
    };
    let mut scratch = QAttentionScratch::<1, 1>::new();
    let mut ho = [[0i8; 1]; 1];
    let mut y = [[0i8; 2]; 1];
    m.forward(&kani::any(), &mut scratch, &mut ho, &mut y);
    assert!(y[0][0] == y[0][1] && y[0][0] == ho[0][0]);
}

/// Softmax attention with any exp table, and one causal step over a
/// two-row cache holding any number of rows (full included).
#[kani::proof]
#[kani::unwind(4)]
fn softmax_attention_never_panics() {
    let weights: [[[i8; 1]; 1]; 3] = kani::any();
    let biases: [[i32; 1]; 3] = kani::any();
    let lut: [i32; 256] = kani::any();
    let a = QAttentionSoftmax1D::<'_, 1, 1, 1> {
        weights: &weights,
        biases: if kani::any() { Some(&biases) } else { None },
        input_zero_point: kani::any(),
        q_zero_point: kani::any(),
        k_zero_point: kani::any(),
        v_zero_point: kani::any(),
        attn_zero_point: kani::any(),
        q_requantizer: any_requantizer(),
        k_requantizer: any_requantizer(),
        v_requantizer: any_requantizer(),
        score_requantizer: any_requantizer(),
        softmax_exp_lut: &lut,
        attn_qmin: kani::any(),
        attn_qmax: kani::any(),
        output_requantizer: any_requantizer(),
    };
    let mut scratch = QAttentionSoftmaxScratch::<1, 1>::new();
    let mut y = [[0i8; 1]; 1];
    a.forward(&kani::any(), &mut scratch, &mut y);
    if a.attn_qmin <= a.attn_qmax {
        let w = scratch.attn[0][0];
        assert!(a.attn_qmin <= w && w <= a.attn_qmax);
    }
    in_range(y[0][0], &a.output_requantizer);
}

#[kani::proof]
#[kani::unwind(4)]
fn causal_softmax_never_panics() {
    let weights: [[[i8; 1]; 1]; 3] = kani::any();
    let lut: [i32; 256] = kani::any();
    let c = QCausalAttentionSoftmax1D::<'_, 1, 1, 1, 2> {
        weights: &weights,
        biases: None,
        input_zero_point: kani::any(),
        q_zero_point: kani::any(),
        k_zero_point: kani::any(),
        v_zero_point: kani::any(),
        attn_zero_point: kani::any(),
        q_requantizer: any_requantizer(),
        k_requantizer: any_requantizer(),
        v_requantizer: any_requantizer(),
        score_requantizer: any_requantizer(),
        softmax_exp_lut: &lut,
        attn_qmin: kani::any(),
        attn_qmax: kani::any(),
        output_requantizer: any_requantizer(),
    };
    let mut cache = QSoftmaxKvCache::<2, 1>::new();
    let stale: u8 = kani::any();
    kani::assume(stale <= 2);
    for _ in 0..stale {
        let _ = cache.append(&kani::any(), &kani::any());
    }
    let mut one = QCausalSoftmaxScratch::<1, 1, 2>::new();
    let mut o = [0i8; 1];
    c.step(&kani::any(), &mut cache, &mut one, &mut o);
    in_range(o[0], &c.output_requantizer);
    assert!(cache.len() <= 2 && !cache.is_empty());
}

/// Linear cross-attention: prefill from one memory row, then one query.
#[kani::proof]
#[kani::unwind(4)]
fn cross_attention_never_panics() {
    let weights = kani::any();
    let biases = kani::any();
    let l = any_linear(&weights, &biases);
    let c = crate::int8::QCrossAttention1D::<'_, 1, 1, 1, 1> {
        weights: l.weights,
        biases: l.biases,
        q_input_zero_point: kani::any(),
        kv_input_zero_point: kani::any(),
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
    let mut scratch = crate::int8::QCrossAttentionScratch::<1, 1, 1>::new();
    let mut y = [[0i8; 1]; 1];
    c.forward(&kani::any(), &kani::any(), &mut scratch, &mut y);
    in_range(y[0][0], &c.output_requantizer);
}

/// Softmax cross-attention: a query against a two-row cache holding any
/// number of rows (empty included), then a one-row prefill.
#[kani::proof]
#[kani::unwind(4)]
fn cross_softmax_never_panics() {
    let weights: [[[i8; 1]; 1]; 3] = kani::any();
    let lut: [i32; 256] = kani::any();
    let c = crate::int8::QCrossAttentionSoftmax1D::<'_, 1, 2, 1, 1> {
        weights: &weights,
        biases: None,
        q_input_zero_point: kani::any(),
        kv_input_zero_point: kani::any(),
        q_zero_point: kani::any(),
        k_zero_point: kani::any(),
        v_zero_point: kani::any(),
        attn_zero_point: kani::any(),
        q_requantizer: any_requantizer(),
        k_requantizer: any_requantizer(),
        v_requantizer: any_requantizer(),
        score_requantizer: any_requantizer(),
        softmax_exp_lut: &lut,
        attn_qmin: kani::any(),
        attn_qmax: kani::any(),
        output_requantizer: any_requantizer(),
    };
    let mut cache = QSoftmaxKvCache::<2, 1>::new();
    let rows: u8 = kani::any();
    kani::assume(rows <= 2);
    for _ in 0..rows {
        let _ = cache.append(&kani::any(), &kani::any());
    }
    let (mut q, mut score, mut attn, mut o) = ([0i8; 1], [0i8; 2], [0i8; 2], [0i8; 1]);
    c.query(&kani::any(), &cache, &mut q, &mut score, &mut attn, &mut o);
    in_range(o[0], &c.output_requantizer);
    c.prefill(&kani::any(), &mut cache);
    assert!(cache.len() == 2);
}
