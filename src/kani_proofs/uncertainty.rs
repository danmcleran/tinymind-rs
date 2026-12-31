use crate::int8::uncertainty::{
    Prediction, QAbstentionGate, QScoreHistogram, QStreamingQuantile, log2_q16, margin_uncertainty,
    max_prob_uncertainty, sigmoid_q16,
};

/// For any 0 to 4 int8 logits: the class is the first largest, the
/// margin score is 255 less the gap to the runner-up (0 below two
/// logits), the probability score 127 less the largest.
#[kani::proof]
#[kani::unwind(6)]
fn scores_follow_their_definitions() {
    let values: [i8; 4] = kani::any();
    let n: usize = kani::any_where(|&n: &usize| n <= 4);
    let v = &values[..n];
    let Prediction {
        class: pm,
        uncertainty: m,
    } = margin_uncertainty(v);
    let Prediction {
        class: pp,
        uncertainty: p,
    } = max_prob_uncertainty(v);
    assert_eq!(pm, pp);
    if n == 0 {
        assert!(m == 0 && p == 0 && pm == 0);
        return;
    }
    let best = v[pm];
    for (i, &x) in v.iter().enumerate() {
        assert!(x < best || (x == best && i >= pm));
    }
    assert_eq!(i32::from(p), 127 - i32::from(best));
    if n == 1 {
        assert_eq!(m, 0);
        return;
    }
    let mut second = i8::MIN;
    for (i, &x) in v.iter().enumerate() {
        if i != pm && x > second {
            second = x;
        }
    }
    assert_eq!(i32::from(m), 255 - (i32::from(best) - i32::from(second)));
}

/// The histogram's counts always sum to its total and its threshold
/// is at most the bin count; the quantile estimate stays in [0, the
/// largest score]; the gate's rate stays in [0, 65536]. Any arguments.
#[kani::proof]
#[kani::unwind(6)]
fn gates_stay_in_range() {
    let mut hist: QScoreHistogram<4, u8> = QScoreHistogram::new();
    for _ in 0..3 {
        hist.add(kani::any());
    }
    let sum: u32 = hist.counts().iter().map(|&c| u32::from(c)).sum();
    assert_eq!(sum, hist.total());
    assert!(hist.conformal_threshold(kani::any()) <= 4);

    let max_score: u32 = kani::any();
    if let Some(mut q) = QStreamingQuantile::new(kani::any(), kani::any(), kani::any(), max_score) {
        q.update(kani::any());
        q.update(kani::any());
        assert!(q.estimate_q8() >= 0);
        assert!(q.threshold() <= max_score);
    }

    if let Some(mut gate) = QAbstentionGate::new(kani::any(), kani::any(), kani::any()) {
        let _ = gate.abstain(kani::any());
        let _ = gate.abstain(kani::any());
        assert!(gate.rate_q16() <= 65536);
    }
}

/// log2 never panics and stays below 64 in Q16; the logistic map is
/// exactly antisymmetric and in [0, 65536].
#[kani::proof]
fn log2_and_sigmoid() {
    let x: u64 = kani::any();
    assert!(log2_q16(x) <= 64 << 16);
    let z: i32 = kani::any_where(|&z: &i32| z != i32::MIN);
    let s = sigmoid_q16(z);
    assert!(s <= 65536);
    assert_eq!(s + sigmoid_q16(-z), 65536);
}
