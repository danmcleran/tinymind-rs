// tinymind (C++) v25.0's uncertainty scores and gates (quncertainty.hpp).
// tests/golden/uncertainty/stdout.txt is the output of
// scripts/cpp/uncertainty_sweep.cpp, which draws the same inputs from the
// same generator, in the same order; scripts/compare-with-cpp.sh rebuilds it
// and checks the golden is current. See that program for what the cases
// cover.

use std::fmt::Write as _;

use tinymind::int8::uncertainty::{
    Prediction, QAbstentionGate, QScoreHistogram, QStreamingQuantile, QTemporalScores,
    QTemporalUncertainty, ScoreCount, UncertaintyValue, cosine_drift_q16, entropy_q16,
    jensen_shannon_q16, log2_q16, margin_uncertainty, max_prob_uncertainty, sigmoid_q16,
};

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn draw(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
    fn wide32(&mut self) -> u32 {
        let hi = self.next() >> 16;
        let lo = self.next() >> 16;
        (hi << 16) | lo
    }
    fn wide64(&mut self) -> u64 {
        let hi = u64::from(self.wide32());
        (hi << 32) | u64::from(self.wide32())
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
}

/// The storage types the sweep draws: conversions from the C++'s int32.
trait Value: UncertaintyValue + Into<i32> + Default {
    const TOP: i32;
    fn from_i32(v: i32) -> Self;
}

impl Value for i8 {
    const TOP: i32 = 127;
    fn from_i32(v: i32) -> Self {
        v as i8
    }
}

impl Value for i16 {
    const TOP: i32 = 32767;
    fn from_i32(v: i32) -> Self {
        v as i16
    }
}

fn value<T: Value>(r: &mut Rng, mode: u32) -> T {
    let top = T::TOP;
    if mode == 0 {
        return T::from_i32(r.range(-top - 1, top));
    }
    if mode == 1 {
        return T::from_i32(r.range(-3, 3));
    }
    let k = r.draw(4);
    T::from_i32(match k {
        0 => -top - 1,
        1 => -top,
        2 => top - 1,
        _ => top,
    })
}

fn scores<T: Value>(r: &mut Rng, out: &mut String, name: &str, trials: usize) {
    for _ in 0..trials {
        let n = r.draw(12) as usize;
        let mode = r.draw(3);
        let v: Vec<T> = (0..n).map(|_| value::<T>(r, mode)).collect();
        let Prediction {
            class: pm,
            uncertainty: m,
        } = margin_uncertainty(&v);
        let Prediction {
            class: pp,
            uncertainty: p,
        } = max_prob_uncertainty(&v);
        let mut h = Hash::new();
        for &x in &v {
            h.add(x.into() as u32);
        }
        writeln!(
            out,
            "{name} n={n} mode={mode} in={:016x} margin={},{pm} maxprob={},{pp}",
            h.0,
            m.into(),
            p.into()
        )
        .unwrap();
    }
}

fn histogram<const BINS: usize, C: ScoreCount>(r: &mut Rng, out: &mut String, name: &str) {
    for t in 0..4 {
        let mut hist: QScoreHistogram<BINS, C> = QScoreHistogram::new();
        let count = r.draw(3000);
        let top = BINS as u32 + 10;
        for _ in 0..count {
            let s = if r.draw(8) == 0 {
                r.draw(top)
            } else {
                r.draw(BINS.min(8) as u32)
            };
            hist.add(s);
        }
        let mut h = Hash::new();
        for &c in hist.counts() {
            h.add(c.into() as u32);
        }
        write!(
            out,
            "hist {name} trial={t} adds={count} total={} counts={:016x} thresholds",
            hist.total(),
            h.0
        )
        .unwrap();
        let last = r.draw(65537);
        for alpha in [0, 1, 655, 6554, 32768, 65535, 65536, 70000, last] {
            write!(out, " {}", hist.conformal_threshold(alpha)).unwrap();
        }
        writeln!(out).unwrap();
    }
}

fn quantile(r: &mut Rng, out: &mut String) {
    for t in 0..24 {
        let max_score = if r.draw(3) == 0 {
            r.draw(70000)
        } else if r.draw(2) == 0 {
            255
        } else {
            65535
        };
        let seed = r.draw(max_score + 2);
        let exceed = if r.draw(6) == 0 {
            65536 + r.draw(10)
        } else {
            r.draw(65537)
        };
        let step = if r.draw(6) == 0 {
            r.draw(2) * 65537
        } else {
            1 + r.draw(65536)
        };
        let built = QStreamingQuantile::new(seed, exceed, step, max_score);
        let ok = built.is_some();
        let mut q = built.unwrap_or_default();
        write!(
            out,
            "quantile trial={t} init({seed},{exceed},{step},{max_score})={} estimate={}",
            u8::from(ok),
            q.estimate_q8()
        )
        .unwrap();
        let mut h = Hash::new();
        for i in 0..500 {
            let s = if r.draw(10) == 0 {
                r.wide32()
            } else {
                r.draw(max_score + 1)
            };
            q.update(s);
            h.add(q.estimate_q8() as u32);
            if i % 100 == 99 {
                write!(out, " {}", q.threshold()).unwrap();
            }
        }
        writeln!(out, " estimates={:016x}", h.0).unwrap();
    }
}

fn gate(r: &mut Rng, out: &mut String) {
    for t in 0..24 {
        let threshold = r.draw(300);
        let shift = r.draw(18);
        let rate = if r.draw(5) == 0 {
            65536 + r.draw(5)
        } else {
            r.draw(65537)
        };
        let built = QAbstentionGate::new(threshold, shift, rate);
        let ok = built.is_some();
        let mut g = built.unwrap_or_default();
        write!(
            out,
            "gate trial={t} init({threshold},{shift},{rate})={}",
            u8::from(ok)
        )
        .unwrap();
        let mut h = Hash::new();
        let mut abstained = 0;
        let run = r.draw(3);
        for _ in 0..300 {
            let s = match run {
                0 => r.draw(300),
                1 => g.threshold() + 1,
                _ => g.threshold(),
            };
            abstained += u32::from(g.abstain(s));
            h.add(g.rate_q16());
        }
        writeln!(
            out,
            " run={run} abstained={abstained} rate={} rates={:016x}",
            g.rate_q16(),
            h.0
        )
        .unwrap();
    }
}

fn logs(r: &mut Rng, out: &mut String) {
    writeln!(
        out,
        "log2 0={} 1={} 2={} 3={} max={}",
        log2_q16(0),
        log2_q16(1),
        log2_q16(2),
        log2_q16(3),
        log2_q16(u64::MAX)
    )
    .unwrap();
    let mut h = Hash::new();
    for k in 1..64 {
        let p = 1u64 << k;
        h.add(log2_q16(p - 1));
        h.add(log2_q16(p));
        h.add(log2_q16(p + 1));
        if k % 16 == 0 {
            writeln!(
                out,
                "log2 2^{k}-1={} 2^{k}={} 2^{k}+1={}",
                log2_q16(p - 1),
                log2_q16(p),
                log2_q16(p + 1)
            )
            .unwrap();
        }
    }
    writeln!(out, "log2 edges={:016x}", h.0).unwrap();
    let mut rh = Hash::new();
    for i in 0..2000 {
        let v = r.wide64();
        let x = v >> r.draw(64);
        rh.add(log2_q16(x));
        if i % 500 == 0 {
            writeln!(out, "log2 {x}={}", log2_q16(x)).unwrap();
        }
    }
    writeln!(out, "log2 random={:016x}", rh.0).unwrap();
    let mut s = Hash::new();
    for z in -40000..=40000 {
        s.add(sigmoid_q16(z));
    }
    writeln!(out, "sigmoid sweep={:016x}", s.0).unwrap();
    write!(out, "sigmoid").unwrap();
    for z in [
        i32::MIN,
        -i32::MAX,
        -32769,
        -32768,
        -1,
        0,
        1,
        32767,
        32768,
        i32::MAX,
    ] {
        write!(out, " {z}={}", sigmoid_q16(z)).unwrap();
    }
    writeln!(out).unwrap();
    let mut w = Hash::new();
    for _ in 0..2000 {
        w.add(sigmoid_q16(r.wide32() as i32));
    }
    writeln!(out, "sigmoid random={:016x}", w.0).unwrap();
}

fn entropy(r: &mut Rng, out: &mut String) {
    for _ in 0..30 {
        let n = 1 + r.draw(20) as usize;
        let mode = r.draw(3);
        let mut m = Vec::with_capacity(n);
        let mut total = 0u32;
        for _ in 0..n {
            let v = match mode {
                0 => r.draw(65537),
                1 => r.draw(200),
                _ => {
                    let w = r.wide32();
                    w >> r.draw(16)
                }
            };
            m.push(v);
            total = total.wrapping_add(v);
        }
        let given = if r.draw(4) == 0 {
            r.draw(100000)
        } else {
            total
        };
        writeln!(
            out,
            "entropy n={n} mode={mode} total={given} entropy={}",
            entropy_q16(&m, given)
        )
        .unwrap();
    }
}

/// The reduction the C++ `qCosineDriftQ16` runs; true when it would empty
/// a norm and loop forever there.
fn cosine_hangs<T: Value>(a: &[T], b: &[T], zp: i32) -> bool {
    let (mut na, mut nb) = (0u64, 0u64);
    for (&x, &y) in a.iter().zip(b) {
        let x = i64::from(x.into()) - i64::from(zp);
        let y = i64::from(y.into()) - i64::from(zp);
        na += (x * x) as u64;
        nb += (y * y) as u64;
    }
    if na == 0 || nb == 0 {
        return false;
    }
    while na >= 1 << 31 || nb >= 1 << 31 {
        na >>= 2;
        nb >>= 2;
    }
    na == 0 || nb == 0
}

fn divergences<T: Value, const N: usize>(r: &mut Rng, out: &mut String, name: &str, trials: usize) {
    let top = T::TOP;
    let fit = |v: i32| T::from_i32(v.clamp(-top - 1, top));
    for _ in 0..trials {
        let mode = r.draw(7);
        let zp_kind = r.draw(4);
        let zp = match zp_kind {
            0 => -top - 1,
            1 => 0,
            2 => r.range(-70000, 70000),
            _ => r.range(-top - 1, top),
        };
        let mut p = [T::default(); N];
        let mut q = [T::default(); N];
        for v in &mut p {
            *v = T::from_i32(r.range(-top - 1, top));
        }
        for (q, &pv) in q.iter_mut().zip(&p) {
            let pv: i32 = pv.into();
            *q = match mode {
                0 => T::from_i32(r.range(-top - 1, top)),
                1 => T::from_i32(pv),
                2 => T::from_i32(if pv > zp { -top - 1 } else { top }),
                3 => fit(2 * zp - pv),
                4 => fit((pv - zp) / 2 + zp),
                5 => fit(zp),
                _ => T::from_i32(r.range(-3, 3)),
            };
        }
        let mut scratch = [[0u32; N]; 3];
        let js = jensen_shannon_q16(&p, &q, zp, &mut scratch);
        let js_back = jensen_shannon_q16(&q, &p, zp, &mut scratch);
        let mut h = Hash::new();
        for (&pv, &qv) in p.iter().zip(&q) {
            h.add(pv.into() as u32);
            h.add(qv.into() as u32);
        }
        write!(
            out,
            "{name} N={N} mode={mode} zp={zp} in={:016x} js={js},{js_back} cosine=",
            h.0
        )
        .unwrap();
        if cosine_hangs(&p, &q, zp) {
            writeln!(out, "skip").unwrap();
        } else {
            writeln!(out, "{}", cosine_drift_q16(&p, &q, zp)).unwrap();
        }
    }
}

fn feature<T: Value>(r: &mut Rng, zp: i32) -> T {
    if T::TOP == 127 {
        return T::from_i32(r.range(-128, 127));
    }
    let v = zp + r.range(-20000, 20000);
    T::from_i32(v.clamp(-32768, 32767))
}

fn tracker<const C: usize, const F: usize, T: Value>(
    r: &mut Rng,
    out: &mut String,
    name: &str,
    frames: usize,
) {
    let top = T::TOP;
    let pz = if r.draw(3) == 0 {
        r.range(-top - 1, top)
    } else if top == 127 {
        -128
    } else {
        0
    };
    let fz = r.range(-top - 1, top);
    let mut tr: QTemporalUncertainty<C, F, T> = QTemporalUncertainty::new(0, 0);
    tr.init(pz, fz);
    if r.draw(2) == 0 {
        let mut w = [0i32; 4];
        for w in &mut w {
            *w = if r.draw(8) == 0 {
                r.wide32() as i32
            } else {
                r.range(-20000, 20000)
            };
        }
        let b = if r.draw(8) == 0 {
            r.wide32() as i32
        } else {
            r.range(-20000, 20000)
        };
        tr.set_combiner(w, b);
        writeln!(
            out,
            "{name} pz={pz} fz={fz} combiner {} {} {} {} {b}",
            w[0], w[1], w[2], w[3]
        )
        .unwrap();
    } else {
        writeln!(out, "{name} pz={pz} fz={fz} default combiner").unwrap();
    }
    let mut probs = [T::default(); C];
    let mut feats = [T::default(); F];
    for p in &mut probs {
        *p = T::from_i32(r.range(-top - 1, top));
    }
    for f in &mut feats {
        *f = feature(r, fz);
    }
    for f in 0..frames {
        if r.draw(20) == 0 {
            tr.reset();
            writeln!(out, "{name} reset").unwrap();
        }
        let changes = r.draw(4);
        for _ in 0..changes {
            let i = r.draw(C as u32) as usize;
            probs[i] = T::from_i32(r.range(-top - 1, top));
        }
        if F != 0 {
            let fchanges = r.draw(F as u32 + 1);
            for _ in 0..fchanges {
                let i = r.draw(F as u32) as usize;
                feats[i] = feature(r, fz);
            }
        }
        let with_features = F != 0 && r.draw(6) != 0;
        let kind = r.draw(4);
        let confidence = match kind {
            0 => r.draw(70000),
            1 => 0xFFFF_FFFE - r.draw(3),
            _ => u32::MAX,
        };
        let Prediction {
            class: predicted,
            uncertainty: s,
        } = tr.observe(
            &probs,
            with_features.then_some(&feats),
            (kind < 2).then_some(confidence),
        );
        writeln!(
            out,
            "{name} frame={f} held={} f={} c={confidence} scores {} {} {} {} predicted={predicted} logit={} score={}",
            tr.held(),
            u8::from(with_features),
            s.disagreement,
            s.drift,
            s.flips,
            s.confidence,
            tr.logit_q12(&s),
            tr.score(&s)
        )
        .unwrap();
    }
}

fn logit_edges(out: &mut String) {
    let big = i32::MAX;
    let weights = [[big; 4], [i32::MIN; 4], [big, i32::MIN, 1, -1], [0; 4]];
    let biases = [big, i32::MIN, 0, -1];
    let features = [0u32, 1, 32768, 65536];
    for (w, (&weights, &bias)) in weights.iter().zip(&biases).enumerate() {
        let mut tr: QTemporalUncertainty<2> = QTemporalUncertainty::new(0, 0);
        tr.set_combiner(weights, bias);
        write!(out, "logit w={w}").unwrap();
        for f in 0..4 {
            let s = QTemporalScores {
                disagreement: features[f],
                drift: features[(f + 1) % 4],
                flips: features[(f + 2) % 4],
                confidence: features[(f + 3) % 4],
            };
            write!(out, " {},{}", tr.logit_q12(&s), tr.score(&s)).unwrap();
        }
        writeln!(out).unwrap();
    }
}

#[test]
fn uncertainty_matches_cpp_golden() {
    let mut r = Rng(0x5EED_002A);
    let mut out = String::new();
    scores::<i8>(&mut r, &mut out, "i8", 120);
    scores::<i16>(&mut r, &mut out, "i16", 80);
    histogram::<2, u8>(&mut r, &mut out, "2/u8");
    histogram::<16, u8>(&mut r, &mut out, "16/u8");
    histogram::<16, u16>(&mut r, &mut out, "16/u16");
    histogram::<256, u16>(&mut r, &mut out, "256/u16");
    histogram::<256, u32>(&mut r, &mut out, "256/u32");
    quantile(&mut r, &mut out);
    gate(&mut r, &mut out);
    logs(&mut r, &mut out);
    entropy(&mut r, &mut out);
    divergences::<i8, 2>(&mut r, &mut out, "div i8", 12);
    divergences::<i8, 10>(&mut r, &mut out, "div i8", 24);
    divergences::<i8, 37>(&mut r, &mut out, "div i8", 12);
    divergences::<i16, 2>(&mut r, &mut out, "div i16", 12);
    divergences::<i16, 3>(&mut r, &mut out, "div i16", 24);
    divergences::<i16, 10>(&mut r, &mut out, "div i16", 12);
    tracker::<10, 0, i8>(&mut r, &mut out, "t10x0", 40);
    tracker::<10, 8, i8>(&mut r, &mut out, "t10x8", 40);
    tracker::<3, 256, i8>(&mut r, &mut out, "t3x256", 30);
    tracker::<2, 4, i16>(&mut r, &mut out, "t2x4i16", 40);
    tracker::<5, 0, i16>(&mut r, &mut out, "t5x0i16", 30);
    logit_edges(&mut out);

    let golden = include_str!("golden/uncertainty/stdout.txt");
    for (i, (got, want)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "line {}", i + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count(), "line count");
}
