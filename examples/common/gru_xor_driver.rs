//! The `gru_xor` example's program, shared with its golden test
//! (`tests/gru_xor_golden.rs`). Port of tinymind (C++)'s
//! `examples/gru_xor/gru_xor.cpp`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::QValueRoundUp;
use tinymind::Sigmoid;
use tinymind::rand::GlibcRand;
use tinymind::recurrent::GruNetwork;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_g;

const TRAINING_ITERATIONS: u32 = 60_000;
const REPORT_EVERY: u32 = 500;
const RANDOM_SEED: u32 = 7;
/// The C++ network used to be a global built before `main()` seeded
/// `rand()`, so its weights come from glibc's default seed, 1.
const WEIGHT_INIT_SEED: u32 = 1;
/// The decision surface's grid: G x G points over [0, 1]^2.
const GRID: i32 = 41;

/// C++ `QValue<16, 16, true, RoundUpPolicy>`.
type Value = QValueRoundUp<i32, 16>;
type Gru = GruNetwork<Value, Sigmoid, 2, 8, 1>;

const XOR_CASES: [[i32; 3]; 4] = [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]];

/// C++ `toQ`: `lround(v * 2^16)`. `f64::round` rounds halves away from zero,
/// as `lround` does.
fn to_q(v: f64) -> Value {
    Value::from_raw((v * 65536.0).round() as i32)
}

fn from_q(q: Value) -> f64 {
    f64::from(q.raw()) / 65536.0
}

/// The example's `RandomGen`: symmetric in [-0.5, 0.5], computed in int.
fn random_weight(rng: &mut GlibcRand) -> Value {
    let half = Value::ONE.raw() / 2;
    Value::from_raw(rng.next_i32() % (2 * half + 1) - half)
}

/// The network's output for one input pair, from a cleared state.
fn predict(net: &mut Gru, inputs: [Value; 2]) -> f64 {
    net.reset_state();
    from_q(net.feed_forward(&inputs)[0])
}

/// C++ `evaluateXorError`: the mean absolute error over the four cases.
fn evaluate_xor_error(net: &mut Gru) -> f64 {
    let mut sum = 0.0;
    for [a, b, t] in XOR_CASES {
        let e = predict(net, [Value::from_int(a), Value::from_int(b)]) - f64::from(t);
        sum += if e < 0.0 { -e } else { e };
    }
    sum / 4.0
}

/// Train the network as the C++ `main` does (learning rate `lr`, momentum
/// `momentum`; the C++ defaults are 0.5 and 0.9), write stdout to `out`, and
/// write `gru_xor_results.csv` and `gru_xor_decision_surface.csv` into
/// `out_dir`.
pub fn run(out_dir: &Path, lr: f64, momentum: f64, out: &mut impl Write) -> io::Result<()> {
    let mut init = GlibcRand::new(WEIGHT_INIT_SEED);
    let mut net = Gru::new(|| random_weight(&mut init));
    let mut rng = GlibcRand::new(RANDOM_SEED);

    net.set_learning_rate(to_q(lr)).map_err(io::Error::other)?;
    net.set_momentum_rate(to_q(momentum))
        .map_err(io::Error::other)?;
    net.set_acceleration_rate(to_q(0.0)).unwrap();
    net.set_gradient_clip(Some((Value::ZERO - Value::ONE, Value::ONE)))
        .unwrap(); // GradientClipByValue

    let mut curve = BufWriter::new(File::create(out_dir.join("gru_xor_results.csv"))?);
    writeln!(curve, "iteration,xor_error")?;
    for i in 0..TRAINING_ITERATIONS {
        let x = rng.next_i32() & 1;
        let y = rng.next_i32() & 1;
        let target = [Value::from_int(x ^ y)];

        // Each XOR pattern is independent: start from a clean recurrent state.
        net.reset_state();
        net.feed_forward(&[Value::from_int(x), Value::from_int(y)]);
        if !net.calculate_error(&target).is_within_zero_tolerance() {
            net.train(&target);
        }

        if (i + 1) % REPORT_EVERY == 0 {
            writeln!(curve, "{},{}", i + 1, fmt_g(evaluate_xor_error(&mut net)))?;
        }
    }
    curve.flush()?;

    writeln!(
        out,
        "GRU XOR training complete. Final 4-case XOR error: {}",
        fmt_g(evaluate_xor_error(&mut net))
    )?;

    // Per case: is every pattern on the correct side of 0.5?
    let mut correct = 0;
    for [a, b, t] in XOR_CASES {
        let pred = predict(&mut net, [Value::from_int(a), Value::from_int(b)]);
        let ok = (pred >= 0.5) == (t == 1);
        correct += u32::from(ok);
        writeln!(
            out,
            "  {a} ^ {b} = {t}  pred={}{}",
            fmt_g(pred),
            if ok { "  ok" } else { "  WRONG" }
        )?;
    }
    writeln!(out, "{correct}/4 patterns classified correctly.")?;

    // The decision surface over the [0, 1]^2 grid, the state reset per point.
    let mut surface = BufWriter::new(File::create(out_dir.join("gru_xor_decision_surface.csv"))?);
    writeln!(surface, "x0,x1,prob")?;
    for a in 0..GRID {
        for b in 0..GRID {
            let x0 = f64::from(a) / f64::from(GRID - 1);
            let x1 = f64::from(b) / f64::from(GRID - 1);
            let prob = predict(&mut net, [to_q(x0), to_q(x1)]);
            writeln!(surface, "{},{},{}", fmt_g(x0), fmt_g(x1), fmt_g(prob))?;
        }
    }
    surface.flush()
}
