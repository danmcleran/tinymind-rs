//! The `lstm_sinusoid` and `lstm_sinusoid_float` examples' programs, shared
//! with their golden test (`tests/sinusoid_golden.rs`). Ports of
//! tinymind (C++)'s `examples/lstm_sinusoid/lstm_sinusoid.cpp` and
//! `examples/lstm_sinusoid_float/lstm_sinusoid_float.cpp`.

use std::f64::consts::PI;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::rand::GlibcRand;
use tinymind::recurrent::LstmNetwork;
use tinymind::{QValueRoundUp, Scalar, Sigmoid, Tanh};

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_g;

const TRAINING_EPOCHS: usize = 20_000;
const SAMPLES_PER_PERIOD: usize = 20;
/// Prime the state with one true period.
const WARMUP_STEPS: usize = SAMPLES_PER_PERIOD;
/// Free-run two periods.
const PREDICTION_STEPS: usize = 2 * SAMPLES_PER_PERIOD;
const RANDOM_SEED: u32 = 7;
/// The C++ network used to be a global built before `main()` seeded
/// `rand()`, so `lstm_sinusoid`'s weights come from glibc's default seed, 1.
const WEIGHT_INIT_SEED: u32 = 1;
/// `lstm_sinusoid`'s held-out signal is shifted by half a sample.
const HELD_OUT_PHASE: f64 = 0.5;
const HIDDEN_NEURONS: usize = 16;

/// C++ `QValue<16, 16, true, RoundUpPolicy>`.
type Value = QValueRoundUp<i32, 16>;

/// C++ `toQ`: `lround(v * 2^16)`. `f64::round` rounds halves away from zero,
/// as `lround` does.
fn to_q(v: f64) -> Value {
    Value::from_raw((v * 65536.0).round() as i32)
}

fn from_q(q: Value) -> f64 {
    f64::from(q.raw()) / 65536.0
}

/// The examples' fixed-point `RandomGen`: symmetric in [-0.5, 0.5], computed
/// in int.
fn random_weight(rng: &mut GlibcRand) -> Value {
    let half = Value::ONE.raw() / 2;
    Value::from_raw(rng.next_i32() % (2 * half + 1) - half)
}

#[cfg(feature = "std")]
/// `lstm_sinusoid_float`'s `FloatRandomGen`: `rand() / RAND_MAX - 0.5`.
fn random_weight_f64(rng: &mut GlibcRand) -> f64 {
    f64::from(rng.next_i32()) / f64::from(i32::MAX) - 0.5
}

/// Sinusoid sample `i`, scaled to [0, 1] for the sigmoid output; `phase` is
/// in samples.
fn true_sample(i: usize, phase: f64) -> f64 {
    ((2.0 * PI * (i as f64 + phase) / SAMPLES_PER_PERIOD as f64).sin() + 1.0) / 2.0
}

type Lstm<V> = LstmNetwork<V, Tanh, Sigmoid, 1, HIDDEN_NEURONS, 1>;

/// Train on the continuous periodic stream `sin[t] -> sin[t + 1]` (the state
/// carries across epochs: sample N-1 wraps to sample 0), training every
/// step. `on_last_epoch` sees each last-epoch output before its training step.
fn train<V: Scalar>(
    net: &mut Lstm<V>,
    samples: &[V; SAMPLES_PER_PERIOD],
    mut on_last_epoch: impl FnMut(V, V),
) where
    Tanh: tinymind::Activation<V>,
    Sigmoid: tinymind::Activation<V>,
{
    for epoch in 0..TRAINING_EPOCHS {
        for t in 0..SAMPLES_PER_PERIOD {
            let target = [samples[(t + 1) % SAMPLES_PER_PERIOD]];
            net.feed_forward(&[samples[t]]);
            if epoch + 1 == TRAINING_EPOCHS {
                on_last_epoch(net.learned_values()[0], target[0]);
            }
            net.train(&target);
        }
    }
}

/// The two evaluations over the held-out horizon, each after a teacher-forced
/// warm-up from a cleared state: one-step-ahead (fed the true signal) and
/// free-run (fed its own previous prediction).
fn evaluate<V: Scalar>(
    net: &mut Lstm<V>,
    phase: f64,
    to_val: fn(f64) -> V,
    to_real: fn(V) -> f64,
) -> ([f64; PREDICTION_STEPS], [f64; PREDICTION_STEPS])
where
    Tanh: tinymind::Activation<V>,
    Sigmoid: tinymind::Activation<V>,
{
    let warm_up = |net: &mut Lstm<V>| {
        net.reset_state();
        for i in 0..WARMUP_STEPS - 1 {
            net.feed_forward(&[to_val(true_sample(i, phase))]);
        }
    };

    let mut one_step = [0.0; PREDICTION_STEPS];
    warm_up(net);
    for (p, out) in one_step.iter_mut().enumerate() {
        *out = to_real(net.feed_forward(&[to_val(true_sample(WARMUP_STEPS - 1 + p, phase))])[0]);
    }

    let mut free_run = [0.0; PREDICTION_STEPS];
    warm_up(net);
    let mut curr = to_val(true_sample(WARMUP_STEPS - 1, phase));
    for out in &mut free_run {
        curr = net.feed_forward(&[curr])[0];
        *out = to_real(curr);
    }
    (one_step, free_run)
}

/// `lstm_sinusoid`: train the Q16.16 network (learning rate 0.1, no momentum,
/// gradients clipped to [-1, 1]), write stdout to `out` and
/// `lstm_sinusoid.csv` into `out_dir`.
pub fn run(out_dir: &Path, out: &mut impl Write) -> io::Result<()> {
    let mut init = GlibcRand::new(WEIGHT_INIT_SEED);
    let mut net = Lstm::<Value>::new(|| random_weight(&mut init));
    net.set_learning_rate(Value::from_raw(6554)).unwrap(); // 0.1 in Q16.16
    net.set_momentum_rate(Value::ZERO).unwrap();
    net.set_acceleration_rate(Value::ZERO).unwrap();
    net.set_gradient_clip(Some((Value::ZERO - Value::ONE, Value::ONE)))
        .unwrap(); // GradientClipByValue
    // The C++ seeds rand() here; nothing below draws from it.

    let samples: [Value; SAMPLES_PER_PERIOD] = core::array::from_fn(|i| to_q(true_sample(i, 0.0)));

    writeln!(
        out,
        "Training LSTM on sinusoid ({SAMPLES_PER_PERIOD} samples/period, Q16.16)..."
    )?;
    // Last epoch: the training-signal error in real units (the Q16.16 squared
    // error rounds to 0 at this accuracy).
    let mut last_epoch_sq = 0.0;
    train(&mut net, &samples, |y, t| {
        let e = from_q(y) - from_q(t);
        last_epoch_sq += e * e;
    });
    writeln!(
        out,
        "Training complete. One-step RMS error on the training signal (last epoch): {}",
        fmt_g((last_epoch_sq / SAMPLES_PER_PERIOD as f64).sqrt())
    )?;

    let (one_step, free_run) = evaluate(&mut net, HELD_OUT_PHASE, to_q, from_q);

    // RMS errors over the horizon, against persistence (sin[t+1] = sin[t]).
    let (mut one_step_sq, mut free_run_sq, mut persistence_sq) = (0.0, 0.0, 0.0);
    for p in 0..PREDICTION_STEPS {
        let truth = true_sample(WARMUP_STEPS + p, HELD_OUT_PHASE);
        let previous = true_sample(WARMUP_STEPS - 1 + p, HELD_OUT_PHASE);
        one_step_sq += (one_step[p] - truth) * (one_step[p] - truth);
        free_run_sq += (free_run[p] - truth) * (free_run[p] - truth);
        persistence_sq += (previous - truth) * (previous - truth);
    }
    let n = PREDICTION_STEPS as f64;
    writeln!(
        out,
        "Held-out signal (phase shifted by {} sample), {PREDICTION_STEPS} steps:",
        fmt_g(HELD_OUT_PHASE)
    )?;
    writeln!(
        out,
        "  one-step RMS error:    {}",
        fmt_g((one_step_sq / n).sqrt())
    )?;
    writeln!(
        out,
        "  persistence baseline:  {}",
        fmt_g((persistence_sq / n).sqrt())
    )?;
    writeln!(
        out,
        "  free-run RMS error:    {}",
        fmt_g((free_run_sq / n).sqrt())
    )?;

    let mut csv = BufWriter::new(File::create(out_dir.join("lstm_sinusoid.csv"))?);
    writeln!(csv, "step,true,one_step,free_run")?;
    for p in 0..PREDICTION_STEPS {
        writeln!(
            csv,
            "{p},{},{},{}",
            fmt_g(true_sample(WARMUP_STEPS + p, HELD_OUT_PHASE)),
            fmt_g(one_step[p]),
            fmt_g(free_run[p])
        )?;
    }
    csv.flush()?;
    writeln!(out, "Prediction written to lstm_sinusoid.csv")
}

#[cfg(feature = "std")]
/// One network of `lstm_sinusoid_float`: learning rate 0.2, plain SGD, on
/// the in-phase signal.
fn train_and_evaluate<V: Scalar>(
    net: &mut Lstm<V>,
    to_val: fn(f64) -> V,
    to_real: fn(V) -> f64,
) -> ([f64; PREDICTION_STEPS], [f64; PREDICTION_STEPS])
where
    Tanh: tinymind::Activation<V>,
    Sigmoid: tinymind::Activation<V>,
{
    net.set_learning_rate(to_val(0.2)).unwrap();
    net.set_momentum_rate(to_val(0.0)).unwrap();
    net.set_acceleration_rate(to_val(0.0)).unwrap();
    let samples: [V; SAMPLES_PER_PERIOD] = core::array::from_fn(|i| to_val(true_sample(i, 0.0)));
    train(net, &samples, |_, _| {});
    evaluate(net, 0.0, to_val, to_real)
}

#[cfg(feature = "std")]
/// `lstm_sinusoid_float`: the same LSTM trained in Q16.16 (gradients clipped
/// to [-1, 1]) and in `f64` (no clipping), each seeded with 7; write stdout to
/// `out` and `lstm_sinusoid_float.csv` into `out_dir`.
pub fn run_float(out_dir: &Path, out: &mut impl Write) -> io::Result<()> {
    writeln!(
        out,
        "Training Q16.16 LSTM on sinusoid ({SAMPLES_PER_PERIOD} samples/period)..."
    )?;
    let mut rng = GlibcRand::new(RANDOM_SEED);
    let mut q_net = Lstm::<Value>::new(|| random_weight(&mut rng));
    q_net
        .set_gradient_clip(Some((Value::ZERO - Value::ONE, Value::ONE)))
        .unwrap();
    let (q_one_step, q_free_run) = train_and_evaluate(&mut q_net, to_q, from_q);

    writeln!(out, "Training double LSTM on sinusoid...")?;
    let mut rng = GlibcRand::new(RANDOM_SEED);
    let mut f_net = Lstm::<f64>::new(|| random_weight_f64(&mut rng));
    let (f_one_step, f_free_run) = train_and_evaluate(&mut f_net, |v| v, |v| v);

    let mut csv = BufWriter::new(File::create(out_dir.join("lstm_sinusoid_float.csv"))?);
    writeln!(
        csv,
        "step,true,float_one_step,float_free_run,q_one_step,q_free_run"
    )?;
    let mut sum_squares = [0.0; 4];
    for p in 0..PREDICTION_STEPS {
        let truth = true_sample(WARMUP_STEPS + p, 0.0);
        let predictions = [f_one_step[p], f_free_run[p], q_one_step[p], q_free_run[p]];
        writeln!(
            csv,
            "{p},{},{},{},{},{}",
            fmt_g(truth),
            fmt_g(predictions[0]),
            fmt_g(predictions[1]),
            fmt_g(predictions[2]),
            fmt_g(predictions[3])
        )?;
        for (sum, prediction) in sum_squares.iter_mut().zip(predictions) {
            *sum += (prediction - truth) * (prediction - truth);
        }
    }
    csv.flush()?;

    let names = [
        "double one-step",
        "double free-run",
        "Q16.16 one-step",
        "Q16.16 free-run",
    ];
    for (name, sum) in names.iter().zip(sum_squares) {
        writeln!(
            out,
            "{name} RMS error: {}",
            fmt_g((sum / PREDICTION_STEPS as f64).sqrt())
        )?;
    }
    writeln!(out, "Prediction written to lstm_sinusoid_float.csv")
}
