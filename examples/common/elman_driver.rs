//! The `elman_temporal_xor` example's program, shared with its golden test
//! (`tests/elman_golden.rs`). Port of tinymind (C++)'s
//! `examples/elman_temporal_xor/elman_temporal_xor.cpp`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::rand::GlibcRand;
use tinymind::recurrent::ElmanNetwork;
use tinymind::{MultilayerPerceptron, QValueRoundUp, Sigmoid, Tanh};

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_g;

const TRAIN_BITS: usize = 2000;
const TRAIN_EPOCHS: usize = 60;
const EVAL_BITS: usize = 600;
const PLOT_STEPS: usize = 48;
const HIDDEN_NEURONS: usize = 8;
const SEED: u32 = 7;

/// C++ `QValue<16, 16, true, RoundUpPolicy>`.
type Value = QValueRoundUp<i32, 16>;

/// C++ `toQ`: `v * 2^16`, truncated toward zero.
fn to_q(v: f64) -> Value {
    Value::from_raw((v * 65536.0) as i32)
}

fn from_q(q: Value) -> f64 {
    f64::from(q.raw()) / 65536.0
}

/// The example's `RandomGen`: symmetric in [-0.5, 0.5], computed in int.
fn random_weight(rng: &mut GlibcRand) -> Value {
    let half = Value::ONE.raw() / 2;
    Value::from_raw(rng.next_i32() % (2 * half + 1) - half)
}

/// What `trainAndEvaluate` needs from a network (the C++ is a template over
/// the network type).
trait Model {
    fn set_learning_rate(&mut self, rate: Value);
    fn feed_forward(&mut self, x: Value);
    fn calculate_error(&self, target: Value) -> Value;
    fn train(&mut self, target: Value);
    fn output(&self) -> Value;
}

type Elman = ElmanNetwork<Value, Tanh, Sigmoid, 1, HIDDEN_NEURONS, 1>;
type Mlp = MultilayerPerceptron<Value, Tanh, Sigmoid, 1, HIDDEN_NEURONS, 1>;

macro_rules! impl_model {
    ($t:ty) => {
        impl Model for $t {
            fn set_learning_rate(&mut self, rate: Value) {
                <$t>::set_learning_rate(self, rate).unwrap();
            }
            fn feed_forward(&mut self, x: Value) {
                <$t>::feed_forward(self, &[x]);
            }
            fn calculate_error(&self, target: Value) -> Value {
                <$t>::calculate_error(self, &[target])
            }
            fn train(&mut self, target: Value) {
                <$t>::train(self, &[target]);
            }
            fn output(&self) -> Value {
                self.learned_values()[0]
            }
        }
    };
}

impl_model!(Elman);
impl_model!(Mlp);

/// Train on the temporal-XOR stream, then score the held-out stream: fills
/// `preds` with the first predictions and returns the accuracy (threshold
/// 0.5) over `EVAL_BITS - 1` bits.
fn train_and_evaluate(
    net: &mut impl Model,
    train_bits: &[u8; TRAIN_BITS],
    eval_bits: &[u8; EVAL_BITS],
    preds: &mut [f64; PLOT_STEPS],
) -> f64 {
    // The C++ comment: the default rate (0.25) learns on some seeds only; 0.1
    // on every seed tried.
    net.set_learning_rate(to_q(0.1));

    // The recurrent context flows on across epoch and evaluation boundaries.
    for _ in 0..TRAIN_EPOCHS {
        let mut prev = 0u8;
        for &cur in train_bits {
            let input = to_q(f64::from(cur));
            let target = to_q(f64::from(cur ^ prev));
            net.feed_forward(input);
            if !net.calculate_error(target).is_within_zero_tolerance() {
                net.train(target);
            }
            prev = cur;
        }
    }

    // One warm-up step so the context holds eval_bits[0] before scoring.
    net.feed_forward(to_q(f64::from(eval_bits[0])));
    let mut prev = eval_bits[0];
    let mut correct = 0usize;
    let mut scored = 0usize;
    for (i, &cur) in eval_bits.iter().enumerate().skip(1) {
        let target = cur ^ prev;
        net.feed_forward(to_q(f64::from(cur)));
        let p = from_q(net.output());
        if let Some(slot) = preds.get_mut(i - 1) {
            *slot = p;
        }
        if u8::from(p >= 0.5) == target {
            correct += 1;
        }
        scored += 1;
        prev = cur;
    }
    correct as f64 / scored as f64
}

/// Run the example: stdout to `out`, the CSV into `out_dir`.
pub fn run(out_dir: &Path, out: &mut impl Write) -> io::Result<()> {
    let mut bits = GlibcRand::new(SEED);
    let train_bits: [u8; TRAIN_BITS] = std::array::from_fn(|_| (bits.next_i32() & 1) as u8);
    let eval_bits: [u8; EVAL_BITS] = std::array::from_fn(|_| (bits.next_i32() & 1) as u8);
    let clip = Some((Value::ZERO - Value::ONE, Value::ONE)); // GradientClipByValue

    let mut elman_preds = [0.0; PLOT_STEPS];
    let mut mlp_preds = [0.0; PLOT_STEPS];

    writeln!(out, "Training Elman network on temporal XOR (Q16.16)...")?;
    let mut rng = GlibcRand::new(SEED + 1);
    let mut elman = Elman::new(|| random_weight(&mut rng));
    elman.set_gradient_clip(clip).unwrap();
    let elman_acc = train_and_evaluate(&mut elman, &train_bits, &eval_bits, &mut elman_preds);

    writeln!(out, "Training feed-forward MLP on temporal XOR (Q16.16)...")?;
    let mut rng = GlibcRand::new(SEED + 1);
    let mut mlp = Mlp::new(|| random_weight(&mut rng));
    mlp.set_gradient_clip(clip).unwrap();
    let mlp_acc = train_and_evaluate(&mut mlp, &train_bits, &eval_bits, &mut mlp_preds);

    writeln!(out, "Held-out accuracy ({} bits):", EVAL_BITS - 1)?;
    writeln!(out, "  Elman (recurrent) : {}%", fmt_g(elman_acc * 100.0))?;
    writeln!(out, "  MLP   (no memory) : {}%", fmt_g(mlp_acc * 100.0))?;

    let mut csv = BufWriter::new(File::create(out_dir.join("elman_temporal_xor.csv"))?);
    writeln!(csv, "step,input,target,elman,mlp")?;
    // Scored step s is eval bit s + 1 (bit 0 was the warm-up).
    for s in 0..PLOT_STEPS {
        let cur = eval_bits[s + 1];
        let target = cur ^ eval_bits[s];
        writeln!(
            csv,
            "{s},{cur},{target},{},{}",
            fmt_g(elman_preds[s]),
            fmt_g(mlp_preds[s])
        )?;
    }
    csv.flush()?;

    writeln!(out, "Prediction written to elman_temporal_xor.csv")?;
    Ok(())
}
