// Port of tinymind (C++)'s examples/int8_on_device_training/
// int8_on_device_training.cpp: on-device training of the int8 digits CNN
// after its input domain shifts. See examples/int8_on_device_training.rs.
//
// The model is examples/onnx_digits_int8's, generated with trainable= once
// per method (tools/import_onnx/example_training.py, as the C++ example's
// generate.py): with f32 deltas (`*_model.rs`) and with q12.20 ones
// (`*_q_model.rs`). Every draw uses std::mt19937's raw output, `rng() % n`,
// as the C++ does (its distributions are not portable), and every float
// expression keeps the C++ expression's order.

#![allow(clippy::too_many_arguments)]

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::QValueRoundUp;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::{fmt_fixed, fmt_g};

#[path = "std_random.rs"]
#[allow(dead_code)]
mod std_random;
use std_random::Mt19937;

#[path = "on_device_training_all_bias_head_model.rs"]
mod all_bias_head;
#[path = "on_device_training_all_bias_head_q_model.rs"]
mod all_bias_head_q;
#[path = "on_device_training_bias_model.rs"]
mod bias;
#[path = "on_device_training_bias_head_model.rs"]
mod bias_head;
#[path = "on_device_training_bias_head_q_model.rs"]
mod bias_head_q;
#[path = "on_device_training_bias_q_model.rs"]
mod bias_q;
#[path = "on_device_training_head_model.rs"]
mod head;
#[path = "on_device_training_head_q_model.rs"]
mod head_q;
#[path = "on_device_training_last_two_model.rs"]
mod last_two;
#[path = "on_device_training_last_two_q_model.rs"]
mod last_two_q;
#[path = "on_device_training_sparse_model.rs"]
mod sparse;
#[path = "on_device_training_sparse_q_model.rs"]
mod sparse_q;

const PIXELS: usize = 64;
const CLASSES: usize = 10;
/// The training file's first POOL_SIZE digits are where shots come from;
/// the rest are the validation split the learning rates are chosen on.
const POOL_SIZE: usize = 3000;
const EPOCHS: usize = 20;
const SHOTS: [usize; 4] = [1, 2, 5, 10];
const SEEDS: u32 = 10;
const VALIDATION_SEEDS: u32 = 10;
const RATES: [f32; 5] = [0.003, 0.01, 0.03, 0.1, 0.3];

/// The new sensor: a [1 2 1] x [1 2 1] / 16 blur, the black level lifted to
/// BLACK of full scale and the gain cut to GAIN, and in the second scenario
/// the image moved one pixel down and right as well.
const BLACK: f32 = 0.15;
const GAIN: f32 = 0.7;
const SCENARIOS: usize = 2;
const SCENARIO_NAMES: [&str; SCENARIOS] = ["photometric", "moved"];

/// One 8 x 8 digit as the models take it (NHWC, one channel).
type Image = head::Input;
type Logits = head::Output;

struct Digit {
    original: Image,
    shifted: [Image; SCENARIOS],
    label: usize,
}

fn quantize(x: f32) -> i8 {
    let q = (x / head::INPUT_SCALE).round() + f32::from(head::INPUT_ZERO_POINT);
    // The C++'s two-sided ternary; q is never NaN.
    q.clamp(-128.0, 127.0) as i8
}

fn shift(input: &[f32; PIXELS], move_by: usize) -> [f32; PIXELS] {
    const TAP: [f32; 3] = [0.25, 0.5, 0.25];
    let mut blurred = [0.0f32; PIXELS];
    for r in 0..8i32 {
        for c in 0..8i32 {
            let mut sum = 0.0f32;
            for dr in -1..=1i32 {
                for dc in -1..=1i32 {
                    let (rr, cc) = (r + dr, c + dc);
                    if (0..8).contains(&rr) && (0..8).contains(&cc) {
                        sum += TAP[(dr + 1) as usize]
                            * TAP[(dc + 1) as usize]
                            * input[(rr * 8 + cc) as usize];
                    }
                }
            }
            blurred[(r * 8 + c) as usize] = sum;
        }
    }
    let mut out = [0.0f32; PIXELS];
    for r in 0..8 {
        for c in 0..8 {
            let moved = if r >= move_by && c >= move_by {
                blurred[(r - move_by) * 8 + (c - move_by)]
            } else {
                0.0
            };
            out[r * 8 + c] = BLACK + GAIN * moved;
        }
    }
    out
}

fn image(pixels: &[f32; PIXELS]) -> Image {
    let mut img: Image = [[[0; 1]; 8]; 8];
    for (p, &x) in pixels.iter().enumerate() {
        img[p / 8][p % 8][0] = quantize(x);
    }
    img
}

fn load(path: &Path) -> io::Result<Vec<Digit>> {
    let text = fs::read_to_string(path)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot open {}: {e}", path.display())))?;
    let bad = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: bad row", path.display()),
        )
    };
    let mut digits = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let fields: Vec<i32> = line
            .split(',')
            .map(|f| f.trim().parse::<i32>())
            .collect::<Result<_, _>>()
            .map_err(|_| bad())?;
        if fields.len() != PIXELS + 1 {
            return Err(bad());
        }
        let mut x = [0.0f32; PIXELS];
        for (p, &v) in fields[..PIXELS].iter().enumerate() {
            x[p] = v as f32 / 16.0;
        }
        let shifted = [image(&shift(&x, 0)), image(&shift(&x, 1))];
        digits.push(Digit {
            original: image(&x),
            shifted,
            label: fields[PIXELS] as usize,
        });
    }
    if digits.is_empty() {
        return Err(bad());
    }
    Ok(digits)
}

/// tinymind (C++)'s `floatToQValue` (qbridge.hpp) for Q12.20: x * 2^20,
/// rounded half away from zero in float arithmetic, clamped to the format.
fn float_to_q12_20(x: f32) -> QValueRoundUp<i32, 20> {
    let scaled = x * (1u64 << 20) as f32;
    let raw = if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    };
    QValueRoundUp::<i32, 20>::from_raw(raw)
}

/// The largest arena and delta scratch any model takes.
const ARENA_CAPACITY: usize = 2048;
const DELTA_CAPACITY: usize = 2048;

/// One method's generated model behind one interface, with f32 deltas or
/// q12.20 ones.
trait Method {
    type Params;
    type Value: Copy + Default;
    const NAME: &'static str;
    const DELTA_SIZE: usize;
    const TRAINABLE_BYTES: usize;
    const ARENA_BYTES: usize;
    fn init() -> Self::Params;
    fn forward(params: &Self::Params, input: &Image, arena: &mut [i8; ARENA_CAPACITY]) -> Logits;
    fn backward(
        params: &mut Self::Params,
        input: &Image,
        output: &Logits,
        arena: &[i8; ARENA_CAPACITY],
        deltas: &mut [Self::Value; DELTA_CAPACITY],
        rate: f32,
    );
    fn value(v: f32) -> Self::Value;
}

macro_rules! method {
    ($ty:ident, $m:ident, $name:literal, $value:expr) => {
        struct $ty;
        impl Method for $ty {
            type Params = $m::Trainable;
            type Value = $m::TrainValue;
            const NAME: &'static str = $name;
            const DELTA_SIZE: usize = $m::DELTA_SIZE;
            const TRAINABLE_BYTES: usize = $m::TRAINABLE_BYTES;
            const ARENA_BYTES: usize = $m::ARENA_BYTES;
            fn init() -> Self::Params {
                $m::Trainable::new()
            }
            fn forward(
                params: &Self::Params,
                input: &Image,
                arena: &mut [i8; ARENA_CAPACITY],
            ) -> Logits {
                $m::forward(
                    params,
                    input,
                    arena
                        .first_chunk_mut()
                        .expect("the arena holds every model's"),
                )
            }
            fn backward(
                params: &mut Self::Params,
                input: &Image,
                output: &Logits,
                arena: &[i8; ARENA_CAPACITY],
                deltas: &mut [Self::Value; DELTA_CAPACITY],
                rate: f32,
            ) {
                $m::backward(
                    params,
                    input,
                    output,
                    arena.first_chunk().expect("the arena holds every model's"),
                    deltas
                        .first_chunk_mut()
                        .expect("the scratch holds every model's deltas"),
                    Self::value(rate),
                );
            }
            fn value(v: f32) -> Self::Value {
                $value(v)
            }
        }
    };
}

fn as_f32(v: f32) -> f32 {
    v
}

method!(MethodHead, head, "head", as_f32);
method!(MethodBias, bias, "bias", as_f32);
method!(MethodBiasHead, bias_head, "bias_head", as_f32);
method!(MethodSparse, sparse, "sparse", as_f32);
method!(MethodLastTwo, last_two, "last_two", as_f32);
method!(MethodAllBiasHead, all_bias_head, "all_bias_head", as_f32);
method!(MethodHeadQ, head_q, "head", float_to_q12_20);
method!(MethodBiasQ, bias_q, "bias", float_to_q12_20);
method!(MethodBiasHeadQ, bias_head_q, "bias_head", float_to_q12_20);
method!(MethodSparseQ, sparse_q, "sparse", float_to_q12_20);
method!(MethodLastTwoQ, last_two_q, "last_two", float_to_q12_20);
method!(
    MethodAllBiasHeadQ,
    all_bias_head_q,
    "all_bias_head",
    float_to_q12_20
);

fn argmax(logits: &Logits) -> usize {
    let mut best = 0;
    for c in 1..CLASSES {
        if logits[c] > logits[best] {
            best = c;
        }
    }
    best
}

/// -dL/dz of softmax cross-entropy on the dequantized logits.
fn cross_entropy_deltas(logits: &Logits, label: usize) -> [f32; CLASSES] {
    let mut z = [0.0f32; CLASSES];
    let mut largest = -1e30f32;
    for c in 0..CLASSES {
        z[c] =
            head::OUTPUT_SCALE * (i32::from(logits[c]) - i32::from(head::OUTPUT_ZERO_POINT)) as f32;
        largest = if z[c] > largest { z[c] } else { largest };
    }
    let mut sum = 0.0f32;
    for v in z.iter_mut() {
        *v = (*v - largest).exp();
        sum += *v;
    }
    let mut d = [0.0f32; CLASSES];
    for c in 0..CLASSES {
        d[c] = (if c == label { 1.0f32 } else { 0.0 }) - z[c] / sum;
    }
    d
}

/// A portable draw: std::mt19937's raw output is fixed by the standard, its
/// distributions are not.
fn draw(rng: &mut Mt19937, n: usize) -> usize {
    (rng.next_u32() % n as u32) as usize
}

/// The data and the scratch every run shares.
pub struct Experiment {
    train: Vec<Digit>,
    test: Vec<Digit>,
    arena: Box<[i8; ARENA_CAPACITY]>,
}

impl Experiment {
    fn pick_shots(&self, shots: usize, seed: u32) -> Vec<usize> {
        let mut rng = Mt19937::new(1000 * seed + shots as u32);
        let mut by_class: Vec<Vec<usize>> = vec![Vec::new(); CLASSES];
        for (i, d) in self.train[..POOL_SIZE].iter().enumerate() {
            by_class[d.label].push(i);
        }
        let mut picked = Vec::new();
        for pool in by_class.iter_mut() {
            for k in 0..shots {
                let j = k + draw(&mut rng, pool.len() - k);
                pool.swap(k, j);
                picked.push(pool[k]);
            }
        }
        picked
    }

    /// Accuracy on set[first..end], on the shifted digits of `scenario` or
    /// (None) the original ones.
    fn accuracy<M: Method>(
        &mut self,
        params: &M::Params,
        test: bool,
        first: usize,
        end: usize,
        scenario: Option<usize>,
    ) -> f64 {
        let set = if test { &self.test } else { &self.train };
        let mut correct = 0usize;
        for d in &set[first..end] {
            let input = scenario.map_or(&d.original, |s| &d.shifted[s]);
            let logits = M::forward(params, input, &mut self.arena);
            correct += usize::from(argmax(&logits) == d.label);
        }
        correct as f64 / (end - first) as f64
    }

    fn adapt<M: Method>(
        &mut self,
        params: &mut M::Params,
        shots: &[usize],
        rate: f32,
        seed: u32,
        scenario: usize,
    ) {
        let mut rng = Mt19937::new(77 + seed);
        let mut order = shots.to_vec();
        let mut deltas = Box::new([M::Value::default(); DELTA_CAPACITY]);
        for _ in 0..EPOCHS {
            for k in (2..=order.len()).rev() {
                let j = draw(&mut rng, k);
                order.swap(k - 1, j);
            }
            for &s in &order {
                let d = &self.train[s];
                let logits = M::forward(params, &d.shifted[scenario], &mut self.arena);
                let float_deltas = cross_entropy_deltas(&logits, d.label);
                for (t, &f) in deltas.iter_mut().zip(&float_deltas) {
                    *t = M::value(f);
                }
                M::backward(
                    params,
                    &d.shifted[scenario],
                    &logits,
                    &self.arena,
                    &mut deltas,
                    rate,
                );
            }
        }
    }

    /// The rate whose worst validation draw is best: a device has no one to
    /// restart a run whose ReLUs all died, so a rate that usually wins but
    /// sometimes diverges loses to one that never does.
    fn choose_rate<M: Method>(&mut self, shots: usize, scenario: usize) -> f32 {
        let mut best = RATES[0];
        let mut best_worst = -1.0f64;
        for rate in RATES {
            let mut worst = 1.0f64;
            for seed in 1..=VALIDATION_SEEDS {
                let mut params = M::init();
                let picked = self.pick_shots(shots, 100 + seed);
                self.adapt::<M>(&mut params, &picked, rate, 100 + seed, scenario);
                let end = self.train.len();
                let a = self.accuracy::<M>(&params, false, POOL_SIZE, end, Some(scenario));
                worst = if a < worst { a } else { worst };
            }
            if worst > best_worst {
                best_worst = worst;
                best = rate;
            }
        }
        best
    }

    /// MQ, the same method with q12.20 deltas, adapts on the same shots at
    /// the rate chosen for M.
    fn run<M: Method, MQ: Method>(
        &mut self,
        results: &mut impl Write,
        summary: &mut impl Write,
        out: &mut impl Write,
    ) -> io::Result<()> {
        for (scenario, scenario_name) in SCENARIO_NAMES.iter().enumerate() {
            for shots in SHOTS {
                let rate = self.choose_rate::<M>(shots, scenario);
                let (mut shifted, mut original) = (Stats::default(), Stats::default());
                let (mut fixed_shifted, mut fixed_original) = (Stats::default(), Stats::default());
                for seed in 1..=SEEDS {
                    let ([a, b, fa, fb], row) = self.seed_row::<M, MQ>(scenario, shots, seed, rate);
                    shifted.add(a);
                    original.add(b);
                    fixed_shifted.add(fa);
                    fixed_original.add(fb);
                    writeln!(results, "{row}")?;
                }
                writeln!(
                    summary,
                    "{scenario_name},{},{shots},{},{},{},{},{},{},{},{},{}",
                    M::NAME,
                    fmt_g(f64::from(rate)),
                    fmt_fixed(shifted.mean(), 6),
                    fmt_fixed(shifted.sd(), 6),
                    fmt_fixed(original.mean(), 6),
                    fmt_fixed(original.sd(), 6),
                    fmt_fixed(fixed_shifted.mean(), 6),
                    fmt_fixed(fixed_shifted.sd(), 6),
                    fmt_fixed(fixed_original.mean(), 6),
                    fmt_fixed(fixed_original.sd(), 6)
                )?;
                writeln!(
                    out,
                    "{:<11} {:<10} {:>2} shots  rate {:<6} shifted {} +- {}   original {} +- {}   q12.20: {} / {}",
                    scenario_name,
                    M::NAME,
                    shots,
                    fmt_g(f64::from(rate)),
                    fmt_fixed(shifted.mean(), 4),
                    fmt_fixed(shifted.sd(), 4),
                    fmt_fixed(original.mean(), 4),
                    fmt_fixed(original.sd(), 4),
                    fmt_fixed(fixed_shifted.mean(), 4),
                    fmt_fixed(fixed_original.mean(), 4)
                )?;
            }
        }
        Ok(())
    }

    /// One seed of one run: M and MQ adapt on the same shots at `rate`; the
    /// four accuracies and the results CSV row.
    fn seed_row<M: Method, MQ: Method>(
        &mut self,
        scenario: usize,
        shots: usize,
        seed: u32,
        rate: f32,
    ) -> ([f64; 4], String) {
        let n = self.test.len();
        let mut params = M::init();
        let picked = self.pick_shots(shots, seed);
        self.adapt::<M>(&mut params, &picked, rate, seed, scenario);
        let a = self.accuracy::<M>(&params, true, 0, n, Some(scenario));
        let b = self.accuracy::<M>(&params, true, 0, n, None);
        let mut fixed = MQ::init();
        let picked = self.pick_shots(shots, seed);
        self.adapt::<MQ>(&mut fixed, &picked, rate, seed, scenario);
        let fa = self.accuracy::<MQ>(&fixed, true, 0, n, Some(scenario));
        let fb = self.accuracy::<MQ>(&fixed, true, 0, n, None);
        let row = format!(
            "{},{},{shots},{seed},{},{},{},{},{}",
            SCENARIO_NAMES[scenario],
            M::NAME,
            fmt_g(f64::from(rate)),
            fmt_fixed(a, 6),
            fmt_fixed(b, 6),
            fmt_fixed(fa, 6),
            fmt_fixed(fb, 6)
        );
        ([a, b, fa, fb], row)
    }

    /// The results CSV row of one seed of `method` (with its q12.20 twin) at
    /// `rate`, or None for an unknown method: what the experiment writes for
    /// that seed once it has chosen `rate`. (tests/on_device_training_golden.rs
    /// checks rows with it; the example writes them through `seed_row`.)
    #[allow(dead_code)]
    pub fn results_row(
        &mut self,
        method: &str,
        scenario: usize,
        shots: usize,
        seed: u32,
        rate: f32,
    ) -> Option<String> {
        Some(match method {
            "head" => {
                self.seed_row::<MethodHead, MethodHeadQ>(scenario, shots, seed, rate)
                    .1
            }
            "bias" => {
                self.seed_row::<MethodBias, MethodBiasQ>(scenario, shots, seed, rate)
                    .1
            }
            "bias_head" => {
                self.seed_row::<MethodBiasHead, MethodBiasHeadQ>(scenario, shots, seed, rate)
                    .1
            }
            "sparse" => {
                self.seed_row::<MethodSparse, MethodSparseQ>(scenario, shots, seed, rate)
                    .1
            }
            "last_two" => {
                self.seed_row::<MethodLastTwo, MethodLastTwoQ>(scenario, shots, seed, rate)
                    .1
            }
            "all_bias_head" => {
                self.seed_row::<MethodAllBiasHead, MethodAllBiasHeadQ>(scenario, shots, seed, rate)
                    .1
            }
            _ => return None,
        })
    }

    /// The shipped model's accuracies: stdout's first line, and the summary
    /// CSV's rows for method `none`.
    pub fn shipped(&mut self) -> (String, Vec<String>) {
        let shipped = MethodHead::init();
        let n = self.test.len();
        let original_before = self.accuracy::<MethodHead>(&shipped, true, 0, n, None);
        let mut line = format!(
            "{n} test digits; shipped model: original {}",
            fmt_fixed(original_before, 4)
        );
        let mut rows = Vec::new();
        for (scenario, scenario_name) in SCENARIO_NAMES.iter().enumerate() {
            let before = self.accuracy::<MethodHead>(&shipped, true, 0, n, Some(scenario));
            line += &format!(", {scenario_name} {}", fmt_fixed(before, 4));
            for shots in SHOTS {
                rows.push(format!(
                    "{scenario_name},none,{shots},0,{},0,{},0,{},0,{},0",
                    fmt_fixed(before, 6),
                    fmt_fixed(original_before, 6),
                    fmt_fixed(before, 6),
                    fmt_fixed(original_before, 6)
                ));
            }
        }
        (line, rows)
    }
}

fn memory_row<M: Method, MQ: Method>() -> String {
    format!(
        "{},{},{},{},{}",
        M::NAME,
        M::TRAINABLE_BYTES,
        M::DELTA_SIZE * std::mem::size_of::<f32>(),
        MQ::DELTA_SIZE * std::mem::size_of::<MQ::Value>(),
        M::ARENA_BYTES
    )
}

/// The memory CSV: each method's trained bytes, delta scratch in bytes (f32
/// and q12.20) and arena.
pub fn memory_csv() -> String {
    [
        "method,trainable_bytes,delta_bytes,fixed_delta_bytes,arena_bytes".to_string(),
        memory_row::<MethodHead, MethodHeadQ>(),
        memory_row::<MethodBias, MethodBiasQ>(),
        memory_row::<MethodBiasHead, MethodBiasHeadQ>(),
        memory_row::<MethodSparse, MethodSparseQ>(),
        memory_row::<MethodLastTwo, MethodLastTwoQ>(),
        memory_row::<MethodAllBiasHead, MethodAllBiasHeadQ>(),
    ]
    .iter()
    .map(|r| r.clone() + "\n")
    .collect()
}

/// Load the training and test sets (the UCI optical digits files).
pub fn load_experiment(train_set: &Path, test_set: &Path) -> io::Result<Experiment> {
    let train = load(train_set)?;
    let test = load(test_set)?;
    if train.len() <= POOL_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the training set is too small",
        ));
    }
    Ok(Experiment {
        train,
        test,
        arena: Box::new([0; ARENA_CAPACITY]),
    })
}

#[derive(Default)]
struct Stats {
    sum: f64,
    squares: f64,
    count: u32,
}

impl Stats {
    fn add(&mut self, v: f64) {
        self.sum += v;
        self.squares += v * v;
        self.count += 1;
    }

    fn mean(&self) -> f64 {
        self.sum / f64::from(self.count)
    }

    fn sd(&self) -> f64 {
        let m = self.mean();
        let n = f64::from(self.count);
        let var = self.squares / n - m * m;
        (if var > 0.0 { var * n / (n - 1.0) } else { 0.0 }).sqrt()
    }
}

/// The whole experiment: the three CSVs into `out_dir`, the summary lines to
/// `out`.
pub fn run(
    out_dir: &Path,
    train_set: &Path,
    test_set: &Path,
    out: &mut impl Write,
) -> io::Result<()> {
    let mut ex = load_experiment(train_set, test_set)?;
    fs::write(
        out_dir.join("int8_on_device_training_memory.csv"),
        memory_csv(),
    )?;
    let mut results = BufWriter::new(File::create(out_dir.join("int8_on_device_training.csv"))?);
    let mut summary = BufWriter::new(File::create(
        out_dir.join("int8_on_device_training_summary.csv"),
    )?);
    writeln!(
        results,
        "scenario,method,shots,seed,rate,shifted_accuracy,original_accuracy,fixed_shifted_accuracy,fixed_original_accuracy"
    )?;
    writeln!(
        summary,
        "scenario,method,shots,rate,shifted_mean,shifted_sd,original_mean,original_sd,fixed_shifted_mean,\
         fixed_shifted_sd,fixed_original_mean,fixed_original_sd"
    )?;
    let (line, rows) = ex.shipped();
    writeln!(out, "{line}")?;
    for row in rows {
        writeln!(summary, "{row}")?;
    }

    ex.run::<MethodHead, MethodHeadQ>(&mut results, &mut summary, out)?;
    ex.run::<MethodBias, MethodBiasQ>(&mut results, &mut summary, out)?;
    ex.run::<MethodBiasHead, MethodBiasHeadQ>(&mut results, &mut summary, out)?;
    ex.run::<MethodSparse, MethodSparseQ>(&mut results, &mut summary, out)?;
    ex.run::<MethodLastTwo, MethodLastTwoQ>(&mut results, &mut summary, out)?;
    ex.run::<MethodAllBiasHead, MethodAllBiasHeadQ>(&mut results, &mut summary, out)?;
    results.flush()?;
    summary.flush()
}
