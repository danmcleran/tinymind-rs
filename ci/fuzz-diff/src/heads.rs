//! The Rust half of `harness/fuzz_heads.cpp`: the same input decoded the
//! same way, through `tinymind::head`, `tinymind::training`,
//! `tinymind::NeuralNetwork` and `tinymind::tree`. The input layout, the
//! contract and the configuration table are described in the C++ file's
//! header; `CONFIGS` below lists the same configurations in the same order.
//!
//! After the part both halves share (whose outputs go into the digest), the
//! Rust half decodes the same bytes again without the C++ contract
//! (`Mode::Wide`): tree features, children, roots and classes anywhere (and
//! `walk_tree` over a prefix of the pool and of the input), leaf values and
//! base scores over the whole `i32` range, prototype classes past the last
//! one, dense-head classes up to `u32::MAX`, any step-decay interval and
//! early-stopping patience, and sampling windows up to `u64::MAX`. The C++
//! reads out of bounds or overflows there; the Rust must never panic, and
//! its `is_valid` must say whether the pool is inside the contract.

use crate::fuzz_harness::Digest;
use crate::reader::{Mode, Reader};
use tinymind::head::{
    DenseHead, Distance, HeadLoss, ManhattanDistance, PrototypeHead, SoftmaxCrossEntropyLoss,
    SoftmaxExp, SquaredErrorLoss, SquaredEuclideanDistance,
};
use tinymind::rand::GlibcRand;
use tinymind::training::{EarlyStopping, Scheduled, ScheduledSampling, StepDecay, WeightDecay};
use tinymind::tree::{QDecisionTree, QGbdt, QTreeNode, walk_tree};
use tinymind::{
    Adam, Dense, NeuralNetwork, Q8_8, Q16_16, Relu, RmsProp, Scalar, Sgd, Sigmoid, Tanh,
};

fn emit_u32(d: &mut Digest, v: u32) {
    d.bytes(&v.to_le_bytes());
}

fn emit_u64(d: &mut Digest, v: u64) {
    d.bytes(&v.to_le_bytes());
}

/// One value type: how a value is read and emitted (C++ `VT`).
trait Val: Scalar {
    /// Q formats ignore `raw`; floats are raw IEEE bits with it, else an
    /// `i32` / 65536.
    fn read(r: &mut Reader, raw: bool) -> Self;
    fn emit(self, d: &mut Digest);
}

/// A Q format built from its raw field.
trait QRaw: Val {
    fn from_raw_i32(raw: i32) -> Self;
}

impl Val for Q16_16 {
    fn read(r: &mut Reader, _raw: bool) -> Self {
        Q16_16::from_raw(r.u32() as i32)
    }
    fn emit(self, d: &mut Digest) {
        emit_u32(d, self.raw() as u32);
    }
}

impl QRaw for Q16_16 {
    fn from_raw_i32(raw: i32) -> Self {
        Q16_16::from_raw(raw)
    }
}

impl Val for Q8_8 {
    fn read(r: &mut Reader, _raw: bool) -> Self {
        Q8_8::from_raw(r.i16())
    }
    fn emit(self, d: &mut Digest) {
        emit_u32(d, i32::from(self.raw()) as u32);
    }
}

impl QRaw for Q8_8 {
    fn from_raw_i32(raw: i32) -> Self {
        Q8_8::from_raw(raw as i16)
    }
}

impl Val for f32 {
    fn read(r: &mut Reader, raw: bool) -> Self {
        let bits = r.u32();
        if raw {
            f32::from_bits(bits)
        } else {
            bits as i32 as f32 / 65536.0
        }
    }
    /// Every NaN as one canonical NaN: which NaN an operation returns is not
    /// part of either language's float semantics.
    fn emit(self, d: &mut Digest) {
        emit_u32(
            d,
            if self.is_nan() {
                0x7FC0_0000
            } else {
                self.to_bits()
            },
        );
    }
}

impl Val for f64 {
    fn read(r: &mut Reader, raw: bool) -> Self {
        if raw {
            f64::from_bits(r.u64())
        } else {
            f64::from(r.u32() as i32) / 65536.0
        }
    }
    fn emit(self, d: &mut Digest) {
        emit_u64(
            d,
            if self.is_nan() {
                0x7FF8_0000_0000_0000
            } else {
                self.to_bits()
            },
        );
    }
}

fn read_values<V: Val, const N: usize>(r: &mut Reader, raw: bool) -> [V; N] {
    core::array::from_fn(|_| V::read(r, raw))
}

fn emit_values<V: Val>(d: &mut Digest, values: &[V]) {
    for &v in values {
        v.emit(d);
    }
}

/// Tree thresholds and inputs, by storage type.
trait Storage: Copy + Into<i32> {
    fn read(r: &mut Reader) -> Self;
}

impl Storage for i8 {
    fn read(r: &mut Reader) -> Self {
        r.i8()
    }
}

impl Storage for u8 {
    fn read(r: &mut Reader) -> Self {
        r.u8()
    }
}

impl Storage for i16 {
    fn read(r: &mut Reader) -> Self {
        r.i16()
    }
}

/// The C++ `readNodes`: inside the contract, a split's feature below `F`
/// and its children inside the pool, and leaf values within `limit`.
fn read_nodes<T: Storage, const N: usize, const F: usize>(
    r: &mut Reader,
    mode: Mode,
    limit: i32,
) -> [QTreeNode<T>; N] {
    core::array::from_fn(|_| {
        let mut feature = r.i16();
        let threshold = T::read(r);
        let mut left = r.i16();
        let mut right = r.i16();
        let mut leaf_value = r.u32() as i32;
        if mode == Mode::Contract {
            leaf_value = leaf_value.clamp(-limit, limit);
            if feature >= 0 {
                feature %= F as i16;
                left = (usize::from(left as u16) % N) as i16;
                right = (usize::from(right as u16) % N) as i16;
            }
        }
        QTreeNode {
            feature,
            threshold,
            left,
            right,
            leaf_value,
        }
    })
}

/// The C++ contract on a pool, spelled out (`qtreePoolIsValid`).
fn pool_inside_contract<T>(nodes: &[QTreeNode<T>], features: usize) -> bool {
    let inside = |i: i16| usize::try_from(i).is_ok_and(|i| i < nodes.len());
    nodes.iter().all(|n| {
        n.feature < 0
            || (usize::from(n.feature as u16) < features && inside(n.left) && inside(n.right))
    })
}

/// A root or class index: inside the table in the contract, any `i16`
/// wide.
fn index(r: &mut Reader, mode: Mode, len: usize) -> i16 {
    match mode {
        Mode::Contract => (usize::from(r.u16()) % len) as i16,
        Mode::Wide => r.i16(),
    }
}

type Config = fn(&mut Reader, Mode, &mut Digest);

fn tree<I: Storage, T: Storage, const N: usize, const F: usize>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let nodes = read_nodes::<T, N, F>(r, mode, i32::MAX);
    let model = QDecisionTree::<T, N, F>::new(&nodes);
    assert_eq!(model.is_valid(), pool_inside_contract(&nodes, F));
    for _ in 0..r.u8() % 8 + 1 {
        let x: [I; F] = core::array::from_fn(|_| I::read(r));
        emit_u32(d, model.predict(&x) as u32);
        let root = index(r, mode, N);
        let bound = usize::from(r.u8());
        emit_u32(d, walk_tree(&nodes, root, &x, bound) as u32);
        if mode == Mode::Wide {
            // A shorter pool and a shorter input than the tree was built
            // for.
            let pool = usize::from(r.u8()) % (N + 1);
            let features = usize::from(r.u8()) % (F + 1);
            walk_tree(&nodes[..pool], root, &x[..features], bound);
        }
    }
}

fn gbdt<
    I: Storage,
    T: Storage,
    const TREES: usize,
    const C: usize,
    const N: usize,
    const F: usize,
>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let limit = i32::MAX / (TREES as i32 + 1);
    let nodes = read_nodes::<T, N, F>(r, mode, limit);
    let roots: [i16; TREES] = core::array::from_fn(|_| index(r, mode, N));
    let classes: [i16; TREES] = core::array::from_fn(|_| index(r, mode, C));
    let has_base = r.u8() & 1 != 0;
    let mut base = [0i32; C];
    if has_base {
        for b in &mut base {
            let v = r.u32() as i32;
            *b = if mode == Mode::Contract {
                v.clamp(-limit, limit)
            } else {
                v
            };
        }
    }
    let model = QGbdt::<T, TREES, C, N, F> {
        nodes: &nodes,
        tree_root: &roots,
        tree_class: &classes,
        base_score: has_base.then_some(&base),
    };
    let roots_inside = roots
        .iter()
        .all(|&t| usize::try_from(t).is_ok_and(|t| t < N));
    let classes_inside = classes
        .iter()
        .all(|&c| usize::try_from(c).is_ok_and(|c| c < C));
    assert_eq!(
        model.is_valid(),
        roots_inside && classes_inside && pool_inside_contract(&nodes, F)
    );
    for _ in 0..r.u8() % 8 + 1 {
        let x: [I; F] = core::array::from_fn(|_| I::read(r));
        for logit in model.scores(&x) {
            emit_u32(d, logit as u32);
        }
        emit_u32(d, model.predict(&x) as u32);
    }
}

fn read_head<V: Val, const IN: usize, const OUT: usize, L>(
    r: &mut Reader,
    raw: bool,
    head: &mut DenseHead<V, IN, OUT, L>,
) {
    let weights: [[V; IN]; OUT] = core::array::from_fn(|_| read_values(r, raw));
    let biases: [V; OUT] = read_values(r, raw);
    head.load_weights(&weights, &biases);
}

fn dense<V: Val + SoftmaxExp, const IN: usize, const OUT: usize, L: HeadLoss<V>>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let raw = r.u8() & 1 != 0;
    let mut head = DenseHead::<V, IN, OUT, L>::new();
    read_head(r, raw, &mut head);
    let mut rate = V::read(r, raw);
    for _ in 0..r.u8() % 24 {
        let kind = r.u8();
        let want_deltas = kind & 0x80 != 0;
        let mut deltas = [V::ZERO; IN];
        match kind % 8 {
            0 => {
                let input: [V; IN] = read_values(r, raw);
                emit_values(d, &head.feed_forward(&input));
                emit_u32(d, head.predict(&input) as u32);
            }
            1 => {
                // Any class: one at or past OUT trains towards all zeros.
                let class = match mode {
                    Mode::Contract => usize::from(r.u8()),
                    Mode::Wide => r.u32() as usize,
                };
                let input: [V; IN] = read_values(r, raw);
                let predicted =
                    head.train_class(&input, class, rate, want_deltas.then_some(&mut deltas));
                emit_u32(d, predicted as u32);
                if want_deltas {
                    emit_values(d, &deltas);
                }
            }
            2 => {
                let input: [V; IN] = read_values(r, raw);
                let targets: [V; OUT] = read_values(r, raw);
                let predicted =
                    head.train(&input, &targets, rate, want_deltas.then_some(&mut deltas));
                emit_u32(d, predicted as u32);
                if want_deltas {
                    emit_values(d, &deltas);
                }
            }
            3 => {
                let input: [V; IN] = read_values(r, raw);
                let targets: [V; OUT] = read_values(r, raw);
                let logits = head.feed_forward(&input);
                let output_deltas = head.output_deltas(&logits, &targets);
                let input_deltas = head.backward(&output_deltas);
                head.update(&output_deltas, &input, rate);
                emit_values(d, &logits);
                emit_values(d, &output_deltas);
                emit_values(d, &input_deltas);
            }
            4 => {
                let logits: [V; OUT] = read_values(r, raw);
                emit_values(d, &SoftmaxCrossEntropyLoss::probabilities(&logits));
            }
            5 => head.clear(),
            6 => read_head(r, raw, &mut head),
            _ => rate = V::read(r, raw),
        }
    }
    for (row, &bias) in head.weights.iter().zip(&head.biases) {
        emit_values(d, row);
        bias.emit(d);
    }
}

fn prototype<V: Val, const IN: usize, const C: usize, D: Distance<V>>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    // A class index: below C in the contract, any byte wide (the Rust
    // ignores a class past the last one).
    let class = |r: &mut Reader| match mode {
        Mode::Contract => usize::from(r.u8()) % C,
        Mode::Wide => usize::from(r.u8()),
    };
    let raw = r.u8() & 1 != 0;
    let mut head = PrototypeHead::<V, IN, C, D>::new();
    for _ in 0..r.u8() % 32 {
        match r.u8() % 7 {
            0 => {
                let c = class(r);
                let input: [V; IN] = read_values(r, raw);
                head.learn(&input, c);
            }
            1 => head.forget(class(r)),
            2 => {
                head.set_maximum_count(r.u16());
                emit_u32(d, u32::from(head.maximum_count()));
            }
            3 => {
                let c = class(r);
                let input: [V; IN] = read_values(r, raw);
                head.set_prototype(c, &input, r.u16());
            }
            4 => {
                let input: [V; IN] = read_values(r, raw);
                emit_u32(d, head.predict(&input) as u32);
                for c in 0..C {
                    if let Some(distance) = head.distance(&input, c) {
                        distance.emit(d);
                    }
                }
                if mode == Mode::Wide {
                    assert!(head.distance(&input, C).is_none());
                    assert!(head.prototype(usize::MAX).is_none());
                }
            }
            5 => head.clear(),
            _ => {
                for c in 0..C {
                    emit_u32(d, u32::from(head.count(c)));
                }
            }
        }
    }
    for c in 0..C {
        if let Some(p) = head.prototype(c) {
            emit_values(d, p);
        }
        emit_u32(d, u32::from(head.count(c)));
    }
    emit_u32(d, u32::from(head.maximum_count()));
}

/// The C++ `schedule<V, INTERVAL, integer, fraction, PATIENCE>`; FACTOR is
/// the factor's raw field. Wide, the interval and patience come from the
/// input.
fn schedule<V: QRaw, const INTERVAL: u32, const FACTOR: i32, const PATIENCE: u32>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let (interval, patience) = match mode {
        Mode::Contract => (INTERVAL, PATIENCE),
        Mode::Wide => (r.u32(), r.u32()),
    };
    let factor = V::from_raw_i32(FACTOR);
    let mut decay = StepDecay::new(interval, factor).unwrap();
    let mut stopper = EarlyStopping::new(patience);
    for _ in 0..r.u8() % 64 {
        match r.u8() % 4 {
            0 => decay.step(V::read(r, false)).emit(d),
            1 => {
                let stop = stopper.should_stop(V::read(r, false));
                emit_u32(d, u32::from(stop));
                emit_u32(d, stopper.patience_counter());
                stopper.best_error().unwrap_or(V::ZERO).emit(d);
            }
            2 => stopper.reset(),
            _ => {
                // C++ initialize(rate): the rate is read and not used.
                V::read(r, false);
                decay = StepDecay::new(interval, factor).unwrap();
            }
        }
    }
}

fn stopping<V: Val, const PATIENCE: u32>(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let raw = r.u8() & 1 != 0;
    let patience = match mode {
        Mode::Contract => PATIENCE,
        Mode::Wide => u32::MAX - PATIENCE,
    };
    let mut stopper = EarlyStopping::new(patience);
    for _ in 0..r.u8() % 64 {
        if r.u8() & 1 == 0 {
            let stop = stopper.should_stop(V::read(r, raw));
            emit_u32(d, u32::from(stop));
            emit_u32(d, stopper.patience_counter());
            stopper.best_error().unwrap_or(V::ZERO).emit(d);
        } else {
            stopper.reset();
        }
    }
}

fn sampling(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let mut rng = GlibcRand::new(r.u32());
    let total = match mode {
        Mode::Contract => r.u32() as usize,
        Mode::Wide => r.u64() as usize,
    };
    let mut sampler = ScheduledSampling::new(total);
    for _ in 0..r.u8() % 64 {
        match r.u8() % 4 {
            0 => {
                let truth = r.u32() as i32;
                let prediction = r.u32() as i32;
                let chosen = sampler.select_input(truth, prediction, || rng.next_i32() as u32);
                emit_u32(d, chosen as u32);
            }
            1 => sampler.step(),
            2 => sampler.reset(),
            _ => {
                sampler.teacher_forcing_ratio().emit(d);
                emit_u64(d, sampler.current_step() as u64);
            }
        }
    }
    emit_u32(d, rng.next_i32() as u32);
}

/// A NeuralNetwork trained with L2 weight decay (lambda, raw) and a
/// step-decay schedule (interval, factor raw) around an optimizer; its
/// initial weights come from the input in the order the network draws
/// them. Every value is inside the C++ contract, so Wide does nothing.
macro_rules! mlp {
    ($name:ident, $v:ty, $in:expr, $out:expr, $layers:ty, [$($idx:tt),+], $opt:expr, $lambda:expr, $interval:expr, $factor:expr) => {
        fn $name(r: &mut Reader, mode: Mode, d: &mut Digest) {
            if mode == Mode::Wide {
                return;
            }
            let optimizer = Scheduled::new(
                WeightDecay::new($opt, <$v>::from_raw_i32($lambda)).unwrap(),
                StepDecay::new($interval, <$v>::from_raw_i32($factor)).unwrap(),
            );
            let mut nn = NeuralNetwork::<$layers, _>::with_optimizer(
                || <$v as Val>::read(r, false),
                optimizer,
            );
            // This crate refuses a rate below 0: its size, and 0 for the lowest value.
            let rate = <$v as Val>::read(r, false).raw().checked_abs().unwrap_or(0);
            nn.set_learning_rate(<$v>::from_raw(rate)).unwrap();
            for _ in 0..r.u8() % 6 + 1 {
                let x: [$v; $in] = read_values(r, false);
                let t: [$v; $out] = read_values(r, false);
                nn.feed_forward(&x);
                nn.calculate_error(&t).emit(d);
                nn.train(&t);
                emit_values(d, &nn.learned_values());
                nn.learning_rate().emit(d);
                let layers = nn.layers();
                $(
                    for row in layers.$idx.weights() {
                        emit_values(d, &row);
                    }
                    emit_values(d, &layers.$idx.bias_weights());
                )+
            }
        }
    };
}

type Xor16 = (
    Dense<Q16_16, Tanh, 2, 4>,
    Dense<Q16_16, Tanh, 4, 4>,
    Dense<Q16_16, Sigmoid, 4, 1>,
);
type Deep8 = (
    Dense<Q8_8, Relu, 4, 8>,
    Dense<Q8_8, Relu, 8, 6>,
    Dense<Q8_8, Sigmoid, 6, 3>,
);
type One16 = (Dense<Q16_16, Tanh, 2, 4>, Dense<Q16_16, Sigmoid, 4, 1>);

/// tinymind (C++)'s `AdamOptimizer<Q16, 0, 58982, 0, 65470, 0, 16>`.
fn adam16() -> Adam<Q16_16> {
    Adam::new(
        Q16_16::from_raw(58982),
        Q16_16::from_raw(65470),
        Q16_16::from_raw(16),
    )
    .unwrap()
}

// L2WeightDecay<Q8>'s default lambda is 1/1000 of one, raw 1.
mlp!(
    mlp_xor16_sgd,
    Q16_16,
    2,
    1,
    Xor16,
    [0, 1, 2],
    Sgd,
    655,
    3,
    52429
);
mlp!(mlp_deep8_sgd, Q8_8, 4, 3, Deep8, [0, 1, 2], Sgd, 1, 2, 192);
mlp!(
    mlp_one16_adam,
    Q16_16,
    2,
    1,
    One16,
    [0, 1],
    adam16(),
    1311,
    1,
    62259
);
mlp!(
    mlp_xor16_rmsprop,
    Q16_16,
    2,
    1,
    Xor16,
    [0, 1, 2],
    RmsProp::new(Q16_16::from_raw(58982), Q16_16::from_raw(16)).unwrap(),
    655,
    4,
    52429
);

#[rustfmt::skip]
const CONFIGS: &[Config] = &[
    //     I   T  N  F
    tree::<i8, i8, 7, 3>,
    tree::<u8, u8, 15, 4>,
    tree::<i16, i16, 31, 8>,
    //     I    T  TREES C  N  F
    gbdt::<i8, i8, 4, 3, 15, 4>,
    gbdt::<u8, u8, 6, 1, 21, 5>,
    gbdt::<i16, i16, 10, 5, 40, 8>,
    gbdt::<i16, i8, 3, 2, 9, 2>,
    //      V   IN OUT Loss
    dense::<Q16_16, 4, 3, SoftmaxCrossEntropyLoss>,
    dense::<Q16_16, 3, 2, SquaredErrorLoss>,
    dense::<Q16_16, 1, 1, SoftmaxCrossEntropyLoss>,
    dense::<Q8_8, 4, 3, SoftmaxCrossEntropyLoss>,
    dense::<Q8_8, 5, 4, SquaredErrorLoss>,
    dense::<f64, 4, 3, SoftmaxCrossEntropyLoss>,
    dense::<f32, 3, 5, SoftmaxCrossEntropyLoss>,
    dense::<f64, 2, 2, SquaredErrorLoss>,
    dense::<f32, 6, 3, SquaredErrorLoss>,
    //          V   IN C Distance
    prototype::<Q16_16, 3, 4, SquaredEuclideanDistance>,
    prototype::<Q16_16, 4, 3, ManhattanDistance>,
    prototype::<Q8_8, 3, 3, SquaredEuclideanDistance>,
    prototype::<Q8_8, 2, 5, ManhattanDistance>,
    prototype::<f64, 3, 3, SquaredEuclideanDistance>,
    prototype::<f32, 4, 2, ManhattanDistance>,
    //         V   INTERVAL FACTOR (raw) PATIENCE
    schedule::<Q16_16, 3, 52429, 3>,
    schedule::<Q8_8, 2, 192, 0>,
    schedule::<Q16_16, 0, 6554, 5>,
    schedule::<Q16_16, 1, 58982, 1>,
    schedule::<Q8_8, 1000, 230, 100>,
    //         V  PATIENCE
    stopping::<f32, 2>,
    stopping::<f64, 0>,
    sampling,
    mlp_xor16_sgd,
    mlp_deep8_sgd,
    mlp_one16_adam,
    mlp_xor16_rmsprop,
];

/// `fuzz_heads.cpp`'s digest of `data`.
pub fn input(data: &[u8]) -> u64 {
    let mut d = Digest::new();
    let [selector, rest @ ..] = data else {
        return d.0;
    };
    let config = usize::from(*selector) % CONFIGS.len();
    d.bytes(&(CONFIGS.len() as u32).to_le_bytes());
    d.bytes(&(config as u32).to_le_bytes());
    CONFIGS[config](&mut Reader::new(rest), Mode::Contract, &mut d);

    // Outside the digest: the same bytes without the C++ contract. Only a
    // panic can fail it.
    CONFIGS[config](&mut Reader::new(rest), Mode::Wide, &mut Digest::new());
    d.0
}
