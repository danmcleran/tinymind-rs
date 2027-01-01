// The recurrent training sweep for the networks other than the LSTM, shared
// by tests/rnn_sweep.rs (on the host, against tinymind (C++)'s output) and
// bench/src/sweeps.rs (on Cortex-M, against the same golden). no_std and
// allocation-free. scripts/cpp/rnn_sweep.cpp is the C++ side.

use core::fmt::Write;

use tinymind::optimizer::Optimizer;
use tinymind::rand::GlibcRand;
use tinymind::recurrent::{ElmanNetwork, GruNetwork, InferenceElman};
use tinymind::training::{Scheduled, StepDecay, WeightDecay};
use tinymind::{
    Activation, Adam, Linear, Q8_8, Q16_16, QValueRoundUp, Relu, Scalar, Sgd, Sigmoid, Tanh,
};

type Q16r = QValueRoundUp<i32, 16>;
type Q8r = QValueRoundUp<i16, 8>;

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
}

fn absorb(hash: &mut u32, raw: i32) {
    for byte in raw.to_le_bytes() {
        *hash ^= u32::from(byte);
        *hash = hash.wrapping_mul(0x0100_0193);
    }
}

trait Raw: Scalar {
    const ONE_RAW: i32;
    fn from_raw_i32(r: i32) -> Self;
    fn to_raw_i32(self) -> i32;
    /// C++ `ZeroToleranceCalculator`.
    fn within_zero_tolerance(self) -> bool;
}

macro_rules! impl_raw {
    ($t:ty, $s:ty, $frac:expr) => {
        impl Raw for $t {
            const ONE_RAW: i32 = 1 << $frac;
            fn from_raw_i32(r: i32) -> Self {
                <$t>::from_raw(r as $s)
            }
            fn to_raw_i32(self) -> i32 {
                i32::from(self.raw())
            }
            fn within_zero_tolerance(self) -> bool {
                self.is_within_zero_tolerance()
            }
        }
    };
}

impl_raw!(Q16_16, i32, 16);
impl_raw!(Q8_8, i16, 8);
impl_raw!(Q16r, i32, 16);
impl_raw!(Q8r, i16, 8);

/// What the sweep needs from a network.
trait Net<V: Raw, const IN: usize, const OUT: usize> {
    fn reset_state(&mut self);
    fn feed_forward(&mut self, inputs: &[V; IN]);
    fn calculate_error(&self, targets: &[V; OUT]) -> V;
    fn train(&mut self, targets: &[V; OUT]);
    fn learned_values(&self) -> [V; OUT];
    fn set_learning_rate(&mut self, rate: V);
    fn set_gradient_clip(&mut self, range: Option<(V, V)>);
    /// Every weight in the C++ order: input -> hidden (by input, then
    /// connection), the input bias, recurrent -> hidden, hidden -> output,
    /// the hidden bias.
    fn absorb_weights(&self, hash: &mut u32);
}

macro_rules! impl_net {
    ($net:ident, [$($h:ident)?], $($gated:ident)?) => {
        impl<V, $($h,)? O, const IN: usize, const HID: usize, const OUT: usize, Opt> Net<V, IN, OUT>
            for $net<V, $($h,)? O, IN, HID, OUT, Opt>
        where
            V: Raw,
            $($h: Activation<V>,)?
            O: Activation<V>,
            Sigmoid: Activation<V>,
            Tanh: Activation<V>,
            Opt: Optimizer<V>,
        {
            fn reset_state(&mut self) {
                $net::reset_state(self);
            }
            fn feed_forward(&mut self, inputs: &[V; IN]) {
                $net::feed_forward(self, inputs);
            }
            fn calculate_error(&self, targets: &[V; OUT]) -> V {
                $net::calculate_error(self, targets)
            }
            fn train(&mut self, targets: &[V; OUT]) {
                $net::train(self, targets);
            }
            fn learned_values(&self) -> [V; OUT] {
                $net::learned_values(self)
            }
            fn set_learning_rate(&mut self, rate: V) {
                $net::set_learning_rate(self, rate).unwrap();
            }
            fn set_gradient_clip(&mut self, range: Option<(V, V)>) {
                $net::set_gradient_clip(self, range).unwrap();
            }
            fn absorb_weights(&self, hash: &mut u32) {
                let weights = self
                    .input_weights()
                    .into_iter()
                    .flatten()
                    $(.$gated())?
                    .chain(self.input_bias_weights().into_iter()$(.$gated())?)
                    .chain(self.recurrent_weights().into_iter().flatten()$(.$gated())?)
                    .chain(self.hidden_weights().into_iter().flatten())
                    .chain(self.hidden_bias_weights());
                for w in weights {
                    absorb(hash, w.to_raw_i32());
                }
            }
        }
    };
}

impl_net!(ElmanNetwork, [H],);
impl_net!(GruNetwork, [], flatten);

/// The C++ `QuarterWeights`: `(rand() % (2 * quarter + 1)) - quarter` in int.
fn quarter_weight<V: Raw>(rng: &mut GlibcRand) -> V {
    let quarter = V::ONE_RAW / 4;
    V::from_raw_i32(rng.next_i32() % (2 * quarter + 1) - quarter)
}

fn sample<V: Raw, const IN: usize, const OUT: usize>(
    lcg: &mut Lcg,
    previous: &mut i32,
    target_scale: i32,
) -> ([V; IN], [V; OUT]) {
    let one = V::ONE_RAW;
    let mut v = [0i32; IN];
    for x in &mut v {
        *x = ((lcg.next() >> 8) % (2 * one) as u32) as i32 - one;
    }
    let t = core::array::from_fn(|o| {
        let bit = match o {
            0 => *previous > 0,
            1 => (*previous > 0) != (v[0] > 0),
            _ => v[o % IN] > *previous,
        };
        V::from_raw_i32(i32::from(bit) * one * target_scale)
    });
    *previous = v[0];
    (v.map(V::from_raw_i32), t)
}

/// One run: `make` builds the network from the weight generator.
#[allow(clippy::too_many_arguments)]
fn run<V: Raw, N: Net<V, IN, OUT>, const IN: usize, const OUT: usize>(
    out: &mut impl Write,
    kind: &str,
    name: &str,
    seed: u32,
    steps: i32,
    lr_raw: i32,
    target_scale: i32,
    clip: Option<(V, V)>,
    make: impl FnOnce(&mut dyn FnMut() -> V) -> N,
) {
    let mut rng = GlibcRand::new(seed);
    let mut nn = make(&mut || quarter_weight(&mut rng));
    if lr_raw != 0 {
        nn.set_learning_rate(V::from_raw_i32(lr_raw));
    }
    nn.set_gradient_clip(clip);
    let mut lcg = Lcg(seed);
    let mut hash = 0x811C_9DC5u32;
    let mut step = 0;
    let mut trained = 0;
    while step < steps {
        let length = 1 + ((lcg.next() >> 8) % 12) as i32;
        let mut previous = 0;
        nn.reset_state();
        let mut k = 0;
        while k < length && step < steps {
            k += 1;
            step += 1;
            let (x, t) = sample::<V, IN, OUT>(&mut lcg, &mut previous, target_scale);
            nn.feed_forward(&x);
            let error = nn.calculate_error(&t);
            if step % 7 != 0 && !error.within_zero_tolerance() {
                nn.train(&t);
                trained += 1;
            }
            for y in nn.learned_values() {
                absorb(&mut hash, y.to_raw_i32());
            }
            nn.absorb_weights(&mut hash);
            if step % 250 == 0 {
                writeln!(
                    out,
                    "{kind} {name} step={step} trained={trained} error={} hash=0x{hash:08X}",
                    error.to_raw_i32()
                )
                .unwrap();
            }
        }
    }
}

fn unit<V: Raw>() -> Option<(V, V)> {
    Some((V::from_raw_i32(-V::ONE_RAW), V::ONE))
}

fn adam<V: Raw>() -> Adam<V> {
    Adam::new(
        V::from_raw_i32(58982),
        V::from_raw_i32(65470),
        V::from_raw_i32(16),
    )
    .unwrap()
}

/// The runs of scripts/cpp/rnn_sweep.cpp's `runAll<Kind>` for one network:
/// `$net!(H, O, IN, HID, OUT)` names its type (a GRU ignores `H`, as the C++
/// does).
macro_rules! runs {
    ($name:ident, $kind:literal, $net:ident) => {
        fn $name(out: &mut impl Write) {
            let k = $kind;
            // GradientClipByValue<Q8r, 2, 0x80>-style bounds: -1.5 and 2.5.
            let asymmetric8 = Some((Q8r::from_raw(-384), Q8r::from_raw(640)));

            run::<Q16r, _, 1, 1>(
                out,
                k,
                "q16.16r 1-8-1 tanh/sigmoid clip[-1,1]",
                1,
                2000,
                6553,
                1,
                unit(),
                |w| <$net!(Tanh, Sigmoid, 1, 8, 1)>::new(w),
            );
            run::<Q16_16, _, 2, 3>(
                out,
                k,
                "q16.16 2-6-3 tanh/sigmoid",
                2,
                2000,
                0,
                1,
                None,
                |w| <$net!(Tanh, Sigmoid, 2, 6, 3)>::new(w),
            );
            run::<Q16_16, _, 2, 2>(
                out,
                k,
                "q16.16 2-5-2 relu/linear clip[-1,1]",
                3,
                2000,
                1 << 10,
                3,
                unit(),
                |w| <$net!(Relu, Linear, 2, 5, 2)>::new(w),
            );
            run::<Q8_8, _, 2, 2>(
                out,
                k,
                "q8.8 2-4-2 tanh/sigmoid clip[-1,1]",
                4,
                2000,
                0,
                1,
                unit(),
                |w| <$net!(Tanh, Sigmoid, 2, 4, 2)>::new(w),
            );
            run::<Q8r, _, 3, 3>(
                out,
                k,
                "q8.8r 3-6-3 relu/sigmoid clip[-1.5,2.5]",
                5,
                2000,
                0,
                1,
                asymmetric8,
                |w| <$net!(Relu, Sigmoid, 3, 6, 3)>::new(w),
            );
            run::<Q8r, _, 2, 2>(
                out,
                k,
                "q8.8r 2-3-2 tanh/linear",
                6,
                2000,
                0,
                2,
                None,
                |w| <$net!(Tanh, Linear, 2, 3, 2)>::new(w),
            );
            run::<Q16_16, _, 1, 1>(
                out,
                k,
                "q16.16 1-1-1 tanh/sigmoid",
                7,
                1000,
                0,
                1,
                None,
                |w| <$net!(Tanh, Sigmoid, 1, 1, 1)>::new(w),
            );
            run::<Q16_16, _, 2, 2>(
                out,
                k,
                "q16.16 2-4-2 tanh/sigmoid adam",
                8,
                2000,
                1 << 11,
                1,
                None,
                |w| <$net!(Tanh, Sigmoid, 2, 4, 2)>::with_optimizer(w, adam()),
            );
            // Weight decay and a step-decay schedule: lambda 655/65536 = 0.01 and
            // 0.8 every 300 steps; tinymind's L2WeightDecay (66) with 0.9 every 400
            // under Adam, round-up.
            run::<Q16_16, _, 2, 3>(
                out,
                k,
                "q16.16 2-6-3 tanh/sigmoid decay schedule",
                9,
                2000,
                0,
                1,
                None,
                |w| {
                    <$net!(Tanh, Sigmoid, 2, 6, 3)>::with_optimizer(
                        w,
                        Scheduled::new(
                            WeightDecay::new(Sgd, Q16_16::from_raw(655)).unwrap(),
                            StepDecay::new(300, Q16_16::from_raw(52429)).unwrap(),
                        ),
                    )
                },
            );
            run::<Q16r, _, 2, 2>(
                out,
                k,
                "q16.16r 2-4-2 tanh/sigmoid adam decay schedule",
                10,
                2000,
                1 << 11,
                1,
                None,
                |w| {
                    <$net!(Tanh, Sigmoid, 2, 4, 2)>::with_optimizer(
                        w,
                        Scheduled::new(
                            WeightDecay::new(adam(), Q16r::from_raw(66)).unwrap(),
                            StepDecay::new(400, Q16r::from_raw(58982)).unwrap(),
                        ),
                    )
                },
            );
        }
    };
}

macro_rules! elman_net {
    ($h:ident, $o:ident, $i:literal, $hid:literal, $out:literal) => {
        ElmanNetwork<_, $h, $o, $i, $hid, $out, _>
    };
}

macro_rules! gru_net {
    ($h:ident, $o:ident, $i:literal, $hid:literal, $out:literal) => {
        GruNetwork<_, $o, $i, $hid, $out, _>
    };
}

runs!(elman, "elman", elman_net);
runs!(gru, "gru", gru_net);

/// The C++ `runInference`: an [`InferenceElman`] with random weights and
/// inputs in `[-span_ones, span_ones)`, sequences of 1 to 12 steps, every
/// output hashed. A trainable network with the same weights runs beside it and
/// must give the same outputs.
fn run_inference<V: Raw, H, O, const IN: usize, const HID: usize, const OUT: usize>(
    out: &mut impl Write,
    name: &str,
    seed: u32,
    span_ones: i32,
) where
    H: Activation<V>,
    O: Activation<V>,
{
    let span = span_ones * V::ONE_RAW;
    let mut lcg = Lcg(seed);
    let mut hash = 0x811C_9DC5u32;
    fn value<V: Raw>(lcg: &mut Lcg, span: i32) -> V {
        V::from_raw_i32(((lcg.next() >> 8) % (2 * span) as u32) as i32 - span)
    }
    fn row<V: Raw, const N: usize>(lcg: &mut Lcg, span: i32) -> [V; N] {
        core::array::from_fn(|_| value(lcg, span))
    }
    for trial in 0..4 {
        let nn = InferenceElman::<V, H, O, IN, HID, OUT>::new(
            core::array::from_fn(|_| row(&mut lcg, span)),
            row(&mut lcg, span),
            core::array::from_fn(|_| row(&mut lcg, span)),
            core::array::from_fn(|_| row(&mut lcg, span)),
            row(&mut lcg, span),
        );
        let mut trainable = ElmanNetwork::<V, H, O, IN, HID, OUT>::new(|| V::ZERO);
        trainable.set_input_weights(&nn.input_weights);
        trainable.set_input_bias_weights(&nn.input_bias_weights);
        trainable.set_recurrent_weights(&nn.recurrent_weights);
        trainable.set_hidden_weights(&nn.hidden_weights);
        trainable.set_hidden_bias_weights(&nn.hidden_bias_weights);
        assert!(trainable.to_inference() == nn, "{name}: to_inference");
        for _ in 0..40 {
            let length = 1 + (lcg.next() >> 8) % 12;
            let mut state = [V::ZERO; HID];
            trainable.reset_state();
            for _ in 0..length {
                let x = row(&mut lcg, span);
                let y = nn.feed_forward(&x, &mut state);
                trainable.feed_forward(&x);
                assert!(y == trainable.learned_values(), "{name}: trainable outputs");
                assert!(state == trainable.hidden_outputs(), "{name}: state");
                for v in y {
                    absorb(&mut hash, v.to_raw_i32());
                }
            }
        }
        writeln!(
            out,
            "inference elman {name} trial={trial} hash=0x{hash:08X}"
        )
        .unwrap();
    }
}

fn inference(out: &mut impl Write) {
    run_inference::<Q8r, Tanh, Sigmoid, 12, 16, 9>(out, "q8.8r 12-16-9 tanh/sigmoid", 1, 1);
    run_inference::<Q16r, Tanh, Sigmoid, 12, 16, 9>(out, "q16.16r 12-16-9 tanh/sigmoid", 2, 1);
    run_inference::<Q16_16, Tanh, Linear, 2, 5, 3>(out, "q16.16 2-5-3 tanh/linear", 3, 2);
    // Q8.8 sums that wrap.
    run_inference::<Q8_8, Relu, Linear, 3, 6, 2>(out, "q8.8 3-6-2 relu/linear", 4, 8);
}

/// Write the sweep's report (tests/golden/rnn/stdout.txt).
pub fn report(out: &mut impl Write) {
    elman(out);
    gru(out);
    inference(out);
}
