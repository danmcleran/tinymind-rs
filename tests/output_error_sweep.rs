//! Networks trained on targets anywhere in the Q format, so that the output
//! error (`target - output`) and the mean squared error often do not fit it,
//! against tinymind (C++)'s output (`scripts/cpp/output_error_sweep.cpp`,
//! which describes the lines): `MultilayerPerceptron`, `NeuralNetwork`,
//! `ElmanNetwork`, `GruNetwork` and `LstmNetwork`, and the head loss
//! `SquaredErrorLoss`.

use std::fmt::Write;

use tinymind::head::{HeadLoss, SquaredErrorLoss};
use tinymind::rand::GlibcRand;
use tinymind::recurrent::{ElmanNetwork, GruNetwork, LstmNetwork};
use tinymind::{
    Activation, Dense, Linear, MultilayerPerceptron, NeuralNetwork, Q8_8, Q16_16, QValueRoundUp,
    Saturating, Scalar, Sigmoid, Tanh,
};

const IN: usize = 2;

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
}

trait Raw: Scalar {
    const BITS: u32;
    const ONE_RAW: i32;
    /// From the low bits of `r`.
    fn from_raw_i32(r: i32) -> Self;
    fn to_raw_i32(self) -> i32;
}

macro_rules! impl_raw {
    ($t:ty, $s:ty, $frac:expr, $from:expr, $raw:expr) => {
        impl Raw for $t {
            const BITS: u32 = <$s>::BITS;
            const ONE_RAW: i32 = 1 << $frac;
            fn from_raw_i32(r: i32) -> Self {
                $from(r as $s)
            }
            fn to_raw_i32(self) -> i32 {
                i32::from($raw(self))
            }
        }
    };
}

type Q8r = QValueRoundUp<i16, 8>;
type Q8s = Saturating<Q8_8>;

impl_raw!(Q8_8, i16, 8, Q8_8::from_raw, Q8_8::raw);
impl_raw!(Q16_16, i32, 16, Q16_16::from_raw, Q16_16::raw);
impl_raw!(Q8r, i16, 8, Q8r::from_raw, Q8r::raw);
impl_raw!(Q8s, i16, 8, |r| Saturating(Q8_8::from_raw(r)), |v: Q8s| v
    .0
    .raw());

fn absorb(hash: &mut u32, raw: i32) {
    for byte in raw.to_le_bytes() {
        *hash ^= u32::from(byte);
        *hash = hash.wrapping_mul(0x0100_0193);
    }
}

/// One line: `$net` is a network type, `$reset` its `reset_state` if it has one.
macro_rules! run {
    ($out:expr, $kind:literal, $format:expr, $v:ty, $n:literal, $seed:literal, $net:ty $(, $reset:ident)?) => {{
        let one = <$v>::ONE_RAW;
        let largest = i64::from(i32::MAX >> (32 - <$v>::BITS));
        let mut hash = 0x811C_9DC5u32;
        let (mut far, mut at_largest, mut mean_fits) = (0, 0, 0);
        for seed in $seed..$seed + 64u32 {
            let mut rng = GlibcRand::new(seed);
            let mut lcg = Lcg(seed);
            let mut nn = <$net>::new(|| {
                <$v>::from_raw_i32(rng.next_i32() % (8 * one + 1) - 4 * one)
            });
            nn.set_learning_rate(<$v>::from_raw_i32(one / 8)).unwrap();
            $(nn.$reset();)?
            for _ in 0..6 {
                let x: [$v; IN] = std::array::from_fn(|_| {
                    <$v>::from_raw_i32(((lcg.next() >> 8) % (2 * one) as u32) as i32 - one)
                });
                // Half of the steps have targets anywhere, the others closer to 0.
                let closer = (lcg.next() >> 8) % 2;
                let divisor = 1 << (closer * ((lcg.next() >> 8) % 8));
                let t: [$v; $n] = std::array::from_fn(|_| {
                    let raw = <$v>::from_raw_i32((lcg.next() >> (32 - <$v>::BITS)) as i32);
                    <$v>::from_raw_i32(raw.to_raw_i32() / divisor)
                });
                nn.feed_forward(&x);
                let error = nn.calculate_error(&t).to_raw_i32();
                absorb(&mut hash, error);
                at_largest += i32::from(i64::from(error) == largest);
                let mut squares = 0.0;
                for (t, y) in t.iter().zip(nn.learned_values()) {
                    absorb(&mut hash, y.to_raw_i32());
                    let difference = i64::from(t.to_raw_i32()) - i64::from(y.to_raw_i32());
                    far += i32::from(difference > largest || difference < -largest - 1);
                    squares += (difference as f64 / f64::from(one)).powi(2);
                }
                let sum_fits = squares * f64::from(one) <= largest as f64;
                mean_fits += i32::from(i64::from(error) < largest && !sum_fits);
                nn.train(&t);
                nn.feed_forward(&x);
                for y in nn.learned_values() {
                    absorb(&mut hash, y.to_raw_i32());
                }
            }
        }
        writeln!(
            $out,
            "{} {} outputs={} far={far} largest={at_largest} mean_fits={mean_fits} hash=0x{hash:08X}",
            $kind, $format, $n
        )
        .unwrap();
    }};
}

fn run_all<V: Raw>(out: &mut String, format: &str)
where
    Tanh: Activation<V>,
    Sigmoid: Activation<V>,
    Linear: Activation<V>,
{
    run!(out, "mlp", format, V, 1, 1, MultilayerPerceptron<V, Tanh, Linear, IN, 4, 1>);
    run!(out, "mlp", format, V, 3, 101, MultilayerPerceptron<V, Tanh, Linear, IN, 4, 3>);
    run!(
        out,
        "deep",
        format,
        V,
        3,
        201,
        NeuralNetwork<(
            Dense<V, Tanh, IN, 4>,
            Dense<V, Tanh, 4, 5>,
            Dense<V, Linear, 5, 3>
        )>
    );
    run!(out, "elman", format, V, 3, 301, ElmanNetwork<V, Tanh, Linear, IN, 4, 3>, reset_state);
    run!(out, "gru", format, V, 3, 401, GruNetwork<V, Linear, IN, 4, 3>, reset_state);
    run!(out, "lstm", format, V, 3, 501, LstmNetwork<V, Tanh, Linear, IN, 4, 3>, reset_state);
    let mut lcg = Lcg(601);
    let mut hash = 0x811C_9DC5u32;
    let mut any = || V::from_raw_i32((lcg.next() >> (32 - V::BITS)) as i32);
    for _ in 0..1000 {
        let (mut logits, mut targets) = ([V::ZERO; 3], [V::ZERO; 3]);
        for (z, t) in logits.iter_mut().zip(&mut targets) {
            *z = any();
            *t = any();
        }
        for delta in SquaredErrorLoss::output_deltas(&logits, &targets) {
            absorb(&mut hash, delta.to_raw_i32());
        }
    }
    writeln!(out, "head {format} hash=0x{hash:08X}").unwrap();
}

#[test]
fn errors_that_do_not_fit_match_cpp() {
    let mut out = String::new();
    run_all::<Q8_8>(&mut out, "q8.8");
    run_all::<Q16_16>(&mut out, "q16.16");
    run_all::<Q8r>(&mut out, "q8.8r");
    run_all::<Q8s>(&mut out, "q8.8s");
    let golden = include_str!("golden/output_error/stdout.txt");
    for (i, (rust, cpp)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(rust, cpp, "line {}", i + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}
