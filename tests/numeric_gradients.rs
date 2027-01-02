// What one training step changes, against the slope of the error measured by moving each
// weight a little. No other implementation is involved, not even tinymind (C++), so a
// mistake that both projects share would show here. In f64, without momentum, a step
// changes a weight by minus the learning rate times that slope. A recurrent network trains
// on the last input of a sequence and takes the state before it as given; its slopes are
// measured that way too.
#![cfg(feature = "std")]

use tinymind::recurrent::{ElmanNetwork, GruNetwork, LstmNetwork};
use tinymind::{Dense, Linear, NeuralNetwork, Sigmoid, Tanh};

const RATE: f64 = 1e-3;
const MOVE: f64 = 1e-5;
const SEQUENCE: [[f64; 2]; 4] = [[0.7, -0.4], [-0.9, 0.3], [0.2, 0.8], [0.5, -0.6]];
const TARGETS: [f64; 2] = [0.3, -0.2];

/// Values from -1 to 1 (a xorshift generator).
fn random(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// The numbers in an array of any depth.
trait Numbers {
    fn numbers(&mut self) -> Vec<&mut f64>;
}

impl Numbers for f64 {
    fn numbers(&mut self) -> Vec<&mut f64> {
        vec![self]
    }
}

impl<T: Numbers, const N: usize> Numbers for [T; N] {
    fn numbers(&mut self) -> Vec<&mut f64> {
        self.iter_mut().flat_map(T::numbers).collect()
    }
}

/// Checks every weight that `$get` reads and `$set` writes in `$part` of the network, for
/// three sets of initial weights.
macro_rules! check {
    ($name:literal, $net:ty, |$n:ident| $part:expr, $($get:ident $set:ident),+) => {$(
        for seed in [3, 77, 9999] {
            let started = || {
                let mut net = <$net>::new(random(seed));
                net.set_learning_rate(RATE).unwrap();
                net.set_momentum_rate(0.0).unwrap();
                net.set_acceleration_rate(0.0).unwrap();
                for inputs in &SEQUENCE[..3] {
                    net.feed_forward(inputs);
                }
                net
            };
            let error = |weight: usize, by: f64| {
                let mut net = started();
                let $n = &mut net;
                let mut weights = $part.$get();
                *weights.numbers()[weight] += by;
                $part.$set(&weights);
                let outputs = net.feed_forward(&SEQUENCE[3]);
                let squares = outputs.iter().zip(TARGETS).map(|(y, t)| (y - t) * (y - t));
                0.5 * squares.sum::<f64>()
            };
            let mut net = started();
            net.feed_forward(&SEQUENCE[3]);
            let $n = &mut net;
            let mut before = $part.$get();
            $n.train(&TARGETS);
            let mut after = $part.$get();
            let mut largest = 0.0f64;
            for (weight, (a, b)) in after.numbers().iter().zip(before.numbers()).enumerate() {
                let slope = (error(weight, MOVE) - error(weight, -MOVE)) / (2.0 * MOVE);
                let trained = (*b - **a) / RATE;
                assert!(
                    (slope - trained).abs() < 1e-8,
                    "{} {} {weight}, seed {seed}: trained with {trained}, measured {slope}",
                    $name,
                    stringify!($get)
                );
                largest = largest.max(slope.abs());
            }
            assert!(largest > 1e-3, "{} {}: no gradient to speak of", $name, stringify!($get));
        }
    )+};
}

#[test]
fn feed_forward_networks() {
    type Mlp = NeuralNetwork<(
        Dense<f64, Tanh, 2, 4>,
        Dense<f64, Sigmoid, 4, 3>,
        Dense<f64, Linear, 3, 2>,
    )>;
    check!("layer 0", Mlp, |n| n.layers_mut().0, weights set_weights, bias_weights set_bias_weights);
    check!("layer 1", Mlp, |n| n.layers_mut().1, weights set_weights, bias_weights set_bias_weights);
    check!("layer 2", Mlp, |n| n.layers_mut().2, weights set_weights, bias_weights set_bias_weights);
}

macro_rules! check_recurrent {
    ($name:literal, $net:ty) => {
        check!($name, $net, |n| n, input_weights set_input_weights,
            input_bias_weights set_input_bias_weights, recurrent_weights set_recurrent_weights,
            hidden_weights set_hidden_weights, hidden_bias_weights set_hidden_bias_weights);
    };
}

#[test]
fn recurrent_networks() {
    check_recurrent!("LSTM", LstmNetwork<f64, Tanh, Linear, 2, 3, 2>);
    check_recurrent!("GRU", GruNetwork<f64, Linear, 2, 3, 2>);
    check_recurrent!("Elman", ElmanNetwork<f64, Tanh, Linear, 2, 3, 2>);
}
