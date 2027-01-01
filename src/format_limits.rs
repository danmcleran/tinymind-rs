//! Doctests of what does not compile in a format that cannot represent 1.0,
//! such as Q1.15: networks, whose bias input is 1.0, the derivative of `Relu`, the
//! fixed-point optimizers and `QLearner`. Each one compiles and runs in Q2.14. In Q1.15 they compiled up
//! to 0.6.3, with -1.0 in place of 1.0. Compiled for `cargo test --doc` only.

macro_rules! needs_one {
    ($($name:ident: $code:expr),* $(,)?) => {$(
        #[doc = concat!("```\ntype V = tinymind::QValue<i16, 14>;\n", $code, "\n```")]
        #[doc = concat!("```compile_fail,E0080\ntype V = tinymind::QValue<i16, 15>;\n", $code, "\n```")]
        #[allow(dead_code)]
        struct $name;
    )*};
}

needs_one!(
    TrainableMlp: "use tinymind::{Linear, MultilayerPerceptron};
let v = V::from_raw;
let mut n = MultilayerPerceptron::<V, Linear, Linear, 1, 1, 1>::new(|| v(0));
n.layers_mut().1.set_bias_weights(&[v(4096)]);
n.feed_forward(&[v(0)]);
assert_eq!(n.learned_values(), [v(4096)]);",
    InferenceMlp: "use tinymind::{InferenceDense, InferencePerceptron, Linear};
let v = V::from_raw;
let n = InferencePerceptron::<V, Linear, Linear, 1, 1, 1>::new((
    InferenceDense::new([[v(0)]], [v(0)]),
    InferenceDense::new([[v(0)]], [v(4096)]),
));
assert_eq!(n.feed_forward(&[v(0)]), [v(4096)]);",
    InferenceLayer: "use tinymind::{InferenceDense, Linear};
let v = V::from_raw;
let n = InferenceDense::<V, Linear, 1, 1>::new([[v(0)]], [v(4096)]);
assert_eq!(n.feed_forward(&[v(0)]), [v(4096)]);",
    TrainableElman: "use tinymind::{Linear, recurrent::ElmanNetwork};
let v = V::from_raw;
let mut n = ElmanNetwork::<V, Linear, Linear, 1, 1, 1>::new(|| v(0));
n.set_hidden_bias_weights(&[v(4096)]);
n.feed_forward(&[v(0)]);
assert_eq!(n.learned_values(), [v(4096)]);",
    InferenceRecurrent: "use tinymind::{Linear, recurrent::InferenceElman};
let v = V::from_raw;
let n = InferenceElman::<V, Linear, Linear, 1, 1, 1>::new([[v(0)]], [v(0)], [[v(0)]], [[v(0)]], [v(4096)]);
assert_eq!(n.feed_forward(&[v(0)], &mut [v(0)]), [v(4096)]);",
    ActivationDerivative: "use tinymind::{Activation, Relu};
assert_eq!(<Relu as Activation<V>>::derivative(V::from_raw(1)).raw(), 16384);",
    AdamStep: "use tinymind::{Adam, Linear, MultilayerPerceptron};
let v = V::from_raw;
let adam = Adam::new(v(14746), v(16368), v(16)).unwrap();
let mut n = MultilayerPerceptron::<V, Linear, Linear, 1, 1, 1, Adam<V>>::with_optimizer(|| v(0), adam);
n.feed_forward(&[v(0)]);
n.train(&[v(0)]);",
    Learner: "use tinymind::qlearn::{Environment, QLearner};
struct World;
impl Environment<2> for World {
    fn valid_actions(&self, _state: usize, actions: &mut [usize; 2]) -> usize {
        *actions = [0, 1];
        2
    }
    fn random_int(&mut self, min: usize, _max: usize) -> usize {
        min
    }
}
let half = V::from_raw(8192);
let learner = QLearner::<V, World, 3, 2>::new(World, half, half, 0).unwrap();
assert_eq!(learner.learning_rate(), half);",
);
