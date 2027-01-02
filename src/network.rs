//! A trainable feed-forward network with up to seven hidden layers, ported
//! from tinymind (C++)'s `NeuralNetwork<ValueType, Inputs, HiddenLayers<...>,
//! Outputs, ...>` (`cpp/neuralnet.hpp`, the chain-based path).
//!
//! The C++ network takes its hidden-layer sizes as a variadic template
//! (`HiddenLayers<8, 6>`). Rust has no variadic generics, so here a network is
//! a tuple of [`Dense`] layers, each sized by const generics:
//!
//! ```
//! use tinymind::{Dense, NeuralNetwork, Q16_16, Relu, Sigmoid};
//!
//! // 4 inputs -> 8 ReLU -> 6 ReLU -> 3 sigmoid outputs.
//! type Net = NeuralNetwork<(
//!     Dense<Q16_16, Relu, 4, 8>,
//!     Dense<Q16_16, Relu, 8, 6>,
//!     Dense<Q16_16, Sigmoid, 6, 3>,
//! )>;
//!
//! let mut seed = 1u32;
//! let mut nn = Net::new(|| {
//!     // Any source of small initial weights; here a tiny LCG in [-0.5, 0.5].
//!     seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
//!     Q16_16::from_raw((seed >> 16) as i32 % 32_769 - 16_384)
//! });
//! let x = [Q16_16::ONE, Q16_16::ZERO, Q16_16::ONE, Q16_16::ZERO];
//! let target = [Q16_16::ONE, Q16_16::ZERO, Q16_16::ZERO];
//! for _ in 0..100 {
//!     nn.feed_forward(&x);
//!     nn.train(&target);
//! }
//! let [a, b, c] = nn.feed_forward(&x);
//! assert!(a > b && a > c);
//! assert_eq!(nn.predicted_class(), 0);
//! ```
//!
//! To pick a class, rank the output logits with `predicted_class()`
//! (`output_pre_activations()` returns them) rather than `learned_values()`:
//! the fixed-point sigmoid table is flat beyond ±6, so confident outputs tie.
//!
//! Adjacent layers must agree (`Dense<_, _, 4, 8>` then `Dense<_, _, 8, _>`),
//! which the compiler checks. Each layer has its own activation; tinymind (C++)'s
//! network uses one activation for every hidden layer, which is the special
//! case where they are all the same. Tuples of 1 to 8 layers are supported.
//!
//! Training is SGD with momentum by default. These are optional:
//!
//! - Adam or RMSprop ([`crate::optimizer`]), through [`NeuralNetwork::with_optimizer`];
//! - gradient clipping, with [`NeuralNetwork::set_gradient_clip`];
//! - L2 weight decay and a learning-rate schedule ([`crate::training`]), which wrap the
//!   optimizer (in the C++ for fixed point only).
//!
//! Every result is bit-identical to the C++ network with the same layer sizes, activations
//! and initial weights. [`MultilayerPerceptron`] is a short name for a network with one hidden
//! layer.
//!
//! A network is a plain value. [`NeuralNetwork::new`] builds it and then moves it to where
//! you keep it, so while it is built it can take twice its size, most of it on the stack.
//! `size_of::<Net>()` gives the size.
//!
//! A trained network becomes an [`InferenceNetwork`] of [`InferenceDense`]
//! layers, its weights only, with [`NeuralNetwork::to_inference`] (and back with
//! [`NeuralNetwork::set_weights`]); that form can be a `static` in flash.
//!
//! The value type is any [`Scalar`] that can represent 1.0, the bias input:
//! `f32`, `f64`, or a Q format with an integer bit besides the sign (so not Q1.15
//! or Q1.31).
//! ReLU and linear layers need nothing more; [`Tanh`](crate::Tanh) and
//! [`Sigmoid`](crate::Sigmoid) on floats need the `std` or `libm` feature.
//!
//! ```
//! use tinymind::{Dense, Linear, NeuralNetwork, Relu};
//!
//! // A floating-point regression: 2 inputs -> 8 ReLU -> 1 linear output, y = a - b.
//! let mut seed = 7u32;
//! let mut nn = NeuralNetwork::<(Dense<f64, Relu, 2, 8>, Dense<f64, Linear, 8, 1>)>::new(|| {
//!     seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
//!     f64::from(seed >> 16) / 65_536.0 - 0.5
//! });
//! nn.set_learning_rate(0.05)?;
//! for step in 0..4000 {
//!     let (a, b) = (f64::from(step % 7) / 7.0, f64::from(step % 5) / 5.0);
//!     nn.feed_forward(&[a, b]);
//!     nn.train(&[a - b]);
//! }
//! assert!((nn.feed_forward(&[0.8, 0.2])[0] - 0.6).abs() < 0.1);
//! # Ok::<(), tinymind::SettingError>(())
//! ```

use core::fmt::{self, Debug, Formatter};
use core::marker::PhantomData;

use crate::activation::Activation;
use crate::connection::Connection;
use crate::optimizer::{Optimizer, Sgd};
use crate::qformat::{ExactSum, Scalar, sum_fits};
use crate::setting::{self, SettingError};
use crate::training::decay_weights;

/// A fully connected layer: `IN` inputs (plus a bias) to `OUT` neurons with
/// activation `A`, and the training state of every connection.
///
/// A layer is a building block for [`NeuralNetwork`]; on its own it only
/// exposes its weights.
#[derive(Debug)]
pub struct Dense<V, A, const IN: usize, const OUT: usize> {
    /// `weights[i][o]`: from input `i` to neuron `o`, stored by source as the
    /// C++ stores a neuron's outgoing connections.
    weights: [[Connection<V>; OUT]; IN],
    /// From the bias input (always 1) to neuron `o`.
    bias: [Connection<V>; OUT],
    outputs: [V; OUT],
    deltas: [V; OUT],
    activation: PhantomData<fn() -> A>,
}

impl<V: Scalar, A, const IN: usize, const OUT: usize> Default for Dense<V, A, IN, OUT> {
    fn default() -> Self {
        Self {
            weights: [[Connection::default(); OUT]; IN],
            bias: [Connection::default(); OUT],
            outputs: [V::ZERO; OUT],
            deltas: [V::ZERO; OUT],
            activation: PhantomData,
        }
    }
}

impl<V: Copy, A, const IN: usize, const OUT: usize> Dense<V, A, IN, OUT> {
    /// The weights: `weights()[input][neuron]`.
    pub fn weights(&self) -> [[V; OUT]; IN] {
        self.weights.map(|row| row.map(|c| c.weight))
    }

    /// The bias weights: `bias_weights()[neuron]`.
    pub fn bias_weights(&self) -> [V; OUT] {
        self.bias.map(|c| c.weight)
    }

    /// Replace the weights, laid out as [`weights`](Self::weights) returns
    /// them. The training state (delta weights, gradients) is kept.
    pub fn set_weights(&mut self, weights: &[[V; OUT]; IN]) {
        for (row, new) in self.weights.iter_mut().zip(weights) {
            for (c, &w) in row.iter_mut().zip(new) {
                c.weight = w;
            }
        }
    }

    /// Replace the bias weights.
    pub fn set_bias_weights(&mut self, weights: &[V; OUT]) {
        for (c, &w) in self.bias.iter_mut().zip(weights) {
            c.weight = w;
        }
    }

    /// The neurons' activations from the latest forward pass.
    pub fn outputs(&self) -> [V; OUT] {
        self.outputs
    }
}

impl<V: Scalar, A, const IN: usize, const OUT: usize> Dense<V, A, IN, OUT> {
    /// The neurons' sums before the activation, for this input. Nothing is stored.
    ///
    /// The range of these sums is what the lookup table of an int8 tanh or sigmoid
    /// layer needs (`int8::calibration::build_tanh_lut`).
    ///
    /// ```
    /// use tinymind::{Dense, Tanh};
    ///
    /// let mut layer = Dense::<f64, Tanh, 2, 1>::default();
    /// layer.set_weights(&[[2.0], [-1.0]]);
    /// layer.set_bias_weights(&[0.5]);
    /// assert_eq!(layer.pre_activations(&[1.0, 4.0]), [-1.5]);
    /// ```
    pub fn pre_activations(&self, input: &[V; IN]) -> [V; OUT] {
        core::array::from_fn(|o| self.pre_activation(input, o))
    }

    /// Neuron `o`'s sum before the activation, `in[0] * w[0][o] + ... + bias[o]`. Shared by the forward pass and
    /// [`NeuralNetwork::output_pre_activations`], so the two agree bit for bit.
    fn pre_activation(&self, input: &[V; IN], o: usize) -> V {
        // Callers pass o < OUT; the lookups are total anyway so that no
        // bounds-check panic survives when this is not inlined.
        let weight = |c: Option<&Connection<V>>| c.map_or(V::ZERO, |c| c.weight);
        let weights = self.weights.iter().map(|row| weight(row.get(o)));
        weighted_sum::<V, IN>(input, weights, weight(self.bias.get(o)))
    }
}

impl<V: Scalar, A: Activation<V>, const IN: usize, const OUT: usize> Dense<V, A, IN, OUT> {
    /// C++ `initializeWeights` for this layer's sources: each input's outgoing
    /// connections in order (one random draw each, then the delta weights
    /// zeroed), then the bias neuron's.
    fn initialize(&mut self, random_weight: &mut dyn FnMut() -> V) {
        for row in self
            .weights
            .iter_mut()
            .chain(core::iter::once(&mut self.bias))
        {
            for c in row.iter_mut() {
                c.weight = random_weight();
            }
            for c in row.iter_mut() {
                c.set_delta_weight(V::ZERO);
            }
        }
    }

    /// `out[o] = A(in[0] * w[0][o] + in[1] * w[1][o] + ... + bias[o])`.
    fn forward(&mut self, input: &[V; IN]) {
        for o in 0..OUT {
            let sum = self.pre_activation(input, o);
            if let Some(out) = self.outputs.get_mut(o) {
                *out = A::activate(sum);
            }
        }
    }

    /// What [`forward`](Self::forward) computes, with nothing stored.
    fn evaluate(&self, input: &[V; IN]) -> [V; OUT] {
        self.pre_activations(input).map(A::activate)
    }

    /// Output-layer deltas: `(target - out) * A'(out)`.
    fn output_deltas(&mut self, targets: &[V; OUT]) {
        for ((delta, &out), &target) in self.deltas.iter_mut().zip(&self.outputs).zip(targets) {
            *delta = target
                .limited_difference(out)
                .nearest_product(A::derivative(out));
        }
    }

    /// Hidden-layer deltas from the error the next layer sends back:
    /// `signal * A'(out)`.
    fn hidden_deltas(&mut self, signal: &[V; OUT]) {
        for ((delta, &out), &s) in self.deltas.iter_mut().zip(&self.outputs).zip(signal) {
            *delta = s.nearest_product(A::derivative(out));
        }
    }

    /// The error this layer sends back to each input: `sum_o w[i][o] *
    /// delta[o]`, in neuron order (C++ `calculateAndSetNodeDeltas`).
    fn back_signal(&self) -> [V; IN] {
        const { assert!(sum_fits(OUT), "a layer has fewer than 2^32 neurons") };
        self.weights.map(|row| {
            let mut sum = V::EMPTY_SUM;
            for (c, &delta) in row.iter().zip(&self.deltas) {
                sum.add_product(c.weight, delta);
            }
            sum.value()
        })
    }

    /// `gradient = source output * delta`; the bias input is 1.
    fn gradients(&mut self, input: &[V; IN]) {
        for (row, &x) in self.weights.iter_mut().zip(input) {
            for (c, &delta) in row.iter_mut().zip(&self.deltas) {
                c.gradient = x.nearest_product(delta);
            }
        }
        for (c, &delta) in self.bias.iter_mut().zip(&self.deltas) {
            c.gradient = delta;
        }
    }

    /// One optimizer step on every connection (C++ `updateConnectionWeights`
    /// for this layer). Each update reads only its own connection, so the
    /// order does not matter. `clip` applies to the weights and the bias
    /// weights alike, as in the C++.
    fn update<Opt: Optimizer<V>>(
        &mut self,
        rates: (V, V, V),
        clip: Option<(V, V)>,
        decay: Option<V>,
        optimizer: &mut Opt,
    ) {
        // Weight decay (`decay` is lambda) on the weights, not
        // the bias weights, before the step: the C++ decays each weight just
        // before adding its step, and no update reads the weight.
        if let Some(lambda) = decay {
            decay_weights(self.weights.as_flattened_mut(), rates.0, lambda);
        }
        crate::optimizer::update_all(optimizer, self.weights.as_flattened_mut(), rates, clip);
        crate::optimizer::update_all(optimizer, &mut self.bias, rates, clip);
    }
}

/// `x[0] * w[0] + x[1] * w[1] + ... + bias`. In a Q format the sum is exact, and is rounded
/// to nearest and limited to the format once, at the end.
#[inline(always)]
fn weighted_sum<V: Scalar, const IN: usize>(
    input: &[V; IN],
    weights: impl Iterator<Item = V>,
    bias: V,
) -> V {
    const {
        assert!(sum_fits(IN), "a layer has fewer than 2^32 inputs");
        // The bias input is 1.0. Does not compile in a format without it, as in the C++.
        let _ = V::ONE;
    };
    let mut sum = V::EMPTY_SUM;
    for (&x, w) in input.iter().zip(weights) {
        sum.add_product(x, w);
    }
    sum.add(bias);
    sum.value()
}

/// A fully connected layer holding only its weights: the inference-only form
/// of [`Dense`] (C++ `IsTrainable = false`), for [`InferenceNetwork`].
///
/// One value per connection, no training state, and [`new`](Self::new) is a
/// `const fn`, so trained weights can be a `static` in flash.
pub struct InferenceDense<V, A, const IN: usize, const OUT: usize> {
    /// `weights[i][o]`: from input `i` to neuron `o`, as [`Dense::weights`]
    /// returns them.
    pub weights: [[V; OUT]; IN],
    /// `bias_weights[o]`: the bias input's weight to neuron `o`.
    pub bias_weights: [V; OUT],
    activation: PhantomData<fn() -> A>,
}

// Written out: a derive would also ask the activation `A` for each trait.
impl<V: Copy, A, const IN: usize, const OUT: usize> Clone for InferenceDense<V, A, IN, OUT> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: Copy, A, const IN: usize, const OUT: usize> Copy for InferenceDense<V, A, IN, OUT> {}

impl<V: PartialEq, A, const IN: usize, const OUT: usize> PartialEq
    for InferenceDense<V, A, IN, OUT>
{
    fn eq(&self, other: &Self) -> bool {
        self.weights == other.weights && self.bias_weights == other.bias_weights
    }
}

impl<V: Eq, A, const IN: usize, const OUT: usize> Eq for InferenceDense<V, A, IN, OUT> {}

impl<V: Debug, A, const IN: usize, const OUT: usize> Debug for InferenceDense<V, A, IN, OUT> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("InferenceDense")
            .field("weights", &self.weights)
            .field("bias_weights", &self.bias_weights)
            .finish()
    }
}

impl<V, A, const IN: usize, const OUT: usize> InferenceDense<V, A, IN, OUT> {
    /// A layer with these weights, laid out as [`Dense::weights`] and
    /// [`Dense::bias_weights`] return them.
    pub const fn new(weights: [[V; OUT]; IN], bias_weights: [V; OUT]) -> Self {
        Self {
            weights,
            bias_weights,
            activation: PhantomData,
        }
    }
}

impl<V: Scalar, A: Activation<V>, const IN: usize, const OUT: usize> InferenceDense<V, A, IN, OUT> {
    /// `out[o] = A(in[0] * w[0][o] + in[1] * w[1][o] + ... + bias[o])`, as [`Dense`]
    /// computes it.
    pub fn feed_forward(&self, input: &[V; IN]) -> [V; OUT] {
        let mut out = [V::ZERO; OUT];
        for (o, (y, &bias)) in out.iter_mut().zip(&self.bias_weights).enumerate() {
            let weights = self.weights.iter();
            let weights = weights.map(|row| row.get(o).copied().unwrap_or(V::ZERO));
            *y = A::activate(weighted_sum::<V, IN>(input, weights, bias));
        }
        out
    }
}

impl<V: Copy, A, const IN: usize, const OUT: usize> Dense<V, A, IN, OUT> {
    /// This layer's weights as an [`InferenceDense`].
    pub fn to_inference(&self) -> InferenceDense<V, A, IN, OUT> {
        InferenceDense::new(self.weights(), self.bias_weights())
    }

    /// Load the weights of an [`InferenceDense`] of the same shape (the
    /// training state is left as it is).
    pub fn set_from(&mut self, from: &InferenceDense<V, A, IN, OUT>) {
        self.set_weights(&from.weights);
        self.set_bias_weights(&from.bias_weights);
    }
}

mod sealed {
    /// The per-network operations, implemented for tuples of [`Dense`] layers
    /// whose sizes chain. Sealed: the set of layer types is the crate's to grow.
    ///
    /// [`Dense`]: super::Dense
    pub trait LayersImpl {
        type Value: Copy;
        type Inputs: Copy;
        type Outputs: Copy + AsRef<[Self::Value]>;

        fn zero_inputs() -> Self::Inputs;
        fn initialize(&mut self, random_weight: &mut dyn FnMut() -> Self::Value);
        fn feed_forward(&mut self, inputs: &Self::Inputs);
        /// The outputs for these inputs, with nothing stored.
        fn evaluate(&self, inputs: &Self::Inputs) -> Self::Outputs;
        fn outputs(&self) -> Self::Outputs;
        /// The last layer's sums before its activation, for the latest
        /// `feed_forward` of `inputs`.
        fn output_pre_activations(&self, inputs: &Self::Inputs) -> Self::Outputs;
        fn calculate_error(&self, targets: &Self::Outputs) -> Self::Value;
        fn train<Opt: crate::optimizer::Optimizer<Self::Value>>(
            &mut self,
            inputs: &Self::Inputs,
            targets: &Self::Outputs,
            rates: (Self::Value, Self::Value, Self::Value),
            clip: Option<(Self::Value, Self::Value)>,
            decay: Option<Self::Value>,
            optimizer: &mut Opt,
        );
        /// Number of output neurons: each owns one unused C++ connection whose
        /// initialisation consumes a random draw.
        const OUTPUTS: usize;
        /// The same stack as [`InferenceDense`](super::InferenceDense) layers.
        type Inference: InferenceLayersImpl<Inputs = Self::Inputs, Outputs = Self::Outputs>;
        fn to_inference(&self) -> Self::Inference;
        fn set_from(&mut self, from: &Self::Inference);
    }

    /// The forward pass over a tuple of
    /// [`InferenceDense`](super::InferenceDense) layers whose sizes chain.
    pub trait InferenceLayersImpl {
        type Inputs: Copy;
        type Outputs: Copy;
        fn feed_forward(&self, inputs: &Self::Inputs) -> Self::Outputs;
    }
}

/// A stack of layers [`NeuralNetwork`] can run: a tuple of 1 to 8 [`Dense`]
/// layers in which each layer's `OUT` is the next layer's `IN`. Implemented
/// by the crate only.
pub trait Layers: sealed::LayersImpl {}

impl<T: sealed::LayersImpl> Layers for T {}

/// A stack of layers [`InferenceNetwork`] can run: a tuple of 1 to 8
/// [`InferenceDense`] layers in which each layer's `OUT` is the next layer's
/// `IN`. Implemented by the crate only.
pub trait InferenceLayers: sealed::InferenceLayersImpl {}

impl<T: sealed::InferenceLayersImpl> InferenceLayers for T {}

/// Implements the layer-stack operations for one tuple arity. `fwd` lists the
/// adjacent pairs `prev > next` from the input side, `back` the same pairs from
/// the output side.
macro_rules! impl_layers {
    (
        [$($idx:tt: $act:ident, $din:ident, $dout:ident);+]
        first $first:tt, $d0:ident; last $last:tt, $dn:ident;
        fwd [$($prev:tt > $next:tt),*]; back [$($hi:tt > $lo:tt),*];
        consts [$($d:ident),+]
    ) => {
        impl<V: Scalar, $($act: Activation<V>,)+ $(const $d: usize,)+> sealed::LayersImpl
            for ($(Dense<V, $act, $din, $dout>,)+)
        {
            type Value = V;
            type Inputs = [V; $d0];
            type Outputs = [V; $dn];
            const OUTPUTS: usize = $dn;

            fn zero_inputs() -> [V; $d0] {
                [V::ZERO; $d0]
            }

            fn initialize(&mut self, random_weight: &mut dyn FnMut() -> V) {
                $(self.$idx.initialize(random_weight);)+
            }

            fn feed_forward(&mut self, inputs: &[V; $d0]) {
                self.$first.forward(inputs);
                $(self.$next.forward(&self.$prev.outputs);)*
            }

            fn evaluate(&self, inputs: &[V; $d0]) -> [V; $dn] {
                let x = self.$first.evaluate(inputs);
                $(let x = self.$next.evaluate(&x);)*
                x
            }

            fn outputs(&self) -> [V; $dn] {
                self.$last.outputs
            }

            fn output_pre_activations(&self, inputs: &[V; $d0]) -> [V; $dn] {
                // The last layer's input: the network inputs, shadowed by each
                // layer's outputs in turn, so the last binding is the layer
                // before the output layer (or the inputs for one layer).
                let _input = inputs;
                $(let _input = &self.$prev.outputs;)*
                core::array::from_fn(|o| self.$last.pre_activation(_input, o))
            }

            fn calculate_error(&self, targets: &[V; $dn]) -> V {
                V::mean_squared_error(targets, &self.$last.outputs)
            }

            fn train<Opt: Optimizer<V>>(
                &mut self,
                inputs: &[V; $d0],
                targets: &[V; $dn],
                rates: (V, V, V),
                clip: Option<(V, V)>,
                decay: Option<V>,
                optimizer: &mut Opt,
            ) {
                // Deltas from the output back (C++ ChainNetworkDeltasCalculator),
                // all computed before any weight changes.
                self.$last.output_deltas(targets);
                $(
                    let signal = self.$hi.back_signal();
                    self.$lo.hidden_deltas(&signal);
                )*
                // Gradients (ChainNetworkGradientsCalculator), then one
                // optimizer step (beginTrainingStep) and the updates from the
                // output layer back (ChainBackPropConnectionWeightUpdater).
                self.$first.gradients(inputs);
                $(self.$next.gradients(&self.$prev.outputs);)*
                optimizer.begin_step();
                self.$last.update(rates, clip, decay, optimizer);
                $(self.$lo.update(rates, clip, decay, optimizer);)*
            }

            type Inference = ($(InferenceDense<V, $act, $din, $dout>,)+);

            fn to_inference(&self) -> Self::Inference {
                ($(self.$idx.to_inference(),)+)
            }

            fn set_from(&mut self, from: &Self::Inference) {
                $(self.$idx.set_from(&from.$idx);)+
            }
        }

        impl<V: Scalar, $($act: Activation<V>,)+ $(const $d: usize,)+> sealed::InferenceLayersImpl
            for ($(InferenceDense<V, $act, $din, $dout>,)+)
        {
            type Inputs = [V; $d0];
            type Outputs = [V; $dn];

            fn feed_forward(&self, inputs: &[V; $d0]) -> [V; $dn] {
                let x = self.$first.feed_forward(inputs);
                $(let x = self.$next.feed_forward(&x);)*
                x
            }
        }
    };
}

impl_layers!([0: A0, D0, D1] first 0, D0; last 0, D1; fwd []; back []; consts [D0, D1]);
impl_layers!([0: A0, D0, D1; 1: A1, D1, D2] first 0, D0; last 1, D2;
    fwd [0 > 1]; back [1 > 0]; consts [D0, D1, D2]);
impl_layers!([0: A0, D0, D1; 1: A1, D1, D2; 2: A2, D2, D3] first 0, D0; last 2, D3;
    fwd [0 > 1, 1 > 2]; back [2 > 1, 1 > 0]; consts [D0, D1, D2, D3]);
impl_layers!([0: A0, D0, D1; 1: A1, D1, D2; 2: A2, D2, D3; 3: A3, D3, D4] first 0, D0; last 3, D4;
    fwd [0 > 1, 1 > 2, 2 > 3]; back [3 > 2, 2 > 1, 1 > 0]; consts [D0, D1, D2, D3, D4]);
impl_layers!([0: A0, D0, D1; 1: A1, D1, D2; 2: A2, D2, D3; 3: A3, D3, D4; 4: A4, D4, D5]
    first 0, D0; last 4, D5;
    fwd [0 > 1, 1 > 2, 2 > 3, 3 > 4]; back [4 > 3, 3 > 2, 2 > 1, 1 > 0];
    consts [D0, D1, D2, D3, D4, D5]);
impl_layers!([0: A0, D0, D1; 1: A1, D1, D2; 2: A2, D2, D3; 3: A3, D3, D4; 4: A4, D4, D5; 5: A5, D5, D6]
    first 0, D0; last 5, D6;
    fwd [0 > 1, 1 > 2, 2 > 3, 3 > 4, 4 > 5]; back [5 > 4, 4 > 3, 3 > 2, 2 > 1, 1 > 0];
    consts [D0, D1, D2, D3, D4, D5, D6]);
impl_layers!([0: A0, D0, D1; 1: A1, D1, D2; 2: A2, D2, D3; 3: A3, D3, D4; 4: A4, D4, D5; 5: A5, D5, D6;
    6: A6, D6, D7]
    first 0, D0; last 6, D7;
    fwd [0 > 1, 1 > 2, 2 > 3, 3 > 4, 4 > 5, 5 > 6]; back [6 > 5, 5 > 4, 4 > 3, 3 > 2, 2 > 1, 1 > 0];
    consts [D0, D1, D2, D3, D4, D5, D6, D7]);
impl_layers!([0: A0, D0, D1; 1: A1, D1, D2; 2: A2, D2, D3; 3: A3, D3, D4; 4: A4, D4, D5; 5: A5, D5, D6;
    6: A6, D6, D7; 7: A7, D7, D8]
    first 0, D0; last 7, D8;
    fwd [0 > 1, 1 > 2, 2 > 3, 3 > 4, 4 > 5, 5 > 6, 6 > 7];
    back [7 > 6, 6 > 5, 5 > 4, 4 > 3, 3 > 2, 2 > 1, 1 > 0];
    consts [D0, D1, D2, D3, D4, D5, D6, D7, D8]);

/// A trainable feed-forward network over a tuple of [`Dense`] layers (C++
/// `NeuralNetwork<..., HiddenLayers<...>, ...>`). See the [module
/// documentation](self) for an example.
///
/// `Opt` is the optimizer: [`Sgd`] (the default) or an adaptive one from
/// [`optimizer`](crate::optimizer), passed to [`with_optimizer`](Self::with_optimizer).
#[derive(Debug)]
pub struct NeuralNetwork<L: Layers, Opt = Sgd> {
    layers: L,
    inputs: L::Inputs,
    learning_rate: L::Value,
    momentum_rate: L::Value,
    acceleration_rate: L::Value,
    gradient_clip: Option<(L::Value, L::Value)>,
    optimizer: Opt,
}

impl<V: Scalar, L: Layers<Value = V> + Default> NeuralNetwork<L, Sgd> {
    /// Build the network, trained with [`Sgd`], and initialise its weights from
    /// `random_weight`, in the C++ order: each layer's inputs and then its bias,
    /// from the input side, then one draw per output neuron (the C++ output
    /// neurons own an unused connection whose initialisation consumes a draw).
    pub fn new(random_weight: impl FnMut() -> V) -> Self {
        Self::with_optimizer(random_weight, Sgd)
    }
}

impl<V: Scalar, L: Layers<Value = V> + Default, Opt: Optimizer<V>> NeuralNetwork<L, Opt> {
    /// As [`new`](NeuralNetwork::new), trained with `optimizer`, for example
    /// [`Adam`](crate::Adam).
    pub fn with_optimizer(mut random_weight: impl FnMut() -> V, optimizer: Opt) -> Self {
        let mut layers = L::default();
        layers.initialize(&mut random_weight);
        for _ in 0..L::OUTPUTS {
            random_weight();
        }
        Self {
            layers,
            inputs: L::zero_inputs(),
            // DefaultNetworkInitializer: 1/4, 1/2, 1/16.
            learning_rate: V::pow2_neg(2),
            momentum_rate: V::pow2_neg(1),
            acceleration_rate: V::pow2_neg(4),
            gradient_clip: None,
            optimizer,
        }
    }
}

impl<V: Scalar, L: Layers<Value = V>, Opt: Optimizer<V>> NeuralNetwork<L, Opt> {
    /// The optimizer, for example to read [`Adam::timestep`](crate::Adam::timestep).
    pub fn optimizer(&self) -> &Opt {
        &self.optimizer
    }

    crate::optimizer::training_settings!(V);

    /// Runs one forward pass and returns the outputs. The network keeps what
    /// [`train`](Self::train) needs of it.
    pub fn feed_forward(&mut self, inputs: &L::Inputs) -> L::Outputs {
        self.inputs = *inputs;
        self.layers.feed_forward(inputs);
        self.layers.outputs()
    }

    /// The outputs for `inputs`, bit for bit those of [`feed_forward`](Self::feed_forward), with
    /// nothing stored: the next training step still sees the latest `feed_forward`.
    pub(crate) fn evaluate(&self, inputs: &L::Inputs) -> L::Outputs {
        self.layers.evaluate(inputs)
    }

    /// The outputs of the latest [`feed_forward`](Self::feed_forward).
    pub fn learned_values(&self) -> L::Outputs {
        self.layers.outputs()
    }

    /// The output layer's pre-activations (the logits) for the latest
    /// [`feed_forward`](Self::feed_forward).
    ///
    /// Recomputed from the layer before the output layer with the sum
    /// `feed_forward` forms, so they match it bit for bit and cost no memory.
    ///
    /// Call it before [`train`](Self::train): training changes the weights it
    /// is recomputed from.
    #[doc(alias = "getOutputPreActivations")]
    pub fn output_pre_activations(&self) -> L::Outputs {
        self.layers.output_pre_activations(&self.inputs)
    }

    /// The index of the largest [output pre-activation](Self::output_pre_activations) for the
    /// latest [`feed_forward`](Self::feed_forward), ties to the lower index.
    ///
    /// Use it, not an argmax of [`learned_values`](Self::learned_values), to
    /// pick a class: the fixed-point sigmoid table is flat beyond ±6, so
    /// confident outputs tie there and an argmax can only take the first.
    ///
    /// Call it before [`train`](Self::train): training changes the weights it
    /// is recomputed from.
    #[doc(alias = "getPredictedClass")]
    pub fn predicted_class(&self) -> usize {
        argmax(self.layers.output_pre_activations(&self.inputs).as_ref())
    }

    /// Mean-squared error of the latest forward pass against `targets`. In a Q format an error
    /// that does not fit is the format's largest value.
    #[doc(alias = "MeanSquaredErrorCalculator")]
    pub fn calculate_error(&self, targets: &L::Outputs) -> V {
        self.layers.calculate_error(targets)
    }

    /// One back-propagation step towards `targets` for the latest forward pass.
    #[doc(alias = "ChainBackPropagationPolicy")]
    pub fn train(&mut self, targets: &L::Outputs) {
        let rates = (
            self.learning_rate,
            self.momentum_rate,
            self.acceleration_rate,
        );
        self.layers.train(
            &self.inputs,
            targets,
            rates,
            self.gradient_clip,
            self.optimizer.weight_decay(),
            &mut self.optimizer,
        );
        // C++ stepLearningRate, after the update.
        self.learning_rate = self.optimizer.next_learning_rate(self.learning_rate);
    }

    /// The layers, to read their weights (`nn.layers().0.weights()`).
    pub fn layers(&self) -> &L {
        &self.layers
    }

    /// The layers, to load weights (`nn.layers_mut().0.set_weights(..)`).
    pub fn layers_mut(&mut self) -> &mut L {
        &mut self.layers
    }

    /// The trained network as an [`InferenceNetwork`]: the same weights and the
    /// same outputs, bit for bit, without the training state.
    pub fn to_inference(&self) -> InferenceNetwork<L::Inference> {
        InferenceNetwork::new(self.layers.to_inference())
    }

    /// Load every weight from an inference network of the same shape, for
    /// example to keep training shipped weights on the device. The optimizer
    /// state and delta weights are left as they are.
    pub fn set_weights(&mut self, from: &InferenceNetwork<L::Inference>) {
        self.layers.set_from(&from.layers);
    }
}

/// A network with one hidden layer: `IN` inputs, `HID` hidden neurons with activation `H` and
/// `OUT` outputs with activation `O`. A short name for the [`NeuralNetwork`] of those two layers.
///
/// ```
/// use tinymind::{MultilayerPerceptron, Q16_16, Relu, Sigmoid};
///
/// let mut net = MultilayerPerceptron::<Q16_16, Relu, Sigmoid, 2, 3, 1>::new(|| Q16_16::ZERO);
/// let (hidden, output) = net.layers_mut();
/// hidden.set_weights(&[[Q16_16::ONE; 3]; 2]);
/// output.set_bias_weights(&[Q16_16::ONE]);
///
/// net.feed_forward(&[Q16_16::from_int(2), Q16_16::ONE]);
/// assert_eq!(net.layers().0.outputs(), [Q16_16::from_int(3); 3]);
/// ```
pub type MultilayerPerceptron<
    V,
    H,
    O,
    const IN: usize,
    const HID: usize,
    const OUT: usize,
    Opt = Sgd,
> = NeuralNetwork<(Dense<V, H, IN, HID>, Dense<V, O, HID, OUT>), Opt>;

/// The weights of a [`MultilayerPerceptron`] alone: what its
/// [`to_inference`](NeuralNetwork::to_inference) returns. A short name for the
/// [`InferenceNetwork`] of its two layers.
///
/// ```
/// use tinymind::{InferenceDense, InferencePerceptron, Q8_8, Sigmoid, Tanh};
///
/// const fn q(x: i32) -> Q8_8 {
///     Q8_8::from_int(x)
/// }
///
/// // XOR by hand: hidden neuron 0 is OR, hidden neuron 1 is AND, and the output is "OR and
/// // not AND".
/// static XOR: InferencePerceptron<Q8_8, Tanh, Sigmoid, 2, 2, 1> = InferencePerceptron::new((
///     InferenceDense::new([[q(4), q(4)], [q(4), q(4)]], [q(-2), q(-6)]),
///     InferenceDense::new([[q(6)], [q(-6)]], [q(-3)]),
/// ));
///
/// let half = Q8_8::from_raw(128);
/// for (a, b, want) in [(0, 0, false), (0, 1, true), (1, 0, true), (1, 1, false)] {
///     let [y] = XOR.feed_forward(&[q(a), q(b)]);
///     assert_eq!(y > half, want);
/// }
/// ```
pub type InferencePerceptron<V, H, O, const IN: usize, const HID: usize, const OUT: usize> =
    InferenceNetwork<(
        InferenceDense<V, H, IN, HID>,
        InferenceDense<V, O, HID, OUT>,
    )>;

/// An inference-only feed-forward network over a tuple of [`InferenceDense`]
/// layers: tinymind (C++)'s `NeuralNetwork<..., HiddenLayers<...>, ...>` with
/// `IsTrainable = false`.
///
/// Train with [`NeuralNetwork`] (on a host or on the device), then ship this:
/// one value per connection, no per-neuron state and no training code. Its
/// outputs are bit-identical to the trainable network's with the same
/// weights. [`feed_forward`](Self::feed_forward) takes `&self`, and
/// [`new`](Self::new) and [`InferenceDense::new`] are `const fn`, so a trained
/// network can be a `static`:
///
/// ```
/// use tinymind::{InferenceDense, InferenceNetwork, Q16_16, Relu, Sigmoid};
///
/// const fn q(x: i32) -> Q16_16 {
///     Q16_16::from_int(x)
/// }
///
/// // 2 inputs -> 2 ReLU -> 2 ReLU -> 1 sigmoid output: XOR by hand (OR minus
/// // twice AND, then a margin). Weights from `NeuralNetwork::to_inference`
/// // go here the same way.
/// static XOR: InferenceNetwork<(
///     InferenceDense<Q16_16, Relu, 2, 2>,
///     InferenceDense<Q16_16, Relu, 2, 2>,
///     InferenceDense<Q16_16, Sigmoid, 2, 1>,
/// )> = InferenceNetwork::new((
///     InferenceDense::new([[q(1), q(1)], [q(1), q(1)]], [q(0), q(-1)]), // [OR-ish, AND]
///     InferenceDense::new([[q(1), q(0)], [q(-2), q(0)]], [q(0), q(0)]), // OR - 2 AND
///     InferenceDense::new([[q(8)], [q(0)]], [q(-4)]),
/// ));
///
/// let half = Q16_16::from_raw(1 << 15);
/// for (a, b, want) in [(0, 0, false), (0, 1, true), (1, 0, true), (1, 1, false)] {
///     let [y] = XOR.feed_forward(&[q(a), q(b)]);
///     assert_eq!(y > half, want);
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InferenceNetwork<L> {
    /// The layers, first to last.
    pub layers: L,
}

impl<L> InferenceNetwork<L> {
    /// A network over these layers.
    pub const fn new(layers: L) -> Self {
        Self { layers }
    }
}

impl<L: InferenceLayers> InferenceNetwork<L> {
    /// One forward pass: the output layer's activations. Nothing is kept
    /// between calls.
    pub fn feed_forward(&self, inputs: &L::Inputs) -> L::Outputs {
        self.layers.feed_forward(inputs)
    }
}

/// The first index of the largest value (later equal values lose, as in C++
/// `getPredictedClass`); 0 for an empty slice. Comparisons with a NaN are false, so a later
/// NaN is never taken and a first one always is.
pub(crate) fn argmax<V: PartialOrd>(values: &[V]) -> usize {
    let mut best = 0;
    for (o, v) in values.iter().enumerate().skip(1) {
        if values.get(best).is_some_and(|b| v > b) {
            best = o;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activation::{Linear, Relu, Sigmoid, Tanh};
    use crate::rand::GlibcRand;
    use crate::{Q8_8, Q16_16};

    /// Within +-1.0 (`one` is the format's 1.0 in raw units).
    fn unit(r: i32, one: i32) -> i32 {
        r % (2 * one + 1) - one
    }

    /// The inference network built from a trainable one gives the trainable
    /// network's outputs bit for bit, for random weights and inputs. `raw` maps
    /// a random `i32` to a value; `wide` draws from the whole storage range, so
    /// that sums leave the format too.
    fn same_outputs<V, H, O, const IN: usize, const HID: usize, const OUT: usize>(
        raw: impl Fn(i32) -> V,
        seed: u32,
    ) where
        V: Scalar + PartialEq + core::fmt::Debug,
        H: Activation<V>,
        O: Activation<V>,
    {
        let mut rng = GlibcRand::new(seed);
        for trial in 0..50 {
            let mut nn = MultilayerPerceptron::<V, H, O, IN, HID, OUT>::new(|| raw(rng.next_i32()));
            let frozen = nn.to_inference();
            for _ in 0..20 {
                let input: [V; IN] = core::array::from_fn(|_| raw(rng.next_i32()));
                // `evaluate` (no state change) agrees with `feed_forward` too.
                let evaluated = nn.evaluate(&input);
                assert_eq!(nn.feed_forward(&input), nn.learned_values());
                assert_eq!(
                    frozen.feed_forward(&input),
                    nn.learned_values(),
                    "trial {trial}"
                );
                assert_eq!(evaluated, nn.learned_values(), "trial {trial}");
                // The pre-activations reproduce the output layer bit for bit,
                // and the predicted class is their argmax.
                let pre = nn.output_pre_activations();
                assert_eq!(pre.map(O::activate), nn.learned_values(), "trial {trial}");
                assert_eq!(nn.predicted_class(), argmax(&pre), "trial {trial}");
            }
        }
    }

    /// A value within +-2.0 (`one` is the format's 1.0 in raw units).
    fn small(r: i32, one: i32) -> i32 {
        r % (4 * one + 1) - 2 * one
    }

    #[test]
    fn inference_matches_trainable_q16_16() {
        let small_q = |r: i32| Q16_16::from_raw(small(r, 1 << 16));
        let wide_q = |r: i32| Q16_16::from_raw(r.wrapping_mul(2_654_435_761u32 as i32));
        same_outputs::<Q16_16, Tanh, Sigmoid, 2, 4, 1>(small_q, 1);
        same_outputs::<Q16_16, Relu, Sigmoid, 4, 8, 3>(small_q, 2);
        same_outputs::<Q16_16, Tanh, Sigmoid, 2, 4, 1>(wide_q, 3);
        same_outputs::<Q16_16, Relu, Sigmoid, 4, 8, 3>(wide_q, 4);
    }

    #[cfg(feature = "std")]
    #[test]
    fn inference_matches_trainable_f64() {
        let small_f = |r: i32| f64::from(small(r, 1 << 16)) / 65536.0;
        same_outputs::<f64, Relu, Sigmoid, 2, 4, 3>(small_f, 9);
        same_outputs::<f64, Tanh, Sigmoid, 4, 8, 3>(small_f, 10);
    }

    /// One hidden unit at ReLU(1) = 1 drives logits of 7, 9 and 0. The sigmoid
    /// table is flat beyond 5.875, so outputs 0 and 1 read the same value and
    /// an argmax over them takes output 0; the logits say 1 (C++
    /// `predicted_class_separates_outputs_the_sigmoid_table_ties`).
    #[test]
    fn predicted_class_separates_outputs_the_sigmoid_table_ties() {
        let q = Q16_16::from_int;
        let mut nn = MultilayerPerceptron::<Q16_16, Relu, Sigmoid, 2, 4, 3>::new(|| q(0));
        let (hidden, output) = nn.layers_mut();
        hidden.set_bias_weights(&[q(1), q(0), q(0), q(0)]);
        output.set_weights(&[[q(7), q(9), q(0)], [q(0); 3], [q(0); 3], [q(0); 3]]);

        let learned = nn.feed_forward(&[Q16_16::from_raw(1 << 15), Q16_16::from_raw(-(1 << 15))]);
        assert_eq!(nn.output_pre_activations(), [q(7), q(9), q(0)]);
        assert_eq!(learned[0], learned[1]);
        assert_eq!(argmax(&learned), 0);
        assert_eq!(nn.predicted_class(), 1);
    }

    #[test]
    fn inference_matches_trainable_q8_8() {
        let small_q = |r: i32| Q8_8::from_raw(small(r, 1 << 8) as i16);
        let wide_q = |r: i32| Q8_8::from_raw(r as i16);
        same_outputs::<Q8_8, Tanh, Sigmoid, 2, 4, 1>(small_q, 5);
        same_outputs::<Q8_8, Relu, Sigmoid, 4, 8, 3>(small_q, 6);
        same_outputs::<Q8_8, Tanh, Sigmoid, 2, 4, 1>(wide_q, 7);
        same_outputs::<Q8_8, Relu, Sigmoid, 4, 8, 3>(wide_q, 8);
    }

    /// Mid-training weights convert too, and `set_weights` loads them back.
    #[test]
    fn train_freeze_and_reload() {
        type Net = MultilayerPerceptron<Q16_16, Tanh, Sigmoid, 2, 4, 1>;
        let mut rng = GlibcRand::new(9);
        let mut nn = Net::new(|| Q16_16::from_raw(small(rng.next_i32(), 1 << 16)));
        let samples = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)];
        for step in 0..2000 {
            let (a, b, y) = samples[step % 4];
            nn.feed_forward(&[Q16_16::from_int(a), Q16_16::from_int(b)]);
            nn.train(&[Q16_16::from_int(y)]);
        }
        let frozen = nn.to_inference();
        for (a, b, _) in samples {
            let input = [Q16_16::from_int(a), Q16_16::from_int(b)];
            assert_eq!(frozen.feed_forward(&input), nn.feed_forward(&input));
        }

        let mut other = Net::new(|| Q16_16::ZERO);
        other.set_weights(&frozen);
        assert_eq!(other.to_inference(), frozen);
        assert_eq!(other.layers().0.weights(), frozen.layers.0.weights);
        assert_eq!(
            other.layers().1.bias_weights(),
            frozen.layers.1.bias_weights
        );
    }

    /// The sizes that `docs/xor.md` and `docs/fine-tuning.md` quote. An
    /// inference-only network is one value per connection.
    #[test]
    fn sizes_are_the_documented_ones() {
        use core::mem::size_of;
        type Trainable<V, const I: usize, const H: usize, const O: usize> =
            MultilayerPerceptron<V, Tanh, Sigmoid, I, H, O>;
        type Inference<V, const I: usize, const H: usize, const O: usize> =
            InferencePerceptron<V, Tanh, Sigmoid, I, H, O>;
        assert_eq!(size_of::<Trainable<Q8_8, 2, 3, 1>>(), 136);
        assert_eq!(size_of::<Trainable<Q8_8, 2, 5, 1>>(), 208);
        assert_eq!(size_of::<Trainable<Q16_16, 2, 4, 1>>(), 344);
        assert_eq!(size_of::<Trainable<Q16_16, 4, 8, 3>>(), 1_200);
        assert_eq!(size_of::<Trainable<Q16_16, 128, 32, 6>>(), 70_056);
        assert_eq!(size_of::<Inference<Q8_8, 2, 3, 1>>(), 26);
        assert_eq!(size_of::<Inference<Q8_8, 2, 5, 1>>(), 42);
        assert_eq!(size_of::<Inference<Q16_16, 2, 4, 1>>(), 68);
        assert_eq!(size_of::<Inference<Q16_16, 4, 8, 3>>(), 268);
        assert_eq!(size_of::<Inference<Q16_16, 128, 32, 6>>(), 17_304);
    }

    /// The output layer's activation `O` applied to the pre-activations gives
    /// `learned_values` bit for bit, and the predicted class is their argmax.
    fn pre_activations_reproduce_outputs<V, O, L, const N: usize>(
        mut net: NeuralNetwork<L>,
        mut input: impl FnMut() -> L::Inputs,
    ) where
        V: Scalar + PartialEq + core::fmt::Debug,
        O: Activation<V>,
        L: Layers<Value = V, Outputs = [V; N]>,
    {
        for sample in 0..200 {
            net.feed_forward(&input());
            let pre = net.output_pre_activations();
            assert_eq!(
                pre.map(O::activate),
                net.learned_values(),
                "sample {sample}"
            );
            assert_eq!(net.predicted_class(), argmax(&pre), "sample {sample}");
        }
    }

    #[test]
    fn pre_activations_reproduce_outputs_for_every_depth() {
        // Weights over the whole storage range, so that sums leave the format.
        let wide = |r: i32| Q16_16::from_raw(r.wrapping_mul(2_654_435_761u32 as i32));
        let q8 = |r: i32| Q8_8::from_raw(unit(r, 4 << 8) as i16);
        let mut w = GlibcRand::new(21);
        let mut x = GlibcRand::new(22);

        let one = NeuralNetwork::<(Dense<Q16_16, Sigmoid, 3, 4>,)>::new(|| wide(w.next_i32()));
        pre_activations_reproduce_outputs::<_, Sigmoid, _, 4>(one, || {
            core::array::from_fn(|_| wide(x.next_i32()))
        });

        let three = NeuralNetwork::<(
            Dense<Q8_8, Relu, 2, 5>,
            Dense<Q8_8, Tanh, 5, 4>,
            Dense<Q8_8, Sigmoid, 4, 3>,
        )>::new(|| q8(w.next_i32()));
        pre_activations_reproduce_outputs::<_, Sigmoid, _, 3>(three, || {
            core::array::from_fn(|_| q8(x.next_i32()))
        });

        let linear =
            NeuralNetwork::<(Dense<Q16_16, Relu, 2, 6>, Dense<Q16_16, Linear, 6, 2>)>::new(|| {
                wide(w.next_i32())
            });
        pre_activations_reproduce_outputs::<_, Linear, _, 2>(linear, || {
            core::array::from_fn(|_| wide(x.next_i32()))
        });
    }

    #[test]
    fn linear_and_clip() {
        use crate::activation::Linear;
        let x = Q8_8::from_raw(-300);
        assert_eq!(<Linear as Activation<Q8_8>>::activate(x), x);
        assert_eq!(<Linear as Activation<Q8_8>>::derivative(x), Q8_8::ONE);
        let range = (Q16_16::from_int(-1), Q16_16::ONE);
        let clip = |g: i32| crate::connection::clip_gradient(Q16_16::from_int(g), range);
        assert_eq!(clip(5), Q16_16::ONE);
        assert_eq!(clip(-5), Q16_16::from_int(-1));
        assert_eq!(clip(0), Q16_16::ZERO);
        // An inverted range does not panic: max wins above it, min below.
        let inverted = (Q16_16::ONE, Q16_16::ZERO);
        assert_eq!(
            crate::connection::clip_gradient(Q16_16::from_int(3), inverted),
            Q16_16::ZERO
        );
    }

    /// Setters and getters round-trip; the training state is untouched.
    #[test]
    fn weights_round_trip() {
        let mut net =
            NeuralNetwork::<(Dense<Q16_16, Relu, 2, 3>, Dense<Q16_16, Sigmoid, 3, 1>)>::new(|| {
                Q16_16::ZERO
            });
        let w = [[Q16_16::ONE; 3], [Q16_16::from_int(-2); 3]];
        net.layers_mut().0.set_weights(&w);
        net.layers_mut().1.set_bias_weights(&[Q16_16::from_int(3)]);
        assert_eq!(net.layers().0.weights(), w);
        assert_eq!(net.layers().1.bias_weights(), [Q16_16::from_int(3)]);
    }
}
