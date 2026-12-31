//! Recurrent networks, which read a sequence one step at a time. Ported from
//! tinymind (C++)'s `cpp/neuralnet.hpp`.
//!
//! | Network | Its hidden layer | C++ |
//! |---|---|---|
//! | [`LstmNetwork`] | LSTM cells, four gates each | `LstmNeuralNetwork` |
//! | [`GruNetwork`] | Gated recurrent units, three gates each | `GruNeuralNetwork` |
//! | [`ElmanNetwork`] | A layer that also reads its own last outputs, `h[t] = H(W x[t] + b + U h[t-1])` | `ElmanNeuralNetwork` |
//! | [`InferenceElman`] | A trained Elman network's weights alone, to deploy | `ElmanNeuralNetwork`, not trainable |
//!
//! # Running and training
//!
//! 1. [`feed_forward`](LstmNetwork::feed_forward) takes one input vector, updates the
//!    hidden state and produces the outputs of that step.
//! 2. [`train`](LstmNetwork::train), called after a step's forward pass, trains on that
//!    step's error.
//! 3. [`reset_state`](LstmNetwork::reset_state) clears the state between independent
//!    sequences.
//!
//! Training goes one step back in time, as in the C++ (truncated back-propagation
//! through time). The network learns to use what its state already carries, but no step
//! is trained to store something that only a later step needs. A task like "repeat the
//! previous input" is therefore learned poorly, unless the target of the step that reads
//! an input also depends on it.
//!
//! To train a network on its own predictions,
//! [`ScheduledSampling`](crate::training::ScheduledSampling) picks each step's input.
//!
//! # The LSTM's gates
//!
//! Each of the `HID` hidden cells has four gates, each with its own weights
//! from the inputs, the input bias and the previous step's hidden outputs:
//!
//! ```text
//! candidate = H(W_c x + b_c + U_c h[t-1])       (H: the cell activation, usually Tanh)
//! input     = sigmoid(W_i x + b_i + U_i h[t-1])
//! forget    = sigmoid(W_f x + b_f + U_f h[t-1])
//! output    = sigmoid(W_o x + b_o + U_o h[t-1])
//! c[t] = forget * c[t-1] + candidate * input
//! h[t] = tanh(c[t]) * output
//! ```
//!
//! The weight getters and setters index gates in that order
//! ([`GATE_CANDIDATE`], [`GATE_INPUT`], [`GATE_FORGET`], [`GATE_OUTPUT`]); the
//! C++ stores gate `g` of hidden cell `n` as connection `n * 4 + g`. The
//! hidden outputs feed an output layer with activation `O`.
//!
//! ```
//! use tinymind::recurrent::LstmNetwork;
//! use tinymind::{Q16_16, Sigmoid, Tanh};
//!
//! // 1 input -> 4 LSTM cells -> 1 sigmoid output. Each sequence is 8 values
//! // of +0.5 or -0.5; the output should be 1 once a positive value has
//! // appeared in the sequence, 0 before.
//! let mut seed = 3u32;
//! let mut nn = LstmNetwork::<Q16_16, Tanh, Sigmoid, 1, 4, 1>::new(|| {
//!     seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
//!     Q16_16::from_raw((seed >> 16) as i32 % 16_385 - 8_192)
//! });
//! let half = Q16_16::ONE / Q16_16::from_int(2);
//! let neg = Q16_16::ZERO - half;
//! let mut bits = 1u32;
//! for _ in 0..1000 {
//!     nn.reset_state();
//!     let mut seen = false;
//!     for _ in 0..8 {
//!         bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
//!         let x = if bits >> 30 == 3 { half } else { neg }; // positive 1 time in 4
//!         seen |= x > Q16_16::ZERO;
//!         nn.feed_forward(&[x]);
//!         nn.train(&[if seen { Q16_16::ONE } else { Q16_16::ZERO }]);
//!     }
//! }
//! nn.reset_state();
//! let outputs = [neg, neg, half, neg, neg].map(|x| {
//!     nn.feed_forward(&[x]);
//!     nn.learned_values()[0]
//! });
//! assert!(outputs[..2].iter().all(|&y| y < half));
//! assert!(outputs[2..].iter().all(|&y| y > half));
//! ```
//!
//! # Value types and options
//!
//! For [`LstmNetwork`] and [`GruNetwork`] the value type is any [`Scalar`] that has
//! [`Tanh`](crate::Tanh) and [`Sigmoid`](crate::Sigmoid): `Q16_16` and `Q8_8`, plain or in
//! [`Saturating`](crate::Saturating), their round-up forms
//! ([`QValueRoundUp`](crate::QValueRoundUp)), and `f32` and `f64` with the `std` or `libm`
//! feature. The Elman networks need only the activations that you give them.
//!
//! The three trainable networks use SGD with momentum by default. Adam or RMSprop
//! ([`crate::optimizer`]), gradient clipping, and L2 weight decay and a learning-rate
//! schedule ([`crate::training`]; in the C++ for fixed point only) are optional. Every
//! result is bit-identical to the C++ network with the same initial weights.
//!
//! To pick a class, rank the output logits with `predicted_class()`
//! (`output_pre_activations()` returns them) rather than `learned_values()`:
//! the fixed-point sigmoid table is flat beyond ±6, so confident outputs tie.
//! ([`InferenceElman`] returns only the activated outputs.)

use core::marker::PhantomData;

use crate::activation::Activation;
use crate::neuralnet::{Connection, Neuron, argmax};
use crate::optimizer::{Optimizer, Sgd, update_all};
use crate::qformat::Scalar;
use crate::training::decay_weights;

mod cells;
mod inference;

pub use cells::{
    Cell, CellKind, Elman, GATE_CANDIDATE, GATE_FORGET, GATE_INPUT, GATE_OUTPUT,
    GRU_GATE_CANDIDATE, GRU_GATE_RESET, GRU_GATE_UPDATE, GRU_GATES, GatedCell, Gru, LSTM_GATES,
    Lstm,
};
pub use inference::InferenceElman;

/// An LSTM network: `IN` inputs -> `HID` LSTM cells (cell candidate
/// activation `H`) -> `OUT` outputs (activation `O`).
///
/// C++: `LstmNeuralNetwork<ValueType, IN, HiddenLayers<HID>, OUT,
/// TransferFunctions>` with `H` and `O` the transfer functions' hidden and
/// output activations. See the [module documentation](crate::recurrent) for the cell
/// equations and an example.
pub type LstmNetwork<V, H, O, const IN: usize, const HID: usize, const OUT: usize, Opt = Sgd> =
    RecurrentNetwork<V, Lstm<H>, O, IN, HID, OUT, LSTM_GATES, Opt>;

/// A GRU network: `IN` inputs -> `HID` GRU cells -> `OUT` outputs (activation
/// `O`).
///
/// C++: `GruNeuralNetwork<ValueType, IN, HiddenLayers<HID>, OUT,
/// TransferFunctions>` with `O` the transfer functions' output activation.
/// The cells use sigmoid gates and a tanh candidate whatever the transfer
/// functions' hidden activation, as in the C++, so the network has no `H`.
/// Each cell computes (the reset-after variant: the reset gate scales the
/// candidate's recurrent term)
///
/// ```text
/// z = sigmoid(W_z x + b_z + U_z h[t-1])          update gate
/// r = sigmoid(W_r x + b_r + U_r h[t-1])          reset gate
/// n = tanh(W_n x + b_n + r * (U_n h[t-1]))       candidate
/// h[t] = h[t-1] + z * (n - h[t-1])               = (1 - z) h[t-1] + z n
/// ```
///
/// This is not PyTorch's `nn.GRU` convention: PyTorch's z is this `1 - z`,
/// and its candidate has a second bias inside the reset gate's product,
/// which this cell does not have.
///
/// The weight getters and setters index gates as [`GRU_GATE_UPDATE`],
/// [`GRU_GATE_RESET`] and [`GRU_GATE_CANDIDATE`]; the C++ stores gate `g` of
/// hidden cell `n` as connection `n * 3 + g`. [`train`](RecurrentNetwork::train)
/// back-propagates one step back in time.
///
/// ```
/// use tinymind::recurrent::GruNetwork;
/// use tinymind::{QValueRoundUp, Sigmoid};
///
/// // XOR with the state reset before every sample, as tinymind (C++)'s
/// // gru_xor example trains it (round-up Q16.16).
/// type Q = QValueRoundUp<i32, 16>;
/// let mut seed = 1u32;
/// let mut nn = GruNetwork::<Q, Sigmoid, 2, 8, 1>::new(|| {
///     seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
///     Q::from_raw((seed >> 8) as i32 % 65_537 - 32_768) // [-0.5, 0.5]
/// });
/// nn.set_learning_rate(Q::ONE / Q::from_int(2));
/// nn.set_gradient_clip(Some((Q::from_int(-1), Q::ONE)));
/// let mut bits = 7u32;
/// for _ in 0..20_000 {
///     bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
///     let (x, y) = (bits >> 31, (bits >> 30) & 1);
///     nn.reset_state();
///     nn.feed_forward(&[Q::from_int(x as i32), Q::from_int(y as i32)]);
///     let target = [Q::from_int((x ^ y) as i32)];
///     if !nn.calculate_error(&target).is_within_zero_tolerance() {
///         nn.train(&target);
///     }
/// }
/// for (x, y) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
///     nn.reset_state();
///     nn.feed_forward(&[Q::from_int(x), Q::from_int(y)]);
///     let predicted = nn.learned_values()[0] > Q::ONE / Q::from_int(2);
///     assert_eq!(predicted, x != y, "{x} ^ {y}");
/// }
/// ```
pub type GruNetwork<V, O, const IN: usize, const HID: usize, const OUT: usize, Opt = Sgd> =
    RecurrentNetwork<V, Gru, O, IN, HID, OUT, GRU_GATES, Opt>;

/// An Elman network: `IN` inputs -> `HID` hidden neurons (activation `H`),
/// each also fed the previous step's hidden outputs -> `OUT` outputs
/// (activation `O`).
///
/// C++: `ElmanNeuralNetwork<ValueType, IN, HID, OUT, TransferFunctions>` (a
/// `RecurrentNeuralNetwork` with recurrent connection depth 1), with `H` and
/// `O` the transfer functions' hidden and output activations. Each step
/// computes
///
/// ```text
/// h[t] = H(W x + b + U h[t-1])
/// y[t] = O(V h[t] + c)
/// ```
///
/// [`train`](RecurrentNetwork::train) back-propagates one step back in time, as
/// every network here does: U is trained with h[t-1] as an input.
///
/// ```
/// use tinymind::recurrent::ElmanNetwork;
/// use tinymind::{QValueRoundUp, Sigmoid, Tanh};
///
/// // Temporal XOR: the target is the current input bit XOR the previous one,
/// // so the network has to remember one step. Round-up Q16.16, as tinymind
/// // (C++)'s elman_temporal_xor example trains it.
/// type Q = QValueRoundUp<i32, 16>;
/// let mut seed = 5u32;
/// let mut nn = ElmanNetwork::<Q, Tanh, Sigmoid, 1, 8, 1>::new(|| {
///     seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
///     Q::from_raw((seed >> 8) as i32 % 65_537 - 32_768) // [-0.5, 0.5]
/// });
/// nn.set_learning_rate(Q::from_raw(6_553)); // 0.1
/// nn.set_gradient_clip(Some((Q::from_int(-1), Q::ONE)));
/// let mut bits = 1u32;
/// let mut next_bit = || {
///     bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
///     bits >> 31
/// };
/// let mut previous = 0;
/// for _ in 0..60_000 {
///     let bit = next_bit();
///     nn.feed_forward(&[Q::from_int(bit as i32)]);
///     let target = [Q::from_int((bit ^ previous) as i32)];
///     if !nn.calculate_error(&target).is_within_zero_tolerance() {
///         nn.train(&target);
///     }
///     previous = bit;
/// }
/// let mut correct = 0;
/// for _ in 0..200 {
///     let bit = next_bit();
///     nn.feed_forward(&[Q::from_int(bit as i32)]);
///     let predicted = u32::from(nn.learned_values()[0] > Q::ONE / Q::from_int(2));
///     correct += u32::from(predicted == bit ^ previous);
///     previous = bit;
/// }
/// assert!(correct > 190, "{correct} of 200");
/// ```
pub type ElmanNetwork<V, H, O, const IN: usize, const HID: usize, const OUT: usize, Opt = Sgd> =
    RecurrentNetwork<V, Elman<H>, O, IN, HID, OUT, 1, Opt>;

/// A neuron feeding every gate of every cell (`G` gates: 4 for an LSTM, 3 for a GRU, 1
/// for an Elman neuron): an input, the input bias, or one of the previous
/// step's hidden outputs (C++ `TrainableNeuron` with `HID * G` connections,
/// connection `n * G + g` = `connections[n][g]`).
#[derive(Clone, Copy, Debug)]
struct GatedNeuron<V, const HID: usize, const G: usize> {
    output: V,
    connections: [[Connection<V>; G]; HID],
}

impl<V: Scalar, const HID: usize, const G: usize> GatedNeuron<V, HID, G> {
    fn new() -> Self {
        Self {
            output: V::ZERO,
            connections: [[Connection::default(); G]; HID],
        }
    }

    /// C++ `TrainableNeuron::initializeWeights`: one draw per connection in
    /// connection order (cell, then gate), then zero delta weights.
    fn initialize_weights(&mut self, random_weight: &mut impl FnMut() -> V) {
        for c in self.connections.iter_mut().flatten() {
            c.weight = random_weight();
        }
        for c in self.connections.iter_mut().flatten() {
            c.set_delta_weight(V::ZERO);
        }
    }

    /// Adds this neuron's contribution to every gate's sum, `output * weight`,
    /// in the C++ order (each target's sum runs over the source neurons in
    /// order, so iterating sources on the outside keeps it).
    fn accumulate(&self, sums: &mut [[V; G]; HID]) {
        for (cell_sums, cell_connections) in sums.iter_mut().zip(&self.connections) {
            for (sum, c) in cell_sums.iter_mut().zip(cell_connections) {
                *sum += self.output * c.weight;
            }
        }
    }

    /// Sets each connection's gradient to this neuron's output times the delta of the
    /// gate it leads to (C++ `calculateAndUpdateGradientsGated`).
    fn set_gradients(&mut self, deltas: &[[V; G]; HID]) {
        let output = self.output;
        for (cell_connections, cell_deltas) in self.connections.iter_mut().zip(deltas) {
            for (c, &delta) in cell_connections.iter_mut().zip(cell_deltas) {
                c.gradient = output * delta;
            }
        }
    }

    fn weights(&self) -> [[V; G]; HID] {
        self.connections.map(|cell| cell.map(|c| c.weight))
    }

    fn set_weights(&mut self, weights: &[[V; G]; HID]) {
        for (cell_connections, cell_weights) in self.connections.iter_mut().zip(weights) {
            for (c, &w) in cell_connections.iter_mut().zip(cell_weights) {
                c.weight = w;
            }
        }
    }
}

/// A hidden cell: its output h, what its kind keeps, its gates' deltas, and its
/// connections to the output layer.
#[derive(Clone, Copy, Debug)]
struct HiddenCell<V, State, const OUT: usize, const G: usize> {
    output: V,
    state: State,
    gate_deltas: [V; G],
    connections: [Connection<V>; OUT],
}

/// A recurrent network: `IN` inputs -> `HID` hidden cells of kind `C`, each also fed the
/// previous step's hidden outputs -> `OUT` outputs (activation `O`).
///
/// Name it as [`LstmNetwork`], [`GruNetwork`] or [`ElmanNetwork`]; the
/// [module documentation](self) has an example. `G` is the number of gates of a cell.
///
/// `Opt` is the optimizer: [`Sgd`] (the default) or an adaptive one from
/// [`optimizer`](crate::optimizer), passed to
/// [`with_optimizer`](Self::with_optimizer).
pub struct RecurrentNetwork<
    V,
    C,
    O,
    const IN: usize,
    const HID: usize,
    const OUT: usize,
    const G: usize,
    Opt = Sgd,
> where
    V: Scalar,
    C: CellKind,
{
    input: [GatedNeuron<V, HID, G>; IN],
    input_bias: GatedNeuron<V, HID, G>,
    hidden: [HiddenCell<V, C::State<V>, OUT, G>; HID],
    hidden_bias: Neuron<V, OUT>,
    /// Output neurons own one connection that is never used, as in the C++,
    /// whose initialisation consumes a random draw.
    output: [Neuron<V, 1>; OUT],
    /// The previous step's hidden outputs, h[t-1] (C++ recurrent layer), and
    /// their connections to every gate.
    recurrent: [GatedNeuron<V, HID, G>; HID],
    learning_rate: V,
    momentum_rate: V,
    acceleration_rate: V,
    gradient_clip: Option<(V, V)>,
    optimizer: Opt,
    activations: PhantomData<fn() -> (C, O)>,
}

impl<V, C, O, const IN: usize, const HID: usize, const OUT: usize, const G: usize>
    RecurrentNetwork<V, C, O, IN, HID, OUT, G, Sgd>
where
    V: Scalar,
    C: Cell<V, G>,
    O: Activation<V>,
{
    /// Build the network, trained with [`Sgd`], and initialise its weights from
    /// `random_weight`, in the C++ constructor's order: each input's
    /// connections, the input bias's, each hidden cell's connections to the
    /// outputs, the hidden bias's, the output neurons' (one unused each), and
    /// last each recurrent connection.
    pub fn new(random_weight: impl FnMut() -> V) -> Self {
        Self::with_optimizer(random_weight, Sgd)
    }
}

impl<V, C, O, const IN: usize, const HID: usize, const OUT: usize, const G: usize, Opt>
    RecurrentNetwork<V, C, O, IN, HID, OUT, G, Opt>
where
    V: Scalar,
    C: Cell<V, G>,
    O: Activation<V>,
    Opt: Optimizer<V>,
{
    /// As [`new`](RecurrentNetwork::new), trained with `optimizer`, for example
    /// [`Adam`](crate::Adam).
    pub fn with_optimizer(mut random_weight: impl FnMut() -> V, optimizer: Opt) -> Self {
        let mut nn = Self {
            input: [GatedNeuron::new(); IN],
            input_bias: GatedNeuron::new(),
            hidden: [HiddenCell {
                output: V::ZERO,
                state: C::start(),
                gate_deltas: [V::ZERO; G],
                connections: [Connection::default(); OUT],
            }; HID],
            hidden_bias: Neuron::default(),
            output: [Neuron::default(); OUT],
            recurrent: [GatedNeuron::new(); HID],
            // DefaultNetworkInitializer: 1/4, 1/2, 1/16.
            learning_rate: V::pow2_neg(2),
            momentum_rate: V::pow2_neg(1),
            acceleration_rate: V::pow2_neg(4),
            gradient_clip: None,
            optimizer,
            activations: PhantomData,
        };
        nn.input_bias.output = V::ONE;
        nn.hidden_bias.output = V::ONE;

        for n in &mut nn.input {
            n.initialize_weights(&mut random_weight);
        }
        nn.input_bias.initialize_weights(&mut random_weight);
        for cell in &mut nn.hidden {
            for c in &mut cell.connections {
                c.weight = random_weight();
            }
            for c in &mut cell.connections {
                c.set_delta_weight(V::ZERO);
            }
        }
        nn.hidden_bias.initialize_weights(&mut random_weight);
        for n in &mut nn.output {
            n.initialize_weights(&mut random_weight);
        }
        for n in &mut nn.recurrent {
            n.initialize_weights(&mut random_weight);
        }
        nn
    }
    /// Replace the learning rate (default `2^-2`, tinymind (C++)'s
    /// `DefaultNetworkInitializer`).
    pub fn set_learning_rate(&mut self, rate: V) {
        self.learning_rate = rate;
    }
    /// Replace the momentum rate (default `2^-1`).
    pub fn set_momentum_rate(&mut self, rate: V) {
        self.momentum_rate = rate;
    }
    /// Replace the acceleration rate, the weight on the delta weight from two
    /// steps back (default `2^-4`).
    pub fn set_acceleration_rate(&mut self, rate: V) {
        self.acceleration_rate = rate;
    }
    /// Clip each weight's and bias weight's gradient to `[min, max]` before
    /// the update, or `None` (the default) to leave gradients alone. C++
    /// `GradientClipByValue<ValueType>` is `Some((-1.0, 1.0))`.
    pub fn set_gradient_clip(&mut self, range: Option<(V, V)>) {
        self.gradient_clip = range;
    }
    /// The learning rate the next training step will use: the one set with
    /// [`set_learning_rate`](Self::set_learning_rate), as a
    /// [`Scheduled`](crate::training::Scheduled) optimizer has decayed it so far.
    pub fn learning_rate(&self) -> V {
        self.learning_rate
    }
    /// Clear the recurrent state, so the next [`feed_forward`](Self::feed_forward) starts a
    /// new sequence (C++ `resetState`). Weights and optimizer state are kept.
    pub fn reset_state(&mut self) {
        for cell in &mut self.hidden {
            cell.output = V::ZERO;
            C::reset(&mut cell.state);
        }
        for r in &mut self.recurrent {
            r.output = V::ZERO;
        }
    }

    /// One time step: load `inputs`, latch the previous step's hidden outputs
    /// as h[t-1], update every cell and compute the outputs. Read them with
    /// [`learned_values`](Self::learned_values).
    pub fn feed_forward(&mut self, inputs: &[V; IN]) {
        for (neuron, &value) in self.input.iter_mut().zip(inputs) {
            neuron.output = value;
        }
        // C++ latchPreviousOutputs: every cell reads the same h[t-1].
        for (r, cell) in self.recurrent.iter_mut().zip(&self.hidden) {
            r.output = cell.output;
        }

        let mut input_sums = [[V::ZERO; G]; HID];
        for neuron in &self.input {
            neuron.accumulate(&mut input_sums);
        }
        let mut recurrent_sums = [[V::ZERO; G]; HID];
        for neuron in &self.recurrent {
            neuron.accumulate(&mut recurrent_sums);
        }

        let bias = self.input_bias.output;
        for (((cell, bias_connections), input_sums), &recurrent) in self
            .hidden
            .iter_mut()
            .zip(&self.input_bias.connections)
            .zip(&input_sums)
            .zip(&recurrent_sums)
        {
            // Each gate's sum: bias term, then the inputs. The cell adds h[t-1].
            let mut sums = [V::ZERO; G];
            for ((sum, c), &x) in sums.iter_mut().zip(bias_connections).zip(input_sums) {
                *sum = bias * c.weight;
                *sum += x;
            }
            cell.output = C::step(&mut cell.state, cell.output, sums, recurrent);
        }

        let sums = self.output_pre_activations();
        for (neuron, sum) in self.output.iter_mut().zip(sums) {
            neuron.output = O::activate(sum);
        }
    }

    /// The output-layer activations from the latest
    /// [`feed_forward`](Self::feed_forward).
    pub fn learned_values(&self) -> [V; OUT] {
        self.output.map(|n| n.output)
    }
    /// The output layer's pre-activations (the logits) for the latest
    /// [`feed_forward`](Self::feed_forward) (C++ `getOutputPreActivations`):
    /// `bias term + (0 + sum of h * w)`, the sum `feed_forward` forms (it
    /// calls this), recomputed from the hidden outputs at no memory cost.
    ///
    /// Call it before [`train`](Self::train): training changes the weights it
    /// is recomputed from.
    pub fn output_pre_activations(&self) -> [V; OUT] {
        let mut layer_sums = [V::ZERO; OUT];
        for cell in &self.hidden {
            for (sum, c) in layer_sums.iter_mut().zip(&cell.connections) {
                *sum += cell.output * c.weight;
            }
        }
        let bias = self.hidden_bias.output;
        for (sum, c) in layer_sums.iter_mut().zip(&self.hidden_bias.connections) {
            let mut total = bias * c.weight;
            total += *sum;
            *sum = total;
        }
        layer_sums
    }
    /// The index of the largest [output pre-activation](Self::output_pre_activations)
    /// for the latest [`feed_forward`](Self::feed_forward), ties to the lower
    /// index (C++ `getPredictedClass`).
    ///
    /// Use it, not an argmax of [`learned_values`](Self::learned_values), to
    /// pick a class: the fixed-point sigmoid table is flat beyond ±6, so
    /// confident outputs tie there and an argmax can only take the first.
    ///
    /// Call it before [`train`](Self::train): training changes the weights it
    /// is recomputed from.
    pub fn predicted_class(&self) -> usize {
        argmax(&self.output_pre_activations())
    }
    /// The hidden cells' outputs h from the latest
    /// [`feed_forward`](Self::feed_forward).
    pub fn hidden_outputs(&self) -> [V; HID] {
        self.hidden.map(|cell| cell.output)
    }
    /// Mean-squared error against `targets` (C++ `MeanSquaredErrorCalculator`).
    /// In a Q format an error that does not fit is the format's largest value.
    pub fn calculate_error(&self, targets: &[V; OUT]) -> V {
        V::mean_squared_error(targets, &self.learned_values())
    }
    /// One training step for the latest forward pass (C++
    /// `ChainBackPropagationThruTimePolicy`): the error is propagated to the
    /// gates of the current step and to the weights from the inputs, the
    /// biases and h[t-1], not further back in time.
    pub fn train(&mut self, targets: &[V; OUT]) {
        self.calculate_deltas(targets);
        self.calculate_gradients();
        self.update_weights();
        // C++ stepLearningRate, after the update.
        self.learning_rate = self.optimizer.next_learning_rate(self.learning_rate);
    }

    fn calculate_deltas(&mut self, targets: &[V; OUT]) {
        for (neuron, &target) in self.output.iter_mut().zip(targets) {
            let error = target.limited_difference(neuron.output);
            neuron.node_delta = error * O::derivative(neuron.output);
        }
        for cell in &mut self.hidden {
            let mut error = V::ZERO;
            for (c, o) in cell.connections.iter().zip(&self.output) {
                error += c.weight * o.node_delta;
            }
            cell.gate_deltas = C::gate_deltas(&cell.state, cell.output, error);
        }
        // The C++ also computes node deltas for the recurrent layer and the
        // input layer. Nothing reads them, so they are skipped.
    }

    fn calculate_gradients(&mut self) {
        // Hidden -> output, then the hidden bias.
        for cell in &mut self.hidden {
            let out = cell.output;
            for (c, o) in cell.connections.iter_mut().zip(&self.output) {
                c.gradient = out * o.node_delta;
            }
        }
        let bias = self.hidden_bias.output;
        for (c, o) in self.hidden_bias.connections.iter_mut().zip(&self.output) {
            c.gradient = bias * o.node_delta;
        }

        // h[t-1] -> gates, then the inputs and the input bias -> gates.
        let recurrent = self
            .hidden
            .map(|cell| C::recurrent_deltas(&cell.state, cell.gate_deltas));
        for r in &mut self.recurrent {
            r.set_gradients(&recurrent);
        }
        let deltas = self.hidden.map(|cell| cell.gate_deltas);
        for n in &mut self.input {
            n.set_gradients(&deltas);
        }
        self.input_bias.set_gradients(&deltas);
    }

    fn update_weights(&mut self) {
        let rates = (
            self.learning_rate,
            self.momentum_rate,
            self.acceleration_rate,
        );
        let clip = self.gradient_clip;

        // Weight decay on every weight but the bias weights (input, recurrent
        // and hidden->output alike, as the C++ gated and plain updaters do),
        // before the steps: no update reads the weight.
        if let Some(lambda) = self.optimizer.weight_decay() {
            let factor = self.learning_rate * lambda;
            for cell in &mut self.hidden {
                decay_weights(&mut cell.connections, factor);
            }
            for r in &mut self.recurrent {
                decay_weights(r.connections.as_flattened_mut(), factor);
            }
            for n in &mut self.input {
                decay_weights(n.connections.as_flattened_mut(), factor);
            }
        }

        // One optimizer step (C++ `beginTrainingStep`), then layer by layer
        // as the C++ does (output, recurrent, input). Each connection's update
        // reads only itself, so the order does not matter. Bias connections
        // are clipped like the weights; the recurrent layer has no bias.
        self.optimizer.begin_step();
        let opt = &self.optimizer;
        for cell in &mut self.hidden {
            update_all(opt, &mut cell.connections, rates, clip);
        }
        update_all(opt, &mut self.hidden_bias.connections, rates, clip);
        for r in &mut self.recurrent {
            update_all(opt, r.connections.as_flattened_mut(), rates, clip);
        }
        for n in &mut self.input {
            update_all(opt, n.connections.as_flattened_mut(), rates, clip);
        }
        update_all(
            opt,
            self.input_bias.connections.as_flattened_mut(),
            rates,
            clip,
        );
    }
}

/// The parts that every network has, whatever its cells.
impl<V, C, O, const IN: usize, const HID: usize, const OUT: usize, const G: usize, Opt>
    RecurrentNetwork<V, C, O, IN, HID, OUT, G, Opt>
where
    V: Scalar,
    C: CellKind,
{
    /// The optimizer, with its state.
    pub fn optimizer(&self) -> &Opt {
        &self.optimizer
    }
    /// `[cell][output]`: the weights from the cells to the outputs.
    pub fn hidden_weights(&self) -> [[V; OUT]; HID] {
        self.hidden.map(|cell| cell.connections.map(|c| c.weight))
    }
    /// `[output]`: the hidden bias weights.
    pub fn hidden_bias_weights(&self) -> [V; OUT] {
        self.hidden_bias.connections.map(|c| c.weight)
    }
    /// Replace the weights from the cells to the outputs.
    pub fn set_hidden_weights(&mut self, weights: &[[V; OUT]; HID]) {
        for (cell, w) in self.hidden.iter_mut().zip(weights) {
            for (c, &w) in cell.connections.iter_mut().zip(w) {
                c.weight = w;
            }
        }
    }
    /// Replace the hidden bias weights.
    pub fn set_hidden_bias_weights(&mut self, weights: &[V; OUT]) {
        for (c, &w) in self.hidden_bias.connections.iter_mut().zip(weights) {
            c.weight = w;
        }
    }
}

/// The weights of cells with gates: LSTM ([`GATE_CANDIDATE`], [`GATE_INPUT`],
/// [`GATE_FORGET`] and [`GATE_OUTPUT`]) and GRU ([`GRU_GATE_UPDATE`], [`GRU_GATE_RESET`] and
/// [`GRU_GATE_CANDIDATE`]).
impl<V, C, O, const IN: usize, const HID: usize, const OUT: usize, const G: usize, Opt>
    RecurrentNetwork<V, C, O, IN, HID, OUT, G, Opt>
where
    V: Scalar,
    C: GatedCell,
{
    /// `[input][cell][gate]`: the weights from each input to each gate.
    pub fn input_weights(&self) -> [[[V; G]; HID]; IN] {
        self.input.map(|n| n.weights())
    }
    /// `[cell][gate]`: the input bias weights.
    pub fn input_bias_weights(&self) -> [[V; G]; HID] {
        self.input_bias.weights()
    }
    /// `[from cell][to cell][gate]`: the weights from each cell's previous
    /// output h[t-1] to each gate.
    pub fn recurrent_weights(&self) -> [[[V; G]; HID]; HID] {
        self.recurrent.map(|n| n.weights())
    }
    /// Replace the input weights (see [`input_weights`](Self::input_weights)).
    pub fn set_input_weights(&mut self, weights: &[[[V; G]; HID]; IN]) {
        for (n, w) in self.input.iter_mut().zip(weights) {
            n.set_weights(w);
        }
    }
    /// Replace the input bias weights.
    pub fn set_input_bias_weights(&mut self, weights: &[[V; G]; HID]) {
        self.input_bias.set_weights(weights);
    }
    /// Replace the recurrent weights (see
    /// [`recurrent_weights`](Self::recurrent_weights)).
    pub fn set_recurrent_weights(&mut self, weights: &[[[V; G]; HID]; HID]) {
        for (n, w) in self.recurrent.iter_mut().zip(weights) {
            n.set_weights(w);
        }
    }
}

impl<V: Scalar, H, O, const IN: usize, const HID: usize, const OUT: usize, Opt>
    LstmNetwork<V, H, O, IN, HID, OUT, Opt>
{
    /// The hidden cells' states c from the latest
    /// [`feed_forward`](Self::feed_forward).
    pub fn cell_states(&self) -> [V; HID] {
        self.hidden.map(|cell| cell.state.state)
    }
}

/// The weights of a layer without gates, and the network that holds nothing else.
impl<V: Scalar, H, O, const IN: usize, const HID: usize, const OUT: usize, Opt>
    ElmanNetwork<V, H, O, IN, HID, OUT, Opt>
{
    /// The trained network as an [`InferenceElman`]: the same weights and the
    /// same outputs, bit for bit, without the training state. The hidden state
    /// is not part of it: its sequences start from zeros.
    pub fn to_inference(&self) -> InferenceElman<V, H, O, IN, HID, OUT> {
        InferenceElman::new(
            self.input_weights(),
            self.input_bias_weights(),
            self.recurrent_weights(),
            self.hidden_weights(),
            self.hidden_bias_weights(),
        )
    }
    /// `[input][hidden]`: the weights from each input to each hidden neuron.
    pub fn input_weights(&self) -> [[V; HID]; IN] {
        self.input.map(|n| n.weights().map(|[w]| w))
    }
    /// `[hidden]`: the input bias weights.
    pub fn input_bias_weights(&self) -> [V; HID] {
        self.input_bias.weights().map(|[w]| w)
    }
    /// `[from hidden][to hidden]`: the weights from each hidden neuron's
    /// previous output h[t-1] to each hidden neuron.
    pub fn recurrent_weights(&self) -> [[V; HID]; HID] {
        self.recurrent.map(|n| n.weights().map(|[w]| w))
    }
    /// Replace the input weights (see [`input_weights`](Self::input_weights)).
    pub fn set_input_weights(&mut self, weights: &[[V; HID]; IN]) {
        for (n, w) in self.input.iter_mut().zip(weights) {
            n.set_weights(&w.map(|w| [w]));
        }
    }
    /// Replace the input bias weights.
    pub fn set_input_bias_weights(&mut self, weights: &[V; HID]) {
        self.input_bias.set_weights(&weights.map(|w| [w]));
    }
    /// Replace the recurrent weights (see
    /// [`recurrent_weights`](Self::recurrent_weights)).
    pub fn set_recurrent_weights(&mut self, weights: &[[V; HID]; HID]) {
        for (n, w) in self.recurrent.iter_mut().zip(weights) {
            n.set_weights(&w.map(|w| [w]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activation::{Sigmoid, Tanh};
    use crate::rand::GlibcRand;
    use crate::{Q8_8, Q16_16};

    /// Over a trained sequence, the output activation applied to the
    /// pre-activations gives `learned_values`, and the predicted class is
    /// their argmax (`har_golden` checks the classes against the C++).
    fn pre_activations_reproduce_outputs<V>(raw: impl Fn(i32) -> V, seed: u32)
    where
        V: Scalar + PartialEq + core::fmt::Debug,
        Tanh: Activation<V>,
        Sigmoid: Activation<V>,
    {
        let mut w = GlibcRand::new(seed);
        let mut nn = LstmNetwork::<V, Tanh, Sigmoid, 3, 5, 4>::new(|| raw(w.next_i32()));
        let mut x = GlibcRand::new(seed + 1);
        for step in 0..300 {
            if step % 12 == 0 {
                nn.reset_state();
            }
            nn.feed_forward(&core::array::from_fn(|_| raw(x.next_i32())));
            let pre = nn.output_pre_activations();
            assert_eq!(
                pre.map(Sigmoid::activate),
                nn.learned_values(),
                "step {step}"
            );
            assert_eq!(nn.predicted_class(), argmax(&pre), "step {step}");
            nn.train(&core::array::from_fn(|_| raw(x.next_i32())));
        }
    }

    #[test]
    fn lstm_pre_activations_reproduce_outputs() {
        pre_activations_reproduce_outputs(|r| Q16_16::from_raw(r % (3 << 16)), 31);
        pre_activations_reproduce_outputs(|r| Q8_8::from_raw((r % (3 << 8)) as i16), 32);
    }
}
