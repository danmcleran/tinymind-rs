//! The Elman network without its training state.

use core::marker::PhantomData;

#[cfg(doc)]
use super::ElmanNetwork;
use crate::activation::Activation;
use crate::qformat::{ExactSum, Scalar, sum_fits};

/// An inference-only Elman network: `IN` inputs -> `HID` hidden neurons
/// (activation `H`), each also fed the previous step's hidden outputs -> `OUT`
/// outputs (activation `O`), holding only its weights.
///
/// C++: `ElmanNeuralNetwork<ValueType, IN, HID, OUT, TransferFunctions,
/// false>`, the untrainable network. Train offline with [`ElmanNetwork`], for
/// example in `f64`, then ship this: it stores one value per connection and has
/// no training code. Its outputs are bit-identical to the trainable network's
/// with the same weights.
///
/// The hidden state, one value per hidden neuron, is the caller's:
/// [`feed_forward`](Self::feed_forward) reads and updates it, and a new
/// sequence starts from zeros. So the network itself never changes, and
/// [`new`](Self::new) is a `const fn`: a trained network can be a `static` (in
/// flash on a microcontroller), with only the state in RAM.
///
/// ```
/// use tinymind::recurrent::InferenceElman;
/// use tinymind::{Linear, Q8_8, Relu, Scalar};
///
/// const fn q(x: i16) -> Q8_8 {
///     Q8_8::from_int(x as i32)
/// }
///
/// // A running sum by hand: one hidden neuron that adds the input to its own
/// // previous output, and an output that doubles it. Trained weights, from
/// // `ElmanNetwork::to_inference` on a host, go here the same way.
/// static SUM: InferenceElman<Q8_8, Relu, Linear, 1, 1, 1> = InferenceElman::new(
///     [[q(1)]], // input -> hidden
///     [q(0)],   // input bias -> hidden
///     [[q(1)]], // h[t-1] -> hidden
///     [[q(2)]], // hidden -> output
///     [q(0)],   // hidden bias -> output
/// );
///
/// let mut state = [Q8_8::ZERO];
/// assert_eq!(SUM.feed_forward(&[q(3)], &mut state), [q(6)]);
/// assert_eq!(SUM.feed_forward(&[q(4)], &mut state), [q(14)]);
/// state = [Q8_8::ZERO]; // a new sequence
/// assert_eq!(SUM.feed_forward(&[q(5)], &mut state), [q(10)]);
/// ```
pub struct InferenceElman<V, H, O, const IN: usize, const HID: usize, const OUT: usize> {
    /// Input-to-hidden weights: `input_weights[input][hidden]`.
    pub input_weights: [[V; HID]; IN],
    /// Input-layer bias to hidden neuron weights: `input_bias_weights[hidden]`.
    pub input_bias_weights: [V; HID],
    /// Previous hidden output to hidden neuron weights:
    /// `recurrent_weights[from hidden][to hidden]`.
    pub recurrent_weights: [[V; HID]; HID],
    /// Hidden-to-output weights: `hidden_weights[hidden][output]`.
    pub hidden_weights: [[V; OUT]; HID],
    /// Hidden-layer bias to output neuron weights: `hidden_bias_weights[output]`.
    pub hidden_bias_weights: [V; OUT],
    activations: PhantomData<fn() -> (H, O)>,
}

impl<V, H, O, const IN: usize, const HID: usize, const OUT: usize>
    InferenceElman<V, H, O, IN, HID, OUT>
{
    /// A network with these weights, laid out as the [`ElmanNetwork`] weight
    /// getters return them.
    pub const fn new(
        input_weights: [[V; HID]; IN],
        input_bias_weights: [V; HID],
        recurrent_weights: [[V; HID]; HID],
        hidden_weights: [[V; OUT]; HID],
        hidden_bias_weights: [V; OUT],
    ) -> Self {
        Self {
            input_weights,
            input_bias_weights,
            recurrent_weights,
            hidden_weights,
            hidden_bias_weights,
            activations: PhantomData,
        }
    }
}

impl<V, H, O, const IN: usize, const HID: usize, const OUT: usize>
    InferenceElman<V, H, O, IN, HID, OUT>
where
    V: Scalar,
    H: Activation<V>,
    O: Activation<V>,
{
    /// One time step: reads the previous step's hidden outputs from `state`,
    /// leaves this step's there, and returns the output-layer activations.
    /// Start a new sequence with a `state` of zeros.
    pub fn feed_forward(&self, inputs: &[V; IN], state: &mut [V; HID]) -> [V; OUT] {
        const {
            assert!(
                sum_fits(IN) && sum_fits(HID),
                "a layer has fewer than 2^32 neurons"
            );
            // The bias input is 1.0. Does not compile in a format without it, as in the C++.
            let _ = V::ONE;
        };
        // The same sums, in the same order, as the trainable network.
        let mut input_sums = [V::EMPTY_SUM; HID];
        accumulate_rows(inputs, &self.input_weights, &mut input_sums);
        let mut recurrent_sums = [V::EMPTY_SUM; HID];
        accumulate_rows(state, &self.recurrent_weights, &mut recurrent_sums);
        let sums = input_sums.into_iter().zip(recurrent_sums);
        for ((h, &bias), (mut sum, recurrent)) in
            state.iter_mut().zip(&self.input_bias_weights).zip(sums)
        {
            sum.add(bias);
            sum.merge(recurrent);
            *h = H::activate(sum.value());
        }

        let mut sums = [V::EMPTY_SUM; OUT];
        accumulate_rows(state, &self.hidden_weights, &mut sums);
        let mut output = [V::ZERO; OUT];
        for ((out, mut sum), &bias) in output.iter_mut().zip(sums).zip(&self.hidden_bias_weights) {
            sum.add(bias);
            *out = O::activate(sum.value());
        }
        output
    }
}

// Written out rather than derived: a derive would also require the activation
// marker types `H` and `O` to implement each trait.
impl<V: Copy, H, O, const IN: usize, const HID: usize, const OUT: usize> Clone
    for InferenceElman<V, H, O, IN, HID, OUT>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: Copy, H, O, const IN: usize, const HID: usize, const OUT: usize> Copy
    for InferenceElman<V, H, O, IN, HID, OUT>
{
}

impl<V: PartialEq, H, O, const IN: usize, const HID: usize, const OUT: usize> PartialEq
    for InferenceElman<V, H, O, IN, HID, OUT>
{
    fn eq(&self, other: &Self) -> bool {
        self.input_weights == other.input_weights
            && self.input_bias_weights == other.input_bias_weights
            && self.recurrent_weights == other.recurrent_weights
            && self.hidden_weights == other.hidden_weights
            && self.hidden_bias_weights == other.hidden_bias_weights
    }
}

impl<V: Eq, H, O, const IN: usize, const HID: usize, const OUT: usize> Eq
    for InferenceElman<V, H, O, IN, HID, OUT>
{
}

impl<V: core::fmt::Debug, H, O, const IN: usize, const HID: usize, const OUT: usize>
    core::fmt::Debug for InferenceElman<V, H, O, IN, HID, OUT>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("InferenceElman")
            .field("input_weights", &self.input_weights)
            .field("input_bias_weights", &self.input_bias_weights)
            .field("recurrent_weights", &self.recurrent_weights)
            .field("hidden_weights", &self.hidden_weights)
            .field("hidden_bias_weights", &self.hidden_bias_weights)
            .finish()
    }
}

/// Adds every source's `value * weight` to each target's sum:
/// `weights[source][target]`.
fn accumulate_rows<V: Scalar, const N: usize>(
    sources: &[V],
    weights: &[[V; N]],
    sums: &mut [V::Sum; N],
) {
    for (&x, row) in sources.iter().zip(weights) {
        for (sum, &w) in sums.iter_mut().zip(row) {
            sum.add_product(x, w);
        }
    }
}
