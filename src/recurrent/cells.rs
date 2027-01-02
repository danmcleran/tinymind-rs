//! What the hidden cells of each recurrent network compute.
//!
//! [`RecurrentNetwork`](super::RecurrentNetwork) forms the sums of each cell's gates and
//! trains the weights; a [`Cell`] turns the sums into the cell's output, and the output's
//! error into an error for each gate. In a Q format each of these values is rounded to
//! nearest once and limited to the format.
//!
//! There are three traits because they hold under different conditions. [`CellKind`] is all
//! that the network's type and its weight getters need, for any value type. [`Cell`] needs
//! the activations in the value type, as running and training do. [`GatedCell`] marks the
//! kinds whose weights have a gate index; an Elman network's getters have none.

use core::marker::PhantomData;

use crate::activation::{Activation, Sigmoid, Tanh};
use crate::qformat::{ExactSum, Scalar};

mod sealed {
    pub trait Sealed {}
}

/// The kind of hidden cell of a [`RecurrentNetwork`](super::RecurrentNetwork): [`Lstm`],
/// [`Gru`] or [`Elman`]. Sealed: these three are all there are.
pub trait CellKind: sealed::Sealed {
    /// What a cell keeps from its latest step.
    #[doc(hidden)]
    type State<V>;

    /// The state of a new cell.
    #[doc(hidden)]
    fn start<V: Scalar>() -> Self::State<V>;
}

/// A [`CellKind`] with `G` gates that computes in `V`: it is one whenever `V` has the
/// activations that the cell uses.
pub trait Cell<V: Scalar, const G: usize>: CellKind {
    /// Clears what one step passes on to the next.
    #[doc(hidden)]
    fn reset(state: &mut Self::State<V>);

    /// One time step: this step's output. `sums` holds each gate's sum over the inputs and
    /// its bias, `recurrent` its sum over h[t-1], and `previous` is the cell's own h[t-1].
    #[doc(hidden)]
    fn step(
        state: &mut Self::State<V>,
        previous: V,
        sums: [V::Sum; G],
        recurrent: [V::Sum; G],
    ) -> V;

    /// Each gate's delta, from the cell's `output` and `error`, the weighted sum of the
    /// output layer's deltas.
    #[doc(hidden)]
    fn gate_deltas(state: &Self::State<V>, output: V, error: V) -> [V; G];

    /// The deltas of the weights from h[t-1], given the gate deltas.
    #[doc(hidden)]
    fn recurrent_deltas(_state: &Self::State<V>, gate_deltas: [V; G]) -> [V; G] {
        gate_deltas
    }
}

/// A [`CellKind`] with several gates, whose weights have a gate index.
pub trait GatedCell: CellKind {}

/// The number of gates of an LSTM cell.
pub const LSTM_GATES: usize = 4;
/// Gate index of the cell candidate (activation `H`).
pub const GATE_CANDIDATE: usize = 0;
/// Gate index of the input gate (sigmoid).
pub const GATE_INPUT: usize = 1;
/// Gate index of the forget gate (sigmoid).
pub const GATE_FORGET: usize = 2;
/// Gate index of the output gate (sigmoid).
pub const GATE_OUTPUT: usize = 3;

/// The cell of an [`LstmNetwork`](super::LstmNetwork), with candidate activation `H`.
#[doc(alias = "TrainableLstmHiddenLayerNeuron")]
#[derive(Debug)]
pub struct Lstm<H>(PhantomData<fn() -> H>);

/// An LSTM cell's state c, and the gates of its latest step.
#[derive(Clone, Copy, Debug)]
pub struct LstmState<V> {
    pub(super) state: V,
    previous_state: V,
    candidate: V,
    input_gate: V,
    forget_gate: V,
    output_gate: V,
}

impl<H> sealed::Sealed for Lstm<H> {}
impl<H> GatedCell for Lstm<H> {}

impl<H> CellKind for Lstm<H> {
    type State<V> = LstmState<V>;

    fn start<V: Scalar>() -> LstmState<V> {
        LstmState {
            state: V::ZERO,
            previous_state: V::ZERO,
            candidate: V::ZERO,
            input_gate: V::ZERO,
            forget_gate: V::ZERO,
            output_gate: V::ZERO,
        }
    }
}

impl<V, H> Cell<V, LSTM_GATES> for Lstm<H>
where
    V: Scalar,
    H: Activation<V>,
    Sigmoid: Activation<V>,
    Tanh: Activation<V>,
{
    fn reset(cell: &mut LstmState<V>) {
        cell.state = V::ZERO;
    }

    fn step(
        cell: &mut LstmState<V>,
        _previous: V,
        mut sums: [V::Sum; LSTM_GATES],
        recurrent: [V::Sum; LSTM_GATES],
    ) -> V {
        for (sum, r) in sums.iter_mut().zip(recurrent) {
            sum.merge(r);
        }
        let [candidate, input, forget, output] = sums.map(V::Sum::value);
        *cell = LstmState {
            state: V::ZERO,
            previous_state: cell.state,
            candidate: H::activate(candidate),
            input_gate: Sigmoid::activate(input),
            forget_gate: Sigmoid::activate(forget),
            output_gate: Sigmoid::activate(output),
        };
        let mut state = V::EMPTY_SUM;
        state.add_product(cell.forget_gate, cell.previous_state);
        state.add_product(cell.candidate, cell.input_gate);
        cell.state = state.value();
        Tanh::activate(cell.state).nearest_product(cell.output_gate)
    }

    /// C++ `computeGateDeltas`.
    fn gate_deltas(cell: &LstmState<V>, _output: V, error: V) -> [V; LSTM_GATES] {
        let tanh_c = Tanh::activate(cell.state);
        let dl_do = error.nearest_product(tanh_c);
        let dl_dc = error.product_of_three(cell.output_gate, Tanh::derivative(tanh_c));
        [
            dl_dc.product_of_three(cell.input_gate, H::derivative(cell.candidate)),
            dl_dc.product_of_three(cell.candidate, Sigmoid::derivative(cell.input_gate)),
            dl_dc.product_of_three(cell.previous_state, Sigmoid::derivative(cell.forget_gate)),
            dl_do.nearest_product(Sigmoid::derivative(cell.output_gate)),
        ]
    }
}

/// The number of gates of a GRU cell.
pub const GRU_GATES: usize = 3;
/// Gate index of the update gate z (sigmoid).
pub const GRU_GATE_UPDATE: usize = 0;
/// Gate index of the reset gate r (sigmoid).
pub const GRU_GATE_RESET: usize = 1;
/// Gate index of the candidate n (tanh).
pub const GRU_GATE_CANDIDATE: usize = 2;

/// The cell of a [`GruNetwork`](super::GruNetwork).
#[doc(alias = "TrainableGruHiddenLayerNeuron")]
#[derive(Debug)]
pub struct Gru;

/// A GRU cell's gates, h[t-1] and the candidate's sum over h[t-1], of its latest step.
#[derive(Clone, Copy, Debug)]
pub struct GruState<V> {
    previous_output: V,
    update_gate: V,
    reset_gate: V,
    candidate: V,
    recurrent_sum: V,
}

impl sealed::Sealed for Gru {}
impl GatedCell for Gru {}

impl CellKind for Gru {
    type State<V> = GruState<V>;

    fn start<V: Scalar>() -> GruState<V> {
        GruState {
            previous_output: V::ZERO,
            update_gate: V::ZERO,
            reset_gate: V::ZERO,
            candidate: V::ZERO,
            recurrent_sum: V::ZERO,
        }
    }
}

impl<V> Cell<V, GRU_GATES> for Gru
where
    V: Scalar,
    Sigmoid: Activation<V>,
    Tanh: Activation<V>,
{
    fn reset(cell: &mut GruState<V>) {
        cell.previous_output = V::ZERO;
    }

    fn step(
        cell: &mut GruState<V>,
        previous: V,
        [mut update, mut reset, mut candidate]: [V::Sum; GRU_GATES],
        [update_recurrent, reset_recurrent, recurrent_sum]: [V::Sum; GRU_GATES],
    ) -> V {
        update.merge(update_recurrent);
        reset.merge(reset_recurrent);
        let update_gate = Sigmoid::activate(update.value());
        let reset_gate = Sigmoid::activate(reset.value());
        let recurrent_sum = recurrent_sum.value();
        candidate.add_product(reset_gate, recurrent_sum);
        let candidate = Tanh::activate(candidate.value());
        *cell = GruState {
            previous_output: previous,
            update_gate,
            reset_gate,
            candidate,
            recurrent_sum,
        };
        // (1 - z) h[t-1] + z n, written as the C++ writes it.
        previous.plus_product(update_gate, candidate.limited_difference(previous))
    }

    /// C++ `computeGateDeltas`.
    fn gate_deltas(cell: &GruState<V>, _output: V, error: V) -> [V; GRU_GATES] {
        let (z, r, n) = (cell.update_gate, cell.reset_gate, cell.candidate);
        let dl_dn = error.product_of_three(z, Tanh::derivative(n));
        let change = n.limited_difference(cell.previous_output);
        [
            error.product_of_three(change, Sigmoid::derivative(z)),
            dl_dn.product_of_three(cell.recurrent_sum, Sigmoid::derivative(r)),
            dl_dn,
        ]
    }

    /// The candidate reads `r * (U h[t-1])`, so its recurrent weights' delta carries r.
    fn recurrent_deltas(
        cell: &GruState<V>,
        [update, reset, candidate]: [V; GRU_GATES],
    ) -> [V; GRU_GATES] {
        [update, reset, candidate.nearest_product(cell.reset_gate)]
    }
}

/// The hidden neuron of an [`ElmanNetwork`](super::ElmanNetwork), with activation `H`: one
/// sum, no gates.
#[derive(Debug)]
pub struct Elman<H>(PhantomData<fn() -> H>);

impl<H> sealed::Sealed for Elman<H> {}

impl<H> CellKind for Elman<H> {
    type State<V> = ();

    fn start<V: Scalar>() {}
}

impl<V: Scalar, H: Activation<V>> Cell<V, 1> for Elman<H> {
    fn reset(_: &mut ()) {}

    fn step(_: &mut (), _previous: V, [mut sum]: [V::Sum; 1], [recurrent]: [V::Sum; 1]) -> V {
        sum.merge(recurrent);
        H::activate(sum.value())
    }

    fn gate_deltas(_: &(), output: V, error: V) -> [V; 1] {
        [error.nearest_product(H::derivative(output))]
    }
}
