//! LSTM, Elman and GRU networks: no panic for any weights, rates, clipping
//! range, inputs and targets, over two steps with training and a reset (one
//! input, one cell or neuron, one output in Q8.8, Elman and GRU also in
//! round-up Q8.8; every loop is over the network's const sizes).

use crate::activation::{Sigmoid, Tanh};
use crate::qformat::{Q8_8, QValueRoundUp};
use crate::recurrent::{ElmanNetwork, GruNetwork, LstmNetwork};

fn any_q8_8() -> Q8_8 {
    Q8_8::from_raw(kani::any())
}

#[kani::proof]
#[kani::unwind(6)]
fn lstm_never_panics() {
    let mut nn = LstmNetwork::<Q8_8, Tanh, Sigmoid, 1, 1, 1>::new(any_q8_8);
    let _ = nn.set_learning_rate(any_q8_8());
    let _ = nn.set_momentum_rate(any_q8_8());
    let _ = nn.set_acceleration_rate(any_q8_8());
    if kani::any() {
        let _ = nn.set_gradient_clip(Some((any_q8_8(), any_q8_8())));
    }
    nn.feed_forward(&[any_q8_8()]);
    nn.train(&[any_q8_8()]);
    if kani::any() {
        nn.reset_state();
    }
    nn.feed_forward(&[any_q8_8()]);
    let _ = (nn.calculate_error(&[any_q8_8()]), nn.learned_values());
}

/// Two steps of an Elman network over any value type with `any`.
fn elman_steps<V>(any: fn() -> V)
where
    V: crate::qformat::Scalar,
    Tanh: crate::activation::Activation<V>,
    Sigmoid: crate::activation::Activation<V>,
{
    let mut nn = ElmanNetwork::<V, Tanh, Sigmoid, 1, 1, 1>::new(any);
    let _ = nn.set_learning_rate(any());
    let _ = nn.set_momentum_rate(any());
    let _ = nn.set_acceleration_rate(any());
    if kani::any() {
        let _ = nn.set_gradient_clip(Some((any(), any())));
    }
    nn.feed_forward(&[any()]);
    nn.train(&[any()]);
    if kani::any() {
        nn.reset_state();
    }
    nn.feed_forward(&[any()]);
    let _ = (nn.calculate_error(&[any()]), nn.learned_values());
}

#[kani::proof]
#[kani::unwind(6)]
fn elman_never_panics() {
    elman_steps(any_q8_8);
}

#[kani::proof]
#[kani::unwind(6)]
fn elman_round_up_never_panics() {
    elman_steps(|| QValueRoundUp::<i16, 8>::from_raw(kani::any()));
}

/// Two steps of a GRU network over any value type with `any`.
fn gru_steps<V>(any: fn() -> V)
where
    V: crate::qformat::Scalar,
    Tanh: crate::activation::Activation<V>,
    Sigmoid: crate::activation::Activation<V>,
{
    let mut nn = GruNetwork::<V, Sigmoid, 1, 1, 1>::new(any);
    let _ = nn.set_learning_rate(any());
    let _ = nn.set_momentum_rate(any());
    let _ = nn.set_acceleration_rate(any());
    if kani::any() {
        let _ = nn.set_gradient_clip(Some((any(), any())));
    }
    nn.feed_forward(&[any()]);
    nn.train(&[any()]);
    if kani::any() {
        nn.reset_state();
    }
    nn.feed_forward(&[any()]);
    let _ = (nn.calculate_error(&[any()]), nn.learned_values());
}

#[kani::proof]
#[kani::unwind(6)]
fn gru_never_panics() {
    gru_steps(any_q8_8);
}

#[kani::proof]
#[kani::unwind(6)]
fn gru_round_up_never_panics() {
    gru_steps(|| QValueRoundUp::<i16, 8>::from_raw(kani::any()));
}
