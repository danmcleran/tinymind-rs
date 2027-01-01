//! Q-learning: no panic for any Q values, rates, exploration percentage,
//! states, actions and rewards, whatever the environment returns (more valid
//! actions than `ACTIONS`, random integers out of range).

use crate::activation::{Linear, Relu};
use crate::network::MultilayerPerceptron;
use crate::qformat::Q8_8;
use crate::qlearn::{Environment, Experience, QLearner, QNetwork, QTable, QValues};

struct AnyEnvironment;

impl Environment<3> for AnyEnvironment {
    fn valid_actions(&self, _state: usize, actions: &mut [usize; 3]) -> usize {
        *actions = kani::any();
        kani::any()
    }

    fn random_int(&mut self, _min: usize, _max: usize) -> usize {
        kani::any()
    }
}

fn any_q8_8() -> Q8_8 {
    Q8_8::from_raw(kani::any())
}

#[kani::proof]
#[kani::unwind(5)]
fn qlearner_never_panics() {
    let table = QTable::<Q8_8, 2, 3>::from_values([
        [any_q8_8(), any_q8_8(), any_q8_8()],
        [any_q8_8(), any_q8_8(), any_q8_8()],
    ]);
    let Ok(mut q) = QLearner::<Q8_8, AnyEnvironment, 2, 3, _>::with_q_values(
        AnyEnvironment,
        table,
        any_q8_8(),
        any_q8_8(),
        kani::any(),
    ) else {
        return;
    };
    if kani::any() {
        q.start_new_episode();
    }
    let _ = q.take_action(kani::any());
    q.update_from_experience(&Experience {
        state: kani::any(),
        action: kani::any(),
        reward: any_q8_8(),
        new_state: kani::any(),
    });
    let _ = q.take_action(kani::any());
}

fn encode(state: usize) -> [Q8_8; 1] {
    [Q8_8::from_raw(state as i16)]
}

/// The deep Q-network's reads and its training step never panic, for any
/// weights, rates, states, actions (in or out of range), targets and
/// refresh interval (1 input, 1 hidden neuron, 2 actions).
#[kani::proof]
#[kani::unwind(4)]
fn qnetwork_never_panics() {
    let mut net = MultilayerPerceptron::<Q8_8, Relu, Linear, 1, 1, 2>::new(any_q8_8);
    let _ = net.set_learning_rate(any_q8_8());
    let _ = net.set_momentum_rate(any_q8_8());
    let _ = net.set_acceleration_rate(any_q8_8());
    let mut q = QNetwork::new(net, encode, kani::any());
    let _ = q.q_value(kani::any(), kani::any());
    let _ = q.future_q_value(kani::any(), kani::any());
    q.set_q_value(kani::any(), kani::any(), any_q8_8());
    q.set_q_value(kani::any(), kani::any(), any_q8_8());
    let _ = q.future_q_value(kani::any(), kani::any());
}
