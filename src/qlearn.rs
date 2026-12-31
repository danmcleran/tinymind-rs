//! Q-learning, ported from tinymind (C++)'s `qlearn.hpp`.
//!
//! - [`Environment`] is what you write: which actions are valid in a state, and a source
//!   of random integers for exploration.
//! - [`QLearner`] picks the actions and learns from the rewards.
//! - [`QTable`] holds one Q value per state and action. For 6 states and 6 actions in
//!   Q16.16 that is 144 bytes.
//! - [`QNetwork`] holds them in a neural network instead (see [below](#deep-q-network)).
//!
//! The loop that moves through the world is yours: ask the learner for an action, apply
//! it, and report the reward and the new state.
//!
//! The value type can be `Q16_16`, `Q8_8`, `f32` or `f64`. It must be able to represent
//! 1.0, the upper limit of the rates, so Q1.15 and Q1.31 do not compile.
//!
//! # The update and the choice of an action
//!
//! The update is tinymind (C++)'s, operation for operation:
//!
//! ```text
//! Q(s, a) = (1 - lr) * Q(s, a) + lr * (reward + discount * max_a' Q(s', a'))
//! ```
//!
//! Here `s` is the experience's own state, and the maximum runs over the actions valid
//! in the next state `s'` (0 if there are none). It is the greedy value, whatever the
//! learner explores, so the table converges to the optimal Q values.
//!
//! An action is chosen like this:
//!
//! - With a probability of `random_action_decision_point` percent, a random valid action.
//! - Otherwise the action with the largest Q value, the first one if several are equal.
//! - If all valid actions have the same Q value, as in a state never visited, a random one.
//!
//! ```
//! use tinymind::qlearn::{Environment, Experience, QLearner};
//! use tinymind::rand::GlibcRand;
//! use tinymind::Q16_16;
//!
//! // A corridor of 4 cells; action 0 moves left, 1 moves right; cell 3 is the goal.
//! struct Corridor(GlibcRand);
//!
//! impl Environment<2> for Corridor {
//!     fn valid_actions(&self, state: usize, actions: &mut [usize; 2]) -> usize {
//!         *actions = [0, 1];
//!         if state == 3 { 0 } else { 2 } // The episode ends in cell 3.
//!     }
//!     fn random_int(&mut self, min: usize, max: usize) -> usize {
//!         self.0.next_i32() as usize % (max + 1 - min) + min
//!     }
//! }
//!
//! let rate = Q16_16::from_int(1) / Q16_16::from_int(5);
//! let discount = Q16_16::from_int(8) / Q16_16::from_int(10);
//! // Explore 100% of the time while learning.
//! let mut learner =
//!     QLearner::<Q16_16, Corridor, 4, 2>::new(Corridor(GlibcRand::new(7)), rate, discount, 100)?;
//! for _ in 0..200 {
//!     learner.start_new_episode();
//!     let mut state = 0;
//!     while state != 3 {
//!         let action = learner.take_action(state).unwrap();
//!         let next = if action == 0 { state.saturating_sub(1) } else { state + 1 };
//!         let reward = if next == 3 { Q16_16::ONE } else { Q16_16::ZERO };
//!         learner.update_from_experience(&Experience { state, action, reward, new_state: next });
//!         state = next;
//!     }
//! }
//! // Now exploit: from every cell the learner heads right.
//! learner.set_random_action_decision_point(0)?;
//! for cell in 0..3 {
//!     assert_eq!(learner.take_action(cell), Some(1));
//! }
//! # Ok::<(), tinymind::qlearn::SettingError>(())
//! ```
//!
//! # Deep Q-network
//!
//! [`QNetwork`] (tinymind (C++)'s `QValueNeuralNetworkPolicy`) keeps the Q values in a
//! [`MultilayerPerceptron`] instead of a table. A function that you supply turns a state
//! into the network's input, and the network gives one Q value per action, so states that
//! look alike share what they learn. Pass it to [`QLearner::with_q_values`] in place of
//! the table.
//!
//! Each update trains the network on the target of the action taken. The target reads a
//! second network, a copy that is refreshed every so many training steps, so that it does
//! not chase its own updates.
//!
//! A state that ends the episode must have no valid actions
//! ([`Environment::valid_actions`]). Nothing trains the network on such a state, so its
//! outputs there are arbitrary, and with valid actions they would become part of the target.
//! A table holds 0 for a state that was never updated, which hides the mistake.

use crate::activation::Activation;
use crate::network::{InferencePerceptron, MultilayerPerceptron};
use crate::optimizer::{Optimizer, Sgd};
use crate::qformat::Scalar;

/// The world a [`QLearner`] acts in: tinymind (C++)'s environment (the
/// `getValidActionsForState` an example environment defines, and its random
/// number policy's `randInt`).
pub trait Environment<const ACTIONS: usize> {
    /// Writes the actions valid in `state` to the front of `actions` and
    /// returns how many there are (values above `ACTIONS` count as `ACTIONS`).
    ///
    /// Return 0 for a state that ends the episode: the value of what follows it is then 0.
    fn valid_actions(&self, state: usize, actions: &mut [usize; ACTIONS]) -> usize;

    /// A uniformly distributed integer in `min..=max`, for exploration. The
    /// learner asks for `random_int(0, 99)` to decide whether to explore and
    /// `random_int(0, n - 1)` to pick one of `n` valid actions.
    fn random_int(&mut self, min: usize, max: usize) -> usize;
}

/// Where a [`QLearner`] keeps its Q values: tinymind (C++)'s Q value policy.
/// [`QTable`] is the tabular one.
pub trait QValues<V> {
    /// The Q value of taking `action` in `state`.
    fn q_value(&self, state: usize, action: usize) -> V;
    /// The Q value of the best action in the next state, used for the
    /// update's target. A table returns [`q_value`](QValues::q_value).
    fn future_q_value(&mut self, state: usize, action: usize) -> V;
    /// Stores a new Q value for `action` in `state`.
    fn set_q_value(&mut self, state: usize, action: usize, value: V);
}

/// A Q table, `values[state][action]`. Reading a state or action out of range gives 0 and
/// writing one does nothing, as in the C++.
#[doc(alias = "QValueTablePolicy")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QTable<V, const STATES: usize, const ACTIONS: usize> {
    /// The Q values, by state then action.
    pub values: [[V; ACTIONS]; STATES],
}

impl<V: Scalar, const STATES: usize, const ACTIONS: usize> QTable<V, STATES, ACTIONS> {
    /// A table of zeros, the C++ initial Q value.
    pub fn new() -> Self {
        Self::from_values([[V::ZERO; ACTIONS]; STATES])
    }
}

impl<V, const STATES: usize, const ACTIONS: usize> QTable<V, STATES, ACTIONS> {
    /// A table holding `values`, for example ones learned earlier.
    pub const fn from_values(values: [[V; ACTIONS]; STATES]) -> Self {
        Self { values }
    }
}

impl<V: Scalar, const STATES: usize, const ACTIONS: usize> Default for QTable<V, STATES, ACTIONS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Scalar, const STATES: usize, const ACTIONS: usize> QValues<V>
    for QTable<V, STATES, ACTIONS>
{
    fn q_value(&self, state: usize, action: usize) -> V {
        self.values
            .get(state)
            .and_then(|row| row.get(action))
            .copied()
            .unwrap_or(V::ZERO)
    }

    fn future_q_value(&mut self, state: usize, action: usize) -> V {
        self.q_value(state, action)
    }

    fn set_q_value(&mut self, state: usize, action: usize, value: V) {
        if let Some(q) = self
            .values
            .get_mut(state)
            .and_then(|row| row.get_mut(action))
        {
            *q = value;
        }
    }
}

/// Q values from a neural network: a deep Q-network, for [`QLearner::with_q_values`].
///
/// The online network is a [`MultilayerPerceptron`] with `IN` inputs, `HID`
/// hidden neurons and one output per action. `inputs` encodes a state as the
/// network's input vector (C++ `getInputValues`; a one-hot vector for a small
/// set of states). Reading a Q value runs the online network forward without
/// changing it. Storing one feeds the state forward, sets the taken action's
/// output to the new value, keeps the others as they are, and trains once,
/// unless the value is already there. Every `target_update_interval` training
/// steps the online weights are copied into the target network, which the
/// learner's lookahead reads ([`QValues::future_q_value`]); it starts as a
/// copy of the online network.
///
/// ```
/// use tinymind::qlearn::{QNetwork, QValues};
/// use tinymind::{Linear, MultilayerPerceptron, Q16_16, Tanh};
///
/// // Three states, one-hot encoded; two actions; four hidden neurons.
/// fn one_hot(state: usize) -> [Q16_16; 3] {
///     core::array::from_fn(|i| Q16_16::from_int(i32::from(i == state)))
/// }
/// let mut seed = 1;
/// let net = MultilayerPerceptron::<Q16_16, Tanh, Linear, 3, 4, 2>::new(|| {
///     seed = (seed * 7 + 3) % 17;
///     Q16_16::from_raw((seed - 8) * 4096)
/// });
/// let mut q = QNetwork::new(net, one_hot, 10);
/// let target = Q16_16::from_int(1) / Q16_16::from_int(2);
/// let before = q.q_value(1, 0);
/// q.set_q_value(1, 0, target);
/// // One training step moves Q(1, 0) towards the target.
/// let after = q.q_value(1, 0);
/// assert!((after - target).raw().abs() < (before - target).raw().abs());
/// ```
#[doc(alias = "QValueNeuralNetworkPolicy")]
#[derive(Debug)]
pub struct QNetwork<V, H, O, const IN: usize, const HID: usize, const ACTIONS: usize, Opt = Sgd>
where
    V: Scalar,
    H: Activation<V>,
    O: Activation<V>,
{
    network: MultilayerPerceptron<V, H, O, IN, HID, ACTIONS, Opt>,
    target: InferencePerceptron<V, H, O, IN, HID, ACTIONS>,
    inputs: fn(usize) -> [V; IN],
    target_update_interval: usize,
    iterations: usize,
}

impl<V, H, O, const IN: usize, const HID: usize, const ACTIONS: usize, Opt>
    QNetwork<V, H, O, IN, HID, ACTIONS, Opt>
where
    V: Scalar,
    H: Activation<V>,
    O: Activation<V>,
    Opt: Optimizer<V>,
{
    /// Q values from `network`, with `inputs` encoding each state as its
    /// input vector, and the target network refreshed every
    /// `target_update_interval` training steps (0 refreshes it after every
    /// step, as 1 does, like the C++ `>=` test).
    pub fn new(
        network: MultilayerPerceptron<V, H, O, IN, HID, ACTIONS, Opt>,
        inputs: fn(usize) -> [V; IN],
        target_update_interval: usize,
    ) -> Self {
        let target = network.to_inference();
        Self {
            network,
            target,
            inputs,
            target_update_interval,
            iterations: 0,
        }
    }

    /// The online network.
    pub fn network(&self) -> &MultilayerPerceptron<V, H, O, IN, HID, ACTIONS, Opt> {
        &self.network
    }

    /// The online network, to change its rates or weights.
    pub fn network_mut(&mut self) -> &mut MultilayerPerceptron<V, H, O, IN, HID, ACTIONS, Opt> {
        &mut self.network
    }

    /// The target network: the online weights as of the last refresh.
    pub fn target(&self) -> &InferencePerceptron<V, H, O, IN, HID, ACTIONS> {
        &self.target
    }
}

impl<V, H, O, const IN: usize, const HID: usize, const ACTIONS: usize, Opt> QValues<V>
    for QNetwork<V, H, O, IN, HID, ACTIONS, Opt>
where
    V: Scalar,
    H: Activation<V>,
    O: Activation<V>,
    Opt: Optimizer<V>,
{
    /// The online network's output for `action` (0 for an action out of
    /// range).
    fn q_value(&self, state: usize, action: usize) -> V {
        let outputs = self.network.evaluate(&(self.inputs)(state));
        outputs.get(action).copied().unwrap_or(V::ZERO)
    }

    /// The target network's output for `action` (0 for an action out of
    /// range).
    fn future_q_value(&mut self, state: usize, action: usize) -> V {
        let outputs = self.target.feed_forward(&(self.inputs)(state));
        outputs.get(action).copied().unwrap_or(V::ZERO)
    }

    /// Trains the online network once towards `value` for `action`, unless
    /// its output already equals it (an action out of range is ignored).
    fn set_q_value(&mut self, state: usize, action: usize, value: V) {
        let mut targets = self.network.feed_forward(&(self.inputs)(state));
        let Some(target) = targets.get_mut(action) else {
            return;
        };
        if *target != value {
            *target = value;
            self.network.train(&targets);
            self.iterations += 1;
            if self.iterations >= self.target_update_interval {
                self.iterations = 0;
                self.target = self.network.to_inference();
            }
        }
    }
}

/// A setting that a [`QLearner`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SettingError {
    /// The learning rate is not in `0..=1`.
    LearningRate,
    /// The discount factor is not in `0..=1`.
    DiscountFactor,
    /// The exploration percentage is above 100.
    RandomActionPercent,
}

impl core::fmt::Display for SettingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::LearningRate => "the learning rate must be between 0 and 1",
            Self::DiscountFactor => "the discount factor must be between 0 and 1",
            Self::RandomActionPercent => "the exploration percentage must be at most 100",
        })
    }
}

impl core::error::Error for SettingError {}

/// One step's outcome, reported to [`QLearner::update_from_experience`].
#[doc(alias = "experience_t")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Experience<V> {
    /// The state the step started in; the update changes its Q value. A state
    /// of `STATES` or more changes nothing (tinymind (C++)'s invalid state).
    pub state: usize,
    /// The action taken.
    pub action: usize,
    /// The reward it earned.
    pub reward: V,
    /// The state it led to. One of `STATES` or more ends the episode.
    pub new_state: usize,
}

/// A Q-learning agent over `STATES` states and `ACTIONS` actions. It owns its
/// [`Environment`] and its Q values (a [`QTable`] unless built with
/// [`with_q_values`](Self::with_q_values)).
#[derive(Clone, Debug)]
pub struct QLearner<V, E, const STATES: usize, const ACTIONS: usize, Q = QTable<V, STATES, ACTIONS>>
{
    environment: E,
    q_values: Q,
    state: Option<usize>,
    learning_rate: V,
    discount_factor: V,
    random_action_decision_point: usize,
}

impl<V: Scalar, E: Environment<ACTIONS>, const STATES: usize, const ACTIONS: usize>
    QLearner<V, E, STATES, ACTIONS>
{
    /// A learner with a zeroed [`QTable`].
    ///
    /// An error unless `learning_rate` and `discount_factor` are in `0..=1` and
    /// `random_action_decision_point`, the exploration percentage, is at most 100.
    pub fn new(
        environment: E,
        learning_rate: V,
        discount_factor: V,
        random_action_decision_point: usize,
    ) -> Result<Self, SettingError> {
        Self::with_q_values(
            environment,
            QTable::new(),
            learning_rate,
            discount_factor,
            random_action_decision_point,
        )
    }
}

impl<V: Scalar, E: Environment<ACTIONS>, const STATES: usize, const ACTIONS: usize, Q: QValues<V>>
    QLearner<V, E, STATES, ACTIONS, Q>
{
    /// A learner over the given Q values; otherwise as [`new`](QLearner::new).
    pub fn with_q_values(
        environment: E,
        q_values: Q,
        learning_rate: V,
        discount_factor: V,
        random_action_decision_point: usize,
    ) -> Result<Self, SettingError> {
        // The C++ static_asserts.
        const {
            assert!(STATES > 1, "a QLearner needs at least two states");
            assert!(ACTIONS > 1, "a QLearner needs at least two actions");
        }
        let mut learner = Self {
            environment,
            q_values,
            state: None,
            learning_rate: V::ZERO,
            discount_factor: V::ZERO,
            random_action_decision_point: 0,
        };
        learner.set_learning_rate(learning_rate)?;
        learner.set_discount_factor(discount_factor)?;
        learner.set_random_action_decision_point(random_action_decision_point)?;
        Ok(learner)
    }

    /// The environment.
    pub fn environment(&self) -> &E {
        &self.environment
    }

    /// The environment, mutably (for example to draw from its generator).
    pub fn environment_mut(&mut self) -> &mut E {
        &mut self.environment
    }

    /// The Q values.
    pub fn q_values(&self) -> &Q {
        &self.q_values
    }

    /// The Q values, mutably.
    pub fn q_values_mut(&mut self) -> &mut Q {
        &mut self.q_values
    }

    /// The Q value of taking `action` in `state`.
    pub fn q_value(&self, state: usize, action: usize) -> V {
        self.q_values.q_value(state, action)
    }

    /// Sets the Q value of taking `action` in `state`.
    pub fn set_q_value(&mut self, state: usize, action: usize, value: V) {
        self.q_values.set_q_value(state, action, value);
    }

    /// The learning rate.
    pub fn learning_rate(&self) -> V {
        self.learning_rate
    }

    /// Sets the learning rate. One outside `0..=1` is an error and changes nothing.
    pub fn set_learning_rate(&mut self, rate: V) -> Result<(), SettingError> {
        if !is_in_unit_interval(rate) {
            return Err(SettingError::LearningRate);
        }
        self.learning_rate = rate;
        Ok(())
    }

    /// The discount factor.
    pub fn discount_factor(&self) -> V {
        self.discount_factor
    }

    /// Sets the discount factor. One outside `0..=1` is an error and changes nothing.
    pub fn set_discount_factor(&mut self, factor: V) -> Result<(), SettingError> {
        if !is_in_unit_interval(factor) {
            return Err(SettingError::DiscountFactor);
        }
        self.discount_factor = factor;
        Ok(())
    }

    /// How often the learner explores, in percent: 0 never, 100 always.
    pub fn random_action_decision_point(&self) -> usize {
        self.random_action_decision_point
    }

    /// Sets the exploration percentage. One above 100 is an error and changes nothing.
    pub fn set_random_action_decision_point(&mut self, percent: usize) -> Result<(), SettingError> {
        if percent > 100 {
            return Err(SettingError::RandomActionPercent);
        }
        self.random_action_decision_point = percent;
        Ok(())
    }

    /// The current state, `None` at the start of an episode.
    pub fn state(&self) -> Option<usize> {
        self.state
    }

    /// Sets the current state if it is below `STATES`.
    pub fn set_state(&mut self, state: usize) {
        if state < STATES {
            self.state = Some(state);
        }
    }

    /// Forgets the current state (the C++ invalid state), as at the start of
    /// an episode.
    pub fn start_new_episode(&mut self) {
        self.state = None;
    }

    /// Chooses an action in `state` (exploring or exploiting), makes `state`
    /// the current state and returns the action, or `None` if `state` has no
    /// valid action.
    pub fn take_action(&mut self, state: usize) -> Option<usize> {
        let action = self.choose_action(state);
        self.set_state(state);
        action
    }

    /// Learns from a step: updates the Q value of `experience.action` in
    /// `experience.state` (unless the learning rate is 0 or one of the two is out of
    /// range), whatever the learner's current state, and moves to
    /// `experience.new_state`. A new state that is not below `STATES` ends the episode: its
    /// value is 0, and the learner then has no current state.
    pub fn update_from_experience(&mut self, experience: &Experience<V>) {
        let learning_rate = self.learning_rate;
        if learning_rate > V::ZERO && experience.state < STATES && experience.action < ACTIONS {
            let one_minus_learning_rate = V::ONE - learning_rate;
            let discount_factor = self.discount_factor;
            let old_q_value = self.q_values.q_value(experience.state, experience.action);
            let future_q_value = self.future_q_value(experience.new_state);
            let q_value = (one_minus_learning_rate * old_q_value)
                + (learning_rate * (experience.reward + (discount_factor * future_q_value)));
            self.q_values
                .set_q_value(experience.state, experience.action, q_value);
        }
        self.state = None;
        self.set_state(experience.new_state);
    }

    /// max over the actions valid in `state` of their Q value, from the action
    /// [`best_action`](Self::best_action) picks (the first valid one when all
    /// tie, since each is then the maximum); 0 when none is valid or `state` is out of
    /// range. Never draws from the generator.
    fn future_q_value(&mut self, state: usize) -> V {
        if state >= STATES {
            return V::ZERO;
        }
        let mut buffer = [0; ACTIONS];
        let count = self.environment.valid_actions(state, &mut buffer);
        let valid = buffer.get(..count).unwrap_or(&buffer);
        let Some(&first) = valid.first() else {
            return V::ZERO;
        };
        let action = self.best_action(state, valid).unwrap_or(first);
        self.q_values.future_q_value(state, action)
    }

    fn choose_action(&mut self, state: usize) -> Option<usize> {
        let mut buffer = [0; ACTIONS];
        let count = self.environment.valid_actions(state, &mut buffer);
        let valid = buffer.get(..count).unwrap_or(&buffer);
        if self.should_choose_random_action() {
            self.random_action(valid)
        } else {
            match self.best_action(state, valid) {
                Some(action) => Some(action),
                None => self.random_action(valid),
            }
        }
    }

    fn should_choose_random_action(&mut self) -> bool {
        match self.random_action_decision_point {
            0 => false,
            100 => true,
            // 100 equally likely values, `point` of them below it: a random
            // action with probability exactly point / 100.
            point => self.environment.random_int(0, 99) < point,
        }
    }

    fn random_action(&mut self, valid: &[usize]) -> Option<usize> {
        match valid {
            [] => None,
            [action] => Some(*action),
            _ => {
                let index = self.environment.random_int(0, valid.len() - 1);
                valid.get(index).copied()
            }
        }
    }

    /// tinymind (C++)'s `ArgMaxPolicy::selectBestActionForState`.
    fn best_action(&self, state: usize, valid: &[usize]) -> Option<usize> {
        match valid {
            [] => None,
            [action] => Some(*action),
            [a0, a1] => {
                let (q0, q1) = (
                    self.q_values.q_value(state, *a0),
                    self.q_values.q_value(state, *a1),
                );
                if q0 > q1 {
                    Some(*a0)
                } else if q1 > q0 {
                    Some(*a1)
                } else {
                    // A tie is no preference, as below.
                    None
                }
            }
            [first, rest @ ..] => {
                // The largest Q value, whatever its sign (the first of equal
                // maxima). Only when every valid action ties, as in an
                // unvisited state of a zeroed table, is there no preference:
                // `None` makes the caller take a random action (and the
                // update's bootstrap any of them, since each is the maximum).
                let mut best_action = *first;
                let mut best_q_value = self.q_values.q_value(state, best_action);
                let mut all_tied = true;
                for &action in rest {
                    let q_value = self.q_values.q_value(state, action);
                    if q_value != best_q_value {
                        all_tied = false;
                    }
                    if q_value > best_q_value {
                        best_q_value = q_value;
                        best_action = action;
                    }
                }
                if all_tied { None } else { Some(best_action) }
            }
        }
    }
}

/// Whether a rate is usable. A NaN is not.
fn is_in_unit_interval<V: Scalar>(value: V) -> bool {
    V::ZERO <= value && value <= V::ONE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Q16_16;

    /// Two cells in a row: action 1 leads from cell 0 to cell 1, which ends the episode if
    /// `ends`.
    struct Pair {
        ends: bool,
    }

    impl Environment<2> for Pair {
        fn valid_actions(&self, state: usize, actions: &mut [usize; 2]) -> usize {
            *actions = [0, 1];
            if state == 1 && self.ends { 0 } else { 2 }
        }

        fn random_int(&mut self, min: usize, _max: usize) -> usize {
            min
        }
    }

    type Learner<V> = QLearner<V, Pair, 2, 2>;

    fn new<V: Scalar>(rate: V, discount: V, percent: usize) -> Result<Learner<V>, SettingError> {
        Learner::new(Pair { ends: true }, rate, discount, percent)
    }

    #[test]
    fn settings_out_of_range_are_errors_that_change_nothing() {
        let error = |built: Result<Learner<Q16_16>, _>| built.err();
        let (zero, one) = (Q16_16::ZERO, Q16_16::ONE);
        let (below, above) = (Q16_16::from_raw(-1), Q16_16::from_raw(one.raw() + 1));
        assert_eq!(error(new(zero, one, 100)), None);
        for bad in [below, above] {
            assert_eq!(error(new(bad, one, 0)), Some(SettingError::LearningRate));
            assert_eq!(error(new(one, bad, 0)), Some(SettingError::DiscountFactor));
        }
        let percent = Some(SettingError::RandomActionPercent);
        assert_eq!(error(new(one, one, 101)), percent);

        let mut learner = new(0.25f32, 0.5, 10).unwrap();
        for bad in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            assert!(learner.set_learning_rate(bad).is_err());
            assert!(learner.set_discount_factor(bad).is_err());
        }
        assert!(learner.set_random_action_decision_point(101).is_err());
        assert_eq!(learner.learning_rate(), 0.25);
        assert_eq!(learner.discount_factor(), 0.5);
        assert_eq!(learner.random_action_decision_point(), 10);
    }

    /// The value of a state without valid actions is 0, whatever is stored for it.
    #[test]
    fn a_state_without_actions_adds_nothing_to_the_target() {
        for (ends, expected) in [(true, 1.0f32), (false, 4.0)] {
            let mut learner = Learner::new(Pair { ends }, 1.0, 0.5, 0).unwrap();
            learner.set_q_value(1, 0, 6.0);
            learner.update_from_experience(&Experience {
                state: 0,
                action: 1,
                reward: 1.0,
                new_state: 1,
            });
            assert_eq!(learner.q_value(0, 1), expected);
        }
    }

    /// Q values that count what the learner stores.
    struct Stored(usize);

    impl QValues<f32> for Stored {
        fn q_value(&self, _state: usize, _action: usize) -> f32 {
            8.0
        }

        fn future_q_value(&mut self, _state: usize, _action: usize) -> f32 {
            8.0
        }

        fn set_q_value(&mut self, _state: usize, _action: usize, value: f32) {
            // The reward alone: the new state is out of range or the discount is 0.
            assert_eq!(value, 1.0);
            self.0 += 1;
        }
    }

    #[test]
    fn an_action_out_of_range_learns_nothing() {
        let mut learner: QLearner<f32, Pair, 2, 2, Stored> =
            QLearner::with_q_values(Pair { ends: false }, Stored(0), 1.0, 0.0, 0).unwrap();
        for (action, stored) in [(1, 1), (2, 1), (99, 1), (0, 2)] {
            learner.update_from_experience(&Experience {
                state: 0,
                action,
                reward: 1.0,
                new_state: 1,
            });
            assert_eq!(learner.state(), Some(1));
            assert_eq!(learner.q_values().0, stored);
        }
    }

    #[test]
    fn a_state_out_of_range_learns_nothing_and_ends_the_episode() {
        let pair = Pair { ends: false };
        let mut learner: QLearner<f32, Pair, 2, 2, Stored> =
            QLearner::with_q_values(pair, Stored(0), 1.0, 0.5, 0).unwrap();
        for (state, new_state, stored) in [(1, 2, 1), (2, 2, 1), (0, 99, 2), (99, 99, 2)] {
            learner.set_state(1);
            learner.update_from_experience(&Experience {
                state,
                action: 0,
                reward: 1.0,
                new_state,
            });
            assert_eq!(learner.state(), None);
            assert_eq!(learner.q_values().0, stored);
        }
        learner.set_state(2);
        assert_eq!(learner.state(), None);
    }
}
