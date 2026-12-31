//! What the trainable networks store for each weight and each neuron, and the plain SGD
//! step, which the feed-forward and the recurrent networks share.

use crate::qformat::Scalar;

/// One weighted edge to a neuron in the next layer (C++ `TrainableConnection`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Connection<V> {
    pub weight: V,
    pub delta_weight: V,
    pub previous_delta_weight: V,
    pub gradient: V,
}

impl<V: Copy> Connection<V> {
    /// C++ `setDeltaWeight`: the old delta becomes the previous delta.
    pub(crate) fn set_delta_weight(&mut self, value: V) {
        self.previous_delta_weight = self.delta_weight;
        self.delta_weight = value;
    }
}

/// A neuron and its outgoing connections (C++ `TrainableNeuron`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Neuron<V, const N: usize> {
    pub output: V,
    pub node_delta: V,
    pub connections: [Connection<V>; N],
}

impl<V: Scalar, const N: usize> Default for Neuron<V, N> {
    fn default() -> Self {
        Self {
            output: V::ZERO,
            node_delta: V::ZERO,
            connections: [Connection::default(); N],
        }
    }
}

impl<V: Scalar, const N: usize> Neuron<V, N> {
    /// C++ `TrainableNeuron::initializeWeights`: one random weight per connection,
    /// in connection order, then zero the delta weights.
    pub(crate) fn initialize_weights(&mut self, random_weight: &mut impl FnMut() -> V) {
        for c in &mut self.connections {
            c.weight = random_weight();
        }
        for c in &mut self.connections {
            c.set_delta_weight(V::ZERO);
        }
    }
}

/// SGD with momentum and "acceleration" (C++ `updateConnectionWeightsImpl`, SGD path):
/// `dw = lr * g + momentum * dw[t-1] + acceleration * dw[t-2]`, `w += dw`, the
/// step `lr * g` rounded to nearest and the two momentum products toward zero.
///
/// `clip` is the gradient clipping range, `(min, max)` (C++
/// `GradientClipByValue`), applied to weights and bias weights alike.
pub(crate) fn update_connection<V: Scalar>(
    c: &mut Connection<V>,
    (lr, momentum, acceleration): (V, V, V),
    clip: Option<(V, V)>,
) {
    let gradient = match clip {
        Some(range) => clip_gradient(c.gradient, range),
        None => c.gradient,
    };
    // The step rounds to nearest, so steps below one LSB do not drift one way;
    // the momentum terms round toward zero, so an undriven delta weight decays
    // to 0.
    let new_delta_weight = lr.mul_round_nearest(gradient)
        + momentum.mul_round_toward_zero(c.delta_weight)
        + acceleration.mul_round_toward_zero(c.previous_delta_weight);
    let current_weight = c.weight;
    c.set_delta_weight(new_delta_weight);
    c.weight = current_weight + new_delta_weight;
}

/// C++ `GradientClipByValue::clip`: two tests, max first, so a range with
/// `min > max` gives `max` for large gradients and `min` for small ones rather
/// than panicking as `clamp` would.
pub(crate) fn clip_gradient<V: Scalar>(gradient: V, (min, max): (V, V)) -> V {
    if gradient > max {
        max
    } else if gradient < min {
        min
    } else {
        gradient
    }
}
