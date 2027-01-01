//! The error of a setting that is refused, and the checks behind it.

use crate::qformat::Scalar;
use core::fmt;

/// A setting that a network, an optimizer, a [`QLearner`](crate::qlearn::QLearner) or a
/// gate for uncertain predictions refuses. Printed, it says what the setting has to be.
///
/// ```
/// use tinymind::{Adam, Q16_16, SettingError};
///
/// let beta = Q16_16::from_f64(0.9);
/// // Without an epsilon, a weight that has had no gradient yet would divide by zero.
/// assert_eq!(Adam::new(beta, beta, Q16_16::ZERO), Err(SettingError::Epsilon));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SettingError {
    /// The learning rate is negative, infinite or a NaN, or above 1 in a `QLearner`.
    LearningRate,
    /// The momentum rate is not in `0..=1`.
    MomentumRate,
    /// The acceleration rate is not in `0..=1`.
    AccelerationRate,
    /// The lower end of the gradient clip is above the upper one, or an end is a NaN.
    GradientClip,
    /// Adam's `beta1` is not at least 0 and below 1.
    Beta1,
    /// Adam's `beta2` is not at least 0 and below 1.
    Beta2,
    /// RMSprop's decay is not at least 0 and below 1.
    Decay,
    /// The epsilon of Adam or RMSprop is not finite and above 0. For `AdamFloat` and
    /// `RmsPropFloat` that has to hold in `f32`.
    Epsilon,
    /// The rate of the weight decay, lambda, is not in `0..=1`.
    WeightDecay,
    /// The factor of a step decay is not in `0..=1`.
    DecayFactor,
    /// The discount factor of a `QLearner` is not in `0..=1`.
    DiscountFactor,
    /// The exploration percentage of a `QLearner` is above 100.
    RandomActionPercent,
    /// The fraction of scores above a streaming quantile is above 65536, 1 in Q16.
    ExceedFraction,
    /// The step of a streaming quantile is not in `1..=65536`.
    QuantileStep,
    /// The largest score of a streaming quantile is above 65535.
    LargestScore,
    /// The first estimate of a streaming quantile is above its largest score.
    QuantileSeed,
    /// The rate shift of an abstention gate is above 16.
    RateShift,
    /// The first rate of an abstention gate is above 65536, 1 in Q16.
    InitialRate,
}

impl fmt::Display for SettingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::LearningRate => {
                "the learning rate must be finite and at least 0, and at most 1 in a QLearner"
            }
            Self::MomentumRate => "the momentum rate must be between 0 and 1",
            Self::AccelerationRate => "the acceleration rate must be between 0 and 1",
            Self::GradientClip => "the gradient clip must not start above its end",
            Self::Beta1 => "beta1 must be at least 0 and below 1",
            Self::Beta2 => "beta2 must be at least 0 and below 1",
            Self::Decay => "the decay must be at least 0 and below 1",
            Self::Epsilon => "epsilon must be finite and above 0",
            Self::WeightDecay => "the weight decay must be between 0 and 1",
            Self::DecayFactor => "the factor of the step decay must be between 0 and 1",
            Self::DiscountFactor => "the discount factor must be between 0 and 1",
            Self::RandomActionPercent => "the exploration percentage must be at most 100",
            Self::ExceedFraction => "the fraction of scores above must be at most 65536",
            Self::QuantileStep => "the step must be between 1 and 65536",
            Self::LargestScore => "the largest score must be at most 65535",
            Self::QuantileSeed => "the first estimate must be at most the largest score",
            Self::RateShift => "the rate shift must be at most 16",
            Self::InitialRate => "the first rate must be at most 65536",
        })
    }
}

impl core::error::Error for SettingError {}

/// `value`, if it is in `0..=1`.
pub(crate) fn in_unit_interval<V: Scalar>(value: V, or: SettingError) -> Result<V, SettingError> {
    // False for a NaN, as in the other checks.
    if V::ZERO <= value && value <= V::ONE {
        Ok(value)
    } else {
        Err(or)
    }
}

/// `value`, if it is at least 0 and below 1: the share of an old average that a new one
/// keeps. With 1 the average would never move.
pub(crate) fn share<V: Scalar>(value: V, or: SettingError) -> Result<V, SettingError> {
    if V::ZERO <= value && value < V::ONE {
        Ok(value)
    } else {
        Err(or)
    }
}

/// `value`, if it is finite and at least 0.
#[allow(clippy::eq_op)] // `value - value` is the test for infinity
pub(crate) fn at_least_zero<V: Scalar>(value: V, or: SettingError) -> Result<V, SettingError> {
    // Infinity less itself is a NaN; everything else gives 0.
    if V::ZERO <= value && value - value == V::ZERO {
        Ok(value)
    } else {
        Err(or)
    }
}

/// `value`, if it is finite and above 0.
pub(crate) fn above_zero<V: Scalar>(value: V, or: SettingError) -> Result<V, SettingError> {
    if value == V::ZERO {
        return Err(or);
    }
    at_least_zero(value, or)
}

/// `range`, if its lower end is not above its upper one.
pub(crate) fn clip<V: Scalar>(range: Option<(V, V)>) -> Result<Option<(V, V)>, SettingError> {
    match range {
        Some((low, high)) if low <= high => Ok(range),
        None => Ok(None),
        Some(_) => Err(SettingError::GradientClip),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::{Scheduled, StepDecay, WeightDecay};
    use crate::{Adam, Linear, MultilayerPerceptron, Q16_16, RmsProp, Sgd};
    use std::string::ToString;

    fn network<V: Scalar>() -> MultilayerPerceptron<V, Linear, Linear, 1, 1, 1>
    where
        Linear: crate::Activation<V>,
    {
        MultilayerPerceptron::new(|| V::ZERO)
    }

    #[test]
    fn a_refused_rate_leaves_the_old_one() {
        let mut nn = network::<f32>();
        nn.set_learning_rate(3.0).unwrap();
        for bad in [-0.1, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert_eq!(nn.set_learning_rate(bad), Err(SettingError::LearningRate));
            assert_eq!(nn.learning_rate(), 3.0);
            assert_eq!(nn.set_momentum_rate(bad), Err(SettingError::MomentumRate));
            let acceleration = nn.set_acceleration_rate(bad);
            assert_eq!(acceleration, Err(SettingError::AccelerationRate));
        }
        assert!(nn.set_learning_rate(0.0).is_ok());
        assert!(nn.set_momentum_rate(1.0).is_ok() && nn.set_momentum_rate(1.1).is_err());
        assert!(nn.set_acceleration_rate(1.0).is_ok());
        assert!(nn.set_acceleration_rate(1.1).is_err());

        let mut nn = network::<Q16_16>();
        let below = Q16_16::from_raw(-1);
        assert_eq!(nn.set_learning_rate(below), Err(SettingError::LearningRate));
        assert!(nn.set_learning_rate(Q16_16::from_raw(i32::MAX)).is_ok());
        assert_eq!(nn.set_momentum_rate(below), Err(SettingError::MomentumRate));
    }

    #[test]
    fn a_clip_that_starts_above_its_end_is_refused() {
        let mut nn = network::<f64>();
        for bad in [(1.0, -1.0), (f64::NAN, 1.0), (-1.0, f64::NAN)] {
            assert_eq!(
                nn.set_gradient_clip(Some(bad)),
                Err(SettingError::GradientClip)
            );
        }
        for good in [None, Some((0.5, 0.5)), Some((f64::NEG_INFINITY, 1.0))] {
            assert_eq!(nn.set_gradient_clip(good), Ok(()));
        }
    }

    #[test]
    fn optimizers_refuse_what_they_cannot_train_with() {
        let q = Q16_16::from_raw;
        let (half, one) = (q(1 << 15), Q16_16::ONE);
        for bad in [q(-1), one] {
            assert_eq!(Adam::new(bad, half, half), Err(SettingError::Beta1));
            assert_eq!(Adam::new(half, bad, half), Err(SettingError::Beta2));
            assert_eq!(RmsProp::new(bad, half), Err(SettingError::Decay));
        }
        for bad in [q(-1), q(0)] {
            assert_eq!(Adam::new(half, half, bad), Err(SettingError::Epsilon));
            assert_eq!(RmsProp::new(half, bad), Err(SettingError::Epsilon));
        }
        assert!(Adam::new(q(0), q(0), q(1)).is_ok());
        for bad in [q(-1), one + q(1)] {
            assert_eq!(WeightDecay::new(Sgd, bad), Err(SettingError::WeightDecay));
            assert_eq!(StepDecay::new(1, bad), Err(SettingError::DecayFactor));
        }
        assert!(WeightDecay::new(Sgd, f32::NAN).is_err() && StepDecay::new(1, f32::NAN).is_err());
        let neutral = WeightDecay::new(Sgd, q(0)).unwrap();
        let _ = Scheduled::new(neutral, StepDecay::new(0, one).unwrap());
    }

    #[cfg(any(feature = "std", feature = "libm"))]
    #[test]
    fn floating_point_optimizers_refuse_them_too() {
        use crate::{AdamFloat, RmsPropFloat};
        for bad in [-0.1, 1.0, f64::NAN] {
            assert_eq!(AdamFloat::new(bad, 0.9, 1e-8), Err(SettingError::Beta1));
            assert_eq!(AdamFloat::new(0.9, bad, 1e-8), Err(SettingError::Beta2));
            assert_eq!(RmsPropFloat::new(bad, 1e-8), Err(SettingError::Decay));
        }
        // An `f32` network rounds 1e-50 to 0 and 1e50 to infinity.
        for bad in [0.0, -1e-8, 1e-50, 1e50, f64::INFINITY, f64::NAN] {
            assert_eq!(AdamFloat::new(0.9, 0.999, bad), Err(SettingError::Epsilon));
            assert_eq!(RmsPropFloat::new(0.9, bad), Err(SettingError::Epsilon));
        }
        assert!(AdamFloat::new(0.0, 0.0, 1e-30).is_ok());
    }

    #[test]
    fn the_message_says_what_the_setting_must_be() {
        let message = SettingError::MomentumRate.to_string();
        assert_eq!(message, "the momentum rate must be between 0 and 1");
    }
}
