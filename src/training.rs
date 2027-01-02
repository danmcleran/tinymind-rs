//! Training controls for the trainable networks, ported from tinymind (C++)
//! `cpp/weightDecay.hpp`, `cpp/learningRateSchedule.hpp`,
//! `cpp/earlyStopping.hpp` and `cpp/teacherForcing.hpp`.
//!
//! - **[`WeightDecay`]** (L2) shrinks every connection weight, but no bias
//!   weight, by `learning rate * lambda * weight` before each update. With
//!   plain SGD (no momentum) this is the gradient step of an L2 penalty
//!   `(lambda / 2) * w^2`; the shrink does not enter the momentum terms, so
//!   with momentum, and under Adam and RMSprop, it is decoupled weight decay
//!   (AdamW). In fixed point it keeps weights from growing until they
//!   overflow.
//! - **[`Scheduled`]** with a [`StepDecay`] multiplies the learning rate by a
//!   factor every `interval` training steps. Read the current rate with the
//!   network's `learning_rate()`. Any other schedule is a call to
//!   `set_learning_rate` between steps.
//! - **[`EarlyStopping`]** watches an error (training or validation) and says
//!   when it has not improved for `patience` checks in a row. It is not tied
//!   to a network; the training loop asks it.
//! - **[`ScheduledSampling`]** picks, for each step of a sequence, whether a
//!   recurrent network's next input is the true value or its own previous
//!   prediction, moving from always-true to always-prediction over a number
//!   of training steps (teacher forcing with a decaying ratio). Like
//!   [`EarlyStopping`], the training loop asks it.
//!
//! [`WeightDecay`] and [`Scheduled`] wrap an optimizer ([`Sgd`](crate::Sgd),
//! [`Adam`](crate::Adam), ...) and are passed to `with_optimizer` on
//! [`MultilayerPerceptron`](crate::MultilayerPerceptron),
//! [`NeuralNetwork`](crate::NeuralNetwork) or a [recurrent network](crate::recurrent), as tinymind (C++) takes
//! `L2WeightDecay` and `StepDecaySchedule` as policies. A network built
//! without them compiles no decay or schedule code and stores nothing for
//! them. With them, fixed-point results are bit-identical to the C++ network
//! built with the same policies. tinymind (C++)'s policies are fixed-point
//! only, so for `f32` and `f64` there is no C++ counterpart to compare with.
//!
//! The wrappers are part of the network's optimizer, which is fixed when the
//! network is built: to change `lambda` or the schedule, build the wrapper
//! with the values wanted, or adjust the rate between steps with
//! `set_learning_rate`.
//!
//! ```
//! use tinymind::training::{Scheduled, StepDecay, WeightDecay};
//! use tinymind::{MultilayerPerceptron, Q16_16, Sgd, Sigmoid, Tanh};
//!
//! // tinymind (C++)'s defaults for Q16.16: lambda 66/65536 (0.001), and the
//! // rate times 0.9 every 1000 steps.
//! let optimizer = Scheduled::new(
//!     WeightDecay::new(Sgd, Q16_16::from_raw(66))?,
//!     StepDecay::<Q16_16>::default(),
//! );
//! let mut seed = 1u32;
//! let mut nn = MultilayerPerceptron::<Q16_16, Tanh, Sigmoid, 2, 4, 1, _>::with_optimizer(
//!     || {
//!         seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
//!         Q16_16::from_raw((seed >> 16) as i32 % 32_769 - 16_384)
//!     },
//!     optimizer,
//! );
//!
//! let samples = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)];
//! for step in 0..2_500 {
//!     let (x, t) = samples[step % 4];
//!     nn.feed_forward(&x.map(Q16_16::from_int));
//!     nn.train(&[Q16_16::from_int(t)]);
//! }
//! // Two decays so far: 1/4 * 0.9 * 0.9, each product floored.
//! let factor = Q16_16::from_raw(58_982);
//! assert_eq!(nn.learning_rate(), Q16_16::from_raw(16_384) * factor * factor);
//! assert_eq!(nn.optimizer().schedule.steps_since_decay(), 500);
//! # Ok::<(), tinymind::SettingError>(())
//! ```

// The sealed optimizer trait's methods take the crate-private `Connection`;
// see `crate::optimizer`.
#![allow(private_interfaces)]

use crate::connection::Connection;
use crate::optimizer::sealed::OptimizerImpl;
use crate::qformat::Scalar;
use crate::setting::{self, SettingError};

/// L2 weight decay around an optimizer: before each update every connection weight, but no
/// bias weight, becomes `w - learning rate * lambda * w`, then `optimizer` takes its
/// step.
///
/// In a Q format the product of the three is formed at full width and rounded to nearest
/// once, so `learning rate * lambda` may be far below one LSB. A weight smaller than
/// `LSB / (2 * learning rate * lambda)` stays as it is: 0.76 in Q16.16 at a learning rate of
/// 0.01 with the lambda below. So the decay limits large weights rather than shrinking all.
///
/// tinymind (C++)'s default lambda is 0.001 rounded to the format and kept at
/// one LSB or more: `Q16_16::from_raw(66)` and `Q8_8::from_raw(1)` (0.001 is
/// below one Q8.8 LSB). A lambda of 0 gives the same results as `optimizer`
/// alone.
#[doc(alias = "L2WeightDecay")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightDecay<Opt, V> {
    /// The optimizer that takes each step after the decay.
    pub optimizer: Opt,
    lambda: V,
}

impl<Opt, V: Scalar> WeightDecay<Opt, V> {
    /// `optimizer` with L2 weight decay `lambda`. A `lambda` outside `0..=1` is an error.
    pub fn new(optimizer: Opt, lambda: V) -> Result<Self, SettingError> {
        let lambda = setting::in_unit_interval(lambda, SettingError::WeightDecay)?;
        Ok(Self { optimizer, lambda })
    }

    /// The decay rate.
    pub fn lambda(&self) -> V {
        self.lambda
    }
}

impl<V: Scalar, Opt: OptimizerImpl<V>> OptimizerImpl<V> for WeightDecay<Opt, V> {
    fn begin_step(&mut self) {
        self.optimizer.begin_step();
    }

    fn update_weight(&self, c: &mut Connection<V>, rates: (V, V, V), clip: Option<(V, V)>) {
        self.optimizer.update_weight(c, rates, clip);
    }

    fn weight_decay(&self) -> Option<V> {
        Some(self.lambda)
    }

    fn next_learning_rate(&mut self, rate: V) -> V {
        self.optimizer.next_learning_rate(rate)
    }
}

/// A learning-rate schedule around an optimizer (C++ `StepDecaySchedule` as
/// the `LearningRateSchedulePolicy`): after each update the network's
/// learning rate becomes `schedule.step(rate)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scheduled<Opt, V> {
    /// The optimizer that takes each step.
    pub optimizer: Opt,
    /// The schedule, with its step count.
    pub schedule: StepDecay<V>,
}

impl<Opt, V> Scheduled<Opt, V> {
    /// `optimizer` with the learning rate following `schedule`.
    pub const fn new(optimizer: Opt, schedule: StepDecay<V>) -> Self {
        Self {
            optimizer,
            schedule,
        }
    }
}

impl<V: Scalar, Opt: OptimizerImpl<V>> OptimizerImpl<V> for Scheduled<Opt, V> {
    fn begin_step(&mut self) {
        self.optimizer.begin_step();
    }

    fn update_weight(&self, c: &mut Connection<V>, rates: (V, V, V), clip: Option<(V, V)>) {
        self.optimizer.update_weight(c, rates, clip);
    }

    fn weight_decay(&self) -> Option<V> {
        self.optimizer.weight_decay()
    }

    fn next_learning_rate(&mut self, rate: V) -> V {
        let rate = self.optimizer.next_learning_rate(rate);
        self.schedule.step(rate)
    }
}

/// Step-decay learning-rate schedule: every `interval` training steps the learning rate is
/// multiplied by `factor`.
///
/// A network trained with [`Scheduled`] calls [`step`](Self::step) after each
/// weight update, so the rate used by update `n` (counting from 1) is the initial
/// rate times `factor^((n - 1) / interval)`, each product rounded as the
/// value type rounds. An interval of 0 decays after every step, as 1 does.
///
/// `StepDecay::<Q16_16>::default()` and `StepDecay::<Q8_8>::default()` are tinymind (C++)'s
/// defaults: interval 1000 and factor 0.9 rounded to the format (58982/65536 and 230/256).
/// The counts are `u32`, so the schedule is the same size on a microcontroller and a 64-bit
/// host.
#[doc(alias = "StepDecaySchedule")]
#[doc(alias = "size_t")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepDecay<V> {
    pub(crate) interval: u32,
    pub(crate) factor: V,
    pub(crate) count: u32,
}

impl<V: Scalar> StepDecay<V> {
    /// A schedule that multiplies the rate by `factor` every `interval` steps,
    /// starting its count at 0. A `factor` outside `0..=1` is an error.
    pub fn new(interval: u32, factor: V) -> Result<Self, SettingError> {
        let factor = setting::in_unit_interval(factor, SettingError::DecayFactor)?;
        Ok(Self::from_the_start(interval, factor))
    }

    /// Training steps between two decays.
    pub fn interval(&self) -> u32 {
        self.interval
    }

    /// What the learning rate is multiplied by at each decay.
    pub fn factor(&self) -> V {
        self.factor
    }
}

impl<V> StepDecay<V> {
    const fn from_the_start(interval: u32, factor: V) -> Self {
        Self {
            interval,
            factor,
            count: 0,
        }
    }

    /// Steps counted since the last decay (or since the start).
    pub fn steps_since_decay(&self) -> u32 {
        self.count
    }
}

impl<V: Scalar> StepDecay<V> {
    /// Count one training step and return the learning rate for the next one:
    /// `rate * factor` when this step completes an interval, else `rate`.
    pub fn step(&mut self, rate: V) -> V {
        self.count = self.count.saturating_add(1);
        if self.count >= self.interval {
            self.count = 0;
            return rate * self.factor;
        }
        rate
    }
}

impl Default for StepDecay<crate::Q16_16> {
    /// tinymind (C++)'s Q16.16 default: interval 1000, factor 58982/65536.
    fn default() -> Self {
        Self::from_the_start(1000, crate::Q16_16::from_raw(58_982))
    }
}

impl Default for StepDecay<crate::Q8_8> {
    /// tinymind (C++)'s Q8.8 default: interval 1000, factor 230/256.
    fn default() -> Self {
        Self::from_the_start(1000, crate::Q8_8::from_raw(230))
    }
}

/// Early stopping: reports when the error has not improved for `patience` checks in a row.
///
/// The first error checked becomes the best. After that, an error below the
/// best replaces it and resets the count; any other error (equal, larger, or
/// a floating-point NaN) adds one to the count, and
/// [`should_stop`](Self::should_stop) returns `true` once the count reaches
/// `patience`, and keeps returning `true` until an error improves on the best.
/// A NaN as the first error becomes the best, and no error is below it, so
/// check floating-point errors for NaN before passing them in.
///
/// The default patience is 100, tinymind (C++)'s default.
///
/// ```
/// use tinymind::training::EarlyStopping;
///
/// let mut stopper = EarlyStopping::new(2);
/// let errors = [0.9, 0.5, 0.6, 0.4, 0.4, 0.7, 0.3];
/// let stop = errors.iter().position(|&e| stopper.should_stop(e));
/// assert_eq!(stop, Some(5)); // 0.4 and then 0.7 did not improve on 0.4
/// assert_eq!(stopper.best_error(), Some(0.4));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EarlyStopping<V> {
    /// Checks without improvement after which training should stop.
    pub patience: u32,
    pub(crate) best: Option<V>,
    pub(crate) counter: u32,
}

impl<V> EarlyStopping<V> {
    /// Early stopping after `patience` checks without improvement.
    pub const fn new(patience: u32) -> Self {
        Self {
            patience,
            best: None,
            counter: 0,
        }
    }

    /// Forget the best error and the count, as before the first check.
    pub fn reset(&mut self) {
        self.best = None;
        self.counter = 0;
    }

    /// Checks since the error last improved.
    pub fn patience_counter(&self) -> u32 {
        self.counter
    }
}

impl<V: Copy> EarlyStopping<V> {
    /// The lowest error seen so far, or `None` before the first check.
    pub fn best_error(&self) -> Option<V> {
        self.best
    }
}

impl<V: Copy + PartialOrd> EarlyStopping<V> {
    /// Report `error` (training or validation) and return whether training
    /// should stop: `true` when `patience` checks in a row, this one included,
    /// have not improved on the best error.
    pub fn should_stop(&mut self, error: V) -> bool {
        match self.best {
            None => {
                self.best = Some(error);
                self.counter = 0;
                false
            }
            Some(best) if error < best => {
                self.best = Some(error);
                self.counter = 0;
                false
            }
            Some(_) => {
                // Saturating: past u32::MAX checks the answer stays `true`.
                self.counter = self.counter.saturating_add(1);
                self.counter >= self.patience
            }
        }
    }
}

impl<V> Default for EarlyStopping<V> {
    /// Patience 100, tinymind (C++)'s default.
    fn default() -> Self {
        Self::new(100)
    }
}

/// `part * 1000 / whole` rounded down, exact for any two counts; 1000 if
/// `part` is `whole` or more (C++ `ratioInThousandths`).
///
/// Where the product does not fit `usize` (on a 32-bit target from a part of
/// 4,294,968 on), the quotient is built one bit of 1000 at a time from a
/// remainder below `whole`, with no wider type.
fn ratio_in_thousandths(part: usize, whole: usize) -> u32 {
    if part >= whole {
        return 1000;
    }
    if let Some(product) = part.checked_mul(1000) {
        // `whole` is above `part`, so it is not 0.
        return product.checked_div(whole).unwrap_or(0) as u32;
    }
    // (a + b) mod whole for a and b below whole, and 1 if whole was taken out.
    let add_modulo = |a: usize, b: usize| {
        let room = whole.wrapping_sub(b);
        if a >= room {
            (a.wrapping_sub(room), 1)
        } else {
            (a.wrapping_add(b), 0)
        }
    };
    let (mut quotient, mut remainder) = (0u32, 0usize);
    for bit in (0..10).rev() {
        let (doubled, carry) = add_modulo(remainder, remainder);
        remainder = doubled;
        quotient = (quotient << 1).wrapping_add(carry);
        if (1000u32 >> bit) & 1 != 0 {
            let (sum, carry) = add_modulo(remainder, part);
            remainder = sum;
            quotient = quotient.wrapping_add(carry);
        }
    }
    quotient
}

/// Scheduled sampling for training a recurrent network on its own outputs
/// (C++ `ScheduledSampling`, `cpp/teacherForcing.hpp`).
///
/// When a network is trained to predict a sequence one step ahead, each
/// step's input can be the true value (teacher forcing) or the network's own
/// previous prediction. Training only on true values leaves the network
/// unprepared for its own errors when it later runs free; scheduled sampling
/// starts with the true value every time and, over `total_decay_steps`
/// training steps, moves linearly to the prediction every time.
///
/// [`select_input`](Self::select_input) picks one of the two. Inside the
/// decay window it rolls `draw() % 1000` and returns the true value when the
/// roll is below `(total - step) * 1000 / total`, rounded down and exact for
/// any number of steps; from step `total` on it
/// returns the prediction without calling `draw`. tinymind (C++) rolls with
/// `rand()`; pass the same generator, for example
/// `|| rng.next_i32() as u32` with [`GlibcRand`](crate::rand::GlibcRand), to
/// reproduce a C++ run. Call [`step`](Self::step) once per training step.
///
/// ```
/// use tinymind::rand::GlibcRand;
/// use tinymind::training::ScheduledSampling;
///
/// let mut rng = GlibcRand::new(7);
/// let mut sampler = ScheduledSampling::new(1000);
/// let (truth, prediction) = (1.0, 0.5);
/// // Step 0: the ratio is 1, so the true value always wins.
/// assert_eq!(sampler.select_input(truth, prediction, || rng.next_i32() as u32), truth);
/// for _ in 0..1000 {
///     sampler.step();
/// }
/// // After the decay window, always the prediction.
/// assert_eq!(sampler.teacher_forcing_ratio(), 0.0);
/// assert_eq!(sampler.select_input(truth, prediction, || unreachable!()), prediction);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduledSampling {
    pub(crate) total_decay_steps: usize,
    pub(crate) current_step: usize,
}

impl ScheduledSampling {
    /// A schedule that decays from always-true to always-prediction over
    /// `total_decay_steps` training steps. With 0 it returns the prediction
    /// from the start.
    pub const fn new(total_decay_steps: usize) -> Self {
        Self {
            total_decay_steps,
            current_step: 0,
        }
    }

    /// Return `ground_truth` or `prediction` for the next input, as described
    /// on the type. `draw` is called once inside the decay window and never
    /// after it.
    pub fn select_input<V>(&self, ground_truth: V, prediction: V, draw: impl FnOnce() -> u32) -> V {
        let remaining = match self.total_decay_steps.checked_sub(self.current_step) {
            Some(r) if r > 0 => r,
            _ => return prediction,
        };
        if draw() % 1000 < ratio_in_thousandths(remaining, self.total_decay_steps) {
            ground_truth
        } else {
            prediction
        }
    }

    /// Advance one training step (no further than `total_decay_steps`).
    pub fn step(&mut self) {
        if self.current_step < self.total_decay_steps {
            self.current_step += 1;
        }
    }

    /// Back to step 0: the true value every time.
    pub fn reset(&mut self) {
        self.current_step = 0;
    }

    /// The share of inputs that are true values: 1 at step 0, falling
    /// linearly to 0 at `total_decay_steps`.
    pub fn teacher_forcing_ratio(&self) -> f64 {
        if self.current_step >= self.total_decay_steps {
            return 0.0;
        }
        (self.total_decay_steps - self.current_step) as f64 / self.total_decay_steps as f64
    }

    /// Training steps taken so far, at most `total_decay_steps`.
    pub fn current_step(&self) -> usize {
        self.current_step
    }

    /// The length of the decay window.
    pub fn total_decay_steps(&self) -> usize {
        self.total_decay_steps
    }
}

/// C++ `L2WeightDecay::applyDecay` on every connection of `connections`:
/// `w - learning rate * lambda * w`, the product of the three rounded once.
/// Never inlined, so a network has one copy however many layers call it.
#[inline(never)]
pub(crate) fn decay_weights<V: Scalar>(connections: &mut [Connection<V>], rate: V, lambda: V) {
    for c in connections {
        c.weight = c.weight - rate.product_of_three(lambda, c.weight);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Q8_8, Q16_16};

    /// The threshold equals the 128-bit quotient for every pair of counts
    /// at the ends of `usize` and around the last one whose product fits.
    #[test]
    fn ratio_in_thousandths_is_exact() {
        let fits = usize::MAX / 1000;
        let half = usize::MAX / 2;
        let mut counts = [
            0,
            1,
            2,
            3,
            7,
            999,
            1000,
            1001,
            65_535,
            fits - 1,
            fits,
            fits + 1,
            fits * 3 + 5,
            half - 1,
            half,
            half + 1,
            half + 2,
            usize::MAX / 7 * 5,
            usize::MAX - 1,
            usize::MAX,
        ];
        counts.sort_unstable();
        for whole in counts {
            for part in counts {
                let want = if part >= whole {
                    1000
                } else {
                    (part as u128 * 1000 / whole as u128) as u32
                };
                assert_eq!(ratio_in_thousandths(part, whole), want, "{part} / {whole}");
            }
        }
    }

    /// At step 0 the true value always wins, however long the schedule.
    #[test]
    fn long_schedules_start_with_the_truth() {
        for total in [usize::MAX / 1000, usize::MAX / 1000 + 1, usize::MAX] {
            let sampler = ScheduledSampling::new(total);
            assert!((0..1000).all(|roll| sampler.select_input(true, false, || roll)));
        }
    }

    /// The defaults are tinymind (C++)'s `QFractionLsbs<Q, 9, 10>` with
    /// `StepInterval = 1000`.
    #[test]
    fn step_decay_defaults_are_tinymind_cpp_constants() {
        let s = StepDecay::<Q16_16>::default();
        assert_eq!((s.interval, s.factor.raw()), (1000, 58_982));
        let s = StepDecay::<Q8_8>::default();
        assert_eq!((s.interval, s.factor.raw()), (1000, 230));
    }

    #[test]
    fn step_decay_multiplies_every_interval() {
        let half = Q16_16::from_raw(1 << 15);
        let mut s = StepDecay::new(3, half).unwrap();
        let mut rate = Q16_16::ONE;
        let mut rates = [0; 7];
        for r in &mut rates {
            rate = s.step(rate);
            *r = rate.raw();
        }
        assert_eq!(
            rates,
            [65_536, 65_536, 32_768, 32_768, 32_768, 16_384, 16_384]
        );
        assert_eq!(s.steps_since_decay(), 1);
    }

    /// tinymind (C++)'s `test_case_teacher_forcing`: the ratio falls
    /// linearly, the prediction wins after the window, `reset` starts over.
    #[test]
    fn scheduled_sampling_decays_linearly() {
        let mut s = ScheduledSampling::new(100);
        assert_eq!(s.teacher_forcing_ratio(), 1.0);
        for _ in 0..50 {
            s.step();
        }
        assert_eq!(s.teacher_forcing_ratio(), 0.5);
        // Halfway: the threshold is 500, so a roll of 499 keeps the truth
        // and 500 takes the prediction.
        assert_eq!(s.select_input(1.0, 0.5, || 1499), 1.0);
        assert_eq!(s.select_input(1.0, 0.5, || 500), 0.5);
        for _ in 0..60 {
            s.step();
        }
        assert_eq!((s.current_step(), s.teacher_forcing_ratio()), (100, 0.0));
        assert_eq!(s.select_input(1.0, 0.5, || 0), 0.5);
        s.reset();
        assert_eq!((s.current_step(), s.teacher_forcing_ratio()), (0, 1.0));
        assert_eq!(ScheduledSampling::new(0).select_input(1, 2, || 0), 2);
    }

    #[test]
    fn step_decay_interval_zero_decays_every_step() {
        let mut s = StepDecay::new(0, 0.5f64).unwrap();
        assert_eq!(s.step(1.0), 0.5);
        assert_eq!(s.step(0.5), 0.25);
        assert_eq!(s.steps_since_decay(), 0);
    }

    #[test]
    fn early_stopping_counts_non_improving_checks() {
        let mut e = EarlyStopping::new(2);
        assert_eq!(e.best_error(), None);
        assert!(!e.should_stop(5));
        assert!(!e.should_stop(5)); // equal: count 1
        assert!(e.should_stop(6)); // count 2
        assert!(e.should_stop(7)); // still true
        assert!(!e.should_stop(4)); // improved
        assert_eq!((e.best_error(), e.patience_counter()), (Some(4), 0));
        e.reset();
        assert_eq!((e.best_error(), e.patience_counter()), (None, 0));
        assert!(!e.should_stop(9));
    }

    #[test]
    fn early_stopping_counts_nan_as_no_improvement() {
        let mut e = EarlyStopping::new(1);
        assert!(!e.should_stop(1.0f32));
        assert!(e.should_stop(f32::NAN));
        assert_eq!(e.best_error(), Some(1.0));
    }

    /// Lambda 0 and a factor of 1 change nothing: the wrapped optimizer
    /// trains every network type exactly as the plain one does, in fixed
    /// and floating point.
    #[test]
    fn neutral_wrappers_train_like_the_plain_optimizer() {
        use crate::recurrent::LstmNetwork;
        use crate::{Dense, Linear, MultilayerPerceptron, NeuralNetwork, Relu, Sgd, Sigmoid, Tanh};

        fn weights(seed: &mut u32) -> i32 {
            *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (*seed >> 16) as i32 % 32_769 - 16_384
        }
        let neutral = |l: Q16_16| {
            Scheduled::new(
                WeightDecay::new(Sgd, l).unwrap(),
                StepDecay::new(1, Q16_16::ONE).unwrap(),
            )
        };

        let (mut s1, mut s2) = (1u32, 1u32);
        let mut plain = MultilayerPerceptron::<Q16_16, Tanh, Sigmoid, 2, 4, 1>::new(|| {
            Q16_16::from_raw(weights(&mut s1))
        });
        let mut wrapped = MultilayerPerceptron::<Q16_16, Tanh, Sigmoid, 2, 4, 1, _>::with_optimizer(
            || Q16_16::from_raw(weights(&mut s2)),
            neutral(Q16_16::ZERO),
        );
        let (mut s3, mut s4) = (2u32, 2u32);
        let mut deep_plain =
            NeuralNetwork::<(Dense<f64, Relu, 2, 3>, Dense<f64, Linear, 3, 1>)>::new(|| {
                f64::from(weights(&mut s3)) / 65_536.0
            });
        let mut deep_wrapped =
            NeuralNetwork::<(Dense<f64, Relu, 2, 3>, Dense<f64, Linear, 3, 1>), _>::with_optimizer(
                || f64::from(weights(&mut s4)) / 65_536.0,
                Scheduled::new(
                    WeightDecay::new(Sgd, 0.0).unwrap(),
                    StepDecay::new(1, 1.0).unwrap(),
                ),
            );
        let (mut s5, mut s6) = (3u32, 3u32);
        let mut lstm_plain = LstmNetwork::<Q16_16, Tanh, Sigmoid, 2, 3, 1>::new(|| {
            Q16_16::from_raw(weights(&mut s5))
        });
        let mut lstm_wrapped = LstmNetwork::<Q16_16, Tanh, Sigmoid, 2, 3, 1, _>::with_optimizer(
            || Q16_16::from_raw(weights(&mut s6)),
            neutral(Q16_16::ZERO),
        );
        for step in 0..200 {
            let (a, b) = (step % 2, (step / 2) % 2);
            let x = [Q16_16::from_int(a), Q16_16::from_int(b)];
            let t = [Q16_16::from_int(a ^ b)];
            plain.feed_forward(&x);
            plain.train(&t);
            wrapped.feed_forward(&x);
            wrapped.train(&t);
            lstm_plain.feed_forward(&x);
            lstm_plain.train(&t);
            lstm_wrapped.feed_forward(&x);
            lstm_wrapped.train(&t);
            let xf = [f64::from(a), f64::from(b)];
            let tf = [f64::from(a - b)];
            deep_plain.feed_forward(&xf);
            deep_plain.train(&tf);
            deep_wrapped.feed_forward(&xf);
            deep_wrapped.train(&tf);
        }
        assert_eq!(plain.layers().0.weights(), wrapped.layers().0.weights());
        assert_eq!(plain.layers().1.weights(), wrapped.layers().1.weights());
        assert_eq!(plain.learning_rate(), wrapped.learning_rate());
        assert_eq!(lstm_plain.input_weights(), lstm_wrapped.input_weights());
        assert_eq!(
            lstm_plain.recurrent_weights(),
            lstm_wrapped.recurrent_weights()
        );
        assert_eq!(lstm_plain.hidden_weights(), lstm_wrapped.hidden_weights());
        assert_eq!(
            deep_plain.layers().0.weights(),
            deep_wrapped.layers().0.weights()
        );
        assert_eq!(
            deep_plain.layers().1.weights(),
            deep_wrapped.layers().1.weights()
        );

        // And a nonzero lambda does change the weights (bias weights alone
        // are left to the optimizer).
        let mut s7 = 1u32;
        let mut decayed = MultilayerPerceptron::<Q16_16, Tanh, Sigmoid, 2, 4, 1, _>::with_optimizer(
            || Q16_16::from_raw(weights(&mut s7)),
            neutral(Q16_16::from_raw(655)),
        );
        for step in 0..200 {
            let (a, b) = (step % 2, (step / 2) % 2);
            decayed.feed_forward(&[Q16_16::from_int(a), Q16_16::from_int(b)]);
            decayed.train(&[Q16_16::from_int(a ^ b)]);
        }
        assert_ne!(plain.layers().0.weights(), decayed.layers().0.weights());
    }

    /// Wrappers pass the inner optimizer's decay and schedule through, so
    /// nested schedules both apply (inner first) and the outer `WeightDecay`
    /// wins.
    #[test]
    fn wrappers_compose() {
        use crate::Sgd;
        let half = Q16_16::from_raw(1 << 15);
        let quarter = Q16_16::from_raw(1 << 14);
        let mut opt = Scheduled::new(
            WeightDecay::new(
                Scheduled::new(Sgd, StepDecay::new(1, half).unwrap()),
                Q16_16::ONE,
            )
            .unwrap(),
            StepDecay::new(2, quarter).unwrap(),
        );
        let one = Q16_16::ONE;
        assert_eq!(opt.next_learning_rate(one), half); // inner only
        assert_eq!(opt.next_learning_rate(one), Q16_16::from_raw(1 << 13)); // both
        assert_eq!(opt.weight_decay(), Some(Q16_16::ONE));
        let opt = WeightDecay::new(WeightDecay::new(Sgd, half).unwrap(), quarter).unwrap();
        assert_eq!(opt.weight_decay(), Some(quarter));
        assert_eq!(OptimizerImpl::<Q16_16>::weight_decay(&Sgd), None);
    }

    #[test]
    fn weight_decay_matches_the_cpp_expression() {
        // lr 1/4, lambda 0.01 (655 raw), w = 2 or -2: 1/4 * 655/65536 * 2 is 327.5
        // raw, rounded away from zero once. Rounded after each product it was 326.
        let (rate, lambda) = (Q16_16::from_raw(1 << 14), Q16_16::from_raw(655));
        let mut c = [2, -2].map(|weight| Connection {
            weight: Q16_16::from_int(weight),
            ..Connection::default()
        });
        decay_weights(&mut c, rate, lambda);
        assert_eq!(c[0].weight.raw(), 131_072 - 328);
        assert_eq!(c[1].weight.raw(), -131_072 + 328);
    }
}
