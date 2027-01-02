//! The training controls (`crate::training`).

use crate::connection::Connection;
use crate::qformat::{Q8_8, Q16_16, Scalar};
use crate::training::{EarlyStopping, ScheduledSampling, StepDecay, decay_weights};

/// Weight decay with lambda 0 leaves every weight as it is, for any
/// learning rate: `WeightDecay::new(opt, 0)` trains exactly as `opt`
/// alone, as the C++ `NullWeightDecayPolicy` does.
#[kani::proof]
fn zero_weight_decay_is_identity_q16_16() {
    let w = Q16_16::from_raw(kani::any());
    let lr = Q16_16::from_raw(kani::any());
    let mut c = [Connection {
        weight: w,
        ..Connection::default()
    }];
    decay_weights(&mut c, lr, Q16_16::ZERO);
    assert!(c[0].weight == w);
}

#[kani::proof]
fn zero_weight_decay_is_identity_q8_8() {
    let w = Q8_8::from_raw(kani::any());
    let lr = Q8_8::from_raw(kani::any());
    let mut c = [Connection {
        weight: w,
        ..Connection::default()
    }];
    decay_weights(&mut c, lr, Q8_8::ZERO);
    assert!(c[0].weight == w);
}

/// The schedule never panics, returns the rate or the rate times the
/// factor, and the count it keeps never reaches the interval (or is 0).
#[kani::proof]
fn step_decay_never_panics() {
    let Ok(mut s) = StepDecay::new(kani::any(), Q16_16::from_raw(kani::any())) else {
        return;
    };
    s.count = kani::any();
    let before = s.count;
    let rate = Q16_16::from_raw(kani::any());
    let next = s.step(rate);
    if s.count == 0 {
        assert!(next == rate * s.factor);
    } else {
        assert!(next == rate && s.count == before + 1 && s.count < s.interval);
    }
}

/// Early stopping never panics, and says stop only when the count has
/// reached the patience.
#[kani::proof]
fn early_stopping_never_panics() {
    let mut e = EarlyStopping::new(kani::any());
    e.counter = kani::any();
    if kani::any() {
        e.best = Some(Q8_8::from_raw(kani::any()));
    }
    for _ in 0..3 {
        let stop = e.should_stop(Q8_8::from_raw(kani::any()));
        assert!(!stop || e.counter >= e.patience);
        assert!(e.best.is_some());
    }
}

/// Scheduled sampling never panics for any window and step, returns one
/// of its two inputs, the true one at step 0, makes no draw once the
/// window is over, and stepping never passes the end of the window.
#[kani::proof]
#[kani::unwind(11)]
fn scheduled_sampling_never_panics() {
    let mut s = ScheduledSampling::new(kani::any());
    s.current_step = kani::any();
    kani::assume(s.current_step <= s.total_decay_steps);
    let roll: u32 = kani::any();
    let mut drew = false;
    let picked = s.select_input(1u8, 2u8, || {
        drew = true;
        roll
    });
    assert!(picked == 1 || picked == 2);
    assert!(drew == (s.current_step < s.total_decay_steps));
    assert!(!drew || s.current_step > 0 || picked == 1);
    if !drew {
        assert!(picked == 2);
    }
    s.step();
    assert!(s.current_step <= s.total_decay_steps);
}

/// The steps of Adam, RMSprop, weight decay and Q-learning never overflow, for any
/// values, and a divisor that is not above 0 gives an end of the format.
#[kani::proof]
fn once_rounded_steps_never_panic_q16_16() {
    let [a, b, c] = [(); 3].map(|()| Q16_16::from_raw(kani::any()));
    let _ = a.product_of_three(b, c);
    let _ = a.plus_product(b, c);
    let _ = a.blend(b, c);
    let quotient = a.product_over(b, c).raw();
    if c.raw() <= 0 && a.raw() != 0 && b.raw() != 0 {
        let negative = (a.raw() < 0) != (b.raw() < 0);
        assert!(quotient == if negative { i32::MIN } else { i32::MAX });
    }
}

/// The blend of two values is their exact average rounded to nearest, ties away from zero,
/// for any rate: one outside 0 to 1 counts as its nearer end.
#[kani::proof]
fn blend_is_the_nearest_average_q8_8() {
    let [from, to, rate] = [(); 3].map(|()| Q8_8::from_raw(kani::any()));
    let weight = i32::from(rate.raw()).clamp(0, 256);
    let exact = (256 - weight) * i32::from(from.raw()) + weight * i32::from(to.raw());
    let nearest = (exact.abs() + 128) >> 8;
    let expected = if exact < 0 { -nearest } else { nearest };
    let expected = expected.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    assert!(i32::from(from.blend(to, rate).raw()) == expected);
}
