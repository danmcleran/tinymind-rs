use crate::int8::tta::statistics::{PowerOfTwo, div_round, mean_and_variance, shift_round};
use crate::int8::tta::{adapt_channel, scale_q16};
use crate::int8::{
    QPointwiseConv2DPerChannel, QTtaAdapter, QTtaCalibrator, QTtaTargets, Requantizer,
};

fn any_requantizer() -> Requantizer {
    Requantizer {
        multiplier: kani::any(),
        shift: kani::any(),
        zero_point: kani::any(),
        qmin: kani::any(),
        qmax: kani::any(),
    }
}

/// `shift_round` is `x * 2^-k` rounded half away from zero, for every x
/// and every shift the adapter uses (momentum up to 30, and 16).
#[kani::proof]
fn shift_round_is_exact() {
    let x: i64 = kani::any();
    let k: u32 = kani::any();
    kani::assume(k <= 30);
    let m = i128::from(x).unsigned_abs();
    let rounded = if k == 0 { m } else { (m + (1 << (k - 1))) >> k } as i128;
    let spec = if x < 0 { -rounded } else { rounded };
    assert_eq!(i128::from(shift_round(x, k)), spec);
}

/// `div_round` is `n / d` rounded half away from zero, for every `i32` `n`
/// and every `u16` `d` above 0. The calibrator can pass wider values, which
/// this doesn't cover. The specification bounds the remainder, so it needs
/// no division.
#[kani::proof]
fn div_round_rounds_half_away() {
    let (n, d): (i32, u16) = (kani::any(), kani::any());
    let Some(divisor) = core::num::NonZeroU64::new(u64::from(d)) else {
        return;
    };
    let r = div_round(i64::from(n), divisor);
    let (n, d) = (i64::from(n), i64::from(d));
    assert!(r.abs() <= 1 << 32); // so that the products below fit
    let error = r * d - n;
    assert!(2 * error.abs() <= d);
    if 2 * error.abs() == d {
        assert!((r * d).abs() > n.abs());
    }
}

/// A frame's mean and variance, for any sums over 2^0 to 2^31 pixels: no
/// step overflows, and the variance is never negative.
#[kani::proof]
fn mean_and_variance_never_overflow() {
    let k: u32 = kani::any();
    kani::assume(k <= 31);
    let (_, var) = mean_and_variance(kani::any(), kani::any(), kani::any(), PowerOfTwo(k));
    assert!(var >= 0);
}

/// The same over 3 pixels, a count that is divided by.
#[kani::proof]
fn mean_and_variance_never_overflow_dividing() {
    let count = core::num::NonZeroU64::new(3).unwrap();
    let (_, var) = mean_and_variance(kani::any(), kani::any(), kani::any(), count);
    assert!(var >= 0);
}

/// Two deviations of the same size and sign have no variance, and the
/// mean is theirs, whatever the distance.
#[kani::proof]
fn equal_deviations_have_no_variance() {
    let m: u32 = kani::any();
    let square = u64::from(m) * u64::from(m);
    let (squares, carry) = square.overflowing_add(square);
    let sum = 2 * i64::from(m);
    let (mean, var) = mean_and_variance(sum, squares, u32::from(carry), PowerOfTwo(1));
    assert_eq!((mean, var), (i64::from(m) * 65536, 0));
}

/// The adapted scale is 0 exactly for a non-positive target variance and
/// otherwise lies in [1/16, 8], for any variances.
#[kani::proof]
#[kani::unwind(35)]
fn scale_stays_in_range() {
    let target: i64 = kani::any();
    let running: i64 = kani::any();
    let a = scale_q16(target, running);
    if target <= 0 {
        assert_eq!(a, 0);
    } else {
        assert!((1 << 12..=8 << 16).contains(&a));
    }
}

/// One channel's update, for any source requantizer, bias, means and
/// scale the adapter can produce: the multiplier is renormalized into
/// [2^30, 2^31) with a shift in [-31, 31] (or 0 and 0 past 31), and a
/// channel with no scale or a non-positive multiplier keeps its source.
#[kani::proof]
#[kani::unwind(66)]
fn adapted_channel_is_normalized() {
    let source = any_requantizer();
    let bias: i32 = kani::any();
    let a: u64 = kani::any();
    kani::assume(a == 0 || (1 << 12..=8 << 16).contains(&a));
    let (rq, b) = adapt_channel(&source, bias, a, kani::any(), kani::any());
    assert_eq!(
        (rq.zero_point, rq.qmin, rq.qmax),
        (source.zero_point, source.qmin, source.qmax)
    );
    if a == 0 || source.multiplier <= 0 {
        assert_eq!(
            (rq.multiplier, rq.shift, b),
            (source.multiplier, source.shift, bias)
        );
    } else {
        assert!(
            (rq.multiplier == 0 && rq.shift == 0)
                || ((1 << 30..=i32::MAX).contains(&rq.multiplier)
                    && (-31..=31).contains(&rq.shift))
        );
    }
}

/// A calibrator frame, then an adapter's observe, update and reset on a
/// 1-channel pointwise layer over 2 pixels, every value symbolic: none
/// panics (the C++ sums it wraps would be UB).
#[kani::proof]
#[kani::unwind(66)]
fn adapter_never_panics() {
    let weights: [[i8; 1]; 1] = kani::any();
    let biases: [i32; 1] = kani::any();
    let requantizers = [any_requantizer()];
    let layer = QPointwiseConv2DPerChannel::<1, 1> {
        weights: &weights,
        biases: if kani::any() { Some(&biases) } else { None },
        input_zero_point: kani::any(),
        requantizers: &requantizers,
    };
    let x: [[[i8; 1]; 1]; 2] = kani::any();
    let mut calibrator = QTtaCalibrator::<1, 2, 1>::new();
    calibrator.frames = kani::any();
    calibrator.targets = QTtaTargets {
        mean_q16: kani::any(),
        var_q8: kani::any(),
    };
    calibrator.observe(&layer, &x);
    let targets = QTtaTargets {
        mean_q16: kani::any(),
        var_q8: kani::any(),
    };
    let mut tta =
        QTtaAdapter::<1, 2, 1>::new(layer.requantizers, layer.biases, &targets, kani::any());
    tta.mean_q16 = kani::any();
    tta.var_q8 = kani::any();
    tta.observe(&layer, &x);
    tta.update();
    tta.reset();
    // The targets as the nearest a channel can have.
    assert!(i32::try_from(tta.mean_q16[0] >> 16).is_ok());
    assert!(tta.var_q8[0] >= 0);
}
