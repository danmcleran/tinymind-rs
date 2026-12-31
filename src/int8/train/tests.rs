use super::values::sealed::TrainArith;
use crate::{Q8_8, Q16_16, QValueRoundUp};

/// `round_product` rounds ties away from zero, as the C++
/// `QTrainValue::roundProduct` (`(p + half) >> s` for p >= 0, `-((half
/// - p) >> s)` below); random sweeps never hit an exact tie.
#[test]
fn round_product_ties_away_from_zero() {
    // Q16.16: 0.5 x 1.0 and its negation, 2.5 x 1.0, 0.25 x 1.0.
    let q = Q16_16::from_raw;
    assert_eq!(q(32768).round_product(q(65536)), 1);
    assert_eq!(q(-32768).round_product(q(65536)), -1);
    assert_eq!(q(-163_840).round_product(q(65536)), -3);
    assert_eq!(q(16384).round_product(q(65536)), 0);
    assert_eq!(q(-16384).round_product(q(65536)), 0);
    // Q12.20 rounded, Q8.8 and an i16 rounded format.
    let r = QValueRoundUp::<i32, 20>::from_raw;
    assert_eq!(r(-(1 << 19)).round_product(r(1 << 20)), -1);
    assert_eq!(r(3 << 19).round_product(r(-(1 << 20))), -2);
    assert_eq!(Q8_8::from_raw(-128).round_product(Q8_8::from_raw(256)), -1);
    let h = QValueRoundUp::<i16, 8>::from_raw;
    assert_eq!(h(-384).round_product(h(256)), -2);
    // Floats: the same ties, and the clamp at 2^30.
    assert_eq!((-0.5f32).round_product(1.0), -1);
    assert_eq!(0.5f64.round_product(1.0), 1);
    assert_eq!((-2.5f64).round_product(1.0), -3);
    assert_eq!(1e12f64.round_product(1.0), 1 << 30);
    assert_eq!((-1e12f32).round_product(1.0), -(1 << 30));
    assert_eq!(f64::NAN.round_product(1.0), 0);
}
