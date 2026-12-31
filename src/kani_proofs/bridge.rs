use crate::int8::bridge::{
    AffineToQValueIntParams, QValueToAffineIntParams, affine_to_qvalue_int, float_to_qvalue,
    qvalue_to_affine_int, saturate_raw,
};
use crate::int8::{QBatchNorm1D, QBatchNorm2D, QBatchNormChannelParams};
use crate::qformat::sealed::QFormatRaw;
use crate::{Q8_8, Q16_16, QFormat, QValue, Saturating};

/// Both integer bridges for one format, every parameter and input
/// symbolic: neither panics, and the int8 value stays within
/// `qmin..=qmax`, each limited to `i8`, when that range is ordered. That the Q value is
/// clamped, not wrapped, is `saturate_raw_clamps` (with the rescale
/// spelled out here too, each harness took 240-330 s).
fn bridges_stay_in_range<Q: QFormat>() {
    let to_q = AffineToQValueIntParams {
        multiplier: kani::any(),
        shift: kani::any(),
        zero_point: kani::any(),
    };
    let _: Q = affine_to_qvalue_int(kani::any(), &to_q);
    let to_i8 = QValueToAffineIntParams {
        multiplier: kani::any(),
        shift: kani::any(),
        zero_point: kani::any(),
        qmin: kani::any(),
        qmax: kani::any(),
    };
    let q = qvalue_to_affine_int(Q::from_raw_i32(kani::any()), &to_i8);
    if to_i8.qmin <= to_i8.qmax {
        let held = |v: i32| v.clamp(-128, 127);
        assert!(held(to_i8.qmin) <= i32::from(q) && i32::from(q) <= held(to_i8.qmax));
    }
}

/// The bridges' clamp into a 16-bit format, for any raw word: the value
/// is the word clamped to the format's range, not wrapped into it.
#[kani::proof]
fn saturate_raw_clamps() {
    let raw: i32 = kani::any();
    let v: Q8_8 = saturate_raw(raw);
    assert!(v.raw_i32() == raw.clamp(Q8_8::MIN_RAW, Q8_8::MAX_RAW));
    let w: QValue<i16, 15> = saturate_raw(raw);
    assert!(w.raw_i32() == raw.clamp(-32768, 32767));
}

/// `f32` to Q31.1 for every float: the nearest integer to `2x`, ties away
/// from zero, limited to the format, and 0 for a NaN. In `f64` every
/// comparison here is exact.
#[kani::proof]
fn float_to_qvalue_rounds_to_nearest() {
    let x: f32 = kani::any();
    let raw = float_to_qvalue::<QValue<i32, 1>>(x).raw();
    let exact = f64::from(x) * 2.0;
    if x.is_nan() {
        assert!(raw == 0);
    } else if exact >= 2_147_483_648.0 {
        assert!(raw == i32::MAX);
    } else if exact <= -2_147_483_648.0 {
        assert!(raw == i32::MIN);
    } else {
        let past = f64::from(raw) - exact;
        // A tie is rounded away from zero, so `raw` lies past it there.
        assert!(if exact >= 0.0 {
            -0.5 < past && past <= 0.5
        } else {
            -0.5 <= past && past < 0.5
        });
    }
}

#[kani::proof]
fn integer_bridges_stay_in_range_q8_8() {
    bridges_stay_in_range::<Q8_8>();
}

#[kani::proof]
fn integer_bridges_stay_in_range_q16_16() {
    bridges_stay_in_range::<Q16_16>();
}

#[kani::proof]
fn integer_bridges_stay_in_range_saturating_q16_16() {
    bridges_stay_in_range::<Saturating<Q16_16>>();
}

/// Batch norm (one channel, both forms), every parameter and input
/// symbolic: never panics (the C++ sums it wraps would be UB), and with
/// qmin <= qmax the output stays in range.
#[kani::proof]
#[kani::unwind(3)]
fn batch_norm_never_panics() {
    let params = [QBatchNormChannelParams {
        multiplier: kani::any(),
        shift: kani::any(),
        bias_addend: kani::any(),
    }];
    let (input_zero_point, output_zero_point, qmin, qmax): (i8, i8, i8, i8) =
        (kani::any(), kani::any(), kani::any(), kani::any());
    let x: i8 = kani::any();
    let y = if kani::any() {
        let mut y = [[0i8; 1]; 1];
        QBatchNorm1D {
            params: &params,
            input_zero_point,
            output_zero_point,
            qmin,
            qmax,
        }
        .forward(&[[x]], &mut y);
        y[0][0]
    } else {
        let mut y = [[[0i8; 1]; 1]; 1];
        QBatchNorm2D {
            params: &params,
            input_zero_point,
            output_zero_point,
            qmin,
            qmax,
        }
        .forward(&[[[x]]], &mut y);
        y[0][0][0]
    };
    if qmin <= qmax {
        assert!(qmin <= y && y <= qmax);
    }
}
