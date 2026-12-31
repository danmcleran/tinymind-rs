use crate::int8::{QSelectiveStateSpace1D, QStateSpace1D, SsmCoefficients};

fn any_coefficients() -> SsmCoefficients<1> {
    SsmCoefficients {
        multiplier: kani::any(),
        shift: kani::any(),
    }
}

/// One step of each state-space layer (one channel), every coefficient,
/// zero point, input and state symbolic: neither panics (the C++ sums it
/// wraps would be UB), and with qmin <= qmax the output stays in range.
#[kani::proof]
#[kani::unwind(3)]
fn ssm_steps_never_panic() {
    let (a, b, c, d, g) = (
        any_coefficients(),
        any_coefficients(),
        any_coefficients(),
        any_coefficients(),
        any_coefficients(),
    );
    let bias: [i32; 1] = kani::any();
    let (izp, ozp, qmin, qmax): (i8, i8, i8, i8) =
        (kani::any(), kani::any(), kani::any(), kani::any());
    let skip: bool = kani::any();
    let x: [i8; 1] = kani::any();
    let mut s: [i32; 1] = kani::any();
    let mut y = [0i8; 1];
    if kani::any() {
        QStateSpace1D {
            input_zero_point: izp,
            output_zero_point: ozp,
            qmin,
            qmax,
            a: &a,
            b: &b,
            c: &c,
            d: skip.then_some(&d),
        }
        .step(&x, &mut s, &mut y);
    } else {
        QSelectiveStateSpace1D {
            input_zero_point: izp,
            output_zero_point: ozp,
            qmin,
            qmax,
            a: &a,
            b: &b,
            c: &c,
            d: skip.then_some(&d),
            gate: &g,
            gate_bias: &bias,
        }
        .step(&x, &mut s, &mut y);
    }
    if qmin <= qmax {
        assert!(qmin <= y[0] && y[0] <= qmax);
    }
}
