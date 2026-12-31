//! TFLite's int8 sequence layers (`int8::sequence`).

use crate::int8::sequence::add_zero_point;
use crate::int8::{QLstmSequence, QSlice, QSvdf, SvdfState};

/// A slice copies exactly its window: every output value is the input's
/// at the offset along the axis (2 x 5 x 2 -> 2 x 3 x 2 from 1).
#[kani::proof]
#[kani::unwind(6)]
fn slice_copies_its_window() {
    let x: [[[i8; 2]; 5]; 2] = kani::any();
    let mut y = [[[0i8; 2]; 3]; 2];
    QSlice::<1>.forward(&x, &mut y);
    let (o, a, i): (usize, usize, usize) = (kani::any(), kani::any(), kani::any());
    kani::assume(o < 2 && a < 3 && i < 2);
    assert_eq!(y[o][a][i], x[o][a + 1][i]);
}

/// One step of a 1-input, 2-unit integer LSTM, every field, input and state
/// symbolic: it never panics (the C++ sums it wraps would be UB).
#[kani::proof]
#[kani::unwind(5)]
fn lstm_sequence_step_never_panics() {
    let (wx, wh, b): ([[[i8; 1]; 2]; 4], [[[i8; 2]; 2]; 4], [[i32; 2]; 4]) =
        (kani::any(), kani::any(), kani::any());
    let layer = QLstmSequence::<'_, 1, 2> {
        input_weights: &wx,
        recurrent_weights: &wh,
        biases: &b,
        input_zero_point: kani::any(),
        hidden_zero_point: kani::any(),
        input_multipliers: kani::any(),
        input_shifts: kani::any(),
        recurrent_multipliers: kani::any(),
        recurrent_shifts: kani::any(),
        forget_cell_multiplier: kani::any(),
        forget_cell_shift: kani::any(),
        input_cell_multiplier: kani::any(),
        input_cell_shift: kani::any(),
        cell_tanh_multiplier: kani::any(),
        cell_tanh_shift: kani::any(),
        output_multiplier: kani::any(),
        output_shift: kani::any(),
        cell_clip: kani::any(),
    };
    let x: [i8; 1] = kani::any();
    let mut h: [i8; 2] = kani::any();
    let mut c: [i16; 2] = kani::any();
    layer.step(&x, &mut h, &mut c);
    if layer.cell_clip > 0 {
        assert!(
            c.iter()
                .all(|&v| -layer.cell_clip <= i32::from(v) && i32::from(v) <= layer.cell_clip)
        );
    }
}

/// One frame of a 1-input, 1-unit, rank-2, memory-2 SVDF, every field,
/// input and state symbolic.
fn svdf_frame<S: SvdfState + kani::Arbitrary>() {
    let (wf, wt, b): ([[i8; 1]; 2], [[S; 2]; 2], [i32; 1]) =
        (kani::any(), kani::any(), kani::any());
    let layer = QSvdf::<'_, S, 1, 1, 2, 2, 2> {
        feature_weights: &wf,
        time_weights: &wt,
        biases: &b,
        input_zero_point: kani::any(),
        state_zero_point: kani::any(),
        output_zero_point: kani::any(),
        feature_multiplier: kani::any(),
        feature_shift: kani::any(),
        output_multiplier: kani::any(),
        output_shift: kani::any(),
    };
    let x: [i8; 1] = kani::any();
    let mut state: [[S; 2]; 2] = kani::any();
    let mut y = [0i8; 1];
    layer.forward(&x, &mut state, &mut y);
    layer.reset(&mut state);
}

#[kani::proof]
#[kani::unwind(6)]
fn svdf_int8_state_never_panics() {
    svdf_frame::<i8>();
}

#[kani::proof]
#[kani::unwind(6)]
fn svdf_int16_state_never_panics() {
    svdf_frame::<i16>();
}

/// An SVDF's output is its rescaled sum plus the zero point, saturated to
/// `i8`, for every rescaled sum, the ends of the `i32` range included.
#[kani::proof]
fn svdf_output_saturates() {
    let (scaled, zero_point): (i32, i8) = (kani::any(), kani::any());
    let exact = i64::from(scaled) + i64::from(zero_point);
    assert!(i64::from(add_zero_point(scaled, zero_point)) == exact.clamp(-128, 127));
}
