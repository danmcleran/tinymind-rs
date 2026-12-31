//! Int8 affine inference (`crate::int8`).

use crate::int8::dense::{dense_outputs, dot_rows4};
use crate::int8::softmax::{exp_on_negative_values, one_over_one_plus_x};
use crate::int8::{
    LUT_SIZE, QDense, QDensePerChannel, QSoftmax, Requantizer, apply_lut, bias_never_overflows,
    dot_with_zero_point, held_total, multiply_as, multiply_by_quantized_multiplier,
    rounding_divide_by_pot, rounding_high_mul_divide_by_pot, saturating_shl, weight_sum_fits,
};

/// gemmlowp's two roundings, written as tinymind (C++)'s unit test writes them:
/// the high multiply with a sign-dependent nudge and a division that
/// truncates towards zero, then the remainder/threshold divide.
fn two_step(x: i32, m: i32, e: i32) -> i32 {
    let h = if x == i32::MIN && m == i32::MIN {
        i32::MAX
    } else {
        let ab = i64::from(x) * i64::from(m);
        let nudge: i64 = if ab >= 0 { 1 << 30 } else { 1 - (1 << 30) };
        ((ab + nudge) / (1i64 << 31)) as i32
    };
    let mask = ((1u32 << e) - 1) as i32;
    let threshold = (mask >> 1) + i32::from(h < 0);
    (h >> e) + i32::from((h & mask) > threshold)
}

/// The requantizer's fused single-rounding path equals the two-step form
/// wherever it is used (multiplier >= 0, 2 <= shift <= 31).
#[kani::proof]
fn fused_requantize_matches_two_step() {
    let (x, m, e): (i32, i32, i32) = (kani::any(), kani::any(), kani::any());
    kani::assume(m >= 0 && (2..=31).contains(&e));
    assert!(rounding_high_mul_divide_by_pot(x, m, e) == two_step(x, m, e));
}

/// With one rounding, a right shift gives `floor((x * m + 2^(30 + e)) / 2^(31 + e))`,
/// computed here in 128 bits, for a multiplier of either sign.
#[kani::proof]
fn single_rounding_is_the_nearest_value() {
    let (x, m, e): (i32, i32, i32) = (kani::any(), kani::any(), kani::any());
    kani::assume((1..=31).contains(&e));
    let exact = (i128::from(x) * i128::from(m) + (1i128 << (30 + e))) >> (31 + e);
    assert!(i128::from(multiply_as::<true>(x, m, e)) == exact);
}

/// Without a right shift, and past 31, the two kinds of rounding are the same.
#[kani::proof]
fn both_roundings_agree_without_a_right_shift() {
    let (x, m, s): (i32, i32, i32) = (kani::any(), kani::any(), kani::any());
    kani::assume(!(1..=31).contains(&s));
    assert!(multiply_as::<true>(x, m, s) == multiply_as::<false>(x, m, s));
}

/// The building blocks and the requantizer never panic, for any field
/// values, including shifts far outside the documented range.
#[kani::proof]
fn requantizer_never_panics() {
    let (x, m, s): (i32, i32, i32) = (kani::any(), kani::any(), kani::any());
    let _ = rounding_divide_by_pot(x, s);
    let scaled = multiply_by_quantized_multiplier(x, m, s);
    // Past 31 to the right everything scales to 0.
    if s > 31 {
        assert!(scaled == 0);
    }
    let rq = Requantizer {
        multiplier: m,
        shift: s,
        zero_point: kani::any(),
        qmin: kani::any(),
        qmax: kani::any(),
    };
    let y = rq.apply(x);
    // With qmin <= qmax the result is inside the bounds, and it is the
    // zero point itself where everything scales to 0.
    if rq.qmin <= rq.qmax {
        assert!(rq.qmin <= y && y <= rq.qmax);
        if s > 31 {
            assert!(y == rq.zero_point.clamp(rq.qmin, rq.qmax));
        }
    }
}

/// The left shift in `multiply_by_quantized_multiplier` and `QAdd`:
/// `x * 2^n` saturated to the `i32` range, for every `x` and every `n` up
/// to 40 (each `n` above 31 takes the same branch as 31). The spec is in
/// i128, where the product cannot overflow.
#[kani::proof]
fn saturating_shl_saturates() {
    let (x, n): (i32, u32) = (kani::any(), kani::any());
    kani::assume(n <= 40);
    let exact = i128::from(x) << n;
    let want = exact.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32;
    assert!(saturating_shl(x, n) == want);
}

/// A wrapped total becomes the exact one held at the ends of `i32`, for
/// every bias and every weight sum of a layer that compiles.
#[kani::proof]
fn held_total_is_the_exact_sum_held() {
    let (bias, sum): (i32, i32) = (kani::any(), kani::any());
    let largest = 65_793 * 128 * 255;
    kani::assume((-largest..=largest).contains(&i64::from(sum)));
    let exact = i64::from(bias) + i64::from(sum);
    let want = exact.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    assert!(held_total(bias.wrapping_add(sum), bias) == want);
}

/// A bias that passes the once-per-filter test never takes a sum of that
/// many products out of the `i32` range.
#[kani::proof]
fn a_bias_with_headroom_never_overflows() {
    let (bias, sum, products): (i32, i32, usize) = (kani::any(), kani::any(), kani::any());
    kani::assume(weight_sum_fits(&[products]));
    let largest = products as i64 * 128 * 255;
    kani::assume((-largest..=largest).contains(&i64::from(sum)));
    if bias_never_overflows(bias, products) {
        assert!(bias.checked_add(sum).is_some());
    }
}

/// Multiplication, padding and concatenation never panic, for any
/// parameters and inputs.
#[kani::proof]
#[kani::unwind(4)]
fn compose_never_panics() {
    let mul = crate::int8::QMul {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        requantizer: Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        },
    };
    let (a, b): ([i8; 2], [i8; 2]) = (kani::any(), kani::any());
    let mut y = [0i8; 2];
    mul.forward(&a, &b, &mut y);
    let x: [[[i8; 1]; 1]; 1] = kani::any();
    let mut padded = [[[0i8; 1]; 2]; 2];
    crate::int8::QPad2D::<1, 0, 0, 1> {
        pad_value: kani::any(),
    }
    .forward(&x, &mut padded);
    let concat = crate::int8::QConcat {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        requantizer_a: mul.requantizer,
        requantizer_b: Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        },
    };
    let xb: [[[i8; 2]; 1]; 1] = kani::any();
    let mut joined = [[[0i8; 3]; 1]; 1];
    concat.forward(&x, &xb, &mut joined);
    let mut widened = [[[0i8; 4]; 2]; 2];
    crate::int8::QPad2D::<1, 0, 0, 1, 2, 1> {
        pad_value: kani::any(),
    }
    .forward_channels(&x, &mut widened);
}

/// The broadcasting layers, their in-place forms, `QMul`'s in-place forms
/// and the concatenation slices never panic, for any parameters and
/// inputs.
#[kani::proof]
#[kani::unwind(5)]
fn broadcast_never_panics() {
    let add = crate::int8::QAddBroadcast {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        left_shift: kani::any(),
        input_a_multiplier: kani::any(),
        input_a_shift: kani::any(),
        input_b_multiplier: kani::any(),
        input_b_shift: kani::any(),
        output_requantizer: any_requantizer(),
    };
    let mut a: [[i8; 2]; 2] = kani::any();
    let b: [i8; 2] = kani::any();
    let mut y = [[0i8; 2]; 2];
    add.forward(&a, &b, &mut y);
    add.forward_in_place(&mut a, &b);
    let mul = crate::int8::QMulBroadcast {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        requantizer: any_requantizer(),
    };
    let scalar: [i8; 1] = kani::any();
    mul.forward(&a, &scalar, &mut y);
    mul.forward_in_place(&mut a, &scalar);
    let plain = crate::int8::QMul {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        requantizer: any_requantizer(),
    };
    let mut c: [i8; 2] = kani::any();
    let mut d: [i8; 2] = kani::any();
    plain.forward_in_place(&mut c, &d);
    plain.forward_in_place_b(&c, &mut d);
    let x: [[[i8; 1]; 2]; 1] = kani::any();
    let mut joined = [[[0i8; 3]; 2]; 1];
    crate::int8::QConcatSlice::<0>.forward(&x, &mut joined);
    let xb: [[[i8; 2]; 2]; 1] = kani::any();
    crate::int8::QConcatSliceRequantized::<1> {
        input_zero_point: kani::any(),
        requantizer: any_requantizer(),
    }
    .forward(&xb, &mut joined);
}

fn any_requantizer() -> Requantizer {
    Requantizer {
        multiplier: kani::any(),
        shift: kani::any(),
        zero_point: kani::any(),
        qmin: kani::any(),
        qmax: kani::any(),
    }
}

/// One step of a 1-input, 2-unit int8 LSTM cell with cell state `C`, for
/// any weights, biases, LUTs, multipliers, shifts, zero points, bounds,
/// input and state: it never panics, and with `cell_qmin <= cell_qmax` the
/// new cell state lies within them.
fn lstm_step<C: crate::int8::CellStorage + kani::Arbitrary + PartialOrd>() {
    let (w_in, w_rec, biases): ([[[i8; 1]; 2]; 4], [[[i8; 2]; 2]; 4], [[i32; 2]; 4]) =
        (kani::any(), kani::any(), kani::any());
    let (sigmoid, tanh, tanh_cell): ([i8; 256], [i8; 256], [i8; 256]) =
        (kani::any(), kani::any(), kani::any());
    let cell = crate::int8::QLstmCell::<'_, 1, 2, C> {
        input_weights: &w_in,
        recurrent_weights: &w_rec,
        biases: &biases,
        input_zero_point: kani::any(),
        hidden_zero_point: kani::any(),
        cell_zero_point: kani::any(),
        params: crate::int8::LstmParams {
            input_to_lut_multiplier: kani::any(),
            input_to_lut_shift: kani::any(),
            recurrent_to_lut_multiplier: kani::any(),
            recurrent_to_lut_shift: kani::any(),
            f_times_c_multiplier: kani::any(),
            f_times_c_shift: kani::any(),
            i_times_g_multiplier: kani::any(),
            i_times_g_shift: kani::any(),
            cell_to_tanh_multiplier: kani::any(),
            cell_to_tanh_shift: kani::any(),
            output_multiplier: kani::any(),
            output_shift: kani::any(),
        },
        sigmoid_lut: &sigmoid,
        tanh_lut: &tanh,
        cell_qmin: kani::any(),
        cell_qmax: kani::any(),
        tanh_cell_lut: &tanh_cell,
        output_qmin: kani::any(),
        output_qmax: kani::any(),
    };
    let x: [i8; 1] = kani::any();
    let mut h: [i8; 2] = kani::any();
    let mut c: [C; 2] = kani::any();
    cell.step(&x, &mut h, &mut c);
    if cell.cell_qmin <= cell.cell_qmax {
        assert!(
            c.iter()
                .all(|v| cell.cell_qmin <= *v && *v <= cell.cell_qmax)
        );
    }
}

#[kani::proof]
#[kani::unwind(5)]
fn lstm_int8_cell_never_panics() {
    lstm_step::<i8>();
}

#[kani::proof]
#[kani::unwind(5)]
fn lstm_int16_cell_never_panics() {
    lstm_step::<i16>();
}

/// One step of a 1-input, 2-unit int8 GRU cell, for any weights, biases,
/// LUTs, multipliers, shifts, zero points, bounds, input and state: it
/// never panics, and with `output_qmin <= output_qmax` the new hidden state
/// lies within them.
#[kani::proof]
#[kani::unwind(5)]
fn gru_cell_never_panics() {
    let (w_in, w_rec, biases): ([[[i8; 1]; 2]; 3], [[[i8; 2]; 2]; 3], [[i32; 2]; 3]) =
        (kani::any(), kani::any(), kani::any());
    let (sigmoid, tanh): ([i8; 256], [i8; 256]) = (kani::any(), kani::any());
    let cell = crate::int8::QGruCell::<'_, 1, 2> {
        input_weights: &w_in,
        recurrent_weights: &w_rec,
        biases: &biases,
        input_zero_point: kani::any(),
        hidden_zero_point: kani::any(),
        params: crate::int8::GruParams {
            input_to_lut_multiplier: kani::any(),
            input_to_lut_shift: kani::any(),
            recurrent_to_lut_multiplier: kani::any(),
            recurrent_to_lut_shift: kani::any(),
            r_times_h_multiplier: kani::any(),
            r_times_h_shift: kani::any(),
            one_minus_z_times_n_multiplier: kani::any(),
            one_minus_z_times_n_shift: kani::any(),
            z_times_h_multiplier: kani::any(),
            z_times_h_shift: kani::any(),
        },
        sigmoid_lut: &sigmoid,
        tanh_lut: &tanh,
        output_qmin: kani::any(),
        output_qmax: kani::any(),
    };
    let x: [i8; 1] = kani::any();
    let mut h: [i8; 2] = kani::any();
    cell.step(&x, &mut h);
    if cell.output_qmin <= cell.output_qmax {
        assert!(
            h.iter()
                .all(|v| cell.output_qmin <= *v && *v <= cell.output_qmax)
        );
    }
}

/// The subtractions (plain, in place, broadcast both ways) and PReLU never
/// panic, for any parameters and inputs.
#[kani::proof]
#[kani::unwind(5)]
fn sub_and_prelu_never_panic() {
    let sub = crate::int8::QSub {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        left_shift: kani::any(),
        input_a_multiplier: kani::any(),
        input_a_shift: kani::any(),
        input_b_multiplier: kani::any(),
        input_b_shift: kani::any(),
        output_requantizer: any_requantizer(),
    };
    let mut a: [i8; 2] = kani::any();
    let mut b: [i8; 2] = kani::any();
    let mut y = [0i8; 2];
    sub.forward(&a, &b, &mut y);
    sub.forward_in_place(&mut a, &b);
    sub.forward_in_place_b(&a, &mut b);
    let reversed = crate::int8::QSubBroadcast::<true> {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        left_shift: kani::any(),
        input_a_multiplier: kani::any(),
        input_a_shift: kani::any(),
        input_b_multiplier: kani::any(),
        input_b_shift: kani::any(),
        output_requantizer: any_requantizer(),
    };
    let scalar: [i8; 1] = kani::any();
    reversed.forward(&a, &scalar, &mut y);
    reversed.forward_in_place(&mut a, &scalar);
    let prelu = crate::int8::QPRelu {
        input_zero_point: kani::any(),
        alpha_zero_point: kani::any(),
        positive: any_requantizer(),
        negative: any_requantizer(),
    };
    let x: [[i8; 2]; 2] = kani::any();
    let alpha: [i8; 2] = kani::any();
    let mut z = [[0i8; 2]; 2];
    prelu.forward(&x, &alpha, &mut z);
    let mut w = x;
    prelu.forward_in_place(&mut w, &alpha);
}

/// REDUCE_MAX gives each column's maximum, ARG_MAX the first row holding
/// it, and MAXIMUM / MINIMUM the larger / smaller operand, for every
/// input (a 3 x 2 reduction, a broadcast pair).
#[kani::proof]
#[kani::unwind(4)]
fn reductions_find_the_maximum() {
    let x: [[[i8; 2]; 3]; 1] = kani::any();
    let mut m = [[0i8; 2]; 1];
    let mut idx = [[0i8; 2]; 1];
    crate::int8::QReduceMax.forward(&x, &mut m);
    crate::int8::QArgMax.forward(&x, &mut idx);
    let i: usize = kani::any();
    kani::assume(i < 2);
    let col = [x[0][0][i], x[0][1][i], x[0][2][i]];
    let r = idx[0][i] as usize;
    assert!(r < 3);
    assert!(col.iter().all(|&v| v <= m[0][i]));
    assert_eq!(col[r], m[0][i]);
    assert!(col[..r].iter().all(|&v| v < m[0][i]));
    let (a, b): ([i8; 2], [i8; 1]) = (kani::any(), kani::any());
    let (mut hi, mut lo) = ([0i8; 2], [0i8; 2]);
    crate::int8::QMinMaxBroadcast::<true>.forward(&a, &b, &mut hi);
    crate::int8::QMinMaxBroadcast::<false>.forward(&a, &b, &mut lo);
    let j: usize = kani::any();
    kani::assume(j < 2);
    assert!(hi[j] >= a[j] && hi[j] >= b[0] && (hi[j] == a[j] || hi[j] == b[0]));
    assert!(lo[j] <= a[j] && lo[j] <= b[0] && (lo[j] == a[j] || lo[j] == b[0]));
}

/// TRANSPOSE moves every element to its permuted place, for every input
/// (2 x 3 x 1 x 2 by permutation 3, 0, 2, 1: output (i0, i1, i2, i3) is
/// input (i1, i3, i2, i0)).
#[kani::proof]
#[kani::unwind(4)]
fn transpose_moves_each_element() {
    let x: [i8; 12] = kani::any();
    let mut y = [0i8; 12];
    crate::int8::QTranspose::<2, 3, 1, 2, 3, 0, 2, 1>.forward(&x, &mut y);
    let (i0, i1, i3): (usize, usize, usize) = (kani::any(), kani::any(), kani::any());
    kani::assume(i0 < 2 && i1 < 2 && i3 < 3);
    assert_eq!(y[(i0 * 2 + i1) * 3 + i3], x[(i1 * 3 + i3) * 2 + i0]);
}

/// Bilinear resizing keeps a constant map constant under every option,
/// upsampling and downsampling: the four Q10 x Q10 weights always sum to
/// 2^20, even where half-pixel centres extrapolate.
#[kani::proof]
#[kani::unwind(7)]
fn bilinear_keeps_a_constant_map() {
    let v: i8 = kani::any();
    let x = [[[v]; 2]; 3];
    let mut up = [[[0i8; 1]; 3]; 2];
    crate::int8::QResizeBilinear2D::<false, false>.forward(&x, &mut up);
    let mut aligned = up;
    crate::int8::QResizeBilinear2D::<true, false>.forward(&x, &mut aligned);
    let mut half = up;
    crate::int8::QResizeBilinear2D::<false, true>.forward(&x, &mut half);
    for out in [up, aligned, half] {
        assert!(out.as_flattened().iter().all(|p| p[0] == v));
    }
}

/// Nearest-neighbour resizing with any index tables (out of range
/// included) and batched products with any parameters, both operands
/// transposed and the left one broadcast, never panic.
#[kani::proof]
#[kani::unwind(4)]
fn resize_and_matmul_never_panic() {
    let x: [[[i8; 1]; 2]; 2] = kani::any();
    let (rows, columns): ([u16; 3], [u16; 2]) = (kani::any(), kani::any());
    let mut y = [[[0i8; 1]; 2]; 3];
    crate::int8::QResizeNearest2D {
        rows: &rows,
        columns: &columns,
    }
    .forward(&x, &mut y);
    let mm = crate::int8::QBatchMatMul::<true, true> {
        lhs_zero_point: kani::any(),
        rhs_zero_point: kani::any(),
        output_requantizer: any_requantizer(),
    };
    let lhs: [[[i8; 2]; 3]; 1] = kani::any();
    let rhs: [[[i8; 3]; 1]; 2] = kani::any();
    let mut p = [[[0i8; 1]; 2]; 2];
    mm.forward(&lhs, &rhs, &mut p);
}

/// The elementwise addition never panics, for any parameters and inputs,
/// shifts far outside the documented range included.
#[kani::proof]
fn add_never_panics() {
    let add = crate::int8::QAdd {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        left_shift: kani::any(),
        input_a_multiplier: kani::any(),
        input_a_shift: kani::any(),
        input_b_multiplier: kani::any(),
        input_b_shift: kani::any(),
        output_requantizer: Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        },
    };
    let (a, b): ([i8; 1], [i8; 1]) = (kani::any(), kani::any());
    let mut y = [0i8; 1];
    add.forward(&a, &b, &mut y);
}

/// Both in-place additions never panic, for any parameters and inputs.
/// (Their equality with `forward` is the unit test
/// `every_form_equals_forward`: a symbolic proof of it ran past 25
/// minutes, two copies of the 32x32 multiply.)
#[kani::proof]
fn add_in_place_never_panics() {
    let add = crate::int8::QAdd {
        input_a_zero_point: kani::any(),
        input_b_zero_point: kani::any(),
        left_shift: kani::any(),
        input_a_multiplier: kani::any(),
        input_a_shift: kani::any(),
        input_b_multiplier: kani::any(),
        input_b_shift: kani::any(),
        output_requantizer: Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        },
    };
    let (mut a, mut b): ([i8; 1], [i8; 1]) = (kani::any(), kani::any());
    if kani::any() {
        add.forward_in_place(&mut a, &b);
    } else {
        add.forward_in_place_b(&a, &mut b);
    }
}

/// A dense layer never panics, for any weights, biases, inputs and
/// requantizer.
#[kani::proof]
fn dense_never_panics() {
    let weights: [[i8; 3]; 2] = kani::any();
    let biases: [i32; 2] = kani::any();
    let with_bias: bool = kani::any();
    let layer = QDense {
        weights: &weights,
        biases: if with_bias { Some(&biases) } else { None },
        input_zero_point: kani::any(),
        requantizer: Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        },
    };
    let input: [i8; 3] = kani::any();
    layer.forward(&input, &mut [0; 2]);
}

/// The per-channel dense layer never panics either.
#[kani::proof]
fn dense_per_channel_never_panics() {
    let weights: [[i8; 3]; 2] = kani::any();
    let biases: [i32; 2] = kani::any();
    let requantizers: [Requantizer; 2] = [
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        },
        Requantizer {
            multiplier: kani::any(),
            shift: kani::any(),
            zero_point: kani::any(),
            qmin: kani::any(),
            qmax: kani::any(),
        },
    ];
    let layer = QDensePerChannel {
        weights: &weights,
        biases: if kani::any() { Some(&biases) } else { None },
        input_zero_point: kani::any(),
        requantizers: &requantizers,
    };
    let input: [i8; 3] = kani::any();
    layer.forward(&input, &mut [0; 2]);
}

/// Four rows at a time give the four rows' dot products.
#[kani::proof]
fn dot_rows4_is_four_dot_products() {
    let x: [i8; 2] = kani::any();
    let w: [[i8; 2]; 4] = kani::any();
    let zero_point: i8 = kani::any();
    let sums = dot_rows4(&x, [&w[0], &w[1], &w[2], &w[3]], zero_point);
    for (o, sum) in sums.iter().enumerate() {
        assert!(*sum == dot_with_zero_point(&x, &w[o], zero_point));
    }
}

/// The dense layers' output loop never panics with four rows at a time
/// and a remainder, for any weights, biases and inputs.
#[kani::proof]
fn dense_four_rows_never_panics() {
    let weights: [[i8; 16]; 5] = kani::any();
    let biases: [i32; 5] = kani::any();
    let input: [i8; 16] = kani::any();
    let biases = if kani::any() { Some(&biases) } else { None };
    let mut output = [0; 5];
    dense_outputs::<true, 16, 5>(
        &input,
        &weights,
        biases,
        kani::any(),
        |_, acc| acc as i8,
        &mut output,
    );
}

/// The softmax's exponential and reciprocal never panic, for any input,
/// in or out of their domains.
#[kani::proof]
fn softmax_parts_never_panic() {
    let _ = exp_on_negative_values(kani::any());
    let _ = one_over_one_plus_x(kani::any());
}

/// The softmax layer never panics, for any parameters and logits.
#[kani::proof]
fn softmax_never_panics() {
    let softmax = QSoftmax {
        input_multiplier: kani::any(),
        input_left_shift: kani::any(),
        diff_min: kani::any(),
    };
    let input: [i8; 2] = kani::any();
    softmax.forward(&input, &mut [0; 2]);
}

#[kani::proof]
fn lut_never_panics() {
    let lut: [i8; LUT_SIZE] = [0; LUT_SIZE];
    let _ = apply_lut(kani::any(), &lut);
}
