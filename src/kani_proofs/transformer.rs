//! The transformer building blocks: the inverse square root is the
//! saturated `2^44 / floor(sqrt(x * 2^28))`; layer norm, the embedding and
//! the positional encoding never panic for any parameters, tokens and inputs
//! (the C++ sums they wrap would be UB, and an out-of-range token reads out
//! of bounds there).

use crate::int8::{
    QAdd, QEmbedding, QLayerNorm1D, QPositionalEncoding1D, Requantizer, UnknownToken, inv_sqrt_q30,
};

/// In range for every input, saturated at 0; the value itself is checked
/// against the C++ by the transformer sweep (edges and 4,000 random inputs)
/// and `sqrt_u64` is the exact floor by its unit test.
#[kani::proof]
#[kani::unwind(34)]
fn inv_sqrt_q30_never_panics() {
    let x: u32 = kani::any();
    let r = inv_sqrt_q30(x);
    assert!(r <= 0x7FFF_FFFF);
    if x == 0 {
        assert!(r == 0x7FFF_FFFF);
    }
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

/// One row of three features, every parameter and input symbolic.
#[kani::proof]
#[kani::unwind(34)]
fn layer_norm_never_panics() {
    let gamma: [i16; 3] = kani::any();
    let beta: [i32; 3] = kani::any();
    let ln = QLayerNorm1D::<'_, 1, 3> {
        gamma: &gamma,
        beta: &beta,
        epsilon_q: kani::any(),
        output_multiplier: kani::any(),
        output_shift: kani::any(),
        output_zero_point: kani::any(),
        qmin: kani::any(),
        qmax: kani::any(),
    };
    let input: [[i8; 3]; 1] = kani::any();
    let mut output = [[0i8; 3]; 1];
    ln.forward(&input, &mut output);
    if ln.qmin <= ln.qmax {
        for &y in &output[0] {
            assert!(ln.qmin <= y && y <= ln.qmax);
        }
    }
}

/// Any tokens (negative and past the table too) with or without a
/// requantizer, of which `forward` names the first that is not in the table, and a positional encoding with any adder.
#[kani::proof]
#[kani::unwind(6)]
fn embedding_and_positional_never_panic() {
    let table: [[i8; 2]; 2] = kani::any();
    let emb = QEmbedding {
        table: &table,
        requantizer: if kani::any() {
            Some(any_requantizer())
        } else {
            None
        },
    };
    let tokens: [i32; 3] = kani::any();
    let mut rows = [[0i8; 2]; 2];
    let unknown = |position: usize| UnknownToken {
        position,
        token: tokens[position],
    };
    let expected = match [0, 1].map(|position| (0..2).contains(&tokens[position])) {
        [true, true] => Ok(()),
        [true, false] => Err(unknown(1)),
        [false, _] => Err(unknown(0)),
    };
    assert_eq!(emb.forward(&tokens, &mut rows), expected);

    let pe = QPositionalEncoding1D {
        table: &table,
        adder: QAdd {
            input_a_zero_point: kani::any(),
            input_b_zero_point: kani::any(),
            left_shift: kani::any(),
            input_a_multiplier: kani::any(),
            input_a_shift: kani::any(),
            input_b_multiplier: kani::any(),
            input_b_shift: kani::any(),
            output_requantizer: any_requantizer(),
        },
    };
    let input: [[i8; 2]; 2] = kani::any();
    let mut output = [[0i8; 2]; 2];
    pe.forward(&input, &mut output);
}
