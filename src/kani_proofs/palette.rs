//! Palettized weights (tinymind (C++) v21.0's `qpalette.hpp`).

use crate::int8::{
    Palette, QConv2DPalettized, QDensePalettized, QDepthwiseConv2DPalettized, Requantizer,
    palette_index,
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

/// Every index of every width in any two bytes is the stream's bits read
/// one at a time from the top of byte 0 (the C++ unit test's reference),
/// and an index past the stream is `None`.
#[kani::proof]
#[kani::unwind(8)]
fn palette_index_reads_the_big_endian_stream() {
    let packed: [u8; 2] = kani::any();
    let bits: usize = kani::any();
    let k: usize = kani::any();
    kani::assume((1..=7).contains(&bits) && k < 16);
    let got = palette_index(&packed, bits, k);
    if (k + 1) * bits <= 16 {
        let mut want = 0u8;
        for j in 0..bits {
            let bit = k * bits + j;
            want = (want << 1) | ((packed[bit / 8] >> (7 - bit % 8)) & 1);
        }
        assert!(got == Some(want));
    } else {
        assert!(got.is_none());
    }
}

/// The dense layer never panics for any indices, tables (shorter than the
/// indices reach included), table stride, table mode, biases and
/// requantizers. One proof per layer: with all three in one, Kani's own
/// process needed 9 GB for the solver's output.
#[kani::proof]
#[kani::unwind(10)]
fn palette_dense_never_panics() {
    let values: [i8; 5] = kani::any();
    let stride: usize = kani::any();
    let per_channel: bool = kani::any();
    let requantizers = [any_requantizer(), any_requantizer()];
    let biases: [i32; 2] = kani::any();
    // Three inputs, two outputs, 3-bit indices: the second row starts mid-byte.
    let dense_indices: [u8; 3] = kani::any();
    let dense: QDensePalettized<'_, 3, 2, 3, 3> = QDensePalettized {
        weights: Palette {
            indices: &dense_indices,
            values: &values,
            table_stride: stride,
            per_channel,
        },
        biases: if kani::any() { Some(&biases) } else { None },
        input_zero_point: kani::any(),
        requantizers: &requantizers,
    };
    let x: [i8; 3] = kani::any();
    dense.forward(&x, &mut [0; 2]);
}

/// Nor does the convolution.
#[kani::proof]
#[kani::unwind(10)]
fn palette_conv_never_panics() {
    let values: [i8; 5] = kani::any();
    let stride: usize = kani::any();
    let per_channel: bool = kani::any();
    let requantizers = [any_requantizer(), any_requantizer()];
    let biases: [i32; 2] = kani::any();
    // Two 1x2 filters over one channel, 2-bit indices, a padded column.
    let conv_indices: [u8; 1] = kani::any();
    let conv: QConv2DPalettized<'_, 1, 1, 2, 2, 2, 1, 1, 1, 0, 0, 1, 0> = QConv2DPalettized {
        weights: Palette {
            indices: &conv_indices,
            values: &values,
            table_stride: stride,
            per_channel,
        },
        biases: if kani::any() { Some(&biases) } else { None },
        input_zero_point: kani::any(),
        requantizers: &requantizers,
    };
    let input: [[[i8; 1]; 1]; 1] = kani::any();
    let mut output = [[[0i8; 2]; 1]; 1];
    conv.forward(&input, &mut output);
}

/// Nor does the depthwise convolution.
#[kani::proof]
#[kani::unwind(10)]
fn palette_depthwise_never_panics() {
    let values: [i8; 5] = kani::any();
    let stride: usize = kani::any();
    let per_channel: bool = kani::any();
    let requantizers = [any_requantizer(), any_requantizer()];
    let biases: [i32; 2] = kani::any();
    // Two channels of 1x2 taps, 5-bit indices.
    let dw_indices: [u8; 3] = kani::any();
    let dw: QDepthwiseConv2DPalettized<'_, 2, 1, 2, 5, 3, 1, 1, 0, 0, 1, 0> =
        QDepthwiseConv2DPalettized {
            weights: Palette {
                indices: &dw_indices,
                values: &values,
                table_stride: stride,
                per_channel,
            },
            biases: if kani::any() { Some(&biases) } else { None },
            input_zero_point: kani::any(),
            requantizers: &requantizers,
        };
    let map: [[[i8; 2]; 1]; 1] = kani::any();
    let mut out = [[[0i8; 2]; 1]; 1];
    dw.forward(&map, &mut out);
}
