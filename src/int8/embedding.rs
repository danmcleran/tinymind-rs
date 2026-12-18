//! Int8 token embedding and positional encoding, ported from tinymind (C++)
//! `cpp/qembedding.hpp` and `cpp/qpositional.hpp`. Re-exported from
//! [`int8`](super).

use super::{QAdd, Requantizer};

/// Token embedding lookup (C++ `QEmbedding<int8_t, int8_t, VOCAB, DIM>`): the
/// first layer of a transformer, gathering one row of `table` per token id,
/// like PyTorch's `nn.Embedding`. With a `requantizer` each gathered code is
/// rescaled from the table's grid onto the output's; without one the rows are
/// copied, the table already being on the output grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QEmbedding<'a, const VOCAB: usize, const DIM: usize> {
    /// One row of codes per token id.
    pub table: &'a [[i8; DIM]; VOCAB],
    /// Rescales the table's codes onto the output grid, if they differ.
    pub requantizer: Option<Requantizer>,
}

impl<const VOCAB: usize, const DIM: usize> QEmbedding<'_, VOCAB, DIM> {
    /// Write the embedding of `tokens[t]` into `output[t]`, for as many
    /// tokens as both slices hold. A token outside `0..VOCAB` (undefined
    /// behaviour in the C++, which does not check) leaves its row unwritten.
    pub fn forward(&self, tokens: &[i32], output: &mut [[i8; DIM]]) {
        for (&token, out) in tokens.iter().zip(output.iter_mut()) {
            let Some(row) = usize::try_from(token)
                .ok()
                .and_then(|id| self.table.get(id))
            else {
                continue;
            };
            match &self.requantizer {
                Some(rq) => {
                    for (o, &code) in out.iter_mut().zip(row) {
                        *o = rq.apply(i32::from(code));
                    }
                }
                None => *out = *row,
            }
        }
    }
}

/// Positional encoding added to an embedding sequence (C++
/// `QPositionalEncoding1D<int8_t, int8_t, int8_t, SEQ, DIM>`):
/// `output[t][e] = input[t][e] + table[t][e]` through a [`QAdd`], so the
/// input and the table may each have their own scale and zero point. The
/// table may be the fixed sinusoidal encoding
/// (`calibration::sinusoidal_positional_table`, feature `std`, quantized
/// onto its grid) or a learned one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QPositionalEncoding1D<'a, const SEQ: usize, const DIM: usize> {
    /// One row of codes per position.
    pub table: &'a [[i8; DIM]; SEQ],
    /// Adds the input (operand a) and the table (operand b).
    pub adder: QAdd,
}

impl<const SEQ: usize, const DIM: usize> QPositionalEncoding1D<'_, SEQ, DIM> {
    /// Add the positional table to `input`, writing `output`.
    pub fn forward(&self, input: &[[i8; DIM]; SEQ], output: &mut [[i8; DIM]; SEQ]) {
        self.adder.forward(input, self.table, output);
    }
}
