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
    /// tokens as both slices hold, and return whether every one of them was
    /// in `0..VOCAB`. One that is not names no row of the table: its output
    /// row is filled with the code for 0 (the requantizer's zero point, or 0
    /// without one), and the other tokens are looked up as usual.
    ///
    /// ```
    /// use tinymind::int8::QEmbedding;
    ///
    /// let table = [[1i8, 2], [3, 4]];
    /// let embedding = QEmbedding { table: &table, requantizer: None };
    /// let mut rows = [[0i8; 2]; 3];
    /// assert!(embedding.forward(&[1, 0, 1], &mut rows));
    /// assert_eq!(rows, [[3, 4], [1, 2], [3, 4]]);
    /// // The vocabulary holds two tokens, so 2 is not one of them.
    /// assert!(!embedding.forward(&[1, 2, 0], &mut rows));
    /// assert_eq!(rows, [[3, 4], [0, 0], [1, 2]]);
    /// ```
    #[must_use = "`false` means that a token was not in the vocabulary"]
    pub fn forward(&self, tokens: &[i32], output: &mut [[i8; DIM]]) -> bool {
        let zero = self.requantizer.as_ref().map_or(0, |rq| rq.zero_point);
        let mut known = true;
        for (&token, out) in tokens.iter().zip(output.iter_mut()) {
            let Some(row) = usize::try_from(token)
                .ok()
                .and_then(|id| self.table.get(id))
            else {
                *out = [zero; DIM];
                known = false;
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
        known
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
