//! Int8 PReLU, ported from tinymind (C++) `cpp/qprelu.hpp`. Re-exported
//! from [`int8`](super).

use super::add::broadcasts;
use super::{Requantizer, Tensor};

/// PReLU (C++ `QPRelu`, TFLite PRELU): a leaky ReLU whose negative slope
/// `alpha` is a learned int8 tensor, usually one value per channel. With
/// `x = input - input_zero_point`, a value with `x >= 0` becomes
/// `positive.apply(x)` and one below 0 `negative.apply(x * (alpha -
/// alpha_zero_point))`: `positive` encodes `scale_in / scale_out`,
/// `negative` `scale_in * scale_alpha / scale_out`, both with the output
/// zero point and range. That is TensorFlow Lite Micro's reference kernel,
/// bit for bit (TensorFlow Lite Micro built to round the same way, see the
/// [`int8`](crate::int8#equivalence-with-tinymind-c) module).
///
/// `alpha` holds `NB` values, `NB` dividing the input's `N`, and `input[i]`
/// meets `alpha[i % NB]`: one slope per channel of an NHWC map, one per
/// element, or one for the whole tensor.
///
/// ```
/// use tinymind::int8::{QPRelu, Requantizer};
///
/// // Input and output on one grid, alpha 0.25 on a grid of 1/64 (q = 16).
/// let prelu = QPRelu {
///     input_zero_point: 0,
///     alpha_zero_point: 0,
///     positive: Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 },
///     negative: Requantizer { multiplier: 1 << 30, shift: 5, zero_point: 0, qmin: -128, qmax: 127 },
/// };
/// let mut y = [0i8; 3];
/// prelu.forward(&[40i8, -40, 0], &[16i8], &mut y);
/// assert_eq!(y, [40, -10, 0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QPRelu {
    /// Zero point of the input.
    pub input_zero_point: i8,
    /// Zero point of `alpha`.
    pub alpha_zero_point: i8,
    /// Rescales a value at or above the input zero point to the output.
    pub positive: Requantizer,
    /// Rescales `x * (alpha - alpha_zero_point)` for a value below it.
    pub negative: Requantizer,
}

impl QPRelu {
    #[inline]
    fn apply(&self, q: i8, alpha: i8) -> i8 {
        let x = i32::from(q) - i32::from(self.input_zero_point);
        if x >= 0 {
            self.positive.apply(x)
        } else {
            let slope = i32::from(alpha) - i32::from(self.alpha_zero_point);
            self.negative.apply(x.wrapping_mul(slope))
        }
    }

    /// `out[i] = prelu(input[i], alpha[i % NB])`. `out` has the input's
    /// type; `alpha`'s size must divide the input's (a compile error
    /// otherwise).
    pub fn forward<A: Tensor, B: Tensor>(&self, input: &A, alpha: &B, out: &mut A) {
        const {
            assert!(
                broadcasts(A::LEN, B::LEN),
                "QPRelu: alpha's size must divide the input's"
            )
        };
        for ((o, &q), &a) in out
            .as_flat_mut()
            .iter_mut()
            .zip(input.as_flat())
            .zip(alpha.as_flat().iter().cycle())
        {
            *o = self.apply(q, a);
        }
    }

    /// [`forward`](Self::forward) written over the input.
    pub fn forward_in_place<A: Tensor, B: Tensor>(&self, input: &mut A, alpha: &B) {
        const {
            assert!(
                broadcasts(A::LEN, B::LEN),
                "QPRelu: alpha's size must divide the input's"
            )
        };
        for (o, &a) in input
            .as_flat_mut()
            .iter_mut()
            .zip(alpha.as_flat().iter().cycle())
        {
            *o = self.apply(*o, a);
        }
    }
}
