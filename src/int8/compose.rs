//! Int8 composition layers, ported from tinymind (C++) `cpp/qmul.hpp`,
//! `cpp/qpad.hpp` and `cpp/qconcat.hpp`: elementwise multiplication (also
//! broadcast), explicit padding and channel concatenation (of two inputs, or
//! of any number one slice at a time). Re-exported from [`int8`](super).

use super::add::broadcasts;
use super::{FastRequantizer, Requantizer, Tensor};

/// Elementwise multiplication of two int8 tensors with their own zero points
/// (C++ `QMul`, TFLite MUL): squeeze-and-excite gating in MobileNet-V3 and
/// EfficientNet. `out = requantize((a - zp_a) * (b - zp_b))`, where the
/// requantizer encodes `scale_a * scale_b / scale_out`
/// (`calibration::build_mul_requantizer`).
///
/// ```
/// use tinymind::int8::{QMul, Requantizer};
///
/// // Scales 1/4, 1/4 and 1/16: the product of the real values, in quarters
/// // times quarters, is exact on the output grid (ratio 1, shift -1 then 1/2).
/// let mul = QMul {
///     input_a_zero_point: 0,
///     input_b_zero_point: 2,
///     requantizer: Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 },
/// };
/// let a = [[4i8, -8], [3, 0]];
/// let b = [[6i8, 4], [2, 9]];
/// let mut y = [[0i8; 2]; 2];
/// mul.forward(&a, &b, &mut y);
/// assert_eq!(y, [[16, -16], [0, 0]]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QMul {
    /// Zero point of the first input.
    pub input_a_zero_point: i8,
    /// Zero point of the second input.
    pub input_b_zero_point: i8,
    /// Rescales each product to the output: `scale_a * scale_b / scale_out`,
    /// the output zero point and the saturation range.
    pub requantizer: Requantizer,
}

impl QMul {
    /// `out = a * b` element by element. The three tensors have the same type,
    /// so the same shape (see [`Tensor`]).
    pub fn forward<T: Tensor>(&self, a: &T, b: &T, out: &mut T) {
        let triples = out
            .as_flat_mut()
            .iter_mut()
            .zip(a.as_flat())
            .zip(b.as_flat());
        self.mul_elements(triples.map(|((o, &x), &y)| (o, x, y)));
    }

    /// `a = a * b` element by element: [`forward`](Self::forward) with its
    /// result written over the first input, as a generated model runs a
    /// multiplication whose first input dies there. Each element is read
    /// before it is written, so the result equals `forward`'s.
    ///
    /// ```
    /// # use tinymind::int8::{QMul, Requantizer};
    /// # let mul = QMul { input_a_zero_point: 3, input_b_zero_point: -2,
    /// #     requantizer: Requantizer { multiplier: 1 << 30, shift: 4, zero_point: 1, qmin: -128, qmax: 127 } };
    /// let (mut a, b) = ([10i8, -20, 70], [5i8, 100, -7]);
    /// let mut product = [0i8; 3];
    /// mul.forward(&a, &b, &mut product);
    /// mul.forward_in_place(&mut a, &b);
    /// assert_eq!(a, product);
    /// ```
    pub fn forward_in_place<T: Tensor>(&self, a: &mut T, b: &T) {
        let pairs = a.as_flat_mut().iter_mut().zip(b.as_flat());
        self.mul_elements(pairs.map(|(o, &y)| {
            let x = *o;
            (o, x, y)
        }));
    }

    /// `b = a * b` element by element: [`forward`](Self::forward) with its
    /// result written over the second input (see
    /// [`forward_in_place`](Self::forward_in_place)).
    pub fn forward_in_place_b<T: Tensor>(&self, a: &T, b: &mut T) {
        let pairs = b.as_flat_mut().iter_mut().zip(a.as_flat());
        self.mul_elements(pairs.map(|(o, &x)| {
            let y = *o;
            (o, x, y)
        }));
    }

    /// The loop over (output slot, a, b) triples shared by every form: the
    /// requantizer prepared once.
    #[inline(always)]
    fn mul_elements<'o>(&self, elements: impl Iterator<Item = (&'o mut i8, i8, i8)>) {
        let (za, zb) = (
            i32::from(self.input_a_zero_point),
            i32::from(self.input_b_zero_point),
        );
        // |a - zp_a| * |b - zp_b| <= 255 * 255: the product fits an i32.
        let products = elements.map(|(o, x, y)| (o, (i32::from(x) - za) * (i32::from(y) - zb)));
        match FastRequantizer::new(&self.requantizer) {
            Some(rq) => {
                for (o, p) in products {
                    *o = rq.apply(p);
                }
            }
            None => {
                for (o, p) in products {
                    *o = self.requantizer.apply(p);
                }
            }
        }
    }
}

/// [`QMul`] with the second operand broadcast (C++ `QMulBroadcast`, TFLite
/// Micro's int8 MUL with broadcasting): `a` holds `N` values and `b` holds
/// `NB`, `NB` dividing `N`, and `a[i]` meets `b[i % NB]` in memory order. A
/// one-element `b` is a scalar (TFLite's MUL by a constant, which Keras'
/// hard sigmoid lowers to); an `[i8; C]` over an NHWC map `[[[i8; C]; W]; H]`
/// is one value per channel (a squeeze-and-excite gate). The same arithmetic
/// as [`QMul`], element by element.
///
/// ```
/// use tinymind::int8::{QMulBroadcast, Requantizer};
///
/// // A squeeze-and-excite gate: each channel of a 2x2 map scaled by its own
/// // value. Grids as in QMul's example (ratio 1/2 after a doubling).
/// let gate = QMulBroadcast {
///     input_a_zero_point: 0,
///     input_b_zero_point: 0,
///     requantizer: Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 },
/// };
/// let map = [[[3i8, 4, 5]; 2]; 2];
/// let mut y = [[[0i8; 3]; 2]; 2];
/// gate.forward(&map, &[2i8, 0, -1], &mut y);
/// assert_eq!(y, [[[6, 0, -5]; 2]; 2]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QMulBroadcast {
    /// Zero point of the first input.
    pub input_a_zero_point: i8,
    /// Zero point of the second (broadcast) input.
    pub input_b_zero_point: i8,
    /// Rescales each product to the output, as in [`QMul`].
    pub requantizer: Requantizer,
}

impl QMulBroadcast {
    /// The same parameters as a [`QMul`], whose arithmetic this layer runs.
    fn as_mul(&self) -> QMul {
        QMul {
            input_a_zero_point: self.input_a_zero_point,
            input_b_zero_point: self.input_b_zero_point,
            requantizer: self.requantizer,
        }
    }

    /// `out[i] = a[i] * b[i % NB]`. `out` has `a`'s type; `b`'s size must
    /// divide `a`'s (a compile error otherwise).
    pub fn forward<A: Tensor, B: Tensor>(&self, a: &A, b: &B, out: &mut A) {
        const {
            assert!(
                broadcasts(A::LEN, B::LEN),
                "QMulBroadcast: b's size must divide a's"
            )
        };
        let triples = out
            .as_flat_mut()
            .iter_mut()
            .zip(a.as_flat())
            .zip(b.as_flat().iter().cycle());
        self.as_mul()
            .mul_elements(triples.map(|((o, &x), &y)| (o, x, y)));
    }

    /// `a[i] = a[i] * b[i % NB]`: [`forward`](Self::forward) with its result
    /// written over `a` (see [`QMul::forward_in_place`]).
    pub fn forward_in_place<A: Tensor, B: Tensor>(&self, a: &mut A, b: &B) {
        const {
            assert!(
                broadcasts(A::LEN, B::LEN),
                "QMulBroadcast: b's size must divide a's"
            )
        };
        let pairs = a.as_flat_mut().iter_mut().zip(b.as_flat().iter().cycle());
        self.as_mul().mul_elements(pairs.map(|(o, &y)| {
            let x = *o;
            (o, x, y)
        }));
    }
}

/// `a + b + c == d`, without overflowing.
const fn sums_to(a: usize, b: usize, c: usize, d: usize) -> bool {
    match a.checked_add(b) {
        Some(ab) => match ab.checked_add(c) {
            Some(abc) => abc == d,
            None => false,
        },
        None => false,
    }
}

/// Explicit spatial padding of an NHWC tensor with a constant (C++ `QPad2D`,
/// TFLite PAD): `PT` rows above, `PB` below, `PL` columns on the left and
/// `PR` on the right, each holding `pad_value` in every channel. The
/// convolution layers pad by themselves; this is for models with a separate
/// PAD operator. The output must be `H + PT + PB` by `W + PL + PR`, or the call
/// does not compile.
///
/// ```
/// use tinymind::int8::QPad2D;
///
/// let input = [[[1i8, 2]; 2]; 1];
/// let mut padded = [[[0i8; 2]; 3]; 2]; // one row below, one column on the left
/// QPad2D::<0, 1, 1, 0> { pad_value: -7 }.forward(&input, &mut padded);
/// assert_eq!(padded, [[[-7, -7], [1, 2], [1, 2]], [[-7, -7]; 3]]);
/// ```
///
/// A padded size that does not add up does not compile:
///
/// ```compile_fail
/// # use tinymind::int8::QPad2D;
/// let input = [[[1i8, 2]; 2]; 1];
/// let mut padded = [[[0i8; 2]; 4]; 2]; // 4 columns: 2 + 1 + 0 is 3
/// QPad2D::<0, 1, 1, 0> { pad_value: -7 }.forward(&input, &mut padded);
/// ```
///
/// `PCF` and `PCB` (default 0) put `pad_value` channels before and after each
/// pixel's channels, TFLite's PAD along the last axis (a ResNet shortcut that
/// widens a map with zero channels); [`forward_channels`](Self::forward_channels)
/// runs those.
///
/// ```
/// use tinymind::int8::QPad2D;
///
/// let input = [[[1i8, 2]; 1]; 1];
/// let mut padded = [[[0i8; 5]; 1]; 1]; // one channel before, two after
/// QPad2D::<0, 0, 0, 0, 1, 2> { pad_value: 0 }.forward_channels(&input, &mut padded);
/// assert_eq!(padded, [[[0, 1, 2, 0, 0]]]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QPad2D<
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
    const PCF: usize = 0,
    const PCB: usize = 0,
> {
    /// The value every padded element holds: the tensor's zero point for a
    /// real 0.0, as TFLite pads.
    pub pad_value: i8,
}

impl<
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
    const PCF: usize,
    const PCB: usize,
> QPad2D<PT, PB, PL, PR, PCF, PCB>
{
    /// Pad an `H` x `W` x `C` input into an `OH` x `OW` x `C` output. With
    /// channel padding (`PCF` or `PCB` above 0) the output has more channels:
    /// use [`forward_channels`](Self::forward_channels).
    pub fn forward<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
    ) {
        const {
            assert!(
                sums_to(H, PT, PB, OH) && sums_to(W, PL, PR, OW),
                "QPad2D: the output size is not the input size plus the padding"
            )
        };
        const {
            assert!(
                PCF == 0 && PCB == 0,
                "QPad2D: channel padding needs forward_channels"
            )
        };
        for (oh, out_row) in output.iter_mut().enumerate() {
            let row = oh.checked_sub(PT).and_then(|r| input.get(r));
            for (ow, pixel) in out_row.iter_mut().enumerate() {
                let x = row.and_then(|r| ow.checked_sub(PL).and_then(|c| r.get(c)));
                *pixel = x.copied().unwrap_or([self.pad_value; C]);
            }
        }
    }

    /// Pad an `H` x `W` x `C` input into an `OH` x `OW` x `OC` output, the
    /// channels too: `OC` must be `PCF + C + PCB` (and `OH`, `OW` as in
    /// [`forward`](Self::forward)), or the call does not compile.
    pub fn forward_channels<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
        const OC: usize,
    >(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; OC]; OW]; OH],
    ) {
        const {
            assert!(
                sums_to(H, PT, PB, OH) && sums_to(W, PL, PR, OW) && sums_to(C, PCF, PCB, OC),
                "QPad2D: the output size is not the input size plus the padding"
            )
        };
        for (oh, out_row) in output.iter_mut().enumerate() {
            let row = oh.checked_sub(PT).and_then(|r| input.get(r));
            for (ow, pixel) in out_row.iter_mut().enumerate() {
                *pixel = [self.pad_value; OC];
                if let Some(x) = row.and_then(|r| ow.checked_sub(PL).and_then(|c| r.get(c))) {
                    for (o, &v) in pixel.iter_mut().skip(PCF).zip(x) {
                        *o = v;
                    }
                }
            }
        }
    }
}

/// Concatenation of two NHWC tensors along the channel axis (C++
/// `QConcat2_2D`, TFLite CONCATENATION on the last axis): the output's
/// channels are the first input's, then the second's, each rescaled onto the
/// output grid by its own requantizer (`calibration::build_rescaler`). The
/// output's channel count must be `CA + CB`, or the call does not compile.
///
/// ```
/// use tinymind::int8::{QConcat, Requantizer};
///
/// // Both inputs already on the output grid: ratio 1 (multiplier 2^30, shift -1).
/// let same = Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 };
/// let concat = QConcat { input_a_zero_point: 0, input_b_zero_point: 0, requantizer_a: same, requantizer_b: same };
/// let a = [[[1i8]; 2]; 1];
/// let b = [[[2i8, 3]; 2]; 1];
/// let mut y = [[[0i8; 3]; 2]; 1];
/// concat.forward(&a, &b, &mut y);
/// assert_eq!(y, [[[1, 2, 3]; 2]]);
/// ```
///
/// An output whose channels are not the two inputs' together does not compile:
///
/// ```compile_fail
/// # use tinymind::int8::{QConcat, Requantizer};
/// # let same = Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 };
/// # let concat = QConcat { input_a_zero_point: 0, input_b_zero_point: 0, requantizer_a: same, requantizer_b: same };
/// let a = [[[1i8]; 2]; 1];
/// let b = [[[2i8, 3]; 2]; 1];
/// let mut y = [[[0i8; 4]; 2]; 1]; // 4 channels: 1 + 2 is 3
/// concat.forward(&a, &b, &mut y);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QConcat {
    /// Zero point of the first input.
    pub input_a_zero_point: i8,
    /// Zero point of the second input.
    pub input_b_zero_point: i8,
    /// Rescales the first input to the output: `scale_a / scale_out`.
    pub requantizer_a: Requantizer,
    /// Rescales the second input to the output: `scale_b / scale_out`.
    pub requantizer_b: Requantizer,
}

impl QConcat {
    /// Concatenate `a` (`CA` channels) and `b` (`CB` channels) into `out`
    /// (`C = CA + CB` channels), pixel by pixel.
    pub fn forward<
        const H: usize,
        const W: usize,
        const CA: usize,
        const CB: usize,
        const C: usize,
    >(
        &self,
        a: &[[[i8; CA]; W]; H],
        b: &[[[i8; CB]; W]; H],
        out: &mut [[[i8; C]; W]; H],
    ) {
        const {
            assert!(
                CA > 0 && CB > 0 && sums_to(CA, CB, 0, C),
                "QConcat: the output's channels must be the two inputs' channels together"
            )
        };
        let (za, zb) = (
            i32::from(self.input_a_zero_point),
            i32::from(self.input_b_zero_point),
        );
        let pixels = out
            .as_flattened_mut()
            .iter_mut()
            .zip(a.as_flattened())
            .zip(b.as_flattened());
        for ((y, xa), xb) in pixels {
            let (ya, yb) = y.split_at_mut(CA.min(C));
            for (o, &x) in ya.iter_mut().zip(xa) {
                *o = self.requantizer_a.apply(i32::from(x) - za);
            }
            for (o, &x) in yb.iter_mut().zip(xb) {
                *o = self.requantizer_b.apply(i32::from(x) - zb);
            }
        }
    }
}

/// One input of a channel concatenation of any number of NHWC tensors (C++
/// `QConcatSlice`, TFLite CONCATENATION on the last axis): copies its `CI`
/// channels to channels `OFFSET .. OFFSET + CI` of a `C`-channel output of
/// the same height and width. A concatenation is one slice per input over the
/// same output. The input must be on the output's grid, as TFLite Micro's
/// int8 CONCATENATION requires; [`QConcatSliceRequantized`] rescales one
/// that is not. A slice that does not fit the output's channels does not
/// compile.
///
/// ```
/// use tinymind::int8::QConcatSlice;
///
/// let a = [[[1i8]; 2]; 1];
/// let b = [[[2i8, 3]; 2]; 1];
/// let mut y = [[[0i8; 3]; 2]; 1];
/// QConcatSlice::<0>.forward(&a, &mut y);
/// QConcatSlice::<1>.forward(&b, &mut y);
/// assert_eq!(y, [[[1, 2, 3]; 2]]);
/// ```
///
/// ```compile_fail
/// # use tinymind::int8::QConcatSlice;
/// let b = [[[2i8, 3]; 2]; 1];
/// let mut y = [[[0i8; 3]; 2]; 1];
/// QConcatSlice::<2>.forward(&b, &mut y); // channels 2 and 3 of 3
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QConcatSlice<const OFFSET: usize>;

/// Whether a slice of `ci` channels at `offset` fits a `c`-channel output,
/// with at least one channel.
const fn slice_fits(ci: usize, offset: usize, c: usize) -> bool {
    match offset.checked_add(ci) {
        Some(end) => ci > 0 && end <= c,
        None => false,
    }
}

impl<const OFFSET: usize> QConcatSlice<OFFSET> {
    /// Copy `input`'s channels into `output`'s, at `OFFSET`, pixel by pixel.
    pub fn forward<const H: usize, const W: usize, const CI: usize, const C: usize>(
        &self,
        input: &[[[i8; CI]; W]; H],
        output: &mut [[[i8; C]; W]; H],
    ) {
        const {
            assert!(
                slice_fits(CI, OFFSET, C),
                "QConcatSlice: the slice must fit the output's channels"
            )
        };
        let pixels = output
            .as_flattened_mut()
            .iter_mut()
            .zip(input.as_flattened());
        for (y, x) in pixels {
            if let Some(y) = y.get_mut(OFFSET..).and_then(|y| y.first_chunk_mut::<CI>()) {
                *y = *x;
            }
        }
    }
}

/// [`QConcatSlice`] for an input on another grid (C++
/// `QConcatSliceRequantized`): each value is rescaled as
/// `requantizer.apply(q - input_zero_point)`, the requantizer encoding
/// `input_scale / output_scale` (`calibration::build_rescaler`), as
/// [`QConcat`] rescales each of its two inputs.
///
/// ```
/// use tinymind::int8::{QConcatSliceRequantized, Requantizer};
///
/// // An input at twice the output's scale (ratio 2: multiplier 2^30, shift -2).
/// let slice = QConcatSliceRequantized::<1> {
///     input_zero_point: 0,
///     requantizer: Requantizer { multiplier: 1 << 30, shift: -2, zero_point: 0, qmin: -128, qmax: 127 },
/// };
/// let mut y = [[[9i8; 2]; 1]; 1];
/// slice.forward(&[[[21i8]]], &mut y);
/// assert_eq!(y, [[[9, 42]]]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QConcatSliceRequantized<const OFFSET: usize> {
    /// The input's zero point.
    pub input_zero_point: i8,
    /// Rescales the input to the output: `input_scale / output_scale`, the
    /// output zero point and the saturation range.
    pub requantizer: Requantizer,
}

impl<const OFFSET: usize> QConcatSliceRequantized<OFFSET> {
    /// Rescale `input`'s channels into `output`'s, at `OFFSET`, pixel by
    /// pixel.
    pub fn forward<const H: usize, const W: usize, const CI: usize, const C: usize>(
        &self,
        input: &[[[i8; CI]; W]; H],
        output: &mut [[[i8; C]; W]; H],
    ) {
        const {
            assert!(
                slice_fits(CI, OFFSET, C),
                "QConcatSliceRequantized: the slice must fit the output's channels"
            )
        };
        let zp = i32::from(self.input_zero_point);
        let rq = self.requantizer;
        let pixels = output
            .as_flattened_mut()
            .iter_mut()
            .zip(input.as_flattened());
        for (y, x) in pixels {
            if let Some(y) = y.get_mut(OFFSET..) {
                for (o, &q) in y.iter_mut().zip(x) {
                    *o = rq.apply(i32::from(q) - zp);
                }
            }
        }
    }
}
