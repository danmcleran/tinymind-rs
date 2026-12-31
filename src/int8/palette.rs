//! Palettized int8 weights, ported from tinymind (C++) `cpp/qpalette.hpp`:
//! each weight is a 1- to 7-bit index into a small table of int8 values, one
//! table per output channel or one for the whole tensor. Re-exported from
//! [`int8`](super).
//!
//! The layout is TFLite Micro's LUT compression (its DECODE operator). The
//! indices are one big-endian bit stream: element `k` occupies bits `k *
//! BITS` to `k * BITS + BITS - 1`, counting from the most significant bit of
//! byte 0, in [`palette_packed_bytes`]`(n, BITS)` bytes with the trailing
//! bits 0. The value tables follow one another, `table_stride` entries
//! apart: table `c` serves output channel `c` (the tensor's leading axis), or
//! the single table serves every element.
//!
//! The values in the tables are ordinary int8 weight codes on the layer's own
//! scales, so a palettized layer computes exactly what its int8 counterpart
//! computes over the decoded weights: [`QDensePalettized`] what
//! [`QDensePerChannel`](super::QDensePerChannel) computes,
//! [`QConv2DPalettized`] what [`QConv2DPerChannel`] computes and
//! [`QDepthwiseConv2DPalettized`] what [`QDepthwiseConv2D`] computes. The
//! biases and requantizers do not change. A model clustered to at most
//! `2^BITS` values per channel loses nothing; one that is not is clustered
//! first by the importers' `palette_bits` option.
//!
//! Stable Rust cannot compute the packed length from the layer's other
//! parameters, so each layer takes it as a const parameter, `PACKED`, checked
//! at compile time, as the int4 layers do. An index at or above
//! `table_stride` reads the next table's entries, as in the C++; one past the
//! last table reads 0 (in the C++, out of bounds): the tables and indices are
//! trusted data, like an int8 layer's weights.

use super::conv::{tap, window_fits};
use super::{
    QConv2DPerChannel, QDepthwiseConv2D, Requantizer, dot_with_zero_point, weight_sum_fits,
};

/// The largest weight tensor, in weights, that [`QConv2DPalettized`] and
/// [`QDepthwiseConv2DPalettized`] decode onto the stack to run the int8
/// kernels, and the longest row [`QDensePalettized`] decodes so (C++
/// `TINYMIND_PALETTE_DECODE_MAX_BYTES`). A larger layer computes from the
/// indices directly, with the same results.
pub const PALETTE_DECODE_MAX_WEIGHTS: usize = 1024;

/// Bytes needed for `n` palette indices of `bits` bits each (C++
/// `palettePackedBytes`), saturating where `n * bits` would overflow.
pub const fn palette_packed_bytes(n: usize, bits: usize) -> usize {
    n.saturating_mul(bits).div_ceil(8)
}

/// Index `k` of a packed stream of `bits`-wide indices (C++ `paletteIndex`),
/// or `None` past the stream's end or for a width outside `1..=7`.
///
/// ```
/// use tinymind::int8::palette_index;
///
/// // 3-bit indices 5, 2, 7: 101 010 11|1 0000000.
/// let packed = [0b1010_1011, 0b1000_0000];
/// assert_eq!(palette_index(&packed, 3, 0), Some(5));
/// assert_eq!(palette_index(&packed, 3, 1), Some(2));
/// assert_eq!(palette_index(&packed, 3, 2), Some(7));
/// assert_eq!(palette_index(&packed, 3, 6), None);
/// ```
pub fn palette_index(packed: &[u8], bits: usize, k: usize) -> Option<u8> {
    if !(1..=7).contains(&bits) {
        return None;
    }
    let last = k.checked_add(1)?.checked_mul(bits)?;
    if last > packed.len().checked_mul(8)? {
        return None;
    }
    Some(index_at(packed, bits, k) as u8)
}

/// Index `k` of a packed stream, the bytes past its end read as 0. `bits` is
/// in `1..=7`.
#[inline]
fn index_at(packed: &[u8], bits: usize, k: usize) -> usize {
    let bit = k.wrapping_mul(bits);
    let byte = bit / 8;
    let offset = bit % 8;
    let mut window = usize::from(packed.get(byte).copied().unwrap_or(0)) << 8;
    if offset + bits > 8 {
        window |= usize::from(packed.get(byte + 1).copied().unwrap_or(0));
    }
    (window >> (16 - offset - bits)) & ((1 << bits) - 1)
}

/// Pack `N` indices, each taken modulo `2^BITS`, into a big-endian bit stream
/// of `PACKED = palette_packed_bytes(N, BITS)` bytes, the trailing bits 0 (C++
/// `packPaletteIndices`). A wrong `PACKED` or a width outside `1..=7` does
/// not compile.
///
/// ```
/// use tinymind::int8::pack_palette_indices;
///
/// assert_eq!(pack_palette_indices::<3, 3, 2>(&[5, 2, 7]), [0b1010_1011, 0b1000_0000]);
/// ```
pub fn pack_palette_indices<const BITS: usize, const N: usize, const PACKED: usize>(
    indices: &[u8; N],
) -> [u8; PACKED] {
    const {
        assert!(
            BITS >= 1 && BITS <= 7,
            "palette indices are 1 to 7 bits wide"
        );
        assert!(
            PACKED == palette_packed_bytes(N, BITS),
            "PACKED must be palette_packed_bytes(N, BITS)"
        );
    };
    let mut packed = [0u8; PACKED];
    for (k, &value) in indices.iter().enumerate() {
        let value = usize::from(value) & ((1 << BITS) - 1);
        for j in 0..BITS {
            if (value >> (BITS - 1 - j)) & 1 != 0 {
                let bit = k * BITS + j;
                if let Some(byte) = packed.get_mut(bit / 8) {
                    *byte |= 0x80 >> (bit % 8);
                }
            }
        }
    }
    packed
}

/// A palettized weight tensor: its packed indices and its value tables (C++
/// `PaletteTensor` with the table geometry of a `PaletteWeights` tag).
///
/// `BITS` is the index width (1 to 7) and `PACKED` the packed length, both
/// checked by the layer that uses the tensor.
#[derive(Clone, Copy, Debug)]
pub struct Palette<'a, const BITS: usize, const PACKED: usize> {
    /// The indices, one big-endian bit stream in the tensor's element order.
    pub indices: &'a [u8; PACKED],
    /// The value tables, `table_stride` entries apart: one per output
    /// channel with `per_channel`, else one.
    pub values: &'a [i8],
    /// Entries per table: `2^BITS`, or fewer when every index is below it
    /// (TFLite Micro and the importers write the longest table's length).
    pub table_stride: usize,
    /// One table per output channel (`true`), or one for the whole tensor.
    pub per_channel: bool,
}

impl<const BITS: usize, const PACKED: usize> Palette<'_, BITS, PACKED> {
    /// The first entry of output channel `channel`'s table. Saturating, so
    /// that a table past the end of `values` stays past it.
    #[inline]
    fn table(&self, channel: usize) -> usize {
        if self.per_channel {
            channel.saturating_mul(self.table_stride)
        } else {
            0
        }
    }

    /// Element `k` of the tensor, in output channel `channel`.
    #[inline]
    fn weight(&self, channel: usize, k: usize) -> i8 {
        let index = self
            .table(channel)
            .saturating_add(index_at(self.indices, BITS, k));
        self.values.get(index).copied().unwrap_or(0)
    }

    /// The indices from element `first` on, one at a time.
    fn reader(&self, first: usize) -> BitReader<'_, BITS> {
        let bit = first.wrapping_mul(BITS);
        let mut bytes = self.indices.get(bit / 8..).unwrap_or(&[]).iter();
        let skip = (bit % 8) as u32;
        let (acc, have) = if skip != 0 {
            (
                u32::from(bytes.next().copied().unwrap_or(0)) & (0xFF >> skip),
                8 - skip,
            )
        } else {
            (0, 0)
        };
        BitReader { bytes, acc, have }
    }

    /// Decode `out.len()` consecutive elements from `first` on, all in output
    /// channel `channel` ([`decode_run`]).
    #[inline]
    fn decode(&self, channel: usize, first: usize, out: &mut [i8]) {
        decode_run::<BITS>(self.indices, self.values, self.table(channel), first, out);
    }
}

/// Decode `out.len()` consecutive elements of a palettized tensor from
/// element `first` on, through the table that starts at `values[table]`.
/// Never inlined, and generic over `BITS` only (not the layer's sizes): one
/// copy per index width, called once per filter or row; inlined, it was
/// unrolled into every layer.
///
/// The table is copied first into 128 entries (indices are below `2^BITS`,
/// at most 128), each read as `Palette::weight` reads it (past the end of
/// `values`, 0), so the lookups need no bounds checks. From the first element
/// whose index starts a byte on, eight indices take exactly `BITS` bytes,
/// decoded with constant shifts.
#[inline(never)]
fn decode_run<const BITS: usize>(
    indices: &[u8],
    values: &[i8],
    table: usize,
    first: usize,
    out: &mut [i8],
) {
    let mut lut = [0i8; 128];
    let source = values.get(table..).unwrap_or(&[]);
    for (v, &value) in lut.iter_mut().take(1 << BITS).zip(source) {
        *v = value;
    }
    let mask = (1usize << BITS) - 1;
    // Element k's index starts a byte when k * BITS is a multiple of 8,
    // which every multiple of 8 is.
    let head = (8 - first % 8) % 8;
    let (head_out, rest) = out.split_at_mut(head.min(out.len()));
    for (j, w) in head_out.iter_mut().enumerate() {
        *w = lut[index_at(indices, BITS, first.wrapping_add(j)) & 127];
    }
    let start = first.wrapping_add(head);
    let tail = start.wrapping_add(rest.len() / 8 * 8);
    let mut byte = (start / 8).wrapping_mul(BITS);
    let mut groups = rest.chunks_exact_mut(8);
    for group in &mut groups {
        let mut word = 0u64;
        for b in 0..BITS {
            let next = indices.get(byte.wrapping_add(b)).copied().unwrap_or(0);
            word = (word << 8) | u64::from(next);
        }
        for (i, w) in group.iter_mut().enumerate() {
            let index = (word >> ((7 - i) * BITS)) as usize & mask;
            *w = lut[index & 127];
        }
        byte = byte.wrapping_add(BITS);
    }
    for (j, w) in groups.into_remainder().iter_mut().enumerate() {
        *w = lut[index_at(indices, BITS, tail.wrapping_add(j)) & 127];
    }
}

/// Sequential reader of a big-endian stream of `BITS`-wide indices (C++
/// `palette_detail::BitReader`); it loads a byte only when the next index
/// needs one.
struct BitReader<'p, const BITS: usize> {
    bytes: core::slice::Iter<'p, u8>,
    acc: u32,
    have: u32,
}

impl<const BITS: usize> BitReader<'_, BITS> {
    #[inline]
    fn next(&mut self) -> usize {
        let bits = BITS as u32;
        if self.have < bits {
            self.acc = (self.acc << 8) | u32::from(self.bytes.next().copied().unwrap_or(0));
            self.have += 8;
        }
        self.have -= bits;
        let index = self.acc >> self.have;
        self.acc &= (1 << self.have) - 1;
        index as usize
    }
}

/// The compile-time checks every palettized layer makes on its tensor of `n`
/// weights.
const fn palette_fits(bits: usize, n: usize, packed: usize) -> bool {
    bits >= 1 && bits <= 7 && packed == palette_packed_bytes(n, bits)
}

/// Dense layer over palettized weights, one [`Requantizer`] per output (C++
/// `QDensePalettized`):
///
/// ```text
/// out[o] = requantizers[o].apply(bias[o] + sum_i (x[i] - zp) * w[o][i])
/// ```
///
/// `weights` holds the `[OUT][IN]` matrix, `PACKED = palette_packed_bytes(IN *
/// OUT, BITS)` bytes of indices, with one table per row when
/// `per_channel`. The result equals
/// [`QDensePerChannel`](super::QDensePerChannel) over the decoded weights.
/// Up to [`PALETTE_DECODE_MAX_WEIGHTS`] inputs each row is decoded onto the
/// stack and summed as the int8 layer does; wider rows are decoded as they
/// are summed, with no buffer.
///
/// ```
/// use tinymind::int8::{pack_palette_indices, Palette, QDensePalettized, Requantizer};
///
/// const RQ: Requantizer = Requantizer { multiplier: 1 << 30, shift: -1, zero_point: 0, qmin: -128, qmax: 127 };
/// // Two rows over three inputs, 2-bit indices into a table per row:
/// // row 0 [10, -3, 10] from table [10, -3, 0, 0], row 1 [1, 1, 2] from [1, 2, 0, 0].
/// static INDICES: [u8; 2] = [0b0001_0000, 0b0001_0000]; // 00 01 00 | 00 00 01, then 0000
/// assert_eq!(INDICES, pack_palette_indices::<2, 6, 2>(&[0, 1, 0, 0, 0, 1]));
/// static TABLES: [i8; 8] = [10, -3, 0, 0, 1, 2, 0, 0];
/// let dense: QDensePalettized<'_, 3, 2, 2, 2> = QDensePalettized {
///     weights: Palette { indices: &INDICES, values: &TABLES, table_stride: 4, per_channel: true },
///     biases: None,
///     input_zero_point: 0,
///     requantizers: &[RQ; 2],
/// };
/// // [10 - 6 + 30, 1 + 2 + 6] = [34, 9].
/// let mut output = [0; 2];
/// dense.forward(&[1, 2, 3], &mut output);
/// assert_eq!(output, [34, 9]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QDensePalettized<
    'a,
    const IN: usize,
    const OUT: usize,
    const BITS: usize,
    const PACKED: usize,
> {
    /// The `[OUT][IN]` weights, palettized.
    pub weights: Palette<'a, BITS, PACKED>,
    /// One `i32` bias per output, or `None`.
    pub biases: Option<&'a [i32; OUT]>,
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// `requantizers[o]` rescales output `o`.
    pub requantizers: &'a [Requantizer; OUT],
}

impl<const IN: usize, const OUT: usize, const BITS: usize, const PACKED: usize>
    QDensePalettized<'_, IN, OUT, BITS, PACKED>
{
    /// One forward pass.
    pub fn forward(&self, input: &[i8; IN], output: &mut [i8; OUT]) {
        const {
            assert!(IN > 0 && OUT > 0, "at least one input and one output");
            assert!(
                weight_sum_fits(&[IN]),
                "too many inputs: the i32 sum could overflow (at most 65,793)"
            );
            assert!(
                palette_fits(BITS, IN * OUT, PACKED),
                "BITS must be 1 to 7 and PACKED palette_packed_bytes(IN * OUT, BITS)"
            );
        };
        if IN <= PALETTE_DECODE_MAX_WEIGHTS {
            self.forward_decoded(input, output);
        } else {
            self.forward_indexed(input, output);
        }
    }

    /// Decodes each row onto the stack and sums it as [`QDensePerChannel`]
    /// does (the C++ decodes rows in chunks of up to
    /// `TINYMIND_PALETTE_DECODE_MAX_BYTES`; the sums are the same).
    #[inline(never)]
    fn forward_decoded(&self, input: &[i8; IN], output: &mut [i8; OUT]) {
        let mut row = [0i8; IN];
        for (o, (y, rq)) in output.iter_mut().zip(self.requantizers).enumerate() {
            self.weights.decode(o, o.wrapping_mul(IN), &mut row);
            let bias = self.biases.and_then(|b| b.get(o)).copied().unwrap_or(0);
            *y = rq.apply(bias.saturating_add(dot_with_zero_point(
                input,
                &row,
                self.input_zero_point,
            )));
        }
    }

    /// Decodes each row as it is summed: no buffer.
    fn forward_indexed(&self, input: &[i8; IN], output: &mut [i8; OUT]) {
        let zp = i32::from(self.input_zero_point);
        for (o, (y, rq)) in output.iter_mut().zip(self.requantizers).enumerate() {
            let table = self
                .weights
                .values
                .get(self.weights.table(o)..)
                .unwrap_or(&[]);
            let mut reader = self.weights.reader(o * IN);
            let bias = self.biases.and_then(|b| b.get(o)).copied().unwrap_or(0);
            let mut acc = 0i32;
            for &x in input {
                let w = i32::from(table.get(reader.next()).copied().unwrap_or(0));
                acc = acc.wrapping_add((i32::from(x) - zp) * w);
            }
            *y = rq.apply(bias.saturating_add(acc));
        }
    }
}

/// 2D convolution over palettized weights, one [`Requantizer`] per filter,
/// NHWC (C++ `QConv2DPalettized`): [`QConv2DPerChannel`]'s parameters and
/// results, with the OHWI weight tensor `[F][KH][KW][C]` palettized,
/// `PACKED = palette_packed_bytes(F * KH * KW * C, BITS)` bytes of indices,
/// one table per filter when `per_channel`.
///
/// A layer of up to [`PALETTE_DECODE_MAX_WEIGHTS`] weights decodes them onto
/// the stack and runs [`QConv2DPerChannel`] over the copy; a larger one
/// computes from the indices, tap by tap.
#[derive(Clone, Copy, Debug)]
pub struct QConv2DPalettized<
    'a,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const BITS: usize,
    const PACKED: usize,
    const SH: usize = 1,
    const SW: usize = 1,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
> {
    /// The `[F][KH][KW][C]` weights, palettized.
    pub weights: Palette<'a, BITS, PACKED>,
    /// One `i32` bias per filter, or `None`.
    pub biases: Option<&'a [i32; F]>,
    /// The input tensor's zero point (also the padding's value).
    pub input_zero_point: i8,
    /// `requantizers[f]` rescales filter `f`.
    pub requantizers: &'a [Requantizer; F],
}

impl<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const BITS: usize,
    const PACKED: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> QConv2DPalettized<'_, C, KH, KW, F, BITS, PACKED, SH, SW, PT, PB, PL, PR>
{
    /// Whether the weights are decoded onto the stack ([`QConv2DPalettized`]).
    pub const DECODES_WEIGHTS: bool = F * KH * KW * C <= PALETTE_DECODE_MAX_WEIGHTS;

    /// One forward pass: `input` is `[H][W][C]`, `output` `[OH][OW][F]`, with
    /// `OH = (H + PT + PB - KH) / SH + 1` and likewise `OW`, or the call does
    /// not compile.
    pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0
                    && F > 0
                    && window_fits(H, KH, SH, PT, PB, OH)
                    && window_fits(W, KW, SW, PL, PR, OW),
                "QConv2DPalettized: the output size does not match the input, kernel, strides and padding, or the layer is invalid"
            );
            assert!(
                weight_sum_fits(&[KH, KW, C]),
                "QConv2DPalettized: too many weights per filter, the i32 sum could overflow (at most 65,793)"
            );
            assert!(
                palette_fits(BITS, F * KH * KW * C, PACKED),
                "BITS must be 1 to 7 and PACKED palette_packed_bytes(F * KH * KW * C, BITS)"
            );
        };
        if Self::DECODES_WEIGHTS {
            self.forward_decoded(input, output);
        } else {
            self.forward_indexed(input, output);
        }
    }

    /// Decodes the weights onto the stack and runs the int8 layer.
    #[inline(never)]
    fn forward_decoded<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; OW]; OH],
    ) {
        let mut weights = [[[[0i8; C]; KW]; KH]; F];
        for (f, filter) in weights.iter_mut().enumerate() {
            let flat = filter.as_flattened_mut().as_flattened_mut();
            self.weights.decode(f, f * KH * KW * C, flat);
        }
        let layer: QConv2DPerChannel<'_, C, KH, KW, F, SH, SW, PT, PB, PL, PR> =
            QConv2DPerChannel {
                weights: &weights,
                biases: self.biases,
                input_zero_point: self.input_zero_point,
                requantizers: self.requantizers,
            };
        layer.forward(input, output);
    }

    /// Computes from the indices, tap by tap.
    fn forward_indexed<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; F]; OW]; OH],
    ) {
        let zp = i32::from(self.input_zero_point);
        for (oh, row) in output.iter_mut().enumerate() {
            for (ow, pixel) in row.iter_mut().enumerate() {
                for (f, (y, rq)) in pixel.iter_mut().zip(self.requantizers).enumerate() {
                    let bias = self.biases.and_then(|b| b.get(f)).copied().unwrap_or(0);
                    let mut acc = 0i32;
                    let mut k = f * KH * KW * C;
                    for kh in 0..KH {
                        for kw in 0..KW {
                            // Padding holds the zero point: no contribution.
                            if let Some(x) = tap(input, oh * SH + kh, ow * SW + kw, PT, PL) {
                                for (i, &v) in x.iter().enumerate() {
                                    let w = i32::from(self.weights.weight(f, k + i));
                                    acc = acc.wrapping_add((i32::from(v) - zp) * w);
                                }
                            }
                            k += C;
                        }
                    }
                    *y = rq.apply(bias.saturating_add(acc));
                }
            }
        }
    }
}

/// Depthwise 2D convolution over palettized weights (C++
/// `QDepthwiseConv2DPalettized`): [`QDepthwiseConv2D`]'s parameters and
/// results, with the `[C][KH][KW]` weight tensor palettized, `PACKED =
/// palette_packed_bytes(C * KH * KW, BITS)` bytes of indices, one table per
/// channel when `per_channel`.
///
/// A layer of up to [`PALETTE_DECODE_MAX_WEIGHTS`] weights decodes them onto
/// the stack and runs [`QDepthwiseConv2D`]; a larger one computes from the
/// indices, tap by tap.
#[derive(Clone, Copy, Debug)]
pub struct QDepthwiseConv2DPalettized<
    'a,
    const C: usize,
    const KH: usize,
    const KW: usize,
    const BITS: usize,
    const PACKED: usize,
    const SH: usize = 1,
    const SW: usize = 1,
    const PT: usize = 0,
    const PB: usize = 0,
    const PL: usize = 0,
    const PR: usize = 0,
> {
    /// The `[C][KH][KW]` weights, palettized.
    pub weights: Palette<'a, BITS, PACKED>,
    /// One `i32` bias per channel, or `None`.
    pub biases: Option<&'a [i32; C]>,
    /// The input tensor's zero point (also the padding's value).
    pub input_zero_point: i8,
    /// `requantizers[c]` rescales channel `c`.
    pub requantizers: &'a [Requantizer; C],
}

impl<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const BITS: usize,
    const PACKED: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
> QDepthwiseConv2DPalettized<'_, C, KH, KW, BITS, PACKED, SH, SW, PT, PB, PL, PR>
{
    /// Whether the weights are decoded onto the stack
    /// ([`QDepthwiseConv2DPalettized`]).
    pub const DECODES_WEIGHTS: bool = C * KH * KW <= PALETTE_DECODE_MAX_WEIGHTS;

    /// One forward pass: `input` is `[H][W][C]`, `output` `[OH][OW][C]`, with
    /// `OH = (H + PT + PB - KH) / SH + 1` and likewise `OW`, or the call does
    /// not compile.
    pub fn forward<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
    ) {
        const {
            assert!(
                C > 0 && window_fits(H, KH, SH, PT, PB, OH) && window_fits(W, KW, SW, PL, PR, OW),
                "QDepthwiseConv2DPalettized: the output size does not match the input, kernel, strides and padding, or the layer is invalid"
            );
            assert!(
                weight_sum_fits(&[KH, KW]),
                "QDepthwiseConv2DPalettized: too many weights per channel, the i32 sum could overflow (at most 65,793)"
            );
            assert!(
                palette_fits(BITS, C * KH * KW, PACKED),
                "BITS must be 1 to 7 and PACKED palette_packed_bytes(C * KH * KW, BITS)"
            );
        };
        if Self::DECODES_WEIGHTS {
            self.forward_decoded(input, output);
        } else {
            self.forward_indexed(input, output);
        }
    }

    /// Decodes the weights onto the stack and runs the int8 layer.
    #[inline(never)]
    fn forward_decoded<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
    ) {
        let mut weights = [[[0i8; KW]; KH]; C];
        for (c, taps) in weights.iter_mut().enumerate() {
            self.weights.decode(c, c * KH * KW, taps.as_flattened_mut());
        }
        let layer: QDepthwiseConv2D<'_, C, KH, KW, SH, SW, PT, PB, PL, PR> = QDepthwiseConv2D {
            weights: &weights,
            biases: self.biases,
            input_zero_point: self.input_zero_point,
            requantizers: self.requantizers,
        };
        layer.forward(input, output);
    }

    /// Computes from the indices, tap by tap.
    fn forward_indexed<const H: usize, const W: usize, const OH: usize, const OW: usize>(
        &self,
        input: &[[[i8; C]; W]; H],
        output: &mut [[[i8; C]; OW]; OH],
    ) {
        let zp = i32::from(self.input_zero_point);
        for (oh, row) in output.iter_mut().enumerate() {
            for (ow, pixel) in row.iter_mut().enumerate() {
                for (c, (y, rq)) in pixel.iter_mut().zip(self.requantizers).enumerate() {
                    let bias = self.biases.and_then(|b| b.get(c)).copied().unwrap_or(0);
                    let mut acc = 0i32;
                    for kh in 0..KH {
                        for kw in 0..KW {
                            if let Some(x) = tap(input, oh * SH + kh, ow * SW + kw, PT, PL) {
                                let x = x.get(c).copied().map_or(0, i32::from);
                                let w = i32::from(self.weights.weight(c, (c * KH + kh) * KW + kw));
                                acc = acc.wrapping_add((x - zp) * w);
                            }
                        }
                    }
                    *y = rq.apply(bias.saturating_add(acc));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Index `k` one bit at a time from the top of byte 0 (the C++ unit
    /// test's reference).
    fn reference_index(packed: &[u8], bits: usize, k: usize) -> usize {
        (0..bits).fold(0, |index, j| {
            let bit = k * bits + j;
            (index << 1) | usize::from((packed[bit / 8] >> (7 - bit % 8)) & 1)
        })
    }

    struct Lcg(u32);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            self.0 >> 8
        }
    }

    /// A table past the end of `values` reads 0, however large the stride:
    /// the wrapped product gave channel 2 table 0.
    #[test]
    fn table_past_the_end_reads_zero() {
        let palette: Palette<'_, 1, 1> = Palette {
            indices: &[0b0100_0000],
            values: &[3, 4],
            table_stride: 1 << (usize::BITS - 1),
            per_channel: true,
        };
        assert_eq!((palette.weight(0, 0), palette.weight(0, 1)), (3, 4));
        for channel in 1..5 {
            assert_eq!(palette.weight(channel, 0), 0);
            let mut run = [9i8; 2];
            palette.decode(channel, 0, &mut run);
            assert_eq!(run, [0, 0]);
        }
    }

    /// Every width: packing round-trips through the reference reader,
    /// `palette_index`, the random-access lookup and the sequential reader
    /// started at every element.
    #[test]
    fn indices_round_trip_every_width() {
        fn check<const BITS: usize, const PACKED: usize>(rng: &mut Lcg) {
            let indices: [u8; 37] = core::array::from_fn(|_| (rng.next() % (1 << BITS)) as u8);
            let packed = pack_palette_indices::<BITS, 37, PACKED>(&indices);
            let values: [i8; 128] = core::array::from_fn(|i| i as i8);
            let palette: Palette<'_, BITS, PACKED> = Palette {
                indices: &packed,
                values: &values,
                table_stride: 1 << BITS,
                per_channel: false,
            };
            for (k, &want) in indices.iter().enumerate() {
                assert_eq!(
                    reference_index(&packed, BITS, k),
                    usize::from(want),
                    "bits {BITS} k {k}"
                );
                assert_eq!(palette_index(&packed, BITS, k), Some(want));
                assert_eq!(palette.weight(0, k), want as i8);
                let mut rest = [0i8; 37];
                palette.decode(0, k, &mut rest[k..]);
                for (j, &w) in rest[k..].iter().enumerate() {
                    assert_eq!(w, indices[k + j] as i8, "bits {BITS} from {k} at {j}");
                }
            }
            assert_eq!(palette_index(&packed, BITS, 37 * 8 / BITS + 1), None);
            // Trailing bits are 0.
            let used = 37 * BITS;
            if used % 8 != 0 {
                assert_eq!(packed[PACKED - 1] & (0xFF >> (used % 8)), 0);
            }
        }
        let rng = &mut Lcg(11);
        check::<1, 5>(rng);
        check::<2, 10>(rng);
        check::<3, 14>(rng);
        check::<4, 19>(rng);
        check::<5, 24>(rng);
        check::<6, 28>(rng);
        check::<7, 33>(rng);
    }

    #[test]
    fn palette_index_rejects_bad_widths() {
        assert_eq!(palette_index(&[0xFF], 0, 0), None);
        assert_eq!(palette_index(&[0xFF], 8, 0), None);
        assert_eq!(palette_index(&[0xFF], 3, 2), None); // bits 6..9 of an 8-bit stream
    }
}
