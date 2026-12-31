//! Int8 2D resizing (NHWC), ported from tinymind (C++) `cpp/qresize.hpp`:
//! TFLite's RESIZE_NEAREST_NEIGHBOR and RESIZE_BILINEAR. Neither rescales:
//! the output is on the input's grid, as TFLite's converter writes these
//! operators. Re-exported from [`int8`](super).

use super::SINGLE_ROUNDING;

/// A bilinear sum in Q20 to the nearest integer (C++ `roundBilinearSum`): ties go up with
/// one rounding (`ONCE`), as in TFLite Micro built that way, and away from zero otherwise.
#[inline(always)]
fn round_q20<const ONCE: bool>(sum: i32) -> i32 {
    if ONCE {
        return sum.wrapping_add(1 << 19) >> 20;
    }
    let round = if sum > 0 { 1 << 19 } else { -(1 << 19) };
    sum.wrapping_add(round) / (1 << 20)
}

/// Nearest-neighbour resizing (C++ `QResizeNearest2D`, TFLite
/// RESIZE_NEAREST_NEIGHBOR): output pixel `(y, x)` is input pixel
/// `(rows[y], columns[x])`. The layer holds the two index tables, so any
/// nearest-neighbour mapping can be expressed; TFLite computes its mapping
/// in `f32`, which rounds some scales below the exact quotient, so the
/// importers write TFLite's own indices. Generic over the element type.
///
/// An index past the input leaves its output pixels as they were (the C++
/// reads out of bounds there).
///
/// ```
/// use tinymind::int8::QResizeNearest2D;
///
/// // 1x2 -> 2x4: each pixel doubled along both axes.
/// let layer = QResizeNearest2D { rows: &[0, 0], columns: &[0, 0, 1, 1] };
/// let x = [[[1i8], [2]]];
/// let mut y = [[[0i8; 1]; 4]; 2];
/// layer.forward(&x, &mut y);
/// assert_eq!(y, [[[1], [1], [2], [2]], [[1], [1], [2], [2]]]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QResizeNearest2D<'a, const OH: usize, const OW: usize> {
    /// The input row of each output row.
    pub rows: &'a [u16; OH],
    /// The input column of each output column.
    pub columns: &'a [u16; OW],
}

impl<const OH: usize, const OW: usize> QResizeNearest2D<'_, OH, OW> {
    /// Resize `input` into `output`.
    pub fn forward<T: Copy, const H: usize, const W: usize, const C: usize>(
        &self,
        input: &[[[T; C]; W]; H],
        output: &mut [[[T; C]; OW]; OH],
    ) {
        const {
            assert!(
                H > 0 && W > 0 && C > 0 && OH > 0 && OW > 0,
                "QResizeNearest2D: every dimension must be positive"
            )
        };
        for (out_row, &r) in output.iter_mut().zip(self.rows) {
            let Some(row) = input.get(usize::from(r)) else {
                continue;
            };
            for (pixel, &c) in out_row.iter_mut().zip(self.columns) {
                if let Some(src) = row.get(usize::from(c)) {
                    *pixel = *src;
                }
            }
        }
    }
}

/// One axis's taps (TFLite's `ComputeInterpolationValuesInteger`): the
/// lower and upper input index and the Q10 weight of the upper one.
#[inline(always)]
fn taps(
    value: i32,
    scale10: i32,
    half_pixel_centers: bool,
    input_size: i32,
) -> (usize, usize, i32) {
    let scaled = if half_pixel_centers {
        value
            .wrapping_mul(scale10)
            .wrapping_add(scale10 / 2)
            .wrapping_sub(1 << 9)
    } else {
        value.wrapping_mul(scale10)
    };
    let mut low = scaled / (1 << 10);
    if low < 0 {
        low = 0;
    }
    let mut high = scaled.wrapping_add((1 << 10) - 1) / (1 << 10);
    if high > input_size - 1 {
        high = input_size - 1;
    }
    let weight_high = scaled.wrapping_sub(low.wrapping_mul(1 << 10));
    // TFLite does not clamp the lower tap and, for an output far larger than
    // the input without align_corners, reads past the input; both taps are
    // then the last pixel, whose weights still sum to 1024 (as the C++).
    let low = if low > input_size - 1 {
        input_size - 1
    } else {
        low
    };
    (
        usize::try_from(low).unwrap_or(0),
        usize::try_from(high).unwrap_or(0),
        weight_high,
    )
}

/// TFLite's Q10 scale of an axis, rounded to nearest.
const fn scale10(input: usize, output: usize, align_corners: bool) -> i32 {
    let (num, den) = if align_corners && output > 1 {
        ((1u64 << 10) * (input as u64 - 1), output as u64 - 1)
    } else {
        ((1u64 << 10) * input as u64, output as u64)
    };
    if den == 0 {
        return 0;
    }
    ((num + den / 2) / den) as i32
}

/// Bilinear resizing (C++ `QResizeBilinear2D`, TFLite RESIZE_BILINEAR):
/// TFLite's integer kernel (`ResizeBilinearInteger`), coordinates in Q10,
/// four taps weighted by their Q10 distances and the Q20 sum rounded to
/// nearest, bit for bit. A tie goes away from zero, or up if the program is
/// compiled for one rounding ([`SINGLE_ROUNDING`](super::SINGLE_ROUNDING)).
/// `ALIGN_CORNERS` and `HALF_PIXEL_CENTERS` are
/// TFLite's options; they cannot both be set (a compile error).
///
/// ```
/// use tinymind::int8::QResizeBilinear2D;
///
/// // 1x2 -> 1x3 with align_corners: the middle pixel is the mean.
/// let x = [[[10i8], [20]]];
/// let mut y = [[[0i8; 1]; 3]; 1];
/// QResizeBilinear2D::<true>.forward(&x, &mut y);
/// assert_eq!(y, [[[10], [15], [20]]]);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QResizeBilinear2D<
    const ALIGN_CORNERS: bool = false,
    const HALF_PIXEL_CENTERS: bool = false,
>;

impl<const ALIGN_CORNERS: bool, const HALF_PIXEL_CENTERS: bool>
    QResizeBilinear2D<ALIGN_CORNERS, HALF_PIXEL_CENTERS>
{
    /// Resize `input` into `output`.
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
                H > 0 && W > 0 && C > 0 && OH > 0 && OW > 0,
                "QResizeBilinear2D: every dimension must be positive"
            );
            assert!(
                !(ALIGN_CORNERS && HALF_PIXEL_CENTERS),
                "QResizeBilinear2D: align_corners and half_pixel_centers cannot both be set"
            );
            assert!(
                H <= 65536 && W <= 65536 && OH <= 65536 && OW <= 65536,
                "QResizeBilinear2D: sizes up to 65536"
            );
        };
        let height_scale = const { scale10(H, OH, ALIGN_CORNERS) };
        let width_scale = const { scale10(W, OW, ALIGN_CORNERS) };
        // The sizes fit i32 (checked above).
        let (h, w) = (H as i32, W as i32);
        for (y, out_row) in (0i32..).zip(output.iter_mut()) {
            let (y0, y1, wy1) = taps(y, height_scale, HALF_PIXEL_CENTERS, h);
            let wy0 = (1 << 10) - wy1;
            let (Some(row0), Some(row1)) = (input.get(y0), input.get(y1)) else {
                continue;
            };
            for (x, pixel) in (0i32..).zip(out_row.iter_mut()) {
                let (x0, x1, wx1) = taps(x, width_scale, HALF_PIXEL_CENTERS, w);
                let wx0 = (1 << 10) - wx1;
                let (w00, w10) = (wy0.wrapping_mul(wx0), wy1.wrapping_mul(wx0));
                let (w01, w11) = (wy0.wrapping_mul(wx1), wy1.wrapping_mul(wx1));
                let (Some(p00), Some(p01), Some(p10), Some(p11)) =
                    (row0.get(x0), row0.get(x1), row1.get(x0), row1.get(x1))
                else {
                    continue;
                };
                for ((((o, &a), &b), &c), &d) in
                    pixel.iter_mut().zip(p00).zip(p10).zip(p01).zip(p11)
                {
                    let sum = i32::from(a)
                        .wrapping_mul(w00)
                        .wrapping_add(i32::from(b).wrapping_mul(w10))
                        .wrapping_add(i32::from(c).wrapping_mul(w01))
                        .wrapping_add(i32::from(d).wrapping_mul(w11));
                    *o = round_q20::<SINGLE_ROUNDING>(sum) as i8;
                }
            }
        }
    }
}
