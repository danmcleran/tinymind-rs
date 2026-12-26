//! Centroid detection from a per-cell class map, ported from tinymind (C++)
//! v25.0's `cpp/qfomo.hpp`: the decoder of a FOMO model (Edge Impulse's
//! "Faster Objects, More Objects"). Re-exported from [`int8`](super).
//!
//! A FOMO network ends in a softmax over the classes of every cell of a
//! coarse grid, class 0 being the background. An object is a group of
//! touching cells whose best foreground class is the same and scores at
//! least a threshold. [`QFomoDecoder`] reports each group's class, its best
//! score, its size in cells and its centroid, the cell centres weighted by
//! their scores: integer arithmetic, a caller-owned [`QFomoWorkspace`], no
//! recursion and no allocation.
//!
//! Scores are compared as stored: for a softmax output (scale 1/256, zero
//! point -128) a threshold of `t / 256` in probability is the int8 value
//! `t - 128`. A cell's weight in the centroid is its score's distance above
//! -128, so a softmax probability. Centroids are in 1/256 of a cell from the
//! grid's top-left corner: a group that is the single cell `(r, c)` has its
//! centroid at `(256 r + 128, 256 c + 128)`; [`fomo_to_pixels`] turns a
//! coordinate into input pixels.

/// One detection (C++ `QFomoDetection`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QFomoDetection {
    /// Centroid row, in 1/256 of a cell.
    pub y: u16,
    /// Centroid column, in 1/256 of a cell.
    pub x: u16,
    /// Cells in the group.
    pub cells: u16,
    /// The group's class, 1 to `C - 1`.
    pub class_index: u8,
    /// The group's best score, as stored.
    pub score: i8,
}

/// A centroid coordinate (1/256 cell) in input pixels, rounded to nearest,
/// for a grid whose cells are `cell_pixels` input pixels wide, or `u32::MAX`
/// if it is larger (C++ `qFomoToPixels`).
pub const fn fomo_to_pixels(coordinate: u16, cell_pixels: u32) -> u32 {
    // Below 2^48, so nothing wraps in 64 bits.
    let pixels = ((coordinate as u64) * (cell_pixels as u64) + 128) >> 8;
    if pixels > u32::MAX as u64 {
        u32::MAX
    } else {
        pixels as u32
    }
}

/// The work space of [`QFomoDecoder::decode`] for a `GH` x `GW` grid (C++
/// `QFomoDecoder::Workspace`): 3 bytes per cell. Its contents between calls
/// mean nothing.
#[derive(Clone, Debug)]
pub struct QFomoWorkspace<const GH: usize, const GW: usize> {
    cell_class: [[u8; GW]; GH],
    stack: [[u16; GW]; GH],
}

impl<const GH: usize, const GW: usize> QFomoWorkspace<GH, GW> {
    /// A zeroed work space (`const`, so it can be a `static`'s initializer).
    pub const fn new() -> Self {
        QFomoWorkspace {
            cell_class: [[0; GW]; GH],
            stack: [[0; GW]; GH],
        }
    }
}

impl<const GH: usize, const GW: usize> Default for QFomoWorkspace<GH, GW> {
    fn default() -> Self {
        Self::new()
    }
}

/// The FOMO decoder for a `GH` x `GW` grid of `C` class scores per cell
/// (class 0 the background), keeping the `MAX` strongest detections (C++
/// `QFomoDecoder<GridHeight, GridWidth, Classes, MaxDetections>`). A grid
/// side is 1 to 255 cells, `C` 2 to 255 and `MAX` at least 1 (a compile
/// error otherwise).
///
/// ```
/// use tinymind::int8::{QFomoDecoder, QFomoDetection, QFomoWorkspace};
///
/// // A 2 x 3 grid of two classes (background, object): cells (0, 1) and
/// // (0, 2) score 50 and 100 for the object, the rest -128.
/// let mut scores = [[[0i8, -128]; 3]; 2];
/// scores[0][1][1] = 50;
/// scores[0][2][1] = 100;
/// let decoder = QFomoDecoder::<2, 3, 2, 4> { threshold: 0, min_cells: 1, connect_diagonals: false };
/// let mut found = [QFomoDetection::default(); 4];
/// let mut work = QFomoWorkspace::new();
/// let n = decoder.decode(&scores, &mut found, &mut work);
/// assert_eq!(n, 1);
/// // One group of two cells, its centroid between their centres, nearer the
/// // stronger one: row 128, column 128 x (178 x 3 + 228 x 5) / 406 = 528.
/// assert_eq!(found[0], QFomoDetection { y: 128, x: 528, cells: 2, class_index: 1, score: 100 });
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QFomoDecoder<const GH: usize, const GW: usize, const C: usize, const MAX: usize> {
    /// A cell counts when its best foreground score is at least this.
    pub threshold: i8,
    /// Smaller groups are dropped (1 keeps every group).
    pub min_cells: u16,
    /// 8-connected groups instead of 4-connected.
    pub connect_diagonals: bool,
}

impl<const GH: usize, const GW: usize, const C: usize, const MAX: usize>
    QFomoDecoder<GH, GW, C, MAX>
{
    const fn check() {
        assert!(GH > 0 && GW > 0, "QFomoDecoder: empty grid");
        assert!(
            C >= 2 && C <= 255,
            "QFomoDecoder: C counts the background, 2 to 255"
        );
        assert!(MAX > 0, "QFomoDecoder: MAX must be at least 1");
        assert!(
            GH <= 255 && GW <= 255,
            "QFomoDecoder: at most 255 cells a side"
        );
    }

    /// Decode `scores`, the model's int8 output (`GH` x `GW` cells of `C`
    /// scores, NHWC): writes at most `MAX` detections to `detections`,
    /// strongest first (equal scores in the order their groups were found,
    /// raster order of each group's first cell), and returns how many.
    /// Entries past the count are left as they were.
    pub fn decode(
        &self,
        scores: &[[[i8; C]; GW]; GH],
        detections: &mut [QFomoDetection; MAX],
        workspace: &mut QFomoWorkspace<GH, GW>,
    ) -> usize {
        const { Self::check() };
        let scores = scores.as_flattened();
        let cell_class = workspace.cell_class.as_flattened_mut();
        let stack = workspace.stack.as_flattened_mut();

        for (row, class) in scores.iter().zip(cell_class.iter_mut()) {
            let mut best = 1;
            let mut best_score = row.get(1).copied().unwrap_or(i8::MIN);
            for (c, &s) in row.iter().enumerate().skip(2) {
                if s > best_score {
                    best = c;
                    best_score = s;
                }
            }
            *class = if best_score >= self.threshold {
                best as u8
            } else {
                0
            };
        }

        let mut count = 0;
        for seed in 0..GH * GW {
            let class = cell_class.get(seed).copied().unwrap_or(0);
            if class == 0 {
                continue;
            }
            // Every sum fits: a weight is at most 255, 2r + 1 at most 509, and
            // a grid at most 255 x 255 cells, so the largest, 255 x W x H^2,
            // stays below 2^32. They wrap as the C++'s unsigned sums would.
            let mut sum_w: u32 = 0;
            let mut sum_y: u32 = 0;
            let mut sum_x: u32 = 0;
            let mut plain_y: u32 = 0;
            let mut plain_x: u32 = 0;
            let mut cells: u16 = 0;
            let mut best = i8::MIN;
            let mut top = 0;
            if let Some(s) = stack.get_mut(0) {
                *s = seed as u16;
                top = 1;
            }
            if let Some(c) = cell_class.get_mut(seed) {
                *c = 0;
            }
            while top > 0 {
                top -= 1;
                let cell = usize::from(stack.get(top).copied().unwrap_or(0));
                let (r, c) = (cell / GW, cell % GW);
                let score = scores
                    .get(cell)
                    .and_then(|row| row.get(usize::from(class)))
                    .copied()
                    .unwrap_or(i8::MIN);
                let w = (i32::from(score) + 128) as u32;
                let (ry, cx) = ((2 * r + 1) as u32, (2 * c + 1) as u32);
                sum_w = sum_w.wrapping_add(w);
                sum_y = sum_y.wrapping_add(w.wrapping_mul(ry));
                sum_x = sum_x.wrapping_add(w.wrapping_mul(cx));
                plain_y = plain_y.wrapping_add(ry);
                plain_x = plain_x.wrapping_add(cx);
                cells = cells.wrapping_add(1);
                if score > best {
                    best = score;
                }
                for dr in -1isize..=1 {
                    for dc in -1isize..=1 {
                        if (dr == 0 && dc == 0) || (!self.connect_diagonals && dr != 0 && dc != 0) {
                            continue;
                        }
                        let (Some(nr), Some(nc)) =
                            (r.checked_add_signed(dr), c.checked_add_signed(dc))
                        else {
                            continue;
                        };
                        if nr >= GH || nc >= GW {
                            continue;
                        }
                        let next = nr * GW + nc;
                        if cell_class.get(next) == Some(&class) {
                            if let Some(nclass) = cell_class.get_mut(next) {
                                *nclass = 0;
                            }
                            if let Some(s) = stack.get_mut(top) {
                                *s = next as u16;
                                top += 1;
                            }
                        }
                    }
                }
            }
            if cells < self.min_cells {
                continue;
            }
            let (y, x) = if sum_w == 0 {
                (
                    centroid(plain_y, u32::from(cells)),
                    centroid(plain_x, u32::from(cells)),
                )
            } else {
                (centroid(sum_y, sum_w), centroid(sum_x, sum_w))
            };
            let d = QFomoDetection {
                y: y as u16,
                x: x as u16,
                cells,
                class_index: class,
                score: best,
            };
            count = insert(detections, count, d);
        }
        count
    }
}

/// `round(128 x sum / weights)`, the weighted mean of `2 r + 1` in 1/256 cell
/// (C++ `centroid`); 0 for no weight, which the decoder never passes.
fn centroid(sum: u32, weights: u32) -> u32 {
    match core::num::NonZeroU64::new(u64::from(weights)) {
        Some(w) => ((u64::from(sum) * 128 + u64::from(weights / 2)) / w) as u32,
        None => 0,
    }
}

/// Keeps the `MAX` strongest, strongest first; a later group goes after an
/// earlier one of the same score (C++ `insert`). Returns the new count.
fn insert<const MAX: usize>(
    detections: &mut [QFomoDetection; MAX],
    count: usize,
    d: QFomoDetection,
) -> usize {
    let mut at = count;
    while at > 0
        && detections
            .get(at - 1)
            .is_some_and(|prev| prev.score < d.score)
    {
        at -= 1;
    }
    if at >= MAX {
        return count;
    }
    let last = if count < MAX { count } else { MAX - 1 };
    for k in (at + 1..=last).rev() {
        if let Some(prev) = detections.get(k - 1).copied() {
            if let Some(slot) = detections.get_mut(k) {
                *slot = prev;
            }
        }
    }
    if let Some(slot) = detections.get_mut(at) {
        *slot = d;
    }
    if count < MAX { count + 1 } else { count }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_cell_is_centred() {
        let mut scores = [[[0i8, -128, -128]; 4]; 3];
        scores[2][3][2] = 10;
        let decoder = QFomoDecoder::<3, 4, 3, 2> {
            threshold: 10,
            min_cells: 1,
            connect_diagonals: false,
        };
        let mut found = [QFomoDetection::default(); 2];
        let mut work = QFomoWorkspace::new();
        assert_eq!(decoder.decode(&scores, &mut found, &mut work), 1);
        assert_eq!(
            found[0],
            QFomoDetection {
                y: 2 * 256 + 128,
                x: 3 * 256 + 128,
                cells: 1,
                class_index: 2,
                score: 10
            }
        );
        assert_eq!(fomo_to_pixels(found[0].x, 8), 28);
    }
}
