//! Detection post-processing for an SSD-style int8 detector, ported from
//! tinymind (C++) v22.0's `cpp/qdetection.hpp`: box decoding against anchors
//! and non-maximum suppression, the work of TensorFlow Lite's
//! `TFLite_Detection_PostProcess` operator, with TensorFlow Lite Micro's
//! results bit for bit.
//!
//! The detector's two int8 heads are box encodings (`NB` rows of `STRIDE`
//! values whose first four are the center-size encoding `y, x, h, w` of a box
//! relative to its anchor) and class scores (`NB` rows of `NCB` values, a
//! leading background column when `NCB` is one more than `NC`). TFLite Micro
//! dequantizes both and computes in float; [`QDetectionPostProcess`] reads
//! the int8 values and computes what that pipeline computes:
//!
//! - a box is decoded as TFLite Micro decodes it, in `f64` rounded to `f32`:
//!   `ycenter = y / y_scale * anchor_h + anchor_y`, `half_h = 0.5 * exp(h /
//!   h_scale) * anchor_h`, and the same along x, the quotient and the
//!   half-size factor read from 256-entry tables the host builds
//!   (`calibration::build_detection_center_table`,
//!   `calibration::build_detection_half_size_table`), so the device needs no
//!   `exp`;
//! - scores are compared, sorted and suppressed as their int8 values
//!   (dequantizing is strictly increasing): the score threshold is the
//!   smallest int8 score kept (`calibration::detection_score_threshold`);
//! - non-maximum suppression keeps TFLite Micro's order: candidates by score,
//!   ties in anchor order (a stable counting sort), suppressed by an earlier
//!   kept box whose intersection over union exceeds the threshold. The fast
//!   form suppresses over each anchor's best class; the regular form
//!   (`REGULAR`) suppresses each class on its own, at most `DPC` per class,
//!   and keeps the `MAX` best overall, ties in the order found.
//!
//! As in the C++: output slots past the count are zero, the fast form
//! reports one class per detection, and empty boxes are not checked in
//! [`forward`](QDetectionPostProcess::forward) (TFLite Micro would fail the
//! operator): [`boxes_always_valid`](QDetectionPostProcess::boxes_always_valid)
//! checks on the host that no int8 encoding can give one. Rust never fuses a
//! multiply and an add, which the C++ ensures with `volatile`s.
//!
//! The work space is a caller-provided [`QDetectionScratch`]: about 29 bytes
//! per anchor plus 512 (56 KB for SSD MobileNet's 1,917 anchors), so on a
//! device it belongs in a `static` or a long-lived struct, not on a small
//! stack. The C++ sizes the regular form's accumulator `MAX + min(DPC, NB)`;
//! here it holds `MAX`, which gives the same results (an entry pushed past
//! `MAX` is never ranked back in) and needs no arithmetic in a type.

/// A decoded box, corners as TensorFlow Lite reports them (C++
/// `QDetectionBox`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QDetectionBox {
    /// Top.
    pub ymin: f32,
    /// Left.
    pub xmin: f32,
    /// Bottom.
    pub ymax: f32,
    /// Right.
    pub xmax: f32,
}

/// Detections in score order: `count` valid entries, the rest zero (C++
/// `QDetections`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QDetections<const MAX: usize> {
    /// Each detection's box.
    pub boxes: [QDetectionBox; MAX],
    /// Each detection's class (0 is the first class after any background).
    pub classes: [i32; MAX],
    /// Each detection's score, dequantized.
    pub scores: [f32; MAX],
    /// How many of the entries are detections.
    pub count: usize,
}

impl<const MAX: usize> QDetections<MAX> {
    /// No detections.
    pub const fn new() -> Self {
        QDetections {
            boxes: [QDetectionBox {
                ymin: 0.0,
                xmin: 0.0,
                ymax: 0.0,
                xmax: 0.0,
            }; MAX],
            classes: [0; MAX],
            scores: [0.0; MAX],
            count: 0,
        }
    }
}

impl<const MAX: usize> Default for QDetections<MAX> {
    fn default() -> Self {
        Self::new()
    }
}

/// The constants a post-processing step reads, all computed on the host
/// (C++ `QDetectionParams`; the code generators emit them as constants).
#[derive(Clone, Copy, Debug)]
pub struct QDetectionParams<'a, const NB: usize> {
    /// `y / y_scale` for each int8 box value (index: the value + 128).
    pub y_center_table: &'a [f64; 256],
    /// `x / x_scale` for each int8 box value.
    pub x_center_table: &'a [f64; 256],
    /// `0.5 * exp(h / h_scale)` for each int8 box value.
    pub h_half_size_table: &'a [f64; 256],
    /// `0.5 * exp(w / w_scale)` for each int8 box value.
    pub w_half_size_table: &'a [f64; 256],
    /// One `[y, x, h, w]` anchor per box.
    pub anchors: &'a [[f32; 4]; NB],
    /// The class scores' int8 grid: scale.
    pub score_scale: f32,
    /// The class scores' int8 grid: zero point.
    pub score_zero_point: i32,
    /// The smallest int8 score kept (128 keeps none).
    pub score_threshold: i32,
    /// Intersection over union above which a box is suppressed, in (0, 1].
    pub iou_threshold: f32,
}

/// The work space of [`QDetectionPostProcess::forward`] for `NB` anchors and
/// at most `MAX` detections (C++ `QDetectionPostProcess::Scratch`). Its
/// contents between calls mean nothing.
#[derive(Clone, Debug)]
pub struct QDetectionScratch<const NB: usize, const MAX: usize> {
    decoded: [QDetectionBox; NB],
    area: [f32; NB],
    is_decoded: [bool; NB],
    candidates: [u16; NB],
    order: [u16; NB],
    active: [bool; NB],
    best_score: [i8; NB],
    selected: [u16; NB],
    counts: [u16; 256],
    kept_score: [i8; MAX],
    kept_index: [u32; MAX],
}

impl<const NB: usize, const MAX: usize> QDetectionScratch<NB, MAX> {
    /// A zeroed work space (`const`, so it can be a `static`'s initializer).
    pub const fn new() -> Self {
        QDetectionScratch {
            decoded: [QDetectionBox {
                ymin: 0.0,
                xmin: 0.0,
                ymax: 0.0,
                xmax: 0.0,
            }; NB],
            area: [0.0; NB],
            is_decoded: [false; NB],
            candidates: [0; NB],
            order: [0; NB],
            active: [false; NB],
            best_score: [0; NB],
            selected: [0; NB],
            counts: [0; 256],
            kept_score: [0; MAX],
            kept_index: [0; MAX],
        }
    }
}

impl<const NB: usize, const MAX: usize> Default for QDetectionScratch<NB, MAX> {
    fn default() -> Self {
        Self::new()
    }
}

/// A box's area in `f32`, as TFLite Micro's `ComputeIntersectionOverUnion`
/// computes it.
#[inline]
fn area(b: &QDetectionBox) -> f32 {
    (b.ymax - b.ymin) * (b.xmax - b.xmin)
}

/// Intersection over union in `f32`, as TFLite Micro computes it; boxes that
/// do not overlap give 0 without the division (C++ `qDetectionIoU`).
// `!(v > 0.0)` is true for NaN too, as the C++ tests it.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[inline]
fn iou(a: &QDetectionBox, area_a: f32, b: &QDetectionBox, area_b: f32) -> f32 {
    if area_a <= 0.0 || area_b <= 0.0 {
        return 0.0;
    }
    let ymin = if a.ymin > b.ymin { a.ymin } else { b.ymin };
    let ymax = if a.ymax < b.ymax { a.ymax } else { b.ymax };
    let dy = ymax - ymin;
    if !(dy > 0.0) {
        return 0.0;
    }
    let xmin = if a.xmin > b.xmin { a.xmin } else { b.xmin };
    let xmax = if a.xmax < b.xmax { a.xmax } else { b.xmax };
    let dx = xmax - xmin;
    if !(dx > 0.0) {
        return 0.0;
    }
    let intersection = dy * dx;
    intersection / (area_a + area_b - intersection)
}

/// The table entry for an int8 value.
#[inline]
fn entry(table: &[f64; 256], v: i8) -> f64 {
    table
        .get((i32::from(v) + 128) as usize)
        .copied()
        .unwrap_or(0.0)
}

/// SSD post-processing for `NB` anchors (C++ `QDetectionPostProcess<NB, NCB,
/// NC, MAX, REGULAR, DPC, STRIDE>`): `NCB` class scores per anchor of which
/// `NC` are reported (`NCB` is `NC`, or `NC + 1` with a leading background
/// column), at most `MAX` detections, the fast (`REGULAR = false`) or
/// regular form of non-maximum suppression with at most `DPC` per class,
/// `STRIDE` values per box encoding (at least 4). The sizes are checked at
/// compile time: at most 65,535 anchors and 2^31 classes, and in the regular
/// form at most 2^32 class scores (`NB * NCB`).
///
/// ```
/// use tinymind::int8::detection::{QDetectionParams, QDetectionPostProcess, QDetectionScratch, QDetections};
///
/// // Encodings that decode to the anchors themselves: zero offsets, and
/// // half sizes of 0.5 (exp(0) / 2), so each box is its anchor.
/// static CENTER: [f64; 256] = [0.0; 256];
/// static HALF: [f64; 256] = [0.5; 256];
/// static ANCHORS: [[f32; 4]; 2] = [[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]];
/// let post: QDetectionPostProcess<'_, 2, 2, 1, 2, false> = QDetectionPostProcess {
///     params: QDetectionParams {
///         y_center_table: &CENTER, x_center_table: &CENTER,
///         h_half_size_table: &HALF, w_half_size_table: &HALF,
///         anchors: &ANCHORS,
///         score_scale: 1.0 / 256.0, score_zero_point: -128,
///         score_threshold: -51, // 0.3
///         iou_threshold: 0.5,
///     },
/// };
/// // Class scores [background, class 0]: the second anchor is below 0.3.
/// let scores = [[0i8, 100], [0, -100]];
/// let mut out = QDetections::new();
/// let mut scratch = QDetectionScratch::new();
/// post.forward(&[[0i8; 4]; 2], &scores, &mut out, &mut scratch);
/// assert_eq!(out.count, 1);
/// assert_eq!((out.boxes[0].ymin, out.boxes[0].ymax), (0.4, 0.6));
/// assert_eq!(out.scores[0], 228.0 / 256.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QDetectionPostProcess<
    'a,
    const NB: usize,
    const NCB: usize,
    const NC: usize,
    const MAX: usize,
    const REGULAR: bool,
    const DPC: usize = 100,
    const STRIDE: usize = 4,
> {
    /// The host-built constants.
    pub params: QDetectionParams<'a, NB>,
}

impl<
    const NB: usize,
    const NCB: usize,
    const NC: usize,
    const MAX: usize,
    const REGULAR: bool,
    const DPC: usize,
    const STRIDE: usize,
> QDetectionPostProcess<'_, NB, NCB, NC, MAX, REGULAR, DPC, STRIDE>
{
    /// Columns before the reported classes: 1 with a background column.
    const LABEL_OFFSET: usize = NCB.wrapping_sub(NC);
    /// Detections kept per class in the regular form.
    const SELECTED_PER_CLASS: usize = if DPC < NB { DPC } else { NB };

    const fn check() {
        assert!(
            NB > 0 && NB <= 65535,
            "1 to 65535 anchors (indices are 16-bit)"
        );
        assert!(
            NC > 0 && NC as u64 <= 1 << 31,
            "1 to 2^31 classes (indices are 32-bit)"
        );
        assert!(
            NCB >= NC && NCB - NC <= 1,
            "the class scores hold the classes and at most one background column"
        );
        // Divided, because the product itself could wrap.
        assert!(
            !REGULAR || NCB as u64 <= (1 << 32) / NB as u64,
            "the regular form takes at most 2^32 class scores (indices are 32-bit)"
        );
        assert!(MAX > 0, "at least one detection");
        assert!(DPC > 0, "at least one detection per class");
        assert!(STRIDE >= 4, "a box encoding holds y, x, h and w");
    }

    /// Decode, suppress and report: `box_encodings` holds one row of
    /// `STRIDE` int8 values per anchor, `class_scores` one row of `NCB`;
    /// `out` receives at most `MAX` detections in score order.
    pub fn forward(
        &self,
        box_encodings: &[[i8; STRIDE]; NB],
        class_scores: &[[i8; NCB]; NB],
        out: &mut QDetections<MAX>,
        scratch: &mut QDetectionScratch<NB, MAX>,
    ) {
        const { Self::check() };
        scratch.is_decoded = [false; NB];
        let count = if REGULAR {
            self.select_regular(box_encodings, class_scores, out, scratch)
        } else {
            self.select_fast(box_encodings, class_scores, out, scratch)
        };
        for k in count..MAX {
            if let (Some(b), Some(c), Some(s)) = (
                out.boxes.get_mut(k),
                out.classes.get_mut(k),
                out.scores.get_mut(k),
            ) {
                *b = QDetectionBox::default();
                *c = 0;
                *s = 0.0;
            }
        }
        out.count = count;
    }

    /// The box TFLite Micro decodes for `anchor` (C++ `decode`): a zero box
    /// for an anchor past `NB`.
    pub fn decode(&self, box_encodings: &[[i8; STRIDE]; NB], anchor: usize) -> QDetectionBox {
        const { Self::check() };
        let (Some(e), Some(a)) = (box_encodings.get(anchor), self.params.anchors.get(anchor))
        else {
            return QDetectionBox::default();
        };
        let p = &self.params;
        let [ey, ex, eh, ew, ..] = e[..] else {
            return QDetectionBox::default();
        };
        let y_offset = entry(p.y_center_table, ey) * f64::from(a[2]);
        let x_offset = entry(p.x_center_table, ex) * f64::from(a[3]);
        let ycenter = (y_offset + f64::from(a[0])) as f32;
        let xcenter = (x_offset + f64::from(a[1])) as f32;
        let half_h = (entry(p.h_half_size_table, eh) * f64::from(a[2])) as f32;
        let half_w = (entry(p.w_half_size_table, ew) * f64::from(a[3])) as f32;
        QDetectionBox {
            ymin: ycenter - half_h,
            xmin: xcenter - half_w,
            ymax: ycenter + half_h,
            xmax: xcenter + half_w,
        }
    }

    /// An int8 score dequantized: `score_scale * (score - score_zero_point)`.
    ///
    /// The subtraction is held at the ends of `i32`, which only a zero point
    /// near them (outside the C++ contract) can reach.
    pub fn dequantize_score(&self, score: i8) -> f32 {
        // A zero point near the `i32` rails overflows in the C++ (undefined
        // there). The importers write int8 ones.
        self.params.score_scale
            * i32::from(score).saturating_sub(self.params.score_zero_point) as f32
    }

    /// The decoded box of `anchor`, decoded on first use, and its area.
    ///
    /// Always inlined, with the decode itself kept out of line: the
    /// non-maximum suppression asks for every candidate's box once per kept
    /// box, nearly always an anchor already decoded, so the check must cost
    /// a load and a branch, not a call returning the box through memory.
    /// Left to LLVM, whether this was inlined depended on the caller and
    /// moved the fast form by about a fifth on a Cortex-M4F.
    #[inline(always)]
    fn decoded(
        &self,
        box_encodings: &[[i8; STRIDE]; NB],
        anchor: usize,
        scratch: &mut QDetectionScratch<NB, MAX>,
    ) -> (QDetectionBox, f32) {
        match (
            scratch.is_decoded.get_mut(anchor),
            scratch.decoded.get_mut(anchor),
            scratch.area.get_mut(anchor),
        ) {
            (Some(done), Some(b), Some(ar)) => {
                if !*done {
                    self.decode_into(box_encodings, anchor, b, ar);
                    *done = true;
                }
                (*b, *ar)
            }
            _ => (QDetectionBox::default(), 0.0),
        }
    }

    /// Decode `anchor` into `b` and its area into `ar` (the first use).
    #[inline(never)]
    fn decode_into(
        &self,
        box_encodings: &[[i8; STRIDE]; NB],
        anchor: usize,
        b: &mut QDetectionBox,
        ar: &mut f32,
    ) {
        *b = self.decode(box_encodings, anchor);
        *ar = area(b);
    }

    /// TFLite Micro's `NonMaxSuppressionSingleClassHelper` over `score(i)`
    /// for each anchor, at most `max_detections` kept, into
    /// `scratch.selected`; returns how many were kept.
    fn suppress(
        &self,
        box_encodings: &[[i8; STRIDE]; NB],
        score: impl Fn(&QDetectionScratch<NB, MAX>, usize) -> i8,
        max_detections: usize,
        scratch: &mut QDetectionScratch<NB, MAX>,
    ) -> usize {
        let threshold = self.params.score_threshold;
        let mut num_candidates = 0;
        for i in 0..NB {
            if i32::from(score(scratch, i)) >= threshold {
                if let Some(slot) = scratch.candidates.get_mut(num_candidates) {
                    *slot = i as u16;
                }
                num_candidates += 1;
            }
        }
        // Stable counting sort, highest score first.
        scratch.counts = [0; 256];
        for k in 0..num_candidates {
            let anchor = usize::from(scratch.candidates.get(k).copied().unwrap_or(0));
            let slot = (i32::from(score(scratch, anchor)) + 128) as usize;
            if let Some(c) = scratch.counts.get_mut(slot) {
                *c = c.wrapping_add(1);
            }
        }
        let mut start = 0u16;
        for c in scratch.counts.iter_mut().rev() {
            let n = *c;
            *c = start;
            start = start.wrapping_add(n);
        }
        for k in 0..num_candidates {
            let anchor = scratch.candidates.get(k).copied().unwrap_or(0);
            let slot = (i32::from(score(scratch, usize::from(anchor))) + 128) as usize;
            if let Some(c) = scratch.counts.get_mut(slot) {
                let at = usize::from(*c);
                *c = c.wrapping_add(1);
                if let Some(o) = scratch.order.get_mut(at) {
                    *o = anchor;
                }
            }
        }

        let output_size = num_candidates.min(max_detections);
        let mut num_selected = 0;
        let mut num_active = num_candidates;
        for a in scratch.active.iter_mut().take(num_candidates) {
            *a = true;
        }
        let iou_threshold = self.params.iou_threshold;
        for i in 0..num_candidates {
            if num_active == 0 || num_selected >= output_size {
                break;
            }
            if !scratch.active.get(i).copied().unwrap_or(false) {
                continue;
            }
            let kept = scratch.order.get(i).copied().unwrap_or(0);
            if let Some(s) = scratch.selected.get_mut(num_selected) {
                *s = kept;
            }
            num_selected += 1;
            if let Some(a) = scratch.active.get_mut(i) {
                *a = false;
            }
            num_active -= 1;
            let (kept_box, kept_area) = self.decoded(box_encodings, usize::from(kept), scratch);
            for j in i + 1..num_candidates {
                if scratch.active.get(j).copied().unwrap_or(false) {
                    let candidate = usize::from(scratch.order.get(j).copied().unwrap_or(0));
                    let (other, other_area) = self.decoded(box_encodings, candidate, scratch);
                    if iou(&kept_box, kept_area, &other, other_area) > iou_threshold {
                        if let Some(a) = scratch.active.get_mut(j) {
                            *a = false;
                        }
                        num_active -= 1;
                    }
                }
            }
        }
        num_selected
    }

    /// The fast form: each anchor's best class score, suppressed over all
    /// classes at once.
    fn select_fast(
        &self,
        box_encodings: &[[i8; STRIDE]; NB],
        class_scores: &[[i8; NCB]; NB],
        out: &mut QDetections<MAX>,
        scratch: &mut QDetectionScratch<NB, MAX>,
    ) -> usize {
        for (best, row) in scratch.best_score.iter_mut().zip(class_scores) {
            // The largest score, over four running maxima so that the
            // comparisons do not wait on each other (as the C++).
            let classes = row.get(Self::LABEL_OFFSET..).unwrap_or(&[]);
            let first = classes.first().copied().unwrap_or(0);
            let mut m = [first; 4];
            let mut quads = classes.chunks_exact(4);
            for q in &mut quads {
                if let [a, b, c, d] = *q {
                    m[0] = m[0].max(a);
                    m[1] = m[1].max(b);
                    m[2] = m[2].max(c);
                    m[3] = m[3].max(d);
                }
            }
            for &v in quads.remainder() {
                m[0] = m[0].max(v);
            }
            *best = m[0].max(m[1]).max(m[2].max(m[3]));
        }
        let num_selected = self.suppress(
            box_encodings,
            |s, i| s.best_score.get(i).copied().unwrap_or(0),
            MAX,
            scratch,
        );
        for k in 0..num_selected {
            let anchor = usize::from(scratch.selected.get(k).copied().unwrap_or(0));
            let classes = class_scores
                .get(anchor)
                .and_then(|row| row.get(Self::LABEL_OFFSET..))
                .unwrap_or(&[]);
            // The first of the highest scores.
            let mut best_class = 0;
            for (c, &v) in classes.iter().enumerate().skip(1) {
                if classes.get(best_class).is_some_and(|&b| v > b) {
                    best_class = c;
                }
            }
            let best = classes.get(best_class).copied().unwrap_or(0);
            let (b, _) = self.decoded(box_encodings, anchor, scratch);
            if let (Some(ob), Some(oc), Some(os)) = (
                out.boxes.get_mut(k),
                out.classes.get_mut(k),
                out.scores.get_mut(k),
            ) {
                *ob = b;
                *oc = best_class as i32;
                *os = self.dequantize_score(best);
            }
        }
        num_selected
    }

    /// The regular form: each class suppressed on its own, then the best
    /// `MAX` over all classes, ties in the order found.
    fn select_regular(
        &self,
        box_encodings: &[[i8; STRIDE]; NB],
        class_scores: &[[i8; NCB]; NB],
        out: &mut QDetections<MAX>,
        scratch: &mut QDetectionScratch<NB, MAX>,
    ) -> usize {
        let score_of = |anchor: usize, column: usize| {
            class_scores
                .get(anchor)
                .and_then(|row| row.get(column))
                .copied()
                .unwrap_or(0)
        };
        let mut num_kept = 0;
        for c in 0..NC {
            let column = c + Self::LABEL_OFFSET;
            let num_selected = self.suppress(
                box_encodings,
                |_, i| score_of(i, column),
                Self::SELECTED_PER_CLASS,
                scratch,
            );
            // Insert each after any equal score: TFLite Micro's partial sort
            // ranks ties by position, earlier classes first. An entry pushed
            // past MAX would be dropped at the end of the class anyway.
            let mut end = num_kept;
            for k in 0..num_selected {
                let anchor = usize::from(scratch.selected.get(k).copied().unwrap_or(0));
                let score = score_of(anchor, column);
                let index = (anchor * NCB + column) as u32;
                let mut pos = end;
                while pos > 0 && scratch.kept_score.get(pos - 1).is_some_and(|&s| s < score) {
                    // Shift the entry above down one (dropped past MAX).
                    let above = (
                        scratch.kept_score.get(pos - 1).copied(),
                        scratch.kept_index.get(pos - 1).copied(),
                    );
                    if let ((Some(s), Some(i)), Some(ds), Some(di)) = (
                        above,
                        scratch.kept_score.get_mut(pos),
                        scratch.kept_index.get_mut(pos),
                    ) {
                        *ds = s;
                        *di = i;
                    }
                    pos -= 1;
                }
                if let (Some(ds), Some(di)) = (
                    scratch.kept_score.get_mut(pos),
                    scratch.kept_index.get_mut(pos),
                ) {
                    *ds = score;
                    *di = index;
                }
                end = (end + 1).min(MAX);
            }
            num_kept = end;
        }
        for k in 0..num_kept {
            let index = scratch.kept_index.get(k).copied().unwrap_or(0) as usize;
            let anchor = index / NCB;
            let column = index - anchor * NCB;
            let score = scratch.kept_score.get(k).copied().unwrap_or(0);
            let (b, _) = self.decoded(box_encodings, anchor, scratch);
            if let (Some(ob), Some(oc), Some(os)) = (
                out.boxes.get_mut(k),
                out.classes.get_mut(k),
                out.scores.get_mut(k),
            ) {
                *ob = b;
                *oc = column.wrapping_sub(Self::LABEL_OFFSET) as i32;
                *os = self.dequantize_score(score);
            }
        }
        num_kept
    }

    /// Whether no int8 box encoding decodes to an empty or non-finite box
    /// for any anchor, and the IoU threshold is in (0, 1] (C++
    /// `qDetectionBoxesAlwaysValid`): then TFLite Micro never fails the
    /// operator and [`forward`](Self::forward) need not check. The tables must
    /// be the ones that [`calibration`](super::calibration) builds: they rise
    /// or, with a negative scale, fall, so only their two ends are read. The
    /// narrowest half size is checked against the `f32` spacing at the largest
    /// center magnitude. An anchor or a table's end that is a NaN or infinite
    /// gives `false`, which may also be conservative. Run it on the host.
    // `!(a > b)` is true for NaN too, as the C++ tests it.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn boxes_always_valid(&self) -> bool {
        let p = &self.params;
        if !(p.iou_threshold > 0.0 && p.iou_threshold <= 1.0) {
            return false;
        }
        for a in p.anchors {
            for axis in 0..2 {
                let (table, centers) = if axis == 0 {
                    (p.h_half_size_table, p.y_center_table)
                } else {
                    (p.w_half_size_table, p.x_center_table)
                };
                let (Some(&size), Some(&center)) = (a.get(2 + axis), a.get(axis)) else {
                    return false;
                };
                let first = (table[0] * f64::from(size)) as f32;
                let last = (table[255] * f64::from(size)) as f32;
                if !first.is_finite() || !last.is_finite() {
                    return false;
                }
                let (narrowest, widest) = if first < last {
                    (first, last)
                } else {
                    (last, first)
                };
                let mut largest = 0.0f32;
                for c in [centers[0], centers[255]] {
                    let c = (c * f64::from(size) + f64::from(center)) as f32;
                    // Tested here, since a NaN fails the comparison below and
                    // would leave `largest` at 0.
                    if !c.is_finite() {
                        return false;
                    }
                    let magnitude = f32::from_bits(c.to_bits() & 0x7FFF_FFFF);
                    if magnitude > largest {
                        largest = magnitude;
                    }
                }
                let spacing = next_up(largest) - largest;
                if !(narrowest > 0.0) || !(narrowest >= spacing) || !(largest + widest).is_finite()
                {
                    return false;
                }
            }
        }
        true
    }
}

/// The next `f32` toward +infinity of a value that is not negative (C++
/// `std::nextafter(x, inf)`; `f32::next_up` needs Rust 1.86).
fn next_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        x
    } else {
        f32::from_bits(x.to_bits() + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `boxes_always_valid` for one anchor, center tables from -1.28 to 1.27
    /// and half-size tables from `first` to `last`.
    fn valid(anchor: [f32; 4], first: f64, last: f64) -> bool {
        let center: [f64; 256] = core::array::from_fn(|k| (k as f64 - 128.0) / 100.0);
        let mut half = [0.5f64; 256];
        half[0] = first;
        half[255] = last;
        let anchors = [anchor];
        QDetectionPostProcess::<1, 1, 1, 1, false> {
            params: QDetectionParams {
                y_center_table: &center,
                x_center_table: &center,
                h_half_size_table: &half,
                w_half_size_table: &half,
                anchors: &anchors,
                score_scale: 1.0 / 256.0,
                score_zero_point: -128,
                score_threshold: -51,
                iou_threshold: 0.5,
            },
        }
        .boxes_always_valid()
    }

    // tinymind #466: a NaN center passed the comparison that finds the largest
    // center magnitude.
    #[test]
    fn an_anchor_that_is_not_finite_is_not_always_valid() {
        let good = [0.5, 0.5, 0.2, 0.2];
        assert!(valid(good, 0.1, 2.0));
        for field in 0..4 {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut anchor = good;
                anchor[field] = value;
                assert!(!valid(anchor, 0.1, 2.0), "field {field} = {value}");
            }
        }
    }

    // tinymind #466: with a negative `h_scale` or `w_scale` the table falls, and
    // its last entry is the narrowest.
    #[test]
    fn a_half_size_table_that_falls_is_checked_at_its_narrow_end() {
        let anchor = [0.5, 0.5, 0.2, 0.2];
        assert!(valid(anchor, 2.0, 0.1));
        assert!(!valid(anchor, 2.0, 0.0));
        assert!(!valid(anchor, 2.0, 1e-9)); // below the f32 spacing at the center
        assert!(!valid(anchor, f64::INFINITY, 0.1));
        assert!(!valid(anchor, 0.1, f64::NAN));
    }

    // Found by the differential fuzzer (ci/fuzz-diff, postprocess): a zero
    // point near the rails overflowed the subtraction, a panic with overflow
    // checks on.
    #[test]
    fn dequantize_score_saturates_at_the_rails() {
        let table = [0.0f64; 256];
        let anchors = [[0.0f32; 4]; 1];
        let mut post = QDetectionPostProcess::<1, 1, 1, 1, false> {
            params: QDetectionParams {
                y_center_table: &table,
                x_center_table: &table,
                h_half_size_table: &table,
                w_half_size_table: &table,
                anchors: &anchors,
                score_scale: 1.0,
                score_zero_point: i32::MAX,
                score_threshold: 0,
                iou_threshold: 0.5,
            },
        };
        assert_eq!(post.dequantize_score(-128), i32::MIN as f32);
        post.params.score_zero_point = i32::MIN;
        assert_eq!(post.dequantize_score(127), i32::MAX as f32);
        post.params.score_zero_point = -128;
        assert_eq!(post.dequantize_score(-128), 0.0);
    }
}
