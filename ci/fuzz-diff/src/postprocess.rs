//! The Rust half of `harness/fuzz_postprocess.cpp`: the same input decoded
//! the same way, through `tinymind::int8::detection`, the FOMO decoder and
//! `tinymind::int8::uncertainty`. The input layout, the contract and the
//! configuration table are described in the C++ file's header; `CONFIGS`
//! below lists the same configurations in the same order.
//!
//! After the part both halves share (whose outputs go into the digest), the
//! Rust half decodes the same bytes again without the C++ contract
//! (`Mode::Wide`): zero points and score thresholds over the whole `i32`
//! range, features anywhere, and the margin and maximum-probability scores
//! of any prefix of the probabilities, the empty one included. The C++
//! overflows there, or loops forever (the cosine drift); the Rust must never
//! panic. The FOMO decoder and the gates have no contract to leave: every
//! value of their inputs is allowed.

use crate::fuzz_harness::Digest;
use crate::reader::{Mode, Reader};
use tinymind::int8::detection::{
    QDetectionParams, QDetectionPostProcess, QDetectionScratch, QDetections,
};
use tinymind::int8::uncertainty::{
    Prediction, QAbstentionGate, QScoreHistogram, QStreamingQuantile, QTemporalUncertainty,
    UncertaintyValue, entropy_q16, log2_q16, margin_uncertainty, max_prob_uncertainty, sigmoid_q16,
};
use tinymind::int8::{QFomoDecoder, QFomoDetection, QFomoWorkspace, fomo_to_pixels};

fn emit_u32(d: &mut Digest, v: u32) {
    d.bytes(&v.to_le_bytes());
}

/// Every NaN as one canonical NaN: which NaN an operation returns is not
/// part of either language's float semantics.
fn emit_f32(d: &mut Digest, f: f32) {
    emit_u32(d, if f.is_nan() { 0x7FC0_0000 } else { f.to_bits() });
}

fn f32_bits(r: &mut Reader) -> f32 {
    f32::from_bits(r.u32())
}

fn f64_bits(r: &mut Reader) -> f64 {
    f64::from_bits(r.u64())
}

/// A zero point or score threshold: an `i16` inside the contract, any `i32`
/// wide.
fn wide_i32(r: &mut Reader, mode: Mode) -> i32 {
    match mode {
        Mode::Contract => i32::from(r.i16()),
        Mode::Wide => r.u32() as i32,
    }
}

fn read_table(r: &mut Reader, table: &mut [f64; 256]) {
    match r.u8() % 3 {
        0 => {
            let scale = f64::from(r.i16()) / 4096.0;
            let offset = f64::from(r.i16()) / 256.0;
            for (k, t) in (0i32..).zip(table.iter_mut()) {
                *t = f64::from(k - 128) * scale + offset;
            }
        }
        1 => {
            let scale = f64::from(r.u16()) / 8192.0;
            for (k, t) in (0i32..).zip(table.iter_mut()) {
                *t = f64::from(k + 1) * scale;
            }
        }
        _ => {
            for t in table.iter_mut() {
                *t = f64_bits(r);
            }
        }
    }
}

type Config = fn(&mut Reader, Mode, &mut Digest);

fn detection<
    const NB: usize,
    const NCB: usize,
    const NC: usize,
    const MAX: usize,
    const REGULAR: bool,
    const DPC: usize,
    const STRIDE: usize,
>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let flags = r.u8();
    let mut tables = Box::new([[0f64; 256]; 4]);
    for table in tables.iter_mut() {
        read_table(r, table);
    }
    for _ in 0..r.u8() % 4 {
        let t = usize::from(r.u8() % 4);
        let index = usize::from(r.u8());
        tables[t][index] = f64_bits(r);
    }
    let mut anchors = Box::new([[0f32; 4]; NB]);
    for v in anchors.as_flattened_mut() {
        *v = f32::from(r.i16()) / 1024.0;
    }
    for _ in 0..r.u8() % 4 {
        let index = usize::from(r.u16()) % (NB * 4);
        anchors.as_flattened_mut()[index] = f32_bits(r);
    }
    let score_scale = if flags & 1 != 0 {
        f32_bits(r)
    } else {
        f32::from(r.i16()) / 4096.0
    };
    let score_zero_point = wide_i32(r, mode);
    let score_threshold = wide_i32(r, mode);
    let iou_threshold = if flags & 2 != 0 {
        f32_bits(r)
    } else {
        f32::from(r.u16()) / 65535.0
    };
    let mut boxes = Box::new([[0i8; STRIDE]; NB]);
    let mut scores = Box::new([[0i8; NCB]; NB]);
    for v in boxes.as_flattened_mut() {
        *v = r.i8();
    }
    for v in scores.as_flattened_mut() {
        *v = r.i8();
    }

    let [y, x, h, w] = &*tables;
    let post = QDetectionPostProcess::<NB, NCB, NC, MAX, REGULAR, DPC, STRIDE> {
        params: QDetectionParams {
            y_center_table: y,
            x_center_table: x,
            h_half_size_table: h,
            w_half_size_table: w,
            anchors: &anchors,
            score_scale,
            score_zero_point,
            score_threshold,
            iou_threshold,
        },
    };
    let mut out = Box::new(QDetections::<MAX>::new());
    let mut scratch = Box::new(QDetectionScratch::<NB, MAX>::new());
    post.forward(&boxes, &scores, &mut out, &mut scratch);
    emit_u32(d, out.count as u32);
    for ((b, &class), &score) in out.boxes.iter().zip(&out.classes).zip(&out.scores) {
        emit_f32(d, b.ymin);
        emit_f32(d, b.xmin);
        emit_f32(d, b.ymax);
        emit_f32(d, b.xmax);
        emit_u32(d, class as u32);
        emit_f32(d, score);
    }
    emit_u32(d, u32::from(post.boxes_always_valid()));
}

fn fomo<const GH: usize, const GW: usize, const C: usize, const MAX: usize>(
    r: &mut Reader,
    _mode: Mode,
    d: &mut Digest,
) {
    let decoder = QFomoDecoder::<GH, GW, C, MAX> {
        threshold: r.i8(),
        min_cells: r.u16(),
        connect_diagonals: r.u8() & 1 != 0,
    };
    let cell_pixels = r.u32();
    let mut scores = Box::new([[[0i8; C]; GW]; GH]);
    for v in scores.as_flattened_mut().as_flattened_mut() {
        *v = r.i8();
    }
    let mut detections = [QFomoDetection::default(); MAX];
    let mut workspace = Box::new(QFomoWorkspace::<GH, GW>::new());
    let count = decoder.decode(&scores, &mut detections, &mut workspace);
    emit_u32(d, count as u32);
    for det in detections.iter().take(count) {
        emit_u32(d, u32::from(det.y));
        emit_u32(d, u32::from(det.x));
        emit_u32(d, u32::from(det.cells));
        emit_u32(d, u32::from(det.class_index));
        emit_u32(d, i32::from(det.score) as u32);
        emit_u32(d, fomo_to_pixels(det.y, cell_pixels));
        emit_u32(d, fomo_to_pixels(det.x, cell_pixels));
    }
}

/// Reads one value of the tracker's storage type.
trait ReadValue: UncertaintyValue {
    fn read(r: &mut Reader) -> Self;
    /// The C++ `static_cast<T>` of a value.
    fn narrow(v: i64) -> Self;
}

impl ReadValue for i8 {
    fn read(r: &mut Reader) -> Self {
        r.i8()
    }
    fn narrow(v: i64) -> Self {
        v as i8
    }
}

impl ReadValue for i16 {
    fn read(r: &mut Reader) -> Self {
        r.i16()
    }
    fn narrow(v: i64) -> Self {
        v as i16
    }
}

/// `featureLimit` in the C++ harness: the largest |feature - zero point|
/// whose square, `features` times over, stays below 2^31.
fn feature_limit(features: usize) -> u32 {
    (0x7FFF_FFFF / features as u32).isqrt()
}

/// A feature clamped to `limit` of the zero point (the C++ `clampFeature`).
fn clamp_feature<T: ReadValue>(v: T, zero: i32, limit: u32) -> T {
    let lo = i64::from(zero) - i64::from(limit);
    let hi = i64::from(zero) + i64::from(limit);
    T::narrow(i64::from(v.widen()).clamp(lo, hi))
}

fn temporal<const C: usize, const F: usize, T: ReadValue>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let probability_zero = wide_i32(r, mode);
    let mut feature_zero = wide_i32(r, mode);
    // The stored features start at 0, so the zero point too stays within the
    // limit of 0.
    if mode == Mode::Contract && F != 0 {
        let limit = feature_limit(F) as i32;
        feature_zero = feature_zero.clamp(-limit, limit);
    }
    let mut tracker = Box::new(QTemporalUncertainty::<C, F, T>::new(0, 0));
    tracker.init(probability_zero, feature_zero);
    if r.u8() & 1 != 0 {
        let weights = [
            r.u32() as i32,
            r.u32() as i32,
            r.u32() as i32,
            r.u32() as i32,
        ];
        let bias = r.u32() as i32;
        tracker.set_combiner(weights, bias);
    }
    let frames = r.u8() % 8 + 1;
    for _ in 0..frames {
        let flags = r.u8();
        let probabilities: [T; C] = core::array::from_fn(|_| T::read(r));
        // Inside the contract, features near their zero point (the C++
        // can hang otherwise); wide, as read.
        let features: [T; F] = core::array::from_fn(|_| match mode {
            Mode::Contract => clamp_feature(T::read(r), feature_zero, feature_limit(F)),
            Mode::Wide => T::read(r),
        });
        let confidence_read = r.u32();
        if flags & 1 != 0 {
            tracker.reset();
        }
        let feature_values = (flags & 2 != 0).then_some(&features);
        // The C++ takes 0xFFFFFFFF to mean "from the probabilities".
        let confidence = (flags & 4 != 0 && confidence_read != u32::MAX).then_some(confidence_read);
        let predicted = if flags & 8 != 0 {
            let now = tracker.update(&probabilities, feature_values, confidence);
            emit_u32(d, u32::from(now.uncertainty));
            now.class
        } else {
            let Prediction {
                class,
                uncertainty: s,
            } = tracker.observe(&probabilities, feature_values, confidence);
            emit_u32(d, s.disagreement);
            emit_u32(d, s.drift);
            emit_u32(d, s.flips);
            emit_u32(d, s.confidence);
            emit_u32(d, tracker.logit_q12(&s) as u32);
            emit_u32(d, u32::from(tracker.score(&s)));
            class
        };
        emit_u32(d, predicted as u32);
        emit_u32(d, tracker.held() as u32);

        // Wide: any prefix of the probabilities, the empty one included.
        let n = match mode {
            Mode::Contract => C,
            Mode::Wide => usize::from(r.u8()) % (C + 1),
        };
        let Prediction { class, uncertainty } = margin_uncertainty(&probabilities[..n]);
        emit_u32(d, uncertainty.into());
        emit_u32(d, class as u32);
        let Prediction { class, uncertainty } = max_prob_uncertainty(&probabilities[..n]);
        emit_u32(d, uncertainty.into());
        emit_u32(d, class as u32);
    }
}

fn gates(r: &mut Reader, _mode: Mode, d: &mut Digest) {
    let mut small = QScoreHistogram::<16, u8>::new();
    let mut large = Box::new(QScoreHistogram::<256, u16>::new());
    let mut quantile = QStreamingQuantile::default();
    let mut gate = QAbstentionGate::default();
    let count = r.u8() % 64;
    for _ in 0..count {
        let kind = r.u8();
        let (a, b, c, e) = (r.u32(), r.u32(), r.u32(), r.u32());
        match kind % 13 {
            0 => small.add(a),
            1 => large.add(a),
            2 => small.reset(),
            3 => {
                emit_u32(d, small.conformal_threshold(a));
                emit_u32(d, small.total());
            }
            4 => {
                emit_u32(d, large.conformal_threshold(a));
                emit_u32(d, large.total());
            }
            5 => {
                let built = QStreamingQuantile::new(a, b, c, e);
                emit_u32(d, u32::from(built.is_some()));
                quantile = built.unwrap_or(quantile);
                emit_u32(d, quantile.threshold());
            }
            6 => {
                quantile.update(a);
                emit_u32(d, quantile.threshold());
                emit_u32(d, quantile.estimate_q8() as u32);
            }
            7 => {
                let built = QAbstentionGate::new(a, b, c);
                emit_u32(d, u32::from(built.is_some()));
                gate = built.unwrap_or(gate);
                emit_u32(d, gate.threshold());
                emit_u32(d, gate.rate_q16());
            }
            8 => {
                emit_u32(d, u32::from(gate.abstain(a)));
                emit_u32(d, gate.rate_q16());
            }
            9 => emit_u32(d, log2_q16(u64::from(a) | (u64::from(b) << 32))),
            10 => emit_u32(d, sigmoid_q16(a as i32)),
            11 => emit_u32(d, entropy_q16(&[a, b, c, e], e ^ c)),
            _ => {
                for &n in small.counts() {
                    emit_u32(d, u32::from(n));
                }
            }
        }
    }
}

#[rustfmt::skip]
const CONFIGS: &[Config] = &[
    //          NB NCB NC MAX REGULAR DPC STRIDE
    detection::<  1, 1, 1,  1, false, 100, 4>,
    detection::<  4, 2, 1,  2, false, 100, 4>,
    detection::<  8, 3, 3,  3, true,    2, 4>,
    detection::< 16, 4, 3,  5, true,  100, 4>,
    detection::< 16, 5, 5,  4, false, 100, 6>,
    detection::< 32, 2, 2, 10, true,    3, 4>,
    detection::< 64, 7, 6,  8, false, 100, 4>,
    detection::<100, 4, 3, 10, true,    5, 5>,
    //     GH  GW  C MAX
    fomo::<  1,  1, 2,  1>,
    fomo::<  2,  3, 3,  2>,
    fomo::<  4,  4, 2,  3>,
    fomo::<  5,  7, 4,  4>,
    fomo::<  8,  8, 3,  5>,
    fomo::< 12, 12, 5, 10>,
    fomo::< 32, 32, 2, 20>,
    //         C  F  T
    temporal::< 2, 0, i8>,
    temporal::< 4, 3, i8>,
    temporal::<10, 8, i8>,
    temporal::< 3, 2, i16>,
    temporal::< 5, 0, i16>,
    gates,
];

/// `fuzz_postprocess.cpp`'s digest of `data`.
pub fn input(data: &[u8]) -> u64 {
    let mut d = Digest::new();
    let [selector, rest @ ..] = data else {
        return d.0;
    };
    let config = usize::from(*selector) % CONFIGS.len();
    d.bytes(&(CONFIGS.len() as u32).to_le_bytes());
    d.bytes(&(config as u32).to_le_bytes());
    CONFIGS[config](&mut Reader::new(rest), Mode::Contract, &mut d);

    // Outside the digest: the same bytes without the C++ contract. Only a
    // panic can fail it.
    CONFIGS[config](&mut Reader::new(rest), Mode::Wide, &mut Digest::new());
    d.0
}
