// Detection post-processing (`int8::detection`) against tinymind (C++)
// v22.0's `cpp/qdetection.hpp`. tests/golden/detection/stdout.txt is the
// output of scripts/cpp/detection_sweep.cpp (scripts/compare-with-cpp.sh
// rebuilds it and diffs it with the golden): tinymind's TFLite Micro golden
// cases (unit_test/quantization/qdetection_golden.hpp), whose parameters,
// anchors and inputs the C++ program prints and this test reads back (the
// golden also says how many of the C++ values differ from TFLite Micro's,
// which must be 0), and random cases whose inputs both sides draw from the
// same generator. Every output slot is compared as float bits. Then what
// `boxes_always_valid` says of anchors and scales with special values.
#![cfg(feature = "std")]

mod common;

use std::fmt::Write;
use tinymind::int8::Quantization;

use tinymind::int8::calibration::{
    build_detection_center_table, build_detection_half_size_table, detection_score_threshold,
};
use tinymind::int8::detection::{
    QDetectionParams, QDetectionPostProcess, QDetectionScratch, QDetections,
};

const GOLDEN: &str = include_str!("golden/detection/stdout.txt");

/// The C++ program's generator.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn pick(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }
    fn i8(&mut self) -> i8 {
        (self.pick(256) as i32 - 128) as i8
    }
}

#[derive(Clone, Copy)]
struct Options {
    box_scale: f32,
    box_zero_point: i32,
    score_scale: f32,
    score_zero_point: i32,
    score_threshold: f32,
    iou_threshold: f32,
    scales: [f32; 4], // y, x, h, w
}

fn table_hash(t: &[f64; 256]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for v in t {
        for b in v.to_bits().to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

/// One case's inputs: the anchors and, per set, the encodings and scores
/// (empty for a random case until drawn).
type Sets = Vec<(Vec<i8>, Vec<i8>)>;

fn hex(s: &str) -> u32 {
    u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

/// A golden case's block: its options, anchors and input sets, and its
/// "mismatches_vs_tflm" line.
fn golden_case(name: &str) -> (Options, Vec<[f32; 4]>, Sets, String) {
    let mut lines = GOLDEN
        .lines()
        .skip_while(|l| !l.starts_with(&format!("golden {name} ")));
    lines.next().unwrap_or_else(|| panic!("no golden {name}"));
    let anchors: Vec<f32> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .skip(1)
        .map(|w| f32::from_bits(hex(w)))
        .collect();
    let anchors = anchors
        .chunks(4)
        .map(|a| [a[0], a[1], a[2], a[3]])
        .collect();
    let params = lines.next().unwrap();
    let field = |key: &str| -> Vec<&str> {
        params
            .split_whitespace()
            .find_map(|w| w.strip_prefix(key))
            .unwrap()
            .split(',')
            .collect()
    };
    let (b, s) = (field("box="), field("score="));
    let scales: Vec<f32> = field("scales=")
        .iter()
        .map(|w| f32::from_bits(hex(w)))
        .collect();
    let options = Options {
        box_scale: f32::from_bits(hex(b[0])),
        box_zero_point: b[1].parse().unwrap(),
        score_scale: f32::from_bits(hex(s[0])),
        score_zero_point: s[1].parse().unwrap(),
        score_threshold: f32::from_bits(hex(field("threshold=")[0])),
        iou_threshold: f32::from_bits(hex(field("iou=")[0])),
        scales: [scales[0], scales[1], scales[2], scales[3]],
    };
    let ints = |l: &str| -> Vec<i8> {
        l.split_whitespace()
            .skip(1)
            .map(|w| w.parse().unwrap())
            .collect()
    };
    let mut sets = Vec::new();
    let mut mismatches = String::new();
    for l in lines {
        if let Some(rest) = l.strip_prefix("    enc") {
            sets.push((ints(&format!("enc{rest}")), Vec::new()));
        } else if let Some(rest) = l.strip_prefix("    scores") {
            sets.last_mut().unwrap().1 = ints(&format!("scores{rest}"));
        } else if l.starts_with("  mismatches_vs_tflm") {
            mismatches = l.to_string();
            break;
        }
    }
    (options, anchors, sets, mismatches)
}

/// Builds a post-processing step from `options` and `anchors` (printing its
/// parameters and tables as the C++ does) and runs each set, printing every
/// output slot. `inputs(s)` gives set `s`'s encodings and scores, and the
/// printed label lines.
#[allow(clippy::type_complexity)]
fn run<
    const NB: usize,
    const NCB: usize,
    const NC: usize,
    const MAX: usize,
    const REGULAR: bool,
    const DPC: usize,
    const STRIDE: usize,
>(
    out: &mut String,
    o: &Options,
    anchors: &[[f32; 4]],
    sets: usize,
    mut inputs: impl FnMut(usize) -> (Vec<i8>, Vec<i8>, bool),
) {
    let anchors: Box<[[f32; 4]; NB]> = anchors.to_vec().into_boxed_slice().try_into().unwrap();
    let y = build_detection_center_table(
        Quantization::new(o.box_scale, o.box_zero_point),
        o.scales[0],
    )
    .unwrap();
    let x = build_detection_center_table(
        Quantization::new(o.box_scale, o.box_zero_point),
        o.scales[1],
    )
    .unwrap();
    let h = build_detection_half_size_table(
        Quantization::new(o.box_scale, o.box_zero_point),
        o.scales[2],
    )
    .unwrap();
    let w = build_detection_half_size_table(
        Quantization::new(o.box_scale, o.box_zero_point),
        o.scales[3],
    )
    .unwrap();
    let post: QDetectionPostProcess<'_, NB, NCB, NC, MAX, REGULAR, DPC, STRIDE> =
        QDetectionPostProcess {
            params: QDetectionParams {
                y_center_table: &y,
                x_center_table: &x,
                h_half_size_table: &h,
                w_half_size_table: &w,
                anchors: &anchors,
                score_scale: o.score_scale,
                score_zero_point: o.score_zero_point,
                score_threshold: detection_score_threshold(
                    Quantization::new(o.score_scale, o.score_zero_point),
                    o.score_threshold,
                ),
                iou_threshold: o.iou_threshold,
            },
        };
    let [ys, xs, hs, ws] = o.scales.map(f32::to_bits);
    writeln!(
        out,
        "  params box=0x{:08X},{} score=0x{:08X},{} threshold=0x{:08X} iou=0x{:08X} scales=0x{ys:08X},0x{xs:08X},0x{hs:08X},0x{ws:08X}",
        o.box_scale.to_bits(),
        o.box_zero_point,
        o.score_scale.to_bits(),
        o.score_zero_point,
        o.score_threshold.to_bits(),
        o.iou_threshold.to_bits()
    )
    .unwrap();
    writeln!(
        out,
        "  tables y={:016x} x={:016x} h={:016x} w={:016x} threshold_q={} valid={}",
        table_hash(&y),
        table_hash(&x),
        table_hash(&h),
        table_hash(&w),
        post.params.score_threshold,
        u8::from(post.boxes_always_valid())
    )
    .unwrap();
    let mut scratch = Box::new(QDetectionScratch::<NB, MAX>::new());
    let mut det = QDetections::<MAX>::new();
    for s in 0..sets {
        let (enc, scores, print) = inputs(s);
        writeln!(out, "  set {s}").unwrap();
        if print {
            let row = |label: &str, v: &[i8]| {
                let mut l = format!("    {label}");
                for x in v {
                    write!(l, " {x}").unwrap();
                }
                l
            };
            writeln!(out, "{}", row("enc", &enc)).unwrap();
            writeln!(out, "{}", row("scores", &scores)).unwrap();
        }
        let enc: Box<[[i8; STRIDE]; NB]> = enc
            .chunks(STRIDE)
            .map(|c| <[i8; STRIDE]>::try_from(c).unwrap())
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let scores: Box<[[i8; NCB]; NB]> = scores
            .chunks(NCB)
            .map(|c| <[i8; NCB]>::try_from(c).unwrap())
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .unwrap();
        post.forward(&enc, &scores, &mut det, &mut scratch);
        writeln!(out, "    count={}", det.count).unwrap();
        for k in 0..MAX {
            let b = det.boxes[k];
            writeln!(
                out,
                "    det {:08X} {:08X} {:08X} {:08X} {} {:08X}",
                b.ymin.to_bits(),
                b.xmin.to_bits(),
                b.ymax.to_bits(),
                b.xmax.to_bits(),
                det.classes[k],
                det.scores[k].to_bits()
            )
            .unwrap();
        }
    }
}

macro_rules! golden {
    ($out:ident, $name:literal, $nb:literal, $ncb:literal, $nc:literal, $max:literal, $reg:literal, $dpc:literal, $stride:literal) => {{
        let (o, anchors, sets, mismatches) = golden_case($name);
        writeln!($out, "golden {} sets={}", $name, sets.len()).unwrap();
        write!($out, "  anchors").unwrap();
        for a in anchors.iter().flatten() {
            write!($out, " {:08X}", a.to_bits()).unwrap();
        }
        writeln!($out).unwrap();
        run::<$nb, $ncb, $nc, $max, $reg, $dpc, $stride>(
            &mut $out,
            &o,
            &anchors,
            sets.len(),
            |s| (sets[s].0.clone(), sets[s].1.clone(), true),
        );
        // The C++ outputs equal TFLite Micro's (the golden says so); the
        // lines above check ours equal the C++'s.
        assert_eq!(mismatches, "  mismatches_vs_tflm=0", $name);
        writeln!($out, "{mismatches}").unwrap();
    }};
}

fn random_case<
    const NB: usize,
    const NCB: usize,
    const NC: usize,
    const MAX: usize,
    const REGULAR: bool,
    const DPC: usize,
    const STRIDE: usize,
>(
    out: &mut String,
    name: &str,
    rng: &mut Lcg,
    o: &Options,
    sets: usize,
) {
    writeln!(out, "random {name} sets={sets}").unwrap();
    let anchors: Vec<[f32; 4]> = (0..NB)
        .map(|_| {
            let y = rng.pick(256) as f32 / 256.0;
            let x = rng.pick(256) as f32 / 256.0;
            let h = (13 + rng.pick(115)) as f32 / 256.0;
            let w = (13 + rng.pick(115)) as f32 / 256.0;
            [y, x, h, w]
        })
        .collect();
    run::<NB, NCB, NC, MAX, REGULAR, DPC, STRIDE>(out, o, &anchors, sets, |_| {
        let enc: Vec<i8> = (0..NB * STRIDE).map(|_| rng.i8()).collect();
        let scores: Vec<i8> = (0..NB * NCB).map(|_| rng.i8()).collect();
        (enc, scores, false)
    });
}

/// The C++ `valid`: one anchor and the scales y, x, h, w; box scale 0.05,
/// zero point 0.
fn valid(v: &[f32; 8]) -> bool {
    // The builders refuse some of these scales. A table that did not come from
    // them can still hold such values, so they are computed here then.
    let at = |k: usize| f64::from(0.05f32 * (k as f32 - 128.0));
    let center = |scale: f32| {
        build_detection_center_table(Quantization::new(0.05, 0), scale)
            .unwrap_or_else(|_| core::array::from_fn(|k| at(k) / f64::from(scale)))
    };
    let half_size = |scale: f32| {
        build_detection_half_size_table(Quantization::new(0.05, 0), scale)
            .unwrap_or_else(|_| core::array::from_fn(|k| 0.5 * (at(k) / f64::from(scale)).exp()))
    };
    let (y, x) = (center(v[4]), center(v[5]));
    let (h, w) = (half_size(v[6]), half_size(v[7]));
    let anchors = [[v[0], v[1], v[2], v[3]]];
    QDetectionPostProcess::<1, 1, 1, 1, false> {
        params: QDetectionParams {
            y_center_table: &y,
            x_center_table: &x,
            h_half_size_table: &h,
            w_half_size_table: &w,
            anchors: &anchors,
            score_scale: 1.0 / 256.0,
            score_zero_point: -128,
            score_threshold: 0,
            iou_threshold: 0.5,
        },
    }
    .boxes_always_valid()
}

/// The C++ `validity`.
fn validity(out: &mut String, rng: &mut Lcg) {
    let good = [0.5f32, 0.5, 0.2, 0.2, 10.0, 10.0, 5.0, 5.0];
    let special = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        1e30,
        -1e30,
        1e-30,
        -1e-30,
        -5.0,
        -0.05,
        1e-5,
        1e6,
        -1e6,
    ];
    let names = [
        "y", "x", "h", "w", "y_scale", "x_scale", "h_scale", "w_scale",
    ];
    for (i, name) in names.into_iter().enumerate() {
        write!(out, "valid {name} ").unwrap();
        for s in special {
            let mut v = good;
            v[i] = s;
            write!(out, "{}", u8::from(valid(&v))).unwrap();
        }
        writeln!(out).unwrap();
    }
    for _ in 0..16 {
        write!(out, "valid random ").unwrap();
        for _ in 0..64 {
            let v = good.map(|g| {
                let kind = rng.pick(8);
                let word = rng.next();
                let exponent = 95 + rng.pick(64);
                match kind {
                    0 => special[(word % 14) as usize],
                    1 => f32::from_bits((word & 0x807F_FFFF) | (exponent << 23)),
                    _ => g,
                }
            });
            write!(out, "{}", u8::from(valid(&v))).unwrap();
        }
        writeln!(out).unwrap();
    }
}

fn sweep() -> String {
    let mut out = String::new();
    // NB, NCB, NC, MAX, REGULAR, DPC, STRIDE as the C++ program's list.
    golden!(out, "FastBackground", 64, 4, 3, 64, false, 100, 4);
    golden!(out, "FastNoBackground", 40, 5, 5, 6, false, 100, 6);
    golden!(out, "FastTies", 48, 3, 2, 48, false, 100, 4);
    golden!(out, "RegularBackground", 64, 5, 4, 24, true, 5, 4);
    golden!(out, "RegularNoBackground", 50, 2, 2, 20, true, 100, 4);
    golden!(out, "RegularTies", 36, 4, 3, 8, true, 3, 4);
    golden!(out, "FastDuplicates", 32, 3, 2, 32, false, 100, 4);
    golden!(out, "RegularDuplicates", 32, 2, 2, 32, true, 100, 4);
    golden!(out, "FastNearThreshold", 64, 1, 1, 64, false, 100, 4);
    golden!(out, "RegularNearThreshold", 64, 3, 2, 64, true, 100, 4);
    golden!(out, "RegularAsymmetric", 48, 4, 3, 20, true, 8, 4);

    let mut rng = Lcg(0xDE7E_C7ED);
    let a = Options {
        box_scale: 0.05,
        box_zero_point: 0,
        score_scale: 1.0 / 256.0,
        score_zero_point: -128,
        score_threshold: 0.3,
        iou_threshold: 0.5,
        scales: [10.0, 10.0, 5.0, 5.0],
    };
    let b = Options {
        box_scale: 0.1,
        box_zero_point: 3,
        score_scale: 0.02,
        score_zero_point: -10,
        score_threshold: 0.0,
        iou_threshold: 0.6,
        scales: [8.0, 9.0, 4.0, 6.0],
    };
    random_case::<200, 6, 5, 10, false, 100, 4>(&mut out, "fast_200x6", &mut rng, &a, 6);
    random_case::<200, 6, 5, 25, true, 4, 4>(&mut out, "regular_200x6", &mut rng, &a, 6);
    random_case::<300, 1, 1, 300, false, 100, 4>(&mut out, "fast_300x1", &mut rng, &b, 6);
    random_case::<120, 4, 3, 16, true, 100, 5>(&mut out, "regular_120x4", &mut rng, &b, 6);
    validity(&mut out, &mut rng);
    out
}

#[test]
fn detection_matches_cpp_golden() {
    common::assert_same(
        "detection stdout.txt",
        sweep().as_bytes(),
        GOLDEN.as_bytes(),
    );
}
