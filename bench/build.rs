//! Put the selected board's memory.x where cortex-m-rt's link.x finds it, and
//! write the FFT workload's twiddle tables (tinymind (C++)'s, read from the FFT
//! sweep's golden, with the hash it expects) to fft_twiddles.rs, and the fine-tuning
//! heads' expected hashes (read from the head sweep's golden) to head_expect.rs,
//! and the features workload's tables and hashes (tinymind (C++)'s
//! gen_tables.cpp output, tests/golden/features/tables.h) to features_tables.rs,
//! and, for the `detect-ssd` workload, the SSD detector's inputs (gen_tables.cpp's
//! generators, ported: the golden leaves those 1.9 MB out) to det_ssd.rs.
use std::{env, fs, path::PathBuf};

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let boards = [
        ("CARGO_FEATURE_F411", include_str!("memory-f411.x")),
        ("CARGO_FEATURE_L031", include_str!("memory-l031.x")),
        ("CARGO_FEATURE_H753", include_str!("memory-h753.x")),
        ("CARGO_FEATURE_QEMU_M4", include_str!("memory-qemu-m4.x")),
        ("CARGO_FEATURE_QEMU_M0", include_str!("memory-qemu-m0.x")),
    ];
    let selected: Vec<&str> = boards
        .iter()
        .filter(|(feature, _)| env::var_os(feature).is_some())
        .map(|(_, memory)| *memory)
        .collect();
    let [memory] = selected[..] else {
        panic!("select exactly one board feature: f411, l031, h753, qemu-m4 or qemu-m0");
    };
    fs::write(out.join("memory.x"), memory).unwrap();
    println!("cargo:rustc-link-search={}", out.display());
    println!("cargo:rerun-if-changed=memory-f411.x");
    println!("cargo:rerun-if-changed=memory-l031.x");
    println!("cargo:rerun-if-changed=memory-h753.x");
    println!("cargo:rerun-if-changed=memory-qemu-m4.x");
    println!("cargo:rerun-if-changed=memory-qemu-m0.x");

    fs::write(out.join("fft_twiddles.rs"), fft_twiddles(256)).unwrap();
    println!("cargo:rerun-if-changed=../tests/golden/fft/stdout.txt");

    fs::write(out.join("head_expect.rs"), head_expect()).unwrap();
    println!("cargo:rerun-if-changed=../tests/golden/head/stdout.txt");

    fs::write(out.join("features_tables.rs"), features_tables()).unwrap();
    println!("cargo:rerun-if-changed=../tests/golden/features/tables.h");

    // The generators must reproduce the small detector's inputs, which the
    // golden keeps, before they are trusted with the SSD's.
    check_small_detection();
    if env::var_os("CARGO_FEATURE_DETECT_SSD").is_some() {
        fs::write(out.join("det_ssd.rs"), det_ssd()).unwrap();
    }

    // The tier1 models (bench/src/digits.rs): one per image, as the C++
    // builds one per group. `cfg(digits)` is set when one is selected.
    println!("cargo::rustc-check-cfg=cfg(digits)");
    let models = [
        "CARGO_FEATURE_DIGITS_INT8",
        "CARGO_FEATURE_DIGITS_INT4",
        "CARGO_FEATURE_DIGITS_16X8",
        "CARGO_FEATURE_DIGITS_PALETTE",
        "CARGO_FEATURE_DIGITS_BLOB",
        "CARGO_FEATURE_MNV3",
    ];
    // The training workload (bench/src/train.rs): `cfg(train_<method>)` for
    // each method the image holds: every one, or with a train-only-<method>
    // feature that one alone (the L031's 8 KB of RAM).
    let methods = [
        "head",
        "bias",
        "bias_head",
        "sparse",
        "last_two",
        "all_bias_head",
    ];
    for m in methods {
        println!("cargo::rustc-check-cfg=cfg(train_{m})");
    }
    let only: Vec<&str> = methods[..5]
        .iter()
        .copied()
        .filter(|m| env::var_os(format!("CARGO_FEATURE_TRAIN_ONLY_{}", m.to_uppercase())).is_some())
        .collect();
    let training = env::var_os("CARGO_FEATURE_TRAIN").is_some()
        || env::var_os("CARGO_FEATURE_TRAIN_Q").is_some();
    if training {
        assert!(
            !(env::var_os("CARGO_FEATURE_TRAIN").is_some()
                && env::var_os("CARGO_FEATURE_TRAIN_Q").is_some()),
            "one value type per image: train or train-q"
        );
        assert!(only.len() <= 1, "at most one train-only-<method> feature");
        for m in methods {
            if only.is_empty() || only == [m] {
                println!("cargo::rustc-cfg=train_{m}");
            }
        }
    }
    match models.iter().filter(|f| env::var_os(f).is_some()).count() {
        0 => {}
        1 => println!("cargo::rustc-cfg=digits"),
        _ => panic!(
            "one tier1 model per image: enable one of digits-int8, digits-int4, digits-16x8, digits-palette, digits-blob, mnv3"
        ),
    }
}

/// The features workload's tables as Rust statics, shaped for the layers,
/// and its expected hashes, from gen_tables.cpp's header.
fn features_tables() -> String {
    let header = fs::read_to_string("../tests/golden/features/tables.h").unwrap();
    let values = |name: &str| -> Vec<String> {
        let line = header
            .lines()
            .find(|l| l.contains(&format!(" {name}[")))
            .unwrap_or_else(|| panic!("{name} in the features golden"));
        // Everything between the outer braces; a nested array's inner braces
        // only group rows.
        let body = &line[line.find('{').unwrap() + 1..line.rfind('}').unwrap()];
        body.replace(['{', '}'], "")
            .split(',')
            .map(|v| v.trim().to_string())
            .collect()
    };
    // (Rust name, C++ name, element type, row length or 0 for a flat array)
    let tables = [
        ("WINDOW", "kWindow", "i16", 0),
        ("TW_COS", "kTwCos", "i16", 0),
        ("TW_SIN", "kTwSin", "i16", 0),
        ("BAND_START", "kBandStart", "u16", 0),
        ("BAND_LENGTH", "kBandLength", "u16", 0),
        ("MEL_WEIGHTS", "kMelWeights", "u16", 0),
        ("DCT", "kDct", "i16", 32),
        ("CENTROIDS", "kCentroids", "i8", 32),
        ("INV_RADIUS", "kInvRadius", "u32", 0),
        ("FEATURE_WEIGHT", "kFeatureWeight", "u16", 0),
        ("GAUSS_MEANS", "kGaussMeans", "i8", 32),
        ("GAUSS_PRECISION", "kGaussPrecision", "u32", 32),
        ("GAUSS_BIAS", "kGaussBias", "i32", 0),
        ("FULL_WHITENING", "kFullWhitening", "i16", 528),
        ("FULL_OFFSET", "kFullOffset", "i32", 32),
        ("FULL_SHIFT", "kFullShift", "u8", 0),
        ("FULL_BIAS", "kFullBias", "i32", 0),
        // The faults workload: the 8-band log-mel filters, the 8 rectangular
        // bands, and the classifiers over 9 and 32 features (4 conditions).
        ("NARROW_START", "kNarrowStart", "u16", 0),
        ("NARROW_LENGTH", "kNarrowLength", "u16", 0),
        ("NARROW_WEIGHTS", "kNarrowWeights", "u16", 0),
        ("FAULT_BAND_START", "kFaultBandStart", "u16", 0),
        ("FAULT_BAND_LENGTH", "kFaultBandLength", "u16", 0),
        ("BAND_CLS_CENTER", "kBandClsCenter", "i32", 0),
        ("BAND_CLS_GAIN", "kBandClsGain", "i32", 0),
        ("BAND_CLS_WHITENING", "kBandClsWhitening", "i16", 45),
        ("BAND_CLS_OFFSET", "kBandClsOffset", "i32", 9),
        ("BAND_CLS_SHIFT", "kBandClsShift", "u8", 1),
        ("BAND_CLS_BIAS", "kBandClsBias", "i32", 1),
        ("MEL_CLS_CENTER", "kMelClsCenter", "i32", 0),
        ("MEL_CLS_GAIN", "kMelClsGain", "i32", 0),
        ("MEL_CLS_WHITENING", "kMelClsWhitening", "i16", 528),
        ("MEL_CLS_OFFSET", "kMelClsOffset", "i32", 32),
        ("MEL_CLS_SHIFT", "kMelClsShift", "u8", 1),
        ("MEL_CLS_BIAS", "kMelClsBias", "i32", 1),
        // The digits workloads' 8 test digits (pixels 0..16).
        ("DIGIT_PIXELS", "kDigitPixels", "u8", 64),
        // The digits model's weight blob, which the digits-blob image binds.
        ("DIGITS_BLOB", "kDigitsBlob", "u8", 0),
        // The adaptive digits model's clean-data targets (the C++ struct's
        // int64 words), which the tta image's calibration must reproduce.
        ("TTA_TARGETS", "kTtaTargets", "i64", 0),
        // The small detector (192 anchors, 4 input sets) and the tables every
        // detector shares.
        ("DET_SMALL_ANCHORS", "kDetSmallAnchors", "f32", 4),
        ("DET_HALF_SIZE", "kDetHalfSize", "f64", 0),
        ("DET_CENTER", "kDetCenter", "f64", 0),
        ("DET_SMALL_BOX_ENCODINGS", "kDetSmallBoxEncodings", "i8", 4),
        ("DET_SMALL_CLASS_SCORES", "kDetSmallClassScores", "i8", 4),
    ];
    let mut out = String::new();
    for (rust, cpp, ty, row) in tables {
        // C++ float literals carry an `f`, and a whole one may lack its point.
        let float = ty.starts_with('f');
        let v: Vec<String> = values(cpp)
            .into_iter()
            .map(|x| {
                // `f` on a float, `LL` on an int64.
                let x = x
                    .trim_end_matches(if float { 'f' } else { 'L' })
                    .to_string();
                if float && !x.contains(['.', 'e', 'E']) {
                    x + ".0"
                } else {
                    x
                }
            })
            .collect();
        if row == 0 {
            out += &format!(
                "pub static {rust}: [{ty}; {}] = [{}];\n",
                v.len(),
                v.join(", ")
            );
        } else {
            assert_eq!(v.len() % row, 0, "{cpp} rows of {row}");
            let rows: Vec<String> = v
                .chunks(row)
                .map(|r| format!("[{}]", r.join(", ")))
                .collect();
            out += &format!(
                "pub static {rust}: [[{ty}; {row}]; {}] = [{}];\n",
                rows.len(),
                rows.join(", ")
            );
        }
    }
    for name in [
        "HASH_MEL",
        "HASH_MFCC",
        "HASH_KMEANS",
        "HASH_GAUSSIAN",
        "HASH_FULL_GAUSSIAN",
        "HASH_LEARN",
        "HASH_FAULT_MEL32",
        "HASH_FAULT_MEL8",
        "HASH_FAULT_BANDS",
        "HASH_FAULT_STATS",
        "HASH_FAULT_BAND_CLS",
        "HASH_FAULT_MEL_CLS",
        "HASH_AUTOENCODER",
        "HASH_RECONSTRUCTION",
        "HASH_INT8",
        "HASH_INT4",
        "HASH_16X8",
        "HASH_PALETTE",
        "HASH_MNV3",
        "HASH_TTA",
        "HASH_DET_FAST",
        "HASH_DET_REGULAR",
        "HASH_DET_SSD",
        "HASH_TRAIN_HEAD",
        "HASH_TRAIN_BIAS",
        "HASH_TRAIN_BIAS_HEAD",
        "HASH_TRAIN_SPARSE",
        "HASH_TRAIN_LAST_TWO",
        "HASH_TRAIN_ALL_BIAS_HEAD",
        "HASH_TRAIN_HEAD_Q",
        "HASH_TRAIN_BIAS_Q",
        "HASH_TRAIN_BIAS_HEAD_Q",
        "HASH_TRAIN_SPARSE_Q",
        "HASH_TRAIN_LAST_TWO_Q",
        "HASH_TRAIN_ALL_BIAS_HEAD_Q",
    ] {
        let line = header
            .lines()
            .find(|l| l.starts_with(&format!("#define {name} ")))
            .unwrap_or_else(|| panic!("{name} in the features golden"));
        let hex = line.rsplit(' ').next().unwrap().trim_end_matches('u');
        out += &format!("pub const {name}: u32 = {hex};\n");
    }
    for name in ["DET_SMALL_THRESHOLD_Q", "DET_SSD_THRESHOLD_Q"] {
        let line = header
            .lines()
            .find(|l| l.starts_with(&format!("#define {name} ")))
            .unwrap_or_else(|| panic!("{name} in the features golden"));
        let v = line.rsplit(' ').next().unwrap();
        out += &format!("pub const {name}: i32 = {v};\n");
    }
    out
}

// Detection inputs: tinymind (C++)'s benchmarks/tier1_onboard generators
// (gen_tables.cpp's `anchors`, tier1_common.hpp's `lcg` and
// `makeDetectionInput`), ported. Every float operation keeps the C++ order.

fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

/// Center-size anchors (y, x, h, w) over feature maps of `sides` cells with
/// `per_cell` aspect ratios each.
fn anchors(sides: &[usize], per_cell: &[usize]) -> Vec<f32> {
    const RATIOS: [f32; 6] = [1.0, 1.0, 2.0, 0.5, 3.0, 1.0 / 3.0];
    let maps = sides.len();
    let mut out = Vec::new();
    for m in 0..maps {
        let scale = if maps > 1 {
            0.2f32 + 0.75f32 * m as f32 / (maps - 1) as f32
        } else {
            0.3f32
        };
        for r in 0..sides[m] {
            for c in 0..sides[m] {
                for (a, ratio) in RATIOS.iter().enumerate().take(per_cell[m]) {
                    let s = if a == 0 { 0.5f32 * scale } else { scale };
                    let root = ratio.sqrt();
                    out.push((r as f32 + 0.5) / sides[m] as f32);
                    out.push((c as f32 + 0.5) / sides[m] as f32);
                    out.push(s / root);
                    out.push(s * root);
                }
            }
        }
    }
    out
}

/// An SSD-like frame: small box offsets; a confident background and low
/// class scores everywhere, except `objects` runs of 13 neighbouring anchors
/// that each score one class high.
fn detection_input(n: usize, width: usize, objects: usize, seed: u32) -> (Vec<i8>, Vec<i8>) {
    let mut st = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut boxes = vec![0i8; n * 4];
    for b in boxes.iter_mut() {
        *b = (((lcg(&mut st) >> 24) % 41) as i32 - 20) as i8;
    }
    let mut scores = vec![0i8; n * width];
    for i in 0..n {
        scores[i * width] = (100 + ((lcg(&mut st) >> 24) % 27) as i32) as i8;
        for c in 1..width {
            scores[i * width + c] = (-128 + ((lcg(&mut st) >> 24) % 24) as i32) as i8;
        }
    }
    for _ in 0..objects {
        let a = ((lcg(&mut st) >> 8) as usize) % n;
        let c = 1 + ((lcg(&mut st) >> 8) as usize) % (width - 1);
        let mut k = a.saturating_sub(6);
        while k <= a + 6 && k < n {
            scores[k * width + c] = (40 + ((lcg(&mut st) >> 24) % 87) as i32) as i8;
            k += 1;
        }
    }
    (boxes, scores)
}

/// The generators against the small detector's inputs in the golden.
fn check_small_detection() {
    let header = fs::read_to_string("../tests/golden/features/tables.h").unwrap();
    let values = |name: &str| -> Vec<String> {
        let line = header
            .lines()
            .find(|l| l.contains(&format!(" {name}[")))
            .unwrap();
        let body = &line[line.find('{').unwrap() + 1..line.rfind('}').unwrap()];
        body.split(',')
            .map(|v| v.trim().trim_end_matches('f').to_string())
            .collect()
    };
    let anchors = anchors(&[8], &[3]);
    let golden: Vec<f32> = values("kDetSmallAnchors")
        .iter()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(
        anchors, golden,
        "the anchor generator against kDetSmallAnchors"
    );
    let (mut boxes, mut scores) = (Vec::new(), Vec::new());
    for s in 0..4 {
        let (b, c) = detection_input(192, 4, 4, 11 + s);
        boxes.extend(b);
        scores.extend(c);
    }
    let parse =
        |name: &str| -> Vec<i8> { values(name).iter().map(|v| v.parse().unwrap()).collect() };
    assert_eq!(
        boxes,
        parse("kDetSmallBoxEncodings"),
        "the input generator against the golden's boxes"
    );
    assert_eq!(
        scores,
        parse("kDetSmallClassScores"),
        "the input generator against the golden's scores"
    );
}

/// SSD MobileNet v1's shape: 1,917 anchors over six maps, 91 score columns,
/// two input sets (gen_tables.cpp's kDetSsd*).
fn det_ssd() -> String {
    let anchors = anchors(&[19, 10, 5, 3, 2, 1], &[3, 6, 6, 6, 6, 6]);
    assert_eq!(anchors.len(), 1917 * 4);
    let (mut boxes, mut scores) = (Vec::new(), Vec::new());
    for s in 0..2 {
        let (b, c) = detection_input(1917, 91, 8, 21 + s);
        boxes.extend(b);
        scores.extend(c);
    }
    let rows = |v: Vec<String>, row: usize| -> String {
        v.chunks(row)
            .map(|r| format!("[{}]", r.join(",")))
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut out = String::new();
    out += &format!(
        "pub static DET_SSD_ANCHORS: [[f32; 4]; 1917] = [{}];\n",
        rows(anchors.iter().map(|v| format!("{v:?}")).collect(), 4)
    );
    out += &format!(
        "pub static DET_SSD_BOX_ENCODINGS: [[i8; 4]; {}] = [{}];\n",
        boxes.len() / 4,
        rows(boxes.iter().map(|v| v.to_string()).collect(), 4)
    );
    out += &format!(
        "pub static DET_SSD_CLASS_SCORES: [[i8; 91]; {}] = [{}];\n",
        scores.len() / 91,
        rows(scores.iter().map(|v| v.to_string()).collect(), 91)
    );
    out
}

/// `EXPECT`, the five `bench <name> <hex>` hashes tinymind (C++) printed for
/// the fine-tuning heads' workload, in the golden's order.
fn head_expect() -> String {
    let golden = fs::read_to_string("../tests/golden/head/stdout.txt").unwrap();
    let hashes: Vec<String> = golden
        .lines()
        .filter_map(|l| l.strip_prefix("bench "))
        .map(|l| format!("0x{}", l.split(' ').nth(1).expect("bench <name> <hex>")))
        .collect();
    assert_eq!(hashes.len(), 5, "five bench lines in the head golden");
    format!("pub const EXPECT: [u32; 5] = [{}];\n", hashes.join(", "))
}

/// `static COS` and `static SIN` for length `n`, from the golden's `twiddles
/// n=<n> k=<k> cos=<list> sin=<list>` lines, and `FORWARD_HASH`, the hash
/// tinymind (C++) printed for the forward transform of the random signal, and
/// `RFORWARD_HASH`, the one it printed for the real FFT of its real part.
fn fft_twiddles(n: usize) -> String {
    let golden = fs::read_to_string("../tests/golden/fft/stdout.txt").unwrap();
    let prefix = format!("twiddles n={n} ");
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for line in golden.lines().filter(|l| l.starts_with(&prefix)) {
        for field in line.split(' ') {
            if let Some(v) = field.strip_prefix("cos=") {
                cos.extend(v.split(',').map(|x| x.parse::<i16>().unwrap()));
            } else if let Some(v) = field.strip_prefix("sin=") {
                sin.extend(v.split(',').map(|x| x.parse::<i16>().unwrap()));
            }
        }
    }
    assert!(
        cos.len() == n / 2 && sin.len() == n / 2,
        "twiddles for n={n} in the golden"
    );
    let list = |v: &[i16]| v.iter().map(i16::to_string).collect::<Vec<_>>().join(", ");
    // The forward transform's hash on the sweep's random signal.
    let random = format!("n={n} built signal=random ");
    let forward = golden
        .lines()
        .find(|l| l.starts_with(&random))
        .and_then(|l| l.split(' ').find_map(|f| f.strip_prefix("forward=")))
        .expect("the random signal's forward hash in the golden");
    // The real FFT's hash on the same signal's real part.
    let rrandom = format!("n={n} built rfft signal=random ");
    let rforward = golden
        .lines()
        .find(|l| l.starts_with(&rrandom))
        .and_then(|l| l.split(' ').find_map(|f| f.strip_prefix("forward=")))
        .expect("the random signal's real FFT hash in the golden");
    format!(
        "pub static COS: [i16; {h}] = [{}];\npub static SIN: [i16; {h}] = [{}];\n\
         pub const FORWARD_HASH: u32 = {forward};\npub const RFORWARD_HASH: u32 = {rforward};\n",
        list(&cos),
        list(&sin),
        h = n / 2
    )
}
