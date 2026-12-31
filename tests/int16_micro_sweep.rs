// Sweep of TFLite Micro's int16 activations and softmax tables
// (`int16x8::sigmoid_int16`, `tanh_int16`, `QSoftmax::forward_micro` and
// their `calibration` builders) against tinymind (C++) v22.0's
// `qSigmoidInt16`, `qTanhInt16`, `QSoftmaxInt16MicroTables` and builders.
// tests/golden/int16_micro/stdout.txt is the output of
// scripts/cpp/int16_micro_sweep.cpp (scripts/compare-with-cpp.sh rebuilds
// it and diffs it with the golden). Its TFLM cases come from tinymind's
// unit_test/quantization/qint16_micro_golden.hpp (TFLite Micro's outputs):
// the C++ program prints their inputs, which this test reads back, and how
// many of its outputs differ from TFLM's, which must be 0.
#![cfg(feature = "std")]

mod common;

use std::fmt::Write;

use tinymind::int16x8::calibration::{
    build_sigmoid_int16_params, build_sigmoid_int16_table, build_softmax, build_tanh_int16_params,
};
use tinymind::int16x8::{InputRescale, QSoftmax, sigmoid_int16, tanh_int16};

const GOLDEN: &str = include_str!("golden/int16_micro/stdout.txt");

const FNV_BASIS: u64 = 0xCBF2_9CE4_8422_2325;

fn fnv(mut h: u64, v: i16) -> u64 {
    for b in v.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// The C++ program's generator.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// A draw in `[0, n)`, from the high bits.
    fn pick(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }
}

/// The golden's block for a TFLM case: its header line's fields and the
/// `in:out` pairs that follow it.
struct Case {
    scale_bits: u32,
    features: usize,
    inputs: Vec<i16>,
    mismatch_line: String,
}

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    line.split_whitespace()
        .find_map(|w| w.strip_prefix(key))
        .unwrap_or_else(|| panic!("no {key} in {line:?}"))
}

fn tflm_case(name: &str) -> Case {
    let mut lines = GOLDEN
        .lines()
        .skip_while(|l| !l.starts_with(&format!("tflm {name} ")));
    let header = lines
        .next()
        .unwrap_or_else(|| panic!("no tflm {name} in the golden"));
    let scale_bits = u32::from_str_radix(field(header, "scale=0x"), 16).unwrap();
    let features = header
        .split_whitespace()
        .find_map(|w| w.strip_prefix("features="))
        .map_or(1, |f| f.parse().unwrap());
    let mut inputs = Vec::new();
    let mut mismatch_line = String::new();
    for line in lines {
        if line.starts_with("  mismatches_vs_tflm") {
            mismatch_line = line.to_string();
            break;
        }
        for pair in line.split_whitespace().filter(|w| w.contains(':')) {
            inputs.push(pair.split(':').next().unwrap().parse().unwrap());
        }
    }
    Case {
        scale_bits,
        features,
        inputs,
        mismatch_line,
    }
}

fn exhaustive(out: &mut String, name: &str, rescale: InputRescale) {
    let InputRescale {
        multiplier: m,
        shift: s,
    } = rescale;
    let (mut hs, mut ht) = (FNV_BASIS, FNV_BASIS);
    for v in i16::MIN..=i16::MAX {
        hs = fnv(hs, sigmoid_int16(v, rescale));
        ht = fnv(ht, tanh_int16(v, rescale));
    }
    writeln!(
        out,
        "every {name} m={m} s={s} sigmoid={hs:016x} tanh={ht:016x}"
    )
    .unwrap();
    let at: [i16; 16] = [
        -32768, -20000, -4096, -1537, -512, -100, -1, 0, 1, 99, 511, 1536, 4097, 12345, 30000,
        32767,
    ];
    write!(out, "  at").unwrap();
    for x in at {
        write!(
            out,
            " {x}:{}/{}",
            sigmoid_int16(x, rescale),
            tanh_int16(x, rescale)
        )
        .unwrap();
    }
    writeln!(out).unwrap();
}

fn activation_case(out: &mut String, name: &str, sigmoid: bool) {
    let case = tflm_case(name);
    let scale = f32::from_bits(case.scale_bits);
    let rescale = if sigmoid {
        build_sigmoid_int16_params(scale).unwrap()
    } else {
        build_tanh_int16_params(scale).unwrap()
    };
    let InputRescale {
        multiplier: m,
        shift: s,
    } = rescale;
    let n = case.inputs.len();
    writeln!(
        out,
        "tflm {name} scale=0x{:08X} m={m} s={s} n={n}",
        case.scale_bits
    )
    .unwrap();
    for (i, &x) in case.inputs.iter().enumerate() {
        let got = if sigmoid {
            sigmoid_int16(x, rescale)
        } else {
            tanh_int16(x, rescale)
        };
        write!(out, "{}{x}:{got}", if i % 16 == 0 { "  " } else { " " }).unwrap();
        if i % 16 == 15 || i + 1 == n {
            writeln!(out).unwrap();
        }
    }
    // The C++ outputs equal TFLM's (the golden's line, checked here); the
    // lines above check that ours equal the C++'s.
    assert_eq!(case.mismatch_line, "  mismatches_vs_tflm=0", "{name}");
    writeln!(out, "{}", case.mismatch_line).unwrap();
}

/// One row of `F` values through both tables.
fn rows<const F: usize>(softmax: &QSoftmax, x: &[i16]) -> ([i16; F], [i16; F]) {
    let row: [i16; F] = x.try_into().unwrap();
    let (mut micro, mut tflite) = ([0i16; F], [0i16; F]);
    softmax.forward_micro(&row, &mut micro);
    softmax.forward(&row, &mut tflite);
    (micro, tflite)
}

fn softmax_case<const F: usize>(out: &mut String, name: &str) {
    let case = tflm_case(name);
    assert_eq!(case.features, F, "{name}");
    let softmax = build_softmax(f64::from(f32::from_bits(case.scale_bits)), 1.0).unwrap();
    let n_rows = case.inputs.len() / F;
    writeln!(
        out,
        "tflm {name} scale=0x{:08X} features={F} rows={n_rows} m={} s={}",
        case.scale_bits, softmax.input_multiplier, softmax.input_shift
    )
    .unwrap();
    // TFLM's outputs are the micro ones (asserted below), so the TFLite
    // tables miss TFLM wherever they differ from them.
    let mut tflite_misses = 0;
    for x in case.inputs.chunks(F) {
        let (micro, tflite) = rows::<F>(&softmax, x);
        write!(out, "  row").unwrap();
        for (xi, yi) in x.iter().zip(micro) {
            write!(out, " {xi}:{yi}").unwrap();
        }
        writeln!(out).unwrap();
        tflite_misses += micro.iter().zip(tflite).filter(|&(a, b)| *a != b).count();
    }
    assert!(
        case.mismatch_line
            .starts_with("  mismatches_vs_tflm micro=0 "),
        "{name}: {}",
        case.mismatch_line
    );
    writeln!(
        out,
        "  mismatches_vs_tflm micro=0 tflite_tables={tflite_misses}"
    )
    .unwrap();
}

fn random_softmax<const F: usize>(out: &mut String, rng: &mut Lcg, n: usize) {
    for _ in 0..n {
        let scale = (1 + rng.pick(1000)) as f32 * 1e-5;
        let softmax = build_softmax(f64::from(scale), 1.0).unwrap();
        let spread = 1 + rng.pick(65535) as i32;
        let x: Vec<i16> = (0..F)
            .map(|_| (rng.pick(spread as u32) as i32 - spread / 2) as i16)
            .collect();
        let (a, b) = rows::<F>(&softmax, &x);
        let ha = a.iter().fold(FNV_BASIS, |h, &v| fnv(h, v));
        let hb = b.iter().fold(FNV_BASIS, |h, &v| fnv(h, v));
        let differ = a.iter().zip(b).filter(|&(p, q)| *p != q).count();
        writeln!(
            out,
            "softmax F={F} scale=0x{:08X} spread={spread} m={} s={} micro={ha:016x} tflite={hb:016x} differ={differ}",
            scale.to_bits(),
            softmax.input_multiplier,
            softmax.input_shift
        )
        .unwrap();
    }
}

// 0.000274666585 is the C++ unit test's literal, kept as written.
#[allow(clippy::excessive_precision)]
fn sweep() -> String {
    let mut out = String::new();

    let table = build_sigmoid_int16_table();
    write!(out, "sigmoid_table").unwrap();
    for v in table {
        write!(out, " {v}").unwrap();
    }
    writeln!(out).unwrap();
    // The C++ builder equals its constant (the golden says so); ours
    // equals the C++ builder (the line above) and our constant
    // (int16x8::calibration's unit tests); the constants are extracted from
    // the C++ header by scripts/extract-luts.py, which CI reruns.
    let line = GOLDEN
        .lines()
        .find(|l| l.starts_with("sigmoid_table_vs_constant"))
        .unwrap();
    assert_eq!(line, "sigmoid_table_vs_constant differ=0");
    writeln!(out, "{line}").unwrap();

    // The softmax tables are built in f32 with expf, so the golden says only
    // whether the C++ builder gives the constants (glibc 2.41 changed expf);
    // the unit tests compare ours with our constants.
    let line = GOLDEN
        .lines()
        .find(|l| l.starts_with("softmax_micro_tables_vs_constants"))
        .unwrap();
    assert_eq!(line, "softmax_micro_tables_vs_constants differ=0/0");
    writeln!(out, "{line}").unwrap();
    // The two entries where TFLM's reciprocal table differs from TFLite's
    // (micro / tflite), as the golden lists them.
    let line = GOLDEN
        .lines()
        .find(|l| l.starts_with("softmax_micro_vs_tflite_reciprocal"))
        .unwrap();
    writeln!(out, "{line}").unwrap();

    let golden_cases = [
        "sigmoid0", "sigmoid1", "sigmoid2", "sigmoid3", "tanh4", "tanh5", "tanh6", "tanh7",
    ];
    let mut scales: Vec<u32> = golden_cases
        .iter()
        .map(|c| tflm_case(c).scale_bits)
        .collect();
    scales.extend([
        (1.0f32 / 4096.0).to_bits(),
        (1.0f32 / 2048.0).to_bits(),
        0.000_274_666_585f32.to_bits(),
    ]);
    let mut rng = Lcg(0x16A1_C0DE);
    // 2^-20 to 2^-3, by halving as the C++ does.
    for e in (3..=20).rev() {
        let mut p = 1.0f32;
        for _ in 0..e {
            p /= 2.0;
        }
        scales.push(p.to_bits());
    }
    while scales.len() < 64 {
        let mantissa = 1.0f32 + rng.pick(1 << 20) as f32 / (1u32 << 20) as f32;
        let mut s = mantissa;
        let e = 4 + rng.pick(17);
        for _ in 0..e {
            s /= 2.0;
        }
        scales.push(s.to_bits());
    }
    for &bits in &scales {
        let scale = f32::from_bits(bits);
        let InputRescale {
            multiplier: sm,
            shift: ss,
        } = build_sigmoid_int16_params(scale).unwrap();
        let InputRescale {
            multiplier: tm,
            shift: ts,
        } = build_tanh_int16_params(scale).unwrap();
        writeln!(
            out,
            "params scale=0x{bits:08X} sigmoid={sm},{ss} tanh={tm},{ts}"
        )
        .unwrap();
    }

    let forms = [
        (3, 0),
        (6, 0),
        (16384, 1),
        (24576, 12),
        (32767, 15),
        (20000, 3),
        (17000, 30),
        (1, 0),
        (32767, 0),
        (1, 30),
    ];
    for (multiplier, shift) in forms {
        let rescale = InputRescale { multiplier, shift };
        exhaustive(&mut out, "form", rescale);
    }
    for _ in 0..12 {
        let rescale = InputRescale {
            multiplier: 1 + rng.pick(32767) as i32,
            shift: rng.pick(31) as i32,
        };
        exhaustive(&mut out, "random", rescale);
    }

    for name in &golden_cases[..4] {
        activation_case(&mut out, name, true);
    }
    for name in &golden_cases[4..] {
        activation_case(&mut out, name, false);
    }

    softmax_case::<10>(&mut out, "softmax0");
    softmax_case::<37>(&mut out, "softmax1");
    softmax_case::<5>(&mut out, "softmax2");

    random_softmax::<4>(&mut out, &mut rng, 40);
    random_softmax::<10>(&mut out, &mut rng, 40);
    random_softmax::<33>(&mut out, &mut rng, 40);

    let any_scales = [
        1,
        0x0DA2_4260,
        2.5f32.to_bits(),
        2.7f32.to_bits(),
        4f32.to_bits(),
        5.25f32.to_bits(),
        5.5f32.to_bits(),
        174_763f32.to_bits(),
        0x7F61_B1E6,
        f32::INFINITY.to_bits(),
        0,
        (-1f32).to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0x7FC0_0000,
    ];
    for bits in any_scales {
        let sigmoid = build_sigmoid_int16_params(f32::from_bits(bits));
        let tanh = build_tanh_int16_params(f32::from_bits(bits));
        assert_eq!(sigmoid.is_err(), tanh.is_err());
        let (Ok(sigmoid), Ok(tanh)) = (sigmoid, tanh) else {
            writeln!(out, "params scale=0x{bits:08X} refused").unwrap();
            continue;
        };
        writeln!(
            out,
            "params scale=0x{bits:08X} sigmoid={},{} tanh={},{}",
            sigmoid.multiplier, sigmoid.shift, tanh.multiplier, tanh.shift
        )
        .unwrap();
        exhaustive(&mut out, "scale", sigmoid);
    }
    let any_shifts = [i32::MIN, -1, 0, 1, 8, 16, 24, 30, 31, 32, i32::MAX];
    let any_multipliers = [
        i32::MIN,
        -i32::MAX,
        -32769,
        -32768,
        -1,
        0,
        32767,
        32768,
        65535,
        65536,
        i32::MAX,
    ];
    for m in any_multipliers {
        exhaustive(
            &mut out,
            "any",
            InputRescale {
                multiplier: m,
                shift: any_shifts[rng.pick(11) as usize],
            },
        );
        exhaustive(
            &mut out,
            "any",
            InputRescale {
                multiplier: m,
                shift: 31,
            },
        );
    }
    for _ in 0..24 {
        let high = rng.pick(1 << 16);
        let m = ((high << 16) | rng.pick(1 << 16)) as i32;
        let m = m >> rng.pick(18);
        exhaustive(
            &mut out,
            "any",
            InputRescale {
                multiplier: m,
                shift: any_shifts[rng.pick(11) as usize],
            },
        );
    }
    out
}

#[test]
fn int16_micro_matches_cpp_golden() {
    common::assert_same(
        "int16_micro stdout.txt",
        sweep().as_bytes(),
        GOLDEN.as_bytes(),
    );
}
