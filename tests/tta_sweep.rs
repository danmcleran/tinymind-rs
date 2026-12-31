// tinymind (C++) v24.0's integer test-time adaptation: QTtaCalibrator and
// QTtaAdapter on the three layers they take. tests/golden/tta/stdout.txt is
// the output of scripts/cpp/tta_sweep.cpp, which draws the same layers and
// frames from the same generator in the same order;
// scripts/compare-with-cpp.sh rebuilds it and checks the golden is current.
// See that program for what the cases cover.

mod common;

use std::fmt::Write as _;

use tinymind::int8::{
    QConv2DPerChannel, QDepthwiseConv2D, QPointwiseConv2DPerChannel, QTtaAdapter, QTtaCalibrator,
    QTtaTargets, Requantizer, TtaLayer,
};

/// The state, and the C++ `gLimit`: whether to draw the "limit" cases.
struct Rng(u32, bool);

impl Rng {
    /// The C++ `nearEnd`: within 2^0 to 2^(bits - 1) of an end of `i32`.
    fn near_end(&mut self, bits: u32) -> i32 {
        let high = self.draw(2) != 0;
        let below = self.draw(bits);
        let within = self.draw(1 << below) as i32;
        if high {
            i32::MAX - within
        } else {
            i32::MIN + within
        }
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn draw(&mut self, n: u32) -> u32 {
        (self.next_u32() >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
}

fn clamp8(v: i32) -> i8 {
    v.clamp(-128, 127) as i8
}

fn fnv(v: &[i8]) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for &b in v {
        h ^= u32::from(b as u8);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn print_adapter<const CH: usize, const OH: usize, const OW: usize, const STEP: usize>(
    out: &mut String,
    name: &str,
    what: &str,
    tta: &QTtaAdapter<'_, CH, OH, OW, STEP>,
) {
    for c in 0..CH {
        let rq = &tta.requantizers[c];
        writeln!(
            out,
            "{name} {what} c={c} mean={} var={} a={} m={} s={} b={}",
            tta.mean_q16[c],
            tta.var_q8[c],
            tta.scale_q16(c),
            rq.multiplier,
            rq.shift,
            tta.biases[c]
        )
        .unwrap();
    }
}

/// The C++ `anySize`: up to 2^bits in magnitude, either sign, every bit width
/// alike.
fn any_size(rng: &mut Rng, bits: u32) -> i64 {
    let width = rng.draw(bits + 1);
    let high = rng.next_u32();
    let low = rng.next_u32();
    let word = (u64::from(high) << 32) | u64::from(low);
    let magnitude = (word >> (63 - width) >> 1) as i64;
    if rng.draw(2) != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// The C++ `statistics`: accumulators and running means anywhere in `i32`,
/// targets beyond it.
fn statistics<const H: usize, const W: usize, const C: usize, const STEP: usize>(
    rng: &mut Rng,
    out: &mut String,
    trials: u32,
) {
    let weights = [[127i8; C]];
    let rqs = [Requantizer {
        multiplier: 1 << 30,
        shift: 10,
        zero_point: 0,
        qmin: -128,
        qmax: 127,
    }];
    writeln!(out, "== statistics {H}x{W}x{C} step={STEP}").unwrap();
    let mut x = vec![[[0i8; C]; W]; H];
    let x: &mut [[[i8; C]; W]; H] = x.as_mut_slice().try_into().unwrap();
    for _ in 0..trials {
        let bias = any_size(rng, 32).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let biases = [bias];
        let layer = QPointwiseConv2DPerChannel::<C, 1> {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: rng.range(-128, 127) as i8,
            requantizers: &rqs,
        };
        let center = rng.range(-128, 127);
        let spread = rng.draw(256) as i32;
        for pixel in x.as_flattened_mut() {
            *pixel = [clamp8(center + rng.range(-spread, spread)); C];
        }
        let mut calib = QTtaCalibrator::<1, H, W, STEP>::new();
        calib.observe(&layer, x);
        writeln!(
            out,
            "calib mean={} var={}",
            calib.targets.mean_q16[0], calib.targets.var_q8[0]
        )
        .unwrap();
        let mean = any_size(rng, 62);
        let targets = QTtaTargets {
            mean_q16: [mean],
            var_q8: [any_size(rng, 62)],
        };
        let mut tta = QTtaAdapter::<1, H, W, STEP>::new(&rqs, Some(&biases), &targets, 0);
        print_adapter(out, "statistics", "init", &tta);
        tta.observe(&layer, x);
        tta.update();
        print_adapter(out, "statistics", "observed", &tta);
    }
}

/// The C++ `rails`: the sum of the squared deviations is past 2^64 even around
/// their mean.
fn rails<const H: usize, const W: usize, const C: usize>(out: &mut String) {
    let weights = [[127i8; C]];
    let rqs = [Requantizer {
        multiplier: 1 << 30,
        shift: 10,
        zero_point: 0,
        qmin: -128,
        qmax: 127,
    }];
    let layer = QPointwiseConv2DPerChannel::<C, 1> {
        weights: &weights,
        biases: None,
        input_zero_point: 0,
        requantizers: &rqs,
    };
    let mut x = vec![[[127i8; C]; W]; H];
    let x: &mut [[[i8; C]; W]; H] = x.as_mut_slice().try_into().unwrap();
    for pixel in x.as_flattened_mut().iter_mut().skip(1).step_by(2) {
        *pixel = [-128; C];
    }
    let mut calib = QTtaCalibrator::<1, H, W>::new();
    calib.observe(&layer, x);
    writeln!(
        out,
        "rails {H}x{W}x{C} mean={} var={}",
        calib.targets.mean_q16[0], calib.targets.var_q8[0]
    )
    .unwrap();
}

/// A frame around the zero point: noise in [-spread, spread], times
/// gain4 / 4 (truncated), plus offset.
fn frame(rng: &mut Rng, x: &mut [i8], zp: i8, spread: i32, gain4: i32, offset: i32) {
    for v in x {
        let noise = rng.range(-spread, spread);
        *v = clamp8(i32::from(zp) + noise * gain4 / 4 + offset);
    }
}

struct Case {
    name: &'static str,
    gain4: i32,
    offset: i32,
    momentum: u32,
    biases: bool,
}

/// Biases and requantizers, drawn as the C++ draws them.
fn parameters<const CH: usize>(rng: &mut Rng) -> ([i32; CH], [Requantizer; CH]) {
    let mut biases = [0i32; CH];
    for b in &mut biases {
        *b = if rng.1 && rng.draw(4) != 0 {
            rng.near_end(20)
        } else {
            rng.range(-5000, 5000)
        };
    }
    let mut rqs = [Requantizer {
        multiplier: 0,
        shift: 0,
        zero_point: 0,
        qmin: -128,
        qmax: 127,
    }; CH];
    for r in &mut rqs {
        r.multiplier = ((1u32 << 30) + (rng.draw(1 << 24) << 6)) as i32;
        r.shift = rng.range(8, 12);
        r.zero_point = rng.range(-10, 10) as i8;
    }
    (biases, rqs)
}

/// Calibrate on five clean frames, adapt over six drifted ones, reset.
#[allow(clippy::too_many_arguments)]
fn run<
    L: TtaLayer<CH>,
    const CH: usize,
    const C: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
    const STEP: usize,
>(
    rng: &mut Rng,
    out: &mut String,
    case: &Case,
    layer: &L,
    zp: i8,
    rqs: &[Requantizer; CH],
    biases: Option<&[i32; CH]>,
    forward: impl Fn(&[Requantizer; CH], &[i32; CH], &[[[i8; C]; W]; H]) -> u32,
) {
    let name = case.name;
    writeln!(
        out,
        "== {name} step={STEP} gain4={} offset={} momentum={} biases={}",
        case.gain4,
        case.offset,
        case.momentum,
        u8::from(case.biases)
    )
    .unwrap();
    let mut x = [[[0i8; C]; W]; H];
    let mut calib = QTtaCalibrator::<CH, OH, OW, STEP>::new();
    for _ in 0..5 {
        frame(rng, x.as_flattened_mut().as_flattened_mut(), zp, 40, 4, 0);
        calib.observe(layer, &x);
    }
    for c in 0..CH {
        writeln!(
            out,
            "{name} target c={c} mean={} var={} frames={}",
            calib.targets.mean_q16[c], calib.targets.var_q8[c], calib.frames
        )
        .unwrap();
    }
    let targets = calib.targets;
    let mut tta = QTtaAdapter::<CH, OH, OW, STEP>::new(rqs, biases, &targets, case.momentum);
    for f in 0..6 {
        frame(
            rng,
            x.as_flattened_mut().as_flattened_mut(),
            zp,
            40,
            case.gain4,
            case.offset,
        );
        tta.observe(layer, &x);
        tta.update();
        let hash = forward(&tta.requantizers, &tta.biases, &x);
        print_adapter(out, name, &format!("frame{f}"), &tta);
        writeln!(out, "{name} frame{f} out=0x{hash:08X}").unwrap();
    }
    tta.reset();
    print_adapter(out, name, "reset", &tta);
}

#[allow(clippy::too_many_arguments)]
fn conv<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
    const STEP: usize,
>(
    rng: &mut Rng,
    out: &mut String,
    case: Case,
) {
    let zp = rng.range(-20, 20) as i8;
    let mut weights = [[[[0i8; C]; KW]; KH]; F];
    for w in weights
        .as_flattened_mut()
        .as_flattened_mut()
        .as_flattened_mut()
    {
        *w = rng.range(-127, 127) as i8;
    }
    let (biases, rqs) = parameters::<F>(rng);
    let used = case.biases.then_some(&biases);
    let layer = QConv2DPerChannel::<C, KH, KW, F, SH, SW, PT, PB, PL, PR> {
        weights: &weights,
        biases: used,
        input_zero_point: zp,
        requantizers: &rqs,
    };
    run::<_, F, C, H, W, OH, OW, STEP>(rng, out, &case, &layer, zp, &rqs, used, |rq, b, x| {
        let adapted = QConv2DPerChannel {
            requantizers: rq,
            biases: Some(b),
            ..layer
        };
        let mut y = [[[0x55i8; F]; OW]; OH];
        adapted.forward(x, &mut y);
        fnv(y.as_flattened().as_flattened())
    });
}

#[allow(clippy::too_many_arguments)]
fn depthwise<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const SH: usize,
    const SW: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
    const STEP: usize,
>(
    rng: &mut Rng,
    out: &mut String,
    case: Case,
) {
    let zp = rng.range(-20, 20) as i8;
    let mut weights = [[[0i8; KW]; KH]; C];
    for w in weights.as_flattened_mut().as_flattened_mut() {
        *w = rng.range(-127, 127) as i8;
    }
    let (biases, rqs) = parameters::<C>(rng);
    let used = case.biases.then_some(&biases);
    let layer = QDepthwiseConv2D::<C, KH, KW, SH, SW, PT, PB, PL, PR> {
        weights: &weights,
        biases: used,
        input_zero_point: zp,
        requantizers: &rqs,
    };
    run::<_, C, C, H, W, OH, OW, STEP>(rng, out, &case, &layer, zp, &rqs, used, |rq, b, x| {
        let adapted = QDepthwiseConv2D {
            requantizers: rq,
            biases: Some(b),
            ..layer
        };
        let mut y = [[[0x55i8; C]; OW]; OH];
        adapted.forward(x, &mut y);
        fnv(y.as_flattened().as_flattened())
    });
}

fn pointwise<const C: usize, const F: usize, const H: usize, const W: usize, const STEP: usize>(
    rng: &mut Rng,
    out: &mut String,
    case: Case,
) {
    let zp = rng.range(-20, 20) as i8;
    let mut weights = [[0i8; C]; F];
    for w in weights.as_flattened_mut() {
        *w = rng.range(-127, 127) as i8;
    }
    let (biases, rqs) = parameters::<F>(rng);
    let used = case.biases.then_some(&biases);
    let layer = QPointwiseConv2DPerChannel::<C, F> {
        weights: &weights,
        biases: used,
        input_zero_point: zp,
        requantizers: &rqs,
    };
    run::<_, F, C, H, W, H, W, STEP>(rng, out, &case, &layer, zp, &rqs, used, |rq, b, x| {
        let adapted = QPointwiseConv2DPerChannel {
            requantizers: rq,
            biases: Some(b),
            ..layer
        };
        let mut y = [[[0x55i8; F]; W]; H];
        adapted.forward(x, &mut y);
        fnv(y.as_flattened().as_flattened())
    });
}

/// The C++ program's edge block: statistics and targets set directly.
fn edges(rng: &mut Rng, out: &mut String) {
    out.push_str("== edges\n");
    let mut weights = [[0i8; 3]; 4];
    for w in weights.as_flattened_mut() {
        *w = rng.range(-127, 127) as i8;
    }
    let biases = [i32::MAX - (1 << 20), i32::MIN + (1 << 20), 1000, -1000];
    let multipliers = [
        i32::MAX,
        1 << 30,
        1 << 30,
        (1 << 30) + ((1 << 30) - (1 << 15)),
    ];
    let shifts = [3, 30, -29, 10];
    let rqs: [Requantizer; 4] = core::array::from_fn(|c| Requantizer {
        multiplier: multipliers[c],
        shift: shifts[c],
        zero_point: 3,
        qmin: -100,
        qmax: 90,
    });
    let layer = QPointwiseConv2DPerChannel::<3, 4> {
        weights: &weights,
        biases: Some(&biases),
        input_zero_point: -3,
        requantizers: &rqs,
    };
    // (target mean, target var, running mean, running var)
    let cases: [(i64, i64, i64, i64); 19] = [
        (0, 0, 0, 100),
        (0, -5, 0, 100),
        (65536 * 100, 100, 65536 * 50, 0),
        (65536 * 7, 100, -65536 * 7, 100),
        (0, 1000, 0, 999),
        (0, 7, 0, 6),
        (0, 1 << 40, 0, 1 << 20),
        (0, 1 << 20, 0, 1 << 40),
        (0, 1 << 20, 0, 1 << 27),
        (0, 1 << 62, 0, 3),
        (0, (1 << 62) + 12345, 0, 1 << 61),
        (0, 1 << 40, 0, (1 << 34) + 77),
        (0, 1 << 40, 0, (1 << 34) + (1 << 33)),
        (0, 1 << 20, 0, (1 << 20) - 32),
        (1 << 46, 400, -(1 << 46), 25),
        (-(1 << 46), 25, 1 << 46, 400),
        (-123_456_789, 3000, 987_654_321, 5000),
        (123_456_789, 64, -987_654_321, 1),
        (0, 2_121_462_219, 0, 150_225_369_487),
    ];
    for (index, &(target_mean, target_var, running_mean, running_var)) in cases.iter().enumerate() {
        let targets = QTtaTargets {
            mean_q16: [target_mean; 4],
            var_q8: [target_var; 4],
        };
        let mut tta = QTtaAdapter::<4, 2, 2>::new(&rqs, Some(&biases), &targets, 7);
        tta.mean_q16 = [running_mean; 4];
        tta.var_q8 = [running_var; 4];
        tta.update();
        print_adapter(out, "edge", &format!("case{index}"), &tta);
    }

    // A non-positive multiplier keeps its source parameters.
    let negative: [Requantizer; 4] = core::array::from_fn(|c| Requantizer {
        multiplier: if c % 2 == 0 { 0 } else { -(1 << 30) },
        ..rqs[c]
    });
    let targets = QTtaTargets {
        mean_q16: [65536 * 9; 4],
        var_q8: [400; 4],
    };
    let mut keep = QTtaAdapter::<4, 2, 2>::new(&negative, Some(&biases), &targets, 2);
    keep.var_q8 = [100; 4];
    keep.update();
    print_adapter(out, "edge", "nonpositive", &keep);

    // Statistics far from the running mean, which is limited to `i32`.
    let mut x = [[[0i8; 3]; 2]; 2];
    for v in x.as_flattened_mut().as_flattened_mut() {
        *v = rng.range(-128, 127) as i8;
    }
    let mut tta = QTtaAdapter::<4, 2, 2>::new(&rqs, Some(&biases), &targets, 7);
    tta.mean_q16 = [1 << 61, -(1 << 61), (1 << 47) + 3, -(1 << 45)];
    for f in 0..3 {
        tta.observe(&layer, &x);
        print_adapter(out, "edge", &format!("far{f}"), &tta);
    }

    // A calibrator over one frame, then over a frame far from the first.
    let mut calib = QTtaCalibrator::<4, 2, 2>::new();
    calib.observe(&layer, &x);
    for v in x.as_flattened_mut().as_flattened_mut() {
        *v = *v / 2 + 60;
    }
    calib.observe(&layer, &x);
    for c in 0..4 {
        writeln!(
            out,
            "edge calib c={c} mean={} var={} frames={}",
            calib.targets.mean_q16[c], calib.targets.var_q8[c], calib.frames
        )
        .unwrap();
    }

    // A wide spread with a small mean: E[d^2] in [2^54, 2^55), exact.
    let wide_weights = [[127i8; 10000]; 1];
    let wide_input = [[[127i8; 10000]], [[-128i8; 10000]]];
    let wide_rq = [rqs[0]];
    let wide = QPointwiseConv2DPerChannel::<10000, 1> {
        weights: &wide_weights,
        biases: None,
        input_zero_point: 0,
        requantizers: &wide_rq,
    };
    let wide_targets = QTtaTargets {
        mean_q16: [0],
        var_q8: [1],
    };
    let mut wide_tta = QTtaAdapter::<1, 2, 1>::new(&wide_rq, None, &wide_targets, 0);
    wide_tta.observe(&wide, &wide_input);
    print_adapter(out, "edge", "wide", &wide_tta);
}

fn sweep() -> String {
    let mut rng = Rng(0x5EED_0027, false);
    let rng = &mut rng;
    let mut out = String::new();
    let out = &mut out;
    let case = |name, gain4, offset, momentum, biases| Case {
        name,
        gain4,
        offset,
        momentum,
        biases,
    };
    conv::<3, 3, 3, 4, 1, 1, 1, 1, 1, 1, 8, 8, 8, 8, 1>(rng, out, case("conv3x3", 6, 25, 3, true));
    conv::<2, 3, 2, 3, 2, 1, 0, 1, 1, 0, 7, 6, 3, 6, 2>(
        rng,
        out,
        case("conv_strided", 2, -30, 0, true),
    );
    conv::<4, 1, 3, 5, 1, 1, 0, 0, 1, 1, 5, 5, 5, 5, 3>(rng, out, case("conv1x3", 9, 10, 7, false));
    depthwise::<5, 3, 3, 2, 2, 1, 1, 1, 1, 9, 8, 5, 4, 1>(
        rng,
        out,
        case("depthwise", 3, -15, 31, true),
    );
    depthwise::<3, 3, 3, 1, 1, 0, 0, 0, 0, 6, 6, 4, 4, 3>(
        rng,
        out,
        case("depthwise_step3", 7, 40, 2, false),
    );
    pointwise::<6, 5, 5, 4, 1>(rng, out, case("pointwise", 5, -50, 5, true));
    pointwise::<3, 2, 2, 2, 3>(rng, out, case("pointwise_two_samples", 1, 5, 1, true));
    edges(rng, out);

    // Sums past the ends of `i32`.
    rng.1 = true;
    conv::<3, 3, 3, 4, 1, 1, 1, 1, 1, 1, 8, 8, 8, 8, 1>(
        rng,
        out,
        case("limit_conv3x3", 6, 25, 3, true),
    );
    depthwise::<5, 3, 3, 2, 2, 1, 1, 1, 1, 9, 8, 5, 4, 1>(
        rng,
        out,
        case("limit_depthwise", 3, -15, 4, true),
    );
    pointwise::<6, 5, 5, 4, 1>(rng, out, case("limit_pointwise", 5, -50, 5, true));

    // Means and variances of every size (tinymind (C++) #451).
    statistics::<1, 2, 40, 1>(rng, out, 40);
    statistics::<1, 3, 6200, 1>(rng, out, 40);
    statistics::<2, 2, 13000, 1>(rng, out, 40);
    statistics::<5, 7, 700, 1>(rng, out, 40);
    statistics::<6, 6, 9000, 5>(rng, out, 30);
    statistics::<16, 16, 3, 2>(rng, out, 30);
    rails::<512, 2, 11000>(out);
    rails::<279, 3, 11500>(out);
    rails::<7, 1, 60000>(out);
    rails::<65, 1, 60000>(out);
    std::mem::take(out)
}

#[test]
fn tta_matches_the_cpp_sweep() {
    let out = sweep();
    let golden = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/tta/stdout.txt"
    ))
    .unwrap();
    common::assert_same("tta stdout.txt", out.as_bytes(), &golden);
}

/// Accumulators that alternate between `k` and `k + 2`, against a constant
/// `k + 1`, for `k` over almost all of `i32` (suggested by Emanuel Martinez).
/// The two channels have the same mean, so only the variance tells them
/// apart: it is 1 and 0 whatever `k` is, and only the first one is adapted.
/// The expected values are stated here, not taken from the C++: up to 0.6.2
/// both libraries measured a variance of 0 for a large `k`, and agreed.
#[test]
fn an_offset_does_not_change_the_variance() {
    /// Enough inputs of 255 times 127 to come near the ends of `i32`.
    const C: usize = 66_000;
    type Row = [[i8; C]; 40];
    const SOURCE: [Requantizer; 1] = [Requantizer {
        multiplier: 1 << 30,
        shift: 3,
        zero_point: 0,
        qmin: -128,
        qmax: 127,
    }];

    /// The first `n` inputs of a pixel add up to `k`; the last one, of weight
    /// 1, adds `even` or `odd`.
    fn fill(row: &mut Row, n: usize, even: i8, odd: i8) {
        for (p, pixel) in row.iter_mut().enumerate() {
            pixel[..n].fill(127);
            pixel[C - 1] = -128 + if p % 2 == 0 { even } else { odd };
        }
    }

    // On the heap: 2.6 MB, more than a test thread's stack.
    let mut row: Box<Row> = vec![[-128i8; C]; 40].into_boxed_slice().try_into().unwrap();
    let counts = [0, 1, 2, 7, 31, 32, 33, 34, 40, 64, 100, 257, 1000]
        .into_iter()
        .chain((2000..C).step_by(8000))
        .chain([C - 1]);
    for n in counts {
        for sign in [1i8, -1] {
            let mut weights = [[127 * sign; C]; 1];
            weights[0][C - 1] = 1;
            let layer = QPointwiseConv2DPerChannel::<C, 1> {
                weights: &weights,
                biases: None,
                input_zero_point: -128,
                requantizers: &SOURCE,
            };
            let k = 255 * 127 * n as i64 * i64::from(sign);

            // 1 is 256 in Q8. A frame with twice the deviations, seen by an
            // adapter on these targets, halves the channel's scale.
            for (even, odd, variance, scale) in [(0, 2, 256, 32768), (1, 1, 0, 0)] {
                let mut clean = QTtaCalibrator::<1, 1, 40>::new();
                fill(&mut row, n, even, odd);
                clean.observe(&layer, std::array::from_ref(&*row));
                assert_eq!(clean.targets.mean_q16, [(k + 1) << 16], "mean at {k}");
                assert_eq!(clean.targets.var_q8, [variance], "variance at {k}");

                let mut tta = QTtaAdapter::<1, 1, 40>::new(&SOURCE, None, &clean.targets, 0);
                fill(&mut row, n, 0, 4);
                tta.observe(&layer, std::array::from_ref(&*row));
                tta.update();
                assert_eq!(tta.var_q8, [1024], "running variance at {k}");
                assert_eq!(tta.scale_q16(0), scale, "scale at {k}");
                assert_eq!(tta.requantizers != SOURCE, variance > 0, "adapted at {k}");
            }
        }
    }
}
