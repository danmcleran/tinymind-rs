// tinymind (C++) v24.0's TFLite elementwise layers: QSub, QSubBroadcast,
// QMinMaxBroadcast, QReduceMax, QArgMax, QPRelu and QPad2D's channel padding.
// tests/golden/elementwise/stdout.txt is the output of
// scripts/cpp/elementwise_sweep.cpp, which draws the same parameters and
// inputs from the same generator, in the same order;
// scripts/compare-with-cpp.sh rebuilds it and checks the golden is current.
// See that program for what the cases cover.

// The calibrated subtractions need the `std` feature (calibration::build_add).
#![cfg(feature = "std")]

use std::collections::HashSet;
use std::fmt::Write as _;

use tinymind::int8::calibration::build_add;
use tinymind::int8::{
    QArgMax, QMinMaxBroadcast, QPRelu, QPad2D, QReduceMax, QSub, QSubBroadcast, Quantization,
    Requantizer,
};

struct Rng(u32);

impl Rng {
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
    fn i8(&mut self) -> i8 {
        self.range(-128, 127) as i8
    }
    fn multiplier(&mut self) -> i32 {
        ((1u32 << 30) + (self.draw(1 << 24) << 6)) as i32
    }
    fn scale(&mut self) -> f32 {
        let m = (1 + self.draw(1 << 16)) as f32;
        m * 2f32.powi(-16 - self.draw(4) as i32)
    }
    fn fill<const N: usize>(&mut self) -> [i8; N] {
        let mut x = [0i8; N];
        for v in &mut x {
            *v = self.i8();
        }
        x
    }
    /// Full range, fused ReLU, or any (qmin may exceed qmax).
    fn out_range(&mut self, zp: i8) -> (i8, i8) {
        match self.draw(3) {
            0 => (-128, 127),
            1 => (zp, 127),
            _ => {
                let qmin = self.i8();
                (qmin, self.i8())
            }
        }
    }
}

fn fnv(v: &[i8]) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for &b in v {
        h ^= u32::from(b as u8);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn rq(multiplier: i32, shift: i32, zero_point: i8, (qmin, qmax): (i8, i8)) -> Requantizer {
    Requantizer {
        multiplier,
        shift,
        zero_point,
        qmin,
        qmax,
    }
}

fn calibrated(rng: &mut Rng) -> QSub {
    let (sa, sb, so) = (rng.scale(), rng.scale(), rng.scale());
    let (za, zb) = (rng.i8(), rng.i8());
    let add = build_add(
        Quantization::new(sa, 0),
        Quantization::new(sb, 0),
        Quantization::new(so, 0),
        -128..=127,
    )
    .unwrap();
    let zo = rng.i8();
    let range = rng.out_range(zo);
    QSub {
        input_a_zero_point: za,
        input_b_zero_point: zb,
        left_shift: add.left_shift,
        input_a_multiplier: add.input_a_multiplier,
        input_a_shift: add.input_a_shift,
        input_b_multiplier: add.input_b_multiplier,
        input_b_shift: add.input_b_shift,
        output_requantizer: rq(
            add.output_requantizer.multiplier,
            add.output_requantizer.shift,
            zo,
            range,
        ),
    }
}

fn direct(rng: &mut Rng) -> QSub {
    let (za, zb) = (rng.i8(), rng.i8());
    let left_shift = rng.range(0, 21);
    let ma = rng.multiplier();
    let sa = rng.range(-1, 10);
    let mb = rng.multiplier();
    let sb = rng.range(-1, 10);
    let mo = rng.multiplier();
    let out = (left_shift - sa.min(sb) + rng.range(-2, 2)).clamp(-3, 31);
    let zo = rng.i8();
    let range = rng.out_range(zo);
    QSub {
        input_a_zero_point: za,
        input_b_zero_point: zb,
        left_shift,
        input_a_multiplier: ma,
        input_a_shift: sa,
        input_b_multiplier: mb,
        input_b_shift: sb,
        output_requantizer: rq(mo, out, zo, range),
    }
}

fn print_sub(out: &mut String, kind: &str, k: i32, p: &QSub, h: u32) {
    let r = &p.output_requantizer;
    writeln!(
        out,
        "{kind} {k} zp={},{} ls={} a={},{} b={},{} rq={},{},{},{},{} hash=0x{h:08X}",
        p.input_a_zero_point,
        p.input_b_zero_point,
        p.left_shift,
        p.input_a_multiplier,
        p.input_a_shift,
        p.input_b_multiplier,
        p.input_b_shift,
        r.multiplier,
        r.shift,
        r.zero_point,
        r.qmin,
        r.qmax
    )
    .unwrap();
}

fn broadcast<const REVERSED: bool>(p: &QSub) -> QSubBroadcast<REVERSED> {
    QSubBroadcast {
        input_a_zero_point: p.input_a_zero_point,
        input_b_zero_point: p.input_b_zero_point,
        left_shift: p.left_shift,
        input_a_multiplier: p.input_a_multiplier,
        input_a_shift: p.input_a_shift,
        input_b_multiplier: p.input_b_multiplier,
        input_b_shift: p.input_b_shift,
        output_requantizer: p.output_requantizer,
    }
}

#[derive(Default)]
struct Seen(HashSet<i8>);

fn sub_direct<const N: usize>(rng: &mut Rng, out: &mut String, seen: &mut Seen, k: i32) {
    let p = direct(rng);
    let a = rng.fill::<N>();
    let b = rng.fill::<N>();
    let mut y = [0x55i8; N];
    p.forward(&a, &b, &mut y);
    // The in-place forms give forward's result.
    let (mut ia, mut ib) = (a, b);
    p.forward_in_place(&mut ia, &b);
    p.forward_in_place_b(&a, &mut ib);
    assert_eq!((ia, ib), (y, y), "sub in place, n={N}");
    seen.0.extend(y);
    write!(out, "n={N} ").unwrap();
    print_sub(out, "sub_direct", k, &p, fnv(&y));
}

fn sub_broadcast<const N: usize, const NB: usize, const REVERSED: bool>(
    rng: &mut Rng,
    out: &mut String,
    seen: &mut Seen,
    k: i32,
) {
    let p = calibrated(rng);
    let layer = broadcast::<REVERSED>(&p);
    let a = rng.fill::<N>();
    let b = rng.fill::<NB>();
    let mut y = [0x55i8; N];
    layer.forward(&a, &b, &mut y);
    let mut ia = a;
    layer.forward_in_place(&mut ia, &b);
    assert_eq!(ia, y, "sub broadcast in place");
    seen.0.extend(y);
    write!(out, "n={N} nb={NB} reversed={} ", u8::from(REVERSED)).unwrap();
    print_sub(out, "sub_broadcast", k, &p, fnv(&y));
}

fn min_max<const N: usize, const NB: usize, const MAX: bool>(
    rng: &mut Rng,
    out: &mut String,
    k: i32,
) {
    let a = rng.fill::<N>();
    let b = rng.fill::<NB>();
    let mut y = [0x55i8; N];
    QMinMaxBroadcast::<MAX>.forward(&a, &b, &mut y);
    let mut ia = a;
    QMinMaxBroadcast::<MAX>.forward_in_place(&mut ia, &b);
    assert_eq!(ia, y);
    if N == NB {
        // Equal sizes: the plan may also write over b.
        let mut ib = [0i8; N];
        ib.iter_mut()
            .zip(b.iter().cycle())
            .for_each(|(o, &v)| *o = v);
        QMinMaxBroadcast::<MAX>.forward_in_place_b(&a, &mut ib);
        assert_eq!(ib, y);
    }
    writeln!(
        out,
        "minmax {k} n={N} nb={NB} max={} hash=0x{:08X}",
        u8::from(MAX),
        fnv(&y)
    )
    .unwrap();
}

fn reductions<const O: usize, const R: usize, const I: usize>(
    rng: &mut Rng,
    out: &mut String,
    k: i32,
) {
    let narrow = k % 2 == 1;
    let mut x = [[[0i8; I]; R]; O];
    for v in x.as_flattened_mut().as_flattened_mut() {
        *v = if narrow {
            rng.range(-2, 2) as i8
        } else {
            rng.i8()
        };
    }
    let mut m = [[0i8; I]; O];
    let mut idx = [[0i8; I]; O];
    QReduceMax.forward(&x, &mut m);
    QArgMax.forward(&x, &mut idx);
    writeln!(
        out,
        "reduce {k} shape={O}x{R}x{I} narrow={} max=0x{:08X} argmax=0x{:08X}",
        u8::from(narrow),
        fnv(m.as_flattened()),
        fnv(idx.as_flattened())
    )
    .unwrap();
}

fn prelu<const N: usize, const NB: usize>(
    rng: &mut Rng,
    out: &mut String,
    seen: &mut Seen,
    k: i32,
) {
    let input_zero_point = rng.i8();
    let alpha_zero_point = rng.i8();
    let zo = rng.i8();
    let range = rng.out_range(zo);
    let pm = rng.multiplier();
    let ps = rng.range(-1, 1);
    let nm = rng.multiplier();
    let ns = rng.range(6, 9);
    let layer = QPRelu {
        input_zero_point,
        alpha_zero_point,
        positive: rq(pm, ps, zo, range),
        negative: rq(nm, ns, zo, range),
    };
    let x = rng.fill::<N>();
    let alpha = rng.fill::<NB>();
    let mut y = [0x55i8; N];
    layer.forward(&x, &alpha, &mut y);
    let mut ix = x;
    layer.forward_in_place(&mut ix, &alpha);
    assert_eq!(ix, y);
    seen.0.extend(y);
    writeln!(
        out,
        "prelu {k} n={N} nb={NB} zp={input_zero_point},{alpha_zero_point} pos={pm},{ps} neg={nm},{ns} \
         out={zo},{},{} hash=0x{:08X}",
        range.0,
        range.1,
        fnv(&y)
    )
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn pad<
    const H: usize,
    const W: usize,
    const C: usize,
    const PT: usize,
    const PB: usize,
    const PL: usize,
    const PR: usize,
    const PCF: usize,
    const PCB: usize,
    const OH: usize,
    const OW: usize,
    const OC: usize,
>(
    rng: &mut Rng,
    out: &mut String,
    k: i32,
) {
    let pad_value = rng.i8();
    let mut x = [[[0i8; C]; W]; H];
    for v in x.as_flattened_mut().as_flattened_mut() {
        *v = rng.i8();
    }
    let mut y = [[[0x55i8; OC]; OW]; OH];
    QPad2D::<PT, PB, PL, PR, PCF, PCB> { pad_value }.forward_channels(&x, &mut y);
    writeln!(
        out,
        "pad {k} in={H}x{W}x{C} pads={PT},{PB},{PL},{PR},{PCF},{PCB} value={pad_value} hash=0x{:08X}",
        fnv(y.as_flattened().as_flattened())
    )
    .unwrap();
}

#[test]
fn elementwise_layers_match_the_cpp_sweep() {
    let mut rng = Rng(0x5EED_0025);
    let mut out = String::new();
    let mut sub = Seen::default();
    let mut slope = Seen::default();

    for k in 0..24 {
        let p = calibrated(&mut rng);
        let mut h = 0x811C_9DC5u32;
        let mut b = [0i8; 256];
        for (j, v) in b.iter_mut().enumerate() {
            *v = (j as i32 - 128) as i8;
        }
        let mut y = [0x55i8; 256];
        for i in 0..256 {
            let a = [(i - 128) as i8; 256];
            p.forward(&a, &b, &mut y);
            sub.0.extend(y);
            for &v in &y {
                h ^= u32::from(v as u8);
                h = h.wrapping_mul(0x0100_0193);
            }
        }
        print_sub(&mut out, "sub_calibrated", k, &p, h);
    }
    for k in 0..16 {
        sub_direct::<256>(&mut rng, &mut out, &mut sub, k);
        sub_direct::<37>(&mut rng, &mut out, &mut sub, k);
    }
    for k in 0..4 {
        sub_broadcast::<12, 1, false>(&mut rng, &mut out, &mut sub, k);
        sub_broadcast::<12, 1, true>(&mut rng, &mut out, &mut sub, k);
        sub_broadcast::<24, 4, false>(&mut rng, &mut out, &mut sub, k);
        sub_broadcast::<24, 4, true>(&mut rng, &mut out, &mut sub, k);
        sub_broadcast::<300, 3, true>(&mut rng, &mut out, &mut sub, k);
        sub_broadcast::<30, 30, false>(&mut rng, &mut out, &mut sub, k);
    }
    for k in 0..3 {
        min_max::<16, 16, true>(&mut rng, &mut out, k);
        min_max::<16, 1, false>(&mut rng, &mut out, k);
        min_max::<30, 5, true>(&mut rng, &mut out, k);
        min_max::<30, 5, false>(&mut rng, &mut out, k);
        min_max::<300, 3, true>(&mut rng, &mut out, k);
    }
    for k in 0..4 {
        reductions::<1, 9, 4>(&mut rng, &mut out, k);
        reductions::<6, 5, 1>(&mut rng, &mut out, k);
        reductions::<2, 3, 7>(&mut rng, &mut out, k);
        reductions::<1, 1, 3>(&mut rng, &mut out, k);
        reductions::<3, 40, 2>(&mut rng, &mut out, k);
    }
    for k in 0..4 {
        prelu::<24, 4>(&mut rng, &mut out, &mut slope, k);
        prelu::<24, 1>(&mut rng, &mut out, &mut slope, k);
        prelu::<24, 24>(&mut rng, &mut out, &mut slope, k);
        prelu::<300, 3>(&mut rng, &mut out, &mut slope, k);
    }
    for k in 0..3 {
        pad::<2, 3, 4, 0, 0, 0, 0, 2, 3, 2, 3, 9>(&mut rng, &mut out, k);
        pad::<3, 2, 2, 1, 0, 0, 2, 1, 0, 4, 4, 3>(&mut rng, &mut out, k);
        pad::<1, 1, 3, 0, 1, 1, 0, 0, 4, 2, 2, 7>(&mut rng, &mut out, k);
        pad::<2, 2, 1, 1, 1, 1, 1, 0, 0, 4, 4, 1>(&mut rng, &mut out, k);
    }
    // Outputs that barely move would prove little.
    assert!(sub.0.len() > 200, "SUB outputs take {} values", sub.0.len());
    assert!(
        slope.0.len() > 100,
        "PReLU outputs take {} values",
        slope.0.len()
    );

    let golden = include_str!("golden/elementwise/stdout.txt");
    for (k, (got, want)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "line {}", k + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}
