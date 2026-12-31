// tinymind (C++)'s diagonal state-space layers (cpp/qssm.hpp) and their
// builders. tests/golden/ssm/stdout.txt is the output of
// scripts/cpp/ssm_sweep.cpp, which draws the same inputs from the same
// generator, in the same order; scripts/compare-with-cpp.sh rebuilds it and
// checks the golden is current. See that program for what the cases cover.

#![cfg(feature = "std")]

use std::fmt::Write as _;

use tinymind::int8::calibration::{
    SelectiveGateParams, build_selective_gate_params, build_ssm_params,
};
use tinymind::int8::{QSelectiveStateSpace1D, QStateSpace1D, SsmCoefficients};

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
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn draw(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
    /// A Q0.31 multiplier in [2^30, max] with a random sign.
    fn multiplier(&mut self, max: i32) -> i32 {
        let m = if self.1 && self.draw(4) == 0 {
            i32::MAX // its rescale reaches the end of `i32` by itself
        } else {
            self.range(1 << 30, max)
        };
        if self.draw(2) == 0 { m } else { -m }
    }
    /// Gains below 2^(1 - lo).
    fn gains<const C: usize>(&mut self, lo: i32) -> SsmCoefficients<C> {
        let mut k = SsmCoefficients {
            multiplier: [0; C],
            shift: [0; C],
        };
        for i in 0..C {
            k.multiplier[i] = self.multiplier(0x7FFF_FFFF);
            k.shift[i] = if self.1 {
                self.range(-31, 4)
            } else {
                self.range(lo, 12)
            };
        }
        k
    }
    /// Decays below 0.99 in magnitude.
    fn decays<const C: usize>(&mut self) -> SsmCoefficients<C> {
        let mut k = SsmCoefficients {
            multiplier: [0; C],
            shift: [0; C],
        };
        for i in 0..C {
            k.multiplier[i] = self.multiplier(2_126_008_811);
            k.shift[i] = if self.1 {
                self.range(-2, 1)
            } else {
                self.range(0, 6)
            };
        }
        k
    }
    fn real(&mut self, n: i32) -> f32 {
        self.range(-n, n) as f32 / 1000.0
    }
    fn scale(&mut self) -> f32 {
        self.range(1, 20000) as f32 / 100_000.0
    }
}

/// FNV-1a over 32-bit words, little-endian bytes (the C++ `Hash`).
struct Hash(u64);

impl Hash {
    fn new() -> Self {
        Hash(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, v: u32) {
        for b in v.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// What the sweep saw, to show every path was reached.
#[derive(Default)]
struct Reached {
    distinct: std::collections::BTreeSet<i8>,
    gate_low: bool,
    gate_high: bool,
}

fn run_case<const C: usize, const T: usize>(
    rng: &mut Rng,
    out: &mut String,
    reached: &mut Reached,
    index: &mut usize,
    selective: bool,
    skip: bool,
) {
    let a = rng.decays::<C>();
    let b = rng.gains::<C>(-8);
    let c = rng.gains::<C>(1);
    let d = rng.gains::<C>(-2);
    let mut g = SsmCoefficients {
        multiplier: [0; C],
        shift: [0; C],
    };
    let mut bias = [0i32; C];
    for i in 0..C {
        g.multiplier[i] = rng.multiplier(0x7FFF_FFFF);
        g.shift[i] = rng.range(if rng.1 { -31 } else { -12 }, 4);
        bias[i] = if rng.1 && rng.draw(4) != 0 {
            rng.near_end(24)
        } else {
            rng.range(-40000, 70000)
        };
    }
    let input_zero_point = rng.range(-128, 127) as i8;
    let output_zero_point = rng.range(-128, 127) as i8;
    let lo = rng.range(-128, 127);
    let hi = rng.range(lo, 127);
    let mut x = [[0i8; C]; T];
    for v in x.as_flattened_mut() {
        *v = rng.range(-128, 127) as i8;
    }
    let mut full = [0i32; C];
    for s in &mut full {
        *s = rng.range(-1000, 1000); // forward() must clear it
    }

    let lti = QStateSpace1D {
        input_zero_point,
        output_zero_point,
        qmin: lo as i8,
        qmax: hi as i8,
        a: &a,
        b: &b,
        c: &c,
        d: skip.then_some(&d),
    };
    let sel = QSelectiveStateSpace1D {
        input_zero_point,
        output_zero_point,
        qmin: lo as i8,
        qmax: hi as i8,
        a: &a,
        b: &b,
        c: &c,
        d: skip.then_some(&d),
        gate: &g,
        gate_bias: &bias,
    };
    let mut y_full = [[0i8; C]; T];
    let mut y_step = [[0i8; C]; T];
    let mut stepped = [0i32; C];
    if selective {
        sel.forward(&x, &mut full, &mut y_full);
        for (xt, yt) in x.iter().zip(&mut y_step) {
            sel.step(xt, &mut stepped, yt);
        }
        // Gate pre-activations past both ends (the C++ formula, in i64).
        for xt in &x {
            for (ch, &xq) in xt.iter().enumerate() {
                let xv = i32::from(xq) - i32::from(input_zero_point);
                let pre = i64::from(
                    tinymind::int8::Multiplier {
                        multiplier: g.multiplier[ch],
                        shift: g.shift[ch],
                    }
                    .apply(xv),
                ) + i64::from(bias[ch]);
                reached.gate_low |= pre < 0;
                reached.gate_high |= pre > 32767;
            }
        }
    } else {
        lti.forward(&x, &mut full, &mut y_full);
        for (xt, yt) in x.iter().zip(&mut y_step) {
            lti.step(xt, &mut stepped, yt);
        }
    }

    let mut out_hash = Hash::new();
    let mut state_hash = Hash::new();
    for &v in y_full.as_flattened() {
        out_hash.add(i32::from(v) as u32);
        reached.distinct.insert(v);
    }
    for &s in &full {
        state_hash.add(s as u32);
    }
    let agree = y_full == y_step && full == stepped;
    let flat = y_full.as_flattened();
    writeln!(
        out,
        "case {} {} c={C} t={T} skip={} out={:016x} state={:016x} agree={} first={} last={}",
        *index,
        if selective { "selective" } else { "lti" },
        u8::from(skip),
        out_hash.0,
        state_hash.0,
        u8::from(agree),
        flat[0],
        flat[flat.len() - 1],
    )
    .unwrap();
    *index += 1;
}

fn run_shape<const C: usize, const T: usize>(
    rng: &mut Rng,
    out: &mut String,
    reached: &mut Reached,
    index: &mut usize,
) {
    for _ in 0..3 {
        run_case::<C, T>(rng, out, reached, index, false, true);
        run_case::<C, T>(rng, out, reached, index, false, false);
        run_case::<C, T>(rng, out, reached, index, true, true);
        run_case::<C, T>(rng, out, reached, index, true, false);
    }
}

fn print_array(out: &mut String, name: &str, v: &[i32]) {
    write!(out, "  {name}").unwrap();
    for x in v {
        write!(out, " {x}").unwrap();
    }
    out.push('\n');
}

fn run_builders(rng: &mut Rng, out: &mut String) {
    const C: usize = 6;
    for rep in 0..40 {
        let (mut a, mut b, mut c, mut d, mut wg, mut bg) = (
            [0f32; C], [0f32; C], [0f32; C], [0f32; C], [0f32; C], [0f32; C],
        );
        for i in 0..C {
            a[i] = rng.real(999);
            b[i] = rng.real(3000);
            c[i] = rng.real(3000);
            d[i] = rng.real(500);
            wg[i] = rng.real(4000);
            bg[i] = rng.real(1500);
        }
        let xs = rng.scale();
        let ss = rng.scale() / 100.0;
        let ys = rng.scale();
        let skip = rng.draw(2) == 0;
        let p = build_ssm_params(&a, &b, &c, skip.then_some(&d), xs, ss, ys).unwrap();
        let SelectiveGateParams {
            gate,
            bias: gate_bias,
        } = build_selective_gate_params(&wg, &bg, xs).unwrap();
        writeln!(out, "builders {rep} skip={}", u8::from(skip)).unwrap();
        print_array(out, "a_m", &p.a.multiplier);
        print_array(out, "a_s", &p.a.shift);
        print_array(out, "b_m", &p.b.multiplier);
        print_array(out, "b_s", &p.b.shift);
        print_array(out, "c_m", &p.c.multiplier);
        print_array(out, "c_s", &p.c.shift);
        assert_eq!(p.d.is_some(), skip);
        if let Some(d) = p.d {
            print_array(out, "d_m", &d.multiplier);
            print_array(out, "d_s", &d.shift);
        }
        print_array(out, "g_m", &gate.multiplier);
        print_array(out, "g_s", &gate.shift);
        print_array(out, "g_b", &gate_bias);
    }
}

#[test]
fn ssm_matches_cpp_golden() {
    let mut rng = Rng(0x55D1_A2B3, false);
    let mut out = String::new();
    let mut reached = Reached::default();
    let mut index = 0;
    run_shape::<1, 1>(&mut rng, &mut out, &mut reached, &mut index);
    run_shape::<1, 40>(&mut rng, &mut out, &mut reached, &mut index);
    run_shape::<2, 7>(&mut rng, &mut out, &mut reached, &mut index);
    run_shape::<3, 16>(&mut rng, &mut out, &mut reached, &mut index);
    run_shape::<4, 32>(&mut rng, &mut out, &mut reached, &mut index);
    run_shape::<7, 5>(&mut rng, &mut out, &mut reached, &mut index);
    run_shape::<16, 24>(&mut rng, &mut out, &mut reached, &mut index);
    run_builders(&mut rng, &mut out);

    // Sums past the ends of `i32`.
    rng.1 = true;
    out.push_str("limit\n");
    run_shape::<1, 40>(&mut rng, &mut out, &mut reached, &mut index);
    run_shape::<3, 16>(&mut rng, &mut out, &mut reached, &mut index);
    run_shape::<16, 24>(&mut rng, &mut out, &mut reached, &mut index);

    let golden = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/ssm/stdout.txt"
    ))
    .unwrap();
    for (n, (ours, theirs)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(ours, theirs, "line {}", n + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
    assert!(!out.contains("agree=0"), "step() and forward() disagree");
    assert!(
        reached.distinct.len() > 150,
        "{} distinct outputs",
        reached.distinct.len()
    );
    assert!(
        reached.gate_low && reached.gate_high,
        "the gate clamps were not both reached"
    );
}
