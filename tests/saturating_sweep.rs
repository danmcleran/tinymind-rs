// tinymind::Saturating against tinymind (C++)'s QValue under
// MinMaxSaturatePolicy. tests/golden/saturating/stdout.txt is the output of
// scripts/cpp/saturating_sweep.cpp: seven signed full-width formats under
// TruncatePolicy and RoundUpPolicy through +, -, *, /, the SGD products,
// `* int`, `/ int` and the square root, then tanh and sigmoid with their
// derivatives in saturating Q8.8 (every input) and Q16.16. This test makes the
// same draws, runs them through `Saturating<QValue<..>>` and
// `Saturating<QValueRoundUp<..>>`, and compares every line.
// scripts/compare-with-cpp.sh rebuilds the C++ program and checks the golden
// is current.

use std::fmt::Write;

use tinymind::{
    Activation, Q8_8, Q16_16, QValue, QValueRoundUp, Saturating, Scalar, Sigmoid, Sqrt, Tanh,
};

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// A raw value: small (within 4.0), near a bound, or any bit pattern.
    fn draw(&mut self, bits: u32, frac: u32) -> i64 {
        let lo = -(1i64 << (bits - 1));
        let hi = (1i64 << (bits - 1)) - 1;
        match self.next() % 4 {
            0 => {
                let span = 1i64 << (frac + 3).min(bits - 1);
                i64::from(self.next() % span as u32) - span / 2
            }
            1 => {
                let offset = i64::from(self.next() % 8);
                if self.next() & 1 != 0 {
                    hi - offset
                } else {
                    lo + offset
                }
            }
            _ => {
                let word = self.next();
                if bits == 16 {
                    i64::from((word >> 16) as i16)
                } else {
                    i64::from(word as i32)
                }
            }
        }
    }

    fn draw_int(&mut self) -> i64 {
        match self.next() % 3 {
            0 => i64::from(self.next() % 2049) - 1024,
            1 => {
                let power = 1i64 << (self.next() % 31);
                let magnitude = power + (i64::from(self.next() % 3) - 1);
                if self.next() & 1 != 0 {
                    magnitude
                } else {
                    -magnitude
                }
            }
            _ => i64::from(self.next() as i32),
        }
    }
}

struct Hash(u32);

impl Hash {
    fn new() -> Self {
        Hash(0x811C_9DC5)
    }

    fn add(&mut self, raw: i64) {
        for byte in (raw as i32).to_le_bytes() {
            self.0 ^= u32::from(byte);
            self.0 = self.0.wrapping_mul(0x0100_0193);
        }
    }
}

/// What the sweep needs from a saturating format.
trait SatFormat: Scalar + Sqrt {
    fn from_raw_i64(raw: i64) -> Self;
    fn raw_i64(self) -> i64;
    fn times_int(self, n: i32) -> Self;
    fn over_int(self, n: i32) -> Self;
}

macro_rules! sat_format {
    ($inner:ident, $s:ty) => {
        impl<const FRAC: u32> SatFormat for Saturating<$inner<$s, FRAC>> {
            fn from_raw_i64(raw: i64) -> Self {
                Saturating($inner::<$s, FRAC>::from_raw(raw as $s))
            }
            fn raw_i64(self) -> i64 {
                i64::from(self.0.raw())
            }
            fn times_int(self, n: i32) -> Self {
                self.mul_int(n)
            }
            fn over_int(self, n: i32) -> Self {
                self.div_int(n)
            }
        }
    };
}

sat_format!(QValue, i16);
sat_format!(QValue, i32);
sat_format!(QValueRoundUp, i16);
sat_format!(QValueRoundUp, i32);

const INTS: [i64; 16] = [
    0,
    1,
    -1,
    2,
    -2,
    3,
    7,
    -7,
    100,
    -100,
    1000,
    32767,
    -32768,
    65536,
    i32::MAX as i64,
    i32::MIN as i64,
];

fn sweep_format<Q: SatFormat>(out: &mut String, rng: &mut Lcg, name: &str, bits: u32, frac: u32) {
    let lo = -(1i64 << (bits - 1));
    let hi = (1i64 << (bits - 1)) - 1;
    let one = 1i64 << frac;
    let candidates = [
        0,
        1,
        -1,
        2,
        -2,
        one,
        -one,
        one / 2,
        -one / 2,
        one + 1,
        -one - 1,
        2 * one,
        -2 * one,
        lo,
        lo + 1,
        hi,
        hi - 1,
        lo / 2,
        hi / 2,
    ];
    let mut edges: Vec<i64> = Vec::new();
    for v in candidates {
        if (lo..=hi).contains(&v) && !edges.contains(&v) {
            edges.push(v);
        }
    }

    let mut h: [Hash; 9] = core::array::from_fn(|_| Hash::new());
    let mut rails = 0u32;
    let mut rail = |q: Q| {
        let r = q.raw_i64();
        if r == lo || r == hi {
            rails += 1;
        }
        r
    };
    let mut pairs = 0u32;
    let mut pair = |h: &mut [Hash; 9], a: i64, b: i64| {
        let (x, y) = (Q::from_raw_i64(a), Q::from_raw_i64(b));
        h[0].add(rail(x + y));
        h[1].add(rail(x - y));
        h[2].add(rail(x * y));
        h[3].add(rail(x / y));
        h[4].add(rail(x.mul_round_toward_zero(y)));
        h[5].add(rail(x.mul_round_nearest(y)));
        pairs += 1;
    };
    for &a in &edges {
        for &b in &edges {
            pair(&mut h, a, b);
        }
    }
    for _ in 0..3000 {
        let a = rng.draw(bits, frac);
        let b = rng.draw(bits, frac);
        pair(&mut h, a, b);
    }

    let mut int_pairs = 0u32;
    let mut int_pair = |h: &mut [Hash; 9], a: i64, n: i64| {
        h[6].add(rail(Q::from_raw_i64(a).times_int(n as i32)));
        h[7].add(rail(Q::from_raw_i64(a).over_int(n as i32)));
        int_pairs += 1;
    };
    for &a in &edges {
        for n in INTS {
            int_pair(&mut h, a, n);
        }
    }
    for _ in 0..1000 {
        let a = rng.draw(bits, frac);
        let n = rng.draw_int();
        int_pair(&mut h, a, n);
    }

    for &a in &edges {
        h[8].add(Q::from_raw_i64(a).sqrt().raw_i64());
    }
    for _ in 0..1000 {
        let a = rng.draw(bits, frac);
        h[8].add(Q::from_raw_i64(a).sqrt().raw_i64());
    }

    writeln!(
        out,
        "{name} pairs={pairs} add=0x{:08X} sub=0x{:08X} mul=0x{:08X} div=0x{:08X} rtz=0x{:08X} rn=0x{:08X} \
         ints={int_pairs} mulint=0x{:08X} divint=0x{:08X} sqrt=0x{:08X} rails={rails}",
        h[0].0, h[1].0, h[2].0, h[3].0, h[4].0, h[5].0, h[6].0, h[7].0, h[8].0
    )
    .unwrap();
}

fn activation_input<Q>(raw: i64, h: &mut [Hash; 4])
where
    Q: SatFormat,
    Tanh: Activation<Q>,
    Sigmoid: Activation<Q>,
{
    let x = Q::from_raw_i64(raw);
    let t = <Tanh as Activation<Q>>::activate(x);
    let s = <Sigmoid as Activation<Q>>::activate(x);
    h[0].add(t.raw_i64());
    h[1].add(<Tanh as Activation<Q>>::derivative(t).raw_i64());
    h[2].add(s.raw_i64());
    h[3].add(<Sigmoid as Activation<Q>>::derivative(s).raw_i64());
}

fn print_activations(out: &mut String, name: &str, inputs: u32, h: &[Hash; 4]) {
    writeln!(
        out,
        "{name} inputs={inputs} tanh=0x{:08X} dtanh=0x{:08X} sigmoid=0x{:08X} dsigmoid=0x{:08X}",
        h[0].0, h[1].0, h[2].0, h[3].0
    )
    .unwrap();
}

fn run() -> String {
    let mut out = String::new();
    let mut rng = Lcg(0x5A7);
    let r = &mut rng;
    sweep_format::<Saturating<QValue<i16, 8>>>(&mut out, r, "q8.8", 16, 8);
    sweep_format::<Saturating<QValueRoundUp<i16, 8>>>(&mut out, r, "q8.8r", 16, 8);
    sweep_format::<Saturating<QValue<i16, 15>>>(&mut out, r, "q1.15", 16, 15);
    sweep_format::<Saturating<QValueRoundUp<i16, 15>>>(&mut out, r, "q1.15r", 16, 15);
    sweep_format::<Saturating<QValue<i16, 1>>>(&mut out, r, "q15.1", 16, 1);
    sweep_format::<Saturating<QValueRoundUp<i16, 1>>>(&mut out, r, "q15.1r", 16, 1);
    sweep_format::<Saturating<QValue<i32, 16>>>(&mut out, r, "q16.16", 32, 16);
    sweep_format::<Saturating<QValueRoundUp<i32, 16>>>(&mut out, r, "q16.16r", 32, 16);
    sweep_format::<Saturating<QValue<i32, 8>>>(&mut out, r, "q24.8", 32, 8);
    sweep_format::<Saturating<QValueRoundUp<i32, 8>>>(&mut out, r, "q24.8r", 32, 8);
    sweep_format::<Saturating<QValue<i32, 31>>>(&mut out, r, "q1.31", 32, 31);
    sweep_format::<Saturating<QValueRoundUp<i32, 31>>>(&mut out, r, "q1.31r", 32, 31);
    sweep_format::<Saturating<QValue<i32, 1>>>(&mut out, r, "q31.1", 32, 1);
    sweep_format::<Saturating<QValueRoundUp<i32, 1>>>(&mut out, r, "q31.1r", 32, 1);

    let mut h: [Hash; 4] = core::array::from_fn(|_| Hash::new());
    let mut n = 0u32;
    for raw in -32768..=32767 {
        activation_input::<Saturating<Q8_8>>(raw, &mut h);
        n += 1;
    }
    print_activations(&mut out, "activations q8.8", n, &h);

    let mut h: [Hash; 4] = core::array::from_fn(|_| Hash::new());
    let mut n = 0u32;
    for k in -7i64..=7 {
        for d in -2..=2 {
            activation_input::<Saturating<Q16_16>>(k * 65536 + d, &mut h);
            n += 1;
        }
    }
    for knot in -48i64..=48 {
        activation_input::<Saturating<Q16_16>>(knot * 8192 + 1, &mut h);
        n += 1;
    }
    for raw in [i32::MIN, i32::MIN + 1, i32::MAX, i32::MAX - 1] {
        activation_input::<Saturating<Q16_16>>(i64::from(raw), &mut h);
        n += 1;
    }
    for i in 0..200_000 {
        let word = rng.next();
        let raw = if i & 1 != 0 {
            i64::from(word as i32)
        } else {
            i64::from(word % (16 * 65536)) - 8 * 65536
        };
        activation_input::<Saturating<Q16_16>>(raw, &mut h);
        n += 1;
    }
    print_activations(&mut out, "activations q16.16", n, &h);
    out
}

#[test]
fn saturating_matches_cpp() {
    let golden = include_str!("golden/saturating/stdout.txt");
    let ours = run();
    let (mut lines, mut golden_lines) = (ours.lines(), golden.lines());
    let mut n = 0;
    loop {
        match (lines.next(), golden_lines.next()) {
            (None, None) => break,
            (a, b) => {
                n += 1;
                assert_eq!(a, b, "line {n} differs from tinymind (C++)");
            }
        }
    }
    assert_eq!(n, 16);
    // Every arithmetic line saturates somewhere: thousands of results on a
    // rail (the golden's own counts, checked above, are all in the
    // thousands).
    for line in golden.lines().take(14) {
        let rails: u32 = line
            .rsplit_once("rails=")
            .and_then(|(_, r)| r.parse().ok())
            .unwrap();
        assert!(rails > 2000, "{line}");
    }
}
