//! What the networks and optimizers compute with, on values anywhere in a Q format, each
//! rounded once and limited to the format: sums of products, products of two and of three
//! values, a product over a divisor, `start + a * b`, the blend of two values and the
//! momentum step.
//!
//! - Against tinymind (C++)'s output (`scripts/cpp/wide_arithmetic_sweep.cpp`, which
//!   describes the lines).
//! - Against the exact result in `i128`, for the same operands.

use std::fmt::Write;

use tinymind::{ExactSum, Q8_8, Q16_16, QFormat, QValue, QValueRoundUp, Saturating};

struct Lcg(u32);

impl Lcg {
    fn draw(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 ^ (self.0 >> 15)
    }
}

/// A Q format's raw words, as `i128`.
trait Raw: QFormat {
    const FRACTION: u32;
    const MIN: i128;
    const MAX: i128;
    const STORAGE: u32;
    fn from_word(raw: i64) -> Self;
    fn word(self) -> i128;
}

macro_rules! impl_raw {
    ($($q:ty, $s:ty, $frac:expr, $from:expr, $raw:expr;)*) => {$(
        impl Raw for $q {
            const FRACTION: u32 = $frac;
            const MIN: i128 = <$s>::MIN as i128;
            const MAX: i128 = <$s>::MAX as i128;
            const STORAGE: u32 = <$s>::BITS;
            fn from_word(raw: i64) -> Self {
                $from(raw as $s)
            }
            fn word(self) -> i128 {
                i128::from($raw(self))
            }
        }
    )*};
}

type Q8r = QValueRoundUp<i16, 8>;
type Q16r = QValueRoundUp<i32, 16>;
impl_raw! {
    QValue<i16, 8>, i16, 8, Self::from_raw, Self::raw;
    QValue<i16, 15>, i16, 15, Self::from_raw, Self::raw;
    QValue<i16, 9>, i16, 9, Self::from_raw, Self::raw;
    QValue<i16, 1>, i16, 1, Self::from_raw, Self::raw;
    QValue<i32, 16>, i32, 16, Self::from_raw, Self::raw;
    QValue<i32, 8>, i32, 8, Self::from_raw, Self::raw;
    QValue<i32, 24>, i32, 24, Self::from_raw, Self::raw;
    QValue<i32, 31>, i32, 31, Self::from_raw, Self::raw;
    QValue<i32, 1>, i32, 1, Self::from_raw, Self::raw;
    Q8r, i16, 8, Self::from_raw, Self::raw;
    Q16r, i32, 16, Self::from_raw, Self::raw;
    Saturating<Q8_8>, i16, 8, |r| Saturating(Q8_8::from_raw(r)), |v: Self| v.0.raw();
    Saturating<Q16_16>, i32, 16, |r| Saturating(Q16_16::from_raw(r)), |v: Self| v.0.raw();
}

fn value<V: Raw>(rng: &mut Lcg) -> V {
    let one = 1i64 << V::FRACTION;
    let (largest, smallest) = (V::MAX as i64, V::MIN as i64);
    let edges = [
        0,
        1,
        -1,
        2,
        -2,
        largest,
        smallest,
        largest - 1,
        smallest + 1,
        one,
        -one,
        one / 2,
    ];
    let kind = rng.draw() % 3;
    let r = rng.draw();
    if kind == 0 {
        return V::from_word(edges[(r % 12) as usize]);
    }
    let any = (r as i32) >> (32 - V::STORAGE);
    V::from_word(i64::from(if kind == 1 {
        any >> (rng.draw() % 32)
    } else {
        any
    }))
}

/// `numerator / denominator` rounded to nearest, ties away from zero, and limited to the
/// format.
fn nearest<V: Raw>(numerator: i128, denominator: i128) -> i128 {
    let size = (numerator.abs() + denominator / 2) / denominator;
    (numerator.signum() * size).clamp(V::MIN, V::MAX)
}

/// The exact results, for operands `a`, `b` and `c`.
fn exact<V: Raw>(a: i128, b: i128, c: i128) -> [i128; 4] {
    let one = 1i128 << V::FRACTION;
    let over = match (a * b, c) {
        (0, _) => 0,
        (product, 1..) => nearest::<V>(product, c),
        (product, _) if product > 0 => V::MAX,
        _ => V::MIN,
    };
    let rate = c.clamp(0, one);
    [
        nearest::<V>(a * b * c, one * one),
        over,
        // The change is rounded, not the sum: a tie goes away from zero as the change does.
        (a + (b * c).signum() * (((b * c).abs() + one / 2) >> V::FRACTION)).clamp(V::MIN, V::MAX),
        nearest::<V>((one - rate) * a + rate * b, one),
    ]
}

const COUNT: usize = 20_000;
const SUMS: usize = 4_000;

const OPERATIONS: [&str; 9] = [
    "product",
    "product_over",
    "sum_with_product",
    "blend",
    "nearest_product",
    "limited_sum",
    "momentum_step",
    "exact_sum",
    "larger_sum",
];

/// What the C++ program prints for one operation.
#[derive(Clone, Copy)]
struct Line {
    hash: u32,
    ends: u32,
}

impl Line {
    fn add<V: Raw>(&mut self, raw: i128) {
        for byte in (raw as i32).to_le_bytes() {
            self.hash = (self.hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
        }
        self.ends += u32::from(raw == V::MAX || raw == V::MIN);
    }
}

/// `a * b` in LSBs, toward zero.
fn truncated<V: Raw>(a: i128, b: i128) -> i128 {
    a * b / (1 << V::FRACTION)
}

fn run<V: Raw>(format: &str, out: &mut String) {
    let mut rng = Lcg(0x5EED_0011);
    let mut lines = [Line {
        hash: 0x811C_9DC5,
        ends: 0,
    }; 9];
    let one = 1i128 << V::FRACTION;
    let limited = |raw: i128| raw.clamp(V::MIN, V::MAX);
    for _ in 0..COUNT {
        let x: [V; 3] = core::array::from_fn(|_| value(&mut rng));
        let y: [V; 3] = core::array::from_fn(|_| value(&mut rng));
        let ([a, b, c], [d, e, f]) = (x, y);
        let got = [
            a.product_of_three(b, c),
            a.product_over(b, c),
            a.plus_product(b, c),
            a.blend(b, c),
            a.nearest_product(b),
            a.limited_sum(b),
            V::momentum_step((a, c, e), b, d, f),
        ]
        .map(V::word);
        let ([a, b, c], [d, e, f]) = (x.map(V::word), y.map(V::word));
        assert_eq!(got[..4], exact::<V>(a, b, c), "{format}: {a} {b} {c}");
        // A product so large that it cannot be limited at the end is limited first, in the
        // one format where that matters.
        let term = |v: i128| if V::FRACTION >= 2 { v } else { limited(v) };
        let rounded = (a * b).signum() * (((a * b).abs() + one / 2) / one);
        let step = term(rounded) + term(truncated::<V>(c, d)) + term(truncated::<V>(e, f));
        let expected = [limited(rounded), limited(a + b), limited(step)];
        assert_eq!(got[4..], expected, "{format}: {a} {b} {c} {d} {e} {f}");
        for (line, raw) in lines.iter_mut().zip(got) {
            line.add::<V>(raw);
        }
    }
    for _ in 0..SUMS {
        let same = rng.draw() % 4 == 0;
        let count = rng.draw() % 41;
        let start: V = value(&mut rng);
        let (mut first, mut second) = (V::EMPTY_SUM, V::EMPTY_SUM);
        first.add(start);
        let (mut exact_first, mut exact_second) = (start.word() * one, 0);
        let (mut a, mut b): (V, V) = (value(&mut rng), value(&mut rng));
        for n in 0..count {
            if n % 3 > 0 {
                first.add_product(a, b);
                exact_first += a.word() * b.word();
            } else {
                second.add_product(a, b);
                exact_second += a.word() * b.word();
            }
            if !same {
                (a, b) = (value(&mut rng), value(&mut rng));
            }
        }
        assert_eq!(first > second, exact_first > exact_second, "{format}");
        lines[8].add::<V>(i128::from(first > second));
        lines[7].add::<V>(second.value().word());
        let y: V = second.value();
        assert_eq!(y.word(), nearest::<V>(exact_second, one), "{format}");
        first.merge(second);
        lines[7].add::<V>(first.value().word());
        let whole = exact_first + exact_second;
        let y: V = first.value();
        assert_eq!(y.word(), nearest::<V>(whole, one), "{format}");
    }
    for (operation, Line { hash, ends }) in OPERATIONS.iter().zip(lines) {
        writeln!(out, "{format} {operation} ends={ends} hash=0x{hash:08X}").unwrap();
    }
}

#[test]
fn matches_cpp_and_the_exact_results() {
    let mut out = String::new();
    run::<QValue<i16, 8>>("Q8.8", &mut out);
    run::<QValue<i16, 15>>("Q1.15", &mut out);
    run::<QValue<i16, 9>>("Q7.9", &mut out);
    run::<QValue<i16, 1>>("Q15.1", &mut out);
    run::<QValue<i32, 16>>("Q16.16", &mut out);
    run::<QValue<i32, 8>>("Q24.8", &mut out);
    run::<QValue<i32, 24>>("Q8.24", &mut out);
    run::<QValue<i32, 31>>("Q1.31", &mut out);
    run::<QValue<i32, 1>>("Q31.1", &mut out);
    run::<Q8r>("Q8.8-up", &mut out);
    run::<Q16r>("Q16.16-up", &mut out);
    run::<Saturating<Q8_8>>("Q8.8-sat", &mut out);
    run::<Saturating<Q16_16>>("Q16.16-sat", &mut out);
    assert_eq!(out, include_str!("golden/wide_arithmetic/stdout.txt"));
}
