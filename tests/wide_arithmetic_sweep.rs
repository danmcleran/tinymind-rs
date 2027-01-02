//! The steps of Adam, RMSprop, weight decay and Q-learning on values anywhere in a Q format:
//! products of three values, a product over a divisor, `start + a * b` and the blend of two
//! values, each rounded to nearest once and limited to the format.
//!
//! - Against tinymind (C++)'s output (`scripts/cpp/wide_arithmetic_sweep.cpp`, which
//!   describes the lines).
//! - Against the exact result in `i128`, for the same operands.

use std::fmt::Write;

use tinymind::{Q8_8, Q16_16, QFormat, QValue, QValueRoundUp, Saturating};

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

fn run<V: Raw>(format: &str, out: &mut String) {
    let mut rng = Lcg(0x5EED_0011);
    let mut lines = [(0x811C_9DC5u32, 0u32); 4];
    for _ in 0..COUNT {
        let [a, b, c] = core::array::from_fn(|_| value::<V>(&mut rng));
        let got = [
            a.product_of_three(b, c),
            a.product_over(b, c),
            a.plus_product(b, c),
            a.blend(b, c),
        ]
        .map(V::word);
        assert_eq!(
            got,
            exact::<V>(a.word(), b.word(), c.word()),
            "{format}: {} {} {}",
            a.word(),
            b.word(),
            c.word()
        );
        for (line, raw) in lines.iter_mut().zip(got) {
            for byte in (raw as i32).to_le_bytes() {
                line.0 = (line.0 ^ u32::from(byte)).wrapping_mul(0x0100_0193);
            }
            line.1 += u32::from(raw == V::MAX || raw == V::MIN);
        }
    }
    for (operation, (hash, ends)) in ["product", "product_over", "sum_with_product", "blend"]
        .iter()
        .zip(lines)
    {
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
