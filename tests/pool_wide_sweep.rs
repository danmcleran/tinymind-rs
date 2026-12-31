// The average pools over windows at and past the size whose sum always fits
// an i32, against tinymind (C++)'s with an int64_t accumulator.
// tests/golden/pool_wide/stdout.txt is the output of
// scripts/cpp/pool_wide_sweep.cpp, which draws the same inputs and ranges from
// the same generator, in the same order; scripts/compare-with-cpp.sh rebuilds
// it and checks the golden is current. See that program for what the cases
// cover.

use std::fmt::{Display, Write as _};

use tinymind::{int8, int16x8};

struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
}

/// `i8` and `i16`, with the pools for each.
trait Value: Copy + Display {
    const MIN: i32;
    const MAX: i32;
    fn cast(v: i32) -> Self;
    fn draw(rng: &mut Rng) -> i32;
    fn global<const H: usize, const W: usize, const C: usize>(
        range: (Self, Self),
        x: &[[[Self; C]; W]; H],
    ) -> [Self; C];
}

/// What `run` writes, into an array that is not zero: a layer must not read its output.
fn output<T: Copy + From<i8>, const N: usize>(run: impl FnOnce(&mut [T; N])) -> [T; N] {
    let mut output = [T::from(0x55); N];
    run(&mut output);
    output
}

macro_rules! value {
    ($t:ident, $module:ident) => {
        impl Value for $t {
            const MIN: i32 = $t::MIN as i32;
            const MAX: i32 = $t::MAX as i32;
            fn cast(v: i32) -> Self {
                v as $t
            }
            fn draw(rng: &mut Rng) -> i32 {
                i32::from((rng.next_u32() >> (32 - $t::BITS)) as $t)
            }
            fn global<const H: usize, const W: usize, const C: usize>(
                (qmin, qmax): (Self, Self),
                x: &[[[Self; C]; W]; H],
            ) -> [Self; C] {
                output(|y| $module::QGlobalAvgPool2D { qmin, qmax }.forward(x, y))
            }
        }
    };
}
value!(i8, int8);
value!(i16, int16x8);

/// The input, as `H` rows on the heap.
fn fill<T: Value, const W: usize, const C: usize>(
    rng: &mut Rng,
    h: usize,
    kind: i32,
) -> Vec<[[T; C]; W]> {
    let base = T::draw(rng) / 2;
    let mut x = vec![[[T::cast(0); C]; W]; h];
    for (i, v) in x
        .as_flattened_mut()
        .as_flattened_mut()
        .iter_mut()
        .enumerate()
    {
        *v = T::cast(match kind {
            0 => T::MIN,
            1 => T::MAX,
            2 => T::MIN + (rng.next_u32() >> 28) as i32,
            3 => T::MAX - (rng.next_u32() >> 28) as i32,
            4 => T::draw(rng),
            _ => base + (i & 1) as i32,
        });
    }
    x
}

/// One layer on one input, over the whole range and a random one.
fn run<T: Value, const H: usize, const W: usize, const C: usize>(
    out: &mut String,
    rng: &mut Rng,
    name: &str,
    kind: i32,
    pool: impl Fn((T, T), &[[[T; C]; W]; H]) -> Vec<T>,
) {
    let x = fill::<T, W, C>(rng, H, kind);
    let x: &[[[T; C]; W]; H] = x.as_slice().try_into().unwrap();
    for r in 0..2 {
        let (qmin, qmax) = if r == 0 {
            (T::cast(T::MIN), T::cast(T::MAX))
        } else {
            let qmin = T::cast(T::draw(rng));
            (qmin, T::cast(T::draw(rng)))
        };
        write!(out, "{name} kind {kind} range {qmin} {qmax}:").unwrap();
        for y in pool((qmin, qmax), x) {
            write!(out, " {y}").unwrap();
        }
        out.push('\n');
    }
}

/// The global pool, the window over the whole input and the padded one.
macro_rules! shape {
    ($out:ident, $rng:ident, $kind:ident, $t:ident, $module:ident, $h:literal, $w:literal, $c:literal) => {{
        let name = concat!(
            stringify!($t),
            " ",
            stringify!($h),
            "x",
            stringify!($w),
            "x",
            stringify!($c)
        );
        run::<$t, $h, $w, $c>($out, $rng, &format!("global {name}"), $kind, |range, x| {
            $t::global(range, x).to_vec()
        });
        run::<$t, $h, $w, $c>(
            $out,
            $rng,
            &format!("window {name}"),
            $kind,
            |(qmin, qmax), x| {
                let mut y = [[[0; $c]; 1]; 1];
                $module::QAvgPool2D::<$h, $w> { qmin, qmax }.forward(x, &mut y);
                y.as_flattened().as_flattened().to_vec()
            },
        );
        run::<$t, $h, $w, $c>(
            $out,
            $rng,
            &format!("padded {name}"),
            $kind,
            |(qmin, qmax), x| {
                let mut y = [[[0; $c]; 1]; 2];
                $module::QAvgPool2D::<$h, $w, 1, 1, 1> { qmin, qmax }.forward(x, &mut y);
                y.as_flattened().as_flattened().to_vec()
            },
        );
    }};
}

/// Compares with the golden lines that contain `of`.
fn check(text: &str, of: &str) {
    let golden = include_str!("golden/pool_wide/stdout.txt");
    let golden: Vec<_> = golden.lines().filter(|l| l.contains(of)).collect();
    assert!(!golden.is_empty());
    assert_eq!(text.lines().count(), golden.len());
    for (ours, theirs) in text.lines().zip(golden) {
        assert_eq!(ours, theirs);
    }
}

#[test]
fn wide_int16_pools_match_cpp() {
    let mut text = String::new();
    let out = &mut text;
    let rng = &mut Rng(0x5EED_0399);
    for kind in 0..6 {
        shape!(out, rng, kind, i16, int16x8, 255, 257, 1);
        shape!(out, rng, kind, i16, int16x8, 256, 256, 1);
        shape!(out, rng, kind, i16, int16x8, 256, 257, 3);
        shape!(out, rng, kind, i16, int16x8, 512, 512, 1);
        run::<i16, 262, 259, 2>(
            out,
            rng,
            "window i16 262x259x2 260x258",
            kind,
            |(qmin, qmax), x| {
                let mut y = [[[0; 2]; 2]; 3];
                int16x8::QAvgPool2D::<260, 258, 1, 1> { qmin, qmax }.forward(x, &mut y);
                y.as_flattened().as_flattened().to_vec()
            },
        );
        run::<i16, 258, 259, 2>(
            out,
            rng,
            "padded i16 258x259x2 260x258",
            kind,
            |(qmin, qmax), x| {
                let mut y = [[[0; 2]; 4]; 2];
                int16x8::QAvgPool2D::<260, 258, 2, 1, 2, 2, 1, 1> { qmin, qmax }.forward(x, &mut y);
                y.as_flattened().as_flattened().to_vec()
            },
        );
    }
    check(&text, " i16 ");
}

/// The int8 shapes, a test each so that they run in parallel.
macro_rules! int8_shape {
    ($test:ident, $seed:literal, $kinds:expr, $h:literal, $w:literal) => {
        #[test]
        fn $test() {
            let mut text = String::new();
            let out = &mut text;
            let rng = &mut Rng($seed);
            for kind in $kinds {
                shape!(out, rng, kind, i8, int8, $h, $w, 1);
            }
            check(&text, concat!(" i8 ", $h, "x", $w, "x1 "));
        }
    };
}
int8_shape!(
    largest_32_bit_int8_pools_match_cpp,
    0x5EED_0400,
    [0, 2, 4],
    255,
    65537
);
int8_shape!(
    smallest_wide_int8_pools_match_cpp,
    0x5EED_0401,
    [0, 2, 4],
    256,
    65281
);
int8_shape!(wide_int8_pools_match_cpp, 0x5EED_0402, [0, 5], 4097, 4096);
