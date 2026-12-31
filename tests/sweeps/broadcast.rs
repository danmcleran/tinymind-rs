// The broadcasting and N-input concatenation sweep (tinymind (C++) v21.0's
// QAddBroadcast, QMulBroadcast, QConcatSlice and QConcatSliceRequantized),
// shared by tests/broadcast_sweep.rs (on the host, against tinymind (C++)'s
// output) and bench/src/sweeps.rs (on Cortex-M, against the same golden).
// no_std and allocation-free. scripts/cpp/broadcast_sweep.cpp draws the same
// values in the same order and says what the cases cover. Every in-place
// form runs beside `forward` and must give the same bytes.

use core::fmt::{self, Write};

use tinymind::int8::{
    QAddBroadcast, QConcatSlice, QConcatSliceRequantized, QMulBroadcast, Requantizer,
};

const TRIALS: usize = 6;

struct Lcg(u32);

impl Lcg {
    fn draw(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % n
    }

    fn i8(&mut self) -> i8 {
        (self.draw(256) as i32 - 128) as i8
    }

    fn fill(&mut self, x: &mut [i8]) {
        for v in x {
            *v = self.i8();
        }
    }

    fn multiplier(&mut self) -> i32 {
        ((1u32 << 30) + (self.draw(1 << 24) << 6)) as i32
    }

    fn range(&mut self, zero_point: i8) -> (i8, i8) {
        match self.draw(4) {
            0 => (-128, 127),
            1 => (zero_point, 127),
            2 => (
                if zero_point < -108 {
                    -128
                } else {
                    zero_point - 20
                },
                if zero_point > 107 {
                    127
                } else {
                    zero_point + 20
                },
            ),
            _ => {
                let qmin = self.i8();
                (qmin, self.i8())
            }
        }
    }

    fn rescaler(&mut self) -> Requantizer {
        let multiplier = self.multiplier();
        let shift = self.draw(6) as i32 - 2;
        let zero_point = self.i8();
        let (qmin, qmax) = self.range(zero_point);
        Requantizer {
            multiplier,
            shift,
            zero_point,
            qmin,
            qmax,
        }
    }
}

fn fnv(bytes: &[i8]) -> u32 {
    bytes.iter().fold(0x811C_9DC5, |h, &v| {
        (h ^ u32::from(v as u8)).wrapping_mul(0x0100_0193)
    })
}

/// A requantizer as the report prints it.
struct RqText<'a>(&'a Requantizer);

impl fmt::Display for RqText<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let r = self.0;
        write!(
            out,
            "rq={},{},{},{},{}",
            r.multiplier, r.shift, r.zero_point, r.qmin, r.qmax
        )
    }
}

/// The add and multiply cases run over `a: [[i8; NB]; N / NB]` and `b: [i8;
/// NB]`; the C++ layer sees the same bytes in the same order.
macro_rules! add {
    ($rng:expr, $out:expr, $name:literal, $n:literal, $nb:literal) => {
        for t in 0..TRIALS {
            let input_a_zero_point = $rng.i8();
            let input_b_zero_point = $rng.i8();
            let left_shift = $rng.draw(22) as i32;
            let input_a_multiplier = $rng.multiplier();
            let input_a_shift = $rng.draw(12) as i32 - 1;
            let input_b_multiplier = $rng.multiplier();
            let input_b_shift = $rng.draw(12) as i32 - 1;
            let multiplier = $rng.multiplier();
            let min_shift = input_a_shift.min(input_b_shift);
            let mut shift = left_shift - min_shift + $rng.draw(5) as i32 - 2;
            if $rng.draw(3) == 0 || shift < -3 {
                shift = $rng.draw(5) as i32 - 3;
            }
            let zero_point = $rng.i8();
            let (qmin, qmax) = $rng.range(zero_point);
            let layer = QAddBroadcast {
                input_a_zero_point,
                input_b_zero_point,
                left_shift,
                input_a_multiplier,
                input_a_shift,
                input_b_multiplier,
                input_b_shift,
                output_requantizer: Requantizer {
                    multiplier,
                    shift: shift.min(31),
                    zero_point,
                    qmin,
                    qmax,
                },
            };
            let mut a = [[0i8; $nb]; $n / $nb];
            $rng.fill(a.as_flattened_mut());
            let mut b = [0i8; $nb];
            $rng.fill(&mut b);
            let mut y = [[0x55i8; $nb]; $n / $nb];
            layer.forward(&a, &b, &mut y);
            layer.forward_in_place(&mut a, &b);
            assert_eq!(a, y, "add {} {t}: in place", $name);
            writeln!(
                $out,
                "add {} {t} zp={},{} left={} a={},{} b={},{} {} hash=0x{:08X}",
                $name,
                input_a_zero_point,
                input_b_zero_point,
                left_shift,
                input_a_multiplier,
                input_a_shift,
                input_b_multiplier,
                input_b_shift,
                RqText(&layer.output_requantizer),
                fnv(y.as_flattened())
            )
            .unwrap();
        }
    };
}

macro_rules! mul {
    ($rng:expr, $out:expr, $name:literal, $n:literal, $nb:literal) => {
        for t in 0..TRIALS {
            let input_a_zero_point = $rng.i8();
            let input_b_zero_point = $rng.i8();
            let multiplier = $rng.multiplier();
            let shift = if $rng.draw(3) == 0 {
                $rng.draw(5) as i32 - 3
            } else {
                8 + $rng.draw(8) as i32
            };
            let zero_point = $rng.i8();
            let (qmin, qmax) = $rng.range(zero_point);
            let layer = QMulBroadcast {
                input_a_zero_point,
                input_b_zero_point,
                requantizer: Requantizer {
                    multiplier,
                    shift,
                    zero_point,
                    qmin,
                    qmax,
                },
            };
            let mut a = [[0i8; $nb]; $n / $nb];
            $rng.fill(a.as_flattened_mut());
            let mut b = [0i8; $nb];
            $rng.fill(&mut b);
            let mut y = [[0x55i8; $nb]; $n / $nb];
            layer.forward(&a, &b, &mut y);
            layer.forward_in_place(&mut a, &b);
            assert_eq!(a, y, "mul {} {t}: in place", $name);
            writeln!(
                $out,
                "mul {} {t} zp={},{} {} hash=0x{:08X}",
                $name,
                input_a_zero_point,
                input_b_zero_point,
                RqText(&layer.requantizer),
                fnv(y.as_flattened())
            )
            .unwrap();
        }
    };
}

/// One concatenation input of `$p` pixels (one row of `$p` columns) and `$ci`
/// channels at `$offset` in `$y`: copied when `$copy`, else rescaled. Its
/// draws are made either way, as the C++ makes them.
macro_rules! slice {
    ($rng:expr, $copy:expr, $y:expr, $p:literal, $ci:literal, $offset:literal) => {{
        let input_zero_point = $rng.i8();
        let requantizer = $rng.rescaler();
        let mut x = [[[0i8; $ci]; $p]; 1];
        $rng.fill(x.as_flattened_mut().as_flattened_mut());
        if $copy {
            QConcatSlice::<$offset>.forward(&x, $y);
        } else {
            QConcatSliceRequantized::<$offset> {
                input_zero_point,
                requantizer,
            }
            .forward(&x, $y);
        }
    }};
}

/// Write the sweep's report (tests/golden/broadcast/stdout.txt).
pub fn report(out: &mut impl Write) {
    let mut rng = Lcg(0x5EED_0022);

    add!(rng, out, "scalar_1", 1, 1);
    add!(rng, out, "scalar_12", 12, 1);
    add!(rng, out, "channels_3x4x8", 96, 8);
    add!(rng, out, "channels_3x7", 21, 7);
    add!(rng, out, "channels_10x10x3", 300, 3);
    add!(rng, out, "channels_4x8x16", 512, 16);
    add!(rng, out, "row_5x(4x6)", 120, 24);

    mul!(rng, out, "scalar_1", 1, 1);
    mul!(rng, out, "scalar_12", 12, 1);
    mul!(rng, out, "channels_3x4x8", 96, 8);
    mul!(rng, out, "channels_3x7", 21, 7);
    mul!(rng, out, "channels_10x10x3", 300, 3);
    mul!(rng, out, "channels_4x8x16", 512, 16);
    mul!(rng, out, "row_5x(4x6)", 120, 24);

    for t in 0..TRIALS {
        let c0 = rng.draw(2) == 0;
        let c1 = rng.draw(2) == 0;
        let c2 = rng.draw(2) == 0;
        let c3 = rng.draw(2) == 0;
        let mut y = [[[0x55i8; 9]; 6]; 1];
        slice!(rng, c0, &mut y, 6, 2, 0);
        slice!(rng, c1, &mut y, 6, 3, 2);
        slice!(rng, c2, &mut y, 6, 4, 5);
        writeln!(
            out,
            "concat 6px_2+3+4 {t} kinds={}{}{} hash=0x{:08X}",
            u8::from(c0),
            u8::from(c1),
            u8::from(c2),
            fnv(y.as_flattened().as_flattened())
        )
        .unwrap();
        let mut z = [[[0i8; 2]; 1]; 1];
        slice!(rng, c3, &mut z, 1, 1, 0);
        slice!(rng, !c3, &mut z, 1, 1, 1);
        writeln!(
            out,
            "concat 1px_1+1 {t} kinds={}{} hash=0x{:08X}",
            u8::from(c3),
            u8::from(!c3),
            fnv(z.as_flattened().as_flattened())
        )
        .unwrap();
        let mut u = [[[0i8; 40]; 20]; 1];
        slice!(rng, c0, &mut u, 20, 8, 0);
        slice!(rng, c1, &mut u, 20, 16, 8);
        slice!(rng, c2, &mut u, 20, 3, 24);
        slice!(rng, c3, &mut u, 20, 13, 27);
        writeln!(
            out,
            "concat 20px_8+16+3+13 {t} kinds={}{}{}{} hash=0x{:08X}",
            u8::from(c0),
            u8::from(c1),
            u8::from(c2),
            u8::from(c3),
            fnv(u.as_flattened().as_flattened())
        )
        .unwrap();
    }
}
