// The general convolution and padded pooling sweep (tinymind (C++) v21.0's
// QConv2DGeneral, QConvTranspose2D and padded QMaxPool2D / QAvgPool2D),
// shared by tests/conv_general_sweep.rs (on the host, against tinymind
// (C++)'s output) and bench/src/sweeps.rs (on Cortex-M, against the same
// golden). no_std and allocation-free; every tensor is small enough for the
// stack. scripts/cpp/conv_general_sweep.cpp draws the same values in the same
// order and says what the cases cover.

use core::fmt::Write;

use tinymind::int8::{QAvgPool2D, QConv2DGeneral, QConvTranspose2D, QMaxPool2D, Requantizer};

const TRIALS: usize = 3;

/// The state; the C++ `gLimit`: whether most biases lie near an end of `i32`;
/// and `gShift`: whether shifts lie past both ends of `-31..=31` too.
struct Lcg(u32, bool, bool);

impl Lcg {
    fn draw(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % n
    }

    fn i8(&mut self) -> i8 {
        (self.draw(256) as i32 - 128) as i8
    }

    fn fill(&mut self, bytes: &mut [i8]) {
        for b in bytes {
            *b = self.i8();
        }
    }

    /// The biases, and whether this trial uses them (drawn first).
    fn biases<const N: usize>(&mut self) -> ([i32; N], bool) {
        let use_them = self.draw(4) != 0;
        let mut b = [0i32; N];
        for v in &mut b {
            *v = self.bias();
        }
        (b, use_them)
    }

    /// The C++ `randBias`.
    fn bias(&mut self) -> i32 {
        if self.1 && self.draw(4) != 0 {
            let high = self.draw(2) != 0;
            let below = self.draw(24);
            let v = i32::MAX - self.draw(1 << below) as i32;
            return if high { v } else { -v - 1 };
        }
        self.draw(1 << 17) as i32 - (1 << 16)
    }

    fn requantizer(&mut self) -> Requantizer {
        let multiplier = ((1u32 << 30) + (self.draw(1 << 24) << 6)) as i32;
        let shift = match self.draw(8) {
            0 if self.2 => i32::MAX,
            1 if self.2 => i32::MIN,
            2 if self.2 => 32 + self.draw(8) as i32,
            3 if self.2 => -32 - self.draw(8) as i32,
            _ if self.2 => 24 + self.draw(8) as i32,
            kind if self.1 => 21 + kind as i32,
            0 => self.draw(6) as i32 - 3,
            1 => 20 + self.draw(12) as i32,
            _ => 6 + self.draw(8) as i32,
        };
        let zero_point = self.i8();
        let (qmin, qmax) = match self.draw(4) {
            0 => (zero_point, 127),
            1 => (-100, 90),
            _ => (-128, 127),
        };
        Requantizer {
            multiplier,
            shift,
            zero_point,
            qmin,
            qmax,
        }
    }

    fn requantizers<const N: usize>(&mut self) -> [Requantizer; N] {
        core::array::from_fn(|_| self.requantizer())
    }

    fn range(&mut self) -> (i8, i8) {
        match self.draw(3) {
            0 => (-128, 127),
            1 => (-20, 20),
            _ => {
                let qmin = self.i8();
                (qmin, self.i8())
            }
        }
    }
}

fn fnv(bytes: &[i8]) -> u32 {
    bytes.iter().fold(0x811C_9DC5, |h, &v| {
        (h ^ u32::from(v as u8)).wrapping_mul(0x0100_0193)
    })
}

macro_rules! general {
    ($rng:expr, $out:expr, $name:literal, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal,
     $sh:literal, $sw:literal, $f:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal,
     $dh:literal, $dw:literal, $g:literal) => {
        for t in 0..TRIALS {
            let zp = $rng.i8();
            let mut x = [[[0i8; $c]; $w]; $h];
            $rng.fill(x.as_flattened_mut().as_flattened_mut());
            let mut weights = [[[[0i8; $c / $g]; $kw]; $kh]; $f];
            $rng.fill(
                weights
                    .as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut(),
            );
            let (biases, use_biases) = $rng.biases::<$f>();
            let rqs = $rng.requantizers::<$f>();
            let layer: QConv2DGeneral<
                '_,
                { $c / $g },
                $kh,
                $kw,
                $f,
                $sh,
                $sw,
                $pt,
                $pb,
                $pl,
                $pr,
                $dh,
                $dw,
                $g,
            > = QConv2DGeneral {
                weights: &weights,
                biases: use_biases.then_some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let mut y = [[[0x55i8; $f]; ($w + $pl + $pr - ($dw * ($kw - 1) + 1)) / $sw + 1];
                ($h + $pt + $pb - ($dh * ($kh - 1) + 1)) / $sh + 1];
            layer.forward(&x, &mut y);
            writeln!(
                $out,
                "general {} {t} hash=0x{:08X}",
                $name,
                fnv(y.as_flattened().as_flattened())
            )
            .unwrap();
        }
    };
}

macro_rules! transpose {
    ($rng:expr, $out:expr, $name:literal, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal,
     $sh:literal, $sw:literal, $f:literal, $pt:literal, $pl:literal, $oh:literal, $ow:literal) => {
        for t in 0..TRIALS {
            let zp = $rng.i8();
            let mut x = [[[0i8; $c]; $w]; $h];
            $rng.fill(x.as_flattened_mut().as_flattened_mut());
            let mut weights = [[[[0i8; $c]; $kw]; $kh]; $f];
            $rng.fill(
                weights
                    .as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut(),
            );
            let (biases, use_biases) = $rng.biases::<$f>();
            let rqs = $rng.requantizers::<$f>();
            let layer: QConvTranspose2D<'_, $c, $kh, $kw, $f, $sh, $sw, $pt, $pl> =
                QConvTranspose2D {
                    weights: &weights,
                    biases: use_biases.then_some(&biases),
                    input_zero_point: zp,
                    requantizers: &rqs,
                };
            let mut y = [[[0x55i8; $f]; $ow]; $oh];
            layer.forward(&x, &mut y);
            writeln!(
                $out,
                "transpose {} {t} hash=0x{:08X}",
                $name,
                fnv(y.as_flattened().as_flattened())
            )
            .unwrap();
        }
    };
}

macro_rules! pools {
    ($rng:expr, $out:expr, $name:literal, $h:literal, $w:literal, $c:literal, $ph:literal, $pw:literal,
     $sh:literal, $sw:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        for t in 0..TRIALS {
            let mut x = [[[0i8; $c]; $w]; $h];
            $rng.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y =
                [[[0i8; $c]; ($w + $pl + $pr - $pw) / $sw + 1]; ($h + $pt + $pb - $ph) / $sh + 1];
            QMaxPool2D::<$ph, $pw, $sh, $sw, $pt, $pb, $pl, $pr>.forward(&x, &mut y);
            writeln!(
                $out,
                "maxpool {} {t} hash=0x{:08X}",
                $name,
                fnv(y.as_flattened().as_flattened())
            )
            .unwrap();
            let (qmin, qmax) = $rng.range();
            QAvgPool2D::<$ph, $pw, $sh, $sw, $pt, $pb, $pl, $pr> { qmin, qmax }.forward(&x, &mut y);
            writeln!(
                $out,
                "avgpool {} {t} range={},{} hash=0x{:08X}",
                $name,
                qmin,
                qmax,
                fnv(y.as_flattened().as_flattened())
            )
            .unwrap();
        }
    };
}

/// Write the sweep's report (tests/golden/conv_general/stdout.txt).
pub fn run(out: &mut impl Write) {
    let mut rng = Lcg(0x5EED_0021, false, false);

    //                                     H   W  C  KH KW SH SW  F  PT PB PL PR DH DW  G
    general!(
        rng, out, "dilated2", 9, 9, 3, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 1
    );
    general!(
        rng,
        out,
        "dilated23_stride2",
        10,
        11,
        2,
        3,
        2,
        2,
        2,
        3,
        0,
        1,
        1,
        0,
        2,
        3,
        1
    );
    general!(
        rng, out, "groups2", 6, 6, 4, 3, 3, 1, 1, 6, 1, 1, 1, 1, 1, 1, 2
    );
    general!(
        rng,
        out,
        "depth_multiplier2",
        5,
        5,
        3,
        3,
        3,
        1,
        1,
        6,
        1,
        1,
        1,
        1,
        1,
        1,
        3
    );
    general!(
        rng,
        out,
        "dilated_depthwise",
        7,
        7,
        4,
        3,
        3,
        1,
        1,
        4,
        2,
        2,
        2,
        2,
        2,
        2,
        4
    );
    general!(
        rng,
        out,
        "grouped_1x1",
        4,
        4,
        8,
        1,
        1,
        1,
        1,
        8,
        0,
        0,
        0,
        0,
        1,
        1,
        4
    );
    general!(
        rng, out, "plain", 6, 5, 5, 3, 3, 2, 1, 7, 1, 0, 0, 1, 1, 1, 1
    );
    general!(
        rng,
        out,
        "mostly_padding",
        4,
        4,
        2,
        3,
        3,
        1,
        1,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        1
    );
    general!(
        rng,
        out,
        "groups3_strided",
        8,
        8,
        6,
        2,
        2,
        3,
        2,
        9,
        1,
        2,
        0,
        1,
        3,
        1,
        3
    );

    //                                    H  W  C  KH KW SH SW  F  PT PL OH OW
    transpose!(rng, out, "k3s2p1", 3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 5, 5);
    transpose!(
        rng,
        out,
        "k3s2p1_outpad",
        3,
        3,
        2,
        3,
        3,
        2,
        2,
        3,
        1,
        1,
        6,
        6
    );
    transpose!(rng, out, "k2s2", 4, 4, 4, 2, 2, 2, 2, 2, 0, 0, 8, 8);
    transpose!(rng, out, "k4s3", 2, 3, 1, 4, 4, 3, 3, 2, 2, 1, 6, 7);
    transpose!(rng, out, "k3s1p1", 5, 5, 8, 3, 3, 1, 1, 4, 1, 1, 5, 5);
    transpose!(rng, out, "beyond_taps", 2, 2, 2, 2, 2, 2, 2, 3, 0, 0, 6, 6);
    transpose!(rng, out, "asymmetric", 3, 2, 3, 2, 3, 1, 2, 2, 1, 0, 4, 5);

    //                                  H  W  C  PH PW SH SW PT PB PL PR
    pools!(rng, out, "3x3s2_p1", 5, 5, 3, 3, 3, 2, 2, 1, 1, 1, 1);
    pools!(rng, out, "2x3s2_asym", 4, 6, 2, 2, 3, 2, 2, 0, 1, 1, 1);
    pools!(rng, out, "3x3s1_p2", 7, 7, 1, 3, 3, 1, 1, 2, 2, 2, 2);
    pools!(rng, out, "2x2s2_ceil", 3, 3, 4, 2, 2, 2, 2, 0, 1, 0, 1);
    pools!(rng, out, "3x2_mixed", 6, 4, 5, 3, 2, 1, 2, 1, 2, 0, 1);

    // Sums past the ends of `i32`.
    rng.1 = true;
    general!(
        rng,
        out,
        "limit_dilated2",
        9,
        9,
        3,
        3,
        3,
        1,
        1,
        4,
        2,
        2,
        2,
        2,
        2,
        2,
        1
    );
    general!(
        rng,
        out,
        "limit_dilated_depthwise",
        7,
        7,
        4,
        3,
        3,
        1,
        1,
        4,
        2,
        2,
        2,
        2,
        2,
        2,
        4
    );
    general!(
        rng,
        out,
        "limit_groups3_strided",
        8,
        8,
        6,
        2,
        2,
        3,
        2,
        9,
        1,
        2,
        0,
        1,
        3,
        1,
        3
    );
    transpose!(rng, out, "limit_k3s2p1", 3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 5, 5);
    transpose!(rng, out, "limit_k3s1p1", 5, 5, 8, 3, 3, 1, 1, 4, 1, 1, 5, 5);

    // Shifts past the ends of `-31..=31`.
    rng.2 = true;
    general!(
        rng,
        out,
        "shift_dilated2",
        9,
        9,
        3,
        3,
        3,
        1,
        1,
        4,
        2,
        2,
        2,
        2,
        2,
        2,
        1
    );
    general!(
        rng,
        out,
        "shift_dilated_depthwise",
        7,
        7,
        4,
        3,
        3,
        1,
        1,
        4,
        2,
        2,
        2,
        2,
        2,
        2,
        4
    );
    general!(
        rng,
        out,
        "shift_groups3_strided",
        8,
        8,
        6,
        2,
        2,
        3,
        2,
        9,
        1,
        2,
        0,
        1,
        3,
        1,
        3
    );
    transpose!(rng, out, "shift_k3s2p1", 3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 5, 5);
    transpose!(rng, out, "shift_k3s1p1", 5, 5, 8, 3, 3, 1, 1, 4, 1, 1, 5, 5);
}
