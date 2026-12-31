// The palettized weights sweep (tinymind (C++) v21.0's packPaletteIndices,
// QDensePalettized, QConv2DPalettized and QDepthwiseConv2DPalettized), shared
// by tests/palette_sweep.rs (on the host, against tinymind (C++)'s output)
// and bench/src/sweeps.rs (on Cortex-M, against the same golden). no_std and
// allocation-free. scripts/cpp/palette_sweep.cpp draws the same values in the
// same order and says what the cases cover.

use core::fmt::Write;

use tinymind::int8::{
    Palette, QConv2DPalettized, QDensePalettized, QDepthwiseConv2DPalettized, Requantizer,
    pack_palette_indices, palette_packed_bytes,
};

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

    /// `N` indices below `stride`.
    fn indices<const N: usize>(&mut self, stride: u32) -> [u8; N] {
        core::array::from_fn(|_| self.draw(stride) as u8)
    }
}

/// What `run` writes, into an array that is not zero: a layer must not read its output.
fn output<T: Copy + From<i8>, const N: usize>(run: impl FnOnce(&mut [T; N])) -> [T; N] {
    let mut output = [T::from(0x55); N];
    run(&mut output);
    output
}

fn fnv(bytes: impl IntoIterator<Item = u8>) -> u32 {
    bytes.into_iter().fold(0x811C_9DC5, |h, v| {
        (h ^ u32::from(v)).wrapping_mul(0x0100_0193)
    })
}

fn fnv_i8(bytes: &[i8]) -> u32 {
    fnv(bytes.iter().map(|&v| v as u8))
}

macro_rules! dense {
    ($rng:expr, $out:expr, $name:literal, $in:literal, $outs:literal, $bits:literal, $pc:literal,
     $stride:literal) => {
        for t in 0..TRIALS {
            const N: usize = $in * $outs;
            const PACKED: usize = palette_packed_bytes(N, $bits);
            let zp = $rng.i8();
            let mut x = [0i8; $in];
            $rng.fill(&mut x);
            let indices = $rng.indices::<N>($stride);
            let packed = pack_palette_indices::<$bits, N, PACKED>(&indices);
            let mut values = [0i8; (if $pc { $outs } else { 1 }) * $stride];
            $rng.fill(&mut values);
            let (biases, use_biases) = $rng.biases::<$outs>();
            let rqs = $rng.requantizers::<$outs>();
            let layer: QDensePalettized<'_, $in, $outs, $bits, PACKED> = QDensePalettized {
                weights: Palette {
                    indices: &packed,
                    values: &values,
                    table_stride: $stride,
                    per_channel: $pc,
                },
                biases: use_biases.then_some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let y = output(|y| layer.forward(&x, y));
            writeln!(
                $out,
                "dense {} {t} packed=0x{:08X} hash=0x{:08X}",
                $name,
                fnv(packed),
                fnv_i8(&y)
            )
            .unwrap();
        }
    };
}

macro_rules! conv {
    ($rng:expr, $out:expr, $name:literal, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal,
     $sh:literal, $sw:literal, $f:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal,
     $bits:literal, $pc:literal, $stride:literal) => {
        for t in 0..TRIALS {
            const N: usize = $f * $kh * $kw * $c;
            const PACKED: usize = palette_packed_bytes(N, $bits);
            let zp = $rng.i8();
            let mut x = [[[0i8; $c]; $w]; $h];
            $rng.fill(x.as_flattened_mut().as_flattened_mut());
            let indices = $rng.indices::<N>($stride);
            let packed = pack_palette_indices::<$bits, N, PACKED>(&indices);
            let mut values = [0i8; (if $pc { $f } else { 1 }) * $stride];
            $rng.fill(&mut values);
            let (biases, use_biases) = $rng.biases::<$f>();
            let rqs = $rng.requantizers::<$f>();
            type Layer<'a> = QConv2DPalettized<
                'a,
                $c,
                $kh,
                $kw,
                $f,
                $bits,
                PACKED,
                $sh,
                $sw,
                $pt,
                $pb,
                $pl,
                $pr,
            >;
            let layer: Layer<'_> = QConv2DPalettized {
                weights: Palette {
                    indices: &packed,
                    values: &values,
                    table_stride: $stride,
                    per_channel: $pc,
                },
                biases: use_biases.then_some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let mut y =
                [[[0i8; $f]; ($w + $pl + $pr - $kw) / $sw + 1]; ($h + $pt + $pb - $kh) / $sh + 1];
            layer.forward(&x, &mut y);
            writeln!(
                $out,
                "conv {} {t} whole={} packed=0x{:08X} hash=0x{:08X}",
                $name,
                u8::from(Layer::DECODES_WEIGHTS),
                fnv(packed),
                fnv_i8(y.as_flattened().as_flattened())
            )
            .unwrap();
        }
    };
}

macro_rules! depthwise {
    ($rng:expr, $out:expr, $name:literal, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal,
     $sh:literal, $sw:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal,
     $bits:literal, $pc:literal, $stride:literal) => {
        for t in 0..TRIALS {
            const N: usize = $c * $kh * $kw;
            const PACKED: usize = palette_packed_bytes(N, $bits);
            let zp = $rng.i8();
            let mut x = [[[0i8; $c]; $w]; $h];
            $rng.fill(x.as_flattened_mut().as_flattened_mut());
            let indices = $rng.indices::<N>($stride);
            let packed = pack_palette_indices::<$bits, N, PACKED>(&indices);
            let mut values = [0i8; (if $pc { $c } else { 1 }) * $stride];
            $rng.fill(&mut values);
            let (biases, use_biases) = $rng.biases::<$c>();
            let rqs = $rng.requantizers::<$c>();
            let layer: QDepthwiseConv2DPalettized<
                '_,
                $c,
                $kh,
                $kw,
                $bits,
                PACKED,
                $sh,
                $sw,
                $pt,
                $pb,
                $pl,
                $pr,
            > = QDepthwiseConv2DPalettized {
                weights: Palette {
                    indices: &packed,
                    values: &values,
                    table_stride: $stride,
                    per_channel: $pc,
                },
                biases: use_biases.then_some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let mut y =
                [[[0i8; $c]; ($w + $pl + $pr - $kw) / $sw + 1]; ($h + $pt + $pb - $kh) / $sh + 1];
            layer.forward(&x, &mut y);
            writeln!(
                $out,
                "depthwise {} {t} packed=0x{:08X} hash=0x{:08X}",
                $name,
                fnv(packed),
                fnv_i8(y.as_flattened().as_flattened())
            )
            .unwrap();
        }
    };
}

/// Write the sweep's report (tests/golden/palette/stdout.txt).
pub fn run(out: &mut impl Write) {
    let mut rng = Lcg(0x5EED_0023, false, false);

    //                                       IN  OUT BITS PC    STRIDE
    dense!(rng, out, "3x2_b1", 3, 2, 1, true, 2);
    dense!(rng, out, "16x8_b3", 16, 8, 3, true, 8);
    dense!(rng, out, "17x5_b3_tensor_s6", 17, 5, 3, false, 6);
    dense!(rng, out, "256x10_b3", 256, 10, 3, true, 8);
    dense!(rng, out, "33x7_b7", 33, 7, 7, true, 128);
    dense!(rng, out, "12x4_b5_tensor", 12, 4, 5, false, 32);
    dense!(rng, out, "5x3_b4_s11", 5, 3, 4, true, 11);
    dense!(rng, out, "9x6_b6_s40", 9, 6, 6, true, 40);
    dense!(rng, out, "1100x2_b2_chunked", 1100, 2, 2, true, 4);

    //                                              H  W  C  KH KW SH SW  F  PT PB PL PR BITS PC STRIDE
    conv!(
        rng,
        out,
        "6x6x2_k3_b3",
        6,
        6,
        2,
        3,
        3,
        1,
        1,
        4,
        1,
        1,
        1,
        1,
        3,
        true,
        8
    );
    conv!(
        rng,
        out,
        "pointwise_8to8_b4",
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
        4,
        true,
        16
    );
    conv!(
        rng,
        out,
        "5x7x3_b1_tensor",
        5,
        7,
        3,
        2,
        3,
        2,
        1,
        5,
        0,
        1,
        1,
        0,
        1,
        false,
        2
    );
    conv!(
        rng,
        out,
        "8x8x16_k3s2_b5_filters",
        8,
        8,
        16,
        3,
        3,
        2,
        2,
        8,
        1,
        1,
        1,
        1,
        5,
        true,
        32
    );
    conv!(
        rng,
        out,
        "6x6x12_b7_tensor_filters",
        6,
        6,
        12,
        3,
        3,
        1,
        1,
        10,
        1,
        0,
        0,
        1,
        7,
        false,
        100
    );

    //                                       H  W  C    KH KW SH SW PT PB PL PR BITS PC STRIDE
    depthwise!(
        rng, out, "6x6x4_b2", 6, 6, 4, 3, 3, 1, 1, 1, 1, 1, 1, 2, true, 4
    );
    depthwise!(
        rng,
        out,
        "5x4x7_b6_tensor",
        5,
        4,
        7,
        3,
        2,
        2,
        1,
        0,
        1,
        1,
        0,
        6,
        false,
        50
    );
    depthwise!(
        rng,
        out,
        "5x5x130_b3_large",
        5,
        5,
        130,
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        1,
        3,
        true,
        5
    );
    // Not square: a transposed tap order shows.
    depthwise!(
        rng,
        out,
        "4x6x110_k2x5_b4_large",
        4,
        6,
        110,
        2,
        5,
        1,
        2,
        1,
        0,
        2,
        1,
        4,
        false,
        13
    );

    // Sums past the ends of `i32`.
    rng.1 = true;
    dense!(rng, out, "limit_16x8_b3", 16, 8, 3, true, 8);
    dense!(rng, out, "limit_17x5_b3_tensor_s6", 17, 5, 3, false, 6);
    dense!(rng, out, "limit_1100x2_b2_chunked", 1100, 2, 2, true, 4);
    conv!(
        rng,
        out,
        "limit_6x6x2_k3_b3",
        6,
        6,
        2,
        3,
        3,
        1,
        1,
        4,
        1,
        1,
        1,
        1,
        3,
        true,
        8
    );
    conv!(
        rng,
        out,
        "limit_8x8x16_k3s2_b5_filters",
        8,
        8,
        16,
        3,
        3,
        2,
        2,
        8,
        1,
        1,
        1,
        1,
        5,
        true,
        32
    );
    depthwise!(
        rng,
        out,
        "limit_6x6x4_b2",
        6,
        6,
        4,
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        1,
        2,
        true,
        4
    );
    depthwise!(
        rng,
        out,
        "limit_5x5x130_b3_large",
        5,
        5,
        130,
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        1,
        3,
        true,
        5
    );

    // Shifts past the ends of `-31..=31`.
    rng.2 = true;
    dense!(rng, out, "shift_16x8_b3", 16, 8, 3, true, 8);
    dense!(rng, out, "shift_17x5_b3_tensor_s6", 17, 5, 3, false, 6);
    dense!(rng, out, "shift_1100x2_b2_chunked", 1100, 2, 2, true, 4);
    conv!(
        rng,
        out,
        "shift_6x6x2_k3_b3",
        6,
        6,
        2,
        3,
        3,
        1,
        1,
        4,
        1,
        1,
        1,
        1,
        3,
        true,
        8
    );
    conv!(
        rng,
        out,
        "shift_8x8x16_k3s2_b5_filters",
        8,
        8,
        16,
        3,
        3,
        2,
        2,
        8,
        1,
        1,
        1,
        1,
        5,
        true,
        32
    );
    depthwise!(
        rng,
        out,
        "shift_6x6x4_b2",
        6,
        6,
        4,
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        1,
        2,
        true,
        4
    );
    depthwise!(
        rng,
        out,
        "shift_5x5x130_b3_large",
        5,
        5,
        130,
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        1,
        3,
        true,
        5
    );
}
