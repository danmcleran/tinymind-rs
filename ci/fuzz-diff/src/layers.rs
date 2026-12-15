//! The Rust half of `harness/fuzz_layers.cpp`: the same input decoded the
//! same way, through the `tinymind::int8` convolution, pooling and dense
//! layers. The input layout and the configuration table are described in
//! the C++ file's header; `LAYERS` below lists the same configurations in
//! the same order.
//!
//! After the part both halves share (whose outputs go into the digest), the
//! Rust half runs the layer again on the same bytes read without the C++
//! contract: any multiplier, shifts far outside -31..=31 (and `i32::MIN`,
//! `i32::MAX`), biases over the whole `i32` range, so accumulators overflow.
//! The C++ is undefined there; the Rust must wrap or saturate and never
//! panic (this crate builds with overflow checks on and `panic = "abort"`).

use crate::fuzz_harness::Digest;
use tinymind::int8::{
    QAvgPool2D, QConv2D, QConv2DGeneral, QConv2DPerChannel, QConvTranspose2D, QDense,
    QDensePerChannel, QDepthwiseConv2D, QGlobalAvgPool2D, QMaxPool2D, QPointwiseConv2D,
    QPointwiseConv2DPerChannel, Requantizer,
};

/// The C++ `ByteReader`: reads past the end return 0.
pub(crate) struct Reader<'a> {
    data: &'a [u8],
    next: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Reader { data, next: 0 }
    }

    fn u8(&mut self) -> u8 {
        let b = self.data.get(self.next).copied().unwrap_or(0);
        if self.next < self.data.len() {
            self.next += 1;
        }
        b
    }

    fn i8(&mut self) -> i8 {
        self.u8() as i8
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes([self.u8(), self.u8(), self.u8(), self.u8()])
    }

    fn fill(&mut self, out: &mut [i8]) {
        for v in out {
            *v = self.i8();
        }
    }
}

/// Inside the C++ contract (`Contract`), or anywhere (`Wide`, Rust only).
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Contract,
    Wide,
}

fn requantizer(r: &mut Reader, mode: Mode) -> Requantizer {
    let m = r.u32();
    let s = r.u8();
    let zero_point = r.i8();
    let range = r.u8();
    let lo = r.i8();
    let hi = r.i8();
    let (multiplier, shift) = match mode {
        Mode::Contract => {
            let multiplier = if s & 0x80 != 0 {
                m as i32
            } else {
                (0x4000_0000 | (m >> 2)) as i32
            };
            (multiplier, i32::from((s & 0x7F) % 63) - 31)
        }
        // Every byte value is a shift: -128..=127, and both i32 extremes.
        Mode::Wide => (
            m as i32,
            match s {
                0x7F => i32::MAX,
                0x80 => i32::MIN,
                _ => i32::from(s as i8),
            },
        ),
    };
    let (qmin, qmax) = match range % 4 {
        0 => (-128, 127),
        1 => (zero_point, 127),
        _ => (lo, hi),
    };
    Requantizer {
        multiplier,
        shift,
        zero_point,
        qmin,
        qmax,
    }
}

fn requantizers<const N: usize>(r: &mut Reader, mode: Mode) -> [Requantizer; N] {
    core::array::from_fn(|_| requantizer(r, mode))
}

/// `kBiasLimit` in the C++ harness: accumulators reach near the `i32` rails
/// without overflowing.
const BIAS_LIMIT: i32 = 0x7F00_0000;

fn biases<const N: usize>(r: &mut Reader, mode: Mode) -> [i32; N] {
    core::array::from_fn(|_| {
        let b = r.u32() as i32;
        match mode {
            Mode::Contract => b.clamp(-BIAS_LIMIT, BIAS_LIMIT),
            Mode::Wide => b,
        }
    })
}

fn emit(d: &mut Digest, output: &[i8]) {
    d.bytes(&(output.len() as u32).to_le_bytes());
    for &v in output {
        d.bytes(&[v as u8]);
    }
}

/// One configuration: decodes its part of the input, runs the layer and
/// emits the output.
type Layer = fn(&mut Reader, bool, Mode, &mut Digest);

/// Output size of a window over one axis (the layers' const assert).
const fn out(n: usize, pad: usize, extent: usize, stride: usize) -> usize {
    (n + pad - extent) / stride + 1
}

macro_rules! conv {
    ($ty:ident, $n:literal, $field:ident, $h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal,
     $sh:literal, $sw:literal, $f:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, use_biases, mode, d| {
            let zp = r.i8();
            let rqs = requantizers::<$n>(r, mode);
            let b = biases::<$f>(r, mode);
            let mut weights = [[[[0i8; $c]; $kw]; $kh]; $f];
            r.fill(weights.as_flattened_mut().as_flattened_mut().as_flattened_mut());
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let layer: $ty<'_, $c, $kh, $kw, $f, $sh, $sw, $pt, $pb, $pl, $pr> = $ty {
                weights: &weights,
                biases: use_biases.then_some(&b),
                input_zero_point: zp,
                $field: conv!(@rq $field, rqs),
            };
            let mut y = [[[0i8; $f]; out($w, $pl + $pr, $kw, $sw)]; out($h, $pt + $pb, $kh, $sh)];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
    (@rq requantizer, $rqs:ident) => {
        $rqs[0]
    };
    (@rq requantizers, $rqs:ident) => {
        &$rqs
    };
}

macro_rules! depthwise {
    ($h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal, $sw:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, use_biases, mode, d| {
            let zp = r.i8();
            let rqs = requantizers::<$c>(r, mode);
            let b = biases::<$c>(r, mode);
            let mut weights = [[[0i8; $kw]; $kh]; $c];
            r.fill(weights.as_flattened_mut().as_flattened_mut());
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let layer: QDepthwiseConv2D<'_, $c, $kh, $kw, $sh, $sw, $pt, $pb, $pl, $pr> =
                QDepthwiseConv2D {
                    weights: &weights,
                    biases: use_biases.then_some(&b),
                    input_zero_point: zp,
                    requantizers: &rqs,
                };
            let mut y = [[[0i8; $c]; out($w, $pl + $pr, $kw, $sw)]; out($h, $pt + $pb, $kh, $sh)];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! pointwise {
    ($ty:ident, $n:literal, $field:ident, $h:literal, $w:literal, $c:literal, $f:literal) => {
        |r, use_biases, mode, d| {
            let zp = r.i8();
            let rqs = requantizers::<$n>(r, mode);
            let b = biases::<$f>(r, mode);
            let mut weights = [[0i8; $c]; $f];
            r.fill(weights.as_flattened_mut());
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let layer: $ty<'_, $c, $f> = $ty {
                weights: &weights,
                biases: use_biases.then_some(&b),
                input_zero_point: zp,
                $field: conv!(@rq $field, rqs),
            };
            let mut y = [[[0i8; $f]; $w]; $h];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! dense {
    ($ty:ident, $n:literal, $field:ident, $in:literal, $out:literal) => {
        |r, use_biases, mode, d| {
            let zp = r.i8();
            let rqs = requantizers::<$n>(r, mode);
            let b = biases::<$out>(r, mode);
            let mut weights = [[0i8; $in]; $out];
            r.fill(weights.as_flattened_mut());
            let mut x = [0i8; $in];
            r.fill(&mut x);
            let layer: $ty<'_, $in, $out> = $ty {
                weights: &weights,
                biases: use_biases.then_some(&b),
                input_zero_point: zp,
                $field: conv!(@rq $field, rqs),
            };
            emit(d, &layer.forward(&x));
        }
    };
}

macro_rules! general {
    ($h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal, $sw:literal, $f:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal, $dh:literal, $dw:literal, $g:literal) => {
        |r, use_biases, mode, d| {
            let zp = r.i8();
            let rqs = requantizers::<$f>(r, mode);
            let b = biases::<$f>(r, mode);
            let mut weights = [[[[0i8; $c / $g]; $kw]; $kh]; $f];
            r.fill(
                weights
                    .as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut(),
            );
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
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
                biases: use_biases.then_some(&b),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let mut y = [[[0i8; $f]; out($w, $pl + $pr, $dw * ($kw - 1) + 1, $sw)];
                out($h, $pt + $pb, $dh * ($kh - 1) + 1, $sh)];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! transpose {
    ($h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal, $sw:literal, $f:literal,
     $pt:literal, $pl:literal, $oh:literal, $ow:literal) => {
        |r, use_biases, mode, d| {
            let zp = r.i8();
            let rqs = requantizers::<$f>(r, mode);
            let b = biases::<$f>(r, mode);
            let mut weights = [[[[0i8; $c]; $kw]; $kh]; $f];
            r.fill(
                weights
                    .as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut(),
            );
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let layer: QConvTranspose2D<'_, $c, $kh, $kw, $f, $sh, $sw, $pt, $pl> =
                QConvTranspose2D {
                    weights: &weights,
                    biases: use_biases.then_some(&b),
                    input_zero_point: zp,
                    requantizers: &rqs,
                };
            let mut y = [[[0i8; $f]; $ow]; $oh];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! max_pool {
    ($h:literal, $w:literal, $c:literal, $ph:literal, $pw:literal, $sh:literal, $sw:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, _, _, d| {
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $c]; out($w, $pl + $pr, $pw, $sw)]; out($h, $pt + $pb, $ph, $sh)];
            QMaxPool2D::<$ph, $pw, $sh, $sw, $pt, $pb, $pl, $pr>.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! avg_pool {
    ($h:literal, $w:literal, $c:literal, $ph:literal, $pw:literal, $sh:literal, $sw:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, _, _, d| {
            let qmin = r.i8();
            let qmax = r.i8();
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $c]; out($w, $pl + $pr, $pw, $sw)]; out($h, $pt + $pb, $ph, $sh)];
            let layer: QAvgPool2D<$ph, $pw, $sh, $sw, $pt, $pb, $pl, $pr> =
                QAvgPool2D { qmin, qmax };
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! global_avg_pool {
    ($h:literal, $w:literal, $c:literal) => {
        |r, _, _, d| {
            let qmin = r.i8();
            let qmax = r.i8();
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            emit(d, &QGlobalAvgPool2D { qmin, qmax }.forward(&x));
        }
    };
}

/// `kConfigs` in `harness/fuzz_layers.cpp`, in the same order.
#[rustfmt::skip]
const LAYERS: &[Layer] = &[
    //                                                 H   W   C KH KW SH SW  F PT PB PL PR
    conv!(QConv2D, 1, requantizer,                     8,  8,  1, 3, 3, 1, 1, 4, 0, 0, 0, 0),
    conv!(QConv2DPerChannel, 4, requantizers,          8,  8,  1, 3, 3, 1, 1, 4, 0, 0, 0, 0),
    conv!(QConv2D, 1, requantizer,                     7,  9,  3, 3, 3, 1, 1, 5, 1, 1, 1, 1),
    conv!(QConv2DPerChannel, 5, requantizers,          7,  9,  3, 3, 3, 1, 1, 5, 1, 1, 1, 1),
    conv!(QConv2D, 1, requantizer,                     9, 11,  8, 3, 3, 2, 2, 7, 1, 1, 1, 1),
    conv!(QConv2DPerChannel, 7, requantizers,          9, 11,  8, 3, 3, 2, 2, 7, 1, 1, 1, 1),
    conv!(QConv2D, 1, requantizer,                    12,  5,  2, 4, 2, 3, 1, 3, 0, 2, 1, 0),
    conv!(QConv2DPerChannel, 3, requantizers,         12,  5,  2, 4, 2, 3, 1, 3, 0, 2, 1, 0),
    conv!(QConv2D, 1, requantizer,                     7,  7,  1, 2, 2, 3, 3, 2, 0, 1, 0, 1),
    conv!(QConv2DPerChannel, 2, requantizers,          7,  7,  1, 2, 2, 3, 3, 2, 0, 1, 0, 1),
    conv!(QConv2D, 1, requantizer,                     4,  4,  2, 3, 3, 1, 1, 3, 2, 2, 2, 2),
    conv!(QConv2DPerChannel, 3, requantizers,          4,  4,  2, 3, 3, 1, 1, 3, 2, 2, 2, 2),
    conv!(QConv2D, 1, requantizer,                     2,  2,  1, 2, 2, 1, 1, 2, 2, 2, 2, 2),
    conv!(QConv2DPerChannel, 2, requantizers,          2,  2,  1, 2, 2, 1, 1, 2, 2, 2, 2, 2),
    conv!(QConv2D, 1, requantizer,                     8,  8,  4, 5, 5, 4, 3, 9, 0, 0, 0, 0),
    conv!(QConv2DPerChannel, 9, requantizers,          8,  8,  4, 5, 5, 4, 3, 9, 0, 0, 0, 0),
    conv!(QConv2D, 1, requantizer,                     3,  3, 16, 3, 3, 1, 1, 2, 1, 1, 1, 1),
    conv!(QConv2DPerChannel, 2, requantizers,          3,  3, 16, 3, 3, 1, 1, 2, 1, 1, 1, 1),
    conv!(QConv2D, 1, requantizer,                    12,  6,  1, 5, 3, 2, 2, 3, 2, 2, 1, 1),
    conv!(QConv2DPerChannel, 3, requantizers,         12,  6,  1, 5, 3, 2, 2, 3, 2, 2, 1, 1),
    //         H   W   C KH KW SH SW PT PB PL PR
    depthwise!( 9,  9,  8, 3, 3, 1, 1, 0, 0, 0, 0),
    depthwise!(13,  5, 12, 3, 3, 1, 1, 1, 1, 1, 1),
    depthwise!( 8,  7,  3, 3, 2, 2, 1, 0, 2, 1, 0),
    depthwise!( 6,  6,  5, 5, 5, 1, 1, 0, 0, 0, 0),
    depthwise!( 3,  3,  4, 3, 3, 1, 1, 0, 0, 0, 0),
    depthwise!( 5,  1,  7, 5, 1, 1, 1, 0, 0, 0, 0),
    depthwise!( 7,  7,  4, 2, 2, 3, 3, 1, 0, 0, 1),
    depthwise!( 2,  2,  1, 2, 2, 1, 1, 2, 2, 2, 2),
    depthwise!(10,  4,  2, 1, 1, 3, 2, 0, 0, 0, 0),
    //                                                      H  W   C   F
    pointwise!(QPointwiseConv2D, 1, requantizer,            4, 4,  8, 16),
    pointwise!(QPointwiseConv2DPerChannel, 16, requantizers, 4, 4,  8, 16),
    pointwise!(QPointwiseConv2D, 1, requantizer,            1, 1, 16, 10),
    pointwise!(QPointwiseConv2DPerChannel, 10, requantizers, 1, 1, 16, 10),
    pointwise!(QPointwiseConv2D, 1, requantizer,            3, 3, 40,  6),
    pointwise!(QPointwiseConv2DPerChannel, 6, requantizers, 3, 3, 40,  6),
    pointwise!(QPointwiseConv2D, 1, requantizer,            3, 3, 33,  5),
    pointwise!(QPointwiseConv2DPerChannel, 5, requantizers, 3, 3, 33,  5),
    pointwise!(QPointwiseConv2D, 1, requantizer,            1, 1, 32,  5),
    pointwise!(QPointwiseConv2DPerChannel, 5, requantizers, 1, 1, 32,  5),
    pointwise!(QPointwiseConv2D, 1, requantizer,            4, 1,  1,  1),
    pointwise!(QPointwiseConv2DPerChannel, 1, requantizers, 4, 1,  1,  1),
    //                                       IN OUT
    dense!(QDense, 1, requantizer,            16, 10),
    dense!(QDensePerChannel, 10, requantizers, 16, 10),
    dense!(QDense, 1, requantizer,            33,  5),
    dense!(QDensePerChannel, 5, requantizers,  33,  5),
    dense!(QDense, 1, requantizer,             1,  1),
    dense!(QDensePerChannel, 1, requantizers,   1,  1),
    dense!(QDense, 1, requantizer,            64,  3),
    dense!(QDensePerChannel, 3, requantizers,  64,  3),
    //       H   W  C KH KW SH SW  F PT PB PL PR DH DW  G
    general!( 9,  9, 3, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 1),
    general!(10, 11, 2, 3, 2, 2, 2, 3, 0, 1, 1, 0, 2, 3, 1),
    general!( 6,  6, 4, 3, 3, 1, 1, 6, 1, 1, 1, 1, 1, 1, 2),
    general!( 5,  5, 3, 3, 3, 1, 1, 6, 1, 1, 1, 1, 1, 1, 3),
    general!( 7,  7, 4, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 4),
    general!( 4,  4, 8, 1, 1, 1, 1, 8, 0, 0, 0, 0, 1, 1, 4),
    general!( 6,  5, 5, 3, 3, 2, 1, 7, 1, 0, 0, 1, 1, 1, 1),
    general!( 4,  4, 2, 3, 3, 1, 1, 3, 3, 3, 3, 3, 3, 3, 1),
    general!( 8,  8, 6, 2, 2, 3, 2, 9, 1, 2, 0, 1, 3, 1, 3),
    //         H  W  C KH KW SH SW  F PT PL OH OW
    transpose!(3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 5, 5),
    transpose!(3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 6, 6),
    transpose!(4, 4, 4, 2, 2, 2, 2, 2, 0, 0, 8, 8),
    transpose!(2, 3, 1, 4, 4, 3, 3, 2, 2, 1, 6, 7),
    transpose!(5, 5, 8, 3, 3, 1, 1, 4, 1, 1, 5, 5),
    transpose!(2, 2, 2, 2, 2, 2, 2, 3, 0, 0, 6, 6),
    transpose!(3, 2, 3, 2, 3, 1, 2, 2, 1, 0, 4, 5),
    //        H  W  C PH PW SH SW PT PB PL PR
    max_pool!(8, 8, 8, 2, 2, 2, 2, 0, 0, 0, 0),
    avg_pool!(8, 8, 8, 2, 2, 2, 2, 0, 0, 0, 0),
    max_pool!(7, 9, 3, 3, 3, 2, 2, 0, 0, 0, 0),
    avg_pool!(7, 9, 3, 3, 3, 2, 2, 0, 0, 0, 0),
    max_pool!(5, 5, 2, 2, 3, 1, 2, 0, 0, 0, 0),
    avg_pool!(5, 5, 2, 2, 3, 1, 2, 0, 0, 0, 0),
    max_pool!(6, 4, 1, 4, 4, 1, 1, 0, 0, 0, 0),
    avg_pool!(6, 4, 1, 4, 4, 1, 1, 0, 0, 0, 0),
    max_pool!(5, 5, 3, 3, 3, 2, 2, 1, 1, 1, 1),
    avg_pool!(5, 5, 3, 3, 3, 2, 2, 1, 1, 1, 1),
    max_pool!(4, 6, 2, 2, 3, 2, 2, 0, 1, 1, 1),
    avg_pool!(4, 6, 2, 2, 3, 2, 2, 0, 1, 1, 1),
    max_pool!(7, 7, 1, 3, 3, 1, 1, 2, 2, 2, 2),
    avg_pool!(7, 7, 1, 3, 3, 1, 1, 2, 2, 2, 2),
    max_pool!(3, 3, 4, 2, 2, 2, 2, 0, 1, 0, 1),
    avg_pool!(3, 3, 4, 2, 2, 2, 2, 0, 1, 0, 1),
    max_pool!(6, 4, 5, 3, 2, 1, 2, 1, 2, 0, 1),
    avg_pool!(6, 4, 5, 3, 2, 1, 2, 1, 2, 0, 1),
    //               H  W   C
    global_avg_pool!(7, 7, 16),
    global_avg_pool!(1, 1,  3),
    global_avg_pool!(5, 3, 10),
];

/// `fuzz_layers.cpp`'s digest of `data`.
pub fn input(data: &[u8]) -> u64 {
    let mut d = Digest::new();
    let [selector, flags, rest @ ..] = data else {
        return d.0;
    };
    let config = usize::from(*selector) % LAYERS.len();
    let use_biases = flags & 1 != 0;
    d.bytes(&(LAYERS.len() as u32).to_le_bytes());
    d.bytes(&(config as u32).to_le_bytes());
    LAYERS[config](&mut Reader::new(rest), use_biases, Mode::Contract, &mut d);

    // Outside the digest: the same bytes without the C++ contract. Only a
    // panic (an overflow or an index) can fail it.
    LAYERS[config](
        &mut Reader::new(rest),
        use_biases,
        Mode::Wide,
        &mut Digest::new(),
    );
    d.0
}
