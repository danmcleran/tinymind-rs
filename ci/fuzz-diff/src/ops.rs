//! The Rust half of `harness/fuzz_ops.cpp`: the same input decoded the same
//! way, through the `tinymind::int8` elementwise, layout, int4 and palette
//! operations. The input layout, the contract and the configuration table
//! are described in the C++ file's header; `CONFIGS` below lists the same
//! configurations in the same order.
//!
//! After the part both halves share (whose outputs go into the digest), the
//! Rust half runs the operation again on the same bytes read without the
//! C++ contract: any multiplier, input shifts and left shifts anywhere in
//! `i32` (both extremes included), requantizer shifts far outside -31..=31,
//! biases over the whole `i32` range, resize tables pointing past the
//! input, palette indices past their table, table strides up to
//! `usize::MAX` and value tables cut short. The C++ is undefined there; the
//! Rust must wrap or saturate and never panic (this crate builds with
//! overflow checks on and `panic = "abort"`). The packing helpers'
//! documented out-of-range answers are asserted there too.

use crate::fuzz_harness::Digest;
use crate::reader::{Mode, Reader};
use tinymind::int8::{
    Palette, QAdd, QAddBroadcast, QArgMax, QBatchMatMul, QConcat, QConcatSlice,
    QConcatSliceRequantized, QConv2DInt4, QConv2DPalettized, QDenseInt4, QDensePalettized,
    QDepthwiseConv2DInt4, QDepthwiseConv2DPalettized, QMinMaxBroadcast, QMul, QMulBroadcast,
    QPRelu, QPad2D, QReduceMax, QResizeBilinear2D, QResizeNearest2D, QSlice, QSub, QSubBroadcast,
    QTranspose, Requantizer, int4_packed_bytes, pack_int4, pack_palette_indices, palette_index,
    palette_packed_bytes, unpack_int4,
};

/// A shift byte outside the contract: -128..=127, and both `i32` extremes.
fn wide_shift(s: u8) -> i32 {
    match s {
        0x7F => i32::MAX,
        0x80 => i32::MIN,
        _ => i32::from(s as i8),
    }
}

/// `readRq` in the C++ harness (as in `fuzz_layers.cpp`).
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
        Mode::Wide => (m as i32, wide_shift(s)),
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

/// `readBiases` in the C++ harness: clamped so that no accumulator of a
/// layer whose outputs read `taps` weights overflows.
fn biases<const N: usize>(r: &mut Reader, mode: Mode, taps: usize) -> [i32; N] {
    let limit = (0x7FFF_FFFF - 65536 * taps as i64) as i32;
    core::array::from_fn(|_| {
        let b = r.u32() as i32;
        match mode {
            Mode::Contract => b.clamp(-limit, limit),
            Mode::Wide => b,
        }
    })
}

fn fill_u8(r: &mut Reader, out: &mut [u8]) {
    for v in out {
        *v = r.u8();
    }
}

fn emit(d: &mut Digest, output: &[i8]) {
    d.bytes(&(output.len() as u32).to_le_bytes());
    for &v in output {
        d.bytes(&[v as u8]);
    }
}

fn emit_u8(d: &mut Digest, output: &[u8]) {
    d.bytes(&(output.len() as u32).to_le_bytes());
    d.bytes(output);
}

/// The parameters of an addition or subtraction (`readAdd`).
struct AddParams {
    za: i8,
    zb: i8,
    left_shift: i32,
    ma: i32,
    sa: i32,
    mb: i32,
    sb: i32,
    rq: Requantizer,
}

fn input_scale(r: &mut Reader, mode: Mode) -> (i32, i32) {
    let m = r.u32();
    let s = r.u8();
    match mode {
        Mode::Contract => (
            if s & 0x80 != 0 {
                m as i32
            } else {
                (0x4000_0000 | (m >> 2)) as i32
            },
            i32::from((s & 0x7F) % 32),
        ),
        Mode::Wide => (m as i32, wide_shift(s)),
    }
}

fn add_params(r: &mut Reader, mode: Mode) -> AddParams {
    let za = r.i8();
    let zb = r.i8();
    let ls = r.u8();
    let left_shift = match mode {
        Mode::Contract => i32::from(ls % 23),
        Mode::Wide => wide_shift(ls),
    };
    let (ma, sa) = input_scale(r, mode);
    let (mb, sb) = input_scale(r, mode);
    let rq = requantizer(r, mode);
    AddParams {
        za,
        zb,
        left_shift,
        ma,
        sa,
        mb,
        sb,
        rq,
    }
}

/// One configuration: decodes its part of the input, runs the operation
/// and emits the output.
type Op = fn(&mut Reader, u8, Mode, &mut Digest);

/// Output size of a window over one axis.
const fn out(n: usize, pad: usize, extent: usize, stride: usize) -> usize {
    (n + pad - extent) / stride + 1
}

/// The layer value of a binary operation, read from the input.
macro_rules! make {
    (add $ty:path, $r:ident, $mode:ident) => {{
        let p = add_params($r, $mode);
        $ty {
            input_a_zero_point: p.za,
            input_b_zero_point: p.zb,
            left_shift: p.left_shift,
            input_a_multiplier: p.ma,
            input_a_shift: p.sa,
            input_b_multiplier: p.mb,
            input_b_shift: p.sb,
            output_requantizer: p.rq,
        }
    }};
    (mul $ty:path, $r:ident, $mode:ident) => {{
        let za = $r.i8();
        let zb = $r.i8();
        let rq = requantizer($r, $mode);
        $ty {
            input_a_zero_point: za,
            input_b_zero_point: zb,
            requantizer: rq,
        }
    }};
    (pick $ty:path, $r:ident, $mode:ident) => {{
        let _ = (&$r, $mode);
        $ty
    }};
}

/// A binary operation whose inputs have one size: a separate output, in
/// place over a, or in place over b.
macro_rules! same {
    ($kind:ident $ty:path, $n:literal) => {
        |r, flags, mode, d| {
            let layer = make!($kind $ty, r, mode);
            let mut a = [0i8; $n];
            r.fill(&mut a);
            let mut b = [0i8; $n];
            r.fill(&mut b);
            match (flags >> 1) & 3 {
                1 => {
                    layer.forward_in_place(&mut a, &b);
                    emit(d, &a);
                }
                2 => {
                    layer.forward_in_place_b(&a, &mut b);
                    emit(d, &b);
                }
                _ => {
                    let mut y = [0i8; $n];
                    layer.forward(&a, &b, &mut y);
                    emit(d, &y);
                }
            }
        }
    };
}

/// A broadcast binary operation: a separate output, or in place over a.
macro_rules! bcast {
    ($kind:ident $ty:path, $n:literal, $nb:literal) => {
        |r, flags, mode, d| {
            let layer = make!($kind $ty, r, mode);
            let mut a = [0i8; $n];
            r.fill(&mut a);
            let mut b = [0i8; $nb];
            r.fill(&mut b);
            if (flags >> 1) & 3 == 1 {
                layer.forward_in_place(&mut a, &b);
                emit(d, &a);
            } else {
                let mut y = [0i8; $n];
                layer.forward(&a, &b, &mut y);
                emit(d, &y);
            }
        }
    };
}

macro_rules! prelu {
    ($n:literal, $nb:literal) => {
        |r, flags, mode, d| {
            let input_zero_point = r.i8();
            let alpha_zero_point = r.i8();
            let positive = requantizer(r, mode);
            let negative = requantizer(r, mode);
            let layer = QPRelu {
                input_zero_point,
                alpha_zero_point,
                positive,
                negative,
            };
            let mut x = [0i8; $n];
            r.fill(&mut x);
            let mut alpha = [0i8; $nb];
            r.fill(&mut alpha);
            if flags & 2 != 0 {
                layer.forward_in_place(&mut x, &alpha);
                emit(d, &x);
            } else {
                let mut y = [0i8; $n];
                layer.forward(&x, &alpha, &mut y);
                emit(d, &y);
            }
        }
    };
}

macro_rules! reduction {
    ($ty:ident, $o:literal, $a:literal, $i:literal) => {
        |r, _, _, d| {
            let mut x = [[[0i8; $i]; $a]; $o];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[0i8; $i]; $o];
            $ty.forward(&x, &mut y);
            emit(d, y.as_flattened());
        }
    };
}

macro_rules! concat2 {
    ($h:literal, $w:literal, $ca:literal, $cb:literal) => {
        |r, _, mode, d| {
            let input_a_zero_point = r.i8();
            let input_b_zero_point = r.i8();
            let requantizer_a = requantizer(r, mode);
            let requantizer_b = requantizer(r, mode);
            let layer = QConcat {
                input_a_zero_point,
                input_b_zero_point,
                requantizer_a,
                requantizer_b,
            };
            let mut a = [[[0i8; $ca]; $w]; $h];
            r.fill(a.as_flattened_mut().as_flattened_mut());
            let mut b = [[[0i8; $cb]; $w]; $h];
            r.fill(b.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $ca + $cb]; $w]; $h];
            layer.forward(&a, &b, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

/// The C++ `QConcatSlice` takes `H * W` pixels.
macro_rules! concat_slice {
    ($h:literal, $w:literal, $ci:literal, $c:literal, $off:literal) => {
        |r, _, _, d| {
            let mut y = [[[0i8; $c]; $w]; $h];
            r.fill(y.as_flattened_mut().as_flattened_mut());
            let mut x = [[[0i8; $ci]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            QConcatSlice::<$off>.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! concat_slice_rq {
    ($h:literal, $w:literal, $ci:literal, $c:literal, $off:literal) => {
        |r, _, mode, d| {
            let input_zero_point = r.i8();
            let requantizer = requantizer(r, mode);
            let layer = QConcatSliceRequantized::<$off> {
                input_zero_point,
                requantizer,
            };
            let mut y = [[[0i8; $c]; $w]; $h];
            r.fill(y.as_flattened_mut().as_flattened_mut());
            let mut x = [[[0i8; $ci]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! pad {
    ($h:literal, $w:literal, $c:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, _, _, d| {
            let pad_value = r.i8();
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $c]; $w + $pl + $pr]; $h + $pt + $pb];
            QPad2D::<$pt, $pb, $pl, $pr> { pad_value }.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
    ($h:literal, $w:literal, $c:literal, $pt:literal, $pb:literal, $pl:literal, $pr:literal,
     $pcf:literal, $pcb:literal) => {
        |r, _, _, d| {
            let pad_value = r.i8();
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $pcf + $c + $pcb]; $w + $pl + $pr]; $h + $pt + $pb];
            QPad2D::<$pt, $pb, $pl, $pr, $pcf, $pcb> { pad_value }.forward_channels(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! slice {
    ($o:literal, $a:literal, $i:literal, $off:literal, $len:literal) => {
        |r, _, _, d| {
            let mut x = [[[0i8; $i]; $a]; $o];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $i]; $len]; $o];
            QSlice::<$off>.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! transpose {
    ($d0:literal, $d1:literal, $d2:literal, $d3:literal, $p0:literal, $p1:literal, $p2:literal,
     $p3:literal) => {
        |r, _, _, d| {
            let mut x = [0i8; $d0 * $d1 * $d2 * $d3];
            r.fill(&mut x);
            let mut y = [0i8; $d0 * $d1 * $d2 * $d3];
            QTranspose::<$d0, $d1, $d2, $d3, $p0, $p1, $p2, $p3>.forward(&x, &mut y);
            emit(d, &y);
        }
    };
}

macro_rules! nearest {
    ($h:literal, $w:literal, $c:literal, $oh:literal, $ow:literal) => {
        |r, _, mode, d| {
            let index = |r: &mut Reader, extent: u16| match mode {
                Mode::Contract => r.u16() % extent,
                Mode::Wide => r.u16(),
            };
            let rows: [u16; $oh] = core::array::from_fn(|_| index(r, $h));
            let columns: [u16; $ow] = core::array::from_fn(|_| index(r, $w));
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $c]; $ow]; $oh];
            QResizeNearest2D {
                rows: &rows,
                columns: &columns,
            }
            .forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! bilinear {
    ($h:literal, $w:literal, $c:literal, $oh:literal, $ow:literal, $ac:literal, $hpc:literal) => {
        |r, _, _, d| {
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $c]; $ow]; $oh];
            QResizeBilinear2D::<$ac, $hpc>.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

/// The C++ `QBatchMatMul<B, M, K, N, AdjX, AdjY, LhsBroadcast,
/// RhsBroadcast>`: lhs is `[LB][M][K]` (`[LB][K][M]` adjoint), rhs
/// `[RB][K][N]` (`[RB][N][K]` adjoint), a broadcast operand one batch.
macro_rules! matmul {
    ($b:literal, $m:literal, $k:literal, $n:literal, $ax:literal, $ay:literal, $lb:literal,
     $rb:literal) => {
        |r, _, mode, d| {
            let lhs_zero_point = r.i8();
            let rhs_zero_point = r.i8();
            let output_requantizer = requantizer(r, mode);
            let layer = QBatchMatMul::<$ax, $ay> {
                lhs_zero_point,
                rhs_zero_point,
                output_requantizer,
            };
            let mut lhs = [[[0i8; if $ax { $m } else { $k }]; if $ax { $k } else { $m }]; if $lb {
                1
            } else {
                $b
            }];
            r.fill(lhs.as_flattened_mut().as_flattened_mut());
            let mut rhs = [[[0i8; if $ay { $k } else { $n }]; if $ay { $n } else { $k }]; if $rb {
                1
            } else {
                $b
            }];
            r.fill(rhs.as_flattened_mut().as_flattened_mut());
            let mut y = [[[0i8; $n]; $m]; $b];
            layer.forward(&lhs, &rhs, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! dense4 {
    ($in:literal, $out:literal) => {
        |r, flags, mode, d| {
            let zp = r.i8();
            let rqs = requantizers::<$out>(r, mode);
            let b = biases::<$out>(r, mode, $in);
            let mut weights = [0u8; int4_packed_bytes($in * $out)];
            fill_u8(r, &mut weights);
            let mut x = [0i8; $in];
            r.fill(&mut x);
            let layer: QDenseInt4<'_, $in, $out, { int4_packed_bytes($in * $out) }> = QDenseInt4 {
                weights: &weights,
                biases: (flags & 1 != 0).then_some(&b),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            emit(d, &layer.forward(&x));
        }
    };
}

macro_rules! conv4 {
    ($h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal, $sw:literal, $f:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, flags, mode, d| {
            const PACKED: usize = int4_packed_bytes($f * $kh * $kw * $c);
            let zp = r.i8();
            let rqs = requantizers::<$f>(r, mode);
            let b = biases::<$f>(r, mode, $kh * $kw * $c);
            let mut weights = [0u8; PACKED];
            fill_u8(r, &mut weights);
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let layer: QConv2DInt4<'_, $c, $kh, $kw, $f, PACKED, $sh, $sw, $pt, $pb, $pl, $pr> =
                QConv2DInt4 {
                    weights: &weights,
                    biases: (flags & 1 != 0).then_some(&b),
                    input_zero_point: zp,
                    requantizers: &rqs,
                };
            let mut y = [[[0i8; $f]; out($w, $pl + $pr, $kw, $sw)]; out($h, $pt + $pb, $kh, $sh)];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! dw4 {
    ($h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal, $sw:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal) => {
        |r, flags, mode, d| {
            const PACKED: usize = int4_packed_bytes($c * $kh * $kw);
            let zp = r.i8();
            let rqs = requantizers::<$c>(r, mode);
            let b = biases::<$c>(r, mode, $kh * $kw);
            let mut weights = [0u8; PACKED];
            fill_u8(r, &mut weights);
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let layer: QDepthwiseConv2DInt4<
                '_,
                $c,
                $kh,
                $kw,
                PACKED,
                $sh,
                $sw,
                $pt,
                $pb,
                $pl,
                $pr,
            > = QDepthwiseConv2DInt4 {
                weights: &weights,
                biases: (flags & 1 != 0).then_some(&b),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let mut y = [[[0i8; $c]; out($w, $pl + $pr, $kw, $sw)]; out($h, $pt + $pb, $kh, $sh)];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! int4_pack {
    ($n:literal) => {
        |r, _, mode, d| {
            const PACKED: usize = int4_packed_bytes($n);
            let mut values = [0i8; $n];
            r.fill(&mut values);
            let packed: [u8; PACKED] = pack_int4(&values);
            emit_u8(d, &packed);
            let unpacked: [i8; 2 * PACKED] =
                core::array::from_fn(|k| unpack_int4(&packed, k).unwrap_or(0));
            emit(d, &unpacked);
            if mode == Mode::Wide {
                for k in [2 * PACKED, 2 * PACKED + 1, usize::MAX] {
                    assert!(unpack_int4(&packed, k).is_none());
                }
            }
        }
    };
}

/// The palette of `$n` weights: `(packed indices, value tables, stride,
/// per channel)`. Inside the contract every index is below the stride
/// (`readIndices`); outside it the indices are raw and the stride, the
/// per-channel flag and the length of the value tables come from the input.
macro_rules! palette {
    ($r:ident, $mode:ident, $n:expr, $bits:literal, $pc:literal, $stride:literal, $tables:expr) => {{
        const PACKED: usize = palette_packed_bytes($n, $bits);
        let (stride, per_channel, cut) = match $mode {
            Mode::Contract => ($stride, $pc, 0),
            Mode::Wide => {
                let s = $r.u16();
                let flip = $r.u8() & 1 != 0;
                let cut = usize::from($r.u8());
                (
                    if s == u16::MAX {
                        usize::MAX
                    } else {
                        usize::from(s)
                    },
                    $pc ^ flip,
                    cut,
                )
            }
        };
        let mut packed = [0u8; PACKED];
        if $mode == Mode::Wide || $stride == 1usize << $bits {
            fill_u8($r, &mut packed);
        } else {
            let indices: [u8; $n] = core::array::from_fn(|_| $r.u8() % $stride);
            packed = pack_palette_indices::<$bits, { $n }, PACKED>(&indices);
        }
        let mut values = [0i8; $tables * $stride];
        $r.fill(&mut values);
        (packed, values, stride, per_channel, cut)
    }};
}

macro_rules! pdense {
    ($in:literal, $out:literal, $bits:literal, $pc:literal, $stride:literal) => {
        |r, flags, mode, d| {
            let zp = r.i8();
            let rqs = requantizers::<$out>(r, mode);
            let b = biases::<$out>(r, mode, $in);
            let (packed, values, table_stride, per_channel, cut) = palette!(
                r,
                mode,
                $in * $out,
                $bits,
                $pc,
                $stride,
                if $pc { $out } else { 1 }
            );
            let mut x = [0i8; $in];
            r.fill(&mut x);
            let layer: QDensePalettized<
                '_,
                $in,
                $out,
                $bits,
                { palette_packed_bytes($in * $out, $bits) },
            > = QDensePalettized {
                weights: Palette {
                    indices: &packed,
                    values: &values[..values.len().saturating_sub(cut)],
                    table_stride,
                    per_channel,
                },
                biases: (flags & 1 != 0).then_some(&b),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            emit(d, &layer.forward(&x));
        }
    };
}

macro_rules! pconv {
    ($h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal, $sw:literal, $f:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal, $bits:literal, $pc:literal, $stride:literal) => {
        |r, flags, mode, d| {
            const PACKED: usize = palette_packed_bytes($f * $kh * $kw * $c, $bits);
            let zp = r.i8();
            let rqs = requantizers::<$f>(r, mode);
            let b = biases::<$f>(r, mode, $kh * $kw * $c);
            let (packed, values, table_stride, per_channel, cut) = palette!(
                r,
                mode,
                $f * $kh * $kw * $c,
                $bits,
                $pc,
                $stride,
                if $pc { $f } else { 1 }
            );
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
            let layer: QConv2DPalettized<
                '_,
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
            > = QConv2DPalettized {
                weights: Palette {
                    indices: &packed,
                    values: &values[..values.len().saturating_sub(cut)],
                    table_stride,
                    per_channel,
                },
                biases: (flags & 1 != 0).then_some(&b),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let mut y = [[[0i8; $f]; out($w, $pl + $pr, $kw, $sw)]; out($h, $pt + $pb, $kh, $sh)];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! pdw {
    ($h:literal, $w:literal, $c:literal, $kh:literal, $kw:literal, $sh:literal, $sw:literal,
     $pt:literal, $pb:literal, $pl:literal, $pr:literal, $bits:literal, $pc:literal, $stride:literal) => {
        |r, flags, mode, d| {
            const PACKED: usize = palette_packed_bytes($c * $kh * $kw, $bits);
            let zp = r.i8();
            let rqs = requantizers::<$c>(r, mode);
            let b = biases::<$c>(r, mode, $kh * $kw);
            let (packed, values, table_stride, per_channel, cut) = palette!(
                r,
                mode,
                $c * $kh * $kw,
                $bits,
                $pc,
                $stride,
                if $pc { $c } else { 1 }
            );
            let mut x = [[[0i8; $c]; $w]; $h];
            r.fill(x.as_flattened_mut().as_flattened_mut());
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
                    values: &values[..values.len().saturating_sub(cut)],
                    table_stride,
                    per_channel,
                },
                biases: (flags & 1 != 0).then_some(&b),
                input_zero_point: zp,
                requantizers: &rqs,
            };
            let mut y = [[[0i8; $c]; out($w, $pl + $pr, $kw, $sw)]; out($h, $pt + $pb, $kh, $sh)];
            layer.forward(&x, &mut y);
            emit(d, y.as_flattened().as_flattened());
        }
    };
}

macro_rules! palette_pack {
    ($n:literal, $bits:literal) => {
        |r, _, mode, d| {
            const PACKED: usize = palette_packed_bytes($n, $bits);
            let mut indices = [0u8; $n];
            fill_u8(r, &mut indices);
            let packed = pack_palette_indices::<$bits, $n, PACKED>(&indices);
            emit_u8(d, &packed);
            let back: [u8; $n] =
                core::array::from_fn(|k| palette_index(&packed, $bits, k).unwrap_or(0xFF));
            emit_u8(d, &back);
            if mode == Mode::Wide {
                // Past the end, and widths outside 1..=7.
                assert!(palette_index(&packed, $bits, PACKED * 8 / $bits).is_none());
                assert!(palette_index(&packed, $bits, usize::MAX).is_none());
                assert!(palette_index(&packed, 0, 0).is_none());
                assert!(palette_index(&packed, 8, 0).is_none());
                assert!(palette_index(&packed, usize::MAX, 1).is_none());
            }
        }
    };
}

/// `kConfigs` in `harness/fuzz_ops.cpp`, in the same order.
#[rustfmt::skip]
const CONFIGS: &[Op] = &[
    same!(add QAdd, 1),
    same!(add QAdd, 37),
    same!(add QAdd, 255),
    same!(add QAdd, 256),
    same!(add QAdd, 300),
    bcast!(add QAddBroadcast, 12, 3),
    bcast!(add QAddBroadcast, 256, 16),
    bcast!(add QAddBroadcast, 300, 1),
    bcast!(add QAddBroadcast, 64, 64),
    same!(add QSub, 1),
    same!(add QSub, 37),
    same!(add QSub, 256),
    same!(add QSub, 700),
    bcast!(add QSubBroadcast::<false>, 12, 4),
    bcast!(add QSubBroadcast::<true>, 12, 4),
    bcast!(add QSubBroadcast::<true>, 512, 8),
    bcast!(add QSubBroadcast::<false>, 256, 256),
    same!(mul QMul, 1),
    same!(mul QMul, 37),
    same!(mul QMul, 300),
    bcast!(mul QMulBroadcast, 12, 3),
    bcast!(mul QMulBroadcast, 256, 1),
    prelu!(1, 1),
    prelu!(48, 8),
    prelu!(30, 30),
    prelu!(64, 1),
    same!(pick QMinMaxBroadcast::<true>, 16),
    same!(pick QMinMaxBroadcast::<false>, 16),
    bcast!(pick QMinMaxBroadcast::<true>, 24, 4),
    bcast!(pick QMinMaxBroadcast::<false>, 24, 1),
    //                     O    A  I
    reduction!(QReduceMax, 1,   1, 1),
    reduction!(QReduceMax, 3,   5, 4),
    reduction!(QReduceMax, 2, 128, 3),
    reduction!(QArgMax,    1,   1, 1),
    reduction!(QArgMax,    3,   5, 4),
    reduction!(QArgMax,    2, 128, 2),
    //      H  W CA CB
    concat2!(2, 3, 4, 5),
    concat2!(1, 1, 1, 1),
    concat2!(4, 4, 8, 3),
    //               H  W CI  C OFF
    concat_slice!(   2, 3, 3, 8, 2),
    concat_slice!(   4, 1, 1, 1, 0),
    concat_slice_rq!(3, 2, 3, 8, 5),
    concat_slice_rq!(3, 3, 4, 4, 0),
    //   H  W  C PT PB PL PR PCF PCB
    pad!(3, 4, 2, 1, 0, 2, 1),
    pad!(1, 1, 1, 2, 2, 2, 2),
    pad!(2, 2, 3, 0, 1, 1, 0, 2, 1),
    //     O  A  I OFF LEN
    slice!(2, 7, 3, 2, 4),
    slice!(1, 5, 1, 0, 5),
    slice!(4, 9, 2, 8, 1),
    //         D0 D1 D2 D3 P0 P1 P2 P3
    transpose!(2, 3, 4, 5, 0, 2, 3, 1),
    transpose!(2, 3, 4, 5, 3, 2, 1, 0),
    transpose!(1, 6, 1, 7, 1, 3, 0, 2),
    //       H  W  C OH OW
    nearest!(4, 5, 3, 7, 2),
    nearest!(1, 1, 2, 3, 3),
    nearest!(6, 6, 1, 6, 6),
    //        H  W  C  OH  OW  align  half
    bilinear!(2, 2, 1, 65, 65, false, false),
    bilinear!(4, 5, 3, 7, 9, false, false),
    bilinear!(5, 4, 2, 3, 3, true, false),
    bilinear!(3, 7, 2, 8, 5, false, true),
    bilinear!(1, 1, 3, 4, 4, false, true),
    bilinear!(6, 6, 1, 1, 1, true, false),
    //      B  M    K  N  adjX   adjY   lhsB   rhsB
    matmul!(1, 1,   1, 1, false, false, false, false),
    matmul!(2, 3,   5, 4, false, false, false, false),
    matmul!(2, 3,   5, 4, true,  false, false, false),
    matmul!(2, 3,   5, 4, false, true,  false, false),
    matmul!(2, 3,   5, 4, true,  true,  false, false),
    matmul!(3, 2,   7, 3, false, false, true,  false),
    matmul!(3, 2,   7, 3, false, true,  false, true),
    matmul!(1, 4, 300, 2, false, false, false, false),
    //     IN OUT
    dense4!(3, 2),
    dense4!(16, 10),
    dense4!(64, 5),
    dense4!(33, 7),
    //    H  W   C KH KW SH SW   F PT PB PL PR
    conv4!(6, 6,  2, 3, 3, 1, 1,  4, 1, 1, 1, 1),
    conv4!(5, 5,  8, 3, 3, 1, 1, 16, 1, 1, 1, 1),
    conv4!(4, 4, 16, 3, 3, 2, 2,  8, 1, 0, 0, 1),
    conv4!(3, 5, 40, 1, 3, 1, 1, 10, 0, 0, 1, 1),
    conv4!(5, 4,  3, 3, 3, 1, 2, 41, 0, 1, 1, 0),
    //  H  W   C KH KW SH SW PT PB PL PR
    dw4!(6, 6,  4, 3, 3, 1, 1, 1, 1, 1, 1),
    dw4!(8, 8, 40, 5, 6, 1, 1, 0, 0, 0, 0),
    dw4!(5, 7,  3, 2, 3, 2, 2, 1, 0, 2, 1),
    int4_pack!(1),
    int4_pack!(7),
    int4_pack!(32),
    //       IN OUT BITS PC  STRIDE
    pdense!(   3, 2, 1, true, 2),
    pdense!(  16, 8, 3, true, 8),
    pdense!(  17, 5, 3, false, 6),
    pdense!(  33, 7, 7, true, 128),
    pdense!(   5, 3, 4, true, 11),
    pdense!(1100, 2, 2, true, 4),
    //    H  W   C KH KW SH SW  F PT PB PL PR BITS PC  STRIDE
    pconv!(6, 6,  2, 3, 3, 1, 1, 4, 1, 1, 1, 1, 3, true, 8),
    pconv!(4, 4,  8, 1, 1, 1, 1, 8, 0, 0, 0, 0, 4, true, 16),
    pconv!(5, 7,  3, 2, 3, 2, 1, 5, 0, 1, 1, 0, 1, false, 2),
    pconv!(8, 8, 16, 3, 3, 2, 2, 8, 1, 1, 1, 1, 5, true, 32),
    //  H  W    C KH KW SH SW PT PB PL PR BITS PC  STRIDE
    pdw!(6, 6,   4, 3, 3, 1, 1, 1, 1, 1, 1, 2, true, 4),
    pdw!(5, 4,   7, 3, 2, 2, 1, 0, 1, 1, 0, 6, false, 50),
    pdw!(5, 5, 130, 3, 3, 1, 1, 1, 1, 1, 1, 3, true, 5),
    palette_pack!(9, 3),
    palette_pack!(16, 7),
    palette_pack!(5, 1),
];

/// `fuzz_ops.cpp`'s digest of `data`.
pub fn input(data: &[u8]) -> u64 {
    let mut d = Digest::new();
    let [selector, flags, rest @ ..] = data else {
        return d.0;
    };
    let config = usize::from(*selector) % CONFIGS.len();
    d.bytes(&(CONFIGS.len() as u32).to_le_bytes());
    d.bytes(&(config as u32).to_le_bytes());
    CONFIGS[config](&mut Reader::new(rest), *flags, Mode::Contract, &mut d);

    // Outside the digest: the same bytes without the C++ contract. Only a
    // panic (an overflow, an index or a failed assertion) can fail it.
    CONFIGS[config](
        &mut Reader::new(rest),
        *flags,
        Mode::Wide,
        &mut Digest::new(),
    );
    d.0
}
