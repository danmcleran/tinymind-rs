/*
 * Fuzz harness for tinymind (C++)'s int8 elementwise, layout and
 * low-bit-weight operations, written for tinymind-rs's differential fuzzer
 * in tinymind (C++)'s harness style: scripts/fuzz-diff.sh builds it with
 * diff_main.cpp, and ci/fuzz-diff/src/ops.rs runs the same bytes through
 * the Rust operations. Every output goes to tinymind_fuzz::emit, and the
 * two digests must be equal.
 *
 * Covered: QAdd, QAddBroadcast, QSub, QSubBroadcast (both orders), QMul,
 * QMulBroadcast, QPRelu, QMinMaxBroadcast, QReduceMax, QArgMax,
 * QConcat2_2D, QConcatSlice, QConcatSliceRequantized, QPad2D (spatial and
 * channel padding), QSlice, QTranspose, QResizeNearest2D,
 * QResizeBilinear2D, QBatchMatMul, the int4 layers (QDenseInt4,
 * QConv2DInt4, QDepthwiseConv2DInt4) with packInt4 / unpackInt4, and the
 * palettized layers (QDensePalettized, QConv2DPalettized,
 * QDepthwiseConv2DPalettized) with packPaletteIndices / paletteIndex.
 *
 * Shapes are template parameters on both sides, so the harness holds a
 * fixed table of configurations (kConfigs below; ops.rs lists the same ones
 * in the same order) and the first input byte picks one.
 *
 * Input:
 *
 *   0      configuration, modulo the table size
 *   1      flags: bit 0 biases present (the int4 and palette layers);
 *          bits 1-2 the form of a binary operation: 1 writes the result over
 *          the first input (the C++ passes it as the output), 2 over the
 *          second (operations whose inputs have one size), else a separate
 *          output. Also bit 1 for QPRelu: in place.
 *   then   per operation, in this order:
 *          add and sub: zero points a and b, left shift byte, then for a
 *          and b a multiplier (4 bytes) and a shift byte, the output
 *          requantizer, a, b
 *          mul: zero points a and b, the requantizer, a, b
 *          prelu: input and alpha zero points, the positive and negative
 *          requantizers, the input, alpha
 *          min, max, reductions, pad, slice, transpose, bilinear: the
 *          pad value (pad only), the inputs
 *          concat: zero points a and b, two requantizers, a, b
 *          concat slices: the zero point and requantizer (requantized form
 *          only), the output's prior contents, the input
 *          nearest resize: the row table (2 bytes each), the column table,
 *          the input
 *          batch matmul: zero points, the requantizer, lhs, rhs
 *          int4 and palette layers: input zero point, one requantizer per
 *          output channel, one bias per output channel (4 bytes each, read
 *          even when the flag leaves them out), the weights, the input
 *          int4 and palette packing: the values or indices
 *
 * Contract, enforced by decoding:
 *   - Requantizers as in fuzz_layers.cpp (9 bytes, shift -31..31).
 *   - Add and sub: left shift byte % 23; each input's multiplier is the
 *     int32 read when bit 7 of its shift byte is set, else 2^30 plus its top
 *     30 bits; the input shift is (byte & 0x7F) % 32. Then |(q - zp) <<
 *     left_shift| < 2^30 and each rescaled input is at most that in
 *     magnitude, so the int32 sum of the two never overflows (UB in the
 *     C++; the Rust wraps).
 *   - Biases clamped to +-(2^31 - 1 - 65536 * taps), taps the weights one
 *     output reads: no accumulator overflows.
 *   - Nearest resize: each table entry modulo the input extent (the C++
 *     reads out of bounds past it; the Rust skips the pixel).
 *   - Palette indices below the table stride: for a stride of 2^bits the
 *     packed bytes as read (every index is in range), else one byte per
 *     weight, modulo the stride, packed with packPaletteIndices.
 * Reads past the end return 0, so a short input gives zero tensors.
 *
 * Copyright (c) 2026 Dan McLeran. MIT (see LICENSE).
 */
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fuzz_check.hpp"
#include "qadd.hpp"
#include "qaffine.hpp"
#include "qbatchmatmul.hpp"
#include "qconcat.hpp"
#include "qint4.hpp"
#include "qlayout.hpp"
#include "qminmax.hpp"
#include "qmul.hpp"
#include "qpad.hpp"
#include "qpalette.hpp"
#include "qprelu.hpp"
#include "qresize.hpp"

namespace {

typedef tinymind::Requantizer<int32_t, int8_t> Rq;

struct ByteReader
{
    const uint8_t* p;
    std::size_t n;
    std::size_t i;

    ByteReader(const uint8_t* data, std::size_t size) : p(data), n(size), i(0)
    {
    }

    uint8_t u8()
    {
        return (i < n) ? p[i++] : static_cast<uint8_t>(0);
    }

    int8_t i8()
    {
        return static_cast<int8_t>(u8());
    }

    uint16_t u16()
    {
        // One read per statement: the order of reads in one expression is
        // unspecified.
        const uint32_t b0 = u8();
        const uint32_t b1 = u8();
        return static_cast<uint16_t>(b0 | (b1 << 8));
    }

    uint32_t u32()
    {
        const uint32_t b0 = u8();
        const uint32_t b1 = u8();
        const uint32_t b2 = u8();
        const uint32_t b3 = u8();
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    void i8s(int8_t* dst, std::size_t count)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            dst[k] = i8();
        }
    }

    void u8s(uint8_t* dst, std::size_t count)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            dst[k] = u8();
        }
    }
};

Rq readRq(ByteReader& br)
{
    const uint32_t m = br.u32();
    const uint8_t s = br.u8();
    const int8_t zp = br.i8();
    const uint8_t range = br.u8();
    const int8_t lo = br.i8();
    const int8_t hi = br.i8();
    Rq rq;
    rq.multiplier = ((s & 0x80u) != 0u) ? static_cast<int32_t>(m) : static_cast<int32_t>(0x40000000u | (m >> 2));
    rq.shift = static_cast<int32_t>((s & 0x7Fu) % 63u) - 31;
    rq.zero_point = zp;
    switch (range % 4u)
    {
    case 0: rq.qmin = -128; rq.qmax = 127; break;
    case 1: rq.qmin = zp; rq.qmax = 127; break;
    default: rq.qmin = lo; rq.qmax = hi; break;
    }
    return rq;
}

void readRqs(ByteReader& br, Rq* rqs, std::size_t n)
{
    for (std::size_t k = 0; k < n; ++k)
    {
        rqs[k] = readRq(br);
    }
}

void readBiases(ByteReader& br, int32_t* biases, std::size_t n, std::size_t taps)
{
    const int32_t limit = static_cast<int32_t>(0x7FFFFFFF - static_cast<int64_t>(65536) * static_cast<int64_t>(taps));
    for (std::size_t k = 0; k < n; ++k)
    {
        const int32_t v = static_cast<int32_t>(br.u32());
        biases[k] = (v > limit) ? limit : ((v < -limit) ? -limit : v);
    }
}

void emitU32(uint32_t v)
{
    // Byte by byte, so the digest does not depend on the host's byte order.
    const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 24)};
    tinymind_fuzz::emit(b, 4);
}

void emitOut(const void* data, std::size_t n)
{
    emitU32(static_cast<uint32_t>(n));
    tinymind_fuzz::emit(data, n);
}

unsigned form(uint8_t flags)
{
    return (flags >> 1) & 3u;
}

// ---- add, sub ---------------------------------------------------------

struct AddParams
{
    int8_t zpA;
    int8_t zpB;
    int32_t leftShift;
    int32_t multA;
    int32_t shiftA;
    int32_t multB;
    int32_t shiftB;
    Rq rq;
};

void readInputScale(ByteReader& br, int32_t& mult, int32_t& shift)
{
    const uint32_t m = br.u32();
    const uint8_t s = br.u8();
    mult = ((s & 0x80u) != 0u) ? static_cast<int32_t>(m) : static_cast<int32_t>(0x40000000u | (m >> 2));
    shift = static_cast<int32_t>((s & 0x7Fu) % 32u);
}

AddParams readAdd(ByteReader& br)
{
    AddParams p;
    p.zpA = br.i8();
    p.zpB = br.i8();
    p.leftShift = static_cast<int32_t>(br.u8() % 23u);
    readInputScale(br, p.multA, p.shiftA);
    readInputScale(br, p.multB, p.shiftB);
    p.rq = readRq(br);
    return p;
}

// Runs a two-input operation in the form the flags pick and emits the
// result. In place: the C++ passes an input as the output.
template<typename Layer, std::size_t N, std::size_t NB>
void binaryForms(const Layer& layer, int8_t* a, int8_t* b, uint8_t flags)
{
    if (form(flags) == 1u)
    {
        layer.forward(a, b, a);
        emitOut(a, N);
    }
    else if ((form(flags) == 2u) && (N == NB))
    {
        layer.forward(a, b, b);
        emitOut(b, NB);
    }
    else
    {
        int8_t out[N];
        std::memset(out, 0, N);
        layer.forward(a, b, out);
        emitOut(out, N);
    }
}

template<typename Layer, std::size_t N, std::size_t NB>
void addLike(ByteReader& br, uint8_t flags)
{
    const AddParams p = readAdd(br);
    int8_t a[N];
    br.i8s(a, N);
    int8_t b[NB];
    br.i8s(b, NB);
    Layer layer;
    layer.input_a_zero_point = p.zpA;
    layer.input_b_zero_point = p.zpB;
    layer.left_shift = p.leftShift;
    layer.input_a_multiplier = p.multA;
    layer.input_a_shift = p.shiftA;
    layer.input_b_multiplier = p.multB;
    layer.input_b_shift = p.shiftB;
    layer.output_requantizer = p.rq;
    binaryForms<Layer, N, NB>(layer, a, b, flags);
}

// ---- mul, min, max, prelu ----------------------------------------------

template<typename Layer, std::size_t N, std::size_t NB>
void mulLike(ByteReader& br, uint8_t flags)
{
    Layer layer;
    layer.input_a_zero_point = br.i8();
    layer.input_b_zero_point = br.i8();
    layer.requantizer = readRq(br);
    int8_t a[N];
    br.i8s(a, N);
    int8_t b[NB];
    br.i8s(b, NB);
    binaryForms<Layer, N, NB>(layer, a, b, flags);
}

template<std::size_t N, std::size_t NB, bool Maximum>
void minMax(ByteReader& br, uint8_t flags)
{
    int8_t a[N];
    br.i8s(a, N);
    int8_t b[NB];
    br.i8s(b, NB);
    const tinymind::QMinMaxBroadcast<int8_t, N, NB, Maximum> layer = {};
    binaryForms<tinymind::QMinMaxBroadcast<int8_t, N, NB, Maximum>, N, NB>(layer, a, b, flags);
}

template<std::size_t N, std::size_t NB>
void prelu(ByteReader& br, uint8_t flags)
{
    tinymind::QPRelu<int8_t, int8_t, N, NB> layer;
    layer.input_zero_point = br.i8();
    layer.alpha_zero_point = br.i8();
    layer.positive = readRq(br);
    layer.negative = readRq(br);
    int8_t x[N];
    br.i8s(x, N);
    int8_t alpha[NB];
    br.i8s(alpha, NB);
    if ((flags & 2u) != 0u)
    {
        layer.forward(x, alpha, x);
        emitOut(x, N);
    }
    else
    {
        int8_t out[N];
        std::memset(out, 0, N);
        layer.forward(x, alpha, out);
        emitOut(out, N);
    }
}

// ---- reductions --------------------------------------------------------

template<std::size_t O, std::size_t A, std::size_t I>
void reduceMax(ByteReader& br, uint8_t)
{
    int8_t in[O * A * I];
    br.i8s(in, O * A * I);
    int8_t out[O * I];
    std::memset(out, 0, O * I);
    tinymind::QReduceMax<int8_t, O, A, I>().forward(in, out);
    emitOut(out, O * I);
}

template<std::size_t O, std::size_t A, std::size_t I>
void argMax(ByteReader& br, uint8_t)
{
    int8_t in[O * A * I];
    br.i8s(in, O * A * I);
    int8_t out[O * I];
    std::memset(out, 0, O * I);
    tinymind::QArgMax<int8_t, int8_t, O, A, I>().forward(in, out);
    emitOut(out, O * I);
}

// ---- concatenation, padding, layout ------------------------------------

template<std::size_t H, std::size_t W, std::size_t CA, std::size_t CB>
void concat(ByteReader& br, uint8_t)
{
    tinymind::QConcat2_2D<int8_t, int8_t, int8_t, H, W, CA, CB> layer;
    layer.input_a_zero_point = br.i8();
    layer.input_b_zero_point = br.i8();
    layer.requantizer_a = readRq(br);
    layer.requantizer_b = readRq(br);
    int8_t a[H * W * CA];
    br.i8s(a, H * W * CA);
    int8_t b[H * W * CB];
    br.i8s(b, H * W * CB);
    int8_t out[H * W * (CA + CB)];
    std::memset(out, 0, sizeof(out));
    layer.forward(a, b, out);
    emitOut(out, sizeof(out));
}

template<std::size_t P, std::size_t CI, std::size_t C, std::size_t Offset>
void concatSlice(ByteReader& br, uint8_t)
{
    int8_t out[P * C];
    br.i8s(out, P * C);
    int8_t in[P * CI];
    br.i8s(in, P * CI);
    tinymind::QConcatSlice<int8_t, P, CI, C, Offset>().forward(in, out);
    emitOut(out, P * C);
}

template<std::size_t P, std::size_t CI, std::size_t C, std::size_t Offset>
void concatSliceRq(ByteReader& br, uint8_t)
{
    tinymind::QConcatSliceRequantized<int8_t, int8_t, P, CI, C, Offset> layer;
    layer.input_zero_point = br.i8();
    layer.requantizer = readRq(br);
    int8_t out[P * C];
    br.i8s(out, P * C);
    int8_t in[P * CI];
    br.i8s(in, P * CI);
    layer.forward(in, out);
    emitOut(out, P * C);
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t PT, std::size_t PB, std::size_t PL,
         std::size_t PR, std::size_t PCF, std::size_t PCB>
void pad(ByteReader& br, uint8_t)
{
    typedef tinymind::QPad2D<int8_t, H, W, C, PT, PB, PL, PR, PCF, PCB> Layer;
    Layer layer;
    layer.pad_value = br.i8();
    int8_t in[Layer::InputSize];
    br.i8s(in, Layer::InputSize);
    int8_t out[Layer::OutputSize];
    std::memset(out, 0, Layer::OutputSize);
    layer.forward(in, out);
    emitOut(out, Layer::OutputSize);
}

template<std::size_t O, std::size_t A, std::size_t I, std::size_t Offset, std::size_t Length>
void slice(ByteReader& br, uint8_t)
{
    typedef tinymind::QSlice<int8_t, O, A, I, Offset, Length> Layer;
    int8_t in[Layer::InputSize];
    br.i8s(in, Layer::InputSize);
    int8_t out[Layer::OutputSize];
    std::memset(out, 0, Layer::OutputSize);
    Layer().forward(in, out);
    emitOut(out, Layer::OutputSize);
}

template<std::size_t D0, std::size_t D1, std::size_t D2, std::size_t D3, std::size_t P0, std::size_t P1,
         std::size_t P2, std::size_t P3>
void transpose(ByteReader& br, uint8_t)
{
    typedef tinymind::QTranspose<int8_t, D0, D1, D2, D3, P0, P1, P2, P3> Layer;
    int8_t in[Layer::Size];
    br.i8s(in, Layer::Size);
    int8_t out[Layer::Size];
    std::memset(out, 0, Layer::Size);
    Layer().forward(in, out);
    emitOut(out, Layer::Size);
}

// ---- resize, batch matmul ----------------------------------------------

template<std::size_t H, std::size_t W, std::size_t C, std::size_t OH, std::size_t OW>
void nearest(ByteReader& br, uint8_t)
{
    uint16_t rows[OH];
    for (uint16_t& r : rows)
    {
        r = static_cast<uint16_t>(br.u16() % H);
    }
    uint16_t columns[OW];
    for (uint16_t& c : columns)
    {
        c = static_cast<uint16_t>(br.u16() % W);
    }
    int8_t in[H * W * C];
    br.i8s(in, H * W * C);
    int8_t out[OH * OW * C];
    std::memset(out, 0, sizeof(out));
    tinymind::QResizeNearest2D<int8_t, H, W, C, OH, OW> layer;
    layer.rows = rows;
    layer.columns = columns;
    layer.forward(in, out);
    emitOut(out, sizeof(out));
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t OH, std::size_t OW, bool AlignCorners,
         bool HalfPixelCenters>
void bilinear(ByteReader& br, uint8_t)
{
    int8_t in[H * W * C];
    br.i8s(in, H * W * C);
    int8_t out[OH * OW * C];
    std::memset(out, 0, sizeof(out));
    tinymind::QResizeBilinear2D<int8_t, H, W, C, OH, OW, AlignCorners, HalfPixelCenters>().forward(in, out);
    emitOut(out, sizeof(out));
}

template<std::size_t B, std::size_t M, std::size_t K, std::size_t N, bool AdjX, bool AdjY, bool LhsBroadcast,
         bool RhsBroadcast>
void matmul(ByteReader& br, uint8_t)
{
    typedef tinymind::QBatchMatMul<int8_t, B, M, K, N, AdjX, AdjY, LhsBroadcast, RhsBroadcast> Layer;
    Layer layer;
    layer.lhs_zero_point = br.i8();
    layer.rhs_zero_point = br.i8();
    layer.output_requantizer = readRq(br);
    int8_t lhs[Layer::LhsSize];
    br.i8s(lhs, Layer::LhsSize);
    int8_t rhs[Layer::RhsSize];
    br.i8s(rhs, Layer::RhsSize);
    int8_t out[Layer::OutputSize];
    std::memset(out, 0, Layer::OutputSize);
    layer.forward(lhs, rhs, out);
    emitOut(out, Layer::OutputSize);
}

// ---- int4 --------------------------------------------------------------

// Every int4 layer: input zero point, a requantizer and a bias per output
// channel, the packed weights, the input.
template<typename Layer, std::size_t In, std::size_t Weights, std::size_t Out, std::size_t Channels,
         std::size_t Taps>
void int4Layer(ByteReader& br, uint8_t flags)
{
    const int8_t zp = br.i8();
    Rq rqs[Channels];
    readRqs(br, rqs, Channels);
    int32_t biases[Channels];
    readBiases(br, biases, Channels, Taps);
    uint8_t weights[tinymind::int4PackedBytes(Weights)];
    br.u8s(weights, sizeof(weights));
    int8_t input[In];
    br.i8s(input, In);
    int8_t output[Out];
    std::memset(output, 0, Out);
    Layer layer;
    layer.weights = weights;
    layer.biases = ((flags & 1u) != 0u) ? biases : nullptr;
    layer.input_zero_point = zp;
    layer.requantizers = rqs;
    layer.forward(input, output);
    emitOut(output, Out);
}

template<std::size_t N>
void int4Pack(ByteReader& br, uint8_t)
{
    int8_t values[N];
    br.i8s(values, N);
    uint8_t packed[tinymind::int4PackedBytes(N)];
    tinymind::packInt4(values, N, packed);
    emitOut(packed, sizeof(packed));
    // Every nibble back, the trailing one too.
    int8_t unpacked[2 * sizeof(packed)];
    for (std::size_t k = 0; k < 2 * sizeof(packed); ++k)
    {
        unpacked[k] = tinymind::unpackInt4(packed, k);
    }
    emitOut(unpacked, sizeof(unpacked));
}

// ---- palette -----------------------------------------------------------

// The packed indices of n weights, every index below the stride.
template<std::size_t N, std::size_t Bits, std::size_t Stride>
void readIndices(ByteReader& br, uint8_t* packed)
{
    if (Stride == (static_cast<std::size_t>(1) << Bits))
    {
        br.u8s(packed, tinymind::palettePackedBytes(N, Bits));
        return;
    }
    uint8_t indices[N];
    for (uint8_t& v : indices)
    {
        v = static_cast<uint8_t>(br.u8() % Stride);
    }
    tinymind::packPaletteIndices(indices, N, Bits, packed);
}

template<typename Layer, std::size_t In, std::size_t Weights, std::size_t Out, std::size_t Channels,
         std::size_t Taps, std::size_t Bits, bool PerChannel, std::size_t Stride>
void paletteLayer(ByteReader& br, uint8_t flags)
{
    const int8_t zp = br.i8();
    Rq rqs[Channels];
    readRqs(br, rqs, Channels);
    int32_t biases[Channels];
    readBiases(br, biases, Channels, Taps);
    uint8_t packed[tinymind::palettePackedBytes(Weights, Bits)];
    readIndices<Weights, Bits, Stride>(br, packed);
    int8_t values[(PerChannel ? Channels : 1) * Stride];
    br.i8s(values, sizeof(values));
    int8_t input[In];
    br.i8s(input, In);
    int8_t output[Out];
    std::memset(output, 0, Out);
    Layer layer;
    layer.weights.indices = packed;
    layer.weights.values = values;
    layer.biases = ((flags & 1u) != 0u) ? biases : nullptr;
    layer.input_zero_point = zp;
    layer.requantizers = rqs;
    layer.forward(input, output);
    emitOut(output, Out);
}

template<std::size_t N, std::size_t Bits>
void palettePack(ByteReader& br, uint8_t)
{
    uint8_t indices[N];
    br.u8s(indices, N);
    uint8_t packed[tinymind::palettePackedBytes(N, Bits)];
    tinymind::packPaletteIndices(indices, N, Bits, packed);
    emitOut(packed, sizeof(packed));
    uint8_t back[N];
    for (std::size_t k = 0; k < N; ++k)
    {
        back[k] = static_cast<uint8_t>(tinymind::paletteIndex(packed, Bits, k));
    }
    emitOut(back, N);
}

typedef void (*Config)(ByteReader&, uint8_t);

#define ADD(N) &addLike<tinymind::QAdd<int8_t, int8_t, int8_t, N>, N, N>
#define ADD_B(N, NB) &addLike<tinymind::QAddBroadcast<int8_t, int8_t, int8_t, N, NB>, N, NB>
#define SUB(N) &addLike<tinymind::QSub<int8_t, int8_t, int8_t, N>, N, N>
#define SUB_B(N, NB, R) &addLike<tinymind::QSubBroadcast<int8_t, int8_t, int8_t, N, NB, R>, N, NB>
#define MUL(N) &mulLike<tinymind::QMul<int8_t, int8_t, int8_t, N>, N, N>
#define MUL_B(N, NB) &mulLike<tinymind::QMulBroadcast<int8_t, int8_t, int8_t, N, NB>, N, NB>
#define OUT_EXTENT(N, P, K, S) (((N) + (P) - (K)) / (S) + 1)
#define DENSE4(IN, OUT) \
    &int4Layer<tinymind::QDenseInt4<int8_t, int32_t, int8_t, IN, OUT>, IN, IN * OUT, OUT, OUT, IN>
#define CONV4(H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR)                                                         \
    &int4Layer<tinymind::QConv2DInt4<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR>, H * W * C, \
               F * KH * KW * C, OUT_EXTENT(H, PT + PB, KH, SH) * OUT_EXTENT(W, PL + PR, KW, SW) * F, F, KH * KW * C>
#define DW4(H, W, C, KH, KW, SH, SW, PT, PB, PL, PR)                                                                \
    &int4Layer<tinymind::QDepthwiseConv2DInt4<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR>,       \
               H * W * C, C * KH * KW, OUT_EXTENT(H, PT + PB, KH, SH) * OUT_EXTENT(W, PL + PR, KW, SW) * C, C, KH * KW>
#define PDENSE(IN, OUT, BITS, PC, STRIDE)                                                                     \
    &paletteLayer<tinymind::QDensePalettized<int8_t, int32_t, int8_t, IN, OUT, BITS, PC, STRIDE>, IN, IN * OUT, \
                  OUT, OUT, IN, BITS, PC, STRIDE>
#define PCONV(H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR, BITS, PC, STRIDE)                                      \
    &paletteLayer<tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR, \
                                              BITS, PC, STRIDE>,                                                 \
                  H * W * C, F * KH * KW * C,                                                                    \
                  OUT_EXTENT(H, PT + PB, KH, SH) * OUT_EXTENT(W, PL + PR, KW, SW) * F, F, KH * KW * C, BITS, PC, \
                  STRIDE>
#define PDW(H, W, C, KH, KW, SH, SW, PT, PB, PL, PR, BITS, PC, STRIDE)                                              \
    &paletteLayer<tinymind::QDepthwiseConv2DPalettized<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, \
                                                       PR, BITS, PC, STRIDE>,                                       \
                  H * W * C, C * KH * KW, OUT_EXTENT(H, PT + PB, KH, SH) * OUT_EXTENT(W, PL + PR, KW, SW) * C, C,   \
                  KH * KW, BITS, PC, STRIDE>

// The same list, in the same order, as CONFIGS in ci/fuzz-diff/src/ops.rs.
const Config kConfigs[] = {
    // Addition and subtraction: 255 elements take the Rust element path,
    // 256 and more its table path.
    ADD(1),
    ADD(37),
    ADD(255),
    ADD(256),
    ADD(300),
    ADD_B(12, 3),
    ADD_B(256, 16),
    ADD_B(300, 1),
    ADD_B(64, 64),
    SUB(1),
    SUB(37),
    SUB(256),
    SUB(700),
    SUB_B(12, 4, false),
    SUB_B(12, 4, true),
    SUB_B(512, 8, true),
    SUB_B(256, 256, false),
    MUL(1),
    MUL(37),
    MUL(300),
    MUL_B(12, 3),
    MUL_B(256, 1),
    &prelu<1, 1>,
    &prelu<48, 8>,
    &prelu<30, 30>,
    &prelu<64, 1>,
    &minMax<16, 16, true>,
    &minMax<16, 16, false>,
    &minMax<24, 4, true>,
    &minMax<24, 1, false>,
    //          O    A  I
    &reduceMax<1, 1, 1>,
    &reduceMax<3, 5, 4>,
    &reduceMax<2, 128, 3>,
    &argMax<1, 1, 1>,
    &argMax<3, 5, 4>,
    &argMax<2, 128, 2>,
    //       H  W CA CB
    &concat<2, 3, 4, 5>,
    &concat<1, 1, 1, 1>,
    &concat<4, 4, 8, 3>,
    //             P  CI C  OFF
    &concatSlice<  6, 3, 8, 2>,
    &concatSlice<  4, 1, 1, 0>,
    &concatSliceRq<6, 3, 8, 5>,
    &concatSliceRq<9, 4, 4, 0>,
    //   H  W  C PT PB PL PR PCF PCB
    &pad<3, 4, 2, 1, 0, 2, 1, 0, 0>,
    &pad<1, 1, 1, 2, 2, 2, 2, 0, 0>,
    &pad<2, 2, 3, 0, 1, 1, 0, 2, 1>,
    //     O  A  I OFF LEN
    &slice<2, 7, 3, 2, 4>,
    &slice<1, 5, 1, 0, 5>,
    &slice<4, 9, 2, 8, 1>,
    //         D0 D1 D2 D3 P0 P1 P2 P3
    &transpose<2, 3, 4, 5, 0, 2, 3, 1>,
    &transpose<2, 3, 4, 5, 3, 2, 1, 0>,
    &transpose<1, 6, 1, 7, 1, 3, 0, 2>,
    //       H  W  C OH OW
    &nearest<4, 5, 3, 7, 2>,
    &nearest<1, 1, 2, 3, 3>,
    &nearest<6, 6, 1, 6, 6>,
    //        H  W  C  OH  OW  align  half
    &bilinear<2, 2, 1, 65, 65, false, false>, // the lower tap past the input
    &bilinear<4, 5, 3, 7, 9, false, false>,
    &bilinear<5, 4, 2, 3, 3, true, false>,
    &bilinear<3, 7, 2, 8, 5, false, true>,
    &bilinear<1, 1, 3, 4, 4, false, true>,
    &bilinear<6, 6, 1, 1, 1, true, false>,
    //      B  M    K  N  adjX   adjY   lhsB   rhsB
    &matmul<1, 1,   1, 1, false, false, false, false>,
    &matmul<2, 3,   5, 4, false, false, false, false>,
    &matmul<2, 3,   5, 4, true,  false, false, false>,
    &matmul<2, 3,   5, 4, false, true,  false, false>,
    &matmul<2, 3,   5, 4, true,  true,  false, false>,
    &matmul<3, 2,   7, 3, false, false, true,  false>,
    &matmul<3, 2,   7, 3, false, true,  false, true>,
    &matmul<1, 4, 300, 2, false, false, false, false>,
    //      IN OUT
    DENSE4(3, 2),
    DENSE4(16, 10),
    DENSE4(64, 5),
    DENSE4(33, 7),
    //     H  W   C KH KW SH SW   F PT PB PL PR
    CONV4( 6, 6,  2, 3, 3, 1, 1,  4, 1, 1, 1, 1), // unpacked
    CONV4( 5, 5,  8, 3, 3, 1, 1, 16, 1, 1, 1, 1), // packed, patch
    CONV4( 4, 4, 16, 3, 3, 2, 2,  8, 1, 0, 0, 1), // packed, rows
    CONV4( 3, 5, 40, 1, 3, 1, 1, 10, 0, 0, 1, 1), // packed, one row
    CONV4( 5, 4,  3, 3, 3, 1, 2, 41, 0, 1, 1, 0), // packed, odd
    //   H  W   C KH KW SH SW PT PB PL PR
    DW4( 6, 6,  4, 3, 3, 1, 1, 1, 1, 1, 1),
    DW4( 8, 8, 40, 5, 6, 1, 1, 0, 0, 0, 0), // 1,200 weights
    DW4( 5, 7,  3, 2, 3, 2, 2, 1, 0, 2, 1),
    &int4Pack<1>,
    &int4Pack<7>,
    &int4Pack<32>,
    //       IN OUT BITS PC  STRIDE
    PDENSE(   3, 2, 1, true, 2),
    PDENSE(  16, 8, 3, true, 8),
    PDENSE(  17, 5, 3, false, 6),
    PDENSE(  33, 7, 7, true, 128),
    PDENSE(   5, 3, 4, true, 11),
    PDENSE(1100, 2, 2, true, 4),
    //    H  W   C KH KW SH SW  F PT PB PL PR BITS PC  STRIDE
    PCONV(6, 6,  2, 3, 3, 1, 1, 4, 1, 1, 1, 1, 3, true, 8),
    PCONV(4, 4,  8, 1, 1, 1, 1, 8, 0, 0, 0, 0, 4, true, 16),
    PCONV(5, 7,  3, 2, 3, 2, 1, 5, 0, 1, 1, 0, 1, false, 2),
    PCONV(8, 8, 16, 3, 3, 2, 2, 8, 1, 1, 1, 1, 5, true, 32), // above the decode limit
    //  H  W    C KH KW SH SW PT PB PL PR BITS PC  STRIDE
    PDW(6, 6,   4, 3, 3, 1, 1, 1, 1, 1, 1, 2, true, 4),
    PDW(5, 4,   7, 3, 2, 2, 1, 0, 1, 1, 0, 6, false, 50),
    PDW(5, 5, 130, 3, 3, 1, 1, 1, 1, 1, 1, 3, true, 5), // above the decode limit
    &palettePack<9, 3>,
    &palettePack<16, 7>,
    &palettePack<5, 1>,
};

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
    if (size < 2)
    {
        return 0;
    }
    constexpr std::size_t count = sizeof(kConfigs) / sizeof(kConfigs[0]);
    const std::size_t config = data[0] % count;
    // The table size first: a list that drifted from the Rust one differs on
    // every input.
    emitU32(static_cast<uint32_t>(count));
    emitU32(static_cast<uint32_t>(config));
    ByteReader br(data + 2, size - 2);
    kConfigs[config](br, data[1]);
    return 0;
}
