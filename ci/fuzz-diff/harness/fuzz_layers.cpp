/*
 * Fuzz harness for tinymind (C++)'s int8 convolution, pooling and dense
 * layers, written for tinymind-rs's differential fuzzer in tinymind (C++)'s
 * harness style: scripts/fuzz-diff.sh builds it with diff_main.cpp, and
 * ci/fuzz-diff/src/layers.rs runs the same bytes through the Rust layers.
 * Every output goes to tinymind_fuzz::emit, and the two digests must be
 * equal.
 *
 * Layer shapes are template parameters on both sides, so the harness holds a
 * fixed table of configurations (kConfigs below; layers.rs lists the same
 * ones in the same order) and the first input byte picks one. The shapes
 * reach every kernel path the sweeps cover: the gathered single-channel
 * convolution and the 16-bit band one, padding on every side (and windows
 * wholly in it), strides above the kernel, depthwise windows over the whole
 * input, pointwise filter pairs and single pixels, grouped and dilated
 * convolutions, transposed convolutions, padded and unpadded pools.
 *
 * Input:
 *
 *   0      configuration, modulo the table size
 *   1      flags: 1 biases present
 *   then   per layer kind:
 *          convolution and dense: input zero point, the requantizers (one,
 *          or one per filter), one bias per filter (4 bytes each, read even
 *          when the flag leaves them out), the weights, the input
 *          max pool: the input
 *          average pools: qmin, qmax, the input
 *
 * A requantizer is 9 bytes: multiplier (4, little-endian), shift byte, zero
 * point, range kind, low, high. Shift byte bit 7 set: the multiplier as
 * read, any int32; clear: 2^30 plus its top 30 bits, the range calibration
 * produces. Shift: (byte & 0x7F) % 63 - 31, the whole range the C++
 * requantizer accepts. Range kind % 4: 0 the full int8 range (the kernels'
 * fast requantizer form), 1 a fused ReLU (zero point to 127), else low and
 * high as read (qmin > qmax included). Biases: the int32 read, clamped to
 * +-kBiasLimit = +-(2^31 - 2^24). No shape below sums more than 2^23 in
 * magnitude (144 taps of 255 * 128), nor folds more than 2^22 into the bias
 * (zero point times a filter's weight sum), so the accumulator reaches
 * near the int32 rails, as a real layer's can, but never overflows (UB in
 * the C++; the Rust wraps).
 * Reads past the end return 0, so a short input gives zero tensors.
 *
 * Copyright (c) 2026 Dan McLeran. MIT (see LICENSE).
 */
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fuzz_check.hpp"
#include "qaffine.hpp"
#include "qconv2d.hpp"
#include "qconvgeneral.hpp"
#include "qconvtranspose2d.hpp"
#include "qdense.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"
#include "qpool2d.hpp"

namespace {

typedef tinymind::Requantizer<int32_t, int8_t> Rq;

constexpr int32_t kBiasLimit = 0x7F000000;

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

    uint32_t u32()
    {
        // One read per statement: the order of reads in one expression is
        // unspecified.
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

void emitU32(uint32_t v)
{
    // Byte by byte, so the digest does not depend on the host's byte order.
    const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 24)};
    tinymind_fuzz::emit(b, 4);
}

// Every layer with weights: QConv2D[PerChannel], QDepthwiseConv2D,
// QPointwiseConv2D[PerChannel], QDense, QConv2DGeneral, QConvTranspose2D.
template<typename Layer, std::size_t In, std::size_t Weights, std::size_t Out, std::size_t Filters, bool PerChannel>
void weighted(ByteReader& br, bool useBiases)
{
    const int8_t zp = br.i8();
    Rq rqs[PerChannel ? Filters : 1];
    for (Rq& rq : rqs)
    {
        rq = readRq(br);
    }
    int32_t biases[Filters];
    for (int32_t& b : biases)
    {
        const int32_t v = static_cast<int32_t>(br.u32());
        b = (v > kBiasLimit) ? kBiasLimit : ((v < -kBiasLimit) ? -kBiasLimit : v);
    }
    int8_t weights[Weights];
    br.i8s(weights, Weights);
    int8_t input[In];
    br.i8s(input, In);
    int8_t output[Out];
    std::memset(output, 0, Out);

    Layer layer;
    layer.weights = weights;
    layer.biases = useBiases ? biases : nullptr;
    layer.input_zero_point = zp;
    if constexpr (PerChannel)
    {
        layer.requantizers = rqs;
    }
    else
    {
        layer.requantizer = rqs[0];
    }
    layer.forward(input, output);
    emitU32(static_cast<uint32_t>(Out));
    tinymind_fuzz::emit(output, Out);
}

template<typename Layer>
void maxPool(ByteReader& br, bool)
{
    int8_t input[Layer::InputSize];
    br.i8s(input, Layer::InputSize);
    int8_t output[Layer::OutputSize];
    std::memset(output, 0, Layer::OutputSize);
    Layer layer;
    layer.forward(input, output);
    emitU32(static_cast<uint32_t>(Layer::OutputSize));
    tinymind_fuzz::emit(output, Layer::OutputSize);
}

template<typename Layer>
void avgPool(ByteReader& br, bool)
{
    Layer layer;
    layer.qmin = br.i8();
    layer.qmax = br.i8();
    int8_t input[Layer::InputSize];
    br.i8s(input, Layer::InputSize);
    int8_t output[Layer::OutputSize];
    std::memset(output, 0, Layer::OutputSize);
    layer.forward(input, output);
    emitU32(static_cast<uint32_t>(Layer::OutputSize));
    tinymind_fuzz::emit(output, Layer::OutputSize);
}

typedef void (*Config)(ByteReader&, bool);

#define CONV_LAYER(PC, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR) \
    tinymind::QConv2D##PC<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR>
#define CONV(H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR)                                           \
    &weighted<CONV_LAYER(, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR), H * W * C, F * KH * KW * C, \
              ((H + PT + PB - KH) / SH + 1) * ((W + PL + PR - KW) / SW + 1) * F, F, false>
#define CONV_PC(H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR)                                                \
    &weighted<CONV_LAYER(PerChannel, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR), H * W * C, F * KH * KW * C, \
              ((H + PT + PB - KH) / SH + 1) * ((W + PL + PR - KW) / SW + 1) * F, F, true>
#define DEPTHWISE(H, W, C, KH, KW, SH, SW, PT, PB, PL, PR)                                                     \
    &weighted<tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR>, \
              H * W * C, C * KH * KW, ((H + PT + PB - KH) / SH + 1) * ((W + PL + PR - KW) / SW + 1) * C, C, true>
#define POINTWISE(H, W, C, F) \
    &weighted<tinymind::QPointwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, F>, H * W * C, F * C, H * W * F, F, false>
#define POINTWISE_PC(H, W, C, F)                                                                                \
    &weighted<tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, F>, H * W * C, F * C, \
              H * W * F, F, true>
#define DENSE(IN, OUT) &weighted<tinymind::QDense<int8_t, int8_t, int32_t, int8_t, IN, OUT>, IN, IN * OUT, OUT, OUT, false>
// The C++ has no dense type with a requantizer per output: the importers
// emit a 1x1 pointwise layer, which the Rust QDensePerChannel matches.
#define DENSE_PC(IN, OUT)                                                                                         \
    &weighted<tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 1, 1, IN, OUT>, IN, IN * OUT, OUT, \
              OUT, true>
#define GENERAL(H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR, DH, DW, G)                                              \
    &weighted<tinymind::QConv2DGeneral<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR, DH, DW, G>, \
              H * W * C, F * KH * KW * (C / G),                                                                     \
              ((H + PT + PB - (DH * (KH - 1) + 1)) / SH + 1) * ((W + PL + PR - (DW * (KW - 1) + 1)) / SW + 1) * F, F,   \
              true>
#define TRANSPOSE(H, W, C, KH, KW, SH, SW, F, PT, PL, OH, OW)                                                    \
    &weighted<tinymind::QConvTranspose2D<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PL, OH, OW>, H * W * C, \
              F * KH * KW * C, OH * OW * F, F, true>
#define MAX_POOL(H, W, C, PH, PW, SH, SW, PT, PB, PL, PR) \
    &maxPool<tinymind::QMaxPool2D<int8_t, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR>>
#define AVG_POOL(H, W, C, PH, PW, SH, SW, PT, PB, PL, PR) \
    &avgPool<tinymind::QAvgPool2D<int8_t, int32_t, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR>>
#define GLOBAL_AVG_POOL(H, W, C) &avgPool<tinymind::QGlobalAvgPool2D<int8_t, int32_t, H, W, C>>

// The same list, in the same order, as LAYERS in ci/fuzz-diff/src/layers.rs.
const Config kConfigs[] = {
    //      H   W   C  KH KW SH SW  F PT PB PL PR
    CONV(    8,  8,  1, 3, 3, 1, 1, 4, 0, 0, 0, 0), // gathered, single channel
    CONV_PC( 8,  8,  1, 3, 3, 1, 1, 4, 0, 0, 0, 0),
    CONV(    7,  9,  3, 3, 3, 1, 1, 5, 1, 1, 1, 1), // band, padded
    CONV_PC( 7,  9,  3, 3, 3, 1, 1, 5, 1, 1, 1, 1),
    CONV(    9, 11,  8, 3, 3, 2, 2, 7, 1, 1, 1, 1),
    CONV_PC( 9, 11,  8, 3, 3, 2, 2, 7, 1, 1, 1, 1),
    CONV(   12,  5,  2, 4, 2, 3, 1, 3, 0, 2, 1, 0), // asymmetric padding
    CONV_PC(12,  5,  2, 4, 2, 3, 1, 3, 0, 2, 1, 0),
    CONV(    7,  7,  1, 2, 2, 3, 3, 2, 0, 1, 0, 1), // stride above the kernel
    CONV_PC( 7,  7,  1, 2, 2, 3, 3, 2, 0, 1, 0, 1),
    CONV(    4,  4,  2, 3, 3, 1, 1, 3, 2, 2, 2, 2), // padding as wide as the kernel
    CONV_PC( 4,  4,  2, 3, 3, 1, 1, 3, 2, 2, 2, 2),
    CONV(    2,  2,  1, 2, 2, 1, 1, 2, 2, 2, 2, 2), // windows wholly in the padding
    CONV_PC( 2,  2,  1, 2, 2, 1, 1, 2, 2, 2, 2, 2),
    CONV(    8,  8,  4, 5, 5, 4, 3, 9, 0, 0, 0, 0),
    CONV_PC( 8,  8,  4, 5, 5, 4, 3, 9, 0, 0, 0, 0),
    CONV(    3,  3, 16, 3, 3, 1, 1, 2, 1, 1, 1, 1),
    CONV_PC( 3,  3, 16, 3, 3, 1, 1, 2, 1, 1, 1, 1),
    CONV(   12,  6,  1, 5, 3, 2, 2, 3, 2, 2, 1, 1), // a padded, strided stem
    CONV_PC(12,  6,  1, 5, 3, 2, 2, 3, 2, 2, 1, 1),
    //         H   W   C KH KW SH SW PT PB PL PR
    DEPTHWISE( 9,  9,  8, 3, 3, 1, 1, 0, 0, 0, 0),
    DEPTHWISE(13,  5, 12, 3, 3, 1, 1, 1, 1, 1, 1),
    DEPTHWISE( 8,  7,  3, 3, 2, 2, 1, 0, 2, 1, 0),
    DEPTHWISE( 6,  6,  5, 5, 5, 1, 1, 0, 0, 0, 0),
    DEPTHWISE( 3,  3,  4, 3, 3, 1, 1, 0, 0, 0, 0), // one output pixel
    DEPTHWISE( 5,  1,  7, 5, 1, 1, 1, 0, 0, 0, 0), // one output pixel
    DEPTHWISE( 7,  7,  4, 2, 2, 3, 3, 1, 0, 0, 1),
    DEPTHWISE( 2,  2,  1, 2, 2, 1, 1, 2, 2, 2, 2),
    DEPTHWISE(10,  4,  2, 1, 1, 3, 2, 0, 0, 0, 0),
    //            H  W   C   F
    POINTWISE(    4, 4,  8, 16),
    POINTWISE_PC( 4, 4,  8, 16),
    POINTWISE(    1, 1, 16, 10), // one pixel
    POINTWISE_PC( 1, 1, 16, 10),
    POINTWISE(    3, 3, 40,  6), // filter pairs
    POINTWISE_PC( 3, 3, 40,  6),
    POINTWISE(    3, 3, 33,  5), // pairs, an odd filter and an odd pixel
    POINTWISE_PC( 3, 3, 33,  5),
    POINTWISE(    1, 1, 32,  5), // one pixel, four filter rows a pass
    POINTWISE_PC( 1, 1, 32,  5),
    POINTWISE(    4, 1,  1,  1),
    POINTWISE_PC( 4, 1,  1,  1),
    //        IN OUT
    DENSE(    16, 10),
    DENSE_PC( 16, 10),
    DENSE(    33,  5),
    DENSE_PC( 33,  5),
    DENSE(     1,  1),
    DENSE_PC(  1,  1),
    DENSE(    64,  3),
    DENSE_PC( 64,  3),
    //       H   W  C KH KW SH SW  F PT PB PL PR DH DW  G
    GENERAL( 9,  9, 3, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 1),
    GENERAL(10, 11, 2, 3, 2, 2, 2, 3, 0, 1, 1, 0, 2, 3, 1),
    GENERAL( 6,  6, 4, 3, 3, 1, 1, 6, 1, 1, 1, 1, 1, 1, 2),
    GENERAL( 5,  5, 3, 3, 3, 1, 1, 6, 1, 1, 1, 1, 1, 1, 3),
    GENERAL( 7,  7, 4, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 4),
    GENERAL( 4,  4, 8, 1, 1, 1, 1, 8, 0, 0, 0, 0, 1, 1, 4),
    GENERAL( 6,  5, 5, 3, 3, 2, 1, 7, 1, 0, 0, 1, 1, 1, 1),
    GENERAL( 4,  4, 2, 3, 3, 1, 1, 3, 3, 3, 3, 3, 3, 3, 1),
    GENERAL( 8,  8, 6, 2, 2, 3, 2, 9, 1, 2, 0, 1, 3, 1, 3),
    //         H  W  C KH KW SH SW  F PT PL OH OW
    TRANSPOSE( 3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 5, 5),
    TRANSPOSE( 3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 6, 6),
    TRANSPOSE( 4, 4, 4, 2, 2, 2, 2, 2, 0, 0, 8, 8),
    TRANSPOSE( 2, 3, 1, 4, 4, 3, 3, 2, 2, 1, 6, 7),
    TRANSPOSE( 5, 5, 8, 3, 3, 1, 1, 4, 1, 1, 5, 5),
    TRANSPOSE( 2, 2, 2, 2, 2, 2, 2, 3, 0, 0, 6, 6),
    TRANSPOSE( 3, 2, 3, 2, 3, 1, 2, 2, 1, 0, 4, 5),
    //        H  W  C PH PW SH SW PT PB PL PR
    MAX_POOL( 8, 8, 8, 2, 2, 2, 2, 0, 0, 0, 0),
    AVG_POOL( 8, 8, 8, 2, 2, 2, 2, 0, 0, 0, 0),
    MAX_POOL( 7, 9, 3, 3, 3, 2, 2, 0, 0, 0, 0),
    AVG_POOL( 7, 9, 3, 3, 3, 2, 2, 0, 0, 0, 0),
    MAX_POOL( 5, 5, 2, 2, 3, 1, 2, 0, 0, 0, 0),
    AVG_POOL( 5, 5, 2, 2, 3, 1, 2, 0, 0, 0, 0),
    MAX_POOL( 6, 4, 1, 4, 4, 1, 1, 0, 0, 0, 0),
    AVG_POOL( 6, 4, 1, 4, 4, 1, 1, 0, 0, 0, 0),
    MAX_POOL( 5, 5, 3, 3, 3, 2, 2, 1, 1, 1, 1),
    AVG_POOL( 5, 5, 3, 3, 3, 2, 2, 1, 1, 1, 1),
    MAX_POOL( 4, 6, 2, 2, 3, 2, 2, 0, 1, 1, 1),
    AVG_POOL( 4, 6, 2, 2, 3, 2, 2, 0, 1, 1, 1),
    MAX_POOL( 7, 7, 1, 3, 3, 1, 1, 2, 2, 2, 2),
    AVG_POOL( 7, 7, 1, 3, 3, 1, 1, 2, 2, 2, 2),
    MAX_POOL( 3, 3, 4, 2, 2, 2, 2, 0, 1, 0, 1),
    AVG_POOL( 3, 3, 4, 2, 2, 2, 2, 0, 1, 0, 1),
    MAX_POOL( 6, 4, 5, 3, 2, 1, 2, 1, 2, 0, 1),
    AVG_POOL( 6, 4, 5, 3, 2, 1, 2, 1, 2, 0, 1),
    //               H  W   C
    GLOBAL_AVG_POOL( 7, 7, 16),
    GLOBAL_AVG_POOL( 1, 1,  3),
    GLOBAL_AVG_POOL( 5, 3, 10),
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
    const bool useBiases = (data[1] & 1u) != 0u;
    // The table size first: a list that drifted from the Rust one differs on
    // every input.
    emitU32(static_cast<uint32_t>(count));
    emitU32(static_cast<uint32_t>(config));
    ByteReader br(data + 2, size - 2);
    kConfigs[config](br, useBiases);
    return 0;
}
