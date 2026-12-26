// tinymind's palettized int8 weights (tinymind v21.0, cpp/qpalette.hpp):
// packPaletteIndices, QDensePalettized, QConv2DPalettized and
// QDepthwiseConv2DPalettized over random tensors.
//
// Every index width from 1 to 7 bits; one table per output channel and one
// for the whole tensor; table strides of 2^bits and shorter ones (every
// index drawn below the stride); rows that start mid-byte. The dense layer
// runs below and above the C++'s 1024-byte decode limit (its chunked path);
// the convolution decodes the whole tensor (through the C++'s general and
// pointwise int8 kernels) or one filter at a time (above the limit, padded
// and strided); the depthwise layer reads its weights through the C++'s
// random-access WeightArray, small and above the limit. Requantizers mix the
// fused path with the two-step one; biases are sometimes absent.
//
// Each layer runs TRIALS times; its line hashes the packed indices and every
// output byte (FNV-1a). The draws come in a fixed order (zero point, input,
// indices, table values, biases, then the requantizers), which
// tests/sweeps/palette.rs repeats with the Rust layers.
// tests/golden/palette/stdout.txt is this program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "qaffine.hpp"
#include "qpalette.hpp"

typedef tinymind::Requantizer<int32_t, int8_t> Rq;

constexpr int TRIALS = 3;

static uint32_t gState = 0x5EED0023u;

static uint32_t nextU32()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

static uint32_t draw(const uint32_t n)
{
    return (nextU32() >> 8) % n;
}

static int8_t randI8()
{
    return static_cast<int8_t>(static_cast<int32_t>(draw(256)) - 128);
}

static std::vector<int8_t> randTensor(const std::size_t n)
{
    std::vector<int8_t> v(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        v[i] = randI8();
    }
    return v;
}

// Set for the "limit" lines at the end: most biases lie near an end of int32,
// within 2^0 to 2^23 of it, so that the sum of some outputs passes it and of
// others does not (defined since tinymind (C++) #432: the exact sum is held at
// the end), and the requantizers' shifts show where a sum is held.
static bool gLimit = false;

// Set for the "shift" lines after them: requantizer shifts past both ends of
// [-31, 31] too (defined since tinymind (C++) #437: past 31 to the right the
// output is the zero point, past 31 to the left it is that of -31).
static bool gShift = false;

static int32_t wideShift(const uint32_t kind)
{
    switch (kind)
    {
    case 0: return INT32_MAX;
    case 1: return INT32_MIN;
    case 2: return 32 + static_cast<int32_t>(draw(8));
    case 3: return -32 - static_cast<int32_t>(draw(8));
    default: return 24 + static_cast<int32_t>(draw(8));
    }
}

static int32_t randBias()
{
    if (gLimit && draw(4) != 0)
    {
        const bool high = draw(2) != 0;
        const int32_t v = INT32_MAX - static_cast<int32_t>(draw(1u << draw(24)));
        return high ? v : -v - 1;
    }
    return static_cast<int32_t>(draw(1u << 17)) - (1 << 16);
}

// Biases are always drawn, so the draw order does not depend on whether the
// layer uses them; the caller passes nullptr for a quarter of the trials.
static std::vector<int32_t> randBiases(const std::size_t n, bool& use)
{
    use = draw(4) != 0;
    std::vector<int32_t> v(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        v[i] = randBias();
    }
    return v;
}

static Rq randRq()
{
    Rq rq;
    rq.multiplier = static_cast<int32_t>((1u << 30) + (draw(1u << 24) << 6));
    const uint32_t kind = draw(8);
    if (gShift)
    {
        rq.shift = wideShift(kind);
    }
    else if (gLimit)
    {
        rq.shift = 21 + static_cast<int32_t>(kind); // 21..28
    }
    else if (kind == 0)
    {
        rq.shift = static_cast<int32_t>(draw(6)) - 3; // -3..2: the two-step path below 2
    }
    else if (kind == 1)
    {
        rq.shift = 20 + static_cast<int32_t>(draw(12)); // 20..31: large zero-point terms
    }
    else
    {
        rq.shift = 6 + static_cast<int32_t>(draw(8)); // 6..13: outputs spread over the range
    }
    rq.zero_point = randI8();
    const uint32_t range = draw(4);
    if (range == 0)
    {
        rq.qmin = rq.zero_point; // fused ReLU
        rq.qmax = 127;
    }
    else if (range == 1)
    {
        rq.qmin = -100;
        rq.qmax = 90;
    }
    else
    {
        rq.qmin = -128;
        rq.qmax = 127;
    }
    return rq;
}

static std::vector<Rq> randRqs(const std::size_t n)
{
    std::vector<Rq> v(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        v[i] = randRq();
    }
    return v;
}

static uint32_t fnv(uint32_t h, const void* data, const std::size_t n)
{
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i)
    {
        h ^= p[i];
        h *= 0x01000193u;
    }
    return h;
}

// A palettized tensor of n elements: indices below `stride`, packed, and
// (perChannel ? channels : 1) tables of `stride` values.
struct Palettized
{
    std::vector<uint8_t> packed;
    std::vector<int8_t> values;
};

static Palettized randPalette(const std::size_t n, const std::size_t bits, const std::size_t stride,
                              const std::size_t tables)
{
    std::vector<uint8_t> indices(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        indices[i] = static_cast<uint8_t>(draw(static_cast<uint32_t>(stride)));
    }
    Palettized p;
    p.packed.assign(tinymind::palettePackedBytes(n, bits), 0xA5);
    tinymind::packPaletteIndices(indices.data(), n, bits, p.packed.data());
    p.values = randTensor(tables * stride);
    return p;
}

template<std::size_t IN, std::size_t OUT, std::size_t BITS, bool PC, std::size_t STRIDE>
static void dense(const char* name)
{
    typedef tinymind::QDensePalettized<int8_t, int32_t, int8_t, IN, OUT, BITS, PC, STRIDE> Layer;
    for (int t = 0; t < TRIALS; ++t)
    {
        const int8_t zp = randI8();
        const std::vector<int8_t> x = randTensor(IN);
        const Palettized w = randPalette(IN * OUT, BITS, STRIDE, PC ? OUT : 1);
        bool useBias = false;
        const std::vector<int32_t> b = randBiases(OUT, useBias);
        const std::vector<Rq> rqs = randRqs(OUT);
        Layer layer;
        layer.weights.indices = w.packed.data();
        layer.weights.values = w.values.data();
        layer.biases = useBias ? b.data() : nullptr;
        layer.input_zero_point = zp;
        layer.requantizers = rqs.data();
        std::vector<int8_t> y(OUT);
        layer.forward(x.data(), y.data());
        std::printf("dense %s %d packed=0x%08X hash=0x%08X\n", name, t,
                    fnv(0x811C9DC5u, w.packed.data(), w.packed.size()), fnv(0x811C9DC5u, y.data(), y.size()));
    }
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
         std::size_t SW, std::size_t F, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR,
         std::size_t BITS, bool PC, std::size_t STRIDE>
static void conv(const char* name)
{
    typedef tinymind::QConv2DPalettized<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR, BITS, PC,
                                        STRIDE> Layer;
    for (int t = 0; t < TRIALS; ++t)
    {
        const int8_t zp = randI8();
        const std::vector<int8_t> x = randTensor(Layer::InputSize);
        const Palettized w = randPalette(Layer::TotalWeights, BITS, STRIDE, PC ? F : 1);
        bool useBias = false;
        const std::vector<int32_t> b = randBiases(F, useBias);
        const std::vector<Rq> rqs = randRqs(F);
        Layer layer;
        layer.weights.indices = w.packed.data();
        layer.weights.values = w.values.data();
        layer.biases = useBias ? b.data() : nullptr;
        layer.input_zero_point = zp;
        layer.requantizers = rqs.data();
        std::vector<int8_t> y(Layer::OutputSize);
        layer.forward(x.data(), y.data());
        std::printf("conv %s %d whole=%d packed=0x%08X hash=0x%08X\n", name, t, Layer::DecodesWhole ? 1 : 0,
                    fnv(0x811C9DC5u, w.packed.data(), w.packed.size()), fnv(0x811C9DC5u, y.data(), y.size()));
    }
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
         std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR, std::size_t BITS, bool PC,
         std::size_t STRIDE>
static void depthwise(const char* name)
{
    typedef tinymind::QDepthwiseConv2DPalettized<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR,
                                                 BITS, PC, STRIDE> Layer;
    for (int t = 0; t < TRIALS; ++t)
    {
        const int8_t zp = randI8();
        const std::vector<int8_t> x = randTensor(H * W * C);
        const Palettized w = randPalette(C * KH * KW, BITS, STRIDE, PC ? C : 1);
        bool useBias = false;
        const std::vector<int32_t> b = randBiases(C, useBias);
        const std::vector<Rq> rqs = randRqs(C);
        Layer layer;
        layer.weights.indices = w.packed.data();
        layer.weights.values = w.values.data();
        layer.biases = useBias ? b.data() : nullptr;
        layer.input_zero_point = zp;
        layer.requantizers = rqs.data();
        std::vector<int8_t> y(Layer::OutputSize);
        layer.forward(x.data(), y.data());
        std::printf("depthwise %s %d packed=0x%08X hash=0x%08X\n", name, t,
                    fnv(0x811C9DC5u, w.packed.data(), w.packed.size()), fnv(0x811C9DC5u, y.data(), y.size()));
    }
}

int main()
{
    //    IN    OUT BITS PC     STRIDE
    dense<3, 2, 1, true, 2>("3x2_b1");
    dense<16, 8, 3, true, 8>("16x8_b3");
    dense<17, 5, 3, false, 6>("17x5_b3_tensor_s6");
    dense<256, 10, 3, true, 8>("256x10_b3");
    dense<33, 7, 7, true, 128>("33x7_b7");
    dense<12, 4, 5, false, 32>("12x4_b5_tensor");
    dense<5, 3, 4, true, 11>("5x3_b4_s11");
    dense<9, 6, 6, true, 40>("9x6_b6_s40");
    dense<1100, 2, 2, true, 4>("1100x2_b2_chunked");

    //   H  W  C  KH KW SH SW  F  PT PB PL PR BITS PC    STRIDE
    conv<6, 6, 2, 3, 3, 1, 1, 4, 1, 1, 1, 1, 3, true, 8>("6x6x2_k3_b3");
    conv<4, 4, 8, 1, 1, 1, 1, 8, 0, 0, 0, 0, 4, true, 16>("pointwise_8to8_b4");
    conv<5, 7, 3, 2, 3, 2, 1, 5, 0, 1, 1, 0, 1, false, 2>("5x7x3_b1_tensor");
    conv<8, 8, 16, 3, 3, 2, 2, 8, 1, 1, 1, 1, 5, true, 32>("8x8x16_k3s2_b5_filters");
    conv<6, 6, 12, 3, 3, 1, 1, 10, 1, 0, 0, 1, 7, false, 100>("6x6x12_b7_tensor_filters");

    //        H  W  C    KH KW SH SW PT PB PL PR BITS PC    STRIDE
    depthwise<6, 6, 4, 3, 3, 1, 1, 1, 1, 1, 1, 2, true, 4>("6x6x4_b2");
    depthwise<5, 4, 7, 3, 2, 2, 1, 0, 1, 1, 0, 6, false, 50>("5x4x7_b6_tensor");
    depthwise<5, 5, 130, 3, 3, 1, 1, 1, 1, 1, 1, 3, true, 5>("5x5x130_b3_large");
    depthwise<4, 6, 110, 2, 5, 1, 2, 1, 0, 2, 1, 4, false, 13>("4x6x110_k2x5_b4_large");

    // Sums past the ends of int32.
    gLimit = true;
    dense<16, 8, 3, true, 8>("limit_16x8_b3");
    dense<17, 5, 3, false, 6>("limit_17x5_b3_tensor_s6");
    dense<1100, 2, 2, true, 4>("limit_1100x2_b2_chunked");
    conv<6, 6, 2, 3, 3, 1, 1, 4, 1, 1, 1, 1, 3, true, 8>("limit_6x6x2_k3_b3");
    conv<8, 8, 16, 3, 3, 2, 2, 8, 1, 1, 1, 1, 5, true, 32>("limit_8x8x16_k3s2_b5_filters");
    depthwise<6, 6, 4, 3, 3, 1, 1, 1, 1, 1, 1, 2, true, 4>("limit_6x6x4_b2");
    depthwise<5, 5, 130, 3, 3, 1, 1, 1, 1, 1, 1, 3, true, 5>("limit_5x5x130_b3_large");

    // Shifts past the ends of [-31, 31].
    gShift = true;
    dense<16, 8, 3, true, 8>("shift_16x8_b3");
    dense<17, 5, 3, false, 6>("shift_17x5_b3_tensor_s6");
    dense<1100, 2, 2, true, 4>("shift_1100x2_b2_chunked");
    conv<6, 6, 2, 3, 3, 1, 1, 4, 1, 1, 1, 1, 3, true, 8>("shift_6x6x2_k3_b3");
    conv<8, 8, 16, 3, 3, 2, 2, 8, 1, 1, 1, 1, 5, true, 32>("shift_8x8x16_k3s2_b5_filters");
    depthwise<6, 6, 4, 3, 3, 1, 1, 1, 1, 1, 1, 2, true, 4>("shift_6x6x4_b2");
    depthwise<5, 5, 130, 3, 3, 1, 1, 1, 1, 1, 1, 3, true, 5>("shift_5x5x130_b3_large");
    return 0;
}
