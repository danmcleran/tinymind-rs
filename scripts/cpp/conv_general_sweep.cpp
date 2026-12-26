// tinymind's general int8 convolutions and padded pools over random tensors
// (tinymind v21.0): QConv2DGeneral (dilation, groups, depth multiplier),
// QConvTranspose2D, and QMaxPool2D / QAvgPool2D with padding.
//
// QConv2DGeneral: dilated (square and not, strided), grouped, depthwise with
// a depth multiplier, dilated depthwise, grouped 1x1, an undilated ungrouped
// layer (what QConv2DPerChannel computes), and a dilated kernel over a small
// input whose windows lie mostly or wholly in the padding. QConvTranspose2D:
// strides above, equal to and below the kernel, padding, an output padding
// row and column, and an output larger than any tap reaches (bias-only
// pixels). Pools: padding on every side, asymmetric, at stride 1 and 2, and
// the end padding a ceil_mode pool turns into. Requantizers mix the fused
// path with the two-step one and the fast form with the general one; biases
// are sometimes absent; average-pool ranges include qmin > qmax.
//
// Each layer runs TRIALS times; its line hashes every output byte (FNV-1a).
// The draws come in a fixed order (input zero point, input, weights, biases,
// then the requantizers), which tests/sweeps/conv_general.rs repeats with the
// Rust layers. tests/golden/conv_general/stdout.txt is this program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "qaffine.hpp"
#include "qconvgeneral.hpp"
#include "qconvtranspose2d.hpp"
#include "qpool2d.hpp"

typedef tinymind::Requantizer<int32_t, int8_t> Rq;

constexpr int TRIALS = 3;

static uint32_t gState = 0x5EED0021u;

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

static void randRange(int8_t& qmin, int8_t& qmax)
{
    const uint32_t kind = draw(3);
    if (kind == 0)
    {
        qmin = -128;
        qmax = 127;
    }
    else if (kind == 1)
    {
        qmin = -20;
        qmax = 20;
    }
    else
    {
        qmin = randI8(); // may exceed qmax: the result is then qmax
        qmax = randI8();
    }
}

static uint32_t fnv(const std::vector<int8_t>& y)
{
    uint32_t h = 0x811C9DC5u;
    for (const int8_t v : y)
    {
        h ^= static_cast<uint8_t>(v);
        h *= 0x01000193u;
    }
    return h;
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
         std::size_t SW, std::size_t F, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR,
         std::size_t DH, std::size_t DW, std::size_t G>
static void general(const char* name)
{
    typedef tinymind::QConv2DGeneral<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR, DH, DW,
                                     G> Layer;
    for (int t = 0; t < TRIALS; ++t)
    {
        const int8_t zp = randI8();
        const std::vector<int8_t> x = randTensor(Layer::InputSize);
        const std::vector<int8_t> w = randTensor(Layer::TotalWeights);
        bool useBias = false;
        const std::vector<int32_t> b = randBiases(F, useBias);
        const std::vector<Rq> rqs = randRqs(F);
        Layer layer;
        layer.weights = w.data();
        layer.biases = useBias ? b.data() : nullptr;
        layer.input_zero_point = zp;
        layer.requantizers = rqs.data();
        std::vector<int8_t> y(Layer::OutputSize);
        layer.forward(x.data(), y.data());
        std::printf("general %s %d hash=0x%08X\n", name, t, fnv(y));
    }
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
         std::size_t SW, std::size_t F, std::size_t PT, std::size_t PL, std::size_t OH, std::size_t OW>
static void transpose(const char* name)
{
    typedef tinymind::QConvTranspose2D<int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PL, OH, OW>
        Layer;
    for (int t = 0; t < TRIALS; ++t)
    {
        const int8_t zp = randI8();
        const std::vector<int8_t> x = randTensor(Layer::InputSize);
        const std::vector<int8_t> w = randTensor(Layer::TotalWeights);
        bool useBias = false;
        const std::vector<int32_t> b = randBiases(F, useBias);
        const std::vector<Rq> rqs = randRqs(F);
        Layer layer;
        layer.weights = w.data();
        layer.biases = useBias ? b.data() : nullptr;
        layer.input_zero_point = zp;
        layer.requantizers = rqs.data();
        std::vector<int8_t> y(Layer::OutputSize);
        layer.forward(x.data(), y.data());
        std::printf("transpose %s %d hash=0x%08X\n", name, t, fnv(y));
    }
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t PH, std::size_t PW, std::size_t SH,
         std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
static void pools(const char* name)
{
    typedef tinymind::QMaxPool2D<int8_t, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR> Max;
    typedef tinymind::QAvgPool2D<int8_t, int32_t, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR> Avg;
    for (int t = 0; t < TRIALS; ++t)
    {
        const std::vector<int8_t> x = randTensor(Max::InputSize);
        Max max;
        std::vector<int8_t> y(Max::OutputSize);
        max.forward(x.data(), y.data());
        std::printf("maxpool %s %d hash=0x%08X\n", name, t, fnv(y));
        Avg avg;
        randRange(avg.qmin, avg.qmax);
        std::vector<int8_t> z(Avg::OutputSize);
        avg.forward(x.data(), z.data());
        std::printf("avgpool %s %d range=%d,%d hash=0x%08X\n", name, t, avg.qmin, avg.qmax, fnv(z));
    }
}

int main()
{
    //      H   W  C  KH KW SH SW  F  PT PB PL PR DH DW  G
    general<9, 9, 3, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 1>("dilated2");
    general<10, 11, 2, 3, 2, 2, 2, 3, 0, 1, 1, 0, 2, 3, 1>("dilated23_stride2");
    general<6, 6, 4, 3, 3, 1, 1, 6, 1, 1, 1, 1, 1, 1, 2>("groups2");
    general<5, 5, 3, 3, 3, 1, 1, 6, 1, 1, 1, 1, 1, 1, 3>("depth_multiplier2");
    general<7, 7, 4, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 4>("dilated_depthwise");
    general<4, 4, 8, 1, 1, 1, 1, 8, 0, 0, 0, 0, 1, 1, 4>("grouped_1x1");
    general<6, 5, 5, 3, 3, 2, 1, 7, 1, 0, 0, 1, 1, 1, 1>("plain");
    general<4, 4, 2, 3, 3, 1, 1, 3, 3, 3, 3, 3, 3, 3, 1>("mostly_padding");
    general<8, 8, 6, 2, 2, 3, 2, 9, 1, 2, 0, 1, 3, 1, 3>("groups3_strided");

    //        H  W  C  KH KW SH SW  F  PT PL OH OW
    transpose<3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 5, 5>("k3s2p1");
    transpose<3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 6, 6>("k3s2p1_outpad");
    transpose<4, 4, 4, 2, 2, 2, 2, 2, 0, 0, 8, 8>("k2s2");
    transpose<2, 3, 1, 4, 4, 3, 3, 2, 2, 1, 6, 7>("k4s3");
    transpose<5, 5, 8, 3, 3, 1, 1, 4, 1, 1, 5, 5>("k3s1p1");
    transpose<2, 2, 2, 2, 2, 2, 2, 3, 0, 0, 6, 6>("beyond_taps");
    transpose<3, 2, 3, 2, 3, 1, 2, 2, 1, 0, 4, 5>("asymmetric");

    //    H  W  C  PH PW SH SW PT PB PL PR
    pools<5, 5, 3, 3, 3, 2, 2, 1, 1, 1, 1>("3x3s2_p1");
    pools<4, 6, 2, 2, 3, 2, 2, 0, 1, 1, 1>("2x3s2_asym");
    pools<7, 7, 1, 3, 3, 1, 1, 2, 2, 2, 2>("3x3s1_p2");
    pools<3, 3, 4, 2, 2, 2, 2, 0, 1, 0, 1>("2x2s2_ceil");
    pools<6, 4, 5, 3, 2, 1, 2, 1, 2, 0, 1>("3x2_mixed");

    // Sums past the ends of int32.
    gLimit = true;
    general<9, 9, 3, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 1>("limit_dilated2");
    general<7, 7, 4, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 4>("limit_dilated_depthwise");
    general<8, 8, 6, 2, 2, 3, 2, 9, 1, 2, 0, 1, 3, 1, 3>("limit_groups3_strided");
    transpose<3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 5, 5>("limit_k3s2p1");
    transpose<5, 5, 8, 3, 3, 1, 1, 4, 1, 1, 5, 5>("limit_k3s1p1");

    // Shifts past the ends of [-31, 31].
    gShift = true;
    general<9, 9, 3, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 1>("shift_dilated2");
    general<7, 7, 4, 3, 3, 1, 1, 4, 2, 2, 2, 2, 2, 2, 4>("shift_dilated_depthwise");
    general<8, 8, 6, 2, 2, 3, 2, 9, 1, 2, 0, 1, 3, 1, 3>("shift_groups3_strided");
    transpose<3, 3, 2, 3, 3, 2, 2, 3, 1, 1, 5, 5>("shift_k3s2p1");
    transpose<5, 5, 8, 3, 3, 1, 1, 4, 1, 1, 5, 5>("shift_k3s1p1");
    return 0;
}
