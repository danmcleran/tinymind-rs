// tinymind's broadcasting and N-input concatenation layers (tinymind v21.0):
// QAddBroadcast, QMulBroadcast, QConcatSlice and QConcatSliceRequantized.
//
// QAddBroadcast and QMulBroadcast run over a scalar operand (NB = 1), a
// per-channel vector over an NHWC map (NB = C), a vector of one row's
// channels (NB = W * C), and tensors above and below QAdd's 256-element
// table threshold. The add's parameters are random integers kept where the
// C++ is defined (as in add_sweep.cpp's direct cases): input shifts of -1
// take QAdd's reference loop (no fast form for a negative shift), the rest
// the fast forms, and a third of the output shifts take the requantizer's
// two-step path. The multiply's requantizers are drawn as in
// compose_sweep.cpp's direct cases. Concatenations join two to four inputs,
// each copied (QConcatSlice) or rescaled (QConcatSliceRequantized, a random
// requantizer), at their offsets in one output.
//
// Each case runs TRIALS times; its line hashes every output byte (FNV-1a).
// The draws come in a fixed order, which tests/sweeps/broadcast.rs repeats
// with the Rust layers. tests/golden/broadcast/stdout.txt is this program's
// output.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "qaffine.hpp"
#include "qadd.hpp"
#include "qconcat.hpp"
#include "qmul.hpp"

typedef tinymind::Requantizer<int32_t, int8_t> Rq;

constexpr int TRIALS = 6;

static uint32_t gState = 0x5EED0022u;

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

static int32_t randMultiplier()
{
    return static_cast<int32_t>((1u << 30) + (draw(1u << 24) << 6));
}

// A fused ReLU, a narrow range, the full range, or any (qmin may exceed qmax:
// the result is then qmax).
static void randRange(const int8_t zero_point, int8_t& qmin, int8_t& qmax)
{
    const uint32_t kind = draw(4);
    if (kind == 0)
    {
        qmin = -128;
        qmax = 127;
    }
    else if (kind == 1)
    {
        qmin = zero_point;
        qmax = 127;
    }
    else if (kind == 2)
    {
        qmin = (zero_point < -108) ? -128 : static_cast<int8_t>(zero_point - 20);
        qmax = (zero_point > 107) ? 127 : static_cast<int8_t>(zero_point + 20);
    }
    else
    {
        qmin = randI8();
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

static void printRq(const Rq& r)
{
    std::printf("rq=%d,%d,%d,%d,%d", r.multiplier, r.shift, r.zero_point, r.qmin, r.qmax);
}

template<std::size_t N, std::size_t NB>
static void add(const char* name)
{
    typedef tinymind::QAddBroadcast<int8_t, int8_t, int8_t, N, NB> Layer;
    for (int t = 0; t < TRIALS; ++t)
    {
        Layer layer;
        layer.input_a_zero_point = randI8();
        layer.input_b_zero_point = randI8();
        // |a - zp| < 2^8, so a left shift of at most 21 and an input shift of
        // -1 or more keep each rescaled input inside int32.
        layer.left_shift = static_cast<int32_t>(draw(22));
        layer.input_a_multiplier = randMultiplier();
        layer.input_a_shift = static_cast<int32_t>(draw(12)) - 1;
        layer.input_b_multiplier = randMultiplier();
        layer.input_b_shift = static_cast<int32_t>(draw(12)) - 1;
        layer.output_requantizer.multiplier = randMultiplier();
        const int32_t min_shift = (layer.input_a_shift < layer.input_b_shift) ? layer.input_a_shift
                                                                              : layer.input_b_shift;
        int32_t out_shift = layer.left_shift - min_shift + static_cast<int32_t>(draw(5)) - 2;
        if (draw(3) == 0 || out_shift < -3)
        {
            out_shift = static_cast<int32_t>(draw(5)) - 3;
        }
        layer.output_requantizer.shift = (out_shift > 31) ? 31 : out_shift;
        layer.output_requantizer.zero_point = randI8();
        randRange(layer.output_requantizer.zero_point, layer.output_requantizer.qmin,
                  layer.output_requantizer.qmax);
        const std::vector<int8_t> a = randTensor(N);
        const std::vector<int8_t> b = randTensor(NB);
        std::vector<int8_t> y(N);
        layer.forward(a.data(), b.data(), y.data());
        std::printf("add %s %d zp=%d,%d left=%d a=%d,%d b=%d,%d ", name, t, layer.input_a_zero_point,
                    layer.input_b_zero_point, layer.left_shift, layer.input_a_multiplier, layer.input_a_shift,
                    layer.input_b_multiplier, layer.input_b_shift);
        printRq(layer.output_requantizer);
        std::printf(" hash=0x%08X\n", fnv(y));
    }
}

template<std::size_t N, std::size_t NB>
static void mul(const char* name)
{
    typedef tinymind::QMulBroadcast<int8_t, int8_t, int8_t, N, NB> Layer;
    for (int t = 0; t < TRIALS; ++t)
    {
        Layer layer;
        layer.input_a_zero_point = randI8();
        layer.input_b_zero_point = randI8();
        layer.requantizer.multiplier = randMultiplier();
        // Products reach 2^16: shifts 8..15 spread them over the output range;
        // a third take -3..1, the two-step path, where most saturate.
        layer.requantizer.shift = (draw(3) == 0) ? static_cast<int32_t>(draw(5)) - 3
                                                 : 8 + static_cast<int32_t>(draw(8));
        layer.requantizer.zero_point = randI8();
        randRange(layer.requantizer.zero_point, layer.requantizer.qmin, layer.requantizer.qmax);
        const std::vector<int8_t> a = randTensor(N);
        const std::vector<int8_t> b = randTensor(NB);
        std::vector<int8_t> y(N);
        layer.forward(a.data(), b.data(), y.data());
        std::printf("mul %s %d zp=%d,%d ", name, t, layer.input_a_zero_point, layer.input_b_zero_point);
        printRq(layer.requantizer);
        std::printf(" hash=0x%08X\n", fnv(y));
    }
}

static Rq randRescaler()
{
    Rq rq;
    rq.multiplier = randMultiplier();
    rq.shift = static_cast<int32_t>(draw(6)) - 2; // -2..3: ratios around 2^-3..2^2, both paths
    rq.zero_point = randI8();
    randRange(rq.zero_point, rq.qmin, rq.qmax);
    return rq;
}

// One input slice: copied when `copy`, else rescaled; its draws (input zero
// point and requantizer, then the input) are made either way, so the draw
// order does not depend on the kind.
template<std::size_t P, std::size_t CI, std::size_t CO, std::size_t OFFSET>
static void slice(const bool copy, std::vector<int8_t>& y)
{
    const int8_t zp = randI8();
    const Rq rq = randRescaler();
    const std::vector<int8_t> x = randTensor(P * CI);
    if (copy)
    {
        tinymind::QConcatSlice<int8_t, P, CI, CO, OFFSET> layer;
        layer.forward(x.data(), y.data());
    }
    else
    {
        tinymind::QConcatSliceRequantized<int8_t, int8_t, P, CI, CO, OFFSET> layer;
        layer.input_zero_point = zp;
        layer.requantizer = rq;
        layer.forward(x.data(), y.data());
    }
}

int main()
{
    add<1, 1>("scalar_1");
    add<12, 1>("scalar_12");
    add<96, 8>("channels_3x4x8");
    add<21, 7>("channels_3x7");
    add<300, 3>("channels_10x10x3");
    add<512, 16>("channels_4x8x16");
    add<120, 24>("row_5x(4x6)");

    mul<1, 1>("scalar_1");
    mul<12, 1>("scalar_12");
    mul<96, 8>("channels_3x4x8");
    mul<21, 7>("channels_3x7");
    mul<300, 3>("channels_10x10x3");
    mul<512, 16>("channels_4x8x16");
    mul<120, 24>("row_5x(4x6)");

    for (int t = 0; t < TRIALS; ++t)
    {
        // Each slice is copied or rescaled by a coin drawn first.
        const bool c0 = draw(2) == 0, c1 = draw(2) == 0, c2 = draw(2) == 0, c3 = draw(2) == 0;
        std::vector<int8_t> y(6 * 9);
        slice<6, 2, 9, 0>(c0, y);
        slice<6, 3, 9, 2>(c1, y);
        slice<6, 4, 9, 5>(c2, y);
        std::printf("concat 6px_2+3+4 %d kinds=%d%d%d hash=0x%08X\n", t, c0, c1, c2, fnv(y));
        std::vector<int8_t> z(1 * 2);
        slice<1, 1, 2, 0>(c3, z);
        slice<1, 1, 2, 1>(!c3, z);
        std::printf("concat 1px_1+1 %d kinds=%d%d hash=0x%08X\n", t, c3, !c3, fnv(z));
        std::vector<int8_t> u(20 * 40);
        slice<20, 8, 40, 0>(c0, u);
        slice<20, 16, 40, 8>(c1, u);
        slice<20, 3, 40, 24>(c2, u);
        slice<20, 13, 40, 27>(c3, u);
        std::printf("concat 20px_8+16+3+13 %d kinds=%d%d%d%d hash=0x%08X\n", t, c0, c1, c2, c3, fnv(u));
    }
    return 0;
}
