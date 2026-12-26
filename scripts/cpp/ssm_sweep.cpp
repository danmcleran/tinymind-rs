// tinymind (C++)'s diagonal state-space layers (cpp/qssm.hpp) and their
// host-side builders (buildQSSMParams, buildQSelectiveGateParams in
// cpp/include/qcalibration.hpp):
//
// - QStateSpace1D and QSelectiveStateSpace1D, with and without the skip path,
//   over 1 to 16 channels and sequences of 1 to 40 steps, random zero points
//   and output ranges (single-value ranges included), random signed
//   multipliers and shifts. The decay stays below 0.99 in magnitude, the
//   input drive below 512, the readout below 1 and the skip below 8, so no
//   int32 sum overflows; behind the "limit" line at the end the decay may grow
//   the state, the other gains reach 2^31 and the gate's bias lies near the
//   ends of int32, and every sum is held there (since tinymind (C++) #433);
//   the gate's bias reaches past both ends of [0, 1] so both clamps are hit.
//   Each case runs forward(), then step() from a cleared state over the same
//   sequence, and prints a hash of the outputs and of the final state and
//   whether the two passes agree;
// - buildQSSMParams (with and without d) and buildQSelectiveGateParams on
//   random coefficients and scales, negative ones and zeros included: every
//   multiplier, shift and bias is printed.
//
// Everything is drawn from one LCG; tests/ssm_sweep.rs draws the same values
// in the same order. tests/golden/ssm/stdout.txt is this program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "qssm.hpp"
#include "include/qcalibration.hpp"

using namespace tinymind;

static uint32_t gState = 0x55D1A2B3u;

static uint32_t nextU32()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

static uint32_t draw(const uint32_t n)
{
    return (nextU32() >> 8) % n;
}

// Set for the "limit" cases at the end: values near the ends of int32 and
// rescales that reach them, so that sums pass the range. They are held at its
// ends (defined since tinymind (C++) #433).
static bool gLimit = false;

// Within 2^0 to 2^(bits - 1) of an end of int32.
static int32_t nearEnd(const uint32_t bits)
{
    const bool high = draw(2) != 0;
    const int32_t within = static_cast<int32_t>(draw(1u << draw(bits)));
    return high ? (INT32_MAX - within) : (INT32_MIN + within);
}

static int32_t range(const int32_t lo, const int32_t hi)
{
    return lo + static_cast<int32_t>(draw(static_cast<uint32_t>(hi - lo + 1)));
}

// FNV-1a over 32-bit words.
struct Hash
{
    uint64_t h = 0xcbf29ce484222325ull;
    void add(const uint32_t v)
    {
        for (int i = 0; i < 4; ++i)
        {
            h ^= (v >> (8 * i)) & 0xFFu;
            h *= 0x100000001b3ull;
        }
    }
};

static constexpr std::size_t kMaxC = 16;
static constexpr std::size_t kMaxT = 40;

// A Q0.31 multiplier in [2^30, max] (the range quantizeMultiplier gives),
// with a random sign.
static int32_t multiplier(const int32_t max)
{
    // INT32_MAX: its rescale reaches the end of int32 by itself.
    const int32_t m = (gLimit && draw(4) == 0) ? INT32_MAX : range(1 << 30, max);
    return (draw(2) == 0) ? m : -m;
}

struct Coefficients
{
    int32_t m[kMaxC];
    int32_t s[kMaxC];
};

// Gains below 2^(1 - lo): shifts from lo (x 2^-lo, times a multiplier below
// 1) up.
static void gains(Coefficients& k, const std::size_t c, const int32_t lo)
{
    for (std::size_t i = 0; i < c; ++i)
    {
        k.m[i] = multiplier(0x7FFFFFFF);
        k.s[i] = gLimit ? range(-31, 4) : range(lo, 12);
    }
}

// Decays below 0.99 in magnitude.
static void decays(Coefficients& k, const std::size_t c)
{
    for (std::size_t i = 0; i < c; ++i)
    {
        k.m[i] = multiplier(2126008811); // 0.99 * 2^31
        k.s[i] = gLimit ? range(-2, 1) : range(0, 6);
    }
}

template<std::size_t C, std::size_t T, bool Selective>
static void runCase(const int index, const bool skip)
{
    typedef typename std::conditional<Selective,
        QSelectiveStateSpace1D<int8_t, int32_t, int8_t, T, C>,
        QStateSpace1D<int8_t, int32_t, int8_t, T, C>>::type Layer;

    Coefficients a, b, c, d, g;
    int32_t bias[kMaxC];
    decays(a, C);
    gains(b, C, -8); // the builders give -5 to -7 for real grids
    gains(c, C, 1);
    gains(d, C, -2);
    for (std::size_t i = 0; i < C; ++i)
    {
        g.m[i] = multiplier(0x7FFFFFFF);
        g.s[i] = gLimit ? range(-31, 4) : range(-12, 4);
        bias[i] = (gLimit && draw(4) != 0) ? nearEnd(24) : range(-40000, 70000);
    }

    Layer layer;
    layer.input_zero_point = static_cast<int8_t>(range(-128, 127));
    layer.output_zero_point = static_cast<int8_t>(range(-128, 127));
    const int32_t lo = range(-128, 127);
    const int32_t hi = range(lo, 127);
    layer.qmin = static_cast<int8_t>(lo);
    layer.qmax = static_cast<int8_t>(hi);
    layer.a_multiplier = a.m;
    layer.a_shift = a.s;
    layer.b_multiplier = b.m;
    layer.b_shift = b.s;
    layer.c_multiplier = c.m;
    layer.c_shift = c.s;
    layer.d_multiplier = skip ? d.m : nullptr;
    layer.d_shift = d.s;
    if constexpr (Selective)
    {
        layer.gate_multiplier = g.m;
        layer.gate_shift = g.s;
        layer.gate_bias = bias;
    }

    int8_t x[T * C];
    for (std::size_t i = 0; i < T * C; ++i)
    {
        x[i] = static_cast<int8_t>(range(-128, 127));
    }

    typename Layer::State full;
    for (std::size_t i = 0; i < C; ++i)
    {
        full.s[i] = range(-1000, 1000); // forward() must clear it
    }
    int8_t y_full[T * C];
    layer.forward(x, full, y_full);

    typename Layer::State stepped;
    stepped.reset();
    int8_t y_step[T * C];
    for (std::size_t t = 0; t < T; ++t)
    {
        layer.step(x + t * C, stepped, y_step + t * C);
    }

    Hash out, state;
    bool agree = true;
    for (std::size_t i = 0; i < T * C; ++i)
    {
        out.add(static_cast<uint32_t>(static_cast<int32_t>(y_full[i])));
        agree = agree && (y_full[i] == y_step[i]);
    }
    for (std::size_t i = 0; i < C; ++i)
    {
        state.add(static_cast<uint32_t>(full.s[i]));
        agree = agree && (full.s[i] == stepped.s[i]);
    }
    std::printf("case %d %s c=%zu t=%zu skip=%d out=%016llx state=%016llx agree=%d first=%d last=%d\n",
                index, Selective ? "selective" : "lti", C, T, skip ? 1 : 0,
                static_cast<unsigned long long>(out.h),
                static_cast<unsigned long long>(state.h), agree ? 1 : 0,
                static_cast<int>(y_full[0]), static_cast<int>(y_full[T * C - 1]));
}

template<std::size_t C, std::size_t T>
static void runShape(int& index)
{
    for (int rep = 0; rep < 3; ++rep)
    {
        runCase<C, T, false>(index++, true);
        runCase<C, T, false>(index++, false);
        runCase<C, T, true>(index++, true);
        runCase<C, T, true>(index++, false);
    }
}

// A real coefficient: a draw over [-n, n] thousandths, zero included.
static float real(const int32_t n)
{
    return static_cast<float>(range(-n, n)) / 1000.0f;
}

// A positive scale.
static float scale()
{
    return static_cast<float>(range(1, 20000)) / 100000.0f;
}

static void printArray(const char* name, const int32_t* v, const std::size_t n)
{
    std::printf("  %s", name);
    for (std::size_t i = 0; i < n; ++i)
    {
        std::printf(" %d", static_cast<int>(v[i]));
    }
    std::printf("\n");
}

static void runBuilders()
{
    constexpr std::size_t C = 6;
    for (int rep = 0; rep < 40; ++rep)
    {
        float a[C], b[C], c[C], d[C], wg[C], bg[C];
        for (std::size_t i = 0; i < C; ++i)
        {
            a[i] = real(999);
            b[i] = real(3000);
            c[i] = real(3000);
            d[i] = real(500);
            wg[i] = real(4000);
            bg[i] = real(1500);
        }
        const float xs = scale();
        const float ss = scale() / 100.0f;
        const float ys = scale();
        const bool skip = draw(2) == 0;
        int32_t am[C], as[C], bm[C], bs[C], cm[C], cs[C];
        int32_t dm[C] = {0}, ds[C] = {0};
        int32_t gm[C], gs[C], gb[C];
        buildQSSMParams(a, b, c, skip ? d : nullptr, xs, ss, ys, C,
                        am, as, bm, bs, cm, cs, skip ? dm : nullptr, skip ? ds : nullptr);
        buildQSelectiveGateParams(wg, bg, xs, C, gm, gs, gb);
        std::printf("builders %d skip=%d\n", rep, skip ? 1 : 0);
        printArray("a_m", am, C);
        printArray("a_s", as, C);
        printArray("b_m", bm, C);
        printArray("b_s", bs, C);
        printArray("c_m", cm, C);
        printArray("c_s", cs, C);
        if (skip)
        {
            printArray("d_m", dm, C);
            printArray("d_s", ds, C);
        }
        printArray("g_m", gm, C);
        printArray("g_s", gs, C);
        printArray("g_b", gb, C);
    }
}

int main()
{
    int index = 0;
    runShape<1, 1>(index);
    runShape<1, 40>(index);
    runShape<2, 7>(index);
    runShape<3, 16>(index);
    runShape<4, 32>(index);
    runShape<7, 5>(index);
    runShape<16, 24>(index);
    runBuilders();

    // Sums past the ends of int32.
    gLimit = true;
    std::printf("limit\n");
    runShape<1, 40>(index);
    runShape<3, 16>(index);
    runShape<16, 24>(index);
    return 0;
}
