// tinymind (C++)'s standalone int8 batch norm (cpp/qbatchnorm.hpp), its
// builders (buildQBatchNormChannelParams, foldBatchNorm in
// cpp/include/qcalibration.hpp) and the bridges between the int8 affine
// grid and the Q formats (cpp/qbridge.hpp):
//
// - QBatchNorm2D and QBatchNorm1D at seven shapes, each with parameters
//   from the builder, with random parameters (signed multipliers, shifts
//   -15..31, offsets up to 2^29), with a narrow or inverted output range,
//   and with shifts of -31 so the rescale saturates; outputs hashed, with
//   how many sit on a rail;
// - the builder on 60 random channels (negative gammas, zero variances,
//   tiny and large scales) and foldBatchNorm on six filter banks: every
//   multiplier, shift, offset and folded value printed (floats as bits);
// - for six Q formats (Q8.8, Q16.16, Q1.15, Q24.8, Q8.8 with RoundUpPolicy,
//   Q16.16 with MinMaxSaturatePolicy): both integer-bridge builders on 20
//   random grids, every int8 value through the int8 -> Q bridge, edges and
//   2000 random raw words through the Q -> int8 bridge (built parameters
//   and random ones), then the float bridge (float -> Q on edges and 600
//   random reals, Q -> float on raw words, the two compositions) and
//   affineQuantize / affineDequantize on random grids (half the values
//   exactly between two steps). Every buffer form is used for half the calls.
//
// No int32 sum overflows (offsets stay below 2^29, zero points small where a
// rescale can saturate, floats below 2^30 after scaling) except in the "limit"
// lines at the end: batch normalization and the Q -> int8 bridge with offsets,
// zero points and rescales up to the ends of int32, where the sum is held
// (since tinymind (C++) #433). Everything is drawn from one LCG; tests/bridge_sweep.rs draws
// the same values in the same order. tests/golden/bridge/stdout.txt is this
// program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "qbatchnorm.hpp"
#include "qbridge.hpp"
#include "qformat.hpp"
#include "include/qcalibration.hpp"

using namespace tinymind;

static uint32_t gState = 0xB71D6E01u;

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

// A real in [-n, n] / 1000.
static float real(const int32_t n)
{
    return static_cast<float>(range(-n, n)) / 1000.0f;
}

// A positive scale in [1e-5, 2].
static float scale()
{
    return static_cast<float>(range(1, 200000)) / 100000.0f;
}

// The helpers below make one draw per statement: the order of two draws in
// one C++ expression is unspecified.

// range(lo, hi) shifted right by range(0, maxShift).
static int32_t shiftedRange(const int32_t lo, const int32_t hi, const int32_t maxShift)
{
    const int32_t v = range(lo, hi);
    const int32_t k = range(0, maxShift);
    return v >> k;
}

// scale() / range(1, n).
static float scaleOver(const int32_t n)
{
    const float s = scale();
    const int32_t d = range(1, n);
    return s / static_cast<float>(d);
}

// A random word shifted right by range(0, 31), so every magnitude occurs.
static int32_t randomWord()
{
    const int32_t w = static_cast<int32_t>(nextU32());
    const int32_t k = range(0, 31);
    return w >> k;
}

static uint32_t bits(const float x)
{
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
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

// A Q0.31 multiplier in [2^30, 2^31 - 1] with a random sign.
static int32_t multiplier()
{
    // INT32_MAX: its rescale reaches the end of int32 by itself.
    const int32_t m = (gLimit && draw(4) == 0) ? INT32_MAX : range(1 << 30, 0x7FFFFFFF);
    return (draw(2) == 0) ? m : -m;
}

static constexpr std::size_t kMaxC = 64;

// trial 0: built from batch-norm constants; 1: random parameters; 2: random
// with a narrow or inverted range; 3: shifts of -31 (the rescale saturates).
static void channelParams(const int trial, const std::size_t channels,
                          QBatchNormChannelParams* params,
                          int8_t& zpIn, int8_t& zpOut, int8_t& qmin, int8_t& qmax)
{
    zpIn = static_cast<int8_t>(range(-128, 127));
    zpOut = static_cast<int8_t>(range(-128, 127));
    qmin = -128;
    qmax = 127;
    if (trial == 0)
    {
        float gamma[kMaxC], beta[kMaxC], mean[kMaxC], variance[kMaxC];
        for (std::size_t c = 0; c < channels; ++c)
        {
            gamma[c] = real(1500);
            beta[c] = real(200);
            mean[c] = real(200);
            variance[c] = static_cast<float>(range(500, 4000)) / 1000.0f;
        }
        const float eps = static_cast<float>(range(1, 1000)) / 100000.0f;
        // The input grid finer than the output's, so most outputs land
        // inside the range (and the built rescale never saturates).
        const float outScale = static_cast<float>(range(1000, 10000)) / 100000.0f;
        const float inScale = outScale * static_cast<float>(range(10, 60)) / 100.0f;
        buildQBatchNormChannelParams(gamma, beta, mean, variance, eps,
                                     inScale, outScale, channels, params);
        return;
    }
    for (std::size_t c = 0; c < channels; ++c)
    {
        params[c].multiplier = multiplier();
        if (gLimit)
        {
            params[c].shift = range(-31, 3);
            params[c].bias_addend = (draw(4) != 0) ? nearEnd(24) : range(-60, 60);
        }
        else if (trial == 3)
        {
            params[c].shift = -31;
            params[c].bias_addend = 0;
        }
        else
        {
            // Mostly gains near 1 and small offsets; one channel in four
            // anywhere (shifts down to -15, offsets up to 2^29).
            if (draw(4) == 0)
            {
                params[c].shift = range(-15, 31);
                params[c].bias_addend = shiftedRange(-(1 << 29), 1 << 29, 29);
            }
            else
            {
                params[c].shift = range(-1, 3);
                params[c].bias_addend = range(-60, 60);
            }
        }
    }
    if (trial == 2)
    {
        qmin = static_cast<int8_t>(range(-128, 127));
        qmax = static_cast<int8_t>(range(-128, 127));
    }
    if (trial == 3 && !gLimit)
    {
        zpOut = 0;
    }
}

static void report(const char* name, const int trial, const int8_t* out,
                   const std::size_t n, const int8_t qmin, const int8_t qmax)
{
    Hash h;
    std::size_t rails = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        h.add(static_cast<uint32_t>(static_cast<int32_t>(out[i])));
        if (out[i] == qmin || out[i] == qmax)
        {
            ++rails;
        }
    }
    std::printf("%s trial=%d n=%zu rails=%zu hash=%016llx\n", name, trial, n, rails,
                static_cast<unsigned long long>(h.h));
}

template<std::size_t H, std::size_t W, std::size_t C>
static void batchNorm2D(const char* name)
{
    for (int trial = gLimit ? 1 : 0; trial < 4; ++trial)
    {
        QBatchNormChannelParams params[C];
        QBatchNorm2D<int8_t, int8_t, H, W, C> bn;
        channelParams(trial, C, params, bn.input_zero_point, bn.output_zero_point, bn.qmin, bn.qmax);
        bn.params = params;
        int8_t in[H * W * C], out[H * W * C];
        for (std::size_t i = 0; i < H * W * C; ++i)
        {
            in[i] = static_cast<int8_t>(range(-128, 127));
        }
        bn.forward(in, out);
        report(name, trial, out, H * W * C, bn.qmin, bn.qmax);
    }
}

template<std::size_t L, std::size_t C>
static void batchNorm1D(const char* name)
{
    for (int trial = gLimit ? 1 : 0; trial < 4; ++trial)
    {
        QBatchNormChannelParams params[C];
        QBatchNorm1D<int8_t, int8_t, L, C> bn;
        channelParams(trial, C, params, bn.input_zero_point, bn.output_zero_point, bn.qmin, bn.qmax);
        bn.params = params;
        int8_t in[L * C], out[L * C];
        for (std::size_t i = 0; i < L * C; ++i)
        {
            in[i] = static_cast<int8_t>(range(-128, 127));
        }
        bn.forward(in, out);
        report(name, trial, out, L * C, bn.qmin, bn.qmax);
    }
}

static void builders()
{
    for (int i = 0; i < 60; ++i)
    {
        float gamma = real(4000);
        if (i % 10 == 0)
        {
            gamma = 0.0f;
        }
        const float beta = real(3000);
        const float mean = real(3000);
        const float variance = (i % 7 == 0) ? 0.0f : static_cast<float>(range(0, 9000)) / 1000.0f;
        const float eps = static_cast<float>(range(1, 1000)) / 100000.0f;
        const float inScale = scaleOver(1000);
        // A third of the rows with output scales near 1e-8, where an ulp of
        // the f32 offset moves the rounded bias.
        const float outScale = (i % 3 == 0) ? static_cast<float>(range(1, 10)) * 1e-8f : scaleOver(1000);
        QBatchNormChannelParams p;
        buildQBatchNormChannelParams(&gamma, &beta, &mean, &variance, eps, inScale, outScale, 1, &p);
        std::printf("bn-params %d m=%d s=%d b=%d\n", i, p.multiplier, p.shift, p.bias_addend);
    }
    static const std::size_t shapes[6][2] = {{1, 1}, {1, 9}, {4, 1}, {8, 27}, {16, 3}, {3, 50}};
    for (const auto& shape : shapes)
    {
        const std::size_t filters = shape[0], perFilter = shape[1];
        float w[16 * 150], b[16], gamma[16], beta[16], mean[16], variance[16];
        for (std::size_t i = 0; i < filters * perFilter; ++i)
        {
            w[i] = real(1500);
        }
        const bool withBias = draw(2) == 0;
        for (std::size_t f = 0; f < filters; ++f)
        {
            b[f] = real(500);
            gamma[f] = real(3000);
            beta[f] = real(1000);
            mean[f] = real(1000);
            variance[f] = static_cast<float>(range(0, 5000)) / 1000.0f;
        }
        const float eps = static_cast<float>(range(1, 1000)) / 100000.0f;
        float fusedW[16 * 150], fusedB[16];
        foldBatchNorm(w, withBias ? b : nullptr, gamma, beta, mean, variance, eps,
                      filters, perFilter, fusedW, fusedB);
        Hash h;
        for (std::size_t i = 0; i < filters * perFilter; ++i)
        {
            h.add(bits(fusedW[i]));
        }
        std::printf("fold %zux%zu bias=%d w=%016llx b=", filters, perFilter, withBias ? 1 : 0,
                    static_cast<unsigned long long>(h.h));
        for (std::size_t f = 0; f < filters; ++f)
        {
            std::printf("%s%08x", (f == 0) ? "" : ",", bits(fusedB[f]));
        }
        std::printf("\n");
    }
}

template<typename QV>
static void bridges(const char* name)
{
    typedef typename QV::FullWidthValueType Raw;
    const int32_t lo = static_cast<int32_t>(QV::QFormatMinValue());
    const int32_t hi = static_cast<int32_t>(QV::QFormatMaxValue());
    const unsigned frac = QV::NumberOfFractionalBits;

    // Integer bridges with built parameters: every int8 value in, edges and
    // random raw words out.
    for (int i = 0; i < 20; ++i)
    {
        const float s = scaleOver(10);
        const int32_t zp = range(-128, 127);
        const auto toQ = buildAffineToQValueIntParams<QV>(s, zp);
        int32_t qmin = -128, qmax = 127;
        if (i % 5 == 4)
        {
            qmin = range(-128, 127);
            qmax = range(-128, 127);
        }
        const auto toI8 = buildQValueToAffineIntParams<QV>(s, zp, qmin, qmax);
        Hash hq;
        std::size_t sat = 0;
        int8_t all[256];
        QV qs[256];
        for (int q = -128; q < 128; ++q)
        {
            all[q + 128] = static_cast<int8_t>(q);
        }
        if (i % 2 == 0)
        {
            affineToQValueIntBuffer<QV, int8_t>(all, qs, 256, toQ);
        }
        for (int k = 0; k < 256; ++k)
        {
            const QV v = (i % 2 == 0) ? qs[k] : affineToQValueInt<QV, int8_t>(all[k], toQ);
            const int32_t raw = static_cast<int32_t>(v.getValue());
            hq.add(static_cast<uint32_t>(raw));
            if (raw == lo || raw == hi)
            {
                ++sat;
            }
        }
        QV src[2005];
        src[0] = QV(static_cast<Raw>(lo));
        src[1] = QV(static_cast<Raw>(hi));
        src[2] = QV(static_cast<Raw>(0));
        src[3] = QV(static_cast<Raw>(1));
        src[4] = QV(static_cast<Raw>(-1));
        for (int k = 5; k < 2005; ++k)
        {
            src[k] = QV(static_cast<Raw>(randomWord()));
        }
        int8_t outs[2005];
        if (i % 2 == 1)
        {
            qValueToAffineIntBuffer<QV, int8_t>(src, outs, 2005, toI8);
        }
        Hash hi8;
        for (int k = 0; k < 2005; ++k)
        {
            const int8_t o = (i % 2 == 1) ? outs[k] : qValueToAffineInt<QV, int8_t>(src[k], toI8);
            hi8.add(static_cast<uint32_t>(static_cast<int32_t>(o)));
        }
        std::printf("%s int built %d toQ=%d,%d,%d toI8=%d,%d,%d,%d,%d sat=%zu q=%016llx i8=%016llx\n",
                    name, i, toQ.multiplier, toQ.shift, toQ.zero_point,
                    toI8.multiplier, toI8.shift, toI8.zero_point, toI8.qmin, toI8.qmax, sat,
                    static_cast<unsigned long long>(hq.h), static_cast<unsigned long long>(hi8.h));
    }

    // Integer bridges with random parameters; shifts down to -31 with zero
    // point 0 (the rescale saturates), else shifts 1..31 (no overflow).
    for (int i = 0; i < 12; ++i)
    {
        AffineToQValueIntParams<QV> toQ;
        toQ.multiplier = multiplier();
        // Gains around 2^FRAC (the useful ones), and the saturating extremes.
        toQ.shift = (i % 4 == 0) ? range(-31, 31) : range(-static_cast<int32_t>(frac) - 3, 3 - static_cast<int32_t>(frac));
        toQ.zero_point = range(-1000, 1000);
        QValueToAffineIntParams<QV> toI8;
        toI8.multiplier = multiplier();
        if (i % 3 == 0)
        {
            toI8.shift = range(-31, 0);
            toI8.zero_point = 0;
        }
        else
        {
            toI8.shift = range(1, 31);
            toI8.zero_point = range(-200, 200);
        }
        toI8.qmin = range(-128, 127);
        toI8.qmax = (i % 4 == 3) ? range(-128, 127) : 127;
        Hash hq, hi8;
        for (int q = -128; q < 128; ++q)
        {
            hq.add(static_cast<uint32_t>(static_cast<int32_t>(
                affineToQValueInt<QV, int8_t>(static_cast<int8_t>(q), toQ).getValue())));
        }
        for (int k = 0; k < 500; ++k)
        {
            const QV v(static_cast<Raw>(randomWord()));
            hi8.add(static_cast<uint32_t>(static_cast<int32_t>(qValueToAffineInt<QV, int8_t>(v, toI8))));
        }
        std::printf("%s int random %d q=%016llx i8=%016llx\n", name, i,
                    static_cast<unsigned long long>(hq.h), static_cast<unsigned long long>(hi8.h));
    }

    // Float bridge: reals into the format (|x * 2^FRAC| < 2^30), raw words
    // out, and the compositions with the int8 grid.
    {
        const int32_t limit = static_cast<int32_t>(1u << (30 - frac));
        float xs[600];
        for (int k = 0; k < 600; ++k)
        {
            const int32_t whole = shiftedRange(-limit + 1, limit - 1, 30 - static_cast<int32_t>(frac));
            xs[k] = static_cast<float>(whole) + static_cast<float>(range(-1000, 1000)) / 1000.0f;
        }
        static const float edges[] = {0.0f, -0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 0.25f, 0.75f, -0.75f,
                                      127.99f, -128.5f, 1000.0f, -1000.0f};
        QV qs[600];
        floatToQValueBuffer<QV>(xs, qs, 600);
        Hash hf;
        for (int k = 0; k < 600; ++k)
        {
            hf.add(static_cast<uint32_t>(static_cast<int32_t>(qs[k].getValue())));
        }
        std::printf("%s float->q hash=%016llx edges=", name, static_cast<unsigned long long>(hf.h));
        for (std::size_t k = 0; k < sizeof edges / sizeof edges[0]; ++k)
        {
            std::printf("%s%d", (k == 0) ? "" : ",",
                        static_cast<int>(floatToQValue<QV>(edges[k]).getValue()));
        }
        std::printf("\n");
        QV raws[400];
        raws[0] = QV(static_cast<Raw>(lo));
        raws[1] = QV(static_cast<Raw>(hi));
        for (int k = 2; k < 400; ++k)
        {
            raws[k] = QV(static_cast<Raw>(randomWord()));
        }
        float fs[400];
        qValueToFloatBuffer<QV>(raws, fs, 400);
        Hash hb;
        for (int k = 0; k < 400; ++k)
        {
            hb.add(bits(fs[k]));
            hb.add(bits(qValueToFloat<QV>(raws[k])));
        }
        std::printf("%s q->float hash=%016llx min=%08x max=%08x\n", name,
                    static_cast<unsigned long long>(hb.h), bits(fs[0]), bits(fs[1]));
        for (int i = 0; i < 6; ++i)
        {
            const float s = scaleOver(100);
            const int32_t zp = range(-128, 127);
            const int32_t qmin = (i == 5) ? 20 : -128;
            const int32_t qmax = (i == 5) ? -20 : 127;
            Hash hc;
            int8_t all[256];
            for (int q = -128; q < 128; ++q)
            {
                all[q + 128] = static_cast<int8_t>(q);
            }
            QV through[256];
            affineToQValueBuffer<QV, int8_t>(all, through, 256, s, zp);
            for (int k = 0; k < 256; ++k)
            {
                hc.add(static_cast<uint32_t>(static_cast<int32_t>(through[k].getValue())));
                hc.add(static_cast<uint32_t>(static_cast<int32_t>(
                    affineToQValue<QV, int8_t>(all[k], s, zp).getValue())));
            }
            // Values below 1 in magnitude, so raw * 2^-FRAC / s stays far below
            // 2^31 (the C++ float -> int cast is undefined past it).
            QV small[200];
            for (int k = 0; k < 200; ++k)
            {
                const int32_t one = static_cast<int32_t>((1u << frac) - 1u);
                small[k] = QV(static_cast<Raw>(range(-one, one)));
            }
            int8_t back[200];
            qValueToAffineBuffer<QV, int8_t>(small, back, 200, s, zp, qmin, qmax);
            for (int k = 0; k < 200; ++k)
            {
                hc.add(static_cast<uint32_t>(static_cast<int32_t>(back[k])));
                hc.add(static_cast<uint32_t>(static_cast<int32_t>(
                    qValueToAffine<QV, int8_t>(small[k], s, zp, qmin, qmax))));
            }
            std::printf("%s float compose %d hash=%016llx\n", name, i,
                        static_cast<unsigned long long>(hc.h));
        }
    }
}

static void affineFloat()
{
    for (int i = 0; i < 30; ++i)
    {
        const float s = scaleOver(1000);
        const int32_t zp = range(-128, 127);
        int32_t qmin = -128, qmax = 127;
        if (i % 6 == 5)
        {
            qmin = range(-128, 127);
            qmax = range(-128, 127);
        }
        float xs[300];
        // Odd entries exactly between two steps, where x * (1 / s) and x / s
        // can round apart.
        for (int k = 0; k < 300; ++k)
        {
            xs[k] = (k % 2 == 0) ? s * (static_cast<float>(range(-300000, 300000)) / 1000.0f)
                                 : s * (static_cast<float>(range(-300, 300)) + 0.5f);
        }
        int8_t qs[300];
        affineQuantizeBuffer<int8_t>(xs, qs, 300, s, zp, qmin, qmax);
        Hash h;
        for (int k = 0; k < 300; ++k)
        {
            h.add(static_cast<uint32_t>(static_cast<int32_t>(qs[k])));
            h.add(static_cast<uint32_t>(static_cast<int32_t>(
                affineQuantize<int8_t>(xs[k], s, zp, qmin, qmax))));
        }
        int8_t all[256];
        for (int q = -128; q < 128; ++q)
        {
            all[q + 128] = static_cast<int8_t>(q);
        }
        float back[256];
        affineDequantizeBuffer<int8_t>(all, back, 256, s, zp);
        for (int k = 0; k < 256; ++k)
        {
            h.add(bits(back[k]));
            h.add(bits(affineDequantize<int8_t>(all[k], s, zp)));
        }
        std::printf("affine %d s=%08x zp=%d range=%d..%d hash=%016llx\n", i, bits(s), zp, qmin, qmax,
                    static_cast<unsigned long long>(h.h));
    }
}

// The Q -> int8 bridge where the rescaled word plus the zero point passes int32.
template<typename QV>
static void limitBridge(const char* name)
{
    typedef typename QV::FullWidthValueType Raw;
    for (int i = 0; i < 12; ++i)
    {
        QValueToAffineIntParams<QV> toI8;
        toI8.multiplier = multiplier();
        toI8.shift = range(-31, 3);
        toI8.zero_point = (i % 2 == 0) ? nearEnd(24) : range(-1000, 1000);
        toI8.qmin = -128;
        toI8.qmax = 127;
        Hash h;
        for (int k = 0; k < 500; ++k)
        {
            const QV v(static_cast<Raw>(randomWord()));
            h.add(static_cast<uint32_t>(static_cast<int32_t>(qValueToAffineInt<QV, int8_t>(v, toI8))));
        }
        std::printf("%s %d i8=%016llx\n", name, i, static_cast<unsigned long long>(h.h));
    }
}

static float neighbour(const float x, const int32_t step)
{
    uint32_t b = bits(x);
    b += static_cast<uint32_t>(step);
    float y;
    std::memcpy(&y, &b, sizeof(y));
    return y;
}

// Rounding to the nearest integer (tinymind #459): every 4093rd whole number
// up to 2^24, the half above it and the floats on both sides of that half,
// with their negatives. Before, the largest float below 0.5 gave 1 and the odd
// numbers from 2^23 on moved by one. The int8 grid is moved onto each value by
// its zero point.
template<typename QV>
static void rounding(const char* name)
{
    const float step = 1.0f / static_cast<float>(1u << QV::NumberOfFractionalBits);
    Hash toQ, toI8;
    for (int32_t whole = 0; whole < (1 << 24); whole += 4093)
    {
        const float half = static_cast<float>(whole) + 0.5f;
        const float xs[4] = {static_cast<float>(whole), half, neighbour(half, -1), neighbour(half, 1)};
        for (int k = 0; k < 8; ++k)
        {
            const float x = (k < 4) ? xs[k] : -xs[k - 4];
            const int32_t zp = (k < 4) ? -whole : whole;
            toQ.add(static_cast<uint32_t>(static_cast<int32_t>(floatToQValue<QV>(x * step).getValue())));
            toI8.add(static_cast<uint32_t>(static_cast<int32_t>(affineQuantize<int8_t>(x, 1.0f, zp, -128, 127))));
        }
    }
    std::printf("rounding %s q=%016llx i8=%016llx edges=", name, static_cast<unsigned long long>(toQ.h),
                static_cast<unsigned long long>(toI8.h));
    const float edges[] = {neighbour(0.5f, -1), 0.5f, 1.5f, neighbour(1.5f, -1), 8388607.0f, 8388609.0f, 16777215.0f};
    for (std::size_t k = 0; k < sizeof edges / sizeof edges[0]; ++k)
    {
        std::printf("%s%d,%d", (k == 0) ? "" : ",", static_cast<int>(floatToQValue<QV>(edges[k] * step).getValue()),
                    static_cast<int>(floatToQValue<QV>(-edges[k] * step).getValue()));
    }
    std::printf("\n");
}

int main()
{
    batchNorm2D<1, 1, 1>("bn2d 1x1x1");
    batchNorm2D<2, 3, 4>("bn2d 2x3x4");
    batchNorm2D<5, 5, 16>("bn2d 5x5x16");
    batchNorm2D<3, 7, 33>("bn2d 3x7x33");
    batchNorm1D<1, 1>("bn1d 1x1");
    batchNorm1D<8, 3>("bn1d 8x3");
    batchNorm1D<40, 64>("bn1d 40x64");
    builders();
    bridges<QValue<8, 8, true> >("q8.8");
    bridges<QValue<16, 16, true> >("q16.16");
    bridges<QValue<1, 15, true> >("q1.15");
    bridges<QValue<24, 8, true> >("q24.8");
    bridges<QValue<8, 8, true, RoundUpPolicy> >("q8.8r");
    bridges<QValue<16, 16, true, TruncatePolicy, MinMaxSaturatePolicy> >("q16.16s");
    affineFloat();

    // Sums past the ends of int32.
    gLimit = true;
    batchNorm2D<2, 3, 4>("limit bn2d 2x3x4");
    batchNorm2D<5, 5, 16>("limit bn2d 5x5x16");
    batchNorm1D<8, 3>("limit bn1d 8x3");
    batchNorm1D<40, 64>("limit bn1d 40x64");
    limitBridge<QValue<8, 8, true> >("limit q8.8");
    limitBridge<QValue<16, 16, true> >("limit q16.16");
    rounding<QValue<16, 16, true> >("q16.16");
    rounding<QValue<24, 8, true> >("q24.8");
    return 0;
}
