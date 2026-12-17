// tinymind (C++)'s QValue under MinMaxSaturatePolicy, against
// tinymind::Saturating. For seven signed full-width formats (Q8.8, Q1.15,
// Q15.1, Q16.16, Q24.8, Q1.31, Q31.1), each with TruncatePolicy and
// RoundUpPolicy: every pair of edge values and 3000 random pairs through +,
// -, *, /, multiplyRoundTowardZero and multiplyRoundNearest; edge values and
// 1000 random values against int operands through *= int and /= int; and
// SquareRootApproximation. Then the tanh and sigmoid activation policies and
// their derivatives in saturating Q8.8 (every input) and Q16.16 (edges and
// 200,000 random inputs). Each line hashes the raw results (FNV-1a) and counts
// the results on a rail (the format's minimum or maximum), so the sweep is
// seen to saturate. tests/golden/saturating/stdout.txt is this program's
// output; tests/saturating_sweep.rs runs the same draws through the crate.
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "adam.hpp"

static uint32_t gState = 0x5A7u;

static uint32_t next()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

struct Hash
{
    uint32_t h;
    Hash() : h(0x811C9DC5u) {}
    void add(const int64_t raw)
    {
        const uint32_t v = static_cast<uint32_t>(static_cast<int32_t>(raw));
        for (int b = 0; b < 4; ++b)
        {
            h ^= static_cast<uint8_t>(v >> (8 * b));
            h *= 0x01000193u;
        }
    }
};

// A raw value: small (within 4.0), near a bound, or any bit pattern.
static int64_t draw(const int bits, const int frac)
{
    const int64_t lo = -(static_cast<int64_t>(1) << (bits - 1));
    const int64_t hi = (static_cast<int64_t>(1) << (bits - 1)) - 1;
    const uint32_t mode = next() % 4;
    if (mode == 0)
    {
        const int spanBits = (frac + 3 < bits - 1) ? frac + 3 : bits - 1;
        const int64_t span = static_cast<int64_t>(1) << spanBits;
        const int64_t v = static_cast<int64_t>(next() % static_cast<uint32_t>(span)) - span / 2;
        return v;
    }
    if (mode == 1)
    {
        const int64_t offset = next() % 8;
        return (next() & 1u) ? hi - offset : lo + offset;
    }
    const uint32_t word = next();
    if (bits == 16)
    {
        return static_cast<int16_t>(word >> 16);
    }
    return static_cast<int32_t>(word);
}

static int64_t drawInt()
{
    const uint32_t mode = next() % 3;
    if (mode == 0)
    {
        return static_cast<int64_t>(next() % 2049) - 1024;
    }
    if (mode == 1)
    {
        // One draw per statement: the order of two in one expression is unspecified.
        const int64_t power = static_cast<int64_t>(1) << (next() % 31);
        const int64_t magnitude = power + (static_cast<int64_t>(next() % 3) - 1);
        return (next() & 1u) ? magnitude : -magnitude;
    }
    return static_cast<int32_t>(next());
}

template<typename Q>
static void sweepFormat(const char* name, const int bits, const int frac)
{
    typedef typename Q::FullWidthValueType Raw;
    const int64_t lo = -(static_cast<int64_t>(1) << (bits - 1));
    const int64_t hi = (static_cast<int64_t>(1) << (bits - 1)) - 1;
    const int64_t one = static_cast<int64_t>(1) << frac;
    const int64_t candidates[] = {0, 1, -1, 2, -2, one, -one, one / 2, -one / 2, one + 1, -one - 1, 2 * one, -2 * one,
                                  lo, lo + 1, hi, hi - 1, lo / 2, hi / 2};
    int64_t edges[sizeof(candidates) / sizeof(candidates[0])];
    size_t nEdges = 0;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i)
    {
        const int64_t v = candidates[i];
        bool seen = false;
        for (size_t k = 0; k < nEdges; ++k)
            seen = seen || (edges[k] == v);
        if (v >= lo && v <= hi && !seen)
            edges[nEdges++] = v;
    }

    Hash hAdd, hSub, hMul, hDiv, hRtz, hRn, hMulInt, hDivInt, hSqrt;
    unsigned rails = 0;
    unsigned pairs = 0;
    const auto rail = [&](const Q& q) {
        const int64_t r = static_cast<int64_t>(q.getValue());
        if (r == lo || r == hi)
            ++rails;
        return r;
    };
    const auto pair = [&](const int64_t a, const int64_t b) {
        const Q x(static_cast<Raw>(a));
        const Q y(static_cast<Raw>(b));
        hAdd.add(rail(x + y));
        hSub.add(rail(x - y));
        hMul.add(rail(x * y));
        hDiv.add(rail(x / y));
        hRtz.add(rail(tinymind::multiplyRoundTowardZero(x, y)));
        hRn.add(rail(tinymind::multiplyRoundNearest(x, y)));
        ++pairs;
    };
    for (size_t i = 0; i < nEdges; ++i)
        for (size_t j = 0; j < nEdges; ++j)
            pair(edges[i], edges[j]);
    for (int i = 0; i < 3000; ++i)
    {
        const int64_t a = draw(bits, frac);
        const int64_t b = draw(bits, frac);
        pair(a, b);
    }

    const int64_t ints[] = {0, 1, -1, 2, -2, 3, 7, -7, 100, -100, 1000, 32767, -32768, 65536, INT_MAX, INT_MIN};
    unsigned intPairs = 0;
    const auto intPair = [&](const int64_t a, const int64_t n) {
        Q m(static_cast<Raw>(a));
        m *= static_cast<int>(n);
        hMulInt.add(rail(m));
        Q d(static_cast<Raw>(a));
        d /= static_cast<int>(n);
        hDivInt.add(rail(d));
        ++intPairs;
    };
    for (size_t i = 0; i < nEdges; ++i)
        for (size_t k = 0; k < sizeof(ints) / sizeof(ints[0]); ++k)
            intPair(edges[i], ints[k]);
    for (int i = 0; i < 1000; ++i)
    {
        const int64_t a = draw(bits, frac);
        const int64_t n = drawInt();
        intPair(a, n);
    }

    for (size_t i = 0; i < nEdges; ++i)
        hSqrt.add(tinymind::SquareRootApproximation<Q>::sqrt(Q(static_cast<Raw>(edges[i]))).getValue());
    for (int i = 0; i < 1000; ++i)
        hSqrt.add(tinymind::SquareRootApproximation<Q>::sqrt(Q(static_cast<Raw>(draw(bits, frac)))).getValue());

    std::printf("%s pairs=%u add=0x%08X sub=0x%08X mul=0x%08X div=0x%08X rtz=0x%08X rn=0x%08X ints=%u mulint=0x%08X "
                "divint=0x%08X sqrt=0x%08X rails=%u\n",
                name, pairs, hAdd.h, hSub.h, hMul.h, hDiv.h, hRtz.h, hRn.h, intPairs, hMulInt.h, hDivInt.h, hSqrt.h,
                rails);
}

template<typename Q>
static void activationInput(const int64_t raw, Hash (&h)[4])
{
    typedef typename Q::FullWidthValueType Raw;
    const Q x(static_cast<Raw>(raw));
    const Q t = tinymind::TanhActivationPolicy<Q>::activationFunction(x);
    const Q s = tinymind::SigmoidActivationPolicy<Q>::activationFunction(x);
    h[0].add(t.getValue());
    h[1].add(tinymind::TanhActivationPolicy<Q>::activationFunctionDerivative(t).getValue());
    h[2].add(s.getValue());
    h[3].add(tinymind::SigmoidActivationPolicy<Q>::activationFunctionDerivative(s).getValue());
}

static void printActivations(const char* name, const unsigned inputs, const Hash (&h)[4])
{
    std::printf("%s inputs=%u tanh=0x%08X dtanh=0x%08X sigmoid=0x%08X dsigmoid=0x%08X\n", name, inputs, h[0].h, h[1].h,
                h[2].h, h[3].h);
}

int main()
{
    using tinymind::MinMaxSaturatePolicy;
    using tinymind::QValue;
    using tinymind::RoundUpPolicy;
    using tinymind::TruncatePolicy;

    sweepFormat<QValue<8, 8, true, TruncatePolicy, MinMaxSaturatePolicy> >("q8.8", 16, 8);
    sweepFormat<QValue<8, 8, true, RoundUpPolicy, MinMaxSaturatePolicy> >("q8.8r", 16, 8);
    sweepFormat<QValue<1, 15, true, TruncatePolicy, MinMaxSaturatePolicy> >("q1.15", 16, 15);
    sweepFormat<QValue<1, 15, true, RoundUpPolicy, MinMaxSaturatePolicy> >("q1.15r", 16, 15);
    sweepFormat<QValue<15, 1, true, TruncatePolicy, MinMaxSaturatePolicy> >("q15.1", 16, 1);
    sweepFormat<QValue<15, 1, true, RoundUpPolicy, MinMaxSaturatePolicy> >("q15.1r", 16, 1);
    sweepFormat<QValue<16, 16, true, TruncatePolicy, MinMaxSaturatePolicy> >("q16.16", 32, 16);
    sweepFormat<QValue<16, 16, true, RoundUpPolicy, MinMaxSaturatePolicy> >("q16.16r", 32, 16);
    sweepFormat<QValue<24, 8, true, TruncatePolicy, MinMaxSaturatePolicy> >("q24.8", 32, 8);
    sweepFormat<QValue<24, 8, true, RoundUpPolicy, MinMaxSaturatePolicy> >("q24.8r", 32, 8);
    sweepFormat<QValue<1, 31, true, TruncatePolicy, MinMaxSaturatePolicy> >("q1.31", 32, 31);
    sweepFormat<QValue<1, 31, true, RoundUpPolicy, MinMaxSaturatePolicy> >("q1.31r", 32, 31);
    sweepFormat<QValue<31, 1, true, TruncatePolicy, MinMaxSaturatePolicy> >("q31.1", 32, 1);
    sweepFormat<QValue<31, 1, true, RoundUpPolicy, MinMaxSaturatePolicy> >("q31.1r", 32, 1);

    typedef QValue<8, 8, true, TruncatePolicy, MinMaxSaturatePolicy> Sat8;
    typedef QValue<16, 16, true, TruncatePolicy, MinMaxSaturatePolicy> Sat16;
    {
        Hash h[4];
        unsigned n = 0;
        for (int64_t raw = -32768; raw <= 32767; ++raw, ++n)
            activationInput<Sat8>(raw, h);
        printActivations("activations q8.8", n, h);
    }
    {
        Hash h[4];
        unsigned n = 0;
        // The table's ends, knots and the values next to them, then random
        // inputs: half within [-8, 8), half anywhere.
        for (int64_t k = -7; k <= 7; ++k)
            for (int64_t d = -2; d <= 2; ++d, ++n)
                activationInput<Sat16>(k * 65536 + d, h);
        for (int64_t knot = -48; knot <= 48; ++knot, ++n)
            activationInput<Sat16>(knot * 8192 + 1, h);
        const int64_t rails[] = {INT32_MIN, INT32_MIN + 1, INT32_MAX, INT32_MAX - 1};
        for (size_t i = 0; i < 4; ++i, ++n)
            activationInput<Sat16>(rails[i], h);
        for (int i = 0; i < 200000; ++i, ++n)
        {
            const uint32_t word = next();
            const int64_t raw = (i & 1) ? static_cast<int64_t>(static_cast<int32_t>(word))
                                        : static_cast<int64_t>(word % (16u * 65536u)) - 8 * 65536;
            activationInput<Sat16>(raw, h);
        }
        printActivations("activations q16.16", n, h);
    }
    return 0;
}
