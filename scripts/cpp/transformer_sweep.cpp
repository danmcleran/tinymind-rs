// tinymind (C++)'s transformer building blocks:
//
// - qInvSqrtQ30 (cpp/qlayernorm.hpp) at its edges (0, 1, powers of two and
//   their neighbours, the top of the range) and on random inputs;
// - QLayerNorm1D<int8_t, int8_t, R, F> over eight shapes, random rows
//   (constant rows and rows at the int8 rails included), gammas over the
//   whole int16 range, betas, epsilons (negative ones, so the denominator
//   clamps at 0, and ones near 2^31), rows with one outlier (z-scores that
//   saturate the gamma product), multipliers, shifts, zero points and
//   output ranges (single-value and inverted ones included). Shifts of 1 or
//   more keep |rescaled| <= 2^30, so with |beta| < 2^29 the sum
//   rescaled + beta + zero point cannot overflow int32; a second
//   set has shifts down to -3 (the rescaled value saturates) with beta and the
//   zero point at 0; behind the "limit" line at the end, betas near the ends
//   of int32 and shifts down to -31, whose sum is held there (since tinymind
//   (C++) #433);
// - QEmbedding<int8_t, int8_t, V, E> over four shapes, with and without a
//   requantizer (random multiplier in [2^30, 2^31), shift -31..31), random
//   in-range token sequences of 0 to 12 tokens;
// - QPositionalEncoding1D<int8_t, int8_t, int8_t, S, E> over three shapes,
//   its QAdd built by buildQAddParams from random scales and zero points;
// - the host builders quantizeLayerNormGamma, quantizeLayerNormBeta,
//   buildQLayerNormOutputParams, quantizeLayerNormEpsilon (zero and negative
//   scales, which the Rust refuses, included) and sinusoidalPositionalTable (odd widths included),
//   floats printed as their bit patterns.
//
// Everything is drawn from one LCG; tests/transformer_sweep.rs draws the same
// values in the same order. tests/golden/transformer/stdout.txt is this
// program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "qlayernorm.hpp"
#include "qembedding.hpp"
#include "qpositional.hpp"
#include "include/qcalibration.hpp"

using namespace tinymind;

static uint32_t gState = 0x7A5F0C31u;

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

static uint32_t bits(const float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

// A positive scale in [0.00125, 0.25].
static float scale()
{
    return static_cast<float>(range(50, 10000)) / 40000.0f;
}

static void invSqrt()
{
    Hash h;
    uint32_t edges[64];
    std::size_t n = 0;
    edges[n++] = 0u;
    edges[n++] = 0xFFFFFFFFu;
    edges[n++] = 0xFFFFFFFEu;
    for (int k = 0; k < 32; k += 3)
    {
        const uint32_t p = 1u << k;
        edges[n++] = p;
        edges[n++] = p + 1u;
        if (p > 1u)
        {
            edges[n++] = p - 1u;
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        const uint32_t r = qInvSqrtQ30(edges[i]);
        std::printf("inv_sqrt x=%u r=%u\n", edges[i], r);
    }
    for (int i = 0; i < 4000; ++i)
    {
        // Small values often: that is where the saturation and the rounding live.
        const uint32_t x = (draw(2) == 0) ? draw(4096) : nextU32();
        h.add(x);
        h.add(qInvSqrtQ30(x));
    }
    std::printf("inv_sqrt random hash=%016llx\n", static_cast<unsigned long long>(h.h));
}

template<std::size_t R, std::size_t F>
static void layerNorm(const int cases, const bool saturating)
{
    static int8_t in[R][F];
    static int8_t out[R][F];
    static int16_t gamma[F];
    static int32_t beta[F];
    for (int c = 0; c < cases; ++c)
    {
        QLayerNorm1D<int8_t, int8_t, R, F> ln;
        for (std::size_t i = 0; i < F; ++i)
        {
            gamma[i] = static_cast<int16_t>(range(-32768, 32767));
            if (gLimit && draw(4) != 0)
            {
                beta[i] = nearEnd(24);
            }
            else if (saturating)
            {
                beta[i] = 0;
            }
            else
            {
                beta[i] = (draw(4) == 0) ? range(-(1 << 29) + 1, (1 << 29) - 1) : range(-100, 100);
            }
        }
        ln.gamma = gamma;
        ln.beta = beta;
        switch (draw(4))
        {
            case 0: ln.epsilon_q = range(-50, 0); break;
            case 1: ln.epsilon_q = range(1, 8); break;
            case 2: ln.epsilon_q = range(1, 100000); break;
            default: ln.epsilon_q = range(0x7FFF0000, 0x7FFFFFFF); break;
        }
        ln.output_multiplier = range(1 << 30, 0x7FFFFFFF);
        if (gLimit)
        {
            ln.output_shift = range(-31, 12);
        }
        else if (saturating)
        {
            ln.output_shift = range(-3, 0);
        }
        else
        {
            // Mostly the shifts a calibrated layer gets (outputs spread over
            // the int8 range), sometimes anything from 1 to 31.
            ln.output_shift = (draw(4) == 0) ? range(1, 31) : range(20, 26);
        }
        ln.output_zero_point = saturating ? 0 : static_cast<int8_t>(range(-128, 127));
        switch (draw(8))
        {
            case 0: ln.qmin = static_cast<int8_t>(range(-128, 127)); ln.qmax = ln.qmin; break;
            case 1: ln.qmin = static_cast<int8_t>(range(-10, 127)); ln.qmax = static_cast<int8_t>(range(-128, 10)); break;
            case 2:
            case 3: ln.qmin = static_cast<int8_t>(range(-128, 0)); ln.qmax = static_cast<int8_t>(range(0, 127)); break;
            default: ln.qmin = -128; ln.qmax = 127; break;
        }
        for (std::size_t r = 0; r < R; ++r)
        {
            const uint32_t kind = draw(6);
            const int8_t constant = static_cast<int8_t>(range(-128, 127));
            // One outlier in an otherwise constant row: a z-score up to
            // sqrt(F - 1), which saturates the gamma product.
            const std::size_t at = draw(F);
            const int8_t far = static_cast<int8_t>(range(-128, 127));
            for (std::size_t i = 0; i < F; ++i)
            {
                switch (kind)
                {
                    case 0: in[r][i] = constant; break;
                    case 5: in[r][i] = (i == at) ? far : constant; break;
                    case 1: in[r][i] = (draw(2) == 0) ? -128 : 127; break;
                    case 2: in[r][i] = static_cast<int8_t>(constant + range(-2, 2) / 2); break;
                    default: in[r][i] = static_cast<int8_t>(range(-128, 127)); break;
                }
            }
        }
        ln.forward(&in[0][0], &out[0][0]);
        Hash h;
        int clamped = 0;
        for (std::size_t r = 0; r < R; ++r)
        {
            for (std::size_t i = 0; i < F; ++i)
            {
                h.add(static_cast<uint32_t>(static_cast<int32_t>(out[r][i])));
                clamped += (out[r][i] == ln.qmin || out[r][i] == ln.qmax) ? 1 : 0;
            }
        }
        std::printf("layernorm r=%zu f=%zu%s case=%d eps=%d m=%d s=%d zp=%d range=%d..%d out=%d clamped=%d hash=%016llx\n",
                    R, F, saturating ? " saturating" : "", c, ln.epsilon_q, ln.output_multiplier,
                    ln.output_shift, ln.output_zero_point, ln.qmin, ln.qmax,
                    out[0][0], clamped, static_cast<unsigned long long>(h.h));
    }
}

template<std::size_t V, std::size_t E>
static void embedding(const int cases)
{
    static int8_t table[V * E];
    static int8_t out[12 * E];
    for (int c = 0; c < cases; ++c)
    {
        for (std::size_t v = 0; v < V; ++v)
        {
            for (std::size_t e = 0; e < E; ++e)
            {
                table[v * E + e] = static_cast<int8_t>(range(-128, 127));
            }
        }
        Requantizer<int32_t, int8_t> rq;
        rq.multiplier = range(1 << 30, 0x7FFFFFFF);
        rq.shift = range(-31, 31);
        rq.zero_point = static_cast<int8_t>(range(-128, 127));
        rq.qmin = static_cast<int8_t>(range(-128, 0));
        rq.qmax = static_cast<int8_t>(range(0, 127));
        const bool requantize = draw(2) == 0;
        QEmbedding<int8_t, int8_t, V, E> emb;
        emb.table = table;
        emb.requantizer = requantize ? &rq : nullptr;
        int32_t tokens[12];
        const std::size_t len = draw(13);
        for (std::size_t t = 0; t < len; ++t)
        {
            tokens[t] = static_cast<int32_t>(draw(V));
        }
        std::memset(out, 0, sizeof out);
        emb.forward(tokens, len, out);
        Hash h;
        for (std::size_t t = 0; t < 12; ++t)
        {
            for (std::size_t e = 0; e < E; ++e)
            {
                h.add(static_cast<uint32_t>(static_cast<int32_t>(out[t * E + e])));
            }
        }
        std::printf("embedding v=%zu e=%zu case=%d rq=%d len=%zu hash=%016llx\n",
                    V, E, c, requantize ? 1 : 0, len, static_cast<unsigned long long>(h.h));
    }
}

template<std::size_t S, std::size_t E>
static void positional(const int cases)
{
    static int8_t table[S][E];
    static int8_t in[S][E];
    static int8_t out[S][E];
    for (int c = 0; c < cases; ++c)
    {
        const float sa = scale();
        const float sb = scale();
        const float so = scale();
        const int32_t za = range(-128, 127);
        const int32_t zb = range(-128, 127);
        const int32_t zo = range(-128, 127);
        const int32_t qmin = range(-128, 0);
        const int32_t qmax = range(0, 127);
        const QAddParams p = buildQAddParams(sa, sb, so);
        QPositionalEncoding1D<int8_t, int8_t, int8_t, S, E> pe;
        pe.table = &table[0][0];
        pe.adder.input_a_zero_point = static_cast<int8_t>(za);
        pe.adder.input_b_zero_point = static_cast<int8_t>(zb);
        pe.adder.left_shift = p.left_shift;
        pe.adder.input_a_multiplier = p.input_a_multiplier;
        pe.adder.input_a_shift = p.input_a_shift;
        pe.adder.input_b_multiplier = p.input_b_multiplier;
        pe.adder.input_b_shift = p.input_b_shift;
        pe.adder.output_requantizer.multiplier = p.output_multiplier;
        pe.adder.output_requantizer.shift = p.output_shift;
        pe.adder.output_requantizer.zero_point = static_cast<int8_t>(zo);
        pe.adder.output_requantizer.qmin = static_cast<int8_t>(qmin);
        pe.adder.output_requantizer.qmax = static_cast<int8_t>(qmax);
        for (std::size_t s = 0; s < S; ++s)
        {
            for (std::size_t e = 0; e < E; ++e)
            {
                table[s][e] = static_cast<int8_t>(range(-128, 127));
                in[s][e] = static_cast<int8_t>(range(-128, 127));
            }
        }
        pe.forward(&in[0][0], &out[0][0]);
        Hash h;
        for (std::size_t s = 0; s < S; ++s)
        {
            for (std::size_t e = 0; e < E; ++e)
            {
                h.add(static_cast<uint32_t>(static_cast<int32_t>(out[s][e])));
            }
        }
        std::printf("positional s=%zu e=%zu case=%d a=%d/%d b=%d/%d out=%d/%d hash=%016llx\n",
                    S, E, c, p.input_a_multiplier, p.input_a_shift, p.input_b_multiplier,
                    p.input_b_shift, p.output_multiplier, p.output_shift,
                    static_cast<unsigned long long>(h.h));
    }
}

static void builders()
{
    for (int c = 0; c < 40; ++c)
    {
        float g[4];
        float b[4];
        for (int i = 0; i < 4; ++i)
        {
            // Past +-2 too, so the gamma saturation is reached.
            g[i] = static_cast<float>(range(-300000, 300000)) / 100000.0f;
            b[i] = static_cast<float>(range(-200000, 200000)) / 1000.0f;
        }
        int16_t gq[4];
        int32_t bq[4];
        const float so = scale();
        quantizeLayerNormGamma(g, 4, gq);
        quantizeLayerNormBeta(b, 4, so, bq);
        int32_t m = 0;
        int32_t s = 0;
        buildQLayerNormOutputParams(so, m, s);
        float eps;
        float si;
        switch (draw(4))
        {
            case 0: eps = 1e-5f; si = scale(); break;
            case 1: eps = static_cast<float>(range(0, 1000)) / 1000.0f; si = scale(); break;
            case 2: eps = 1e-5f; si = 0.0f; break;
            default: eps = 0.5f; si = -scale(); break;
        }
        const int32_t e = quantizeLayerNormEpsilon(eps, si);
        std::printf("builders case=%d gamma=%d,%d,%d,%d beta=%d,%d,%d,%d out=%d/%d eps=",
                    c, gq[0], gq[1], gq[2], gq[3], bq[0], bq[1], bq[2], bq[3], m, s);
        if (isUsableScale(si))
        {
            std::printf("%d\n", e);
        }
        else
        {
            std::printf("refused\n"); // by the Rust, as a scale
        }
    }
    const std::size_t shapes[][2] = {{1, 1}, {4, 8}, {16, 64}, {7, 5}, {50, 3}, {128, 32}};
    static float table[128 * 64];
    for (const auto& shape : shapes)
    {
        const std::size_t n = shape[0] * shape[1];
        sinusoidalPositionalTable(shape[0], shape[1], table);
        Hash h;
        for (std::size_t i = 0; i < n; ++i)
        {
            h.add(bits(table[i]));
        }
        std::printf("sinusoidal seq=%zu dim=%zu last=%08x hash=%016llx\n", shape[0], shape[1],
                    bits(table[n - 1]), static_cast<unsigned long long>(h.h));
    }
}

int main()
{
    invSqrt();
    layerNorm<1, 1>(8, false);
    layerNorm<1, 2>(12, false);
    layerNorm<2, 3>(16, false);
    layerNorm<3, 8>(20, false);
    layerNorm<4, 16>(20, false);
    layerNorm<2, 32>(16, false);
    layerNorm<1, 64>(12, false);
    layerNorm<5, 7>(16, false);
    layerNorm<2, 8>(10, true);
    layerNorm<1, 33>(6, true);
    embedding<5, 4>(8);
    embedding<16, 8>(8);
    embedding<3, 1>(6);
    embedding<1, 3>(4);
    positional<4, 8>(8);
    positional<1, 1>(4);
    positional<6, 3>(6);
    builders();

    // Sums past the ends of int32.
    gLimit = true;
    std::printf("limit\n");
    layerNorm<1, 1>(6, false);
    layerNorm<3, 8>(16, false);
    layerNorm<2, 32>(10, false);
    return 0;
}
