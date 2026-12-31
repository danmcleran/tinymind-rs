// tinymind (C++)'s int8 self-attention layers:
//
// - QAttention1D (linear, ReLU kernel), QAttentionSoftmax1D,
//   QCausalAttention1D with its QLinearKVState, QCausalAttentionSoftmax1D
//   with its QSoftmaxKVCache, and QMultiHeadLinearAttention1D, each over
//   five or six shapes and three trials: calibrated requantizers (scaled so
//   the outputs spread over the int8 range) with biases, the same without
//   biases, and a "wild" trial with random multipliers, shifts 1..24 and
//   random output ranges (inverted ones included). The softmax layers'
//   exp tables come from buildQSoftmaxExpLUT, except in the wild trial
//   (random entries, a quarter of them 0, or all 0),
//   whose scores span the full int8 range so both ends of the table are
//   read, and a fourth trial with an all-zero table (a row's sum is 0, so
//   every weight is the attention zero point, drawn at random) and a fifth
//   that is wild with the full attention range. Every output and every
//   scratch buffer is hashed.
// - The causal layers run forward from a state or cache full of garbage
//   (forward must reset it), then step from a reset state over the same
//   rows (must agree: agree=1), then keep stepping past the sequence; the
//   softmax cache starts with stale rows appended and runs past MaxSeq,
//   where append stops.
// - The builders buildQSoftmaxExpLUT and qAttentionInvSqrt.
// - Cross-attention (QCrossAttention1D, QCrossAttentionSoftmax1D), after the
//   builders so the lines above keep their draws: the self-attention
//   trials over a decoder sequence and a separate encoder memory (each with
//   its own input zero point), then one more decoder row queried against
//   the prefilled memory; the softmax form prefills a cache holding stale
//   rows and queries that extra row against only its first `part` rows (0
//   included).
//
// - Last, and without a draw, a causal linear layer decoding 40,000 tokens
//   with the projections at their ends, up and down: the running K^T V sum
//   reaches the end of int32 after 33,025 and is held there (tinymind #403).
//
// Every other accumulator stays far inside int32 (|x - zp| <= 255, at most 16
// terms per sum, biases within 2^15), except behind the "limit" line at the end:
// most projection biases there lie near an end of int32, and a sum past it is
// held (since tinymind (C++) #433).
//
// Everything is drawn from one LCG; tests/attention_sweep.rs draws the same
// values in the same order. tests/golden/attention/stdout.txt is this
// program's output.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "qattention1d.hpp"
#include "qattention_softmax.hpp"
#include "qcausalattention1d.hpp"
#include "qcausalattention_softmax.hpp"
#include "qcrossattention.hpp"
#include "qkvcache.hpp"
#include "qmha.hpp"
#include "include/qcalibration.hpp"

using namespace tinymind;

typedef Requantizer<int32_t, int8_t> Rq;

static uint32_t gState = 0xA77E0001u;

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

static int8_t i8(const int32_t lo, const int32_t hi)
{
    return static_cast<int8_t>(range(lo, hi));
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
    void bytes(const int8_t* p, const std::size_t n)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            add(static_cast<uint32_t>(static_cast<int32_t>(p[i])));
        }
    }
    void words(const int32_t* p, const std::size_t n)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            add(static_cast<uint32_t>(p[i]));
        }
    }
};

// A requantizer for accumulators of typical magnitude `expected`: a ratio
// that maps it to about +-48, jittered by 0.5x..2x. The wild form draws
// its multiplier, shift and range at random instead.
static Rq requantizer(const double expected, const int32_t zp, const int32_t qmin,
                      const int32_t qmax, const bool wild)
{
    Rq r;
    if (wild)
    {
        r.multiplier = range(1 << 30, 0x7FFFFFFF);
        r.shift = range(1, 24);
        r.zero_point = range(-128, 127);
        r.qmin = range(-128, 127);
        r.qmax = range(-128, 127);
        return r;
    }
    const double jitter = static_cast<double>(range(50, 200)) / 100.0;
    int32_t m = 0;
    int32_t s = 0;
    quantizeMultiplier(48.0 / expected * jitter, m, s);
    r.multiplier = m;
    r.shift = s;
    r.zero_point = zp;
    r.qmin = qmin;
    r.qmax = qmax;
    return r;
}

static void printRq(const char* name, const Rq& r)
{
    std::printf(" %s=%d/%d/%d/%d/%d", name, r.multiplier, r.shift, r.zero_point,
                r.qmin, r.qmax);
}

// Weights, biases and zero points shared by every layer type.
template<std::size_t E, std::size_t P>
struct Common
{
    int8_t weights[3 * E * P];
    int32_t biases[3 * P];
    int8_t in_zp;
    int8_t q_zp;
    int8_t k_zp;
    int8_t v_zp;

    void draw_all()
    {
        for (std::size_t i = 0; i < 3 * E * P; ++i)
        {
            weights[i] = i8(-128, 127);
        }
        for (std::size_t i = 0; i < 3 * P; ++i)
        {
            biases[i] = (gLimit && draw(4) != 0) ? nearEnd(20) : range(-20000, 20000);
        }
        in_zp = i8(-128, 127);
        q_zp = i8(-30, 30);
        k_zp = i8(-30, 30);
        v_zp = i8(-30, 30);
    }
};

static double projAcc(const std::size_t e)
{
    return 5500.0 * std::sqrt(static_cast<double>(e));
}

static double prodAcc(const std::size_t n)
{
    return 2300.0 * std::sqrt(static_cast<double>(n));
}

// An exp table: built from a score scale, all 0 for the zero-table trial,
// or for the wild trials random entries (a quarter 0) or, one time in
// four, all 0. Never negative: a real table is exp(), and the C++ shifts
// each entry left (undefined for a negative one in C++17).
static void expLut(int32_t* lut, const bool wild, const bool zeroTable)
{
    if (zeroTable)
    {
        std::memset(lut, 0, kQSoftmaxExpLUTSize * sizeof(int32_t));
        return;
    }
    if (!wild)
    {
        const float score_scale = static_cast<float>(range(1, 200)) / 400.0f;
        buildQSoftmaxExpLUT(score_scale, lut);
        return;
    }
    const bool zero = draw(4) == 0;
    for (std::size_t i = 0; i < kQSoftmaxExpLUTSize; ++i)
    {
        if (zero)
        {
            lut[i] = 0;
        }
        else if (draw(4) == 0)
        {
            lut[i] = 0;
        }
        else
        {
            lut[i] = range(1, 1 << 30);
        }
    }
}

// Outputs on the int8 rails (a spread check: most should be inside).
static int rails(const int8_t* p, const std::size_t n)
{
    int r = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        r += (p[i] == -128 || p[i] == 127) ? 1 : 0;
    }
    return r;
}

static void fillInput(int8_t* x, const std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        x[i] = i8(-128, 127);
    }
}

template<std::size_t S, std::size_t E, std::size_t P>
static void linear()
{
    for (int trial = 0; trial < 3; ++trial)
    {
        const bool wild = trial == 2;
        Common<E, P> c;
        c.draw_all();
        QAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, S, E, P> a;
        a.weights = c.weights;
        a.biases = (trial == 1) ? static_cast<const int32_t*>(nullptr) : c.biases;
        a.input_zero_point = c.in_zp;
        a.q_zero_point = c.q_zp;
        a.k_zero_point = c.k_zp;
        a.v_zero_point = c.v_zp;
        a.kv_zero_point = i8(-30, 30);
        a.q_requantizer = requantizer(projAcc(E), c.q_zp, c.q_zp, 127, wild);
        a.q_zero_point = a.q_requantizer.zero_point;
        a.k_requantizer = requantizer(projAcc(E), c.k_zp, c.k_zp, 127, wild);
        a.k_zero_point = a.k_requantizer.zero_point;
        a.v_requantizer = requantizer(projAcc(E), c.v_zp, -128, 127, wild);
        a.v_zero_point = a.v_requantizer.zero_point;
        a.kv_requantizer = requantizer(prodAcc(S), a.kv_zero_point, -128, 127, wild);
        a.kv_zero_point = a.kv_requantizer.zero_point;
        a.output_requantizer = requantizer(prodAcc(P), i8(-30, 30), -128, 127, wild);
        int8_t input[S * E];
        fillInput(input, S * E);
        int8_t q[S * P] = {}, k[S * P] = {}, v[S * P] = {}, kv[P * P] = {}, out[S * P] = {};
        a.forward(input, q, k, v, kv, out);
        Hash h, hs;
        h.bytes(out, S * P);
        hs.bytes(q, S * P);
        hs.bytes(k, S * P);
        hs.bytes(v, S * P);
        hs.bytes(kv, P * P);
        std::printf("linear s=%zu e=%zu p=%zu trial=%d", S, E, P, trial);
        printRq("out_rq", a.output_requantizer);
        std::printf(" out0=%d rails=%d hash=%016llx scratch=%016llx\n", out[0], rails(out, S * P),
                    static_cast<unsigned long long>(h.h),
                    static_cast<unsigned long long>(hs.h));
    }
}

template<std::size_t S, std::size_t E, std::size_t P>
static void softmax()
{
    for (int trial = 0; trial < 5; ++trial)
    {
        // Trial 4 is wild with the full attention range, so a change in
        // the weights is not clamped away.
        const bool wild = trial == 2 || trial == 4;
        const bool zeroTable = trial == 3;
        Common<E, P> c;
        c.draw_all();
        int32_t lut[kQSoftmaxExpLUTSize];
        QAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, int8_t, S, E, P> a;
        a.weights = c.weights;
        a.biases = (trial == 1) ? static_cast<const int32_t*>(nullptr) : c.biases;
        a.input_zero_point = c.in_zp;
        a.q_zero_point = c.q_zp;
        a.k_zero_point = c.k_zp;
        a.v_zero_point = c.v_zp;
        a.attn_zero_point = (wild || zeroTable) ? i8(-128, 127) : static_cast<int8_t>(-128);
        a.q_requantizer = requantizer(projAcc(E), c.q_zp, -128, 127, wild);
        a.q_zero_point = a.q_requantizer.zero_point;
        a.k_requantizer = requantizer(projAcc(E), c.k_zp, -128, 127, wild);
        a.k_zero_point = a.k_requantizer.zero_point;
        a.v_requantizer = requantizer(projAcc(E), c.v_zp, -128, 127, wild);
        a.v_zero_point = a.v_requantizer.zero_point;
        a.score_requantizer = requantizer(prodAcc(P), i8(-30, 30), -128, 127, wild);
        // Full ranges, so wild scores reach both rails (a lookup 255 apart).
        a.q_requantizer.qmin = -128;
        a.q_requantizer.qmax = 127;
        a.k_requantizer.qmin = -128;
        a.k_requantizer.qmax = 127;
        a.score_requantizer.qmin = -128;
        a.score_requantizer.qmax = 127;
        expLut(lut, wild, zeroTable);
        a.softmax_exp_lut = lut;
        a.attn_qmin = (trial == 2) ? i8(-128, 127) : static_cast<int8_t>(-128);
        a.attn_qmax = (trial == 2) ? i8(-128, 127) : static_cast<int8_t>(127);
        a.output_requantizer = requantizer(12000.0, i8(-30, 30), -128, 127, wild);
        int8_t input[S * E];
        fillInput(input, S * E);
        int8_t q[S * P] = {}, k[S * P] = {}, v[S * P] = {};
        int8_t score[S * S] = {}, attn[S * S] = {}, out[S * P] = {};
        a.forward(input, q, k, v, score, attn, out);
        Hash h, hs, ha;
        h.bytes(out, S * P);
        hs.bytes(q, S * P);
        hs.bytes(k, S * P);
        hs.bytes(v, S * P);
        hs.bytes(score, S * S);
        ha.bytes(attn, S * S);
        Hash hl;
        hl.words(lut, kQSoftmaxExpLUTSize);
        std::printf("softmax s=%zu e=%zu p=%zu trial=%d lut=%016llx attn0=%d out0=%d"
                    " rails=%d hash=%016llx attn=%016llx scratch=%016llx\n",
                    S, E, P, trial, static_cast<unsigned long long>(hl.h), attn[0], out[0],
                    rails(out, S * P),
                    static_cast<unsigned long long>(h.h),
                    static_cast<unsigned long long>(ha.h),
                    static_cast<unsigned long long>(hs.h));
    }
}

template<std::size_t S, std::size_t E, std::size_t P>
static void causalLinear()
{
    typedef QCausalAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, S, E, P> Att;
    const std::size_t EXTRA = 4;
    for (int trial = 0; trial < 3; ++trial)
    {
        const bool wild = trial == 2;
        Common<E, P> c;
        c.draw_all();
        Att a;
        a.weights = c.weights;
        a.biases = (trial == 1) ? static_cast<const int32_t*>(nullptr) : c.biases;
        a.input_zero_point = c.in_zp;
        a.q_zero_point = c.q_zp;
        a.k_zero_point = c.k_zp;
        a.v_zero_point = c.v_zp;
        a.kv_zero_point = i8(-30, 30);
        a.q_requantizer = requantizer(projAcc(E), c.q_zp, c.q_zp, 127, wild);
        a.q_zero_point = a.q_requantizer.zero_point;
        a.k_requantizer = requantizer(projAcc(E), c.k_zp, c.k_zp, 127, wild);
        a.k_zero_point = a.k_requantizer.zero_point;
        a.v_requantizer = requantizer(projAcc(E), c.v_zp, -128, 127, wild);
        a.v_zero_point = a.v_requantizer.zero_point;
        a.kv_requantizer = requantizer(prodAcc(S), a.kv_zero_point, -128, 127, wild);
        a.kv_zero_point = a.kv_requantizer.zero_point;
        a.output_requantizer = requantizer(prodAcc(P), i8(-30, 30), -128, 127, wild);
        int8_t input[(S + EXTRA) * E];
        fillInput(input, (S + EXTRA) * E);
        typename Att::KVState state;
        for (std::size_t i = 0; i < P * P; ++i)
        {
            state.kv[i] = range(-1000000, 1000000);
        }
        int8_t q[S * P] = {}, k[S * P] = {}, v[S * P] = {}, kv[P * P] = {}, out[S * P] = {};
        a.forward(input, state, q, k, v, kv, out);
        Hash h, hs, hst;
        h.bytes(out, S * P);
        hs.bytes(q, S * P);
        hs.bytes(k, S * P);
        hs.bytes(v, S * P);
        hs.bytes(kv, P * P);
        hst.words(state.kv, P * P);

        typename Att::KVState s2;
        s2.reset();
        int8_t q1[P] = {}, k1[P] = {}, v1[P] = {}, kv1[P * P] = {}, o1[P] = {};
        bool agree = true;
        Hash hx;
        for (std::size_t t = 0; t < S + EXTRA; ++t)
        {
            a.step(input + t * E, s2, q1, k1, v1, kv1, o1);
            if (t < S)
            {
                agree = agree && std::memcmp(o1, out + t * P, P) == 0;
            }
            else
            {
                hx.bytes(o1, P);
            }
        }
        hx.words(s2.kv, P * P);
        hx.bytes(kv1, P * P);
        std::printf("causal s=%zu e=%zu p=%zu trial=%d out0=%d rails=%d hash=%016llx scratch=%016llx"
                    " state=%016llx agree=%d extra=%016llx\n",
                    S, E, P, trial, out[0], rails(out, S * P), static_cast<unsigned long long>(h.h),
                    static_cast<unsigned long long>(hs.h),
                    static_cast<unsigned long long>(hst.h), agree ? 1 : 0,
                    static_cast<unsigned long long>(hx.h));
    }
}

template<std::size_t S, std::size_t E, std::size_t P, std::size_t MAX>
static void causalSoftmax()
{
    typedef QCausalAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, int8_t,
                                      S, E, P, MAX> Att;
    const std::size_t EXTRA = MAX - S + 2;
    for (int trial = 0; trial < 5; ++trial)
    {
        // Trial 4 is wild with the full attention range, so a change in
        // the weights is not clamped away.
        const bool wild = trial == 2 || trial == 4;
        const bool zeroTable = trial == 3;
        Common<E, P> c;
        c.draw_all();
        int32_t lut[kQSoftmaxExpLUTSize];
        Att a;
        a.weights = c.weights;
        a.biases = (trial == 1) ? static_cast<const int32_t*>(nullptr) : c.biases;
        a.input_zero_point = c.in_zp;
        a.q_zero_point = c.q_zp;
        a.k_zero_point = c.k_zp;
        a.v_zero_point = c.v_zp;
        a.attn_zero_point = (wild || zeroTable) ? i8(-128, 127) : static_cast<int8_t>(-128);
        a.q_requantizer = requantizer(projAcc(E), c.q_zp, -128, 127, wild);
        a.q_zero_point = a.q_requantizer.zero_point;
        a.k_requantizer = requantizer(projAcc(E), c.k_zp, -128, 127, wild);
        a.k_zero_point = a.k_requantizer.zero_point;
        a.v_requantizer = requantizer(projAcc(E), c.v_zp, -128, 127, wild);
        a.v_zero_point = a.v_requantizer.zero_point;
        a.score_requantizer = requantizer(prodAcc(P), i8(-30, 30), -128, 127, wild);
        // Full ranges, so wild scores reach both rails (a lookup 255 apart).
        a.q_requantizer.qmin = -128;
        a.q_requantizer.qmax = 127;
        a.k_requantizer.qmin = -128;
        a.k_requantizer.qmax = 127;
        a.score_requantizer.qmin = -128;
        a.score_requantizer.qmax = 127;
        expLut(lut, wild, zeroTable);
        a.softmax_exp_lut = lut;
        a.attn_qmin = (trial == 2) ? i8(-128, 127) : static_cast<int8_t>(-128);
        a.attn_qmax = (trial == 2) ? i8(-128, 127) : static_cast<int8_t>(127);
        a.output_requantizer = requantizer(12000.0, i8(-30, 30), -128, 127, wild);
        int8_t input[(S + EXTRA) * E];
        fillInput(input, (S + EXTRA) * E);
        // A cache left over from another sequence: random rows appended.
        typename Att::KVCache cache;
        std::memset(cache.k, 0, sizeof cache.k);
        std::memset(cache.v, 0, sizeof cache.v);
        cache.reset();
        const int32_t stale = range(0, static_cast<int32_t>(MAX));
        for (int32_t i = 0; i < stale; ++i)
        {
            int8_t kr[P], vr[P];
            fillInput(kr, P);
            fillInput(vr, P);
            cache.append(kr, vr);
        }
        int8_t q[S * P] = {}, k[S * P] = {}, v[S * P] = {};
        int8_t score[MAX] = {}, attn[MAX] = {}, out[S * P] = {};
        a.forward(input, cache, q, k, v, score, attn, out);
        Hash h, hs, hc;
        h.bytes(out, S * P);
        hs.bytes(q, S * P);
        hs.bytes(k, S * P);
        hs.bytes(v, S * P);
        hs.bytes(score, MAX);
        hs.bytes(attn, MAX);
        hc.bytes(cache.k, MAX * P);
        hc.bytes(cache.v, MAX * P);
        const std::size_t len = cache.length;

        typename Att::KVCache c2;
        std::memset(c2.k, 0, sizeof c2.k);
        std::memset(c2.v, 0, sizeof c2.v);
        c2.reset();
        int8_t q1[P] = {}, k1[P] = {}, v1[P] = {}, s1[MAX] = {}, a1[MAX] = {}, o1[P] = {};
        bool agree = true;
        Hash hx;
        for (std::size_t t = 0; t < S + EXTRA; ++t)
        {
            a.step(input + t * E, c2, q1, k1, v1, s1, a1, o1);
            if (t < S)
            {
                agree = agree && std::memcmp(o1, out + t * P, P) == 0;
            }
            else
            {
                hx.bytes(o1, P);
            }
        }
        hx.bytes(c2.k, MAX * P);
        hx.bytes(c2.v, MAX * P);
        hx.bytes(s1, MAX);
        hx.bytes(a1, MAX);
        const std::size_t full = c2.append(k1, v1);
        std::printf("causal_softmax s=%zu e=%zu p=%zu max=%zu trial=%d out0=%d rails=%d hash=%016llx"
                    " scratch=%016llx cache=%016llx len=%zu agree=%d extra=%016llx"
                    " len2=%zu full=%zu\n",
                    S, E, P, MAX, trial, out[0], rails(out, S * P),
                    static_cast<unsigned long long>(h.h),
                    static_cast<unsigned long long>(hs.h),
                    static_cast<unsigned long long>(hc.h), len, agree ? 1 : 0,
                    static_cast<unsigned long long>(hx.h), c2.length, full);
    }
}

template<std::size_t S, std::size_t E, std::size_t D, std::size_t H>
static void mha()
{
    typedef QMultiHeadLinearAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t,
                                        S, E, D, H> Mha;
    for (int trial = 0; trial < 3; ++trial)
    {
        const bool wild = trial == 2;
        Common<E, D> c[H];
        Mha m;
        for (std::size_t hd = 0; hd < H; ++hd)
        {
            c[hd].draw_all();
            auto& a = m.heads[hd];
            a.weights = c[hd].weights;
            a.biases = (trial == 1) ? static_cast<const int32_t*>(nullptr) : c[hd].biases;
            a.input_zero_point = c[hd].in_zp;
            a.q_zero_point = c[hd].q_zp;
            a.k_zero_point = c[hd].k_zp;
            a.v_zero_point = c[hd].v_zp;
            a.kv_zero_point = i8(-30, 30);
            a.q_requantizer = requantizer(projAcc(E), c[hd].q_zp, c[hd].q_zp, 127, wild);
            a.q_zero_point = a.q_requantizer.zero_point;
            a.k_requantizer = requantizer(projAcc(E), c[hd].k_zp, c[hd].k_zp, 127, wild);
            a.k_zero_point = a.k_requantizer.zero_point;
            a.v_requantizer = requantizer(projAcc(E), c[hd].v_zp, -128, 127, wild);
            a.v_zero_point = a.v_requantizer.zero_point;
            a.kv_requantizer = requantizer(prodAcc(S), a.kv_zero_point, -128, 127, wild);
            a.kv_zero_point = a.kv_requantizer.zero_point;
            a.output_requantizer = requantizer(prodAcc(D), i8(-30, 30), -128, 127, wild);
        }
        int8_t input[S * E];
        fillInput(input, S * E);
        int8_t q[S * D] = {}, k[S * D] = {}, v[S * D] = {}, kv[D * D] = {};
        int8_t head_out[S * D] = {}, out[S * D * H] = {};
        m.forward(input, q, k, v, kv, head_out, out);
        Hash h, hs;
        h.bytes(out, S * D * H);
        hs.bytes(q, S * D);
        hs.bytes(k, S * D);
        hs.bytes(v, S * D);
        hs.bytes(kv, D * D);
        hs.bytes(head_out, S * D);
        std::printf("mha s=%zu e=%zu d=%zu h=%zu trial=%d out0=%d rails=%d hash=%016llx scratch=%016llx\n",
                    S, E, D, H, trial, out[0], rails(out, S * D * H), static_cast<unsigned long long>(h.h),
                    static_cast<unsigned long long>(hs.h));
    }
}

static void builders()
{
    for (int c = 0; c < 40; ++c)
    {
        float scale;
        switch (draw(4))
        {
            case 0: scale = static_cast<float>(range(1, 1000)) / 100000.0f; break;
            case 1: scale = static_cast<float>(range(1, 1000)) / 1000.0f; break;
            case 2: scale = static_cast<float>(range(1, 100)) / 10.0f; break;
            default: scale = 0.0f; break;
        }
        int32_t lut[kQSoftmaxExpLUTSize];
        if (!buildQSoftmaxExpLUT(scale, lut))
        {
            std::printf("exp_lut case=%d refused\n", c);
            continue;
        }
        Hash h;
        h.words(lut, kQSoftmaxExpLUTSize);
        std::printf("exp_lut case=%d first=%d mid=%d last=%d hash=%016llx\n", c, lut[0],
                    lut[128], lut[255], static_cast<unsigned long long>(h.h));
    }
    Hash h;
    for (std::size_t n = 1; n <= 300; ++n)
    {
        const double r = qAttentionInvSqrt(n);
        uint64_t u;
        std::memcpy(&u, &r, sizeof u);
        h.add(static_cast<uint32_t>(u));
        h.add(static_cast<uint32_t>(u >> 32));
    }
    std::printf("inv_sqrt hash=%016llx\n", static_cast<unsigned long long>(h.h));
}

template<std::size_t DEC, std::size_t ENC, std::size_t E, std::size_t P>
static void crossLinear()
{
    typedef QCrossAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, DEC, ENC, E, P>
        Att;
    for (int trial = 0; trial < 3; ++trial)
    {
        const bool wild = trial == 2;
        Common<E, P> c;
        c.draw_all();
        Att a;
        a.weights = c.weights;
        a.biases = (trial == 1) ? static_cast<const int32_t*>(nullptr) : c.biases;
        a.q_input_zero_point = c.in_zp;
        a.kv_input_zero_point = i8(-128, 127);
        a.q_zero_point = c.q_zp;
        a.k_zero_point = c.k_zp;
        a.v_zero_point = c.v_zp;
        a.kv_zero_point = i8(-30, 30);
        a.q_requantizer = requantizer(projAcc(E), c.q_zp, c.q_zp, 127, wild);
        a.q_zero_point = a.q_requantizer.zero_point;
        a.k_requantizer = requantizer(projAcc(E), c.k_zp, c.k_zp, 127, wild);
        a.k_zero_point = a.k_requantizer.zero_point;
        a.v_requantizer = requantizer(projAcc(E), c.v_zp, -128, 127, wild);
        a.v_zero_point = a.v_requantizer.zero_point;
        a.kv_requantizer = requantizer(prodAcc(ENC), a.kv_zero_point, -128, 127, wild);
        a.kv_zero_point = a.kv_requantizer.zero_point;
        a.output_requantizer = requantizer(prodAcc(P), i8(-30, 30), -128, 127, wild);
        int8_t dec[(DEC + 1) * E];
        int8_t memory[ENC * E];
        fillInput(dec, (DEC + 1) * E);
        fillInput(memory, ENC * E);
        int8_t q[DEC * P] = {}, k[ENC * P] = {}, v[ENC * P] = {}, kv[P * P] = {};
        int8_t out[DEC * P] = {};
        a.forward(dec, memory, k, v, kv, q, out);
        // One more decoder row against the same prefilled memory.
        int8_t q1[P] = {}, o1[P] = {};
        a.query(dec + DEC * E, kv, q1, o1);
        Hash h, hs, hx;
        h.bytes(out, DEC * P);
        hs.bytes(q, DEC * P);
        hs.bytes(k, ENC * P);
        hs.bytes(v, ENC * P);
        hs.bytes(kv, P * P);
        hx.bytes(q1, P);
        hx.bytes(o1, P);
        std::printf("cross dec=%zu enc=%zu e=%zu p=%zu trial=%d", DEC, ENC, E, P, trial);
        printRq("out_rq", a.output_requantizer);
        std::printf(" out0=%d rails=%d hash=%016llx scratch=%016llx extra=%016llx\n", out[0],
                    rails(out, DEC * P), static_cast<unsigned long long>(h.h),
                    static_cast<unsigned long long>(hs.h),
                    static_cast<unsigned long long>(hx.h));
    }
}

template<std::size_t DEC, std::size_t ENC, std::size_t E, std::size_t P>
static void crossSoftmax()
{
    typedef QCrossAttentionSoftmax1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, int8_t, DEC,
                                     ENC, E, P>
        Att;
    for (int trial = 0; trial < 5; ++trial)
    {
        const bool wild = trial == 2 || trial == 4;
        const bool zeroTable = trial == 3;
        Common<E, P> c;
        c.draw_all();
        int32_t lut[kQSoftmaxExpLUTSize];
        Att a;
        a.weights = c.weights;
        a.biases = (trial == 1) ? static_cast<const int32_t*>(nullptr) : c.biases;
        a.q_input_zero_point = c.in_zp;
        a.kv_input_zero_point = i8(-128, 127);
        a.q_zero_point = c.q_zp;
        a.k_zero_point = c.k_zp;
        a.v_zero_point = c.v_zp;
        a.attn_zero_point = (wild || zeroTable) ? i8(-128, 127) : static_cast<int8_t>(-128);
        a.q_requantizer = requantizer(projAcc(E), c.q_zp, -128, 127, wild);
        a.q_zero_point = a.q_requantizer.zero_point;
        a.k_requantizer = requantizer(projAcc(E), c.k_zp, -128, 127, wild);
        a.k_zero_point = a.k_requantizer.zero_point;
        a.v_requantizer = requantizer(projAcc(E), c.v_zp, -128, 127, wild);
        a.v_zero_point = a.v_requantizer.zero_point;
        a.score_requantizer = requantizer(prodAcc(P), i8(-30, 30), -128, 127, wild);
        a.q_requantizer.qmin = -128;
        a.q_requantizer.qmax = 127;
        a.k_requantizer.qmin = -128;
        a.k_requantizer.qmax = 127;
        a.score_requantizer.qmin = -128;
        a.score_requantizer.qmax = 127;
        expLut(lut, wild, zeroTable);
        a.softmax_exp_lut = lut;
        a.attn_qmin = (trial == 2) ? i8(-128, 127) : static_cast<int8_t>(-128);
        a.attn_qmax = (trial == 2) ? i8(-128, 127) : static_cast<int8_t>(127);
        a.output_requantizer = requantizer(12000.0, i8(-30, 30), -128, 127, wild);
        int8_t dec[(DEC + 1) * E];
        int8_t memory[ENC * E];
        fillInput(dec, (DEC + 1) * E);
        fillInput(memory, ENC * E);
        // A cache with stale rows: prefill must reset it.
        typename Att::KVCache cache{};
        const int stale = range(0, static_cast<int32_t>(ENC));
        for (int r = 0; r < stale; ++r)
        {
            int8_t sk[P], sv[P];
            fillInput(sk, P);
            fillInput(sv, P);
            cache.append(sk, sv);
        }
        int8_t q[DEC * P] = {}, score[ENC] = {}, attn[ENC] = {}, out[DEC * P] = {};
        a.forward(dec, memory, cache, q, score, attn, out);
        Hash h, hs, hc;
        h.bytes(out, DEC * P);
        hs.bytes(q, DEC * P);
        hs.bytes(score, ENC);
        hs.bytes(attn, ENC);
        hc.bytes(cache.k, ENC * P);
        hc.bytes(cache.v, ENC * P);
        // One more decoder row against the first `part` encoder rows only
        // (0 included: nothing to attend over).
        typename Att::KVCache partial{};
        const int part = range(0, static_cast<int32_t>(ENC));
        for (int r = 0; r < part; ++r)
        {
            partial.append(cache.k + r * P, cache.v + r * P);
        }
        int8_t q1[P] = {}, o1[P] = {};
        a.query(dec + DEC * E, partial, q1, score, attn, o1);
        Hash hx;
        hx.bytes(q1, P);
        hx.bytes(score, ENC);
        hx.bytes(attn, ENC);
        hx.bytes(o1, P);
        std::printf("cross_softmax dec=%zu enc=%zu e=%zu p=%zu trial=%d attn0=%d out0=%d"
                    " rails=%d hash=%016llx scratch=%016llx cache=%016llx len=%zu part=%d"
                    " extra=%016llx\n",
                    DEC, ENC, E, P, trial, attn[0], out[0], rails(out, DEC * P),
                    static_cast<unsigned long long>(h.h),
                    static_cast<unsigned long long>(hs.h),
                    static_cast<unsigned long long>(hc.h), cache.length, part,
                    static_cast<unsigned long long>(hx.h));
    }
}

static Rq fixedRequantizer(int32_t shift, int8_t zeroPoint, int8_t qmin, int8_t qmax)
{
    Rq r;
    r.multiplier = 0x7FFFFFFF;
    r.shift = shift;
    r.zero_point = zeroPoint;
    r.qmin = qmin;
    r.qmax = qmax;
    return r;
}

static void causalLong(bool up)
{
    typedef QCausalAttention1D<int8_t, int8_t, int32_t, int8_t, int8_t, int8_t, 1, 1, 1> Att;
    const int8_t weights[3] = {1, 1, 1};
    const int8_t high = up ? 127 : -128;
    const int8_t low = up ? -128 : 127;
    Att a;
    a.weights = weights;
    a.biases = nullptr;
    a.input_zero_point = 0;
    a.q_zero_point = 0;
    a.k_zero_point = -128;
    a.v_zero_point = low;
    a.kv_zero_point = 0;
    a.q_requantizer = fixedRequantizer(0, a.q_zero_point, 1, 1);
    a.k_requantizer = fixedRequantizer(0, a.k_zero_point, 127, 127);
    a.v_requantizer = fixedRequantizer(0, a.v_zero_point, high, high);
    a.kv_requantizer = fixedRequantizer(24, a.kv_zero_point, -128, 127);
    a.output_requantizer = fixedRequantizer(0, 0, -128, 127);
    Att::KVState state;
    state.reset();
    const int8_t x = 0;
    int8_t q = 0, k = 0, v = 0, kv = 0, y = 0;
    Hash h;
    for (int t = 1; t <= 40000; ++t)
    {
        if (t == 39999)
        {
            // The last two tokens move the sum back from the end.
            a.v_zero_point = high;
            a.v_requantizer = fixedRequantizer(0, a.v_zero_point, low, low);
        }
        a.step(&x, state, &q, &k, &v, &kv, &y);
        h.bytes(&y, 1);
        h.words(state.kv, 1);
        if (t == 1 || (t >= 33024 && t <= 33027) || t >= 39998)
        {
            std::printf("causal_long up=%d t=%d state=%d out=%d\n", up ? 1 : 0, t, state.kv[0], y);
        }
    }
    std::printf("causal_long up=%d hash=%016llx\n", up ? 1 : 0, static_cast<unsigned long long>(h.h));
}

int main()
{
    linear<1, 1, 1>();
    linear<4, 8, 4>();
    linear<3, 5, 7>();
    linear<8, 16, 8>();
    linear<6, 3, 5>();
    linear<16, 4, 2>();
    softmax<1, 8, 4>();
    softmax<4, 4, 4>();
    softmax<3, 2, 8>();
    softmax<8, 3, 2>();
    softmax<16, 8, 8>();
    softmax<5, 7, 3>();
    causalLinear<1, 1, 1>();
    causalLinear<4, 8, 4>();
    causalLinear<7, 5, 3>();
    causalLinear<16, 4, 6>();
    causalSoftmax<1, 2, 2, 1>();
    causalSoftmax<4, 8, 4, 4>();
    causalSoftmax<5, 3, 6, 7>();
    causalSoftmax<12, 4, 3, 12>();
    causalSoftmax<3, 5, 2, 4>();
    mha<2, 4, 2, 2>();
    mha<3, 3, 4, 2>();
    mha<1, 6, 2, 3>();
    mha<4, 2, 3, 2>();
    mha<8, 8, 4, 4>();
    builders();
    crossLinear<1, 1, 1, 1>();
    crossLinear<4, 6, 8, 4>();
    crossLinear<3, 5, 2, 7>();
    crossLinear<8, 3, 16, 8>();
    crossLinear<2, 16, 4, 2>();
    crossSoftmax<1, 1, 1, 1>();
    crossSoftmax<1, 1, 8, 4>();
    crossSoftmax<4, 6, 4, 4>();
    crossSoftmax<3, 8, 2, 8>();
    crossSoftmax<8, 3, 3, 2>();
    crossSoftmax<5, 16, 8, 8>();
    crossSoftmax<2, 7, 7, 3>();
    causalLong(true);
    causalLong(false);

    // Projections whose sums pass the ends of int32.
    gLimit = true;
    std::printf("limit\n");
    linear<4, 8, 4>();
    linear<8, 16, 8>();
    softmax<4, 4, 4>();
    softmax<16, 8, 8>();
    causalLinear<4, 8, 4>();
    causalSoftmax<4, 8, 4, 4>();
    mha<3, 3, 4, 2>();
    crossLinear<4, 6, 8, 4>();
    crossSoftmax<4, 6, 4, 4>();
    return 0;
}
