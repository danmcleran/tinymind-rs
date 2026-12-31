// Values outside what tinymind (C++)'s layers used to ask of their callers,
// each of which has a defined result since tinymind (C++) #435 and #437:
//
// - QEmbedding<int8_t, int8_t, V, E> with token ids outside the vocabulary
//   (its rows hold the code for 0, and forward() returns false);
// - QAdd, QAddBroadcast, QSub and QSubBroadcast (both orders) on 256 and 37
//   values, with any left shift, any input multiplier and any input left
//   shift: the shifted inputs, the rescaled ones and their sum or difference
//   stop at the ends of int32;
// - QSoftmaxFixedPoint1D with any shift and any radius, and
//   buildQSoftmaxFixedPointParams with scales too small to matter, too large,
//   0, infinite or NaN;
// - Requantizer (int8 and int16 output) and multiplyByQuantizedMultiplier()
//   with any shift and any multiplier (tinymind (C++) #437);
// - QSoftmaxFixedPoint1D and QSoftmaxInt16, with both reciprocal tables, with
//   any multiplier, any shift and any radius, negative multipliers and
//   radii above 0 included (tinymind (C++) #442);
// - output zero points and bounds that int8 cannot hold, in buildRequantizer,
//   buildRescaler, buildQMulRequantizer, quantize, affineQuantize,
//   qValueToAffine and qValueToAffineInt (tinymind (C++) #446);
// - QBandEnergies and QLogMelSpectrogram with bands and summary ranges past the
//   last bin, buildQLogSpacedBandEdges with bins that give no table,
//   buildQBandEdgesFromHz with edges that are no number or past the last one,
//   and QMfcc with its largest number of bands (tinymind (C++) #447);
// - QAdd with int16 storage on 64 values, with any left shift, any input
//   multiplier: the sum stops at the ends of int32.
//
// Everything is drawn from one LCG; tests/stated_limits_sweep.rs draws the
// same values in the same order. tests/golden/stated_limits/stdout.txt is this
// program's output.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "qadd.hpp"
#include "qaffine.hpp"
#include "qbridge.hpp"
#include "qembedding.hpp"
#include "qfeatures.hpp"
#include "qformat.hpp"
#include "qmel.hpp"
#include "qsoftmax_fixedpoint.hpp"
#include "include/qcalibration.hpp"

using namespace tinymind;

static uint32_t gState = 0x11417501u;

static uint32_t nextU32()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

static uint32_t draw(const uint32_t n)
{
    return (nextU32() >> 8) % n;
}

static int32_t range(const int32_t lo, const int32_t hi)
{
    return lo + static_cast<int32_t>(draw(static_cast<uint32_t>(hi - lo + 1)));
}

static int8_t anyI8()
{
    return static_cast<int8_t>(range(-128, 127));
}

static int32_t anyI32()
{
    const uint32_t high = draw(1u << 16);
    return static_cast<int32_t>((high << 16) | draw(1u << 16));
}

// A shift: usual, a little outside, or far outside.
static int32_t anyShift()
{
    switch (draw(8))
    {
    case 0:
        return anyI32();
    case 1:
        return INT32_MIN;
    case 2:
        return INT32_MAX;
    default:
        return range(-3, 34);
    }
}

static uint32_t fnv(uint32_t h, const int8_t* const p, const std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        h ^= static_cast<uint8_t>(p[i]);
        h *= 0x01000193u;
    }
    return h;
}

static Requantizer<int32_t, int8_t> anyRequantizer()
{
    Requantizer<int32_t, int8_t> rq;
    rq.multiplier = range(1 << 30, INT32_MAX - 1);
    rq.shift = range(-35, 31);
    rq.zero_point = anyI8();
    rq.qmin = static_cast<int8_t>(range(-128, 0));
    rq.qmax = static_cast<int8_t>(range(0, 127));
    return rq;
}

template<std::size_t V, std::size_t E>
static void embedding(const int cases)
{
    for (int c = 0; c < cases; ++c)
    {
        int8_t table[V * E];
        for (int8_t& code : table)
        {
            code = anyI8();
        }
        const Requantizer<int32_t, int8_t> rq = anyRequantizer();
        const bool requantize = draw(2) == 0;
        // A third of the cases hold no unknown token.
        const uint32_t kinds = (draw(3) == 0) ? 1u : 6u;
        int32_t tokens[12];
        for (int32_t& token : tokens)
        {
            switch (draw(kinds))
            {
            case 1:
                token = static_cast<int32_t>(V);
                break;
            case 2:
                token = -1;
                break;
            case 3:
                token = (draw(2) == 0) ? INT32_MIN : INT32_MAX;
                break;
            case 4:
                token = anyI32();
                break;
            default:
                token = static_cast<int32_t>(draw(V));
                break;
            }
        }
        QEmbedding<int8_t, int8_t, V, E> layer;
        layer.table = table;
        layer.requantizer = requantize ? &rq : nullptr;
        int8_t out[12 * E];
        for (int8_t& code : out)
        {
            code = 99;
        }
        const bool known = layer.forward(tokens, 12, out);
        std::printf("embedding v=%zu e=%zu case=%d rq=%d known=%d hash=0x%08X\n", V, E, c, requantize ? 1 : 0,
                    known ? 1 : 0, fnv(0x811C9DC5u, out, 12 * E));
    }
}

template<typename Layer>
static uint32_t run(const int32_t* const p, const Requantizer<int32_t, int8_t>& rq, const int8_t* const a,
                    const int8_t* const b, const std::size_t n)
{
    Layer layer;
    layer.input_a_zero_point = static_cast<int8_t>(p[0]);
    layer.input_b_zero_point = static_cast<int8_t>(p[1]);
    layer.left_shift = p[2];
    layer.input_a_multiplier = p[3];
    layer.input_a_shift = p[4];
    layer.input_b_multiplier = p[5];
    layer.input_b_shift = p[6];
    layer.output_requantizer = rq;
    int8_t out[256];
    layer.forward(a, b, out);
    return fnv(0x811C9DC5u, out, n);
}

static void sums(const int cases)
{
    for (int c = 0; c < cases; ++c)
    {
        int32_t p[7];
        p[0] = anyI8();
        p[1] = anyI8();
        p[2] = anyShift();
        for (int input = 0; input < 2; ++input)
        {
            // Normalized, or anything.
            p[3 + 2 * input] = (draw(2) == 0) ? range(1 << 30, INT32_MAX - 1) : anyI32();
            p[4 + 2 * input] = range(-40, 31);
        }
        Requantizer<int32_t, int8_t> rq = anyRequantizer();
        if (draw(2) == 0)
        {
            // Spreads a sum near the ends of int32 over the output.
            rq.shift = range(22, 25);
        }
        int8_t a[256];
        int8_t b[256];
        for (int i = 0; i < 256; ++i)
        {
            a[i] = anyI8();
            b[i] = anyI8();
        }
        typedef int8_t I;
        const uint32_t add = run<QAdd<I, I, I, 256> >(p, rq, a, b, 256);
        const uint32_t addSmall = run<QAdd<I, I, I, 37> >(p, rq, a, b, 37);
        const uint32_t addWide = run<QAddBroadcast<I, I, I, 256, 8> >(p, rq, a, b, 256);
        const uint32_t sub = run<QSub<I, I, I, 256> >(p, rq, a, b, 256);
        const uint32_t subSmall = run<QSub<I, I, I, 37> >(p, rq, a, b, 37);
        const uint32_t subWide = run<QSubBroadcast<I, I, I, 256, 8, false> >(p, rq, a, b, 256);
        const uint32_t reversed = run<QSubBroadcast<I, I, I, 256, 8, true> >(p, rq, a, b, 256);
        std::printf("sum %d zp=%d,%d ls=%d a=%d,%d b=%d,%d rq=%d,%d add=0x%08X,0x%08X,0x%08X sub=0x%08X,0x%08X,0x%08X,0x%08X\n",
                    c, p[0], p[1], p[2], p[3], p[4], p[5], p[6], rq.multiplier, rq.shift, add, addSmall, addWide, sub,
                    subSmall, subWide, reversed);
    }
}

template<std::size_t N>
static uint32_t softmaxRows(const int32_t* const p, uint32_t h)
{
    const QSoftmaxFixedPoint1D<1, N> softmax = {p[0], p[1], p[2]};
    for (int r = 0; r < 8; ++r)
    {
        int8_t in[N];
        int8_t out[N];
        for (int8_t& logit : in)
        {
            // Every other row in a narrow band.
            logit = static_cast<int8_t>((r % 2 == 0) ? range(-128, 127) : range(90, 93));
        }
        softmax.forward(in, out);
        h = fnv(h, out, N);
    }
    return h;
}

static uint32_t softmaxHash(const int32_t* const p)
{
    uint32_t h = 0x811C9DC5u;
    h = softmaxRows<1>(p, h);
    h = softmaxRows<4>(p, h);
    h = softmaxRows<33>(p, h);
    return h;
}

static void softmaxFields(const int cases)
{
    for (int c = 0; c < cases; ++c)
    {
        int32_t p[3];
        p[0] = (draw(2) == 0) ? range(1 << 30, INT32_MAX - 1) : (anyI32() & INT32_MAX);
        p[1] = anyShift();
        switch (draw(4))
        {
        case 0:
            p[2] = INT32_MIN;
            break;
        case 1:
            p[2] = range(-3, 0);
            break;
        case 2:
            p[2] = range(-255, 0);
            break;
        default:
            p[2] = static_cast<int32_t>(static_cast<uint32_t>(anyI32()) | 0x80000000u);
            break;
        }
        const uint32_t h = softmaxHash(p);
        std::printf("softmax %d fields=%d,%d,%d hash=0x%08X\n", c, p[0], p[1], p[2], h);
    }
}

static void softmaxScales()
{
    const double special[8] = {0.0,
                               -0.5,
                               std::numeric_limits<double>::denorm_min(),
                               std::numeric_limits<double>::max(),
                               std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN(),
                               7.450580596923828e-9,   // 2^-27: the multiplier is 0.5
                               7.450580596923827e-9};  // the double below it
    for (int c = 0; c < 8 + 90; ++c)
    {
        double scale = 0.0;
        if (c < 8)
        {
            scale = special[c];
        }
        else
        {
            const uint32_t mantissa = draw(8);
            scale = std::ldexp(1.0 + mantissa / 8.0, c - 8 - 60);
        }
        const double beta = (draw(3) == 0) ? 2.5 : 1.0;
        int32_t p[3] = {0, 0, 0};
        const bool built = buildQSoftmaxFixedPointParams(scale, beta, p[0], p[1], p[2]);
        // Computed also for a refused scale, but not for a negative one: later
        // cases depend on what this draws.
        const uint32_t h = (p[0] < 0) ? 0u : softmaxHash(p);
        if (!built)
        {
            std::printf("scale %d beta=%d refused\n", c, beta > 2.0 ? 1 : 0);
            continue;
        }
        std::printf("scale %d beta=%d params=%d,%d,%d hash=0x%08X\n", c, beta > 2.0 ? 1 : 0, p[0], p[1], p[2], h);
    }
}

// Requantizers and multiplyByQuantizedMultiplier() with any shift, and any
// multiplier: past 31 to the right everything scales to 0.
static void requantizers(const int cases)
{
    for (int c = 0; c < cases; ++c)
    {
        const int32_t multiplier = (draw(2) == 0) ? range(1 << 30, INT32_MAX) : anyI32();
        const int32_t shift = (draw(2) == 0) ? range(29, 34) : anyShift();
        const int8_t zp = anyI8();
        const int8_t qmin = static_cast<int8_t>(range(-128, 0));
        const int8_t qmax = static_cast<int8_t>(range(0, 127));
        const Requantizer<int32_t, int8_t> rq = {multiplier, shift, zp, qmin, qmax};
        const Requantizer<int32_t, int16_t> rq16 = {multiplier, shift, static_cast<int16_t>(zp * 200), INT16_MIN,
                                                    INT16_MAX};
        std::printf("rq %d m=%d s=%d:", c, multiplier, shift);
        const int32_t ends[4] = {INT32_MIN, INT32_MAX, -1, 1};
        for (int i = 0; i < 8; ++i)
        {
            const int32_t acc = (i < 4) ? ends[i] : anyI32();
            std::printf(" %d,%d,%d", multiplyByQuantizedMultiplier(acc, multiplier, shift), rq.apply(acc),
                        rq16.apply(acc));
        }
        std::printf("\n");
    }
}

template<std::size_t N, typename Tables>
static uint32_t softmax16Rows(const int32_t multiplier, const int32_t shift, uint32_t h)
{
    const QSoftmaxInt16<1, N, Tables> softmax = {multiplier, shift};
    for (int r = 0; r < 4; ++r)
    {
        int16_t in[N];
        int16_t out[N];
        for (int16_t& logit : in)
        {
            // Every other row in a narrow band.
            logit = static_cast<int16_t>((r % 2 == 0) ? range(-32768, 32767) : range(32000, 32100));
        }
        softmax.forward(in, out);
        for (const int16_t share : out)
        {
            const int8_t bytes[2] = {static_cast<int8_t>(share & 0xFF), static_cast<int8_t>(share >> 8)};
            h = fnv(h, bytes, 2);
        }
    }
    return h;
}

// Both integer softmax layers with a negative, zero or positive multiplier and
// a radius on either side of 0.
static void softmaxAny(const int cases)
{
    for (int c = 0; c < cases; ++c)
    {
        int32_t p[3];
        switch (draw(4))
        {
        case 0:
            p[0] = range(-1, 1);
            break;
        case 1:
            p[0] = INT32_MIN;
            break;
        default:
            p[0] = anyI32();
            break;
        }
        p[1] = anyShift();
        switch (draw(4))
        {
        case 0:
            p[2] = INT32_MAX;
            break;
        case 1:
            p[2] = range(-2, 2);
            break;
        case 2:
            p[2] = range(-255, 255);
            break;
        default:
            p[2] = anyI32();
            break;
        }
        const uint32_t h = softmaxHash(p);
        const int32_t shift = anyShift();
        uint32_t h16 = 0x811C9DC5u;
        h16 = softmax16Rows<4, QSoftmaxInt16TFLiteTables>(p[0], shift, h16);
        h16 = softmax16Rows<33, QSoftmaxInt16MicroTables>(p[0], shift, h16);
        std::printf("any %d fields=%d,%d,%d hash=0x%08X int16=%d,0x%08X\n", c, p[0], p[1], p[2], h, shift, h16);
    }
}

// An output zero point or bound: int8's own ends and those of other types, near
// them, or anywhere.
static int32_t anyBound()
{
    static const int32_t ends[] = {INT32_MIN, -32768, -129, -128, 0, 127, 128, 255, 32767, INT32_MAX};
    switch (draw(4))
    {
    case 0:
        return anyI32();
    case 1:
        return range(-300, 300);
    default:
        return ends[draw(10)];
    }
}

static void printRequantizer(const char* name, const Requantizer<int32_t, int8_t>& r, const bool ordered)
{
    if (!ordered)
    {
        std::printf(" %s=refused", name); // the Rust builders refuse qmin > qmax
        return;
    }
    std::printf(" %s=%d,%d,%d,%d,%d", name, r.multiplier, r.shift, r.zero_point, r.qmin, r.qmax);
}

template<typename Q>
static void bridgedOutputs(const char* name, const int32_t zp, const int32_t qmin, const int32_t qmax)
{
    const QValueToAffineIntParams<Q> p = buildQValueToAffineIntParams<Q>(0.25f, zp, qmin, qmax);
    std::printf(" %s=", name);
    for (int i = 0; i < 4; ++i)
    {
        const Q v(static_cast<typename Q::FullWidthValueType>(range(-32768, 32767)));
        const int32_t real = qValueToAffine<Q, int8_t>(v, 0.25f, zp, qmin, qmax);
        if (qmin <= qmax)
        {
            std::printf("%d,%d;", qValueToAffineInt<Q, int8_t>(v, p), real);
        }
        else
        {
            std::printf("refused,%d;", real);
        }
    }
}

static void outputBounds(const int cases)
{
    for (int c = 0; c < cases; ++c)
    {
        const int32_t zp = anyBound();
        const int32_t qmin = anyBound();
        const int32_t qmax = anyBound();
        std::printf("bounds %d in=%d,%d,%d", c, zp, qmin, qmax);
        printRequantizer("requantizer", buildRequantizer<int8_t>(0.5f, 0.25f, 0.75f, zp, qmin, qmax), qmin <= qmax);
        printRequantizer("rescaler", buildRescaler<int8_t>(0.5f, 0.75f, zp, qmin, qmax), qmin <= qmax);
        printRequantizer("mul", buildQMulRequantizer<int8_t>(0.5f, 0.25f, 0.75f, zp, qmin, qmax), qmin <= qmax);
        std::printf(" quantize=");
        for (int i = 0; i < 4; ++i)
        {
            const float x = static_cast<float>(range(-2000, 2000)) / 8.0f;
            std::printf("%d,%d;", quantize<int8_t>(x, 0.5f, zp, qmin, qmax), affineQuantize<int8_t>(x, 0.5f, zp, qmin, qmax));
        }
        bridgedOutputs<QValue<8, 8, true>>("q8.8", zp, qmin, qmax);
        bridgedOutputs<QValue<16, 16, true>>("q16.16", zp, qmin, qmax);
        std::printf("\n");
    }
}

// A bin number: on the spectrum of 64 samples (0 to 32), just past it, or any.
static uint16_t anyBin()
{
    switch (draw(4))
    {
    case 0:
        return static_cast<uint16_t>(draw(65536));
    case 1:
        return static_cast<uint16_t>(range(30, 36));
    case 2:
        return 65535;
    default:
        return static_cast<uint16_t>(draw(33));
    }
}

static void bandsPastTheSpectrum(const int cases)
{
    const std::size_t N = 64;
    const std::size_t Bands = 4;
    static int16_t window[N], cosTable[N / 2], sinTable[N / 2], frame[N];
    static uint16_t weights[4 * 400];
    static QSpectrumWorkspace<N> workspace;
    buildQFFTTwiddles(N, cosTable, sinTable);
    for (int c = 0; c < cases; ++c)
    {
        for (std::size_t n = 0; n < N; ++n)
        {
            window[n] = static_cast<int16_t>(range(-32768, 32767));
            frame[n] = static_cast<int16_t>(range(-32768, 32767));
        }
        for (uint16_t& w : weights)
        {
            w = static_cast<uint16_t>(draw(65536));
        }
        uint16_t start[Bands], length[Bands], melLength[Bands];
        for (std::size_t m = 0; m < Bands; ++m)
        {
            start[m] = anyBin();
            length[m] = anyBin();
            melLength[m] = static_cast<uint16_t>((draw(2) == 0) ? draw(401) : draw(6));
        }
        const uint16_t first = anyBin();
        const uint16_t last = anyBin();
        const QBandEnergies<N, Bands> bands = {window, cosTable, sinTable, start, length, first, last, -30000};
        int16_t energy[Bands];
        QSpectralSummary summary;
        bands.forward(frame, energy, summary, workspace);
        std::printf("bins %d start=%u,%u,%u,%u length=%u,%u,%u,%u range=%u,%u bands=%d,%d,%d,%d summary=%d,%u,%u", c,
                    start[0], start[1], start[2], start[3], length[0], length[1], length[2], length[3], first, last,
                    energy[0], energy[1], energy[2], energy[3], summary.broadband, summary.peak_bin,
                    static_cast<unsigned>(summary.centroid));
        const QLogMelSpectrogram<N, Bands> mel = {window, cosTable, sinTable, start, melLength, weights, 0, -30000};
        mel.forward(frame, static_cast<int16_t>(0), energy, workspace);
        std::printf(" mel=%d,%d,%d,%d\n", energy[0], energy[1], energy[2], energy[3]);
    }
}

template<std::size_t Bands>
static void logEdges(const int cases)
{
    for (int c = 0; c < cases; ++c)
    {
        const bool small = draw(2) == 0;
        const uint32_t first = small ? draw(8) : draw(65536);
        const uint32_t end = small ? draw(48) : ((draw(4) == 0) ? 65535u : draw(65536));
        uint16_t edges[Bands + 1];
        const bool built = buildQLogSpacedBandEdges(first, end, Bands, edges);
        std::printf("log %d bands=%d bins=%u,%u edges=", c, static_cast<int>(Bands), first, end);
        for (std::size_t j = 0; built && (j <= Bands); ++j)
        {
            std::printf("%u,", edges[j]);
        }
        std::printf(built ? "\n" : "none\n");
    }
}

static void hzEdges(const std::size_t fft)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double hz[5][9] = {{-inf, -1.0, -0.0, 0.0, 1.0, 1.0, 65535.0, 1e300, inf},
                             {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 6.5},
                             {1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
                             {nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
                             {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, nan}};
    const double rates[10] = {0.0, -0.0, 1.0, -1.0, 262144.0, 1e-300, 1e300, inf, -inf, nan};
    for (int r = 0; r < 10; ++r)
    {
        for (int k = 0; k < 5; ++k)
        {
            uint16_t edges[9];
            const bool built = buildQBandEdgesFromHz(fft, rates[r], hz[k], 9, edges);
            std::printf("hz %d rate=%d list=%d edges=", static_cast<int>(fft), r, k);
            for (std::size_t j = 0; built && (j < 9); ++j)
            {
                std::printf("%u,", edges[j]);
            }
            std::printf(built ? "\n" : "none\n");
        }
    }
}

// The weights used for five mel bands, 0 where the arguments are refused.
static void melLimits()
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double values[10] = {0.0, -0.0, 20.0, -20.0, 4000.0, 8000.0, 16000.0, inf, -inf, nan};
    for (int r = 0; r < 10; ++r)
    {
        std::printf("mel rate=%d used=", r);
        for (const double low : values)
        {
            for (const double high : values)
            {
                uint16_t start[5], length[5], weights[66];
                std::printf("%d,", static_cast<int>(buildQMelFilterbank(64, values[r], 5, low, high, start, length,
                                                                        weights, 66)));
            }
        }
        std::printf("\n");
    }
}

static void mostBands()
{
    static int16_t dct[65535], logMel[65535];
    const QMfcc<65535, 1> mfcc = {dct};
    for (int c = 0; c < 4; ++c)
    {
        for (std::size_t i = 0; i < 65535u; ++i)
        {
            dct[i] = (c == 0) ? static_cast<int16_t>(-32768) : static_cast<int16_t>(range(-32768, (c == 1) ? -32000 : 32767));
            logMel[i] = (c == 0) ? static_cast<int16_t>(-32768) : static_cast<int16_t>(range(-32768, (c == 1) ? -32000 : 32767));
        }
        int32_t out[1];
        mfcc.forward(logMel, out);
        std::printf("mfcc %d %d\n", c, out[0]);
    }
}

static void sums16(const int cases)
{
    for (int c = 0; c < cases; ++c)
    {
        QAdd<int16_t, int16_t, int16_t, 64> layer;
        layer.input_a_zero_point = static_cast<int16_t>(range(-32768, 32767));
        layer.input_b_zero_point = static_cast<int16_t>(range(-32768, 32767));
        layer.left_shift = (draw(2) == 0) ? range(14, 18) : anyShift();
        // Normalized, or anything.
        layer.input_a_multiplier = (draw(2) == 0) ? range(1 << 30, INT32_MAX - 1) : anyI32();
        layer.input_a_shift = range(-3, 3);
        layer.input_b_multiplier = (draw(2) == 0) ? range(1 << 30, INT32_MAX - 1) : anyI32();
        layer.input_b_shift = range(-3, 3);
        layer.output_requantizer.multiplier = range(1 << 30, INT32_MAX - 1);
        // Spreads a sum near the ends of int32 over the output.
        layer.output_requantizer.shift = range(14, 17);
        layer.output_requantizer.zero_point = 0;
        layer.output_requantizer.qmin = -32768;
        layer.output_requantizer.qmax = 32767;
        int16_t a[64];
        int16_t b[64];
        int16_t out[64];
        for (int i = 0; i < 64; ++i)
        {
            a[i] = static_cast<int16_t>(range(-32768, 32767));
            b[i] = static_cast<int16_t>(range(-32768, 32767));
        }
        layer.forward(a, b, out);
        uint32_t h = 0x811C9DC5u;
        for (const int16_t v : out)
        {
            h = (h ^ static_cast<uint16_t>(v)) * 16777619u;
        }
        std::printf("sum16 %d ls=%d a=%d,%d b=%d,%d out=%d,%d,%d,%d hash=0x%08X\n", c, layer.left_shift,
                    layer.input_a_multiplier, layer.input_a_shift, layer.input_b_multiplier, layer.input_b_shift,
                    out[0], out[1], out[2], out[3], h);
    }
}

int main()
{
    embedding<5, 4>(24);
    embedding<16, 8>(24);
    embedding<1, 3>(12);
    sums(400);
    softmaxFields(200);
    softmaxScales();
    requantizers(200);
    softmaxAny(300);
    outputBounds(300);
    bandsPastTheSpectrum(200);
    logEdges<1>(40);
    logEdges<4>(60);
    logEdges<33>(60);
    hzEdges(64);
    hzEdges(262144);
    melLimits();
    mostBands();
    sums16(400);
    return 0;
}
