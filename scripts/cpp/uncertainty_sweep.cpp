// tinymind (C++) v25.0's uncertainty scores and gates (quncertainty.hpp,
// #367/#368/#369):
//
// - qMarginUncertainty and qMaxProbUncertainty on int8 and int16 vectors of
//   0 to 11 values (uniform, near ties, rails);
// - QScoreHistogram with 2, 16 and 256 bins of uint8_t, uint16_t and
//   uint32_t counts (uint8_t ones saturate), scores past the last bin, and
//   its conformal threshold at alphas from 0 to past 1;
// - QStreamingQuantile and QAbstentionGate over random arguments (invalid
//   ones included) and score streams;
// - qLog2Q16 at every power of two and its neighbours and at random widths;
//   qSigmoidQ16 over every z in [-40000, 40000] and at the extremes;
// - qEntropyQ16, qJensenShannonQ16 and qCosineDriftQ16 on int8 and int16
//   vectors (identical, disjoint, opposite, scaled, all at the zero point,
//   norms past 2^31). qCosineDriftQ16 never returns when one norm reaches
//   2^31 and the reduction empties the other; those inputs are skipped
//   (reported as "skip") on both sides;
// - QTemporalUncertainty in five shapes (int8 and int16, with and without
//   features) over streams with resets, missing feature vectors, caller
//   confidences and random combiners (large enough to reach the logit
//   clamp).
//
// Everything is drawn from one LCG; tests/uncertainty_sweep.rs draws the
// same values in the same order. tests/golden/uncertainty/stdout.txt is this
// program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "quncertainty.hpp"

using namespace tinymind;

static uint32_t gState = 0x5EED002Au;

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

// Two draws: a full 32-bit value.
static uint32_t wide32()
{
    const uint32_t hi = nextU32() >> 16;
    const uint32_t lo = nextU32() >> 16;
    return (hi << 16) | lo;
}

static uint64_t wide64()
{
    const uint64_t hi = wide32();
    const uint64_t lo = wide32();
    return (hi << 32) | lo;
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

// A value of the storage type: 0 uniform, 1 near a tie (-3..3), 2 a rail
// or its neighbour.
template<typename T>
static T value(const int mode)
{
    const int32_t top = (sizeof(T) == 1) ? 127 : 32767;
    if (mode == 0)
    {
        return static_cast<T>(range(-top - 1, top));
    }
    if (mode == 1)
    {
        return static_cast<T>(range(-3, 3));
    }
    const uint32_t k = draw(4);
    return static_cast<T>((k == 0) ? -top - 1 : (k == 1) ? -top : (k == 2) ? top - 1 : top);
}

template<typename T>
static void scores(const char* name, const int trials)
{
    for (int t = 0; t < trials; ++t)
    {
        T v[11];
        const size_t n = draw(12);
        const int mode = static_cast<int>(draw(3));
        for (size_t i = 0; i < n; ++i)
        {
            v[i] = value<T>(mode);
        }
        size_t pm = 99;
        size_t pp = 99;
        const uint32_t m = qMarginUncertainty(v, n, &pm);
        const uint32_t p = qMaxProbUncertainty(v, n, &pp);
        Hash h;
        for (size_t i = 0; i < n; ++i)
        {
            h.add(static_cast<uint32_t>(static_cast<int32_t>(v[i])));
        }
        std::printf("%s n=%zu mode=%d in=%016llx margin=%u,%zu maxprob=%u,%zu\n", name, n, mode,
                    static_cast<unsigned long long>(h.h), m, pm, p, pp);
    }
}

template<size_t Bins, typename Count>
static void histogram(const char* name)
{
    for (int t = 0; t < 4; ++t)
    {
        QScoreHistogram<Bins, Count> hist;
        const uint32_t count = draw(3000);
        const uint32_t top = static_cast<uint32_t>(Bins) + 10u;
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint32_t s = (draw(8) == 0) ? draw(top) : draw(static_cast<uint32_t>((Bins < 8) ? Bins : 8));
            hist.add(s);
        }
        Hash h;
        for (size_t i = 0; i < Bins; ++i)
        {
            h.add(static_cast<uint32_t>(hist.counts[i]));
        }
        std::printf("hist %s trial=%d adds=%u total=%u counts=%016llx thresholds", name, t, count, hist.total,
                    static_cast<unsigned long long>(h.h));
        const uint32_t alphas[9] = {0u, 1u, 655u, 6554u, 32768u, 65535u, 65536u, 70000u, draw(65537)};
        for (int a = 0; a < 9; ++a)
        {
            std::printf(" %u", hist.conformalThreshold(alphas[a]));
        }
        std::printf("\n");
    }
}

static void quantile()
{
    for (int t = 0; t < 24; ++t)
    {
        const uint32_t maxScore = (draw(3) == 0) ? draw(70000) : ((draw(2) == 0) ? 255u : 65535u);
        const uint32_t seed = draw(maxScore + 2u);
        const uint32_t exceed = (draw(6) == 0) ? 65536u + draw(10) : draw(65537);
        const uint32_t step = (draw(6) == 0) ? draw(2) * 65537u : 1u + draw(65536);
        QStreamingQuantile q;
        const bool ok = q.init(seed, exceed, step, maxScore);
        std::printf("quantile trial=%d init(%u,%u,%u,%u)=%d estimate=%d", t, seed, exceed, step, maxScore,
                    ok ? 1 : 0, q.estimate);
        Hash h;
        for (int i = 0; i < 500; ++i)
        {
            const uint32_t s = (draw(10) == 0) ? wide32() : draw(maxScore + 1u);
            q.update(s);
            h.add(static_cast<uint32_t>(q.estimate));
            if (i % 100 == 99)
            {
                std::printf(" %u", q.threshold());
            }
        }
        std::printf(" estimates=%016llx\n", static_cast<unsigned long long>(h.h));
    }
}

static void gate()
{
    for (int t = 0; t < 24; ++t)
    {
        const uint32_t threshold = draw(300);
        const uint32_t shift = draw(18);
        const uint32_t rate = (draw(5) == 0) ? 65536u + draw(5) : draw(65537);
        QAbstentionGate g;
        const bool ok = g.init(threshold, shift, rate);
        std::printf("gate trial=%d init(%u,%u,%u)=%d", t, threshold, shift, rate, ok ? 1 : 0);
        Hash h;
        uint32_t abstained = 0;
        const uint32_t run = draw(3);
        for (int i = 0; i < 300; ++i)
        {
            // run 0: random, 1: always above, 2: always at or below.
            const uint32_t s = (run == 0) ? draw(300) : ((run == 1) ? g.threshold + 1u : g.threshold);
            const bool a = g.abstain(s);
            abstained += a ? 1u : 0u;
            h.add(g.rateQ16);
        }
        std::printf(" run=%u abstained=%u rate=%u rates=%016llx\n", run, abstained, g.rateQ16,
                    static_cast<unsigned long long>(h.h));
    }
}

static void logs()
{
    Hash h;
    std::printf("log2 0=%u 1=%u 2=%u 3=%u max=%u\n", qLog2Q16(0), qLog2Q16(1), qLog2Q16(2), qLog2Q16(3),
                qLog2Q16(~static_cast<uint64_t>(0)));
    for (int k = 1; k < 64; ++k)
    {
        const uint64_t p = static_cast<uint64_t>(1) << k;
        h.add(qLog2Q16(p - 1u));
        h.add(qLog2Q16(p));
        h.add(qLog2Q16(p + 1u));
        if (k % 16 == 0)
        {
            std::printf("log2 2^%d-1=%u 2^%d=%u 2^%d+1=%u\n", k, qLog2Q16(p - 1u), k, qLog2Q16(p), k,
                        qLog2Q16(p + 1u));
        }
    }
    std::printf("log2 edges=%016llx\n", static_cast<unsigned long long>(h.h));
    Hash r;
    for (int i = 0; i < 2000; ++i)
    {
        const uint64_t v = wide64();
        const uint64_t x = v >> draw(64);
        r.add(qLog2Q16(x));
        if (i % 500 == 0)
        {
            std::printf("log2 %llu=%u\n", static_cast<unsigned long long>(x), qLog2Q16(x));
        }
    }
    std::printf("log2 random=%016llx\n", static_cast<unsigned long long>(r.h));
    Hash s;
    for (int32_t z = -40000; z <= 40000; ++z)
    {
        s.add(qSigmoidQ16(z));
    }
    std::printf("sigmoid sweep=%016llx\n", static_cast<unsigned long long>(s.h));
    const int32_t edges[10] = {-2147483647 - 1, -2147483647, -32769, -32768, -1, 0, 1, 32767, 32768, 2147483647};
    std::printf("sigmoid");
    for (int i = 0; i < 10; ++i)
    {
        std::printf(" %d=%u", edges[i], qSigmoidQ16(edges[i]));
    }
    std::printf("\n");
    Hash w;
    for (int i = 0; i < 2000; ++i)
    {
        w.add(qSigmoidQ16(static_cast<int32_t>(wide32())));
    }
    std::printf("sigmoid random=%016llx\n", static_cast<unsigned long long>(w.h));
}

static void entropy()
{
    for (int t = 0; t < 30; ++t)
    {
        uint32_t m[20];
        const size_t n = 1u + draw(20);
        uint32_t total = 0;
        const int mode = static_cast<int>(draw(3));
        for (size_t i = 0; i < n; ++i)
        {
            m[i] = (mode == 0) ? draw(65537) : ((mode == 1) ? draw(200) : wide32() >> draw(16));
            total += m[i];
        }
        const uint32_t given = (draw(4) == 0) ? draw(100000) : total;
        std::printf("entropy n=%zu mode=%d total=%u entropy=%u\n", n, mode, given, qEntropyQ16(m, n, given));
    }
}

// The reduction qCosineDriftQ16 runs; true when it would empty a norm and
// loop forever.
template<typename T>
static bool cosineHangs(const T* a, const T* b, const size_t n, const int32_t zp)
{
    uint64_t na = 0;
    uint64_t nb = 0;
    for (size_t i = 0; i < n; ++i)
    {
        const int64_t x = static_cast<int64_t>(a[i]) - zp;
        const int64_t y = static_cast<int64_t>(b[i]) - zp;
        na += static_cast<uint64_t>(x * x);
        nb += static_cast<uint64_t>(y * y);
    }
    if (na == 0 || nb == 0)
    {
        return false;
    }
    while (na >= (static_cast<uint64_t>(1) << 31) || nb >= (static_cast<uint64_t>(1) << 31))
    {
        na >>= 2;
        nb >>= 2;
    }
    return na == 0 || nb == 0;
}

template<typename T, size_t N>
static void divergences(const char* name, const int trials)
{
    for (int t = 0; t < trials; ++t)
    {
        T p[N];
        T q[N];
        const int mode = static_cast<int>(draw(7));
        const uint32_t zpKind = draw(4);
        const int32_t top = (sizeof(T) == 1) ? 127 : 32767;
        const int32_t zp = (zpKind == 0) ? -top - 1 : ((zpKind == 1) ? 0 : ((zpKind == 2) ? range(-70000, 70000)
                                                                                         : range(-top - 1, top)));
        for (size_t i = 0; i < N; ++i)
        {
            p[i] = static_cast<T>(range(-top - 1, top));
        }
        for (size_t i = 0; i < N; ++i)
        {
            if (mode == 0)
            {
                q[i] = static_cast<T>(range(-top - 1, top));
            }
            else if (mode == 1)
            {
                q[i] = p[i];
            }
            else if (mode == 2)
            {
                // Disjoint support: mass only where p has none.
                q[i] = static_cast<T>((static_cast<int32_t>(p[i]) > zp) ? -top - 1 : top);
            }
            else if (mode == 3)
            {
                // Opposite about the zero point, where it fits.
                const int32_t o = 2 * zp - static_cast<int32_t>(p[i]);
                q[i] = static_cast<T>((o < -top - 1) ? -top - 1 : ((o > top) ? top : o));
            }
            else if (mode == 4)
            {
                // Half the distance from the zero point.
                const int32_t d = (static_cast<int32_t>(p[i]) - zp) / 2 + zp;
                q[i] = static_cast<T>((d < -top - 1) ? -top - 1 : ((d > top) ? top : d));
            }
            else if (mode == 5)
            {
                q[i] = static_cast<T>((zp < -top - 1) ? -top - 1 : ((zp > top) ? top : zp));
            }
            else
            {
                q[i] = static_cast<T>(range(-3, 3));
            }
        }
        uint32_t scratch[3 * N];
        const uint32_t js = qJensenShannonQ16(p, q, N, zp, scratch);
        const uint32_t jsBack = qJensenShannonQ16(q, p, N, zp, scratch);
        Hash h;
        for (size_t i = 0; i < N; ++i)
        {
            h.add(static_cast<uint32_t>(static_cast<int32_t>(p[i])));
            h.add(static_cast<uint32_t>(static_cast<int32_t>(q[i])));
        }
        std::printf("%s N=%zu mode=%d zp=%d in=%016llx js=%u,%u cosine=", name, N, mode, zp,
                    static_cast<unsigned long long>(h.h), js, jsBack);
        if (cosineHangs(p, q, N, zp))
        {
            std::printf("skip\n");
        }
        else
        {
            std::printf("%u\n", qCosineDriftQ16(p, q, N, zp));
        }
    }
}

// A feature value: any int8, or an int16 within 20000 of the zero point.
template<typename T>
static T feature(const int32_t zp)
{
    if (sizeof(T) == 1)
    {
        return static_cast<T>(range(-128, 127));
    }
    const int32_t v = zp + range(-20000, 20000);
    return static_cast<T>((v < -32768) ? -32768 : ((v > 32767) ? 32767 : v));
}

template<size_t Classes, size_t Features, typename T>
static void tracker(const char* name, const int frames)
{
    typedef QTemporalUncertainty<Classes, Features, T> Tracker;
    const int32_t top = (sizeof(T) == 1) ? 127 : 32767;
    Tracker tr;
    const int32_t pz = (draw(3) == 0) ? range(-top - 1, top) : ((sizeof(T) == 1) ? -128 : 0);
    const int32_t fz = range(-top - 1, top);
    tr.init(pz, fz);
    const bool fitted = draw(2) == 0;
    if (fitted)
    {
        int32_t w[4];
        for (int i = 0; i < 4; ++i)
        {
            w[i] = (draw(8) == 0) ? static_cast<int32_t>(wide32()) : range(-20000, 20000);
        }
        const int32_t b = (draw(8) == 0) ? static_cast<int32_t>(wide32()) : range(-20000, 20000);
        tr.setCombiner(w, b);
        std::printf("%s pz=%d fz=%d combiner %d %d %d %d %d\n", name, pz, fz, w[0], w[1], w[2], w[3], b);
    }
    else
    {
        std::printf("%s pz=%d fz=%d default combiner\n", name, pz, fz);
    }
    T probs[Classes];
    T feats[(Features == 0) ? 1 : Features];
    // int16 features stay within 20000 of their zero point, so no norm
    // reaches 2^31 (see cosineHangs) with up to 5 features.
    static_assert((sizeof(T) == 1) || (Features <= 5), "int16 features: at most 5");
    // A slowly moving stream: each frame changes a few values.
    for (size_t i = 0; i < Classes; ++i)
    {
        probs[i] = static_cast<T>(range(-top - 1, top));
    }
    for (size_t i = 0; i < Features; ++i)
    {
        feats[i] = feature<T>(fz);
    }
    for (int f = 0; f < frames; ++f)
    {
        if (draw(20) == 0)
        {
            tr.reset();
            std::printf("%s reset\n", name);
        }
        const uint32_t changes = draw(4);
        for (uint32_t c = 0; c < changes; ++c)
        {
            const size_t i = draw(static_cast<uint32_t>(Classes));
            probs[i] = static_cast<T>(range(-top - 1, top));
        }
        if (Features != 0)
        {
            const uint32_t fchanges = draw(static_cast<uint32_t>(Features) + 1u);
            for (uint32_t c = 0; c < fchanges; ++c)
            {
                const size_t i = draw(static_cast<uint32_t>(Features));
                feats[i] = feature<T>(fz);
            }
        }
        const bool withFeatures = (Features != 0) && (draw(6) != 0);
        const uint32_t confidenceKind = draw(4);
        const uint32_t confidence = (confidenceKind == 0) ? draw(70000)
                                    : (confidenceKind == 1)
                                        ? static_cast<uint32_t>(0xFFFFFFFEu - draw(3))
                                        : Tracker::kConfidenceFromProbabilities;
        size_t predicted = 99;
        const typename Tracker::Scores s = tr.observe(probs, withFeatures ? feats : nullptr, &predicted, confidence);
        std::printf("%s frame=%d held=%zu f=%d c=%u scores %u %u %u %u predicted=%zu logit=%d score=%u\n", name, f,
                    tr.held, withFeatures ? 1 : 0, confidence, s.disagreement, s.drift, s.flips, s.confidence,
                    predicted, tr.logitQ12(s), tr.score(s));
    }
}

// The combiner at extreme weights and biases, features in range, so the
// logit clamp is reached both ways.
static void logitEdges()
{
    typedef QTemporalUncertainty<2> Tracker;
    const int32_t big = 2147483647;
    const int32_t weights[4][4] = {{big, big, big, big},
                                   {-big - 1, -big - 1, -big - 1, -big - 1},
                                   {big, -big - 1, 1, -1},
                                   {0, 0, 0, 0}};
    const int32_t biases[4] = {big, -big - 1, 0, -1};
    const uint32_t features[4] = {0u, 1u, 32768u, 65536u};
    for (int w = 0; w < 4; ++w)
    {
        Tracker tr;
        tr.setCombiner(weights[w], biases[w]);
        std::printf("logit w=%d", w);
        for (int f = 0; f < 4; ++f)
        {
            Tracker::Scores s;
            s.disagreement = features[f];
            s.drift = features[(f + 1) % 4];
            s.flips = features[(f + 2) % 4];
            s.confidence = features[(f + 3) % 4];
            std::printf(" %d,%u", tr.logitQ12(s), tr.score(s));
        }
        std::printf("\n");
    }
}

int main()
{
    scores<int8_t>("i8", 120);
    scores<int16_t>("i16", 80);
    histogram<2, uint8_t>("2/u8");
    histogram<16, uint8_t>("16/u8");
    histogram<16, uint16_t>("16/u16");
    histogram<256, uint16_t>("256/u16");
    histogram<256, uint32_t>("256/u32");
    quantile();
    gate();
    logs();
    entropy();
    divergences<int8_t, 2>("div i8", 12);
    divergences<int8_t, 10>("div i8", 24);
    divergences<int8_t, 37>("div i8", 12);
    divergences<int16_t, 2>("div i16", 12);
    divergences<int16_t, 3>("div i16", 24);
    divergences<int16_t, 10>("div i16", 12);
    tracker<10, 0, int8_t>("t10x0", 40);
    tracker<10, 8, int8_t>("t10x8", 40);
    tracker<3, 256, int8_t>("t3x256", 30);
    tracker<2, 4, int16_t>("t2x4i16", 40);
    tracker<5, 0, int16_t>("t5x0i16", 30);
    logitEdges();
    return 0;
}
