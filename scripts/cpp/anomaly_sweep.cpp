// tinymind's QKMeansAnomaly, QKMeansAnomalyTrainer, QDiagGaussianAnomaly,
// buildQDiagGaussianAnomaly, QGaussianAnomaly, buildQGaussianAnomaly,
// QReconstructionError and buildQReconstructionError
// (cpp/qanomaly.hpp) on random tables and sample
// streams: scores on direct random tables (weighted, unweighted, unused
// clusters, distances past 2^32); the trainer's state and scores after
// learning clustered streams with different step caps and with feature
// weighting on and off, including the edge cases (calibrating before any
// sample, fewer samples than clusters, learning after calibration); the
// Gaussian scores on random tables and on tables built from random float fits
// (the full-covariance one also with squared rows past its 2^54 cap, a shift
// of 0, a saturating bias, offsets clamped to +-2^30 and a singular
// covariance); reconstruction errors of int8 and int16 values, from perfect
// copies to the largest difference the grids allow, around every edge of
// score(sum, count), and the multipliers built from random and refused scales.
// tests/golden/qanomaly/stdout.txt is this program's output, and
// tests/qanomaly_sweep.rs computes the same in Rust.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <limits>

#define TINYMIND_ENABLE_FLOAT 1
#define TINYMIND_ENABLE_STD 1
#include "qanomaly.hpp"

static uint32_t gState = 1;

static uint32_t next()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

static int8_t nextI8()
{
    return static_cast<int8_t>(static_cast<uint8_t>(next() >> 24));
}

static uint16_t nextU16()
{
    return static_cast<uint16_t>(next() >> 16);
}

static uint32_t nextU32()
{
    const uint32_t high = next() >> 16;
    return (high << 16) | (next() >> 16);
}

// Uniform in [0, 1).
static double nextUnit()
{
    return static_cast<double>(next() >> 8) / 16777216.0;
}

static int8_t clampI8(int32_t v)
{
    return static_cast<int8_t>((v < -128) ? -128 : ((v > 127) ? 127 : v));
}

static uint32_t hashBytes(const void* data, std::size_t n, uint32_t hash = 0x811C9DC5u)
{
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i)
    {
        hash ^= p[i];
        hash *= 0x01000193u;
    }
    return hash;
}

// A sample: extreme, or random.
template<std::size_t F>
static void drawSample(int8_t* x, int kind)
{
    for (std::size_t f = 0; f < F; ++f)
    {
        x[f] = (kind == 0) ? static_cast<int8_t>(-128) : ((kind == 1) ? static_cast<int8_t>(127) : nextI8());
    }
}

template<std::size_t F, std::size_t K>
static void directKMeans(const char* name)
{
    int8_t centroids[K][F];
    uint32_t inv[K];
    uint16_t weights[F];
    for (int trial = 0; trial < 4; ++trial)
    {
        for (std::size_t k = 0; k < K; ++k)
        {
            for (std::size_t f = 0; f < F; ++f)
            {
                centroids[k][f] = nextI8();
            }
            const uint32_t r = next() >> 29;
            // Unused, the largest, small (so a distance past 2^32 can still
            // score below INT32_MAX), or any.
            inv[k] = (r == 0) ? 0u : ((r == 1) ? UINT32_MAX : ((r == 2) ? (next() >> 22) : nextU32()));
        }
        for (std::size_t f = 0; f < F; ++f)
        {
            weights[f] = (trial == 3) ? static_cast<uint16_t>(65535) : nextU16();
        }
        const bool weighted = (trial % 2) == 1;
        const tinymind::QKMeansAnomaly<F, K> model = {&centroids[0][0], inv, weighted ? weights : nullptr};
        std::printf("kmeans %s trial=%d weighted=%d scores=", name, trial, weighted ? 1 : 0);
        for (int s = 0; s < 12; ++s)
        {
            int8_t x[F];
            drawSample<F>(x, s);
            std::printf("%s%d", (s == 0) ? "" : ",", model.score(x));
        }
        std::printf("\n");
    }
}

// Clustered stream: one of K centers (drawn once per run) plus noise whose
// spread differs per feature, so the feature weights differ. Feature 1 never
// moves (variance 0: the largest weight); with 512 or more features feature 0
// swings across the whole range and the rest barely move (a weight below 0.5
// for feature 0, clamped to 1). A
// constant stream (every center equal, no noise) makes every distance a tie.
template<std::size_t F, std::size_t K>
struct Stream
{
    int8_t centers[K][F];
    int spread[F];

    void init(bool constant)
    {
        const int8_t common = static_cast<int8_t>(static_cast<int32_t>(nextI8()) / 2);
        for (std::size_t k = 0; k < K; ++k)
        {
            for (std::size_t f = 0; f < F; ++f)
            {
                centers[k][f] = constant ? common : static_cast<int8_t>(static_cast<int32_t>(nextI8()) / 2);
            }
        }
        for (std::size_t f = 0; f < F; ++f)
        {
            if (constant || f == 1)
            {
                spread[f] = 0;
            }
            else if (F >= 512)
            {
                spread[f] = (f == 0) ? 127 : 1;
            }
            else
            {
                spread[f] = 1 + static_cast<int>(next() >> 28);
            }
        }
    }

    void draw(int8_t* x)
    {
        const std::size_t k = (next() >> 16) % K;
        for (std::size_t f = 0; f < F; ++f)
        {
            const int32_t noise = static_cast<int32_t>((next() >> 16) % static_cast<uint32_t>(2 * spread[f] + 1)) - spread[f];
            x[f] = clampI8(static_cast<int32_t>(centers[k][f]) + noise);
        }
    }
};

template<std::size_t F, std::size_t K>
static void printTrainer(const char* name, int run, const tinymind::QKMeansAnomalyTrainer<F, K>& t)
{
    std::printf("trainer %s run=%d seeded=%zu counts=", name, run, t.seededClusters());
    for (std::size_t k = 0; k < K; ++k)
    {
        std::printf("%s%u", (k == 0) ? "" : ",", static_cast<unsigned>(t.learnCount(k)));
    }
    std::printf(" calibration=");
    for (std::size_t k = 0; k < K; ++k)
    {
        std::printf("%s%u", (k == 0) ? "" : ",", static_cast<unsigned>(t.calibrationCount(k)));
    }
    uint32_t hash = 0x811C9DC5u;
    for (std::size_t k = 0; k < K; ++k)
    {
        hash = hashBytes(t.centroid(k), F, hash);
    }
    std::printf(" centroids=%08x weights=", hash);
    for (std::size_t f = 0; f < ((F > 8) ? 8 : F); ++f)
    {
        std::printf("%s%u", (f == 0) ? "" : ",", static_cast<unsigned>(t.featureWeight(f)));
    }
    uint32_t weightHash = 0x811C9DC5u;
    for (std::size_t f = 0; f < F; ++f)
    {
        const uint16_t w = t.featureWeight(f);
        weightHash = hashBytes(&w, sizeof(w), weightHash);
    }
    std::printf(" weight_hash=%08x", weightHash);
    const tinymind::QKMeansAnomaly<F, K> model = t.model();
    std::printf(" inv=");
    for (std::size_t k = 0; k < K; ++k)
    {
        std::printf("%s%u", (k == 0) ? "" : ",", model.inv_radius_sq[k]);
    }
    std::printf("\n");
}

template<std::size_t F, std::size_t K>
static void trainers(const char* name)
{
    static const uint16_t caps[4] = {65535, 0, 5, 40};
    for (int run = 0; run < 9; ++run)
    {
        Stream<F, K> stream;
        stream.init(run == 8);
        static tinymind::QKMeansAnomalyTrainer<F, K> t;
        t.reset();
        if (run != 0)
        {
            t.setMaximumCount(caps[run % 4]);
        }
        t.setFeatureWeighting(run < 4 || run >= 6);
        const int learnCount = (run == 5) ? static_cast<int>(K / 2) : 50 + 37 * run;
        int8_t x[F];
        if (run == 7)
        {
            // Calibrating before any sample is learned changes nothing.
            stream.draw(x);
            t.calibrate(x);
            printTrainer<F, K>(name, run, t);
            t.reset();
        }
        for (int i = 0; i < learnCount; ++i)
        {
            stream.draw(x);
            t.learn(x);
        }
        for (int i = 0; i < 40 + 3 * run; ++i)
        {
            stream.draw(x);
            t.calibrate(x);
        }
        // Ignored once frozen.
        stream.draw(x);
        t.learn(x);
        printTrainer<F, K>(name, run, t);
        const tinymind::QKMeansAnomaly<F, K> model = t.model();
        std::printf("trainer %s run=%d scores=", name, run);
        for (int s = 0; s < 16; ++s)
        {
            if (s < 8)
            {
                stream.draw(x);
            }
            else
            {
                drawSample<F>(x, s - 8);
            }
            std::printf("%s%d", (s == 0) ? "" : ",", model.score(x));
        }
        std::printf("\n");
    }
}

template<std::size_t F, std::size_t K>
static void gaussians(const char* name)
{
    int8_t means[K][F] = {};
    uint32_t precision[K][F] = {};
    int32_t bias[K] = {};
    for (int trial = 0; trial < 6; ++trial)
    {
        if (trial < 3)
        {
            for (std::size_t k = 0; k < K; ++k)
            {
                for (std::size_t f = 0; f < F; ++f)
                {
                    means[k][f] = nextI8();
                    precision[k][f] = (trial == 2) ? UINT32_MAX : nextU32();
                }
                bias[k] = (trial == 1) ? static_cast<int32_t>(nextU32()) : static_cast<int32_t>(next() >> 20) - 2048;
            }
            if (trial == 2)
            {
                bias[0] = INT32_MIN;
            }
        }
        else
        {
            double fm[K][F];
            double fv[K][F];
            double fw[K];
            const float scale = static_cast<float>(0.01 + nextUnit());
            const int32_t zp = static_cast<int32_t>(next() >> 26) - 32;
            double total = 0.0;
            for (std::size_t k = 0; k < K; ++k)
            {
                for (std::size_t f = 0; f < F; ++f)
                {
                    fm[k][f] = (nextUnit() - 0.5) * 300.0 * scale;
                    // Some variances far below the floor, some large.
                    const double u = nextUnit();
                    fv[k][f] = (u < 0.2) ? 1e-9 : u * u * 400.0 * static_cast<double>(scale) * scale;
                }
                fw[k] = 0.05 + nextUnit();
                total += fw[k];
            }
            for (std::size_t k = 0; k < K; ++k)
            {
                fw[k] /= total;
            }
            const double floorLsb2 = (trial == 5) ? 0.0001 : 0.25;
            if (!tinymind::buildQDiagGaussianAnomaly(K, F, &fm[0][0], &fv[0][0], fw, scale, zp, floorLsb2,
                                                     &means[0][0], &precision[0][0], bias))
            {
                std::printf("gaussian %s trial=%d refused\n", name, trial); // never: every fit is finite
            }
            std::printf("gaussian %s trial=%d built means=%08x precision=%08x bias=", name, trial,
                        hashBytes(means, sizeof(means)), hashBytes(precision, sizeof(precision)));
            for (std::size_t k = 0; k < K; ++k)
            {
                std::printf("%s%d", (k == 0) ? "" : ",", bias[k]);
            }
            std::printf("\n");
        }
        const tinymind::QDiagGaussianAnomaly<F, K> model = {&means[0][0], &precision[0][0], bias};
        std::printf("gaussian %s trial=%d scores=", name, trial);
        for (int s = 0; s < 12; ++s)
        {
            int8_t x[F];
            drawSample<F>(x, s);
            std::printf("%s%d", (s == 0) ? "" : ",", model.score(x));
        }
        std::printf("\n");
    }
}

// The full-covariance Gaussian: trials 0-2 on random tables (shifts 0 to 63,
// entries and offsets at their extremes so squared rows pass the 2^54 cap, a
// bias that saturates), 3-5 built from random fits (3 a
// usual fit, 4 means far off the grid so the offsets clamp, 5 a rank-one
// covariance without regularization). The builder writes into temporaries,
// so a refused build keeps the previous tables. Large shapes run trials 0-2
// only (their fits would not fit a device's RAM in the shared Rust sweep).
template<std::size_t F, std::size_t K, int Trials = 6>
static void fullGaussians(const char* name)
{
    constexpr std::size_t W = tinymind::QGaussianAnomaly<F, K>::WhiteningSize;
    static int16_t whitening[K][W];
    int32_t offset[K][F];
    uint8_t shift[K];
    int32_t bias[K];
    for (int trial = 0; trial < Trials; ++trial)
    {
        if (trial < 3)
        {
            for (std::size_t k = 0; k < K; ++k)
            {
                for (std::size_t e = 0; e < W; ++e)
                {
                    const uint32_t r = next();
                    whitening[k][e] = (trial == 2) ? static_cast<int16_t>((r >> 31) ? -32767 : 32767)
                                                   : static_cast<int16_t>(static_cast<int16_t>(r >> 16) / 16);
                }
                for (std::size_t f = 0; f < F; ++f)
                {
                    const uint32_t r = next();
                    offset[k][f] = (trial == 2) ? ((r >> 31) ? -1073741824 : 1073741824)
                                                : static_cast<int32_t>(r >> 12) - 524288;
                }
                const uint32_t r = next();
                // Trial 0 within the builder's range (shifts 1 to 53), 1 any
                // shift up to 63, 2 large shifts that bring capped rows back
                // into range.
                shift[k] = static_cast<uint8_t>((trial == 0) ? 20u + (r >> 27) : ((trial == 1) ? (r >> 26) : 33u + (r >> 27)));
                bias[k] = (trial == 1) ? static_cast<int32_t>(nextU32()) : static_cast<int32_t>(next() >> 20) - 2048;
            }
            if (trial == 1)
            {
                shift[0] = 0;
            }
            if (trial == 2)
            {
                bias[0] = INT32_MAX;
            }
        }
        else
        {
            static double fm[K][F];
            static double fc[K][F][F];
            static double a[F][F];
            double fw[K];
            const float scale = static_cast<float>(0.01 + nextUnit());
            const int32_t zp = static_cast<int32_t>(next() >> 26) - 32;
            double total = 0.0;
            for (std::size_t k = 0; k < K; ++k)
            {
                for (std::size_t f = 0; f < F; ++f)
                {
                    fm[k][f] = (nextUnit() - 0.5) * ((trial == 4) ? 1e12 : 200.0) * scale;
                }
                // Sigma = A A^T / F plus a little on the diagonal, or (trial
                // 5) v v^T with v the first column of A.
                for (std::size_t i = 0; i < F; ++i)
                {
                    for (std::size_t j = 0; j < F; ++j)
                    {
                        a[i][j] = (nextUnit() - 0.5) * 20.0 * scale;
                    }
                }
                for (std::size_t i = 0; i < F; ++i)
                {
                    for (std::size_t j = 0; j < F; ++j)
                    {
                        double v = 0.0;
                        if (trial == 5)
                        {
                            v = a[i][0] * a[j][0];
                        }
                        else
                        {
                            for (std::size_t m = 0; m < F; ++m)
                            {
                                v += a[i][m] * a[j][m];
                            }
                            v /= static_cast<double>(F);
                            if (i == j)
                            {
                                v += nextUnit() * scale * scale;
                            }
                        }
                        fc[k][i][j] = v;
                    }
                }
                fw[k] = 0.05 + nextUnit();
                total += fw[k];
            }
            for (std::size_t k = 0; k < K; ++k)
            {
                fw[k] /= total;
            }
            const double reg = (trial == 5) ? 0.0 : 0.01;
            static double workspace[F * (F + 1)];
            static int16_t w2[K][W];
            int32_t o2[K][F];
            uint8_t s2[K];
            int32_t b2[K];
            if (tinymind::buildQGaussianAnomaly(K, F, &fm[0][0], &fc[0][0][0], fw, scale, zp, reg, workspace,
                                                &w2[0][0], &o2[0][0], s2, b2))
            {
                std::memcpy(whitening, w2, sizeof(whitening));
                std::memcpy(offset, o2, sizeof(offset));
                std::memcpy(shift, s2, sizeof(shift));
                std::memcpy(bias, b2, sizeof(bias));
                std::printf("fullgaussian %s trial=%d built whitening=%08x offset=%08x shift=", name, trial,
                            hashBytes(whitening, sizeof(whitening)), hashBytes(offset, sizeof(offset)));
                for (std::size_t k = 0; k < K; ++k)
                {
                    std::printf("%s%u", (k == 0) ? "" : ",", static_cast<unsigned>(shift[k]));
                }
                std::printf(" bias=");
                for (std::size_t k = 0; k < K; ++k)
                {
                    std::printf("%s%d", (k == 0) ? "" : ",", bias[k]);
                }
                std::printf("\n");
            }
            else
            {
                std::printf("fullgaussian %s trial=%d refused\n", name, trial);
            }
        }
        const tinymind::QGaussianAnomaly<F, K> model = {&whitening[0][0], &offset[0][0], shift, bias};
        std::printf("fullgaussian %s trial=%d scores=", name, trial);
        for (int s = 0; s < 12; ++s)
        {
            int8_t x[F];
            drawSample<F>(x, s);
            std::printf("%s%d", (s == 0) ? "" : ",", model.score(x));
        }
        std::printf("\n");
    }
}

template<typename T>
static T nextValue()
{
    const uint32_t r = next();
    return (sizeof(T) == 1) ? static_cast<T>(static_cast<int8_t>(static_cast<uint8_t>(r >> 24)))
                            : static_cast<T>(static_cast<int16_t>(static_cast<uint16_t>(r >> 16)));
}

// Reconstruction errors of N values: the extreme grids and multipliers, then
// random ones, each on the two extreme samples, a random one and three
// outputs within three steps of a perfect copy.
template<typename T, std::size_t N>
static void reconstructions(const char* name)
{
    static T x[N];
    static T y[N];
    const int32_t hi = std::numeric_limits<T>::max();
    const int32_t lo = std::numeric_limits<T>::min();
    for (int trial = 0; trial < 8; ++trial)
    {
        const uint32_t high = next() >> 9;
        const int32_t drawn = static_cast<int32_t>(high >> (next() >> 29)) + 1;
        tinymind::QReconstructionError<T> model;
        model.multiplier = (trial == 0) ? (1 << 20) : ((trial == 1) ? 1 : ((trial == 2) ? (1 << 23) : drawn));
        const int32_t zx = nextValue<T>();
        const int32_t zy = nextValue<T>();
        model.input_zero_point = (trial == 2) ? hi : zx;
        model.output_zero_point = (trial == 2) ? lo : zy;
        uint64_t sums[6];
        unsigned scores[6];
        for (int s = 0; s < 6; ++s)
        {
            for (std::size_t i = 0; i < N; ++i)
            {
                if (s < 2)
                {
                    x[i] = static_cast<T>((s == 0) ? lo : hi);
                    y[i] = static_cast<T>((s == 0) ? hi : lo);
                    continue;
                }
                x[i] = nextValue<T>();
                y[i] = nextValue<T>();
                if (s > 2)
                {
                    const int64_t copy = ((static_cast<int64_t>(x[i] - model.input_zero_point) * model.multiplier) >> 20) +
                                         model.output_zero_point + static_cast<int32_t>(next() >> 16) % 7 - 3;
                    y[i] = static_cast<T>((copy < lo) ? lo : ((copy > hi) ? hi : copy));
                }
            }
            sums[s] = model.squaredError(x, y, N);
            scores[s] = model.score(x, y, N);
        }
        std::printf("reconstruction %s n=%u trial=%d model=%d,%d,%d sums=", name, static_cast<unsigned>(N), trial,
                    model.multiplier, model.input_zero_point, model.output_zero_point);
        for (int s = 0; s < 6; ++s)
        {
            std::printf("%s%llu", (s == 0) ? "" : ",", static_cast<unsigned long long>(sums[s]));
        }
        std::printf(" scores=");
        for (int s = 0; s < 6; ++s)
        {
            std::printf("%s%u", (s == 0) ? "" : ",", scores[s]);
        }
        std::printf("\n");
    }
}

// score(sum, count): around the saturation, around the smallest sum that
// gives a random root, and on random sums.
template<typename T>
static void reconstructionSums(const char* name)
{
    static const uint32_t counts[8] = {0u, 1u, 2u, 3u, 64u, 784u, 1u << 25, UINT32_MAX};
    const int shift = (sizeof(T) == 1) ? 8 : 0;
    for (const uint32_t count : counts)
    {
        const uint64_t limit = static_cast<uint64_t>(count) << (32 - shift);
        std::printf("reconstruction %s sums count=%u scores=", name, count);
        std::printf("%u,%u,%u,%u", static_cast<unsigned>(tinymind::QReconstructionError<T>::score(0u, count)),
                    static_cast<unsigned>(tinymind::QReconstructionError<T>::score(limit - 1u, count)),
                    static_cast<unsigned>(tinymind::QReconstructionError<T>::score(limit, count)),
                    static_cast<unsigned>(tinymind::QReconstructionError<T>::score(UINT64_MAX, count)));
        for (int i = 0; i < 6; ++i)
        {
            const uint64_t root = (next() >> 16) >> (2 * i);
            // root * root * count stays below 2^64.
            const uint64_t smallest = ((root * root * count - ((count != 0u) ? 1u : 0u)) >> shift) + 1u;
            std::printf(",%u,%u", static_cast<unsigned>(tinymind::QReconstructionError<T>::score(smallest - 1u, count)),
                        static_cast<unsigned>(tinymind::QReconstructionError<T>::score(smallest, count)));
        }
        for (int i = 0; i < 4; ++i)
        {
            const uint64_t high = nextU32();
            const uint64_t sum = ((high << 32) | nextU32()) >> (8 * i);
            std::printf(",%u", static_cast<unsigned>(tinymind::QReconstructionError<T>::score(sum, count)));
        }
        std::printf("\n");
    }
}

// A total carried over three windows, from 0 and from near the end of 64 bits,
// where it stops, and its scores for counts on both sides of 2^32.
template<typename T>
static void reconstructionTotals(const char* name)
{
    static const uint64_t counts[7] = {48u, UINT32_MAX, static_cast<uint64_t>(UINT32_MAX) + 1u, (static_cast<uint64_t>(1) << 33) + 5u,
                                       static_cast<uint64_t>(3) << 40, UINT64_MAX - 1u, UINT64_MAX};
    for (int trial = 0; trial < 8; ++trial)
    {
        tinymind::QReconstructionError<T> model;
        model.multiplier = 1 << (20 + trial % 4);
        model.input_zero_point = nextValue<T>();
        model.output_zero_point = nextValue<T>();
        const uint64_t high = nextU32();
        const uint64_t drawn = (high << 32) | nextU32();
        uint64_t total = (trial == 0) ? 0u : ((trial % 2 == 0) ? drawn : (UINT64_MAX - (drawn >> (20 + trial))));
        std::printf("reconstruction %s total trial=%d from=%llu totals=", name, trial, static_cast<unsigned long long>(total));
        for (int window = 0; window < 3; ++window)
        {
            T x[16];
            T y[16];
            for (int i = 0; i < 16; ++i)
            {
                x[i] = nextValue<T>();
                y[i] = nextValue<T>();
            }
            total = model.squaredError(x, y, 16u, total);
            std::printf("%s%llu", (window == 0) ? "" : ",", static_cast<unsigned long long>(total));
        }
        std::printf(" scores=");
        for (int c = 0; c < 7; ++c)
        {
            std::printf("%s%u", (c == 0) ? "" : ",", static_cast<unsigned>(tinymind::QReconstructionError<T>::score(total, counts[c])));
        }
        std::printf("\n");
    }
}

static void buildReconstruction(int n, float a, float b)
{
    tinymind::QReconstructionError<int8_t> narrow = {0, 0, 0};
    tinymind::QReconstructionError<int16_t> wide = {0, 0, 0};
    const bool built = tinymind::buildQReconstructionError(a, -128, b, 127, narrow);
    if (tinymind::buildQReconstructionError(a, -32768, b, 32767, wide) != built ||
        wide.multiplier != narrow.multiplier)
    {
        std::printf("the int8 and int16 builders differ\n");
    }
    if (built)
    {
        std::printf("reconstruction build %d multiplier=%d\n", n, narrow.multiplier);
    }
    else
    {
        std::printf("reconstruction build %d refused\n", n);
    }
}

static void reconstructionBuilds()
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float largest = std::numeric_limits<float>::max();
    const float above8 = std::nextafter(8.0f, 9.0f);
    const float below = std::nextafter(std::ldexp(1.0f, -21), 0.0f);
    const float edges[][2] = {{8.0f, 1.0f},  {above8, 1.0f}, {std::ldexp(1.0f, -21), 1.0f},
                              {below, 1.0f}, {0.0f, 1.0f},   {1.0f, 0.0f},
                              {-1.0f, 1.0f}, {1.0f, -1.0f},  {inf, 1.0f},
                              {1.0f, inf},   {nan, 1.0f},    {1.0f, nan},
                              {tiny, tiny},  {largest, largest}, {tiny, largest},
                              {largest, tiny}};
    int n = 0;
    for (const auto& e : edges)
    {
        buildReconstruction(n++, e[0], e[1]);
    }
    for (int i = 0; i < 64; ++i)
    {
        const float a = static_cast<float>(0.5 + nextUnit());
        const int exponent = static_cast<int>(next() >> 27) - 26;
        const float b = static_cast<float>(0.5 + nextUnit());
        buildReconstruction(n++, std::ldexp(a, exponent), b);
    }
}

int main()
{
    directKMeans<1, 1>("1x1");
    directKMeans<4, 3>("4x3");
    directKMeans<7, 2>("7x2");
    directKMeans<32, 8>("32x8");
    trainers<1, 1>("1x1");
    trainers<4, 3>("4x3");
    trainers<7, 2>("7x2");
    trainers<32, 8>("32x8");
    trainers<600, 2>("600x2");
    gaussians<1, 1>("1x1");
    gaussians<4, 3>("4x3");
    gaussians<32, 2>("32x2");
    fullGaussians<1, 1>("1x1");
    fullGaussians<2, 1>("2x1");
    fullGaussians<3, 2>("3x2");
    fullGaussians<8, 3>("8x3");
    fullGaussians<32, 1>("32x1");
    fullGaussians<255, 1, 3>("255x1");
    reconstructions<int8_t, 1>("int8");
    reconstructions<int8_t, 7>("int8");
    reconstructions<int8_t, 64>("int8");
    reconstructions<int8_t, 784>("int8");
    reconstructions<int16_t, 1>("int16");
    reconstructions<int16_t, 7>("int16");
    reconstructions<int16_t, 64>("int16");
    reconstructions<int16_t, 784>("int16");
    reconstructionSums<int8_t>("int8");
    reconstructionSums<int16_t>("int16");
    reconstructionTotals<int8_t>("int8");
    reconstructionTotals<int16_t>("int16");
    gState = 2;
    reconstructionBuilds();
    return 0;
}
