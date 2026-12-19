// tinymind's QTimeStats, QBandEnergies and their band-table builders
// (cpp/qfeatures.hpp). Time statistics over window lengths 2 to 16384 (odd
// ones too) and output Q formats 0 to 14, on fifteen signals: silence, a
// one-LSB impulse, quiet and full-scale noise, the rails, a sawtooth, one
// value, one outlier at either rail, a ramp with samples equal to the mean,
// a skewed signal; then sparse impulses. Band energies over frame lengths 4 to 1024 with built
// tables, then with random ones (window, band layout, summary range, one of
// them empty). Then the edge builders. Integer test signals only, so no libm
// beyond the builders'. tests/golden/qfeatures/stdout.txt is this program's
// output, and tests/qfeatures_sweep.rs computes the same in Rust.
#include <cstddef>
#include <cstdint>
#include <cstdio>

#define TINYMIND_ENABLE_FLOAT 1
#define TINYMIND_ENABLE_STD 1
#include "qcalibration.hpp"
#include "qfeatures.hpp"

static uint32_t gState = 27;

static uint32_t next()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

static int16_t nextI16()
{
    return static_cast<int16_t>(static_cast<uint16_t>(next() >> 16));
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

static const int kSignals = 15;

template<std::size_t N>
static void makeSignal(int s, int16_t* x)
{
    for (std::size_t n = 0; n < N; ++n)
    {
        int32_t v = 0;
        switch (s)
        {
        case 0: v = 0; break;
        case 1: v = (n == N / 2) ? 1 : 0; break;
        case 2: v = static_cast<int32_t>(next() >> 30) - 2; break;
        case 3: v = nextI16(); break;
        case 4: v = ((next() >> 31) != 0u) ? 32767 : -32768; break;
        case 5:
        {
            const std::size_t p = (N >= 8) ? N / 8 : 2;
            v = static_cast<int32_t>((n % p) * 6000 / p) - 3000;
            break;
        }
        case 6: v = ((n / 4) % 2 == 0) ? 3 : -3; break;
        case 7: v = 1000; break;
        case 8: v = -32768; break;
        case 9: v = (n == N - 1) ? 32767 : -32768; break;
        case 10: v = (n == 0) ? -32768 : 32767; break;
        case 11: v = (n % 2 == 0) ? 32767 : -32768; break;
        case 12: v = static_cast<int32_t>(next() >> 22) - 31000; break;
        case 13: v = static_cast<int32_t>(static_cast<int32_t>(n % 9) - 4) * 300; break;
        default:
        {
            const int32_t r = static_cast<int32_t>(next() >> 24);
            v = -((r * r) >> 2);
            break;
        }
        }
        x[n] = static_cast<int16_t>(v);
    }
}

template<std::size_t N, int Frac>
static void timeStats()
{
    static int16_t x[N];
    for (int s = 0; s < kSignals; ++s)
    {
        makeSignal<N>(s, x);
        tinymind::QTimeStatsResult r;
        const tinymind::QTimeStats<N, Frac> stats;
        stats.forward(x, r);
        std::printf("stats n=%zu q=%d signal=%d mean=%d rms=%d stddev=%d peak=%d p2p=%d crest=%d skew=%d kurt=%d "
                    "crossings=%u\n",
                    N, Frac, s, r.mean, r.rms, r.stddev, r.peak, r.peak_to_peak, r.crest, r.skewness, r.kurtosis,
                    static_cast<unsigned>(r.zero_crossings));
    }
}

// One to four impulses of any size in a silent window: a kurtosis near N,
// large enough for the last bits of the 31-bit moment ratios to show.
template<std::size_t N, int Frac>
static void sparseStats()
{
    static int16_t x[N];
    for (int s = 0; s < 40; ++s)
    {
        for (std::size_t n = 0; n < N; ++n)
        {
            x[n] = 0;
        }
        for (int k = 0; k <= s % 4; ++k)
        {
            const std::size_t at = (next() >> 16) % N;
            x[at] = nextI16();
        }
        tinymind::QTimeStatsResult r;
        const tinymind::QTimeStats<N, Frac> stats;
        stats.forward(x, r);
        std::printf("stats sparse=%d crest=%d skew=%d kurt=%d\n", s, r.crest, r.skewness, r.kurtosis);
    }
}

template<std::size_t N, std::size_t Bands, int Frac>
static void runFrames(const char* name, const tinymind::QBandEnergies<N, Bands, Frac>& layer)
{
    static tinymind::QSpectrumWorkspace<N> workspace;
    int16_t frame[N];
    for (int s = 0; s < kSignals; ++s)
    {
        makeSignal<N>(s, frame);
        int16_t out[Bands];
        tinymind::QSpectralSummary summary;
        layer.forward(frame, out, summary, workspace);
        std::printf("bands %s signal=%d out=", name, s);
        for (std::size_t m = 0; m < ((Bands < 4) ? Bands : 4); ++m)
        {
            std::printf("%s%d", (m == 0) ? "" : ",", out[m]);
        }
        std::printf(" hash=%08x broadband=%d peak=%u centroid=%u\n", hashBytes(out, sizeof(out)), summary.broadband,
                    static_cast<unsigned>(summary.peak_bin), static_cast<unsigned>(summary.centroid));
    }
}

template<std::size_t N, std::size_t Bands, int Frac>
static void built(const char* name, uint16_t first, uint16_t last, int16_t logFloor)
{
    static int16_t window[N];
    static int16_t twiddleCos[N / 2];
    static int16_t twiddleSin[N / 2];
    uint16_t edges[Bands + 1];
    uint16_t start[Bands];
    uint16_t length[Bands];
    tinymind::buildQHannWindow(N, window);
    tinymind::buildQFFTTwiddles(N, twiddleCos, twiddleSin);
    tinymind::buildQLogSpacedBandEdges(1, N / 2 + 1, Bands, edges);
    tinymind::buildQBandsFromEdges(edges, Bands, start, length);
    std::printf("tables %s start=%08x length=%08x\n", name, hashBytes(start, sizeof(start)),
                hashBytes(length, sizeof(length)));
    const tinymind::QBandEnergies<N, Bands, Frac> layer = {window, twiddleCos, twiddleSin, start,   length,
                                                           first,  last,       logFloor};
    runFrames<N, Bands, Frac>(name, layer);
}

template<std::size_t N, std::size_t Bands, int Frac>
static void randomTables(const char* name, bool emptyRange)
{
    static int16_t window[N];
    static int16_t twiddleCos[N / 2];
    static int16_t twiddleSin[N / 2];
    uint16_t start[Bands];
    uint16_t length[Bands];
    tinymind::buildQFFTTwiddles(N, twiddleCos, twiddleSin);
    for (std::size_t n = 0; n < N; ++n)
    {
        window[n] = nextI16();
    }
    window[0] = -32768;
    const uint32_t bins = static_cast<uint32_t>(N / 2 + 1);
    for (std::size_t m = 0; m < Bands; ++m)
    {
        start[m] = static_cast<uint16_t>((next() >> 16) % bins);
        length[m] = static_cast<uint16_t>((next() >> 16) % (bins - start[m] + 1));
    }
    uint16_t first = static_cast<uint16_t>((next() >> 16) % bins);
    uint16_t last = static_cast<uint16_t>(first + (next() >> 16) % (bins - first));
    if (emptyRange)
    {
        first = static_cast<uint16_t>(N / 2);
        last = 0;
    }
    std::printf("tables %s random start=%08x length=%08x first=%u last=%u\n", name, hashBytes(start, sizeof(start)),
                hashBytes(length, sizeof(length)), static_cast<unsigned>(first), static_cast<unsigned>(last));
    const tinymind::QBandEnergies<N, Bands, Frac> layer = {window, twiddleCos, twiddleSin, start,         length,
                                                           first,  last,       static_cast<int16_t>(-32768)};
    runFrames<N, Bands, Frac>(name, layer);
}

template<std::size_t Count>
static void printEdges(const char* what, const uint16_t* edges)
{
    std::printf("%s", what);
    for (std::size_t i = 0; i < Count; ++i)
    {
        std::printf("%s%u", (i == 0) ? " " : ",", static_cast<unsigned>(edges[i]));
    }
    std::printf("\n");
}

template<std::size_t Bands>
static void logSpaced()
{
    for (uint32_t first = 1; first < 40; first = first * 2 + 1)
    {
        for (uint32_t end = first + Bands; end < 60000; end = end * 3 + 1)
        {
            uint16_t edges[Bands + 1];
            tinymind::buildQLogSpacedBandEdges(first, end, Bands, edges);
            printEdges<Bands + 1>("log", edges);
        }
    }
}

static void fromHz(std::size_t fft, double rate)
{
    static const double kHz[10] = {-5.0, 0.0, 10.0, 12.5, 12.6, 99.9, 100.0, 1600.0, 1600.1, 99999.0};
    uint16_t edges[10];
    tinymind::buildQBandEdgesFromHz(fft, rate, kHz, 10, edges);
    printEdges<10>("hz", edges);
    uint16_t start[9];
    uint16_t length[9];
    tinymind::buildQBandsFromEdges(edges, 9, start, length);
    printEdges<9>("start", start);
    printEdges<9>("length", length);
}

int main()
{
    timeStats<2, 0>();
    timeStats<2, 14>();
    timeStats<3, 8>();
    timeStats<7, 14>();
    timeStats<64, 8>();
    timeStats<255, 8>();
    timeStats<256, 8>();
    timeStats<1000, 11>();
    timeStats<16383, 0>();
    timeStats<16384, 14>();
    sparseStats<16384, 14>();

    randomTables<16, 5, 8>("rand16", false);
    randomTables<16, 3, 0>("rand16-empty", true);
    randomTables<64, 7, 14>("rand64", false);

    built<4, 2, 8>("n4", 0, 2, -32768);
    built<64, 10, 8>("n64", 1, 32, -1500);
    built<256, 8, 8>("n256", 1, 128, -32768);
    built<256, 32, 0>("n256-q0", 5, 60, -128);
    built<512, 16, 14>("n512-q14", 0, 256, -32768);
    built<1024, 20, 8>("n1024", 2, 511, 32767);

    logSpaced<1>();
    logSpaced<3>();
    logSpaced<8>();
    logSpaced<33>();
    fromHz(256, 3200.0);
    fromHz(1024, 44100.0);
    fromHz(4, 8.0);

    // An edge table with bands that do not increase.
    const uint16_t edges[5] = {1, 4, 4, 2, 65535};
    uint16_t start[4];
    uint16_t length[4];
    tinymind::buildQBandsFromEdges(edges, 4, start, length);
    printEdges<4>("start", start);
    printEdges<4>("length", length);
    return 0;
}
