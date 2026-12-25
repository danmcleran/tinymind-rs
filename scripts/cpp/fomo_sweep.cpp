// tinymind (C++) v25.0's FOMO centroid decoder (qfomo.hpp, #372):
// QFomoDecoder over grids from 1x1 to 64x48, 2 to 6 classes and 1 to 10
// detections kept.
//
// Each case runs 12 trials. A trial draws a score map in one of four modes
// (uniform random scores; foreground blobs on a background; scores from a
// five-value set, so classes and groups tie; every foreground score -128, so
// with a threshold of -128 the groups have no weight and take the plain
// centroid), a threshold (-128, -64, 0, 50 or random), a minimum group size
// (1 to 3) and 4- or 8-connectivity, then prints every detection.
// tests/fomo_sweep.rs draws the same values in the same order.
// tests/golden/fomo/stdout.txt is this program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "qfomo.hpp"

static uint32_t gState = 0x5EED0028u;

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

static void fillScores(int8_t* s, const std::size_t cells, const std::size_t classes, const uint32_t mode)
{
    static const int8_t kTies[5] = {-128, -1, 0, 1, 127};
    for (std::size_t cell = 0; cell < cells; ++cell)
    {
        int8_t* const row = s + cell * classes;
        for (std::size_t c = 0; c < classes; ++c)
        {
            switch (mode)
            {
            case 0:
                row[c] = static_cast<int8_t>(range(-128, 127));
                break;
            case 1:
                row[c] = static_cast<int8_t>(c == 0 ? range(-40, 127) : range(-128, -60));
                break;
            case 2:
                row[c] = kTies[draw(5)];
                break;
            default:
                row[c] = static_cast<int8_t>(c == 0 ? range(-128, 127) : -128);
                break;
            }
        }
        if (mode == 1 && draw(100) < 30)
        {
            const std::size_t k = 1 + draw(static_cast<uint32_t>(classes - 1));
            row[k] = static_cast<int8_t>(range(-20, 127));
        }
    }
}

template<std::size_t GH, std::size_t GW, std::size_t C, std::size_t MAX>
static void runCase()
{
    typedef tinymind::QFomoDecoder<GH, GW, C, MAX> Decoder;
    static int8_t scores[GH * GW * C];
    static typename Decoder::Workspace workspace;
    static const int8_t kThresholds[4] = {-128, -64, 0, 50};
    for (int trial = 0; trial < 12; ++trial)
    {
        const uint32_t mode = draw(4);
        fillScores(scores, GH * GW, C, mode);
        const uint32_t t = draw(5);
        Decoder decoder;
        decoder.threshold = static_cast<int8_t>(t < 4 ? kThresholds[t] : range(-128, 127));
        decoder.minCells = static_cast<uint16_t>(1 + draw(3));
        decoder.connectDiagonals = draw(2) != 0;
        tinymind::QFomoDetection found[MAX];
        const std::size_t n = decoder.decode(scores, found, workspace);
        std::printf("fomo %zux%zux%zu max=%zu trial=%d mode=%u threshold=%d min=%u diag=%d count=%zu",
                    GH, GW, C, MAX, trial, static_cast<unsigned>(mode), static_cast<int>(decoder.threshold),
                    static_cast<unsigned>(decoder.minCells), decoder.connectDiagonals ? 1 : 0, n);
        for (std::size_t k = 0; k < n; ++k)
        {
            std::printf(" (%u,%u,%u,%u,%d)", static_cast<unsigned>(found[k].y), static_cast<unsigned>(found[k].x),
                        static_cast<unsigned>(found[k].cells), static_cast<unsigned>(found[k].classIndex),
                        static_cast<int>(found[k].score));
        }
        std::printf("\n");
    }
}

int main()
{
    runCase<1, 1, 2, 1>();
    runCase<3, 4, 3, 4>();
    runCase<1, 30, 2, 6>();
    runCase<30, 1, 3, 6>();
    runCase<5, 7, 6, 3>();
    runCase<8, 8, 2, 10>();
    runCase<12, 16, 4, 5>();
    runCase<20, 20, 3, 8>();
    runCase<64, 48, 2, 10>();
    for (int k = 0; k < 8; ++k)
    {
        std::printf("pixels %u %u -> %u\n", static_cast<unsigned>(k * 97), static_cast<unsigned>(k + 3),
                    static_cast<unsigned>(tinymind::qFomoToPixels(static_cast<uint16_t>(k * 97), k + 3u)));
    }
    // The product wraps in 32 bits, as the C++'s unsigned arithmetic.
    // Cells too large for a 32-bit product, then for a 32-bit result.
    const uint32_t wide[6][2] = {{65535u, 70000u}, {65535u, 65537u}, {255u, UINT32_MAX}, {256u, UINT32_MAX}, {65535u, UINT32_MAX}, {0u, UINT32_MAX}};
    for (const uint32_t (&w)[2] : wide)
    {
        std::printf("pixels %u %u -> %u\n", static_cast<unsigned>(w[0]), static_cast<unsigned>(w[1]),
                    static_cast<unsigned>(tinymind::qFomoToPixels(static_cast<uint16_t>(w[0]), w[1])));
    }
    return 0;
}
