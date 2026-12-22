// tinymind's average pools (qpool2d.hpp) over windows at and past the size
// whose sum, with the rounding half, always fits 32 bits: 65,535 int16 or
// 16,711,935 int8 values (tinymind #399). The accumulator is int64_t; the
// division is in int32_t up to that size and in int64_t past it.
//
// Each shape runs as the global pool, as one window over the whole input, and
// padded by one row on top, where the first window holds H - 1 rows and the
// second all H; two more int16 cases have several windows and all four pads.
// Inputs: every value the lowest, every value the highest, near the lowest,
// near the highest, any value, and pairs whose mean is halfway between two
// integers. The output range is the whole type, then random (qmin may exceed
// qmax, where the padded and unpadded pools clamp in different orders).
//
// Each line prints the shape, the input kind, the range and every output.
// tests/pool_wide_sweep.rs draws the same values in the same order.
// tests/golden/pool_wide/stdout.txt is this program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "qpool2d.hpp"

static uint32_t gState = 0x5EED0399u;

static uint32_t nextU32()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

template<typename S>
static S drawValue()
{
    return static_cast<S>(nextU32() >> (32 - 8 * sizeof(S)));
}

template<typename S>
static std::vector<S> fill(const std::size_t n, const int kind)
{
    const int lo = std::numeric_limits<S>::min();
    const int hi = std::numeric_limits<S>::max();
    const int base = static_cast<int>(drawValue<S>() / 2);
    std::vector<S> x(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const int noise = (kind == 2 || kind == 3) ? static_cast<int>(nextU32() >> 28) : 0;
        x[i] = (kind == 0) ? static_cast<S>(lo)
             : (kind == 1) ? static_cast<S>(hi)
             : (kind == 2) ? static_cast<S>(lo + noise)
             : (kind == 3) ? static_cast<S>(hi - noise)
             : (kind == 4) ? drawValue<S>()
                           : static_cast<S>(base + static_cast<int>(i & 1u));
    }
    return x;
}

template<typename Pool>
static void run(const char* name, const int kind)
{
    typedef typename Pool::StorageType S;
    const std::vector<S> x = fill<S>(Pool::InputSize, kind);
    for (int r = 0; r < 2; ++r)
    {
        Pool pool;
        pool.qmin = r ? drawValue<S>() : std::numeric_limits<S>::min();
        pool.qmax = r ? drawValue<S>() : std::numeric_limits<S>::max();
        const std::size_t outputs = Pool::OutputSize;
        std::vector<S> y(outputs);
        pool.forward(x.data(), y.data());
        std::printf("%s kind %d range %d %d:", name, kind, static_cast<int>(pool.qmin), static_cast<int>(pool.qmax));
        for (const S v : y) std::printf(" %d", static_cast<int>(v));
        std::printf("\n");
    }
}

template<typename S, std::size_t H, std::size_t W, std::size_t C>
static void shape(const char* name, const int kind)
{
    char line[64];
    std::snprintf(line, sizeof line, "global %s", name);
    run<tinymind::QGlobalAvgPool2D<S, int64_t, H, W, C> >(line, kind);
    std::snprintf(line, sizeof line, "window %s", name);
    run<tinymind::QAvgPool2D<S, int64_t, H, W, C, H, W> >(line, kind);
    std::snprintf(line, sizeof line, "padded %s", name);
    run<tinymind::QAvgPool2D<S, int64_t, H, W, C, H, W, 1, 1, 1, 0, 0, 0> >(line, kind);
}

int main()
{
    for (int kind = 0; kind < 6; ++kind)
    {
        shape<int16_t, 255, 257, 1>("i16 255x257x1", kind);
        shape<int16_t, 256, 256, 1>("i16 256x256x1", kind);
        shape<int16_t, 256, 257, 3>("i16 256x257x3", kind);
        shape<int16_t, 512, 512, 1>("i16 512x512x1", kind);
        run<tinymind::QAvgPool2D<int16_t, int64_t, 262, 259, 2, 260, 258, 1, 1> >("window i16 262x259x2 260x258", kind);
        run<tinymind::QAvgPool2D<int16_t, int64_t, 258, 259, 2, 260, 258, 2, 1, 2, 2, 1, 1> >(
            "padded i16 258x259x2 260x258", kind);
    }
    // The Rust runs each int8 shape as a test of its own, so in parallel.
    gState = 0x5EED0400u;
    for (int kind = 0; kind < 6; kind += 2) shape<int8_t, 255, 65537, 1>("i8 255x65537x1", kind);
    gState = 0x5EED0401u;
    for (int kind = 0; kind < 6; kind += 2) shape<int8_t, 256, 65281, 1>("i8 256x65281x1", kind);
    gState = 0x5EED0402u;
    shape<int8_t, 4097, 4096, 1>("i8 4097x4096x1", 0);
    shape<int8_t, 4097, 4096, 1>("i8 4097x4096x1", 5);
    return 0;
}
