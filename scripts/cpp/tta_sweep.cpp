// tinymind's integer test-time adaptation (cpp/qtta.hpp: QTTACalibrator,
// QTTAAdapter) on its three layer types, for tests/tta_sweep.rs.
//
// Each case: random weights, biases and requantizers; a calibrator over five
// clean frames (printed targets); an adapter on those targets over six frames
// of the same distribution with a gain and an offset applied (running
// statistics, scales, adapted requantizers and biases, and the hash of the
// adapted layer's output, every frame); then reset(). Cases cover the three
// layers, padding, strides, pixel steps 1, 2 and 3, momentum shifts 0, 3, 7 and
// 31 (clamped to 30), and layers without biases. The edge block sets the
// running statistics and targets directly (all public fields) to reach every
// branch of the scale and the channel update: dead channels, both scale
// clamps, the num shifting loop, a multiplier renormalized from 2^31, a shift
// past 31, shifts clamped at -31, non-positive multipliers, saturated biases,
// and statistics taken far from the running mean (the saturating sums). The
// limit_ cases at the end have biases near the ends of int32: a sum past them is
// held, in the layer and in its statistics (since tinymind (C++) #433). The
// statistics cases take accumulators, running means and targets of every size
// (any mean and any variance since tinymind (C++) #451).
//
// Values are kept where the C++ is defined (built with ASan + UBSan in
// scripts/compare-with-cpp.sh's checks of this golden).
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "qaffine.hpp"
#include "qconv2d.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qpointwiseconv2d.hpp"
#include "qtta.hpp"

typedef tinymind::Requantizer<int32_t, int8_t> Rq;

static uint32_t gState = 0x5EED0027u;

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

static int8_t clamp8(const int32_t v)
{
    return static_cast<int8_t>(v < -128 ? -128 : (v > 127 ? 127 : v));
}

static uint32_t fnv(const int8_t* v, const std::size_t n)
{
    uint32_t h = 0x811C9DC5u;
    for (std::size_t i = 0; i < n; ++i)
    {
        h ^= static_cast<uint8_t>(v[i]);
        h *= 0x01000193u;
    }
    return h;
}

template<typename Layer>
struct Shape;

template<typename I, typename W, typename O, std::size_t H, std::size_t Wd, std::size_t C, std::size_t KH,
         std::size_t KW, std::size_t SH, std::size_t SW, std::size_t F, std::size_t PT, std::size_t PB,
         std::size_t PL, std::size_t PR>
struct Shape<tinymind::QConv2DPerChannel<I, W, int32_t, O, H, Wd, C, KH, KW, SH, SW, F, PT, PB, PL, PR> >
{
    static constexpr std::size_t Channels = F;
};

template<typename I, typename W, typename O, std::size_t H, std::size_t Wd, std::size_t C, std::size_t KH,
         std::size_t KW, std::size_t SH, std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL,
         std::size_t PR>
struct Shape<tinymind::QDepthwiseConv2D<I, W, int32_t, O, H, Wd, C, KH, KW, SH, SW, PT, PB, PL, PR> >
{
    static constexpr std::size_t Channels = C;
};

template<typename I, typename W, typename O, std::size_t H, std::size_t Wd, std::size_t C, std::size_t F>
struct Shape<tinymind::QPointwiseConv2DPerChannel<I, W, int32_t, O, H, Wd, C, F> >
{
    static constexpr std::size_t Channels = F;
};

template<std::size_t CH, typename Adapter>
static void printAdapter(const char* name, const char* what, const Adapter& tta)
{
    for (std::size_t c = 0; c < CH; ++c)
    {
        std::printf("%s %s c=%u mean=%lld var=%lld a=%llu m=%ld s=%ld b=%ld\n", name, what,
                    static_cast<unsigned>(c), static_cast<long long>(tta.mean_q16[c]),
                    static_cast<long long>(tta.var_q8[c]), static_cast<unsigned long long>(tta.scaleQ16(c)),
                    static_cast<long>(tta.requantizers[c].multiplier), static_cast<long>(tta.requantizers[c].shift),
                    static_cast<long>(tta.biases[c]));
    }
}

/** A frame around the zero point: noise in [-spread, spread], times gain/4, plus offset. */
static void frame(std::vector<int8_t>& x, const int8_t zp, const int32_t spread, const int32_t gain4,
                  const int32_t offset)
{
    for (auto& v : x)
    {
        const int32_t noise = range(-spread, spread);
        v = clamp8(static_cast<int32_t>(zp) + (noise * gain4) / 4 + offset);
    }
}

template<typename Layer, std::size_t Step>
static void tta(const char* name, const int32_t gain4, const int32_t offset, const uint32_t momentum,
                const bool useBiases)
{
    constexpr std::size_t CH = Shape<Layer>::Channels;
    const int8_t zp = static_cast<int8_t>(range(-20, 20));
    std::vector<int8_t> weights(Layer::TotalWeights);
    for (auto& w : weights)
    {
        w = static_cast<int8_t>(range(-127, 127));
    }
    std::vector<int32_t> biases(CH);
    for (auto& b : biases)
    {
        b = (gLimit && draw(4) != 0) ? nearEnd(20) : range(-5000, 5000);
    }
    std::vector<Rq> rqs(CH);
    for (auto& r : rqs)
    {
        r.multiplier = static_cast<int32_t>((1u << 30) + (draw(1u << 24) << 6));
        r.shift = range(8, 12);
        r.zero_point = static_cast<int8_t>(range(-10, 10));
        r.qmin = -128;
        r.qmax = 127;
    }
    Layer layer;
    layer.weights = weights.data();
    layer.biases = useBiases ? biases.data() : nullptr;
    layer.input_zero_point = zp;
    layer.requantizers = rqs.data();

    std::printf("== %s step=%u gain4=%d offset=%d momentum=%u biases=%d\n", name, static_cast<unsigned>(Step),
                gain4, offset, momentum, useBiases ? 1 : 0);

    std::vector<int8_t> x(Layer::InputSize);
    std::vector<int8_t> y(Layer::OutputSize);
    tinymind::QTTACalibrator<Layer, Step> calib;
    calib.reset();
    for (int f = 0; f < 5; ++f)
    {
        frame(x, zp, 40, 4, 0);
        calib.observe(layer, x.data());
    }
    for (std::size_t c = 0; c < CH; ++c)
    {
        std::printf("%s target c=%u mean=%lld var=%lld frames=%u\n", name, static_cast<unsigned>(c),
                    static_cast<long long>(calib.targets.mean_q16[c]),
                    static_cast<long long>(calib.targets.var_q8[c]), static_cast<unsigned>(calib.frames));
    }

    tinymind::QTTAAdapter<Layer, Step> tta;
    tta.init(layer, calib.targets, momentum);
    Layer adapted = layer;
    adapted.requantizers = tta.requantizers;
    adapted.biases = tta.biases;
    for (int f = 0; f < 6; ++f)
    {
        frame(x, zp, 40, gain4, offset);
        tta.observe(layer, x.data());
        tta.update();
        adapted.forward(x.data(), y.data());
        char what[32];
        std::snprintf(what, sizeof(what), "frame%d", f);
        printAdapter<CH>(name, what, tta);
        std::printf("%s frame%d out=0x%08X\n", name, f, fnv(y.data(), y.size()));
    }
    tta.reset();
    printAdapter<CH>(name, "reset", tta);
}

typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 2, 2, 3, 4> EdgeLayer;

struct EdgeCase
{
    int64_t targetMean;
    int64_t targetVar;
    int64_t runningMean;
    int64_t runningVar;
};

static void edges()
{
    std::printf("== edges\n");
    std::vector<int8_t> weights(EdgeLayer::TotalWeights);
    for (auto& w : weights)
    {
        w = static_cast<int8_t>(range(-127, 127));
    }
    // Biases near the rails; every accumulator still stays inside int32.
    const int32_t biases[4] = {INT32_MAX - (1 << 20), INT32_MIN + (1 << 20), 1000, -1000};
    Rq rqs[4];
    const int32_t multipliers[4] = {INT32_MAX, 1 << 30, 1 << 30, (1 << 30) + ((1 << 30) - (1 << 15))};
    const int32_t shifts[4] = {3, 30, -29, 10};
    for (int c = 0; c < 4; ++c)
    {
        rqs[c].multiplier = multipliers[c];
        rqs[c].shift = shifts[c];
        rqs[c].zero_point = 3;
        rqs[c].qmin = -100;
        rqs[c].qmax = 90;
    }
    EdgeLayer layer;
    layer.weights = weights.data();
    layer.biases = biases;
    layer.input_zero_point = -3;
    layer.requantizers = rqs;

    const EdgeCase cases[] = {
        {0, 0, 0, 100},                                       // dead channel
        {0, -5, 0, 100},                                      // negative target
        {65536 * 100, 100, 65536 * 50, 0},                    // running variance 0: a = 8
        {65536 * 7, 100, -65536 * 7, 100},                    // a = 1
        {0, 1000, 0, 999},
        {0, 7, 0, 6},
        {0, 1LL << 40, 0, 1LL << 20},                         // a clamped to 8
        {0, 1LL << 20, 0, 1LL << 40},                         // a clamped to 1/16
        {0, 1LL << 20, 0, 1LL << 27},                         // a = 1/11.3
        {0, 1LL << 62, 0, 3},                                 // num shifted down, a = 8
        {0, (1LL << 62) + 12345, 0, 1LL << 61},               // num shifted down, a = sqrt 2
        {0, 1LL << 40, 0, (1LL << 34) + 77},                  // a = 8 exactly at the guard
        {0, 1LL << 40, 0, (1LL << 34) + (1LL << 33)},         // a just under 8
        {0, 1LL << 20, 0, (1LL << 20) - 32},                  // a = 65537: channel 3 rounds to 2^31
        {1LL << 46, 400, -(1LL << 46), 25},                   // bias saturated high
        {-(1LL << 46), 25, 1LL << 46, 400},                   // bias saturated low
        {-123456789, 3000, 987654321, 5000},
        {123456789, 64, -987654321, 1},
        {0, 2121462219LL, 0, 150225369487LL},                 // num shifted once: one bit moves a
    };
    tinymind::QTTATargets<4> targets;
    for (int c = 0; c < 4; ++c)
    {
        targets.mean_q16[c] = 0;
        targets.var_q8[c] = 1;
    }
    tinymind::QTTAAdapter<EdgeLayer, 1> tta;
    tta.init(layer, targets, 7);
    int index = 0;
    for (const EdgeCase& e : cases)
    {
        for (int c = 0; c < 4; ++c)
        {
            targets.mean_q16[c] = e.targetMean;
            targets.var_q8[c] = e.targetVar;
            tta.mean_q16[c] = e.runningMean;
            tta.var_q8[c] = e.runningVar;
        }
        tta.update();
        char what[32];
        std::snprintf(what, sizeof(what), "case%d", index++);
        printAdapter<4>("edge", what, tta);
    }

    // A non-positive multiplier keeps its source parameters.
    Rq negative[4];
    for (int c = 0; c < 4; ++c)
    {
        negative[c] = rqs[c];
        negative[c].multiplier = (c % 2 == 0) ? 0 : -(1 << 30);
    }
    EdgeLayer other = layer;
    other.requantizers = negative;
    tinymind::QTTAAdapter<EdgeLayer, 1> keep;
    for (int c = 0; c < 4; ++c)
    {
        targets.mean_q16[c] = 65536 * 9;
        targets.var_q8[c] = 400;
    }
    keep.init(other, targets, 2);
    for (int c = 0; c < 4; ++c)
    {
        keep.var_q8[c] = 100;
    }
    keep.update();
    printAdapter<4>("edge", "nonpositive", keep);

    // Statistics far from the running mean, which is limited to int32.
    std::vector<int8_t> x(EdgeLayer::InputSize);
    for (auto& v : x)
    {
        v = static_cast<int8_t>(range(-128, 127));
    }
    tta.reset();
    const int64_t far[4] = {1LL << 61, -(1LL << 61), (1LL << 47) + 3, -(1LL << 45)};
    for (int c = 0; c < 4; ++c)
    {
        tta.mean_q16[c] = far[c];
    }
    for (int f = 0; f < 3; ++f)
    {
        tta.observe(layer, x.data());
        char what[32];
        std::snprintf(what, sizeof(what), "far%d", f);
        printAdapter<4>("edge", what, tta);
    }

    // A calibrator over one frame, then over a frame far from the first.
    tinymind::QTTACalibrator<EdgeLayer, 1> calib;
    calib.reset();
    calib.observe(layer, x.data());
    for (auto& v : x)
    {
        v = static_cast<int8_t>(v / 2 + 60);
    }
    calib.observe(layer, x.data());
    for (int c = 0; c < 4; ++c)
    {
        std::printf("edge calib c=%d mean=%lld var=%lld frames=%u\n", c,
                    static_cast<long long>(calib.targets.mean_q16[c]),
                    static_cast<long long>(calib.targets.var_q8[c]), static_cast<unsigned>(calib.frames));
    }

    // A wide spread with a small mean: E[d^2] in [2^54, 2^55), exact.
    typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 2, 1, 10000, 1> Wide;
    static int8_t wideWeights[10000];
    static int8_t wideInput[20000];
    for (int i = 0; i < 10000; ++i)
    {
        wideWeights[i] = 127;
        wideInput[i] = 127;
        wideInput[10000 + i] = -128;
    }
    Rq wideRq = rqs[0];
    Wide wide;
    wide.weights = wideWeights;
    wide.biases = nullptr;
    wide.input_zero_point = 0;
    wide.requantizers = &wideRq;
    tinymind::QTTATargets<1> wideTargets;
    wideTargets.mean_q16[0] = 0;
    wideTargets.var_q8[0] = 1;
    tinymind::QTTAAdapter<Wide, 1> wideTta;
    wideTta.init(wide, wideTargets, 0);
    wideTta.observe(wide, wideInput);
    printAdapter<1>("edge", "wide", wideTta);
}

/** A value of up to 2^bits in magnitude, either sign, every bit width alike. */
static int64_t anySize(const uint32_t bits)
{
    const uint32_t width = draw(bits + 1);
    const uint32_t high = nextU32();
    const uint32_t low = nextU32();
    const uint64_t word = (static_cast<uint64_t>(high) << 32) | low;
    const int64_t magnitude = static_cast<int64_t>(word >> (63 - width) >> 1);
    const bool negative = draw(2) != 0;
    return negative ? -magnitude : magnitude;
}

/**
 * Statistics of frames with the accumulators and the running mean anywhere in
 * int32, and of the running mean and the targets beyond it: one channel,
 * weights of 127, whole pixels of one value each. Momentum 2^0, so the running
 * statistics are the frame's.
 */
template<std::size_t H, std::size_t W, std::size_t C, std::size_t Step>
static void statistics(const int trials)
{
    typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, 1> Layer;
    static int8_t weights[C];
    static int8_t x[H * W * C];
    for (auto& w : weights)
    {
        w = 127;
    }
    Rq rq;
    rq.multiplier = 1 << 30;
    rq.shift = 10;
    rq.zero_point = 0;
    rq.qmin = -128;
    rq.qmax = 127;
    int32_t bias = 0;
    Layer layer;
    layer.weights = weights;
    layer.biases = &bias;
    layer.requantizers = &rq;
    std::printf("== statistics %ux%ux%u step=%u\n", static_cast<unsigned>(H), static_cast<unsigned>(W),
                static_cast<unsigned>(C), static_cast<unsigned>(Step));
    for (int t = 0; t < trials; ++t)
    {
        const int64_t drawnBias = anySize(32);
        bias = drawnBias > INT32_MAX ? INT32_MAX : (drawnBias < INT32_MIN ? INT32_MIN : static_cast<int32_t>(drawnBias));
        layer.input_zero_point = static_cast<int8_t>(range(-128, 127));
        const int32_t center = range(-128, 127);
        const int32_t spread = static_cast<int32_t>(draw(256));
        for (std::size_t p = 0; p < H * W; ++p)
        {
            const int8_t v = clamp8(center + range(-spread, spread));
            for (std::size_t c = 0; c < C; ++c)
            {
                x[p * C + c] = v;
            }
        }
        tinymind::QTTACalibrator<Layer, Step> calib;
        calib.reset();
        calib.observe(layer, x);
        std::printf("calib mean=%lld var=%lld\n", static_cast<long long>(calib.targets.mean_q16[0]),
                    static_cast<long long>(calib.targets.var_q8[0]));

        tinymind::QTTATargets<1> targets;
        targets.mean_q16[0] = anySize(62);
        targets.var_q8[0] = anySize(62);
        tinymind::QTTAAdapter<Layer, Step> tta;
        tta.init(layer, targets, 0);
        printAdapter<1>("statistics", "init", tta);
        tta.observe(layer, x);
        tta.update();
        printAdapter<1>("statistics", "observed", tta);
    }
}

/**
 * Pixels in turn at either end of int8, C inputs of weight 127: the sum of
 * the squared deviations is past 2^64 even around their mean.
 */
template<std::size_t H, std::size_t W, std::size_t C>
static void rails()
{
    typedef tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, 1> Layer;
    std::vector<int8_t> weights(C, 127);
    std::vector<int8_t> x(H * W * C);
    for (std::size_t p = 0; p < H * W; ++p)
    {
        for (std::size_t c = 0; c < C; ++c)
        {
            x[p * C + c] = (p % 2 == 0) ? 127 : -128;
        }
    }
    Rq rq;
    rq.multiplier = 1 << 30;
    rq.shift = 10;
    rq.zero_point = 0;
    rq.qmin = -128;
    rq.qmax = 127;
    Layer layer;
    layer.weights = weights.data();
    layer.biases = nullptr;
    layer.input_zero_point = 0;
    layer.requantizers = &rq;
    tinymind::QTTACalibrator<Layer, 1> calib;
    calib.reset();
    calib.observe(layer, x.data());
    std::printf("rails %ux%ux%u mean=%lld var=%lld\n", static_cast<unsigned>(H), static_cast<unsigned>(W),
                static_cast<unsigned>(C), static_cast<long long>(calib.targets.mean_q16[0]),
                static_cast<long long>(calib.targets.var_q8[0]));
}

int main()
{
    using tinymind::QConv2DPerChannel;
    using tinymind::QDepthwiseConv2D;
    using tinymind::QPointwiseConv2DPerChannel;
    tta<QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 8, 8, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1>, 1>(
        "conv3x3", 6, 25, 3, true);
    tta<QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 7, 6, 2, 3, 2, 2, 1, 3, 0, 1, 1, 0>, 2>(
        "conv_strided", 2, -30, 0, true);
    tta<QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 5, 5, 4, 1, 3, 1, 1, 5, 0, 0, 1, 1>, 3>(
        "conv1x3", 9, 10, 7, false);
    tta<QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 9, 8, 5, 3, 3, 2, 2, 1, 1, 1, 1>, 1>(
        "depthwise", 3, -15, 31, true);
    tta<QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 6, 6, 3, 3, 3, 1, 1, 0, 0, 0, 0>, 3>(
        "depthwise_step3", 7, 40, 2, false);
    tta<QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 5, 4, 6, 5>, 1>(
        "pointwise", 5, -50, 5, true);
    tta<QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 2, 2, 3, 2>, 3>(
        "pointwise_two_samples", 1, 5, 1, true);
    edges();

    // Sums past the ends of int32.
    gLimit = true;
    tta<QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 8, 8, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1>, 1>(
        "limit_conv3x3", 6, 25, 3, true);
    tta<QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, 9, 8, 5, 3, 3, 2, 2, 1, 1, 1, 1>, 1>(
        "limit_depthwise", 3, -15, 4, true);
    tta<QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, 5, 4, 6, 5>, 1>(
        "limit_pointwise", 5, -50, 5, true);

    // Means and variances of every size (tinymind (C++) #451).
    statistics<1, 2, 40, 1>(40);
    statistics<1, 3, 6200, 1>(40);
    statistics<2, 2, 13000, 1>(40);
    statistics<5, 7, 700, 1>(40);
    statistics<6, 6, 9000, 5>(30);
    statistics<16, 16, 3, 2>(30);
    rails<512, 2, 11000>();
    rails<279, 3, 11500>();
    rails<7, 1, 60000>();
    rails<65, 1, 60000>();
    return 0;
}
