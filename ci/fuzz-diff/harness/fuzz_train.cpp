/*
 * Fuzz harness for tinymind (C++)'s on-device learning: the backward passes
 * and sparse SGD updates of the int8 layers (cpp/qtrain.hpp), forward-only
 * test-time adaptation (cpp/qtta.hpp) and the anomaly scores, the k-means
 * trainer and the Gaussian builders (cpp/qanomaly.hpp). Written for
 * tinymind-rs's differential fuzzer in tinymind (C++)'s harness style:
 * scripts/fuzz-diff.sh builds it with diff_main.cpp, and
 * ci/fuzz-diff/src/train.rs runs the same bytes through the Rust
 * `int8::train`, `int8::tta` and `int8::anomaly`. Every output goes to
 * tinymind_fuzz::emit, and the two digests must be equal.
 *
 * These run on the device on data the device sees: the deltas come from a
 * loss on live inputs, the adaptation statistics from live frames, the
 * trainer's samples from a sensor. Shapes are template parameters on both
 * sides, so the harness holds a fixed table of configurations (kConfigs
 * below; train.rs lists the same ones in the same order) and the first input
 * byte picks one.
 *
 * Input, every multi-byte field little-endian:
 *
 *   0      configuration, modulo the table size
 *   1..    per kind:
 *
 *   layer<V, Backward> (dense, pointwise, conv and depthwise backward):
 *          input zero point (int8); s_x, 1 / s_x, then per channel s_w and
 *          1 / s_w (values, below); the weights (int8); the biases (4 bytes
 *          each); the layer's input (int8); the step count (byte, % 4 + 1);
 *          then per step: flags (& 3: the mask, 0 none, 1 a clamp per
 *          channel, 2 one requantizer, 3 bounds; & 4: a channel list), the
 *          learning rate (a value), the output deltas (values), for a mask
 *          its clamps (qmin and qmax int8, one pair per channel for mask 1)
 *          and the outputs (int8), for a list its length (byte, % 5) and
 *          entries (2 bytes). A step masks the deltas, computes the input
 *          deltas, adds them again with accumulate set, then updates the
 *          biases and the weights.
 *
 *   maxPool / avgPool / globalPool: (max) the input (int8) and a flag byte
 *          (& 1: the output is the forward pool's, else int8 read raw);
 *          then the step count (byte, % 4 + 1) and per step the output
 *          deltas (values).
 *
 *   A value is 4 bytes w. In a QValue its raw word (the low 16 bits for
 *   Q8.8). In a float or double, by role: a delta int16(w) / 1024, a scale
 *   ((w & 0xFFFF) + 1) / 65536, an inverse scale ((w & 0xFFFF) + 1) / 16, a
 *   learning rate int16(w) / 4096.
 *
 *   tta<Layer, Step>: input zero point (int8); per channel a requantizer
 *          (multiplier 4 bytes, shift byte, zero point, range byte, qmin,
 *          qmax, as fuzz_layers.cpp); a bias flag (& 1: biases given); the
 *          biases (4 bytes each); the weights (int8); the calibration frame
 *          count (byte, % 4) and those frames (int8 inputs); a targets flag
 *          (& 1: targets read here, else the calibrator's) and per channel
 *          a target mean (4 bytes, x 1024) and variance (4 bytes, shifted
 *          left by a byte % 24); the momentum shift (byte); the frame count
 *          (byte, % 6 + 1) and per frame flags (1: reset() first, 2:
 *          update() after observe()) and the input (int8).
 *
 *   kmeans<F, K>: centroids (int8), inverse radii (4 bytes), a weight flag
 *          (& 1: weights follow, 2 bytes each), the sample count (byte, % 8
 *          + 1) and the samples (int8).
 *   trainer<F, K>: the operation count (byte, % 48), then per operation a
 *          kind byte, a sample (F int8) and a parameter (2 bytes).
 *   diag<F, K>, gaussian<F, K>: the tables (int8 means, 4-byte precisions
 *          and biases; int16 whitening, 4-byte offsets, shift bytes, 4-byte
 *          biases), then samples as for kmeans.
 *   diagBuild<F, K>, gaussianBuild<F, K>: a float fit (means int16 / 64,
 *          variances (uint16 + 1) / 1024 or covariances int16 / 256,
 *          weights (byte + 1) / 256, scale (uint16 + 1) / 4096, zero point
 *          int8, variance floor or regularization byte / 64 or / 256), the
 *          builder's tables, then samples scored with them.
 *
 *   reconstruction<T, N>: the multiplier (4 bytes, % 2^23 + 1), the two
 *          zero points (T), the input and the output (N of T each), a sum
 *          (8 bytes) and a count (4 bytes) for score(sum, count), and two
 *          scales (4 raw bytes each) for the builder, then a wide count
 *          (8 bytes) for the score of the sum continued over the values.
 *
 * The contract the C++ needs, which the decoding enforces: float deltas,
 * scales and rates bounded as above, so that no product reaches infinity
 * and no NaN reaches the int32 conversion of QTrainValue<float>::round
 * (QValues are total: every raw word is allowed); adaptation biases within
 * 2^25 and targets as above, so that the int32 accumulator and the int64
 * statistics cannot overflow; Gaussian offsets within 2^30 and shifts at
 * most 64 (both documented); builders given positive, finite fits. Reads
 * past the end return 0.
 *
 * Copyright (c) 2026 Dan McLeran. MIT (see LICENSE).
 */
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#define TINYMIND_ENABLE_FLOAT 1
#define TINYMIND_ENABLE_STD 1
#include "fuzz_check.hpp"
#include "qanomaly.hpp"
#include "qformat.hpp"
#include "qpool2d.hpp"
#include "qtrain.hpp"
#include "qtta.hpp"

namespace {

typedef tinymind::QValue<16, 16, true> Q16;
typedef tinymind::QValue<12, 20, true, tinymind::RoundUpPolicy> Q12R;
typedef tinymind::QValue<8, 8, true> Q8;
typedef tinymind::Requantizer<int32_t, int8_t> Rq;

// Adaptation biases stay within this, so that the int32 accumulator and the
// int64 statistics cannot overflow.
constexpr int32_t kTtaBiasLimit = 1 << 25;

struct ByteReader
{
    const uint8_t* p;
    std::size_t n;
    std::size_t i;

    ByteReader(const uint8_t* data, std::size_t size) : p(data), n(size), i(0)
    {
    }

    uint8_t u8()
    {
        return (i < n) ? p[i++] : static_cast<uint8_t>(0);
    }

    int8_t i8()
    {
        return static_cast<int8_t>(u8());
    }

    uint16_t u16()
    {
        // One read per statement: the order of reads in one expression is
        // unspecified.
        const uint32_t b0 = u8();
        const uint32_t b1 = u8();
        return static_cast<uint16_t>(b0 | (b1 << 8));
    }

    int16_t i16()
    {
        return static_cast<int16_t>(u16());
    }

    uint32_t u32()
    {
        const uint32_t lo = u16();
        const uint32_t hi = u16();
        return lo | (hi << 16);
    }

    void i8s(int8_t* dst, std::size_t count)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            dst[k] = i8();
        }
    }
};

// Byte by byte, so the digest does not depend on the host's byte order.
void emitU32(uint32_t v)
{
    const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 24)};
    tinymind_fuzz::emit(b, 4);
}

void emitU64(uint64_t v)
{
    emitU32(static_cast<uint32_t>(v));
    emitU32(static_cast<uint32_t>(v >> 32));
}

void emitI8s(const int8_t* v, std::size_t n)
{
    for (std::size_t k = 0; k < n; ++k)
    {
        emitU32(static_cast<uint32_t>(static_cast<int32_t>(v[k])));
    }
}

void emitI32s(const int32_t* v, std::size_t n)
{
    for (std::size_t k = 0; k < n; ++k)
    {
        emitU32(static_cast<uint32_t>(v[k]));
    }
}

// What a value read as 4 bytes stands for: its range differs by role.
enum Role
{
    kDelta,
    kScale,
    kInverse,
    kRate
};

template<typename V>
struct Value;

template<typename F>
struct FloatValue
{
    static F read(ByteReader& br, Role role)
    {
        const uint32_t w = br.u32();
        switch (role)
        {
        case kDelta: return static_cast<F>(static_cast<int16_t>(w)) / static_cast<F>(1024);
        case kScale: return static_cast<F>((w & 0xFFFFu) + 1u) / static_cast<F>(65536);
        case kInverse: return static_cast<F>((w & 0xFFFFu) + 1u) / static_cast<F>(16);
        default: return static_cast<F>(static_cast<int16_t>(w)) / static_cast<F>(4096);
        }
    }
};

template<>
struct Value<float> : FloatValue<float>
{
    static void emit(float v)
    {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        emitU32(std::isnan(v) ? 0x7FC00000u : bits);
    }
};

template<>
struct Value<double> : FloatValue<double>
{
    static void emit(double v)
    {
        uint64_t bits;
        std::memcpy(&bits, &v, 8);
        emitU64(std::isnan(v) ? 0x7FF8000000000000ull : bits);
    }
};

template<typename Q>
struct QValueValue
{
    static Q read(ByteReader& br, Role)
    {
        return Q(static_cast<typename Q::FullWidthFieldType>(br.u32()));
    }

    static void emit(const Q& v)
    {
        emitU32(static_cast<uint32_t>(static_cast<int32_t>(v.getValue())));
    }
};

template<>
struct Value<Q16> : QValueValue<Q16>
{
};

template<>
struct Value<Q12R> : QValueValue<Q12R>
{
};

template<>
struct Value<Q8> : QValueValue<Q8>
{
};

template<typename V>
void emitValues(const V* v, std::size_t n)
{
    for (std::size_t k = 0; k < n; ++k)
    {
        Value<V>::emit(v[k]);
    }
}

// One step's mask: flags & 3 picks it (see the header).
template<typename V>
void mask(ByteReader& br, uint8_t kind, std::size_t pixels, std::size_t channels, V* deltas)
{
    const std::size_t count = pixels * channels;
    if (kind == 1u)
    {
        static Rq rqs[64];
        for (std::size_t c = 0; c < channels; ++c)
        {
            rqs[c] = Rq();
            rqs[c].qmin = br.i8();
            rqs[c].qmax = br.i8();
        }
        static int8_t output[1024];
        br.i8s(output, count);
        tinymind::qMaskSaturatedDeltas(output, rqs, pixels, channels, deltas);
    }
    else if (kind >= 2u)
    {
        Rq rq = Rq();
        rq.qmin = br.i8();
        rq.qmax = br.i8();
        static int8_t output[1024];
        br.i8s(output, count);
        if (kind == 2u)
        {
            tinymind::qMaskSaturatedDeltas(output, rq, count, deltas);
        }
        else
        {
            tinymind::qMaskClampedDeltas(output, rq.qmin, rq.qmax, count, deltas);
        }
    }
}

// A layer with parameters: Backward is the qtrain.hpp struct, In its input
// size, Pixels its output plane, Channels its output channels.
template<typename V, typename Backward, std::size_t In, std::size_t Pixels, std::size_t Channels,
         std::size_t Weights>
void layer(ByteReader& br)
{
    const int8_t zeroPoint = br.i8();
    tinymind::QTrainScales<V> scales;
    scales.inputScale = Value<V>::read(br, kScale);
    scales.inverseInputScale = Value<V>::read(br, kInverse);
    V weightScales[Channels];
    V inverseWeightScales[Channels];
    for (std::size_t c = 0; c < Channels; ++c)
    {
        weightScales[c] = Value<V>::read(br, kScale);
        inverseWeightScales[c] = Value<V>::read(br, kInverse);
    }
    scales.weightScales = weightScales;
    scales.inverseWeightScales = inverseWeightScales;
    static int8_t weights[Weights];
    br.i8s(weights, Weights);
    int32_t biases[Channels];
    for (int32_t& b : biases)
    {
        b = static_cast<int32_t>(br.u32());
    }
    static int8_t input[In];
    br.i8s(input, In);

    const std::size_t steps = br.u8() % 4u + 1u;
    for (std::size_t step = 0; step < steps; ++step)
    {
        const uint8_t flags = br.u8();
        const V rate = Value<V>::read(br, kRate);
        static V deltas[Pixels * Channels];
        for (V& d : deltas)
        {
            d = Value<V>::read(br, kDelta);
        }
        mask(br, flags & 3u, Pixels, Channels, deltas);
        uint16_t list[4];
        std::size_t listCount = 0;
        const bool listed = (flags & 4u) != 0u;
        if (listed)
        {
            listCount = br.u8() % 5u;
            for (std::size_t k = 0; k < listCount; ++k)
            {
                list[k] = br.u16();
            }
        }

        static V once[In];
        static V twice[In];
        Backward::inputDeltas(weights, scales, deltas, once);
        std::memcpy(static_cast<void*>(twice), static_cast<const void*>(once), sizeof(once));
        Backward::inputDeltas(weights, scales, deltas, twice, true);
        Backward::updateBiases(biases, scales, deltas, rate);
        Backward::updateWeights(weights, input, zeroPoint, scales, deltas, rate, listed ? list : nullptr, listCount);
        emitValues(once, In);
        emitValues(twice, In);
        emitI32s(biases, Channels);
        emitI8s(weights, Weights);
    }
}

template<typename V, std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
         std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
void maxPool(ByteReader& br)
{
    typedef tinymind::QMaxPoolBackward<V, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR> Backward;
    typedef tinymind::QMaxPool2D<int8_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR> Forward;
    constexpr std::size_t Out = Backward::OutputHeight * Backward::OutputWidth * C;
    static int8_t input[H * W * C];
    br.i8s(input, H * W * C);
    static int8_t output[Out];
    if ((br.u8() & 1u) != 0u)
    {
        Forward pool;
        pool.forward(input, output);
    }
    else
    {
        br.i8s(output, Out);
    }
    const std::size_t steps = br.u8() % 4u + 1u;
    for (std::size_t step = 0; step < steps; ++step)
    {
        static V deltas[Out];
        for (V& d : deltas)
        {
            d = Value<V>::read(br, kDelta);
        }
        static V once[H * W * C];
        static V twice[H * W * C];
        Backward::inputDeltas(input, output, deltas, once);
        std::memcpy(static_cast<void*>(twice), static_cast<const void*>(once), sizeof(once));
        Backward::inputDeltas(input, output, deltas, twice, true);
        emitValues(once, H * W * C);
        emitValues(twice, H * W * C);
    }
}

// Average pooling; a window as large as the input is the global pool.
template<typename V, std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
         std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
void avgPool(ByteReader& br)
{
    typedef tinymind::QAvgPoolBackward<V, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR> Backward;
    constexpr std::size_t Out = Backward::OutputHeight * Backward::OutputWidth * C;
    const std::size_t steps = br.u8() % 4u + 1u;
    for (std::size_t step = 0; step < steps; ++step)
    {
        static V deltas[Out];
        for (V& d : deltas)
        {
            d = Value<V>::read(br, kDelta);
        }
        static V once[H * W * C];
        static V twice[H * W * C];
        Backward::inputDeltas(deltas, once);
        std::memcpy(static_cast<void*>(twice), static_cast<const void*>(once), sizeof(once));
        Backward::inputDeltas(deltas, twice, true);
        emitValues(once, H * W * C);
        emitValues(twice, H * W * C);
    }
}

Rq readRq(ByteReader& br)
{
    const uint32_t m = br.u32();
    const uint8_t s = br.u8();
    const int8_t zp = br.i8();
    const uint8_t range = br.u8();
    const int8_t lo = br.i8();
    const int8_t hi = br.i8();
    Rq rq;
    rq.multiplier = ((s & 0x80u) != 0u) ? static_cast<int32_t>(m) : static_cast<int32_t>(0x40000000u | (m >> 2));
    rq.shift = static_cast<int32_t>((s & 0x7Fu) % 63u) - 31;
    rq.zero_point = zp;
    switch (range % 4u)
    {
    case 0: rq.qmin = -128; rq.qmax = 127; break;
    case 1: rq.qmin = zp; rq.qmax = 127; break;
    default: rq.qmin = lo; rq.qmax = hi; break;
    }
    return rq;
}

template<std::size_t Channels>
void emitTargets(const tinymind::QTTATargets<Channels>& t)
{
    for (std::size_t c = 0; c < Channels; ++c)
    {
        emitU64(static_cast<uint64_t>(t.mean_q16[c]));
        emitU64(static_cast<uint64_t>(t.var_q8[c]));
    }
}

template<typename Layer, std::size_t Step, std::size_t In, std::size_t Weights>
void tta(ByteReader& br)
{
    typedef tinymind::QTTACalibrator<Layer, Step> Calibrator;
    typedef tinymind::QTTAAdapter<Layer, Step> Adapter;
    constexpr std::size_t Channels = Calibrator::Channels;
    Layer layer;
    layer.input_zero_point = br.i8();
    Rq rqs[Channels];
    for (Rq& rq : rqs)
    {
        rq = readRq(br);
    }
    const bool useBiases = (br.u8() & 1u) != 0u;
    int32_t biases[Channels];
    for (int32_t& b : biases)
    {
        const int32_t v = static_cast<int32_t>(br.u32());
        b = (v > kTtaBiasLimit) ? kTtaBiasLimit : ((v < -kTtaBiasLimit) ? -kTtaBiasLimit : v);
    }
    static int8_t weights[Weights];
    br.i8s(weights, Weights);
    layer.weights = weights;
    layer.biases = useBiases ? biases : nullptr;
    layer.requantizers = rqs;

    static int8_t input[In];
    static Calibrator calibrator;
    calibrator.reset();
    const std::size_t calibrationFrames = br.u8() % 4u;
    for (std::size_t f = 0; f < calibrationFrames; ++f)
    {
        br.i8s(input, In);
        calibrator.observe(layer, input);
        emitU32(calibrator.frames);
        emitTargets(calibrator.targets);
    }
    static tinymind::QTTATargets<Channels> targets;
    targets = calibrator.targets;
    if ((br.u8() & 1u) != 0u)
    {
        for (std::size_t c = 0; c < Channels; ++c)
        {
            targets.mean_q16[c] = static_cast<int64_t>(static_cast<int32_t>(br.u32())) * 1024;
            const uint64_t variance = br.u32();
            targets.var_q8[c] = static_cast<int64_t>(variance << (br.u8() % 24u));
        }
    }
    static Adapter adapter;
    adapter.init(layer, targets, br.u8());
    emitU32(adapter.momentum_shift);
    const std::size_t frames = br.u8() % 6u + 1u;
    for (std::size_t f = 0; f < frames; ++f)
    {
        const uint8_t flags = br.u8();
        br.i8s(input, In);
        if ((flags & 1u) != 0u)
        {
            adapter.reset();
        }
        adapter.observe(layer, input);
        if ((flags & 2u) != 0u)
        {
            adapter.update();
        }
        for (std::size_t c = 0; c < Channels; ++c)
        {
            const Rq& rq = adapter.requantizers[c];
            emitU32(static_cast<uint32_t>(rq.multiplier));
            emitU32(static_cast<uint32_t>(rq.shift));
            emitU32(static_cast<uint32_t>(static_cast<int32_t>(rq.zero_point)));
            emitU32(static_cast<uint32_t>(static_cast<int32_t>(rq.qmin)));
            emitU32(static_cast<uint32_t>(static_cast<int32_t>(rq.qmax)));
            emitU32(static_cast<uint32_t>(adapter.biases[c]));
            emitU64(static_cast<uint64_t>(adapter.mean_q16[c]));
            emitU64(static_cast<uint64_t>(adapter.var_q8[c]));
            emitU64(adapter.scaleQ16(c));
        }
    }
}

// Samples scored by a model: the count (byte, % 8 + 1), then F int8 each.
template<std::size_t F, typename Model>
void scoreSamples(ByteReader& br, const Model& model)
{
    const std::size_t samples = br.u8() % 8u + 1u;
    for (std::size_t s = 0; s < samples; ++s)
    {
        int8_t x[F];
        br.i8s(x, F);
        emitU32(static_cast<uint32_t>(model.score(x)));
    }
}

template<std::size_t F, std::size_t K>
void kmeans(ByteReader& br)
{
    int8_t centroids[K * F];
    br.i8s(centroids, K * F);
    uint32_t inverse[K];
    for (uint32_t& v : inverse)
    {
        v = br.u32();
    }
    uint16_t weights[F];
    const bool weighted = (br.u8() & 1u) != 0u;
    for (std::size_t f = 0; weighted && (f < F); ++f)
    {
        weights[f] = br.u16();
    }
    const tinymind::QKMeansAnomaly<F, K> model = {centroids, inverse, weighted ? weights : nullptr};
    scoreSamples<F>(br, model);
}

template<std::size_t F, std::size_t K>
void trainer(ByteReader& br)
{
    tinymind::QKMeansAnomalyTrainer<F, K> t;
    const std::size_t operations = br.u8() % 48u;
    for (std::size_t op = 0; op < operations; ++op)
    {
        const uint8_t kind = br.u8();
        int8_t x[F];
        br.i8s(x, F);
        const uint16_t parameter = br.u16();
        switch (kind % 8u)
        {
        case 0:
        case 1:
        case 2: t.learn(x); break;
        case 3:
            t.calibrate(x);
            emitU32(static_cast<uint32_t>(t.model().score(x)));
            break;
        case 4: t.setFeatureWeighting((parameter & 1u) != 0u); break;
        case 5: t.setMaximumCount(parameter); break;
        case 6: t.reset(); break;
        default:
            emitU32(static_cast<uint32_t>(t.seededClusters()));
            for (std::size_t k = 0; k < K; ++k)
            {
                emitU32(t.learnCount(k));
                emitU32(t.calibrationCount(k));
                emitI8s(t.centroid(k), F);
            }
            for (std::size_t f = 0; f < F; ++f)
            {
                emitU32(t.featureWeight(f));
            }
            emitU32(static_cast<uint32_t>(t.model().score(x)));
            break;
        }
    }
}

template<std::size_t F, std::size_t K>
void diag(ByteReader& br)
{
    int8_t means[K * F];
    br.i8s(means, K * F);
    uint32_t precision[K * F];
    for (uint32_t& v : precision)
    {
        v = br.u32();
    }
    int32_t bias[K];
    for (int32_t& v : bias)
    {
        v = static_cast<int32_t>(br.u32());
    }
    const tinymind::QDiagGaussianAnomaly<F, K> model = {means, precision, bias};
    scoreSamples<F>(br, model);
}

template<std::size_t F, std::size_t K>
void gaussian(ByteReader& br)
{
    typedef tinymind::QGaussianAnomaly<F, K> Model;
    int16_t whitening[K * Model::WhiteningSize];
    for (int16_t& v : whitening)
    {
        v = br.i16();
    }
    int32_t offset[K * F];
    for (int32_t& v : offset)
    {
        const int32_t o = static_cast<int32_t>(br.u32());
        const int32_t limit = 1 << 30;
        v = (o > limit) ? limit : ((o < -limit) ? -limit : o);
    }
    uint8_t shift[K];
    for (uint8_t& v : shift)
    {
        v = static_cast<uint8_t>(br.u8() % 65u);
    }
    int32_t bias[K];
    for (int32_t& v : bias)
    {
        v = static_cast<int32_t>(br.u32());
    }
    const Model model = {whitening, offset, shift, bias};
    scoreSamples<F>(br, model);
}

template<std::size_t K>
void readWeights(ByteReader& br, double* weights)
{
    for (std::size_t k = 0; k < K; ++k)
    {
        weights[k] = static_cast<double>(br.u8() + 1u) / 256.0;
    }
}

template<std::size_t F, std::size_t K>
void diagBuild(ByteReader& br)
{
    double means[K * F];
    double variances[K * F];
    double weights[K];
    for (double& v : means)
    {
        v = static_cast<double>(br.i16()) / 64.0;
    }
    for (double& v : variances)
    {
        v = static_cast<double>(br.u16() + 1u) / 1024.0;
    }
    readWeights<K>(br, weights);
    const float scale = static_cast<float>(br.u16() + 1u) / 4096.0f;
    const int32_t zeroPoint = br.i8();
    const double floor = static_cast<double>(br.u8()) / 64.0;
    int8_t meansOut[K * F];
    uint32_t precision[K * F];
    int32_t bias[K];
    tinymind::buildQDiagGaussianAnomaly(K, F, means, variances, weights, scale, zeroPoint, floor, meansOut, precision,
                                        bias);
    emitI8s(meansOut, K * F);
    for (const uint32_t p : precision)
    {
        emitU32(p);
    }
    emitI32s(bias, K);
    const tinymind::QDiagGaussianAnomaly<F, K> model = {meansOut, precision, bias};
    scoreSamples<F>(br, model);
}

template<std::size_t F, std::size_t K>
void gaussianBuild(ByteReader& br)
{
    typedef tinymind::QGaussianAnomaly<F, K> Model;
    double means[K * F];
    double covariances[K * F * F];
    double weights[K];
    for (double& v : means)
    {
        v = static_cast<double>(br.i16()) / 64.0;
    }
    for (double& v : covariances)
    {
        v = static_cast<double>(br.i16()) / 256.0;
    }
    readWeights<K>(br, weights);
    const float scale = static_cast<float>(br.u16() + 1u) / 4096.0f;
    const int32_t zeroPoint = br.i8();
    const double regularization = static_cast<double>(br.u8()) / 256.0;
    double workspace[F * (F + 1)];
    int16_t whitening[K * Model::WhiteningSize];
    int32_t offset[K * F];
    uint8_t shift[K];
    int32_t bias[K];
    const bool built = tinymind::buildQGaussianAnomaly(K, F, means, covariances, weights, scale, zeroPoint,
                                                       regularization, workspace, whitening, offset, shift, bias);
    emitU32(built ? 1u : 0u);
    if (!built)
    {
        return;
    }
    for (const int16_t w : whitening)
    {
        emitU32(static_cast<uint32_t>(static_cast<int32_t>(w)));
    }
    emitI32s(offset, K * F);
    for (const uint8_t s : shift)
    {
        emitU32(s);
    }
    emitI32s(bias, K);
    const Model model = {whitening, offset, shift, bias};
    scoreSamples<F>(br, model);
}

void readValue(ByteReader& br, int8_t& v)
{
    v = br.i8();
}

void readValue(ByteReader& br, int16_t& v)
{
    v = br.i16();
}

template<typename T, std::size_t N>
void reconstruction(ByteReader& br)
{
    const int32_t multiplier = static_cast<int32_t>(br.u32() % (1u << 23)) + 1;
    T zx = 0;
    T zy = 0;
    readValue(br, zx);
    readValue(br, zy);
    T x[N];
    T y[N];
    for (T& v : x)
    {
        readValue(br, v);
    }
    for (T& v : y)
    {
        readValue(br, v);
    }
    const tinymind::QReconstructionError<T> model = {multiplier, zx, zy};
    emitU64(model.squaredError(x, y, N));
    emitU32(model.score(x, y, N));
    const uint64_t low = br.u32();
    const uint64_t high = br.u32();
    const uint32_t count = br.u32();
    emitU32(tinymind::QReconstructionError<T>::score((high << 32) | low, count));
    const uint32_t words[2] = {br.u32(), br.u32()};
    float scales[2];
    std::memcpy(scales, words, sizeof(scales));
    tinymind::QReconstructionError<T> built = {0, 0, 0};
    const bool ok = tinymind::buildQReconstructionError<T>(scales[0], zx, scales[1], zy, built);
    emitU32(ok ? static_cast<uint32_t>(built.multiplier) : 0u);
    const uint64_t wideLow = br.u32();
    const uint64_t wideHigh = br.u32();
    const uint64_t total = model.squaredError(x, y, N, (high << 32) | low);
    emitU64(total);
    emitU32(tinymind::QReconstructionError<T>::score(total, (wideHigh << 32) | wideLow));
}

typedef void (*Config)(ByteReader&);

#define OUT(N, PAD, K, S) (((N) + (PAD) - (K)) / (S) + 1)
#define DENSE(V, IN, OUT_)                                                                  \
    &layer<V, tinymind::QPointwiseBackward<V, 1, IN, OUT_>, IN, 1, OUT_, IN * OUT_>
#define POINTWISE(V, H, W, C, F)                                                            \
    &layer<V, tinymind::QPointwiseBackward<V, H * W, C, F>, H * W * C, H * W, F, F * C>
#define CONV(V, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR)                                       \
    &layer<V, tinymind::QConv2DBackward<V, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR>, H * W * C, \
           OUT(H, PT + PB, KH, SH) * OUT(W, PL + PR, KW, SW), F, F * KH * KW * C>
#define DEPTHWISE(V, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR)                                     \
    &layer<V, tinymind::QDepthwiseBackward<V, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR>, H * W * C, \
           OUT(H, PT + PB, KH, SH) * OUT(W, PL + PR, KW, SW), C, C * KH * KW>
#define TTA_CONV(STEP, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR)                                             \
    &tta<tinymind::QConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR>, \
         STEP, H * W * C, F * KH * KW * C>
#define TTA_DEPTHWISE(STEP, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR)                                          \
    &tta<tinymind::QDepthwiseConv2D<int8_t, int8_t, int32_t, int8_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR>, \
         STEP, H * W * C, C * KH * KW>
#define TTA_POINTWISE(STEP, H, W, C, F)                                                                        \
    &tta<tinymind::QPointwiseConv2DPerChannel<int8_t, int8_t, int32_t, int8_t, H, W, C, F>, STEP, H * W * C, \
         F * C>

const Config kConfigs[] = {
    //          V     IN OUT
    DENSE(    float,  12,  5),
    DENSE(      Q16,   7,  3),
    DENSE(     Q12R,   1,  1),
    DENSE(   double,  33,  4),
    //          V     H  W  C  F
    POINTWISE(   Q8,  3, 4, 6, 5),
    POINTWISE(float,  2, 2, 4, 3),
    //       V       H  W  C KH KW SH SW  F PT PB PL PR
    CONV(  float,    6, 7, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1),
    CONV(   Q12R,    7, 6, 2, 3, 2, 2, 1, 3, 1, 0, 0, 1),
    CONV(    Q16,    4, 4, 1, 2, 2, 1, 1, 2, 0, 0, 0, 0),
    CONV( double,    5, 5, 2, 3, 3, 2, 2, 3, 1, 1, 1, 1),
    //          V    H  W  C KH KW SH SW PT PB PL PR
    DEPTHWISE(float, 6, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1),
    DEPTHWISE(  Q16, 7, 7, 3, 3, 3, 2, 2, 0, 1, 1, 0),
    DEPTHWISE(   Q8, 4, 4, 2, 2, 2, 1, 1, 0, 0, 0, 0),
    //       V       H  W  C KH KW SH SW PT PB PL PR
    &maxPool<float,  6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0>,
    &maxPool<Q16,    5, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1>,
    &avgPool<double, 6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0>,
    &avgPool<Q12R,   5, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1>,
    &avgPool<float,  4, 3, 5, 4, 3, 1, 1, 0, 0, 0, 0>,
    &avgPool<Q8,     2, 2, 3, 2, 2, 1, 1, 0, 0, 0, 0>,
    //       STEP H  W  C KH KW SH SW  F PT PB PL PR
    TTA_CONV(   1, 6, 6, 2, 3, 3, 1, 1, 3, 0, 0, 0, 0),
    TTA_CONV(   4, 5, 7, 3, 3, 2, 2, 1, 2, 1, 1, 0, 1),
    //            STEP H  W  C KH KW SH SW PT PB PL PR
    TTA_DEPTHWISE(   2, 5, 5, 3, 3, 3, 1, 1, 1, 1, 1, 1),
    TTA_DEPTHWISE(   3, 4, 4, 2, 2, 2, 2, 2, 0, 0, 0, 0),
    //            STEP H  W  C  F
    TTA_POINTWISE(   3, 3, 3, 4, 2),
    TTA_POINTWISE(   1, 1, 2, 8, 5),
    //      F  K
    &kmeans<4, 3>,
    &kmeans<16, 5>,
    &trainer<3, 2>,
    &trainer<8, 4>,
    &trainer<1, 3>,
    &diag<5, 2>,
    &diag<1, 1>,
    &gaussian<3, 2>,
    &gaussian<6, 1>,
    &diagBuild<4, 2>,
    &gaussianBuild<3, 2>,
    &gaussianBuild<5, 1>,
    //              T        N
    &reconstruction<int8_t,  9>,
    &reconstruction<int16_t, 6>,
};

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
    if (size < 1)
    {
        return 0;
    }
    constexpr std::size_t count = sizeof(kConfigs) / sizeof(kConfigs[0]);
    const std::size_t config = data[0] % count;
    // The table size first: a list that drifted from the Rust one differs on
    // every input.
    emitU32(static_cast<uint32_t>(count));
    emitU32(static_cast<uint32_t>(config));
    ByteReader br(data + 1, size - 1);
    kConfigs[config](br);
    return 0;
}
