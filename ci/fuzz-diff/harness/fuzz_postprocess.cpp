/*
 * Fuzz harness for tinymind (C++)'s post-processing: SSD detection
 * post-processing with non-maximum suppression (cpp/qdetection.hpp), the
 * FOMO centroid decoder (cpp/qfomo.hpp) and the uncertainty scores, gates
 * and temporal tracker (cpp/quncertainty.hpp). Written for tinymind-rs's
 * differential fuzzer in tinymind (C++)'s harness style: scripts/fuzz-diff.sh
 * builds it with diff_main.cpp, and ci/fuzz-diff/src/postprocess.rs runs the
 * same bytes through the Rust `int8::detection`, `int8::fomo` and
 * `int8::uncertainty`. Every output goes to tinymind_fuzz::emit, and the two
 * digests must be equal.
 *
 * These read a model's output, so whatever reaches the model's input
 * reaches them; their tables and thresholds come from the model and are
 * fuzzed too. Shapes are template parameters on both sides, so the harness
 * holds a fixed table of configurations (kConfigs below; postprocess.rs lists
 * the same ones in the same order) and the first input byte picks one.
 *
 * Input, every multi-byte field little-endian:
 *
 *   0      configuration, modulo the table size
 *   1..    per kind:
 *
 *   QDetectionPostProcess<Boxes, ClassesWithBackground, Classes, Max,
 *   Regular, PerClass, Stride>:
 *          flags (1: score scale as raw float bits, 2: IoU threshold as raw
 *          float bits); four box tables (y and x center, h and w half size),
 *          each a kind byte (% 3: 0 linear, (i - 128) * scale + offset with
 *          scale and offset int16 / 4096 and / 256; 1 growing, (i + 1) *
 *          uint16 / 8192; 2 raw, 256 doubles of 8 bytes) then a patch count
 *          (byte, % 4) and patches (table byte % 4, index byte, 8 bytes of
 *          double); anchors (Boxes x 4 int16, each / 1024) then a patch
 *          count (byte, % 4) and patches (2 bytes index % (Boxes * 4), 4
 *          bytes of float); score scale (raw 4 bytes, or int16 / 4096), score
 *          zero point (int16), score threshold (int16), IoU threshold (raw 4
 *          bytes, or uint16 / 65535); the box encodings (Boxes x Stride
 *          int8) and class scores (Boxes x ClassesWithBackground int8)
 *
 *   QFomoDecoder<Height, Width, Classes, Max>: threshold (int8), minimum
 *          cells (2 bytes), diagonals (byte & 1), cell pixels (4 bytes), the
 *          scores (Height x Width x Classes int8)
 *
 *   QTemporalUncertainty<Classes, Features, T>: probability and feature
 *          zero points (int16 each), a combiner flag byte (& 1: four
 *          weights and a bias follow, 4 bytes each), the frame count (byte,
 *          % 8 + 1), then per frame: flags (1 reset() first, 2 features
 *          given, 4 confidence given, 8 update() instead of observe() and
 *          score()), the probabilities (Classes T), the features (Features
 *          T), the confidence (4 bytes)
 *
 *   gates: the operation count (byte, % 64), then per operation a kind byte
 *          and four 4-byte operands a, b, c, d, on a QScoreHistogram<16,
 *          uint8_t>, a QScoreHistogram<256, uint16_t>, a QStreamingQuantile
 *          and a QAbstentionGate, and qLog2Q16, qSigmoidQ16, qEntropyQ16
 *
 * The contract the C++ needs, which the decoding enforces: zero points
 * within int16, so that value - zero point fits int32; features, and the
 * stored features' initial 0, within L = isqrt((2^31 - 1) / Features) of
 * the feature zero point (so that zero point is within L of 0), so that no
 * feature norm reaches 2^31 (qCosineDriftQ16 can loop forever past that,
 * see featureLimit). Float tables, anchors
 * and thresholds may be anything (NaN and infinities included: float
 * arithmetic has no undefined behaviour); a NaN is emitted as one canonical
 * NaN, since which NaN an operation returns is not part of either
 * language's float semantics. Reads past the end return 0.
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
#include "qdetection.hpp"
#include "qfomo.hpp"
#include "quncertainty.hpp"

namespace {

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

    uint64_t u64()
    {
        const uint64_t lo = u32();
        const uint64_t hi = u32();
        return lo | (hi << 32);
    }

    float f32bits()
    {
        const uint32_t bits = u32();
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }

    double f64bits()
    {
        const uint64_t bits = u64();
        double d;
        std::memcpy(&d, &bits, 8);
        return d;
    }
};

// Byte by byte, so the digest does not depend on the host's byte order.
void emitU32(uint32_t v)
{
    const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 24)};
    tinymind_fuzz::emit(b, 4);
}

void emitF32(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    emitU32(std::isnan(f) ? 0x7FC00000u : bits);
}

void readTable(ByteReader& br, double* table)
{
    switch (br.u8() % 3u)
    {
    case 0:
    {
        const double scale = static_cast<double>(br.i16()) / 4096.0;
        const double offset = static_cast<double>(br.i16()) / 256.0;
        for (int32_t k = 0; k < 256; ++k)
        {
            table[k] = static_cast<double>(k - 128) * scale + offset;
        }
        break;
    }
    case 1:
    {
        const double scale = static_cast<double>(br.u16()) / 8192.0;
        for (int32_t k = 0; k < 256; ++k)
        {
            table[k] = static_cast<double>(k + 1) * scale;
        }
        break;
    }
    default:
        for (int32_t k = 0; k < 256; ++k)
        {
            table[k] = br.f64bits();
        }
        break;
    }
}

template<std::size_t Boxes, std::size_t ClassesWithBackground, std::size_t Classes, std::size_t Max, bool Regular,
         std::size_t PerClass, std::size_t Stride>
void detection(ByteReader& br)
{
    typedef tinymind::QDetectionPostProcess<Boxes, ClassesWithBackground, Classes, Max, Regular, PerClass, Stride>
        Post;
    const uint8_t flags = br.u8();
    static double tables[4][256];
    for (std::size_t t = 0; t < 4; ++t)
    {
        readTable(br, tables[t]);
    }
    const std::size_t tablePatches = br.u8() % 4u;
    for (std::size_t k = 0; k < tablePatches; ++k)
    {
        const std::size_t t = br.u8() % 4u;
        const std::size_t index = br.u8();
        tables[t][index] = br.f64bits();
    }
    static float anchors[Boxes * 4];
    for (std::size_t k = 0; k < Boxes * 4; ++k)
    {
        anchors[k] = static_cast<float>(br.i16()) / 1024.0f;
    }
    const std::size_t anchorPatches = br.u8() % 4u;
    for (std::size_t k = 0; k < anchorPatches; ++k)
    {
        const std::size_t index = br.u16() % (Boxes * 4);
        anchors[index] = br.f32bits();
    }

    Post post;
    post.params.yCenterTable = tables[0];
    post.params.xCenterTable = tables[1];
    post.params.hHalfSizeTable = tables[2];
    post.params.wHalfSizeTable = tables[3];
    post.params.anchors = anchors;
    post.params.scoreScale = ((flags & 1u) != 0u) ? br.f32bits() : static_cast<float>(br.i16()) / 4096.0f;
    post.params.scoreZeroPoint = br.i16();
    post.params.scoreThreshold = br.i16();
    post.params.iouThreshold = ((flags & 2u) != 0u) ? br.f32bits() : static_cast<float>(br.u16()) / 65535.0f;

    static int8_t boxes[Boxes * Stride];
    static int8_t scores[Boxes * ClassesWithBackground];
    for (std::size_t k = 0; k < Boxes * Stride; ++k)
    {
        boxes[k] = br.i8();
    }
    for (std::size_t k = 0; k < Boxes * ClassesWithBackground; ++k)
    {
        scores[k] = br.i8();
    }

    static typename Post::OutputType out;
    static typename Post::Scratch scratch;
    post.forward(boxes, scores, out, scratch);
    emitU32(static_cast<uint32_t>(out.count));
    for (std::size_t k = 0; k < Max; ++k)
    {
        emitF32(out.boxes[k].ymin);
        emitF32(out.boxes[k].xmin);
        emitF32(out.boxes[k].ymax);
        emitF32(out.boxes[k].xmax);
        emitU32(static_cast<uint32_t>(out.classes[k]));
        emitF32(out.scores[k]);
    }
    emitU32(tinymind::qDetectionBoxesAlwaysValid(post) ? 1u : 0u);
}

template<std::size_t Height, std::size_t Width, std::size_t Classes, std::size_t Max>
void fomo(ByteReader& br)
{
    typedef tinymind::QFomoDecoder<Height, Width, Classes, Max> Decoder;
    Decoder decoder;
    decoder.threshold = br.i8();
    decoder.minCells = br.u16();
    decoder.connectDiagonals = (br.u8() & 1u) != 0u;
    const uint32_t cellPixels = br.u32();
    static int8_t scores[Height * Width * Classes];
    for (std::size_t k = 0; k < Height * Width * Classes; ++k)
    {
        scores[k] = br.i8();
    }
    tinymind::QFomoDetection detections[Max];
    static typename Decoder::Workspace workspace;
    const std::size_t count = decoder.decode(scores, detections, workspace);
    emitU32(static_cast<uint32_t>(count));
    for (std::size_t k = 0; k < count; ++k)
    {
        const tinymind::QFomoDetection& d = detections[k];
        emitU32(d.y);
        emitU32(d.x);
        emitU32(d.cells);
        emitU32(d.classIndex);
        emitU32(static_cast<uint32_t>(static_cast<int32_t>(d.score)));
        emitU32(tinymind::qFomoToPixels(d.y, cellPixels));
        emitU32(tinymind::qFomoToPixels(d.x, cellPixels));
    }
}

template<typename T>
T readValue(ByteReader& br);

template<>
int8_t readValue<int8_t>(ByteReader& br)
{
    return br.i8();
}

template<>
int16_t readValue<int16_t>(ByteReader& br)
{
    return br.i16();
}

// The largest |feature - zero point| the harness passes: Features of them
// squared stay below 2^31. qCosineDriftQ16 hangs when one norm reaches 2^31
// and its scale-down empties the other (a tinymind (C++) bug, written up;
// the Rust returns 32768 there).
uint32_t featureLimit(std::size_t features)
{
    const uint32_t cap = 0x7FFFFFFFu / static_cast<uint32_t>(features);
    uint32_t root = 0;
    while ((static_cast<uint64_t>(root) + 1u) * (root + 1u) <= cap)
    {
        ++root;
    }
    return root;
}

template<typename T>
T clampFeature(T v, int32_t zero, uint32_t limit)
{
    const int64_t lo = static_cast<int64_t>(zero) - limit;
    const int64_t hi = static_cast<int64_t>(zero) + limit;
    const int64_t x = static_cast<int64_t>(v);
    return static_cast<T>((x < lo) ? lo : ((x > hi) ? hi : x));
}

template<std::size_t Classes, std::size_t Features, typename T>
void temporal(ByteReader& br)
{
    typedef tinymind::QTemporalUncertainty<Classes, Features, T> Tracker;
    static Tracker tracker;
    const int32_t probabilityZero = br.i16();
    // The stored features start at 0, so the zero point too stays within
    // the limit of 0.
    int32_t featureZero = br.i16();
    if (Features != 0)
    {
        const int32_t limit = static_cast<int32_t>(featureLimit(Features));
        featureZero = (featureZero < -limit) ? -limit : ((featureZero > limit) ? limit : featureZero);
    }
    tracker.init(probabilityZero, featureZero);
    if ((br.u8() & 1u) != 0u)
    {
        int32_t weights[4];
        for (std::size_t k = 0; k < 4; ++k)
        {
            weights[k] = static_cast<int32_t>(br.u32());
        }
        const int32_t bias = static_cast<int32_t>(br.u32());
        tracker.setCombiner(weights, bias);
    }
    const std::size_t frames = br.u8() % 8u + 1u;
    for (std::size_t f = 0; f < frames; ++f)
    {
        const uint8_t flags = br.u8();
        T probabilities[Classes];
        T features[(Features == 0) ? 1 : Features];
        for (std::size_t k = 0; k < Classes; ++k)
        {
            probabilities[k] = readValue<T>(br);
        }
        for (std::size_t k = 0; k < Features; ++k)
        {
            features[k] = clampFeature(readValue<T>(br), featureZero, featureLimit(Features));
        }
        const uint32_t confidenceRead = br.u32();
        if ((flags & 1u) != 0u)
        {
            tracker.reset();
        }
        const T* const featureValues = ((flags & 2u) != 0u) ? features : 0;
        const uint32_t confidence =
            ((flags & 4u) != 0u) ? confidenceRead : Tracker::kConfidenceFromProbabilities;
        std::size_t predicted = 0;
        if ((flags & 8u) != 0u)
        {
            emitU32(tracker.update(probabilities, featureValues, &predicted, confidence));
        }
        else
        {
            const typename Tracker::Scores s = tracker.observe(probabilities, featureValues, &predicted, confidence);
            emitU32(s.disagreement);
            emitU32(s.drift);
            emitU32(s.flips);
            emitU32(s.confidence);
            emitU32(static_cast<uint32_t>(tracker.logitQ12(s)));
            emitU32(tracker.score(s));
        }
        emitU32(static_cast<uint32_t>(predicted));
        emitU32(static_cast<uint32_t>(tracker.held));

        std::size_t index = 0;
        emitU32(tinymind::qMarginUncertainty(probabilities, Classes, &index));
        emitU32(static_cast<uint32_t>(index));
        emitU32(tinymind::qMaxProbUncertainty(probabilities, Classes, &index));
        emitU32(static_cast<uint32_t>(index));
    }
}

void gates(ByteReader& br)
{
    static tinymind::QScoreHistogram<16, uint8_t> small;
    static tinymind::QScoreHistogram<256, uint16_t> large;
    small.reset();
    large.reset();
    tinymind::QStreamingQuantile quantile;
    tinymind::QAbstentionGate gate;
    const std::size_t count = br.u8() % 64u;
    for (std::size_t k = 0; k < count; ++k)
    {
        const uint8_t kind = br.u8();
        const uint32_t a = br.u32();
        const uint32_t b = br.u32();
        const uint32_t c = br.u32();
        const uint32_t d = br.u32();
        switch (kind % 13u)
        {
        case 0: small.add(a); break;
        case 1: large.add(a); break;
        case 2: small.reset(); break;
        case 3:
            emitU32(small.conformalThreshold(a));
            emitU32(small.total);
            break;
        case 4:
            emitU32(large.conformalThreshold(a));
            emitU32(large.total);
            break;
        case 5:
            emitU32(quantile.init(a, b, c, d) ? 1u : 0u);
            emitU32(quantile.threshold());
            break;
        case 6:
            quantile.update(a);
            emitU32(quantile.threshold());
            emitU32(static_cast<uint32_t>(quantile.estimate));
            break;
        case 7:
            emitU32(gate.init(a, b, c) ? 1u : 0u);
            emitU32(gate.threshold);
            emitU32(gate.rateQ16);
            break;
        case 8:
            emitU32(gate.abstain(a) ? 1u : 0u);
            emitU32(gate.rateQ16);
            break;
        case 9: emitU32(tinymind::qLog2Q16(static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32))); break;
        case 10: emitU32(tinymind::qSigmoidQ16(static_cast<int32_t>(a))); break;
        case 11:
        {
            const uint32_t masses[4] = {a, b, c, d};
            emitU32(tinymind::qEntropyQ16(masses, 4, d ^ c));
            break;
        }
        default:
            for (std::size_t i = 0; i < 16; ++i)
            {
                emitU32(small.counts[i]);
            }
            break;
        }
    }
}

typedef void (*Config)(ByteReader&);

const Config kConfigs[] = {
    //        Boxes ClassesWithBg Classes Max Regular PerClass Stride
    detection<   1,      1,       1,      1,  false,   100,     4>,
    detection<   4,      2,       1,      2,  false,   100,     4>,
    detection<   8,      3,       3,      3,  true,      2,     4>,
    detection<  16,      4,       3,      5,  true,    100,     4>,
    detection<  16,      5,       5,      4,  false,   100,     6>,
    detection<  32,      2,       2,     10,  true,      3,     4>,
    detection<  64,      7,       6,      8,  false,   100,     4>,
    detection< 100,      4,       3,     10,  true,      5,     5>,
    //   Height Width Classes Max
    fomo<  1,    1,     2,     1>,
    fomo<  2,    3,     3,     2>,
    fomo<  4,    4,     2,     3>,
    fomo<  5,    7,     4,     4>,
    fomo<  8,    8,     3,     5>,
    fomo< 12,   12,     5,    10>,
    fomo< 32,   32,     2,    20>,
    //       Classes Features T
    temporal<  2,     0,  int8_t>,
    temporal<  4,     3,  int8_t>,
    temporal< 10,     8,  int8_t>,
    temporal<  3,     2,  int16_t>,
    temporal<  5,     0,  int16_t>,
    gates,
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
