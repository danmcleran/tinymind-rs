// Sweep of tinymind (C++) v22.0's detection post-processing
// (cpp/qdetection.hpp: QDetectionPostProcess, the table builders,
// qDetectionScoreThreshold, qDetectionBoxesAlwaysValid) for
// tests/detection_sweep.rs. It runs tinymind's TFLite Micro golden
// (unit_test/quantization/qdetection_golden.hpp: 11 cases, 44 input sets)
// and prints each case's parameters, anchors and inputs, which the Rust test
// reads back, every output slot as float bits, and how many values differ
// from TFLite Micro's (0, or the golden would be wrong); then random cases
// (inputs from an LCG both sides draw) with their outputs only; then what
// qDetectionBoxesAlwaysValid says of anchors and scales with special values
// (a NaN center and a table that falls passed before tinymind (C++) #467). Output:
// tests/golden/detection/stdout.txt.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "qdetection.hpp"
#include "qdetection_golden.hpp"

namespace
{
    float floatOf(uint32_t bits)
    {
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    uint32_t bitsOf(float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    uint64_t tableHash(const double* t)
    {
        uint64_t h = 0xCBF29CE484222325ull;
        for (int k = 0; k < 256; ++k)
        {
            uint64_t bits;
            std::memcpy(&bits, &t[k], sizeof(bits));
            for (int b = 0; b < 8; ++b)
            {
                h = (h ^ ((bits >> (8 * b)) & 0xFFu)) * 0x100000001B3ull;
            }
        }
        return h;
    }

    struct Lcg
    {
        uint32_t s;
        uint32_t next()
        {
            s = s * 1664525u + 1013904223u;
            return s;
        }
        uint32_t pick(uint32_t n)
        {
            return (next() >> 8) % n;
        }
        int8_t i8()
        {
            return static_cast<int8_t>(static_cast<int32_t>(pick(256)) - 128);
        }
    };

    struct Options
    {
        float boxScale;
        int32_t boxZeroPoint;
        float scoreScale;
        int32_t scoreZeroPoint;
        float scoreThreshold;
        float iouThreshold;
        float yScale;
        float xScale;
        float hScale;
        float wScale;
    };

    template<typename Post>
    struct Runner
    {
        double yTable[256];
        double xTable[256];
        double hTable[256];
        double wTable[256];
        std::vector<float> anchors;
        Post post;

        void build(const Options& o, const std::vector<float>& a)
        {
            anchors = a;
            tinymind::buildQDetectionHalfSizeTable(o.boxScale, o.boxZeroPoint, o.hScale, hTable);
            tinymind::buildQDetectionHalfSizeTable(o.boxScale, o.boxZeroPoint, o.wScale, wTable);
            tinymind::buildQDetectionCenterTable(o.boxScale, o.boxZeroPoint, o.yScale, yTable);
            tinymind::buildQDetectionCenterTable(o.boxScale, o.boxZeroPoint, o.xScale, xTable);
            post.params.yCenterTable = yTable;
            post.params.xCenterTable = xTable;
            post.params.hHalfSizeTable = hTable;
            post.params.wHalfSizeTable = wTable;
            post.params.anchors = anchors.data();
            post.params.scoreScale = o.scoreScale;
            post.params.scoreZeroPoint = o.scoreZeroPoint;
            post.params.scoreThreshold =
                tinymind::qDetectionScoreThreshold(o.scoreScale, o.scoreZeroPoint, o.scoreThreshold);
            post.params.iouThreshold = o.iouThreshold;
            std::printf("  params box=0x%08X,%d score=0x%08X,%d threshold=0x%08X iou=0x%08X "
                        "scales=0x%08X,0x%08X,0x%08X,0x%08X\n",
                        bitsOf(o.boxScale), o.boxZeroPoint, bitsOf(o.scoreScale), o.scoreZeroPoint,
                        bitsOf(o.scoreThreshold), bitsOf(o.iouThreshold), bitsOf(o.yScale), bitsOf(o.xScale),
                        bitsOf(o.hScale), bitsOf(o.wScale));
            std::printf("  tables y=%016llx x=%016llx h=%016llx w=%016llx threshold_q=%d valid=%d\n",
                        static_cast<unsigned long long>(tableHash(yTable)),
                        static_cast<unsigned long long>(tableHash(xTable)),
                        static_cast<unsigned long long>(tableHash(hTable)),
                        static_cast<unsigned long long>(tableHash(wTable)), post.params.scoreThreshold,
                        tinymind::qDetectionBoxesAlwaysValid(post) ? 1 : 0);
        }

        // Runs one set and prints every output slot.
        void run(const int8_t* enc, const int8_t* scores, typename Post::OutputType& out)
        {
            static typename Post::Scratch scratch;
            post.forward(enc, scores, out, scratch);
            std::printf("    count=%zu\n", out.count);
            for (std::size_t k = 0; k < Post::MaxDetections; ++k)
            {
                std::printf("    det %08X %08X %08X %08X %d %08X\n", bitsOf(out.boxes[k].ymin),
                            bitsOf(out.boxes[k].xmin), bitsOf(out.boxes[k].ymax), bitsOf(out.boxes[k].xmax),
                            out.classes[k], bitsOf(out.scores[k]));
            }
        }
    };

    void printRow(const char* label, const int8_t* v, std::size_t n)
    {
        std::printf("    %s", label);
        for (std::size_t i = 0; i < n; ++i)
        {
            std::printf(" %d", v[i]);
        }
        std::printf("\n");
    }

    template<typename Post>
    void golden(const char* name, std::size_t sets, std::size_t stride, uint32_t boxScale, int32_t boxZp,
                uint32_t scoreScale, int32_t scoreZp, uint32_t scoreThreshold, uint32_t iou, uint32_t y, uint32_t x,
                uint32_t h, uint32_t w, const uint32_t* anchorBits, const int8_t* enc, const int8_t* scores,
                const uint32_t* boxBits, const int32_t* classes, const uint32_t* scoreBits, const uint32_t* counts)
    {
        const std::size_t nb = Post::NumBoxes;
        const std::size_t ncb = Post::NumClassesWithBackground;
        const std::size_t m = Post::MaxDetections;
        std::printf("golden %s sets=%zu\n", name, sets);
        std::vector<float> anchors(nb * 4u);
        std::printf("  anchors");
        for (std::size_t i = 0; i < anchors.size(); ++i)
        {
            anchors[i] = floatOf(anchorBits[i]);
            std::printf(" %08X", anchorBits[i]);
        }
        std::printf("\n");
        static Runner<Post> r;
        const Options o{floatOf(boxScale), boxZp, floatOf(scoreScale), scoreZp, floatOf(scoreThreshold),
                        floatOf(iou), floatOf(y), floatOf(x), floatOf(h), floatOf(w)};
        r.build(o, anchors);
        std::size_t mismatches = 0;
        for (std::size_t s = 0; s < sets; ++s)
        {
            std::printf("  set %zu\n", s);
            printRow("enc", enc + s * nb * stride, nb * stride);
            printRow("scores", scores + s * nb * ncb, nb * ncb);
            typename Post::OutputType out;
            r.run(enc + s * nb * stride, scores + s * nb * ncb, out);
            mismatches += (out.count != counts[s]) ? 1u : 0u;
            for (std::size_t k = 0; k < m; ++k)
            {
                const float box[4] = {out.boxes[k].ymin, out.boxes[k].xmin, out.boxes[k].ymax, out.boxes[k].xmax};
                for (std::size_t c = 0; c < 4u; ++c)
                {
                    mismatches += (bitsOf(box[c]) != boxBits[(s * m + k) * 4u + c]) ? 1u : 0u;
                }
                mismatches += (out.classes[k] != classes[s * m + k]) ? 1u : 0u;
                mismatches += (bitsOf(out.scores[k]) != scoreBits[s * m + k]) ? 1u : 0u;
            }
        }
        std::printf("  mismatches_vs_tflm=%zu\n", mismatches);
    }

    // Random anchors, encodings and scores; outputs only (the Rust test
    // draws the same inputs).
    template<typename Post, std::size_t Stride>
    void randomCase(const char* name, Lcg& rng, const Options& o, std::size_t sets)
    {
        const std::size_t nb = Post::NumBoxes;
        const std::size_t ncb = Post::NumClassesWithBackground;
        std::printf("random %s sets=%zu\n", name, sets);
        std::vector<float> anchors(nb * 4u);
        for (std::size_t i = 0; i < nb; ++i)
        {
            anchors[i * 4u + 0u] = static_cast<float>(rng.pick(256)) / 256.0f;
            anchors[i * 4u + 1u] = static_cast<float>(rng.pick(256)) / 256.0f;
            anchors[i * 4u + 2u] = static_cast<float>(13u + rng.pick(115)) / 256.0f;
            anchors[i * 4u + 3u] = static_cast<float>(13u + rng.pick(115)) / 256.0f;
        }
        static Runner<Post> r;
        r.build(o, anchors);
        std::vector<int8_t> enc(nb * Stride);
        std::vector<int8_t> scores(nb * ncb);
        for (std::size_t s = 0; s < sets; ++s)
        {
            for (auto& v : enc) v = rng.i8();
            for (auto& v : scores) v = rng.i8();
            std::printf("  set %zu\n", s);
            typename Post::OutputType out;
            r.run(enc.data(), scores.data(), out);
        }
    }

    // One anchor and the scales y, x, h, w; box scale 0.05, zero point 0.
    bool valid(const float (&v)[8])
    {
        double y[256];
        double x[256];
        double h[256];
        double w[256];
        tinymind::buildQDetectionCenterTable(0.05f, 0, v[4], y);
        tinymind::buildQDetectionCenterTable(0.05f, 0, v[5], x);
        tinymind::buildQDetectionHalfSizeTable(0.05f, 0, v[6], h);
        tinymind::buildQDetectionHalfSizeTable(0.05f, 0, v[7], w);
        tinymind::QDetectionPostProcess<1, 1, 1, 1, false> post{};
        post.params.yCenterTable = y;
        post.params.xCenterTable = x;
        post.params.hHalfSizeTable = h;
        post.params.wHalfSizeTable = w;
        post.params.anchors = v;
        post.params.scoreScale = 1.0f / 256.0f;
        post.params.scoreZeroPoint = -128;
        post.params.iouThreshold = 0.5f;
        return tinymind::qDetectionBoxesAlwaysValid(post);
    }

    void validity(Lcg& rng)
    {
        const float good[8] = {0.5f, 0.5f, 0.2f, 0.2f, 10.0f, 10.0f, 5.0f, 5.0f};
        const float special[14] = {floatOf(0x7FC00000u), floatOf(0x7F800000u), floatOf(0xFF800000u), 0.0f, -0.0f,
                                   1e30f, -1e30f, 1e-30f, -1e-30f, -5.0f, -0.05f, 1e-5f, 1e6f, -1e6f};
        const char* const names[8] = {"y", "x", "h", "w", "y_scale", "x_scale", "h_scale", "w_scale"};
        for (int i = 0; i < 8; ++i)
        {
            std::printf("valid %s ", names[i]);
            for (const float s : special)
            {
                float v[8];
                std::memcpy(v, good, sizeof(v));
                v[i] = s;
                std::printf("%d", valid(v) ? 1 : 0);
            }
            std::printf("\n");
        }
        // Random: a special value in one place of four, else any float within
        // 2^-32 to 2^31 of either sign.
        for (int row = 0; row < 16; ++row)
        {
            std::printf("valid random ");
            for (int trial = 0; trial < 64; ++trial)
            {
                float v[8];
                for (int i = 0; i < 8; ++i)
                {
                    const uint32_t kind = rng.pick(8);
                    const uint32_t word = rng.next();
                    const uint32_t exponent = 95u + rng.pick(64);
                    v[i] = (kind == 0) ? special[word % 14u]
                                       : ((kind == 1) ? floatOf((word & 0x807FFFFFu) | (exponent << 23)) : good[i]);
                }
                std::printf("%d", valid(v) ? 1 : 0);
            }
            std::printf("\n");
        }
    }
}

#define GOLDEN(NAME, STRIDE, ...)                                                                                     \
    golden<tinymind::QDetectionPostProcess<__VA_ARGS__> >(                                                          \
        #NAME, qdetection_golden::k##NAME##Sets, STRIDE, qdetection_golden::k##NAME##BoxScaleBits,                    \
        qdetection_golden::k##NAME##BoxZeroPoint, qdetection_golden::k##NAME##ScoreScaleBits,                         \
        qdetection_golden::k##NAME##ScoreZeroPoint, qdetection_golden::k##NAME##ScoreThresholdBits,                   \
        qdetection_golden::k##NAME##IouThresholdBits, qdetection_golden::k##NAME##YScaleBits,                         \
        qdetection_golden::k##NAME##XScaleBits, qdetection_golden::k##NAME##HScaleBits,                               \
        qdetection_golden::k##NAME##WScaleBits, qdetection_golden::k##NAME##AnchorBits,                               \
        qdetection_golden::k##NAME##BoxEncodings, qdetection_golden::k##NAME##ClassScores,                            \
        qdetection_golden::k##NAME##BoxBits, qdetection_golden::k##NAME##Classes,                                     \
        qdetection_golden::k##NAME##ScoreBits, qdetection_golden::k##NAME##Counts)

int main()
{
    using tinymind::QDetectionPostProcess;
    // NumBoxes, NumClassesWithBackground, NumClasses, MaxDetections, RegularNms, DetectionsPerClass, BoxStride
    GOLDEN(FastBackground, 4, 64, 4, 3, 64, false, 100, 4);
    GOLDEN(FastNoBackground, 6, 40, 5, 5, 6, false, 100, 6);
    GOLDEN(FastTies, 4, 48, 3, 2, 48, false, 100, 4);
    GOLDEN(RegularBackground, 4, 64, 5, 4, 24, true, 5, 4);
    GOLDEN(RegularNoBackground, 4, 50, 2, 2, 20, true, 100, 4);
    GOLDEN(RegularTies, 4, 36, 4, 3, 8, true, 3, 4);
    GOLDEN(FastDuplicates, 4, 32, 3, 2, 32, false, 100, 4);
    GOLDEN(RegularDuplicates, 4, 32, 2, 2, 32, true, 100, 4);
    GOLDEN(FastNearThreshold, 4, 64, 1, 1, 64, false, 100, 4);
    GOLDEN(RegularNearThreshold, 4, 64, 3, 2, 64, true, 100, 4);
    GOLDEN(RegularAsymmetric, 4, 48, 4, 3, 20, true, 8, 4);

    Lcg rng{0xDE7EC7EDu};
    const Options a{0.05f, 0, 1.0f / 256.0f, -128, 0.3f, 0.5f, 10.0f, 10.0f, 5.0f, 5.0f};
    const Options b{0.1f, 3, 0.02f, -10, 0.0f, 0.6f, 8.0f, 9.0f, 4.0f, 6.0f};
    randomCase<QDetectionPostProcess<200, 6, 5, 10, false, 100, 4>, 4>("fast_200x6", rng, a, 6);
    randomCase<QDetectionPostProcess<200, 6, 5, 25, true, 4, 4>, 4>("regular_200x6", rng, a, 6);
    randomCase<QDetectionPostProcess<300, 1, 1, 300, false, 100, 4>, 4>("fast_300x1", rng, b, 6);
    randomCase<QDetectionPostProcess<120, 4, 3, 16, true, 100, 5>, 5>("regular_120x4", rng, b, 6);
    validity(rng);
    return 0;
}
