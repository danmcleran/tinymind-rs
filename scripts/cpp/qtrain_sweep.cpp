// Sweep of tinymind (C++) v23.0's on-device training (cpp/qtrain.hpp:
// QPointwiseBackward, QConv2DBackward, QDepthwiseBackward, QMaxPoolBackward,
// QAvgPoolBackward, the delta masks) and of the QValue arithmetic it adds
// (RoundUpPolicy products, QValue * int) for tests/qtrain_sweep.rs.
//
// Every layer case runs four steps in double, float, Q16.16 (truncating
// products) and Q12.20 with RoundUpPolicy (the format tinymind (C++)
// generates training code in), each from the same draws of an LCG the Rust
// test repeats: weights, biases, inputs, scales, then per step the deltas,
// the mask's clamps and outputs. A step masks the deltas, computes the input
// deltas, adds them again with accumulate, updates the biases and then the
// weights of all channels (steps 0 and 3), two (step 1) or one (step 2).
// The "limit" cases at the end run the same layers in Q16.16, Q12.20 with
// RoundUpPolicy, Q8.8 and Q8.8 with RoundUpPolicy on deltas, scales and
// learning rates of any size, where sums, products and steps pass the ends of
// the format. They are held there (since tinymind (C++) #436), as are the sums
// of qAddDeltas. A layer's input delta is limited once, at the end of its sum:
// the "overlap" cases do the same with pools whose windows share inputs, and
// the "back" cases take sums out of the format and back into it.
// Values print as bit patterns (raw words for QValues); arrays as FNV-1a
// hashes of those bits. Output: tests/golden/qtrain/stdout.txt.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "qformat.hpp"
#include "qtrain.hpp"

namespace
{
    typedef tinymind::QValue<16, 16, true> Q16;
    typedef tinymind::QValue<12, 20, true, tinymind::RoundUpPolicy> Q12R;
    typedef tinymind::QValue<8, 8, true> Q8;
    typedef tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy> Q8R;
    typedef tinymind::QValue<28, 4, true> Q28;

    // Set for the "limit" cases.
    bool gLimit = false;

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

    struct Fnv
    {
        uint64_t h = 0xCBF29CE484222325ull;
        void bytes(uint64_t bits, int count)
        {
            for (int b = 0; b < count; ++b)
            {
                h = (h ^ ((bits >> (8 * b)) & 0xFFu)) * 0x100000001B3ull;
            }
        }
    };

    // A raw word for a "limit" case: an end of the storage, or a value of at
    // most `bits` bits, of either sign.
    int32_t wideRaw(Lcg& rng, const uint32_t storageBits, const uint32_t bits)
    {
        const int64_t largest = (static_cast<int64_t>(1) << (storageBits - 1)) - 1;
        const uint32_t kind = rng.pick(16);
        if (kind == 0)
        {
            return static_cast<int32_t>(largest);
        }
        if (kind == 1)
        {
            return static_cast<int32_t>(-largest - 1);
        }
        const uint32_t magnitude = rng.next() >> (32u - 1u - rng.pick(bits));
        return ((kind & 1u) != 0u) ? -static_cast<int32_t>(magnitude) : static_cast<int32_t>(magnitude);
    }

    template<typename V>
    struct Traits;

    template<>
    struct Traits<double>
    {
        static const char* name() { return "f64"; }
        static double of(const double x) { return x; }
        static double wide(Lcg&, const uint32_t) { return 0.0; }
        static uint64_t bits(const double v)
        {
            uint64_t b;
            std::memcpy(&b, &v, sizeof(b));
            return b;
        }
        static const int bytes = 8;
    };

    template<>
    struct Traits<float>
    {
        static const char* name() { return "f32"; }
        static float of(const double x) { return static_cast<float>(x); }
        static float wide(Lcg&, const uint32_t) { return 0.0f; }
        static uint64_t bits(const float v)
        {
            uint32_t b;
            std::memcpy(&b, &v, sizeof(b));
            return b;
        }
        static const int bytes = 4;
    };

    template<typename Q>
    struct QTraits
    {
        static Q of(const double x)
        {
            const double scale = static_cast<double>(1u << Q::NumberOfFractionalBits);
            return Q(static_cast<typename Q::FullWidthFieldType>(static_cast<int32_t>(x * scale)));
        }
        // At most bitsLost bits short of the storage's.
        static Q wide(Lcg& rng, const uint32_t bitsLost)
        {
            const uint32_t storageBits = 8u * static_cast<uint32_t>(sizeof(typename Q::FullWidthValueType));
            return Q(static_cast<typename Q::FullWidthFieldType>(wideRaw(rng, storageBits, storageBits - 1u - bitsLost)));
        }
        static uint64_t bits(const Q v)
        {
            return static_cast<uint32_t>(static_cast<int32_t>(v.getValue()));
        }
        static const int bytes = 4;
    };

    template<>
    struct Traits<Q16> : QTraits<Q16>
    {
        static const char* name() { return "q16.16"; }
    };

    template<>
    struct Traits<Q12R> : QTraits<Q12R>
    {
        static const char* name() { return "q12.20r"; }
    };

    template<>
    struct Traits<Q8> : QTraits<Q8>
    {
        static const char* name() { return "q8.8"; }
    };

    template<>
    struct Traits<Q8R> : QTraits<Q8R>
    {
        static const char* name() { return "q8.8r"; }
    };

    template<>
    struct Traits<Q28> : QTraits<Q28>
    {
        static const char* name() { return "q28.4"; }
    };

    template<typename V>
    uint64_t hashValues(const V* v, const std::size_t n)
    {
        Fnv f;
        for (std::size_t k = 0; k < n; ++k)
        {
            f.bytes(Traits<V>::bits(v[k]), Traits<V>::bytes);
        }
        return f.h;
    }

    uint64_t hashWeights(const int8_t* w, const std::size_t n)
    {
        Fnv f;
        for (std::size_t k = 0; k < n; ++k)
        {
            f.bytes(static_cast<uint8_t>(w[k]), 1);
        }
        return f.h;
    }

    uint64_t hashBiases(const int32_t* b, const std::size_t n)
    {
        Fnv f;
        for (std::size_t k = 0; k < n; ++k)
        {
            f.bytes(static_cast<uint32_t>(b[k]), 4);
        }
        return f.h;
    }

    // A layer's parameters and scales, drawn in this order: input zero
    // point, s_x, s_w per channel, weights, biases, input.
    template<typename V>
    struct Setup
    {
        int8_t zeroPoint;
        std::vector<V> weightScales;
        std::vector<V> inverseWeightScales;
        tinymind::QTrainScales<V> scales;
        std::vector<int8_t> weights;
        std::vector<int32_t> biases;
        std::vector<int8_t> input;

        Setup(Lcg& rng, const std::size_t channels, const std::size_t weightCount, const std::size_t inputCount)
            : weightScales(channels), inverseWeightScales(channels), weights(weightCount), biases(channels),
              input(inputCount)
        {
            zeroPoint = rng.i8();
            const double inputScale = 0.002 + 0.00006 * static_cast<double>(rng.pick(1000));
            scales.inputScale = Traits<V>::of(inputScale);
            scales.inverseInputScale = Traits<V>::of(1.0 / inputScale);
            for (std::size_t c = 0; c < channels; ++c)
            {
                const double s = 0.001 + 0.00002 * static_cast<double>(rng.pick(1000));
                weightScales[c] = Traits<V>::of(s);
                inverseWeightScales[c] = Traits<V>::of(1.0 / s);
            }
            if (gLimit)
            {
                scales.inputScale = Traits<V>::wide(rng, 4);
                scales.inverseInputScale = Traits<V>::wide(rng, 2);
                for (std::size_t c = 0; c < channels; ++c)
                {
                    weightScales[c] = Traits<V>::wide(rng, 4);
                    inverseWeightScales[c] = Traits<V>::wide(rng, 2);
                }
            }
            scales.weightScales = weightScales.data();
            scales.inverseWeightScales = inverseWeightScales.data();
            for (std::size_t k = 0; k < weightCount; ++k)
            {
                weights[k] = static_cast<int8_t>(static_cast<int32_t>(rng.pick(255)) - 127);
            }
            for (std::size_t c = 0; c < channels; ++c)
            {
                biases[c] = static_cast<int32_t>(rng.pick(1u << 21)) - (1 << 20);
            }
            for (std::size_t k = 0; k < inputCount; ++k)
            {
                input[k] = rng.i8();
            }
        }
    };

    // One delta: 0 a quarter of the time, else k / 1024 for k in -2048..2047.
    // In a "limit" case all of them, in half the draws, lose up to 15 bits.
    template<typename V>
    void drawDeltas(Lcg& rng, std::vector<V>& deltas)
    {
        const uint32_t bitsLost = (gLimit && rng.pick(2) == 0) ? rng.pick(4u * static_cast<uint32_t>(sizeof(V))) : 0u;
        for (V& d : deltas)
        {
            if (rng.pick(4) == 0)
            {
                d = Traits<V>::of(0.0);
            }
            else if (gLimit)
            {
                d = Traits<V>::wide(rng, bitsLost);
            }
            else
            {
                d = Traits<V>::of((static_cast<double>(rng.pick(4096)) - 2048.0) / 1024.0);
            }
        }
    }

    // An output value: the clamp's low end a quarter of the time, its high
    // end a quarter, else any int8.
    int8_t drawOutput(Lcg& rng, const int8_t qmin, const int8_t qmax)
    {
        const uint32_t r = rng.pick(4);
        if (r == 0)
        {
            return qmin;
        }
        if (r == 1)
        {
            return qmax;
        }
        return rng.i8();
    }

    // Per-channel clamps, then [pixels][channels] outputs, then the mask.
    template<typename V>
    void maskPerChannel(Lcg& rng, const std::size_t pixels, const std::size_t channels, std::vector<V>& deltas)
    {
        std::vector<tinymind::Requantizer<int32_t, int8_t>> rqs(channels);
        for (auto& rq : rqs)
        {
            rq.multiplier = 0;
            rq.shift = 0;
            rq.zero_point = 0;
            rq.qmin = static_cast<int8_t>(static_cast<int32_t>(rng.pick(32)) - 128);
            rq.qmax = static_cast<int8_t>(127 - static_cast<int32_t>(rng.pick(32)));
        }
        std::vector<int8_t> output(pixels * channels);
        for (std::size_t k = 0; k < output.size(); ++k)
        {
            output[k] = drawOutput(rng, rqs[k % channels].qmin, rqs[k % channels].qmax);
        }
        tinymind::qMaskSaturatedDeltas(output.data(), rqs.data(), pixels, channels, deltas.data());
    }

    // One clamp, then the outputs, then the mask: the per-tensor form when
    // perTensor, else the clamp given as bounds.
    template<typename V>
    void maskOne(Lcg& rng, std::vector<V>& deltas, const bool perTensor)
    {
        tinymind::Requantizer<int32_t, int8_t> rq;
        rq.multiplier = 0;
        rq.shift = 0;
        rq.zero_point = 0;
        rq.qmin = static_cast<int8_t>(static_cast<int32_t>(rng.pick(32)) - 128);
        rq.qmax = static_cast<int8_t>(127 - static_cast<int32_t>(rng.pick(32)));
        std::vector<int8_t> output(deltas.size());
        for (int8_t& y : output)
        {
            y = drawOutput(rng, rq.qmin, rq.qmax);
        }
        if (perTensor)
        {
            tinymind::qMaskSaturatedDeltas(output.data(), rq, deltas.size(), deltas.data());
        }
        else
        {
            tinymind::qMaskClampedDeltas(output.data(), rq.qmin, rq.qmax, deltas.size(), deltas.data());
        }
    }

    // The channels a step updates the weights of: all (nullptr) at steps 0
    // and 3, the last and the first at step 1, the middle one at step 2.
    const uint16_t* stepChannels(const int step, const std::size_t channels, uint16_t* list, std::size_t& count)
    {
        if (step == 1)
        {
            // An entry at the count (out of range, skipped since
            // tinymind #341) between two in-range ones.
            list[0] = static_cast<uint16_t>(channels - 1);
            list[1] = static_cast<uint16_t>(channels);
            list[2] = 0;
            count = 3;
            return list;
        }
        if (step == 2)
        {
            list[0] = static_cast<uint16_t>(channels / 2);
            list[1] = 65535; // out of range, skipped
            count = 2;
            return list;
        }
        count = 0;
        return nullptr;
    }

    template<typename V>
    void printStep(const char* name, const int step, const std::vector<V>& once, const std::vector<V>& twice,
                   const Setup<V>& setup)
    {
        std::printf("%s %s t=%d in=%016llx in2=%016llx b=%016llx w=%016llx d0=%llx d1=%llx dn=%llx b0=%d bn=%d\n",
                    name, Traits<V>::name(), step, static_cast<unsigned long long>(hashValues(once.data(), once.size())),
                    static_cast<unsigned long long>(hashValues(twice.data(), twice.size())),
                    static_cast<unsigned long long>(hashBiases(setup.biases.data(), setup.biases.size())),
                    static_cast<unsigned long long>(hashWeights(setup.weights.data(), setup.weights.size())),
                    static_cast<unsigned long long>(Traits<V>::bits(once[0])),
                    static_cast<unsigned long long>(Traits<V>::bits(once[1])),
                    static_cast<unsigned long long>(Traits<V>::bits(once[once.size() - 1])),
                    static_cast<int>(setup.biases[0]), static_cast<int>(setup.biases[setup.biases.size() - 1]));
    }

    // A layer with parameters: Backward is the qtrain.hpp struct, Channels
    // its output channels, Pixels the output pixels. perTensor masks with one
    // requantizer (a dense layer), else one per channel.
    template<typename Backward, std::size_t Pixels>
    struct PixelsMatch
    {
        static const bool value = (Backward::OutputHeight * Backward::OutputWidth == Pixels);
    };

    template<typename V, std::size_t Pixels, std::size_t In, std::size_t Out>
    struct PixelsMatch<tinymind::QPointwiseBackward<V, Pixels, In, Out>, Pixels>
    {
        static const bool value = true;
    };

    template<typename Backward, typename V, std::size_t Channels, std::size_t Pixels>
    void runLayer(const char* name, const uint32_t seed, const std::size_t weightCount, const std::size_t inputCount,
                  const double learningRate, const bool perTensor)
    {
        static_assert(PixelsMatch<Backward, Pixels>::value, "Pixels must be the layer's output plane.");
        Lcg rng{seed};
        Setup<V> setup(rng, Channels, weightCount, inputCount);
        const V rate = gLimit ? Traits<V>::wide(rng, 1) : Traits<V>::of(learningRate);
        std::vector<V> deltas(Pixels * Channels);
        std::vector<V> once(inputCount);
        for (int step = 0; step < (gLimit ? 3 : 4); ++step)
        {
            drawDeltas(rng, deltas);
            if (perTensor)
            {
                maskOne(rng, deltas, true);
            }
            else
            {
                maskPerChannel(rng, Pixels, Channels, deltas);
            }
            Backward::inputDeltas(setup.weights.data(), setup.scales, deltas.data(), once.data());
            std::vector<V> twice(once);
            Backward::inputDeltas(setup.weights.data(), setup.scales, deltas.data(), twice.data(), true);
            Backward::updateBiases(setup.biases.data(), setup.scales, deltas.data(), rate);
            uint16_t list[3];
            std::size_t count = 0;
            const uint16_t* channels = stepChannels(step, Channels, list, count);
            Backward::updateWeights(setup.weights.data(), setup.input.data(), setup.zeroPoint, setup.scales,
                                    deltas.data(), rate, channels, count);
            printStep(name, step, once, twice, setup);
        }
    }

    template<typename V>
    void printPool(const char* name, const int step, const std::vector<V>& once, const std::vector<V>& twice)
    {
        std::printf("%s %s t=%d in=%016llx in2=%016llx d0=%llx dn=%llx\n", name, Traits<V>::name(), step,
                    static_cast<unsigned long long>(hashValues(once.data(), once.size())),
                    static_cast<unsigned long long>(hashValues(twice.data(), twice.size())),
                    static_cast<unsigned long long>(Traits<V>::bits(once[0])),
                    static_cast<unsigned long long>(Traits<V>::bits(once[once.size() - 1])));
    }

    // Max pooling: the input is drawn from -4..3 so windows hold ties, the
    // output is the forward max over each (clipped) window.
    template<typename V, std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
             std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    void runMaxPool(const char* name, const uint32_t seed)
    {
        typedef tinymind::QMaxPoolBackward<V, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR> Backward;
        const std::size_t OH = Backward::OutputHeight;
        const std::size_t OW = Backward::OutputWidth;
        Lcg rng{seed};
        std::vector<int8_t> input(H * W * C);
        for (int8_t& x : input)
        {
            x = static_cast<int8_t>(static_cast<int32_t>(rng.pick(8)) - 4);
        }
        std::vector<int8_t> output(OH * OW * C);
        for (std::size_t oh = 0; oh < OH; ++oh)
        {
            std::size_t ih0 = 0, ih1 = 0;
            tinymind::detail::poolWindow(oh, SH, PT, KH, H, ih0, ih1);
            for (std::size_t ow = 0; ow < OW; ++ow)
            {
                std::size_t iw0 = 0, iw1 = 0;
                tinymind::detail::poolWindow(ow, SW, PL, KW, W, iw0, iw1);
                for (std::size_t c = 0; c < C; ++c)
                {
                    int8_t m = -128;
                    for (std::size_t ih = ih0; ih < ih1; ++ih)
                    {
                        for (std::size_t iw = iw0; iw < iw1; ++iw)
                        {
                            const int8_t x = input[(ih * W + iw) * C + c];
                            m = (x > m) ? x : m;
                        }
                    }
                    output[(oh * OW + ow) * C + c] = m;
                }
            }
        }
        std::vector<V> deltas(OH * OW * C);
        std::vector<V> once(H * W * C);
        for (int step = 0; step < 4; ++step)
        {
            drawDeltas(rng, deltas);
            Backward::inputDeltas(input.data(), output.data(), deltas.data(), once.data());
            std::vector<V> twice(once);
            Backward::inputDeltas(input.data(), output.data(), deltas.data(), twice.data(), true);
            printPool(name, step, once, twice);
        }
    }

    template<typename V, std::size_t H, std::size_t W, std::size_t C, std::size_t KH, std::size_t KW, std::size_t SH,
             std::size_t SW, std::size_t PT, std::size_t PB, std::size_t PL, std::size_t PR>
    void runAvgPool(const char* name, const uint32_t seed)
    {
        typedef tinymind::QAvgPoolBackward<V, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR> Backward;
        const std::size_t outputs = Backward::OutputHeight * Backward::OutputWidth * C;
        Lcg rng{seed};
        std::vector<V> deltas(outputs);
        std::vector<V> once(H * W * C);
        for (int step = 0; step < 4; ++step)
        {
            drawDeltas(rng, deltas);
            maskOne(rng, deltas, false);
            Backward::inputDeltas(deltas.data(), once.data());
            std::vector<V> twice(once);
            Backward::inputDeltas(deltas.data(), twice.data(), true);
            printPool(name, step, once, twice);
        }
    }

    template<typename V>
    void runLayers(const uint32_t round = 0)
    {
        using namespace tinymind;
        // Dense 12 -> 5 (per-tensor mask) and 7 -> 3 with a large rate, so
        // weights and biases saturate.
        runLayer<QPointwiseBackward<V, 1, 12, 5>, V, 5, 1>("dense12x5", 0x7124A001u + round, 60, 12, 0.01, true);
        runLayer<QPointwiseBackward<V, 1, 7, 3>, V, 3, 1>("dense7x3_big", 0x7124A002u + round, 21, 7, 4.0, true);
        // Pointwise 3x4 pixels, 6 -> 5.
        runLayer<QPointwiseBackward<V, 12, 6, 5>, V, 5, 12>("pw3x4x6x5", 0x7124A003u + round, 30, 72, 0.01, false);
        // Conv 6x7x3, 3x3, stride 1, padding 1: 6x7x4.
        runLayer<QConv2DBackward<V, 6, 7, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1>, V, 4, 42>("conv6x7x3_k3p1", 0x7124A004u + round,
                                                                                  108, 126, 0.01, false);
        // Conv 7x6x2, 3x2, strides 2x1, padding top 1 right 1: 3x6x3.
        runLayer<QConv2DBackward<V, 7, 6, 2, 3, 2, 2, 1, 3, 1, 0, 0, 1>, V, 3, 18>("conv7x6x2_k3x2s2x1", 0x7124A005u + round,
                                                                                  36, 84, 0.02, false);
        // Depthwise 6x5x4, 3x3, padding 1: 6x5x4.
        runLayer<QDepthwiseBackward<V, 6, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1>, V, 4, 30>("dw6x5x4_k3p1", 0x7124A006u + round, 36,
                                                                                  120, 0.01, false);
        // Depthwise 7x7x3, 3x3, stride 2, padding bottom 1 left 1: 3x3x3.
        runLayer<QDepthwiseBackward<V, 7, 7, 3, 3, 3, 2, 2, 0, 1, 1, 0>, V, 3, 9>("dw7x7x3_k3s2", 0x7124A007u + round, 27,
                                                                                  147, 2.0, false);
        runMaxPool<V, 6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0>("max6x6x3_k2", 0x7124A008u + round);
        runMaxPool<V, 5, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1>("max5x5x2_k3s2p1", 0x7124A009u + round);
        runAvgPool<V, 6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0>("avg6x6x3_k2", 0x7124A00Au + round);
        runAvgPool<V, 5, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1>("avg5x5x2_k3s2p1", 0x7124A00Bu + round);
        runAvgPool<V, 4, 3, 5, 4, 3, 1, 1, 0, 0, 0, 0>("gap4x3x5", 0x7124A00Cu + round);
    }

    // Every weight 127, every weight scale 1 and one delta for all outputs, as
    // large as an input read by `share` taps could take: with more taps the
    // sum passes the end of the format. Then a step on weights of 0 from
    // deltas as large as `share` output pixels could take, every input 255
    // above the zero point; the scales turn the largest step into 64.
    template<typename Backward, typename V, std::size_t Channels, std::size_t Pixels>
    void runEdge(const char* name, const std::size_t weightCount, const std::size_t inputCount)
    {
        static_assert(PixelsMatch<Backward, Pixels>::value, "Pixels must be the layer's output plane.");
        typedef typename V::FullWidthFieldType Field;
        const int64_t largest = (static_cast<int64_t>(1) << (8 * sizeof(typename V::FullWidthValueType) - 1)) - 1;
        const V one(static_cast<Field>(static_cast<int64_t>(1) << V::NumberOfFractionalBits));
        const std::vector<V> weightScales(Channels, one);
        const std::vector<V> inverseWeightScales(Channels, V(static_cast<Field>(128)));
        tinymind::QTrainScales<V> scales;
        scales.inputScale = one;
        scales.inverseInputScale = one;
        scales.weightScales = weightScales.data();
        scales.inverseWeightScales = inverseWeightScales.data();
        const std::vector<int8_t> input(inputCount, 127);
        for (int64_t share = 1; share <= 6; ++share)
        {
            std::vector<int8_t> weights(weightCount, 127);
            std::vector<V> deltas(Pixels * Channels, V(static_cast<Field>(largest / 128 / share - 1)));
            std::vector<V> once(inputCount);
            Backward::inputDeltas(weights.data(), scales, deltas.data(), once.data());
            std::vector<V> twice(once);
            Backward::inputDeltas(weights.data(), scales, deltas.data(), twice.data(), true);
            weights.assign(weightCount, 0);
            deltas.assign(Pixels * Channels, V(static_cast<Field>(largest / 255 / share)));
            Backward::updateWeights(weights.data(), input.data(), -128, scales, deltas.data(), one, nullptr, 0);
            const std::size_t middle = inputCount / 2;
            std::printf("edge %s %s share=%d in=%016llx in2=%016llx mid=%d mid2=%d w=%016llx w0=%d\n", name,
                        Traits<V>::name(), static_cast<int>(share),
                        static_cast<unsigned long long>(hashValues(once.data(), once.size())),
                        static_cast<unsigned long long>(hashValues(twice.data(), twice.size())),
                        static_cast<int>(once[middle].getValue()), static_cast<int>(twice[middle].getValue()),
                        static_cast<unsigned long long>(hashWeights(weights.data(), weights.size())),
                        static_cast<int>(weights[0]));
        }
    }

    template<typename V>
    void runEdges()
    {
        using namespace tinymind;
        // 2 pixels of 2 -> 3; 3x3x2 under 2x2 kernels, so that all four taps
        // read the middle input, with 3 filters and depthwise.
        runEdge<QPointwiseBackward<V, 2, 2, 3>, V, 3, 2>("pw1x2x2x3", 6, 4);
        runEdge<QConv2DBackward<V, 3, 3, 2, 2, 2, 1, 1, 3, 0, 0, 0, 0>, V, 3, 4>("conv3x3x2_k2", 24, 18);
        runEdge<QDepthwiseBackward<V, 3, 3, 2, 2, 2, 1, 1, 0, 0, 0, 0>, V, 2, 4>("dw3x3x2_k2", 8, 18);
        // One tap per window: each input takes its whole delta, twice.
        runAvgPool<V, 3, 3, 2, 1, 1, 1, 1, 0, 0, 0, 0>("avg3x3x2_k1", 0x7124A00Du);
    }

    // Pools whose windows share inputs: up to 4 windows an input at stride 1,
    // up to 4 at strides 2x3 with padding, and 3 of 1x3.
    template<typename V>
    void runOverlaps(const uint32_t round)
    {
        runMaxPool<V, 4, 5, 2, 2, 2, 1, 1, 0, 0, 0, 0>("max4x5x2_k2s1", 0x7124A00Eu + round);
        runMaxPool<V, 6, 7, 2, 3, 4, 2, 3, 1, 1, 1, 1>("max6x7x2_k3x4s2x3p1", 0x7124A00Fu + round);
        runAvgPool<V, 4, 5, 2, 2, 2, 1, 1, 0, 0, 0, 0>("avg4x5x2_k2s1", 0x7124A010u + round);
        runAvgPool<V, 6, 7, 2, 3, 4, 2, 3, 1, 1, 1, 1>("avg6x7x2_k3x4s2x3p1", 0x7124A011u + round);
        runAvgPool<V, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>("avg1x5x1_k1x3s1", 0x7124A012u + round);
    }

    template<typename V>
    void printBack(const char* name, const std::vector<V>& once, const std::vector<V>& twice)
    {
        std::printf("back %s %s", name, Traits<V>::name());
        for (const V& v : once)
        {
            std::printf(" %d", static_cast<int>(v.getValue()));
        }
        std::printf(" +");
        for (const V& v : twice)
        {
            std::printf(" %d", static_cast<int>(v.getValue()));
        }
        std::printf("\n");
    }

    // One input under three taps whose deltas take the sum out of the format
    // and back: written, then added to the largest value.
    template<typename Backward, typename V>
    void runBack(const char* name, const int64_t (&raw)[3], const int64_t scaleRaw, const int8_t (&weights)[3],
                 const std::size_t weightCount, const std::size_t inputCount)
    {
        typedef typename V::FullWidthFieldType Field;
        const std::vector<V> weightScales(3, V(static_cast<Field>(scaleRaw)));
        tinymind::QTrainScales<V> scales;
        scales.inputScale = weightScales[0];
        scales.inverseInputScale = weightScales[0];
        scales.weightScales = weightScales.data();
        scales.inverseWeightScales = weightScales.data();
        const std::vector<int8_t> w(weights, weights + weightCount);
        const std::vector<V> deltas = {V(static_cast<Field>(raw[0])), V(static_cast<Field>(raw[1])),
                                       V(static_cast<Field>(raw[2]))};
        std::vector<V> once(inputCount);
        Backward::inputDeltas(w.data(), scales, deltas.data(), once.data());
        std::vector<V> twice(inputCount, V(static_cast<Field>(V::QFormatMaxValue())));
        Backward::inputDeltas(w.data(), scales, deltas.data(), twice.data(), true);
        printBack(name, once, twice);
    }

    // A bias step of -x, with every scale 1: x rounded to the nearest integer
    // (tinymind #459). The same values as the bridge sweep's `rounding`, with
    // their neighbours in V, then the ends of a step and a NaN.
    template<typename V>
    int32_t roundedStep(const V x)
    {
        const V one = static_cast<V>(1);
        tinymind::QTrainScales<V> scales;
        scales.inputScale = one;
        scales.inverseInputScale = one;
        scales.weightScales = &one;
        scales.inverseWeightScales = &one;
        int32_t bias = 0;
        const V delta = -x;
        tinymind::QPointwiseBackward<V, 1, 1, 1>::updateBiases(&bias, scales, &delta, one);
        return bias;
    }

    template<typename V>
    void runRounding()
    {
        uint64_t hash = 0xcbf29ce484222325ull;
        for (int32_t whole = 0; whole < (1 << 24); whole += 4093)
        {
            const V half = static_cast<V>(whole) + static_cast<V>(0.5);
            const V xs[4] = {static_cast<V>(whole), half, std::nextafter(half, static_cast<V>(-1)),
                             std::nextafter(half, static_cast<V>(1e9))};
            for (int k = 0; k < 8; ++k)
            {
                const uint32_t y = static_cast<uint32_t>(roundedStep((k < 4) ? xs[k] : -xs[k - 4]));
                for (int i = 0; i < 4; ++i)
                {
                    hash = (hash ^ ((y >> (8 * i)) & 0xFFu)) * 0x100000001b3ull;
                }
            }
        }
        std::printf("rounding %s hash=%016llx edges", Traits<V>::name(), static_cast<unsigned long long>(hash));
        const V inf = std::numeric_limits<V>::infinity();
        const V edges[] = {std::nextafter(static_cast<V>(0.5), static_cast<V>(0)), static_cast<V>(0.5),
                           static_cast<V>(1.5), static_cast<V>(8388607), static_cast<V>(8388609),
                           static_cast<V>(16777215), static_cast<V>(1e20), inf,
                           std::numeric_limits<V>::quiet_NaN()};
        for (const V x : edges)
        {
            std::printf(" %d %d", static_cast<int>(roundedStep(x)), static_cast<int>(roundedStep(-x)));
        }
        std::printf("\n");
    }

    template<typename V>
    void runBacks()
    {
        using namespace tinymind;
        typedef typename V::FullWidthFieldType Field;
        const int64_t largest = V::QFormatMaxValue();
        const int64_t smallest = V::QFormatMinValue();
        const int64_t one = static_cast<int64_t>(1) << V::NumberOfFractionalBits;
        const int64_t large = largest / 4 * 3;
        const int64_t back[3] = {large, large, -large};
        const int64_t ends[3] = {smallest, smallest / 2, 1};
        const int64_t bounded[3] = {smallest, smallest / 11, 1};
        const int8_t same[3] = {1, 1, 1};
        const int8_t mixed[3] = {1, -1, 1};
        const int8_t extremes[3] = {-128, 127, 127};
        // The sum passes the end; then the scaled deltas do; then they are as
        // large as deltas and scales can make them, which in Q28.4 is as far
        // as one may go in the int64 sum ("bounded": both, but only just the
        // second).
        runBack<QPointwiseBackward<V, 1, 1, 3>, V>("dense", back, one, same, 3, 1);
        runBack<QPointwiseBackward<V, 1, 1, 3>, V>("dense_scaled", back, 2 * one, mixed, 3, 1);
        runBack<QPointwiseBackward<V, 1, 1, 3>, V>("dense_ends", ends, smallest, mixed, 3, 1);
        runBack<QPointwiseBackward<V, 1, 1, 3>, V>("dense_extremes", ends, smallest, extremes, 3, 1);
        runBack<QPointwiseBackward<V, 1, 1, 3>, V>("dense_bounded", bounded, smallest, mixed, 3, 1);
        // Three outputs whose 1x3 kernels all read the middle input.
        runBack<QConv2DBackward<V, 1, 5, 1, 1, 3, 1, 1, 1, 0, 0, 0, 0>, V>("conv", back, one, same, 3, 5);
        runBack<QConv2DBackward<V, 1, 5, 1, 1, 3, 1, 1, 1, 0, 0, 0, 0>, V>("conv_ends", ends, smallest, mixed, 3, 5);
        runBack<QConv2DBackward<V, 1, 5, 1, 1, 3, 1, 1, 1, 0, 0, 0, 0>, V>("conv_bounded", bounded, smallest, mixed, 3, 5);
        runBack<QDepthwiseBackward<V, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>, V>("dw", back, one, same, 3, 5);
        runBack<QDepthwiseBackward<V, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>, V>("dw_ends", ends, smallest, mixed, 3, 5);
        runBack<QDepthwiseBackward<V, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>, V>("dw_bounded", bounded, smallest, mixed, 3, 5);

        // The same outputs of pools; every window's maximum is the middle
        // input. Deltas of several sizes, added to the largest value and to
        // half of it: just past what each check of the sizes lets through.
        const int8_t input[5] = {0, 0, 5, 0, 0};
        const int8_t output[3] = {5, 5, 5};
        const int64_t sizes[4] = {largest / 100, largest / 10 * 3, largest / 5 * 3, large};
        for (const int64_t size : sizes)
        {
            const std::vector<V> deltas = {V(static_cast<Field>(size)), V(static_cast<Field>(size)),
                                           V(static_cast<Field>(-size))};
            for (int half = 1; half <= 2; ++half)
            {
                std::vector<V> once(5);
                std::vector<V> twice(5, V(static_cast<Field>(largest / half)));
                QMaxPoolBackward<V, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>::inputDeltas(input, output, deltas.data(), once.data());
                QMaxPoolBackward<V, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>::inputDeltas(input, output, deltas.data(), twice.data(), true);
                printBack("max", once, twice);
                twice.assign(5, V(static_cast<Field>(largest / half)));
                QAvgPoolBackward<V, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>::inputDeltas(deltas.data(), once.data());
                QAvgPoolBackward<V, 1, 5, 1, 1, 3, 1, 1, 0, 0, 0, 0>::inputDeltas(deltas.data(), twice.data(), true);
                printBack("avg", once, twice);
            }
        }
    }

    // Adding deltas to deltas.
    template<typename V>
    void runAddDeltas(const uint32_t seed)
    {
        Lcg rng{seed};
        std::vector<V> deltas(64);
        std::vector<V> sum(64);
        drawDeltas(rng, sum);
        for (int step = 0; step < 4; ++step)
        {
            drawDeltas(rng, deltas);
            tinymind::qAddDeltas(deltas.data(), deltas.size(), sum.data());
            std::printf("add_deltas %s t=%d sum=%016llx s0=%llx sn=%llx\n", Traits<V>::name(), step,
                        static_cast<unsigned long long>(hashValues(sum.data(), sum.size())),
                        static_cast<unsigned long long>(Traits<V>::bits(sum[0])),
                        static_cast<unsigned long long>(Traits<V>::bits(sum[63])));
        }
    }

    // Raw-word products, hashed, with the first eight: edge values first,
    // then random words.
    template<typename Q>
    void runMultiply(const char* name, const uint32_t seed)
    {
        typedef typename Q::FullWidthValueType Raw;
        typedef typename Q::FullWidthFieldType Field;
        const int bits = 8 * static_cast<int>(sizeof(Raw));
        const int64_t lo = -(static_cast<int64_t>(1) << (bits - 1));
        const int64_t hi = (static_cast<int64_t>(1) << (bits - 1)) - 1;
        const int64_t half = static_cast<int64_t>(1) << (Q::NumberOfFractionalBits - 1);
        const int64_t edges[] = {lo, lo + 1, -half - 1, -half, -3, -1, 0, 1, 3, half, half + 1, hi - 1, hi};
        std::vector<int64_t> values(edges, edges + sizeof(edges) / sizeof(edges[0]));
        Lcg rng{seed};
        for (int k = 0; k < 200; ++k)
        {
            const uint32_t word = rng.next();
            values.push_back(static_cast<int64_t>(static_cast<Raw>(word)));
        }
        Fnv product;
        Fnv integer;
        std::printf("%s mul", name);
        int shown = 0;
        for (const int64_t a : values)
        {
            for (const int64_t b : values)
            {
                const Q p = Q(static_cast<Field>(a)) * Q(static_cast<Field>(b));
                const uint32_t raw = static_cast<uint32_t>(static_cast<int32_t>(p.getValue()));
                product.bytes(raw, 4);
                if (shown < 8 && a != 0 && b != 0 && (a & 1) != 0)
                {
                    std::printf(" %d", static_cast<int>(static_cast<int32_t>(raw)));
                    ++shown;
                }
            }
            const int ints[] = {0, 1, -1, 3, -7, 1000, -32768, 2147483647, -2147483647 - 1};
            for (const int n : ints)
            {
                const Q p = Q(static_cast<Field>(a)) * n;
                integer.bytes(static_cast<uint32_t>(static_cast<int32_t>(p.getValue())), 4);
            }
        }
        std::printf(" hash=%016llx int=%016llx\n", static_cast<unsigned long long>(product.h),
                    static_cast<unsigned long long>(integer.h));
    }
}

int main()
{
    runMultiply<tinymind::QValue<12, 20, true, tinymind::RoundUpPolicy>>("q12.20r", 0x5EED0101u);
    runMultiply<tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy>>("q16.16r", 0x5EED0102u);
    runMultiply<tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy>>("q8.8r", 0x5EED0103u);
    runMultiply<tinymind::QValue<1, 15, true, tinymind::RoundUpPolicy>>("q1.15r", 0x5EED0104u);
    runMultiply<tinymind::QValue<16, 16, true>>("q16.16", 0x5EED0105u);
    runMultiply<tinymind::QValue<8, 8, true>>("q8.8", 0x5EED0106u);
    runLayers<double>();
    runLayers<float>();
    runLayers<Q16>();
    runLayers<Q12R>();

    runAddDeltas<double>(0x7124B001u);
    runAddDeltas<float>(0x7124B002u);
    gLimit = true;
    std::printf("limit\n");
    for (uint32_t round = 0; round < 3; ++round)
    {
        runLayers<Q16>(0x1000u * (4u * round + 1u));
        runLayers<Q12R>(0x1000u * (4u * round + 2u));
        runLayers<Q8>(0x1000u * (4u * round + 3u));
        runLayers<Q8R>(0x1000u * (4u * round + 4u));
    }
    runAddDeltas<Q16>(0x7124B003u);
    runAddDeltas<Q12R>(0x7124B004u);
    runAddDeltas<Q8>(0x7124B005u);
    runAddDeltas<Q8R>(0x7124B006u);
    runEdges<Q16>();
    runEdges<Q12R>();
    runEdges<Q8>();
    runEdges<Q8R>();
    std::printf("overlap\n");
    for (uint32_t round = 0; round < 3; ++round)
    {
        runOverlaps<Q16>(0x1000u * (4u * round + 1u));
        runOverlaps<Q12R>(0x1000u * (4u * round + 2u));
        runOverlaps<Q8>(0x1000u * (4u * round + 3u));
        runOverlaps<Q8R>(0x1000u * (4u * round + 4u));
    }
    runBacks<Q16>();
    runBacks<Q12R>();
    runBacks<Q8>();
    runBacks<Q8R>();
    runBacks<Q28>();
    runRounding<double>();
    runRounding<float>();
    return 0;
}
