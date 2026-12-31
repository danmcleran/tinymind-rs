// Sweep of tinymind (C++) v22.0's TFLite Micro int16 activations and softmax
// tables (cpp/qactivations.hpp: qSigmoidInt16, qTanhInt16 and their builders;
// cpp/qsoftmax_fixedpoint.hpp: QSoftmaxInt16 with QSoftmaxInt16MicroTables
// and buildQSoftmaxInt16MicroLUTs), for tests/int16_micro_sweep.rs. It runs
// tinymind's own TFLM golden (unit_test/quantization/qint16_micro_golden.hpp,
// from TFLite Micro) and prints its inputs, so the Rust test reads them here,
// and how many of the C++ outputs differ from TFLM's (0, or the golden
// would be wrong). Output: tests/golden/int16_micro/stdout.txt.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "qactivations.hpp"
#include "qsoftmax_fixedpoint.hpp"
#include "qint16_micro_golden.hpp"

namespace
{
    uint64_t fnv(uint64_t h, int32_t v16)
    {
        const uint16_t u = static_cast<uint16_t>(v16);
        const unsigned char bytes[2] = {static_cast<unsigned char>(u & 0xFFu), static_cast<unsigned char>(u >> 8)};
        for (unsigned char b : bytes)
        {
            h ^= b;
            h *= 0x100000001B3ull;
        }
        return h;
    }

    const uint64_t kFnvBasis = 0xCBF29CE484222325ull;

    float scaleOf(uint32_t bits)
    {
        float f;
        std::memcpy(&f, &bits, sizeof f);
        return f;
    }

    uint32_t bitsOf(float f)
    {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof bits);
        return bits;
    }

    struct Lcg
    {
        uint32_t s;
        uint32_t next()
        {
            s = s * 1664525u + 1013904223u;
            return s;
        }
        // A draw in [0, n), from the high bits.
        uint32_t pick(uint32_t n)
        {
            return (next() >> 8) % n;
        }
    };

    // Every int16 input through one (multiplier, shift): a hash of the
    // outputs, and the outputs at 16 fixed inputs.
    void exhaustive(const char* name, int32_t multiplier, int32_t shift)
    {
        uint64_t hs = kFnvBasis;
        uint64_t ht = kFnvBasis;
        for (int32_t v = -32768; v <= 32767; ++v)
        {
            hs = fnv(hs, tinymind::qSigmoidInt16(static_cast<int16_t>(v), multiplier, shift));
            ht = fnv(ht, tinymind::qTanhInt16(static_cast<int16_t>(v), multiplier, shift));
        }
        std::printf("every %s m=%d s=%d sigmoid=%016llx tanh=%016llx\n", name, multiplier, shift,
                    static_cast<unsigned long long>(hs), static_cast<unsigned long long>(ht));
        const int16_t at[16] = {-32768, -20000, -4096, -1537, -512, -100, -1, 0, 1, 99, 511, 1536, 4097, 12345, 30000, 32767};
        std::printf("  at");
        for (int16_t x : at)
        {
            std::printf(" %d:%d/%d", x, tinymind::qSigmoidInt16(x, multiplier, shift), tinymind::qTanhInt16(x, multiplier, shift));
        }
        std::printf("\n");
    }

    template<std::size_t N>
    void activationCase(const char* name, bool sigmoid, uint32_t scaleBits, const int16_t (&input)[N],
                        const int16_t (&tflm)[N])
    {
        int32_t multiplier = 0;
        int32_t shift = 0;
        if (sigmoid)
        {
            tinymind::buildQSigmoidInt16Params(scaleOf(scaleBits), multiplier, shift);
        }
        else
        {
            tinymind::buildQTanhInt16Params(scaleOf(scaleBits), multiplier, shift);
        }
        std::size_t mismatches = 0;
        std::printf("tflm %s scale=0x%08X m=%d s=%d n=%zu\n", name, scaleBits, multiplier, shift, N);
        for (std::size_t i = 0; i < N; ++i)
        {
            const int16_t got = sigmoid ? tinymind::qSigmoidInt16(input[i], multiplier, shift)
                                        : tinymind::qTanhInt16(input[i], multiplier, shift);
            mismatches += (got != tflm[i]) ? 1u : 0u;
            std::printf("%s%d:%d", (i % 16 == 0) ? "  " : " ", input[i], got);
            if (i % 16 == 15 || i + 1 == N)
            {
                std::printf("\n");
            }
        }
        std::printf("  mismatches_vs_tflm=%zu\n", mismatches);
    }

    template<std::size_t F, typename Tables, std::size_t N>
    std::size_t softmaxRows(uint32_t scaleBits, const int16_t (&input)[N], const int16_t (&tflm)[N], bool print)
    {
        tinymind::QSoftmaxInt16<1, F, Tables> layer;
        tinymind::buildQSoftmaxInt16Params(static_cast<double>(scaleOf(scaleBits)), 1.0, layer.input_multiplier,
                                           layer.input_shift);
        std::size_t mismatches = 0;
        for (std::size_t r = 0; r < N / F; ++r)
        {
            int16_t got[F];
            layer.forward(input + r * F, got);
            if (print)
            {
                std::printf("  row");
                for (std::size_t i = 0; i < F; ++i)
                {
                    std::printf(" %d:%d", input[r * F + i], got[i]);
                }
                std::printf("\n");
            }
            for (std::size_t i = 0; i < F; ++i)
            {
                mismatches += (got[i] != tflm[r * F + i]) ? 1u : 0u;
            }
        }
        return mismatches;
    }

    template<std::size_t F, std::size_t N>
    void softmaxCase(const char* name, uint32_t scaleBits, const int16_t (&input)[N], const int16_t (&tflm)[N])
    {
        tinymind::QSoftmaxInt16<1, F, tinymind::QSoftmaxInt16MicroTables> layer;
        tinymind::buildQSoftmaxInt16Params(static_cast<double>(scaleOf(scaleBits)), 1.0, layer.input_multiplier,
                                           layer.input_shift);
        std::printf("tflm %s scale=0x%08X features=%zu rows=%zu m=%d s=%d\n", name, scaleBits, F, N / F,
                    layer.input_multiplier, layer.input_shift);
        const std::size_t micro = softmaxRows<F, tinymind::QSoftmaxInt16MicroTables>(scaleBits, input, tflm, true);
        const std::size_t tflite = softmaxRows<F, tinymind::QSoftmaxInt16TFLiteTables>(scaleBits, input, tflm, false);
        std::printf("  mismatches_vs_tflm micro=%zu tflite_tables=%zu\n", micro, tflite);
    }

    // Random rows of F values at random parameters, through both tables: a
    // hash of each table's outputs.
    template<std::size_t F>
    void randomSoftmax(Lcg& rng, std::size_t rows)
    {
        tinymind::QSoftmaxInt16<1, F, tinymind::QSoftmaxInt16MicroTables> micro;
        tinymind::QSoftmaxInt16<1, F, tinymind::QSoftmaxInt16TFLiteTables> tflite;
        for (std::size_t r = 0; r < rows; ++r)
        {
            // Input scales from about 1e-5 to 1e-2, beta 1.
            const float scale = static_cast<float>(1 + rng.pick(1000)) * 1e-5f;
            tinymind::buildQSoftmaxInt16Params(static_cast<double>(scale), 1.0, micro.input_multiplier, micro.input_shift);
            tflite.input_multiplier = micro.input_multiplier;
            tflite.input_shift = micro.input_shift;
            int16_t x[F];
            const int32_t spread = 1 + static_cast<int32_t>(rng.pick(65535));
            for (std::size_t i = 0; i < F; ++i)
            {
                x[i] = static_cast<int16_t>(static_cast<int32_t>(rng.pick(static_cast<uint32_t>(spread))) - spread / 2);
            }
            int16_t a[F];
            int16_t b[F];
            micro.forward(x, a);
            tflite.forward(x, b);
            uint64_t ha = kFnvBasis;
            uint64_t hb = kFnvBasis;
            std::size_t differ = 0;
            for (std::size_t i = 0; i < F; ++i)
            {
                ha = fnv(ha, a[i]);
                hb = fnv(hb, b[i]);
                differ += (a[i] != b[i]) ? 1u : 0u;
            }
            std::printf("softmax F=%zu scale=0x%08X spread=%d m=%d s=%d micro=%016llx tflite=%016llx differ=%zu\n", F,
                        bitsOf(scale), spread, micro.input_multiplier, micro.input_shift,
                        static_cast<unsigned long long>(ha), static_cast<unsigned long long>(hb), differ);
        }
    }
}

int main()
{
    namespace g = qint16_micro_golden;

    uint16_t table[tinymind::kQSigmoidInt16TableSize];
    tinymind::buildQSigmoidInt16Table(table);
    std::printf("sigmoid_table");
    for (uint16_t v : table)
    {
        std::printf(" %u", v);
    }
    std::printf("\n");
    std::size_t tableDiff = 0;
    for (std::size_t i = 0; i < tinymind::kQSigmoidInt16TableSize; ++i)
    {
        tableDiff += (table[i] != tinymind::detail::kQSigmoidInt16Table[i]) ? 1u : 0u;
    }
    std::printf("sigmoid_table_vs_constant differ=%zu\n", tableDiff);

    int16_t expLut[tinymind::detail::kQSoftmaxInt16LUTSize];
    int16_t recLut[tinymind::detail::kQSoftmaxInt16LUTSize];
    tinymind::buildQSoftmaxInt16MicroLUTs(expLut, recLut);
    // Built in float with expf, so only whether they equal the constants is
    // printed: glibc 2.41 changed expf, and a hash of the tables could
    // differ between hosts while the constants stay TFLite Micro's.
    std::size_t expDiff = 0;
    std::size_t recDiff = 0;
    for (std::size_t i = 0; i < tinymind::detail::kQSoftmaxInt16LUTSize; ++i)
    {
        expDiff += (expLut[i] != tinymind::QSoftmaxInt16MicroTables::exp()[i]) ? 1u : 0u;
        recDiff += (recLut[i] != tinymind::QSoftmaxInt16MicroTables::reciprocal()[i]) ? 1u : 0u;
    }
    std::printf("softmax_micro_tables_vs_constants differ=%zu/%zu\n", expDiff, recDiff);
    std::printf("softmax_micro_vs_tflite_reciprocal");
    for (std::size_t i = 0; i < tinymind::detail::kQSoftmaxInt16LUTSize; ++i)
    {
        const int16_t m = tinymind::QSoftmaxInt16MicroTables::reciprocal()[i];
        const int16_t t = tinymind::QSoftmaxInt16TFLiteTables::reciprocal()[i];
        if (m != t)
        {
            std::printf(" %zu:%d/%d", i, m, t);
        }
    }
    std::printf("\n");

    // Parameters for the golden's scales, the unit test's, and random ones
    // spanning 1e-6 to 1e-1 (powers of two among them).
    const uint32_t goldenScales[] = {g::kSigmoid0ScaleBits, g::kSigmoid1ScaleBits, g::kSigmoid2ScaleBits,
                                     g::kSigmoid3ScaleBits, g::kTanh4ScaleBits,    g::kTanh5ScaleBits,
                                     g::kTanh6ScaleBits,    g::kTanh7ScaleBits,    bitsOf(1.0f / 4096.0f),
                                     bitsOf(1.0f / 2048.0f), bitsOf(0.000274666585f)};
    Lcg rng{0x16A1C0DEu};
    uint32_t scales[64];
    std::size_t count = 0;
    for (uint32_t s : goldenScales)
    {
        scales[count++] = s;
    }
    for (int e = -20; e <= -3; ++e)
    {
        float p = 1.0f;
        for (int k = 0; k < -e; ++k)
        {
            p /= 2.0f;
        }
        scales[count++] = bitsOf(p);
    }
    while (count < 64)
    {
        const float mantissa = 1.0f + static_cast<float>(rng.pick(1u << 20)) / static_cast<float>(1u << 20);
        float s = mantissa;
        const uint32_t e = 4 + rng.pick(17);
        for (uint32_t k = 0; k < e; ++k)
        {
            s /= 2.0f;
        }
        scales[count++] = bitsOf(s);
    }
    for (std::size_t i = 0; i < count; ++i)
    {
        int32_t sm = 0;
        int32_t ss = 0;
        int32_t tm = 0;
        int32_t ts = 0;
        tinymind::buildQSigmoidInt16Params(scaleOf(scales[i]), sm, ss);
        tinymind::buildQTanhInt16Params(scaleOf(scales[i]), tm, ts);
        std::printf("params scale=0x%08X sigmoid=%d,%d tanh=%d,%d\n", scales[i], sm, ss, tm, ts);
    }

    // Every input at the unit test's parameter forms and at random ones in
    // the domain (multiplier 1..32767, shift 0..30).
    const int32_t forms[][2] = {{3, 0}, {6, 0}, {16384, 1}, {24576, 12}, {32767, 15}, {20000, 3}, {17000, 30},
                                {1, 0}, {32767, 0}, {1, 30}};
    for (const auto& f : forms)
    {
        exhaustive("form", f[0], f[1]);
    }
    for (int i = 0; i < 12; ++i)
    {
        const int32_t m = 1 + static_cast<int32_t>(rng.pick(32767));
        const int32_t s = static_cast<int32_t>(rng.pick(31));
        exhaustive("random", m, s);
    }

    activationCase("sigmoid0", true, g::kSigmoid0ScaleBits, g::kSigmoid0Input, g::kSigmoid0Output);
    activationCase("sigmoid1", true, g::kSigmoid1ScaleBits, g::kSigmoid1Input, g::kSigmoid1Output);
    activationCase("sigmoid2", true, g::kSigmoid2ScaleBits, g::kSigmoid2Input, g::kSigmoid2Output);
    activationCase("sigmoid3", true, g::kSigmoid3ScaleBits, g::kSigmoid3Input, g::kSigmoid3Output);
    activationCase("tanh4", false, g::kTanh4ScaleBits, g::kTanh4Input, g::kTanh4Output);
    activationCase("tanh5", false, g::kTanh5ScaleBits, g::kTanh5Input, g::kTanh5Output);
    activationCase("tanh6", false, g::kTanh6ScaleBits, g::kTanh6Input, g::kTanh6Output);
    activationCase("tanh7", false, g::kTanh7ScaleBits, g::kTanh7Input, g::kTanh7Output);

    softmaxCase<g::kSoftmax0Features>("softmax0", g::kSoftmax0ScaleBits, g::kSoftmax0Input, g::kSoftmax0Output);
    softmaxCase<g::kSoftmax1Features>("softmax1", g::kSoftmax1ScaleBits, g::kSoftmax1Input, g::kSoftmax1Output);
    softmaxCase<g::kSoftmax2Features>("softmax2", g::kSoftmax2ScaleBits, g::kSoftmax2Input, g::kSoftmax2Output);

    randomSoftmax<4>(rng, 40);
    randomSoftmax<10>(rng, 40);
    randomSoftmax<33>(rng, 40);

    // Parameters outside TFLite Micro's domain (tinymind (C++) #444): the
    // builders' for scales it was not made for, and any multiplier and shift.
    const uint32_t anyScales[] = {
        1u, 0x0DA24260u, bitsOf(2.5f), bitsOf(2.7f), bitsOf(4.0f), bitsOf(5.25f), bitsOf(5.5f), bitsOf(174763.0f),
        0x7F61B1E6u, 0x7F800000u, 0u, bitsOf(-1.0f), 0xFF800000u, 0x7FC00000u};
    for (uint32_t bits : anyScales)
    {
        // The Rust builders refuse a scale that is not finite and above 0.
        if (!(scaleOf(bits) > 0.0f) || !std::isfinite(scaleOf(bits)))
        {
            std::printf("params scale=0x%08X refused\n", bits);
            continue;
        }
        int32_t sm = 0, ss = 0, tm = 0, ts = 0;
        tinymind::buildQSigmoidInt16Params(scaleOf(bits), sm, ss);
        tinymind::buildQTanhInt16Params(scaleOf(bits), tm, ts);
        std::printf("params scale=0x%08X sigmoid=%d,%d tanh=%d,%d\n", bits, sm, ss, tm, ts);
        exhaustive("scale", sm, ss);
    }
    const int32_t anyShifts[] = {INT32_MIN, -1, 0, 1, 8, 16, 24, 30, 31, 32, INT32_MAX};
    const int32_t anyMultipliers[] = {INT32_MIN, -INT32_MAX, -32769, -32768, -1, 0, 32767, 32768, 65535, 65536, INT32_MAX};
    for (int32_t m : anyMultipliers)
    {
        exhaustive("any", m, anyShifts[rng.pick(11)]);
        exhaustive("any", m, 31);
    }
    for (int k = 0; k < 24; ++k)
    {
        const uint32_t high = rng.pick(1u << 16);
        const int32_t m = static_cast<int32_t>((high << 16) | rng.pick(1u << 16));
        const uint32_t down = rng.pick(18);
        exhaustive("any", m >> down, anyShifts[rng.pick(11)]);
    }
    return 0;
}
