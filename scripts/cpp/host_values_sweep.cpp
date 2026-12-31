// Real values that the integer they are converted to cannot hold, in
// tinymind (C++)'s host-side builders and its float bridges: large values,
// infinities, NaNs, scales of 0 and zero points anywhere in int32. Each must
// come out as the nearest value the integer holds, and a NaN as 0 (since
// tinymind (C++) #434; a cast that does not fit was undefined before it):
//
// - quantizeMultiplier, buildRequantizer, computeAffineParamsAsymmetric,
//   quantize (inverted output ranges too) and dequantize;
// - the sigmoid and tanh tables on output grids of any scale;
// - the biases of the LSTM and GRU cells, layer normalization's gamma, beta,
//   epsilon and output parameters, the state-space coefficients and gate,
//   batch normalization, and the means of the diagonal Gaussian score;
// - both Gaussian builders on fits that they refuse (since tinymind (C++)
//   #467): a special value in each place, then random ones;
// - the int4 codes, the softmax's exp table and the interpolated int16 table;
// - affineQuantize, affineDequantize, floatToQValue and both integer bridges
//   in four Q formats, and ValueConverter from double.
//
// The "edge" lines print one value each, the others hash random ones.
// Everything is drawn from one LCG; tests/host_values_sweep.rs draws the same
// values in the same order. tests/golden/host_values/stdout.txt is this
// program's output.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#include "qactivations.hpp"
#include "qaffine.hpp"
#include "qanomaly.hpp"
#include "qbatchnorm.hpp"
#include "qbridge.hpp"
#include "qformat.hpp"
#include "qint4.hpp"
#include "qlayernorm.hpp"
#include "include/nnproperties.hpp"
#include "include/qcalibration.hpp"

using namespace tinymind;

static uint32_t gState = 0x405717A1u;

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

static const float kSpecial[12] = {
    0.0f, -0.0f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
    std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
    std::numeric_limits<float>::denorm_min(), 2147483648.0f, -2147483648.0f, 2147483520.0f, 0.5f};

// A quarter special values, a quarter any exponent, a quarter within a factor
// of two of 2^31 and a quarter in [-1000, 1000].
static float wideReal()
{
    const uint32_t kind = draw(4);
    if (kind == 0)
    {
        return kSpecial[draw(12)];
    }
    if (kind == 1)
    {
        const uint32_t u = nextU32();
        const uint32_t exponent = draw(255);
        const uint32_t word = (u & 0x807FFFFFu) | (exponent << 23);
        float x;
        std::memcpy(&x, &word, sizeof x);
        return x;
    }
    if (kind == 2)
    {
        const float x = static_cast<float>(range(1 << 22, 1 << 23)) * 512.0f;
        return (draw(2) == 0) ? x : -x;
    }
    return static_cast<float>(range(-1000000, 1000000)) / 1000.0f;
}

// A scale: half in (0, 2], half as wideReal() without its sign.
static float wideScale()
{
    if (draw(2) == 0)
    {
        return static_cast<float>(range(1, 200000)) / 100000.0f;
    }
    return std::fabs(wideReal());
}

// Anywhere in int32: half near its ends, half of any magnitude.
static int32_t wideInt()
{
    if (draw(2) == 0)
    {
        const bool high = draw(2) != 0;
        const uint32_t below = draw(12);
        const int32_t within = static_cast<int32_t>(draw(1u << below));
        return high ? (INT32_MAX - within) : (INT32_MIN + within);
    }
    const int32_t w = static_cast<int32_t>(nextU32());
    const int32_t k = range(0, 31);
    return w >> k;
}

// The bits of x, one pattern for every NaN.
static uint32_t bits(const float x)
{
    if (x != x)
    {
        return 0x7FC00000u;
    }
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

// FNV-1a over 32-bit words.
struct Hash
{
    uint64_t h = 0xcbf29ce484222325ull;
    uint32_t refused = 0;
    // A case that both libraries refuse: marked in the hash, and counted.
    void refuse()
    {
        add(0xDEADu);
        ++refused;
    }
    void add(const uint32_t v)
    {
        for (int i = 0; i < 4; ++i)
        {
            h ^= (v >> (8 * i)) & 0xFFu;
            h *= 0x100000001b3ull;
        }
    }
    void addI(const int32_t v)
    {
        add(static_cast<uint32_t>(v));
    }
};

static void print(const char* name, const Hash& h)
{
    std::printf("%s %016llx", name, static_cast<unsigned long long>(h.h));
    if (h.refused > 0)
    {
        std::printf(" refused=%u", h.refused);
    }
    std::printf("\n");
}

static void edges()
{
    const double inf = std::numeric_limits<double>::infinity();
    const double ratios[7] = {inf, -inf, std::numeric_limits<double>::quiet_NaN(), 0.0, 1e300, -1e300, 1e-300};
    for (int i = 0; i < 7; ++i)
    {
        int32_t m = 0;
        int32_t s = 0;
        quantizeMultiplier(ratios[i], m, s);
        std::printf("edge multiplier %d %d %d\n", i, m, s);
    }
    for (int i = 0; i < 12; ++i)
    {
        const float x = kSpecial[i];
        std::printf("edge %d quantize %d affine %d q8.8 %d q16.16 %d epsilon ", i,
                    static_cast<int>(quantize<int8_t>(x, 0.1f, 7, -128, 127)),
                    static_cast<int>(affineQuantize<int8_t>(x, 0.1f, 7, -128, 127)),
                    static_cast<int>(floatToQValue<QValue<8, 8, true> >(x).getValue()),
                    static_cast<int>(floatToQValue<QValue<16, 16, true> >(x).getValue()));
        if (isUsableScale(x))
        {
            std::printf("%d\n", quantizeLayerNormEpsilon(1.0f, x));
        }
        else
        {
            std::printf("refused\n"); // by the Rust, as a scale
        }
    }
    std::printf("edge dequantize %08x %08x %08x %08x\n", bits(dequantize<int8_t>(127, 1.0f, INT32_MIN)),
                bits(dequantize<int8_t>(-128, 1.0f, INT32_MAX)), bits(affineDequantize<int8_t>(127, 1.0f, INT32_MIN)),
                bits(affineDequantize<int8_t>(-128, 1.0f, INT32_MAX)));
}

static void grids()
{
    Hash h;
    for (int i = 0; i < 4000; ++i)
    {
        const float a = wideReal();
        const float b = wideReal();
        const double wide = static_cast<double>(a) * static_cast<double>(b);
        const uint32_t kind = draw(3);
        const double ratio = (kind == 0) ? wide : ((kind == 1) ? wide * wide : static_cast<double>(a));
        int32_t m = 0;
        int32_t s = 0;
        quantizeMultiplier(ratio, m, s);
        h.addI(m);
        h.addI(s);
    }
    print("multiplier", h);

    h = Hash();
    for (int i = 0; i < 1000; ++i)
    {
        const float input = wideScale();
        const float weight = wideScale();
        const float output = wideScale();
        const int32_t zp = range(-128, 127);
        if (!isUsableScale(input) || !isUsableScale(weight) || !isUsableScale(output))
        {
            h.refuse();
            continue;
        }
        const Requantizer<int32_t, int8_t> r = buildRequantizer<int8_t>(input, weight, output, zp, -128, 127);
        h.addI(r.multiplier);
        h.addI(r.shift);
        h.addI(r.zero_point);
    }
    print("requantizer", h);

    h = Hash();
    for (int i = 0; i < 2000; ++i)
    {
        const float lo = wideReal();
        const float hi = wideReal();
        const AffineParams p = computeAffineParamsAsymmetric(lo, hi, -128, 127);
        // The Rust refuses every infinite bound; here one on the wrong side of 0
        // becomes 0.
        if (!std::isfinite(lo) || !std::isfinite(hi) || !isUsableScale(p.scale))
        {
            h.refuse();
            continue;
        }
        h.add(bits(p.scale));
        h.addI(p.zero_point);
    }
    print("affine_params", h);

    // Reversed and empty ranges, real and quantized.
    h = Hash();
    const float ends[] = {0.0f, -0.0f, 1.0f, -1.0f, 3.0f, -3.0f, 1e-45f, std::numeric_limits<float>::quiet_NaN()};
    const int32_t steps[] = {-128, 0, 127, 1, INT32_MIN, INT32_MAX};
    for (const float lo : ends)
    {
        for (const float hi : ends)
        {
            for (const int32_t qmin : steps)
            {
                for (const int32_t qmax : steps)
                {
                    const AffineParams p = computeAffineParamsAsymmetric(lo, hi, qmin, qmax);
                    if (isUsableScale(p.scale))
                    {
                        h.add(bits(p.scale));
                        h.addI(p.zero_point);
                    }
                    else
                    {
                        h.refuse();
                    }
                }
                const float channel[2] = {lo, hi};
                float scale = 0.0f;
                computePerChannelSymmetricScales(channel, 1, 2, qmin, &scale);
                h.add(bits(scale));
                const AffineParams s = computeAffineParamsSymmetric(lo, hi, qmin);
                if (isUsableScale(s.scale))
                {
                    h.add(bits(s.scale));
                }
                else
                {
                    h.refuse();
                }
            }
        }
    }
    print("affine_ends", h);

    h = Hash();
    for (int i = 0; i < 8000; ++i)
    {
        const float x = wideReal();
        const float scale = wideScale();
        const int32_t zp = wideInt();
        const int32_t a = range(-128, 127);
        const int32_t b = range(-128, 127);
        const bool whole = draw(2) == 0;
        h.addI(quantize<int8_t>(x, scale, zp, whole ? -128 : a, whole ? 127 : b));
        h.addI(affineQuantize<int8_t>(x, scale, zp, whole ? -128 : a, whole ? 127 : b));
    }
    print("quantize", h);

    h = Hash();
    for (int i = 0; i < 4000; ++i)
    {
        const int8_t q = static_cast<int8_t>(range(-128, 127));
        const float scale = wideScale();
        const int32_t zp = wideInt();
        h.add(bits(dequantize<int8_t>(q, scale, zp)));
        h.add(bits(affineDequantize<int8_t>(q, scale, zp)));
    }
    print("dequantize", h);

    h = Hash();
    for (int i = 0; i < 60; ++i)
    {
        const float input = static_cast<float>(range(1, 200000)) / 1000000.0f;
        const int32_t zpIn = range(-128, 127);
        const float output = wideScale();
        const int32_t zpOut = wideInt();
        int8_t lut[256];
        if (!buildQSigmoidLUT(input, zpIn, output, zpOut, lut))
        {
            h.refuse();
            continue;
        }
        for (int k = 0; k < 256; ++k)
        {
            h.addI(lut[k]);
        }
        buildQTanhLUT(input, zpIn, output, zpOut, lut);
        for (int k = 0; k < 256; ++k)
        {
            h.addI(lut[k]);
        }
    }
    print("lut", h);
}

static void layers()
{
    Hash h;
    for (int i = 0; i < 400; ++i)
    {
        float real[12];
        for (int k = 0; k < 12; ++k)
        {
            real[k] = wideReal();
        }
        const float scale = wideScale();
        int32_t out[12];
        quantizeQLSTMBiases(real, 3, scale, out);
        for (int k = 0; k < 12; ++k)
        {
            h.addI(out[k]);
        }
        quantizeQGRUBiases(real, 4, scale, out);
        for (int k = 0; k < 12; ++k)
        {
            h.addI(out[k]);
        }
    }
    print("gate_biases", h);

    h = Hash();
    for (int i = 0; i < 400; ++i)
    {
        float real[8];
        for (int k = 0; k < 8; ++k)
        {
            real[k] = wideReal();
        }
        const float scale = wideScale();
        const float epsilon = wideReal();
        int16_t gamma[8];
        int32_t beta[8];
        quantizeLayerNormGamma(real, 8, gamma);
        for (int k = 0; k < 8; ++k)
        {
            h.addI(gamma[k]);
        }
        if (quantizeLayerNormBeta(real, 8, scale, beta))
        {
            for (int k = 0; k < 8; ++k)
            {
                h.addI(beta[k]);
            }
        }
        else
        {
            h.refuse();
        }
        int32_t m = 0;
        int32_t s = 0;
        if (buildQLayerNormOutputParams(scale, m, s))
        {
            h.addI(m);
            h.addI(s);
        }
        else
        {
            h.refuse();
        }
        // The Rust refuses here what the C++ turns into some epsilon.
        if (isUsableScale(scale) && std::isfinite(epsilon))
        {
            h.addI(quantizeLayerNormEpsilon(epsilon, scale));
        }
        else
        {
            h.refuse();
        }
    }
    print("layer_norm", h);

    h = Hash();
    for (int i = 0; i < 400; ++i)
    {
        float real[4][3];
        for (int r = 0; r < 4; ++r)
        {
            for (int k = 0; k < 3; ++k)
            {
                real[r][k] = wideReal();
            }
        }
        const float x = wideScale();
        const float s = wideScale();
        const float y = wideScale();
        int32_t m[4][3];
        int32_t sh[4][3];
        if (buildQSSMParams(real[0], real[1], real[2], real[3], x, s, y, 3, m[0], sh[0], m[1], sh[1], m[2], sh[2],
                            m[3], sh[3]))
        {
            for (int r = 0; r < 4; ++r)
            {
                for (int k = 0; k < 3; ++k)
                {
                    h.addI(m[r][k]);
                    h.addI(sh[r][k]);
                }
            }
        }
        else
        {
            h.refuse();
        }
        int32_t bias[3];
        if (!buildQSelectiveGateParams(real[0], real[1], x, 3, m[0], sh[0], bias))
        {
            h.refuse();
            continue;
        }
        for (int k = 0; k < 3; ++k)
        {
            h.addI(m[0][k]);
            h.addI(sh[0][k]);
            h.addI(bias[k]);
        }
    }
    print("state_space", h);

    h = Hash();
    for (int i = 0; i < 400; ++i)
    {
        float real[4][3];
        for (int r = 0; r < 4; ++r)
        {
            for (int k = 0; k < 3; ++k)
            {
                real[r][k] = wideReal();
            }
        }
        const float input = wideScale();
        const float output = wideScale();
        QBatchNormChannelParams p[3];
        if (!buildQBatchNormChannelParams(real[0], real[1], real[2], real[3], 0.001f, input, output, 3, p))
        {
            h.refuse();
            continue;
        }
        for (int k = 0; k < 3; ++k)
        {
            h.addI(p[k].multiplier);
            h.addI(p[k].shift);
            h.addI(p[k].bias_addend);
        }
    }
    print("batch_norm", h);

    h = Hash();
    const double weight = 1.0;
    for (int i = 0; i < 400; ++i)
    {
        double means[4];
        double variances[4];
        for (int k = 0; k < 4; ++k)
        {
            means[k] = static_cast<double>(wideReal());
            variances[k] = 1.0;
        }
        const float scale = static_cast<float>(range(1, 200000)) / 100000.0f;
        const int32_t zp = range(-128, 127);
        int8_t meansOut[4];
        uint32_t precision[4];
        int32_t bias = 0;
        const bool built =
            buildQDiagGaussianAnomaly(1, 4, means, variances, &weight, scale, zp, 0.25, meansOut, precision, &bias);
        h.add(built ? 1u : 0u);
        for (int k = 0; built && k < 4; ++k)
        {
            h.addI(meansOut[k]);
        }
    }
    print("gaussian_means", h);
}

template<typename Q>
static void formats(const char* name)
{
    Hash h;
    for (int i = 0; i < 4000; ++i)
    {
        const float x = wideReal();
        const float scale = wideScale();
        const int32_t zp = wideInt();
        const int8_t q = static_cast<int8_t>(range(-128, 127));
        const Q v = floatToQValue<Q>(x);
        h.addI(static_cast<int32_t>(v.getValue()));
        h.addI(static_cast<int32_t>(affineToQValue<Q, int8_t>(q, scale, zp).getValue()));
        h.addI(qValueToAffine<Q, int8_t>(v, scale, zp, -128, 127));
        const double wide = static_cast<double>(x) * static_cast<double>(scale);
        h.addI(static_cast<int32_t>(ValueConverter<double, Q>::convertToDestinationType(wide).getValue()));
        if (!isUsableScale(scale))
        {
            h.refuse();
            continue;
        }
        const AffineToQValueIntParams<Q> in = buildAffineToQValueIntParams<Q>(scale, zp);
        const QValueToAffineIntParams<Q> out = buildQValueToAffineIntParams<Q>(scale, zp, -128, 127);
        h.addI(in.multiplier);
        h.addI(in.shift);
        h.addI(static_cast<int32_t>(affineToQValueInt<Q, int8_t>(q, in).getValue()));
        h.addI(out.multiplier);
        h.addI(out.shift);
        h.addI(qValueToAffineInt<Q, int8_t>(v, out));
    }
    print(name, h);
}

// A fit of two components on two features, every number in one array:
// [0, 4) means, [4, 8) variances or [4, 12) covariances, then the two weights,
// the scale and the variance floor or the regularization.
static bool diagFit(const double (&v)[12], Hash& h)
{
    int8_t means[4];
    uint32_t precision[4];
    int32_t bias[2];
    const bool built = buildQDiagGaussianAnomaly(2, 2, v, v + 4, v + 8, static_cast<float>(v[10]), 3, v[11], means,
                                                 precision, bias);
    h.add(built ? 1u : 0u);
    for (int i = 0; built && i < 4; ++i)
    {
        h.addI(means[i]);
        h.add(precision[i]);
    }
    for (int k = 0; built && k < 2; ++k)
    {
        h.addI(bias[k]);
    }
    return built;
}

static bool fullFit(const double (&v)[16], Hash& h)
{
    double workspace[6];
    int16_t whitening[6];
    int32_t offset[4];
    uint8_t shift[2];
    int32_t bias[2];
    const bool built = buildQGaussianAnomaly(2, 2, v, v + 4, v + 12, static_cast<float>(v[14]), 3, v[15], workspace,
                                             whitening, offset, shift, bias);
    h.add(built ? 1u : 0u);
    for (int i = 0; built && i < 6; ++i)
    {
        h.addI(whitening[i]);
    }
    for (int i = 0; built && i < 4; ++i)
    {
        h.addI(offset[i]);
    }
    for (int k = 0; built && k < 2; ++k)
    {
        h.add(shift[k]);
        h.addI(bias[k]);
    }
    return built;
}

// Each place of a good fit with each special value (one digit per value: 1 if
// the builder accepts it), then random fits with a few wide values.
template<std::size_t N>
static void fits(const char* name, const double (&good)[N], bool (*build)(const double (&)[N], Hash&))
{
    const double inf = std::numeric_limits<double>::infinity();
    const double special[12] = {0.0,  -0.0,  -1.0,  inf,  -inf,  std::numeric_limits<double>::quiet_NaN(),
                                1e30, -1e30, 1e300, 1e-9, 1e-30, 1e-300};
    for (std::size_t i = 0; i < N; ++i)
    {
        Hash h;
        std::printf("%s place %zu accepts ", name, i);
        for (int s = 0; s < 12; ++s)
        {
            double v[N];
            std::memcpy(v, good, sizeof v);
            v[i] = special[s];
            std::printf("%d", build(v, h) ? 1 : 0);
        }
        std::printf(" %016llx\n", static_cast<unsigned long long>(h.h));
    }
    Hash h;
    int accepted = 0;
    for (int trial = 0; trial < 4000; ++trial)
    {
        double v[N];
        for (std::size_t i = 0; i < N; ++i)
        {
            const double factor = static_cast<double>(range(50, 150)) / 100.0;
            v[i] = (draw(16) == 0) ? static_cast<double>(wideReal()) : good[i] * factor;
        }
        accepted += build(v, h) ? 1 : 0;
    }
    std::printf("%s random accepted=%d %016llx\n", name, accepted, static_cast<unsigned long long>(h.h));
}

static double same(const double x)
{
    return x;
}

static void builders()
{
    const double diag[12] = {0.5, -1.0, 2.0, 0.0, 0.04, 0.09, 0.25, 1.0, 0.4, 0.6, 0.1, 0.25};
    fits("diag_gaussian", diag, diagFit);
    const double full[16] = {0.5, -1.0, 2.0, 0.0, 0.04, 0.01, 0.01, 0.09, 0.25, -0.1, -0.1, 1.0, 0.4, 0.6, 0.1, 0.01};
    fits("gaussian", full, fullFit);

    Hash h;
    for (int i = 0; i < 1000; ++i)
    {
        float w[2][4];
        for (int k = 0; k < 8; ++k)
        {
            w[k / 4][k % 4] = (draw(2) == 0) ? wideReal() : static_cast<float>(range(-1000, 1000)) / 256.0f;
        }
        int8_t codes[8];
        float scales[2];
        quantizeInt4PerChannel(&w[0][0], 2, 4, codes, scales);
        for (int c = 0; c < 2; ++c)
        {
            for (int k = 0; k < 4; ++k)
            {
                h.addI(codes[c * 4 + k]);
            }
            h.add(bits(scales[c]));
        }
    }
    print("int4", h);

    h = Hash();
    for (int i = 0; i < 200; ++i)
    {
        int32_t table[kQSoftmaxExpLUTSize];
        const float scale = wideReal();
        if (!buildQSoftmaxExpLUT(scale, table))
        {
            h.refuse();
            continue;
        }
        for (std::size_t k = 0; k < kQSoftmaxExpLUTSize; ++k)
        {
            h.addI(table[k]);
        }
    }
    print("softmax_exp", h);

    h = Hash();
    for (int i = 0; i < 200; ++i)
    {
        const double input = static_cast<double>(wideReal());
        const int32_t zp = range(-32768, 32767);
        const double output = static_cast<double>(wideReal());
        int16_t table[kQActivationLUT16Size];
        if (!buildQLUT16(input, zp, output, same, table))
        {
            h.refuse();
            continue;
        }
        for (std::size_t k = 0; k < kQActivationLUT16Size; ++k)
        {
            h.addI(table[k]);
        }
    }
    print("lut16", h);
}

// Ranges and weight scales, with NaNs and values so small that a scale would be 0.
static void ranges()
{
    Hash observed;
    Hash symmetric;
    Hash channels;
    for (int i = 0; i < 4000; ++i)
    {
        float w[2][4];
        for (int k = 0; k < 8; ++k)
        {
            const uint32_t kind = draw(8);
            const float x = wideReal();
            const float tiny = std::ldexp(static_cast<float>(range(-9, 9)), -149);
            w[k / 4][k % 4] = (kind < 2) ? x : tiny;
        }
        const int32_t qmax = (draw(8) == 0) ? range(-1, 1) : 127;
        RangeObserver range;
        for (int k = 0; k < 4; ++k)
        {
            range.observe(w[0][k]);
        }
        observed.add(bits(range.min_value));
        observed.add(bits(range.max_value));
        const AffineParams asymmetric = computeAffineParamsAsymmetric(range.min_value, range.max_value, -128, 127);
        const AffineParams centered = computeAffineParamsSymmetric(range.min_value, range.max_value, 127);
        if (isUsableScale(asymmetric.scale))
        {
            observed.add(bits(asymmetric.scale));
            observed.addI(asymmetric.zero_point);
        }
        else
        {
            observed.refuse();
        }
        if (isUsableScale(centered.scale))
        {
            symmetric.add(bits(centered.scale));
            symmetric.addI(centered.zero_point);
        }
        else
        {
            symmetric.refuse();
        }
        float scales[2];
        computePerChannelSymmetricScales(&w[0][0], 2, 4, qmax, scales);
        channels.add(bits(scales[0]));
        channels.add(bits(scales[1]));
    }
    print("observed_range", observed);
    print("symmetric", symmetric);
    print("channel_scales", channels);
}

int main()
{
    edges();
    grids();
    layers();
    formats<QValue<8, 8, true> >("q8.8");
    formats<QValue<16, 16, true> >("q16.16");
    formats<QValue<1, 15, true> >("q1.15");
    formats<QValue<24, 8, true> >("q24.8");
    builders();
    ranges();
    return 0;
}
