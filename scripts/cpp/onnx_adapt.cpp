// The importers' adaptive models (tools/import_onnx/example_adapt.py) through
// the adapt_<case>.hpp that tinymind's own code generator writes with adapt=
// (its test-time adaptation, cpp/qtta.hpp). For each case, with the arena
// prefilled with 0x5A:
//
//   - four clean frames (LCG values, full range) through calibrate() and
//     forward(), printing both outputs' FNV-1a hashes;
//   - calibrationTargets(): each adapted layer's mean_q16 and var_q8 hashes;
//   - initAdaptation(momentum shift 2), then eight drifting frames (half the
//     range, offset by +40) through forward() and forwardAdapted(), observing
//     all but every fourth; each prints both outputs' hashes and, per adapted
//     layer, the hash of its adapter's requantizers (multiplier and shift),
//     biases, mean_q16 and var_q8;
//   - resetAdaptation(), then one drifting frame through forwardAdapted()
//     without observing and through forward() (the two must agree).
//
// Hashes are FNV-1a over each value's little-endian bytes.
// tests/onnx_adapt_golden.rs prints the same for the Rust modules, and
// tests/golden/onnx_adapt/stdout.txt is this program's output.
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "adapt_fields.hpp"
#include "adapt_pools.hpp"
#include "adapt_gelu.hpp"
#include "adapt_gelu_mid.hpp"
#include "adapt_digits.hpp"
#include "adapt_tflite_digits.hpp"

static uint32_t gState = 1;

static uint32_t next()
{
    gState = gState * 1664525u + 1013904223u;
    return gState >> 24;
}

static uint64_t fnv(uint64_t h, const void* p, std::size_t n)
{
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i)
    {
        h ^= b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static const uint64_t kFnvOffset = 0xcbf29ce484222325ull;

template<typename T>
static unsigned long long hashInts(const T* a, std::size_t n)
{
    return fnv(kFnvOffset, a, n * sizeof(T)); // x86-64: little-endian
}

template<typename R, std::size_t N>
static unsigned long long hashRequantizers(const R (&r)[N])
{
    uint64_t h = kFnvOffset;
    for (std::size_t c = 0; c < N; ++c)
    {
        h = fnv(h, &r[c].multiplier, sizeof(int32_t));
        h = fnv(h, &r[c].shift, sizeof(int32_t));
    }
    return h;
}

template<typename T, std::size_t N>
static constexpr std::size_t countOf(const T (&)[N])
{
    return N;
}

static int8_t drift(int r)
{
    const int v = r / 2 + 40;
    return static_cast<int8_t>(v > 127 ? 127 : (v < -128 ? -128 : v));
}

#define PRINT_TARGET(member)                                                                   \
    std::printf("%s target %s mean=%016llx var=%016llx\n", name, #member,                       \
                hashInts(targets.member.mean_q16, countOf(targets.member.mean_q16)),           \
                hashInts(targets.member.var_q8, countOf(targets.member.var_q8)));

#define PRINT_ADAPTER(member)                                                                  \
    std::printf(" %s=%016llx/%016llx/%016llx/%016llx", #member,                                 \
                hashRequantizers(adapt.member.requantizers),                                   \
                hashInts(adapt.member.biases, countOf(adapt.member.biases)),                   \
                hashInts(adapt.member.mean_q16, countOf(adapt.member.mean_q16)),               \
                hashInts(adapt.member.var_q8, countOf(adapt.member.var_q8)));

#define RUN_CASE(case_)                                                                        \
    {                                                                                          \
        namespace m = adapt_##case_;                                                           \
        const char* name = #case_;                                                             \
        std::printf("%s arena=%zu adapted=%zu step=%zu\n", name, m::kModelArenaSize,            \
                    m::kModelAdaptedLayers, m::kModelAdaptPixelStep);                          \
        alignas(4) static int8_t arena[m::kModelArenaSize];                                    \
        std::memset(arena, 0x5A, sizeof(arena));                                               \
        static m::ModelCalibration calib;                                                      \
        static m::ModelAdaptationTargets targets;                                              \
        static m::ModelAdaptation adapt;                                                       \
        int8_t input[m::kModelInputSize];                                                      \
        int8_t output[m::kModelOutputSize];                                                    \
        int8_t plain[m::kModelOutputSize];                                                     \
        m::resetCalibration(calib);                                                            \
        for (int f = 0; f < 4; ++f)                                                            \
        {                                                                                      \
            for (std::size_t k = 0; k < m::kModelInputSize; ++k)                               \
            {                                                                                  \
                input[k] = static_cast<int8_t>(static_cast<int>(next()) - 128);                \
            }                                                                                  \
            m::calibrate(calib, input, output, arena);                                         \
            m::forward(input, plain, arena);                                                   \
            std::printf("%s cal %d out=%016llx fwd=%016llx\n", name, f,                         \
                        hashInts(output, m::kModelOutputSize), hashInts(plain, m::kModelOutputSize)); \
        }                                                                                      \
        m::calibrationTargets(calib, targets);                                                 \
        ADAPT_FIELDS_##case_(PRINT_TARGET)                                                     \
        m::initAdaptation(adapt, targets, 2);                                                  \
        for (int f = 0; f < 8; ++f)                                                            \
        {                                                                                      \
            for (std::size_t k = 0; k < m::kModelInputSize; ++k)                               \
            {                                                                                  \
                input[k] = drift(static_cast<int>(next()) - 128);                              \
            }                                                                                  \
            const bool observe = (f % 4) != 3;                                                 \
            m::forward(input, plain, arena);                                                   \
            m::forwardAdapted(adapt, input, output, arena, observe);                           \
            std::printf("%s drift %d observe=%d plain=%016llx adapted=%016llx", name, f,        \
                        observe ? 1 : 0, hashInts(plain, m::kModelOutputSize),                 \
                        hashInts(output, m::kModelOutputSize));                                \
            ADAPT_FIELDS_##case_(PRINT_ADAPTER)                                                \
            std::printf("\n");                                                                 \
        }                                                                                      \
        m::resetAdaptation(adapt);                                                             \
        for (std::size_t k = 0; k < m::kModelInputSize; ++k)                                   \
        {                                                                                      \
            input[k] = drift(static_cast<int>(next()) - 128);                                  \
        }                                                                                      \
        m::forwardAdapted(adapt, input, output, arena, false);                                 \
        m::forward(input, plain, arena);                                                       \
        std::printf("%s reset adapted=%016llx plain=%016llx\n", name,                           \
                    hashInts(output, m::kModelOutputSize), hashInts(plain, m::kModelOutputSize)); \
    }

int main()
{
    RUN_CASE(pools)
    RUN_CASE(gelu)
    RUN_CASE(gelu_mid)
    RUN_CASE(digits)
    RUN_CASE(tflite_digits)
    return 0;
}
