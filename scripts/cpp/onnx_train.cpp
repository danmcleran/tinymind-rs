// The ONNX importer's trainable models (tools/import_onnx/example_train.py)
// through the train_<case>.hpp that tinymind's own code generator writes with
// trainable= (its on-device training, cpp/qtrain.hpp). For each case it
// prints the model's arena, delta scratch and trained bytes, then runs four
// steps: an input drawn from an LCG, forward() over the trainable params, the
// logits' deltas (crossEntropyDeltas() against label step % kModelLogitSize
// for a softmax model, otherwise r / 512 for r drawn in [-128, 127]), and
// backward() at learning rate 1/256. Each step prints the FNV-1a hash (over
// each value's little-endian bytes; a float or double by its bits, a QValue
// by its raw word) of the output, of the whole delta scratch after
// backward(), and of every trained array. A last forward() on a new input
// shows the trained params in use.
//
// tests/onnx_train_golden.rs prints the same for the Rust modules, and
// tests/golden/onnx_train/stdout.txt is this program's output.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "train_fields.hpp"
#include "train_pools_double.hpp"
#include "train_pools_q12_20.hpp"
#include "train_digits_float.hpp"
#include "train_digits_q12_20.hpp"
#include "train_tflite_digits_double.hpp"
#include "train_mlp_q16_16.hpp"
#include "train_residual_q16_16.hpp"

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
static uint64_t hashInts(const T* a, std::size_t n)
{
    return fnv(kFnvOffset, a, n * sizeof(T)); // x86-64: little-endian
}

template<typename V>
static typename std::enable_if<std::is_floating_point<V>::value, uint64_t>::type hashValues(const V* a, std::size_t n)
{
    return fnv(kFnvOffset, a, n * sizeof(V));
}

template<typename V>
static typename std::enable_if<!std::is_floating_point<V>::value, uint64_t>::type hashValues(const V* a, std::size_t n)
{
    uint64_t h = kFnvOffset;
    for (std::size_t i = 0; i < n; ++i)
    {
        const typename V::FullWidthValueType raw = a[i].getValue();
        h = fnv(h, &raw, sizeof(raw));
    }
    return h;
}

// r / 2^shift (the drawn deltas, the learning rate), exactly in every value
// type.
template<typename V>
static typename std::enable_if<std::is_floating_point<V>::value, V>::type fromShifted(int r, unsigned shift)
{
    return static_cast<V>(r) / static_cast<V>(1 << shift);
}

template<typename V>
static typename std::enable_if<!std::is_floating_point<V>::value, V>::type fromShifted(int r, unsigned shift)
{
    return V(static_cast<typename V::FullWidthFieldType>(r * (1 << (V::NumberOfFractionalBits - shift))));
}

template<typename T, std::size_t N>
static constexpr std::size_t countOf(const T (&)[N])
{
    return N;
}

#define PRINT_FIELD(layer, kind, member) \
    std::printf(" %d.%s=%016llx", layer, kind, \
                static_cast<unsigned long long>(hashInts(params.member, countOf(params.member))));

#define RUN_CASE(name)                                                                                         \
    {                                                                                                          \
        namespace m = train_##name;                                                                            \
        typedef m::ModelTrainValue V;                                                                          \
        std::printf("%s arena=%zu deltas=%zu trained=%zu first=%zu logits=%zu\n", #name, m::kModelArenaSize,    \
                    m::kModelDeltaSize, m::kModelTrainableBytes, m::kModelTrainFirstLayer, m::kModelLogitLayer); \
        static m::ModelTrainable params;                                                                       \
        m::initTrainable(params);                                                                              \
        alignas(4) static int8_t arena[m::kModelArenaSize];                                                    \
        std::memset(arena, 0, sizeof(arena));                                                                  \
        static V deltas[m::kModelDeltaSize];                                                                   \
        for (std::size_t k = 0; k < m::kModelDeltaSize; ++k)                                                   \
        {                                                                                                      \
            deltas[k] = fromShifted<V>(0, 0);                                                                  \
        }                                                                                                      \
        int8_t input[m::kModelInputSize];                                                                      \
        int8_t output[m::kModelOutputSize];                                                                    \
        for (int step = 0; step < 4; ++step)                                                                   \
        {                                                                                                      \
            for (std::size_t k = 0; k < m::kModelInputSize; ++k)                                               \
            {                                                                                                  \
                input[k] = static_cast<int8_t>(static_cast<int>(next()) - 128);                                \
            }                                                                                                  \
            m::forward(params, input, output, arena);                                                          \
            LOGIT_DELTAS_##name                                                                                \
            m::backward(params, input, output, arena, deltas, fromShifted<V>(1, LR_SHIFT_##name));                           \
            std::printf("%s step %d out=%016llx d=%016llx", #name, step,                                       \
                        static_cast<unsigned long long>(hashInts(output, m::kModelOutputSize)),                \
                        static_cast<unsigned long long>(hashValues(deltas, m::kModelDeltaSize)));              \
            TRAIN_FIELDS_##name(PRINT_FIELD)                                                                   \
            std::printf("\n");                                                                                 \
        }                                                                                                      \
        for (std::size_t k = 0; k < m::kModelInputSize; ++k)                                                   \
        {                                                                                                      \
            input[k] = static_cast<int8_t>(static_cast<int>(next()) - 128);                                    \
        }                                                                                                      \
        m::forward(params, input, output, arena);                                                              \
        std::printf("%s trained out=%016llx\n", #name,                                                         \
                    static_cast<unsigned long long>(hashInts(output, m::kModelOutputSize)));                   \
    }

// The logits' deltas: drawn (r / 2^shift), or the softmax cross-entropy
// ones; and each case's learning rate, 2^-LR_SHIFT. Each case's pair keeps
// every trained array moving on every step without saturating the model.
#define DRAWN_DELTAS(shift)                                              \
    for (std::size_t k = 0; k < m::kModelLogitSize; ++k)                 \
    {                                                                    \
        deltas[k] = fromShifted<V>(static_cast<int>(next()) - 128, shift); \
    }
#define SOFTMAX_DELTAS \
    m::crossEntropyDeltas(output, static_cast<std::size_t>(step) % m::kModelLogitSize, deltas);

#ifndef DS_pools_double
#define DS_pools_double 6
#endif
#ifndef LR_SHIFT_pools_double
#define LR_SHIFT_pools_double 4
#endif
#ifndef DS_pools_q12_20
#define DS_pools_q12_20 7
#endif
#ifndef LR_SHIFT_pools_q12_20
#define LR_SHIFT_pools_q12_20 5
#endif
#ifndef DS_digits_float
#define DS_digits_float 9
#endif
#ifndef LR_SHIFT_digits_float
#define LR_SHIFT_digits_float 8
#endif
#ifndef DS_digits_q12_20
#define DS_digits_q12_20 9
#endif
#ifndef LR_SHIFT_digits_q12_20
#define LR_SHIFT_digits_q12_20 8
#endif
#ifndef LR_SHIFT_tflite_digits_double
#define LR_SHIFT_tflite_digits_double 8
#endif
#ifndef LR_SHIFT_mlp_q16_16
#define LR_SHIFT_mlp_q16_16 8
#endif
// Logit deltas of up to 128, so that the sum of the two branches' deltas passes
// 32768, and a rate that keeps the steps small.
#ifndef DS_residual_q16_16
#define DS_residual_q16_16 0
#endif
#ifndef LR_SHIFT_residual_q16_16
#define LR_SHIFT_residual_q16_16 9
#endif
#define LOGIT_DELTAS_pools_double DRAWN_DELTAS(DS_pools_double)
#define LOGIT_DELTAS_pools_q12_20 DRAWN_DELTAS(DS_pools_q12_20)
#define LOGIT_DELTAS_digits_float DRAWN_DELTAS(DS_digits_float)
#define LOGIT_DELTAS_digits_q12_20 DRAWN_DELTAS(DS_digits_q12_20)
#define LOGIT_DELTAS_tflite_digits_double SOFTMAX_DELTAS
#define LOGIT_DELTAS_mlp_q16_16 SOFTMAX_DELTAS
#define LOGIT_DELTAS_residual_q16_16 DRAWN_DELTAS(DS_residual_q16_16)

int main()
{
    RUN_CASE(pools_double)
    RUN_CASE(pools_q12_20)
    RUN_CASE(digits_float)
    RUN_CASE(digits_q12_20)
    RUN_CASE(tflite_digits_double)
    RUN_CASE(mlp_q16_16)
    RUN_CASE(residual_q16_16)
    return 0;
}
