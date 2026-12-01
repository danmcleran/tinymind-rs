// The ONNX importer's models of tinymind's v21.0 records (squeeze-excite and
// concatenation, dilated and grouped convolutions, transposed convolutions,
// padded pools, broadcast and constant adds; tools/import_onnx/make_models.py)
// run through the onnx_<model>.hpp that tinymind's own code generator writes
// (tools/import_onnx/example_layers.py --cpp), one of them with int16
// activations (maxpools_16x8: padded int16 max pools). For 16 inputs per model
// it prints the output and, through the generated forward()'s hook, the size,
// number of distinct values and FNV-1a hash (over each value's little-endian
// bytes) of every layer's output.
// tests/onnx_layers_golden.rs prints the same for the Rust modules, and
// tests/golden/onnx_layers/stdout.txt is this program's output.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

#include "onnx_se.hpp"
#include "onnx_dilgroup.hpp"
#include "onnx_tconv.hpp"
#include "onnx_pools.hpp"
#include "onnx_bcadd.hpp"
#include "onnx_maxpools_16x8.hpp"

static const int kSamples = 16;

// The same generator and inputs as scripts/cpp/imported_onnx.cpp.
static uint32_t gState = 1;

static uint32_t next()
{
    gState = gState * 1664525u + 1013904223u;
    return gState >> 24;
}

static void fill(int s, int32_t zp, int8_t* x, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        const uint32_t r = next();
        int32_t v;
        if (s % 2 == 0)
        {
            v = static_cast<int32_t>(r) - 128;
        }
        else
        {
            v = zp + static_cast<int32_t>(r % 97) - 48;
            v = v < -128 ? -128 : (v > 127 ? 127 : v);
        }
        x[i] = static_cast<int8_t>(v);
    }
}

// A 16x8 model's sample s (input zero point 0): even samples span the whole
// int16 range, odd ones stay within 2,000 steps of 0 (as imported_onnx.cpp).
static void fill(int s, int32_t, int16_t* x, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        const uint32_t high = next();
        const uint32_t r = (high << 8) | next();
        x[i] = static_cast<int16_t>((s % 2 == 0) ? static_cast<int32_t>(r) - 32768
                                                 : static_cast<int32_t>(r % 4001) - 2000);
    }
}

// The generated forward()'s hook: one line per layer.
template<typename T>
struct Trace
{
    std::string text;

    void before(std::size_t)
    {
    }

    void after(std::size_t layer, const T* out, std::size_t n)
    {
        uint32_t h = 0x811C9DC5u;
        std::set<T> seen;
        for (std::size_t i = 0; i < n; ++i)
        {
            const uint32_t u = static_cast<uint32_t>(out[i]) & ((sizeof(T) == 1) ? 0xFFu : 0xFFFFu);
            for (std::size_t b = 0; b < sizeof(T); ++b)
            {
                h ^= (u >> (8 * b)) & 0xFFu;
                h *= 0x01000193u;
            }
            seen.insert(out[i]);
        }
        char line[96];
        std::snprintf(line, sizeof(line), "  layer %u n=%u distinct=%u hash=0x%08x\n", static_cast<unsigned>(layer),
                      static_cast<unsigned>(n), static_cast<unsigned>(seen.size()), static_cast<unsigned>(h));
        text += line;
    }
};

template<typename T, std::size_t In, std::size_t Out, std::size_t ArenaBytes, std::size_t WeightBytes>
static void run(const char* name, int32_t zp, float scale, void (*forward)(const T*, T*, T*, Trace<T>&))
{
    uint32_t bits;
    std::memcpy(&bits, &scale, sizeof(bits));
    std::printf("%s input zero_point=%d scale=0x%08x arena=%zu weights=%zu\n", name, static_cast<int>(zp),
                static_cast<unsigned>(bits), ArenaBytes, WeightBytes);
    static T arena[ArenaBytes / sizeof(T) + 1];
    for (int s = 0; s < kSamples; ++s)
    {
        T x[In];
        T y[Out];
        fill(s, zp, x, In);
        Trace<T> trace;
        forward(x, y, arena, trace);
        std::printf("%s %d:", name, s);
        for (std::size_t j = 0; j < Out; ++j)
        {
            std::printf(" %d", static_cast<int>(y[j]));
        }
        std::printf("\n%s", trace.text.c_str());
    }
}

#define RUN(model)                                                                                                     \
    run<int8_t, onnx_##model::kModelInputSize, onnx_##model::kModelOutputSize, onnx_##model::kModelArenaSize,       \
        onnx_##model::kModelWeightBytes>(                                                                            \
        "onnx_" #model, onnx_##model::kModelInputZeroPoint, onnx_##model::kModelInputScale,                          \
        onnx_##model::forward<Trace<int8_t>>)

int main()
{
    RUN(se);
    RUN(dilgroup);
    RUN(tconv);
    RUN(pools);
    RUN(bcadd);
    {
        namespace m = onnx_maxpools_16x8::int16x8;
        run<int16_t, m::kModelInputSize, m::kModelOutputSize, m::kModelArenaSize, m::kModelWeightBytes>(
            "onnx_maxpools_16x8", m::kModelInputZeroPoint, m::kModelInputScale, m::forward<Trace<int16_t>>);
    }
    return 0;
}
