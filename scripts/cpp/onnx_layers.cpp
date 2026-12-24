// The ONNX importer's models of tinymind's v21.0 records (squeeze-excite and
// concatenation, dilated and grouped convolutions, transposed convolutions,
// padded pools, broadcast and constant adds; tools/import_onnx/make_models.py)
// run through the onnx_<model>.hpp that tinymind's own code generator writes
// (tools/import_onnx/example_layers.py --cpp), one of them with int16
// activations (maxpools_16x8: padded int16 max pools). The int8 models also
// run in their weight-blob form (the generator's weights_blob=True:
// onnx_<model>_blob.hpp, binding onnx_<model>_blob.bin from the directory
// given as the first argument), one of them palettized too
// (pools_palette_blob). Two more models (gelu, gelu_qop, and gelu_blob) run
// v22.0's GELU tables, exact and tanh, last; after them, v24.0's element-wise,
// layout, MatMul and ReduceMax records (elt0-2, layout, layout_qop, attention,
// attention_qop), three of them in blob form too, v25.0's softmax over each
// cell's classes (fomo, fomo_qop: FOMO's per-cell class map) and v26.0's
// row-streamed stage (pools_rows, pools_rows6, maxpools_rows5, cnn_rows:
// the generator's row_stream), and v28.0's reconstruction error of an
// autoencoder (ae, ae_16x8: the generator's reconstruction). It prints each model's input grid, arena and weight
// bytes (kModelArenaSize, kModelWeightBytes; for a blob model also its layout
// hash and payload size) and, for 16 inputs per model, the output and,
// through the generated forward()'s hook, the size, number of distinct values
// and FNV-1a hash (over each value's little-endian bytes) of every layer's
// output.
// tests/onnx_layers_golden.rs prints the same for the Rust modules, and
// tests/golden/onnx_layers/stdout.txt is this program's output.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <set>
#include <string>

#include "onnx_se.hpp"
#include "onnx_dilgroup.hpp"
#include "onnx_tconv.hpp"
#include "onnx_pools.hpp"
#include "onnx_bcadd.hpp"
#include "onnx_maxpools_16x8.hpp"
#include "onnx_se_blob.hpp"
#include "onnx_dilgroup_blob.hpp"
#include "onnx_tconv_blob.hpp"
#include "onnx_pools_blob.hpp"
#include "onnx_bcadd_blob.hpp"
#include "onnx_pools_palette_blob.hpp"
#include "onnx_gelu_blob.hpp"
#include "onnx_gelu.hpp"
#include "onnx_gelu_qop.hpp"
#include "onnx_elt0.hpp"
#include "onnx_elt1.hpp"
#include "onnx_elt2.hpp"
#include "onnx_layout.hpp"
#include "onnx_layout_qop.hpp"
#include "onnx_attention.hpp"
#include "onnx_attention_qop.hpp"
#include "onnx_elt1_blob.hpp"
#include "onnx_layout_blob.hpp"
#include "onnx_attention_blob.hpp"
#include "onnx_fomo.hpp"
#include "onnx_fomo_qop.hpp"
#include "onnx_pools_rows.hpp"
#include "onnx_pools_rows6.hpp"
#include "onnx_maxpools_rows5.hpp"
#include "onnx_cnn_rows.hpp"
#include "onnx_ae.hpp"
#include "onnx_ae_16x8.hpp"
#include "onnx_elu.hpp"
#include "onnx_elu_qop.hpp"
#include "onnx_elu_blob.hpp"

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

template<typename T, std::size_t In, std::size_t Out, std::size_t ArenaBytes, std::size_t WeightBytes,
         typename Forward>
static void run(const char* name, int32_t zp, float scale, Forward forward, const char* extra = "")
{
    uint32_t bits;
    std::memcpy(&bits, &scale, sizeof(bits));
    std::printf("%s input zero_point=%d scale=0x%08x arena=%zu weights=%zu%s\n", name, static_cast<int>(zp),
                static_cast<unsigned>(bits), ArenaBytes, WeightBytes, extra);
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

// A row-streamed model (the generator's row_stream, nested namespace rows).
#define RUN_ROWS(model)                                                                                                \
    {                                                                                                                  \
        namespace m = onnx_##model::rows;                                                                              \
        run<int8_t, m::kModelInputSize, m::kModelOutputSize, m::kModelArenaSize, m::kModelWeightBytes>(               \
            "onnx_" #model, m::kModelInputZeroPoint, m::kModelInputScale, m::forward<Trace<int8_t>>);                  \
    }

// An autoencoder (the generator's reconstruction, nested namespace recon):
// as run(), then each input's reconstruction error from the generated
// modelReconstructionError(), on the model's line for that input.
#define RUN_RECON(model, T)                                                                                            \
    {                                                                                                                  \
        namespace m = onnx_##model::recon;                                                                             \
        char extra[64];                                                                                                \
        std::snprintf(extra, sizeof(extra), " reconstruction=%d,%d,%d",                                                \
                      static_cast<int>(m::kModelReconstruction.multiplier),                                            \
                      static_cast<int>(m::kModelReconstruction.input_zero_point),                                      \
                      static_cast<int>(m::kModelReconstruction.output_zero_point));                                    \
        run<T, m::kModelInputSize, m::kModelOutputSize, m::kModelArenaSize, m::kModelWeightBytes>(                     \
            "onnx_" #model, m::kModelInputZeroPoint, m::kModelInputScale,                                              \
            [](const T* x, T* y, T* a, Trace<T>& t) {                                                                  \
                m::forward(x, y, a, t);                                                                                \
                char line[48];                                                                                         \
                std::snprintf(line, sizeof(line), "  reconstruction error %u\n",                                       \
                              static_cast<unsigned>(m::modelReconstructionError(x, y)));                               \
                t.text += line;                                                                                        \
            },                                                                                                         \
            extra);                                                                                                    \
    }

// A weight-blob model's blob, read whole from path.
template<std::size_t Size>
static std::size_t readBlob(const std::string& path, uint8_t (&blob)[Size])
{
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr)
    {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    const std::size_t n = std::fread(blob, 1, Size, f);
    std::fclose(f);
    return n;
}

// A weight-blob model: bind onnx_<model>.bin and run it as the others, the
// input grid from the bound params.
#define RUN_BLOB(model)                                                                                                \
    {                                                                                                                  \
        namespace m = onnx_##model::blob;                                                                              \
        static uint8_t blob[m::kModelBlobSize];                                                                        \
        static m::ModelParams params;                                                                                  \
        const std::size_t size = readBlob(dir + "/onnx_" #model ".bin", blob);                                         \
        const tinymind::WeightBlobStatus status = m::bindWeights(blob, size, params);                                  \
        if (status != tinymind::WeightBlobStatus::Ok)                                                                  \
        {                                                                                                              \
            std::fprintf(stderr, "onnx_" #model ": %s\n", tinymind::weightBlobStatusName(status));                     \
            return 1;                                                                                                  \
        }                                                                                                              \
        char extra[64];                                                                                                \
        std::snprintf(extra, sizeof(extra), " layout=0x%08x payload=%u", static_cast<unsigned>(m::kModelLayoutHash),   \
                      static_cast<unsigned>(m::kModelBlobPayloadSize));                                                \
        run<int8_t, m::kModelInputSize, m::kModelOutputSize, m::kModelArenaSize, m::kModelWeightBytes>(               \
            "onnx_" #model, params.input_zero_point, params.input_scale,                                               \
            [](const int8_t* x, int8_t* y, int8_t* a, Trace<int8_t>& t) { m::forward(params, x, y, a, t); }, extra); \
    }

int main(int argc, char** argv)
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
    const std::string dir = argc > 1 ? argv[1] : ".";
    RUN_BLOB(se_blob);
    RUN_BLOB(dilgroup_blob);
    RUN_BLOB(tconv_blob);
    RUN_BLOB(pools_blob);
    RUN_BLOB(bcadd_blob);
    RUN_BLOB(pools_palette_blob);
    // tinymind v22.0's GELU, after the others so their lines stay as they were.
    RUN_BLOB(gelu_blob);
    RUN(gelu);
    RUN(gelu_qop);
    // tinymind v24.0's records, after the others.
    RUN(elt0);
    RUN(elt1);
    RUN(elt2);
    RUN(layout);
    RUN(layout_qop);
    RUN(attention);
    RUN(attention_qop);
    RUN_BLOB(elt1_blob);
    RUN_BLOB(layout_blob);
    RUN_BLOB(attention_blob);
    // tinymind v25.0's per-cell softmax (FOMO), after the others.
    RUN(fomo);
    RUN(fomo_qop);
    // tinymind v26.0's row-streamed stage, after the others.
    RUN_ROWS(pools_rows);
    RUN_ROWS(pools_rows6);
    RUN_ROWS(maxpools_rows5);
    RUN_ROWS(cnn_rows);
    // tinymind v28.0's reconstruction error, after the others.
    RUN_RECON(ae, int8_t);
    RUN_RECON(ae_16x8, int16_t);
    // tinymind #412's ELU tables, after the others.
    RUN_BLOB(elu_blob);
    RUN(elu);
    RUN(elu_qop);
    return 0;
}
