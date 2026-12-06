// tinymind's TFLite layout layers of v24.0 (#347, #348): QTranspose
// (qlayout.hpp), QResizeNearest2D and QResizeBilinear2D (qresize.hpp), and
// QBatchMatMul (qbatchmatmul.hpp).
//
// Transpose: every one of the 24 permutations on two 4-D shapes. Nearest
// resize: random index tables (the importer writes TFLite's own) on
// upsampling, downsampling and one-pixel shapes. Bilinear resize: TFLite's
// integer kernel without flags, with align_corners and with
// half_pixel_centers, upsampling and downsampling by integer and fractional
// factors, a one-pixel output and input, and an output far larger than the
// input (whose lower tap the C++ clamps). Batch matmul: each adj_x / adj_y
// combination, either operand broadcast over the batches, a 1x1x1x1 and a
// long inner dimension; random zero points, requantizer and output range.
//
// Each line prints the case and a hash (FNV-1a) of every output byte.
// tests/layout_sweep.rs draws the same values in the same order.
// tests/golden/layout/stdout.txt is this program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "qaffine.hpp"
#include "qbatchmatmul.hpp"
#include "qlayout.hpp"
#include "qresize.hpp"

static uint32_t gState = 0x5EED0026u;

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

static int8_t randI8()
{
    return static_cast<int8_t>(range(-128, 127));
}

static int32_t randMultiplier()
{
    return static_cast<int32_t>((1u << 30) + (draw(1u << 24) << 6));
}

static void fill(int8_t* p, const std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        p[i] = randI8();
    }
}

static uint32_t fnv(uint32_t h, const int8_t* p, const std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        h ^= static_cast<uint8_t>(p[i]);
        h *= 0x01000193u;
    }
    return h;
}

static const uint32_t kFnv = 0x811C9DC5u;

template<std::size_t D0, std::size_t D1, std::size_t D2, std::size_t D3,
         std::size_t P0, std::size_t P1, std::size_t P2, std::size_t P3>
static void transpose()
{
    const std::size_t n = D0 * D1 * D2 * D3;
    int8_t in[n], out[n];
    fill(in, n);
    const tinymind::QTranspose<int8_t, D0, D1, D2, D3, P0, P1, P2, P3> layer = {};
    layer.forward(in, out);
    std::printf("transpose %zux%zux%zux%zu perm=%zu%zu%zu%zu hash=0x%08X\n", D0, D1, D2, D3, P0, P1, P2, P3,
                fnv(kFnv, out, n));
}

template<std::size_t D0, std::size_t D1, std::size_t D2, std::size_t D3>
static void transposes()
{
    transpose<D0, D1, D2, D3, 0, 1, 2, 3>();
    transpose<D0, D1, D2, D3, 0, 1, 3, 2>();
    transpose<D0, D1, D2, D3, 0, 2, 1, 3>();
    transpose<D0, D1, D2, D3, 0, 2, 3, 1>();
    transpose<D0, D1, D2, D3, 0, 3, 1, 2>();
    transpose<D0, D1, D2, D3, 0, 3, 2, 1>();
    transpose<D0, D1, D2, D3, 1, 0, 2, 3>();
    transpose<D0, D1, D2, D3, 1, 0, 3, 2>();
    transpose<D0, D1, D2, D3, 1, 2, 0, 3>();
    transpose<D0, D1, D2, D3, 1, 2, 3, 0>();
    transpose<D0, D1, D2, D3, 1, 3, 0, 2>();
    transpose<D0, D1, D2, D3, 1, 3, 2, 0>();
    transpose<D0, D1, D2, D3, 2, 0, 1, 3>();
    transpose<D0, D1, D2, D3, 2, 0, 3, 1>();
    transpose<D0, D1, D2, D3, 2, 1, 0, 3>();
    transpose<D0, D1, D2, D3, 2, 1, 3, 0>();
    transpose<D0, D1, D2, D3, 2, 3, 0, 1>();
    transpose<D0, D1, D2, D3, 2, 3, 1, 0>();
    transpose<D0, D1, D2, D3, 3, 0, 1, 2>();
    transpose<D0, D1, D2, D3, 3, 0, 2, 1>();
    transpose<D0, D1, D2, D3, 3, 1, 0, 2>();
    transpose<D0, D1, D2, D3, 3, 1, 2, 0>();
    transpose<D0, D1, D2, D3, 3, 2, 0, 1>();
    transpose<D0, D1, D2, D3, 3, 2, 1, 0>();
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t OH, std::size_t OW>
static void nearest()
{
    int8_t in[H * W * C], out[OH * OW * C];
    uint16_t rows[OH], columns[OW];
    fill(in, H * W * C);
    for (std::size_t y = 0; y < OH; ++y)
    {
        rows[y] = static_cast<uint16_t>(draw(H));
    }
    for (std::size_t x = 0; x < OW; ++x)
    {
        columns[x] = static_cast<uint16_t>(draw(W));
    }
    const tinymind::QResizeNearest2D<int8_t, H, W, C, OH, OW> layer = {rows, columns};
    layer.forward(in, out);
    std::printf("nearest %zux%zux%zu -> %zux%zu hash=0x%08X\n", H, W, C, OH, OW, fnv(kFnv, out, OH * OW * C));
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t OH, std::size_t OW, bool Align, bool Half>
static void bilinear()
{
    int8_t in[H * W * C], out[OH * OW * C];
    fill(in, H * W * C);
    const tinymind::QResizeBilinear2D<int8_t, H, W, C, OH, OW, Align, Half> layer = {};
    layer.forward(in, out);
    std::printf("bilinear %zux%zux%zu -> %zux%zu align=%d half=%d hash=0x%08X\n", H, W, C, OH, OW,
                Align ? 1 : 0, Half ? 1 : 0, fnv(kFnv, out, OH * OW * C));
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t OH, std::size_t OW>
static void bilinears()
{
    bilinear<H, W, C, OH, OW, false, false>();
    bilinear<H, W, C, OH, OW, true, false>();
    bilinear<H, W, C, OH, OW, false, true>();
}

template<std::size_t B, std::size_t M, std::size_t K, std::size_t N, bool AdjX, bool AdjY, bool LB, bool RB>
static void matmul()
{
    const std::size_t nl = (LB ? 1 : B) * M * K;
    const std::size_t nr = (RB ? 1 : B) * K * N;
    int8_t lhs[nl], rhs[nr], out[B * M * N];
    tinymind::QBatchMatMul<int8_t, B, M, K, N, AdjX, AdjY, LB, RB> layer;
    layer.lhs_zero_point = randI8();
    layer.rhs_zero_point = randI8();
    layer.output_requantizer.multiplier = randMultiplier();
    // About 2^5 out of a sum of K products, each biased by the zero points.
    int32_t bits = 0;
    while ((std::size_t(1) << bits) < K)
    {
        ++bits;
    }
    layer.output_requantizer.shift = 7 + bits + range(-1, 1);
    layer.output_requantizer.zero_point = randI8();
    if (draw(2) == 0)
    {
        layer.output_requantizer.qmin = -128;
        layer.output_requantizer.qmax = 127;
    }
    else
    {
        layer.output_requantizer.qmin = randI8();
        layer.output_requantizer.qmax = randI8();
    }
    fill(lhs, nl);
    fill(rhs, nr);
    layer.forward(lhs, rhs, out);
    std::printf("matmul b=%zu m=%zu k=%zu n=%zu adj=%d%d bcast=%d%d hash=0x%08X\n", B, M, K, N, AdjX ? 1 : 0,
                AdjY ? 1 : 0, LB ? 1 : 0, RB ? 1 : 0, fnv(kFnv, out, B * M * N));
}

int main()
{
    transposes<2, 3, 4, 5>();
    transposes<1, 3, 1, 7>();

    for (int t = 0; t < 3; ++t)
    {
        nearest<4, 5, 3, 7, 2>();
        nearest<1, 1, 2, 3, 4>();
        nearest<6, 6, 1, 6, 6>();
        nearest<9, 4, 4, 3, 8>();
    }

    bilinears<4, 5, 3, 8, 10>();    // integer upsampling
    bilinears<26, 6, 3, 22, 9>();   // fractional down / up
    bilinears<13, 11, 2, 26, 22>(); // integer up from odd sizes
    bilinears<12, 10, 4, 5, 4>();   // fractional downsampling
    bilinears<5, 7, 1, 1, 1>();     // one output pixel
    bilinears<1, 1, 3, 4, 5>();     // one input pixel
    bilinears<3, 4, 2, 7, 11>();    // fractional upsampling
    bilinear<2, 2, 2, 65, 65, false, false>(); // the last row and column: lower tap past the input (clamped)

    for (int t = 0; t < 2; ++t)
    {
        matmul<2, 3, 4, 5, false, false, false, false>();
        matmul<2, 3, 4, 5, true, false, false, false>();
        matmul<2, 3, 4, 5, false, true, false, false>();
        matmul<2, 3, 4, 5, true, true, false, false>();
        matmul<3, 2, 7, 1, false, false, true, false>();
        matmul<4, 5, 3, 2, false, true, false, true>();
        matmul<3, 4, 6, 3, true, false, true, false>();
        matmul<1, 1, 1, 1, false, false, false, false>();
        matmul<2, 16, 64, 8, false, true, false, false>();
        matmul<1, 7, 300, 5, false, false, false, true>();
    }
    return 0;
}
