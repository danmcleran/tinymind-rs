// tinymind's TFLite elementwise layers of v24.0 (#346): QSub and
// QSubBroadcast (qadd.hpp), QMinMaxBroadcast, QReduceMax and QArgMax
// (qminmax.hpp), QPRelu (qprelu.hpp), and QPad2D's channel padding
// (qpad.hpp).
//
// QSub: calibrated cases (buildQAddParams on random scales, as TFLite Micro
// prepares SUB) over every one of the 65536 (a, b) pairs, and direct cases
// (random multipliers and shifts, kept where the C++ is defined) on 256 and
// on 37 values, the Rust table path and element path. QSubBroadcast: a
// scalar, a per-channel vector and a whole tensor, each way round. Min/max:
// scalars and vectors, both operations. The reductions: several
// [Outer][Axis][Inner] shapes; ARG_MAX also on inputs from a narrow range,
// so equal maxima occur. PReLU: one slope, per channel and per element, the
// negative branch's requantizer on a fine grid so its outputs spread. Pad:
// channel pads before and after, with and without spatial pads.
//
// Each line prints the parameters and a hash (FNV-1a) of every output byte.
// tests/elementwise_sweep.rs draws the same values in the same order.
// tests/golden/elementwise/stdout.txt is this program's output.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "qaffine.hpp"
#include "qadd.hpp"
#include "qminmax.hpp"
#include "qpad.hpp"
#include "qprelu.hpp"
#include "include/qcalibration.hpp"

static uint32_t gState = 0x5EED0025u;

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

// (1 + d) * 2^-(16 + e): exact in float.
static float randScale()
{
    const float m = static_cast<float>(1 + draw(1u << 16));
    return std::ldexp(m, -16 - static_cast<int>(draw(4)));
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

// Full range, fused ReLU, or any (qmin may exceed qmax).
static void randRange(const int8_t zp, int8_t& qmin, int8_t& qmax)
{
    const uint32_t kind = draw(3);
    if (kind == 0)
    {
        qmin = -128;
        qmax = 127;
    }
    else if (kind == 1)
    {
        qmin = zp;
        qmax = 127;
    }
    else
    {
        qmin = randI8();
        qmax = randI8();
    }
}

struct SubParams
{
    int8_t za, zb;
    int32_t left, ma, sa, mb, sb;
    tinymind::Requantizer<int32_t, int8_t> rq;
};

static SubParams calibrated()
{
    SubParams p;
    const float sa = randScale();
    const float sb = randScale();
    const float so = randScale();
    p.za = randI8();
    p.zb = randI8();
    const tinymind::QAddParams q = tinymind::buildQAddParams(sa, sb, so);
    p.left = q.left_shift;
    p.ma = q.input_a_multiplier;
    p.sa = q.input_a_shift;
    p.mb = q.input_b_multiplier;
    p.sb = q.input_b_shift;
    p.rq.multiplier = q.output_multiplier;
    p.rq.shift = q.output_shift;
    p.rq.zero_point = randI8();
    randRange(p.rq.zero_point, p.rq.qmin, p.rq.qmax);
    return p;
}

// As add_sweep's direct cases: each rescaled input below 2^30.
static SubParams direct()
{
    SubParams p;
    p.za = randI8();
    p.zb = randI8();
    p.left = range(0, 21);
    p.ma = randMultiplier();
    p.sa = range(-1, 10);
    p.mb = randMultiplier();
    p.sb = range(-1, 10);
    p.rq.multiplier = randMultiplier();
    const int32_t minShift = (p.sa < p.sb) ? p.sa : p.sb;
    int32_t out = p.left - minShift + range(-2, 2);
    if (out < -3)
    {
        out = -3;
    }
    p.rq.shift = (out > 31) ? 31 : out;
    p.rq.zero_point = randI8();
    randRange(p.rq.zero_point, p.rq.qmin, p.rq.qmax);
    return p;
}

template<typename Layer>
static Layer subLayer(const SubParams& p)
{
    Layer l;
    l.input_a_zero_point = p.za;
    l.input_b_zero_point = p.zb;
    l.left_shift = p.left;
    l.input_a_multiplier = p.ma;
    l.input_a_shift = p.sa;
    l.input_b_multiplier = p.mb;
    l.input_b_shift = p.sb;
    l.output_requantizer = p.rq;
    return l;
}

static void printSub(const char* kind, const int k, const SubParams& p, const uint32_t h)
{
    std::printf("%s %d zp=%d,%d ls=%d a=%d,%d b=%d,%d rq=%d,%d,%d,%d,%d hash=0x%08X\n", kind, k, p.za, p.zb,
                p.left, p.ma, p.sa, p.mb, p.sb, p.rq.multiplier, p.rq.shift, p.rq.zero_point, p.rq.qmin,
                p.rq.qmax, h);
}

template<std::size_t N>
static void fill(int8_t (&x)[N])
{
    for (std::size_t i = 0; i < N; ++i)
    {
        x[i] = randI8();
    }
}

template<std::size_t N>
static void subDirect(const int k)
{
    const SubParams p = direct();
    const tinymind::QSub<int8_t, int8_t, int8_t, N> sub = subLayer<tinymind::QSub<int8_t, int8_t, int8_t, N> >(p);
    int8_t a[N], b[N], y[N];
    fill(a);
    fill(b);
    sub.forward(a, b, y);
    std::printf("n=%zu ", N);
    printSub("sub_direct", k, p, fnv(kFnv, y, N));
}

template<std::size_t N, std::size_t NB, bool Reversed>
static void subBroadcast(const int k)
{
    typedef tinymind::QSubBroadcast<int8_t, int8_t, int8_t, N, NB, Reversed> Layer;
    const SubParams p = calibrated();
    const Layer sub = subLayer<Layer>(p);
    int8_t a[N], b[NB], y[N];
    fill(a);
    fill(b);
    sub.forward(a, b, y);
    std::printf("n=%zu nb=%zu reversed=%d ", N, NB, Reversed ? 1 : 0);
    printSub("sub_broadcast", k, p, fnv(kFnv, y, N));
}

template<std::size_t N, std::size_t NB, bool Maximum>
static void minMax(const int k)
{
    const tinymind::QMinMaxBroadcast<int8_t, N, NB, Maximum> layer = {};
    int8_t a[N], b[NB], y[N];
    fill(a);
    fill(b);
    layer.forward(a, b, y);
    std::printf("minmax %d n=%zu nb=%zu max=%d hash=0x%08X\n", k, N, NB, Maximum ? 1 : 0, fnv(kFnv, y, N));
}

template<std::size_t O, std::size_t R, std::size_t I>
static void reductions(const int k)
{
    int8_t x[O * R * I];
    // Half the cases from -2..2, so equal maxima are common.
    const bool narrow = (k % 2) == 1;
    for (std::size_t j = 0; j < O * R * I; ++j)
    {
        x[j] = narrow ? static_cast<int8_t>(range(-2, 2)) : randI8();
    }
    const tinymind::QReduceMax<int8_t, O, R, I> reduce = {};
    const tinymind::QArgMax<int8_t, int8_t, O, R, I> arg = {};
    int8_t m[O * I], idx[O * I];
    reduce.forward(x, m);
    arg.forward(x, idx);
    std::printf("reduce %d shape=%zux%zux%zu narrow=%d max=0x%08X argmax=0x%08X\n", k, O, R, I, narrow ? 1 : 0,
                fnv(kFnv, m, O * I), fnv(kFnv, idx, O * I));
}

template<std::size_t N, std::size_t NB>
static void prelu(const int k)
{
    typedef tinymind::QPRelu<int8_t, int8_t, N, NB> Layer;
    Layer l;
    l.input_zero_point = randI8();
    l.alpha_zero_point = randI8();
    const int8_t zo = randI8();
    int8_t qmin = 0, qmax = 0;
    randRange(zo, qmin, qmax);
    // |x| < 2^8: a positive shift of -1..1 spreads x; |x * slope| < 2^16: a
    // negative shift of 6..9 spreads that.
    l.positive.multiplier = randMultiplier();
    l.positive.shift = range(-1, 1);
    l.positive.zero_point = zo;
    l.positive.qmin = qmin;
    l.positive.qmax = qmax;
    l.negative.multiplier = randMultiplier();
    l.negative.shift = range(6, 9);
    l.negative.zero_point = zo;
    l.negative.qmin = qmin;
    l.negative.qmax = qmax;
    int8_t x[N], alpha[NB], y[N];
    fill(x);
    fill(alpha);
    l.forward(x, alpha, y);
    std::printf("prelu %d n=%zu nb=%zu zp=%d,%d pos=%d,%d neg=%d,%d out=%d,%d,%d hash=0x%08X\n", k, N, NB,
                l.input_zero_point, l.alpha_zero_point, l.positive.multiplier, l.positive.shift,
                l.negative.multiplier, l.negative.shift, zo, qmin, qmax, fnv(kFnv, y, N));
}

template<std::size_t H, std::size_t W, std::size_t C, std::size_t PT, std::size_t PB, std::size_t PL,
         std::size_t PR, std::size_t PCF, std::size_t PCB>
static void pad(const int k)
{
    typedef tinymind::QPad2D<int8_t, H, W, C, PT, PB, PL, PR, PCF, PCB> Layer;
    Layer l;
    l.pad_value = randI8();
    int8_t x[H * W * C], y[Layer::OutputSize];
    fill(x);
    l.forward(x, y);
    std::printf("pad %d in=%zux%zux%zu pads=%zu,%zu,%zu,%zu,%zu,%zu value=%d hash=0x%08X\n", k, H, W, C, PT, PB,
                PL, PR, PCF, PCB, l.pad_value, fnv(kFnv, y, Layer::OutputSize));
}

int main()
{
    for (int k = 0; k < 24; ++k)
    {
        const SubParams p = calibrated();
        const tinymind::QSub<int8_t, int8_t, int8_t, 256> sub =
            subLayer<tinymind::QSub<int8_t, int8_t, int8_t, 256> >(p);
        uint32_t h = kFnv;
        int8_t a[256], b[256], y[256];
        for (int j = 0; j < 256; ++j)
        {
            b[j] = static_cast<int8_t>(j - 128);
        }
        for (int i = 0; i < 256; ++i)
        {
            for (int j = 0; j < 256; ++j)
            {
                a[j] = static_cast<int8_t>(i - 128);
            }
            sub.forward(a, b, y);
            h = fnv(h, y, 256);
        }
        printSub("sub_calibrated", k, p, h);
    }
    for (int k = 0; k < 16; ++k)
    {
        subDirect<256>(k);
        subDirect<37>(k);
    }
    for (int k = 0; k < 4; ++k)
    {
        subBroadcast<12, 1, false>(k);
        subBroadcast<12, 1, true>(k);
        subBroadcast<24, 4, false>(k);
        subBroadcast<24, 4, true>(k);
        subBroadcast<300, 3, true>(k);
        subBroadcast<30, 30, false>(k);
    }
    for (int k = 0; k < 3; ++k)
    {
        minMax<16, 16, true>(k);
        minMax<16, 1, false>(k);
        minMax<30, 5, true>(k);
        minMax<30, 5, false>(k);
        minMax<300, 3, true>(k);
    }
    for (int k = 0; k < 4; ++k)
    {
        reductions<1, 9, 4>(k);
        reductions<6, 5, 1>(k);
        reductions<2, 3, 7>(k);
        reductions<1, 1, 3>(k);
        reductions<3, 40, 2>(k);
    }
    for (int k = 0; k < 4; ++k)
    {
        prelu<24, 4>(k);
        prelu<24, 1>(k);
        prelu<24, 24>(k);
        prelu<300, 3>(k);
    }
    for (int k = 0; k < 3; ++k)
    {
        pad<2, 3, 4, 0, 0, 0, 0, 2, 3>(k);
        pad<3, 2, 2, 1, 0, 0, 2, 1, 0>(k);
        pad<1, 1, 3, 0, 1, 1, 0, 0, 4>(k);
        pad<2, 2, 1, 1, 1, 1, 1, 0, 0>(k);
    }
    return 0;
}
