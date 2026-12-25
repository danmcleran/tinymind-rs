/*
 * Fuzz harness for tinymind (C++)'s 16x8 paths (int16 activations, int8
 * weights), its int8 and int16 softmaxes and its TFLite sequence layers,
 * written for tinymind-rs's differential fuzzer in tinymind (C++)'s harness
 * style: scripts/fuzz-diff.sh builds it with diff_main.cpp, and
 * ci/fuzz-diff/src/int16x8.rs runs the same bytes through
 * tinymind::int16x8, tinymind::int8::QSoftmax, QLstmSequence and QSvdf.
 * Every output goes to tinymind_fuzz::emit, and the two digests must be
 * equal.
 *
 * Shapes are template parameters on both sides, so the harness holds a fixed
 * table of configurations (kConfigs below; int16x8.rs lists the same ones in
 * the same order) and the first input byte picks one:
 *
 *   rq64, rq32   lists of Requantizer<int64_t, int16_t> and
 *                Requantizer<int32_t, int16_t> applications
 *   dense, conv, depthwise (int64 accumulators): windows below, at and above
 *                the 255 terms the kernels sum in int32, 2x2 blocks (zero
 *                point 0, filter and pixel pairs with odd ones left over),
 *                windows wholly in the padding; per-channel dense layers are
 *                1x1 QConv2DPerChannel, as the C++ code generator writes them
 *   max, average and global average pools, padded and unpadded
 *   the int32-accumulator layers (int16x8::acc32 in Rust)
 *   QAdd on 257, 15 and 24 elements
 *   qApplyLUT16 on a table from the input; qSigmoidInt16 / qTanhInt16
 *   QSoftmaxInt16 (TFLite's and TFLite Micro's tables), QSoftmaxFixedPoint1D
 *   QLSTMSequence: forward() over three frames, then step() over 1 to 8
 *   frames from the reset state or one from the input
 *   QSVDF with int16 and int8 state over 1 to 8 frames
 *
 * Inputs stay inside the C++ contract by decoding (the Rust half reruns the
 * same bytes outside it, where only a panic fails):
 *
 *   - A requantizer is 12 bytes: multiplier (4), shift byte, zero point (2),
 *     range byte, low (2), high (2). Range byte bit 2 set: the multiplier as
 *     read; clear: 2^30 plus its top 30 bits. Range % 4: 0 the full int16
 *     range, 1 zero point to 32767, else low and high as read. The int64
 *     requantizer is defined for any multiplier, shift and accumulator (it
 *     clamps them), so its shift is the byte as an int8; the int32 one's is
 *     (byte & 0x7F) % 63 - 31, the range its shifts are defined on.
 *   - int64 biases: 8 bytes and a shift byte, the value shifted right by
 *     byte % 64 and clamped to +-2^62 (bias plus any window's sum stays
 *     inside int64). int32 biases: 4 bytes and a shift byte (% 32), clamped
 *     to +-2^29, and the int32 layers' inputs and zero point shifted right
 *     by inputShift(taps) bits, so that no ordering of the int32 sum (bias,
 *     zero point times the weights, products) overflows.
 *   - QAdd: left shift % 16, with both zero points 0 at 15 (TFLite's int16
 *     ADD), so (q - zp) << left_shift stays within 2^30; input shifts 0 to
 *     31 (scaled inputs no larger than shifted ones, so their sum fits).
 *   - Sigmoid and tanh: multiplier an int16 other than -32768, shift 0 to 30
 *     (x * multiplier plus the rounding term fits int32).
 *   - int16 softmax: multiplier >= 0 (differences rescale to <= 0, inside the
 *     exp table), shift -31 to 31. int8 softmax: multiplier >= 0, left shift
 *     0 to 23 (255 << 23 fits int32), diff_min <= 0.
 *   - LSTM: biases +-2^30; gate, cell and output shifts -31 to 31 with the
 *     output's 0 to 31 (o * tanh(c) rescaled plus the zero point fits);
 *     the cell's tanh rescale as the sigmoid's.
 *   - SVDF: state zero point an int8 (int8 state) or int16, so a product of
 *     the time step fits int32, and the output shift is any from -31 to 31
 *     (defined since tinymind (C++) #404). An output that depends on a value
 *     QSVDF wraps and the Rust layer holds is left out (leaveOutHeld).
 *
 * Reads past the end return 0, so a short input gives zero tensors.
 *
 * Copyright (c) 2026 Dan McLeran. MIT (see LICENSE).
 */
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "fuzz_check.hpp"
#include "qactivations.hpp"
#include "qadd.hpp"
#include "qaffine.hpp"
#include "qconv2d.hpp"
#include "qdense.hpp"
#include "qdepthwiseconv2d.hpp"
#include "qlstmsequence.hpp"
#include "qpool2d.hpp"
#include "qsoftmax_fixedpoint.hpp"
#include "qsvdf.hpp"

namespace {

typedef tinymind::Requantizer<int64_t, int16_t> Rq64;
typedef tinymind::Requantizer<int32_t, int16_t> Rq32;

struct ByteReader
{
    const uint8_t* p;
    std::size_t n;
    std::size_t i;

    ByteReader(const uint8_t* data, std::size_t size) : p(data), n(size), i(0)
    {
    }

    uint8_t u8()
    {
        return (i < n) ? p[i++] : static_cast<uint8_t>(0);
    }

    int8_t i8()
    {
        return static_cast<int8_t>(u8());
    }

    uint16_t u16()
    {
        // One read per statement: the order of reads in one expression is
        // unspecified.
        const uint16_t b0 = u8();
        const uint16_t b1 = u8();
        return static_cast<uint16_t>(b0 | (b1 << 8));
    }

    int16_t i16()
    {
        return static_cast<int16_t>(u16());
    }

    uint32_t u32()
    {
        const uint32_t b0 = u8();
        const uint32_t b1 = u8();
        const uint32_t b2 = u8();
        const uint32_t b3 = u8();
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    uint64_t u64()
    {
        const uint64_t lo = u32();
        const uint64_t hi = u32();
        return lo | (hi << 32);
    }

    void i8s(int8_t* dst, std::size_t count)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            dst[k] = i8();
        }
    }

    void i16s(int16_t* dst, std::size_t count)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            dst[k] = i16();
        }
    }
};

void emitU32(uint32_t v)
{
    // Byte by byte, so the digest does not depend on the host's byte order.
    const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 24)};
    tinymind_fuzz::emit(b, 4);
}

void emit16(const int16_t* v, std::size_t count)
{
    emitU32(static_cast<uint32_t>(count));
    for (std::size_t k = 0; k < count; ++k)
    {
        const uint16_t u = static_cast<uint16_t>(v[k]);
        const uint8_t b[2] = {static_cast<uint8_t>(u), static_cast<uint8_t>(u >> 8)};
        tinymind_fuzz::emit(b, 2);
    }
}

void emit8(const int8_t* v, std::size_t count)
{
    emitU32(static_cast<uint32_t>(count));
    tinymind_fuzz::emit(v, count);
}

// The (multiplier, shift) pair the int8 layers' fuzzing uses: shift byte bit
// 7 set takes the multiplier as read, clear 2^30 plus its top 30 bits; the
// shift is (byte & 0x7F) % 63 - 31.
int32_t pairMultiplier(uint32_t m, uint8_t s)
{
    return ((s & 0x80u) != 0u) ? static_cast<int32_t>(m) : static_cast<int32_t>(0x40000000u | (m >> 2));
}

int32_t pairShift(uint8_t s)
{
    return static_cast<int32_t>((s & 0x7Fu) % 63u) - 31;
}

template<typename Rq>
Rq readRq(ByteReader& br)
{
    const uint32_t m = br.u32();
    const uint8_t s = br.u8();
    const int16_t zp = br.i16();
    const uint8_t range = br.u8();
    const int16_t lo = br.i16();
    const int16_t hi = br.i16();
    Rq rq;
    rq.multiplier = ((range & 4u) != 0u) ? static_cast<int32_t>(m) : static_cast<int32_t>(0x40000000u | (m >> 2));
    rq.shift = (sizeof(typename Rq::SrcAccumType) == 8) ? static_cast<int32_t>(static_cast<int8_t>(s)) : pairShift(s);
    rq.zero_point = zp;
    switch (range % 4u)
    {
    case 0: rq.qmin = -32768; rq.qmax = 32767; break;
    case 1: rq.qmin = zp; rq.qmax = 32767; break;
    default: rq.qmin = lo; rq.qmax = hi; break;
    }
    return rq;
}

constexpr int64_t kBias64Limit = static_cast<int64_t>(1) << 62;
constexpr int32_t kBias32Limit = static_cast<int32_t>(1) << 29;

int64_t readBias64(ByteReader& br)
{
    const uint64_t raw = br.u64();
    const uint8_t s = br.u8();
    const int64_t v = static_cast<int64_t>(raw) >> (s % 64u);
    return (v > kBias64Limit) ? kBias64Limit : ((v < -kBias64Limit) ? -kBias64Limit : v);
}

int32_t readBias32(ByteReader& br)
{
    const uint32_t raw = br.u32();
    const uint8_t s = br.u8();
    const int32_t v = static_cast<int32_t>(raw) >> (s % 32u);
    return (v > kBias32Limit) ? kBias32Limit : ((v < -kBias32Limit) ? -kBias32Limit : v);
}

// Bits the int32-accumulator layers' inputs and zero point lose, so that a
// window of `taps` products of |x - zp| <= 2^(16 - s) and |w| <= 128 sums to
// at most 2^29.
constexpr int32_t inputShift(std::size_t taps)
{
    int32_t s = 0;
    while ((static_cast<uint64_t>(taps) << (22 - s)) > (static_cast<uint64_t>(1) << 29))
    {
        ++s;
    }
    return s;
}

// ---- requantizers ----

void rq64Ops(ByteReader& br)
{
    const std::size_t n = br.u8() % 32u + 1u;
    emitU32(static_cast<uint32_t>(n));
    for (std::size_t k = 0; k < n; ++k)
    {
        const Rq64 rq = readRq<Rq64>(br);
        const uint64_t raw = br.u64();
        const uint8_t s = br.u8();
        const int16_t y = rq.apply(static_cast<int64_t>(raw) >> (s % 64u));
        emit16(&y, 1);
    }
}

void rq32Ops(ByteReader& br)
{
    const std::size_t n = br.u8() % 32u + 1u;
    emitU32(static_cast<uint32_t>(n));
    for (std::size_t k = 0; k < n; ++k)
    {
        const Rq32 rq = readRq<Rq32>(br);
        const uint32_t raw = br.u32();
        const uint8_t s = br.u8();
        const int16_t y = rq.apply(static_cast<int32_t>(raw) >> (s % 32u));
        emit16(&y, 1);
    }
}

// ---- layers with weights ----

template<typename Acc>
Acc readBias(ByteReader& br);

template<>
int64_t readBias<int64_t>(ByteReader& br)
{
    return readBias64(br);
}

template<>
int32_t readBias<int32_t>(ByteReader& br)
{
    return readBias32(br);
}

// QDense, QConv2D[PerChannel] (also 1x1 per-channel dense), QDepthwiseConv2D
// with Acc accumulators (int64 or int32).
template<typename Layer, typename Acc, std::size_t In, std::size_t Weights, std::size_t Out, std::size_t Filters,
         bool PerChannel, std::size_t Taps>
void weighted(ByteReader& br)
{
    typedef typename std::conditional<sizeof(Acc) == 8, Rq64, Rq32>::type Rq;
    constexpr int32_t s = (sizeof(Acc) == 8) ? 0 : inputShift(Taps);
    const bool useBiases = (br.u8() & 1u) != 0u;
    const int16_t zp = static_cast<int16_t>(br.i16() >> s);
    Rq rqs[PerChannel ? Filters : 1];
    for (Rq& rq : rqs)
    {
        rq = readRq<Rq>(br);
    }
    Acc biases[Filters];
    for (Acc& b : biases)
    {
        b = readBias<Acc>(br);
    }
    int8_t weights[Weights];
    br.i8s(weights, Weights);
    int16_t input[In];
    for (int16_t& x : input)
    {
        x = static_cast<int16_t>(br.i16() >> s);
    }
    int16_t output[Out];
    std::memset(output, 0, sizeof(output));

    Layer layer;
    layer.weights = weights;
    layer.biases = useBiases ? biases : nullptr;
    layer.input_zero_point = zp;
    if constexpr (PerChannel)
    {
        layer.requantizers = rqs;
    }
    else
    {
        layer.requantizer = rqs[0];
    }
    layer.forward(input, output);
    emit16(output, Out);
}

template<typename Layer>
void maxPool(ByteReader& br)
{
    int16_t input[Layer::InputSize];
    br.i16s(input, Layer::InputSize);
    int16_t output[Layer::OutputSize];
    std::memset(output, 0, sizeof(output));
    Layer layer;
    layer.forward(input, output);
    emit16(output, Layer::OutputSize);
}

template<typename Layer, std::size_t In, std::size_t Out>
void avgPool(ByteReader& br)
{
    Layer layer;
    layer.qmin = br.i16();
    layer.qmax = br.i16();
    int16_t input[In];
    br.i16s(input, In);
    int16_t output[Out];
    std::memset(output, 0, sizeof(output));
    layer.forward(input, output);
    emit16(output, Out);
}

// ---- QAdd ----

template<std::size_t N>
void add(ByteReader& br)
{
    tinymind::QAdd<int16_t, int16_t, int16_t, N> layer;
    int16_t zpA = br.i16();
    int16_t zpB = br.i16();
    const int32_t leftShift = static_cast<int32_t>(br.u8() % 16u);
    if (leftShift == 15)
    {
        zpA = 0;
        zpB = 0;
    }
    const uint32_t ma = br.u32();
    const uint8_t sa = br.u8();
    const uint32_t mb = br.u32();
    const uint8_t sb = br.u8();
    layer.input_a_zero_point = zpA;
    layer.input_b_zero_point = zpB;
    layer.left_shift = leftShift;
    layer.input_a_multiplier = pairMultiplier(ma, sa);
    layer.input_a_shift = static_cast<int32_t>((sa & 0x7Fu) % 32u);
    layer.input_b_multiplier = pairMultiplier(mb, sb);
    layer.input_b_shift = static_cast<int32_t>((sb & 0x7Fu) % 32u);
    layer.output_requantizer = readRq<Rq32>(br);
    (void)br.u8(); // Rust only: forward, forward_in_place or forward_in_place_b
    int16_t a[N];
    int16_t b[N];
    br.i16s(a, N);
    br.i16s(b, N);
    int16_t out[N];
    layer.forward(a, b, out);
    emit16(out, N);
}

// ---- activations ----

void lut(ByteReader& br)
{
    int16_t table[tinymind::kQActivationLUT16Size];
    br.i16s(table, tinymind::kQActivationLUT16Size);
    const std::size_t n = br.u8() % 64u + 1u;
    emitU32(static_cast<uint32_t>(n));
    for (std::size_t k = 0; k < n; ++k)
    {
        const int16_t y = tinymind::qApplyLUT16(br.i16(), table);
        emit16(&y, 1);
    }
}

void activations(ByteReader& br)
{
    const std::size_t n = br.u8() % 64u + 1u;
    emitU32(static_cast<uint32_t>(n));
    for (std::size_t k = 0; k < n; ++k)
    {
        const uint8_t kind = br.u8();
        const int16_t x = br.i16();
        const uint32_t m = br.u32();
        const uint8_t s = br.u8();
        int32_t multiplier = static_cast<int32_t>(static_cast<int16_t>(m & 0xFFFFu));
        multiplier = (multiplier == -32768) ? -32767 : multiplier;
        const int32_t shift = static_cast<int32_t>(s % 31u);
        const int16_t y = ((kind & 1u) != 0u) ? tinymind::qTanhInt16(x, multiplier, shift)
                                              : tinymind::qSigmoidInt16(x, multiplier, shift);
        emit16(&y, 1);
    }
}

template<std::size_t N>
void softmax16(ByteReader& br)
{
    const int32_t multiplier = static_cast<int32_t>(br.u32() & 0x7FFFFFFFu);
    const int32_t shift = pairShift(br.u8());
    const bool micro = (br.u8() & 1u) != 0u;
    int16_t x[N];
    br.i16s(x, N);
    int16_t y[N];
    if (micro)
    {
        tinymind::QSoftmaxInt16<1, N, tinymind::QSoftmaxInt16MicroTables> softmax;
        softmax.input_multiplier = multiplier;
        softmax.input_shift = shift;
        softmax.forward(x, y);
    }
    else
    {
        tinymind::QSoftmaxInt16<1, N> softmax;
        softmax.input_multiplier = multiplier;
        softmax.input_shift = shift;
        softmax.forward(x, y);
    }
    emit16(y, N);
}

template<std::size_t N>
void softmax8(ByteReader& br)
{
    tinymind::QSoftmaxFixedPoint1D<1, N> softmax;
    softmax.input_multiplier = static_cast<int32_t>(br.u32() & 0x7FFFFFFFu);
    softmax.input_left_shift = static_cast<int32_t>(br.u8() % 24u);
    const uint32_t dm = br.u32();
    softmax.diff_min = ((dm & 0x80000000u) != 0u) ? -static_cast<int32_t>(dm & 0x7FFFFFFFu)
                                                  : -static_cast<int32_t>(dm & 0x1FFu);
    int8_t x[N];
    br.i8s(x, N);
    int8_t y[N];
    softmax.forward(x, y);
    emit8(y, N);
}

// ---- sequences ----

constexpr std::size_t kMaxFrames = 8;

template<std::size_t I, std::size_t H>
void lstm(ByteReader& br)
{
    typedef tinymind::QLSTMSequence<int8_t, I, H, 3> Layer;
    static int8_t wx[4 * H * I];
    static int8_t wh[4 * H * H];
    static int32_t b[4 * H];
    br.i8s(wx, 4 * H * I);
    br.i8s(wh, 4 * H * H);
    for (int32_t& v : b)
    {
        const int32_t raw = static_cast<int32_t>(br.u32());
        const int32_t limit = static_cast<int32_t>(1) << 30;
        v = (raw > limit) ? limit : ((raw < -limit) ? -limit : raw);
    }
    Layer layer;
    layer.input_weights = wx;
    layer.recurrent_weights = wh;
    layer.biases = b;
    layer.input_zero_point = br.i8();
    layer.hidden_zero_point = br.i8();
    for (int g = 0; g < 4; ++g)
    {
        const uint32_t m = br.u32();
        const uint8_t s = br.u8();
        const uint32_t rm = br.u32();
        const uint8_t rs = br.u8();
        layer.input_multiplier[g] = pairMultiplier(m, s);
        layer.input_shift[g] = pairShift(s);
        layer.recurrent_multiplier[g] = pairMultiplier(rm, rs);
        layer.recurrent_shift[g] = pairShift(rs);
    }
    {
        const uint32_t m = br.u32();
        const uint8_t s = br.u8();
        layer.forget_cell_multiplier = pairMultiplier(m, s);
        layer.forget_cell_shift = pairShift(s);
    }
    {
        const uint32_t m = br.u32();
        const uint8_t s = br.u8();
        layer.input_cell_multiplier = pairMultiplier(m, s);
        layer.input_cell_shift = pairShift(s);
    }
    {
        const uint32_t m = br.u32();
        const uint8_t s = br.u8();
        const int32_t mt = static_cast<int32_t>(static_cast<int16_t>(m & 0xFFFFu));
        layer.cell_tanh_multiplier = (mt == -32768) ? -32767 : mt;
        layer.cell_tanh_shift = static_cast<int32_t>(s % 31u);
    }
    {
        const uint32_t m = br.u32();
        const uint8_t s = br.u8();
        layer.output_multiplier = pairMultiplier(m, s);
        layer.output_shift = static_cast<int32_t>((s & 0x7Fu) % 32u);
    }
    layer.cell_clip = static_cast<int32_t>(br.u32());
    const bool fromInput = (br.u8() & 1u) != 0u;
    const std::size_t frames = br.u8() % kMaxFrames + 1u;
    int8_t hidden[H];
    int16_t cell[H];
    br.i8s(hidden, H);
    br.i16s(cell, H);
    int8_t x[kMaxFrames * I];
    std::memset(x, 0, sizeof(x));
    br.i8s(x, frames * I);

    int8_t out[3 * H];
    layer.forward(x, out);
    emit8(out, 3 * H);

    if (!fromInput)
    {
        layer.reset(hidden, cell);
    }
    for (std::size_t t = 0; t < frames; ++t)
    {
        layer.step(x + t * I, hidden, cell);
        emit8(hidden, H);
        emit16(cell, H);
    }
}

// Where a unit's new history entry (state zero point plus value) does not fit
// the state's type, or its exact sum does not fit int32, the two sides differ
// on purpose: QSVDF wraps, as TFLite Micro does, and the Rust layer holds the
// value at the end of the range. After such a frame the unit's output is set
// to 0 and the entry to the held value, so that both sides go on from the same
// history.
template<typename S, std::size_t I, std::size_t U, std::size_t R, std::size_t M, typename Layer>
void leaveOutHeld(const Layer& layer, const int8_t* x, S* state, int8_t* y)
{
    const int64_t low = (sizeof(S) == 2) ? -32768 : -128;
    const int64_t high = -low - 1;
    for (std::size_t u = 0; u < U; ++u)
    {
        bool fits = true;
        int64_t sum = layer.biases[u];
        for (std::size_t f = u * R; f < (u + 1) * R; ++f)
        {
            int32_t acc = 0;
            for (std::size_t j = 0; j < I; ++j)
            {
                acc += static_cast<int32_t>(layer.feature_weights[f * I + j]) *
                       (static_cast<int32_t>(x[j]) - layer.input_zero_point);
            }
            int64_t v = tinymind::multiplyByQuantizedMultiplier(acc, layer.feature_multiplier, layer.feature_shift);
            v = ((v < low) ? low : ((v > high) ? high : v)) + layer.state_zero_point;
            if (v < low || v > high)
            {
                fits = false;
                state[f * M + M - 1] = static_cast<S>((v < low) ? low : high);
            }
            for (std::size_t k = f * M; k < (f + 1) * M; ++k)
            {
                sum += static_cast<int64_t>(layer.time_weights[k]) *
                       (static_cast<int64_t>(state[k]) - layer.state_zero_point);
            }
        }
        if (!fits || sum < INT32_MIN || sum > INT32_MAX)
        {
            y[u] = 0;
        }
    }
}

template<typename S, std::size_t I, std::size_t U, std::size_t R, std::size_t M>
void svdf(ByteReader& br)
{
    typedef tinymind::QSVDF<int8_t, S, I, U, R, M> Layer;
    constexpr bool wide = sizeof(S) == 2;
    constexpr std::size_t F = U * R;
    static int8_t wf[F * I];
    static S wt[F * M];
    static int32_t b[U];
    br.i8s(wf, F * I);
    for (S& w : wt)
    {
        w = wide ? static_cast<S>(br.i16()) : static_cast<S>(br.i8());
    }
    for (int32_t& v : b)
    {
        v = static_cast<int32_t>(br.u32());
    }
    Layer layer;
    layer.feature_weights = wf;
    layer.time_weights = wt;
    layer.biases = b;
    layer.input_zero_point = br.i8();
    {
        const uint32_t raw = br.u32();
        // An int16 state has no zero point; QSVDF would use the field.
        layer.state_zero_point = wide ? 0 : static_cast<int32_t>(static_cast<int8_t>(raw));
    }
    layer.output_zero_point = br.i8();
    {
        const uint32_t m = br.u32();
        const uint8_t s = br.u8();
        layer.feature_multiplier = pairMultiplier(m, s);
        layer.feature_shift = pairShift(s);
    }
    {
        const uint32_t m = br.u32();
        const uint8_t s = br.u8();
        layer.output_multiplier = pairMultiplier(m, s);
        layer.output_shift = pairShift(s);
    }
    const bool fromInput = (br.u8() & 1u) != 0u;
    const std::size_t frames = br.u8() % kMaxFrames + 1u;
    S state[F * M];
    for (S& v : state)
    {
        v = wide ? static_cast<S>(br.i16()) : static_cast<S>(br.i8());
    }
    if (!fromInput)
    {
        layer.reset(state);
    }
    for (std::size_t t = 0; t < frames; ++t)
    {
        int8_t x[I];
        br.i8s(x, I);
        int8_t y[U];
        layer.forward(x, state, y);
        leaveOutHeld<S, I, U, R, M>(layer, x, state, y);
        emit8(y, U);
        int16_t wideState[F * M];
        for (std::size_t k = 0; k < F * M; ++k)
        {
            wideState[k] = static_cast<int16_t>(state[k]);
        }
        emit16(wideState, F * M);
    }
}

typedef void (*Config)(ByteReader&);

constexpr std::size_t out(std::size_t n, std::size_t pad, std::size_t extent, std::size_t stride)
{
    return (n + pad - extent) / stride + 1;
}

#define CONV_T(A, PC, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR) \
    tinymind::QConv2D##PC<int16_t, int8_t, A, int16_t, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR>
#define CONV_OUT(H, W, KH, KW, SH, SW, F, PT, PB, PL, PR) (out(H, PT + PB, KH, SH) * out(W, PL + PR, KW, SW) * F)
#define CONV(A, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR)                                                        \
    &weighted<CONV_T(A, , H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR), A, H * W * C, F * KH * KW * C,              \
              CONV_OUT(H, W, KH, KW, SH, SW, F, PT, PB, PL, PR), F, false, KH * KW * C>
#define CONV_PC(A, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR)                                                     \
    &weighted<CONV_T(A, PerChannel, H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR), A, H * W * C, F * KH * KW * C,    \
              CONV_OUT(H, W, KH, KW, SH, SW, F, PT, PB, PL, PR), F, true, KH * KW * C>
#define DENSE(A, IN, OUT) \
    &weighted<tinymind::QDense<int16_t, int8_t, A, int16_t, IN, OUT>, A, IN, IN * OUT, OUT, OUT, false, IN>
#define DENSE_PC(A, IN, OUT)                                                                                       \
    &weighted<tinymind::QConv2DPerChannel<int16_t, int8_t, A, int16_t, 1, 1, IN, 1, 1, 1, 1, OUT>, A, IN, IN * OUT, \
              OUT, OUT, true, IN>
#define DEPTHWISE(A, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR)                                                         \
    &weighted<tinymind::QDepthwiseConv2D<int16_t, int8_t, A, int16_t, H, W, C, KH, KW, SH, SW, PT, PB, PL, PR>, A, \
              H * W * C, C * KH * KW, CONV_OUT(H, W, KH, KW, SH, SW, C, PT, PB, PL, PR), C, true, KH * KW>
#define MAX_POOL(H, W, C, PH, PW, SH, SW, PT, PB, PL, PR) \
    &maxPool<tinymind::QMaxPool2D<int16_t, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR>>
#define AVG_POOL(H, W, C, PH, PW, SH, SW, PT, PB, PL, PR)                                                        \
    &avgPool<tinymind::QAvgPool2D<int16_t, int32_t, H, W, C, PH, PW, SH, SW, PT, PB, PL, PR>, H * W * C,         \
             CONV_OUT(H, W, PH, PW, SH, SW, C, PT, PB, PL, PR)>
#define GLOBAL_AVG_POOL(H, W, C) &avgPool<tinymind::QGlobalAvgPool2D<int16_t, int32_t, H, W, C>, H * W * C, C>

// The same list, in the same order, as CONFIGS in ci/fuzz-diff/src/int16x8.rs.
const Config kConfigs[] = {
    &rq64Ops,
    &rq32Ops,
    //                IN OUT
    DENSE(int64_t,     1,  1),
    DENSE(int64_t,     7,  5),
    DENSE(int64_t,    64, 10),
    DENSE(int64_t,   300,  3), // above 255 terms
    DENSE_PC(int64_t,  1,  1),
    DENSE_PC(int64_t, 16, 10),
    DENSE_PC(int64_t, 33,  5),
    //                 H   W   C  KH  KW SH SW  F PT PB PL PR
    CONV(int64_t,      5,  6,  3,  3,  3, 1, 1, 4, 1, 1, 1, 1),
    CONV_PC(int64_t,   5,  6,  3,  3,  3, 1, 1, 4, 1, 1, 1, 1),
    CONV(int64_t,      7,  7,  1,  3,  2, 2, 1, 3, 2, 0, 1, 1),
    CONV_PC(int64_t,   7,  7,  1,  3,  2, 2, 1, 3, 2, 0, 1, 1),
    CONV(int64_t,      4,  4,  9,  1,  1, 1, 1, 5, 0, 0, 0, 0), // pointwise
    CONV_PC(int64_t,   4,  4,  9,  1,  1, 1, 1, 5, 0, 0, 0, 0),
    CONV(int64_t,      6,  5,  2,  2,  3, 2, 2, 6, 0, 1, 2, 0),
    CONV_PC(int64_t,   6,  5,  2,  2,  3, 2, 2, 6, 0, 1, 2, 0),
    CONV(int64_t,      7,  7,  2,  3,  3, 1, 1, 3, 0, 0, 0, 0), // odd pixels and filters
    CONV_PC(int64_t,   7,  7,  2,  3,  3, 1, 1, 3, 0, 0, 0, 0),
    CONV(int64_t,      2,  2,  1,  2,  2, 1, 1, 2, 2, 2, 2, 2), // windows wholly in the padding
    CONV_PC(int64_t,   2,  2,  1,  2,  2, 1, 1, 2, 2, 2, 2, 2),
    CONV_PC(int64_t,   5, 17,  3,  5, 17, 1, 1, 3, 0, 0, 0, 0), // 255 taps
    CONV_PC(int64_t,   4,  4, 16,  4,  4, 1, 1, 2, 0, 0, 0, 0), // 256 taps
    CONV(int64_t,      9,  9,  4,  9,  9, 1, 1, 2, 0, 0, 0, 0), // 324 taps
    //                  H   W  C  KH  KW SH SW PT PB PL PR
    DEPTHWISE(int64_t,  6,  5, 3,  3,  3, 1, 1, 1, 1, 1, 1),
    DEPTHWISE(int64_t,  8,  8, 4,  5,  5, 2, 1, 2, 2, 0, 1),
    DEPTHWISE(int64_t,  3,  3, 4,  3,  3, 1, 1, 0, 0, 0, 0),
    DEPTHWISE(int64_t, 15, 17, 1, 15, 17, 1, 1, 0, 0, 0, 0), // 255 taps
    DEPTHWISE(int64_t, 16, 16, 1, 16, 16, 1, 1, 0, 0, 0, 0), // 256 taps
    DEPTHWISE(int64_t, 17, 18, 2, 17, 17, 1, 1, 0, 0, 1, 1), // 289 taps
    //        H  W  C PH PW SH SW PT PB PL PR
    MAX_POOL( 6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0),
    MAX_POOL( 7, 5, 2, 3, 2, 2, 1, 0, 0, 0, 0),
    MAX_POOL( 7, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1),
    MAX_POOL( 6, 9, 3, 3, 3, 2, 2, 0, 1, 0, 1),
    MAX_POOL( 5, 4, 2, 2, 3, 1, 1, 1, 0, 2, 0),
    AVG_POOL( 6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0),
    AVG_POOL( 7, 5, 2, 3, 2, 2, 1, 0, 0, 0, 0),
    AVG_POOL( 7, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1),
    AVG_POOL( 6, 9, 3, 3, 3, 2, 2, 0, 1, 0, 1),
    AVG_POOL( 5, 4, 2, 2, 3, 1, 1, 1, 0, 2, 0),
    //               H   W  C
    GLOBAL_AVG_POOL( 4,  5, 3),
    GLOBAL_AVG_POOL( 1,  1, 6),
    GLOBAL_AVG_POOL(16, 16, 2),
    // int32 accumulators (int16x8::acc32)
    DENSE(int32_t,     7, 5),
    DENSE(int32_t,   300, 3),
    DENSE_PC(int32_t,  1, 1),
    DENSE_PC(int32_t, 16, 10),
    CONV(int32_t,      5, 6, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1),
    CONV_PC(int32_t,   5, 6, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1),
    CONV(int32_t,      7, 7, 1, 3, 2, 2, 1, 3, 2, 0, 1, 1),
    CONV_PC(int32_t,   9, 9, 4, 9, 9, 1, 1, 2, 0, 0, 0, 0), // 324 taps
    DEPTHWISE(int32_t,  6,  5, 3,  3,  3, 1, 1, 1, 1, 1, 1),
    DEPTHWISE(int32_t, 17, 18, 2, 17, 17, 1, 1, 0, 0, 1, 1),
    &add<257>,
    &add<15>,
    &add<24>,
    &lut,
    &activations,
    &softmax16<1>,
    &softmax16<2>,
    &softmax16<10>,
    &softmax16<300>,
    &softmax8<1>,
    &softmax8<2>,
    &softmax8<10>,
    &softmax8<100>,
    &softmax8<511>,
    &lstm<1, 1>,
    &lstm<3, 4>,
    &lstm<6, 10>,
    &lstm<10, 8>,
    &lstm<16, 16>,
    //           S        I  U  R  M
    &svdf<int16_t,  1, 1, 1, 1>,
    &svdf<int16_t, 12, 5, 2, 6>,
    &svdf<int16_t, 40, 8, 1, 8>,
    &svdf<int16_t,  7, 3, 3, 4>,
    &svdf<int8_t,   1, 1, 1, 1>,
    &svdf<int8_t,  12, 5, 2, 6>,
    &svdf<int8_t,  40, 8, 1, 8>,
    &svdf<int8_t,   7, 3, 3, 4>,
};

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
    if (size < 1)
    {
        return 0;
    }
    constexpr std::size_t count = sizeof(kConfigs) / sizeof(kConfigs[0]);
    const std::size_t config = data[0] % count;
    // The table size first: a list that drifted from the Rust one differs on
    // every input.
    emitU32(static_cast<uint32_t>(count));
    emitU32(static_cast<uint32_t>(config));
    ByteReader br(data + 1, size - 1);
    kConfigs[config](br);
    return 0;
}
