// tinymind's TFLite sequence layers: QLSTMSequence (UNIDIRECTIONAL_SEQUENCE_LSTM)
// and QSVDF (int8 and int16 state).
//
// Every parameter is drawn directly (weights, biases, zero points,
// multipliers, shifts, cell clip), in ranges that keep every sum inside
// int32 so the program stays inside the C++ contract (UBSan clean): the
// LSTM's gate rescales bring the accumulators to about the Q3.12 range, its
// cell and output rescales follow the forms TFLite Micro uses (a power-of-two
// cell scale, the matching tanh rescale), with the multipliers drawn; the
// SVDF's int16 time weights stay within +-2047 and its memory at most 8, so
// rank 2 sums stay below 2^31. The int8-state SVDF cases draw feature shifts
// that push some values past the state's range and a nonzero state zero
// point, so entries that do not fit the state's type are reached.
//
// The svdf-wrap and svdf-rail lines leave that contract where QSVDF defines
// the result: full-scale time weights, states and biases, so that a sum gets
// close to the ends of int32; and for svdf-rail an output rescale that shifts
// left, up to the ends of int32, where the zero point is added. An output that
// depends on a value the C++ wraps and the Rust layer holds is printed as 0
// (leaveOutHeld); tests/sequence_sweep.rs checks it against an exact reference.
//
// LSTM lines: the parameters, then the hash (FNV-1a) of forward()'s whole
// output, then per step the hash of step()'s hidden and cell state from a
// random starting state. SVDF lines: the parameters, then per frame the hash
// of the output and the state. tests/sequence_sweep.rs draws the same values
// in the same order. tests/golden/sequence/stdout.txt is this program's
// output.
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "qlstmsequence.hpp"
#include "qsvdf.hpp"

static uint32_t gState = 0x5EED0024u;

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

static int32_t randMultiplier()
{
    return static_cast<int32_t>((1u << 30) + (draw(1u << 24) << 6));
}

static uint32_t fnvByte(uint32_t h, const uint8_t b)
{
    h ^= b;
    return h * 0x01000193u;
}

static uint32_t fnv(uint32_t h, const int8_t* p, const std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        h = fnvByte(h, static_cast<uint8_t>(p[i]));
    }
    return h;
}

// Little-endian bytes.
static uint32_t fnv(uint32_t h, const int16_t* p, const std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        const uint16_t u = static_cast<uint16_t>(p[i]);
        h = fnvByte(h, static_cast<uint8_t>(u & 0xFFu));
        h = fnvByte(h, static_cast<uint8_t>(u >> 8));
    }
    return h;
}

static const uint32_t kFnv = 0x811C9DC5u;

template<std::size_t I, std::size_t H, std::size_t T>
static void lstmCase(const char* label, const int trial)
{
    typedef tinymind::QLSTMSequence<int8_t, I, H, T> Layer;
    static int8_t wx[4 * H * I];
    static int8_t wh[4 * H * H];
    static int32_t b[4 * H];
    for (std::size_t k = 0; k < 4 * H * I; ++k) wx[k] = static_cast<int8_t>(range(-127, 127));
    for (std::size_t k = 0; k < 4 * H * H; ++k) wh[k] = static_cast<int8_t>(range(-127, 127));
    for (std::size_t k = 0; k < 4 * H; ++k) b[k] = range(-20000, 20000);

    Layer layer;
    layer.input_weights = wx;
    layer.recurrent_weights = wh;
    layer.biases = b;
    layer.input_zero_point = range(-128, 127);
    layer.hidden_zero_point = range(-128, 127);
    for (int g = 0; g < 4; ++g)
    {
        layer.input_multiplier[g] = randMultiplier();
        layer.input_shift[g] = range(-1, 5);
        layer.recurrent_multiplier[g] = randMultiplier();
        layer.recurrent_shift[g] = range(-1, 5);
    }
    // Cell scale 2^p: f * c lands on it at 2^-15 (shift 14), i * g at
    // 2^-(30 + p) (shift 29 + p), and tanh reads it as Q3.12.
    const int32_t p = range(-15, -9);
    layer.forget_cell_multiplier = randMultiplier();
    layer.forget_cell_shift = 14 + range(0, 1);
    layer.input_cell_multiplier = randMultiplier();
    layer.input_cell_shift = 29 + p + range(0, 1);
    const int32_t left = 12 + p;
    layer.cell_tanh_multiplier = (left >= 0) ? (3 << left) : 3;
    layer.cell_tanh_shift = (left >= 0) ? 0 : -left;
    layer.output_multiplier = randMultiplier();
    layer.output_shift = range(21, 24);
    layer.cell_clip = (trial == 1) ? range(1000, 20000) : 0;

    static int8_t x[T * I];
    static int8_t out[T * H];
    for (std::size_t k = 0; k < T * I; ++k) x[k] = static_cast<int8_t>(range(-128, 127));
    layer.forward(x, out);

    std::printf("lstm %s trial=%d in=%zu hid=%zu t=%zu xzp=%d hzp=%d", label, trial, I, H, T,
                static_cast<int>(layer.input_zero_point), static_cast<int>(layer.hidden_zero_point));
    for (int g = 0; g < 4; ++g)
    {
        std::printf(" g%d=%d/%d,%d/%d", g, static_cast<int>(layer.input_multiplier[g]),
                    static_cast<int>(layer.input_shift[g]), static_cast<int>(layer.recurrent_multiplier[g]),
                    static_cast<int>(layer.recurrent_shift[g]));
    }
    std::printf(" fc=%d/%d ic=%d/%d tanh=%d/%d out=%d/%d clip=%d forward=%08x",
                static_cast<int>(layer.forget_cell_multiplier), static_cast<int>(layer.forget_cell_shift),
                static_cast<int>(layer.input_cell_multiplier), static_cast<int>(layer.input_cell_shift),
                static_cast<int>(layer.cell_tanh_multiplier), static_cast<int>(layer.cell_tanh_shift),
                static_cast<int>(layer.output_multiplier), static_cast<int>(layer.output_shift),
                static_cast<int>(layer.cell_clip), static_cast<unsigned>(fnv(kFnv, out, T * H)));

    // step() from a random state.
    int8_t hidden[H];
    int16_t cell[H];
    for (std::size_t h = 0; h < H; ++h)
    {
        hidden[h] = static_cast<int8_t>(range(-128, 127));
        cell[h] = static_cast<int16_t>(range(-32768, 32767));
    }
    for (std::size_t t = 0; t < T; ++t)
    {
        layer.step(x + t * I, hidden, cell);
        std::printf(" %08x", static_cast<unsigned>(fnv(fnv(kFnv, hidden, H), cell, H)));
    }
    std::printf("\n");
}

// Where a unit's new history entry (state zero point plus value) does not fit
// the state's type, or its exact sum does not fit int32, the two sides differ
// on purpose: QSVDF wraps, as TFLite Micro does, and the Rust layer holds the
// value at the end of the range. After such a frame the unit's output is set
// to 0 and the entry to the held value, so that both sides go on from the same
// history.
template<typename S, std::size_t I, std::size_t U, std::size_t R, std::size_t M, typename Layer>
static void leaveOutHeld(const Layer& layer, const int8_t* x, S* state, int8_t* y)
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
static void svdfCase(const char* label, const int trial)
{
    typedef tinymind::QSVDF<int8_t, S, I, U, R, M> Layer;
    const bool wide = sizeof(S) == 2;
    static int8_t wf[U * R * I];
    static S wt[U * R * M];
    static int32_t b[U];
    for (std::size_t k = 0; k < U * R * I; ++k) wf[k] = static_cast<int8_t>(range(-127, 127));
    for (std::size_t k = 0; k < U * R * M; ++k) wt[k] = static_cast<S>(wide ? range(-2047, 2047) : range(-127, 127));
    for (std::size_t k = 0; k < U; ++k) b[k] = range(-50000, 50000);

    Layer layer;
    layer.feature_weights = wf;
    layer.time_weights = wt;
    layer.biases = b;
    layer.input_zero_point = range(-128, 127);
    layer.state_zero_point = wide ? 0 : range(-40, 40);
    layer.output_zero_point = range(-128, 127);
    layer.feature_multiplier = randMultiplier();
    layer.feature_shift = wide ? range(-1, 4) : range(5, 10);
    layer.output_multiplier = randMultiplier();
    layer.output_shift = wide ? range(16, 21) : range(4, 9);

    S state[U * R * M];
    if (trial == 0)
    {
        layer.reset(state);
    }
    else
    {
        for (std::size_t k = 0; k < U * R * M; ++k)
        {
            state[k] = static_cast<S>(wide ? range(-32768, 32767) : range(-128, 127));
        }
    }
    std::printf("svdf %s trial=%d state=%d in=%zu units=%zu rank=%zu memory=%zu xzp=%d szp=%d yzp=%d "
                "feature=%d/%d out=%d/%d", label, trial, wide ? 16 : 8, I, U, R, M,
                static_cast<int>(layer.input_zero_point), static_cast<int>(layer.state_zero_point),
                static_cast<int>(layer.output_zero_point), static_cast<int>(layer.feature_multiplier),
                static_cast<int>(layer.feature_shift), static_cast<int>(layer.output_multiplier),
                static_cast<int>(layer.output_shift));
    int8_t x[I];
    int8_t y[U];
    for (int f = 0; f < 20; ++f)
    {
        for (std::size_t k = 0; k < I; ++k) x[k] = static_cast<int8_t>(range(-128, 127));
        layer.forward(x, state, y);
        leaveOutHeld<S, I, U, R, M>(layer, x, state, y);
        std::printf(" %08x", static_cast<unsigned>(fnv(fnv(kFnv, y, U), state, U * R * M)));
    }
    std::printf("\n");
}

template<typename S, std::size_t I, std::size_t U, std::size_t R, std::size_t M>
static void svdfExtremeCase(const char* label, const int trial, const bool rail)
{
    typedef tinymind::QSVDF<int8_t, S, I, U, R, M> Layer;
    const bool wide = sizeof(S) == 2;
    const int32_t top = wide ? 32767 : 127;
    static int8_t wf[U * R * I];
    static S wt[U * R * M];
    static int32_t b[U];
    // Large weights of one sign per filter, so sums do not cancel.
    for (std::size_t f = 0; f < U * R; ++f)
    {
        const int32_t sign = (draw(2) == 0) ? 1 : -1;
        for (std::size_t i = 0; i < I; ++i) wf[f * I + i] = static_cast<int8_t>(range(-127, 127));
        for (std::size_t m = 0; m < M; ++m) wt[f * M + m] = static_cast<S>(sign * range(top / 2, top));
    }
    for (std::size_t u = 0; u < U; ++u)
    {
        const int32_t v = range(0, 50000);
        b[u] = (draw(2) == 0) ? (INT32_MAX - v) : (INT32_MIN + v);
    }

    Layer layer;
    layer.feature_weights = wf;
    layer.time_weights = wt;
    layer.biases = b;
    layer.input_zero_point = range(-128, 127);
    layer.state_zero_point = wide ? 0 : range(-128, 127);
    layer.output_zero_point = range(-128, 127);
    layer.feature_multiplier = randMultiplier();
    layer.feature_shift = range(-8, 4);
    layer.output_multiplier = rail ? INT32_MAX : randMultiplier();
    layer.output_shift = rail ? range(-31, 0) : range(20, 25);

    S state[U * R * M];
    for (std::size_t k = 0; k < U * R * M; ++k)
    {
        const int32_t v = range(top / 2, top);
        state[k] = static_cast<S>((draw(2) == 0) ? v : -v - 1);
    }
    std::printf("svdf-%s %s trial=%d state=%d in=%zu units=%zu rank=%zu memory=%zu xzp=%d szp=%d yzp=%d "
                "feature=%d/%d out=%d/%d", rail ? "rail" : "wrap", label, trial, wide ? 16 : 8, I, U, R, M,
                static_cast<int>(layer.input_zero_point), static_cast<int>(layer.state_zero_point),
                static_cast<int>(layer.output_zero_point), static_cast<int>(layer.feature_multiplier),
                static_cast<int>(layer.feature_shift), static_cast<int>(layer.output_multiplier),
                static_cast<int>(layer.output_shift));
    int8_t x[I];
    int8_t y[U];
    for (int f = 0; f < 20; ++f)
    {
        // Constant frames for a while, so a history fills with one sign.
        const int32_t v = range(-128, 127);
        for (std::size_t k = 0; k < I; ++k) x[k] = static_cast<int8_t>((f % 10 < 6) ? v : range(-128, 127));
        layer.forward(x, state, y);
        leaveOutHeld<S, I, U, R, M>(layer, x, state, y);
        std::printf(" %08x", static_cast<unsigned>(fnv(fnv(kFnv, y, U), state, U * R * M)));
    }
    std::printf("\n");
}

int main()
{
    for (int trial = 0; trial < 3; ++trial)
    {
        lstmCase<1, 1, 8>("1x1", trial);
        lstmCase<3, 4, 16>("3x4", trial);
        lstmCase<6, 10, 12>("6x10", trial);
        lstmCase<10, 8, 10>("10x8", trial);
        lstmCase<16, 16, 6>("16x16", trial);
    }
    for (int trial = 0; trial < 2; ++trial)
    {
        svdfCase<int16_t, 1, 1, 1, 1>("1x1x1x1", trial);
        svdfCase<int16_t, 12, 5, 2, 6>("12x5x2x6", trial);
        svdfCase<int16_t, 40, 8, 1, 8>("40x8x1x8", trial);
        svdfCase<int8_t, 1, 1, 1, 1>("1x1x1x1", trial);
        svdfCase<int8_t, 12, 5, 2, 6>("12x5x2x6", trial);
        svdfCase<int8_t, 40, 8, 1, 8>("40x8x1x8", trial);
        svdfCase<int8_t, 7, 3, 3, 4>("7x3x3x4", trial);
    }
    for (int trial = 0; trial < 6; ++trial)
    {
        const bool rail = trial % 2 == 1;
        svdfExtremeCase<int16_t, 1, 1, 1, 1>("1x1x1x1", trial, rail);
        svdfExtremeCase<int16_t, 12, 5, 2, 6>("12x5x2x6", trial, rail);
        svdfExtremeCase<int16_t, 7, 3, 3, 4>("7x3x3x4", trial, rail);
        svdfExtremeCase<int8_t, 1, 1, 1, 1>("1x1x1x1", trial, rail);
        svdfExtremeCase<int8_t, 12, 5, 2, 6>("12x5x2x6", trial, rail);
    }
    return 0;
}
