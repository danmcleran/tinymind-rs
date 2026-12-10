// tinymind (C++) v25.0's micro_speech audio front end (qmicrofrontend.hpp,
// #370): every step on its own and the whole QMicroFrontend.
//
// - window: random frames and windows (values above 1.0 included) at shifts
//   0 to 20, so the int16 saturation runs both ways;
// - auto scale: silence, one-LSB, full-scale and -32768 frames (-32768 first,
//   last and alone, which trips TFLite Micro's largest-magnitude search) and
//   random frames at every level;
// - the real FFT at 4 to 1024 points, on the built twiddles and on random
//   ones, at every input level, -32768 included (radix-4 stages only at 8,
//   32, 128, 512; a final radix-2 stage at 4, 16, 64, 256, 1024);
// - energy over random ranges, the filter bank over random tables (negative
//   weights too), the 32- and 64-bit square roots at their edges, spectral
//   subtraction over streams (both smoothings, clamping on and off), the PCAN
//   gain and shrink, the log, and the int8 mapping over every int16 input;
// - QMicroFrontend over streams with resets, for four sizes (one with a
//   filter bank over every bin, so the bins outside the energy range count).
//
// Everything is drawn from one LCG; tests/microfrontend_sweep.rs draws the
// same values in the same order. tests/golden/microfrontend/stdout.txt is
// this program's output.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "qmicrofrontend.hpp"

using namespace tinymind;

static uint32_t gState = 0x5EED0029u;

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

// Two draws: a full 32-bit value.
static uint32_t wide32()
{
    const uint32_t hi = nextU32() >> 16;
    const uint32_t lo = nextU32() >> 16;
    return (hi << 16) | lo;
}

static uint64_t wide64()
{
    const uint64_t hi = wide32();
    return (hi << 32) | wide32();
}

// A full 32-bit value shifted right by 0 to maxShift - 1 bits (one draw
// per statement: the order of two draws in one expression is unspecified).
static uint32_t wideShifted(const uint32_t maxShift)
{
    const uint32_t v = wide32();
    return v >> draw(maxShift);
}

static uint64_t wideShifted64()
{
    const uint64_t v = wide64();
    return v >> draw(64);
}

// A random int16 sample at a random level: shifted right by 0 to 15 bits.
static int16_t sample()
{
    const int32_t v = range(-32768, 32767);
    return static_cast<int16_t>(v >> draw(16));
}

struct Hash
{
    uint32_t h = 2166136261u;
    void byte(const uint8_t b)
    {
        h = (h ^ b) * 16777619u;
    }
    void u16(const uint16_t v)
    {
        byte(static_cast<uint8_t>(v));
        byte(static_cast<uint8_t>(v >> 8));
    }
    void u32(const uint32_t v)
    {
        u16(static_cast<uint16_t>(v));
        u16(static_cast<uint16_t>(v >> 16));
    }
    void u64(const uint64_t v)
    {
        u32(static_cast<uint32_t>(v));
        u32(static_cast<uint32_t>(v >> 32));
    }
};

static void sweepWindow()
{
    for (int k = 0; k < 8; ++k)
    {
        const std::size_t n = 1 + draw(600);
        const int shift = static_cast<int>(draw(21));
        std::vector<int16_t> x(n), w(n), y(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            x[i] = sample();
            w[i] = static_cast<int16_t>(range(-32768, 32767));
        }
        qSignalWindow(x.data(), w.data(), n, shift, y.data());
        Hash h;
        for (std::size_t i = 0; i < n; ++i)
        {
            h.u16(static_cast<uint16_t>(y[i]));
        }
        std::printf("window n=%u shift=%d hash=0x%08X first=%d\n", static_cast<unsigned>(n), shift, h.h, y[0]);
    }
}

static void sweepAutoScale()
{
    for (int k = 0; k < 24; ++k)
    {
        const std::size_t n = 1 + draw(64);
        std::vector<int16_t> x(n), y(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            switch (k)
            {
            case 0:
                x[i] = 0;
                break;
            case 1:
                x[i] = static_cast<int16_t>(i == 0 ? 1 : 0);
                break;
            case 2:
                x[i] = static_cast<int16_t>(i == 0 ? -1 : 0);
                break;
            case 3:
                x[i] = 32767;
                break;
            case 4:
                x[i] = -32768;
                break;
            case 5:  // -32768 first, then small values
                x[i] = static_cast<int16_t>(i == 0 ? -32768 : range(-100, 100));
                break;
            case 6:  // -32768 last
                x[i] = static_cast<int16_t>(i + 1 == n ? -32768 : range(-100, 100));
                break;
            default:
                x[i] = sample();
                break;
            }
        }
        const int shift = qSignalFftAutoScale(x.data(), n, y.data());
        Hash h;
        for (std::size_t i = 0; i < n; ++i)
        {
            h.u16(static_cast<uint16_t>(y[i]));
        }
        std::printf("autoscale case=%d n=%u shift=%d hash=0x%08X\n", k, static_cast<unsigned>(n), shift, h.h);
    }
}

template<std::size_t N>
static void sweepFft()
{
    typedef QSignalRfft16<N> Fft;
    static int16_t built[N];
    static int16_t builtSuper[N / 2];
    buildQSignalRfftTwiddles(N, built, builtSuper);
    Hash tw;
    for (std::size_t i = 0; i < N; ++i)
    {
        tw.u16(static_cast<uint16_t>(built[i]));
    }
    for (std::size_t i = 0; i < N / 2; ++i)
    {
        tw.u16(static_cast<uint16_t>(builtSuper[i]));
    }
    std::printf("fft n=%u twiddles=0x%08X\n", static_cast<unsigned>(N), tw.h);
    static int16_t randomTw[N];
    static int16_t randomSuper[N / 2];
    static int16_t input[N];
    static int16_t output[Fft::OutputSize];
    static typename Fft::ScratchType scratch[Fft::ScratchSize];
    for (int trial = 0; trial < 10; ++trial)
    {
        const bool random = trial >= 8;
        if (random)
        {
            for (std::size_t i = 0; i < N; ++i)
            {
                randomTw[i] = static_cast<int16_t>(range(-32768, 32767));
            }
            for (std::size_t i = 0; i < N / 2; ++i)
            {
                randomSuper[i] = static_cast<int16_t>(range(-32768, 32767));
            }
        }
        for (std::size_t i = 0; i < N; ++i)
        {
            switch (trial)
            {
            case 0:
                input[i] = static_cast<int16_t>(i == 0 ? 16384 : 0);
                break;
            case 1:
                input[i] = 32767;
                break;
            case 2:
                input[i] = -32768;
                break;
            case 3:
                input[i] = static_cast<int16_t>((i & 1u) ? -32768 : 32767);
                break;
            default:
                input[i] = sample();
                break;
            }
        }
        Fft fft;
        fft.twiddles = random ? randomTw : built;
        fft.superTwiddles = random ? randomSuper : builtSuper;
        fft.apply(input, output, scratch);
        Hash h;
        for (std::size_t i = 0; i < Fft::OutputSize; ++i)
        {
            h.u16(static_cast<uint16_t>(output[i]));
        }
        std::printf("fft n=%u trial=%d hash=0x%08X dc=%d nyquist=%d\n", static_cast<unsigned>(N), trial, h.h,
                    output[0], output[2 * (N / 2)]);
    }
}

static void sweepEnergyAndFilterBank()
{
    for (int k = 0; k < 8; ++k)
    {
        const std::size_t bins = 2 + draw(300);
        std::vector<int16_t> spectrum(2 * bins);
        for (std::size_t i = 0; i < 2 * bins; ++i)
        {
            spectrum[i] = static_cast<int16_t>(k == 0 ? -32768 : range(-32768, 32767));
        }
        const std::size_t start = draw(static_cast<uint32_t>(bins));
        const std::size_t end = start + draw(static_cast<uint32_t>(bins - start + 1));
        std::vector<uint32_t> energy(bins, 7u);
        qSignalEnergy(spectrum.data(), start, end, energy.data());
        Hash h;
        for (std::size_t i = 0; i < bins; ++i)
        {
            h.u32(energy[i]);
        }
        std::printf("energy bins=%u range=%u..%u hash=0x%08X\n", static_cast<unsigned>(bins),
                    static_cast<unsigned>(start), static_cast<unsigned>(end), h.h);
    }
    for (int k = 0; k < 10; ++k)
    {
        const std::size_t channels = 1 + draw(48);
        const std::size_t bins = 8 + draw(400);
        const bool negative = (k % 2) == 1;
        std::vector<int16_t> freq(channels + 1), wstart(channels + 1), widths(channels + 1), weights, unweights;
        for (std::size_t c = 0; c <= channels; ++c)
        {
            const int32_t f = static_cast<int32_t>(draw(static_cast<uint32_t>(bins)));
            const int32_t width = static_cast<int32_t>(draw(static_cast<uint32_t>(bins - static_cast<std::size_t>(f)) < 24u
                                                                ? static_cast<uint32_t>(bins - static_cast<std::size_t>(f)) + 1u
                                                                : 25u));
            freq[c] = static_cast<int16_t>(f);
            wstart[c] = static_cast<int16_t>(weights.size());
            widths[c] = static_cast<int16_t>(width);
            for (int32_t j = 0; j < width; ++j)
            {
                weights.push_back(static_cast<int16_t>(negative ? range(-32768, 32767) : range(0, 4096)));
                unweights.push_back(static_cast<int16_t>(negative ? range(-32768, 32767) : range(0, 4096)));
            }
        }
        std::vector<uint32_t> energy(bins);
        for (std::size_t i = 0; i < bins; ++i)
        {
            energy[i] = (k == 0) ? 0xFFFFFFFFu : wide32();
        }
        QSignalFilterBank fbank;
        fbank.numChannels = channels;
        fbank.weights = weights.data();
        fbank.unweights = unweights.data();
        fbank.frequencyStarts = freq.data();
        fbank.weightStarts = wstart.data();
        fbank.widths = widths.data();
        std::vector<uint64_t> out(channels);
        fbank.apply(energy.data(), out.data());
        Hash h;
        for (std::size_t c = 0; c < channels; ++c)
        {
            h.u64(out[c]);
        }
        std::printf("filterbank channels=%u bins=%u weights=%u hash=0x%08X first=%llu\n",
                    static_cast<unsigned>(channels), static_cast<unsigned>(bins),
                    static_cast<unsigned>(weights.size()), h.h, static_cast<unsigned long long>(out[0]));
    }
}

static void sweepSqrt()
{
    Hash h32;
    unsigned count32 = 0;
    const uint32_t edges32[] = {0u, 1u, 2u, 3u, 4u, 5u, 0xFFFFFFFFu, 0xFFFE0001u, 0xFFFE0000u, 0xFFFF0000u,
                                0xFFFF8000u, 0x7FFFFFFFu, 0x80000000u, 0x3FFFFFFFu, 0x40000000u};
    for (const uint32_t x : edges32)
    {
        const uint16_t r = qSignalSqrt32(x);
        std::printf("sqrt32 %u = %u\n", x, r);
        h32.u16(r);
        ++count32;
    }
    for (uint32_t r = 1; r < 66000u; r += 1 + draw(64))
    {
        const uint32_t sq = r * r;
        for (int d = -1; d <= 1; ++d)
        {
            h32.u16(qSignalSqrt32(sq + static_cast<uint32_t>(d)));
            h32.u16(qSignalSqrt32(sq + r + static_cast<uint32_t>(d)));
            count32 += 2;
        }
    }
    for (int k = 0; k < 20000; ++k)
    {
        h32.u16(qSignalSqrt32(wideShifted(32)));
        ++count32;
    }
    std::printf("sqrt32 values=%u hash=0x%08X\n", count32, h32.h);

    Hash h64;
    unsigned count64 = 0;
    const uint64_t edges64[] = {0u, 1u, 0xFFFFFFFFull, 0x100000000ull, 0x100000001ull, 0xFFFFFFFFFFFFFFFFull,
                                0xFFFFFFFE00000001ull, 0xFFFFFFFE00000000ull, 0xFFFFFFFF00000000ull,
                                0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull};
    for (const uint64_t x : edges64)
    {
        const uint32_t r = qSignalSqrt64(x);
        std::printf("sqrt64 %llu = %u\n", static_cast<unsigned long long>(x), r);
        h64.u32(r);
        ++count64;
    }
    for (int k = 0; k < 20000; ++k)
    {
        h64.u32(qSignalSqrt64(wideShifted64()));
        ++count64;
    }
    std::printf("sqrt64 values=%u hash=0x%08X\n", count64, h64.h);
}

static void sweepSpectralSubtraction()
{
    for (int k = 0; k < 8; ++k)
    {
        QSignalNoiseReductionParams p;
        p.spectralSubtractionBits = 10 + static_cast<int>(draw(7));
        const uint32_t one = 1u << p.spectralSubtractionBits;
        p.smoothing = draw(one + 1u);
        p.oneMinusSmoothing = one - p.smoothing;
        p.alternateSmoothing = draw(one + 1u);
        p.alternateOneMinusSmoothing = one - p.alternateSmoothing;
        p.minSignalRemaining = draw(one + 1u);
        p.smoothingBits = static_cast<int>(draw(13));
        p.clamping = (k % 2) == 1;
        const std::size_t channels = 1 + draw(40);
        std::vector<uint32_t> noise(channels, 0u), input(channels), output(channels);
        Hash h;
        for (int frame = 0; frame < 30; ++frame)
        {
            for (std::size_t c = 0; c < channels; ++c)
            {
                if (frame % 10 == 9)
                {
                    input[c] = 0u;
                }
                else
                {
                    const uint32_t v = wide32();
                    input[c] = v >> (p.smoothingBits + static_cast<int>(draw(20)));
                }
            }
            qSignalSpectralSubtraction(p, channels, input.data(), output.data(), noise.data());
            for (std::size_t c = 0; c < channels; ++c)
            {
                h.u32(output[c]);
                h.u32(noise[c]);
            }
        }
        std::printf("subtraction channels=%u bits=%d/%d clamping=%d hash=0x%08X noise0=%u\n",
                    static_cast<unsigned>(channels), p.smoothingBits, p.spectralSubtractionBits, p.clamping ? 1 : 0,
                    h.h, noise[0]);
    }
}

static void sweepPcanAndLog()
{
    for (int k = 0; k < 4; ++k)
    {
        int16_t table[125];
        for (int i = 0; i < 125; ++i)
        {
            table[i] = static_cast<int16_t>(k == 0 ? range(0, 32767) : range(-32768, 32767));
        }
        Hash h;
        unsigned count = 0;
        for (uint32_t x = 0; x < 70u; ++x)
        {
            h.u16(static_cast<uint16_t>(qSignalPcanGain(x, table)));
            ++count;
        }
        for (int b = 2; b < 32; ++b)
        {
            const uint32_t p = 1u << b;
            for (const uint32_t x : {p - 1u, p, p + 1u, p + (p >> 1)})
            {
                h.u16(static_cast<uint16_t>(qSignalPcanGain(x, table)));
                ++count;
            }
        }
        h.u16(static_cast<uint16_t>(qSignalPcanGain(0xFFFFFFFFu, table)));
        ++count;
        for (int i = 0; i < 5000; ++i)
        {
            h.u16(static_cast<uint16_t>(qSignalPcanGain(wideShifted(32), table)));
            ++count;
        }
        const std::size_t channels = 1 + draw(40);
        const int snrShift = static_cast<int>(draw(13));
        std::vector<uint32_t> noise(channels), ch(channels);
        for (std::size_t c = 0; c < channels; ++c)
        {
            noise[c] = wideShifted(32);
            ch[c] = wideShifted(32);
        }
        qSignalPcan(table, snrShift, noise.data(), ch.data(), channels);
        for (std::size_t c = 0; c < channels; ++c)
        {
            h.u32(ch[c]);
        }
        std::printf("pcan table=%d gains=%u snr_shift=%d hash=0x%08X\n", k, count, snrShift, h.h);
    }
    Hash shrink;
    for (uint32_t x = 0; x < 9000u; ++x)
    {
        shrink.u32(qSignalPcanShrink(x));
    }
    for (int i = 0; i < 5000; ++i)
    {
        shrink.u32(qSignalPcanShrink(wideShifted(32)));
    }
    std::printf("pcan shrink hash=0x%08X\n", shrink.h);

    for (int k = 0; k < 4; ++k)
    {
        const uint32_t scale = (k == 0) ? 64u : (k == 1 ? 1u : wideShifted(32));
        Hash h;
        for (uint32_t x = 1; x < 3000u; ++x)
        {
            h.u32(qSignalLog32(x, scale));
        }
        for (int b = 1; b < 32; ++b)
        {
            const uint32_t p = 1u << b;
            h.u32(qSignalLog32(p - 1u, scale));
            h.u32(qSignalLog32(p, scale));
            h.u32(qSignalLog32(p + 1u, scale));
        }
        h.u32(qSignalLog32(0xFFFFFFFFu, scale));
        for (int i = 0; i < 5000; ++i)
        {
            const uint32_t x = wideShifted(32);
            h.u32(qSignalLog32(x == 0u ? 1u : x, scale));
        }
        const std::size_t channels = 1 + draw(40);
        const int correction = static_cast<int>(draw(6));
        std::vector<uint32_t> input(channels);
        std::vector<int16_t> out(channels);
        for (std::size_t c = 0; c < channels; ++c)
        {
            input[c] = (c < 2) ? static_cast<uint32_t>(c) : wideShifted(32);
        }
        qSignalFilterBankLog(input.data(), channels, scale, correction, out.data());
        for (std::size_t c = 0; c < channels; ++c)
        {
            h.u16(static_cast<uint16_t>(out[c]));
        }
        std::printf("log scale=%u correction=%d hash=0x%08X ln2=%u\n", scale, correction, h.h,
                    qSignalLog32(2u, scale));
    }
}

static void sweepInt8Output()
{
    for (int k = 0; k < 6; ++k)
    {
        QSignalInt8Output o;
        if (k == 0)
        {
            o = QSignalInt8Output{256, 333, 666, -128, -128, 127};
        }
        else
        {
            o.mul = range(-300, 300);
            o.add = range(-1000, 1000);
            o.div = range(1, 2000) * ((k == 5) ? -1 : 1);
            o.offset = range(-128, 127);
            o.low = range(-128, 0);
            o.high = range(0, 127);
        }
        Hash h;
        for (int32_t v = -32768; v <= 32767; ++v)
        {
            h.byte(static_cast<uint8_t>(o.apply(static_cast<int16_t>(v))));
        }
        std::printf("int8 mul=%d add=%d div=%d offset=%d range=%d..%d hash=0x%08X\n", o.mul, o.add, o.div, o.offset,
                    o.low, o.high, h.h);
    }
}

// A valid configuration for a front end: random window, filter bank over
// [start, end), random PCAN gains, random noise parameters.
struct ConfigTables
{
    std::vector<int16_t> window, twiddles, superTwiddles, weights, unweights, freq, wstart, widths, pcan;
};

template<std::size_t Window, std::size_t Fft, std::size_t Channels>
static void sweepFrontend(const char* name, const int clamping, const bool wideBank)
{
    ConfigTables t;
    t.window.resize(Window);
    const int shift = 10 + static_cast<int>(draw(5));
    for (std::size_t i = 0; i < Window; ++i)
    {
        t.window[i] = static_cast<int16_t>(range(0, (1 << shift) + (1 << (shift - 2))));
    }
    t.twiddles.resize(Fft);
    t.superTwiddles.resize(Fft / 2);
    buildQSignalRfftTwiddles(Fft, t.twiddles.data(), t.superTwiddles.data());
    const std::size_t bins = Fft / 2 + 1;
    const std::size_t start = 1 + draw(4);
    const std::size_t end = bins - draw(4);
    // wideBank: the filter bank reads every bin, those outside the energy
    // range included, which QMicroFrontend sets to 0 each frame.
    const std::size_t bankStart = wideBank ? 0u : start;
    const std::size_t bankEnd = wideBank ? bins : end;
    for (std::size_t c = 0; c <= Channels; ++c)
    {
        const std::size_t f0 = bankStart + (bankEnd - bankStart) * c / (Channels + 1);
        const std::size_t f1 = bankStart + (bankEnd - bankStart) * (c + 1) / (Channels + 1);
        t.freq.push_back(static_cast<int16_t>(f0));
        t.wstart.push_back(static_cast<int16_t>(t.weights.size()));
        t.widths.push_back(static_cast<int16_t>(f1 - f0));
        for (std::size_t j = f0; j < f1; ++j)
        {
            const int16_t w = static_cast<int16_t>(range(0, 4096));
            t.weights.push_back(w);
            t.unweights.push_back(static_cast<int16_t>(4096 - w));
        }
    }
    t.pcan.resize(125);
    for (std::size_t i = 0; i < 125; ++i)
    {
        t.pcan[i] = static_cast<int16_t>(range(0, 32767));
    }
    QMicroFrontendConfig config;
    config.window = t.window.data();
    config.windowShift = shift;
    config.twiddles = t.twiddles.data();
    config.superTwiddles = t.superTwiddles.data();
    config.energyStart = start;
    config.energyEnd = end;
    config.filterBank.numChannels = Channels;
    config.filterBank.weights = t.weights.data();
    config.filterBank.unweights = t.unweights.data();
    config.filterBank.frequencyStarts = t.freq.data();
    config.filterBank.weightStarts = t.wstart.data();
    config.filterBank.widths = t.widths.data();
    config.noiseReduction.smoothing = 409;
    config.noiseReduction.oneMinusSmoothing = 15975;
    config.noiseReduction.alternateSmoothing = 983;
    config.noiseReduction.alternateOneMinusSmoothing = 15401;
    config.noiseReduction.minSignalRemaining = 819;
    config.noiseReduction.smoothingBits = 10;
    config.noiseReduction.spectralSubtractionBits = 14;
    config.noiseReduction.clamping = clamping != 0;
    config.pcanGainTable = t.pcan.data();
    config.pcanSnrShift = 6;
    config.logCorrectionBits = 3;
    config.logOutputScale = 64;
    config.output = QSignalInt8Output{256, 333, 666, -128, -128, 127};

    static QMicroFrontend<Window, Fft, Channels> fe;
    fe.init(config);
    static int16_t frame[Window];
    int8_t features[Channels];
    int16_t logFeatures[Channels];
    Hash h;
    for (int f = 0; f < 60; ++f)
    {
        if (f == 40)
        {
            fe.reset();
        }
        const int level = static_cast<int>(draw(16));
        for (std::size_t i = 0; i < Window; ++i)
        {
            frame[i] = (f % 20 == 7) ? static_cast<int16_t>(-32768)
                     : (f % 20 == 8) ? static_cast<int16_t>(0)
                                     : static_cast<int16_t>(range(-32768, 32767) >> level);
        }
        if (f % 2 == 0)
        {
            fe.process(frame, features);
            for (std::size_t c = 0; c < Channels; ++c)
            {
                h.byte(static_cast<uint8_t>(features[c]));
            }
        }
        else
        {
            fe.processLog(frame, logFeatures);
            for (std::size_t c = 0; c < Channels; ++c)
            {
                h.u16(static_cast<uint16_t>(logFeatures[c]));
            }
        }
        for (std::size_t c = 0; c < Channels; ++c)
        {
            h.u32(fe.noise()[c]);
        }
        if (f % 10 == 9)
        {
            std::printf("frontend %s frame=%d hash=0x%08X\n", name, f, h.h);
        }
    }
}

int main()
{
    sweepWindow();
    sweepAutoScale();
    sweepFft<4>();
    sweepFft<8>();
    sweepFft<16>();
    sweepFft<32>();
    sweepFft<64>();
    sweepFft<128>();
    sweepFft<256>();
    sweepFft<512>();
    sweepFft<1024>();
    sweepEnergyAndFilterBank();
    sweepSqrt();
    sweepSpectralSubtraction();
    sweepPcanAndLog();
    sweepInt8Output();
    sweepFrontend<480, 512, 40>("480/512/40", 0, false);
    sweepFrontend<200, 256, 16>("200/256/16", 1, false);
    sweepFrontend<64, 64, 8>("64/64/8", 0, true);
    sweepFrontend<1000, 1024, 32>("1000/1024/32", 1, false);
    return 0;
}
