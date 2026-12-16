/*
 * Fuzz harness for tinymind (C++)'s audio front ends: the TFLite Micro
 * compatible QMicroFrontend and its qSignal* steps (cpp/qmicrofrontend.hpp),
 * and QLogMelSpectrogram with QMfcc (cpp/qmel.hpp). Written for tinymind-rs's
 * differential fuzzer in tinymind (C++)'s harness style: scripts/fuzz-diff.sh
 * builds it with diff_main.cpp, and ci/fuzz-diff/src/frontends.rs runs the
 * same bytes through the Rust `int8::microfrontend` and `int8::mel`. Every
 * output goes to tinymind_fuzz::emit, and the two digests must be equal.
 *
 * A front end reads raw microphone samples, so its input is the one an
 * attacker reaches without touching the device; its tables come from the
 * model (the importer writes them), so they are fuzzed too, inside the
 * contract below.
 *
 * Frame lengths, FFT lengths and band counts are template parameters on both
 * sides, so the harness holds a fixed table of configurations (kConfigs
 * below; frontends.rs lists the same ones in the same order) and the first
 * input byte picks one.
 *
 * Input, every multi-byte field little-endian:
 *
 *   0      configuration, modulo the table size
 *   1..    per kind:
 *
 *   QMicroFrontend<Window, Fft, Channels> (Bins = Fft / 2 + 1):
 *          window (Window int16), window shift (byte), twiddles (Fft int16),
 *          super twiddles (Fft / 2 int16), energy start and end (2 bytes
 *          each), per filter-bank entry (Channels + 1 of them) frequency
 *          start, weight start and width (2 bytes each), weights and
 *          unweights (Bins int16 each), noise reduction (smoothing, its
 *          complement, the alternate pair, minimum signal remaining: 4
 *          bytes each; smoothing bits, spectral subtraction bits, clamping:
 *          a byte each), the PCAN gain table (125 int16), PCAN SNR shift,
 *          log correction bits (a byte each), log output scale (4 bytes),
 *          the int8 output mapping (mul, div: 2 bytes; add, offset: 4 bytes;
 *          low, high: 2 bytes), the frame count (byte, % 4 + 1), then per
 *          frame a flag byte (1: reset() first, 2: process() to int8, else
 *          processLog()) and Window int16 samples
 *
 *   QLogMelSpectrogram<N, Bands, Frac> and QMfcc<Bands, Coeffs>:
 *          window (N int16), cosine and sine twiddles (N / 2 int16 each),
 *          per band its start and length (2 bytes each), pre-emphasis, log
 *          floor (int16 each), the weights (as many uint16 as the bands'
 *          lengths add up to), the DCT (Coeffs x Bands int16), the frame
 *          count (byte, % 4 + 1), then per frame the previous sample and N
 *          int16 samples
 *
 *   scalars: the PCAN gain table (125 int16), the operation count (byte,
 *          % 64), then per operation a kind byte and 8 bytes x:
 *          qSignalSqrt32, qSignalSqrt64, qSignalLog32 (low half, scale the
 *          high half), qSignalPcanGain, qSignalPcanShrink
 *
 * The contract the C++ needs, which the decoding enforces: shifts below the
 * width they shift (window shift and log correction bits < 32, smoothing
 * bits < 32, spectral subtraction bits and the SNR shift < 64); twiddles
 * other than -32768 (kissfft's complex multiply would overflow int32 on
 * -32768 * -32768 twice); energy range, filter-bank runs and mel bands
 * inside their tables; qSignalLog32's x at least 1 (0 reads past its
 * table); the int8 mapping's (v * mul + add) / div + offset inside int32
 * with div not 0 (|mul| <= 2^15, |add| and |offset| < 2^29). Any value is
 * allowed for everything else. Reads past the end return 0.
 *
 * Copyright (c) 2026 Dan McLeran. MIT (see LICENSE).
 */
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fuzz_check.hpp"
#include "qmel.hpp"
#include "qmicrofrontend.hpp"

namespace {

constexpr std::size_t kPcanTable = 3 + 4 * 30 + 2;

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

    uint16_t u16()
    {
        // One read per statement: the order of reads in one expression is
        // unspecified.
        const uint32_t b0 = u8();
        const uint32_t b1 = u8();
        return static_cast<uint16_t>(b0 | (b1 << 8));
    }

    int16_t i16()
    {
        return static_cast<int16_t>(u16());
    }

    uint32_t u32()
    {
        const uint32_t lo = u16();
        const uint32_t hi = u16();
        return lo | (hi << 16);
    }

    uint64_t u64()
    {
        const uint64_t lo = u32();
        const uint64_t hi = u32();
        return lo | (hi << 32);
    }

    void i16s(int16_t* dst, std::size_t count)
    {
        for (std::size_t k = 0; k < count; ++k)
        {
            dst[k] = i16();
        }
    }
};

// Byte by byte, so the digest does not depend on the host's byte order.
void emitU32(uint32_t v)
{
    const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 24)};
    tinymind_fuzz::emit(b, 4);
}

void emitI16s(const int16_t* v, std::size_t count)
{
    emitU32(static_cast<uint32_t>(count));
    for (std::size_t k = 0; k < count; ++k)
    {
        const uint16_t u = static_cast<uint16_t>(v[k]);
        const uint8_t b[2] = {static_cast<uint8_t>(u), static_cast<uint8_t>(u >> 8)};
        tinymind_fuzz::emit(b, 2);
    }
}

void emitU32s(const uint32_t* v, std::size_t count)
{
    emitU32(static_cast<uint32_t>(count));
    for (std::size_t k = 0; k < count; ++k)
    {
        emitU32(v[k]);
    }
}

// Twiddles: -32768 becomes -32767 (see the header).
void twiddles(ByteReader& br, int16_t* dst, std::size_t count)
{
    br.i16s(dst, count);
    for (std::size_t k = 0; k < count; ++k)
    {
        dst[k] = (dst[k] == -32768) ? static_cast<int16_t>(-32767) : dst[k];
    }
}

template<std::size_t Window, std::size_t Fft, std::size_t Channels>
void microFrontend(ByteReader& br)
{
    typedef tinymind::QMicroFrontend<Window, Fft, Channels> Frontend;
    constexpr std::size_t Bins = Frontend::Bins;

    int16_t window[Window];
    int16_t tw[Fft];
    int16_t superTw[Fft / 2];
    int16_t frequencyStarts[Channels + 1];
    int16_t weightStarts[Channels + 1];
    int16_t widths[Channels + 1];
    int16_t weights[Bins];
    int16_t unweights[Bins];
    int16_t gainTable[kPcanTable];

    tinymind::QMicroFrontendConfig c;
    br.i16s(window, Window);
    c.window = window;
    c.windowShift = br.u8() % 32;
    twiddles(br, tw, Fft);
    twiddles(br, superTw, Fft / 2);
    c.twiddles = tw;
    c.superTwiddles = superTw;
    c.energyStart = br.u16() % (Bins + 1);
    c.energyEnd = br.u16() % (Bins + 1);
    for (std::size_t k = 0; k <= Channels; ++k)
    {
        const uint16_t start = br.u16();
        const uint16_t weightStart = br.u16();
        const int16_t width = br.i16();
        // A negative width runs no bins; any start is allowed with it.
        if (width < 0)
        {
            frequencyStarts[k] = static_cast<int16_t>(start);
            weightStarts[k] = static_cast<int16_t>(weightStart);
            widths[k] = width;
            continue;
        }
        const std::size_t s = start % Bins;
        const std::size_t w = static_cast<std::size_t>(width) % (Bins - s + 1);
        frequencyStarts[k] = static_cast<int16_t>(s);
        widths[k] = static_cast<int16_t>(w);
        weightStarts[k] = static_cast<int16_t>(weightStart % (Bins - w + 1));
    }
    br.i16s(weights, Bins);
    br.i16s(unweights, Bins);
    c.filterBank.numChannels = Channels;
    c.filterBank.weights = weights;
    c.filterBank.unweights = unweights;
    c.filterBank.frequencyStarts = frequencyStarts;
    c.filterBank.weightStarts = weightStarts;
    c.filterBank.widths = widths;
    c.noiseReduction.smoothing = br.u32();
    c.noiseReduction.oneMinusSmoothing = br.u32();
    c.noiseReduction.alternateSmoothing = br.u32();
    c.noiseReduction.alternateOneMinusSmoothing = br.u32();
    c.noiseReduction.minSignalRemaining = br.u32();
    c.noiseReduction.smoothingBits = br.u8() % 32;
    c.noiseReduction.spectralSubtractionBits = br.u8() % 64;
    c.noiseReduction.clamping = (br.u8() & 1u) != 0u;
    br.i16s(gainTable, kPcanTable);
    c.pcanGainTable = gainTable;
    c.pcanSnrShift = br.u8() % 64;
    c.logCorrectionBits = br.u8() % 32;
    c.logOutputScale = br.u32();
    c.output.mul = br.i16();
    const int32_t div = br.i16();
    c.output.div = (div == 0) ? 1 : div;
    c.output.add = static_cast<int32_t>(br.u32()) >> 3;
    c.output.offset = static_cast<int32_t>(br.u32()) >> 3;
    c.output.low = br.i16();
    c.output.high = br.i16();

    Frontend frontend;
    frontend.init(c);
    const std::size_t frames = br.u8() % 4u + 1u;
    for (std::size_t f = 0; f < frames; ++f)
    {
        const uint8_t flags = br.u8();
        int16_t frame[Window];
        br.i16s(frame, Window);
        if ((flags & 1u) != 0u)
        {
            frontend.reset();
        }
        if ((flags & 2u) != 0u)
        {
            int8_t features[Channels];
            frontend.process(frame, features);
            emitU32(static_cast<uint32_t>(Channels));
            tinymind_fuzz::emit(features, Channels);
        }
        else
        {
            int16_t logFeatures[Channels];
            frontend.processLog(frame, logFeatures);
            emitI16s(logFeatures, Channels);
        }
        emitU32s(frontend.noise(), Channels);
    }
}

template<std::size_t N, std::size_t Bands, int Frac, std::size_t Coeffs>
void mel(ByteReader& br)
{
    constexpr std::size_t Bins = N / 2 + 1;
    int16_t window[N];
    int16_t cosTable[N / 2];
    int16_t sinTable[N / 2];
    uint16_t bandStart[Bands];
    uint16_t bandLength[Bands];
    uint16_t weights[Bands * Bins];
    int16_t dct[Coeffs * Bands];

    br.i16s(window, N);
    br.i16s(cosTable, N / 2);
    br.i16s(sinTable, N / 2);
    std::size_t total = 0;
    for (std::size_t m = 0; m < Bands; ++m)
    {
        const std::size_t start = br.u16() % Bins;
        const std::size_t length = br.u16() % (Bins - start + 1);
        bandStart[m] = static_cast<uint16_t>(start);
        bandLength[m] = static_cast<uint16_t>(length);
        total += length;
    }
    tinymind::QLogMelSpectrogram<N, Bands, Frac> spectrogram;
    spectrogram.window = window;
    spectrogram.twiddle_cos = cosTable;
    spectrogram.twiddle_sin = sinTable;
    spectrogram.band_start = bandStart;
    spectrogram.band_length = bandLength;
    spectrogram.weights = weights;
    spectrogram.preemphasis = br.i16();
    spectrogram.log_floor = br.i16();
    for (std::size_t k = 0; k < total; ++k)
    {
        weights[k] = br.u16();
    }
    br.i16s(dct, Coeffs * Bands);
    tinymind::QMfcc<Bands, Coeffs> mfcc;
    mfcc.dct = dct;

    tinymind::QMelWorkspace<N> workspace;
    const std::size_t frames = br.u8() % 4u + 1u;
    for (std::size_t f = 0; f < frames; ++f)
    {
        const int16_t previous = br.i16();
        int16_t frame[N];
        br.i16s(frame, N);
        int16_t logMel[Bands];
        spectrogram.forward(frame, previous, logMel, workspace);
        emitI16s(logMel, Bands);
        int32_t coeffs[Coeffs];
        mfcc.forward(logMel, coeffs);
        emitU32(static_cast<uint32_t>(Coeffs));
        for (std::size_t k = 0; k < Coeffs; ++k)
        {
            emitU32(static_cast<uint32_t>(coeffs[k]));
        }
    }
}

void scalars(ByteReader& br)
{
    int16_t gainTable[kPcanTable];
    br.i16s(gainTable, kPcanTable);
    const std::size_t count = br.u8() % 64u;
    for (std::size_t k = 0; k < count; ++k)
    {
        const uint8_t kind = br.u8();
        const uint64_t x = br.u64();
        const uint32_t lo = static_cast<uint32_t>(x);
        uint32_t out = 0;
        switch (kind % 5u)
        {
        case 0: out = tinymind::qSignalSqrt32(lo); break;
        case 1: out = tinymind::qSignalSqrt64(x); break;
        case 2: out = tinymind::qSignalLog32((lo == 0u) ? 1u : lo, static_cast<uint32_t>(x >> 32)); break;
        case 3: out = static_cast<uint32_t>(static_cast<int32_t>(tinymind::qSignalPcanGain(lo, gainTable))); break;
        default: out = tinymind::qSignalPcanShrink(lo); break;
        }
        emitU32(out);
    }
}

typedef void (*Config)(ByteReader&);

const Config kConfigs[] = {
    //            Window  Fft  Channels
    microFrontend<     4,    4,  1>,
    microFrontend<     6,    8,  3>,
    microFrontend<    16,   16,  4>,
    microFrontend<    25,   32,  6>,
    microFrontend<    48,   64, 10>,
    microFrontend<   100,  128, 16>,
    microFrontend<   480,  512, 40>,
    //  N  Bands Frac Coeffs
    mel<  4,  1,  0,  1>,
    mel<  8,  3,  8,  2>,
    mel< 16,  5, 14,  5>,
    mel< 32,  8,  8,  4>,
    mel< 64, 10,  8, 10>,
    mel<128, 16,  0, 13>,
    mel<256, 20,  8, 13>,
    mel<512, 40,  8, 13>,
    scalars,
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
