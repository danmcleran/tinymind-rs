// tinymind's networks trained on targets anywhere in the format, so that the
// output error (target - output) and the mean squared error often do not fit
// it: NeuralNetwork with one and two hidden layers and the Elman, GRU and LSTM
// networks, in Q8.8, Q16.16 and Q8.8 with round-up or saturating arithmetic.
// Weights come from glibc rand(), in [-4, 4]; inputs and targets from an LCG.
//
// Each line is 64 networks of 6 training steps. An FNV-1a hash absorbs the
// error and the outputs before every step, and the outputs after it for the
// same input. The line counts the output errors that do not fit the format
// (far), the mean squared errors that come out as its largest value (largest),
// and those that fit although the sum of the squares does not (mean_fits).
// Last, the deltas of the head loss SquaredErrorHeadLoss, 1,000 times 3.
// tests/golden/output_error/stdout.txt is this program's output;
// tests/output_error_sweep.rs does the same with the Rust networks.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "neuralnet.hpp"
#include "densehead.hpp"

static uint32_t gState;

static uint32_t nextU32()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

template<typename V>
static int64_t raw(const V& v)
{
    return static_cast<int64_t>(v.getValue());
}

template<typename V>
struct WideWeights
{
    static V generateRandomWeight()
    {
        typedef typename V::FullWidthValueType Raw;
        const int range = 4 * static_cast<int>(raw(tinymind::Constants<V>::one()));
        return V(static_cast<Raw>((rand() % (2 * range + 1)) - range));
    }
};

template<typename V>
static void absorb(uint32_t& hash, const V& v)
{
    const uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(v.getValue()));
    for (int b = 0; b < 4; ++b)
    {
        hash ^= static_cast<uint8_t>(bits >> (8 * b));
        hash *= 0x01000193u;
    }
}

template<typename NN>
static void reset(NN&, ...)
{
}

template<typename NN>
static auto reset(NN& nn, int) -> decltype(nn.resetState(), void())
{
    nn.resetState();
}

static const size_t IN = 2;

template<typename V, size_t OUT>
struct Tf
{
    typedef tinymind::FixedPointTransferFunctions<V, WideWeights<V>, tinymind::TanhActivationPolicy<V>,
                                                  tinymind::LinearActivationPolicy<V>, OUT> type;
};

template<typename V, size_t OUT, typename NN>
static void run(const char* kind, const char* format, const unsigned firstSeed)
{
    typedef typename V::FullWidthValueType Raw;
    const int one = static_cast<int>(raw(tinymind::Constants<V>::one()));
    const int64_t largest = raw(V(V::QFormatMaxValue()));
    const int64_t smallest = raw(V(V::QFormatMinValue()));
    uint32_t hash = 0x811C9DC5u;
    int farErrors = 0;
    int largestErrors = 0;
    int meansThatFit = 0;
    for (unsigned seed = firstSeed; seed < firstSeed + 64u; ++seed)
    {
        srand(seed);
        gState = seed;
        const std::unique_ptr<NN> nn(new NN());
        nn->setLearningRate(V(static_cast<Raw>(one / 8)));
        reset(*nn, 0);
        for (int step = 0; step < 6; ++step)
        {
            V x[IN];
            V t[OUT];
            V y[OUT];
            for (size_t i = 0; i < IN; ++i)
                x[i] = V(static_cast<Raw>(static_cast<int>((nextU32() >> 8) % static_cast<uint32_t>(2 * one)) - one));
            // Half of the steps have targets anywhere, the others closer to 0.
            const uint32_t closer = (nextU32() >> 8) % 2u;
            const int divisor = 1 << (closer * ((nextU32() >> 8) % 8u));
            for (size_t o = 0; o < OUT; ++o)
                t[o] = V(static_cast<Raw>(static_cast<Raw>(nextU32() >> (32 - 8 * sizeof(Raw))) / divisor));
            nn->feedForward(x);
            nn->getLearnedValues(y);
            const V error = nn->calculateError(t);
            absorb(hash, error);
            largestErrors += raw(error) == largest;
            // Whether the squares add up to more than the format holds and the
            // mean still fits.
            double squares = 0.0;
            for (size_t o = 0; o < OUT; ++o)
            {
                const double d = static_cast<double>(raw(t[o]) - raw(y[o])) / one;
                squares += d * d;
            }
            meansThatFit += (raw(error) < largest) && (squares * one > static_cast<double>(largest));
            for (size_t o = 0; o < OUT; ++o)
            {
                absorb(hash, y[o]);
                const int64_t difference = raw(t[o]) - raw(y[o]);
                farErrors += (difference > largest) || (difference < smallest);
            }
            nn->trainNetwork(t);
            nn->feedForward(x);
            nn->getLearnedValues(y);
            for (size_t o = 0; o < OUT; ++o)
                absorb(hash, y[o]);
        }
    }
    std::printf("%s %s outputs=%d far=%d largest=%d mean_fits=%d hash=0x%08X\n", kind, format, static_cast<int>(OUT), farErrors,
                largestErrors, meansThatFit, hash);
}

// The squared-error head loss on logits and targets anywhere in the format.
template<typename V>
static void runHead(const char* format)
{
    typedef typename V::FullWidthValueType Raw;
    gState = 601;
    uint32_t hash = 0x811C9DC5u;
    for (int k = 0; k < 1000; ++k)
    {
        V logits[3];
        V targets[3];
        V deltas[3];
        for (size_t o = 0; o < 3; ++o)
        {
            logits[o] = V(static_cast<Raw>(nextU32() >> (32 - 8 * sizeof(Raw))));
            targets[o] = V(static_cast<Raw>(nextU32() >> (32 - 8 * sizeof(Raw))));
        }
        tinymind::SquaredErrorHeadLoss<V>::outputDeltas(logits, targets, deltas, 3);
        for (size_t o = 0; o < 3; ++o)
            absorb(hash, deltas[o]);
    }
    std::printf("head %s hash=0x%08X\n", format, hash);
}

template<typename V>
static void runAll(const char* format)
{
    using namespace tinymind;
    typedef typename Tf<V, 1>::type One;
    typedef typename Tf<V, 3>::type Three;
    run<V, 1, NeuralNetwork<V, IN, HiddenLayers<4>, 1, One> >("mlp", format, 1);
    run<V, 3, NeuralNetwork<V, IN, HiddenLayers<4>, 3, Three> >("mlp", format, 101);
    run<V, 3, NeuralNetwork<V, IN, HiddenLayers<4, 5>, 3, Three> >("deep", format, 201);
    run<V, 3, ElmanNeuralNetwork<V, IN, 4, 3, Three> >("elman", format, 301);
    run<V, 3, GruNeuralNetwork<V, IN, HiddenLayers<4>, 3, Three> >("gru", format, 401);
    run<V, 3, LstmNeuralNetwork<V, IN, HiddenLayers<4>, 3, Three> >("lstm", format, 501);
    runHead<V>(format);
}

int main()
{
    using namespace tinymind;
    runAll<QValue<8, 8, true> >("q8.8");
    runAll<QValue<16, 16, true> >("q16.16");
    runAll<QValue<8, 8, true, RoundUpPolicy> >("q8.8r");
    runAll<QValue<8, 8, true, TruncatePolicy, MinMaxSaturatePolicy> >("q8.8s");
    return 0;
}
