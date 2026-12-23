// tinymind's recurrent networks other than the LSTM (lstm_sweep.cpp covers
// it): ElmanNeuralNetwork and GruNeuralNetwork trained on short sequences, in Q16.16 and Q8.8 with
// truncating and round-up multiplies, with tanh or ReLU hidden activations,
// sigmoid or linear outputs, gradient clipping, the Adam optimizer, and L2
// weight decay with a step-decay learning-rate schedule. Weights come from
// glibc rand() as tinymind's examples draw them; inputs from an LCG.
//
// Each run feeds sequences of 1 to 12 steps, calling resetState() before each
// one. After every step it computes the error, trains unless the error is
// within zero tolerance or the step is a multiple of 7 (so some steps only
// feed forward and the recurrent state carries on untrained), and an FNV-1a
// hash absorbs the outputs and every weight: input -> hidden (by input, then
// connection), the input bias, recurrent -> hidden, hidden -> output and the
// hidden bias. tests/golden/rnn/stdout.txt is this program's output;
// tests/rnn_sweep.rs runs the same sequences with the Rust networks.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "neuralnet.hpp"
#include "gradientClipping.hpp"
#include "adam.hpp"
#include "weightDecay.hpp"
#include "learningRateSchedule.hpp"

static uint32_t gState;

static uint32_t nextU32()
{
    gState = gState * 1664525u + 1013904223u;
    return gState;
}

// An asymmetric clip range [MinRaw, MaxRaw] (raw values), tested in
// GradientClipByValue's order.
template<typename ValueType, long long MinRaw, long long MaxRaw>
struct AsymmetricClip
{
    static ValueType clip(const ValueType& gradient)
    {
        static const ValueType maxValue(static_cast<typename ValueType::FullWidthValueType>(MaxRaw));
        static const ValueType minValue(static_cast<typename ValueType::FullWidthValueType>(MinRaw));
        if (gradient > maxValue)
        {
            return maxValue;
        }
        else if (gradient < minValue)
        {
            return minValue;
        }
        return gradient;
    }
};

template<typename ValueType>
struct QuarterWeights
{
    // har_activity's generator: symmetric in [-0.25, 0.25], computed in int.
    static ValueType generateRandomWeight()
    {
        typedef typename ValueType::FullWidthValueType Raw;
        const int quarter = static_cast<int>(tinymind::Constants<ValueType>::one().getValue()) / 4;
        return ValueType(static_cast<Raw>((rand() % (2 * quarter + 1)) - quarter));
    }
};

template<typename ValueType>
static void absorb(uint32_t& hash, const ValueType& v)
{
    const uint32_t raw = static_cast<uint32_t>(static_cast<int32_t>(v.getValue()));
    for (int b = 0; b < 4; ++b)
    {
        hash ^= static_cast<uint8_t>(raw >> (8 * b));
        hash *= 0x01000193u;
    }
}

// The network kinds. Gates is the number of connections each source has per
// hidden neuron (C++ GateConnectionCount).
struct Elman
{
    static const size_t Gates = 1;
    template<typename V, size_t IN, size_t HID, size_t OUT, typename TF>
    struct Net
    {
        typedef tinymind::ElmanNeuralNetwork<V, IN, HID, OUT, TF> type;
    };
};

// GRU cells use sigmoid gates and a tanh candidate whatever the transfer
// functions' hidden activation, so the runs below that name ReLU train the
// same GRU as tanh would with those weights.
struct Gru
{
    static const size_t Gates = 3;
    template<typename V, size_t IN, size_t HID, size_t OUT, typename TF>
    struct Net
    {
        typedef tinymind::GruNeuralNetwork<V, IN, tinymind::HiddenLayers<HID>, OUT, TF> type;
    };
};

template<typename Kind, typename NN, size_t IN, size_t HID, size_t OUT>
static void absorbWeights(NN& nn, uint32_t& hash)
{
    for (size_t i = 0; i < IN; ++i)
        for (size_t c = 0; c < Kind::Gates * HID; ++c)
            absorb(hash, nn.getInputLayerWeightForNeuronAndConnection(i, c));
    for (size_t c = 0; c < Kind::Gates * HID; ++c)
        absorb(hash, nn.getInputLayerBiasNeuronWeightForConnection(c));
    for (size_t j = 0; j < HID; ++j)
        for (size_t c = 0; c < Kind::Gates * HID; ++c)
            absorb(hash, nn.getRecurrentLayer().getWeightForNeuronAndConnection(j, c));
    for (size_t j = 0; j < HID; ++j)
        for (size_t o = 0; o < OUT; ++o)
            absorb(hash, nn.getHiddenLayerWeightForNeuronAndConnection(0, j, o));
    for (size_t o = 0; o < OUT; ++o)
        absorb(hash, nn.getHiddenLayerBiasNeuronWeightForConnection(0, o));
}

// Inputs in [-1, 1). Targets need the previous step: output 0 is 1 when the
// previous step's first input was positive, output 1 when the sign of the
// first input changed, output k >= 2 when input k % IN is above the previous
// first input. With a linear output the targets are scaled by `targetScale`.
template<typename ValueType, size_t IN, size_t OUT>
static void sample(ValueType (&x)[IN], ValueType (&t)[OUT], int& previous, const int one, const int targetScale)
{
    typedef typename ValueType::FullWidthValueType Raw;
    int v[IN];
    for (size_t i = 0; i < IN; ++i)
    {
        v[i] = static_cast<int>((nextU32() >> 8) % static_cast<uint32_t>(2 * one)) - one;
        x[i] = ValueType(static_cast<Raw>(v[i]));
    }
    for (size_t o = 0; o < OUT; ++o)
    {
        int bit;
        if (o == 0)
            bit = previous > 0;
        else if (o == 1)
            bit = (previous > 0) != (v[0] > 0);
        else
            bit = v[o % IN] > previous;
        t[o] = ValueType(static_cast<Raw>(bit * one * targetScale));
    }
    previous = v[0];
}

template<typename Kind, typename ValueType, template<typename> class Hidden, template<typename> class Output,
         size_t IN, size_t HID, size_t OUT, typename Clip, typename Opt = tinymind::NullOptimizerPolicy<ValueType>,
         typename Decay = tinymind::NullWeightDecayPolicy<ValueType>,
         typename Schedule = tinymind::FixedLearningRatePolicy<ValueType> >
static void run(const char* name, const unsigned seed, const int steps, const int lrRaw, const int targetScale)
{
    typedef typename ValueType::FullWidthValueType Raw;
    typedef tinymind::FixedPointTransferFunctions<ValueType, QuarterWeights<ValueType>, Hidden<ValueType>,
                                                  Output<ValueType>, OUT,
                                                  tinymind::DefaultNetworkInitializer<ValueType>,
                                                  tinymind::MeanSquaredErrorCalculator<ValueType, OUT>,
                                                  tinymind::ZeroToleranceCalculator<ValueType>, Clip,
                                                  Decay, Schedule, Opt> TF;
    typedef typename Kind::template Net<ValueType, IN, HID, OUT, TF>::type NN;

    const int one = static_cast<int>(tinymind::Constants<ValueType>::one().getValue());
    srand(seed);
    static NN nn;
    if (lrRaw != 0)
    {
        nn.setLearningRate(ValueType(static_cast<Raw>(lrRaw)));
    }
    gState = seed;
    uint32_t hash = 0x811C9DC5u;
    ValueType x[IN];
    ValueType t[OUT];
    ValueType y[OUT];
    int step = 0;
    int trained = 0;
    while (step < steps)
    {
        const int length = 1 + static_cast<int>((nextU32() >> 8) % 12u);
        int previous = 0;
        nn.resetState();
        for (int k = 0; k < length && step < steps; ++k)
        {
            ++step;
            sample<ValueType, IN, OUT>(x, t, previous, one, targetScale);
            nn.feedForward(x);
            const ValueType error = nn.calculateError(t);
            if (step % 7 != 0 && !TF::isWithinZeroTolerance(error))
            {
                nn.trainNetwork(t);
                ++trained;
            }
            nn.getLearnedValues(y);
            for (size_t o = 0; o < OUT; ++o)
                absorb(hash, y[o]);
            absorbWeights<Kind, NN, IN, HID, OUT>(nn, hash);
            if (step % 250 == 0)
            {
                std::printf("%s step=%d trained=%d error=%d hash=0x%08X\n", name, step, trained,
                            static_cast<int>(error.getValue()), hash);
            }
        }
    }
}

template<typename Kind>
static void runAll(const char* kind)
{
    typedef tinymind::QValue<16, 16, true> Q16;
    typedef tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> Q16r;
    typedef tinymind::QValue<8, 8, true> Q8;
    typedef tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy> Q8r;
    typedef tinymind::AdamOptimizer<Q16, 0, 58982, 0, 65470, 0, 16> Adam16;
    typedef tinymind::AdamOptimizer<Q16r, 0, 58982, 0, 65470, 0, 16> Adam16r;
    char name[128];
#define NAME(s) (std::snprintf(name, sizeof(name), "%s %s", kind, s), name)

    // elman_temporal_xor's network: 1 input, 8 hidden, 1 sigmoid output,
    // round-up Q16.16, clipped, learning rate 0.1.
    run<Kind, Q16r, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 1, 8, 1,
        tinymind::GradientClipByValue<Q16r> >(NAME("q16.16r 1-8-1 tanh/sigmoid clip[-1,1]"), 1, 2000, 6553, 1);
    run<Kind, Q16, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 2, 6, 3,
        tinymind::NullGradientClippingPolicy<Q16> >(NAME("q16.16 2-6-3 tanh/sigmoid"), 2, 2000, 0, 1);
    run<Kind, Q16, tinymind::ReluActivationPolicy, tinymind::LinearActivationPolicy, 2, 5, 2,
        tinymind::GradientClipByValue<Q16> >(NAME("q16.16 2-5-2 relu/linear clip[-1,1]"), 3, 2000, 1 << 10, 3);
    run<Kind, Q8, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 2, 4, 2,
        tinymind::GradientClipByValue<Q8> >(NAME("q8.8 2-4-2 tanh/sigmoid clip[-1,1]"), 4, 2000, 0, 1);
    run<Kind, Q8r, tinymind::ReluActivationPolicy, tinymind::SigmoidActivationPolicy, 3, 6, 3,
        AsymmetricClip<Q8r, -384, 640> >(NAME("q8.8r 3-6-3 relu/sigmoid clip[-1.5,2.5]"), 5, 2000, 0, 1);
    run<Kind, Q8r, tinymind::TanhActivationPolicy, tinymind::LinearActivationPolicy, 2, 3, 2,
        tinymind::NullGradientClippingPolicy<Q8r> >(NAME("q8.8r 2-3-2 tanh/linear"), 6, 2000, 0, 2);
    run<Kind, Q16, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 1, 1, 1,
        tinymind::NullGradientClippingPolicy<Q16> >(NAME("q16.16 1-1-1 tanh/sigmoid"), 7, 1000, 0, 1);
    run<Kind, Q16, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 2, 4, 2,
        tinymind::NullGradientClippingPolicy<Q16>, Adam16>(NAME("q16.16 2-4-2 tanh/sigmoid adam"), 8, 2000, 1 << 11, 1);
    // Weight decay and a step-decay schedule: lambda 655/65536 = 0.01 and 0.8
    // every 300 steps; tinymind's L2WeightDecay (66) with 0.9 every 400 under
    // Adam, round-up.
    run<Kind, Q16, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 2, 6, 3,
        tinymind::NullGradientClippingPolicy<Q16>, tinymind::NullOptimizerPolicy<Q16>,
        tinymind::L2WeightDecay<Q16, 0, 655>, tinymind::StepDecaySchedule<Q16, 300, 0, 52429> >(
        NAME("q16.16 2-6-3 tanh/sigmoid decay schedule"), 9, 2000, 0, 1);
    run<Kind, Q16r, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 2, 4, 2,
        tinymind::NullGradientClippingPolicy<Q16r>, Adam16r, tinymind::L2WeightDecay<Q16r>,
        tinymind::StepDecaySchedule<Q16r, 400> >(NAME("q16.16r 2-4-2 tanh/sigmoid adam decay schedule"), 10, 2000,
                                                 1 << 11, 1);
#undef NAME
}

// The inference-only Elman network (IsTrainable = false), loaded with random
// weights through its setters: weights and inputs in [-spanOnes, spanOnes),
// sequences of 1 to 12 steps, every output hashed.
template<typename ValueType, template<typename> class Hidden, template<typename> class Output,
         size_t IN, size_t HID, size_t OUT>
static void runInference(const char* name, const uint32_t seed, const int spanOnes)
{
    typedef typename ValueType::FullWidthValueType Raw;
    typedef tinymind::FixedPointTransferFunctions<ValueType, QuarterWeights<ValueType>, Hidden<ValueType>,
                                                  Output<ValueType>, OUT> TF;
    typedef tinymind::ElmanNeuralNetwork<ValueType, IN, HID, OUT, TF, false> NN;

    const int one = static_cast<int>(tinymind::Constants<ValueType>::one().getValue());
    const int span = spanOnes * one;
    static NN nn;
    gState = seed;
    uint32_t hash = 0x811C9DC5u;
    auto value = [&]() {
        return ValueType(static_cast<Raw>(static_cast<int>((nextU32() >> 8) % static_cast<uint32_t>(2 * span)) - span));
    };
    for (int trial = 0; trial < 4; ++trial)
    {
        for (size_t i = 0; i < IN; ++i)
            for (size_t h = 0; h < HID; ++h)
                nn.setInputLayerWeightForNeuronAndConnection(i, h, value());
        for (size_t h = 0; h < HID; ++h)
            nn.setInputLayerBiasWeightForConnection(h, value());
        for (size_t j = 0; j < HID; ++j)
            for (size_t h = 0; h < HID; ++h)
                nn.getRecurrentLayer().setWeightForNeuronAndConnection(j, h, value());
        for (size_t h = 0; h < HID; ++h)
            for (size_t o = 0; o < OUT; ++o)
                nn.setHiddenLayerWeightForNeuronAndConnection(0, h, o, value());
        for (size_t o = 0; o < OUT; ++o)
            nn.setHiddenLayerBiasNeuronWeightForConnection(0, o, value());
        for (int sequence = 0; sequence < 40; ++sequence)
        {
            const int length = 1 + static_cast<int>((nextU32() >> 8) % 12u);
            nn.resetState();
            for (int k = 0; k < length; ++k)
            {
                ValueType x[IN];
                ValueType y[OUT];
                for (size_t i = 0; i < IN; ++i)
                    x[i] = value();
                nn.feedForward(x);
                nn.getLearnedValues(y);
                for (size_t o = 0; o < OUT; ++o)
                    absorb(hash, y[o]);
            }
        }
        std::printf("inference elman %s trial=%d hash=0x%08X\n", name, trial, hash);
    }
}

static void runAllInference()
{
    typedef tinymind::QValue<16, 16, true> Q16;
    typedef tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> Q16r;
    typedef tinymind::QValue<8, 8, true> Q8;
    typedef tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy> Q8r;

    // elman_vowels' two networks, then other shapes, activations and policies.
    runInference<Q8r, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 12, 16, 9>(
        "q8.8r 12-16-9 tanh/sigmoid", 1, 1);
    runInference<Q16r, tinymind::TanhActivationPolicy, tinymind::SigmoidActivationPolicy, 12, 16, 9>(
        "q16.16r 12-16-9 tanh/sigmoid", 2, 1);
    runInference<Q16, tinymind::TanhActivationPolicy, tinymind::LinearActivationPolicy, 2, 5, 3>(
        "q16.16 2-5-3 tanh/linear", 3, 2);
    // Q8.8 sums that wrap.
    runInference<Q8, tinymind::ReluActivationPolicy, tinymind::LinearActivationPolicy, 3, 6, 2>(
        "q8.8 3-6-2 relu/linear", 4, 8);
}

int main()
{
    runAll<Elman>("elman");
    runAll<Gru>("gru");
    runAllInference();
    return 0;
}
