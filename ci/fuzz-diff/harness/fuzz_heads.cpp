/*
 * Fuzz harness for tinymind (C++)'s on-device training pieces outside int8
 * and its decision trees: the fine-tuning heads (cpp/densehead.hpp,
 * cpp/prototypehead.hpp), the training controls (cpp/learningRateSchedule.hpp,
 * cpp/earlyStopping.hpp, cpp/teacherForcing.hpp), small NeuralNetworks
 * trained with L2 weight decay and a step-decay schedule under SGD, Adam and
 * RMSprop (cpp/neuralnet.hpp, cpp/weightDecay.hpp, cpp/adam.hpp,
 * cpp/rmsprop.hpp), and the tree walk, QDecisionTree and QGBDT
 * (cpp/qtree.hpp). Written for tinymind-rs's differential fuzzer in
 * tinymind (C++)'s harness style: scripts/fuzz-diff.sh builds it with
 * diff_main.cpp, and ci/fuzz-diff/src/heads.rs runs the same bytes through
 * `tinymind::head`, `tinymind::training`, `tinymind::NeuralNetwork` and
 * `tinymind::tree`. Every output goes to tinymind_fuzz::emit, and the two
 * digests must be equal.
 *
 * Shapes, value types and the policies' constants are template parameters
 * on both sides, so the harness holds a fixed table of configurations
 * (kConfigs below; heads.rs lists the same ones in the same order) and the
 * first input byte picks one.
 *
 * Values: Q16.16 as a raw int32 (4 bytes), Q8.8 as a raw int16 (2 bytes);
 * float and double, when the configuration's flag byte has bit 0 set, as
 * raw IEEE bits (4 or 8 bytes), else as an int32 / 65536 (4 bytes).
 * Input, every multi-byte field little-endian:
 *
 *   0      configuration, modulo the table size
 *   1..    per kind:
 *
 *   tree<In, Thresh, Nodes, Features> (QDecisionTree): the nodes (feature
 *          int16, threshold Thresh, left and right int16, leaf value
 *          int32), then the input count (byte, % 8 + 1) and per input the
 *          features (Features In), a root (uint16) and a walk bound (byte):
 *          predict() and walkQTree(root, bound) are emitted
 *
 *   gbdt<In, Thresh, Trees, Classes, Nodes, Features> (QGBDT): the nodes,
 *          the tree roots and classes (Trees int16 each), a flag byte (& 1:
 *          Classes base scores follow, int32 each), the input count and per
 *          input the features: forward() and predict()
 *
 *   dense<V, In, Out, Loss> (DenseHead): flags, the weights (Out x In) and
 *          biases, the learning rate, the operation count (byte, % 24),
 *          then per operation a kind byte (% 8: forward and predict;
 *          trainClass (class byte); train (targets); the steps one by one
 *          (forward, outputDeltas, backward, update); the softmax's
 *          probabilities of given logits; clear(); loadWeights(); a new
 *          learning rate; bit 7: input deltas wanted) and its operands.
 *          Every parameter is emitted at the end
 *
 *   prototype<V, In, Classes, Distance> (PrototypeHead): flags, the
 *          operation count (byte, % 32), then per operation a kind byte
 *          (% 7: learn, forget, setMaximumCount, setPrototype, predict and
 *          every distance, clear, the counts) and its operands. Every
 *          prototype, count and the cap are emitted at the end
 *
 *   schedule<V, Interval, Factor, Patience> (StepDecaySchedule and
 *          EarlyStopping): the operation count (byte, % 64), then per
 *          operation a kind byte (% 4: step(rate), shouldStop(error),
 *          reset(), initialize()) and its value
 *
 *   stopping<V, Patience> (EarlyStopping on float or double): flags, the
 *          operation count, then per operation a kind byte (% 2:
 *          shouldStop(error), reset())
 *
 *   sampling (ScheduledSampling): the srand() seed (4 bytes), the decay
 *          steps (4 bytes), the operation count (byte, % 64), then per
 *          operation a kind byte (% 4: selectInput of two int32, step(),
 *          reset(), the ratio and the step); the next rand() at the end
 *
 *   mlp<...> (NeuralNetwork with HiddenLayers): every initial weight in
 *          the order the network draws them (its RandomNumberGenerator
 *          policy reads them from the input), the learning rate, the step
 *          count (byte, % 6 + 1), then per step the inputs and targets:
 *          the error, the outputs, the learning rate and every weight are
 *          emitted after each training step
 *
 * The contract the C++ needs, which the decoding enforces: tree features
 * below Features, and children, roots and classes inside their tables
 * (anything else is an out-of-bounds read); a QGBDT's leaf values and base
 * scores within (2^31 - 1) / (Trees + 1), so that no class's sum
 * overflows int32; a PrototypeHead's class indices below Classes. Q-format
 * arithmetic wraps (WrapPolicy works in the unsigned type), float
 * arithmetic has no undefined behaviour, and a QValue division by zero is
 * defined, so every value is allowed. A NaN is emitted as one canonical
 * NaN. Reads past the end return 0.
 *
 * Copyright (c) 2026 Dan McLeran. MIT (see LICENSE).
 */
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#define TINYMIND_ENABLE_FLOAT 1
#define TINYMIND_ENABLE_STD 1
#define TINYMIND_ENABLE_HOSTED_RAND 1
#define TINYMIND_USE_EXP_16_16 1
#define TINYMIND_USE_EXP_8_8 1
#define TINYMIND_USE_TANH_16_16 1
#define TINYMIND_USE_TANH_8_8 1
#define TINYMIND_USE_SIGMOID_16_16 1
#define TINYMIND_USE_SIGMOID_8_8 1
#include "fuzz_check.hpp"
#include "qformat.hpp"
#include "activationFunctions.hpp"
#include "fixedPointTransferFunctions.hpp"
#include "neuralnet.hpp"
#include "adam.hpp"
#include "rmsprop.hpp"
#include "weightDecay.hpp"
#include "learningRateSchedule.hpp"
#include "earlyStopping.hpp"
#include "teacherForcing.hpp"
#include "densehead.hpp"
#include "prototypehead.hpp"
#include "qtree.hpp"
// The activation and exp tables, built here rather than linked: the
// script compiles one translation unit.
#include "lookupTables.cpp"

namespace {

typedef tinymind::QValue<16, 16, true> Q16;
typedef tinymind::QValue<8, 8, true> Q8;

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

    int32_t i32()
    {
        return static_cast<int32_t>(u32());
    }

    uint64_t u64()
    {
        const uint64_t lo = u32();
        const uint64_t hi = u32();
        return lo | (hi << 32);
    }
};

// Byte by byte, so the digest does not depend on the host's byte order.
void emitU32(uint32_t v)
{
    const uint8_t b[4] = {static_cast<uint8_t>(v), static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v >> 16),
                          static_cast<uint8_t>(v >> 24)};
    tinymind_fuzz::emit(b, 4);
}

void emitU64(uint64_t v)
{
    emitU32(static_cast<uint32_t>(v));
    emitU32(static_cast<uint32_t>(v >> 32));
}

// One value type: how a value is read and emitted.
template<typename V>
struct VT;

template<>
struct VT<Q16>
{
    static Q16 read(ByteReader& br, bool)
    {
        Q16 v;
        v.setValue(br.i32());
        return v;
    }
    static Q16 fromRaw(int32_t raw)
    {
        Q16 v;
        v.setValue(raw);
        return v;
    }
    static void emit(const Q16& v)
    {
        emitU32(static_cast<uint32_t>(v.getValue()));
    }
};

template<>
struct VT<Q8>
{
    static Q8 read(ByteReader& br, bool)
    {
        Q8 v;
        v.setValue(br.i16());
        return v;
    }
    static Q8 fromRaw(int32_t raw)
    {
        Q8 v;
        v.setValue(static_cast<int16_t>(raw));
        return v;
    }
    static void emit(const Q8& v)
    {
        emitU32(static_cast<uint32_t>(static_cast<int32_t>(v.getValue())));
    }
};

template<>
struct VT<float>
{
    static float read(ByteReader& br, bool raw)
    {
        const uint32_t bits = br.u32();
        if (!raw)
        {
            return static_cast<float>(static_cast<int32_t>(bits)) / 65536.0f;
        }
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
    static void emit(const float& f)
    {
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        emitU32(std::isnan(f) ? 0x7FC00000u : bits);
    }
};

template<>
struct VT<double>
{
    static double read(ByteReader& br, bool raw)
    {
        if (!raw)
        {
            return static_cast<double>(br.i32()) / 65536.0;
        }
        const uint64_t bits = br.u64();
        double d;
        std::memcpy(&d, &bits, 8);
        return d;
    }
    static void emit(const double& d)
    {
        uint64_t bits;
        std::memcpy(&bits, &d, 8);
        emitU64(std::isnan(d) ? 0x7FF8000000000000ull : bits);
    }
};

// Tree thresholds and inputs, by storage type.
template<typename T>
T readStorage(ByteReader& br);

template<>
int8_t readStorage<int8_t>(ByteReader& br)
{
    return br.i8();
}

template<>
uint8_t readStorage<uint8_t>(ByteReader& br)
{
    return br.u8();
}

template<>
int16_t readStorage<int16_t>(ByteReader& br)
{
    return br.i16();
}

// Nodes with features below Features and children inside the pool. A
// leaf's other fields are never read.
template<typename Thresh, std::size_t Nodes, std::size_t Features>
void readNodes(ByteReader& br, tinymind::QTreeNode<Thresh>* nodes, int32_t leafLimit)
{
    for (std::size_t k = 0; k < Nodes; ++k)
    {
        tinymind::QTreeNode<Thresh>& node = nodes[k];
        node.feature = br.i16();
        node.threshold = readStorage<Thresh>(br);
        node.left = br.i16();
        node.right = br.i16();
        const int32_t leaf = br.i32();
        node.leaf_value = (leaf > leafLimit) ? leafLimit : ((leaf < -leafLimit) ? -leafLimit : leaf);
        if (node.feature >= 0)
        {
            node.feature = static_cast<int16_t>(node.feature % static_cast<int16_t>(Features));
            node.left = static_cast<int16_t>(static_cast<uint16_t>(node.left) % Nodes);
            node.right = static_cast<int16_t>(static_cast<uint16_t>(node.right) % Nodes);
        }
    }
}

template<typename In, typename Thresh, std::size_t Nodes, std::size_t Features>
void tree(ByteReader& br)
{
    tinymind::QTreeNode<Thresh> nodes[Nodes];
    readNodes<Thresh, Nodes, Features>(br, nodes, INT32_MAX);
    const tinymind::QDecisionTree<In, Thresh, Nodes, Features> model = {nodes};
    const std::size_t inputs = br.u8() % 8u + 1u;
    for (std::size_t k = 0; k < inputs; ++k)
    {
        In x[Features];
        for (std::size_t f = 0; f < Features; ++f)
        {
            x[f] = readStorage<In>(br);
        }
        emitU32(static_cast<uint32_t>(model.predict(x)));
        const int16_t root = static_cast<int16_t>(br.u16() % Nodes);
        const std::size_t bound = br.u8();
        emitU32(static_cast<uint32_t>(tinymind::walkQTree<In, Thresh>(nodes, root, x, bound)));
    }
}

template<typename In, typename Thresh, std::size_t Trees, std::size_t Classes, std::size_t Nodes,
         std::size_t Features>
void gbdt(ByteReader& br)
{
    const int32_t limit = static_cast<int32_t>(INT32_MAX / static_cast<int32_t>(Trees + 1));
    tinymind::QTreeNode<Thresh> nodes[Nodes];
    readNodes<Thresh, Nodes, Features>(br, nodes, limit);
    int16_t roots[Trees];
    int16_t classes[Trees];
    for (std::size_t t = 0; t < Trees; ++t)
    {
        roots[t] = static_cast<int16_t>(br.u16() % Nodes);
    }
    for (std::size_t t = 0; t < Trees; ++t)
    {
        classes[t] = static_cast<int16_t>(br.u16() % Classes);
    }
    int32_t base[Classes];
    const bool hasBase = (br.u8() & 1u) != 0;
    if (hasBase)
    {
        for (std::size_t c = 0; c < Classes; ++c)
        {
            const int32_t v = br.i32();
            base[c] = (v > limit) ? limit : ((v < -limit) ? -limit : v);
        }
    }
    const tinymind::QGBDT<In, Thresh, Trees, Classes, Nodes, Features> model = {nodes, roots, classes,
                                                                                 hasBase ? base : nullptr};
    const std::size_t inputs = br.u8() % 8u + 1u;
    for (std::size_t k = 0; k < inputs; ++k)
    {
        In x[Features];
        for (std::size_t f = 0; f < Features; ++f)
        {
            x[f] = readStorage<In>(br);
        }
        int32_t logits[Classes];
        model.forward(x, logits);
        for (std::size_t c = 0; c < Classes; ++c)
        {
            emitU32(static_cast<uint32_t>(logits[c]));
        }
        emitU32(static_cast<uint32_t>(model.predict(x)));
    }
}

template<typename V, std::size_t N>
void readValues(ByteReader& br, bool raw, V (&values)[N])
{
    for (std::size_t k = 0; k < N; ++k)
    {
        values[k] = VT<V>::read(br, raw);
    }
}

template<typename V, std::size_t N>
void emitValues(const V (&values)[N])
{
    for (std::size_t k = 0; k < N; ++k)
    {
        VT<V>::emit(values[k]);
    }
}

template<typename V, std::size_t In, std::size_t Out, typename Head>
void readHead(ByteReader& br, bool raw, Head& head)
{
    V weights[In * Out];
    V biases[Out];
    readValues(br, raw, weights);
    readValues(br, raw, biases);
    head.loadWeights(weights, biases);
}

template<typename V, std::size_t In, std::size_t Out, template<typename> class Loss>
void dense(ByteReader& br)
{
    typedef tinymind::DenseHead<V, In, Out, Loss<V> > Head;
    const bool raw = (br.u8() & 1u) != 0;
    Head head;
    readHead<V, In, Out>(br, raw, head);
    V rate = VT<V>::read(br, raw);
    const std::size_t ops = br.u8() % 24u;
    for (std::size_t op = 0; op < ops; ++op)
    {
        const uint8_t kind = br.u8();
        const bool wantDeltas = (kind & 0x80u) != 0;
        V input[In];
        V deltas[In];
        for (std::size_t i = 0; i < In; ++i)
        {
            deltas[i] = V();
        }
        switch (kind % 8u)
        {
        case 0:
        {
            readValues(br, raw, input);
            V logits[Out];
            head.forward(input, logits);
            emitValues(logits);
            emitU32(static_cast<uint32_t>(head.predict(input)));
            break;
        }
        case 1:
        {
            const std::size_t classIndex = br.u8();
            readValues(br, raw, input);
            emitU32(static_cast<uint32_t>(head.trainClass(input, classIndex, rate, wantDeltas ? deltas : nullptr)));
            if (wantDeltas)
            {
                emitValues(deltas);
            }
            break;
        }
        case 2:
        {
            V targets[Out];
            readValues(br, raw, input);
            readValues(br, raw, targets);
            emitU32(static_cast<uint32_t>(head.train(input, targets, rate, wantDeltas ? deltas : nullptr)));
            if (wantDeltas)
            {
                emitValues(deltas);
            }
            break;
        }
        case 3:
        {
            V targets[Out];
            V logits[Out];
            V outputDeltas[Out];
            readValues(br, raw, input);
            readValues(br, raw, targets);
            head.forward(input, logits);
            head.outputDeltas(logits, targets, outputDeltas);
            head.backward(outputDeltas, deltas);
            head.update(outputDeltas, input, rate);
            emitValues(logits);
            emitValues(outputDeltas);
            emitValues(deltas);
            break;
        }
        case 4:
        {
            V logits[Out];
            V probabilities[Out];
            readValues(br, raw, logits);
            tinymind::SoftmaxCrossEntropyHeadLoss<V>::probabilities(logits, probabilities, Out);
            emitValues(probabilities);
            break;
        }
        case 5:
            head.clear();
            break;
        case 6:
            readHead<V, In, Out>(br, raw, head);
            break;
        default:
            rate = VT<V>::read(br, raw);
            break;
        }
    }
    for (std::size_t o = 0; o < Out; ++o)
    {
        for (std::size_t i = 0; i < In; ++i)
        {
            VT<V>::emit(head.getWeight(o, i));
        }
        VT<V>::emit(head.getBias(o));
    }
}

template<typename V, std::size_t In, std::size_t Classes, template<typename> class Distance>
void prototype(ByteReader& br)
{
    typedef tinymind::PrototypeHead<V, In, Classes, Distance<V> > Head;
    const bool raw = (br.u8() & 1u) != 0;
    Head head;
    const std::size_t ops = br.u8() % 32u;
    for (std::size_t op = 0; op < ops; ++op)
    {
        const uint8_t kind = br.u8();
        V input[In];
        switch (kind % 7u)
        {
        case 0:
        {
            const std::size_t classIndex = br.u8() % Classes;
            readValues(br, raw, input);
            head.learn(input, classIndex);
            break;
        }
        case 1:
            head.forget(br.u8() % Classes);
            break;
        case 2:
            head.setMaximumCount(br.u16());
            emitU32(head.getMaximumCount());
            break;
        case 3:
        {
            const std::size_t classIndex = br.u8() % Classes;
            readValues(br, raw, input);
            head.setPrototype(classIndex, input, br.u16());
            break;
        }
        case 4:
            readValues(br, raw, input);
            emitU32(static_cast<uint32_t>(head.predict(input)));
            for (std::size_t c = 0; c < Classes; ++c)
            {
                VT<V>::emit(head.distance(input, c));
            }
            break;
        case 5:
            head.clear();
            break;
        default:
            for (std::size_t c = 0; c < Classes; ++c)
            {
                emitU32(head.getCount(c));
            }
            break;
        }
    }
    for (std::size_t c = 0; c < Classes; ++c)
    {
        for (std::size_t i = 0; i < In; ++i)
        {
            VT<V>::emit(head.getPrototype(c, i));
        }
        emitU32(head.getCount(c));
    }
    emitU32(head.getMaximumCount());
}

template<typename V, std::size_t Interval, int FactorInteger, unsigned long long FactorFraction,
         std::size_t Patience>
void schedule(ByteReader& br)
{
    tinymind::StepDecaySchedule<V, Interval, FactorInteger, FactorFraction> decay;
    tinymind::EarlyStopping<V, Patience> stopper;
    const std::size_t ops = br.u8() % 64u;
    for (std::size_t op = 0; op < ops; ++op)
    {
        switch (br.u8() % 4u)
        {
        case 0:
            VT<V>::emit(decay.step(VT<V>::read(br, false)));
            break;
        case 1:
            emitU32(stopper.shouldStop(VT<V>::read(br, false)) ? 1u : 0u);
            emitU32(static_cast<uint32_t>(stopper.getPatienceCounter()));
            VT<V>::emit(stopper.getBestError());
            break;
        case 2:
            stopper.reset();
            break;
        default:
            decay.initialize(VT<V>::read(br, false));
            break;
        }
    }
}

template<typename V, std::size_t Patience>
void stopping(ByteReader& br)
{
    const bool raw = (br.u8() & 1u) != 0;
    tinymind::EarlyStopping<V, Patience> stopper;
    const std::size_t ops = br.u8() % 64u;
    for (std::size_t op = 0; op < ops; ++op)
    {
        if ((br.u8() % 2u) == 0)
        {
            emitU32(stopper.shouldStop(VT<V>::read(br, raw)) ? 1u : 0u);
            emitU32(static_cast<uint32_t>(stopper.getPatienceCounter()));
            VT<V>::emit(stopper.getBestError());
        }
        else
        {
            stopper.reset();
        }
    }
}

void sampling(ByteReader& br)
{
    srand(br.u32());
    tinymind::ScheduledSampling<int32_t> sampler(br.u32());
    const std::size_t ops = br.u8() % 64u;
    for (std::size_t op = 0; op < ops; ++op)
    {
        switch (br.u8() % 4u)
        {
        case 0:
        {
            const int32_t truth = br.i32();
            const int32_t prediction = br.i32();
            emitU32(static_cast<uint32_t>(sampler.selectInput(truth, prediction)));
            break;
        }
        case 1:
            sampler.step();
            break;
        case 2:
            sampler.reset();
            break;
        default:
            VT<double>::emit(sampler.getTeacherForcingRatio());
            emitU64(sampler.getCurrentStep());
            break;
        }
    }
    emitU32(static_cast<uint32_t>(rand()));
}

// The network's RandomNumberGeneratorPolicy: its initial weights come from
// the input, in the order the network draws them.
ByteReader* gWeights = nullptr;

template<typename V>
struct InputWeights
{
    static V generateRandomWeight()
    {
        return VT<V>::read(*gWeights, false);
    }
};

template<typename V>
void emitValue(const V& v)
{
    VT<V>::emit(v);
}

// Every weight, in layer order: input -> first hidden (by source, then the
// bias), then each hidden layer -> the next layer.
template<typename NN, typename V, std::size_t In, std::size_t L>
void emitWeights(NN& nn, const std::size_t (&sizes)[L], const std::size_t out)
{
    for (std::size_t i = 0; i < In; ++i)
        for (std::size_t h = 0; h < sizes[0]; ++h)
            emitValue(nn.getInputLayerWeightForNeuronAndConnection(i, h));
    for (std::size_t h = 0; h < sizes[0]; ++h)
        emitValue(nn.getInputLayerBiasNeuronWeightForConnection(h));
    for (std::size_t l = 0; l < L; ++l)
    {
        const std::size_t next = (l + 1 < L) ? sizes[l + 1] : out;
        for (std::size_t n = 0; n < sizes[l]; ++n)
            for (std::size_t c = 0; c < next; ++c)
                emitValue(nn.getHiddenLayerWeightForNeuronAndConnection(l, n, c));
        for (std::size_t c = 0; c < next; ++c)
            emitValue(nn.getHiddenLayerBiasNeuronWeightForConnection(l, c));
    }
}

template<typename V, template<typename> class Hidden, std::size_t In, typename HL, std::size_t L, std::size_t Out,
         typename Decay, typename Schedule, typename Opt>
void mlp(ByteReader& br, const std::size_t (&sizes)[L])
{
    typedef tinymind::FixedPointTransferFunctions<V, InputWeights<V>, Hidden<V>, tinymind::SigmoidActivationPolicy<V>,
                                                  Out, tinymind::DefaultNetworkInitializer<V>,
                                                  tinymind::MeanSquaredErrorCalculator<V, Out>,
                                                  tinymind::ZeroToleranceCalculator<V>,
                                                  tinymind::NullGradientClippingPolicy<V>, Decay, Schedule, Opt>
        TF;
    typedef tinymind::NeuralNetwork<V, In, HL, Out, TF> NN;
    gWeights = &br;
    NN* const nn = new NN;
    gWeights = nullptr;
    // The Rust crate refuses a rate below 0: its size, and 0 for the lowest value.
    const V read = VT<V>::read(br, false);
    const V negated = VT<V>::fromRaw(static_cast<int32_t>(-static_cast<int64_t>(read.getValue())));
    nn->setLearningRate(read.getValue() >= 0 ? read : (negated.getValue() >= 0 ? negated : VT<V>::fromRaw(0)));
    const std::size_t steps = br.u8() % 6u + 1u;
    for (std::size_t step = 0; step < steps; ++step)
    {
        V x[In];
        V t[Out];
        readValues(br, false, x);
        readValues(br, false, t);
        nn->feedForward(x);
        VT<V>::emit(nn->calculateError(t));
        nn->trainNetwork(t);
        V y[Out];
        nn->getLearnedValues(y);
        emitValues(y);
        VT<V>::emit(nn->getLearningRate());
        emitWeights<NN, V, In, L>(*nn, sizes, Out);
    }
    delete nn;
}

typedef tinymind::AdamOptimizer<Q16, 0, 58982, 0, 65470, 0, 16> Adam16;
typedef tinymind::RmsPropOptimizer<Q16, 0, 58982, 0, 16> RmsProp16;

void mlpXor16Sgd(ByteReader& br)
{
    static const std::size_t sizes[2] = {4, 4};
    mlp<Q16, tinymind::TanhActivationPolicy, 2, tinymind::HiddenLayers<4, 4>, 2, 1, tinymind::L2WeightDecay<Q16, 0, 655>,
        tinymind::StepDecaySchedule<Q16, 3, 0, 52429>, tinymind::NullOptimizerPolicy<Q16> >(br, sizes);
}

void mlpDeep8Sgd(ByteReader& br)
{
    static const std::size_t sizes[2] = {8, 6};
    mlp<Q8, tinymind::ReluActivationPolicy, 4, tinymind::HiddenLayers<8, 6>, 2, 3, tinymind::L2WeightDecay<Q8>,
        tinymind::StepDecaySchedule<Q8, 2, 0, 192>, tinymind::NullOptimizerPolicy<Q8> >(br, sizes);
}

void mlpOne16Adam(ByteReader& br)
{
    static const std::size_t sizes[1] = {4};
    mlp<Q16, tinymind::TanhActivationPolicy, 2, tinymind::HiddenLayers<4>, 1, 1, tinymind::L2WeightDecay<Q16, 0, 1311>,
        tinymind::StepDecaySchedule<Q16, 1, 0, 62259>, Adam16>(br, sizes);
}

void mlpXor16RmsProp(ByteReader& br)
{
    static const std::size_t sizes[2] = {4, 4};
    mlp<Q16, tinymind::TanhActivationPolicy, 2, tinymind::HiddenLayers<4, 4>, 2, 1, tinymind::L2WeightDecay<Q16, 0, 655>,
        tinymind::StepDecaySchedule<Q16, 4, 0, 52429>, RmsProp16>(br, sizes);
}

typedef void (*Config)(ByteReader&);

const Config kConfigs[] = {
    //   In        Thresh   Nodes Features
    tree<int8_t,  int8_t,   7, 3>,
    tree<uint8_t, uint8_t, 15, 4>,
    tree<int16_t, int16_t, 31, 8>,
    //   In        Thresh  Trees Classes Nodes Features
    gbdt<int8_t,  int8_t,   4,   3,     15,   4>,
    gbdt<uint8_t, uint8_t,  6,   1,     21,   5>,
    gbdt<int16_t, int16_t, 10,   5,     40,   8>,
    gbdt<int16_t, int8_t,   3,   2,      9,   2>,
    //     V     In Out Loss
    dense<Q16,    4, 3, tinymind::SoftmaxCrossEntropyHeadLoss>,
    dense<Q16,    3, 2, tinymind::SquaredErrorHeadLoss>,
    dense<Q16,    1, 1, tinymind::SoftmaxCrossEntropyHeadLoss>,
    dense<Q8,     4, 3, tinymind::SoftmaxCrossEntropyHeadLoss>,
    dense<Q8,     5, 4, tinymind::SquaredErrorHeadLoss>,
    dense<double, 4, 3, tinymind::SoftmaxCrossEntropyHeadLoss>,
    dense<float,  3, 5, tinymind::SoftmaxCrossEntropyHeadLoss>,
    dense<double, 2, 2, tinymind::SquaredErrorHeadLoss>,
    dense<float,  6, 3, tinymind::SquaredErrorHeadLoss>,
    //         V     In Classes Distance
    prototype<Q16,    3, 4, tinymind::SquaredEuclideanDistance>,
    prototype<Q16,    4, 3, tinymind::ManhattanDistance>,
    prototype<Q8,     3, 3, tinymind::SquaredEuclideanDistance>,
    prototype<Q8,     2, 5, tinymind::ManhattanDistance>,
    prototype<double, 3, 3, tinymind::SquaredEuclideanDistance>,
    prototype<float,  4, 2, tinymind::ManhattanDistance>,
    //        V   Interval Factor (integer, fraction) Patience
    schedule<Q16,    3, 0, 52429,   3>,
    schedule<Q8,     2, 0,   192,   0>,
    schedule<Q16,    0, 0,  6554,   5>,
    schedule<Q16,    1, 0, 58982,   1>,
    schedule<Q8,  1000, 0,   230, 100>,
    //        V      Patience
    stopping<float,  2>,
    stopping<double, 0>,
    sampling,
    mlpXor16Sgd,
    mlpDeep8Sgd,
    mlpOne16Adam,
    mlpXor16RmsProp,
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
