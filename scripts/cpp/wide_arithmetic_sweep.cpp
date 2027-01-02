// tinymind's cpp/widearithmetic.hpp, each operation formed at full width,
// rounded to nearest once and limited to the format: detail::RoundedOnce (the
// steps of Adam, RMSprop, weight decay and Q-learning), detail::LimitedProduct,
// detail::LimitedAddition, detail::MomentumStep and detail::ExactSum (the sums
// of products of the networks, here with 0 to 40 of them, a start value and a
// second sum merged in). Nine formats that fill their
// storage, from Q1.15 to Q31.1, with both rounding policies and both
// saturation policies for the two common ones.
//
// A third of the operands are the ends of the format and the values around 0
// and 1, a third are small, the rest are anywhere. Each line is an FNV-1a hash
// of the results of one operation, 20,000 (sums: 4,000), and how many of them are an end of the
// format. tests/golden/wide_arithmetic/stdout.txt is this program's output;
// tests/wide_arithmetic_sweep.rs does the same with the Rust operations.
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "qformat.hpp"
#include "widearithmetic.hpp"

static uint32_t gState;

static uint32_t draw()
{
    gState = gState * 1664525u + 1013904223u;
    return gState ^ (gState >> 15);
}

template<typename V>
static V value()
{
    typedef typename V::FullWidthFieldType Raw;
    const int64_t one = static_cast<int64_t>(1) << V::NumberOfFractionalBits;
    const int64_t largest = static_cast<int64_t>(V::QFormatMaxValue());
    const int64_t smallest = static_cast<int64_t>(V::QFormatMinValue());
    const int64_t edges[12] = {0, 1, -1, 2, -2, largest, smallest, largest - 1, smallest + 1, one, -one, one / 2};
    const uint32_t kind = draw() % 3u;
    const uint32_t r = draw();
    const int shift = 32 - 8 * static_cast<int>(sizeof(Raw));
    if (kind == 0)
        return V(static_cast<Raw>(static_cast<uint32_t>(edges[r % 12u])));
    const int32_t any = static_cast<int32_t>(r) >> shift;
    return V(static_cast<Raw>(static_cast<uint32_t>((kind == 1) ? (any >> (draw() % 32u)) : any)));
}

struct Line
{
    uint32_t hash = 0x811C9DC5u;
    int ends = 0;

    template<typename V>
    void add(V const& v)
    {
        const int64_t raw = static_cast<int64_t>(v.getValue());
        const uint32_t bits = static_cast<uint32_t>(raw);
        for (int b = 0; b < 4; ++b)
        {
            hash ^= static_cast<uint8_t>(bits >> (8 * b));
            hash *= 0x01000193u;
        }
        ends += (raw == static_cast<int64_t>(V::QFormatMaxValue())) || (raw == static_cast<int64_t>(V::QFormatMinValue()));
    }

    void print(const char* format, const char* operation) const
    {
        std::printf("%s %s ends=%d hash=0x%08X\n", format, operation, ends, static_cast<unsigned>(hash));
    }
};

static const int COUNT = 20000;
static const int SUMS = 4000;

template<typename V>
static void run(const char* format)
{
    typedef tinymind::detail::RoundedOnce<V> Rounded;
    Line product, over, sum, blend, nearest, addition, momentum, sums, larger;
    gState = 0x5EED0011u;
    for (int i = 0; i < COUNT; ++i)
    {
        const V a = value<V>();
        const V b = value<V>();
        const V c = value<V>();
        product.add(Rounded::product(a, b, c));
        over.add(Rounded::productOver(a, b, c));
        sum.add(Rounded::sumWithProduct(a, b, c));
        blend.add(Rounded::blend(a, b, c));
        nearest.add(tinymind::detail::LimitedProduct<V>::of(a, b));
        addition.add(tinymind::detail::LimitedAddition<V>::of(a, b));
        const V d = value<V>();
        const V e = value<V>();
        const V f = value<V>();
        momentum.add(tinymind::detail::MomentumStep<V>::of(a, b, c, d, e, f));
    }
    for (int i = 0; i < SUMS; ++i)
    {
        // Every fourth sum has one pair only, over and over: the largest ones.
        const bool same = (draw() % 4u) == 0;
        const unsigned count = draw() % 41u;
        tinymind::detail::ExactSum<V> first(value<V>());
        tinymind::detail::ExactSum<V> second;
        V a = value<V>();
        V b = value<V>();
        for (unsigned n = 0; n < count; ++n)
        {
            ((n % 3u) ? first : second).add(a, b);
            if (!same)
            {
                a = value<V>();
                b = value<V>();
            }
        }
        larger.add(V(static_cast<typename V::FullWidthFieldType>(first > second)));
        sums.add(second.value());
        first.add(second);
        sums.add(first.value());
    }
    product.print(format, "product");
    over.print(format, "product_over");
    sum.print(format, "sum_with_product");
    blend.print(format, "blend");
    nearest.print(format, "nearest_product");
    addition.print(format, "limited_sum");
    momentum.print(format, "momentum_step");
    sums.print(format, "exact_sum");
    larger.print(format, "larger_sum");
}

template<unsigned I, unsigned F>
using Q = tinymind::QValue<I, F, true>;
template<unsigned I, unsigned F>
using QUp = tinymind::QValue<I, F, true, tinymind::RoundUpPolicy>;
template<unsigned I, unsigned F>
using QSat = tinymind::QValue<I, F, true, tinymind::TruncatePolicy, tinymind::MinMaxSaturatePolicy>;

int main()
{
    run<Q<8, 8> >("Q8.8");
    run<Q<1, 15> >("Q1.15");
    run<Q<7, 9> >("Q7.9");
    run<Q<15, 1> >("Q15.1");
    run<Q<16, 16> >("Q16.16");
    run<Q<24, 8> >("Q24.8");
    run<Q<8, 24> >("Q8.24");
    run<Q<1, 31> >("Q1.31");
    run<Q<31, 1> >("Q31.1");
    run<QUp<8, 8> >("Q8.8-up");
    run<QUp<16, 16> >("Q16.16-up");
    run<QSat<8, 8> >("Q8.8-sat");
    run<QSat<16, 16> >("Q16.16-sat");
    return 0;
}
