---
title: Q-format in Rust
layout: default
parent: Reference
nav_order: 60.01
---

# Q-format in Rust

A Q-format value is an integer read as a fixed-point number: Q16.16 stores 16 integer bits (including the sign) and 16 fractional bits in an `i32`, so the raw value 65536 means 1.0. For the background and the full C++ feature set, see tinymind (C++)'s [Q-Format page](https://danmcleran.github.io/tinymind/q-format.html). This page covers what the Rust port implements and where it differs.

The networks are generic over a value-type trait, `Scalar` (called `Fixed` up to 0.1.5, which remains as a deprecated alias), implemented for these Q formats and for `f32` and `f64`.

## The type

```rust
pub struct QValue<S, const FRAC: u32>(S);

pub type Q16_16 = QValue<i32, 16>;
pub type Q8_8 = QValue<i16, 8>;
```

`S` is the storage type and `FRAC` the number of fractional bits.

| Storage `S` | Wide type for `*` and `/` | Aliases with lookup tables |
|---|---|---|
| `i32` | `i64` | `Q16_16` |
| `i16` | `i32` | `Q8_8` |

The C++ `QValue<FixedBits, FractionalBits>` chooses its storage type from the bit counts at compile time. Stable Rust cannot compute a type from const-generic arithmetic, so in Rust the storage type is an explicit parameter. A macro generates the methods and operators for each storage type, the same way the Rust standard library implements its integer methods.

Any `FRAC` from 1 to one less than the storage width compiles (an invalid one is a compile-time error), but tanh and sigmoid exist only for the formats this port has lookup tables for (`Q16_16`, `Q8_8`, their round-up forms `QValueRoundUp<i32, 16>` and `QValueRoundUp<i16, 8>`, and both plain formats in `Saturating`), and the `DenseHead` softmax only for plain `Q16_16` and `Q8_8`. Using them on another format is a compile error, as it is in C++ when the matching table is not compiled in.

A format whose only integer bit is the sign (Q1.15, Q1.31) cannot represent 1.0. Its arithmetic works, but `ONE` does not compile, and neither does what needs a 1: the networks, the derivatives of `Linear` and `Relu`, fixed-point `Adam` and `RmsProp`, and `QLearner`. Use Q2.14 for a network. `DenseHead` with `SquaredErrorLoss` does train there, with the largest value as the target of `train_class`.

## Arithmetic

The port implements tinymind (C++)'s default policies, `TruncatePolicy` and `WrapPolicy`, with exactly the C++ results:

| Operation | Behaviour |
|---|---|
| `a + b`, `a - b` | Wrap modulo the storage width |
| `a * b` | Product in the wide type, arithmetic shift right by `FRAC` (rounds toward negative infinity), wrap to the storage type |
| `a / b` | `(a × 2^FRAC) / b` in the wide type, truncating toward zero |
| `a / 0` | The storage type's maximum for a positive `a`, its minimum for a negative `a`, 0 for 0 |
| `a.mul_round_toward_zero(b)` | As `a * b`, but the product is rounded toward zero instead of floored (C++ `multiplyRoundTowardZero`); SGD uses it for the momentum terms |
| `a.mul_round_nearest(b)` | As `a * b`, but rounded to nearest, ties away from zero (C++ `multiplyRoundNearest`); SGD uses it for the step `learning rate * gradient` |
| `a.div_int(n)` | Division by a whole number, computed in `i64`; not the same as `a / QValue::from_int(n)` |
| `a.mul_int(n)` | Exact product in `i64`, wrapped to the storage type (C++ `QValue * int`) |
| `QValue::from_int(n)` | `n` truncated to the integer bits: in Q8.8, 200 becomes -56 |
| `QValue::pow2_neg(n)` | `2^-n`; 0 below the resolution; for `n = 0` in Q1.15 and Q1.31, the largest value |
| comparisons | On the raw integer |
| `a.sqrt()` (trait `Sqrt`) | Floor of the exact root: integer Newton iteration on `raw << FRAC` in the wide type; 0 for zero and negative values |

**Sums in networks.** The networks and the fine-tuning heads do not add up products that `*` has rounded. They add the full products exactly, round the finished sum to nearest once, and hold it at the end of the format if it does not fit. Deltas, gradients and weights are rounded to nearest and held there too. So with plain SGD a network gives the same results in `QValue` and in `Saturating`.

Real numbers and the stored integer:

| Function | Result |
|---|---|
| `QValue::from_f64(x)` | The value nearest to `x`, ties away from zero; the nearest end of the range for an `x` outside it, and 0 for a NaN |
| `QValue::from_f64_trunc(x)` | The same, but truncated toward zero, as the C++ `ValueConverter` does |
| `a.to_f64()` | The value as an `f64`, exactly |
| `QValue::from_raw(n)`, `a.raw()` | From and to the stored integer: `Q8_8::from_raw(384)` is 1.5 |

`Display` prints the value, `1.5` for that one: every digit, or as many as you ask for with `{:.3}`. The C++ `operator<<` prints the stored integer; `raw()` gives it.

`QValueRoundUp<S, FRAC>` is the same type with tinymind (C++)'s `RoundUpPolicy`: only `*` differs, rounding the product to nearest, ties up.

## Saturating arithmetic

`Saturating<Q>` wraps a `QValue` or `QValueRoundUp` and gives tinymind (C++)'s `MinMaxSaturatePolicy`: a result that would leave the storage range is clamped to its minimum or maximum instead of wrapping. It works like `std::num::Saturating`: build one as `Saturating(Q8_8::from_int(3))` and read the inner value as `.0`.

It implements `Scalar`, so in a format that can represent 1.0 these take it as their value type:

- the networks;
- the optimizers, built with `new` (their `Default` values are for the plain formats);
- `PrototypeHead`, and `DenseHead` with `SquaredErrorLoss`.

The softmax head and `int8::train`'s deltas do not.

| Operation | Behaviour |
|---|---|
| `a + b`, `a - b` | The exact sum clamped to the storage range |
| `a * b` | The wide product clamped to the range times `2^FRAC`, then rounded as the inner type rounds (floored for `QValue`, half up for `QValueRoundUp`) |
| `a.mul_round_toward_zero(b)`, `a.mul_round_nearest(b)` | The same clamp, then the rounding of the plain method |
| `a / b` | `(a × 2^FRAC) / b` truncated toward zero, then clamped; `a / 0` as for `QValue` |
| `a.mul_int(n)`, `a.div_int(n)` | The exact result clamped; `div_int` by zero as `a / 0` |
| `a.sqrt()`, comparisons, `Display` | As the inner type |

In Q8.8, `100 * 2` is the format's maximum, `0x7FFF` raw, where the plain type gives -56. Tanh and sigmoid read the same tables as the plain formats, so `Saturating<Q16_16>` and `Saturating<Q8_8>` have them too. The inner type's constructors (`from_int`, `from_raw`) wrap, as the C++ constructors do.

## Activation lookup tables

Tanh, sigmoid and the fine-tuning head's softmax exp read 96-entry tables covering [-6, 6] in steps of 1/8, with linear interpolation between entries and clamping outside the range. The tables are generated from tinymind (C++)'s `cpp/lookupTables.cpp` by `scripts/extract-luts.py`, never typed by hand, and CI checks that they still match tinymind (C++). For how the tables are built, see tinymind (C++)'s [Activation LUTs page](https://danmcleran.github.io/tinymind/activation-luts.html).

The [API reference]({{ site.baseurl }}/api/tinymind/qformat/) documents every method.
