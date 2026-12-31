---
title: Bit for bit
layout: default
parent: Reference
nav_order: 60.03
---

# Porting a C++ neural-network library to embedded Rust, bit for bit

[tinymind (C++)](https://danmcleran.github.io/tinymind/) is my C++ template library for neural networks. It runs them in fixed point, int8 and floating point, without a heap, and a trainable XOR network fits in a few kilobytes. [tinymind-rs](https://github.com/danmcleran/tinymind-rs) is its Rust port, published on crates.io as [`tinymind`](https://crates.io/crates/tinymind).

The port has one rule that shapes everything else: **every ported part gives the same bits as the C++.** An output file that is close, or within a tolerance, is a failure. This article is about what that rule demands, how it is checked, and what Rust's guarantees did and did not bring.

1. TOC
{:toc}

## What is in the crate

As of 0.8.0:

- Fixed-point numbers, and networks that train on the device in fixed or floating point: feed-forward, LSTM, GRU and Elman.
- Int8 layers as TensorFlow Lite quantizes them, from dense and convolution to attention. Dense and convolution layers also take int4 or palettized weights, or int16 activations.
- Audio and sensor features, anomaly scores, object detection and uncertainty scores.
- Learning on the device: int8 training, fine-tuning of the last layer, adaptation to a drifting sensor, and Q-learning.
- Decision trees and gradient-boosted trees.
- Importers, in the repository, that turn PyTorch, ONNX, TensorFlow Lite, scikit-learn, XGBoost and LightGBM models into Rust modules.

[What is ported]({{ site.baseurl }}/ported) has the full list. The library needs no operating system and no heap, has no required dependencies, and forbids `unsafe` code.

## Why bit-exact

Fixed-point arithmetic is deterministic. Two implementations of the same network either agree exactly, or they are not the same. A tolerance would hide just the mistakes that a port makes: an expression evaluated in another order, a rounding that differs in one case in a thousand, a random number drawn one call too early. With exact equality, the C++ library can judge every output of the Rust one.

It is also harder than it sounds. Three things that it took:

**The order of operations.** A fixed-point multiplication cuts off the last bits, so `(a * b) * c` and `a * (b * c)` can differ in the last bit. Every expression in the port keeps the shape it has in the C++. The weight update, for example, is `(lr * g + momentum * dw) + accel * prev_dw`, and each product is rounded as the C++ rounds it.

The order of a plain sum does not matter, because these additions wrap, and wrapping addition gives the same result in any order. It helps to know which operations depend on the order and which do not.

**The random numbers.** The C++ examples draw weights and training samples with `rand()`. The port has its own version of glibc's `rand()`, checked against the real one for 212 seeds.

It must also make the same number of draws. An output neuron in the C++ has one connection that is never used, and setting its first value takes a draw. So the output neurons in Rust have that connection too.

**The printing.** The C++ examples write their results with C++ streams and `printf("%g")`. To compare files byte for byte, the Rust examples format numbers the same way.

## How it is checked

[Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence) describes every check. This is the short version.

On every pull request, CI builds the C++ examples from a pinned commit, runs the Rust ports beside them and compares every result: 444 checks today. For the XOR example that includes every weight after each of 20,000 training steps, in Q16.16 and in Q8.8.

The stored reference files are copied from the C++ runs. If the Rust code wrote them, a test could pass by agreeing with itself. Two examples have no C++ counterpart, and their reference files only guard against changes.

The examples use only some of the paths through the library, so there are more checks:

- **Sweeps** run the layers of both libraries on many sizes, random inputs and extreme parameters.
- **An arithmetic oracle** compares each fixed-point operation with an exact result. For Q8.8 it tries every pair of values, about four billion, in about a minute.
- **Kani proofs** (261 harnesses) show properties for every input instead of a sample: that the arithmetic rounds, wraps and saturates as specified, and that layers of small sizes never panic, whatever their parameters.
- **Differential fuzzing** gives both libraries the same generated input every night and fails if they differ. It also runs the Rust alone on inputs that the C++ does not allow. That found a real panic, in the code that reads the output of an object detector.

### Lessons from the checks

**Overflow can hide.** Rust defines what an overflow does, but a release build wraps without a word. A plain `+` that should have been `wrapping_add` then gives the right answer and passes every test. The oracle therefore runs with overflow checks on, which turn that mistake into a panic. I planted one to be sure: it passed with the checks off and failed with them on.

**A proof is not always possible.** Kani could not prove that a 64-bit fixed-point division truncates toward zero. Two different solvers ran out of time after five minutes. The oracle covers that property instead, for every pair of Q8.8 values and a sample of the others.

**A check must be able to fail.** Every new check has first failed on a planted defect: a multiplication that rounds where it should floor, a table lookup without its limit, two steps of an iteration instead of three.

### What a second kind of proof found

A separate experiment, [tinymind-rattle](https://github.com/danmcleran/tinymind-rattle), builds an adapted copy of version 0.8.0 and the few changes since, for x86-64 Linux, in the verified language Rattle. The copy is proved memory safe, and 99% of its functions have a proved contract on what they return or change.

That work found seventeen faults that none of the checks above had found. All are fixed. Most came from writing down what a function promises, which raises the question of what happens in the cases that the promise leaves out: a sum that wraps for a very large map, a sigmoid that is wrong for a large input scale, a number just below one half that rounds up.

[Proved with Rattle]({{ site.baseurl }}/rattle) lists the faults, and says what the proofs cover and what they do not.

## What Rust brought, and what it did not

The C++ library is checked with sanitizers, which look for undefined behaviour while the program runs. The Rust library has no `unsafe` code and no threads, so it cannot have the faults that they look for.

But a program without undefined behaviour can still crash. On a microcontroller a panic is a crash, and safe Rust panics easily: on an index out of bounds, an `unwrap`, a `clamp` whose minimum is above its maximum, or an arithmetic overflow in a debug build.

So the crate has a second guarantee, which is checked when a program is linked. CI builds a firmware image that calls the public functions that run on a device, with inputs that the compiler cannot know. Its panic handler calls a function that does not exist. If any path to a panic is left after optimization, the image does not link. It is built for Cortex-M0+ and Cortex-M4F, at three optimization levels.

Keeping that check green changed the code in small ways:

- Weights are read and written as whole matrices. There is no index that could be wrong.
- The int8 rescaling limits its result with two `if` statements, because `clamp` panics when the minimum is above the maximum, and both are run-time values here.
- The table lookup for `tanh` and `sigmoid` limits its index, so the compiler can prove that it is in bounds.
- Nothing may depend on inlining. When optimizing for size, a helper that took an index from its caller kept its bounds check, and a division kept its check for zero. Both now use operations that cannot panic, such as `get` and `checked_div`.

## On real hardware

The same code runs on three boards: an STM32F411 (Cortex-M4F at 100 MHz), an STM32H753 (Cortex-M7 at 400 MHz) and an STM32L031 (Cortex-M0+ at 32 MHz, with 32 KB of flash).

The rule holds there too. The int8 digit classifier gives the C++'s output hash on all three. The XOR network trained on each board goes through the same weights as on the desktop, in both formats. An autoencoder that learns on the board to spot [vibration faults]({{ site.baseurl }}/anomaly) makes every decision as on the desktop.

One run of the int8 digit classifier (64-32-16-10) takes:

| Board | tinymind-rs | tinymind (C++), without SIMD |
|---|---:|---:|
| STM32F411 | 14,167 cycles | 13,464 cycles |
| STM32L031 | 36,521 cycles | 32,644 cycles |
| STM32H753 | 5,891 cycles | 7,483 cycles |

Neither side is always faster. It depends on the network and on the processor. tinymind (C++) also has a build that uses `SMLAD`, a Cortex-M4 and M7 instruction that does two multiplications at once, and that build is the faster one for most networks. Stable Rust has no direct access to the instruction. In some convolutions the compiler finds a use for it by itself.

[On-board results]({{ site.baseurl }}/benchmarks) has the method and all figures.

## Shipping a trained network

tinymind (C++) can compile a network without the parts that train it. In Rust that is a separate type, `InferencePerceptron`, which holds only the weights. Its constructor is a `const fn`, so a trained network can be a `static`, which puts it in flash:

```rust
use tinymind::{InferenceDense, InferencePerceptron, Q8_8, Sigmoid, Tanh};

const fn q(x: i16) -> Q8_8 {
    Q8_8::from_int(x as i32)
}

// XOR by hand: hidden neuron 0 is OR, hidden neuron 1 is AND.
static XOR: InferencePerceptron<Q8_8, Tanh, Sigmoid, 2, 2, 1> = InferencePerceptron::new((
    // Weights, then biases: first of the hidden layer, then of the output layer.
    InferenceDense::new([[q(4), q(4)], [q(4), q(4)]], [q(-2), q(-6)]),
    InferenceDense::new([[q(6)], [q(-6)]], [q(-3)]),
));

fn main() {
    let [y] = XOR.feed_forward(&[q(1), q(0)]);
    assert!(y > Q8_8::from_raw(128)); // 1 XOR 0 is above 0.5
}
```

It is compared with the C++ network of the same kind, loaded with the same weights. In Q16.16, a 2-4-1 network takes 68 bytes, and the one that can train takes 344. The C++ network without training takes 156, because it also keeps some state for each neuron.

## From PyTorch

For int8 models, the PyTorch importer runs the calibration and quantization code of tinymind (C++) and writes Rust where the original writes a C++ header. The result holds int8 weights, integer settings and tables, and a `forward` function. The device does no floating-point math.

```python
import tinymind_import as ti

layers = ti.from_torch(net, input_shape=(1, 12, 12))   # input_shape is for convolutional networks
ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(), calibration_inputs,
                        "my_model.rs", "my_model")
```

```rust
mod my_model;

let y = my_model::forward(&input); // [i8; N] -> [i8; M]
```

CI imports the same example models with both importers, runs them in C++ and in Rust, and compares the outputs byte for byte. The importers for ONNX and TensorFlow Lite models are checked the same way. [Import a model]({{ site.baseurl }}/import) shows how to use them.

## What it is not

This is not all of tinymind (C++). Recurrent networks with more than one hidden layer, several network types and the SIMD code are among the parts that are missing. [What is not ported]({{ site.baseurl }}/ported#what-is-not-ported) has the list.

A full port in stable Rust is harder than it looks. tinymind (C++) picks number types and layer shapes with arithmetic on template parameters, and stable Rust cannot yet do the same with its const generics.

The C++ library remains the full product. The Rust port grows one checked part at a time, and I would like to hear which part would make it useful to you.

- Crate: <https://crates.io/crates/tinymind>
- API docs: <https://docs.rs/tinymind>
- Source: <https://github.com/danmcleran/tinymind-rs>
- tinymind (C++): <https://danmcleran.github.io/tinymind/>
