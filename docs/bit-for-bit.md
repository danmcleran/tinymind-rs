---
title: Bit for bit
layout: default
nav_order: 37
---

# Porting a C++ neural-network library to embedded Rust, bit for bit

[tinymind (C++)](https://danmcleran.github.io/tinymind/) is my C++ template library for neural networks on microcontrollers: fixed-point, int8 and floating-point arithmetic, no heap, small enough that a trainable XOR network fits in a few kilobytes. [tinymind-rs](https://github.com/danmcleran/tinymind-rs) is its Rust port, published on crates.io as [`tinymind`](https://crates.io/crates/tinymind).

The port has one rule that shapes everything else: **every ported path produces the same bits as the C++.** Not "close", not "within a tolerance": the same bytes in every output file. This post is about what that rule demands, how it is checked, and what Rust's guarantees did and did not buy along the way.

## What is in the crate

As of 0.6.3:

- Q16.16 and Q8.8 fixed-point arithmetic (`QValue<i32, 16>`, `QValue<i16, 8>`), wrapping or saturating (`Saturating`, tinymind (C++)'s `MinMaxSaturatePolicy`), with products floored or rounded half up (`QValueRoundUp`, which reads the same tables), with ReLU, linear, and lookup-table tanh and sigmoid activations; the same networks also run on `f32` and `f64`.
- Networks that train on the device with SGD and momentum, Adam or RMSprop (optionally with gradient clipping; for `f32`/`f64` also tinymind (C++)'s floating-point Adam and RMSprop, `AdamFloat` and `RmsPropFloat`): up to seven hidden layers (`NeuralNetwork` over `Dense` layers), and a one-hidden-layer perceptron (`MultilayerPerceptron`), each with an inference-only version that holds nothing but its weights (`InferenceNetwork`, `InferencePerceptron`). The trainable networks pick a class from the output logits (`predicted_class`), not from the saturating sigmoid outputs.
- Training controls (module `training`): L2 weight decay and a step-decay learning-rate schedule that wrap the optimizer of any of the trainable networks, early stopping, and scheduled sampling for training a recurrent network on its own predictions.
- int8 inference in the TFLite / CMSIS-NN quantization model: a requantizer with gemmlowp rounding, dense layers (per-tensor and per-channel), 2D convolutions (standard, depthwise, pointwise, dilated, grouped and transposed), pooling (padded too), residual addition, subtraction, multiplication, maximum and minimum (broadcast too), PReLU, padding (along the channels too), concatenation (in channel slices too), the maximum and arg-max along an axis, quantized ReLU, activation tables, a softmax that is bit-exact with TFLite's, LSTM and GRU cells, TensorFlow Lite's integer LSTM over a whole sequence and SVDF, diagonal state-space layers (S4-style, also input-gated), standalone batch normalization, bridges between the int8 grid and the Q formats, layer normalization, token embeddings and positional encodings, self-attention (linear, softmax, causal with a KV cache, multi-head) and cross-attention, slices, transposes, nearest and bilinear resizing, and batched matrix products; int4 weights packed two per byte for the dense, convolution and depthwise layers; palettized weights (1- to 7-bit indices into int8 value tables); weight blobs, a model's trained values in one checked byte image bound at run time, wire-compatible with tinymind (C++)'s; radix-2 FFTs on 16-bit samples, complex (`QFft1D`) and real-input (`QRFft1D`), with a host-side twiddle-table builder; SSD detection post-processing (`detection::QDetectionPostProcess`, TensorFlow Lite's with TensorFlow Lite Micro's results, fast and regular non-maximum suppression); and on-device training of a frozen int8 network (`train`: backward passes of the dense, convolution and depthwise layers and the pools, sparse SGD with `f32`, `f64` or fixed-point deltas, the round-half-up `QValueRoundUp` among them); test-time adaptation of int8 convolutions to a drifting input (`QTtaCalibrator`, `QTtaAdapter`: forward-only and integer-only); FOMO centroid detection (`QFomoDecoder`: the objects in a grid of per-cell class scores); and uncertainty gating (module `int8::uncertainty`: margin and maximum-probability scores, a split-conformal threshold, an abstention gate, and a temporal score over a stream with a fitted logistic combiner).
- TFLite's 16x8 scheme (module `int16x8`): int16 activations with int8 weights for dense, convolution and depthwise layers (with `i64` or `i32` biases), max and average pooling and addition, interpolated int16 activation tables, TFLite's int16 softmax, and TFLite Micro's int16 sigmoid, tanh and softmax.
- A fixed-point log-mel spectrogram and MFCC front end (`QLogMelSpectrogram`, `QMfcc`), integer sensor features (`QBandEnergies`, `QTimeStats`), TensorFlow Lite Micro's micro_speech audio front end (module `int8::microfrontend`, bit for bit with TFLite Micro's), and int8 anomaly scores (k-means, with `QKMeansAnomalyTrainer` learning the clusters on the device, Gaussian mixtures with diagonal or full covariance matrices, and an autoencoder's reconstruction error), with tinymind (C++)'s log-mel, vibration anomaly, vibration fault and digit autoencoder examples.
- Q-learning (`QLearner`, module `qlearn`) over a `QTable` or a deep Q-network (`QNetwork`), with tinymind (C++)'s maze and deep Q-network maze examples.
- LSTM, GRU and Elman networks with one hidden layer (`LstmNetwork`, `GruNetwork`, `ElmanNetwork`, module `recurrent`), trained one step back in time, in fixed or floating point, with tinymind (C++)'s activity-recognition, air-quality forecasting, sinusoid (fixed point and `f64`), GRU XOR, temporal XOR and speaker recognition examples, and an inference-only Elman network (`InferenceElman`) that holds nothing but its weights.
- Head-only fine-tuning (module `head`): a trainable dense head (`DenseHead`) and a nearest-class-mean head (`PrototypeHead`) that adapt a frozen model on the device, with tinymind (C++)'s gas sensor drift example.
- Quantized decision trees and gradient-boosted ensembles (`QDecisionTree`, `QGbdt`) over a node pool that can live in flash, with int8, uint8 or int16 thresholds, and the same trees packed (`QCompactTree`) as tinymind (C++)'s compact evaluation policy packs them.
- Tools (in the repository, not the crate) that write `no_std` Rust modules: an importer for a trained PyTorch `nn.Sequential` (dense, convolutional, or starting with an `nn.LSTM`), one for int8 ONNX models quantized by ONNX Runtime (which can also write a model with int4 or palettized weights or int16 activations, in one planned activation arena, or one that binds its weights from a weight blob), one for scikit-learn, XGBoost and LightGBM tree models, an importer for int8 TensorFlow Lite models (a port of tinymind (C++)'s, which computes TensorFlow Lite Micro's outputs bit for bit in one planned arena, for int8 and 16x8 models, GELU, ELU and SSD detectors, and can write a streaming `step` that takes one frame per call, palettized weights or a weight-blob module, and reads models compressed by TFLite Micro's compression tool; tinymind (C++)'s EEGNet example, which classifies imagined movements from EEG, runs on it), and a translator for int8 TensorFlow Lite models (the MLPerf benchmark's). Every arena module has per-layer hooks and runs one layer at a time on request; with `trainable=` (`--train`), both importers write a model that trains chosen layers on the device, with `adapt=` (`--adapt`) one that adapts chosen convolutions to a drifting input at test time, with `fomo=` (`--fomo`) one that decodes FOMO detections, with `uncertainty=` (`--uncertainty`) one that scores how unsure each prediction is, with `reconstruction=` (`--reconstruction`) one that scores how badly an autoencoder copied its input, and with `row_stream=` (`--row-stream`) one whose first layers run as a row-streamed stage. A sixth tool reads the audio preprocessor model of TFLite Micro's micro_speech example and writes the matching front end as a Rust module, a seventh fits the temporal uncertainty score's combiner, and an eighth computes the sensor features in Python, bit for bit, and writes their band tables.

The library is `no_std`, allocation-free, has no required dependencies (`libm` is optional), and is `#![forbid(unsafe_code)]`.

## Why bit-exact

Fixed-point arithmetic is deterministic, so two implementations of the same network either agree exactly or one of them has a bug. Allowing a tolerance would hide exactly the bugs a port introduces: an expression evaluated in a different order, a rounding mode that differs in one case in a thousand, a random number drawn one call too early. Bit-exactness turns the C++ library into a complete oracle for the Rust one.

It is also more demanding than it sounds. A few of the things it took:

**Operation order.** A fixed-point multiply truncates, so `(a * b) * c` and `a * (b * c)` can differ in the last bit. Every expression in the port keeps the C++ shape: the weight update is `(lr * g + momentum * dw) + accel * prev_dw`, with `lr * g` rounded to nearest and the two momentum products rounded toward zero as tinymind (C++) rounds them, not any algebraically equal rearrangement. Additions, on the other hand, wrap at the storage width, and wrapping addition is associative, so the order of a sum does not matter. Knowing which operations are order-sensitive tells you where to be careful.

**The random number generator.** The C++ examples initialise weights and draw training samples with `rand()`. The port carries a bit-exact reimplementation of glibc's `srand`/`rand`, checked against the real one over FFI for 212 seeds. It also has to make the same number of draws in the same order: the C++ output neurons carry one outgoing connection that is never used, and initialising it consumes a draw, so the Rust output neurons keep that connection too.

**Printing.** The C++ examples write their results with iostreams and `printf("%g")`. To compare output files byte for byte, the port reimplements those formats rather than using Rust's `{}`.

## How it is checked

(The details are on [Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence).)

On every pull request, CI checks out tinymind (C++) at a pinned commit, builds its examples (and a few small C++ programs on its library) from source, runs the Rust ports beside them, and compares every output file: 441 checks today. For the XOR example that includes every weight after each of 20,000 training steps, in both Q16.16 and Q8.8. The goldens that stand for tinymind (C++) are copied out of the C++ run, never generated by the Rust code, so a golden test cannot pass by agreeing with itself. The one exception, the anomaly-detection example, has no C++ counterpart: its golden only pins the output against regressions.

The examples only exercise the paths they use, so the arithmetic gets more:

- **A differential oracle**, ported from tinymind (C++)'s, checks every Q-format operation against an exact 64-bit reference. For Q8.8 it is exhaustive: every pair of values, about four billion, through every operation, for wrapping and saturating arithmetic with both roundings, in about a minute.
- **Overflow checks on, in release.** Rust overflow is not undefined behaviour, but release builds wrap silently, so a plain `+` that should have been `wrapping_add` gives the right answer and passes. The exhaustive run is built with `overflow-checks = true`, which turns that mistake into a panic. I planted one to make sure: it passed with checks off and failed with them on.
- **Kani proofs** (260 harnesses) for every input rather than a sample: add and subtract wrap, multiply floors then wraps (or rounds half up, for `QValueRoundUp`), saturating addition, subtraction and multiplication clamp the exactly rounded result, and so does saturating division by a whole number on `i16` storage, multiplying by a whole number wraps, and the round-toward-zero and round-to-nearest multiplies SGD uses and the rounding of an int8 training step, for six Q formats; the int8 requantizer's single-rounding fast path equals gemmlowp's two-step rounding wherever it is used, as does the addition's one-rounding form of its inputs; and the requantizer, dense layers, convolutions (general and transposed too), pooling (padded too), addition, subtraction and multiplication (broadcast and in place too), maximum and minimum, PReLU, padding (along the channels too), concatenation (in slices too), tables, softmax, the LSTM and GRU cells, TensorFlow Lite's sequence LSTM and SVDF, the test-time adapter, the int4, palettized and 16x8 layers, both FFTs, the log-mel front end, the band energies, the time-domain statistics (of small samples), the micro_speech front end's steps, the FOMO decoder, the uncertainty scores and gates, and the anomaly scores and trainer, layer normalization (with its inverse square root), the embedding, the positional encoding, the attention layers, batch normalization and the bridges to and from the Q formats never panic, whatever their parameters, and the bridges clamp to the target range rather than wrap; the full-covariance Gaussian score caps each squared row and rounds as specified; an int8 reconstruction error's squares are exact and its score saturates where specified; the weight-blob checks and field decoders never panic on any bytes, and its CRC-32 equals the bitwise one; the 64-bit average of a large pool rounds half away from zero (on a small map); the maximum and arg-max along an axis are the column maximum and its first index; a slice copies its window; a transpose moves every element to its permuted place, bilinear resizing keeps a constant map constant under every option, and nearest resizing and batched matrix products never panic; the FFT's Q1.15 multiply floors and its magnitudes saturate only where both parts are -32768; the int8 training passes never panic for any deltas and scales, and any channel list in the dense pass; the test-time adapter's rounding shift is exact, its calibrator's division rounds half away from zero (for 32-bit dividends and 16-bit divisors) and its variances never overflow and are never negative (for 3 pixels and for powers of two), its scales stay in [1/16, 8] and every adapted requantizer is normalized; the decision trees never panic for any field values of small node pools, and a packed tree that passes its validity check always ends at one of its leaves; a state-space step never panics and keeps its output in range; the Q-learner, the deep Q-network, the LSTM, Elman and GRU networks and small Q8.8 fine-tuning heads never panic for any parameters, and the heads keep every class count within its cap and the softmax's probabilities of any two Q8.8 logits in [0, 1]; the learning-rate schedule, early stopping and scheduled sampling never panic, scheduled sampling starts with the true value unless it has no steps, and weight decay with lambda 0 leaves every weight as it is; and the FFT's saturation skip on cores without a saturating instruction changes no output.
- **Differential fuzzing against the C++.** One libFuzzer binary holds a C++ harness and its Rust half and fails on any input where their outputs differ, the C++ trips a sanitizer, the Rust panics or an input hangs. Six harnesses are tinymind (C++)'s own (the LSTM and GRU cells, the FFT, layer normalization, softmax attention, multi-head attention); eight more, written here in its style, cover most of the other int8 and 16x8 layers, the weight-blob reader, the audio front ends, the post-processing, on-device training, the fine-tuning heads and the trees. Each Rust half also reruns every input outside the C++ contract, where the Rust must wrap or saturate and never panic: that found one real panic, in the detection post-processing. Every harness was shown to catch defects planted in the Rust, several of which the fixed-seed sweeps miss. It runs nightly, 30 minutes per harness, and replays what it finds through 32-bit builds and the code shapes a Cortex-M0+ runs.

One thing Kani could not do: prove that 64-bit fixed-point division truncates toward zero. The symbolic division timed out after five minutes with two different SAT solvers. That property is covered by the oracle instead, exhaustively for Q8.8.

Every new test or gate in the repository has been shown to fail on a planted defect before it was trusted: a rounding multiply instead of a flooring one, a table lookup without its index clamp, two Newton-Raphson steps instead of three in the softmax.

Separately, an experiment, [tinymind-rattle](https://github.com/danmcleran/tinymind-rattle), proves what about half of the functions return, on a rewritten copy of version 0.6.2. It found nine faults that none of the checks above had: the sum of an average pool over a very large map could overflow and give a wrong average, which 0.4.9 fixes; the fine-tuning head's softmax gave wrong probabilities for logits further apart than half a Q format's range, which 0.4.12 fixes; the sum in that softmax could wrap with more than 127 classes in Q8.8 or 32,767 in Q16.16, which no longer compiles since 0.4.12; and, both fixed in 0.5.0, the prototype head moved a prototype away from an input too far from it for the format, and the int8 softmax attention could wrap a score with a projection wider than 33,025. In 0.5.0 it also showed that a requantizer with a right shift above 31, which only one written by hand can have, gave 1 or -1 where tinymind (C++) gives 0; 0.6.0 gives 0 too. The conditions that later proofs asked for pointed to three more: `int16x8`'s sigmoid and tanh gave wrong results for input scales above about 2.67, which 0.6.2 fixes; and, both fixed in 0.6.3, the sum of an int16 addition could wrap, though only for parameters written by hand, and `ScheduledSampling` gave wrong choices in a schedule of more than `usize::MAX / 1000` steps. Proving test-time adaptation found the ninth: a channel's variance over a frame could come out as 0 or as a large negative number, which 0.6.3 fixes too. The [equivalence page]({{ site.baseurl }}/equivalence#an-experiment-with-rattle) says what those proofs cover and what they don't.

## What Rust bought, and what it did not

The C++ library is checked with sanitizers, fuzzing and CBMC proofs. The Rust port needs none of the sanitizers: with `#![forbid(unsafe_code)]` and no threads, safe Rust cannot have the undefined behaviour they look for. In the int8 layers, a sum that passes the end of its range is held there and every shift has a defined result, the same as in tinymind (C++). A layer whose size alone could overflow a sum does not compile.

But "no undefined behaviour" is not "no crash". On a microcontroller, a panic is a crash, and safe Rust panics readily: an out-of-bounds index, an `unwrap`, `clamp` with `min > max`, arithmetic overflow in a debug build.

So the crate has a second guarantee, checked at link time. CI builds a `no_std` Cortex-M firmware image that calls every public function with opaque inputs, and whose panic handler calls a function that does not exist. If any panic path survives optimisation, the image fails to link. It is built for Cortex-M0+ and Cortex-M4F at three optimisation levels.

Keeping that gate green changed the API in small ways:

- The weight getters and setters take and return whole matrices instead of an index, so there is no index to get wrong.
- The requantizer saturates with two `if` statements instead of `clamp`, because its bounds are runtime fields and `clamp` panics when `qmin > qmax`. (Where the bounds are constants, `clamp` is fine, and clippy says so.)
- The activation table lookup clamps its index, which lets the compiler prove the access in bounds. Removing the clamp makes the gate fail.
- Panic-freedom must not depend on inlining. At opt-level `s` and `z`, a helper that took an index from its caller kept its bounds check, and so did the square root's Newton division; both now use total operations (`get(..)`, `checked_div`).

## On real hardware

The port runs on an STM32F411 (Cortex-M4F at 100 MHz), an STM32H753 (Cortex-M7 at 400 MHz) and an STM32L031 (Cortex-M0+ at 32 MHz, 32 KB of flash). On the F411 and the L031, the Rust port of tinymind (C++)'s int8 digits classifier (64-32-16-10) produces the same output hash as the C++ build, and XOR trained on the board reproduces the desktop weight trajectory bit for bit, in both formats. An autoencoder trained on the board for anomaly detection (8-4-8, Q16.16) makes every decision bit for bit as on the desktop, even on the 32 KB L031 ([Anomaly detection]({{ site.baseurl }}/anomaly)). A 256-point 16-bit FFT gives tinymind (C++)'s spectrum hash in 41,989 cycles on the F411 and 91,428 on the L031: 16% and 1% fewer than the C++'s gcc `-O3` build. The real-input FFT of 256 real samples takes 23,083 and 55,956 cycles, 4% fewer and 14% more.

int8 MLP, one inference:

| Board | tinymind-rs | tinymind (C++), scalar | Code + weights (Rust) |
|---|---|---|---|
| STM32F411 | 14,616 cycles | 13,464 cycles | 8,076 B |
| STM32L031 | 36,066 cycles | 32,644 cycles | 5,964 B |

TensorFlow Lite Micro does not fit in the L031's 32 KB at all. The method and the full tables are on [On-board results]({{ site.baseurl }}/benchmarks). On the F411, one Q16.16 XOR training step takes 1,241 cycles, about 12 microseconds. The C++ build is faster on the F411 when it uses the Cortex-M4's SMLAD instruction, and on the MLP, by a little, without it too: its portable build takes 8% fewer cycles than the Rust. Arm DSP intrinsics are not available in stable Rust, so the port has no SMLAD path of its own; only its multi-channel convolutions reach SMLAD, through LLVM. Some convolutional networks are faster than the C++'s portable build: the MLPerf Tiny DS-CNN by 7% and ResNet-8 by 6% on the F411, and the KWS-shaped CNN by 8% on the L031; since tinymind (C++) v26.1's blocked portable kernels, its faster dense and pointwise kernels after it and v26.2's faster stem convolutions, the C++ is faster on the F411 on the KWS-shaped CNN, the digits CNN from ONNX, the MobileNetV3, person detection and the MLPerf Tiny streaming wake word model, imported from TensorFlow Lite (full tables on [On-board results]({{ site.baseurl }}/benchmarks)).

## Shipping a trained network

tinymind (C++) can compile a network without its training machinery. In Rust that is a separate type, `InferencePerceptron`, which holds only the weights. Its constructor is a `const fn`, so a trained network can be a `static`, which puts it in flash:

```rust
use tinymind::{InferencePerceptron, Q8_8, Sigmoid, Tanh};

const fn q(x: i16) -> Q8_8 {
    Q8_8::from_int(x as i32)
}

// XOR by hand: hidden neuron 0 is OR, hidden neuron 1 is AND.
static XOR: InferencePerceptron<Q8_8, Tanh, Sigmoid, 2, 2, 1> = InferencePerceptron::new(
    [[q(4), q(4)], [q(4), q(4)]], // input -> hidden
    [q(-2), q(-6)],               // input bias -> hidden
    [[q(6)], [q(-6)]],            // hidden -> output
    [q(-3)],                      // hidden bias -> output
);

fn main() {
    let [y] = XOR.feed_forward(&[q(1), q(0)]);
    assert!(y > Q8_8::from_raw(128)); // 1 XOR 0 is above 0.5
}
```

It is checked against tinymind (C++)'s untrainable network loaded with the same weights. A Q16.16 2-4-1 network is 68 bytes, against 384 for the trainable one (and 156 for tinymind (C++)'s untrainable network, which also keeps per-neuron state).

## From PyTorch

For int8 models, the importer runs tinymind (C++)'s own calibration and quantization code and writes Rust instead of a C++ header: int8 weights, integer requantizers, baked activation tables and a `forward` function, with no float math left for the device.

```python
import tinymind_import as ti

layers = ti.from_torch(net, input_shape=(1, 12, 12))   # Linear, Conv2d, BatchNorm2d, pools, ReLU, ... (input_shape for conv nets;
                                                       # sequence_length for a model that starts with an nn.LSTM)
ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(), calibration_inputs,
                        "my_model.rs", "my_model")
```

```rust
mod my_model;

let y = my_model::forward(&input); // [i8; N] -> [i8; M]
```

CI imports the same example models with both importers, runs them on the C++ and the Rust runtimes, and checks that the outputs match byte for byte. An int8 model quantized by ONNX Runtime goes through `tools/import_onnx` the same way, and its outputs match tinymind (C++)'s ONNX importer and C++ layers byte for byte. An int8 TensorFlow Lite model goes through `tools/import_tflite`, and its outputs equal those of tinymind (C++)'s TFLite importer and of TensorFlow Lite Micro.

## What it is not

It is a port of slices of tinymind (C++), not all of it. Not yet ported: recurrent networks with more than one hidden layer, the rest of the int8 layers (the closed-form and liquid-time-constant cells, mixture of experts), and the SIMD backends. A full port in stable Rust is harder than it looks: tinymind (C++) picks storage types and layer shapes with compile-time arithmetic on template parameters, which stable Rust's const generics cannot express yet (`generic_const_exprs`).

The C++ library remains the full product. The Rust port grows one checked slice at a time, and I would like to hear which slice would make it useful to you.

- Crate: <https://crates.io/crates/tinymind>
- API docs: <https://docs.rs/tinymind>
- Source: <https://github.com/danmcleran/tinymind-rs>
- tinymind (C++): <https://danmcleran.github.io/tinymind/>
