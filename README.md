# tinymind-rs

[![crates.io](https://img.shields.io/crates/v/tinymind.svg)](https://crates.io/crates/tinymind)
[![docs.rs](https://docs.rs/tinymind/badge.svg)](https://docs.rs/tinymind)
[![CI](https://github.com/danmcleran/tinymind-rs/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/danmcleran/tinymind-rs/actions/workflows/ci.yml)
[![Differential fuzz](https://github.com/danmcleran/tinymind-rs/actions/workflows/fuzz-diff.yml/badge.svg?branch=master&event=schedule)](https://github.com/danmcleran/tinymind-rs/actions/workflows/fuzz-diff.yml)

**Neural networks in Rust that need no operating system and no heap.** Train a small
network on the device itself, or run an int8 model from TensorFlow Lite, ONNX or PyTorch.

- **Small and self-contained.** `no_std`, no allocation, no `unsafe`, no required
  dependency. Networks are fixed-size arrays, so a size that does not fit is a compile
  error. It is most useful on microcontrollers, but runs almost anywhere Rust compiles,
  desktops and servers included.
- **The same bits as the C++.** This is a port of
  [tinymind (C++)](https://github.com/danmcleran/tinymind), a neural-network library for
  embedded systems, and every ported path is compared with it bit for bit (floating
  point: with `std` on a glibc host).
- **Proved.** 99% of its functions have a proved contract on what they return or change,
  in an adapted copy built with a verified language:
  [what that means, and what not](#proved-with-rattle).

Free, open source software under the MIT license.
Documentation and API reference: <https://danmcleran.github.io/tinymind-rs/>

## Use it

```toml
[dependencies]
tinymind = "0.8.0"
# On the host, to turn a network into int8, and for tanh, sigmoid, AdamFloat and RmsPropFloat in f32 and f64:
# tinymind = { version = "0.8.0", features = ["std"] }
# The same float math without std (for example on a Cortex-M4F):
# tinymind = { version = "0.8.0", features = ["libm"] }
```

The importers, the examples and the board project below are in this repository, not in
the published crate: `git clone https://github.com/danmcleran/tinymind-rs`.

### Run a model from TensorFlow Lite

The importer writes an int8 `.tflite` model as one Rust file. It needs Python and numpy,
not TensorFlow:

```bash
python3 tools/import_tflite/tinymind_import_tflite.py model.tflite src/model.rs model
```

```rust,ignore
mod model;

// All the RAM that the network's activations need. The weights stay in flash.
let mut arena: model::Arena = [0; model::ARENA_BYTES];
let output = model::forward(&input, &mut arena);
```

The outputs are TensorFlow Lite Micro's, bit for bit, when that is built with double
rounding, its default until 2026-12-16
([Rounding](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite#rounding)).
Models from elsewhere:

| You have | Use |
|---|---|
| An int8 or 16x8 TensorFlow Lite model | [`tools/import_tflite`](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite); also as a `step` function that takes one new frame per call, and for TensorFlow Lite Micro's audio front end |
| An ONNX model quantized by ONNX Runtime (so also Keras and JAX models) | [`tools/import_onnx`](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_onnx) |
| A PyTorch model, `nn.LSTM` included | [`tools/import_pytorch`](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_pytorch), which also quantizes it |
| Trees from scikit-learn, XGBoost or LightGBM | [`tools/import_trees`](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_trees) |
| A network trained with this crate | [From a trained network to int8](https://danmcleran.github.io/tinymind-rs/float-to-int8), in Rust alone |

Two more tools help on the way: `tools/features` computes the sensor features of
`QTimeStats` and `QBandEnergies` in Python, bit for bit, to train a model on the numbers
the device will compute, and `tools/uncertainty` fits the temporal uncertainty score.

### Train on the device

This network learns XOR in Q16.16 fixed point, so it needs no floating-point unit and trains
the same on a microcontroller as on a desktop:

```rust
use tinymind::rand::GlibcRand;
use tinymind::{MultilayerPerceptron, Q16_16, Sigmoid, Tanh};

// 2 inputs, 4 hidden neurons with tanh, 1 output with a sigmoid.
type Net = MultilayerPerceptron<Q16_16, Tanh, Sigmoid, 2, 4, 1>;

let mut rng = GlibcRand::new(1);
let mut net = Net::new(|| Q16_16::from_raw(rng.next_i32() % 65_537 - 32_768)); // -0.5 to 0.5

for _ in 0..20_000 {
    let (a, b) = (rng.next_i32() & 1, rng.next_i32() & 1);
    net.feed_forward(&[Q16_16::from_int(a), Q16_16::from_int(b)]);
    net.train(&[Q16_16::from_int(a ^ b)]);
}

net.feed_forward(&[Q16_16::from_int(1), Q16_16::from_int(0)]);
assert!(net.learned_values()[0].to_f64() > 0.9);
```

`f32` and `f64` work in place of `Q16_16`. The [API reference](https://docs.rs/tinymind)
starts with a table of what to use for what.

### Start on a board

[`starter/nucleo-f411re`](https://github.com/danmcleran/tinymind-rs/tree/master/starter/nucleo-f411re)
is a complete firmware project for ST's NUCLEO-F411RE: it runs an int8 network
imported from a TensorFlow Lite file and prints the results over USB. Copy it
and put your own network in it. It needs only the board and a USB cable.

## Proved with Rattle

[tinymind-rattle](https://github.com/danmcleran/tinymind-rattle) builds a copy of
this library with [Rattle](https://github.com/anthropics/rattle), a
research-preview verified language from Anthropic, and proves what its functions
return or change. Rattle accepted almost all of the crate unchanged: the copy keeps
more than 90% of its lines of code as they are, and adds the contracts and proofs.
For version 0.8.0 and the few changes since:

- **The work on the proofs found seventeen faults** that no test, fuzzer or
  comparison here had found.
  [Most need unusual sizes, settings or values, two do not](https://danmcleran.github.io/tinymind-rs/rattle#what-the-proofs-found).
  All are fixed, the last one in 0.9.0, which is not released yet.
- **99% of its functions, and every public one, have a proved contract on what
  they return or change**, for every input that the contract allows: the
  fixed-point arithmetic, the int8 and 16x8 layers, the builders that turn a
  model's real-valued ranges into their settings, attention, the FFTs and audio
  front ends, decision trees, SSD detection, and the training step of every
  network. Many layers are proved for any size. This counts functions, not how
  much a contract says: some state everything about a result, a few only one
  property.
- **Every layer's `forward` and every training step of a network or head is proved
  to return without a panic**, under
  [stated conditions](https://danmcleran.github.io/tinymind-rs/rattle#what-the-proofs-do-not-say),
  such as sizes that fit a machine word.
- **Where the contracts say little:** for `f32` and `f64`, the contracts of the
  training steps give the operations and their order, not how near a result is to
  the exact one. No contract says that a model is accurate or that training makes
  it better.
- **The whole copy is proved memory safe**, for any input. This crate forbids
  `unsafe` code, so Rust already ensures most of that.

The proofs cover that adapted copy, compiled for x86-64 Linux, not this crate as
rustc compiles it for your target, and nothing here depends on them. The checks on
the crate itself, its own proofs and the search for panics among them, are in
[How equivalence is proven](#how-equivalence-is-proven). What the Rattle proofs
cover, what they found and what they do not say:
<https://danmcleran.github.io/tinymind-rs/rattle>

## Status

tinymind-rs is a partial port of tinymind (C++), and every ported path is checked bit
for bit against it. The API is not stable yet: before 1.0, a minor version may break it. The
[changelog](https://github.com/danmcleran/tinymind-rs/blob/master/CHANGELOG.md) marks every such change as **Breaking** and says what to do.

| Area | What it covers |
|---|---|
| **Arithmetic** | Q16.16 and Q8.8 fixed point, wrapping or saturating; `f32` and `f64` |
| **Networks and training** | Up to seven hidden layers; SGD with momentum, Adam or RMSprop; gradient clipping, weight decay, learning-rate schedule, early stopping. Inference-only networks that are just their weights |
| **Recurrent networks** | LSTM, GRU and Elman, trained on the device |
| **Int8 inference** | The layers of TFLite's int8 model: dense, convolution, pooling, elementwise, softmax, resizing, LSTM, SVDF and more. Also GRU, state-space layers, layer and batch normalization, and bridges to the Q formats |
| **Transformers** | Int8 self-attention and cross-attention: linear or softmax, causal with a cache, multi-head |
| **16x8 inference** | TFLite's scheme with int16 activations and int8 weights |
| **Compact weights** | Int4, palettized (1 to 7 bits), and weight files bound at run time |
| **Audio and sensors** | FFTs, log-mel spectrogram and MFCCs, TFLite Micro's micro_speech front end, vibration and IMU features |
| **After the model** | SSD and FOMO detection, uncertainty scores and an abstention gate |
| **Learning on the device** | Int8 training, test-time adaptation, fine-tuning of the last layer, anomaly scores |
| **Other models** | Decision trees, gradient-boosted trees, Q-learning with a table or a deep Q-network |
| **Importers** | PyTorch, ONNX, TensorFlow Lite, scikit-learn, XGBoost and LightGBM models to Rust modules |

[What is ported](#what-is-ported) lists every type with its C++ source, and the
[site's status table](https://danmcleran.github.io/tinymind-rs/#status) what is not
ported yet.

### Requirements

- **Rust 1.85** or later. A few examples need 1.88; the tables in
  [Quick start](#quick-start) mark them.
- **No `std`, no heap.** CI builds the library for Cortex-M4F and Cortex-M0+.
- **`std` feature** (optional): calibration helpers for the host, which turn float
  scales into integer parameters, and the math that floating-point networks need.
- **`libm` feature** (optional): that math without `std`. Its results are not
  bit-identical to glibc's.

### On real boards

The crate has run on three STM32 boards next to tinymind (C++), with the same models,
inputs and matching compiler settings. **Every output hash matches.** Times are for one
run; in brackets, the difference in cycles from the C++'s portable build (minus:
the Rust is faster):

| Workload | STM32F411, Cortex-M4F, 100 MHz | STM32L031, Cortex-M0+, 32 MHz | STM32H753, Cortex-M7, 400 MHz |
|---|---:|---:|---:|
| [Int8 digits classifier (dense)](https://danmcleran.github.io/tinymind-rs/benchmarks#int8-mlp) | 146 µs (+9%) | 1.13 ms (+10%) | 14.3 µs (−24%) |
| [Keyword-spotting shaped CNN](https://danmcleran.github.io/tinymind-rs/benchmarks#int8-convolutions-a-kws-shaped-cnn) | 1.91 ms (+7%) | 20.4 ms (−8%) | 234 µs (−18%) |
| [Digits CNN from ONNX](https://danmcleran.github.io/tinymind-rs/benchmarks#digits-model-from-onnx-mobilenetv3-from-tflite) | 2.39 ms (+2%) | 22.7 ms (−2%) | 336 µs (+3%) |
| [MobileNetV3 from TFLite](https://danmcleran.github.io/tinymind-rs/benchmarks#digits-model-from-onnx-mobilenetv3-from-tflite) | 12.4 ms (+2%) | does not fit | 1.63 ms (−17%) |
| [MLPerf Tiny keyword spotting](https://danmcleran.github.io/tinymind-rs/benchmarks#mlperf-tiny-keyword-spotting-ds-cnn) | 108 ms (−7%) | does not fit | 12.9 ms (−20%) |
| [MLPerf Tiny image classification](https://danmcleran.github.io/tinymind-rs/benchmarks#mlperf-tiny-image-classification-resnet-8) | 465 ms (−6%) | does not fit | 64.4 ms (−4%) |
| [Person detection from TFLite](https://danmcleran.github.io/tinymind-rs/benchmarks#person-detection-three-arena-plans) | 326 ms (+6%) | does not fit | 40.5 ms (−3%) |
| [256-point FFT](https://danmcleran.github.io/tinymind-rs/benchmarks#quantized-fft) | 420 µs (−16%) | 2.86 ms (−1%) | 63.3 µs (−7%) |
| [SSD box decoding, 192 anchors](https://danmcleran.github.io/tinymind-rs/benchmarks#detection-post-processing-and-on-device-training) | 1.07 ms (+42%) | 20.4 ms (+6%) | 120 µs (−1%) |

- **The C++ can be faster still.** Its build with the Cortex-M4 and M7's DSP instructions
  beats the Rust on every model measured on the F411, and on all but the keyword-spotting
  shaped CNN on the H753.
- **Box decoding is 42% slower on the F411** because it uses `double` arithmetic, which that
  chip does in software, and Rust's routines are about half as fast as the C++
  toolchain's.
- **It also trains on the chip.** The anomaly example trains in 0.27 s on the F411 and
  4.5 s on the L031, and XOR training gives the desktop's weights bit for bit.
- **Measure your compiler settings.** On a Cortex-M4F, `-C target-cpu=cortex-m4` makes
  int8 networks up to a third faster, but small Q16.16 networks about a third slower,
  through an LLVM scheduler issue
  ([llvm/llvm-project#241851](https://github.com/llvm/llvm-project/issues/241851)).

[On-board results](https://danmcleran.github.io/tinymind-rs/benchmarks) has every workload, the memory used, the method and the settings
to try.

## Quick start

Run the examples from a clone of the repository, because some of their data
files are not in the published crate:

```bash
git clone https://github.com/danmcleran/tinymind-rs && cd tinymind-rs
cargo run --release --example xor -- output                              # learn XOR in Q16.16
cargo run --release --example iris -- output                             # train a small classifier
cargo run --release --features std --example vibration_anomaly -- output # find faults in a vibration signal
cargo test --all-features                                                # unit, doc and golden tests
```

An example prints a report, and most write CSV files into the directory you name
(default `output`). Each name below links to a page with the results; the comment
at the top of `examples/<name>.rs` lists every argument and output file. In the
last column, `std` means that the example needs `--features std`, and 1.88 that it
needs Rust 1.88 or later. The datasets keep their own licenses, listed in `NOTICE`.

### Train a network

| Example | What it does | Needs |
|---|---|---|
| [`xor`](https://danmcleran.github.io/tinymind-rs/xor) | XOR in Q16.16, or in Q8.8 with `--format q8.8` |  |
| [`iris`](https://danmcleran.github.io/tinymind-rs/iris) | Iris species, with a ReLU hidden layer |  |
| [`optical_digits`](https://danmcleran.github.io/tinymind-rs/digits) | Handwritten digits, 8x8 images in ten classes |  |
| [`energy_efficiency`](https://danmcleran.github.io/tinymind-rs/energy) | Regression of a building's energy load, with clipped gradients |  |
| [`har_activity`](https://danmcleran.github.io/tinymind-rs/har) | LSTM: four activities from accelerometer windows |  |
| [`air_quality`](https://danmcleran.github.io/tinymind-rs/air-quality) | LSTM: the next hour of a pollutant series |  |
| [`lstm_sinusoid`](https://danmcleran.github.io/tinymind-rs/sinusoid) | LSTM: predict a sine wave, then run on its own outputs |  |
| [`lstm_sinusoid_float`](https://danmcleran.github.io/tinymind-rs/sinusoid) | The same LSTM in Q16.16 and `f64` | `std` |
| [`gru_xor`](https://danmcleran.github.io/tinymind-rs/gru-xor) | GRU: XOR, with the state cleared for each sample |  |
| [`elman_temporal_xor`](https://danmcleran.github.io/tinymind-rs/elman) | Elman against feed-forward on a task that needs memory: 100% against 51% |  |
| [`elman_vowels`](https://danmcleran.github.io/tinymind-rs/vowels) | Which of nine speakers said a vowel: trained in `f64`, run in Q8.8 at the same 92.97% | `std` |
| [`maze`](https://danmcleran.github.io/tinymind-rs/maze) | Q-learning: the way out of a six-room maze |  |
| [`dqn_maze`](https://danmcleran.github.io/tinymind-rs/maze) | The same maze with a deep Q-network |  |

### Watch a sensor, adapt on the device

| Example | What it does | Needs |
|---|---|---|
| [`anomaly`](https://danmcleran.github.io/tinymind-rs/anomaly) | An autoencoder, trained on the device, flags vibration faults |  |
| [`vibration_anomaly`](https://danmcleran.github.io/tinymind-rs/vibration) | Learn normal vibration on the device, then flag three growing faults | `std` |
| [`vibration_faults`](https://danmcleran.github.io/tinymind-rs/vibration-faults) | Tell which fault it is, on machines the classifier has not seen | `std` |
| [`logmel_vibration`](https://danmcleran.github.io/tinymind-rs/logmel) | Fixed-point log-mel bands and MFCCs against the float ones | `std` |
| [`gas_sensor_drift`](https://danmcleran.github.io/tinymind-rs/fine-tuning) | Gas sensors drift; seven ways to adapt from 1 to 20 samples per class |  |
| [`int8_on_device_training`](https://danmcleran.github.io/tinymind-rs/int8-on-device-training) | Adapt an int8 digit classifier to a new sensor, six ways (about two minutes) | 1.88 |

### Run a trained model

| Example | What it does | Needs |
|---|---|---|
| [`float_to_int8`](https://danmcleran.github.io/tinymind-rs/float-to-int8) | A digit classifier trained in `f32` with this crate, turned into int8 and written as a Rust module | `std` |
| [`int8_xor`](https://danmcleran.github.io/tinymind-rs/int8#example-a-pytorch-trained-xor-network) | A small int8 network trained in PyTorch | `std` |
| [`imported_mlp`](https://danmcleran.github.io/tinymind-rs/int8#importing-a-pytorch-model) | Two dense models from the PyTorch importer | `std` |
| [`imported_cnn`](https://danmcleran.github.io/tinymind-rs/int8#importing-a-pytorch-model) | Three convolutional models from the PyTorch importer | `std` |
| [`imported_lstm`](https://danmcleran.github.io/tinymind-rs/int8#importing-a-pytorch-model) | Two LSTM models from the PyTorch importer | `std` |
| [`imported_onnx`](https://danmcleran.github.io/tinymind-rs/int8#importing-an-onnx-model) | Five int8 models quantized by ONNX Runtime, and four int4 or 16x8 variants |  |
| [`onnx_digits_int8`](https://danmcleran.github.io/tinymind-rs/onnx-digits) | A residual digit classifier in int8, int4, 3-bit palettized and 16x8 | 1.88 |
| [`tflite_digits_int8`](https://danmcleran.github.io/tinymind-rs/tflite-digits) | A Keras digit classifier in a 1,536-byte arena | 1.88 |
| [`tflite_mobilenet_v3_int8`](https://danmcleran.github.io/tinymind-rs/tflite-mobilenet-v3) | A scaled-down MobileNetV3 with 30 layers | 1.88 |
| [`tflite_streaming_int8`](https://danmcleran.github.io/tinymind-rs/tflite-streaming) | A fault detector that takes one 20 ms frame at a time | 1.88 |
| [`tflite_fomo_digits_int8`](https://danmcleran.github.io/tinymind-rs/tflite-fomo-digits) | FOMO: find the digits in a 32x32 scene | 1.88 |
| [`tflite_autoencoder_digits_int8`](https://danmcleran.github.io/tinymind-rs/tflite-autoencoder-digits) | Anomalies as what an autoencoder cannot copy | `std`, 1.88 |
| [`tflite_eegnet_int8`](https://danmcleran.github.io/tinymind-rs/tflite-eegnet) | EEGNet: which movement a person imagined, from 2 seconds of EEG. A research benchmark, not a medical device | 1.88 |
| [`tflite_micro_speech_int8`](https://danmcleran.github.io/tinymind-rs/tflite-micro-speech) | Hear "yes" and "no" in 16 kHz audio | 1.88 |
| [`imported_trees`](https://danmcleran.github.io/tinymind-rs/trees) | Two scikit-learn tree models from the tree importer |  |

The seven `tflite_*` examples give TFLite Micro's outputs bit for bit, those of a
build with double rounding, its default until 2026-12-16 (see
[Rounding](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite#rounding)).

`onnx_digits_int8` also has two studies: `--drift` measures test-time adaptation to a
drifting sensor, and `--uncertainty` how well three scores flag wrong predictions.

### Build with the int8 layers

| Example | What it does | Needs |
|---|---|---|
| [`kws_cortex_m_int8`](https://danmcleran.github.io/tinymind-rs/int8#example-a-keyword-spotting-shaped-cnn) | A convolutional network shaped like a keyword spotter, reported layer by layer | `std` |
| [`gbdt_tabular_int8`](https://danmcleran.github.io/tinymind-rs/trees) | Gradient-boosted trees on int8 features | `std` |
| [`state_space_int8`](https://danmcleran.github.io/tinymind-rs/state-space) | State-space (S4-style) layers as a streaming filter | `std` |
| [`mixed_precision_mlp_int8_qformat`](https://danmcleran.github.io/tinymind-rs/mixed-precision) | Int8 layers around a Q8.8 layer | `std` |
| [`transformer_encoder_int8`](https://danmcleran.github.io/tinymind-rs/transformers) | One transformer encoder block | `std` |
| [`transformer_encoder_stack_int8`](https://danmcleran.github.io/tinymind-rs/transformers) | An embedding, positions and two encoder blocks | `std` |
| [`transformer_encoder_stack_softmax_int8`](https://danmcleran.github.io/tinymind-rs/transformers) | The same with softmax attention | `std` |
| [`seq2seq_int8`](https://danmcleran.github.io/tinymind-rs/transformers) | An encoder-decoder transformer | `std` |
| [`seq2seq_softmax_int8`](https://danmcleran.github.io/tinymind-rs/transformers) | The same with softmax attention in the decoder | `std` |
| [`tiny_generate_int8`](https://danmcleran.github.io/tinymind-rs/transformers) | A tiny language model that generates one token per step | `std` |

### Compare with the C++ yourself

```bash
PYTHON=<your python> scripts/compare-with-cpp.sh
```

The script builds tinymind (C++), runs both sides and compares every file. It needs:

- `g++` and a checkout of tinymind (C++) in `../tinymind`, or where `TINYMIND_DIR` says
- a Python with numpy and `scikit-learn==1.9.1` (another version may train other trees,
  which then differ); set `PYTHON` to it, for example to a virtual
  environment's interpreter

A full run also needs these packages. Without `xgboost`, `lightgbm` or `tflite-micro`
the script skips their comparisons; without one of the others it fails:

| Package | What it adds |
|---|---|
| `xgboost-cpu==3.4.1`, `lightgbm==4.7.0` | The rest of the tree importer's models |
| `onnx` | The ONNX importer |
| `tflite==2.18.0`, `flatbuffers==25.12.19`, `ai-edge-litert==2.3.0` | The TFLite importer and translator; they download the MLPerf Tiny models once |
| `tflite-micro==0.dev20261214014540` (Python 3.12) | The TFLite importer's models against TFLite Micro itself. Later builds round once where this crate rounds twice, and differ |

## What is ported

| Rust | tinymind (C++) |
| --- | --- |
| `src/qformat.rs` | `cpp/qformat.hpp`: `QValue`, Truncate and Wrap policies, `i32` and `i16` storage (`Q16_16`, `Q8_8`); `Sqrt` (`SquareRootApproximation` from `cpp/adam.hpp`); `mul_round_toward_zero` (`multiplyRoundTowardZero`, SGD's momentum terms) and `mul_round_nearest` (`multiplyRoundNearest`, SGD's step); `Scalar`, the network value type, for the Q formats, `f32` and `f64` (formerly `Fixed`, kept as a deprecated alias); `QValueRoundUp` (`RoundUpPolicy`: products rounded to nearest, ties up); `mul_int` (`QValue * int`); `Saturating` (`MinMaxSaturatePolicy`: every result clamped to the storage range, over either rounding; tanh and sigmoid for `Saturating<Q16_16>` and `Saturating<Q8_8>`, and for `QValueRoundUp<i32, 16>` and `QValueRoundUp<i16, 8>`); `QFormat`, the sealed trait naming the formats the `int8::bridge` functions take (`QValue`, `QValueRoundUp` and `Saturating` of either) |
| `src/activation.rs` | `cpp/activationFunctions.hpp`, `cpp/lookupTable.hpp`, `cpp/interpolate.hpp`: ReLU, linear, tanh, sigmoid |
| `src/lut.rs` | `cpp/lookupTables.cpp`: Q16.16 and Q8.8 tanh, sigmoid and exp tables, generated by `scripts/extract-luts.py` |
| `src/neuralnet.rs` | `cpp/neuralnet.hpp`, `cpp/gradientClipping.hpp`: one-hidden-layer MLP (`MultilayerPerceptron`), SGD with momentum, Adam or RMSprop, optional gradient clipping, batch size 1, the output logits and the class from them (`output_pre_activations`, `predicted_class`; C++ `getOutputPreActivations`, `getPredictedClass`; not on the inference-only form); and its inference-only form (`InferencePerceptron`, `IsTrainable = false`) |
| `src/network.rs` | `cpp/neuralnet.hpp` (`NeuralNetwork<..., HiddenLayers<...>>`): up to seven hidden layers as a tuple of 1 to 8 `Dense` layers, same training and the same `output_pre_activations` and `predicted_class`; and its inference-only form (`InferenceNetwork` over `InferenceDense` layers, `IsTrainable = false`) |
| `src/optimizer.rs` | `cpp/adam.hpp`, `cpp/rmsprop.hpp`: the `Sgd` (default), `Adam` and `RmsProp` optimizers for both trainable networks; for `f32`/`f64` networks `AdamFloat` and `RmsPropFloat` (`AdamOptimizerFloat`, `RmsPropOptimizerFloat`) |
| `src/training.rs` | `cpp/weightDecay.hpp`, `cpp/learningRateSchedule.hpp`, `cpp/earlyStopping.hpp`, `cpp/teacherForcing.hpp`: L2 weight decay (`WeightDecay`, `L2WeightDecay`) and a step-decay learning-rate schedule (`Scheduled` with `StepDecay`, `StepDecaySchedule`), both wrapping any optimizer of the three trainable networks, early stopping (`EarlyStopping`) and scheduled sampling for training a recurrent network on its own predictions (`ScheduledSampling`) |
| `src/rand.rs` | a re-implementation of glibc `rand()`, which the C++ examples use for weight init and sampling |
| `examples/xor.rs` | `examples/xor/xor.cpp` |
| `examples/iris.rs` | `examples/iris/iris.cpp` |
| `examples/optical_digits.rs` | `examples/optical_digits/optical_digits.cpp` |
| `examples/energy_efficiency.rs` | `examples/energy_efficiency/energy_efficiency.cpp` |
| `src/qlearn.rs` | `cpp/qlearn.hpp`: Q-learning (`QLearner` with `ArgMaxPolicy` and `DefaultLearningPolicy`), its Q values in a `QTable` (`QValueTablePolicy`) or a deep Q-network, `QNetwork` (`QValueNeuralNetworkPolicy`) |
| `examples/maze.rs` | `examples/maze/maze.cpp`, `mazelearner.h` |
| `examples/dqn_maze.rs` | `examples/dqn_maze/dqn_maze.cpp`, `dqn_mazelearner.h` |
| `src/recurrent.rs` | `cpp/neuralnet.hpp` (`LstmNeuralNetwork`, `GruNeuralNetwork`, `ElmanNeuralNetwork`): an LSTM network (`LstmNetwork`), a GRU network (`GruNetwork`) and an Elman network (`ElmanNetwork`) with one hidden layer, trained one step back in time with SGD with momentum, Adam or RMSprop and optional gradient clipping, and `output_pre_activations` and `predicted_class`; and the Elman network's inference-only form (`InferenceElman`, `IsTrainable = false`) |
| `examples/har_activity.rs` | `examples/har_activity/har_activity.cpp` |
| `examples/air_quality.rs` | `examples/air_quality/air_quality.cpp` |
| `examples/elman_temporal_xor.rs` | `examples/elman_temporal_xor/elman_temporal_xor.cpp` |
| `examples/elman_vowels.rs` | `examples/elman_vowels/elman_vowels.cpp`, without its Q4.4 network |
| `examples/gru_xor.rs` | `examples/gru_xor/gru_xor.cpp` |
| `examples/lstm_sinusoid.rs`, `examples/lstm_sinusoid_float.rs` | `examples/lstm_sinusoid/lstm_sinusoid.cpp`, `examples/lstm_sinusoid_float/lstm_sinusoid_float.cpp` |
| `src/head.rs` | `cpp/densehead.hpp`, `cpp/prototypehead.hpp`: head-only fine-tuning, a trainable dense head (`DenseHead`, softmax cross-entropy or squared error) and a nearest-class-mean head (`PrototypeHead`, squared Euclidean or Manhattan distance) on top of a frozen model |
| `examples/gas_sensor_drift.rs` | `examples/gas_sensor_drift/gas_sensor_drift.cpp` |
| `examples/logmel_vibration.rs` | `examples/logmel_vibration/logmel_vibration.cpp` |
| `examples/vibration_anomaly.rs` | `examples/vibration_anomaly/vibration_anomaly.cpp` |
| `examples/vibration_faults.rs` | `examples/vibration_faults/vibration_faults.cpp` |
| `examples/onnx_digits_int8.rs` | `examples/onnx_digits_int8/onnx_digits_int8.cpp` (its `--drift` and `--uncertainty` studies too, with its fitted `uncertainty_combiner.hpp`), its `model.hpp`, `model_int4.hpp`, `model_int16x8.hpp`, `model_palette.hpp` and `model_adapt.hpp` (regenerated here from its `models/*.onnx` by `tools/import_onnx`) and `reference.hpp` |
| `examples/tflite_digits_int8.rs` | `examples/tflite_digits_int8/tflite_digits_int8.cpp`, its `model.hpp` (regenerated here from its `models/digits_int8.tflite` by `tools/import_tflite`) and `reference.hpp` |
| `examples/tflite_mobilenet_v3_int8.rs` | `examples/tflite_mobilenet_v3_int8/tflite_mobilenet_v3_int8.cpp`, its `model.hpp` (regenerated here from its `models/mobilenet_v3_int8.tflite` by `tools/import_tflite`) and `reference.hpp` |
| `examples/tflite_fomo_digits_int8.rs` | `examples/tflite_fomo_digits_int8/tflite_fomo_digits_int8.cpp`, its `model.hpp` (regenerated here from its `models/fomo_digits_int8.tflite` by `tools/import_tflite` with `fomo=10`) and `reference.hpp` |
| `examples/tflite_autoencoder_digits_int8.rs` | `examples/tflite_autoencoder_digits_int8/tflite_autoencoder_digits_int8.cpp` (without its host timing mode), its `model.hpp` (regenerated here from its `models/autoencoder_digits_int8.tflite` by `tools/import_tflite` with `reconstruction=True`) and `reference.hpp` |
| `examples/tflite_eegnet_int8.rs` | `examples/tflite_eegnet_int8/tflite_eegnet_int8.cpp` (without its host timing mode), its `published_model.hpp` and `swapped_model.hpp` (regenerated here from its `models/*.tflite` by `tools/import_tflite`) and `reference.hpp` (20 trials and TFLite Micro's outputs) |
| `examples/tflite_micro_speech_int8.rs` | `examples/tflite_micro_speech_int8/tflite_micro_speech_int8.cpp`, its `frontend.hpp` and `model.hpp` (regenerated here from its `models/audio_preprocessor_int8.tflite` and `models/micro_speech_quantized.tflite` by `tools/import_tflite`) and `reference.hpp` (TFLite Micro's features and scores) |
| `examples/tflite_streaming_int8.rs` | `examples/tflite_streaming_int8/tflite_streaming_int8.cpp`, its `model.hpp` and `model_stream.hpp` (regenerated here from its `models/streaming_int8.tflite` by `tools/import_tflite`) and `reference.hpp` |
| `examples/int8_on_device_training.rs` | `examples/int8_on_device_training/int8_on_device_training.cpp` and its `model_<method>.hpp` and `model_<method>_q.hpp` (regenerated here from `examples/onnx_digits_int8/models/digits_int8.onnx` by `tools/import_onnx` with `trainable=`) |
| `examples/float_to_int8.rs` | no counterpart: a digit classifier trained in `f32`, turned into int8 and written as a Rust module |
| `examples/anomaly.rs` | no counterpart: an on-device anomaly-detection demo built from the ported parts |
| `src/int8.rs` | `cpp/qaffine.hpp`, `cpp/qdense.hpp`, `cpp/qpointwiseconv2d.hpp`, `cpp/qactivations.hpp`, `cpp/qsoftmax_fixedpoint.hpp`: requantizer, int8 dense layer (per-tensor and per-channel), quantized ReLU, activation tables, softmax |
| `src/int8/conv.rs` | `cpp/qconv2d.hpp`, `cpp/qdepthwiseconv2d.hpp`, `cpp/qpointwiseconv2d.hpp`: int8 2D convolution (per-tensor and per-channel), depthwise and pointwise convolution, with zero-point padding |
| `src/int8/conv_general.rs` | `cpp/qconvgeneral.hpp`, `cpp/qconvtranspose2d.hpp`: the general int8 convolution with dilation and groups (`QConv2DGeneral`: dilated, grouped, and depthwise with a depth multiplier) and the transposed convolution (`QConvTranspose2D`, TFLite TRANSPOSE_CONV, ONNX ConvTranspose) |
| `src/int8/pool.rs` | `cpp/qpool2d.hpp`: int8 max, average and global average pooling, max and average optionally padded (TFLite SAME pooling, ONNX padded pools); an average over a map too large for a 32-bit sum is taken in 64 bits |
| `src/int8/add.rs` | `cpp/qadd.hpp`: int8 elementwise addition (TFLite ADD), for residual connections, also in place over either input, and with a broadcast scalar or per-channel operand (`QAddBroadcast`); subtraction likewise (`QSub`, `QSubBroadcast`, TFLite SUB, the broadcast operand on either side) |
| `src/int8/fft.rs` | `cpp/qfft1d.hpp`, `buildQFFTTwiddles` in `cpp/include/qcalibration.hpp`: radix-2 FFT on int16 samples with Q1.15 twiddle tables (forward scaled by 1/N, inverse, bin magnitudes), the real-input FFT `QRFft1D` (`QRFFT1D`: N real samples to N/2 + 1 bins with an N/2-point inner transform, from the same tables), and the twiddle-table builder |
| `src/int8/train.rs` | `cpp/qtrain.hpp`: on-device training of a frozen int8 network: backward passes of the dense, pointwise, convolution and depthwise layers and the max, average and global average pools, SGD steps written back into the int8 weights and `i32` biases (biases only, every weight, or chosen output channels), and the masks that zero the deltas of clamped outputs; deltas in `f32`, `f64` or a Q format, whose sums and steps stop at the ends of the format |
| `src/int8/detection.rs` | `cpp/qdetection.hpp`: SSD detection post-processing (TFLite's `TFLite_Detection_PostProcess`, TFLite Micro's results): box decoding against anchors from host-built tables, fast and regular non-maximum suppression on the int8 scores, with host-side table, threshold and box-validity builders |
| `src/int8/fomo.rs` | `cpp/qfomo.hpp`: FOMO centroid detection (`QFomoDecoder`): the cells of a per-cell class map whose best foreground score passes a threshold, grouped by class into 4- or 8-connected objects with a caller-owned work space, each reported with its class, best score, size and score-weighted centroid, the strongest kept first |
| `src/int8/uncertainty.rs` | `cpp/quncertainty.hpp`: uncertainty gating for int8 and int16 classifiers: the logit margin and largest probability as scores, a score histogram with its split-conformal threshold, a streaming quantile, an abstention gate, integer log2, entropy, Jensen-Shannon divergence, cosine drift and sigmoid, and `QTemporalUncertainty`, a temporal score over a stream (divergence and feature drift at lags 1, 2 and 4, class flips, confidence) through a logistic combiner with Q12 weights |
| `src/int8/microfrontend.rs` | `cpp/qmicrofrontend.hpp` (its `buildQSignalRfftTwiddles` as `calibration::build_signal_rfft_twiddles`): TensorFlow Lite Micro's micro_speech audio front end (`QMicroFrontend`): window, auto-scaled int16 real FFT, energy, mel filterbank, square root, spectral-subtraction noise reduction, PCAN gain control, log and int8 output, each step public, with TFLite Micro's features bit for bit |
| `src/int8/weight_blob.rs` | `cpp/qweightblob.hpp`: weight blobs, a generated model's trained values in one byte image (layout hash, CRC-32s) that the importers' `weights_blob` modules check and bind at run time (`bind_weights`), byte-compatible with tinymind (C++)'s; CRC-32, the checks and the field decoders |
| `src/int8/palette.rs` | `cpp/qpalette.hpp`: dense, convolution and depthwise layers over palettized weights (`QDensePalettized`, `QConv2DPalettized`, `QDepthwiseConv2DPalettized`: 1- to 7-bit indices packed big-endian into a bit stream, into one table of int8 values per output channel or one for the tensor, TFLite Micro's LUT compression), with the same results as the int8 layers on the decoded weights; packing and reading helpers |
| `src/int8/int4.rs` | `cpp/qint4.hpp`: dense, convolution and depthwise layers over int4 weights packed two per byte (TFLite and ONNX nibble order), with the same results as the int8 layers on the same weights; packing helpers, and per-channel int4 quantization (feature `std`) |
| `src/int8/mel.rs` | `cpp/qmel.hpp`: log-mel spectrogram of int16 frames (pre-emphasis, window, per-frame block scaling, the real FFT, mel filters, natural log) and MFCCs (`QLogMelSpectrogram`, `QMfcc`), with host-side builders for the Hann window, the mel filters and the DCT |
| `src/int8/features.rs` | `cpp/qfeatures.hpp`: integer features of sensor windows: time-domain statistics (`QTimeStats`: mean, RMS, standard deviation, peak, peak-to-peak, crest factor, skewness, excess kurtosis, zero crossings) and log energies in rectangular bands of FFT bins with the broadband energy, spectral centroid and peak bin (`QBandEnergies`), the band tables from bin edges (`bands_from_edges`), and host-side builders for edges from frequencies or log-spaced |
| `src/int8/anomaly.rs` | `cpp/qanomaly.hpp`: anomaly scores for int8 feature vectors, k-means distance in units of each cluster's radius (`QKMeansAnomaly`), a trainer that learns the centroids, feature weights and radii on the device one sample at a time (`QKMeansAnomalyTrainer`), a diagonal Gaussian mixture (`QDiagGaussianAnomaly`) and one with full covariance matrices (`QGaussianAnomaly`), both built from a float fit on the host, and an autoencoder's root mean squared reconstruction error, int8 or 16x8 (`QReconstructionError`) |
| `src/int8/compose.rs` | `cpp/qmul.hpp`, `cpp/qpad.hpp`, `cpp/qconcat.hpp`: int8 elementwise multiplication (TFLite MUL; also in place, and with a broadcast scalar or per-channel operand, `QMulBroadcast`, for squeeze-and-excite gates), explicit padding (PAD and PADV2, along the channels too) and channel concatenation (CONCATENATION) of two inputs (`QConcat`) or of any number, one slice per input (`QConcatSlice`, `QConcatSliceRequantized`) |
| `src/int8/recurrent.rs` | `cpp/qlstm.hpp`, `cpp/qgru.hpp`: int8 LSTM cell (int8 or int16 cell state) and GRU cell, one time step at a time |
| `src/int8/layernorm.rs`, `src/int8/embedding.rs` | `cpp/qlayernorm.hpp`, `cpp/qembedding.hpp`, `cpp/qpositional.hpp`: layer normalization over each row (`QLayerNorm1D`, with its integer inverse square root `inv_sqrt_q30`), a token embedding table, optionally requantized (`QEmbedding`), and a positional encoding added through a `QAdd` (`QPositionalEncoding1D`); the host builders (`quantizeLayerNormGamma`, `quantizeLayerNormBeta`, `buildQLayerNormOutputParams`, `quantizeLayerNormEpsilon`, `sinusoidalPositionalTable`) as `calibration::quantize_layer_norm_gamma`, `quantize_layer_norm_beta`, `build_layer_norm_output_params`, `quantize_layer_norm_epsilon` and `sinusoidal_positional_table` |
| `src/int8/attention.rs` | `cpp/qattention1d.hpp`, `cpp/qattention_softmax.hpp`, `cpp/qcausalattention1d.hpp`, `cpp/qcausalattention_softmax.hpp`, `cpp/qkvcache.hpp`, `cpp/qmha.hpp`: int8 self-attention: linear attention, `Q (K^T V)` with no softmax (`QAttention1D`), several heads side by side (`QMultiHeadLinearAttention1D`), softmax attention through a 256-entry exp table (`QAttentionSoftmax1D`), and their causal forms, which decode one token at a time from a running `K^T V` state (`QCausalAttention1D`, `QLinearKvState`) or a key/value cache (`QCausalAttentionSoftmax1D`, `QSoftmaxKvCache`); `buildQSoftmaxExpLUT` and `qAttentionInvSqrt` as `calibration::build_softmax_exp_lut` and `attention_inv_sqrt` |
| `src/int8/cross_attention.rs` | `cpp/qcrossattention.hpp`: int8 encoder-decoder cross-attention, the decoder's queries against a fixed encoder memory whose keys and values are prefilled once: linear (`QCrossAttention1D`, the memory collapsed into one `K^T V` matrix) and softmax (`QCrossAttentionSoftmax1D`, the memory in a `QSoftmaxKvCache`), each queried one decoder token at a time or over a whole sequence |
| `src/int8/ssm.rs` | `cpp/qssm.hpp`: diagonal state-space layers (`QStateSpace1D`, the linear time-invariant form of S4-style models; `QSelectiveStateSpace1D`, its input drive scaled by a hard-sigmoid gate of the input, Mamba-style; coefficients per channel in `SsmCoefficients`), `step` by step or over a whole sequence, with a state of one `i32` per channel; `buildQSSMParams` and `buildQSelectiveGateParams` as `calibration::build_ssm_params` and `build_selective_gate_params` |
| `src/int8/batchnorm.rs` | `cpp/qbatchnorm.hpp`: standalone int8 batch normalization over an NHWC tensor or a sequence (`QBatchNorm2D`, `QBatchNorm1D`), one multiplier, shift and offset per channel, for a norm not folded into the convolution before it (`calibration::fold_batch_norm` folds one) |
| `src/int8/bridge.rs` | `cpp/qbridge.hpp` (`int8::bridge`): conversions between the int8 affine grid and the Q formats, integer only (a Q0.31 multiplier and shift built on the host) or through `f32`, and `f32` to and from either, one value or a buffer at a time |
| `src/int8/sequence.rs` | `cpp/qlstmsequence.hpp`, `cpp/qsvdf.hpp`: TFLite's integer LSTM over a whole sequence (`QLstmSequence`, UNIDIRECTIONAL_SEQUENCE_LSTM as TFLite Micro computes it: Q3.12 gates, an int16 cell state, an optional cell clip) and SVDF (`QSvdf`, the keyword-spotting layer, with an int8 or int16 state the caller keeps between frames) |
| `src/int8/minmax.rs` | `cpp/qminmax.hpp`: the elementwise maximum and minimum of two tensors on one grid, either broadcast (`QMinMaxBroadcast`, TFLite MAXIMUM and MINIMUM), and the maximum and the index of the first maximum along an axis (`QReduceMax`, `QArgMax`) |
| `src/int8/prelu.rs` | `cpp/qprelu.hpp`: PReLU with an int8 slope tensor, one slope per channel, per element or for the whole tensor (`QPRelu`, TFLite PRELU) |
| `src/int8/layout.rs` | `cpp/qlayout.hpp` (`QSlice`, `QTranspose`): one slice along an axis (TFLite SLICE, STRIDED_SLICE with unit strides, and each output of SPLIT) and a 4-D transpose (TRANSPOSE) |
| `src/int8/resize.rs` | `cpp/qresize.hpp`: nearest-neighbour resizing by index tables (`QResizeNearest2D`, TFLite RESIZE_NEAREST_NEIGHBOR) and TFLite's integer bilinear resizing with `align_corners` or `half_pixel_centers` (`QResizeBilinear2D`, RESIZE_BILINEAR) |
| `src/int8/matmul.rs` | `cpp/qbatchmatmul.hpp`: batched int8 matrix products, either operand transposed or broadcast over the batches (`QBatchMatMul`, TFLite BATCH_MATMUL) |
| `src/int8/tta.rs` | `cpp/qtta.hpp`: forward-only test-time adaptation of int8 convolutions in integer arithmetic (FORGE): `QTtaCalibrator` measures each channel's accumulator statistics on clean frames, `QTtaAdapter` keeps running ones on the device and folds the correction into the layer's requantizers and biases (`QConv2DPerChannel`, `QDepthwiseConv2D`, `QPointwiseConv2DPerChannel`) |
| `src/int16x8.rs`, `src/int16x8/` | the int16 paths of `cpp/qaffine.hpp`, `cpp/qdense.hpp`, `cpp/qconv2d.hpp`, `cpp/qdepthwiseconv2d.hpp`, `cpp/qpool2d.hpp`, `cpp/qadd.hpp`, `cpp/qactivations.hpp`, `cpp/qsoftmax_fixedpoint.hpp` and `cpp/qsoftmax16_tables.hpp`: TFLite's 16x8 scheme (int16 activations, int8 weights, int64 accumulators): the 64-bit requantizer, dense, convolution, depthwise, max-pooling and average-pooling (optionally padded) layers (with `i32` biases too, `int16x8::acc32`), int16 addition, TFLite's 513-entry interpolated int16 activation tables and its int16 softmax, TFLite Micro's int16 sigmoid, tanh and softmax tables, with host-side calibration (feature `std`) |
| `src/int8/calibration.rs` | `cpp/include/qcalibration.hpp`, `cpp/qactivations.hpp`: host-side calibration (feature `std`) |
| `src/tree.rs` | `cpp/qtree.hpp`: quantized decision tree (`QDecisionTree`) and gradient-boosted ensemble (`QGbdt`) over a shared node pool, and the packed tree of the `QTreeCompactEval` policy (`QCompactTree`, `QCompactTreeNode`), whose tables the tree importer packs as the C++ does at compile time; not the compile-time `QStatic*` types |
| `examples/gbdt_tabular_int8.rs` | `examples/gbdt_tabular_int8/gbdt_tabular_int8.cpp` |
| `examples/state_space_int8.rs` | `examples/state_space_int8/state_space_int8.cpp` |
| `examples/mixed_precision_mlp_int8_qformat.rs` | `examples/mixed_precision_mlp_int8_qformat/mixed_precision_mlp_int8_qformat.cpp` |
| `examples/transformer_encoder_int8.rs`, `examples/transformer_encoder_stack_int8.rs`, `examples/transformer_encoder_stack_softmax_int8.rs`, `examples/seq2seq_int8.rs`, `examples/seq2seq_softmax_int8.rs`, `examples/tiny_generate_int8.rs` | `examples/transformer_encoder_int8`, `examples/transformer_encoder_stack_int8`, `examples/transformer_encoder_stack_softmax_int8`, `examples/seq2seq_int8`, `examples/seq2seq_softmax_int8`, `examples/tiny_generate_int8` |
| `examples/int8_xor.rs` | `examples/pytorch_quant/xor/xor_quant.cpp` |
| `examples/kws_cortex_m_int8.rs` | `examples/kws_cortex_m_int8/kws_cortex_m_int8.cpp` |
| `tools/import_pytorch/` | `apps/import_pytorch/tinymind_import.py`: the PyTorch importer, emitting Rust |
| `tools/import_onnx/` | `apps/import_onnx/tinymind_import_onnx.py`: the ONNX Runtime int8 importer (its parser unchanged), emitting Rust with a `forward`, including the general, transposed and grouped convolutions, padded pools, broadcast and constant additions and multiplications, concatenations and hard-swish of tinymind (C++) v21.0, GELU of v22.0, ELU, and v24.0's `Sub`, `Max`, `Min`, `PRelu`, `LeakyRelu`, `Pad`, `Resize`, `Split`, `Slice`, `Transpose`, `MatMul` of two activations, `ReduceMax` and `ArgMax` (arena form); with `apps/import_onnx/tinymind_model_codegen.py`'s int4, 16x8 and palette helpers and its arena and streaming planners (unchanged), the same model with int4 or palettized weights or int16 activations, in a planned arena; with `weights_blob`, a module that binds its trained values at run time from a weight blob, and the blob (tinymind (C++)'s format, written by its code generator's writer, unchanged); with `trainable=`, a module that trains chosen layers on the device (`backward`, through `int8::train`, planned by its code generator's training planner, unchanged); with `adapt=`, a module that adapts chosen convolutions to a drifting input at test time (`calibrate`, `forward_adapted`, through `int8::QTtaAdapter`, checked by its code generator's `plan_adaptation`, unchanged); with `overlap=` (on by default) and `overlap_band_rows=`, an arena where a convolution or pool writes its output over an input that dies with it, run in bands of output rows (its code generator's `overlap_displacement`, unchanged); with `row_stream=` (v26.0), the first convolutions and pools run as one row-streamed stage whose inner activations live only in windows of rows (its code generator's `plan_row_stream`, unchanged); FOMO models, whose last softmax runs over each grid cell's classes, and with `fomo=N` the module's `FomoDecoder` for the grid; with `uncertainty=`, a `model_uncertainty` scoring each output (`int8::uncertainty`, v25.0); with `reconstruction=`, an autoencoder's `model_reconstruction_error` (`int8::QReconstructionError`, v28.0); `apps/import_onnx/tinymind_qat.py` (unchanged), int4 quantization-aware training |
| `tools/import_tflite/` | `apps/import_tflite/tinymind_import_tflite.py`, `tinymind_import_frontend.py` and `tflite_flatbuffer.py`: the int8 and 16x8 TFLite importer (its flatbuffer reader and parser unchanged), emitting Rust in a planned arena or, with `--streaming`, a `step` that takes one frame per call, dilated, grouped, depth-multiplier and transposed convolutions, broadcast and constant additions and multiplications, concatenations, hard-swish and padded pools as tinymind (C++) v21.0's importer takes them, GELU (v22.0), ELU, and of v24.0 Keras LSTMs (UNIDIRECTIONAL_SEQUENCE_LSTM with its STRIDED_SLICE and SLICE ops), SVDF (a stateful module: `State`, `reset`), SUB, MAXIMUM, MINIMUM, LEAKY_RELU, PRELU, PAD and PADV2 (height, width and channels), REDUCE_MAX, ARG_MAX, RESIZE_NEAREST_NEIGHBOR, RESIZE_BILINEAR, SPLIT, SPLIT_V, TRANSPOSE and BATCH_MATMUL, of v25.0 models compressed by TFLite Micro's tool (TFLM_DECODE, LUT method; the compressed layers palettized, or decoded with `--decode-luts`) and FOMO models, whose softmax runs over each cell's classes (with `--fomo N` also a `FomoDecoder` for the grid), with `--uncertainty` a `model_uncertainty` scoring each output (`int8::uncertainty`), with `--reconstruction` an autoencoder's `model_reconstruction_error` (`int8::QReconstructionError`, v28.0), with `--palette-bits` palettized weights, with `--weights-blob` a module bound at run time from the weight blob it also writes, with `--train` a module that trains chosen layers on the device, with `--adapt` one that adapts chosen convolutions at test time, with `--no-overlap`, `--overlap-all` and `--overlap-band-rows` the arena's overlap options, with `--row-stream [N]` a row-streamed stage (v26.0), and SSD detectors ending in TFLite's detection post-processing; the audio front end importer (`tinymind_import_frontend.py`, its parser unchanged), which writes a TFLite Micro audio preprocessor model's tables and configuration as a Rust module for `QMicroFrontend`; and `benchmarks/framework_comparison_f411/gen/make_mlperf.py`: the TFLite translator (`tflite_translator.py`) the board benchmark's MLPerf keyword-spotting and ResNet-8 models come from (its streaming wake word model comes from the importer) |
| `tools/uncertainty/` | `apps/uncertainty/tinymind_uncertainty.py`: the combiner fitter of the temporal uncertainty score (its integer mirror of the tracker and its logistic fit unchanged), writing the weights as a Rust module; `examples/onnx_digits_int8/fit_uncertainty.py` as `example_digits.py` |
| `tools/features/` | `apps/features/tinymind_features.py`: the bit-exact Python mirror of the sensor features and their table builders (unchanged), writing a `QBandEnergies` and its tables as a Rust module in place of the C++ header |
| `tools/import_trees/` | `apps/import_trees/tinymind_import_trees.py`: the scikit-learn / XGBoost / LightGBM tree importer (scikit-learn's `IsolationForest` as a path-length ensemble), emitting Rust |
| `examples/imported_trees.rs` | two models written by that importer, checked against tinymind (C++)'s importer + C++ runtime |
| `examples/imported_cnn.rs` | three convolutional models written by the PyTorch importer, checked against tinymind (C++)'s importer + C++ runtime |
| `examples/imported_lstm.rs` | two LSTM sequence models written by the PyTorch importer, checked against tinymind (C++)'s importer (identical parameters) and its calibration functions + `QLSTMCell` |
| `examples/imported_mlp.rs` | two models written by the PyTorch importer, checked against tinymind (C++)'s importer + C++ runtime |
| `examples/imported_onnx.rs` | five models written by the ONNX importer (two residual networks) and four int4 and 16x8 variants, checked against tinymind (C++)'s ONNX importer + C++ runtime and its code generator |

Everything else in tinymind (C++) is not ported: other Q
formats, unsigned and 8/64-bit storage, the other activations, recurrent
networks with more than one hidden layer, the fp16 and bf16 bridges (stable
Rust has no `f16`) and bridges for affine types other than `i8`,
the int8 quantization tiers, SIMD backends, and so on.

## How equivalence is proven

A ported path is accepted when it gives the same bits as tinymind (C++), not close
results. CI runs these checks on every pull request, and none can be merged unless
they pass:

| Check | What it shows |
|---|---|
| **Golden tests** | The examples write the same files as the C++ examples, byte for byte |
| **Sweeps** | The layers give the C++ layers' results on random and extreme inputs, sizes and parameters |
| **Live comparison** | `scripts/compare-with-cpp.sh` builds the C++, runs both sides and compares every file: 443 checks today |
| **Importers** | The model importers give what tinymind (C++)'s importers give, and the TFLite one also gives the outputs of a TFLite Micro that rounds twice |
| **Arithmetic oracle** | Every `QValue` operation matches exact arithmetic, on every pair of operands in Q8.8 |
| **Kani proofs** | For every input, with layers of small sizes: no panics in the layers and networks, and exact rounding and limits in the arithmetic (`src/kani_proofs.rs`) |
| **No reachable panics** | A Cortex-M image that calls every public function that runs on a device links without a panic handler (`ci/panic-never`) |
| **Cortex-M in QEMU** | The board workloads and most sweeps give the same results on a Cortex-M4 and a Cortex-M0 (`scripts/qemu-bench.sh`) |
| **Lookup tables** | `src/lut.rs` is what `scripts/extract-luts.py` generates from the C++ source |

### Fuzzing in CI

CI also fuzzes this crate against tinymind (C++). Fourteen libFuzzer harnesses give both
libraries the same input and fail if the results differ, a sanitizer finds an error in
the C++, the Rust panics, or an input hangs.

| When | How long, for each harness |
|---|---|
| Every night | 30 minutes, three hours on Sundays |
| Pull requests that change the library | One minute |

The harnesses cover most int8 and 16x8 layers, the audio front ends, on-device training,
the fine-tuning heads and the decision trees. The inputs found so far are kept from run to
run, and replayed in 32-bit builds. A random search must not block unrelated work, so it
does not decide whether a pull request can be merged. To run one yourself:
`scripts/fuzz-diff.sh layers 60`.

### Rules that keep the checks honest

- **Goldens come from the C++ build**, never from this crate's output. The one exception
  is the `anomaly` example, which has no C++ counterpart.
- **The C++ version is pinned.** `TINYMIND_REF` records the tinymind (C++) commit that the
  port was last verified against.
- **A new check must fail first**, on a defect planted for it, before it is trusted.

`cargo test --all-features` runs the golden tests and the sweeps.
[`tests/README.md`](https://github.com/danmcleran/tinymind-rs/blob/master/tests/README.md)
says what each suite covers, and
[Equivalence with tinymind (C++)](https://danmcleran.github.io/tinymind-rs/equivalence)
describes every check in detail.

Separately from these checks, the tinymind-rattle experiment proves much of a copy
of the library: see [Proved with Rattle](#proved-with-rattle).

## Contributing

Contributions are welcome: bug reports, documentation, tests, timings on other
boards, and code.
[CONTRIBUTING.md](https://github.com/danmcleran/tinymind-rs/blob/master/CONTRIBUTING.md)
says what fits, which rules are firm and how to run the checks.

## License

MIT. See `LICENSE` and `NOTICE`.
