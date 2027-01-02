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
- **Backed by proofs.** On every pull request, [Kani](https://model-checking.github.io/kani/)
  proves for this code that no input makes a layer or network of small size panic, and that
  the arithmetic rounds and saturates as specified. Separately, 99% of the functions of an
  adapted copy, built with the verified language Rattle, have a proved contract on what they
  return or change: [what that means, and what not](#proved-with-rattle).

Free, open source software under the MIT license.
Documentation and API reference: <https://danmcleran.github.io/tinymind-rs/>

## Use it

```toml
[dependencies]
tinymind = "0.10.0"
# On the host, to turn a network into int8, and for tanh, sigmoid, AdamFloat and RmsPropFloat in f32 and f64:
# tinymind = { version = "0.10.0", features = ["std"] }
# The same float math without std (for example on a Cortex-M4F):
# tinymind = { version = "0.10.0", features = ["libm"] }
```

The importers, the examples and the board project below are in this repository, not in
the published crate:
`git clone --branch v0.10.0 https://github.com/danmcleran/tinymind-rs`. What the importers
write fits the crate of the same version.

### Run a model from TensorFlow Lite

The importer writes an int8 `.tflite` model as one Rust file. It needs Python 3.10 or later
with numpy, not TensorFlow. The clone has a small model to try, which reads 8x8 images of
handwritten digits:

```bash
python3 tools/import_tflite/tinymind_import_tflite.py data/digits_int8.tflite model.rs model
```

Move `model.rs` into your own project's `src/` and call it:

```rust,ignore
mod model;

// A real value x goes in as x / model::INPUT_SCALE + model::INPUT_ZERO_POINT, rounded.
let input: model::Input = [[[-128]; 8]; 8];
// All the RAM that the network's activations need. The weights stay in flash.
let mut arena: model::Arena = [0; model::ARENA_BYTES];
let output: model::Output = model::forward(&input, &mut arena);
```

The file needs Rust 1.88 or later (1.85 with `--no-arena`).
The outputs are TensorFlow Lite Micro's, bit for bit. Versions from 2026-12-16 on round
once where older ones rounded twice. This crate rounds twice unless you set a compiler flag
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

let [y] = net.feed_forward(&[Q16_16::from_int(1), Q16_16::from_int(0)]);
assert!(y.to_f64() > 0.9);
```

`f32` and `f64` work too, with the `std` or `libm` feature, which `Tanh` and `Sigmoid` need
for them. Their values are ordinary numbers: `net.feed_forward(&[1.0, 0.0])`. The
[API reference](https://docs.rs/tinymind) starts with a table of what to use for what.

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
For version 0.10.0:

- **The work on the proofs found seventeen faults** that no test, fuzzer or
  comparison here had found.
  [Most need unusual sizes, settings or values, two do not](https://danmcleran.github.io/tinymind-rs/rattle#what-the-proofs-found).
  All are fixed, the last one in 0.9.0.
- **99% of its functions have a proved contract on what they return or change**,
  for every input that the contract allows: the fixed-point arithmetic, the int8
  and 16x8 layers, the builders that turn a model's real-valued ranges into their
  settings, attention, the FFTs and audio front ends, decision trees, SSD
  detection, and the training step of every network. Many layers are proved for any size. This counts functions, not how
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
for bit against it.

- **The API is not stable yet.** Before 1.0, a new minor version (0.9 to 0.10) may break
  code that uses the crate. A patch version (0.10.0 to 0.10.1) will not. The
  [changelog](https://github.com/danmcleran/tinymind-rs/blob/master/CHANGELOG.md) marks
  every such change as **Breaking** and says what to do.
- **Much of the code is written with an AI assistant, Claude,** under the maintainer's
  direction. That is one reason for checks that do not trust the author:
  [comparison with the C++](#how-equivalence-is-proven), fuzzing and
  [proofs](#proved-with-rattle).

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

[What is ported](https://danmcleran.github.io/tinymind-rs/ported) lists every file with
its C++ source, and what is not ported yet.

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
| [Int8 digits classifier (dense)](https://danmcleran.github.io/tinymind-rs/benchmarks#int8-mlp) | 142 µs (+5%) | 1.14 ms (+12%) | 14.7 µs (−21%) |
| [Keyword-spotting shaped CNN](https://danmcleran.github.io/tinymind-rs/benchmarks#int8-convolutions-a-kws-shaped-cnn) | 1.91 ms (+7%) | 20.4 ms (−8%) | 234 µs (−18%) |
| [Digits CNN from ONNX](https://danmcleran.github.io/tinymind-rs/benchmarks#digits-model-from-onnx-mobilenetv3-from-tflite) | 2.38 ms (+2%) | 22.7 ms (−2%) | 335 µs (+3%) |
| [Heartbeat classifier from TFLite](https://danmcleran.github.io/tinymind-rs/benchmarks#heartbeat-classifier) | 1.22 ms (+10%) | 9.40 ms (+3%) | 158 µs (−1%) |
| [MobileNetV3 from TFLite](https://danmcleran.github.io/tinymind-rs/benchmarks#digits-model-from-onnx-mobilenetv3-from-tflite) | 12.4 ms (+2%) | does not fit | 1.61 ms (−18%) |
| [MLPerf Tiny keyword spotting](https://danmcleran.github.io/tinymind-rs/benchmarks#mlperf-tiny-keyword-spotting-ds-cnn) | 108 ms (−7%) | does not fit | 12.9 ms (−20%) |
| [MLPerf Tiny image classification](https://danmcleran.github.io/tinymind-rs/benchmarks#mlperf-tiny-image-classification-resnet-8) | 465 ms (−6%) | does not fit | 64.5 ms (−4%) |
| [Person detection from TFLite](https://danmcleran.github.io/tinymind-rs/benchmarks#person-detection-three-arena-plans) | 326 ms (+6%) | does not fit | 40.6 ms (−3%) |
| [256-point FFT](https://danmcleran.github.io/tinymind-rs/benchmarks#quantized-fft) | 420 µs (−16%) | 2.86 ms (−1%) | 63.3 µs (−7%) |
| [SSD box decoding, 192 anchors](https://danmcleran.github.io/tinymind-rs/benchmarks#detection-post-processing-and-on-device-training) | 1.07 ms (+42%) | 20.4 ms (+6%) | 120 µs (−1%) |

- **The C++ can be faster still.** Its build with the Cortex-M4 and M7's DSP instructions
  beats the Rust on every model measured on the F411, and on all but the keyword-spotting
  shaped CNN on the H753.
- **Box decoding is 42% slower on the F411** because it uses `double` arithmetic, which that
  chip does in software, and Rust's routines are about half as fast as the C++
  toolchain's.
- **It also trains on the chip.** The anomaly example trains in 0.27 s on the F411 and
  4.3 s on the L031, and XOR training gives the desktop's weights bit for bit.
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
git clone --branch v0.10.0 https://github.com/danmcleran/tinymind-rs && cd tinymind-rs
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
| [`imported_mlp`](https://danmcleran.github.io/tinymind-rs/import#importing-a-pytorch-model) | Two dense models from the PyTorch importer | `std` |
| [`imported_cnn`](https://danmcleran.github.io/tinymind-rs/import#importing-a-pytorch-model) | Three convolutional models from the PyTorch importer | `std` |
| [`imported_lstm`](https://danmcleran.github.io/tinymind-rs/import#importing-a-pytorch-model) | Two LSTM models from the PyTorch importer | `std` |
| [`imported_onnx`](https://danmcleran.github.io/tinymind-rs/import#importing-an-onnx-model) | Five int8 models quantized by ONNX Runtime, and four int4 or 16x8 variants |  |
| [`onnx_digits_int8`](https://danmcleran.github.io/tinymind-rs/onnx-digits) | A residual digit classifier in int8, int4, 3-bit palettized and 16x8 | 1.88 |
| [`tflite_digits_int8`](https://danmcleran.github.io/tinymind-rs/tflite-digits) | A Keras digit classifier in a 1,536-byte arena | 1.88 |
| [`tflite_mobilenet_v3_int8`](https://danmcleran.github.io/tinymind-rs/tflite-mobilenet-v3) | A scaled-down MobileNetV3 with 30 layers | 1.88 |
| [`tflite_streaming_int8`](https://danmcleran.github.io/tinymind-rs/tflite-streaming) | A fault detector that takes one 20 ms frame at a time | 1.88 |
| [`tflite_fomo_digits_int8`](https://danmcleran.github.io/tinymind-rs/tflite-fomo-digits) | FOMO: find the digits in a 32x32 scene | 1.88 |
| [`tflite_autoencoder_digits_int8`](https://danmcleran.github.io/tinymind-rs/tflite-autoencoder-digits) | Anomalies as what an autoencoder cannot copy | `std`, 1.88 |
| [`tflite_ecg_int8`](https://danmcleran.github.io/tinymind-rs/tflite-ecg) | Sort heartbeats into three classes, with 720 bytes of weights. Ventricular beats are found in new people, early ones are not. Not a medical device | 1.88 |
| [`tflite_eegnet_int8`](https://danmcleran.github.io/tinymind-rs/tflite-eegnet) | EEGNet: which movement a person imagined, from 2 seconds of EEG. A research benchmark, not a medical device | 1.88 |
| [`tflite_micro_speech_int8`](https://danmcleran.github.io/tinymind-rs/tflite-micro-speech) | Hear "yes" and "no" in 16 kHz audio | 1.88 |
| [`imported_trees`](https://danmcleran.github.io/tinymind-rs/trees) | Two scikit-learn tree models from the tree importer |  |

The eight `tflite_*` examples give TFLite Micro's outputs bit for bit, those of a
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

## How equivalence is proven

A ported path is accepted when it gives the same bits as tinymind (C++), not close
results. CI runs these checks on every pull request, and none can be merged unless
they pass:

| Check | What it shows |
|---|---|
| **Golden tests** | The examples write the same files as the C++ examples, byte for byte |
| **Sweeps** | The layers give the C++ layers' results on random and extreme inputs, sizes and parameters |
| **Live comparison** | `scripts/compare-with-cpp.sh` builds the C++, runs both sides and compares every file: 479 checks today |
| **Importers** | The model importers give what tinymind (C++)'s importers give, also on 600 random models. About 435 of those are checked against TensorFlow Lite's or ONNX's own reference program too, and the networks of the `tflite_*` examples also give outputs recorded from TFLite Micro |
| **Arithmetic oracle** | Every `QValue` operation matches exact arithmetic, on every pair of operands in Q8.8 |
| **Kani proofs** | For every input, with layers of small sizes: no panics in the layers and networks, and exact rounding and limits in the arithmetic (`src/kani_proofs/`) |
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

- **Goldens come from the C++ build**, never from this crate's output. The two exceptions
  are the `anomaly` and `float_to_int8` examples, which have no C++ counterpart.
- **The C++ version is pinned.** `TINYMIND_REF` records the tinymind (C++) commit that the
  port was last verified against.
- **A new check must fail first**, on a defect planted for it, before it is trusted.

`cargo test --all-features` runs the golden tests and the sweeps, in a few minutes.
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
