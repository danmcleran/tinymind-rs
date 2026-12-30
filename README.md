# tinymind-rs

[![crates.io](https://img.shields.io/crates/v/tinymind.svg)](https://crates.io/crates/tinymind)
[![docs.rs](https://docs.rs/tinymind/badge.svg)](https://docs.rs/tinymind)
[![CI](https://github.com/danmcleran/tinymind-rs/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/danmcleran/tinymind-rs/actions/workflows/ci.yml)

tinymind-rs (crate `tinymind`) brings [tinymind (C++)](https://github.com/danmcleran/tinymind),
a header-only C++ library for neural networks on embedded systems, to Rust. Like
tinymind (C++), it is free, open source software under the MIT license. The library is
`no_std` and allocation-free, and every ported path is verified bit-for-bit
against the C++ build (floating point: with `std` on a glibc host): the XOR example's weights, training log and decision
surface are byte-identical to the C++ output.

It is most useful on microcontrollers, but it is not only for them: it needs no
operating system, no heap and no other crate, so it runs almost anywhere Rust
compiles, desktops and servers included.

Documentation, including the API reference: <https://danmcleran.github.io/tinymind-rs/>

## Proved with Rattle

[tinymind-rattle](https://github.com/danmcleran/tinymind-rattle) builds a copy of
this library with [Rattle](https://github.com/anthropics/rattle), a
research-preview verified language from Anthropic, and proves what its functions
return or change. Rattle accepted almost all of the crate unchanged: the copy keeps
more than 90% of its lines of code as they are, and adds the contracts and proofs.
For version 0.8.0:

- **The work on the proofs found sixteen faults** that no test, fuzzer or
  comparison here had found.
  [Most need unusual sizes, settings or values, two do not](https://danmcleran.github.io/tinymind-rs/rattle#what-the-proofs-found).
  All are fixed, the last one in 0.8.0.
- **99% of its functions, and every public one, have a proved contract on what
  they return or change**, for every input that the contract allows: the
  fixed-point arithmetic, the int8 and 16x8 layers, the builders that turn a
  model's real-valued ranges into their settings, attention, the FFTs and audio
  front ends, decision trees, SSD detection, and the training step of every
  network. Many layers are proved for any size. This counts functions, not how
  much a contract says: some state everything about a result, a few only one
  property.
- **Where the contracts say little:** for `f32` and `f64`, the contracts of the
  training steps give the operations and their order, not how near a result is to
  the exact one. No contract says that a model is accurate or that training makes
  it better.
- **The whole copy is proved memory safe**, for any input. This crate forbids
  `unsafe` code, so Rust already ensures most of that.

The proofs cover that adapted copy, compiled for x86-64 Linux, not this crate as
rustc compiles it for your target, and nothing here depends on them. Most say what
a function returns if it returns, not that it never panics. The checks on the crate
itself, its own proofs and the search for panics among them, are in
[How equivalence is proven](#how-equivalence-is-proven). What the Rattle proofs
cover, what they found and what they do not say:
<https://danmcleran.github.io/tinymind-rs/rattle>

## Status

tinymind-rs is a partial port of tinymind (C++), and every ported path is
checked bit for bit against it. The API is not stable yet: before 1.0, a minor version may
break it. What it covers:

- **Arithmetic and activations:** Q16.16 and Q8.8 fixed point, wrapping or
  saturating (`Saturating`); ReLU, linear, and lookup-table tanh and sigmoid.
- **Networks and training:** trainable networks with up to seven hidden layers
  (SGD with momentum, Adam or RMSprop; optional gradient clipping, L2 weight
  decay and a step-decay learning-rate schedule; early stopping and scheduled
  sampling for the training loop), inference-only networks of the same depths
  that are just their weights, and floating-point (`f32`, `f64`) networks
  trained with SGD or tinymind (C++)'s floating-point Adam and RMSprop (tanh,
  sigmoid, `pow` and `sqrt` from the math library: feature `std`, or `libm`
  without std).
- **Int8 inference** in the TFLite/CMSIS-NN affine model: the requantizer and
  dense layers; 2D convolution (standard, depthwise and pointwise; dilated,
  grouped or with a depth multiplier; transposed, for upsampling); pooling
  (also padded); elementwise addition (for residual connections), subtraction,
  multiplication, maximum and minimum, also with a broadcast scalar or
  per-channel operand; PReLU, padding (along the channels too), concatenation
  of any number of inputs, slices, transposes, nearest and bilinear resizing
  and batched matrix products; the maximum and arg-max along an axis;
  quantized ReLU, activation tables and a softmax bit-exact with TFLite's;
  LSTM and GRU cells, TFLite's integer LSTM over a whole sequence and SVDF;
  diagonal state-space layers (S4-style, also input-gated) that stream in
  fixed memory; standalone batch normalization; integer and float bridges
  between the int8 grid and the Q formats, for models that run part int8,
  part fixed point; transformer building blocks (layer normalization, token
  embeddings, positional encodings), self-attention (linear and softmax,
  causal with a KV state or cache for token-by-token decoding, multi-head)
  and encoder-decoder cross-attention; radix-2 FFTs on 16-bit samples, complex or real-input.
- **Compact weights:** int4 weights packed two per byte, palettized weights
  (1- to 7-bit indices into int8 tables, as TFLite Micro's LUT compression),
  and weight blobs (a generated model's trained values bound at run time,
  tinymind (C++)'s format).
- **16x8 inference:** TFLite's scheme with int16 activations and int8 weights
  (dense, convolution and depthwise layers with `i64` or `i32` biases, max
  and average pooling, addition, activation tables, softmax, and TFLite
  Micro's int16 sigmoid, tanh and softmax).
- **Audio front ends:** a fixed-point log-mel spectrogram and MFCCs, and
  TensorFlow Lite Micro's micro_speech front end (its features bit for bit).
- **Sensor features:** log energies in any bands of FFT bins with the spectral
  centroid and peak, and a window's mean, RMS, crest factor, skewness, kurtosis
  and zero crossings, for vibration and IMU models.
- **Post-processing:** SSD detection (TFLite's, with TFLite Micro's results),
  FOMO centroid detection, and uncertainty gating for int8 and int16
  classifiers (margin and probability scores, conformal and streaming
  thresholds, an abstention gate, and a temporal score over a stream).
- **Learning on the device:** training a frozen int8 network (backward passes,
  sparse SGD in `f32`, `f64` or fixed point), test-time adaptation of int8
  convolutions to a drifting input (integer only), head-only fine-tuning (a
  trainable dense head and a nearest-class-mean head), and int8 anomaly scores
  (k-means with an on-device trainer, Gaussian mixtures with diagonal or full
  covariance matrices, an autoencoder's reconstruction error).
- **Other models:** quantized decision trees and gradient-boosted ensembles
  (over a node pool, or packed as tinymind (C++)'s compact policy packs them),
  Q-learning (tabular or with a deep Q-network), and recurrent networks: LSTM,
  GRU and Elman (in Q16.16, Q8.8, `f32` or `f64`), the Elman network also as
  its weights alone, for inference.

The library is `no_std` by default. The `std` feature adds host-side calibration
helpers (`int8::calibration`, `int16x8::calibration`) that turn float scales into
the integer parameters the int8 and 16x8 layers use, and the math (`tanh`, `exp`, `pow`, `sqrt`) of the
floating-point activations, optimizers and fine-tuning head's softmax; the optional `libm` feature provides
that math without `std`, from the `libm` crate (not bit-identical to glibc).

The minimum supported Rust version is 1.85; the `onnx_digits_int8`,
`tflite_digits_int8`, `tflite_mobilenet_v3_int8`, `tflite_streaming_int8`, `tflite_fomo_digits_int8`, `tflite_autoencoder_digits_int8`, `tflite_eegnet_int8`, `tflite_micro_speech_int8` and `int8_on_device_training` examples need 1.88 (their generated modules use the
importers' activation arena). CI builds the library for Cortex-M4F
(`thumbv7em-none-eabihf`) and Cortex-M0+ (`thumbv6m-none-eabi`).

It has also run on three boards, an STM32F411 (Cortex-M4F, 100 MHz), an
STM32H753 (Cortex-M7, 400 MHz, figures in `bench/README.md`) and an
STM32L031 (Cortex-M0+, 32 MHz, 32 KB flash, 8 KB RAM), next to tinymind (C++)
built for the same boards with the same models, inputs and compiler settings:

- tinymind (C++)'s int8 digits classifier: the Rust build gives the same output
  hash as the C++ build, in 146 µs per inference on the M4F (C++: 135 µs) and
  1.13 ms on the M0+ (C++: 1.02 ms).
- tinymind (C++)'s KWS-shaped convolutional network: the same output hash, in
  1.91 ms on the M4F and 20.4 ms on the M0+: 7% more cycles than the C++'s
  portable build on the M4F, whose stem convolution computes four outputs at a
  time since its v26.2, and 8% fewer on the M0+.
- On the F411, the MLPerf Tiny keyword-spotting and image-classification
  (ResNet-8) models, translated from TFLite: the C++'s output hashes, in 108 ms
  and 465 ms: 7% and 6% fewer cycles than the C++'s portable build.
- A 256-point 16-bit FFT (`int8::QFft1D`) gives tinymind (C++)'s spectrum hash, in 41,989 cycles
  on the M4F and 91,428 on the M0+: 16% and 1% fewer than the C++'s
  `-O3` build. The real-input FFT of 256 real samples takes 23,083 and
  55,956, 4% fewer and 14% more.
- XOR trained on the board reproduces the desktop weight trajectory bit for bit.
- Head-only fine-tuning: a `DenseHead` adapts to 30 labelled samples (30
  epochs) in 100 ms on the M4F and 1.66 s on the M0+, with tinymind (C++)'s
  results.
- The anomaly example trains on the chip in 0.27 s on the M4F and 4.5 s on the
  M0+.
- tinymind (C++)'s residual digits CNN generated from ONNX (`onnx_digits_int8`):
  its output hashes in int8, int4, palettized and 16x8. In int8, 238,543 cycles
  on the M4F and 726,830 on the M0+: 2% more than the C++'s portable build
  on the M4F and 2% fewer on the M0+; palettized, 19% more and 3% fewer; in
  16x8, 29% and 27% more.
- On the F411, tinymind (C++)'s 30-layer MobileNetV3 generated from TFLite
  (`tflite_mobilenet_v3_int8`): TFLite Micro's output hash, in 1,239,478
  cycles (12.4 ms), 2% more than the C++'s portable build.
- The autoencoder of `tflite_autoencoder_digits_int8` (four dense layers, 6,912
  weights): tinymind (C++)'s output hash, in 38,490 cycles on the M4F and
  93,008 on the M0+, 3% more and 1% fewer than the C++; scoring the copy takes
  1,015 and 2,244.
- A 256-sample log-mel frame with 32 bands: 43,634 cycles on the M4F and
  157,666 on the M0+, 12% and 20% more than the C++.
- On the F411, the MLPerf Tiny streaming wake word model imported from
  TFLite: the C++'s output hash both ways, 3,429,497 cycles over a whole
  window and 275,640 per frame with `step`, 5% and 17% more than the
  C++'s portable build.
- Detection post-processing (192 anchors, fast NMS): the C++'s hash in
  106,741 cycles on the M4F and 653,836 on the M0+, 42% and 6% more than the
  C++. On the M4F its double arithmetic runs in Rust's software routines,
  about half as fast as the C++ toolchain's; linked with the toolchain's
  (libgcc's) instead, the Rust takes 79,937 cycles, 6% more.
- On-device training of the digits CNN (`int8_on_device_training`'s
  models): the C++'s hashes, `forward` in 243,679 cycles on the M4F (4%
  more than the C++'s) and `backward` in 42,592 (biases, Q12.20) to 282,651;
  on the M0+ only the biases-only method fits the 8 KB of RAM.
- On the F411, TFLite Micro's person detection model imported from TFLite:
  tinymind (C++)'s hash under all three of its arena plans, 32,631,812 cycles
  (326 ms) with the default plan, 6% more than the C++'s portable build;
  row-streamed, in 21,776 B of RAM, a quarter of TFLite Micro's, for 10%
  more cycles.

On the M4F, tinymind (C++)'s build with the Cortex-M4's DSP instructions (SMLAD)
is faster than the Rust on every inference model measured (the digits CNN in int8:
162,063 cycles). Compiler settings matter
on the M4F: tuning for the core (`-C target-cpu=cortex-m4`, set by your
application) makes the int8 networks up to a third faster but small Q16.16
networks such as the anomaly demo about a third slower, through an LLVM
scheduler issue ([llvm/llvm-project#241851](https://github.com/llvm/llvm-project/issues/241851));
the results page lists the settings to measure. A third board, an STM32H753
(Cortex-M7, 400 MHz), runs the same images built for the Cortex-M7 with every
output hash matching, in about half the F411's cycles on most workloads
(the int8 digits MLP 5,719, the MLPerf DS-CNN 5,159,910), and in fewer cycles
than tinymind (C++)'s portable build on the same board for most inference
models (the int8 MLP 24% fewer, the DS-CNN 20%; the digits CNN from
ONNX is 3% to 22% slower);
the C++ SMLAD build stays faster on all but the KWS-shaped network. Results and method:
[On-board results](https://danmcleran.github.io/tinymind-rs/benchmarks) and
`bench/`.

## Use it

```toml
[dependencies]
tinymind = "0.8.0"
# Host-side int8 and 16x8 calibration, and f32/f64 tanh, sigmoid, AdamFloat, RmsPropFloat, DenseHead softmax:
# tinymind = { version = "0.8.0", features = ["std"] }
# The same float math without std (for example on a Cortex-M4F):
# tinymind = { version = "0.8.0", features = ["libm"] }
```

The API reference is on [docs.rs](https://docs.rs/tinymind).

To run a model trained in PyTorch, `tools/import_pytorch` in this repository
turns it into a Rust module (int8 weights, integer requantizers and a `forward`
function; `no_std`), including sequence models that start with an `nn.LSTM`.
See its README. `tools/import_trees` does the same for
scikit-learn, XGBoost and LightGBM tree models, `tools/import_onnx` for
int8 ONNX models quantized by ONNX Runtime (so also TensorFlow/Keras and JAX
models, through ONNX), and `tools/import_tflite` for int8 TensorFlow Lite
models: a port of tinymind (C++)'s TFLite importer that reads the `.tflite`
file with numpy alone, derives every constant as TensorFlow Lite for
Microcontrollers does, and writes a module in one planned activation arena
that computes TFLite Micro's outputs bit for bit (TFLite Micro built with
double rounding, its default until 2026-12-16; see
[Rounding](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite#rounding)),
or, for a model over a
window of frames, a `step` function that takes one new frame per call.
`tools/import_tflite/tinymind_import_frontend.py` turns a TensorFlow Lite
Micro audio preprocessor model (micro_speech's) into a
`tinymind::int8::microfrontend::QMicroFrontend` module.
`tools/uncertainty` fits the integer combiner of the temporal uncertainty
score (`tinymind::int8::uncertainty::QTemporalUncertainty`) on recorded
frames and writes it as a Rust module.
`tools/features` computes the features of `QTimeStats` and `QBandEnergies` in
Python, bit for bit, to train a model on the numbers the device will compute,
and writes the band tables as a Rust module.

## Start on a board

[`starter/nucleo-f411re`](https://github.com/danmcleran/tinymind-rs/tree/master/starter/nucleo-f411re)
is a complete firmware project for ST's NUCLEO-F411RE: it runs an int8 network
imported from a TensorFlow Lite file and prints the results over USB. Copy it
and put your own network in it. It needs only the board and a USB cable.

## Quick start

Here and below, "TFLite Micro's outputs" are those of TFLite Micro built with
double rounding, its default until 2026-12-16 (see
[Rounding](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite#rounding)).

```bash
cargo run --release --example xor -- output                  # Q16.16, output files in ./output
cargo run --release --example xor -- --format q8.8 output    # the same network in Q8.8
cargo run --release --example iris -- output                 # iris species classifier (ReLU hidden layer)
cargo run --release --example optical_digits -- output       # handwritten digit classifier (8x8 images, ten classes)
cargo run --release --example energy_efficiency -- output    # energy-load regression (linear output, clipped gradients)
cargo run --release --example anomaly -- output              # anomaly detection: an autoencoder trained on the device
cargo run --release --features std --example int8_xor -- output   # PyTorch-trained int8 network
cargo run --release --features std --example imported_mlp    # two models written by the PyTorch importer
cargo run --release --features std --example imported_cnn    # three convolutional models written by the PyTorch importer
cargo run --release --features std --example imported_lstm   # two int8 LSTM sequence models written by the PyTorch importer
cargo run --release --example imported_onnx                  # five int8 models quantized by ONNX Runtime (two residual), and four int4/16x8 variants, via the ONNX importer
cargo run --release --example onnx_digits_int8 -- output     # a residual digit classifier from tinymind (C++)'s ONNX models, int8/int4/palettized/16x8, in planned arenas
cargo run --release --example onnx_digits_int8 -- --drift output  # the same int8 model under sensor drift, with and without test-time adaptation
cargo run --release --example onnx_digits_int8 -- --uncertainty output  # three uncertainty scores flagging its wrong predictions on a noisy camera stream
cargo run --release --example tflite_digits_int8 -- output   # a Keras digit classifier from tinymind (C++)'s .tflite file: TFLite Micro's outputs, bit for bit
cargo run --release --example tflite_mobilenet_v3_int8 -- output # a 30-layer MobileNetV3 (hard-swish, squeeze-excite) from a .tflite file: TFLite Micro's outputs
cargo run --release --example tflite_streaming_int8 -- output # a fault detector run one 20 ms frame per step(), and over whole windows: TFLite Micro's outputs
cargo run --release --example tflite_fomo_digits_int8 -- output # FOMO: find the digits in 32x32 scenes as centroids, from a .tflite file: TFLite Micro's outputs
cargo run --release --features std --example tflite_autoencoder_digits_int8 -- output # anomalies as what an int8 autoencoder cannot copy, from a .tflite file: TFLite Micro's outputs
cargo run --release --example tflite_eegnet_int8 -- output # EEGNet with ELU: which movement a person imagined, from 2 s of EEG, in two layer orders from .tflite files: TFLite Micro's outputs
cargo run --release --example tflite_micro_speech_int8 -- output # micro_speech: "yes"/"no" from 16 kHz audio, front end and model from .tflite files: TFLite Micro's features and scores
cargo run --release --example int8_on_device_training -- output # the int8 digit classifier adapted on the device to a new sensor, six ways (minutes)
cargo run --release --features std --example gbdt_tabular_int8 -- output   # int8 gradient-boosted trees
cargo run --release --features std --example state_space_int8 -- output    # int8 state-space (S4-style) layers as a streaming filter
cargo run --release --features std --example mixed_precision_mlp_int8_qformat -- output   # int8 layers around a Q8.8 layer, through the integer bridges
cargo run --release --features std --example transformer_encoder_int8 -- output   # an int8 transformer encoder block
cargo run --release --features std --example transformer_encoder_stack_int8 -- output   # embedding, positions and two encoder blocks
cargo run --release --features std --example transformer_encoder_stack_softmax_int8 -- output   # the same stack with softmax attention
cargo run --release --features std --example seq2seq_int8 -- output   # an int8 encoder-decoder transformer
cargo run --release --features std --example seq2seq_softmax_int8 -- output   # the same with softmax decoder attention
cargo run --release --features std --example tiny_generate_int8 -- output   # a nano language model generating one token per step
cargo run --release --features std --example kws_cortex_m_int8   # keyword-spotting shaped int8 CNN, per-layer report
cargo run --release --example imported_trees                 # scikit-learn tree models via the tree importer
cargo run --release --example maze -- output                 # Q-learning: find the way out of a six-room maze
cargo run --release --example dqn_maze -- output             # the same maze, learned by a deep Q-network
cargo run --release --example har_activity -- output         # LSTM: classify accelerometer windows into four activities
cargo run --release --example air_quality -- output          # LSTM: forecast the next hour of a pollutant series
cargo run --release --example elman_temporal_xor -- output   # Elman vs feed-forward on a task that needs memory
cargo run --release --features std --example elman_vowels -- output   # which of nine speakers said a vowel: trained in f64, deployed in Q8.8
cargo run --release --example gru_xor -- output              # a GRU network learns XOR, its state cleared per sample
cargo run --release --example lstm_sinusoid -- output        # an LSTM network predicts a sine wave, then free-runs
cargo run --release --features std --example lstm_sinusoid_float -- output   # the same LSTM in Q16.16 and f64
cargo run --release --example gas_sensor_drift -- output     # sensor drift, then on-device fine-tuning from a few samples
cargo run --release --features std --example logmel_vibration -- output   # fixed-point log-mel and MFCCs of a vibration recording vs float
cargo run --release --features std --example vibration_anomaly -- output  # learn normal vibration on the device, then flag faults
cargo run --release --features std --example vibration_faults -- output   # tell which fault, on machines the classifier was not trained on
cargo test --all-features                                # unit, doc and golden tests against the C++ output
PYTHON=<python with the packages below> scripts/compare-with-cpp.sh   # rebuild the C++ side and diff everything
```

The `xor` example takes an optional `--format q16.16|q8.8` (default Q16.16), an
optional output directory (default `output`), then an optional learning rate and
momentum. It writes `nn_fixed_xor.txt`, `xor_training.csv` and
`xor_decision_surface.csv` there and prints a summary on stdout. The `iris` example
takes an optional output directory and data file (default `data/iris.data`, the
UCI Iris dataset under CC BY 4.0; see `NOTICE`) and writes `iris_loss.csv`,
`iris_scatter.csv` and `iris_confusion.csv`. The `optical_digits` example takes
an optional output directory and data directory (default `data/`, which holds
the UCI Optical Recognition of Handwritten Digits dataset under CC BY 4.0;
these two files are not in the published crate, so run it from a clone) and
writes `digits_loss.csv`, `digits_confusion.csv` and `digits_samples.csv`. The
`energy_efficiency` example
reads `data/ENB2012_data.csv` (the UCI Energy Efficiency dataset, CC BY 4.0) the
same way and writes `energy_loss.csv` and `energy_pred.csv`. The `anomaly`
example trains an 8-4-8 autoencoder on synthetic normal vibration windows and
flags faults by reconstruction error; the same code runs on the boards in
`bench/`. It takes an optional output directory and writes `anomaly_scores.csv`
there. The `maze` example trains a Q-learner to leave a six-room maze over 5000
episodes, compares its Q table with the optimal one (`maze_qtable.csv`), then
runs 100 greedy test episodes, and writes each episode's path to
`maze_training.csv` and `maze_test.csv`. The `dqn_maze` example learns the same
maze with a deep Q-network (a 6-8-6 Q16.16 network from the one-hot room to a Q
value per action, with a target network) over 10000 episodes and writes the
same three files, prefixed `dqn_`. The `har_activity` example trains a
3-16-4 LSTM network on synthesized accelerometer windows (32 samples of three
axes each) to tell walking, walking upstairs, walking downstairs and sitting apart,
reading each window one sample at a time (upstairs and downstairs differ only
in the order of their samples); it writes `har_samples.csv`,
`har_loss.csv` and `har_confusion.csv`, reads `har.csv` instead of
synthesizing when the second argument names one in the C++ example's format,
and with `--readout-only` first trains only the output weights. The
`air_quality` example trains a 1-16-1 LSTM network to forecast the next hour
of a synthetic hourly pollutant series (or the CO(GT) column of the UCI Air
Quality dataset's `AirQualityUCI.csv`, if the output directory holds it), then
forecasts the last 200 hours one step ahead; it takes an optional output
directory, epoch limit (default 15000; on the synthetic series training
stops after 28, once no sample is outside the zero-tolerance band) and learning
rate, and writes `airq_loss.csv` and `airq_forecast.csv`. The
`elman_temporal_xor` example trains a 1-8-1 Elman network and a feed-forward
network of the same shape, both in round-up Q16.16, on a bit stream whose
target is each bit XOR the previous one; only the Elman network remembers the
previous bit (100% held-out accuracy against the feed-forward network's 51%).
It writes `elman_temporal_xor.csv`. The `elman_vowels` example (feature `std`)
trains a 12-16-9 Elman network in `f64` to tell nine speakers apart from the
UCI Japanese Vowels recordings, then converts its 617 weights to Q16.16 and
Q8.8 and classifies the 370 test utterances with each: 92.97% in all three
formats, from 1,234 bytes of weights in Q8.8. It takes an optional output
directory and data directory (default `data/`; the recordings are in the
repository, not the crate) and writes `vowels_loss.csv`, `vowels_accuracy.csv`
and `vowels_confusion.csv`. The `gru_xor` example trains a 2-8-1 GRU
network on XOR in round-up Q16.16, clearing its state before every sample; it
takes an optional output directory, learning rate and momentum (defaults 0.5
and 0.9) and writes `gru_xor_results.csv` (the four-case error every 500
samples) and `gru_xor_decision_surface.csv`. The `lstm_sinusoid` example
trains a 1-16-1 LSTM network in round-up Q16.16 to predict the next sample of
a sine wave, then predicts a copy shifted by half a sample, one step ahead and
free-running on its own outputs; it writes `lstm_sinusoid.csv`.
`lstm_sinusoid_float` (feature `std`) trains the same network in Q16.16 and
in `f64` and writes `lstm_sinusoid_float.csv`. The
`gas_sensor_drift` example trains a 128-32-6 Q16.16 network on the first of 10
batches of a synthetic 16-sensor gas array whose sensors drift, shows the
accuracy falling batch by batch, then splits the network into a frozen
backbone and a head and compares seven ways to adapt to each drifted batch
from 1 to 20 labelled samples per class (a `PrototypeHead`, head-only
fine-tuning with a `DenseHead`, the backbone's biases, re-normalized inputs);
it writes `gas_loss.csv`, `gas_confusion.csv`, `gas_drift.csv` and
`gas_adapt.csv`. The `logmel_vibration` example (feature `std`) runs a
synthetic 12-second machine-vibration recording whose level ramps from -50
dBFS to -6 dBFS through `QLogMelSpectrogram` (256-sample frames, 32 mel bands)
and `QMfcc`, compares every frame with the float definition and writes
`logmel_vibration.csv`, `logmel_vibration_mfcc.csv` and
`logmel_vibration_error.csv`. The `vibration_anomaly` example (feature `std`)
turns a synthetic machine's stream into int8 log-mel features frame by frame,
learns normal running on the device with a `QKMeansAnomalyTrainer`, sets an
alarm threshold, and scores normal running and three growing faults beside a
Euclidean k-means and two host-fitted Gaussians, one diagonal and one with a
full covariance matrix; it writes `vibration_anomaly.csv` and
`vibration_anomaly_summary.csv`, and takes the machine's seed as a second
argument. The `vibration_faults` example (feature `std`) tells which of those
faults a machine has, on machines the classifier was not trained on: it
compares log-mel bands, `QBandEnergies` and `QTimeStats` as the input of one
`QGaussianAnomaly` per condition, with and without the machine's own baseline
subtracted, over five synthetic fleets, and writes `vibration_faults.csv`,
`vibration_faults_summary.csv` and `vibration_faults_confusion.csv` (a seed as
the second argument runs one fleet). The
`onnx_digits_int8` example runs the residual int8 CNN that tinymind (C++)'s
example of that name generates from ONNX Runtime models, on the 1,797 test
digits of the UCI optical digits set, in four variants written by
`tools/import_onnx` from that example's committed `.onnx` files: int8, int4
weights after quantization-aware training, 16x8, and int8 with 3-bit
palettized weights. Each runs in the arena
tinymind (C++)'s planner gives it (1,024 bytes, or 2,048 for 16x8). The int8
model also runs from a module with no trained values in it, bound at run time
from tinymind (C++)'s own weight blob of its weights (same logits on every
digit), then updated to the QAT model's blob, of which a corrupted copy is
refused. It writes
`onnx_digits_int8.csv`, `onnx_digits_int8_logits.csv`,
`onnx_digits_int8_plan.csv` and `onnx_digits_int8_summary.csv`
(arguments `[output_dir] [test_set] [blob_dir]`; the test set,
`data/optdigits.tes`, and the blobs are not in the published crate, so run it
from a clone, with Rust 1.88). With `--drift` (arguments `[output_dir]
[train_set] [test_set]`) it measures the int8 model with its convolutions and
depthwise layer adapted at test time (`QTtaAdapter`, through the importer's
`adapt=`) on the test digits read through a simulated sensor drift: over 20
gains and offsets the shipped model averages 92.0% (worst 69.6%), the adapted
one 96.6% (worst 94.9%), and on a stream whose drift grows the last 300
digits score 74.7% shipped and 95.7% adapted; it writes
`onnx_digits_int8_drift.csv` and `onnx_digits_int8_drift_stream.csv`. With
`--uncertainty` (same arguments) it scores how well three uncertainty
scores (`int8::uncertainty`: the largest softmax probability, the logit
margin, and `QTemporalUncertainty` over a stream, with a combiner fitted by
`tools/uncertainty` on the frames `--uncertainty-train` writes from the
training digits) flag its wrong predictions on a simulated camera watching
each test digit for six noisy frames: AUROC 0.950 for the temporal score
without drift (margin 0.939, max-softmax 0.891) and 0.924 under drift
episodes; it writes `onnx_digits_int8_uncertainty.csv` and
`onnx_digits_int8_uncertainty_curve.csv`. The
`tflite_digits_int8` example runs the residual int8 CNN of tinymind (C++)'s
example of that name, trained in Keras and converted by TFLiteConverter, from
the module `tools/import_tflite` writes from that example's committed
`.tflite` file, in a 1,536-byte arena, and checks all 10 outputs of every test
digit against TensorFlow Lite Micro's (all 17,970 are equal); it writes
`tflite_digits_int8.csv`, `tflite_digits_int8_plan.csv` and
`tflite_digits_int8_summary.csv` (same arguments, also Rust 1.88). The
`tflite_mobilenet_v3_int8` example does the same for tinymind (C++)'s
scaled-down MobileNetV3: 30 layers (hard-swish, two squeeze-excite gates that
multiply the map by a broadcast hard-sigmoid, stride-2 and 5x5 depthwise
convolutions, a residual add) in a 2,688-byte arena, every one of the 17,970
outputs equal to TensorFlow Lite Micro's; its hook records the gates, and it
writes `tflite_mobilenet_v3_int8.csv`, `tflite_mobilenet_v3_int8_gates.csv` and
`tflite_mobilenet_v3_int8_summary.csv` (same arguments, also Rust 1.88). The
`tflite_streaming_int8` example runs tinymind (C++)'s streaming fault detector,
a 1D CNN over 32 frames of a machine's vibration, from two modules
`tools/import_tflite` writes from that example's `.tflite` file: `forward` over
a whole window and `step`, which takes one new 20 ms frame per call and keeps
560 bytes of state. It feeds a 16-second recording to both and checks every
output against TensorFlow Lite Micro's (all 1,536 of each are equal); it writes
`tflite_streaming_int8.csv` and `tflite_streaming_int8_summary.csv`
(argument `[output_dir]`, Rust 1.88). The `tflite_fomo_digits_int8` example
runs tinymind (C++)'s FOMO detector: 600 scenes of 32 x 32 pixels, each
holding one to four optical digits, go through the module `tools/import_tflite`
writes from that example's `.tflite` file with `fomo=10` (a softmax over the
11 classes of each cell of an 8 x 8 grid, in an 8,960-byte arena), and its
`FomoDecoder` turns each grid into digit centroids. Every scene's outputs
equal TensorFlow Lite Micro's, and the decoder finds 1,453 of the 1,522
digits with 56 false detections (precision 0.963, recall 0.955), centroids
1.66 pixels from the digits' centres on average; it writes
`tflite_fomo_digits_int8.csv`, `tflite_fomo_digits_int8_thresholds.csv` and
`tflite_fomo_digits_int8_scenes.csv` (same arguments as `tflite_digits_int8`,
Rust 1.88). The `tflite_autoencoder_digits_int8` example runs
tinymind (C++)'s digit autoencoder, trained on the digits 0 to 4 and imported from that
example's `.tflite` file with `reconstruction=True` (a 112-byte arena): how
badly it copies an image is the image's anomaly score. All 4,500 outputs equal
TensorFlow Lite Micro's. It tells unseen digits from normal ones with an AUROC
of 0.962, against 0.898 for a full-covariance Gaussian on the same pixels,
while the Gaussian is better at pixel noise (0.999 against 0.946); its alarm
threshold comes from held-out digits through `QScoreHistogram`. It writes
`tflite_autoencoder_digits_int8.csv` and, with the suffixes `_scores`,
`_images` and `_stream`, three more files (arguments `[output_dir]
[training_set] [test_set]`, feature `std`, Rust 1.88). The `tflite_eegnet_int8`
example runs tinymind (C++)'s EEGNet, a small network for brain signals with
the ELU activation, which says from 2 seconds of EEG whether a person imagined
moving the left fist, the right fist or both feet, or rested. It runs the
network in its published layer order (a 34,240-byte arena) and with the
electrodes combined first (3,424 bytes), both imported from that example's
`.tflite` files. Every output on the 20 committed trials equals TensorFlow
Lite Micro's; it writes `tflite_eegnet_int8.csv` and
`tflite_eegnet_int8_summary.csv` (arguments `[output_dir] [trials]`, Rust
1.88). The trials, `data/eeg_trials.bin`, are extracts of the EEG Motor
Movement/Imagery Dataset under the ODC Attribution License; they are in the
repository, not in the published crate. About two answers in five are wrong on people the network was not trained on:
it is a research benchmark, not a usable brain-computer interface or a medical
device. The `tflite_micro_speech_int8` example runs TensorFlow Lite
Micro's micro_speech keyword spotter as tinymind (C++)'s example does: the
audio front end (`int8::microfrontend::QMicroFrontend`, its tables written
by `tools/import_tflite/tinymind_import_frontend.py` from TFLite Micro's
audio preprocessor model) turns every 20 ms of 16 kHz audio into 40 int8
features, and the keyword model `tools/import_tflite` writes from
`micro_speech_quantized.tflite` (a 4,004-byte arena) scores 49 frames as
silence, unknown, "yes" or "no". On TFLite Micro's four test recordings
and a five-second stream of all four through one front end, every feature
and every score equals TensorFlow Lite Micro's; it writes
`tflite_micro_speech_int8_features.csv` and
`tflite_micro_speech_int8_stream.csv` (arguments `[output_dir]
[data_dir]`; the recordings are this repository's `data/*.wav`, Rust 1.88).
The `int8_on_device_training` example
runs tinymind (C++)'s on-device training experiment: the int8 digits CNN,
generated by `tools/import_onnx` with `trainable=` once per method, adapts
to a new sensor (blur, black level and gain, then also a one-pixel move)
from 1 to 10 labelled digits per class, six ways (head, biases, biases and
head, a sparse update, the last two layers, every bias through the residual
block), with `f32` and with Q12.20 deltas, the learning rate chosen on a
validation split; it writes `int8_on_device_training.csv`,
`int8_on_device_training_summary.csv` and `int8_on_device_training_memory.csv`
(arguments `[output_dir] [training_set] [test_set]`, Rust 1.88, about two
minutes in release). The `int8_xor` example (feature
`std`) runs a PyTorch-trained, int8-quantized 2-4-1 network and writes
`xor_decision_surface.csv`. The `gbdt_tabular_int8` example (feature `std`)
quantizes a five-tree ensemble onto an int8 feature grid, compares it with the
float trees over a 48x48 grid and writes `gbdt_tabular_int8.csv` (the predicted
class at each point); `--golden` before the directory prints tinymind (C++)'s compact
golden report instead. The `state_space_int8` example (feature `std`) runs a
four-channel signal through both int8 state-space layers, once with `forward`
and once step by step (which must agree), compares them with float layers and
writes `state_space_int8.csv` (channel 0, float against int8); `--golden`
prints tinymind (C++)'s golden dump instead. The
`mixed_precision_mlp_int8_qformat` example (feature `std`) runs a three-layer
MLP whose middle layer is Q8.8: an int8 dense layer with ReLU, the integer
bridge into Q8.8, the Q8.8 layer, the bridge back to int8 and an int8
classifier; it compares the logits with the float model's and writes
`mixed_precision_mlp_int8_qformat.csv` (the first sample, float against
int8); `--golden` prints tinymind (C++)'s golden dump instead. Six transformer examples
(feature `std`) build a model in float, calibrate it and run it in int8:
`transformer_encoder_int8` (one encoder block), `transformer_encoder_stack_int8`
and `transformer_encoder_stack_softmax_int8` (an embedding, positions and two
blocks, with linear or softmax attention), `seq2seq_int8` and
`seq2seq_softmax_int8` (an encoder-decoder model, which also checks that
decoding one token at a time reproduces the full pass) and
`tiny_generate_int8` (a decoder-only model generating tokens through
`QCausalAttention1D::step`). Each writes a CSV of its first sample, float
against int8 (`tiny_generate_int8`: every generated token of its four
prompts), and with `--golden` prints tinymind (C++)'s golden dump instead. The `kws_cortex_m_int8` example (feature `std`) runs a
keyword-spotting shaped int8 network (convolution, max pooling, depthwise and
pointwise convolution, global average pooling, a dense head) with synthetic
weights, fits each layer's activation scale from a float reference pass over
calibration inputs, prints each layer's size and time, and compares its logits
with the float model's. The `imported_trees` example runs two scikit-learn
classifiers for the UCI Wine data (CC BY 4.0), written by the tree importer, on
the held-out samples and on random inputs.

`scripts/compare-with-cpp.sh` needs a tinymind (C++) checkout, `g++`, and a Python with
numpy and scikit-learn for the importer checks (plus XGBoost and LightGBM for
all of the tree importer's, `onnx` for the ONNX importer's, and
`tflite==2.18.0`, `flatbuffers==25.12.19` and
`ai-edge-litert==2.3.0` for the TFLite translator's and importer's; those
download the MLPerf Tiny models, so they need network access once; with
`tflite-micro==0.dev20261214014540`, which needs Python 3.12, the
importer's models are also compared with TFLite Micro; later builds round
once where this crate rounds twice, and differ) (set `PYTHON`, for
example to a virtual environment's interpreter). It looks in `../tinymind` unless `TINYMIND_DIR` is
set.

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

- `tests/xor_golden.rs` runs the `xor` example in each format and compares its
  stdout and the two CSV files byte-for-byte with the goldens in
  `tests/golden/<format>/`. The 1.7-2.6 MB `nn_fixed_xor.txt` is checked by
  length, line count and a 64-bit FNV-1a hash instead of being stored. The goldens
  come from the C++ build: Q16.16 from the example as shipped, Q8.8 from the same
  example with both bit counts in `xornet.h` set to 8. `tests/iris_golden.rs`
  does the same for iris against `tests/golden/iris/`, `tests/digits_golden.rs`
  for optical_digits against `tests/golden/digits/`, `tests/energy_golden.rs`
  for energy_efficiency against `tests/golden/energy/`, `tests/maze_golden.rs`
  for the maze against `tests/golden/maze/`, `tests/dqn_maze_golden.rs` for
  the deep Q-network maze against `tests/golden/dqn_maze/`, `tests/har_golden.rs` for
  har_activity against `tests/golden/har/`, `tests/airq_golden.rs` for
  air_quality against
  `tests/golden/airq/`, `tests/elman_golden.rs` for elman_temporal_xor against
  `tests/golden/elman/`, `tests/vowels_golden.rs` for elman_vowels against
  `tests/golden/vowels/`, `tests/gru_xor_golden.rs` for gru_xor against
  `tests/golden/gru_xor/`, `tests/sinusoid_golden.rs` for lstm_sinusoid and
  lstm_sinusoid_float against `tests/golden/sinusoid/`, `tests/gas_golden.rs` for
  gas_sensor_drift (training, the drift curve and every adaptation method)
  against `tests/golden/gas/`, `tests/logmel_golden.rs` for logmel_vibration
  against `tests/golden/logmel/`, `tests/vibration_golden.rs` for
  vibration_anomaly against `tests/golden/vibration/` (the C++ comparison
  runs two machine seeds; the trainer's size in
  the last line of stdout is the one difference by design: 1,248 bytes here,
  1,264 in the C++, whose field order needs more padding),
  `tests/vibration_faults_golden.rs` for vibration_faults against
  `tests/golden/vibration_faults/` (one fleet, and in release, `--ignored`, all five), and
  `tests/int8_xor_golden.rs` for the int8 example against `tests/golden/int8_xor/`,
  `tests/imported_mlp_golden.rs`, `tests/imported_cnn_golden.rs` and
  `tests/imported_lstm_golden.rs` for the PyTorch importer's models, and
  `tests/imported_onnx_golden.rs` for the ONNX importer's,
  `tests/onnx_layers_golden.rs` for its modules of the layers of
  tinymind (C++) v21.0, v22.0, v24.0 and v25.0 (seventeen models, every layer's output, the int8 ones also
  bound from their weight blobs, four modules with v26.0's row-streamed stage, and an
  autoencoder with v28.0's reconstruction error, int8 and 16x8, and two models
  with ELU, against
  `tests/golden/onnx_layers/`),
  `tests/onnx_train_golden.rs` for its trainable modules (seven cases, four
  training steps each, against `tests/golden/onnx_train/`),
  `tests/onnx_adapt_golden.rs` for its adaptive modules (five cases, clean
  and drifting frames, every adapter's state, against
  `tests/golden/onnx_adapt/`), and
  `tests/onnx_digits_golden.rs` for onnx_digits_int8 against
  `tests/golden/onnx_digits/` (its drift and uncertainty studies in release, `--ignored`), `tests/tflite_digits_golden.rs` for
  tflite_digits_int8 against `tests/golden/tflite_digits/`,
  `tests/tflite_mobilenet_v3_golden.rs` for tflite_mobilenet_v3_int8 against
  `tests/golden/tflite_mobilenet_v3/` and
  `tests/tflite_streaming_golden.rs` for tflite_streaming_int8 against
  `tests/golden/tflite_streaming/`, `tests/tflite_fomo_digits_golden.rs` for
  tflite_fomo_digits_int8 against `tests/golden/tflite_fomo_digits/`,
  `tests/tflite_autoencoder_digits_golden.rs` for
  tflite_autoencoder_digits_int8 against
  `tests/golden/tflite_autoencoder_digits/`,
  `tests/tflite_eegnet_golden.rs` for tflite_eegnet_int8 against
  `tests/golden/tflite_eegnet/`,
  `tests/tflite_micro_speech_golden.rs` for tflite_micro_speech_int8 against
  `tests/golden/tflite_micro_speech/`, and
  `tests/on_device_training_golden.rs`
  for int8_on_device_training against `tests/golden/on_device_training/`
  (its memory table, the shipped model and six adaptation runs; the whole
  experiment takes minutes, and `scripts/compare-with-cpp.sh` runs it)
  (these twelve tests' models need Rust 1.88; CI's MSRV job skips them). `TINYMIND_REF`
  records the tinymind (C++) commit they were last verified against. The int8, GBDT and
  PyTorch-importer tests need the `std` feature: run `cargo test --all-features`.
- `tests/deep_mlp.rs` checks networks with one, two and three hidden layers
  against tinymind (C++)'s `NeuralNetwork` (every weight after every training step,
  both formats), trained with SGD, Adam and RMSprop, with and without gradient
  clipping, and with L2 weight decay and a step-decay schedule (the learning
  rate and an early-stopping report printed too), and in saturating Q8.8 and
  Q16.16 (`Saturating`), including a regression whose targets overflow the
  wrapping network.
- `tests/output_error_sweep.rs` trains the MLP, a network with two hidden
  layers and the Elman, GRU and LSTM networks on targets anywhere in the
  format, in Q8.8 (truncating, round-up and saturating) and Q16.16, against
  tinymind (C++)'s networks: the output errors and mean squared errors often do
  not fit the format. The squared-error head loss too.
- `tests/saturating_sweep.rs` checks `Saturating` against tinymind (C++)'s
  `MinMaxSaturatePolicy` in seven formats (Q8.8, Q1.15, Q15.1, Q16.16, Q24.8,
  Q1.31, Q31.1), each with both rounding policies: every operation on edge
  values and random operands, thousands of them clamped at a rail, and tanh,
  sigmoid and their derivatives on every saturating Q8.8 input and 200,000
  saturating Q16.16 ones.
- `tests/anomaly_golden.rs` pins the anomaly example's output and hash. The
  demo has no tinymind (C++) counterpart, so this golden is the crate's own output, a
  regression check; its parts are each checked against tinymind (C++) above.
- `tests/float_mlp.rs` (feature `std`) trains `f32` and `f64` networks beside
  tinymind (C++)'s `NeuralNetwork` instantiated with `float` and `double` (its
  floating-point activations and transfer-function bundle), in nine
  configurations (SGD, and its floating-point Adam and RMSprop), and compares
  every weight after every step: bit-identical on
  a glibc host. The committed golden holds the `f64` runs; the `f32` runs depend
  on the C library's `tanhf`/`expf` (correctly rounded since glibc 2.41), so
  `scripts/compare-with-cpp.sh` compares them live, C++ and Rust on one host.
- `tests/inference_mlp.rs` checks the inference-only perceptron against
  tinymind (C++)'s untrainable network (`IsTrainable = false`) with the same weights,
  in both formats and two shapes, and `tests/inference_deep.rs` checks
  `InferenceNetwork` against tinymind (C++)'s untrainable `NeuralNetwork` with one
  to three hidden layers, in five configurations (both formats; tanh and ReLU
  hidden layers; sigmoid and linear outputs).
- `tests/softmax_tflite.rs` checks the int8 softmax against the TFLite Micro
  reference kernel's outputs (tinymind (C++)'s unit-test goldens and sweep hashes), and
  `tests/softmax_sweep.rs` against the tinymind (C++) softmax and its calibration
  over 504 calibrations and row lengths 1 to 511.
- `tests/fft_sweep.rs` checks the FFTs and the twiddle-table builder against
  tinymind (C++)'s `QFFT1D`, `QRFFT1D` and `buildQFFTTwiddles` for every power-of-two
  length from 2 to 1024: the tables, then nine signals (impulses, DC, tones, random samples,
  full-scale values that saturate) through the forward and inverse transforms,
  the round trip and the bin magnitudes, and the real FFT of each signal's real
  part, on the built tables and on random ones. It also checks every bin of the
  real FFT against an exact DFT for lengths 4 to 256.
- `tests/fuzz_replay.rs` replays tinymind (C++)'s libFuzzer corpora for the
  FFTs, the int8 LSTM cell, the GRU cell, layer normalization, softmax
  attention and multi-head attention (2,080 inputs that coverage-guided
  fuzzing kept for reaching new code) through the Rust layers. Each input
  must give the same digest of every output as tinymind (C++)'s own harness,
  replayed by `compare-with-cpp.sh`; the goldens in `tests/golden/fuzz/` hold
  the inputs and the C++ digests.
- `scripts/fuzz-diff.sh` goes past those corpora: it builds one libFuzzer
  binary from tinymind (C++)'s LSTM, GRU, FFT, layer-norm, softmax-attention or
  multi-head attention harness and the same Rust
  decoders, and fails on any generated input where the two digests differ,
  the C++ trips AddressSanitizer or UndefinedBehaviorSanitizer, or the Rust
  panics (overflow checks on). Coverage from both sides steers the search.
  It found two planted defects within seconds that the corpus replay passes.
  The same binary also runs harnesses written here for ported code that
  tinymind (C++) has none for, starting with the weight-blob reader
  (`ci/fuzz-diff/harness/`): firmware reads a blob from flash or an
  over-the-air update, so it is the input an attacker controls most
  directly. Its Rust half also calls every decoder where the C++ cannot be
  asked (past the end of the payload, at offsets up to `usize::MAX`, on
  blobs cut short) and checks what the module documents. A second one runs
  the int8 convolution, depthwise, pointwise, grouped and dilated,
  transposed, pooling and dense layers in 86 shapes that reach every kernel
  path, with fuzzed requantizers, weights, inputs and biases (any `i32`, so
  sums past the range too); its Rust half
  then runs each layer again on the same bytes with any multiplier and shift,
  where the layers must still return a value, never panic. Two more cover the audio
  front ends (the micro front end's windowing, FFT, filter bank, noise
  reduction, PCAN and log steps; the log-mel spectrogram and its MFCCs) and
  the post-processing that reads a model's output (SSD box decoding with
  non-maximum suppression, the FOMO decoder, the uncertainty scores, gates
  and temporal tracker), with fuzzed tables, parameters and signals, and
  their Rust halves too run each input again outside the C++ contract
  (tables cut short, any shift, zero points at the `i32` rails). That pass
  found `QDetectionPostProcess::dequantize_score` panicking on such a zero
  point (fixed). Four more cover most of the rest of the library (the
  sensor features, the state-space layers, batch normalization, the Q-format
  bridges, the embedding and positional encoding, causal and cross-attention,
  the recurrent networks and Q-learning are left to the sweeps), each also run
  in the Rust alone outside the C++ contract: training on the device (the int8
  backward passes and SGD updates in `f32`, `f64` and fixed point, the delta
  masks, test-time adaptation, the anomaly scores and the k-means trainer);
  the remaining int8 operations (addition, subtraction and multiplication,
  broadcast and in place, PReLU, minimum and maximum, reductions, padding,
  concatenation, slicing, transposition, resizing, batched products, the
  int4 and palettized layers); the 16x8 layers with the int8 softmax, the
  sequence LSTM and the SVDF; and the fine-tuning heads, the learning-rate
  schedule, early stopping, scheduled sampling, weight decay inside a
  training network, and the decision trees and boosted ensembles, on
  malformed node tables too. An input that runs longer than 25 seconds fails
  the run.
  A scheduled job runs all of them on every core of the runner for 30 minutes
  each night (three hours on Sundays), then replays every input it has found
  through 32-bit builds of both sides, since firmware has a 32-bit `usize`
  and a length that overflows only there would pass on the 64-bit host; the
  second replay also takes the code shapes a Cortex-M0+ runs. It is not a
  merge gate, since a random search must not block unrelated pull
  requests. Its crate, `ci/fuzz-diff`, uses `unsafe` for the FFI only and is
  never published.
- `tests/int4_sweep.rs` checks the packed int4 layers against the
  `QDenseInt4`, `QConv2DInt4` and `QDepthwiseConv2DInt4` (dense layers
  with odd and even row lengths, convolutions on both sides of the unpack
  threshold, every second filter starting mid-byte, padding and strides),
  `packInt4`, `unpackInt4` and `quantizeInt4PerChannel` of tinymind (C++),
  and every layer
  against the int8 layer on the unpacked weights.
- `tests/qtrain_sweep.rs` checks on-device training against tinymind (C++)'s
  `qtrain.hpp`: four masked steps of every backward pass and update (dense,
  pointwise, padded and strided convolutions and depthwise convolutions, max
  and average pools, sparse channel lists, saturating steps) in `f64`, `f32`,
  Q16.16 and Q12.20 with rounded products, every value as bits; the same in
  Q8.8 too on values of any size, where sums and steps reach the ends of the
  format, on pools whose windows overlap, and on sums that leave the format
  and come back; bias steps in `f32` and `f64` where adding 0.5 rounds wrongly,
  infinity and NaN included; and the
  rounded multiply and `mul_int` on edge and random words in six formats.
- `tests/detection_sweep.rs` checks the detection post-processing against
  tinymind (C++)'s `qdetection.hpp` on its TensorFlow Lite Micro golden (11
  cases, 44 input sets, 1,287 detections: fast and regular forms, with and
  without a background class, ties, duplicate boxes, scores at the
  threshold, asymmetric scales) and four random cases, every output slot as
  float bits; and `boxes_always_valid` on anchors and scales that are zero,
  negative, very large, very small, infinite or NaN.
- `tests/weight_blob_sweep.rs` checks the weight-blob runtime against
  tinymind (C++)'s `qweightblob.hpp`: CRC-32 of random data, `checkWeightBlob`
  on 300 valid and damaged blobs (flipped bits, cut short, another layout,
  payload size, format version or header size, a changed payload byte) and
  the field decoders on random bytes.
- `tests/sequence_sweep.rs` checks TensorFlow Lite's sequence layers against
  tinymind (C++)'s `QLSTMSequence` and `QSVDF`: LSTMs from 1 input and 1 unit
  to 16 by 16, with and without a cell clip, over whole sequences and step by
  step from a random state; SVDFs with int16 and int8 state and
  ranks 1 to 3, from `reset` and from a random state, the output and state
  hashed after every frame; and LSTMs with biases near the ends of the `i32`
  range and SVDFs with full-scale weights, whose sums pass those ends or whose
  outputs reach them.
- `tests/parameter_limits.rs` runs the int8 and 16x8 layers on biases, offsets
  and zero points at the ends of their types, against exact sums in 64 bits:
  an output saturates on the right side, where a wrapped sum would flip it.
- `tests/ssm_sweep.rs` checks the state-space layers against
  tinymind (C++)'s `QStateSpace1D` and `QSelectiveStateSpace1D`: 84 random layers,
  both forms with and without the skip, over 1 to 16 channels and 1 to 40
  timesteps, `forward` and `step` (which must agree), outputs and final
  state hashed; and `buildQSSMParams` and `buildQSelectiveGateParams` on 40
  random sets of coefficients and scales; and 36 layers whose state, output or
  gate passes the ends of the `i32` range. `tests/state_space_golden.rs`
  checks the `state_space_int8` example's three outputs against
  `tests/golden/state_space/`.
- `tests/bridge_sweep.rs` checks batch normalization and the bridges
  against tinymind (C++)'s `QBatchNorm2D`, `QBatchNorm1D` and `qbridge.hpp`:
  28 batch norms (seven shapes, four trials each) (calibrated, random, narrow or inverted
  ranges, saturating rescales), `buildQBatchNormChannelParams` on 60 random
  channels and `foldBatchNorm` on six filter banks; for six Q formats (Q8.8,
  Q16.16, Q1.15, Q24.8, Q8.8 rounding up, saturating Q16.16) both integer
  bridges with built and random parameters over every int8 value and 2,000
  raw words, the float bridges, and the affine quantize and dequantize; the
  floats where adding 0.5 rounds wrongly, in Q16.16, Q24.8 and int8; and
  batch norms and Q-to-int8 bridges whose sums pass the ends of the `i32` range.
  `tests/mixed_precision_golden.rs` checks the
  `mixed_precision_mlp_int8_qformat` example's three outputs against
  `tests/golden/mixed_precision/`.
- `tests/host_values_sweep.rs` checks the host-side builders and the float
  bridges against tinymind (C++)'s on real values that the integer they are
  converted to cannot hold: large values, infinities, NaNs, scales of 0 and
  zero points anywhere in the `i32` range. Each result is the nearest value
  the integer holds. It also checks which fits the two Gaussian anomaly builders
  refuse, with such values in every place of a fit.
- `tests/stated_limits_sweep.rs` checks the layers against tinymind (C++)'s on
  what they once asked their callers to avoid: token ids outside an
  embedding's vocabulary, int8 additions and subtractions
  with any shift and multiplier, int16 additions with any left shift and
  multiplier, the int8 softmax with any multiplier, shift, radius and input
  scale, the int16 softmax with any multiplier and shift, requantizers with
  any shift and multiplier, output zero points and bounds that `i8` cannot
  hold, in the requantizer builders, `quantize` and the bridges, frequency
  bands past a spectrum's last bin, band tables that do not exist, and MFCCs of
  the most bands.
- `tests/transformer_examples_golden.rs` checks the six transformer
  examples' three outputs each (report, CSV, golden dump) against
  `tests/golden/<example>/`.
- `tests/transformer_sweep.rs` checks the transformer building blocks
  against tinymind (C++)'s: the inverse square root on its edges and 4,000
  random inputs; 136 random `QLayerNorm1D` layers over ten shapes (constant
  rows, rows at the int8 rails, rows with one outlier that saturate the
  gamma product, epsilons that clamp the denominator, single-value and
  inverted output ranges) and 32 with offsets near the ends of the `i32` range,
  whose sums must be held there; 26 embeddings with and without a requantizer;
  18 positional encodings from `buildQAddParams`; and the five builders,
  the sinusoidal table at six shapes hashed bit for bit.
- `tests/attention_sweep.rs` checks the self-attention layers against
  tinymind (C++)'s: linear, softmax, causal linear, causal softmax and
  multi-head attention at four to six shapes each, calibrated, without
  biases and with random parameters (inverted output ranges included);
  the softmax layers also on an all-zero exp table and random ones that
  both ends of the table reach. The causal layers run `forward` from a
  stale state or cache, then step token by token past the sequence (and
  past a full cache), and must agree with `forward`. Every output and
  scratch buffer is hashed, and `buildQSoftmaxExpLUT` and
  `qAttentionInvSqrt` are compared on 40 scales and 300 lengths. The same
  sweep runs both cross-attention layers at five and seven shapes, with
  one more decoder token queried after `forward`, and the causal linear
  layer over 40,000 tokens, past the end of its `i32` sum; the softmax form
  prefills a cache holding stale rows and queries a cache holding only
  part of the memory, none included. All seven layers run again with biases
  near the ends of the `i32` range.
- `tests/elementwise_sweep.rs` checks v24.0's elementwise layers against
  tinymind (C++)'s: `QSub` with `buildQAddParams`'s parameters on every
  pair of int8 inputs and with random parameters, `QSubBroadcast` with the
  broadcast operand on either side, `QMinMaxBroadcast`, `QReduceMax` and
  `QArgMax` (ties too), `QPRelu` with one slope per channel, per element and
  for the whole tensor, and channel padding; the in-place forms against
  `forward`.
- `tests/layout_sweep.rs` checks v24.0's layout layers against
  tinymind (C++)'s: `QTranspose` in all 24 permutations of two 4-D shapes,
  `QResizeNearest2D` with random index tables, `QResizeBilinear2D` with
  each option set, upsampling and downsampling by integer and fractional
  factors (an output whose lower tap passes the input too), and
  `QBatchMatMul` with each operand transposed or broadcast and random zero
  points, requantizer and output range.
- `tests/fomo_sweep.rs` checks the FOMO decoder against tinymind (C++)'s
  `QFomoDecoder` on grids from 1 x 1 to 64 x 48 with 2 to 6 classes, score
  maps drawn uniformly, as blobs on a background, from a few values (so
  classes and groups tie) and without any weight (the unweighted centroid),
  over thresholds, minimum group sizes and both connectivities, and
  `fomo_to_pixels`.
- `tests/microfrontend_sweep.rs` checks the micro_speech audio front end
  against tinymind (C++)'s `qmicrofrontend.hpp`: every step on random input
  (window, auto scale with the -32768 sample, the real FFT at 4 to 1024
  points on built and random twiddles, energy, filter banks with negative
  weights, both square roots at their edges, noise reduction with and
  without clamping, PCAN, log, the int8 mapping over every int16 input),
  and whole front ends of four sizes run over streams with resets.
- `tests/uncertainty_sweep.rs` checks the uncertainty scores and gates
  against tinymind (C++)'s `quncertainty.hpp`: margin and probability scores
  of int8 and int16 outputs, score histograms of five sizes and count types
  (saturating counts), streaming quantiles and abstention gates on random
  streams, log2, sigmoid and entropy, both divergences over int8 and int16
  vectors, and temporal trackers of five shapes (with and without features,
  with and without a caller's confidence, with resets) with random
  combiners.
- `tests/tta_sweep.rs` checks test-time adaptation against tinymind (C++)'s
  `QTTACalibrator` and `QTTAAdapter`: the three layers it takes (padded,
  strided, pixel steps 1 to 3, without biases), calibration on clean frames
  and adaptation over frames with a gain and an offset (statistics, scales,
  adapted requantizers and biases, and the adapted layer's output every
  frame), and every branch of the channel update (dead channels, both scale
  clamps, renormalized multipliers, shifts past their range, saturated
  biases, statistics far from the running mean); all three layers with
  biases near the ends of the `i32` range; and frames with means, variances and
  targets of every size, up to sums of squares past 2^64.
- `tests/palette_sweep.rs` checks the palettized layers against
  tinymind (C++)'s `QDensePalettized`, `QConv2DPalettized`,
  `QDepthwiseConv2DPalettized` and `packPaletteIndices`: every index width
  from 1 to 7 bits, one table per channel or one for the tensor, tables
  shorter than 2^bits, rows that start mid-byte, and both of the C++'s paths
  (the whole tensor decoded, or read one weight at a time above its
  1,024-weight limit).
- `tests/pool_wide_sweep.rs` checks the int8 and int16 average pools against
  tinymind (C++)'s over windows at and past the size whose sum always fits
  32 bits (65,535 int16 or 16,711,935 int8 values): global, windowed and
  padded, on inputs at the type's limits, near them, random, and with a mean
  halfway between two integers.
- `tests/int16x8_sweep.rs` checks the 16x8 layers against tinymind (C++)'s
  int16 paths: the 64-bit requantizer on 20,000 accumulators and parameters
  inside and outside TFLite's contract, dense, convolution, depthwise
  (windows above and below 256 taps) and max-pooling layers, the int16
  addition (calibrated as TFLite's and with random parameters), the int16
  activation table over all 65,536 inputs on random and built sigmoid and
  tanh tables, the int16 softmax on rows of 1, 2, 10 and 300 values, and
  the int16 average pools and the `i32`-bias layers (`int16x8::acc32`), also
  where their sums pass the ends of the `i32` range.
- `tests/int16_micro_sweep.rs` checks TFLite Micro's int16 sigmoid and tanh
  (`int16x8::sigmoid_int16`, `tanh_int16`) against tinymind (C++)'s
  `qSigmoidInt16` and `qTanhInt16` over all 65,536 inputs at 82 parameter
  pairs (60 of them with any multiplier and shift, or for scales up to infinity)
  and on tinymind (C++)'s TFLite Micro golden, their parameters for 78
  input scales, their table's builder, and `QSoftmax::forward_micro` on that
  golden's rows and 120 random ones.
- `tests/mel_sweep.rs` checks the log-mel spectrogram, the MFCCs and their
  table builders against tinymind (C++)'s `QLogMelSpectrogram`, `QMfcc`,
  `buildQHannWindow`, `buildQMelFilterbank` and `buildQDctMatrix` for frame
  lengths 4, 16, 64, 128, 256, 512 and 1024 and output formats Q0, Q8 and Q14: ten integer test signals
  (silence, a one-LSB impulse, noise of a few LSB, full-scale noise and rails,
  a sawtooth, a quiet square wave, DC, a pre-emphasis step) with pre-emphasis
  off and on, through the built tables and through random ones; and Hann windows
  of one to three samples and the filter tables at the largest FFT they can hold.
- `tests/qfeatures_sweep.rs` checks the sensor features against tinymind (C++)'s
  `QTimeStats`, `QBandEnergies` and their band-table builders: every statistic of
  windows of 2 to 16,384 samples in Q0 to Q14 (silence, quiet and full-scale
  noise, the rails, single outliers, sparse impulses), the band energies and
  spectral summary of frames of 4 to 1,024 samples through built and random
  tables, and the edges built from frequencies and log-spaced.
- `tests/qanomaly_sweep.rs` checks the anomaly scores against tinymind (C++)'s
  `QKMeansAnomaly`, `QKMeansAnomalyTrainer`, `QDiagGaussianAnomaly`,
  `QGaussianAnomaly`, `QReconstructionError`, `buildQDiagGaussianAnomaly`,
  `buildQGaussianAnomaly` and `buildQReconstructionError`:
  scores on random tables (the full Gaussian's cap and saturation included),
  the tables built from random fits (and the fits the builder refuses), and the trainer's
  centroids, counts, feature weights, radii and scores after clustered sample
  streams with different step caps, with feature weighting on and off, and in
  the edge cases (calibrating before learning, fewer samples than clusters, a
  stream where every distance ties, 600 features), and reconstruction errors
  of 1 to 784 int8 and int16 values, of sums and counts on both sides of
  saturation, and the scale pairs the builder takes and refuses.
- `tests/features_bench.rs` runs tinymind (C++)'s on-board features benchmark
  (log-mel frame, MFCCs, k-means and both Gaussian scores, k-means learning)
  and its faults benchmark (log-mel frames with 32 and 8 bands,
  `QBandEnergies`, `QTimeStats`, the fault classifiers over 9 and 32 features)
  on the host: every table this crate's calibration builds, including a k-means model
  learned and calibrated as a device would, and every workload hash must equal
  those tinymind (C++)'s `gen_tables.cpp` writes; `bench/` runs the same
  workloads on the boards.
- `tests/tta_bench.rs` runs tinymind (C++)'s on-board test-time adaptation
  benchmark on the host: calibrating the adaptive digits model on
  `gen_tables.cpp`'s 8 test digits gives its targets, and adapting to a
  drifted copy of them gives its output hash; `bench/` runs it on the boards.
- `tests/head_sweep.rs` checks the fine-tuning heads against tinymind (C++)'s
  `DenseHead` and `PrototypeHead`: twenty-one dense heads (Q16.16, Q8.8, `f64` and
  `f32`; both losses; logits far beyond the exp table; weights, inputs and
  targets anywhere in the format, also in Q31.1, Q1.15 and formats that round
  up or saturate)
  and sixteen prototype heads (both distances; formats that round up or
  saturate; inputs anywhere in the format, whose differences and distances do
  not fit it; count caps, loaded and forgotten classes, ties), hashing every parameter and
  output after every step, plus the softmax on its own, also with logits
  further apart than half the format's range.
- `tests/kws_int8_golden.rs` checks every tensor of the `kws_cortex_m_int8`
  example (quantized input, weights, requantizers and each layer's output) and
  its logits report against `tests/golden/kws_int8/`, printed by tinymind (C++)'s
  example compiled unchanged (`scripts/cpp/kws_int8_dump.cpp`). The rest of its
  stdout, host timings and each build's sizes, is not compared.
- `tests/conv_sweep.rs` checks the int8 convolution and pooling layers against
  tinymind (C++)'s over random tensors: 13 convolution shapes (per tensor and per
  channel), 7 depthwise, 5 pointwise (both), 5 pooling windows (max and average)
  and 4 global pools, with padding on every side, strides above the kernel size
  and requantizers on both the fused and the two-step path. This sweep and
  those of the general, int4, palettized and 16x8 layers end with biases near
  the ends of their type (with dense layers here), whose sums must be held at
  the end of the range.
- `tests/add_sweep.rs` checks the int8 elementwise addition and its
  calibration (`calibration::build_add`) against tinymind (C++)'s `QAdd` and
  `buildQAddParams`: 48 calibrated layers on all 65,536 input pairs, and 80
  layers with random integer parameters, some saturating. `tests/compose_sweep.rs`
  checks multiplication, concatenation and padding (`QMul`, `QConcat`, `QPad2D`)
  and their calibration against tinymind (C++)'s `QMul`, `QConcat2_2D`,
  `QPad2D`, `buildQMulRequantizer` and `buildRescaler`.
- `tests/conv_general_sweep.rs` checks the general and transposed
  convolutions and the padded pools against tinymind (C++)'s
  `QConv2DGeneral`, `QConvTranspose2D` and padded `QMaxPool2D` / `QAvgPool2D`
  over random tensors: 9 general convolutions (dilated, grouped, depth
  multiplier, windows mostly in the padding), 7 transposed (strides above,
  equal to and below the kernel, output padding, outputs no tap reaches) and
  5 padded pool shapes. `tests/broadcast_sweep.rs` checks `QAddBroadcast`,
  `QMulBroadcast` (and their in-place forms) over scalar, per-channel and
  per-row operands, and concatenations of two to four inputs through
  `QConcatSlice` and `QConcatSliceRequantized`, against tinymind (C++)'s
  layers of the same names.
- `tests/recurrent_int8_sweep.rs` checks the int8 LSTM and GRU cells and their
  calibration (`calibration::build_lstm_params`, `build_gru_params`,
  `quantize_gate_biases`) against tinymind (C++)'s `QLSTMCell` (int8 and int16
  cell state), `QGRUCell`, `buildQLSTMParams` and `buildQGRUParams`: seven
  LSTM and six GRU shapes, each with calibrated and random integer parameters,
  hashing the state after every step of 32-step sequences, and 44 trials whose
  sums pass the ends of the `i32` range.
- `tests/gbdt_golden.rs` checks the GBDT example's three outputs against
  `tests/golden/gbdt/`, and `tests/tree_sweep.rs` checks the trees against
  tinymind (C++)'s `QDecisionTree` and `QGBDT` over 72 random ensembles (int8, uint8
  and int16 thresholds, ties, inputs on the thresholds).
  `tests/imported_trees_golden.rs` checks the imported-trees example against
  the tinymind (C++) runtime running the same models, imported with the
  tinymind (C++) importer. `scripts/compare-with-cpp.sh` and
  `tools/import_trees/test_parity.py` check that the packed trees in its
  modules, in 20 more models and in synthetic trees equal tinymind (C++)'s
  `QTreeCompactEval` tables, read from a C++ program built on each header.
- `tests/qlearn_sweep.rs` checks the Q-learner against tinymind (C++)'s
  `QLearner`, hashing the whole Q table after every update: the maze as the
  C++ example runs it (in unsigned Q16.16; the port's signed Q16.16 gives the
  same bits there) and 60 random environments in Q16.16 and Q8.8 with negative
  rewards, states with zero, one, two or more valid actions, and learning
  rates, discount factors and exploration rates the setters must reject.
- `tests/lstm_sweep.rs` checks the LSTM network against tinymind (C++)'s
  `LstmNeuralNetwork` in nine configurations (Q16.16 and Q8.8; tanh or ReLU
  cells; sigmoid or linear outputs; gradient clipping; Adam; weight decay and
  a step-decay schedule), hashing the
  outputs and every weight after every step of sequences with state resets;
  `tests/float_mlp.rs` does the same for four `f32` and `f64` LSTM networks,
  four Elman and four GRU networks.
- `tests/rnn_sweep.rs` does the same for the Elman and GRU networks against
  tinymind (C++)'s `ElmanNeuralNetwork` and `GruNeuralNetwork` in ten
  configurations each (Q16.16 and Q8.8, each with truncating and round-up
  multiplies; tanh or ReLU hidden layers for Elman; sigmoid or linear
  outputs; symmetric and asymmetric gradient clipping; Adam; weight decay
  and a step-decay schedule), and `InferenceElman` against the C++'s
  inference-only Elman network and against `ElmanNetwork` with the same
  weights, in four configurations, one with sums that wrap.
- `tests/scheduled_sampling.rs` checks `ScheduledSampling` against
  tinymind (C++)'s on eight decay lengths (how often it picks the true value in
  each quarter of the window, the ratio, and that it draws no random number
  after the window), on the first 3,000 steps of four schedules up to the
  longest that `usize` holds, and while
  training an LSTM network on its own predictions, every weight hashed after
  every step.
- The ONNX importer (`tools/import_onnx`): `scripts/compare-with-cpp.sh` runs
  its five example models (two residual networks with max, average and global
  average pooling, a depthwise convolution and an addition) through
  tinymind (C++)'s own ONNX importer and C++ layers and compares the outputs
  byte for byte, and checks that the parser is tinymind (C++)'s unchanged;
  four of them also run with int4 weights or int16 activations and must give
  what tinymind (C++)'s own code generator gives with the same options; `test_onnx.py` checks the modules against ONNX
  Runtime (within one step; softmax probabilities within 2/256) and the
  importer's refusals.
- The TFLite importer (`tools/import_tflite`, run by
  `scripts/compare-with-cpp.sh`): `test_import_tflite.py` builds small int8
  models that use every operator and fused activation it takes (stride 2,
  SAME and VALID padding, per-channel and per-tensor weights, MEAN with and
  without kept dimensions, a softmax with beta 0.5, float inputs and outputs,
  two models streaming over time, four 16x8 models, a GELU model, an ELU
  model (and the ELU table at 161 grids against TFLite Micro's), two SSD
  detectors ending in TFLite's detection post-processing, compared detection
  for detection, and v24.0's operators: two Keras LSTM models, five SVDF
  models run as one stream from `reset`, and elementwise, constant-operand,
  resize, layout and overlap models, four models compressed by TFLite
  Micro's tool, whose palettized weights must take the bytes of TFLite
  Micro's compressed tensors, and v25.0's FOMO model, whose decoder must
  give the detections of tinymind (C++)'s Python mirror of it at five
  settings; four models are also imported with `uncertainty=`, whose
  `model_uncertainty` must be the score tinymind (C++)'s importer writes
  and give each score's definition on every output, and three autoencoders
  with `reconstruction=`, whose `model_reconstruction_error` must equal the
  C++ module's, its Python mirror's and, to the rounding, the error computed
  in float) and imports each with this importer and
  with tinymind (C++)'s, whose `model.hpp` it builds; every output byte must
  be equal, every layer's output too (through the hooks), `forward_layer`
  must give `forward`'s output, `step` must give tinymind (C++)'s `step`
  outputs frame by frame and `forward`'s over each window, and, with the
  `tflite-micro` package installed (Python 3.12, a build that rounds twice),
  the outputs must equal
  TFLite Micro's. Every arena module's `ARENA_BYTES` must equal
  tinymind (C++)'s `kModelArenaSize`, and four models are also imported with
  `--overlap-all` at band heights 1 and 2. Seven models whose first layers can
  stream are imported with `--row-stream` at every stage length and at the
  planner's pick, and must give tinymind (C++)'s outputs, hook traces and
  arena with the same option; nine bad `row_stream=` options must be refused
  with tinymind (C++)'s message. Planted defects (a clamp dropped from a per-channel
  requantizer, an average pool or an addition, MEAN's zero point added, the
  softmax's beta ignored, a history slid one value short, the state reset to
  0, a hook given the wrong layer's output, `forward_layer` skipping a layer)
  each fail it. `mlperf.py --importer` runs the MLPerf Tiny DS-CNN and ResNet-8
  through it against tinymind (C++)'s hashes; `mlperf.py sww` imports the
  MLPerf Tiny streaming wake word model both ways, `forward` over 8 windows and
  `step` frame by frame, and both must give tinymind (C++)'s hash
  (`0x9D79D229`); `mlperf.py person` imports TFLite Micro's person
  detection model under the default, `overlap="all"` and row-streamed arena
  plans, and each must give tinymind (C++)'s hash (`0x9602DBF1`); and the
  script checks that the
  flatbuffer reader and the parser are tinymind (C++)'s, unchanged.
- `tools/features/test_features.py` (run by `scripts/compare-with-cpp.sh`) is
  tinymind (C++)'s test of its feature mirror with `QTimeStats`,
  `QBandEnergies` and the table builders in place of the C++ header: every
  feature and table must be equal, bit for bit, over noise, tones, impulses,
  offsets, the int16 rails and constant windows, and the emitted module must
  compile and give the mirror's features. The script also checks that the
  mirror is tinymind (C++)'s, unchanged.
- `tools/uncertainty/test_uncertainty.py` (run by
  `scripts/compare-with-cpp.sh`) is tinymind (C++)'s test of its combiner
  fitter with `QTemporalUncertainty` in place of the C++ header: the
  fitter's integer mirror must give the Rust tracker's features, predicted
  class, logit and score on every frame of random int8 and int16 streams
  (with and without features, with resets), the emitted module must compile
  and give the same scores, and the fitted combiner must beat confidence
  alone. The script also checks that the mirror and the fit are
  tinymind (C++)'s, unchanged, and that `example_digits.py` refits the digits
  example's combiner from the Rust frames to tinymind (C++)'s weights.
- `tools/import_tflite/test_import_frontend.py` (run by
  `scripts/compare-with-cpp.sh`) builds five TFLite Micro audio
  preprocessor models (FFT sizes 64 to 1024, int8 and int16 outputs, the
  noise estimate clamped or not, channels reading the zeroed bins outside
  the energy range) and takes the micro_speech example's, imports each with this importer and with
  tinymind (C++)'s, runs both front ends over a stream with resets, and
  requires every feature to be equal and, with the `tflite-micro` package
  installed (Python 3.12), equal to TFLite Micro's; it also checks the
  importer's refusals and the FFT tables against
  `build_signal_rfft_twiddles`. The compare script checks that its parser
  is tinymind (C++)'s, unchanged.
- The TFLite translator (`tools/import_tflite/tflite_translator.py`, run by
  `scripts/compare-with-cpp.sh`): `mlperf.py kws` and `mlperf.py ic` translate
  the MLPerf Tiny DS-CNN and ResNet-8 and compare the output hash over 8 seeded
  inputs with tinymind (C++)'s (which TFLite's reference kernels also give);
  `test_translator.py` checks its softmax and ADD parameters against
  tinymind (C++)'s on 504 and 48 calibrations; `test_ops.py` checks PAD, MUL and
  CONCATENATION on generated models against TFLite's reference kernels (LiteRT).
- `tools/test_rounding.py` (run by `scripts/compare-with-cpp.sh`) holds the
  rounding helpers of the importers and the feature mirror to the C library's
  `lround`, at whole numbers and halves around every power of two up to 2^53 and
  the values next to them.
- `scripts/compare-with-cpp.sh` builds the C++ examples from a tinymind (C++) checkout
  (xor in both formats, iris, optical digits, energy efficiency, maze, dqn_maze, har_activity, air_quality, elman_temporal_xor, elman_vowels, gru_xor, lstm_sinusoid, lstm_sinusoid_float, mixed_precision_mlp_int8_qformat, gas_sensor_drift, logmel_vibration, vibration_anomaly, vibration_faults, onnx_digits_int8, tflite_digits_int8, tflite_mobilenet_v3_int8, tflite_streaming_int8, tflite_fomo_digits_int8, tflite_autoencoder_digits_int8, tflite_eegnet_int8, tflite_micro_speech_int8, int8_on_device_training, int8 xor, GBDT, state_space_int8 and the six transformer examples) with the flags their
  Makefiles use, plus the C++ programs in `scripts/cpp/` that exercise what no
  example does, runs both sides, and compares every output file (443 checks today, including
  that `data/iris.data`, `data/optdigits.*`, `data/ae.*` and `data/ENB2012_data.csv` are still tinymind (C++)'s files). It exits nonzero if anything differs.
- `tests/glibc_rand.rs` checks the crate's glibc `rand()` re-implementation
  against the real `srand`/`rand` (through FFI, Linux only) for 212 seeds; the
  examples draw their weights and samples from it, as tinymind (C++)'s do.
- `tests/qformat_oracle.rs`, ported from tinymind (C++)'s qformat oracle, checks every
  `QValue` operation against an exact reference: edge values and a fixed-seed
  sample for nine formats, and every operand pair for Q8.8 (about 34 billion
  checks for each of `QValue`, `QValueRoundUp` and both in `Saturating`, run
  in CI with overflow checks on). A nightly job reruns the sample with
  a fresh seed.
- Kani proofs (`src/kani_proofs.rs`) check, for every input, that the
  `QValue` operations match their definitions (division: that it never panics),
  that tanh and sigmoid stay within their tables' range, that the int8
  requantizer's fast path and the addition's one-rounding form of its inputs
  equal gemmlowp's two-step rounding, and that the requantizer, the int8 dense layers, convolutions (general and transposed
  too), pooling (padded too), addition and multiplication (broadcast and in
  place too), padding and concatenation (in slices too), the
  tables, the softmax, the int8 LSTM and GRU cells, both FFTs (for any samples
  and twiddle tables), the trees, the Q-learner, the deep Q-network and the LSTM,
  Elman and GRU networks never panic, that a packed tree that passes its validity check
  always ends at one of its leaves, that small Q8.8 fine-tuning heads never panic and keep every
  class count within its cap, that the softmax's exp stays in [0, 1] and is 0
  at or below -6, that its probabilities of any two Q8.8 logits stay in [0, 1], that pooling's divide rounds half away from zero,
  that the 64-bit average of a large pool (on a small map)
  and the test-time calibrator's division (32-bit dividends,
  16-bit divisors) round half away from zero, that its variances never overflow
  and are never negative (for 3 pixels and for powers of two), that the FFT's
  Q1.15 multiply floors and its magnitudes saturate only where they must,
  that the learning-rate schedule, early stopping and scheduled sampling never panic, that
  scheduled sampling starts with the true value unless it has no steps, that weight
  decay with lambda 0 changes no weight, that the FFT's saturation skip on
  cores without a saturating instruction changes no output, and that the int4,
  palettized and 16x8 layers (the 16x8 requantizer's 32-bit form included), the in-place
  addition, the log-mel spectrogram, the band energies (and the time-domain statistics
  of small samples), the anomaly scores and the k-means
  trainer never panic, that the full-covariance Gaussian score caps each
  squared row and rounds as specified, that an int8 reconstruction error's squares
  are exact and its score saturates where specified, that the weight-blob checks and field decoders never
  panic on any bytes, that its CRC-32 equals the bitwise one, that
  `Saturating` clamps the exact (or exactly rounded) result of addition,
  subtraction, every multiply and, on `i16` storage, division by a whole number
  (its other divisions: that they never panic), `QValueRoundUp`'s multiply rounds half up, `mul_int` wraps the exact product
  and a training step rounds the exact product of its raw words half away from
  zero, that the training passes of every int8 layer and pool never panic,
  that the FOMO decoder, the micro_speech front end's steps and the uncertainty
  scores and gates never panic and those scores follow their definitions,
  that the sequence LSTM, the SVDF, the state-space layers, layer normalization, the embedding
  and positional encoding, the attention layers, batch normalization and the
  bridges to and from the Q formats, subtraction, PReLU, resizing, batched
  products and the test-time adapter never panic (the integer bridges' int8
  output stays in range and their Q-format clamp saturates), that
  `bridge::float_to_qvalue` rounds every `f32` to the nearest integer, ties away from
  zero, and saturates (for Q31.1), that a slice copies its
  window, a transpose moves every element to its place, the reductions and
  MAXIMUM / MINIMUM pick the right values and bilinear resizing keeps a
  constant map constant, that an SVDF's output saturates for every rescaled
  sum, that the adapter's rounding shift is exact, its
  scales stay in range and its requantizers are normalized, that in Q8.8 the
  mean squared error and `target - output` are exact or the nearest end of the
  format, that the dense and convolution layers' sums and the `acc32` ones are
  exact or the nearest end of the `i32` range, that the k-means trainer's sums
  stay within their integers, and that `fomo_to_pixels` is exact or `u32::MAX`.
- `ci/panic-never` is a Cortex-M firmware image that calls every public function
  (the training passes of `int8::train` included) and every generated
  inference example model's `forward` (and the streaming model's
  `reset` and `step`, the hooks and `forward_layer`, a weight-blob module's `bind_weights`, and an adaptive model's `calibrate` and `forward_adapted`), and whose panic handler is an undefined symbol, so CI fails to link it if any
  panic path survives optimisation (M0+ and M4F, three optimisation levels).
- `scripts/qemu-bench.sh` runs the on-board checks in `bench/` under QEMU, on a
  Cortex-M4 and a Cortex-M0 (the boards' instruction sets), at three
  optimisation levels: every workload's output hash (the int8 MLP and CNNs,
  the MLPerf models, xor training, the anomaly demo, the FFT, the fine-tuning heads, the trees,
  the log-mel and anomaly-score features benchmark, the sensor-feature and
  fault-classifier benchmark, the digit autoencoder from TFLite with its reconstruction error, the digits CNN from ONNX in int8, int4, palettized and 16x8, and bound from its weight blob,
  the MobileNetV3 and person detection (three arena plans, Cortex-M4) from
  TFLite, detection post-processing, the digits CNN's
  on-device training in `f32` and Q12.20 and its test-time adaptation, `tta`,
  with `tta-small` on the Cortex-M0) must match, as
  on the boards. It also runs the convolution and pooling, LSTM, Elman and GRU network, decision-tree
  and Q-learning sweeps on Cortex-M, along with the addition, composition,
  softmax, FFT, 16x8, int4, anomaly-score, sensor-feature and log-mel sweeps, the general and
  transposed convolution, padded pool, broadcast, concatenation-slice and
  palette sweeps (with the C++'s
  calibrated parameters and twiddle tables from the goldens, since
  calibration needs `std`; built tables stay on the host) and the int8
  LSTM/GRU sweep's direct-parameter trials, whose reports must equal tinymind (C++)'s
  goldens byte for byte, and the qformat oracle's default sample (551,313
  checks, saturating arithmetic included). CI runs it on every pull request; the boards themselves are still
  needed for timings.
- `scripts/extract-luts.py` generates `src/lut.rs` from tinymind (C++)'s
  `cpp/lookupTables.cpp`; CI regenerates it and fails if the tables differ.
- CI runs all of these on every pull request (the `cpp-equivalence` job checks out
  tinymind (C++) at `TINYMIND_REF` for the compare script and the table check), and
  branch protection blocks merging unless they pass. The differential fuzzer is
  the exception: it runs nightly, and on a pull request only for a minute when
  the library or the fuzzer change, without blocking the merge.

Separately from these checks, the tinymind-rattle experiment proves much of a copy
of the library: see [Proved with Rattle](#proved-with-rattle).

## Contributing

Contributions are welcome: bug reports, documentation, tests, timings on other
boards, and code.
[CONTRIBUTING.md](https://github.com/danmcleran/tinymind-rs/blob/master/CONTRIBUTING.md)
says what fits, which rules are firm and how to run the checks.

## License

MIT. See `LICENSE` and `NOTICE`.
