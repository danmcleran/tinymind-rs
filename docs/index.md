---
title: "tinymind for Rust: neural networks for microcontrollers"
layout: default
nav_order: 1
# The title is what link previews (og:title) show; the site name in the
# header links here, so the page needs no sidebar entry of its own.
nav_exclude: true
---

<img src="{{ site.baseurl }}/assets/tinymind_logo.png" alt="tinymind logo" width="160" style="display:block;margin:0 auto 1rem;">

# Neural networks for embedded Rust
{: .fs-9 }

**tinymind-rs** (crate `tinymind`) is a Rust port of [tinymind (C++)](https://danmcleran.github.io/tinymind/), a C++ library for neural networks on microcontrollers. Every ported path produces the same bits as the C++ build (floating point: with `std` on a glibc host).
{: .fs-6 .fw-300 }

[Start on a board]({{ site.baseurl }}/starter){: .btn .btn-primary .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Proved with Rattle]({{ site.baseurl }}/rattle){: .btn .btn-primary .fs-5 .mb-4 .mb-md-0 .mr-2 }
[XOR example]({{ site.baseurl }}/xor){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Iris example]({{ site.baseurl }}/iris){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Energy example]({{ site.baseurl }}/energy){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Anomaly detection]({{ site.baseurl }}/anomaly){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Decision trees]({{ site.baseurl }}/trees){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Q-learning maze]({{ site.baseurl }}/maze){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Activity recognition]({{ site.baseurl }}/har){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Fine-tuning on the device]({{ site.baseurl }}/fine-tuning){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Int8 inference]({{ site.baseurl }}/int8){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[API reference]({{ site.baseurl }}/api/tinymind/){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[View on GitHub](https://github.com/danmcleran/tinymind-rs){: .btn .fs-5 .mb-4 .mb-md-0 }

---

## What it is

- **`no_std` and allocation-free.** The library needs only Rust's `core` library, not `std` or `alloc`, so it builds for bare-metal targets with no operating system. That helps most on microcontrollers, but the same code runs almost anywhere Rust compiles, desktops and servers included. Two optional features add more: `std` for the host-side int8 and 16x8 calibration helpers, and `libm` for floating-point tanh, sigmoid, the float optimizers and the heads' softmax without `std`. Networks are plain fixed-size arrays sized by const generics: no heap, no global state.
- **Fixed point and floating point, as in tinymind (C++).** Both libraries run networks in fixed point and in floating point. The fixed-point value types are Q-format integers (Q16.16 and Q8.8), int8 in the TFLite/CMSIS-NN affine model, and the int8, uint8 or int16 feature grids of the decision trees, so training and inference need no FPU, and activations come from lookup tables. The same networks run on `f32` and `f64`, with tanh and sigmoid from the math library (feature `std`, or `libm` without std); with `std` on a glibc host they train bit for bit like tinymind (C++)'s `float` and `double` networks.
- **No `unsafe`, no reachable panics.** The library is `#![forbid(unsafe_code)]`, and CI links a Cortex-M firmware image that calls every public function that runs on a device (the training passes of `int8::train` included) and every generated inference example model's `forward` (and the streaming model's `step`), and whose panic handler does not exist: any panic path left after optimisation would fail the build.
- **Bit-exact with C++.** The port is checked byte for byte against tinymind (C++)'s own C++ build on every pull request. See [Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence).
- **Fuzzed against the C++ every night.** Fourteen libFuzzer harnesses give both libraries the same inputs, 30 minutes each and three hours on Sundays, and fail if the results differ, the C++ trips a sanitizer, the Rust panics or an input hangs. See [How it is checked]({{ site.baseurl }}/equivalence#how-it-is-checked).
- **Proved with a verified language.** A copy of version 0.8.0 and the few changes since, built with Rattle, a research-preview language from Anthropic, is proved memory safe as a whole, and 99% of its functions have a proved contract on what they return or change, among them the fixed-point arithmetic, the int8 layers and the training step of every network. Every layer's `forward` and every training step of a network or head is proved to return without a panic, under stated conditions. The work on the proofs found seventeen faults that no test here had, all fixed. The proofs cover that copy on x86-64 Linux, not the crate as rustc compiles it. See [Proved with Rattle]({{ site.baseurl }}/rattle).
- **Built for microcontrollers, checked on them.** CI builds the library for Cortex-M4F (`thumbv7em-none-eabihf`) and Cortex-M0+ (`thumbv6m-none-eabi`), and it has been run on an STM32F411, an STM32H753 (Cortex-M7) and an STM32L031: int8 inference and on-device training match the C++ bit for bit there, at about tinymind (C++)'s code size. See [On-board results]({{ site.baseurl }}/benchmarks). Minimum Rust version: 1.85 (the `onnx_digits_int8`, `tflite_digits_int8`, `tflite_mobilenet_v3_int8`, `tflite_streaming_int8`, `tflite_fomo_digits_int8`, `tflite_autoencoder_digits_int8`, `tflite_eegnet_int8`, `tflite_micro_speech_int8` and `int8_on_device_training` examples need 1.88).

How the port is checked against the C++ build, and where Rust's safety guarantees helped and where they fell short: see [Bit for bit]({{ site.baseurl }}/bit-for-bit).

## Status

tinymind-rs is a partial port of tinymind (C++), and every ported path is checked bit for bit against it. It covers what thirty-seven of tinymind (C++)'s examples use:

- **Classic networks:** XOR, iris, handwritten digits, energy efficiency.
- **Reinforcement learning:** the Q-learning maze and its deep Q-network version.
- **Recurrent networks:** LSTM activity recognition and air-quality forecasting, sinusoid prediction, an Elman network that learns a task needing memory, one that recognises nine speakers from a vowel, and XOR with a GRU.
- **Learning on the device:** gas sensor drift with head-only fine-tuning, vibration anomaly detection, and the int8 digit classifier trained after its input shifts.
- **Int8 and imported models:** an int8 XOR, int8 gradient-boosted trees, int8 state-space layers streaming a signal, an MLP mixing int8 and Q8.8 layers through integer bridges, int8 transformers (encoder stacks, encoder-decoder models and a nano language model generating tokens), a keyword-spotting shaped int8 CNN, a residual digit classifier generated from ONNX in int8, int4, palettized and 16x8 (with its sensor-drift and uncertainty studies), and from TensorFlow Lite the same kind of classifier, a 30-layer MobileNetV3, a streaming vibration fault detector run one frame per call, a FOMO digit detector, an autoencoder that finds anomalies by its reconstruction error, an EEGNet that tells imagined movements apart from brain signals, and TensorFlow Lite Micro's micro_speech keyword spotter with its audio front end.
- **Front ends and sensor features:** a log-mel spectrogram for vibration, and classifying which fault a machine has, on machines the classifier was not trained on.

Tools write Rust modules from PyTorch, ONNX, TFLite and tree models, a host fitter sets the weights of the temporal uncertainty score, and a Python mirror of the sensor features computes a model's training data bit for bit and writes the band tables. The layers and training features:

| Ported | Not yet ported |
|---|---|
| Q16.16 (`i32`) and Q8.8 (`i16`) arithmetic, Truncate and Wrap policies, the round-half-up multiply (`QValueRoundUp`, tinymind (C++)'s RoundUpPolicy), and saturation (`Saturating`, tinymind (C++)'s MinMaxSaturatePolicy) | Other Q formats (8- and 64-bit storage, unsigned) |
| ReLU, linear, and tanh and sigmoid via lookup tables; int8 inference (requantizer, dense layers, 2D convolution (standard, depthwise and pointwise; dilated, grouped or with a depth multiplier; transposed), pooling (also padded), elementwise addition, subtraction, multiplication, maximum and minimum (also with a broadcast scalar or per-channel operand), PReLU, padding (along the channels too), concatenation of any number of inputs, the maximum and arg-max along an axis, quantized ReLU, int8 activation tables, softmax bit-exact with TFLite's, LSTM and GRU cells, TFLite's integer LSTM over a whole sequence and SVDF, diagonal state-space layers (S4-style, also input-gated), standalone batch normalization, bridges between the int8 grid and the Q formats, layer normalization, token embeddings and positional encodings, self-attention (linear, softmax, causal with a KV cache, multi-head) and cross-attention, slices, transposes, nearest and bilinear resizing, batched matrix products, test-time adaptation of int8 convolutions to a drifting input, int4 weights packed two per byte, palettized weights (TFLite Micro's LUT compression), weight blobs (a generated model's trained values bound at run time, tinymind (C++)'s format), radix-2 FFTs on 16-bit samples, complex or real-input; TFLite's 16x8 scheme with int16 activations; SSD detection post-processing; FOMO centroid detection; a log-mel spectrogram and MFCCs, integer sensor features (log energies in any bands of FFT bins with the spectral centroid and peak; a window's mean, RMS, crest factor, skewness, kurtosis and zero crossings), TensorFlow Lite Micro's micro_speech audio front end (window, real FFT, mel filterbank, noise reduction, PCAN gain control, log), uncertainty gating (margin and probability scores, conformal and streaming thresholds, an abstention gate, a temporal score over a stream), anomaly scores (k-means with an on-device trainer, Gaussian mixtures with diagonal or full covariance matrices, an autoencoder's reconstruction error)); quantized decision trees and gradient-boosted ensembles (over a node pool, or packed as tinymind (C++)'s compact policy packs them), with an importer for scikit-learn, XGBoost and LightGBM models; importers for PyTorch models, int8 ONNX models quantized by ONNX Runtime, and int8 and 16x8 TFLite models, SSD detectors among them, and TFLite Micro audio preprocessor models | The other activations (capped and leaky ReLU, ...) |
| Trainable networks with up to seven hidden layers (SGD with momentum, Adam or RMSprop; optional gradient clipping, L2 weight decay and a step-decay learning-rate schedule; early stopping; scheduled sampling for recurrent networks; the class from the output logits, `predicted_class`); inference-only networks of the same depths (weights only, can live in flash) | The rest of the int8 family (closed-form and liquid-time-constant cells, mixture of experts, fp16 and bf16 bridges, ...), SIMD |
| Floating-point (`f32`, `f64`) networks, trained with SGD or tinymind (C++)'s floating-point Adam and RMSprop | |
| Q-learning (`QLearner`) over a Q table or a deep Q-network (`QNetwork`), with tinymind (C++)'s maze and deep Q-network maze examples | |
| LSTM, GRU and Elman networks with one hidden layer (`LstmNetwork`, `GruNetwork`, `ElmanNetwork`, in fixed or floating point), with tinymind (C++)'s activity-recognition, air-quality forecasting, sinusoid, GRU XOR, temporal XOR and speaker recognition examples; an Elman network's weights alone, to deploy (`InferenceElman`) | Recurrent networks with more than one hidden layer |
| Head-only fine-tuning on the device: a trainable dense head (`DenseHead`) and a nearest-class-mean head (`PrototypeHead`) on top of a frozen model, with tinymind (C++)'s gas sensor drift example | |
| On-device training of int8 networks (`int8::train`: backward passes, sparse SGD in `f32`, `f64` or Q12.20), with trainable models from the ONNX and TFLite importers and tinymind (C++)'s int8 on-device training example | |

The crate is on [crates.io](https://crates.io/crates/tinymind); the API is not stable yet (before 1.0, a minor version may break it). tinymind (C++) itself is the full library; this port grows by porting slices of it.

## Quick start

```bash
git clone https://github.com/danmcleran/tinymind-rs
cd tinymind-rs
cargo run --release --example xor -- output                  # Q16.16; output files in ./output
cargo run --release --example xor -- --format q8.8 output    # the same network in Q8.8
cargo run --release --example iris -- output                 # iris species classifier
cargo run --release --example optical_digits -- output       # handwritten digit classifier
cargo run --release --example energy_efficiency -- output    # building energy-load regression
cargo run --release --example anomaly -- output              # autoencoder trained on the device flags faults
cargo run --release --features std --example int8_xor -- output   # PyTorch-trained int8 network
cargo run --release --features std --example imported_mlp    # models written by the PyTorch importer
cargo run --release --features std --example imported_cnn    # convolutional models written by the PyTorch importer
cargo run --release --features std --example imported_lstm   # int8 LSTM sequence models written by the PyTorch importer
cargo run --release --example imported_onnx                  # int8 models quantized by ONNX Runtime, and int4/16x8 variants, via the ONNX importer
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
cargo run --release --features std --example kws_cortex_m_int8   # keyword-spotting shaped int8 CNN
cargo run --release --example imported_trees                 # scikit-learn trees via the tree importer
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
cargo test --all-features                                # unit, doc and golden tests
```

TFLite Micro's outputs here are those of a build that [rounds twice]({{ site.baseurl }}/int8#which-tflite-micro-build) when it rescales, its default until 2026-12-16.

To use the library from another project:

```toml
[dependencies]
tinymind = "0.8.0"
# Host-side int8 and 16x8 calibration, and f32/f64 tanh, sigmoid, AdamFloat, RmsPropFloat, DenseHead softmax:
# tinymind = { version = "0.8.0", features = ["std"] }
# The same float math without std (for example on a Cortex-M4F):
# tinymind = { version = "0.8.0", features = ["libm"] }
```

The [API reference]({{ site.baseurl }}/api/tinymind/) starts with a complete example that trains XOR; it runs as a test on every build.
