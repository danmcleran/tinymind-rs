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
[Import a model]({{ site.baseurl }}/import){: .btn .btn-primary .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Train a network]({{ site.baseurl }}/train){: .btn .btn-primary .fs-5 .mb-4 .mb-md-0 .mr-2 }
[Proved with Rattle]({{ site.baseurl }}/rattle){: .btn .btn-primary .fs-5 .mb-4 .mb-md-0 .mr-2 }
[API reference]({{ site.baseurl }}/api/tinymind/){: .btn .fs-5 .mb-4 .mb-md-0 .mr-2 }
[View on GitHub](https://github.com/danmcleran/tinymind-rs){: .btn .fs-5 .mb-4 .mb-md-0 }

---

## What it is

- **Small and self-contained.** `no_std`, no allocation, no `unsafe`, no required dependency. Networks are fixed-size arrays, so a size that does not fit is a compile error. It is most useful on microcontrollers, but runs almost anywhere Rust compiles, desktops and servers included.
- **Fixed point and floating point.** Train and run networks in Q16.16 or Q8.8 without a floating-point unit, or in `f32` and `f64`, and run int8 models with integers alone.
- **The same bits as the C++.** Every ported path is compared with tinymind (C++) bit for bit on every pull request, and [fuzzed against it every night]({{ site.baseurl }}/equivalence#how-it-is-checked).
- **Proved, in an adapted copy.** In a copy adapted to a verified language, 99% of the functions have a proved contract on what they return or change: [what that means, and what not]({{ site.baseurl }}/rattle).
- **Run on boards.** An STM32F411, an STM32H753 and an STM32L031 give the C++'s results, [with timings]({{ site.baseurl }}/benchmarks).

## Use it

```toml
[dependencies]
tinymind = "0.10.0"
# Host-side int8 and 16x8 calibration, and f32/f64 tanh, sigmoid, AdamFloat, RmsPropFloat, DenseHead softmax:
# tinymind = { version = "0.10.0", features = ["std"] }
# The same float math without std (for example on a Cortex-M4F):
# tinymind = { version = "0.10.0", features = ["libm"] }
```

### Run a trained model

The [importers]({{ site.baseurl }}/import) are Python scripts in the repository that write a TensorFlow Lite, ONNX or PyTorch model as one Rust file:

```bash
git clone --branch v0.10.0 https://github.com/danmcleran/tinymind-rs && cd tinymind-rs
python3 tools/import_tflite/tinymind_import_tflite.py data/digits_int8.tflite model.rs model
```

Move `model.rs` into your own project's `src/`, and `mod model;` makes it part of it.

A network trained with this crate needs no Python: [From a trained network to int8]({{ site.baseurl }}/float-to-int8).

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

### Run the examples

```bash
cargo run --release --example xor -- output                              # learn XOR in Q16.16
cargo run --release --features std --example float_to_int8 -- output     # train in f32, turn the network into int8
cargo run --release --features std --example vibration_anomaly -- output # find faults in a vibration signal
```

All of them, by what they do:

- [Train a network]({{ site.baseurl }}/train)
- [Watch a sensor, adapt on the device]({{ site.baseurl }}/sensors)
- [Run a trained model]({{ site.baseurl }}/trained-models)
- [Build with the int8 layers]({{ site.baseurl }}/int8-layers)

## Status

tinymind-rs is a partial port of tinymind (C++). It is on [crates.io](https://crates.io/crates/tinymind); the API is not stable yet: before 1.0, a minor version may break it, a patch version will not. It needs Rust 1.85 or later, and a few examples need 1.88, as do the modules that the TensorFlow Lite importer writes, and the ONNX importer with `--arena`.

| Area | What it covers |
|---|---|
| **Arithmetic** | Q16.16 and Q8.8 fixed point, wrapping or saturating; `f32` and `f64` |
| **Networks** | Up to seven hidden layers, trained on the device; inference-only networks that are just their weights |
| **Training** | SGD with momentum, Adam or RMSprop; gradient clipping, weight decay, learning-rate schedule, early stopping |
| **Recurrent networks** | LSTM, GRU and Elman, trained on the device |
| **Int8 inference** | The layers of TFLite's int8 model: dense, convolution, pooling, elementwise, softmax, resizing, LSTM, SVDF and more |
| **More int8 layers** | GRU, state-space layers, layer and batch normalization, bridges to the Q formats |
| **Transformers** | Int8 self-attention and cross-attention: linear or softmax, causal with a cache, multi-head |
| **16x8 inference** | TFLite's scheme with int16 activations and int8 weights |
| **Compact weights** | Int4, palettized (1 to 7 bits), and weight files bound at run time |
| **Audio and sensors** | FFTs, log-mel spectrogram and MFCCs, TFLite Micro's micro_speech front end, vibration and IMU features |
| **After the model** | SSD and FOMO detection, uncertainty scores and an abstention gate |
| **Learning on the device** | Int8 training, test-time adaptation, fine-tuning of the last layer, anomaly scores |
| **Other models** | Decision trees, gradient-boosted trees, Q-learning with a table or a deep Q-network |
| **Importers** | PyTorch, ONNX, TensorFlow Lite, scikit-learn, XGBoost and LightGBM models to Rust modules |

[What is ported]({{ site.baseurl }}/ported) lists every file with its C++ source, and what is not ported yet. How the port is checked, and where Rust's safety guarantees helped and where they fell short, is told in [Bit for bit]({{ site.baseurl }}/bit-for-bit).

The [API reference]({{ site.baseurl }}/api/tinymind/) starts with a complete example that trains XOR; it runs as a test on every build.
