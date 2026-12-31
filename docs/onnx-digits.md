---
title: Digits from ONNX (int8, int4, palette, 16x8)
layout: default
parent: Run a trained model
nav_order: 30.01
---

# Digits from ONNX: one network, four encodings

The `onnx_digits_int8` example is a port of tinymind (C++)'s [ONNX digits example](https://danmcleran.github.io/tinymind/examples/onnx_digits_int8.html): a small residual CNN trained in PyTorch on the UCI optical digits (8x8 bitmaps), quantized by ONNX Runtime, and run from generated code with no float and no allocation.

## How it works

- The network: Conv 3x3 (8 filters) + ReLU, Conv 3x3 + ReLU added to its input (a residual connection), MaxPool 2x2, depthwise Conv 3x3 + ReLU, pointwise Conv (16) + ReLU, and a dense layer to 10 logits.
- The models are the `.onnx` files tinymind (C++)'s example commits. `tools/import_onnx/example_digits.py` turns them into five Rust modules, described below, with the [ONNX importer]({{ site.baseurl }}/import#importing-an-onnx-model).
- Every module runs in one activation arena that the caller passes to `forward`: 1,024 bytes for the seven layers (2,048 for 16x8), half of what a buffer per output would take. The residual addition writes its sum over the first convolution's output, which nothing reads afterwards. The arena form of the importer needs Rust 1.88.
- For each of the 1,797 test digits, the program maps the pixels onto the input grid, runs the four encodings, and compares their classes with the labels, with ONNX Runtime's int8 model and with the float model. For the first 256 digits it compares the int8 and 16x8 logits with the same weights run with float activations.

| Module | What it is | Weight bytes |
|---|---|---:|
| **int8** | The model as ONNX Runtime quantized it | 3,408 |
| **int4** | Fine-tuned with int4 quantization-aware training; packed int4 weights, scaled per channel | 1,704 |
| **palettized** | The int8 model with compressed weights, no retraining | 1,678 |
| **16x8** | The int8 model with int16 activations (TFLite's 16x8 scheme) | the int8 model's |
| **weight blob** | The int8 model's code, with its weights in a separate file | 4,316 (the file) |

**The palettized model** has each output channel's int8 weights clustered into at most 8 values, stored as 3-bit indices into a table per channel (TFLite Micro's LUT compression): 1,278 bytes of indices and 400 of tables. Biases and requantizers are the int8 model's.

**The weight blob module** has no trained value in its code. `bind_weights` checks a blob in tinymind (C++)'s format (a layout hash and CRC-32s) and fills the module's `Params` from it; the int8 arrays stay in the blob. `Params` takes 928 bytes on a 64-bit host and 892 on a Cortex-M. The program binds the int8 weights, then an update to the weights of the model the int4 module was made from. It first tries a copy of that update with one bit flipped.

## Run it

```bash
cargo run --release --example onnx_digits_int8 -- output
```

It writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| `onnx_digits_int8.csv` | Per digit: the label, every encoding's class, ONNX Runtime's and the float model's, and the 64 pixels |
| `onnx_digits_int8_logits.csv` | The int8 and 16x8 logits in real units beside the float-activation reference, first 256 digits |
| `onnx_digits_int8_plan.csv` | The arena plan: each buffer's offset, size, live layers and outputs |
| `onnx_digits_int8_summary.csv` | Accuracies, agreement, arena, weight and blob sizes, the blob model's agreement and the update's accuracy, logit errors |

## Output

![Arena plan, test confusion matrix, and the logit error of int8 and 16x8 activations]({{ site.baseurl }}/assets/plots/onnx_digits_int8.png)

| Model | Test digits read correctly |
|---|---:|
| float, and ONNX Runtime's int8 | 96.99% |
| int8 | 96.99% |
| int4 | 97.05% |
| palettized | 97.33% |
| 16x8 | 96.88% |
| update bound from a blob | 97.11% |

- **int8** gives ONNX Runtime's class on 1,795 of 1,797 digits. On the other two, ONNX Runtime's two highest logits are one step apart.
- **int4** has half the weight bytes of int8. **Palettized** has slightly fewer still and gives the int8 model's class on 1,770 digits.
- **16x8** has logits 126 times closer to the float-activation ones than int8 (mean error 0.0013 against 0.16), for twice the arena. It agrees with the float model on 1,795 digits (int8: 1,791).
- **From the blob**, the model gives the same logits as the int8 module on all 1,797 digits. The corrupted update is refused (bad payload CRC) and the intact one binds as model version 2.

Cycles per digit on the boards, with tinymind (C++)'s benchmark digits:

| Model | Cortex-M4F | Cortex-M0+ |
|---|---:|---:|
| int8 | 238,543 | 726,830 |
| palettized | 294,722 | 795,126 |
| 16x8 | 309,951 | 851,536 |
| bound from its blob | 284,509 | |

Binding the blob takes 78,734 cycles on the Cortex-M4F. [On-board results]({{ site.baseurl }}/benchmarks) has the other boards and the C++ figures.

## Test-time adaptation under sensor drift

The program also checks a sixth module, `onnx_digits_adapt_model.rs`: the int8 model written with the importer's `adapt=` option, its two convolutions, its depthwise layer and its pointwise layer adapted at test time (`QTtaAdapter`, every fourth output pixel sampled). Until it observes a frame it runs on the shipped parameters, and its logits equal `forward`'s on every test digit.

```bash
cargo run --release --example onnx_digits_int8 -- --drift output
```

With `--drift` it measures that model on the test digits read through a simulated sensor drift:

- **Drift.** Each pixel intensity x in [0, 1] is read as gain * x + offset, for gains from 1 to 0.4 and offsets from -0.10 to +0.30.
- **Clean targets** come from the first 256 training digits (`data/optdigits.tra`), which the test stream never sees.
- **Adaptation** runs over 10 shuffled orders of the test set, with an EMA momentum of 1/32.

It writes the same files the C++ example writes with `--drift`, byte for byte:

| File | Contents |
|---|---|
| `onnx_digits_int8_drift.csv` | Per drift: the accuracy shipped, adapted, and adapted on one frame in four (mean and spread over the 10 orders) |
| `onnx_digits_int8_drift_stream.csv` | Per digit of a stream whose drift grows: the drift, and which of the three models read it correctly |

![Accuracy over the drift grid, shipped and adapted, and over a stream whose drift grows]({{ site.baseurl }}/assets/plots/onnx_digits_int8_drift.png)

| Accuracy | Shipped | Adapted |
|---|---:|---:|
| Average over the 20 drifts | 92.0% | 96.6% |
| Worst drift | 69.6% (gain 0.4, offset -0.10) | 94.9% |
| No drift | 97.0% | 97.2% |
| Last 300 digits of a stream whose drift grows | 74.7% | 95.7% |

In that stream the gain falls from 1 to 0.4 and the offset from 0 to -0.10. Observing one frame in four averages 96.5% over the 20 drifts. The standard deviation over the orders is at most 0.25 points.

## Flagging wrong predictions on a camera stream

`--uncertainty` asks how well three uncertainty scores from `tinymind::int8::uncertainty` flag the frames the int8 model gets wrong. A simulated camera watches each test digit for six frames, each with its own pixel noise (every 0-16 count moves by up to 3). It runs over five noise seeds and three kinds of stream:

- no drift;
- a fixed drift (gain 0.6, offset +0.10);
- drift episodes of 50 digits, alternately clean and drawn from the drift grid above.

The scores:

- **max-softmax**: the largest probability of an integer softmax over the logits, turned around (`max_prob_uncertainty`);
- **logit margin**: the gap between the two largest logits, turned around (`margin_uncertainty`);
- **temporal**: `QTemporalUncertainty`, which compares each frame with the frames 1, 2 and 4 back.

The temporal score has four parts: how much the probabilities disagree, how far the 256 values of the layer before the classifier have drifted, how often the class flipped, and the logit margin. A logistic combiner with Q12 integer weights maps them to one score.

The combiner's weights come from the training digits:

1. `--uncertainty-train` writes every frame of a drift-episode stream of them.
2. `tools/uncertainty/example_digits.py` recomputes each frame's four features with an integer mirror of the tracker (equal to the tracker's on all 22,938 frames), fits the logistic map and writes `onnx_digits_uncertainty_combiner.rs`. The weights are the ones tinymind (C++)'s fitter writes for its example.

A threshold set on clean training frames (a score histogram's conformal threshold for alpha 0.1) then decides when to abstain.

```bash
cargo run --release --example onnx_digits_int8 -- --uncertainty output
```

It writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| `onnx_digits_int8_uncertainty.csv` | Per drift and score: the AUROC for a wrong frame, and the accuracy kept when abstaining on the least certain 10% and 20%, or by the threshold |
| `onnx_digits_int8_uncertainty_curve.csv` | Under drift episodes, one seed: accuracy on the frames kept against the fraction abstained on |
| `onnx_digits_int8_uncertainty_train.csv` | (`--uncertainty-train`) Per training frame: whether it was wrong, the margin, the softmax, the features and the tracker's four scores |

![AUROC of the three scores under three drift conditions, and accuracy against the fraction of frames abstained on]({{ site.baseurl }}/assets/plots/onnx_digits_int8_uncertainty.png)

The temporal score separates wrong frames best in every condition:

- **AUROC**: 0.950 without drift (logit margin 0.939, max-softmax 0.891), 0.929 under the fixed drift and 0.924 under drift episodes.
- **Abstaining** on the least certain 10% of frames under drift episodes raises the accuracy from 92.0% to 96.4% with the temporal score, and to 95.9% with either single-frame score.

The max-softmax score trails the margin because the int8 softmax saturates near a probability of 1.

The figures are drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/onnx_digits_int8.rs)
