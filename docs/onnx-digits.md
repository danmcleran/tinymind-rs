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
- The models are the `.onnx` files tinymind (C++)'s example commits. `tools/import_onnx/example_digits.py` turns them into five Rust modules with the [ONNX importer]({{ site.baseurl }}/import#importing-an-onnx-model):
  - **int8**: the model as ONNX Runtime quantized it (3,408 weight bytes);
  - **int4**: the model fine-tuned with int4 quantization-aware training, every weight layer on packed per-channel int4 weights (1,704 weight bytes);
  - **palettized**: the int8 model with every weight layer on palettized weights, each output channel's int8 weights clustered after training into at most 8 values, stored as 3-bit indices into a per-channel table (TFLite Micro's LUT compression); no retraining, the int8 model's biases and requantizers (1,678 weight bytes: 1,278 of indices, 400 of tables);
  - **16x8**: the int8 model with int16 activations (TFLite's 16x8 scheme), same weights;
  - **weight blob**: the int8 model's code with no trained value in it: `bind_weights` checks a weight blob (tinymind (C++)'s format: a layout hash and CRC-32s) and fills the module's `Params` from it, the int8 arrays borrowed from the blob in place. The program binds tinymind (C++)'s own blob of the int8 weights (4,316 bytes; `Params` holds 928 bytes on a 64-bit host, 892 on a Cortex-M), then an update to the QAT model's weights, of which it first tries a copy with one bit flipped.
- Every module runs in one activation arena that the caller passes to `forward`. tinymind (C++)'s planner places each layer's output in it: the residual addition writes its sum over the first convolution's output, which it is the last layer to read, so the seven layers fit in 1,024 bytes (2,048 for 16x8), half of what a buffer per output would take. The arena form of the importer needs Rust 1.88.
- For each of the 1,797 test digits, the program maps the pixels onto the input grid, runs the four encodings, and compares their classes with the labels, with ONNX Runtime's int8 model and with the float model. For the first 256 digits it compares the int8 and 16x8 logits with the same weights run with float activations.

## Run it

```bash
cargo run --release --example onnx_digits_int8 -- output
```

It writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| `onnx_digits_int8.csv` | Per digit: label, the int8, int4 and 16x8 classes, ONNX Runtime's and the float model's, the palettized model's, and the 64 pixels |
| `onnx_digits_int8_logits.csv` | The int8 and 16x8 logits in real units beside the float-activation reference, first 256 digits |
| `onnx_digits_int8_plan.csv` | The arena plan: each buffer's offset, size, live layers and outputs |
| `onnx_digits_int8_summary.csv` | Accuracies, agreement, arena, weight and blob sizes, the blob model's agreement and the update's accuracy, logit errors |

## Output

![Arena plan, test confusion matrix, and the logit error of int8 and 16x8 activations]({{ site.baseurl }}/assets/plots/onnx_digits_int8.png)

The model bound from the blob gives the same logits as the int8 module on all 1,797 digits; the corrupted update is refused (bad payload CRC) and the intact one binds (model version 2, 97.11%). The int8 model reads 96.99% of the test digits correctly, as the float model and ONNX Runtime do, and gives ONNX Runtime's class on 1,795 of 1,797 digits; on the other two, ONNX Runtime's two highest logits are one step apart. The int4 model reads 97.05% with half the weight bytes; the palettized one reads 97.33%, with slightly fewer weight bytes and no retraining (the same class as the int8 model on 1,770 digits). With int16 activations the logits are 126 times closer to the float-activation ones (mean error 0.0013 against 0.16) for twice the arena, and the 16x8 model agrees with the float model on 1,795 digits (int8: 1,791).

On the boards (tinymind (C++)'s tier1 benchmark digits, [On-board results]({{ site.baseurl }}/benchmarks)), the int8 model takes 238,543 cycles on the Cortex-M4F and 726,830 on the Cortex-M0+, the palettized model 294,722 and 795,126, the 16x8 model 317,503 and 858,766; bound from its blob, 284,509 on the Cortex-M4F, and the bind itself 78,734.

## Test-time adaptation under sensor drift

The program also checks a sixth module, `onnx_digits_adapt_model.rs`: the int8 model written with the importer's `adapt=` option, its two convolutions, its depthwise layer and its pointwise layer adapted at test time (`QTtaAdapter`, every fourth output pixel sampled). Until it observes a frame it runs on the shipped parameters, and its logits equal `forward`'s on every test digit.

```bash
cargo run --release --example onnx_digits_int8 -- --drift output
```

With `--drift` it measures that model on the test digits read through a simulated sensor drift: each pixel intensity x in [0, 1] read as gain * x + offset, for gains from 1 to 0.4 and offsets from -0.10 to +0.30. The clean targets come from the first 256 training digits (`data/optdigits.tra`), which the test stream never sees, and the adapted model runs over 10 shuffled orders of the test set, with an EMA momentum of 1/32. It writes the same files the C++ example writes with `--drift`, byte for byte:

| File | Contents |
|---|---|
| `onnx_digits_int8_drift.csv` | Per drift: the shipped accuracy, the adapted one (mean, standard deviation and worst over the 10 orders) and the adapted one observing one frame in four (mean and deviation) |
| `onnx_digits_int8_drift_stream.csv` | Per digit of a stream whose drift grows (the gain falls from 1 to 0.4 and the offset from 0 to -0.10): the drift and whether the shipped model, the adapted one and the one observing a frame in four classified it correctly |

![Accuracy over the drift grid, shipped and adapted, and over a stream whose drift grows]({{ site.baseurl }}/assets/plots/onnx_digits_int8_drift.png)

Over the 20 drifts the shipped model averages 92.0% (worst 69.6%, at gain 0.4 and offset -0.10) and the adapted one 96.6% (worst 94.9%; the standard deviation over the orders is at most 0.25 points). On undrifted digits adapting costs nothing (97.0% shipped, 97.2% adapted), and observing one frame in four averages 96.5%. On the growing drift, the last 300 digits score 74.7% shipped and 95.7% adapted.

## Flagging wrong predictions on a camera stream

`--uncertainty` asks how well three uncertainty scores from `tinymind::int8::uncertainty` flag the frames the int8 model gets wrong. A simulated camera watches each test digit for six frames, each with its own pixel noise (every 0-16 count moves by up to 3); the stream has no drift, a fixed drift (gain 0.6, offset +0.10) or drift episodes of 50 digits, alternately clean and drawn from the drift grid above, over five noise seeds. The scores:

- **max-softmax**: the largest probability of an integer softmax over the logits, turned around (`max_prob_uncertainty`);
- **logit margin**: the gap between the two largest logits, turned around (`margin_uncertainty`);
- **temporal**: `QTemporalUncertainty`, which compares each frame with the frames 1, 2 and 4 back (how much the probabilities disagree, how far the 256 values of the layer before the classifier have drifted, how often the class flipped), adds the logit margin, and maps the four through a logistic combiner with Q12 integer weights.

The combiner's weights come from the training digits: `--uncertainty-train` writes every frame of a drift-episode stream of them, and `tools/uncertainty/example_digits.py` recomputes each frame's four features with the fitter's integer mirror (equal to the tracker's on all 22,938 frames), fits the logistic map and writes `onnx_digits_uncertainty_combiner.rs`: the same weights tinymind (C++)'s fitter writes for its example. A threshold set on clean training frames (a score histogram's conformal threshold for alpha 0.1) then decides when to abstain.

```bash
cargo run --release --example onnx_digits_int8 -- --uncertainty output
```

It writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| `onnx_digits_int8_uncertainty.csv` | Per drift and score: the accuracy, the AUROC for a wrong frame (mean and deviation over the seeds), the accuracy kept when abstaining on the least certain 10% and 20%, and how often the threshold abstains, with the accuracy of what it accepts |
| `onnx_digits_int8_uncertainty_curve.csv` | Under drift episodes, one seed: accuracy on the frames kept against the fraction abstained on |
| `onnx_digits_int8_uncertainty_train.csv` | (`--uncertainty-train`) Per training frame: whether it was wrong, the margin, the softmax, the features and the tracker's four scores |

![AUROC of the three scores under three drift conditions, and accuracy against the fraction of frames abstained on]({{ site.baseurl }}/assets/plots/onnx_digits_int8_uncertainty.png)

The temporal score separates wrong frames best in every condition: AUROC 0.950 without drift (logit margin 0.939, max-softmax 0.891), 0.929 under the fixed drift and 0.924 under drift episodes. The int8 softmax saturates near a probability of 1, which is why the max-softmax score trails the margin. Abstaining on the least certain 10% of frames under drift episodes raises the accuracy from 92.0% to 96.4% with the temporal score (95.9% with either single-frame score).

The figures are drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/onnx_digits_int8.rs)
