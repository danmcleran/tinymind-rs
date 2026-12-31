---
title: Training int8 on the device
layout: default
parent: Watch a sensor, adapt on the device
nav_order: 20.06
---

# Training the int8 digits model on the device

The `int8_on_device_training` example is a port of tinymind (C++)'s [on-device training example](https://danmcleran.github.io/tinymind/examples/int8_on_device_training.html): the int8 digits CNN of [Digits from ONNX]({{ site.baseurl }}/onnx-digits) meets a new sensor, and the device adapts it from a few labelled digits, with no float on the target if it chooses.

## How it works

- The model is the int8 one from tinymind (C++)'s ONNX digits example. `tools/import_onnx/example_training.py` generates it once per adaptation method with the importer's `trainable=` option, as the C++ example's `generate.py` does with tinymind (C++)'s code generator: the trained biases and weights move into a `Trainable` in RAM that `forward` reads, and a generated `backward` takes one SGD step on them from the logits' deltas, through `tinymind::int8::train`. Every method is generated twice: with `f32` deltas, and with Q12.20 ones (`QValueRoundUp<i32, 20>`, no floating point at all).
- The new sensor blurs each digit, lifts its black level to 15% of full scale and cuts its gain to 70% (scenario "photometric"); in scenario "moved" it also moves the digit one pixel down and right. The shipped model scores 0.9699 on the original test digits, 0.7379 on the photometric ones and 0.1981 on the moved ones.
- Six methods adapt different parts of the model, the residual trunk frozen in the first five:

| Method | What it trains | Trained bytes | Delta scratch (f32) | Arena |
|---|---|---:|---:|---:|
| `head` | the dense layer's weights and biases | 2,600 | 40 B | 1,024 B |
| `bias` | the depthwise, pointwise and dense biases | 136 | 1,536 B | 1,024 B |
| `bias_head` | those biases and the dense weights | 2,696 | 1,536 B | 1,024 B |
| `sparse` | the depthwise and pointwise biases, 4 of 16 pointwise channels, and the dense layer | 2,824 | 1,536 B | 1,024 B |
| `last_two` | every pointwise and dense weight and bias | 2,792 | 1,064 B | 1,024 B |
| `all_bias_head` | every layer's biases, through the residual block, and the dense weights | 2,760 | 6,144 B | 2,048 B |

- For each scenario, method and number of labelled shots per class (1, 2, 5 and 10), the learning rate is chosen from a grid on a validation split of the training set (the rate whose worst of 10 draws of shots scores best); then the method adapts on shots drawn with seeds 1 to 10, 20 epochs of SGD at batch 1 on softmax cross-entropy, and the adapted model is scored on the whole shifted test set and on the original one. The Q12.20 model adapts on the same shots at the rate chosen for `f32`.

## Run it

```bash
cargo run --release --example int8_on_device_training -- output
```

It runs about five million forward passes (about two minutes in release) and writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| `int8_on_device_training.csv` | Every run: scenario, method, shots, seed, rate, and the accuracies on the shifted and original test sets with `f32` and with Q12.20 deltas |
| `int8_on_device_training_summary.csv` | Their means and standard deviations per scenario, method and number of shots, with the unadapted model as method `none` |
| `int8_on_device_training_memory.csv` | Each method's trained bytes, delta scratch (`f32` and Q12.20) and arena |

## Output

![Accuracy on the shifted and original test sets against labelled shots per class, for every method and both scenarios]({{ site.baseurl }}/assets/plots/int8_on_device_training.png)

- **Photometric shift**: every method lifts the shifted accuracy from 0.74 to 0.85 to 0.89 with one shot per class and to 0.90 or more with ten, and at ten shots the original digits stay at 0.93 to 0.95 (from 0.97; the biases-only update keeps the most).
- **Moved by one pixel**: at ten shots the methods that train more than the head recover 0.72 to 0.79 of the shifted digits (from 0.20; the head alone 0.67), at the cost of the original ones, which drop to 0.42 to 0.67: those layers relearn where the strokes are. Biases alone cannot move features and stay near 0.52, but keep the original digits at 0.82.
- **Q12.20 deltas** track `f32` closely: at ten shots the means differ by at most 0.011 on the shifted digits in every case.

## How it is checked

`scripts/compare-with-cpp.sh` builds tinymind (C++)'s example, runs the whole experiment on both sides, and requires every output file to be byte-identical; it also regenerates the twelve modules and compares them. The C++ example's models come from tinymind (C++)'s code generator and the Rust ones from this repository's importer, so the comparison covers both generators' plans and `backward` code as well as `tinymind::int8::train`. In `cargo test`, `tests/on_device_training_golden.rs` checks the memory table, the shipped model's accuracies and six runs (one per method, both scenarios, every number of shots, `f32` and Q12.20) against the C++ output.
