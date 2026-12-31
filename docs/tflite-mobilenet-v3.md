---
title: MobileNetV3 from TensorFlow Lite
layout: default
parent: Run a trained model
nav_order: 30.03
---

# MobileNetV3 from TensorFlow Lite: 30 layers, TFLite Micro's outputs, bit for bit

The `tflite_mobilenet_v3_int8` example is a port of tinymind (C++)'s [TFLite MobileNetV3 example](https://danmcleran.github.io/tinymind/examples/tflite_mobilenet_v3_int8.html): a scaled-down MobileNetV3 trained in Keras on the UCI optical digits (8x8 bitmaps), converted to an int8 TensorFlow Lite model by TFLiteConverter, and run from generated code with no float and no allocation. Every output equals the one TensorFlow Lite for Microcontrollers (TFLite Micro) computes for the same digit.

## How it works

- The network keeps MobileNetV3's building blocks at the size of an 8x8 digit: a 3x3 stem with hard-swish; a stride-2 depthwise block with a squeeze-excite gate; an expansion block; a block with hard-swish, a 5x5 depthwise convolution, a second squeeze-excite gate and a residual add; then a 1x1 head, global average pooling, two dense layers and a softmax. Every convolution uses SAME padding.
- A squeeze-excite gate averages the map over its pixels, runs two 1x1 convolutions and a hard-sigmoid, and multiplies the map, channel by channel, by the result.
- The importer turns Keras' operations into this crate's layers, as the table below shows.
- The model is the `.tflite` file tinymind (C++)'s example commits. `tools/import_tflite/example_mobilenet_v3.py` turns its 30 operators into a Rust module with the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model), a port of tinymind (C++)'s.
- The 30 layers share one 2,688-byte activation arena, planned by tinymind (C++)'s planner, against 15,380 bytes with a buffer per output; 2,688 bytes is the minimum, the bytes live while the busiest layer runs. The weights take 21,738 bytes. The arena form of the importer needs Rust 1.88.
- For each of the 1,797 test digits, the program runs the model through `forward_with_hook`, compares all 10 outputs with TFLite Micro's (from the C++ example's `reference.hpp`), and its class with the label and with the float Keras model's class. The hook adds each squeeze-excite gate's output, dequantized, to that digit's sums.

| In the network | In the `.tflite` file | In the Rust module |
|---|---|---|
| hard-sigmoid | a convolution with a fused ReLU6, then a multiplication by the constant 1/6 | the convolution and a constant `QMulBroadcast` |
| squeeze-excite gate | the `[H, W, C]` map times the `[1, 1, C]` gate | a broadcast `QMulBroadcast` |
| hard-swish | HARD_SWISH | a 256-entry table of TFLite Micro's integer kernel |
| the three global poolings | MEAN | TFLite Micro's integer mean |

## Run it

```bash
cargo run --release --example tflite_mobilenet_v3_int8 -- output
```

It writes the same files the C++ example writes, byte for byte, and exits with status 1 if any output differs from TFLite Micro's:

| File | Contents |
|---|---|
| `tflite_mobilenet_v3_int8.csv` | Per digit: label, the class this model, TFLite Micro and Keras give, whether all 10 outputs equal TFLite Micro's, and the confidence |
| `tflite_mobilenet_v3_int8_gates.csv` | Each squeeze-excite gate's mean value per actual digit and channel |
| `tflite_mobilenet_v3_int8_summary.csv` | Accuracies, agreement with TFLite Micro and Keras, layer count, arena and weight sizes |

## Output

![Test confusion matrix and the two squeeze-excite gates per digit]({{ site.baseurl }}/assets/plots/tflite_mobilenet_v3_int8.png)

All 17,970 outputs equal TFLite Micro's (TFLite Micro [built with double rounding]({{ site.baseurl }}/import#which-tflite-micro-build)). The model reads 98.39% of the test digits correctly, as TFLite Micro does (the float Keras model: 98.27%), and gives the Keras model's class on 1,795 of 1,797 digits.

On the right are the two squeeze-excite gates: for each digit, the mean value each channel's gate takes (0 shuts the channel, 1 passes it), minus that channel's mean over all digits. The first gate, after the stride-2 depthwise layer, barely depends on the digit: its per-digit means stay between 0.41 and 0.56. The second, after the 5x5 depthwise layer, does: its means run from 0.22 to 0.81, and single channels open or close by up to 0.25 for one digit.

On the NUCLEO-F411RE the model takes 1,239,478 cycles per digit (12.4 ms at 100 MHz), 2% more than tinymind (C++)'s scalar build at `-O3` (1,213,197); see [On-board results]({{ site.baseurl }}/benchmarks). At 21,738 weight bytes and more code than that, it does not fit the 32 KB of flash of the Cortex-M0+ board, as tinymind (C++)'s build does not.

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/tflite_mobilenet_v3_int8.rs)
