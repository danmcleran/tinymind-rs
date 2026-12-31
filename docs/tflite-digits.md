---
title: Digits from TensorFlow Lite
layout: default
parent: Run a trained model
nav_order: 30.02
---

# Digits from TensorFlow Lite: TFLite Micro's outputs, bit for bit

The `tflite_digits_int8` example is a port of tinymind (C++)'s [TFLite digits example](https://danmcleran.github.io/tinymind/examples/tflite_digits_int8.html): a small residual CNN trained in Keras on the UCI optical digits (8x8 bitmaps), converted to an int8 TensorFlow Lite model by TFLiteConverter, and run from generated code with no float and no allocation. Every output equals the one TensorFlow Lite for Microcontrollers (TFLite Micro) computes for the same digit.

## How it works

- The network: Conv 3x3 (8 filters) + ReLU, a residual block (depthwise Conv 3x3 + ReLU6, pointwise Conv 1x1, added back to its input), MaxPool 2x2, Conv 3x3 (16) + ReLU, global average pooling (which the converter writes as a MEAN), a dense layer to 10 logits, and a softmax.
- The model is the `.tflite` file tinymind (C++)'s example commits. `tools/import_tflite/example_digits.py` turns it into a Rust module with the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model), a port of tinymind (C++)'s, which reads the flatbuffer with numpy alone (no TensorFlow) and derives every constant the way TFLite Micro's kernels derive it: requantizer multipliers, the fused ReLU and ReLU6 clamps, MEAN's multiplier with 1/area folded in.
- The module runs in one activation arena that the caller passes to `forward`. tinymind (C++)'s planner places each layer's output in it: the residual addition writes its sum over the first convolution's output, so the nine layers fit in 1,536 bytes, against 2,460 for a buffer per output. The weights take 1,520 bytes. The arena form of the importer needs Rust 1.88.
- For each of the 1,797 test digits, the program maps the pixels onto the input grid, runs the model, and compares all 10 outputs with TFLite Micro's (from the C++ example's `reference.hpp`) and its class with the label and with the float Keras model's class.

## Run it

```bash
cargo run --release --example tflite_digits_int8 -- output
```

It writes the same files the C++ example writes, byte for byte, and exits with status 1 if any output differs from TFLite Micro's:

| File | Contents |
|---|---|
| `tflite_digits_int8.csv` | Per digit: label, the class this model, TFLite Micro and Keras give, whether all 10 outputs equal TFLite Micro's, the confidence, and the 64 pixels |
| `tflite_digits_int8_plan.csv` | The arena plan: each buffer's offset, size, live layers and outputs |
| `tflite_digits_int8_summary.csv` | Accuracies, agreement with TFLite Micro and Keras, arena and weight sizes |

## Output

![Arena plan and test confusion matrix of the model generated from the .tflite file]({{ site.baseurl }}/assets/plots/tflite_digits_int8.png)

All 17,970 outputs equal TFLite Micro's (TFLite Micro [built with double rounding]({{ site.baseurl }}/import#which-tflite-micro-build)). The model reads 96.10% of the test digits correctly, as TFLite Micro and the float Keras model do, and gives the Keras model's class on 1,788 of 1,797 digits.

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/tflite_digits_int8.rs)
