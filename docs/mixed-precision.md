---
title: Mixed precision (int8 + Q8.8)
layout: default
parent: Build with the int8 layers
nav_order: 40.02
---

# Mixed precision: int8 layers around a Q8.8 layer

The `mixed_precision_mlp_int8_qformat` example is a port of tinymind (C++)'s [mixed-precision example](https://danmcleran.github.io/tinymind/examples/mixed_precision_mlp_int8_qformat.html): a small MLP whose outer layers run on the int8 affine grid, as a TFLite-style quantized model does, and whose middle layer runs in Q8.8, the fixed-point format of tinymind (C++)'s own networks. Integer bridges carry the activations across, so inference has no floating point.

## How it works

- **Two number systems.** An int8 tensor stands for `scale * (q - zero_point)`, with a scale fitted to each tensor; a Q8.8 value is a 16-bit word with 8 fractional bits, the same for every tensor. Some layers suit one, some the other: a hand-tuned Q-format layer, for instance, inside a model quantized to int8 for the rest.
- **Integer bridges.** `int8::bridge::affine_to_qvalue_int` takes an int8 value into a Q format: `q - zero_point` times `scale * 2^8` as a Q0.31 multiplier and shift, saturated to the format. `qvalue_to_affine_int` goes back: the raw word times `1 / (scale * 2^8)`, plus the zero point, clamped to the int8 range. Both work for any Q format of the crate (`QValue`, `QValueRoundUp`, `Saturating`).
- **Host-side parameters.** `calibration::build_affine_to_qvalue_int_params` and `build_qvalue_to_affine_int_params` (feature `std`) turn a grid's scale and zero point into the multiplier and shift. The bridge module also converts through `f32` (`affine_to_qvalue`, `qvalue_to_affine`), for cores with a floating-point unit.

## The example

Six inputs go through an int8 dense layer to 8 units with ReLU, the bridge into Q8.8, a Q8.8 dense layer of 8 units (products summed in 32 bits, rounded back to Q8.8), the bridge back to int8, and an int8 dense classifier with 4 outputs. The int8 grids come from a float run over 32 calibration inputs; the weights are fixed sine patterns. Four inputs then run through the mixed-precision model and its logits are compared with the float model's.

```bash
cargo run --release --features std --example mixed_precision_mlp_int8_qformat -- output   # also writes output/mixed_precision_mlp_int8_qformat.csv
```

![The first input's logits, float against int8, and the error per logit]({{ site.baseurl }}/assets/plots/mixed_precision_mlp_int8_qformat.png)

The largest error over the four inputs is 0.00503, against a logits range of 1.26205.

## How it is checked

- The example's three outputs (the report, the CSV of the first input's logits and the golden dump of every int8 logit) are byte-identical to the C++ example's.
- A C++ program on tinymind (C++)'s bridges and batch normalization (`scripts/cpp/bridge_sweep.cpp`) runs every bridge of `qbridge.hpp` in six Q formats (Q8.8, Q16.16, Q1.15, Q24.8, Q8.8 rounding up, saturating Q16.16): the integer bridges with built and random parameters over all 256 int8 values and 2,000 raw words, the float bridges over edges and random reals, and affine quantization with half the values exactly between two steps. It also runs 28 random `QBatchNorm2D` and `QBatchNorm1D` layers and both batch-norm builders. The Rust functions give the same values.
- Kani proves that neither integer bridge panics for any parameters and input, that the int8 output stays in its range, and that the clamp into a 16-bit format saturates instead of wrapping. The Cortex-M panic gate links every bridge in four formats.

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/mixed_precision_mlp_int8_qformat.rs)
