---
title: From a trained network to int8
layout: default
nav_order: 3
---

# From a trained network to int8

The `float_to_int8` example goes all the way with this crate alone: it trains a network in `f32`, turns it into an int8 network whose weights take a quarter of the memory, checks that nothing was lost, and writes the result as a Rust module for a microcontroller. If your model comes from PyTorch, ONNX or TensorFlow Lite, an [importer]({{ site.baseurl }}/import) does these steps for you.

```bash
git clone --branch v0.9.1 https://github.com/danmcleran/tinymind-rs
cd tinymind-rs
cargo run --release --features std --example float_to_int8 -- output
```

The task is to read handwritten digits from 8x8 images. The [source](https://github.com/danmcleran/tinymind-rs/blob/master/examples/float_to_int8.rs) is one file, with a function for each step.

**Which version.** The code on this page needs version 0.10.0, which is not released yet, and the `std` feature on the host: `tinymind = { version = "0.10.0", features = ["std"] }`. The module that comes out needs the same version on the device: leave `features` out there. For version 0.9, follow [the page as it was then](https://github.com/danmcleran/tinymind-rs/blob/v0.9.1/docs/float-to-int8.md).

## 1. Train

A `NeuralNetwork` with 64 inputs, 32 ReLU neurons and 10 linear outputs sees 80,000 training images, drawn at random from 3,823. The target is 1 for the digit in the image and 0 for the others. It trains in `f32`, the usual choice on a desktop. A network in another value type works too, once its weights are converted: `weights.map(|row| row.map(|w| w.to_f64() as f32))`.

## 2. Turn it into int8

An int8 tensor stores a real value `x` as `x / scale + zero_point`, rounded. Two things are needed for that:

**The range of every tensor.** Run the trained network on typical inputs, here the training images, and let a `RangeObserver` for the input, for the hidden layer and for the output see every value. `affine_params_asymmetric` turns each range into a `Quantization`, a scale with its zero point:

```rust
let (mut input, mut hidden, mut output) = (
    RangeObserver::new(),
    RangeObserver::new(),
    RangeObserver::new(),
);
for image in images {
    network.feed_forward(&image.pixels);
    input.observe_all(&image.pixels);
    hidden.observe_all(&network.layers().0.outputs());
    output.observe_all(&network.layers().1.outputs());
}
let grid = |r: &RangeObserver| affine_params_asymmetric(r.min_value, r.max_value, -128..=127);
let (input, hidden, output) = (grid(&input)?, grid(&hidden)?, grid(&output)?);
```

A range that is too narrow cuts large values off, and one that is too wide wastes precision, so the inputs must look like those the device will see.

**The weights and biases.** `build_dense` takes a layer's weights as the network returns them, with the scales of its input and output, and gives the int8 weights, the biases and the constants that rescale each output:

```rust
let (first, second) = network.layers();
let (weights, biases) = (first.weights(), first.bias_weights());
// A ReLU gives nothing below zero, which is the zero point of its grid.
let hidden_layer = build_dense(&weights, &biases, input, hidden, hidden.zero_point..=127)?;
let (weights, biases) = (second.weights(), second.bias_weights());
let output_layer = build_dense(&weights, &biases, hidden, output, -128..=127)?;
```

The range at the end limits the output. For a ReLU it starts at the output's zero point: nothing below zero gets through. A linear layer has `-128..=127`. 
**A tanh or sigmoid layer** becomes two steps:

1. A linear layer that gives the sums, built as above. The range to observe is that of the sums, which `Dense::pre_activations` returns.
2. A table with the activation of each of the 256 possible sums, from `build_tanh_lut` or `build_sigmoid_lut`. On the device, `apply_lut` looks each sum up.

The API reference has [an example of such a table]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_tanh_lut.html).

Both are in [`int8::calibration`]({{ site.baseurl }}/api/tinymind/int8/calibration/), which needs the `std` feature, so this step runs on the host. The device needs only the results.

## 3. Compare

On the 1,797 test images, which neither the training nor the ranges have used:

| Network | Correct | Weights |
|---|---:|---:|
| `f32` | 95.94% | 9,472 bytes |
| int8 | 95.88% | 2,368 bytes |

Both networks read the same digit in 99.94% of the images: all but one. If the int8 network is much worse than the float one, look at the ranges first.

## 4. Run it on a board

The example writes `output/model.rs`, which holds the network as constants and a function `forward`. It uses integers only, and works in a `no_std` project with this crate and no feature. `DenseParams::rust_source` writes each layer.

The [starter project]({{ site.baseurl }}/starter) for ST's NUCLEO-F411RE has a [program for this network](https://github.com/danmcleran/tinymind-rs/tree/master/starter/nucleo-f411re/examples/float_to_int8), which reads ten digits every two seconds:

```bash
cd starter/nucleo-f411re
cargo run --release --example float_to_int8
```

For your own network, replace its `model.rs` and fill `model::Input` from your data. The input must go through the same scale as in training, and `INPUT_SCALE` and `INPUT_ZERO_POINT` in the module say which:

```rust
let brightness = f32::from(pixel) / 16.0;
let x = brightness / model::INPUT_SCALE + f32::from(model::INPUT_ZERO_POINT);
// Rounded to nearest; `as` cuts the fraction off and stays within i8.
(x + if x < 0.0 { -0.5 } else { 0.5 }) as i8
```

The board prints this, with the same results as the host:

```text
digit  predicted  output  time
    0          0    108%  115 us
    1          1     97%  115 us
    2          2     53%  115 us
    3          3     81%  115 us
    4          4    105%  115 us
    5          9     41%  115 us
    6          6     88%  115 us
    7          7     87%  115 us
    8          8    115%  115 us
    9          9     94%  115 us
9 of 10 read correctly
```

The whole firmware takes 19 KB of flash. The first 5 in the test set looks like a 9 to the `f32` network as well.

## How it is checked

This example has no tinymind (C++) counterpart, so its goldens are its own output: `tests/float_to_int8_golden.rs` runs it, compares the report, the CSV file and the module with the committed ones, then runs the module on all test images. The int8 layer itself is one of those [compared with tinymind (C++)]({{ site.baseurl }}/equivalence). The unit tests of `build_dense` compare its layers with exact arithmetic. CI builds the board's program on every pull request; its output above is from one run by hand.
