---
title: From a trained network to int8
layout: default
nav_order: 3
---

# From a trained network to int8

The `float_to_int8` example goes all the way with this crate alone: it trains a network in `f32`, turns it into an int8 network a quarter of the size, checks that nothing was lost, and writes the result as a Rust module for a microcontroller. If your model comes from PyTorch, ONNX or TensorFlow Lite, an [importer]({{ site.baseurl }}/int8#importing-a-pytorch-model) does these steps for you.

```bash
git clone https://github.com/danmcleran/tinymind-rs
cd tinymind-rs
cargo run --release --features std --example float_to_int8 -- output
```

The task is to read handwritten digits from 8x8 images. The [source](https://github.com/danmcleran/tinymind-rs/blob/master/examples/float_to_int8.rs) is one file, with a function for each step.

## 1. Train

A `NeuralNetwork` with 64 inputs, 32 ReLU neurons and 10 linear outputs sees 80,000 training images, drawn at random from 3,823. The target is 1 for the digit in the image and 0 for the others. Any value type works for this step; `f32` is the usual choice on a desktop.

## 2. Turn it into int8

An int8 tensor stores a real value `x` as `x / scale + zero_point`, rounded. Two things are needed for that:

- **The range of every tensor.** Run the trained network on typical inputs, here the training images, and let a `RangeObserver` for the input, for the hidden layer and for the output see every value. `affine_params_asymmetric` turns each range into a scale and a zero point. A range that is too narrow cuts large values off, and one that is too wide wastes precision, so the inputs must look like those the device will see.
- **The weights and biases.** `build_dense` takes a layer's weights as the network returns them, with the scales of its input and output, and gives the int8 weights, the biases and the constants that rescale each output. For a ReLU, pass the output's zero point as the lowest output: nothing below zero gets through.

Both are in [`int8::calibration`]({{ site.baseurl }}/api/tinymind/int8/calibration/), which needs the `std` feature, so this step runs on the host. The device needs only the results.

## 3. Compare

On the 1,797 test images, which neither the training nor the ranges have used:

| Network | Correct | Weights |
|---|---:|---:|
| `f32` | 95.94% | 9,472 bytes |
| int8 | 95.88% | 2,368 bytes |

Both networks read the same digit in 99.94% of the images: all but one. If the int8 network is much worse than the float one, look at the ranges first.

## 4. Run it on a board

The example writes `output/model.rs`, which holds the network as constants and a function `forward`. It uses integers only, and works in a `no_std` project with `tinymind = "0.8.0"` and no feature. To run it on ST's NUCLEO-F411RE, copy the [starter project]({{ site.baseurl }}/starter), replace its `src/model.rs` with this one and change `src/main.rs` in three places:

- This network's input is a flat `[i8; 64]`, so `input` becomes:

  ```rust
  fn input(pixels: &[u8; 64]) -> model::Input {
      pixels.map(|pixel| {
          let entry = samples::PIXEL_TO_INPUT.get(usize::from(pixel));
          entry.copied().unwrap_or(127)
      })
  }
  ```

- It needs no arena: delete `arena`, and call `model::forward(&image)`.
- Its outputs are not probabilities, and TensorFlow Lite Micro has not seen it. Print the largest output on its own scale, and count the digits it reads correctly instead of equal outputs:

  ```rust
  let steps = i16::from(value) - i16::from(model::OUTPUT_ZERO_POINT);
  let percent = (f32::from(steps) * model::OUTPUT_SCALE * 100.0) as i32;
  // ...
  correct += usize::from(class == usize::from(sample.label));
  ```

The board then prints this, with the same results as the host:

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

This example has no tinymind (C++) counterpart, so its goldens are its own output: `tests/float_to_int8_golden.rs` runs it, compares the report, the CSV file and the module with the committed ones, then runs the module on all test images. The int8 layer itself is one of those [compared with tinymind (C++)]({{ site.baseurl }}/equivalence). The unit tests of `build_dense` compare its layers with exact arithmetic. The board output above is from one run by hand.
