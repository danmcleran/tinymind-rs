---
title: Int8 inference
layout: default
nav_order: 50
has_children: true
has_toc: false
---

# Int8 inference

An int8 network stores each weight and each activation in one byte and computes with integers only, so it needs no floating-point unit and no heap. The crate uses the number format of TensorFlow Lite and Arm's CMSIS-NN.

## Where to start

| You want to | Go to |
|---|---|
| Run a model from PyTorch, ONNX or TensorFlow Lite | [Import a model]({{ site.baseurl }}/import): the importer writes the whole network |
| Convert a network that you trained with this crate | [From a trained network to int8]({{ site.baseurl }}/float-to-int8) |
| Put a network together by hand | [Build a network by hand](#build-a-network-by-hand), below |
| Find a layer, or the layer for a TensorFlow Lite operator | [Int8 network layers]({{ site.baseurl }}/int8-network-layers) |
| Store the weights in less flash, or compute more precisely | [Compact weights and 16x8]({{ site.baseurl }}/int8-weights) |
| Turn a sensor or audio signal into inputs | [Before the model]({{ site.baseurl }}/int8-signals#features-from-a-signal) |
| Turn the outputs into objects, alarms or decisions | [After the model]({{ site.baseurl }}/int8-signals#finding-objects) |
| Adapt an int8 model on the device | [Learning on the device]({{ site.baseurl }}/int8-signals#learning-on-the-device) |

The [`int8` API reference]({{ site.baseurl }}/api/tinymind/int8/) documents every type and function, most with an example.

## How numbers are stored

An int8 value `q` stands for the real value `scale * (q - zero_point)`.

| Tensor | Type | Zero point | Scale |
|---|---|---|---|
| Activations | `i8` | any | one per tensor |
| Weights | `i8` | 0 | one per layer or one per output channel |
| Biases and sums | `i32` | 0 | input scale times weight scale |

A layer adds up its products in 32 bits. A [`Requantizer`]({{ site.baseurl }}/api/tinymind/int8/struct.Requantizer.html) then brings each sum to the grid of the output: it multiplies by a constant, shifts, adds the output's zero point and saturates. A layer whose name ends in `PerChannel` has one requantizer for each output channel, as TensorFlow Lite quantizes convolutions.

## Build a network by hand

Everything that involves real numbers happens once, on the host. The functions for it are in [`calibration`]({{ site.baseurl }}/api/tinymind/int8/calibration/) and need the `std` feature. The device needs only the integers that come out, and no feature.

1. **Find the scales.** Run the float network on typical inputs and let a [`RangeObserver`]({{ site.baseurl }}/api/tinymind/int8/calibration/struct.RangeObserver.html) see each tensor. [`affine_params_asymmetric`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.affine_params_asymmetric.html) or [`affine_params_symmetric`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.affine_params_symmetric.html) turns a range into a [`Quantization`]({{ site.baseurl }}/api/tinymind/int8/struct.Quantization.html), which holds a scale and its zero point.
2. **Quantize the weights and biases.** [`build_dense`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_dense.html) does this for a dense layer. For a convolution, use [`per_channel_symmetric_scales`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.per_channel_symmetric_scales.html) and [`quantize`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.quantize.html). A bias becomes `round(bias / (input_scale * weight_scale))`.
3. **Build the requantizers** with [`build_requantizer`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_requantizer.html). Layers with other parameters have a function of their own, named in the [tables of layers]({{ site.baseurl }}/int8-network-layers).
4. **Write the integers into your firmware** as `const` or `static` items and call each layer's `forward`. Layers borrow their weights, so these can stay in flash.

A builder refuses a scale that is not finite and above zero, and an output range that starts above its end. The range functions refuse a NaN and an infinity, and `affine_params_asymmetric` also a range that ends before it starts, unless one end is 0. The [`CalibrationError`]({{ site.baseurl }}/api/tinymind/int8/calibration/struct.CalibrationError.html) names the argument.

One mistake gets through, because each scale is fine on its own. If the input scale times the weight scale is less than about 2<sup>-32</sup> of the output scale, the multiplier becomes 0 and the layer's output never changes.

The two [examples below](#example-a-pytorch-trained-xor-network) build networks this way. More are under [Build with the int8 layers]({{ site.baseurl }}/int8-layers).

## Speed and memory

- **Make layers `const` or `static`.** The compiler then builds the loops around the known weights. A layer filled in at run time gives the same results more slowly. On a Cortex-M4F, a convolution over one input channel took 2.1 times as long, and the other layers measured took 1% to 10% longer.
- **Set `target-cpu`** for your core, and measure your own model: [Settings for your own build]({{ site.baseurl }}/benchmarks#settings-for-your-own-build).
- **Share the activation buffers.** `forward` writes into an array that you own, so tensors that are not needed at the same time can use the same memory. The ONNX and TensorFlow Lite importers plan this for you.
- **Leave stack for convolutions.** A [`QConv2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2D.html) or [`QConv2DPerChannel`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2DPerChannel.html) over two or more input channels takes 2 &times; `KH` &times; (`W` + `KW`) &times; `C` bytes of stack, for a kernel of `KH` by `KW` over an input `W` wide with `C` channels.

On a Cortex-M4, M7 or M33, the compiler turns many pairs of products into `SMLAD` instructions. Two extra flags make it pair whole rows, which took 17% off the cycles of one model and added 17% to another. The [API reference]({{ site.baseurl }}/api/tinymind/int8/#convolution-and-pooling) has them.

[On-board results]({{ site.baseurl }}/benchmarks) has cycles for whole networks on three boards.

## Limits

No function panics, whatever its arguments. What cannot work is stopped in one of two ways.

**It does not compile:**

- an output array of the wrong size, a stride of 0, or a kernel larger than the padded input
- a sum that could overflow by its length alone: more than 65,793 products of a weight and an input, or 33,025 products of two inputs in a [`QBatchMatMul`]({{ site.baseurl }}/api/tinymind/int8/struct.QBatchMatMul.html)

**It saturates:**

- An output outside the int8 range becomes the nearest end of it.
- A bias, an offset or a rescaled value that takes a sum past the 32-bit range holds it at the end of that range. It does not wrap to the other sign.
- A requantizer with a right shift past 31 scales everything to 0.
- On the host, quantizing a value too large for its integer gives the nearest one that fits, and a NaN gives 0.

## Differences from TensorFlow Lite Micro

The layers that TensorFlow Lite also has give the results of TensorFlow Lite Micro's reference kernels, with these exceptions:

- **Rounding.** This crate rounds twice when it rescales, unless you set a compiler flag. Newer versions of TensorFlow Lite Micro round once by default: [Which TFLite Micro build]({{ site.baseurl }}/import#which-tflite-micro-build).
- **Overflow in SVDF.** With an int8 state whose zero point is not 0, TensorFlow Lite Micro can wrap a new history entry to the wrong sign. [`QSvdf`]({{ site.baseurl }}/api/tinymind/int8/struct.QSvdf.html) holds it at the end of the range. Ordinary models can reach this case.
- **Overflow of large sums.** TensorFlow Lite Micro wraps the sum over the history of an SVDF, and the sums of 16x8 layers with `i32` biases. Here they saturate. This takes extreme values.
- **Overflow in the LSTM.** [`QLstmSequence`]({{ site.baseurl }}/api/tinymind/int8/struct.QLstmSequence.html) also holds the sum of a gate, which needs a bias close to 2<sup>31</sup> to overflow.
- **The LSTM and GRU cells.** [`QLstmCell`]({{ site.baseurl }}/api/tinymind/int8/struct.QLstmCell.html) and [`QGruCell`]({{ site.baseurl }}/api/tinymind/int8/struct.QGruCell.html) use lookup tables. They are not TensorFlow Lite's LSTM, which is [`QLstmSequence`]({{ site.baseurl }}/api/tinymind/int8/struct.QLstmSequence.html).

The TensorFlow Lite importer warns about a model that can reach an overflow in an SVDF or in the sums of a 16x8 layer.

## Example: a PyTorch-trained XOR network

The `int8_xor` example runs a 2-4-1 network, trained in PyTorch and quantized to int8: a dense layer, a ReLU, a dense layer and a sigmoid table. It is a port of tinymind (C++)'s [PyTorch int8 XOR example](https://danmcleran.github.io/tinymind/examples/pytorch_quant_xor.html).

```bash
cargo run --release --features std --example int8_xor -- output
```

```
  in=(0.0000,0.0000)  q_input=(-128,-128)  q_logit=-128  prob=0.1211  pred=0  label=0
  in=(0.0000,1.0000)  q_input=(-128,127)  q_logit=127  prob=0.8828  pred=1  label=1
  in=(1.0000,0.0000)  q_input=(127,-128)  q_logit=127  prob=0.8828  pred=1  label=1
  in=(1.0000,1.0000)  q_input=(127,127)  q_logit=-126  prob=0.1250  pred=0  label=0
```

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/int8_xor.rs)

## Example: a keyword-spotting shaped CNN

The `kws_cortex_m_int8` example has the shape of a small keyword spotter, with random weights. It shows how a convolutional network is calibrated and put together, and reports each layer's size and time.

```
input [20 x 20 x 1] -> QConv2D 3x3, 8 filters    -> [18 x 18 x 8]
                    -> QMaxPool2D 2x2            -> [9 x 9 x 8]
                    -> QDepthwiseConv2D 3x3      -> [7 x 7 x 8]   (one requantizer per channel)
                    -> QPointwiseConv2D 8 -> 16  -> [7 x 7 x 16]
                    -> QGlobalAvgPool2D          -> [16]
                    -> QPointwiseConv2D 16 -> 10 -> 10 logits
```

```bash
cargo run --release --features std --example kws_cortex_m_int8
```

1. It runs the network in float over 32 random inputs and records the range of each layer's output.
2. It gives each layer the symmetric scale that covers its range, and builds the requantizers from the scales.
3. It runs the int8 network and compares its logits with the float ones for the same input:

```
Logits (int8 -> dequantized, float reference):
  class 0:  115 ->  0.001697   float  0.001709
  class 1:  -30 -> -0.000443   float -0.000460
  ...
  class 9:  -15 -> -0.000221   float -0.000214
max |int8 - float| = 0.000020 (0.6% of the float logits' range)
argmax (untrained weights): int8 0, float 0
```

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/kws_cortex_m_int8.rs)

## How it is checked

Every layer and every builder is compared bit for bit with tinymind (C++) on each pull request. [Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence) says how.

## Not available

- Closed-form and liquid-time-constant cells, and mixture of experts
- Conversion to and from fp16 and bf16, because stable Rust has no `f16`

[What is ported]({{ site.baseurl }}/ported) has the full list. Decision trees on int8 features have [their own page]({{ site.baseurl }}/trees).
