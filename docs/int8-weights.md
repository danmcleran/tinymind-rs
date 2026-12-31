---
title: Compact weights and 16x8
layout: default
parent: Int8 inference
nav_order: 50.02
---

# Compact weights and 16x8

An int8 model can store its weights in fewer bits, keep its activations in 16 bits, or read its weights from a file at run time. The [ONNX importer]({{ site.baseurl }}/import#importing-an-onnx-model) writes each of these forms from the same int8 model.

## Which one to choose

| Your problem | Use |
|---|---|
| Too little flash, and you can retrain the model | [Int4 weights](#int4-weights) |
| Too little flash, and you cannot retrain | [Palettized weights](#palettized-weights) |
| int8 activations are too coarse | [16x8](#int16-activations-16x8) |
| New weights must reach devices without new code | [Weight blobs](#weight-blobs) |

This is one small network, a CNN that reads handwritten digits, in each form:

| Form | Weights | Activation memory | Accuracy | Cycles, Cortex-M4F | Cycles, Cortex-M0+ |
|---|---:|---:|---:|---:|---:|
| int8 | 3,408 bytes | 1,024 bytes | 96.99% | 238,543 | 726,830 |
| int4, retrained for it | 1,704 bytes | 1,024 bytes | 97.05% | 263,662 | 749,240 |
| Palettized, 3 bits | 1,678 bytes | 1,024 bytes | 97.33% | 294,722 | 795,126 |
| 16x8 | 3,408 bytes | 2,048 bytes | 96.88% | 309,951 | 851,536 |

The [digits example]({{ site.baseurl }}/onnx-digits) has the details, and [On-board results]({{ site.baseurl }}/benchmarks#digits-model-from-onnx-mobilenetv3-from-tflite) the timings.

## Int4 weights

[`QDenseInt4`]({{ site.baseurl }}/api/tinymind/int8/struct.QDenseInt4.html), [`QConv2DInt4`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2DInt4.html) and [`QDepthwiseConv2DInt4`]({{ site.baseurl }}/api/tinymind/int8/struct.QDepthwiseConv2DInt4.html) hold two weights in each byte, in the order that TensorFlow Lite and ONNX use. They take half the flash of int8 weights, and each output channel has its own requantizer.

- **Results** are exactly those of the int8 layer with the same weight values. Precision is lost earlier, when the weights are rounded to 16 levels, so train the model with that rounding if you can.
- **On the host**, [`quantize_int4_per_channel`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.quantize_int4_per_channel.html) quantizes float weights and [`pack_int4`]({{ site.baseurl }}/api/tinymind/int8/fn.pack_int4.html) packs them.
- **Stack.** A convolution of up to 1,024 weights unpacks them onto the stack and runs the int8 code. A larger one, and every dense layer, reads the packed bytes.
- **Size.** The packed length is a parameter of the type. A wrong one does not compile. Neither does a dense layer with 2<sup>20</sup> inputs or more.

## Palettized weights

[`QDensePalettized`]({{ site.baseurl }}/api/tinymind/int8/struct.QDensePalettized.html), [`QConv2DPalettized`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2DPalettized.html) and [`QDepthwiseConv2DPalettized`]({{ site.baseurl }}/api/tinymind/int8/struct.QDepthwiseConv2DPalettized.html) store each weight as an index of 1 to 7 bits into a table of int8 values. There is one table per output channel or one for the whole layer. This is the layout of TensorFlow Lite Micro's weight compression.

- **Results** are exactly those of the int8 layer with the values from the table.
- **Flash.** 3-bit indices take 3/8 of the flash of int8 weights, plus the tables.
- **Precision.** The table can hold any int8 values, where int4 weights are evenly spaced. The importer picks them by clustering the weights of a finished model.
- **On the host**, [`pack_palette_indices`]({{ site.baseurl }}/api/tinymind/int8/fn.pack_palette_indices.html) packs the indices.
- **Stack.** A convolution of up to 1,024 weights decodes them onto the stack. A dense layer decodes one row at a time, if the row has at most 1,024 weights. Anything larger reads each weight where it is used.

The TensorFlow Lite importer also reads models that TensorFlow Lite Micro's compression tool has written.

## Int16 activations (16x8)

The module [`int16x8`]({{ site.baseurl }}/api/tinymind/int16x8/) keeps the activations in 16 bits and the weights in int8, as TensorFlow Lite's 16x8 mode does. Activations take twice the memory. In the digits network above, the logits were 126 times closer to those computed with float activations.

| For | Use |
|---|---|
| Dense layers and convolutions | [`QDense`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QDense.html), [`QDensePerChannel`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QDensePerChannel.html), [`QConv2D`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QConv2D.html), [`QConv2DPerChannel`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QConv2DPerChannel.html), [`QDepthwiseConv2D`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QDepthwiseConv2D.html) |
| Pooling | [`QMaxPool2D`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QMaxPool2D.html), [`QAvgPool2D`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QAvgPool2D.html), [`QGlobalAvgPool2D`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QGlobalAvgPool2D.html) |
| Addition | [`QAdd`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QAdd.html) |
| Sigmoid and tanh | [`sigmoid_int16`]({{ site.baseurl }}/api/tinymind/int16x8/fn.sigmoid_int16.html), [`tanh_int16`]({{ site.baseurl }}/api/tinymind/int16x8/fn.tanh_int16.html), or a table with [`apply_lut`]({{ site.baseurl }}/api/tinymind/int16x8/fn.apply_lut.html) |
| Softmax | [`QSoftmax`]({{ site.baseurl }}/api/tinymind/int16x8/struct.QSoftmax.html) |
| Parameters, on the host | [`calibration`]({{ site.baseurl }}/api/tinymind/int16x8/calibration/) |

- **From int8 to 16x8.** The layers have the names and shapes of the int8 ones, so you change the activation type, the bias type and the requantizers. The weights stay as they are. A pointwise convolution is a 1x1 convolution here.
- **Biases** are `i64`. For a model file with `i32` biases, the module [`acc32`]({{ site.baseurl }}/api/tinymind/int16x8/acc32/) has the same weight layers with 32-bit sums.
- **Sigmoid, tanh and softmax.** TensorFlow Lite and TensorFlow Lite Micro compute them in slightly different ways, and both are here. For sigmoid and tanh, [`apply_lut`]({{ site.baseurl }}/api/tinymind/int16x8/fn.apply_lut.html) is TensorFlow Lite's way and the two functions are TensorFlow Lite Micro's. For the softmax, `forward` and `forward_micro` are the two.
- **Zero points.** TensorFlow Lite requires 0 for int16 tensors. These layers accept any.

## Weight blobs

A weight blob is one file with all trained values of a model. You flash the code once and replace the weights later, for example over the air. The ONNX and TensorFlow Lite importers write such a model with the option `weights_blob`.

At startup, the generated `bind_weights(&blob)` checks the blob and fills the model's `Params`. The int8 weights stay in the blob, so they can stay in flash. The other values are decoded into RAM.

- **What is checked.** The checksums must be right, the layout must be that of the code, and every decoded value must be in its valid range. Otherwise `bind_weights` returns a [`WeightBlobError`]({{ site.baseurl }}/api/tinymind/int8/weight_blob/enum.WeightBlobError.html).
- **What is not checked.** The checksum finds corruption, not tampering. If the blob comes over a channel you do not trust, authenticate it first.
- **Cost.** Weights that are only known at run time make the model slower. The digits network took 284,509 cycles from its blob on a Cortex-M4F, against 238,543 as constants. The blob has 4,316 bytes, and `Params` takes 892 bytes of RAM.
- **Compatibility.** The format is the same as tinymind (C++)'s, so either project's code reads the other's blobs.

The module [`weight_blob`]({{ site.baseurl }}/api/tinymind/int8/weight_blob/) describes the format and how to pass a blob that lies in flash.
