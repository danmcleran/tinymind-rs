---
title: Int8 network layers
layout: default
parent: Int8 inference
nav_order: 50.01
---

# Int8 network layers

This page lists the layers by task. The names link to the API reference, which has each layer's fields and an example. "Built with" names the function of [`calibration`]({{ site.baseurl }}/api/tinymind/int8/calibration/) that turns real scales into the layer's integers on the host. [Int8 inference]({{ site.baseurl }}/int8) explains the number format, the limits and how to put a network together.

- [Dense layers and convolutions](#dense-layers-and-convolutions)
- [Pooling](#pooling)
- [Activations and softmax](#activations-and-softmax)
- [Adding, multiplying and comparing tensors](#adding-multiplying-and-comparing-tensors)
- [Changing shape and layout](#changing-shape-and-layout)
- [Normalization](#normalization)
- [Recurrent layers](#recurrent-layers)
- [State-space layers](#state-space-layers)
- [Transformers](#transformers)
- [Part of the network in fixed point](#part-of-the-network-in-fixed-point)

Most layers have a `forward` that writes its result into an array you own. Layers that work through a sequence one step at a time have `step`, which updates a state that you keep. The FFTs, features and scores that surround a network are on [Before and after the model]({{ site.baseurl }}/int8-signals).

## Dense layers and convolutions

| Layer | What it does | TensorFlow Lite operator |
|---|---|---|
| [`QDense`]({{ site.baseurl }}/api/tinymind/int8/struct.QDense.html) | Fully connected, one requantizer | FULLY_CONNECTED |
| [`QDensePerChannel`]({{ site.baseurl }}/api/tinymind/int8/struct.QDensePerChannel.html) | Fully connected, one requantizer per output | FULLY_CONNECTED |
| [`QConv2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2D.html) | Convolution, one requantizer | |
| [`QConv2DPerChannel`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2DPerChannel.html) | Convolution, one requantizer per filter | CONV_2D |
| [`QDepthwiseConv2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QDepthwiseConv2D.html) | One filter per channel, channels not mixed | DEPTHWISE_CONV_2D |
| [`QPointwiseConv2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QPointwiseConv2D.html), [`QPointwiseConv2DPerChannel`]({{ site.baseurl }}/api/tinymind/int8/struct.QPointwiseConv2DPerChannel.html) | 1x1 convolution: a dense layer at every pixel | CONV_2D |
| [`QConv2DGeneral`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2DGeneral.html) | Convolution with dilation, groups or a depth multiplier | CONV_2D, DEPTHWISE_CONV_2D |
| [`QConvTranspose2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QConvTranspose2D.html) | Upsampling convolution. You choose the output size | TRANSPOSE_CONV |

All are built with [`build_requantizer`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_requantizer.html), or for a dense layer with [`build_dense`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_dense.html).

- **Tensors** are nested arrays in the order row, column, channel: `[[[i8; C]; W]; H]`. There is no batch dimension.
- **Weights** are ordered as in TensorFlow Lite: `[filter][row][column][channel]` for a convolution, `[output][input]` for a dense layer. A depthwise layer takes `[channel][row][column]`.
- **Sizes.** Kernel, strides and padding are parameters of the type. The output has `(H + PT + PB - KH) / SH + 1` rows, and likewise columns. You write this size out, and the compiler checks it.
- **Padding** holds the input's zero point, as in TensorFlow Lite. One row and column on each side of a 3x3 kernel is SAME padding at stride 1.
- **Speed.** [`QConv2DGeneral`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2DGeneral.html) and [`QConvTranspose2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QConvTranspose2D.html) are the slowest per product. Use the other layers where they fit.

The [API reference]({{ site.baseurl }}/api/tinymind/int8/#convolution-and-pooling) has a convolution followed by pooling as a complete example.

## Pooling

| Layer | What it does | TensorFlow Lite operator |
|---|---|---|
| [`QMaxPool2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QMaxPool2D.html) | Largest value of each window | MAX_POOL_2D |
| [`QAvgPool2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QAvgPool2D.html) | Average of each window | AVERAGE_POOL_2D |
| [`QGlobalAvgPool2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QGlobalAvgPool2D.html) | Average of each channel over the whole map | |

- Pools keep the input's scale and zero point, so they need no requantizer.
- Padded places do not count: an average at the border divides by fewer values. This is SAME pooling in TensorFlow Lite and `count_include_pad = 0` in ONNX.
- Averages round to nearest, halves away from zero. A map can have any size.

## Activations and softmax

A ReLU after a layer needs no step of its own: set `qmin` of the layer's requantizer to the output's zero point.

| Function or layer | What it does | TensorFlow Lite operator | Built with |
|---|---|---|---|
| [`qrelu`]({{ site.baseurl }}/api/tinymind/int8/fn.qrelu.html), [`qrelu6`]({{ site.baseurl }}/api/tinymind/int8/fn.qrelu6.html) | ReLU and ReLU6 of one value | | |
| [`QPRelu`]({{ site.baseurl }}/api/tinymind/int8/struct.QPRelu.html) | ReLU with a learned slope: one, one per channel or one per value | PRELU | |
| [`apply_lut`]({{ site.baseurl }}/api/tinymind/int8/fn.apply_lut.html) | Any function of one value, from a table of 256 entries | LOGISTIC, TANH | [`build_sigmoid_lut`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_sigmoid_lut.html), [`build_tanh_lut`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_tanh_lut.html) |
| [`QSoftmax`]({{ site.baseurl }}/api/tinymind/int8/struct.QSoftmax.html) | Softmax of 1 to 511 logits, in steps of 1/256 | SOFTMAX | [`build_softmax`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_softmax.html) |

## Adding, multiplying and comparing tensors

| Layer | What it does | TensorFlow Lite operator | Built with |
|---|---|---|---|
| [`QAdd`]({{ site.baseurl }}/api/tinymind/int8/struct.QAdd.html) | Sum, for residual connections | ADD | [`build_add`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_add.html) |
| [`QSub`]({{ site.baseurl }}/api/tinymind/int8/struct.QSub.html) | Difference | SUB | [`build_add`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_add.html) |
| [`QMul`]({{ site.baseurl }}/api/tinymind/int8/struct.QMul.html) | Product, for squeeze-and-excite gates | MUL | [`build_mul_requantizer`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_mul_requantizer.html) |
| [`QAddBroadcast`]({{ site.baseurl }}/api/tinymind/int8/struct.QAddBroadcast.html), [`QSubBroadcast`]({{ site.baseurl }}/api/tinymind/int8/struct.QSubBroadcast.html), [`QMulBroadcast`]({{ site.baseurl }}/api/tinymind/int8/struct.QMulBroadcast.html) | The same with a smaller second operand | ADD, SUB, MUL | as above |
| [`QMinMaxBroadcast`]({{ site.baseurl }}/api/tinymind/int8/struct.QMinMaxBroadcast.html) | Larger or smaller of two values | MAXIMUM, MINIMUM | |
| [`QReduceMax`]({{ site.baseurl }}/api/tinymind/int8/struct.QReduceMax.html) | Maximum along an axis | REDUCE_MAX | |
| [`QArgMax`]({{ site.baseurl }}/api/tinymind/int8/struct.QArgMax.html) | Index of the first maximum along an axis | ARG_MAX | |
| [`QBatchMatMul`]({{ site.baseurl }}/api/tinymind/int8/struct.QBatchMatMul.html) | Product of two tensors of matrices | BATCH_MATMUL | [`build_mul_requantizer`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_mul_requantizer.html) |

- In a sum, difference or product each input has its own scale and zero point. [`QMinMaxBroadcast`]({{ site.baseurl }}/api/tinymind/int8/struct.QMinMaxBroadcast.html) needs both on the same grid.
- The smaller operand of a broadcast layer is one value for the whole tensor or one per channel. For a difference it can stand on either side.
- The sums, differences, products and [`QMinMaxBroadcast`]({{ site.baseurl }}/api/tinymind/int8/struct.QMinMaxBroadcast.html) can write their result over an input, with `forward_in_place`. So can [`QPRelu`]({{ site.baseurl }}/api/tinymind/int8/struct.QPRelu.html).
- [`QArgMax`]({{ site.baseurl }}/api/tinymind/int8/struct.QArgMax.html) writes an `i8`, so the axis can have at most 128 values.

## Changing shape and layout

| Layer | What it does | TensorFlow Lite operator |
|---|---|---|
| [`QPad2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QPad2D.html) | Adds rows, columns or channels of a constant | PAD, PADV2 |
| [`QConcat`]({{ site.baseurl }}/api/tinymind/int8/struct.QConcat.html) | Joins two tensors along the channels, each rescaled | CONCATENATION |
| [`QConcatSlice`]({{ site.baseurl }}/api/tinymind/int8/struct.QConcatSlice.html) | Copies one input of a longer concatenation | CONCATENATION |
| [`QConcatSliceRequantized`]({{ site.baseurl }}/api/tinymind/int8/struct.QConcatSliceRequantized.html) | The same for an input on another grid | CONCATENATION |
| [`QSlice`]({{ site.baseurl }}/api/tinymind/int8/struct.QSlice.html) | Copies a slice along one axis | SLICE, SPLIT, STRIDED_SLICE with stride 1 |
| [`QTranspose`]({{ site.baseurl }}/api/tinymind/int8/struct.QTranspose.html) | Reorders the dimensions of a 4-D tensor | TRANSPOSE |
| [`QResizeNearest2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QResizeNearest2D.html) | Nearest-neighbour resizing | RESIZE_NEAREST_NEIGHBOR |
| [`QResizeBilinear2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QResizeBilinear2D.html) | Bilinear resizing | RESIZE_BILINEAR |

The convolutions and pools pad by themselves, so [`QPad2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QPad2D.html) is for models with a separate padding step. The requantizers of a concatenation come from [`build_rescaler`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_rescaler.html). [`QResizeNearest2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QResizeNearest2D.html) reads its positions from two index tables, which the importers write.

## Normalization

| Layer | What it does | Built with |
|---|---|---|
| [`QBatchNorm2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QBatchNorm2D.html), [`QBatchNorm1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QBatchNorm1D.html) | Batch normalization of a map or of rows of channels | [`build_batch_norm_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_batch_norm_params.html) |
| [`QLayerNorm1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QLayerNorm1D.html) | Layer normalization of each row | [`quantize_layer_norm_gamma`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.quantize_layer_norm_gamma.html), [`quantize_layer_norm_beta`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.quantize_layer_norm_beta.html), [`quantize_layer_norm_epsilon`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.quantize_layer_norm_epsilon.html), [`build_layer_norm_output_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_layer_norm_output_params.html) |

Where a batch normalization follows a convolution or a dense layer, [`fold_batch_norm`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.fold_batch_norm.html) works it into that layer's float weights before you quantize them. It then costs nothing at run time.

## Recurrent layers

| Layer | What it does | Built with |
|---|---|---|
| [`QLstmCell`]({{ site.baseurl }}/api/tinymind/int8/struct.QLstmCell.html) | One step of an LSTM, such as PyTorch's | [`build_lstm_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_lstm_params.html) |
| [`QGruCell`]({{ site.baseurl }}/api/tinymind/int8/struct.QGruCell.html) | One step of a GRU | [`build_gru_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_gru_params.html) |
| [`QLstmSequence`]({{ site.baseurl }}/api/tinymind/int8/struct.QLstmSequence.html) | TensorFlow Lite's LSTM, to which a Keras LSTM converts (UNIDIRECTIONAL_SEQUENCE_LSTM) | the importer |
| [`QSvdf`]({{ site.baseurl }}/api/tinymind/int8/struct.QSvdf.html) | TensorFlow Lite's SVDF, used for keyword spotting | the importer |

You keep the state between steps, so samples can arrive one at a time. The cell state of [`QLstmCell`]({{ site.baseurl }}/api/tinymind/int8/struct.QLstmCell.html) can be `i8` or `i16`. For long sequences choose `i16`, which has 256 times the resolution.

The two cells need three things beside their weights:

1. their multipliers and shifts, from the function in the table
2. their biases on the grid of the lookup tables, from [`quantize_gate_biases`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.quantize_gate_biases.html)
3. the tables themselves, from [`build_sigmoid_lut`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_sigmoid_lut.html) and [`build_tanh_lut`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_tanh_lut.html)

The documentation of [`build_lstm_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_lstm_params.html) has a complete example.

Weights are stored as `[gate][unit][input]`. To take them from another framework:

| From | What to do |
|---|---|
| PyTorch `nn.LSTM` | The gate order is the same. Add the two bias vectors, `bias_ih` and `bias_hh`, before you quantize them |
| Keras `GRU` with `reset_after=False` | Reorder the gates from update, reset, new to reset, update, new |
| PyTorch `nn.GRU`, or Keras `GRU` by default | Not possible: these apply the reset gate at another place, which gives another function |

The importers do this work where they can. The [PyTorch importer]({{ site.baseurl }}/import#importing-a-pytorch-model) takes a model that starts with one `nn.LSTM` layer, but no stacked or bidirectional LSTM and no GRU. The TensorFlow Lite importer takes stacked Keras LSTMs.

## State-space layers

| Layer | What it does | Built with |
|---|---|---|
| [`QStateSpace1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QStateSpace1D.html) | One linear recurrence per channel, as in S4-style models | [`build_ssm_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_ssm_params.html) |
| [`QSelectiveStateSpace1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QSelectiveStateSpace1D.html) | The same with a gate computed from the input | [`build_ssm_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_ssm_params.html), [`build_selective_gate_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_selective_gate_params.html) |

The state is one `i32` per channel, so a stream of any length runs in fixed memory. [State space]({{ site.baseurl }}/state-space) explains the layers with an example.

## Transformers

| Layer | What it does | TensorFlow Lite operator |
|---|---|---|
| [`QEmbedding`]({{ site.baseurl }}/api/tinymind/int8/struct.QEmbedding.html) | Looks token ids up in a table | |
| [`QPositionalEncoding1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QPositionalEncoding1D.html) | Adds a table of positions | |
| [`QAttention1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QAttention1D.html) | Linear attention, without a softmax | |
| [`QMultiHeadLinearAttention1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QMultiHeadLinearAttention1D.html) | Several linear heads side by side | |
| [`QAttentionSoftmax1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QAttentionSoftmax1D.html) | Softmax attention | |
| [`QCausalAttention1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QCausalAttention1D.html), [`QCausalAttentionSoftmax1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QCausalAttentionSoftmax1D.html) | The same for one token at a time | |
| [`QCrossAttention1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QCrossAttention1D.html), [`QCrossAttentionSoftmax1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QCrossAttentionSoftmax1D.html) | A decoder's rows attend to an encoder's | |

- **Linear or softmax.** The cost of linear attention grows with the length of the sequence, that of softmax attention with its square.
- **Generating tokens.** The state of [`QCausalAttention1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QCausalAttention1D.html) has a fixed size, so it can run for any number of tokens. [`QCausalAttentionSoftmax1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QCausalAttentionSoftmax1D.html) has a cache of a size you choose. Once it is full, new tokens attend to it but are not added.
- **Cross-attention.** Call `prefill` once for the encoder's output, then `query` for each decoder row.
- **Unknown tokens.** [`QEmbedding`]({{ site.baseurl }}/api/tinymind/int8/struct.QEmbedding.html) gives a token id outside its table a row that stands for zeros, and `forward` returns an error that names the first such token and its position.
- **Tables.** The softmax reads a table from [`build_softmax_exp_lut`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_softmax_exp_lut.html). [`sinusoidal_positional_table`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.sinusoidal_positional_table.html) gives the usual positions.

[Transformers]({{ site.baseurl }}/transformers) has six complete models, among them encoders, an encoder-decoder and a token generator.

## Part of the network in fixed point

A model can run some layers in int8 and others in a [Q format]({{ site.baseurl }}/q-format). The module [`bridge`]({{ site.baseurl }}/api/tinymind/int8/bridge/) converts between the two, with integers only or through `f32`, and saturates to the range of the target. [`build_affine_to_qvalue_int_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_affine_to_qvalue_int_params.html) and [`build_qvalue_to_affine_int_params`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_qvalue_to_affine_int_params.html) build the integer parameters.

[Mixed precision]({{ site.baseurl }}/mixed-precision) is an example with a Q8.8 layer between two int8 layers.
