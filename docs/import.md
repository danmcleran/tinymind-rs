---
title: Import a model
layout: default
nav_order: 4
---

# Import a model

Tools in the repository turn a trained model into one Rust file: weights as constants, and a `forward` function that computes with integers only and needs no heap. They are Python scripts, so they run on your computer, not on the device: `git clone --branch v0.10.0 https://github.com/danmcleran/tinymind-rs`. What they write fits the crate of the same version.

| You have | Section | Python 3.10 or later with |
|---|---|---|
| An int8 or 16x8 TensorFlow Lite model | [TensorFlow Lite](#importing-a-tensorflow-lite-model) | numpy |
| An int8 ONNX model from ONNX Runtime (so also Keras and JAX models) | [ONNX](#importing-an-onnx-model) | numpy, onnx |
| A PyTorch model in `float` | [PyTorch](#importing-a-pytorch-model), which also quantizes it | numpy, torch |
| Trees from scikit-learn, XGBoost or LightGBM | [Decision trees]({{ site.baseurl }}/trees) | numpy, the library that trained them |
| A network trained with this crate | [From a trained network to int8]({{ site.baseurl }}/float-to-int8) | no Python |
| TensorFlow Lite Micro's audio front end | [Audio front ends](#audio-front-ends) | numpy |

To try one, the repository has a small TensorFlow Lite model that reads handwritten digits:

```bash
python3 tools/import_tflite/tinymind_import_tflite.py data/digits_int8.tflite model.rs model
```

Move `model.rs` into your own project's `src/`, and `mod model;` makes it part of it.

The examples that run imported models are under [Run a trained model]({{ site.baseurl }}/trained-models). The importers are ports of tinymind (C++)'s, and both projects' importers give the same integers. [How it is checked]({{ site.baseurl }}/equivalence) has the details.

## The generated module

Add the file to your project and call it. This is the module of the command above:

```rust
mod model;

// A real value x goes in as x / model::INPUT_SCALE + model::INPUT_ZERO_POINT, rounded.
let input: model::Input = [[[-128]; 8]; 8];
// All the RAM that the network's activations need. The weights stay in flash.
let mut arena: model::Arena = [0; model::ARENA_BYTES];
let output: model::Output = model::forward(&input, &mut arena);
```

An output value `q` stands for the real value `OUTPUT_SCALE * (q - OUTPUT_ZERO_POINT)`. On a computer, `tinymind::int8::calibration::quantize` converts the inputs for you (it needs the `std` feature). Images and other feature maps are indexed `[row][column][channel]`. That is TensorFlow Lite's order; ONNX and PyTorch models put the channels first, so transpose their inputs.

The arena is one buffer that all layers share. The importer plans it, so that a layer's result is overwritten once no later layer needs it.

| Module | How you call it | Rust |
|---|---|---|
| TensorFlow Lite; ONNX with `--arena` | `forward(&input, &mut arena)` | 1.88 |
| ONNX by default; TensorFlow Lite with `--no-arena`; PyTorch | `forward(&input)`, with buffers on the stack | 1.85 |
| With `--streaming` | `step(&frame, &mut state, &mut arena)` | 1.88 |
| With an SVDF layer | `forward(&input, &mut state, &mut arena)` | 1.88 |
| An SSD detector | `forward(&input, &mut arena, &mut scratch)` | 1.88 |
| With a weight blob or trainable layers | `forward(&params, &input, &mut arena)` | 1.88 |

An arena module can also call a hook before and after every layer (`forward_with_hook`), to time layers or look at their outputs. `forward_layer` runs one layer at a time, so that a scheduler can spread the work. Streaming modules have `step_with_hook` and no `forward_layer`.

## Importing a TensorFlow Lite model

**What you need.** An int8 `.tflite` file, as TensorFlow's `TFLiteConverter` writes it with full-integer quantization, or a 16x8 one (int16 activations, int8 weights). TensorFlow itself is not needed.

```bash
python3 tools/import_tflite/tinymind_import_tflite.py model_int8.tflite my_model.rs my_model
```

A model with a float input or output is imported from the int8 values behind it, so your code quantizes the input with the module's constants.

**What it accepts:**

| Kind | Operators |
|---|---|
| Layers with weights | `CONV_2D`, `DEPTHWISE_CONV_2D` (both also dilated, grouped or with a depth multiplier), `TRANSPOSE_CONV`, `FULLY_CONNECTED` (also on every step of a sequence) |
| Sequences | `UNIDIRECTIONAL_SEQUENCE_LSTM` (a Keras LSTM), `SVDF` |
| Arithmetic | `ADD`, `SUB`, `MUL`, `MAXIMUM`, `MINIMUM`, also with a constant or one value per channel; `BATCH_MATMUL` |
| Pooling and reduction | `MAX_POOL_2D`, `AVERAGE_POOL_2D`, `MEAN` over height and width or over a sequence, `REDUCE_MAX`, `ARG_MAX` |
| Activations | `RELU`, `RELU6`, `LEAKY_RELU`, `PRELU`, `ELU`, `GELU`, `HARD_SWISH`, `LOGISTIC`, `TANH`; `SOFTMAX` as the last layer; ReLU, ReLU6 and ReLU_N1_TO_1 fused into a layer |
| Shape | `RESHAPE`, `SQUEEZE`, `EXPAND_DIMS`, `CONCATENATION`, `PAD`, `PADV2`, `RESIZE_NEAREST_NEIGHBOR`, `RESIZE_BILINEAR`, `TILE` along one axis, `SPLIT`, `SPLIT_V`, `SLICE`, `STRIDED_SLICE`, `TRANSPOSE` |
| Detection | `TFLite_Detection_PostProcess` as the last layer of an SSD detector; a softmax over each cell of a grid (FOMO) |

It also reads models compressed with TensorFlow Lite Micro's own tool (its lookup-table method) and keeps their weights at the compressed size.

**What it refuses.** Each of these stops the import with an error that names the operator:

- any other operator;
- uint8 tensors, and dynamic-range or float models: every operator has to work on int8 (or 16x8) tensors;
- a model with two inputs, or with two outputs other than a detector's;
- a size that the file does not fix. Only the batch may be open, and a Keras model that reshapes needs a fixed batch of 1 too: see [A fixed batch size](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite#a-fixed-batch-size);
- a layer whose 32-bit sum some input could overflow, which takes about 66,000 inputs of full-scale weights.

A 16x8 model can use fewer operators: convolutions, dense layers, pools, `MEAN`, `ADD` of two feature maps, `RELU`, `LOGISTIC`, `TANH` and `SOFTMAX`. The [importer's README](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite) has the conditions for each operator.

**How close it is.** The outputs equal TensorFlow Lite Micro's (TFLite Micro) bit for bit, when both [round the same way](#which-tflite-micro-build). There are four exceptions:

- With `--int4-dense` or `--int4-conv` the weights change, so the outputs do too. With `--palette-bits N` they change if a channel has more than 2^N different weights.
- In a 16x8 model with 32-bit biases, a sum can leave the 32-bit range. This crate holds it at the end of the range, where TFLite Micro's wraps around. The importer warns about such a model.
- The history of an `SVDF` layer is held in the same way, and the importer warns about it too. So is the sum in an LSTM's gate, which only a bias close to 2^31 can overflow.
- TFLite Micro has no `GELU` and no `TILE`, and its `RELU6` is wrong when input and output have different grids. The modules compute TensorFlow Lite's results.

### Which TFLite Micro build

TFLite Micro rescales a layer's sum by a multiplier and a shift. Until 2026-12-16 it rounded twice by default, once after the multiplication and once after the shift. Then [tflite-micro #3933](https://github.com/tensorflow/tflite-micro/pull/3933) made it round once.

This crate rounds twice by default, as tinymind (C++) does. "Equal to TFLite Micro's" on this site therefore means a TFLite Micro from before that change, or a later one built with `TFLITE_SINGLE_ROUNDING=0`. The last pip package that rounds twice is `tflite-micro==0.dev20261214014540`.

**To match a TFLite Micro that rounds once,** use version 0.9.1 or later and compile your program with a flag, for example in its `.cargo/config.toml`:

```toml
[build]
rustflags = ["--cfg", "tinymind_single_rounding"]
```

If that file already has `rustflags` under `[target.<name>]`, add the two there, since Cargo reads only one of the lists. A `RUSTFLAGS` environment variable replaces both, so add them there too if you set one. The flag holds for the whole program. [`int8::SINGLE_ROUNDING`]({{ site.baseurl }}/api/tinymind/int8/constant.SINGLE_ROUNDING.html) tells which way it was compiled.

Which one to choose:

- To match an existing deployment, take the way its TFLite Micro rounds.
- Otherwise keep the default. A rescaled value differs by at most 1 between the two, and only sometimes. Through several layers this can grow: in `tflite_digits_int8`, 568 of 17,970 outputs change, by up to 34 of 255 steps, and 3 of the 1,797 digits are read as another one.

The importers need no option for this. Two constants can depend on the rounding: the table of a `LEAKY_RELU`, and the multiplier of an int8 softmax whose input scale, times its beta, is 16 or more. Where they do, the generated module holds both and the flag picks one. A weight file holds only those for two roundings, so such a model with a weight file does not compile with the flag. Modules generated by version 0.9.0 or earlier hold only those too: generate a model with one of these layers again before you set the flag.

In a 16x8 model the flag applies to additions, to `MEAN` (up to 65,536 positions), to layers with 32-bit biases, and to a softmax with a very small input scale (below about 7.6e-5 after multiplying by its beta). Of the `tflite_*` examples, only `tflite_digits_int8` also holds the outputs of a TFLite Micro that rounds once. Most of the others report differences if you compile them with the flag. The audio front end gives the same features either way. The [README](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite#rounding) has the other build options and what was compared.

### Audio front ends

A second script reads a TensorFlow Lite Micro audio preprocessor model, such as micro_speech's `audio_preprocessor_int8.tflite`. It writes a module with a `Frontend` type that turns sound samples into the features a keyword model takes:

```bash
python3 tools/import_tflite/tinymind_import_frontend.py audio_preprocessor_int8.tflite frontend.rs
```

It refuses a model that is not this chain of operators. The [micro_speech example]({{ site.baseurl }}/tflite-micro-speech) runs such a module in front of a keyword model.

## Importing an ONNX model

**What you need.** A model quantized to int8 by ONNX Runtime's `quantize_static`, in the QDQ or the QOperator format. Keras models get to ONNX through `tf2onnx`, JAX models through `jax2onnx`, and PyTorch models through `torch.onnx.export`. The [importer's README](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_onnx) shows the quantization step.

```bash
python3 tools/import_onnx/tinymind_import_onnx.py model_int8.onnx my_model.rs my_model
```

This writes a module without an arena. Add `--arena` for one. Some layers and most of the other [options](#options) need it, and the importer says so.

**What it accepts:**

| Kind | Operators |
|---|---|
| Layers with weights | `Conv` (also depthwise, dilated or grouped), `ConvTranspose` (QDQ format only), `Gemm`, `MatMul` |
| Arithmetic | `Add`, `Sub`, `Mul`, `Max`, `Min`, also with a constant or one value per channel; `MatMul` of two activations |
| Pooling and reduction | `MaxPool`, `AveragePool`, `GlobalAveragePool`, `ReduceMean` over height and width, `ReduceMax`, `ArgMax` |
| Activations | `Relu`, `LeakyRelu`, `PRelu`, `Elu`, `Gelu` (opset 20), `HardSwish`, `HardSigmoid`, `Sigmoid`, `Tanh`; `Softmax` as the last layer, also over each cell of a grid (FOMO) |
| Shape | `Flatten`, `Reshape` to a vector, `Identity`, `Concat` along the channels, `Pad`, `Resize`, `Split`, `Slice`, `Transpose` |

**What it refuses.** Each of these stops the import with an error that names the node:

- any other operator;
- uint8 tensors, and weights with a zero point other than 0;
- a model with two inputs or two outputs, and one whose input has no fixed size (only the batch may be open);
- a flattened feature map as the model's output, or combined with a dense layer's output. A module keeps a map's channels last and ONNX keeps them first, so the order of the values would differ. End the model before the `Flatten`;
- a value that is rescaled between two layers, and a layer whose output nothing reads;
- a sum that could overflow, as for TensorFlow Lite, and a bias that does not fit 32 bits.

**How close it is.** ONNX Runtime rescales in floating point and this crate in integers, so an output can differ by one step. On the two example models compared without a softmax, every output is within one step and most are equal. Average pools can add to that: tinymind (C++)'s tests of its importer measured up to 3 steps on another residual model.

A softmax gives probabilities in steps of 1/256, where ONNX Runtime uses 1/255. On the example models they are within 2/256 of ONNX Runtime's. In a deeper model small differences can add up, so compare the accuracy on your own test data.

The `imported_onnx` example runs five small models imported this way, and four variants with int4 weights or int16 activations: `cargo run --release --example imported_onnx`. The [digits example]({{ site.baseurl }}/onnx-digits) runs a trained one.

## Importing a PyTorch model

**What you need.** A trained `torch.nn.Sequential` in `float`, and some typical inputs. The importer quantizes the model itself: it runs it on those inputs to find the range of every layer.

```python
import sys; sys.path.insert(0, "tools/import_pytorch")
import tinymind_import as ti

layers = ti.from_torch(net)
ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(), calibration_inputs,
                        "my_model.rs", "my_model")
```

`calibration_inputs` is a list of `float32` numpy arrays. The inputs should look like those the device will see, because the ranges they give become the int8 grids. Percentile and KL-divergence observers can replace `MinMaxObserver` for values with rare extremes.

A convolutional network also needs its input shape, and calibration inputs with the channels last:

```python
layers = ti.from_torch(cnn, input_shape=(1, 28, 28))     # (channels, height, width)
ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(),
                        [x.permute(1, 2, 0).numpy() for x in images],
                        "my_cnn.rs", "my_cnn", input_shape=(28, 28, 1))
```

A sequence model starts with an `nn.LSTM`, whose last hidden state feeds the rest. Its calibration inputs are `[step][feature]` arrays:

```python
layers = ti.from_torch(seq_model, sequence_length=32)    # nn.Sequential(lstm, nn.Linear(...), ...)
ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(), sequences,
                        "my_lstm.rs", "my_lstm")
```

Its `forward` runs a whole sequence. To take samples as they arrive, step the cell yourself and call `head` on its hidden state. The [importer's README](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_pytorch) shows how.

**What it accepts:**

| Kind | Modules |
|---|---|
| Layers with weights | `Linear`; `Conv2d` with stride and zero padding, ordinary or depthwise; `BatchNorm2d` directly after a convolution, which is folded into it |
| Sequences | `LSTM` as the first layer: one layer, one direction |
| Pooling | `MaxPool2d`, `AvgPool2d` (both without padding), `AdaptiveAvgPool2d(1)` |
| Activations | `ReLU` and `ELU`; `Sigmoid`, `Tanh` and `Softmax` over a vector |
| Shape | `Flatten` |
| Left out, since they do nothing in a trained model | `Dropout`, `Identity` |

**What it refuses.** Everything else, with an error that names the layer. That includes branches, such as residual connections, and dilated or otherwise grouped convolutions, and options that the crate's layers do not have, such as `AvgPool2d`'s `divisor_override`. Export such a model to ONNX instead. It also refuses a sum that could overflow and a bias that does not fit 32 bits.

`nn.GRU` is refused because PyTorch applies the reset gate after the recurrent product and this crate's `QGruCell` before it. The trained weights would compute something else.

**How close it is.** The int8 model approximates the `float` one, and how well depends on the calibration inputs. For the LSTM classifier in the `imported_lstm` example, the probabilities are within 0.057 of the `float` model's on 16 test sequences, with the same class every time. Compare your own model before you ship it.

Three examples run models from this importer: `imported_mlp` two dense ones, `imported_cnn` three convolutional ones and `imported_lstm` two with an LSTM. Each needs `--features std`, as in `cargo run --release --features std --example imported_cnn`.

## Options

The TensorFlow Lite and ONNX importers take the same flags, except where a table names only one of them. With the ONNX importer most need `--arena` too. The PyTorch importer has none of them. In Python the flags are arguments of `import_tflite_model` and `import_onnx_model`.

**To change how much RAM is used:**

| Flag | What it does | When you want it |
|---|---|---|
| `--no-arena` (TensorFlow Lite), no `--arena` (ONNX) | Keeps activations in local buffers instead of an arena | Rust older than 1.88 |
| `--row-stream [N]` | Runs the first layers together and keeps only a few rows of each result | RAM is short and the first feature maps are the largest |
| `--overlap-all` | Lets depthwise and pointwise layers write over their input, as other convolutions and pools do by default | RAM is short and time is not |
| `--no-overlap` | Never writes a layer's output over its input | Speed matters more than RAM |

**To change how weights are stored:**

| Flag | What it does | When you want it |
|---|---|---|
| `--int4-dense`, `--int4-conv` | Stores weights in 4 bits | Flash is short. For better accuracy, train for it first with `tools/import_onnx/tinymind_qat.py` |
| `--palette-bits N` | Stores weights as indices of 1 to 7 bits into small tables | Flash is short |
| `--decode-luts` (TensorFlow Lite) | Stores a compressed model's weights as plain int8 | RAM is shorter than flash |
| `--activation-bits 16` (ONNX); for TensorFlow Lite, import a 16x8 model | Uses int16 activations with the int8 weights | int8 loses too much accuracy |
| `--weights-blob` | Writes the weights to a file of their own, which the module checks and loads at run time | You want to update the model without new firmware |

**To add functions to the module:**

| Flag | What it does | When you want it |
|---|---|---|
| `--streaming` (TensorFlow Lite) | Writes `step`, which takes one new frame per call | The model looks at a sliding window of a signal |
| `--train LAYER=WHAT` | Adds `backward`, which trains the layers you name | The device should [learn]({{ site.baseurl }}/int8-on-device-training) |
| `--adapt LAYER` | Adds `forward_adapted`, which recalibrates the convolutions you name | The [sensor drifts]({{ site.baseurl }}/onnx-digits#test-time-adaptation-under-sensor-drift) |
| `--uncertainty` | Adds `model_uncertainty`, a score for how unsure a classifier is | You want to reject doubtful results |
| `--reconstruction` | Adds `model_reconstruction_error`, an anomaly score | The model is an [autoencoder]({{ site.baseurl }}/tflite-autoencoder-digits) |
| `--fomo N` | Adds a decoder that finds up to `N` objects | The model is a [FOMO detector]({{ site.baseurl }}/tflite-fomo-digits) |

The READMEs of the [TensorFlow Lite](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite) and [ONNX](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_onnx) importers describe every option in full. Where an option takes the name of a layer, use one from `LAYER_NAMES` in the generated module. The [on-board results]({{ site.baseurl }}/benchmarks#person-detection-three-arena-plans) show what several of them cost in time.

### What cannot be combined

The importers refuse a combination that they do not support and say why.

- **Without an arena**, these options do not work: row streaming, weight blobs, streaming, training and adaptation. Neither do models that resize, split, slice, transpose, multiply two activations as matrices, take a maximum along an axis or end in SSD detection, nor LSTM and SVDF layers from TensorFlow Lite.
- **One weight format at a time**: int4, palettes and int16 activations exclude each other.
- **One of these at a time**: weight blob, streaming, training, adaptation. They need int8 activations and int8 weights; a weight blob can also hold palettized ones.
- **Row streaming** excludes those four, int4 convolutions and int16 activations.
- **The reconstruction error** excludes streaming and weight blobs, and a model that ends in a softmax. **Uncertainty** needs an output with at least two class scores.

### Streaming

`--streaming` is for a model that slides along time with stride 1 and no padding, such as a keyword spotter over the last second of sound. Each call computes one new frame per layer and keeps the frames that it still needs in `state`. The outputs equal those of the whole window, bit for bit, from `RECEPTIVE_FRAMES` frames after `reset` on.

In the [streaming example]({{ site.baseurl }}/tflite-streaming), a step takes a 16-byte frame, a 24-byte arena and 560 bytes of state. Running the whole window takes a 512-byte input and an 896-byte arena.

### Weight blobs

With a weight blob, the code is flashed once and the weights can be replaced later. `bind_weights(&blob)` checks the blob's checksums and its layout, and returns the `Params` that `forward` takes. A damaged blob, or one for another architecture, gives an error.

The TensorFlow Lite importer writes the blob next to the module, or where `--blob` says. For ONNX, `blob_path=` names the file. For a retrained model, `--blob-for HASH` (`write_weights_blob` in Python) writes only a new blob and checks it against the `LAYOUT_HASH` of the code on the device.

The compiler can no longer build the weights into the code. The digits model takes 19% more cycles this way on a Cortex-M4F, and its code is larger.
