# ONNX importer

Turns an int8 ONNX model, quantized by ONNX Runtime, into a Rust module for
the `tinymind` crate: the model's int8 weights and int32 biases, integer
requantizers, activation tables, softmax parameters and a `forward`
function. The module is integer-only and `no_std`.

It is a port of tinymind (C++)'s
[`apps/import_onnx`](https://github.com/danmcleran/tinymind/tree/master/apps/import_onnx)
with a Rust back end. The parser is tinymind (C++)'s, unchanged (CI checks
that it still is): the same layers, scales, zero points, int8 weights, int32
biases, requantizer multipliers and shifts, and the same record of which
layers each layer reads. tinymind (C++)'s importer writes per-layer constants
for a network you write by hand; this one also writes the network, so the
module runs as generated.

## Use

Needs Python 3.10+, numpy and `onnx`:

```bash
pip install numpy onnx
python3 tools/import_onnx/tinymind_import_onnx.py model_int8.onnx model.rs model
```

```rust
mod model;

let y = model::forward(&input); // &model::Input -> model::Output
```

`--arena` puts all activations into one buffer that the caller owns ("One planned
arena" below). Most of the other options need it, and so do some layers. `--help` lists the options;
the sections below show them as arguments of `import_onnx_model`, which have the same names
(`trainable` is `--train`, `overlap="all"` is `--overlap-all`).

Quantize the model with ONNX Runtime first, int8 weights and activations,
QDQ (the default) or QOperator format, per tensor or per channel:

```python
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

quantize_static("model.onnx", "model_int8.onnx", calibration_data_reader,
                quant_format=QuantFormat.QDQ,
                weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
                per_channel=False)
```

TensorFlow/Keras and JAX models get there through ONNX
(`python -m tf2onnx.convert --saved-model ... --opset 13`, `jax2onnx`), a
PyTorch model through `torch.onnx.export`; tinymind (C++)'s
[importer README](https://github.com/danmcleran/tinymind/tree/master/apps/import_onnx)
has the whole recipe.

`Input` is the model's input without the batch axis: a feature map
`[[[i8; C]; W]; H]` or a vector. Feature maps are NHWC, the transpose of the
NCHW tensor the ONNX model takes (the importer reorders the weights to
match). The input's grid is `INPUT_SCALE` and `INPUT_ZERO_POINT`, the output's
`OUTPUT_SCALE` and `OUTPUT_ZERO_POINT`: real value = `SCALE * (q - ZERO_POINT)`.

### int4 weights and int16 activations

tinymind (C++)'s code generator's options, on the same numbers (its helpers
are in `tinymind_model_codegen.py`, verbatim):

```python
import tinymind_import_onnx as ti

ti.import_onnx_model("model_int8.onnx", "model_int4.rs", "model", int4_dense=True, int4_conv=True)
ti.import_onnx_model("model_int8.onnx", "model_16x8.rs", "model", activation_bits=16)
```

- `int4_dense`, `int4_conv`: every dense layer, and every convolution and
  depthwise convolution, runs on its weights requantized to int4 per output
  channel (scale max |w| / 7, codes -7 to 7) and packed two per byte
  (`QDenseInt4`, `QConv2DInt4`, `QDepthwiseConv2DInt4`), for half the weight
  flash. The bias and each requantizer move to the int4 scale; average pools
  keep their int8 form. For the best accuracy, fine-tune with int4
  quantization-aware training first (`tinymind_qat.py`, tinymind (C++)'s,
  needs PyTorch: `prepare_int4_qat(model)`, train, `finalize_int4_qat(model)`,
  export), so the weights already sit on that grid; over 10 training seeds on
  tinymind (C++)'s digits model it gained 1.35 points of accuracy on average.
- `activation_bits=16`: the model runs with int16 activations and its int8
  weights, TFLite's 16x8 scheme (`tinymind::int16x8`): every activation grid is
  widened to a symmetric int16 grid over the same real range, weight layers
  take `i64` biases and 64-bit requantizers, an addition uses TFLite's int16
  parameters, sigmoid and tanh use 513-entry interpolated int16 tables, and a
  final softmax becomes TFLite's int16 softmax (output grid 2^-15, zero point
  0). No recalibration: the int8 model's scales define the grids. `Input` and
  `Output` are `i16`, `INPUT_ZERO_POINT` and `OUTPUT_ZERO_POINT` 0.

### One planned arena (`arena=True`)

```python
ti.import_onnx_model("model_int8.onnx", "model.rs", "model", arena=True)
```

```rust
let mut arena: model::Arena = [0; model::ARENA_BYTES];
let y = model::forward(&input, &mut arena);
```

Every intermediate activation lives in one arena the caller passes, placed
by tinymind (C++)'s planner (`plan_memory` in `tinymind_model_codegen.py`,
verbatim: TFLite Micro's greedy-by-size placement, and an Add, Relu, Sigmoid
or Tanh writes over an input that dies there, through
`QAdd::forward_in_place`). The arena and its plan are the ones
tinymind (C++)'s generated `model.hpp` uses: the module exports `ARENA_BYTES`,
`BUFFERS` (offset, size, live layers and outputs of each region),
`UNSHARED_BYTES`, `PEAK_LIVE_BYTES`, `LAYER_NAMES` and `WEIGHT_BYTES`. Every
arena module also has a `Hook` trait with `NoHook`, `forward_with_hook`,
`forward_layer`, `INPUT_LAST_READER` and the layers' output grids
(`LAYER_OUTPUT_SIZES`, `_SCALES`, `_ZERO_POINTS`), as tinymind (C++)'s
generated models have (see tools/import_tflite/README.md). The TFLite importer
writes its modules through this back end, which also takes the fused-activation
clamps, average pools, MEAN, softmax beta and LOGISTIC / TANH tables of TFLite
records, and a streaming `step`. A residual network needs about half the activation memory of the default
buffers. Each layer splits the arena around its output (`split_at_mut`)
and views the parts as tensors with `as_chunks`, so the module needs Rust
1.88 (the crate builds on 1.85). It combines with the int4 and 16x8 options
(a 16x8 arena is `[i16; ARENA_BYTES / 2]`).

By default a convolution or pool whose input dies with it may also write its
output over that input (`overlap=True`, tinymind (C++)'s v24.0 default): such
a layer writes its output rows in order and never reads an input row again
once it has moved past it, so the planner may place the output partly over
the input, as long as each output row lands on input rows already read. The planner keeps
whichever arena is smaller, so no model needs more memory than without it.
In the module an overlapped layer runs in bands of output rows, each band the
same layer over the input rows it reads (the top padding on the first band,
the bottom padding on the last): each band's output and input are two
separate slices of the arena, so safe Rust can hold both, and the outputs are
`forward`'s, bit for bit. A layer whose bands differ in shape carries a copy
of its kernel for each shape. `overlap="all"` also lets depthwise and
pointwise layers overlap their input, run in bands of `overlap_band_rows`
output rows (tinymind (C++)'s `QBanded`): a smaller arena for more time,
since every band repeats the layer's per-channel set-up. `overlap=False`
keeps every output apart from its input.

`row_stream=N` runs the first `N` layers as one
row-streamed stage: each of those layers' outputs but the last lives only in
a window of the rows its reader's next band needs (`QRowBandRun::windowRows()`
in tinymind (C++)'s `cpp/qrowband.hpp`), so no activation before the stage's
last ever exists in full. The stage pulls one output row at a time from its
deepest layer that has the input rows for its next band, else from layer 0.
`row_stream=True` picks the stage length, from 2 to the longest chain the
model starts with, whose arena is smallest (none if no stage beats the plain
plan). The stage takes convolutions, depthwise and pointwise convolutions and
max and average pools (not int4, general, transposed or palettized ones), on
int8 arena models without streaming, `weights_blob`, `trainable`, `adapt` or
an SVDF; the planner, the window sizes and the refusals are tinymind (C++)'s
code generator's (`row_stream_prefix`, `row_stream_window_rows`,
`plan_row_stream`, unchanged), and `ARENA_BYTES` equals its
`kModelArenaSize`. The module runs each layer of the stage as single-row
bands of the layer's kernel (its padding per band, as `overlap=` does: stable
Rust cannot compute the band types tinymind (C++)'s `QRowBandRun` builds) and
keeps each window in the arena behind a small `RowWindow` helper the module
defines. The hooks see the stage's inner layers with an empty output, and
`forward_layer(0, ..)` runs the whole stage (`ROW_STREAM_LAYERS` gives its
length). The outputs are `forward`'s without a stage, bit for bit.

### Weight blobs (`weights_blob=True`)

```python
ti.import_onnx_model("model_int8.onnx", "model.rs", "model", arena=True, weights_blob=True,
                     blob_path="model.bin", model_version=1)
# Later, a retrained model of the same architecture, for the code on the device:
ti.write_weights_blob("update.bin", ti.parse_onnx_model("retrained.onnx"), model_version=2,
                      layout_hash=0x85AF943D)  # the module's LAYOUT_HASH
```

```rust
static BLOB: [i8; model::BLOB_SIZE] =
    tinymind::int8::weight_blob::blob_from_bytes(include_bytes!("model.bin"));
let params = model::bind_weights(&BLOB)?; // or a blob read from a flash partition
let y = model::forward(&params, &input, &mut arena);
```

The module keeps no trained value: every weight, bias, requantizer, zero
point, table, addition and softmax parameter and the model's input and output
grids live in a weight blob (tinymind (C++)'s format: magic, version, a hash
of the architecture, CRC-32s of header and payload, then the fields), so the
code is flashed once and the weights replaced later. `bind_weights` checks
the blob (`tinymind::int8::weight_blob::check_weight_blob`) and fills the
module's `Params`: the int8 arrays are borrowed from the blob, the rest
decoded and range-checked; a refused blob gives a `WeightBlobError` and the
caller keeps the params it had. `bind_weights_with_header` also returns the
blob's model version and CRC. `LAYOUT_HASH`, `BLOB_PAYLOAD_SIZE` and
`BLOB_SIZE` describe the blob the code takes. The field list, offsets and
layout hash come from tinymind (C++)'s code generator (`_blob_layers`,
`weights_blob`, verbatim in `tinymind_model_codegen.py`), so a blob written
by either project's importer binds into either's code, and `Params` has the
C++ `ModelParams`' fields in its order (`#[repr(C)]`: the same size on the
same target). It covers int8 activations with int8 or palettized weights
(palette indices are decoded into `Params`; the C++ points into the blob),
in the arena form; with `activation_bits=16`, int4 or streaming it is
refused, as by the C++ generator.

### On-device training (`trainable=`)

```python
ti.import_onnx_model("model_int8.onnx", "model.rs", "model", arena=True,
                     trainable={"conv3": "bias", "pw4": [0, 2], "fc6": "weights"},
                     train_value_type="q12.20")
```

```rust
let mut params = model::Trainable::new(); // the shipped biases and weights, in RAM
let mut deltas = [model::TrainValue::default(); model::DELTA_SIZE];
let output = model::forward(&params, &input, &mut arena);
model::cross_entropy_deltas(&output, label, &mut deltas); // a softmax model
model::backward(&mut params, &input, &output, &arena, &mut deltas, learning_rate);
```

The module trains the named layers on the device, as tinymind (C++)'s
generator does with the same option (its `trainable=`): `"bias"`
trains a layer's biases, `"weights"` its biases and every weight, a list of
output channels its biases and those channels' weights. Only dense,
convolution and depthwise layers train; `backward` passes deltas back
through every layer between them and the logits (the model's output, or the
input of a final softmax), which may be dense, convolution, depthwise,
average pool, max pool, MEAN, Relu or an addition of two equal tensors, and
the generator refuses anything else, as the C++ does. The trained values
live in `Trainable`, which `forward` reads; `backward` takes the logits'
deltas (-dL/dz in real units; `cross_entropy_deltas` writes them for a
softmax model) and takes one SGD step on every trained value through
`tinymind::int8::train`, in `train_value_type`: `"float"`, `"double"` or
`"qI.F"`, a `QValueRoundUp` of 16 or 32 bits (no floating point on the
target; a scale it would keep to fewer than 128 steps is refused). Every
tensor `backward` reads stays live in the arena to the end of the model, and
the delta scratch (`DELTA_SIZE` values) is planned as the arena is. The plan
and the checks are tinymind (C++)'s (`plan_training`, `plan_deltas`,
verbatim in `tinymind_model_codegen.py`), so `ARENA_BYTES` and `DELTA_SIZE`
are the C++ model's. It covers int8 activations and weights in the arena
form; with `activation_bits=16`, int4, palettes, streaming or
`weights_blob` it is refused, as by the C++ generator.

### Test-time adaptation (`adapt=`)

```python
ti.import_onnx_model("model_int8.onnx", "model.rs", "model", arena=True,
                     adapt=["c1_Conv", "dw_Conv", "pw_Conv"], adapt_pixel_step=4)
```

```rust
let mut calibration = model::Calibration::new();
for frame in &clean_frames {
    model::calibrate(&mut calibration, frame, &mut arena); // forward() that also measures
}
let targets = model::calibration_targets(&calibration); // keep (flash or RAM)
let mut adaptation = model::init_adaptation(&targets, 5); // EMA momentum 2^-5
let output = model::forward_adapted(&mut adaptation, &input, &mut arena, true);
```

The module recalibrates the named convolution and depthwise layers to a
drifting input on the device, as tinymind (C++)'s generator does with the same
option (its `adapt=`, through `tinymind::int8::QTtaAdapter`):
`calibrate` runs the model on a clean frame while measuring each adapted
layer's per-channel accumulator statistics, `calibration_targets` copies them
out, and `forward_adapted` runs the model with each adapted layer's
requantizers and biases corrected toward them. With `observe` true a call
first folds the frame into the running statistics (a scalar pass over every
`adapt_pixel_step`-th output pixel); with it false the frame runs on the
parameters as they are, at `forward`'s cost, so a device can observe one frame
in N. `reset_adaptation` goes back to the shipped parameters, and `forward`
still runs the model as shipped. An adapted layer keeps a requantizer per
channel. Only convolutions (1x1 ones included) and depthwise convolutions
adapt, not dilated or grouped ones; layer names are the records' or
sanitized ones. It covers int8 activations and weights in the arena form;
with `activation_bits=16`, int4, palettes, streaming, `weights_blob`,
`trainable=`, a detection step or an SVDF it is refused, as by the C++
generator (whose checks, `plan_adaptation`, are in
`tinymind_model_codegen.py` verbatim).

### Uncertainty (`uncertainty=`)

With `uncertainty=True` the module also has `model_uncertainty(&output) ->
Prediction`, as tinymind (C++)'s generator writes `modelUncertainty`:
the predicted `class` and its `uncertainty`, from
`tinymind::int8::uncertainty` (`max_prob_uncertainty` when the model ends in
a softmax, `margin_uncertainty` otherwise; `u8` for int8 outputs, `u16` for
16x8). A detection or ArgMax output, a per-cell softmax and an output of
fewer than two values are refused, as by the C++ generator. A threshold for
the score comes from `QScoreHistogram` on clean data, and `tools/uncertainty`
fits the temporal score's combiner.

### Reconstruction error (`reconstruction=`)

For an autoencoder, a model trained to copy its input, `reconstruction=True`
adds `model_reconstruction_error(&input, &output) -> u16`, as
tinymind (C++)'s generator writes `modelReconstructionError`: the root mean squared
error between the two, in 1/256 of a step of the output grid (whole steps
for 16x8), an anomaly score. `RECONSTRUCTION` is the
`tinymind::int8::QReconstructionError` it uses.

```rust
let output = model::forward(&input, &mut arena);
let score = model::model_reconstruction_error(&input, &output);
```

The graph's output must have its input's shape. A map of several channels
against a vector is refused, since the module keeps the map in NHWC order
and the vector in the graph's; so are a softmax or `ArgMax` output,
streaming and weight blobs. `reconstruction_scores()` in
`tinymind_model_codegen.py` (tinymind (C++)'s, unchanged) computes the same
scores on the host, for choosing a threshold.

## What it supports

Layers from the model's one input to its one output, where every layer reads
the model's input or an earlier layer's output (so a residual block's skip
connection too):

| ONNX (QDQ / QOperator) | Rust |
|---|---|
| `Conv` / `QLinearConv` (group 1, no dilation; explicit padding or `auto_pad` `SAME_*`) | `QConv2D` or `QConv2DPerChannel`; `QPointwiseConv2D` / `QPointwiseConv2DPerChannel` for a 1x1, stride 1, unpadded convolution |
| `Conv` / `QLinearConv` with group = channels = filters (depthwise) | `QDepthwiseConv2D` |
| `Conv` / `QLinearConv`, dilated or grouped (other groupings, a depthwise convolution with a depth multiplier) | `QConv2DGeneral` |
| `ConvTranspose` (QDQ; ONNX Runtime's QOperator form leaves it in float, which is refused) | `QConvTranspose2D` |
| `MaxPool` (same grid in and out; padded or `ceil_mode` too) | `QMaxPool2D`, with padding where a window runs past the input |
| `AveragePool` / `GlobalAveragePool` / `QLinearAveragePool` / `QLinearGlobalAveragePool`, `ReduceMean` over H and W (PyTorch's `x.mean((2, 3))`) | `QDepthwiseConv2D` with every tap weighing 64 (less for a window past 131,586 taps, so its sum fits an `i32`; past 8,421,504 taps the pool is refused), as tinymind (C++)'s importer records it: its requantizer divides by the window and moves to the output's grid in one rounding; a padded or `ceil_mode` pool with `count_include_pad = 0` becomes a padded `QAvgPool2D` |
| `Add` / `QLinearAdd` of two activations of the same shape | `QAdd`, parameters as tinymind (C++)'s `buildQAddParams` builds them |
| `Add` / `QLinearAdd` of a scalar or per-channel operand, a constant or an activation | `QAddBroadcast`, the operand repeated over the other |
| `Mul` / `QLinearMul` (element-wise, of a broadcast scalar or per-channel operand, or of a constant: a squeeze-and-excite gate) | `QMul` or `QMulBroadcast` |
| `Concat` / `QLinearConcat` of feature maps along the channels | one `QConcatSlice` per input on the output's grid, else `QConcatSliceRequantized` |
| `Gemm` / `QGemm`, `MatMul` / `QLinearMatMul`, with a bias `Add` / `QLinearAdd` after a `MatMul` folded in | `QDense` or `QDensePerChannel` |
| `Relu` fused into the layer before it (ONNX Runtime does this) | the requantizer's lower bound |
| a standalone `Relu` (same grid in and out) | `qrelu` |
| `Sigmoid` / `QLinearSigmoid`, `Tanh` | a 256-entry table (`apply_lut`), built as tinymind (C++)'s `buildQSigmoidLUT` / `buildQTanhLUT` build it |
| `HardSwish`, `HardSigmoid` (opset 13 exports hard-swish as `x * HardSigmoid(x)`: a table and a `Mul`) | the 256-entry table tinymind (C++)'s parser computes |
| `Gelu` (opset 20; exact or `approximate="tanh"`; below opset 20 torch writes `Erf` / `Tanh` arithmetic, refused) | the 256-entry table tinymind (C++)'s parser computes, as TensorFlow Lite's int8 GELU kernel builds it |
| `Elu` (any `alpha`) | a 256-entry table of ONNX Runtime's float results, rounded half to even: ONNX Runtime has no quantized Elu and leaves it in float between a `DequantizeLinear` and a `QuantizeLinear` |
| `Sub` (with a broadcast or constant operand on either side), `Max`, `Min` (operands on one grid), `PRelu`, `LeakyRelu` | `QSub` / `QSubBroadcast`, `QMinMaxBroadcast`, `QPRelu`, a table |
| `Pad` (H, W and the channels; a constant value) | `QPad2D` |
| `Resize` (nearest or bilinear, H and W) | `QResizeNearest2D` with ONNX Runtime's own index tables, `QResizeBilinear2D` |
| `Split`, `Slice` | one `QSlice` per output |
| `Transpose` | `QTranspose` |
| `MatMul` / `QLinearMatMul` of two activations (either broadcast over the batches) | `QBatchMatMul` |
| `ReduceMax`, `ArgMax` | `QReduceMax`, `QArgMax` |
| `Softmax` / `QLinearSoftmax` over a vector, as the last layer | `QSoftmax` (TFLite Micro's int8 softmax) |
| `Softmax` / `QLinearSoftmax` over the classes of each cell of a feature map, as the last layer (a FOMO model) | `QSoftmax` once per cell; with `fomo=N`, also `FomoDecoder` (`QFomoDecoder` for the model's grid, keeping `N` objects) and `FomoWorkspace` |
| `Flatten`, `Reshape` to 2D, `Identity` | no layer: a dense layer reads the feature map in place |

Vectors are values on the stack. Feature maps live in buffers declared at the
top of `forward`: a layer writes into a buffer of its output's shape whose map
no later layer reads, or a new one, and a table or `Relu` on a map that is not
read again rewrites it in place. A residual block keeps its skip tensor only
until the addition. (With `arena=True`, below, the maps share one planned byte
arena instead, as in the TFLite translator, which can need less memory when a
network passes through many shapes; those modules need Rust 1.88, while the
default ones build on the crate's 1.85.)

Anything else is refused with a `ValueError` naming the node, never skipped:
other operators, uint8 tensors, weight zero points other than 0, a softmax
over another axis than the last, a model with two inputs or outputs, with an
input that has no fixed size (only the batch may be open; `python -m
onnxruntime.tools.make_dynamic_shape_fixed` fixes the others), one that ends in a
flattened map or combines one with a dense layer's output (a module keeps a map's
channels last, ONNX first, so the order would differ) or one with a
layer whose output nothing reads, and a tensor requantized between two layers
(a layer must read its input in the grid the layer that wrote it wrote it
in). As tinymind (C++)'s code generator does, a dilated or grouped
convolution refuses `activation_bits=16`, `int4_conv`, `palette_bits` and
streaming, a transposed one `activation_bits=16` and streaming, and with
`activation_bits=16` a broadcast or constant `Add`, a `Mul`, a `Concat` and
the hard-swish, hard-sigmoid, GELU and ELU tables are refused.

Two results differ from ONNX Runtime's by design:

- A softmax's output is on TFLite's probability grid, scale 1/256 and zero
  point -128, which is what `QSoftmax` computes; ONNX Runtime quantizes it to
  1/255. The module's `OUTPUT_SCALE` says 1/256.
- ONNX Runtime requantizes in float and folds a `MatMul` + `Add` in two
  roundings, the module in integers and one, so a layer's output can differ
  from ONNX Runtime's by one step.

## Files

- `tinymind_import_onnx.py`: the importer (`import_onnx_model(model, out, name)`,
  or the command line above).
- `command_line.py`: the options that the ONNX and TFLite importers' commands share.
- `tinymind_model_codegen.py`: tinymind (C++)'s code generator's int4 and
  16x8 helpers, its arena planner (`plan_memory`), its streaming planner
  (`plan_stream`), its weight-blob writer, its training planner
  (`plan_training`, `plan_deltas`), its adaptation planner
  (`plan_adaptation`), its overlap rule (`overlap_displacement`) and its
  reconstruction-error helpers (`reconstruction_multiplier`,
  `reconstruction_scores`), verbatim (CI checks both ranges).
- `tinymind_qat.py`: tinymind (C++)'s int4 quantization-aware training for
  PyTorch models, verbatim (CI checks it still is).
- `example_digits.py`: writes `examples/common/onnx_digits_*_model.rs`, the
  models of tinymind (C++)'s `examples/onnx_digits_int8` (int8, int4,
  palettized, 16x8, and the int8 model in weight-blob form, all with
  `arena=True`) from the `.onnx` files that example commits, the two weight
  blobs it binds (`data/digits_int8.bin`, `data/digits_qat_int8.bin`), and
  `onnx_digits_reference.rs` from its `reference.hpp`.
- `models/*.onnx`: twenty-six small models, the first five the examples' (`cnn`: QDQ, per-channel
  weights, strided, pointwise and padded convolutions, tanh, sigmoid, softmax;
  `cnn_qop`: QOperator, per-tensor weights, sigmoid; `mlp`: a MatMul with a
  separate bias Add, tanh, softmax; `resnet` (QDQ, per-channel) and
  `resnet_qop` (QOperator, per-tensor, `QLinearSoftmax`): max pooling, a
  depthwise and a pointwise convolution added to the tanh of the block's
  input, a sigmoid, average and global average pooling), the other twenty-one
  tinymind (C++)'s test models of its layers: eight for
  convolutions, pools and activations (`se`: hard-swish,
  a squeeze-and-excite gate, element-wise, broadcast and constant `Mul`, a
  three-way `Concat`; `dilgroup`: dilated, grouped and depth-multiplier
  convolutions; `tconv`: transposed convolutions; `pools`: padded and
  `ceil_mode` max and average pools; `bcadd`: broadcast and constant `Add`;
  `maxpools`: padded max pools between layers the 16x8 form covers;
  `gelu` (QDQ) and `gelu_qop` (QOperator): GELU, exact and tanh, opset 20),
  seven for element-wise and layout operators (`elt0`, `elt1`, `elt2`: `Sub`, `Max`, `Min`, `PRelu`,
  `LeakyRelu` and tables, with maps, broadcast and constant operands;
  `layout` (QDQ) and `layout_qop` (QOperator): `Pad`, `Resize`, `Split`,
  `Slice`, `Transpose`; `attention` (QDQ) and `attention_qop` (QOperator):
  `MatMul` of two activations, one broadcast, and `ReduceMax`), a FOMO
  model (`fomo`, QDQ; `fomo_qop`, QOperator) two autoencoders (`ae`,
  and `ae_flat`, which `reconstruction=True` must refuse), and two with ELU
  (`elu`, QDQ; `elu_qop`, QOperator: alpha 1 and 0.5), built by
  `make_models.py` (needs torch and onnxruntime).
- `example_onnx.py`: writes `examples/common/imported_onnx_*_model.rs`
  (`--rust`), or tinymind (C++)'s header for a model plus a C++ forward pass
  over tinymind (C++)'s layers (`--cpp`), which `scripts/cpp/imported_onnx.cpp`
  runs. Four variants run the models with the options above (`cnn_int4`,
  `resnet_int4`, `cnn_16x8`, `resnet_qop_16x8`); for them `--cpp` runs
  tinymind (C++)'s own code generator, which writes the whole C++ model.
- `example_layers.py`: writes `tests/onnx_layers/*.rs`, five of those test
  models, `maxpools` with int16 activations
  (`maxpools_16x8`) the GELU models (`gelu`, QDQ, and `gelu_qop`,
  QOperator), the FOMO models (`fomo`, `fomo_qop`) the autoencoder
  with `reconstruction=True` (`ae`, and `ae_16x8` with int16 activations) and the
  ELU models (`elu`, `elu_qop`), each in the
  default and the arena form, the element-wise and layout models in the arena form only, four
  arena modules whose first layers run as a row-streamed stage (`row_stream`: `pools_rows` and `cnn_rows` at the length the planner picks,
  `pools_rows6` and `maxpools_rows5` at six and five layers), and ten int8 models in
  weight-blob form with their blobs (`<model>_blob.rs`, `.bin`;
  `pools_palette_blob` palettized too, `gelu_blob`, `elt1_blob`,
  `layout_blob`, `attention_blob`, `elu_blob`) (`--rust`), or tinymind (C++)'s code generator's
  `onnx_<model>.hpp` (and blob) for each (`--cpp`), which
  `scripts/cpp/onnx_layers.cpp` runs; `--refusals` runs models that
  `reconstruction=True` must refuse through both generators.
- `example_training.py`: writes `examples/common/on_device_training_*_model.rs`,
  the twelve trainable models of tinymind (C++)'s `examples/int8_on_device_training`
  (six methods, `f32` and Q12.20 deltas), from its digits model.
- `example_train.py`: writes `tests/onnx_train/*.rs`, seven trainable modules
  (`pools` in double and Q12.20, tinymind (C++)'s `onnx_digits_int8` model in
  float and Q12.20, its `tflite_digits_int8` model through the TFLite importer
  in double, `mlp` in Q16.16, a residual network in Q16.16) (`--rust`), or tinymind (C++)'s code
  generator's `train_<case>.hpp` for each (`--cpp`), which
  `scripts/cpp/onnx_train.cpp` runs.
- `example_adapt.py`: writes `tests/onnx_adapt/*.rs`, five adaptive modules
  (`pools` at pixel step 2, `gelu` from `gelu_qop`'s per-tensor
  convolutions, `gelu_mid` from its middle one, which overlaps its input, tinymind (C++)'s `onnx_digits_int8` model at step 3, its
  `tflite_digits_int8` model through the TFLite importer) (`--rust`), or
  tinymind (C++)'s code generator's `adapt_<case>.hpp` for each (`--cpp`),
  which `scripts/cpp/onnx_adapt.cpp` runs; `--refusals` runs bad `adapt=`
  options through both generators.
- `test_onnx.py`: checks the example modules against ONNX Runtime and the
  importer's refusals (needs onnxruntime and cargo).

## How it is checked

- `scripts/compare-with-cpp.sh` runs the five example models through
  tinymind (C++)'s own importer and its int8 layers (each wired to the layers
  its record names) and compares the output with `examples/imported_onnx.rs`
  byte for byte (16 inputs per model), regenerates the five committed modules
  and compares them, and checks that the parser here is tinymind (C++)'s, line
  for line. The four variants run through tinymind (C++)'s own code generator
  with the same options, whole models, and must give the same outputs (int8
  inputs for the int4 models, int16 inputs for the 16x8 ones); their modules
  are regenerated and compared too, and the code generator's helpers here
  must be tinymind (C++)'s, line for line.
- `scripts/compare-with-cpp.sh` also builds tinymind (C++)'s
  `onnx_digits_int8` example, whose models its own code generator wrote (one
  bound from its committed weight blobs, which the Rust example binds too), and compares its stdout and four CSV files (classes for all 1,797
  test digits, logits, the arena plan, the summary) with
  `examples/onnx_digits_int8.rs`, which runs the arena modules written here
  from the same `.onnx` files: byte-identical. It regenerates the modules and
  compares them. Planted defects in the arena back end (no in-place
  placement, the in-place addition's operands swapped, 16x8 offsets in bytes
  instead of elements) fail `tests/onnx_digits_golden.rs`. `tests/imported_onnx_golden.rs` checks the example against the C++
  output in `cargo test`.
- `scripts/compare-with-cpp.sh` runs the test models (all but `ae_flat`, which
  must be refused) through tinymind (C++)'s own code generator and traces every layer's output (its
  size, distinct values and hash) through the generated `forward()`'s hook,
  16 inputs per model; `tests/onnx_layers_golden.rs` runs the modules written
  here, requires the default and arena forms to agree, traces the arena form
  through its hook, and must print the same (`tests/golden/onnx_layers/`).
  The 50 modules and eleven blobs are regenerated and compared. Planted defects in the back
  end (dilation height and width swapped, a transposed convolution's top
  padding dropped, pool padding in the wrong order, a constant operand
  reversed, a `Mul`'s zero points swapped, a requantized concatenation slice
  with zero point 0, a copied slice one channel early) each fail it. The
  int8 models also run in weight-blob form on both sides, each bound from the
  blob its own generator wrote; the blobs must be the same bytes, and the
  traces the C++'s. Planted defects in the blob form (an addition's shifts
  swapped, a field read 4 bytes late, the palette table stride one short,
  nested weight dimensions reversed) each fail it.
- `scripts/compare-with-cpp.sh` runs the seven trainable cases through
  tinymind (C++)'s own code generator with `trainable=`: four steps each of
  `forward`, the logits' deltas (drawn, or softmax cross-entropy) and
  `backward`, hashing the output, the whole delta scratch and every trained
  array after each step; `tests/onnx_train_golden.rs` runs the modules
  written here and must print the same (`tests/golden/onnx_train/`). The seven
  modules are regenerated and compared. Planted defects in the trainable back
  end (a residual tensor's deltas overwritten instead of summed, the clamp
  mask dropped, a channel list missing its first entry, the softmax
  probability doubled, the kept tensors not kept in the arena, MEAN's deltas
  added to stale ones) each fail it.
- `scripts/compare-with-cpp.sh` runs the five adaptive cases through
  tinymind (C++)'s own code generator with `adapt=`: four clean frames
  through `calibrate` and `forward`, the targets, eight drifting frames
  through `forward` and `forward_adapted` (observing three in four), then a
  reset, hashing the outputs, the targets and each adapter's requantizers,
  biases and running statistics; `tests/onnx_adapt_golden.rs` runs the
  modules written here and must print the same (`tests/golden/onnx_adapt/`).
  The five modules are regenerated and compared, and 14 bad `adapt=` options
  must be refused by both generators with the same message. Planted defects
  in the adaptive back end (the update dropped, `observe` ignored, the
  momentum one off, the requantizers or the biases not adapted, the
  calibrator's pixel step ignored) each fail it. The drift study of the
  `onnx_digits_int8` example (`--drift`) is compared byte for byte too.
- `test_onnx.py`: on the same inputs, every output of `onnx_cnn_qop` and
  `onnx_resnet` is within one step of ONNX Runtime's (46 of 48 and 61 of 64
  equal), and the softmax models' probabilities are within 1.5/256 of ONNX
  Runtime's. It also builds a model that requantizes a tensor between two
  layers, one with a second output and one with a layer nothing reads, and
  checks that the importer refuses all three.
- Planted defects in the back end (per-channel requantizers in reverse order,
  the activation table's zero points swapped, the softmax built from the
  output scale, the addition's operands swapped, its left shift 19 instead of
  20, a table applied in place to a map read again later, the copy before it
  dropped, buffers reused after a map's first read instead of its last) and in
  the parser (no NHWC reordering of the dense weights after a Flatten) each
  fail both checks; so do, for the variants, the int16 addition's left shift
  16, the int16 tables not clamped to the output's range, the 64-bit
  requantizers without the int16 grid's bounds, an int4 layer reading its
  input at zero point 0, and the 16x8 input grid left at the int8 scale.
  `ci/panic-never` links all nine modules' `forward` with no reachable panic,
  and the digits modules' (int8, int4, palettized, 16x8, weight-blob) (a planted short arena slice fails the
  link).
