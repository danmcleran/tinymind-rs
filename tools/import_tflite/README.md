# TFLite importer and translator

Two tools that turn an int8 (or, the importer, a 16x8) TensorFlow Lite model into a Rust module for the
`tinymind` crate, integer-only and `no_std`:

- `tinymind_import_tflite.py`, the **TFLite importer**: a port of
  tinymind (C++)'s [`apps/import_tflite`](https://github.com/danmcleran/tinymind/tree/master/apps/import_tflite).
  It writes the model into one activation arena planned by tinymind (C++)'s
  planner, and computes what TensorFlow Lite for Microcontrollers (TFLite
  Micro) computes, bit for bit, when TFLite Micro is built with double
  rounding (see [Rounding](#rounding)). Use this one.
- `tflite_translator.py`, the **TFLite translator**: a port of tinymind (C++)'s
  MLPerf benchmark translator. The board benchmark's MLPerf Tiny
  keyword-spotting and ResNet-8 models come from it.

and, beside them, `tinymind_import_frontend.py`, the **audio front end
importer** (see [The audio front end importer](#the-audio-front-end-importer)).

## The TFLite importer

Needs Python 3.10+ and numpy; `tflite_flatbuffer.py` (tinymind (C++)'s,
unchanged) reads the flatbuffer without TensorFlow:

```bash
python3 tools/import_tflite/tinymind_import_tflite.py model.tflite model.rs model
```

```rust
mod model;

let mut arena: model::Arena = [0; model::ARENA_BYTES];
let y = model::forward(&input, &mut arena); // &model::Input -> model::Output
```

`Input` is the model's input without the batch axis: a feature map
`[[[i8; C]; W]; H]` (NHWC, TFLite's layout) or a vector, on the grid
`INPUT_SCALE` / `INPUT_ZERO_POINT`; the output is on `OUTPUT_SCALE` /
`OUTPUT_ZERO_POINT`. A model with a float input or output (QUANTIZE first,
DEQUANTIZE last) is imported from the int8 tensors behind them, so the caller
quantizes the input with those constants. The module also exports the plan:
`ARENA_BYTES`, `ARENA_ALIGNMENT`, `BUFFERS`, `UNSHARED_BYTES`,
`PEAK_LIVE_BYTES`, `LAYER_NAMES`, `WEIGHT_BYTES` and `INPUT_LAST_READER`. Its arena views use `as_chunks`, which needs Rust 1.88 (the
crate itself needs 1.85); with `--no-arena` it builds on 1.85.

These flags change the module. All but the first three are the ONNX importer's too, whose
[README](../import_onnx/README.md) describes them in full:

| Flag | What it does |
|---|---|
| `--no-arena` | `forward(&Input) -> Output` with local buffers |
| `--streaming` | A model over a window of frames runs one new frame per call ([below](#streaming)) |
| `--decode-luts` | Weights that the model keeps LUT-compressed become plain int8 instead of palettized |
| `--int4-dense`, `--int4-conv` | Those layers' weights as packed int4. The result no longer matches TFLite Micro bit for bit |
| `--palette-bits N` (1 to 7) | Every weight layer as `N`-bit indices into int8 value tables, one per output channel. It still matches TFLite Micro when every channel has at most 2^N distinct codes; otherwise each channel's codes are clustered first |
| `--palette-per-tensor` | One value table per layer |
| `--weights-blob` | No trained value in the module: `bind_weights(&blob)` checks a weight blob (`tinymind::int8::weight_blob`) and fills the `Params` that `forward` takes |
| `--blob FILE` | Where that blob goes (default: the module's path with `.bin`) |
| `--model-version N` | The version in the blob's header |
| `--blob-for HASH` | Writes only the blob, and refuses a model whose architecture does not have that `LAYOUT_HASH` |
| `--train LAYER=WHAT` | Trains the layer on the device ("On-device training"). `WHAT` is `bias`, `weights` or a list of output channels, such as `0,3`. Repeatable |
| `--train-value-type T` | The type of the deltas: `float` (default), `double` or `qI.F`, such as `q12.20` |
| `--adapt LAYER[,LAYER...]` | Adapts convolution or depthwise layers to a drifting input ("Test-time adaptation"). Repeatable |
| `--adapt-pixel-step N` | Takes the statistics from every `N`-th output pixel |
| `--no-overlap` | Every layer's output stays apart from its input in the arena. By default a convolution or pool may write over an input that nothing reads later ("One planned arena") |
| `--overlap-all` | Depthwise and pointwise layers may do so too, in bands of `--overlap-band-rows N` output rows |
| `--row-stream [N]` | The first `N` layers, or as many as give the smallest arena, run as one stage whose inner activations live only in windows of rows. The importer prints the stage and its windows |
| `--uncertainty` | Adds `model_uncertainty(&output) -> Prediction` ("Uncertainty") |
| `--fomo N` | Adds `FomoDecoder`, which finds at most `N` objects in a per-cell class map |
| `--reconstruction` | For an autoencoder: adds `model_reconstruction_error(&input, &output)` ("Reconstruction error") |

Weight blobs and their layout are tinymind (C++)'s, byte for byte. A model that is refused,
damaged or missing ends the command with one line; `TINYMIND_TRACEBACK=1` shows where it was
refused. In Python, `import_tflite_model` takes the same options as arguments.

Everything from `from __future__` to the end of `model_io` is tinymind (C++)'s
code, unchanged: TFLite Micro's integer arithmetic (requantizer multipliers
from the float scales in double, the fused activation clamps, MEAN's
multiplier with 1/area folded in, LOGISTIC and TANH evaluated in TFLite Micro's
fixed point into 256-entry tables) and the parser, which turns the model into
the layer records the ONNX importer produces. The ONNX importer's Rust back
end (`tools/import_onnx`) writes the module from them, with the arena planner
of tinymind (C++)'s code generator.

| TFLite operator | Becomes |
|---|---|
| `CONV_2D` (SAME or VALID padding, strides) | `QConv2D` / `QConv2DPerChannel`, or `QPointwiseConv2D...` for a 1x1 stride-1 unpadded one |
| `DEPTHWISE_CONV_2D` (depth multiplier 1) | `QDepthwiseConv2D` |
| `CONV_2D` / `DEPTHWISE_CONV_2D` with dilation, groups (a filter depth that divides the input's) or a depth multiplier above 1; the `SPACE_TO_BATCH_ND` -> convolution -> `BATCH_TO_SPACE_ND` the converter writes for a Keras dilated convolution | `QConv2DGeneral` |
| `TRANSPOSE_CONV` (a constant or run-time-computed output shape, SAME or VALID, an optional bias) | `QConvTranspose2D` |
| `FULLY_CONNECTED` | `QDense`, or `QDensePerChannel` for per-channel weights; on a sequence or a map (a Keras `Dense` on `[1, T, C]`), a 1x1 convolution over its rows |
| `ADD` (same shapes) | `QAdd`, in place over an input that dies there |
| `ADD` with a constant (scalar or channel vector) or a broadcast `[1, 1, 1, C]` operand | `QAddBroadcast` |
| `MUL` element-wise | `QMul` |
| `MUL` by a constant scalar (Keras' `hard_sigmoid`) or a `[1, 1, 1, C]` channel vector (a squeeze-excite gate) | `QMulBroadcast` |
| `CONCATENATION` along the channels | one `QConcatSlice` per input (`QConcatSliceRequantized` for an input on another grid) |
| `HARD_SWISH` | a 256-entry table of TFLite Micro's int16 fixed-point results |
| `GELU` (exact or `approximate`; int8 only) | a 256-entry table as TensorFlow Lite's int8 GELU kernel builds it (TFLite Micro has no GELU kernel) |
| `MAX_POOL_2D`, `AVERAGE_POOL_2D` (VALID or SAME) | `QMaxPool2D`, with a table after it for a fused activation that clamps; `QAvgPool2D`, or `QGlobalAvgPool2D` over the whole map; a padded window covers its input taps only, and an average divides by their count, as TFLite Micro's do |
| `MEAN` over height and width, or over other neighboring axes with only 1s before them (Keras' `GlobalAveragePooling1D`) | TFLite Micro's integer mean: the window sum through one requantizer; past 8,421,504 positions (65,536 at 16x8), where TFLite Micro's 32-bit sum can overflow, the sum and the requantizer are 64-bit |
| `SOFTMAX` (the model's output) | `QSoftmax`, with the model's beta |
| `LOGISTIC`, `TANH` | a 256-entry table of TFLite Micro's results |
| `RELU` | `qrelu` when input and output share a grid, otherwise a 256-entry table of TFLite Micro's results |
| `RELU6` | a 256-entry table of TensorFlow Lite's results; TFLite Micro's kernel does not rescale, so it is wrong when the grids differ |
| `TILE` along one axis that has size 1 or only 1s before it (Keras' `UpSampling1D` and `UpSampling2D`) | `QResizeNearest2D`; TFLite Micro has no `TILE` |
| `RESHAPE`, `SQUEEZE`, `EXPAND_DIMS` between sizes that the model fixes | nothing: the output is the input |
| `QUANTIZE` / `DEQUANTIZE` at a float input / output | dropped (see above) |
| `SHAPE` arithmetic feeding a `RESHAPE` (Keras' Flatten) | ignored |
| `SUB` (same shapes, or a constant or broadcast operand on either side) | `QSub` / `QSubBroadcast` |
| `MAXIMUM`, `MINIMUM` (same grid on both sides) | `QMinMaxBroadcast` |
| `LEAKY_RELU` | a 256-entry table of TFLite Micro's results |
| `DEQUANTIZE` -> `ELU` -> `QUANTIZE` (how TFLiteConverter writes an ELU, which has no int8 form; int8 only) | one 256-entry table of TFLite Micro's results; refused if another operator reads either float tensor |
| `PRELU` (one slope per channel, per element or for the whole tensor) | `QPRelu` |
| `PAD`, `PADV2` (height, width and channels; PADV2's constant value) | `QPad2D` (`forward_channels` for a channel pad) |
| `REDUCE_MAX`, `ARG_MAX` along one axis | `QReduceMax`, `QArgMax` (the model's output as int8 indices) |
| `RESIZE_NEAREST_NEIGHBOR`, `RESIZE_BILINEAR` (every mode TFLite Micro runs) | `QResizeNearest2D`, `QResizeBilinear2D` |
| `SPLIT`, `SPLIT_V`, `SLICE`, `STRIDED_SLICE` | one `QSlice` per output |
| `TRANSPOSE` | `QTranspose` |
| `BATCH_MATMUL` (of two activations, or by a constant) | `QBatchMatMul` |
| `UNIDIRECTIONAL_SEQUENCE_LSTM` (a Keras LSTM) | `QLstmSequence` |
| `SVDF` | `QSvdf`, its history in the module's `State` (below) |
| `TFLM_DECODE` (TFLite Micro's compression tool, LUT method) | decoded on the host; compressed weights run palettized (below) |

with the fused activations `NONE`, `RELU`, `RELU6` and `RELU_N1_TO_1`, which
become the clamps of the layer's requantizers. Anything else is refused with
an error naming the operator.

### A fixed batch size

Every size but the batch's has to be fixed. The converter writes a size that it does not know
as 1, and as -1 in the tensor's shape signature, so a model with one is refused. A Keras model
whose batch size is open can compute shapes when it runs (`UpSampling2D`, a `Reshape` with a
free size, a dense layer on a sequence), which leaves such sizes inside the model. Give it a
batch of 1, which fixes every size. For a model that is already trained:

```python
x = tf.keras.Input(batch_shape=(1, *model.input_shape[1:]))
converter = tf.lite.TFLiteConverter.from_keras_model(tf.keras.Model(x, model(x)))
```

A new model can say so itself: `tf.keras.Input(shape, batch_size=1)`.

A model **compressed by TFLite Micro's tool**
(`tflite_micro.compression.compress`, LUT method) stores a constant as
packed indices into value tables, with a `TFLM_DECODE` operator that rebuilds
it in TFLite Micro's arena before the layer that reads it. The importer
decodes every `TFLM_DECODE` output on the host, as TFLite Micro's
`DecodeStateLut` does (1- to 7-bit indices, a table per channel or one per
tensor, biases included), as tinymind (C++)'s importer does. A
`CONV_2D`, `DEPTHWISE_CONV_2D` or `FULLY_CONNECTED` whose weights were
compressed runs palettized (`QConv2DPalettized`, `QDepthwiseConv2DPalettized`,
`QDensePalettized`) at the tool's index width, one table per output channel
or one per layer as the tool wrote them: the module's weights take the bytes
of TFLite Micro's compressed tensors, and its outputs are TFLite Micro's on
the compressed model. A palettized convolution reads its whole input once per
filter, so it never writes over its input in the arena; `--decode-luts`
(`lut_palettes=False`) stores the decoded int8 weights instead, more flash
but a smaller arena. Weight blobs, streaming, int4, training and adaptation
take the decoded weights too. Huffman and pruning compression are refused
(the tool implements only the LUT method), and so is a tensor compressed
along another axis than the one TFLite Micro's kernel decodes it along (one
table for a tensor with a scale per channel, or tables along a
convolution's last axis), since TFLite Micro then runs other weights than
were encoded.

A model with an `SVDF` layer is **stateful**: the module has a `State` that
holds each SVDF's history between frames, which the caller owns and passes
to `forward(&input, &mut state, &mut arena)` (and to `forward_with_hook` and
`forward_layer`), and a `reset` that writes TFLite Micro's initial state.
These layers run in the arena form only.

A **16x8 model** (TFLite's
`EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8`: int16
activations with zero point 0, int8 weights, int64 biases, or int32 ones) is
imported as such, as tinymind (C++)'s importer does, and matches TFLite
Micro bit for bit (with int32 biases, unless a sum overflows 32 bits in TFLite
Micro, which the importer warns about; here it is held at the end of the
range): the module uses `tinymind::int16x8` with the model's own
grids, clamps, biases and requantizers (`CONV_2D`, `DEPTHWISE_CONV_2D` and
`FULLY_CONNECTED` with an `i64` accumulator, or `int16x8::acc32` with an
`i32` one for int32 biases; `MAX_POOL_2D`, `AVERAGE_POOL_2D`, `MEAN`, `ADD`,
`RELU`), TFLite Micro's int16 `LOGISTIC` and `TANH` (`sigmoid_int16`,
`tanh_int16`) and its int16 `SOFTMAX` (`QSoftmax::forward_micro`). `Input`
and the arena hold `i16`. A depthwise convolution with int32 biases is
refused (TFLite Micro reads them as int64), and so are GELU, ELU, hard-swish,
`MUL`, `CONCATENATION`, broadcast or constant `ADD`, palettes, weight blobs
and streaming in a 16x8 model. A dilated or grouped convolution, or one with a
depth multiplier above 1, takes no 16x8, int4, palette or streaming.

An **SSD detector** that ends in TensorFlow Lite's
`TFLite_Detection_PostProcess` (a box head and a class head, each behind a
`DEQUANTIZE`, and the float anchors; fast or regular non-maximum
suppression) is imported as tinymind (C++)'s importer imports it, and
matches TFLite Micro bit for bit: the last layer is a
`tinymind::int8::detection::QDetectionPostProcess` with the anchors and the
box-decoding tables as constants, and `forward(&input, &mut arena, &mut
scratch)` returns its `QDetections` (`Output`; at most `MAX_DETECTIONS`
boxes, classes and scores). The detection step's working state,
`DetectionScratch`, is the caller's: tinymind (C++)'s model.hpp places it in
the arena, which safe Rust cannot, so `ARENA_BYTES` here leaves it out.
Heads joined along the anchors (a `CONCATENATION` along axis 1 of two
feature maps' heads) are supported. The importer refuses, as the C++ one
does, a model with more than one class per detection in the fast form, or an
anchor that some int8 box encoding would decode to an empty or non-finite box,
because of the anchor or of the operator's scales (which TFLite Micro rejects);
detection needs the arena form and int8 activations.

A **FOMO model**, whose last layer is a softmax over
the classes of each cell of a feature map (background first), is imported
with that softmax run cell by cell. `--fomo N` (`fomo=N`) also writes
`FomoDecoder`, a `tinymind::int8::QFomoDecoder` for the model's grid and
classes keeping the `N` strongest objects, and `FomoWorkspace`, the work
space it needs: `FomoDecoder { threshold, min_cells, connect_diagonals
}.decode(&output, &mut detections, &mut workspace)` gives each object's class,
score, cell count and centroid. A softmax over more than one row excludes
streaming, training, adaptation and 16-bit activations, as in tinymind (C++).

Every arena module also has a `Hook` trait, called by `forward_with_hook`
before and after every layer with the layer's output (its grid in
`LAYER_OUTPUT_SIZES`, `LAYER_OUTPUT_SCALES`, `LAYER_OUTPUT_ZERO_POINTS`), to
time layers or trace activations, and `forward_layer(i, &input, &mut arena,
&mut output)`, which runs one layer, so inference can be spread across the
ticks of a scheduler. `forward` passes `NoHook`, which compiles away. These
come from the ONNX importer's back end, so its arena modules have them too.

### Limits of a weight layer's sum

A weight layer adds up in an `i32`, as TFLite Micro's does. The importer bounds
that sum from the layer's own weights, zero point and bias, and refuses a layer
whose sum some input could overflow (about 66,000 inputs of full-scale
weights). The crate itself refuses more than 65,793 products of an int8 weight
and an input per sum, whatever the weights are, so the generated module of a
layer past that does not compile, even where the importer's bound accepts it. A 16x8 layer with `i32` biases reaches the limit much sooner, from
517 inputs of full-scale weights; it gets a warning, since ordinary inputs stay
within it. Past it the sum is held at the end of the range, where TFLite Micro's
wraps (tinymind (C++) holds it too). An `SVDF` with an int16 state multiplies it by int16 time weights, so
three full-scale frames of history can pass an `i32`. That sum is held in the
same way; the importer warns once per model. An `SVDF` with an int8 state whose
zero point is not 0 can also take a new history entry out of the int8 range,
even in an ordinary model. The entry is held at the end of the range, where
TFLite Micro's wraps, so the outputs then differ from TFLite Micro's; the
importer warns about a model that can reach it. A `QLstmSequence` gate's sum of
products and bias is held too, where TFLite Micro's wraps; only a bias close to
2^31 can cause that.
The ONNX importer does the same for its layers. It also refuses a bias that does
not fit an `i32` in its layer's grid. Both refuse an int4 layer whose bias,
larger in the int4 grid, or sum no longer fits; keep that layer int8.

### Rounding

TFLite Micro rescales an `i32` accumulator by a multiplier and a shift. Until
2026-12-16 it rounded twice by default, once after the multiplication and once
after the shift. [tflite-micro #3933](https://github.com/tensorflow/tflite-micro/pull/3933)
made it round once. This crate, like tinymind (C++), rounds twice by default, so "equal
to TFLite Micro's" in this repository means a TFLite Micro built that way:

- the pip package up to `tflite-micro==0.dev20261214014540`;
- its source before that change, or later source built with
  `TFLITE_SINGLE_ROUNDING=0` (Makefile), `-DTFLM_SINGLE_ROUNDING=OFF` (CMake)
  or `--//tensorflow/lite/micro:with_single_rounding=False` (Bazel).

To match a TFLite Micro that rounds once, compile your program with
`--cfg tinymind_single_rounding`, for example in its `.cargo/config.toml`:

```toml
[build]
rustflags = ["--cfg", "tinymind_single_rounding"]
```

If that file already has `rustflags` under `[target.<name>]`, as the starter firmware's
has, add the two there: Cargo reads only one of the lists. A `RUSTFLAGS` environment
variable replaces both.

The flag holds for the whole program, and the importer has no option for it. Two
constants can depend on the rounding: the table of a `LEAKY_RELU`, and the multiplier of
an int8 softmax whose input scale, times its beta, is 16 or more. Where they do, the generated module holds
both and picks one with `int8::SINGLE_ROUNDING`. A weight blob holds one set, for two
roundings, so a module with such a layer and a weight blob does not compile with the
flag. A module generated by version 0.9.0 or earlier holds only that set too, without a
check, so generate it again. The audio front end is the same either way.

To compare with TFLite Micro, install a package in a virtual environment with Python
3.12. The last one that rounds twice is:

```bash
pip install numpy tflite==2.18.0 flatbuffers==25.12.19 tflite-micro==0.dev20261214014540
```

For one that rounds once, take `tflite-micro==0.dev20261217182104` and run
`test_import_tflite.py --single-rounding`, which builds this crate and tinymind (C++)
that way. All of its models then give TFLite Micro's outputs. (Without the option, 19 of
the 33 models that it had at version 0.4.10 gave at least one different output.)

### Streaming

With `--streaming`, a model whose layers slide along one axis (time) with
stride 1 and no padding there runs one new frame per call, as the
`--streaming` option of tinymind (C++)'s importer does:

```rust
let mut state: model::State = [0; model::STATE_BYTES];
let mut arena: model::Arena = [0; model::ARENA_BYTES];
model::reset(&mut state);
for frame in frames {                 // &model::Frame: FRAME_SIZE values
    let y = model::step(frame, &mut state, &mut arena);
    // from the RECEPTIVE_FRAMES-th frame on, y is the whole-window
    // model's output for the window ending at this frame, bit for bit
}
```

The state keeps, between calls, the last frames of every tensor that a layer
reads several frames of; each call computes one frame per layer. The plan
(`plan_stream`) is tinymind (C++)'s code generator's, unchanged.
`step_with_hook` takes a hook. The module exports `FRAME_SIZE`, `Frame`,
`STATE_BYTES`, `State`, `WINDOW_FRAMES`, `RECEPTIVE_FRAMES` and `reset`, and
has no `forward_layer`, as tinymind (C++)'s streaming model has none. It needs
the arena form and int8 weights: `--streaming` with `--no-arena` or `--int4-*`
is refused, and so is a model that strides or pads along time, or whose
softmax covers more than one frame.

### How it is checked

- `examples/tflite_digits_int8.rs` runs tinymind (C++)'s Keras digits model,
  imported from the `.tflite` file that example commits: all 17,970 outputs on
  the test set equal TFLite Micro's, and its output files are byte-identical to
  the C++ example's (`scripts/compare-with-cpp.sh`, and
  `tests/tflite_digits_golden.rs`).
- `test_import_tflite.py` builds small int8 models with `tflite_build.py` that
  use every operator and fused activation above (stride 2, SAME and VALID
  padding, per-channel and per-tensor weights, MEAN with and without kept
  dimensions, a softmax with beta 0.5, float inputs and outputs, clamps that
  cut), imports each with this importer (arena and local-buffer forms) and
  with tinymind (C++)'s, whose `model.hpp` it builds with g++, and requires
  every output byte to be equal. With the `tflite-micro` package installed
  (TFLite Micro's Python interpreter; its wheels need Python 3.12, and it must
  be a build that rounds twice, or one that rounds once with
  `--single-rounding`, see [Rounding](#rounding)) it also
  requires TFLite Micro's outputs, as tinymind (C++)'s own test does (locally:
  CI has no Python 3.12). TensorFlow Lite's reference kernels (LiteRT) are not
  the reference: on these models its per-channel `FULLY_CONNECTED` rounds one
  output differently from TFLite Micro. Planted mistakes (a clamp dropped from
  a per-channel requantizer, an average pool or an addition, MEAN's zero point
  added instead of subtracted, the softmax's beta ignored) each fail it;
  ignoring the parser's LOGISTIC / TANH tables for tinymind (C++)'s float-built
  ones passes, because the two agree on every grid tried (444).
- `test_random_models.py` imports random TFLite and ONNX graphs with these
  importers and with tinymind (C++)'s, and compares every layer's output and
  the arena. It also runs the models in TensorFlow Lite's reference kernels and
  ONNX's reference evaluator and compares the outputs (`tests/README.md` has the
  rules). Each model comes from its seed alone: a failure names the seed, and
  `--seed S --models 1 --keep DIR` repeats it. Use `--seed` and `--models` to
  try others after a change of an importer.
- `test_random_forms.py` does the same for the streaming, trainable and adaptive
  modules of random TFLite models: every step's output, the deltas and the trained
  values equal tinymind (C++)'s.
- `examples/tflite_mobilenet_v3_int8.rs` runs tinymind (C++)'s 30-layer
  MobileNetV3 (hard-swish, two squeeze-excite gates, stride-2 and 5x5
  depthwise convolutions with SAME padding, a residual add) from its
  committed `.tflite` file: all 17,970 outputs equal TFLite Micro's, and its
  output files, the gates its hook records among them, are byte-identical to
  the C++ example's (`tests/tflite_mobilenet_v3_golden.rs`).
- `examples/tflite_fomo_digits_int8.rs` runs tinymind (C++)'s FOMO digit
  detector from its committed `.tflite` file (imported with `fomo=10`) on 600
  scenes: every scene's outputs equal TFLite Micro's, the decoder's detections
  count as on TFLite Micro's outputs, and the output files are byte-identical
  to the C++ example's (`tests/tflite_fomo_digits_golden.rs`).
- `examples/tflite_autoencoder_digits_int8.rs` runs tinymind (C++)'s digit
  autoencoder from its committed `.tflite` file (imported with
  `reconstruction=True`) on 4,500 normal, unseen and damaged digits: every
  output equals TFLite Micro's, each set's reconstruction errors add up to the
  reference's, and the output files are byte-identical to the C++ example's
  (`tests/tflite_autoencoder_digits_golden.rs`).
- `examples/tflite_ecg_int8.rs` runs tinymind (C++)'s heartbeat classifier (two
  slices of the input, convolutions, dense layers and a concatenation) from its
  committed `.tflite` file: every output equals TFLite Micro's on the 60
  committed heartbeats, and the output files are byte-identical to the C++
  example's (`tests/tflite_ecg_golden.rs`).
- `examples/tflite_eegnet_int8.rs` runs tinymind (C++)'s EEGNet (ELU, average
  pools, depthwise convolutions of 43 and 16 samples) in two layer orders from
  its committed `.tflite` files: every output of both equals TFLite Micro's on
  the 20 committed trials, and the output files are byte-identical to the C++
  example's (`tests/tflite_eegnet_golden.rs`).
- `examples/tflite_streaming_int8.rs` runs tinymind (C++)'s streaming fault
  detector both ways from its committed `.tflite` file: all 1,536 outputs of
  `step` and of `forward` equal TFLite Micro's, and the output files are
  byte-identical to the C++ example's (`tests/tflite_streaming_golden.rs`).
- `test_import_tflite.py` also compares every layer's output, through the
  hooks, with tinymind (C++)'s, checks `forward_layer` against `forward`, and
  streams two models (time along height and along width) frame by frame,
  against tinymind (C++)'s `step` and against `forward` over each window.
  Planted mistakes (a history slid one value short, the state reset to 0
  instead of the zero point, a hook given the previous layer's output,
  `forward_layer` skipping a layer) each fail it. Each of the thirteen
  non-streaming int8 models is also imported with 2-bit palettized weights (per
  tensor for the MLP) and compared, layer by layer, with tinymind (C++)'s
  importer given the same options; ignoring `--palette-per-tensor` fails it.
  Each is also imported with `--weights-blob` (the CNN palettized too): our
  blob must be the bytes tinymind (C++)'s importer writes, and the module
  bound from it must give every layer's output of tinymind (C++)'s blob
  model. A planted zero point in the blob form's MEAN or RELU fails it.
- `test_import_tflite.py` also checks tinymind (C++)'s operators
  against tinymind (C++)'s importer and TFLite Micro: two LSTM models
  (stacked Keras LSTMs with the slices around them; a clipped cell) and five
  SVDF models (int8 and int16 state, ranks 1 to 3, a chain of two), run as
  one stream from `reset`, plus `elementwise`, `constants`, `resizes` and
  `layout` models and their blob and palettized forms. Every arena module's
  `ARENA_BYTES` must equal tinymind (C++)'s `kModelArenaSize`, and four models
  are also imported with `--overlap-all` at band heights 1 and 2. Every int8
  model whose first layers can stream (`pools`, `strided`, `onechan`,
  `constants`, `overlap`, `fomo`, `elu`) is also imported with `--row-stream` at
  each stage length and at the planner's pick, and must give the outputs and
  arena of tinymind (C++)'s importer given the same option and the plain
  model's outputs; nine bad `row_stream=` options must be refused with
  tinymind (C++)'s message, `row_stream=True` on a model with nothing to
  stream must leave it without a stage on both sides, and the option without
  the arena must be refused. Planted
  mistakes (the LSTM's cell clip ignored, no `reset`, a PReLU's requantizers swapped, a pad's
  front and back swapped, a resize's half-pixel flag dropped, an overlapped
  band's input split one row late) each fail it.
- `test_import_tflite.py` also compresses four models with TFLite Micro's
  tool (every weight tensor clustered to 2 to 4 bits, per channel or per
  tensor, biases too in two of them) and checks each against
  tinymind (C++)'s importer and TFLite Micro running the compressed model, palettized,
  with `lut_palettes=False` and in weight-blob form: every output and every
  layer's output identical, `ARENA_BYTES` equal to tinymind (C++)'s, and the
  palettized module's `WEIGHT_BYTES` equal to the bytes of TFLite Micro's
  compressed tensors. The two layouts TFLite Micro would decode otherwise
  must be refused. Planted mistakes (the compressed layers left as int8, one
  table per channel where the tool wrote one per tensor, `lut_palettes=False`
  ignored) each fail it. This part needs tflite-micro.
- The ONNX importer's `tests/onnx_layers_golden.rs` checks the back end's
  records of tinymind (C++) (general and transposed
  convolutions, padded pools, broadcast operations, concatenation,
  hard-swish, GELU, and v24.0's elementwise and layout operators), which the
  TFLite front end shares.
- `test_import_tflite.py` builds two SSD detectors with `tflite_build.py`
  (a one-map model with a background column and fast NMS, 288 anchors; a
  two-map model whose heads are joined along the anchors, regular NMS with a
  per-class limit, 360 anchors), imports each with this importer and with
  tinymind (C++)'s, and compares every detection (count, box bit patterns,
  class, score bits) on 24 inputs: equal to tinymind (C++)'s model.hpp and,
  with the `tflite-micro` package, to TFLite Micro. It requires some inputs
  to find boxes and none to fill the output, and checks `forward_layer` and
  `forward_with_hook` against `forward`. Planted defects (the x center table
  read for y, the score zero point one off, the heads swapped) each fail it.
  It also checks that 17 models with an anchor or a scale that gives an empty or
  non-finite box are refused, each naming the first such anchor.
- The ONNX importer's `tests/onnx_train_golden.rs` checks trainable modules
  against tinymind (C++)'s generated `backward()`, one of them this
  importer's, of `examples/tflite_digits_int8`'s model (an addition, a max
  pool and MEAN on the path, trained from softmax cross-entropy).
  `tests/onnx_adapt_golden.rs` does the same for adaptive modules against
  tinymind (C++)'s generated `forwardAdapted()`, one of them this importer's
  (that model's first and last convolutions and its depthwise layer).
- `mlperf.py kws --importer` and `mlperf.py ic --importer` import the MLPerf
  Tiny DS-CNN and ResNet-8 and compare the output hash with tinymind (C++)'s.
  `mlperf.py sww` imports the MLPerf Tiny streaming wake word model both ways,
  `forward` over 8 windows and `step` frame by frame, and both must give
  tinymind (C++)'s hash (`0x9D79D229`); the board benchmark's `mlperf-sww`
  workload times both. `mlperf.py person` imports TFLite Micro's person
  detection model under the default, `overlap="all"` and `row_stream=True`
  arena plans, and each must give
  tinymind (C++)'s `TM_PERSON_HASH` (`0x9602DBF1`); the board benchmark's
  `person`, `person-all` and `person-rows` workloads time them.
- `example_digits.py`, `example_mobilenet_v3.py`, `example_streaming.py`,
  `example_fomo.py`, `example_autoencoder.py`, `example_ecg.py`, `example_eegnet.py` and
  `example_micro_speech.py`
  write the examples' modules
  and reference tables; the compare script regenerates them and
  checks the committed ones are current.
- `scripts/compare-with-cpp.sh` checks that `tflite_flatbuffer.py` and the
  importer's front end are tinymind (C++)'s, unchanged.

## The audio front end importer

`tinymind_import_frontend.py` is a port of tinymind (C++)'s audio front end
importer. It reads a TensorFlow Lite Micro audio preprocessor model (the
signal library's custom operators, `SignalWindow` through `SignalPCAN` and
the log, as micro_speech's `audio_preprocessor_int8.tflite` holds them) and
writes a Rust module with the front end's window, FFT twiddles, filter bank,
noise reduction and PCAN parameters, its `QMicroFrontendConfig` (`CONFIG`)
and a `Frontend` type (`tinymind::int8::microfrontend::QMicroFrontend` for
the model's sizes):

```bash
python3 tools/import_tflite/tinymind_import_frontend.py audio_preprocessor_int8.tflite frontend.rs
```

```rust
let mut fe = Frontend::new(&CONFIG);
let mut features = [0i8; CHANNELS];
fe.process(&frame, &mut features); // one window of WINDOW_SIZE samples
```

Its parser is tinymind (C++)'s, unchanged (the compare script checks it);
the Rust back end replaces the C++ one.

### How it is checked

- `test_import_frontend.py` builds five audio preprocessor models with
  tinymind (C++)'s test helpers (micro_speech's parameters; a 256-point FFT
  with int16 output and the noise estimate clamped; 64- and 1024-point FFTs
  with random gain tables and windows above 1.0; channels reading the zeroed
  bins outside the energy range) and takes the micro_speech example's on its
  four recordings. It imports each with this importer and with
  tinymind (C++)'s, runs both front ends over the same stream of frames and resets,
  and requires every feature to be equal and, with the `tflite-micro`
  package installed (Python 3.12), equal to TFLite Micro's. It also checks
  the refusals and the FFT tables against
  `int8::calibration::build_signal_rfft_twiddles`. Planted mistakes in the
  emitter (the alternate smoothing for the even one, the output's lower
  bound off by one, clamping dropped, the wrong super-twiddles) and in the
  library (the auto scale's -32768 saturating, `reset` doing nothing) each
  fail it.
- `examples/tflite_micro_speech_int8.rs` runs micro_speech, the front end
  and the keyword model from tinymind (C++)'s two committed `.tflite` files,
  on TFLite Micro's four recordings and a five-second stream: every feature
  and score equals TFLite Micro's, and the output files are byte-identical
  to the C++ example's (`tests/tflite_micro_speech_golden.rs`).

## The TFLite translator

`tflite_translator.py` is a port of tinymind (C++)'s
[`benchmarks/framework_comparison_f411/gen/make_mlperf.py`](https://github.com/danmcleran/tinymind/tree/master/benchmarks/framework_comparison_f411),
which translates the MLPerf Tiny reference models into tinymind (C++)'s layers,
with a Rust back end. The arithmetic is tinymind (C++)'s, unchanged: requantizer
multipliers are derived from the model's float scales as TFLite Micro derives
them, so the module computes the same integers as tinymind (C++) and TFLite
Micro (built with double rounding, see [Rounding](#rounding)).

Needs Python 3.10+, numpy and the `tflite` package (flatbuffer bindings of the
TFLite schema; no TensorFlow):

```bash
pip install numpy tflite==2.18.0 flatbuffers==25.12.19
# only for test_ops.py, which runs TFLite's reference kernels:
pip install ai-edge-litert==2.3.0
python3 tools/import_tflite/tflite_translator.py model.tflite model.rs model
```

```rust
mod model;

let y = model::forward(&input); // &model::Input -> model::Output
```

`Input` is the model's input without the batch axis: a feature map
`[[[i8; C]; W]; H]` (NHWC, TFLite's layout) or a vector. Its grid is
`INPUT_SCALE` and `INPUT_ZERO_POINT`, the output's `OUTPUT_SCALE` and
`OUTPUT_ZERO_POINT`.

Feature maps live in one byte arena inside `forward`, planned the way the
translator of tinymind (C++) plans its own: each map goes first-fit at the lowest offset
that overlaps no map still to be read, so a chain ping-pongs between two slots,
a residual block keeps its skip tensor until the `ADD` that reads it, and maps
of every shape share the same bytes (the MLPerf ResNet-8: 49,152 B, as in
tinymind (C++)). Each layer gets typed NHWC views of its slots through safe
`as_chunks`/`first_chunk` and `split_at_mut`, so the generated module needs
Rust 1.88 or later (the crate itself needs 1.85).

### What it supports

A graph, branches included (residual connections), of:

| TFLite operator | Becomes |
|---|---|
| `CONV_2D` (no dilation; SAME or VALID padding) | `QConv2DPerChannel`, or `QPointwiseConv2DPerChannel` for a 1x1 stride-1 one |
| `DEPTHWISE_CONV_2D` (depth multiplier 1) | `QDepthwiseConv2D` |
| `AVERAGE_POOL_2D` (over the whole map) | `QGlobalAvgPool2D` |
| `FULLY_CONNECTED` (per-tensor weights) | `QDense` |
| `SOFTMAX` (one row) | `QSoftmax` |
| `RESHAPE` | nothing, or a copy of a feature map into a vector |
| `ADD` (both inputs and the output of one shape) | `QAdd` |
| `MUL` (both inputs and the output of one shape) | `QMul` |
| `PAD` (height and width only) | `QPad2D`, padding with the zero point as TFLite does |
| `CONCATENATION` (two feature maps along channels, quantized as the output) | `QConcat` |

with fused `NONE`, `RELU` or `RELU6` activations and int8 tensors. Anything else
is rejected with an error naming the operator, as is an `ADD` or `MUL` that
broadcasts. A `CONCATENATION` whose inputs are quantized differently from its
output is rejected too: TFLite's int8 kernel copies when they match (what
converters produce) and rescales in float otherwise, which no integer
requantizer reproduces bit for bit.

### How it is checked

- `mlperf.py kws` and `mlperf.py ic` fetch the MLPerf Tiny keyword-spotting
  (DS-CNN) and image-classification (ResNet-8, three residual blocks) reference
  models at the commit tinymind (C++)'s benchmark pins, check their SHA-256,
  translate each, run the module with cargo on the benchmark's 8 seeded random
  inputs, and compare the hash of every output byte with tinymind (C++)'s
  expected hash, which tinymind (C++) and TFLite's reference kernels produce.
  `scripts/compare-with-cpp.sh` runs both (the models are downloaded, not
  committed: they are Apache-2.0, MLCommons). Planted mistakes (SAME padding on
  the wrong side, a transposed depthwise kernel, the requantizer's shift sign,
  per-channel scales collapsed; in `ADD`, one input's multiplier or zero point
  given to the other, a left shift of 19; a buffer plan that overwrites the
  skip tensor) each change the hash.
- `test_translator.py` checks what those models cannot show: the softmax
  parameters equal tinymind (C++)'s on 504 calibrations, the `ADD` parameters
  equal tinymind (C++)'s `buildQAddParams` on 48 calibrations, and fused ReLU
  and ReLU6 ranges, on `ADD` too (the models' activations all have zero point
  -128, where a fused ReLU changes nothing).
- `test_ops.py` checks `PAD`, `MUL` and `CONCATENATION`, which the MLPerf
  models do not use, against TFLite itself: `tflite_build.py` writes three small
  int8 models (deterministic weights, scales calibrated from a float pass; a
  fused ReLU's output calibrated over the values before it, so it clips)
  combining them with SAME and VALID convolutions, LiteRT runs them with
  TFLite's reference kernels on 16 random inputs, and the translated Rust module
  must give the same bytes for every output. Planted mistakes (the `MUL` ratio
  off by 0.1%, its fused ReLU dropped, padding with 0 or on the wrong side, the
  concatenation's inputs swapped) each fail it.
- On the NUCLEO-F411RE both translated models give the same hashes
  (`bench/`, workloads `mlperf-kws` and `mlperf-ic`).
