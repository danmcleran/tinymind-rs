# PyTorch importer

Turns a trained PyTorch model into a Rust module for the `tinymind` crate: int8
weights and biases, integer requantizers, baked activation tables and a
`forward` function. The generated module is integer-only and `no_std`; it needs
no float math and no setup on the device.

It is a port of tinymind (C++)'s [`apps/import_pytorch`](https://github.com/danmcleran/tinymind/tree/master/apps/import_pytorch).
Calibration and quantization are tinymind (C++)'s code, unchanged, so a model imported
here has the same int8 numbers as the same model imported with tinymind (C++); only the
output is Rust instead of a C++ header. The LSTM path was written here first;
tinymind (C++)'s importer, which has imported LSTMs since, computes the same
parameters (checked by `test_parity.py`). tinymind (C++)'s importer leaves the layer types to
hand-written C++; this one also writes the network itself, so it tracks each
layer's shape, stride and padding.

## Use

Needs Python 3.10+ and numpy. PyTorch is only needed to train the model and for
the `from_torch` helper.

```python
import numpy as np
import tinymind_import as ti   # tools/import_pytorch/tinymind_import.py

# A trained torch.nn.Sequential of Linear / ReLU / ELU / Sigmoid / Tanh / Softmax:
layers = ti.from_torch(net)    # names: fc1, relu1, fc2, ..., sigmoid1

calibration = [x.numpy() for x in representative_inputs]   # float32 arrays
ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(), calibration,
                        "my_model.rs", "my_model")
```

Then in the Rust crate:

```rust
mod my_model;

let y = my_model::forward(&input); // [i8; NUM_INPUTS] -> [i8; NUM_OUTPUTS]
```

A convolutional model needs its input shape, in PyTorch's order, and its
calibration inputs as NHWC arrays (the crate's layout):

```python
layers = ti.from_torch(net, input_shape=(1, 28, 28))   # (channels, height, width)
calibration = [x.permute(1, 2, 0).numpy() for x in representative_images]
ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(), calibration,
                        "my_cnn.rs", "my_cnn", input_shape=(28, 28, 1))  # (h, w, c)
```

The module's `forward` then takes an `&Input`, a `[[[i8; C]; W]; H]` feature
map. `from_torch` turns PyTorch's NCHW tensors and OIHW weights into NHWC and
OHWI, and reorders the columns of a `Linear` that follows a `Flatten` to match.

A sequence model starts with one `nn.LSTM` layer whose last hidden state feeds
the rest of the network. Put the LSTM and the rest in an `nn.Sequential` (only
its parameters are read, so it need not run in PyTorch, where an `nn.LSTM`
returns a tuple), give the sequence length, and calibrate with `[step][feature]`
arrays:

```python
seq_model = nn.Sequential(lstm, nn.Linear(16, 4), nn.Softmax(dim=1))
layers = ti.from_torch(seq_model, sequence_length=32)        # cell_bits=8 for an int8 cell state
calibration = [x.numpy() for x in representative_sequences]  # each [32][features]
ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(), calibration,
                        "my_lstm.rs", "my_lstm")
```

```rust
mod my_lstm;

let y = my_lstm::forward(&sequence);   // &[[i8; NUM_FEATURES]; SEQUENCE_LENGTH]

// Or step the cell as samples arrive, and run the rest on the hidden state:
let mut hidden = [my_lstm::LSTM1_ZERO_POINT; my_lstm::LSTM1_HIDDEN];
let mut cell = [0i16; my_lstm::LSTM1_HIDDEN];
my_lstm::LSTM1.step(&sample, &mut hidden, &mut cell);
let y = my_lstm::head(&hidden);
```

Inputs are int8 in the `INPUT` grid and outputs int8 in the `OUTPUT` grid: a
real value is `SCALE * (q - ZERO_POINT)`, with the constants in the module. On a
host, `tinymind::int8::calibration::quantize` (feature `std`) converts float
inputs.

`torch_xor.py` is the whole flow on a real model: train XOR in PyTorch, import,
write the module. Without `from_torch`, describe the layers by hand with
`Dense` / `ReLU` / `ELU` / `Sigmoid` / `Tanh` and numpy arrays from `state_dict()`, as
`example_mlp.py` does.

## Observers

Each tensor's range comes from an observer, chosen per layer (`from_torch` takes
a `{name: observer}` map; the default is min/max):

| Observer | For |
|---|---|
| `MinMaxObserver()` | Bounded tensors (after ReLU, sigmoid, tanh) |
| `PercentileObserver(0.05, 99.95)` | Heavy tails: clips the most extreme ~0.1% |
| `KLDivergenceObserver()` | TensorRT-style entropy calibration; slowest, often the most accurate |

Calibrate on inputs that look like real ones; the ranges they produce become the
int8 grids.

## What it supports

A single chain, with per-tensor symmetric int8 weights: what the crate runs
today.

| Layer | `from_torch` | Becomes |
|---|---|---|
| `Dense` | `nn.Linear` | `QDense` |
| `Conv2D` | `nn.Conv2d`: stride, zero padding (including `"same"`), groups 1 or depthwise (groups = in = out channels), no dilation | `QConv2D`, `QDepthwiseConv2D`, or `QPointwiseConv2D` for a 1x1 stride-1 unpadded one |
| `BatchNorm2D` (directly after a `Conv2D`) | `nn.BatchNorm2d` (its running statistics; put the model in `eval()` mode) | folded into the convolution's weights and bias, as tinymind (C++)'s importer does |
| `ReLU` | `nn.ReLU` | after a `Dense`, `qrelu` on a grid of its own; after a `Conv2D`, a bound of its requantizer; after any other layer, `qrelu` in the input's grid |
| `MaxPool2D`, `AvgPool2D` (no padding) | `nn.MaxPool2d`, `nn.AvgPool2d` | `QMaxPool2D`, `QAvgPool2D`, in the input's grid |
| `GlobalAvgPool2D` | `nn.AdaptiveAvgPool2d(1)` | `QGlobalAvgPool2D`, in the input's grid |
| `Flatten` | `nn.Flatten` | a copy of the feature map in NHWC order |
| `Sigmoid`, `Tanh` (on vectors) | `nn.Sigmoid`, `nn.Tanh` | a 256-entry table |
| `ELU` (any `alpha`; on vectors and feature maps) | `nn.ELU` | a 256-entry table (TFLite Micro's results when `alpha` is 1); its output grid is calibrated |
| `Softmax` (last axis, on vectors) | `nn.Softmax` | `QSoftmax`, bit-exact with TFLite's int8 softmax; output on the probability grid (scale 1/256, zero point -128) |
| `LSTM` (first layer only; its last hidden state is the next layer's input) | `nn.LSTM`: one layer, one direction, no projection; `bias_ih + bias_hh` summed | `QLstmCell`, gates i, f, g, o; per-gate symmetric weights; int16 cell state (`cell_bits=16`, default) or int8 |

`nn.Dropout` and `nn.Identity` do nothing in a trained model and are left out, and an
`nn.Sequential` may hold others. An option that the crate's layer does not have is refused
(`divisor_override`, `ceil_mode`, `return_indices`, a dilation), and so is a module with a
`forward` of its own or an option that this importer does not know.

Pooling and flattening keep their input's scale and zero point, as the crate's
pooling layers have no requantizer. An LSTM's hidden and cell states get
symmetric scales from what the calibration sequences reach (zero point 0, the
zero initial state), and its gates a fixed pre-activation grid of 8/127: they
saturate beyond ±8, as in tinymind (C++)'s LSTM tests and TFLite's integer LSTM.
`nn.GRU` is rejected: PyTorch applies the reset gate after the recurrent
product, `r * (W_hn h + b_hn)`, and the crate's `QGruCell` before it,
`W_hn (r * h)`, so a trained GRU's weights would compute something else. Anything else is rejected with an error
naming the layer, including a batch norm that does not follow a convolution.
tinymind (C++)'s importer covers more (branches, mixture of experts); those
layers will come as the crate gains them.

A layer adds up in an `i32`. The importer bounds that sum from the layer's own
weights, zero point and bias, and refuses a layer whose sum some input could
overflow, as the ONNX and TFLite importers do. That takes about 66,000 inputs of
full-scale weights. (The crate itself refuses more than 65,793 products per sum,
whatever the weights are, so the module of a layer past that does not compile.) An LSTM's gates sum the input and the hidden state apart, so
each sum has its own bound. A bias that does not fit an `i32` in its layer's
grid (input scale times weight scale; for an LSTM's gates, the fixed one) is refused
too: it needs weights that are all almost zero next to it.

## How it is checked

- `test_parity.py`: on five dense models (layer sizes, observers, activations
  including softmax, input ranges), the three convolutional examples and the two
  LSTM examples, every scale, zero point, weight and bias equals what
  tinymind (C++)'s importer computes. tinymind (C++)'s importer has no pooling or flatten layers, so for it
  each one runs inside the next layer's float forward; since they keep their
  input's grid here, the calibrated ranges are the same. It also checks that
  layers at the limit of their `i32` sum are accepted and layers past it refused,
  and that a ReLU after an activation, a pool or a flatten is in the module.
- `example_mlp.py` defines two models: a 3-8-4-2 MLP that uses all three
  observers and ends in sigmoid, and a 4-10-3 classifier that ends in softmax.
  CI imports both with both importers; the C++ build runs tinymind (C++)'s output on
  its runtime (`scripts/cpp/imported_mlp.cpp`, with tinymind (C++)'s TFLite-exact
  softmax) and the Rust example (`examples/imported_mlp.rs`) runs this
  importer's output. The two print the same requantizers, table hash, softmax
  parameters and outputs, byte for byte (`scripts/compare-with-cpp.sh`). CI also
  regenerates the committed modules and checks they have not changed.
- `example_cnn.py` defines three convolutional models: a 12x12x1 network with a
  padded convolution, max pooling, depthwise and pointwise convolutions, global
  average pooling and softmax, a 9x11x2 network with a strided convolution,
  average pooling, flatten, two dense layers and tanh, and an 8x10x2 network with
  ELU after each convolution (alpha 1 and 0.5) and after the first dense layer. As for the MLPs, CI runs
  tinymind (C++)'s import on its runtime (`scripts/cpp/imported_cnn.cpp`) and
  this importer's in the Rust example (`examples/imported_cnn.rs`); they print
  the same requantizers, a hash of every intermediate tensor and the outputs for
  16 inputs, byte for byte.
- `test_random_torch.py` (needs PyTorch; each night in CI, and on a pull request that
  changes this importer) makes random modules, with options that the importer does not
  support among them. Each must be refused, or `from_torch`'s layers compute in `float` what
  PyTorch computes to within rounding, and the int8 module stays within 10% of the output's
  range (0.2% for the median model). A failure names the seed; `--seed S --models 1` repeats it.
- `torch_cnn.py` (needs PyTorch; not run in CI) checks `from_torch` against
  PyTorch itself: on four models covering every supported module but ELU, including
  batch norms with non-trivial statistics after a convolution and after a
  depthwise one, the float model built from the descriptors on NHWC inputs, and
  the same chain run from each convolution's folded weights, equal the PyTorch
  module on NCHW inputs to within float rounding. Planted mistakes (no
  `Flatten` reorder, rows and columns of the kernel swapped, `"same"` padded on
  the wrong side, padding axes swapped, the batch-norm scale on the wrong axis,
  the bias folded without the mean, the depthwise flag lost in the fold) each
  fail it.
- `example_lstm.py` defines two LSTM models: a classifier (12 steps of 3
  features, 8 units, int16 cell state, dense and softmax) and a regressor (10
  steps of 2 features, 5 units, int8 cell state, two dense layers with ReLU and
  tanh). `test_parity.py` checks that tinymind (C++)'s importer computes the
  same ranges, cell scale, per-gate weight scales, int8 weights and int32 gate
  biases for both. `--cpp` writes what the C++ runtime is handed (float scales, the float LSTM biases, int8
  weights, int32 dense biases), and `scripts/cpp/imported_lstm.cpp` builds
  every integer parameter from that with tinymind (C++)'s
  `buildQLSTMParams`, `quantizeQLSTMBiases`, table builders,
  `buildRequantizer` and `buildQSoftmaxFixedPointParams`, then runs the models
  on its `QLSTMCell` and `QDense`. The parameters, a hash of the hidden and
  cell state after every step of 16 test sequences and the outputs match
  `examples/imported_lstm.rs` byte for byte (also under UBSan and ASan).
  Planted mistakes (biases truncated, `i * g` rescaled with the hidden scale,
  the recurrent rescale with the input scale, the sigmoid table for the cell
  state, the input zero point dropped) each fail it. On the classifier's test
  sequences the int8 probabilities are within 0.057 of the float model's
  (mean 0.011) and pick the same class all 16 times; the regressor's output is
  within 0.038 (mean 0.009).
- `torch_lstm.py` (needs PyTorch; not run in CI) checks `from_torch` against
  PyTorch's `nn.LSTM` on three models (with and without biases, with heads
  and alone, up to 40 steps), with weights scaled up so the gates leave their
  linear range: the float model built from the descriptors equals PyTorch to
  within float rounding. It also checks that a GRU, a two-layer or
  bidirectional LSTM and an LSTM after another layer are rejected. Planted
  mistakes (`bias_hh` dropped, gates i and f swapped) fail it.
- The `cnn` example folds two batch norms (after a convolution and after a
  depthwise one), so the parity and C++ checks cover the fold. The fused layer's
  float forward runs the convolution and then the batch norm, so calibration
  measures the range after the batch norm; with the
  convolution's own forward instead, the parity check fails.
- The softmax parameters equal tinymind (C++)'s `buildQSoftmaxFixedPointParams`
  on 504 calibrations (`test_parity.py`).
- The requantizers equal tinymind (C++)'s `buildRequantizer` on the same float32
  scales. The sigmoid and tanh tables evaluate `expf`/`tanhf` from the system C
  library through `ctypes`, as tinymind (C++)'s `buildQSigmoidLUT` and the crate's
  `int8::calibration` builders do, so the three agree (checked on 400 tables);
  without a C library the importer falls back to numpy and warns.
- The generated modules (two dense, three convolutional, two LSTM) are part of
  the crate's Cortex-M panic check: they link with no reachable panic.

If `rustfmt` is installed, the module is formatted as `cargo fmt` would.
