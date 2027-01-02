#!/usr/bin/env python3
"""The TFLite importer (tinymind_import_tflite.py) on every operator it
supports, against tinymind (C++)'s importer and against TFLite.

  python3 -I -B tools/import_tflite/test_import_tflite.py   (needs numpy, tflite, flatbuffers, cargo, g++;
                                                            tflite-micro==0.dev20261214014540 optional)

Small int8 models are built with tflite_build.py (deterministic weights,
scales calibrated from a float pass, fused activations calibrated before the
clamp so the clamp cuts something): convolutions with SAME and VALID padding
and stride 2, per-channel and per-tensor depthwise convolutions, dense layers
per channel and per tensor, with and without a bias, ADD, max and average
pools (one global), MEAN with and without keep_dims, RESHAPE, a softmax with
beta 0.5, LOGISTIC, TANH, RELU, the fused activations RELU, RELU6 and
RELU_N1_TO_1, and float inputs and outputs behind QUANTIZE / DEQUANTIZE. For
each model and 16 random int8 inputs:

  * the Rust module this importer writes (with its arena, and once without)
    is built with cargo against this repository's crate;
  * tinymind (C++)'s own importer ($TINYMIND_DIR/apps/import_tflite, default
    ../tinymind, run from its checkout, read only) writes model.hpp, built
    with g++;
  * with the tflite-micro package installed (TFLite Micro's Python
    interpreter; its wheels need Python 3.12), TFLite Micro runs the model.
    It must be a build that rounds twice; with --single-rounding, which
    builds both libraries that way, one that rounds once, such as
    tflite-micro==0.dev20261217182104 (README.md, "Rounding").

Every Rust output byte must equal the C++ one and, when TFLite Micro runs, its
output too. tinymind (C++) checks its importer against TFLite Micro the same
way (locally, as here: CI has no Python 3.12). TensorFlow Lite's own
reference kernels (LiteRT) are not the reference: its per-channel
FULLY_CONNECTED rounds differently from TFLite Micro's on some outputs. The
test also fails unless layers carry clamps narrower than int8's, so the fused
activations are exercised.
"""

import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tflite_build as tb  # noqa: E402
import tflite_flatbuffer as fb  # noqa: E402
import tinymind_import_tflite as tt  # noqa: E402

try:
    from tflite_micro.python.tflite_micro import runtime as tflm_runtime
except ImportError:
    tflm_runtime = None

# Models with depthwise or pointwise layers, also generated with
# overlap="all" (those layers run in bands of 1 and of 2 output rows).
OVERLAP_ALL = ("cnn", "strided", "onechan", "overlap")

# --single-rounding builds both libraries to rescale with one rounding, as a TFLite
# Micro from 2026-12-16 on does by default.
SINGLE_ROUNDING = "--single-rounding" in sys.argv[1:]
CXX_ROUNDING = ["-DTINYMIND_SINGLE_ROUNDING=1"] if SINGLE_ROUNDING else []
if SINGLE_ROUNDING:
    os.environ["RUSTFLAGS"] = (os.environ.get("RUSTFLAGS", "") + " --cfg tinymind_single_rounding").strip()

TINYMIND = os.environ.get("TINYMIND_DIR", os.path.join(os.path.dirname(ROOT), "tinymind"))


def cnn():
    """Strided SAME conv + RELU6, per-tensor depthwise + RELU_N1_TO_1,
    pointwise (signed, so the sum can go below 0), a residual ADD with a fused
    RELU, max pool, MEAN,
    per-channel dense, softmax with beta 0.5; float input and output."""
    g = tb.Graph(21, (1, 10, 10, 2), 0.04, 5)
    a = g.conv(g.input, 6, 3, act="relu6", stride=2)
    b = g.depthwise(a, 3, act="relu_n1_to_1", per_channel=False)
    b = g.conv(b, 6, 1)
    c = g.add(a, b, act="relu")
    c = g.max_pool(c, 2)
    m = g.mean(c)
    d = g.dense(m, 7, per_channel=True, gain=0.05)
    return g, g.softmax(d, beta=0.5), dict(float_input=True, float_output=True)


def pools():
    """VALID conv, a 2x2 stride-1 average pool with a fused RELU, a global
    average pool, RESHAPE to a vector, dense + RELU_N1_TO_1, LOGISTIC."""
    g = tb.Graph(22, (1, 7, 6, 3), 0.05, -20)
    x = g.conv(g.input, 5, 3, padding="valid")
    x = g.avg_pool(x, 2, stride=1, act="relu")
    x = g.avg_pool(x, 3)
    x = g.reshape(x, [1, 5])
    x = g.dense(x, 8, act="relu_n1_to_1")
    return g, g.logistic(x), {}


def mlp():
    """A vector input: dense + RELU6, TANH, dense without a bias, RELU,
    per-channel dense; float output."""
    g = tb.Graph(23, (1, 12), 0.02, 0)
    x = g.dense(g.input, 16, act="relu6")
    x = g.tanh(x)
    x = g.dense(x, 10, bias=False)
    x = g.relu(x)
    return g, g.dense(x, 4, per_channel=True), dict(float_output=True)


def strided():
    """Strided per-channel depthwise (SAME, so an odd padding), MEAN keeping
    its dims, dense from that 1x1 map, LOGISTIC."""
    g = tb.Graph(24, (1, 9, 8, 4), 0.03, 10)
    x = g.depthwise(g.input, 3, act="relu", stride=2)
    x = g.conv(x, 8, 3, padding="valid")
    x = g.mean(x, keep_dims=True)
    x = g.dense(x, 6, gain=0.005)
    return g, g.logistic(x), {}


def gelu():
    """GELU, exact and with the tanh approximation (tinymind (C++) v22.0's
    Gelu record: a 256-entry table as TensorFlow Lite's int8 GELU kernel
    builds it), each after a convolution, then a dense layer. TFLite Micro
    has no GELU kernel, so the reference is the C++ importer only."""
    g = tb.Graph(25, (1, 6, 6, 2), 0.03, 4)
    x = g.conv(g.input, 6, 3)
    x = g.gelu(x)
    x = g.conv(x, 4, 3, padding="valid")
    x = g.gelu(x, approximate=True)
    x = g.reshape(x, [1, 64])
    return g, g.dense(x, 5), {}


def elu():
    """An EEGNet's shape with ELU, which TFLiteConverter keeps in float
    between a DEQUANTIZE and a QUANTIZE (tinymind (C++) #412): a convolution,
    a depthwise one, ELU, an average pool, depthwise and pointwise
    convolutions, ELU, an average pool, dense, ELU on a vector, dense."""
    g = tb.Graph(41, (1, 8, 12, 1), 0.02, -7)
    x = g.conv(g.input, 4, 3)
    x = g.depthwise(x, 3)
    x = g.elu(x)
    x = g.avg_pool(x, 2)
    x = g.depthwise(x, 3)
    x = g.conv(x, 8, 1)
    x = g.elu(x)
    x = g.avg_pool(x, 2)
    x = g.reshape(x, [1, 48])
    x = g.elu(g.dense(x, 10, gain=0.05))
    return g, g.dense(x, 4), {}


def onechan():
    """A depth multiplier over a one-channel input, as TFLite Micro's
    person_detect starts (tinymind (C++) v24.0 #361 imports it as the plain
    convolution it is), then a strided depthwise, a pointwise conv and a
    dense layer."""
    g = tb.Graph(26, (1, 10, 9, 1), 0.04, -3)
    x = g.depthwise(g.input, 3, act="relu", multiplier=6)
    x = g.depthwise(x, 3, act="relu", stride=2)
    x = g.conv(x, 8, 1, act="relu")
    x = g.reshape(x, [1, 5 * 5 * 8])
    return g, g.dense(x, 5, gain=0.1), {}


def onechan_dilated():
    """A dilated depthwise convolution with a depth multiplier over a one-channel input: the
    parser writes its filters with an axis more than other ones."""
    g = tb.Graph(53, (1, 9, 8, 1), 0.04, -3)
    return g, g.depthwise(g.input, 3, act="relu", multiplier=2, dilation=2), {}


def elementwise():
    """tinymind (C++)'s elementwise_ops test model, built without Keras: SUB
    of two maps and of a map from its own pooled [1, 1, 1, C] mean (the
    broadcast operand first, so the importer swaps the operands), MAXIMUM and
    MINIMUM of maps on one grid, LEAKY_RELU, PRELU with one slope per
    channel, PAD over H and W, PADV2 along the channels, and REDUCE_MAX over
    H and W."""
    g = tb.Graph(27, (1, 8, 7, 4), 0.03, 6)
    y = g.conv(g.input, 6, 3)
    d = g.sub(y, g.conv(g.input, 6, 1))
    d = g.sub(g.mean(d, keep_dims=True), d)
    c2, c3 = g.conv(g.input, 6, 1), g.conv(g.input, 6, 1)
    g.share(d, c2, c3)
    m = g.minimum(g.maximum(d, c2), c3)
    m = g.leaky_relu(m, 0.1)
    m = g.prelu(m, (1, 1, 6))
    m = g.pad(m, 1, 0, 2, 1)
    m = g.pad(m, 0, 0, 0, 0, front=1, back=2, value=-100)
    m = g.conv(m, 5, 3, padding="valid")
    return g, g.dense(g.reduce_max(m, [1, 2]), 5), {}


def constants():
    """tinymind (C++)'s constant_operands test model: SUB of a constant
    channel vector, MAXIMUM with a constant scalar, a negative LEAKY_RELU
    slope, PRELU with a slope per element, REDUCE_MAX over the channels and
    ARG_MAX writing the model's output."""
    g = tb.Graph(28, (1, 6, 5, 3), 0.03, -4)
    y = g.max_pool(g.conv(g.input, 4, 3), 2)
    y = g.sub(y, g.constant([0.1, -0.2, 0.3, 0.05]))
    y = g.maximum(y, g.constant(0.25, like=y))
    y = g.leaky_relu(y, -0.3)
    y = g.prelu(y, (3, 2, 4))
    y = g.reduce_max(y, [3])
    return g, g.arg_max(g.dense(y, 9), 1), {}


def resizes():
    """tinymind (C++)'s resize_ops test model: RESIZE_NEAREST_NEIGHBOR and
    RESIZE_BILINEAR with neither flag, align_corners and half_pixel_centers,
    upsampling and downsampling by integer and fractional factors. The
    first maps 26 rows to 22, where TFLite's float32 index differs from the
    exact quotient (output row 11 reads input row 12, not 13)."""
    g = tb.Graph(29, (1, 26, 6, 3), 0.03, 5)
    y = g.conv(g.input, 4, 3)                                                   # 26 x 6
    y = g.resize(y, 22, 9)                                                      # 22 x 9
    y = g.resize(y, 13, 11, bilinear=True, align_corners=True)                  # 13 x 11
    y = g.resize(y, 26, 22, bilinear=True, half_pixel_centers=True)             # 26 x 22
    y = g.conv(y, 4, 3, padding="valid", stride=2)                              # 12 x 10
    # Fractional, unlike the C++ model's 24 x 20: doubling gives the same
    # indices with and without half-pixel centres.
    y = g.resize(y, 23, 17, half_pixel_centers=True)                            # 23 x 17
    y = g.resize(y, 9, 7, align_corners=True)                                   # 9 x 7
    y = g.resize(y, 5, 4, bilinear=True, half_pixel_centers=True)               # 5 x 4
    y = g.resize(y, 11, 3, bilinear=True)                                       # 11 x 3
    return g, g.dense(g.reshape(y, (1, 132)), 5), {}


def layout():
    """tinymind (C++)'s layout_ops test model: SPLIT into equal pieces along
    the channels, SPLIT_V along H, TRANSPOSE (a 4-D one and one that the
    size-1 dimensions collapse), and BATCH_MATMUL of two activations plain,
    with adj_y, with adj_x, with the right operand broadcast over the
    batches, and by a constant."""
    g = tb.Graph(30, (1, 8, 6, 4), 0.03, -2)
    y = g.conv(g.input, 8, 3)                                                   # 8 x 6 x 8
    a, b = g.split(y, 3, 2)                                                     # 8 x 6 x 4 each
    top, c = g.split(y, 1, [3, 5])                                              # 3 and 5 x 6 x 8
    t = g.transpose(a, [0, 2, 1, 3])                                            # 6 x 8 x 4
    q = g.reshape(t, (1, 48, 4))
    k = g.reshape(b, (1, 48, 4))
    s = g.batch_matmul(q, k, adj_y=True)                                        # 48 x 48
    s = g.batch_matmul(s, k)                                                    # 48 x 4
    gm = g.batch_matmul(s, q, adj_x=True)                                       # 4 x 4
    h = g.transpose(g.reshape(c, (1, 5, 48)), [0, 2, 1])                        # 48 x 5
    heads = g.reshape(h, (1, 2, 24, 5))
    w = g.reshape(g.dense(g.reshape(gm, (1, 16)), 20), (1, 1, 5, 4))
    m = g.batch_matmul(heads, w)                                                # 2 x 24 x 4
    # One constant matrix per head.
    m = g.batch_matmul(m, g.constant(np.linspace(-1, 1, 24).reshape(2, 4, 3), name="rhs"))
    return g, g.add(g.dense(g.reshape(m, (1, 144)), 5), g.dense(g.reshape(top, (1, 144)), 5)), {}


def overlap():
    """Layers the arena plan overlaps with their input: a strided SAME conv
    (an odd padding), a strided average pool, a max pool; and, with
    overlap="all", a depthwise and a pointwise conv in bands."""
    g = tb.Graph(41, (1, 17, 15, 3), 0.04, -3)
    x = g.conv(g.input, 4, 3, act="relu")
    x = g.conv(x, 6, 3, stride=2, act="relu")
    x = g.avg_pool(x, 3, stride=2)
    x = g.depthwise(x, 3, act="relu")
    x = g.conv(x, 8, 1, act="relu")
    x = g.max_pool(x, 2, stride=1)
    x = g.mean(x)
    return g, g.dense(x, 5), {}


def fomo():
    """FOMO's shape (the C++ test's fomo_net): two strided SAME convs down to
    a 4 x 3 grid, a pointwise conv to four class scores per cell (class 0 the
    background), a softmax over each cell's. 48 inputs, for the decoder
    check."""
    g = tb.Graph(41, (1, 16, 12, 1), 0.0003, 0, samples=48)
    x = g.conv(g.input, 8, 3, act="relu", stride=2)
    x = g.conv(x, 16, 3, act="relu", stride=2)
    x = g.conv(x, 4, 1)
    return g, g.softmax(x), {}


def rounding():
    """The two constants that depend on how a program rounds its rescaling:
    LEAKY_RELU tables, and a softmax over logits on a scale above 16."""
    g = tb.Graph(44, (1, 24), 0.03, 6)
    y = g.leaky_relu(g.dense(g.input, 24), 0.23)
    y = g.leaky_relu(g.dense(y, 24), -0.4)
    y = g.dense(y, 6, gain=34.0)
    assert 16 < g.tensors[y].scales[0] < 32, g.tensors[y].scales
    return g, g.softmax(y), {}


def rounding_dependent(layers) -> list:
    """The layers with a constant that depends on it."""
    return [l.name for l in layers if l.lut_single is not None or (
        l.op_type == "Softmax" and l.activation_bits == 8
        and tt.ti.build_softmax(l.input_scale, l.beta) != tt.ti.build_softmax(l.input_scale, l.beta, True))]


def input_residual():
    """The model's input read again by later layers that add it, multiply by it and subtract from
    it. The planner then lets each of them write over its other operand."""
    g = tb.Graph(51, (1, 6, 5, 3), 0.03, 4)
    y = g.conv(g.input, 3, 3, act="relu")
    y = g.add(y, g.input)
    y = g.conv(y, 3, 1)
    y = g.mul(g.input, y)
    y = g.conv(y, 3, 1)
    y = g.sub(g.input, y)
    return g, g.dense(y, 4), {}


def input_slice():
    """A model that starts and ends with a SLICE of rows and columns: each views its map as a
    flat run of values, and `Input` and `Output` are still the model's own dimensions."""
    g = tb.Graph(52, (1, 8, 8, 4), 0.03, -3)
    y = g.slice(g.input, [0, 1, 0, 0], [1, 7, -1, -1])
    y = g.conv(y, 5, 3, act="relu")
    return g, g.slice(y, [0, 0, 2, 0], [1, -1, 5, -1]), {}


MODELS = [("cnn", cnn), ("pools", pools), ("mlp", mlp), ("strided", strided), ("gelu", gelu),
          ("elu", elu),
          ("onechan", onechan), ("onechan_dilated", onechan_dilated), ("elementwise", elementwise), ("constants", constants),
          ("resizes", resizes), ("layout", layout), ("overlap", overlap), ("fomo", fomo),
          ("rounding", rounding), ("input_residual", input_residual), ("input_slice", input_slice)]

# The decoder settings the FOMO check runs (threshold, minimum cells,
# diagonals), the C++ test's.
FOMO_SETTINGS = ((-128, 1, 0), (-90, 1, 0), (-90, 1, 1), (-40, 2, 1), (0, 1, 0))

# TFLite Micro has no kernel for these models' operators (it refuses GELU at
# allocation).
NO_TFLM = ("gelu",)


def s16_cnn():
    """16x8 (tinymind (C++) v22.0): a SAME conv + fused RELU, depthwise, a
    pointwise conv, a residual ADD + RELU, max and average pools,
    per-channel dense, softmax (TFLite Micro's int16 tables)."""
    g = tb.Graph(31, (1, 8, 8, 2), 0.0002, 0, sixteen=True)
    a = g.conv(g.input, 6, 3, act="relu")
    b = g.depthwise(a, 3)
    b = g.conv(b, 6, 1)
    c = g.add(a, b, act="relu")
    c = g.max_pool(c, 2)
    c = g.avg_pool(c, 2)
    d = g.dense(c, 7, per_channel=True, gain=0.001)
    return g, g.softmax(d), {}


def s16_gap():
    """16x8: VALID conv, depthwise + RELU6, MEAN, dense, LOGISTIC."""
    g = tb.Graph(32, (1, 7, 6, 3), 0.0003, 0, sixteen=True)
    x = g.conv(g.input, 5, 3, padding="valid")
    x = g.depthwise(x, 3, act="relu6")
    x = g.mean(x)
    x = g.dense(x, 4, gain=0.05)
    return g, g.logistic(x), {}


def s16_mlp():
    """16x8 with float input and output: dense, TANH, dense, dense."""
    g = tb.Graph(33, (1, 12), 0.0001, 0, sixteen=True)
    x = g.dense(g.input, 16)
    x = g.tanh(x)
    x = g.dense(x, 10)
    return g, g.dense(x, 4, per_channel=True), dict(float_input=True, float_output=True)


def s16_bias32():
    """16x8 with int32 biases (TFLite Micro then accumulates and requantizes
    in 32 bits): conv + RELU, a global average pool, per-channel dense."""
    g = tb.Graph(34, (1, 6, 6, 2), 0.0002, 0, sixteen=True, int32_bias=True)
    x = g.conv(g.input, 6, 3, act="relu")
    x = g.avg_pool(x, 6)
    x = g.reshape(x, [1, 6])
    return g, g.dense(x, 5, per_channel=True, gain=0.1), {}


# 16x8 models (int16 activations): no weight-blob or palettized form (both
# take int8 activations), and their modules' element type is i16.
SIXTEEN_MODELS = [("s16_cnn", s16_cnn), ("s16_gap", s16_gap), ("s16_mlp", s16_mlp), ("s16_bias32", s16_bias32)]


def stream_h():
    """Time along H (a [T][1][C] input): VALID convolutions over time, a
    per-channel depthwise one over 4 frames with RELU6, a pointwise one, a
    residual ADD of two tensors over the same frames, MEAN over the frames
    left, dense, softmax."""
    g = tb.Graph(31, (1, 12, 1, 4), 0.05, 3)
    a = g.conv(g.input, 6, 3, padding="valid", act="relu", kw=1)
    b = g.depthwise(a, 4, padding="valid", act="relu6", kw=1)
    c = g.conv(b, 6, 1)
    d = g.conv(b, 6, 1, act="relu")
    x = g.add(c, d)
    x = g.mean(x)
    x = g.dense(x, 5, per_channel=True, gain=0.1)
    return g, g.softmax(x), {}


def stream_w():
    """Time along W (a [1][T][C] input): a 1x2 convolution, max and average
    pools over time with stride 1, a dense layer over the 4 frames left (it
    reads its input's whole history), LOGISTIC."""
    g = tb.Graph(32, (1, 1, 10, 3), 0.04, -7)
    x = g.conv(g.input, 5, 1, padding="valid", act="relu6", kw=2)
    x = g.max_pool(x, 1, stride=1, kw=2)
    x = g.avg_pool(x, 1, stride=1, kw=4)
    x = g.dense(x, 6, gain=0.02)
    return g, g.logistic(x), {}


STREAM_MODELS = [("stream_h", stream_h), ("stream_w", stream_w)]
# Frames fed to each streaming model: a few windows' worth.
STREAM_FRAMES = 30


def lstm_ops():
    """Two stacked LSTMs with a STRIDED_SLICE and a SLICE between them; the
    second, as a Keras LSTM without return_sequences converts, reads its last
    time step through another STRIDED_SLICE (shrinking the time axis); a
    dense layer after (tinymind (C++)'s test model, built without Keras)."""
    g = tb.Graph(30, (1, 12, 6), 0.03, 5)
    y = g.lstm(g.input, 10)
    y = g.strided_slice(y, [0, 2, 0], [1, 12, 10])
    y = g.slice(y, [0, 0, 1], [1, -1, 8])
    y = g.lstm(y, 8)
    y = g.strided_slice(y, [0, -1, 0], [0, 0, 0], begin_mask=5, end_mask=5, shrink_axis_mask=2)
    return g, g.dense(y, 5, gain=3.0), {}


def lstm_clip():
    """One LSTM whose cell clip cuts, its whole sequence out."""
    g = tb.Graph(31, (1, 10, 4), 0.03, -7)
    return g, g.lstm(g.input, 6, cell_clip=0.6, gain=2.0), {}


def _svdf(seed: int, specs):
    """An int8 model of SVDF and dense layers over a frame of 12 inputs (the
    C++ test's svdf_net shapes); each spec is ("svdf", Graph.svdf's options)
    or ("fc", units)."""
    def build():
        g = tb.Graph(40 + seed, (1, 12), 0.05, -3, samples=30)
        y = g.input
        for kind, o in specs:
            y = g.svdf(y, **o) if kind == "svdf" else g.dense(y, o)
        return g, y, {}
    return build


SEQUENCE_MODELS = [("lstm_ops", lstm_ops), ("lstm_clip", lstm_clip)]
# Stateful: each model's samples are one stream of frames, run in order from
# reset() (TFLM: one interpreter for the whole stream).
STATE_MODELS = [
    ("svdf16", _svdf(0, [("svdf", dict(units=5, rank=2, memory=6, state_bits=16))])),
    ("svdf8", _svdf(1, [("svdf", dict(units=5, rank=2, memory=6, state_bits=8, state_zp=-50))])),
    ("svdf8r1", _svdf(2, [("svdf", dict(units=7, rank=1, memory=6, state_bits=8, state_zp=40))])),
    ("svdf16r3", _svdf(3, [("svdf", dict(units=4, rank=3, memory=10, state_bits=16))])),
    ("svdfchain", _svdf(4, [("svdf", dict(units=8, rank=2, memory=6, state_bits=16)), ("fc", 10),
                            ("svdf", dict(units=6, rank=2, memory=4, state_bits=8)),
                            ("fc", 3)])),
]


# Models compressed by TFLite Micro's own tool (LUT method, TFLM_DECODE
# operators; tinymind (C++) #366): the model, the index width, and whether
# the int32 biases are compressed too. The weight layers run palettized at
# that width, bit-exact with TFLite Micro on the compressed model; once more
# with lut_palettes=False (plain int8 weights, "_decoded") and in weight-blob
# form ("_blob", plain int8 too). Not cnn: tflite_build writes its per-tensor
# depthwise weights with quantized_dimension 3, and TFLite Micro's DECODE
# refuses a compressed tensor with one scale along that axis at allocation.
LUT_MODELS = [("lut_overlap", overlap, 4, True), ("lut_strided", strided, 3, False), ("lut_mlp", mlp, 2, False),
              ("lut_pools", pools, 3, True)]
WEIGHT_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED")


def lut_modules():
    """TFLite Micro's compression tool (the tflite-micro package's modules)."""
    import importlib
    base = "tflite_micro.tensorflow.lite.micro."
    return (importlib.import_module(base + "compression.compress"),
            importlib.import_module(base + "compression.spec"),
            importlib.import_module(base + "tools.model_editor"))


def cluster_codes(a, k, axis):
    """At most k distinct int8 codes per slice along axis (every code when
    axis is None): each slice's codes snapped to k evenly spaced levels
    between its extremes (as tinymind (C++)'s test does)."""
    a = a.astype(np.int32)
    moved = a.reshape(1, -1) if axis is None else np.moveaxis(a, axis, 0).reshape(a.shape[axis], -1)
    out = np.empty_like(moved)
    for r, row in enumerate(moved):
        lo, hi = int(row.min()), int(row.max())
        if len(np.unique(row)) <= k or hi == lo:
            out[r] = row
            continue
        levels = np.round(np.linspace(lo, hi, k)).astype(np.int32)
        out[r] = levels[np.abs(row[:, None] - levels[None, :]).argmin(axis=1)]
    if axis is None:
        return out.reshape(a.shape).astype(np.int8)
    shape = (a.shape[axis],) + tuple(d for i, d in enumerate(a.shape) if i != axis)
    return np.moveaxis(out.reshape(shape), 0, axis).astype(np.int8)


def lut_compress(blob: bytes, bits: int, per_tensor: bool = False, last_axis: bool = False,
                 biases: bool = False) -> tuple:
    """Cluster every weight tensor's codes to at most 2^bits values per
    table, then compress the model with TFLite Micro's tool (LUT method):
    one table per channel along the weights' quantized dimension (one table
    for a tensor with one scale), along the last axis with last_axis, or one
    per tensor with per_tensor; with biases, the int32 biases too. Returns
    the compressed flatbuffer and the bytes TFLM's compressed weight
    tensors take (indices plus value tables)."""
    compress, spec, me = lut_modules()
    ops = fb.read_tflite(blob).operators
    weights = sorted({op.inputs[1] for op in ops if op.op in WEIGHT_OPS})
    bias_ts = sorted({op.inputs[2] for op in ops if op.op in WEIGHT_OPS and len(op.inputs) > 2
                      and op.inputs[2] >= 0}) if biases else []
    m = me.read(blob)
    sg = m.subgraphs[0]
    specs = []
    for t in weights:
        tensor = sg.tensors[t]
        a = np.frombuffer(bytes(tensor.buffer.data), np.int8).reshape(tensor.shape)
        scales = tensor.quantization.scales
        one_scale = not isinstance(scales, list) or len(scales) == 1
        axis = None if per_tensor or (one_scale and not last_axis) else (
            a.ndim - 1 if last_axis else (tensor.quantization.axis or 0))
        tensor.buffer.data = cluster_codes(a, 1 << bits, axis).tobytes()
        mode = spec.PerTensor() if axis is None else spec.PerChannel(axis)
        specs.append(spec.Tensor(0, t, [spec.LookUpTableCompression(bits, mode)]))
    for t in bias_ts:
        tensor = sg.tensors[t]
        per_channel = isinstance(tensor.quantization.scales, list) and len(tensor.quantization.scales) > 1
        n = 1 if per_channel else len(np.unique(np.frombuffer(bytes(tensor.buffer.data), np.int32)))
        specs.append(spec.Tensor(0, t, [spec.LookUpTableCompression(
            max(1, (n - 1).bit_length()), spec.PerChannel(0) if per_channel else spec.PerTensor())]))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compressed = bytes(compress.compress(bytes(m.build()), specs))
    cm = fb.read_tflite(compressed)
    lut_bytes = 0
    for op in cm.operators:
        if op.op == "CUSTOM:" + tt.TFLM_DECODE:
            for k, out in enumerate(op.outputs):
                if cm.tensors[out].type == fb.INT8:
                    lut_bytes += cm.tensors[op.inputs[2 * k]].data.size
                    lut_bytes += cm.tensors[op.inputs[2 * k + 1]].data.size - tt.DECODE_DCM_BYTES
    return compressed, lut_bytes


def lut_checks(tmp: str, modules: list, cpp_models: list, ref: dict, info: dict, weight_bytes: dict) -> int:
    """Add the LUT_MODELS (and their decoded and blob forms) to the modules
    and C++ models to run, and check what needs no run: the records' LUT
    widths, and the layouts TFLite Micro's kernel would decode otherwise
    than the tool encoded, which the importer refuses. Returns the
    failures."""
    bad = 0
    for name, build, bits, biases in LUT_MODELS:
        g, out, io = build()
        blob, lut_bytes = lut_compress(g.build(out, **io), bits, biases=biases)
        path = os.path.join(tmp, name + ".tflite")
        with open(path, "wb") as f:
            f.write(blob)
        if "CUSTOM:" + tt.TFLM_DECODE not in [o.op for o in fb.read_tflite(blob).operators]:
            print(f"{name}: the compressed model has no TFLM_DECODE operator")
            bad += 1
        layers = tt.parse_tflite_model(path)
        weighted = [l for l in layers if l.op_type in ("Conv", "DepthwiseConv", "Dense")]
        if not weighted or any(l.weight_lut_bits != bits for l in weighted):
            print(f"{name}: weight layers' LUT widths {[l.weight_lut_bits for l in weighted]}, not {bits}")
            bad += 1
        xs = g.samples
        out_map = len(g.tensors[out].shape) >= 3
        if tflm_runtime is not None:
            ref[name] = tflm(blob, xs, (layers[0].input_scale, layers[0].input_zp),
                             (layers[-1].output_scale, layers[-1].output_zp),
                             io.get("float_input", False), io.get("float_output", False))
        weight_bytes[name] = lut_bytes
        for key, opts, args in ((name, {}, []), (f"{name}_decoded", dict(lut_palettes=False), ["--decode-luts"]),
                                (f"{name}_blob", dict(weights_blob=True), [])):
            rs = os.path.join(tmp, f"{key}.rs")
            bin_path = os.path.join(tmp, f"{key}.bin") if opts.get("weights_blob") else None
            tt.import_tflite_model(path, rs, key, blob_path=bin_path, **opts)
            modules.append(dict(name=key, path=rs, kind="blob" if bin_path else "forward", xs=xs,
                                shape=xs.shape[1:], out_map=out_map, **({"blob": bin_path} if bin_path else {})))
            info[key] = [l.op_type for l in layers]
            cpp_models.append(dict(name=key, path=path, xs=xs, streaming=False, args=args,
                                   **({"blob": bin_path} if bin_path else {})))
    # TFLite Micro's compressor also writes one table for a tensor with a
    # scale per channel, or tables along the last axis of a CONV_2D's
    # weights; its kernel follows the quantization scales instead, so TFLM
    # runs other weights than were encoded. The importer refuses both.
    g, out, io = cnn()
    for kwargs, pattern in (({"per_tensor": True}, "compressed with one table, but TFLite Micro's kernel "
                             "decodes it with a table per slice of axis 0"),
                            ({"last_axis": True}, "compressed with a table per slice of axis 3, but TFLite "
                             "Micro's kernel decodes it with a table per slice of axis 0")):
        blob, _ = lut_compress(g.build(out, **io), 3, **kwargs)
        try:
            tt.parse_tflite_model(blob)
            print(f"lut {kwargs}: NOT refused")
            bad += 1
        except ValueError as e:
            ok = pattern in str(e)
            bad += not ok
            print(f"lut {kwargs}: refused{'' if ok else ' with an unexpected message'} ({e})")
    return bad


def tflm(model: bytes, xs: np.ndarray, int_in: tuple, int_out: tuple, float_in: bool, float_out: bool,
         qrange: tuple = (-128, 127), stateful: bool = False) -> list:
    """TFLite Micro on each int8 input; a float input is fed the input's real
    value (which QUANTIZE maps back exactly), a float output is read back onto
    its int8 grid. stateful: one interpreter for every input in turn (a
    model with variable tensors, fed a stream of frames)."""
    out = []
    for x in xs:
        if float_in:
            s, z = int_in
            x = ((x.astype(np.float32) - z) * np.float32(s)).astype(np.float32)
        if not stateful or not out:
            it = tflm_runtime.Interpreter.from_bytes(model)
        it.set_input(x[None], 0)
        it.invoke()
        y = np.array(it.get_output(0)).reshape(-1)
        if float_out:
            s, z = int_out
            y = np.clip(np.rint(y / np.float32(s)) + z, *qrange)
        out.append([int(v) for v in y])
    return out


def _rust_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


FNV = ("fn fnv(h: u64, b: u8) -> u64 {\n"
       "    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)\n"
       "}\n")


def run_rust(modules: list, tmp: str) -> dict:
    """Every module's outputs on its inputs, from one cargo program. modules:
    dicts with name, path, kind ("forward", "palette", "local" or "step"), xs (the
    inputs, or the frames for "step"), shape (the input's shape without the
    batch axis) and out_map (the output is a feature map). An arena module
    also prints a hash of every layer's output, from its hook, under
    "<name>:trace", and asserts that forward_layer gives forward's output."""
    main = [FNV]
    for m in modules:
        main.append(f"#[path = {_rust_str(m['path'])}]\nmod {m['name']};")
        if m["kind"] != "local":
            main.append(f"struct Trace{m['name']}(u64);\n"
                        f"impl {m['name']}::Hook for Trace{m['name']} {{\n"
                        f"    fn after(&mut self, layer: usize, output: &[{m.get('dtype', 'i8')}]) {{\n"
                        "        self.0 = fnv(self.0, layer as u8);\n"
                        "        for &v in output { for b in v.to_le_bytes() { self.0 = fnv(self.0, b); } }\n"
                        "    }\n}")
    main.append("fn main() {")
    for m in modules:
        name, xs = m["name"], m["xs"]
        flat = ", ".join(str(int(v)) for v in xs.reshape(-1))
        each = xs.size // len(xs)
        flat_out = (".as_flattened().as_flattened()" if m["out_map"] else ".iter()")
        dtype = m.get("dtype", "i8")
        elem = 2 if dtype == "i16" else 1
        main.append(f"    let xs: [{dtype}; {xs.size}] = [{flat}];")
        if m["kind"] == "blob" or m.get("blob"):
            main += [f"    let blob: Vec<i8> = std::fs::read({_rust_str(m['blob'])}).unwrap()"
                     ".into_iter().map(|b| b as i8).collect();",
                     f"    let params = {name}::bind_weights(&blob).expect(\"{name}: the blob binds\");"]
        main.append("    let mut traces: Vec<u64> = Vec::new();")
        main.append(f"    println!(\"{name}\");")
        if m["kind"] == "state":
            # One stream from reset(); forward() and forward_layer() from a
            # copy of the state before each frame must give the same output
            # and the same state; reset() then restarts the stream.
            pp = "&params, " if m.get("blob") else ""
            main += [f"    let mut state = {name}::State::new();",
                     f"    {name}::reset({pp}&mut state);",
                     "    let fresh = state.clone();",
                     f"    let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES];",
                     "    let mut first = None;",
                     f"    for x in xs.chunks_exact({each}) {{",
                     f"        let mut input: {name}::Input = Default::default();",
                     "        for (d, &v) in input.iter_mut().zip(x) { *d = v; }",
                     "        let before = state.clone();",
                     f"        let mut trace = Trace{name}(0xcbf2_9ce4_8422_2325);",
                     f"        let y = {name}::forward_with_hook({pp}&input, &mut state, &mut arena, &mut trace);",
                     "        traces.push(trace.0);",
                     "        let mut again = before.clone();",
                     f"        assert_eq!(y, {name}::forward({pp}&input, &mut again, &mut arena));",
                     "        assert_eq!(again, state);",
                     "        let mut layered = before;",
                     "        let mut by_layer = y;",
                     "        arena.fill(0x5A);",
                     f"        for layer in 0..{name}::LAYER_NAMES.len() {{",
                     f"            {name}::forward_layer(layer, {pp}&input, &mut layered, &mut arena, &mut by_layer);",
                     "        }",
                     f"        assert_eq!((by_layer, &layered), (y, &state), \"{name}: forward_layer\");",
                     "        if first.is_none() { first = Some((input, y)); }"]
        elif m["kind"] == "step":
            main += [f"    let mut state: {name}::State = [0; {name}::STATE_BYTES];",
                     f"    let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES];",
                     f"    {name}::reset(&mut state);",
                     f"    for x in xs.chunks_exact({each}) {{",
                     f"        let frame: &{name}::Frame = x.try_into().unwrap();",
                     "        arena.fill(0x5A);",
                     f"        let mut trace = Trace{name}(0xcbf2_9ce4_8422_2325);",
                     f"        let y = {name}::step_with_hook(frame, &mut state, &mut arena, &mut trace);",
                     "        traces.push(trace.0);"]
        else:
            main += [f"    for x in xs.chunks_exact({each}) {{",
                     f"        let mut input: {name}::Input = Default::default();",
                     "        for (d, &v) in input" + ".as_flattened_mut()" * (len(m["shape"]) - 1)
                     + ".iter_mut().zip(x) { *d = v; }"]
            if m["kind"] == "blob":
                main += [f"        let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES / {elem}];",
                         f"        let mut trace = Trace{name}(0xcbf2_9ce4_8422_2325);",
                         f"        let y = {name}::forward_with_hook(&params, &input, &mut arena, &mut trace);",
                         "        traces.push(trace.0);",
                         f"        assert_eq!(y, {name}::forward(&params, &input, &mut arena));",
                         "        let mut by_layer = y;",
                         "        arena.fill(0x5A);",
                         f"        for layer in 0..{name}::LAYER_NAMES.len() {{",
                         f"            {name}::forward_layer(layer, &params, &input, &mut arena, &mut by_layer);",
                         "        }",
                         f"        assert_eq!(by_layer, y, \"{name}: forward_layer\");"]
            elif m["kind"] in ("forward", "palette"):
                main += [f"        let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES / {elem}];",
                         f"        let mut trace = Trace{name}(0xcbf2_9ce4_8422_2325);",
                         f"        let y = {name}::forward_with_hook(&input, &mut arena, &mut trace);",
                         "        traces.push(trace.0);",
                         f"        assert_eq!(y, {name}::forward(&input, &mut arena));",
                         "        let mut by_layer = y;",
                         "        arena.fill(0x5A);",
                         f"        for layer in 0..{name}::LAYER_NAMES.len() {{",
                         f"            {name}::forward_layer(layer, &input, &mut arena, &mut by_layer);",
                         "        }",
                         f"        assert_eq!(by_layer, y, \"{name}: forward_layer\");"]
            else:
                main.append(f"        let y = {name}::forward(&input);")
        main += [f"        for v in y{flat_out} {{ print!(\"{{v}} \"); }}",
                 "        println!();",
                 "    }"]
        if m["kind"] == "state":
            pp = "&params, " if m.get("blob") else ""
            main += ["    let (input, y) = first.unwrap();",
                     "    let mut state = fresh;",
                     f"    assert_eq!({name}::forward({pp}&input, &mut state, &mut arena), y, \"{name}: reset\");"]
        if m["kind"] != "local":
            main += [f"    println!(\"{name}:trace\");",
                     "    for t in traces { println!(\"{t}\"); }"]
    main.append("}")
    proj = os.path.join(tmp, "rust")
    os.makedirs(os.path.join(proj, "src"))
    with open(os.path.join(proj, "Cargo.toml"), "w") as fh:
        fh.write('[package]\nname = "verify"\nversion = "0.0.0"\nedition = "2024"\n\n'
                 f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
    with open(os.path.join(proj, "src", "main.rs"), "w") as fh:
        fh.write("\n".join(main) + "\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "tflite-import-test"))
    run = subprocess.run(["cargo", "run", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit("cargo failed:\n" + run.stderr)
    return _parse(run.stdout)


def run_cpp(models: list, tmp: str) -> dict:
    """tinymind (C++)'s importer on each model (dicts with name, path, xs,
    streaming and optional extra args), its model.hpp built with g++ and run on the same inputs, with
    a hook hashing every layer's output as the Rust one does."""
    gen = os.path.join(tmp, "cpp")
    os.makedirs(gen)
    script = os.path.join(TINYMIND, "apps", "import_tflite", "tinymind_import_tflite.py")
    lines = ["#include <cstdio>", "#include <cstdint>", "#include <cstring>"]
    for m in models:
        name = m["name"]
        subprocess.run([sys.executable, "-I", "-B", script, m["path"], "--namespace", f"m_{name}",
                        "--out-dir", gen, "--weights", f"{name}_weights.hpp",
                        "--model-header", f"{name}_model.hpp"]
                       + (["--streaming"] if m["streaming"] else [])
                       + m.get("args", []) + (["--weights-blob", "--blob", f"{name}.bin"] if m.get("blob") else []),
                       check=True, capture_output=True)
        lines.append(f'#include "{name}_model.hpp"')
    lines.append("#include <type_traits>")
    lines.append("struct Trace\n{\n    uint64_t h = 0xcbf29ce484222325ull;\n"
                 "    void put(uint8_t b) { h = (h ^ b) * 0x100000001b3ull; }\n"
                 "    void before(std::size_t) {}\n"
                 "    template<typename T>\n"
                 "    void after(std::size_t layer, const T* out, std::size_t n)\n"
                 "    {\n        put(static_cast<uint8_t>(layer));\n"
                 "        for (std::size_t i = 0; i < n; ++i)\n        {\n"
                 "            const auto u = static_cast<typename std::make_unsigned<T>::type>(out[i]);\n"
                 "            for (std::size_t b = 0; b < sizeof(T); ++b) put(static_cast<uint8_t>(u >> (8 * b)));\n"
                 "        }\n    }\n};")
    lines.append("int main()\n{")
    for m in models:
        name, x = m["name"], m["xs"]
        ns = f"m_{name}"
        flat = ", ".join(str(int(v)) for v in x.reshape(-1))
        ct = "int16_t" if m.get("dtype") == "i16" else "int8_t"
        lines += [f"    {{ static const {ct} xs[{x.size}] = {{{flat}}};",
                  f"      alignas({ns}::kModelArenaAlignment) static {ct} arena[{ns}::kModelArenaSize / sizeof({ct}) + 1];",
                  f"      {ct} y[{ns}::kModelOutputSize];",
                  f"      static uint64_t traces[{len(x)}];",
                  f"      std::printf(\"{name}\\n\");"]
        if m["streaming"]:
            lines += [f"      alignas({ns}::kModelStateAlignment) static int8_t state[{ns}::kModelStateSize];",
                      f"      {ns}::reset(state);"]
        if m.get("stateful"):
            lines += [f"      static {ns}::ModelState state;",
                      "      std::memset(&state, 0x5A, sizeof(state));"]
        if m.get("blob"):
            lines += [f"      static uint8_t blob[{ns}::kModelBlobSize];",
                      f"      std::FILE* bf = std::fopen(\"{os.path.join(gen, name + '.bin')}\", \"rb\");",
                      "      const std::size_t bn = bf ? std::fread(blob, 1, sizeof(blob), bf) : 0;",
                      "      if (bf) std::fclose(bf);",
                      f"      static {ns}::ModelParams params;",
                      f"      if ({ns}::bindWeights(blob, bn, params) != tinymind::WeightBlobStatus::Ok) return 1;"]
        if m.get("stateful"):
            lines.append(f"      {ns}::reset({'params, ' if m.get('blob') else ''}state);")
        lines.append(f"      for (int n = 0; n < {len(x)}; ++n)\n      {{ Trace trace;")
        if m["streaming"]:
            lines.append(f"        std::memset(arena, 0x5A, sizeof(arena));\n"
                         f"        {ns}::step(xs + n * {ns}::kModelInputSize, y, state, arena, trace);")
        elif m.get("stateful"):
            lines.append(f"        {ns}::forward({'params, ' if m.get('blob') else ''}xs + n * {ns}::kModelInputSize, y, "
                         "state, arena, trace);")
        elif m.get("blob"):
            lines.append(f"        {ns}::forward(params, xs + n * {ns}::kModelInputSize, y, arena, trace);")
        else:
            lines.append(f"        {ns}::forward(xs + n * {ns}::kModelInputSize, y, arena, trace);")
        lines += ["        traces[n] = trace.h;",
                  f"        for (std::size_t c = 0; c < {ns}::kModelOutputSize; ++c) std::printf(\"%d \", y[c]);",
                  "        std::printf(\"\\n\"); }",
                  f"      std::printf(\"{name}:trace\\n\");",
                  f"      for (int n = 0; n < {len(x)}; ++n) std::printf(\"%llu\\n\", (unsigned long long)traces[n]); }}"]
    lines.append("    return 0;\n}")
    src = os.path.join(gen, "main.cpp")
    with open(src, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    exe = os.path.join(gen, "main")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", *CXX_ROUNDING, "-o", exe, src, f"-I{gen}",
                    f"-I{TINYMIND}/cpp", f"-I{TINYMIND}/cpp/include", f"-I{TINYMIND}/include",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0",
                    "-DTINYMIND_ENABLE_STD=0"], check=True)
    return _parse(subprocess.run([exe], check=True, capture_output=True, text=True).stdout)


# Detection post-processing (TFLite_Detection_PostProcess, tinymind (C++)
# v22.0's SSD import): two-head models built here, as tinymind (C++)'s own
# importer test builds them with Keras.

def grid_anchors(sizes, per_cell):
    """Center-size anchors (y, x, h, w), per_cell per cell of each map in
    NHWC order, as the heads lay them out (tinymind (C++)'s test's)."""
    out = []
    for side in sizes:
        for r in range(side):
            for c in range(side):
                for a in range(per_cell):
                    sz = (1.5 + a) / side
                    out.append(((r + 0.5) / side, (c + 0.5) / side, sz, sz * (1.0 + 0.5 * a)))
    return np.array(out, np.float32)


def ssd(seed: int, maps: int, classes: int, background: bool, per_cell: int = 2):
    """A two-head detector: a trunk, then per feature map a box head
    (per_cell anchors x 4 encodings per cell) and a class head, reshaped to
    [1, anchors, ...] and joined along the anchors, the class scores through
    a sigmoid. A small input scale keeps the box encodings in the range where
    every anchor decodes to a box (the importer refuses a model otherwise)."""
    cb = classes + (1 if background else 0)
    g = tb.Graph(seed, (1, 12, 12, 3), 0.0005, -5)
    y = g.conv(g.input, 8, 3, act="relu")
    box_maps, score_maps, sizes = [], [], []
    for k in range(maps):
        if k:
            y = g.max_pool(y, 2)
        f = g.conv(y, 8, 3, act="relu")
        box_maps.append(g.conv(f, per_cell * 4, 1))
        score_maps.append(g.conv(f, per_cell * cb, 1))
        sizes.append(12 // (2 ** k))
    if maps > 1:
        # One grid per head across the maps, as a converter gives tensors
        # it concatenates (on the convolutions, so RESHAPE keeps it).
        g.share(box_maps[0], box_maps[1])
        g.share(score_maps[0], score_maps[1])
    boxes = [g.reshape(t, (1, side * side * per_cell, 4)) for t, side in zip(box_maps, sizes)]
    scores = [g.reshape(t, (1, side * side * per_cell, cb)) for t, side in zip(score_maps, sizes)]
    if maps > 1:
        b, c = g.concat_rows(boxes[0], boxes[1]), g.concat_rows(scores[0], scores[1])
    else:
        b, c = boxes[0], scores[0]
    return g, b, g.logistic(c), grid_anchors(sizes, per_cell)


def detection_options(classes, max_det, regular=False, per_class=100, score=0.3, iou=0.5,
                      scales=(10.0, 10.0, 5.0, 5.0)):
    return dict(max_detections=max_det, max_classes_per_detection=1, detections_per_class=per_class,
                use_regular_nms=regular, nms_score_threshold=float(score), nms_iou_threshold=float(iou),
                num_classes=classes, y_scale=scales[0], x_scale=scales[1], h_scale=scales[2], w_scale=scales[3])


DETECTION_MODELS = [
    # name, seed, maps, classes, background, options
    ("det_fast", 41, 1, 3, True, detection_options(3, 100, score=0.8, iou=0.3)),
    ("det_regular", 42, 2, 2, False, detection_options(2, 40, regular=True, per_class=12, score=0.8, iou=0.3,
                                                       scales=(8.0, 10.0, 4.0, 5.0))),
]


def tflm_detections(blob, xs):
    """TFLite Micro's detections: per input the count, then per detection
    the box (four float bit patterns), the class and the score's bits."""
    rows = []
    for x in xs:
        it = tflm_runtime.Interpreter.from_bytes(blob, arena_size=1 << 22)
        it.set_input(x[None], 0)
        it.invoke()
        k = int(np.array(it.get_output(3)).reshape(-1)[0])
        boxes = np.array(it.get_output(0), np.float32).reshape(-1, 4)[:k].view(np.uint32)
        classes = np.array(it.get_output(1)).reshape(-1)[:k].astype(np.int64)
        scores = np.array(it.get_output(2), np.float32).reshape(-1)[:k].view(np.uint32)
        row = [k]
        for j in range(k):
            row += [int(v) for v in boxes[j]] + [int(classes[j]), int(scores[j])]
        rows.append(row)
    return rows


def detection_rust(models: list, tmp: str) -> dict:
    """Each detection module's rows (as tflm_detections) from one cargo
    program, which also requires forward_layer and forward_with_hook to give
    forward's detections."""
    main = []
    for m in models:
        main.append(f"#[path = {_rust_str(m['rs'])}]\nmod {m['name']};")
    main.append("struct Count(usize);")
    main.append("fn main() {")
    for m in models:
        name, xs = m["name"], m["xs"]
        each = xs.size // len(xs)
        flat = ", ".join(str(int(v)) for v in xs.reshape(-1))
        main += [f"    let xs: [i8; {xs.size}] = [{flat}];",
                 f"    println!(\"{name}\");",
                 f"    let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES];",
                 f"    let mut scratch = {name}::DetectionScratch::default();",
                 f"    impl {name}::Hook for Count {{ fn after(&mut self, _: usize, _: &[i8]) {{ self.0 += 1; }} }}",
                 f"    for x in xs.chunks_exact({each}) {{",
                 f"        let mut input: {name}::Input = Default::default();",
                 "        for (d, &v) in input.as_flattened_mut().as_flattened_mut().iter_mut().zip(x) { *d = v; }",
                 f"        let out = {name}::forward(&input, &mut arena, &mut scratch);",
                 "        let mut hooks = Count(0);",
                 f"        let hooked = {name}::forward_with_hook(&input, &mut arena, &mut scratch, &mut hooks);",
                 f"        assert_eq!(hooks.0, {name}::LAYER_NAMES.len());",
                 "        let mut layered = Default::default();",
                 "        arena.fill(0x5A);",
                 f"        for layer in 0..{name}::LAYER_NAMES.len() {{",
                 f"            {name}::forward_layer(layer, &input, &mut arena, &mut scratch, &mut layered);",
                 "        }",
                 "        for o in [&hooked, &layered] {",
                 "            assert_eq!(o.count, out.count);",
                 "            assert_eq!(o.classes, out.classes);",
                 "            assert!(o.scores.iter().zip(&out.scores).all(|(a, b)| a.to_bits() == b.to_bits()));",
                 "            assert!(o.boxes.iter().zip(&out.boxes).all(|(a, b)| [a.ymin, a.xmin, a.ymax, a.xmax]",
                 "                .iter().zip([b.ymin, b.xmin, b.ymax, b.xmax]).all(|(p, q)| p.to_bits() == q.to_bits())));",
                 "        }",
                 "        print!(\"{}\", out.count);",
                 "        for k in 0..out.count {",
                 "            let b = &out.boxes[k];",
                 "            print!(\" {} {} {} {} {} {}\", b.ymin.to_bits(), b.xmin.to_bits(), b.ymax.to_bits(),",
                 "                   b.xmax.to_bits(), out.classes[k], out.scores[k].to_bits());",
                 "        }",
                 "        println!();",
                 "    }"]
    main.append("}")
    proj = os.path.join(tmp, "rust_detection")
    os.makedirs(os.path.join(proj, "src"))
    with open(os.path.join(proj, "Cargo.toml"), "w") as fh:
        fh.write('[package]\nname = "verify_detection"\nversion = "0.0.0"\nedition = "2024"\n\n'
                 f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
    with open(os.path.join(proj, "src", "main.rs"), "w") as fh:
        fh.write("\n".join(main) + "\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "tflite-import-test"))
    run = subprocess.run(["cargo", "run", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit("cargo failed:\n" + run.stderr)
    return _parse(run.stdout)


def detection_cpp(models: list, tmp: str) -> dict:
    """tinymind (C++)'s importer on each detection model, its model.hpp run
    on the same inputs (forwardLayer() over every layer must give forward()'s
    detections), printing the same rows."""
    gen = os.path.join(tmp, "cpp_detection")
    os.makedirs(gen)
    script = os.path.join(TINYMIND, "apps", "import_tflite", "tinymind_import_tflite.py")
    lines = ["#include <cstdio>", "#include <cstdint>", "#include <cstring>"]
    for m in models:
        subprocess.run([sys.executable, "-I", "-B", script, m["path"], "--namespace", f"m_{m['name']}",
                        "--out-dir", gen, "--weights", f"{m['name']}_weights.hpp",
                        "--model-header", f"{m['name']}_model.hpp"], check=True,
                       capture_output=True)
        lines.append(f'#include "{m["name"]}_model.hpp"')
    lines += ["static uint32_t bitsOf(float v) { uint32_t b; std::memcpy(&b, &v, sizeof(b)); return b; }",
              "template<typename D> static bool same(const D& a, const D& b)",
              "{ return a.count == b.count && std::memcmp(a.boxes, b.boxes, sizeof(a.boxes)) == 0 &&",
              "  std::memcmp(a.classes, b.classes, sizeof(a.classes)) == 0 &&",
              "  std::memcmp(a.scores, b.scores, sizeof(a.scores)) == 0; }",
              "int main()\n{"]
    for m in models:
        ns, x = f"m_{m['name']}", m["xs"]
        flat = ", ".join(str(int(v)) for v in x.reshape(-1))
        lines += [f"    {{ static const int8_t xs[{x.size}] = {{{flat}}};",
                  f"      alignas({ns}::kModelArenaAlignment) static int8_t arena[{ns}::kModelArenaSize];",
                  f"      std::printf(\"{m['name']}\\n\");",
                  f"      for (int n = 0; n < {len(x)}; ++n)",
                  f"      {{ const int8_t* in = xs + n * {ns}::kModelInputSize;",
                  f"        {ns}::ModelDetections out, layered;",
                  f"        {ns}::forward(in, out, arena);",
                  f"        for (std::size_t l = 0; l < {ns}::kModelLayerCount; ++l) {ns}::forwardLayer(l, in, layered, arena);",
                  "        if (!same(out, layered)) return 4;",
                  "        std::printf(\"%u\", static_cast<unsigned>(out.count));",
                  "        for (std::size_t k = 0; k < out.count; ++k)",
                  "            std::printf(\" %u %u %u %u %d %u\", bitsOf(out.boxes[k].ymin), bitsOf(out.boxes[k].xmin),",
                  "                        bitsOf(out.boxes[k].ymax), bitsOf(out.boxes[k].xmax),",
                  "                        static_cast<int>(out.classes[k]), bitsOf(out.scores[k]));",
                  "        std::printf(\"\\n\"); } }"]
    lines.append("    return 0;\n}")
    src = os.path.join(gen, "main.cpp")
    with open(src, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    exe = os.path.join(gen, "main")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", *CXX_ROUNDING, "-o", exe, src, f"-I{gen}",
                    f"-I{TINYMIND}/cpp", f"-I{TINYMIND}/cpp/include", f"-I{TINYMIND}/include",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0",
                    "-DTINYMIND_ENABLE_STD=0"], check=True)
    return _parse(subprocess.run([exe], check=True, capture_output=True, text=True).stdout)


def detection_checks(tmp: str) -> int:
    """The detection models through both importers and TFLite Micro; prints a
    line per model and returns the number that differ."""
    models = []
    for name, seed, maps, classes, background, options in DETECTION_MODELS:
        g, boxes, scores, anchors = ssd(seed, maps, classes, background)
        blob = g.build(g.detection(boxes, scores, anchors, **options))
        path = os.path.join(tmp, name + ".tflite")
        with open(path, "wb") as f:
            f.write(blob)
        rs = os.path.join(tmp, name + ".rs")
        layers = tt.import_tflite_model(path, rs, name)
        xs = np.random.default_rng(seed).integers(-128, 128, (24, 12, 12, 3)).astype(np.int8)
        models.append(dict(name=name, path=path, rs=rs, xs=xs, blob=blob, layers=layers, options=options))
    got = detection_rust(models, tmp)
    cpp = detection_cpp(models, tmp)
    bad = 0
    for m in models:
        name = m["name"]
        rows = got[name]
        counts = [r[0] for r in rows]
        notes = [f"{'IDENTICAL' if rows == cpp[name] else 'DIFFERENT'} to tinymind (C++)'s importer"]
        ok = rows == cpp[name]
        if tflm_runtime is not None:
            same = rows == tflm_detections(m["blob"], m["xs"])
            ok = ok and same
            notes.append(f"{'IDENTICAL' if same else 'DIFFERENT'} to TFLite Micro")
        else:
            notes.append("TFLite Micro not installed, not compared")
        # The comparison decides something only when some inputs find boxes
        # and none fills the output.
        live = max(counts) > 0 and min(counts) < m["options"]["max_detections"]
        if not live:
            notes.append(f"detections per input {counts}: the comparison decides nothing")
        ok = ok and live
        bad += not ok
        g = m["layers"][-1].geometry
        print(f"{name}: {len(m['layers'])} layers ({', '.join(l.op_type for l in m['layers'])}), "
              f"{g['NumBoxes']} anchors, {'regular' if g['RegularNms'] else 'fast'} NMS, detections per input "
              f"{min(counts)} to {max(counts)} ({sum(counts)} in all): {'; '.join(notes)}")
    return bad


def detection_refusals(tmp: str) -> int:
    """Anchors and scales with which some int8 encoding gives an empty box or
    one that is not finite, each refused with the first such anchor."""
    def broken(index: int, field: int, value: float):
        out = anchors.copy()
        out[index, field] = value
        return out
    _, _, _, anchors = ssd(41, 1, 3, True)
    cases = [(f"anchor field {field} = {value}", broken(7, field, value), {}, 7)
             for field in range(4) for value in (np.nan, np.inf, -np.inf)]
    cases.append(("a zero height", broken(5, 2, 0.0), {}, 5))
    # A negative h_scale puts the narrowest box at encoding 127; a scale of 0,
    # or one that takes exp past a double, gives no finite box.
    cases += [(f"scales {scales}", anchors, dict(scales=scales), 0) for scales in (
        (10.0, 10.0, -1e-6, 5.0), (10.0, 10.0, 1e-7, 5.0), (10.0, 10.0, 5.0, 0.0), (0.0, 10.0, 5.0, 5.0))]
    bad = 0
    for name, a, extra, index in cases:
        g, boxes, scores, _ = ssd(41, 1, 3, True)
        path = os.path.join(tmp, "detection_refused.tflite")
        with open(path, "wb") as f:
            f.write(g.build(g.detection(boxes, scores, a, **detection_options(3, 100, **extra))))
        try:
            tt.import_tflite_model(path, os.path.join(tmp, "detection_refused.rs"), "detection_refused")
            said = "NOT refused"
        except Exception as e:  # a ZeroDivisionError or an OverflowError is a failure too
            said = f"{type(e).__name__}: {e}"
        if not (said.startswith("ValueError") and f"anchor {index} can decode to an empty" in said):
            print(f"detection with {name}: {said}")
            bad += 1
    print(f"detection refusals: {len(cases) - bad} of {len(cases)}")
    return bad


def fomo_checks(tmp: str, outputs: list) -> int:
    """The fomo model imported with fomo=3: its FomoDecoder type and the C++
    importer's ModelFomoDecoder; the decoder on every output (the main check
    requires those to equal TFLite Micro's) at FOMO_SETTINGS, against the
    code generator's Python mirror of cpp/qfomo.hpp (fomo_decode, verbatim);
    and the C++ generator's refusals."""
    bad = 0
    path = os.path.join(tmp, "fomo.tflite")
    rs = os.path.join(tmp, "fomo_decode.rs")
    layers = tt.import_tflite_model(path, rs, "fomo_decode", fomo=3)
    text = open(rs).read()
    hpp = open(os.path.join(tmp, "cpp", "fomo_model.hpp")).read()
    checks = [("softmax record", layers[-1].geometry == {"Rows": 12, "Height": 4, "Width": 3}),
              ("FomoDecoder", "pub type FomoDecoder = QFomoDecoder<4, 3, 4, 3>;" in text),
              ("FomoWorkspace", "pub type FomoWorkspace = QFomoWorkspace<4, 3>;" in text),
              ("C++ ModelFomoDecoder", "typedef tinymind::QFomoDecoder<4, 3, 4, 3> ModelFomoDecoder;" in hpp),
              ("C++ per-cell softmax", "QSoftmaxFixedPoint1D<12, 4>" in hpp)]
    for what, ok in checks:
        bad += not ok
        if not ok:
            print(f"fomo: {what} MISSING")
    flat = ", ".join(str(int(v)) for row in outputs for v in row)
    main = [f"#[path = {_rust_str(rs)}]\nmod fomo_decode;",
            "use tinymind::int8::QFomoDetection;",
            "fn main() {",
            f"    let outputs: [i8; {sum(len(r) for r in outputs)}] = [{flat}];",
            "    let mut work = fomo_decode::FomoWorkspace::new();",
            "    for (threshold, min_cells, diagonals) in ["
            + ", ".join(f"({t}, {m}, {'true' if d else 'false'})" for t, m, d in FOMO_SETTINGS) + "] {",
            "        let decoder = fomo_decode::FomoDecoder { threshold, min_cells, connect_diagonals: diagonals };",
            "        for o in outputs.chunks_exact(size_of::<fomo_decode::Output>()) {",
            "            let mut scores: fomo_decode::Output = Default::default();",
            "            for (d, &v) in scores.as_flattened_mut().as_flattened_mut().iter_mut().zip(o) { *d = v; }",
            "            let mut found = [QFomoDetection::default(); 3];",
            "            let n = decoder.decode(&scores, &mut found, &mut work);",
            "            for d in &found[..n] {",
            "                print!(\"{} {} {} {} {} \", d.y, d.x, d.cells, d.class_index, d.score);",
            "            }",
            "            println!();",
            "        }",
            "    }",
            "}"]
    proj = os.path.join(tmp, "rust_fomo")
    os.makedirs(os.path.join(proj, "src"))
    with open(os.path.join(proj, "Cargo.toml"), "w") as fh:
        fh.write('[package]\nname = "verify_fomo"\nversion = "0.0.0"\nedition = "2024"\n\n'
                 f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
    with open(os.path.join(proj, "src", "main.rs"), "w") as fh:
        fh.write("\n".join(main) + "\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "tflite-import-test"))
    run = subprocess.run(["cargo", "run", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit("cargo failed:\n" + run.stderr)
    lines = run.stdout.split("\n")
    rows = [list(r) for r in outputs]
    groups = multi = differ = k = 0
    for threshold, min_cells, diagonals in FOMO_SETTINGS:
        for row in rows:
            found = tt.ti._codegen().fomo_decode(np.array(row), 4, 3, 4, threshold, min_cells, bool(diagonals), 3)
            want = [v for det in found for v in det]
            differ += [int(v) for v in lines[k].split()] != want
            groups += len(found)
            multi += sum(1 for det in found if det[2] > 1)
            k += 1
    bad += differ > 0 or multi <= 20 or groups <= 200
    print(f"fomo decoder: {len(rows)} outputs x {len(FOMO_SETTINGS)} settings, {groups} detections "
          f"({multi} of several cells), {'IDENTICAL' if not differ else f'{differ} rows DIFFERENT'} to "
          "tinymind (C++)'s Python mirror (fomo_decode)" + ("" if multi > 20 and groups > 200 else
                                                             "; too few groups, the check proves little"))
    # tinymind (C++)'s generator's refusals.
    refusals = [(os.path.join(tmp, "mlp.tflite"), dict(fomo=3), "fomo= needs"),
                (path, dict(streaming=True), "more than one row"),
                (path, dict(adapt=[tt.parse_tflite_model(path)[0].name]), "more than one row")]
    for model, opts, pattern in refusals:
        try:
            tt.import_tflite_model(model, os.path.join(tmp, "fomo_refused.rs"), "fomo_refused", **opts)
            print(f"fomo {opts}: NOT refused")
            bad += 1
        except ValueError as e:
            ok = pattern in str(e)
            bad += not ok
            print(f"fomo {opts}: refused{'' if ok else ' with an unexpected message'} ({e})")
    return bad


def row_stream_refusals(tmp: str) -> int:
    """row_stream's refusals, each with the message tinymind (C++)'s
    generator gives for the same options (run on the checkout's importer in
    a fresh interpreter), and a model with no stage to stream, which
    row_stream=True must leave without one on both sides."""
    bad = 0
    cnn = os.path.join(tmp, "cnn.tflite")
    limit = tt.ti._codegen().row_stream_prefix(tt.parse_tflite_model(cnn))
    cases = [(cnn, dict(row_stream=1)), (cnn, dict(row_stream="2")), (cnn, dict(row_stream=limit + 1)),
             (cnn, dict(row_stream=2, weights_blob=True)), (cnn, dict(row_stream=2, int4_conv=True)),
             (cnn, dict(row_stream=True, adapt=[tt.parse_tflite_model(cnn)[0].name])),
             (os.path.join(tmp, "s16_cnn.tflite"), dict(row_stream=True)),
             (os.path.join(tmp, "stream_h.tflite"), dict(row_stream=True, streaming=True)),
             (os.path.join(tmp, "svdf8.tflite"), dict(row_stream=2)),
             (os.path.join(tmp, "mlp.tflite"), dict(row_stream=True))]
    script = os.path.join(TINYMIND, "apps", "import_tflite")
    for model, opts in cases:
        name = os.path.basename(model)[:-len(".tflite")]
        try:
            _, gen = tt.import_tflite_model(model, os.path.join(tmp, "rows_refused.rs"), "rows_refused",
                                            return_generated=True, **opts)
            ours = f"no stage ({gen.row_stream} layers)" if gen.row_stream == 0 else "NOT refused"
        except ValueError as e:
            ours = str(e)
        cpp_code = (
            "import sys\n"
            f"sys.path.insert(0, {script!r})\n"
            "import tinymind_import_tflite as t\n"
            "try:\n"
            f"    t.import_tflite_model_with_code({model!r}, {os.path.join(tmp, 'rows_w.hpp')!r}, "
            f"{os.path.join(tmp, 'rows_m.hpp')!r}, 'rows', **{opts!r})\n"
            "    print('no stage (0 layers)' if 'QRowBandRun' not in open("
            f"{os.path.join(tmp, 'rows_m.hpp')!r}).read() else 'NOT refused')\n"
            "except ValueError as e:\n"
            "    print(e)\n")
        cpp = subprocess.run([sys.executable, "-I", "-B", "-c", cpp_code], check=True, capture_output=True,
                             text=True).stdout.strip()
        same = ours == cpp and ours != "NOT refused"
        bad += not same
        print(f"row_stream {name} {opts}: {ours}" + ("" if same else f"; DIFFERENT, tinymind (C++): {cpp}"))
    # Ours only: the stack form has no arena to stream through.
    try:
        tt.import_tflite_model(cnn, os.path.join(tmp, "rows_refused.rs"), "rows_refused", arena=False,
                               row_stream=2)
        print("row_stream without the arena: NOT refused")
        bad += 1
    except ValueError as e:
        ok = "needs the arena option" in str(e)
        bad += not ok
        print(f"row_stream without the arena: refused{'' if ok else ' with an unexpected message'} ({e})")
    return bad


# Models the uncertainty check imports with uncertainty=True: int8 and
# 16x8, ending in a softmax (the probability score) or not (the logit gap).
UNCERTAINTY_MODELS = ("cnn", "mlp", "s16_cnn", "s16_mlp")


def uncertainty_checks(tmp: str, got: dict) -> int:
    """UNCERTAINTY_MODELS imported with uncertainty=True: model_uncertainty
    on every output the main check compares (equal to the C++ importer's
    and TFLite Micro's), against the scores' definitions (the C++ test's
    check on TFLite Micro's outputs); the function tinymind (C++)'s importer
    writes into its model.hpp given --uncertainty; and its refusals."""
    bad = 0
    main = []
    expected = []
    for name in UNCERTAINTY_MODELS:
        path = os.path.join(tmp, f"{name}.tflite")
        key = f"{name}_uncertainty"
        rs = os.path.join(tmp, f"{key}.rs")
        layers = tt.import_tflite_model(path, rs, key, uncertainty=True)
        softmax = layers[-1].op_type == "Softmax"
        text = open(rs).read()
        gen = os.path.join(tmp, "cpp_uncertainty")
        subprocess.run([sys.executable, "-I", "-B", os.path.join(TINYMIND, "apps", "import_tflite",
                                                                  "tinymind_import_tflite.py"),
                        path, "--namespace", f"m_{key}", "--out-dir", gen, "--weights", f"{key}_weights.hpp",
                        "--model-header", f"{key}_model.hpp", "--uncertainty"], check=True, capture_output=True)
        hpp = open(os.path.join(gen, f"{key}_model.hpp")).read()
        cpp_fn = "qMaxProbUncertainty" if "qMaxProbUncertainty(output" in hpp else (
            "qMarginUncertainty" if "qMarginUncertainty(output" in hpp else None)
        rust_fn = ("qMaxProbUncertainty" if "max_prob_uncertainty(output" in text else
                   "qMarginUncertainty" if "margin_uncertainty(output" in text else None)
        same = cpp_fn is not None and cpp_fn == rust_fn and (cpp_fn == "qMaxProbUncertainty") == softmax
        bad += not same
        if not same:
            print(f"{name}: uncertainty function {rust_fn} here, {cpp_fn} in the C++ module")
        rows = [list(r) for r in got[name]]
        wide = name.startswith("s16")
        storage_max, score_max = (32767, 65535) if wide else (127, 255)
        for row in rows:
            best = max(row)
            k = row.index(best)
            if softmax:
                expected.append((storage_max - best, k))
            else:
                second = max(v for i, v in enumerate(row) if i != k)
                expected.append((score_max - (best - second), k))
        et = "i16" if wide else "i8"
        flat = ", ".join(str(int(v)) for row in rows for v in row)
        main += [f"#[path = {_rust_str(rs)}]\nmod {key};",
                 f"fn run_{key}() {{",
                 f"    let outputs: [{et}; {sum(len(r) for r in rows)}] = [{flat}];",
                 f"    for o in outputs.chunks_exact(size_of::<{key}::Output>() / size_of::<{et}>()) {{",
                 f"        let mut out: {key}::Output = Default::default();",
                 "        for (d, &v) in out.iter_mut().zip(o) { *d = v; }",
                 f"        let tinymind::int8::uncertainty::Prediction {{ class, uncertainty: score }} = {key}::model_uncertainty(&out);",
                 "        println!(\"{score} {class}\");",
                 "    }",
                 "}"]
    main += ["fn main() {"] + [f"    run_{n}_uncertainty();" for n in UNCERTAINTY_MODELS] + ["}"]
    proj = os.path.join(tmp, "rust_uncertainty")
    os.makedirs(os.path.join(proj, "src"))
    with open(os.path.join(proj, "Cargo.toml"), "w") as fh:
        fh.write('[package]\nname = "verify_uncertainty"\nversion = "0.0.0"\nedition = "2024"\n\n'
                 f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
    with open(os.path.join(proj, "src", "main.rs"), "w") as fh:
        fh.write("\n".join(main) + "\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "tflite-import-test"))
    run = subprocess.run(["cargo", "run", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit("cargo failed:\n" + run.stderr)
    got_scores = [tuple(int(v) for v in line.split()) for line in run.stdout.split("\n") if line]
    differ = sum(a != b for a, b in zip(got_scores, expected)) + abs(len(got_scores) - len(expected))
    distinct = len(set(s for s, _ in got_scores))
    bad += differ > 0 or distinct < 20
    print(f"uncertainty: {len(expected)} outputs of {', '.join(UNCERTAINTY_MODELS)}, {distinct} distinct scores, "
          f"{'IDENTICAL' if not differ else f'{differ} DIFFERENT'} to the scores' definitions; the C++ module "
          "writes the same score function" + ("" if distinct >= 20 else "; too few distinct scores"))
    # tinymind (C++)'s generator's refusals.
    refusals = [(os.path.join(tmp, "fomo.tflite"), "more than one row"),
                (os.path.join(tmp, "det_fast.tflite"), "uncertainty= needs")]
    for model, pattern in refusals:
        try:
            tt.import_tflite_model(model, os.path.join(tmp, "uncertainty_refused.rs"), "uncertainty_refused",
                                   uncertainty=True)
            print(f"uncertainty {os.path.basename(model)}: NOT refused")
            bad += 1
        except ValueError as e:
            ok = pattern in str(e)
            bad += not ok
            print(f"uncertainty {os.path.basename(model)}: refused{'' if ok else ' with an unexpected message'} "
                  f"({e})")
    return bad


def recon_dense():
    """A dense autoencoder over 20 values."""
    g = tb.Graph(81, (1, 20), 0.05, -7)
    x = g.dense(g.input, 12, act="relu", gain=0.6)
    x = g.dense(x, 4, act="relu", gain=0.6)
    return g, g.dense(x, 20, per_channel=True, gain=0.6)


def recon_maps():
    """A convolutional autoencoder of 8 x 6 x 3 maps ending in LOGISTIC."""
    g = tb.Graph(82, (1, 8, 6, 3), 0.004, -128)
    x = g.conv(g.input, 6, 3, act="relu", stride=2)
    x = g.resize(x, 8, 6)
    return g, g.logistic(g.conv(x, 3, 3))


def recon_s16():
    """The dense autoencoder as a 16x8 model."""
    g = tb.Graph(83, (1, 20), 0.0002, 0, sixteen=True)
    x = g.dense(g.input, 12, act="relu", gain=0.6)
    x = g.dense(x, 4, act="relu", gain=0.6)
    return g, g.dense(x, 20, gain=0.6)


def recon_turned():
    """As many outputs as inputs, in another shape."""
    g = tb.Graph(84, (1, 6, 4, 2), 0.05, 0)
    return g, g.conv(g.max_pool(g.input, 2), 8, 1)


def recon_range():
    """An input scale 256 times the output's, which no score can cover."""
    g = tb.Graph(85, (1, 6), 1.0, 0)
    return g, g.logistic(g.dense(g.input, 6, gain=0.01))


RECONSTRUCTION_MODELS = [("recon_dense", recon_dense), ("recon_maps", recon_maps), ("recon_s16", recon_s16)]


def reconstruction_checks(tmp: str) -> int:
    """RECONSTRUCTION_MODELS imported with reconstruction=True: every output
    and model_reconstruction_error against tinymind (C++)'s importer's
    model.hpp (modelReconstructionError), the scores also against its Python
    mirror (reconstruction_scores) and against their definition in float
    from the tensors' grids, the outputs against TFLite Micro's; and the
    refusals, each with the C++ generator's message."""
    bad = 0
    main = []
    cpp = ["#include <cstdio>", "#include <cstdint>"]
    cpp_main = []
    gen = os.path.join(tmp, "cpp_reconstruction")
    runs = []
    for name, build in RECONSTRUCTION_MODELS:
        g, out = build()
        blob = g.build(out)
        path = os.path.join(tmp, f"{name}.tflite")
        with open(path, "wb") as fh:
            fh.write(blob)
        rs = os.path.join(tmp, f"{name}.rs")
        layers, info = tt.import_tflite_model(path, rs, name, reconstruction=True, return_generated=True)
        subprocess.run([sys.executable, "-I", "-B", os.path.join(TINYMIND, "apps", "import_tflite",
                                                                  "tinymind_import_tflite.py"),
                        path, "--namespace", f"m_{name}", "--out-dir", gen, "--weights", f"{name}_weights.hpp",
                        "--model-header", f"{name}_model.hpp", "--reconstruction"], check=True, capture_output=True)
        # Without the option nothing changes but the two items.
        plain = os.path.join(tmp, f"{name}_plain.rs")
        tt.import_tflite_model(path, plain, name)
        with_option, without = open(rs).read(), open(plain).read()
        at = with_option.index("/// The grids `model_reconstruction_error`")
        end = with_option.index("\n}\n", with_option.index("pub fn model_reconstruction_error")) + 3
        same = "econstruction" not in without and with_option[:at] + with_option[end:] == without
        bad += not same
        if not same:
            print(f"{name}: the option changes more than its two items")
        # 48 inputs: the graph's 16 samples and 32 random ones near the zero point.
        rng = np.random.default_rng(len(name))
        zp, wide = layers[0].input_zp, g.sixteen
        near = rng.integers(0, 90, (32,) + g.samples.shape[1:]) * (200 if wide else 1) + (0 if wide else zp)
        xs = np.concatenate([g.samples, np.clip(near, g.qmin, g.qmax).astype(g.samples.dtype)])
        runs.append((name, g, blob, layers, info, xs))
        et, ct = ("i16", "int16_t") if wide else ("i8", "int8_t")
        flat = ", ".join(str(int(v)) for v in xs.reshape(-1))
        depth = ".as_flattened_mut()" * (len(xs.shape) - 2)
        flat_out = ".as_flattened()" * (len(g.tensors[out].shape) - 2)
        main += [f"#[path = {_rust_str(rs)}]\nmod {name};",
                 f"fn run_{name}() {{",
                 f"    let xs: [{et}; {xs.size}] = [{flat}];",
                 f"    let mut arena: {name}::Arena = [0; _];",
                 f"    for x in xs.chunks_exact({xs[0].size}) {{",
                 f"        let mut input: {name}::Input = [Default::default(); _];",
                 f"        input{depth}.copy_from_slice(x);",
                 f"        let out = {name}::forward(&input, &mut arena);",
                 f"        for v in out{flat_out} {{ print!(\"{{v}} \"); }}",
                 f"        println!(\"{{}}\", {name}::model_reconstruction_error(&input, &out));",
                 "    }",
                 "}"]
        cpp.append(f'#include "{name}_model.hpp"')
        ns = f"m_{name}"
        cpp_main += [f"    {{ static const {ct} xs[{xs.size}] = {{{flat}}};",
                     f"      alignas({ns}::kModelArenaAlignment) static {ct} arena[{ns}::kModelArenaSize / sizeof({ct}) + 1];",
                     f"      {ct} y[{ns}::kModelOutputSize];",
                     f"      for (int s = 0; s < {len(xs)}; ++s)\n      {{",
                     f"          {ns}::forward(xs + s * {xs[0].size}, y, arena);",
                     "          for (int v : y) std::printf(\"%d \", v);",
                     f"          std::printf(\"%d\\n\", {ns}::modelReconstructionError(xs + s * {xs[0].size}, y));",
                     "      } }"]
    main += ["fn main() {"] + [f"    run_{n}();" for n, _ in RECONSTRUCTION_MODELS] + ["}"]
    proj = os.path.join(tmp, "rust_reconstruction")
    os.makedirs(os.path.join(proj, "src"))
    with open(os.path.join(proj, "Cargo.toml"), "w") as fh:
        fh.write('[package]\nname = "verify_reconstruction"\nversion = "0.0.0"\nedition = "2024"\n\n'
                 f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
    with open(os.path.join(proj, "src", "main.rs"), "w") as fh:
        fh.write("\n".join(main) + "\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "tflite-import-test"))
    run = subprocess.run(["cargo", "run", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit("cargo failed:\n" + run.stderr)
    with open(os.path.join(gen, "main.cpp"), "w") as fh:
        fh.write("\n".join(cpp + ["int main()\n{"] + cpp_main + ["    return 0;\n}"]) + "\n")
    exe = os.path.join(gen, "main")
    subprocess.run(["g++", *CXX_ROUNDING, "-O1", "-Wall", "-Wextra", "-Werror", "-Wpedantic", "-DTINYMIND_ENABLE_QUANTIZATION=1",
                    "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0"]
                   + [f"-I{os.path.join(TINYMIND, *d)}" for d in (("cpp",), ("cpp", "include"), ("include",))]
                   + ["-o", exe, os.path.join(gen, "main.cpp")], check=True)
    theirs = subprocess.run([exe], check=True, capture_output=True, text=True).stdout.split("\n")
    ours = run.stdout.split("\n")
    at = 0
    for name, g, blob, layers, info, xs in runs:
        got = np.array([[int(v) for v in line.split()] for line in ours[at:at + len(xs)]], dtype=np.int64)
        same_cpp = ours[at:at + len(xs)] == theirs[at:at + len(xs)]
        at += len(xs)
        outputs, scores = got[:, :-1], got[:, -1]
        wide = g.sixteen
        flat = xs.reshape(len(xs), -1).astype(np.int64)
        mirror, _ = tt.ti._codegen().reconstruction_scores(flat, outputs, *info.reconstruction,
                                                           activation_bits=16 if wide else 8)
        first, last = layers[0], layers[-1]
        e = (flat - first.input_zp) * first.input_scale - (outputs - last.output_zp) * last.output_scale
        want = np.minimum(65535.0, (1.0 if wide else 256.0) * np.sqrt((e ** 2).mean(axis=1)) / last.output_scale)
        worst = float(np.abs(scores - want).max())
        unsaturated = int((scores < 65535).sum())
        ratio = first.input_scale / last.output_scale
        notes = [f"{'IDENTICAL' if same_cpp else 'DIFFERENT'} to tinymind (C++)'s importer",
                 f"scores {'IDENTICAL' if np.array_equal(mirror, scores) else 'DIFFERENT'} to its Python mirror",
                 f"at most {worst:.2f} from their definition in float"]
        ok = same_cpp and np.array_equal(mirror, scores) and worst <= (1.6 if wide else 9.1)
        if tflm_runtime is not None:
            ref = tflm(blob, xs, (first.input_scale, first.input_zp), (last.output_scale, last.output_zp),
                       False, False, (g.qmin, g.qmax))
            same = [list(r) for r in outputs] == [list(r) for r in ref]
            ok = ok and same
            notes.append(f"outputs {'IDENTICAL' if same else 'DIFFERENT'} to TFLite Micro")
        if unsaturated < 30 or len(set(scores.tolist())) < 30 or abs(ratio - 1) < 0.001:
            ok = False
            notes.append("saturated or degenerate scores, or equal grids: the check proves little")
        bad += not ok
        print(f"{name}: {len(xs)} reconstruction errors, {unsaturated} below 65535, input scale {ratio:.3f} "
              f"output steps: {'; '.join(notes)}")
    return bad + reconstruction_refusals(tmp)


def reconstruction_refusals(tmp: str) -> int:
    """reconstruction='s refusals, each with the message tinymind (C++)'s
    generator gives for the same options."""
    bad = 0
    for name, build in (("recon_turned", recon_turned), ("recon_range", recon_range)):
        g, out = build()
        with open(os.path.join(tmp, f"{name}.tflite"), "wb") as fh:
            fh.write(g.build(out))
    script = os.path.join(TINYMIND, "apps", "import_tflite")
    for name, opts, pattern in (("cnn", {}, "ends in a Softmax"), ("fomo", {}, "ends in a Softmax"),
                                ("constants", {}, "ends in a ArgMax"),
                                ("det_fast", {}, "ends in a DetectionPostProcess"),
                                ("mlp", {}, "not 4 for an input of 12"),
                                ("recon_turned", {}, "for an input of (6, 4, 2)"),
                                ("recon_range", {}, "times the output's"),
                                ("recon_dense", dict(weights_blob=True), "excludes streaming and weights_blob"),
                                ("stream_w", dict(streaming=True), "excludes streaming and weights_blob")):
        model = os.path.join(tmp, f"{name}.tflite")
        try:
            tt.import_tflite_model(model, os.path.join(tmp, "recon_refused.rs"), "recon_refused",
                                   reconstruction=True, **opts)
            ours = "NOT refused"
        except ValueError as e:
            ours = str(e)
        cpp_code = (
            "import sys\n"
            f"sys.path.insert(0, {script!r})\n"
            "import tinymind_import_tflite as t\n"
            "try:\n"
            f"    t.import_tflite_model_with_code({model!r}, {os.path.join(tmp, 'recon_w.hpp')!r}, "
            f"{os.path.join(tmp, 'recon_m.hpp')!r}, 'recon', reconstruction=True, **{opts!r})\n"
            "    print('NOT refused')\n"
            "except ValueError as e:\n"
            "    print(e)\n")
        cpp = subprocess.run([sys.executable, "-I", "-B", "-c", cpp_code], check=True, capture_output=True,
                             text=True).stdout.strip()
        same = ours == cpp and pattern in ours
        bad += not same
        print(f"reconstruction {name} {opts}: {ours}" + ("" if same else f"; DIFFERENT, tinymind (C++): {cpp}"))
    return bad


# Means over maps at and past the size whose i32 sum always fits (tinymind
# (C++) #401's MeanAccumulator test): (bits, H, W, channels, input zero point,
# output zero point, weight blob, whether the sum must be an i64).
WIDE_MEANS = [
    (16, 256, 256, 2, 0, 0, False, False), (16, 1, 65537, 1, 0, 0, False, True), (16, 512, 511, 2, 0, 0, False, True),
    (8, 8421504, 1, 1, -128, -128, False, False), (8, 8421505, 1, 1, -128, -128, False, True),
    (8, 8421504, 1, 1, 127, 127, True, False), (8, 4096, 4095, 1, 127, 127, True, True)]
WIDE_MEAN_SCALES = (1.0, 1.5)   # 1.5 leaves a multiplier the division by the area takes below 2^30
WIDE_MEAN_INPUTS = 4            # all lowest, all highest, a third of it, and one lowest in every four


def _mean_layers(ti, mean_requantizer, blob, bits, h, w, c, zp, z_out, s_out):
    """A Mean record for either importer's modules. blob: a dense layer that
    copies its one input follows, since a weight blob needs some weight."""
    mult, shift = mean_requantizer(1.0, s_out, h * w)
    top = 1 << (bits - 1)
    mean = ti.OnnxQuantizedLayer(
        op_type="Mean", name="mean", input_name="x", input_scale=1.0, input_zp=zp, output_name="y",
        output_scale=s_out, output_zp=z_out, multipliers=[mult], shifts=[shift],
        geometry={"InputHeight": h, "InputWidth": w, "InputChannels": c}, sources=[-1],
        act_min=-top, act_max=top - 1, activation_bits=bits)
    if not blob:
        return [mean]
    mult, shift = ti.quantize_multiplier(1.0)
    return [mean, ti.OnnxQuantizedLayer(
        op_type="Dense", name="copy", input_name="y", input_scale=s_out, input_zp=z_out, output_name="z",
        output_scale=s_out, output_zp=z_out, weight=np.ones((1, 1), dtype=np.int8), weight_scale=1.0,
        weight_scales=[1.0], bias_scale=s_out, multipliers=[mult], shifts=[shift],
        geometry={"NumInputs": 1, "NumOutputs": 1}, sources=[0], act_min=-top, act_max=top - 1)]


# Run in its own interpreter: tinymind (C++)'s modules have our modules' names.
WIDE_MEAN_CPP = """
import json, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import tinymind_import_tflite as tt
%s
gen = sys.argv[2]
for name, spec in json.load(sys.stdin):
    blob = name.endswith("_blob")
    layers = _mean_layers(tt.ti, tt.mean_requantizer, blob, *spec)
    tt.ti.emit_weights_header(os.path.join(gen, name + "_w.hpp"), "m_" + name, layers)
    out = tt.cg.emit_model_header(os.path.join(gen, name + ".hpp"), "m_" + name, layers, name + "_w.hpp",
                                  activation_bits=spec[0], weights_blob=blob)
    if blob:
        with open(os.path.join(gen, name + ".bin"), "wb") as f:
            f.write(bytes(out.blob.data))
"""


def wide_mean_checks(tmp: str) -> int:
    """Means whose sum can pass an i32: the generated module's outputs must be
    tinymind (C++)'s and the exact average, rounded. TFLite Micro's own sum
    overflows there. Returns the failures."""
    import inspect
    import json
    gen = os.path.join(tmp, "cpp_wide_mean")
    proj = os.path.join(tmp, "rust_wide_mean")
    os.makedirs(gen)
    os.makedirs(os.path.join(proj, "src"))
    specs, bad = [], 0
    rs = ["fn value(k: usize, i: usize, lo: i32, hi: i32) -> i32 {",
          "    match k { 0 => lo, 1 => hi, 2 => hi / 3, _ => if i % 4 != 0 { hi } else { lo } }", "}"]
    body = []
    cpp = ["#include <cstdio>", "#include <cstdint>", "#include <vector>"]
    cpp_body = ["static long value(int k, long i, long lo, long hi)",
                "{ return (k == 0) ? lo : ((k == 1) ? hi : ((k == 2) ? hi / 3 : ((i % 4) ? hi : lo))); }", "int main()\n{"]
    for bits, h, w, c, zp, z_out, blob, wide in WIDE_MEANS:
        for s_out in WIDE_MEAN_SCALES:
            name = f"mean{bits}_{h}x{w}x{c}_s{round(10 * s_out)}" + ("_blob" if blob else "")
            spec = (bits, h, w, c, zp, z_out, s_out)
            specs.append((name, spec, wide))
            layers = _mean_layers(tt.ti, tt.mean_requantizer, blob, *spec)
            path = os.path.join(proj, "src", f"{name}.rs")
            tt.ti.emit_rust_module(path, name, layers, activation_bits=bits, arena=True, weights_blob=blob,
                                   source="tflite")
            text = open(path).read()
            if ("fn mean_wide<" in text) != wide or ("fn mean<" in text) == wide:
                print(f"{name}: the sum is not {'an i64' if wide else 'an i32'}")
                bad += 1
            params = "&params, " if blob else ""
            if blob:
                tt.ti.write_weights_blob(os.path.join(proj, f"{name}.bin"), layers)
            rs.append(f"mod {name};")
            body += ["    {"] + ([
                f"        let blob: Vec<i8> = std::fs::read({_rust_str(os.path.join(proj, name + '.bin'))}).unwrap()"
                ".into_iter().map(|b| b as i8).collect();",
                f"        let params = {name}::bind_weights(&blob).unwrap();"] if blob else []) + [
                f"        println!(\"{name}\");",
                f"        let mut x: Box<{name}::Input> = vec![[[0i{bits}; {c}]; {w}]; {h}].into_boxed_slice()"
                ".try_into().unwrap();",
                f"        for k in 0..{WIDE_MEAN_INPUTS} {{",
                f"            for (i, v) in x.as_flattened_mut().as_flattened_mut().iter_mut().enumerate() {{",
                f"                *v = value(k, i / {c} + i % {c}, i{bits}::MIN.into(), i{bits}::MAX.into()) as i{bits};",
                "            }",
                f"            let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES / {bits // 8}];",
                f"            let y = {name}::forward({params}&x, &mut arena);",
                f"            for v in y{'' if blob else '.as_flattened().as_flattened()'} {{ print!(\"{{v}} \"); }}",
                "            println!();", "        }", "    }"]
            t = f"int{bits}_t"
            cpp.append(f'#include "{name}.hpp"')
            cpp_body += [f"    {{ std::vector<{t}> x({h * w * c}L);"]
            if blob:
                cpp_body += [f"      static uint8_t blob[m_{name}::kModelBlobSize]; static m_{name}::ModelParams params;",
                             f"      std::FILE* f = std::fopen(\"{os.path.join(gen, name + '.bin')}\", \"rb\");",
                             "      const std::size_t n = f ? std::fread(blob, 1, sizeof(blob), f) : 0;",
                             "      if (f) std::fclose(f);",
                             f"      if (m_{name}::bindWeights(blob, n, params) != tinymind::WeightBlobStatus::Ok) return 1;"]
            cpp_body += [f"      std::printf(\"{name}\\n\");",
                         f"      for (int k = 0; k < {WIDE_MEAN_INPUTS}; ++k)",
                         f"      {{ for (long i = 0; i < {h * w * c}L; ++i) x[i] = static_cast<{t}>("
                         f"value(k, i / {c} + i % {c}, {-(1 << (bits - 1))}, {(1 << (bits - 1)) - 1}));",
                         f"        {t} y[{c}] = {{}};",
                         f"        alignas(16) static {t} arena[m_{name}::kModelArenaSize / sizeof({t}) + 1];",
                         f"        m_{name}::forward({'params, ' if blob else ''}x.data(), y, arena);",
                         f"        for (int c = 0; c < {c}; ++c) std::printf(\"%d \", static_cast<int>(y[c]));",
                         "        std::printf(\"\\n\"); } }"]
    script = WIDE_MEAN_CPP % inspect.getsource(_mean_layers)
    subprocess.run([sys.executable, "-I", "-B", "-c", script, os.path.join(TINYMIND, "apps", "import_tflite"), gen],
                   input=json.dumps([s[:2] for s in specs]), check=True, text=True, stdout=subprocess.DEVNULL)
    src, exe = os.path.join(gen, "main.cpp"), os.path.join(gen, "main")
    with open(src, "w") as f:
        f.write("\n".join(cpp + cpp_body + ["    return 0;\n}"]) + "\n")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", *CXX_ROUNDING, "-o", exe, src, f"-I{gen}",
                    f"-I{TINYMIND}/cpp", f"-I{TINYMIND}/cpp/include", f"-I{TINYMIND}/include",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0"],
                   check=True)
    want = _parse(subprocess.run([exe], check=True, capture_output=True, text=True).stdout)
    with open(os.path.join(proj, "Cargo.toml"), "w") as f:
        f.write('[package]\nname = "widemean"\nversion = "0.0.0"\nedition = "2024"\n\n'
                f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
    with open(os.path.join(proj, "src", "main.rs"), "w") as f:
        f.write("\n".join(["#![allow(dead_code)]"] + rs + ["fn main() {"] + body + ["}"]) + "\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "tflite-import-test"))
    run = subprocess.run(["cargo", "run", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit("cargo failed:\n" + run.stderr)
    got = _parse(run.stdout)
    for name, (bits, h, w, c, zp, z_out, s_out), wide in specs:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        area = h * w
        # Rounded to nearest, plus what a multiplier cut to 16 bits is off by
        # at int16's full scale.
        bound = 1.01 if wide and bits == 16 else 0.51
        exact = []
        for k in range(WIDE_MEAN_INPUTS):
            for ch in range(c):
                low = (area + ch + 3) // 4 - (ch + 3) // 4   # pixels p with (p + ch) % 4 == 0
                m = (lo, hi, hi // 3, (low * lo + (area - low) * hi) / area)[k]
                exact.append(min(max((m - zp) / s_out + z_out, lo), hi))
        flat = [v for row in got[name] for v in row]
        near = len(flat) == len(exact) and all(abs(y - e) <= bound for y, e in zip(flat, exact))
        same = got[name] == want[name]
        bad += not (same and near)
        print(f"{name}: {'i64' if wide else 'i32'} sum, {len(flat)} outputs: {'IDENTICAL' if same else 'DIFFERENT'} to "
              f"tinymind (C++)'s importer; {'the exact average, rounded' if near else f'NOT the average: {flat}, {exact}'}")
    return bad


def weighted_sum_checks() -> int:
    """Layers whose i32 sum some input overflows (tinymind (C++) #405): refused,
    or for a 16x8 layer with i32 biases a warning; an SVDF whose sum over its
    history can pass an i32, a warning (#404); and the tap weight of an ONNX
    average pool, which keeps its sum inside an i32 (#401). Returns the
    failures."""
    import warnings
    bad = 0

    def record(op, weight, zp=-128, bias=None, bits=8):
        mult, shift = tt.ti.quantize_multiplier(1.0 / (1 << 24))
        n = int(np.prod(weight.shape[1:]))
        return tt.ti.OnnxQuantizedLayer(
            op_type=op, name="layer", input_name="x", input_scale=1.0, input_zp=zp, output_name="y",
            output_scale=float(1 << 24), output_zp=0, weight=weight, weight_scale=1.0, weight_scales=[1.0],
            bias=bias, bias_scale=1.0, multipliers=[mult], shifts=[shift],
            geometry={"NumInputs": n, "NumOutputs": weight.shape[0]}, sources=[-1],
            act_min=-(1 << (bits - 1)), act_max=(1 << (bits - 1)) - 1, activation_bits=bits)

    def full(*shape, v=127):
        return np.full(shape, v, dtype=np.int8)

    limit = 0x7FFFFFFF // (127 * 255)
    spare = 0x7FFFFFFF - limit * 127 * 255
    centred = 0x7FFFFFFF // (127 * 128)
    cases = [("a dense layer at the limit", record("Dense", full(1, limit)), "ok"),
             ("one input more", record("Dense", full(1, limit + 1)), "refused"),
             ("small weights", record("Dense", full(1, 1000000, v=8)), "ok"),
             ("a centred input at its limit", record("Dense", full(1, centred), zp=0), "ok"),
             ("a centred input past it", record("Dense", full(1, centred + 1), zp=0), "refused"),
             ("a convolution", record("Conv", full(1, 67, 33, 32, v=-127)), "refused"),
             ("a transposed convolution", record("ConvTranspose", full(1, 67, 33, 32, v=-127)), "refused"),
             ("a depthwise convolution", record("DepthwiseConv", full(1, 266, 266, v=-127)), "refused"),
             ("an SVDF", record("SVDF", full(1, 70000, v=-127)), "refused")]
    for sign in (-1, 1):
        for more, verdict in ((0, "ok"), (1, "refused")):
            cases.append((f"a bias of {sign * (spare + more)}", record(
                "Dense", full(1, limit), bias=np.array([sign * (spare + more)], dtype=np.int32)), verdict))
    for n, dtype, verdict in ((516, np.int32, "ok"), (517, np.int32, "warned"), (5000, np.int64, "ok")):
        cases.append((f"16x8, {n} inputs, {dtype.__name__} bias", record(
            "Dense", full(1, n), zp=0, bits=16, bias=np.zeros(1, dtype=dtype)), verdict))

    def verdict_of(call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                call()
            except ValueError as e:
                return "refused" if "past the int32 accumulator" in str(e) else f"refused for another reason: {e}"
        return "warned" if any("past the int32 accumulator" in str(w.message) for w in caught) else "ok"

    for what, layer, want in cases:
        got = verdict_of(lambda: tt.cg.check_weighted_sums([layer]))
        if got != want:
            print(f"weighted sums: {what}: {got}, not {want}")
            bad += 1
    # A bias that does not fit an i32 is refused, not clamped (tinymind (C++)
    # #409), except just past the limit, where a QDQ model's float32 scale can
    # put a bias it stores at the limit. An int4 layer's finer scale enlarges
    # the bias, here seven times.
    def finish(weight, bias, scales):
        weight = np.asarray(weight, dtype=np.int8)
        return tt.ti._finish_weight_layer("Dense", "fc", "x", 1.0, -128, "y", 1.0, 0, weight, scales, bias,
                                          {"NumInputs": weight.shape[1], "NumOutputs": weight.shape[0]})

    def outcome(call):
        try:
            return call()
        except ValueError as e:
            return next((k for k in ("does not fit int32", "past the int32 accumulator") if k in str(e)), str(e))

    low, high = -(1 << 31), (1 << 31) - 1
    fits = (high - 7 * 255) // 7
    int4 = lambda b: tt.cg.requantize_int4(finish([[1]], [float(b)], [1.0])).biases.tolist()
    biases = [("at the limits", lambda: finish([[0], [0]], [low, high], [1.0]).bias.tolist(), [low, high]),
              ("just past them", lambda: finish([[0], [0]], [low - 512, high + 512], [1.0]).bias.tolist(), [low, high]),
              ("past the allowance", lambda: finish([[0], [0]], [0, high + 514], [1.0]), "does not fit int32"),
              ("beside a row of zero weights", lambda: finish([[127], [0]], [0.0, 1.0], [1e-10]), "does not fit int32"),
              ("per channel", lambda: finish([[127], [127]], [1.0, 1.0], [1.0, 1e-10]), "does not fit int32"),
              ("of an int4 layer", lambda: int4(fits), [7 * fits]),
              ("whose int4 sum overflows", lambda: int4(fits + 1), "past the int32 accumulator"),
              ("too large in int4", lambda: int4(high // 7 + 100), "does not fit int32")]
    for what, call, want in biases:
        got = outcome(call)
        if got != want:
            print(f"weighted sums: a bias {what}: {got}, not {want}")
            bad += 1
    # An SVDF whose sum over its history can pass an i32 warns (tinymind (C++)
    # #404): 32767 * 32768 twice, plus a bias, is the most it holds. Every
    # feature product here saturates the state at both ends.
    def svdf(bits, memory, time, bias=0, zero_point=0, shift=-1):
        return tt.ti.OnnxQuantizedLayer(
            op_type="SVDF", name="svdf", input_name="x", input_scale=1.0, input_zp=0, output_name="y",
            output_scale=1.0, output_zp=0, weight=full(1, 4), weight_scale=1.0, weight_scales=[1.0],
            bias=np.array([bias], dtype=np.int32), multipliers=[1 << 30], shifts=[20],
            time_weight=np.full((1, memory), time, dtype=np.int16 if bits == 16 else np.int8),
            geometry={"NumInputs": 4, "NumUnits": 1, "Rank": 1, "MemorySize": memory, "StateBits": bits,
                      "StateZeroPoint": zero_point, "FeatureMultiplier": 1 << 30, "FeatureShift": shift},
            sources=[-1])

    def warnings_of(call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        return sum("svdf: an SVDF whose 32-bit sum" in str(w.message) for w in caught)

    room = 0x7FFFFFFF - 2 * 32767 * 32768
    for bits, memory, time, bias, want in ((16, 2, 32767, 0, 0), (16, 2, 32767, -room, 0), (16, 2, 32767, -room - 1, 1),
                                           (16, 3, 32767, 0, 1), (16, 32, 1000, 0, 0), (8, 32, 127, 0, 0)):
        layer = svdf(bits, memory, time, bias)
        got = warnings_of(lambda: tt.cg.check_weighted_sums([layer, layer]))
        if got != want:
            print(f"weighted sums: an SVDF of state {bits}, memory {memory}, bias {bias}: {got} warnings, not {want}")
            bad += 1
    got = tt.cg.svdf_time_sum_bound(svdf(16, 3, 32767))
    if got != 3 * 32767 * 32768:
        print(f"weighted sums: svdf_time_sum_bound: {got}, not {3 * 32767 * 32768}")
        bad += 1
    got = warnings_of(lambda: tt.ti.emit_rust_module(os.devnull, "m", [svdf(16, 3, 32767)], arena=True))
    if got != 1:
        print(f"weighted sums: emit_rust_module: {got} SVDF warnings, not 1")
        bad += 1
    # A history entry that can leave the int8 range warns. The feature product
    # lies in 4 * 127 * [-128, 127], halved and then shifted: [-127, 126.01] after a
    # shift of 8 and [-63.5, 63.01] after 9, which the check rounds outwards. Each
    # zero point is the last that fits, or the next one.
    for bits, zero_point, shift, want in ((8, 0, 0, False), (8, 0, 8, False), (8, 1, 8, True), (8, -1, 8, False),
                                          (8, -2, 8, True), (8, 63, 9, False), (8, 64, 9, True), (8, -64, 9, False),
                                          (8, -65, 9, True), (16, 5, 0, False)):
        layer = svdf(bits, 1, 1, zero_point=zero_point, shift=shift)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tt.cg.check_weighted_sums([layer])
        got = any("an SVDF whose int8 state" in str(w.message) for w in caught)
        if got != want:
            print(f"weighted sums: an SVDF of state {bits}, zero point {zero_point}, shift {shift}: "
                  f"{'a' if got else 'no'} warning about its entries")
            bad += 1
    # Writing a module runs the check.
    got = verdict_of(lambda: tt.ti.emit_rust_module(os.devnull, "m", [record("Dense", full(1, limit + 1))]))
    if got != "refused":
        print(f"weighted sums: emit_rust_module: {got}, not refused")
        bad += 1
    for area, want in ((1, 64), (131586, 64), (131587, 32), (263172, 32), (263173, 16), (8421504, 1), (8421505, None)):
        try:
            got = tt.ti.avg_pool_weight(area)
        except ValueError:
            got = None
        if got != want:
            print(f"avg_pool_weight({area}): {got}, not {want}")
            bad += 1
    print(f"weighted sums: {len(cases) + 1} layers, {len(biases)} biases and 7 pool sizes at and past the i32 limits, "
          f"{'as expected' if not bad else f'{bad} WRONG'}")
    return bad


def elu_checks() -> int:
    """The ELU table against TFLite Micro at grids the models do not have:
    150 random scale pairs, one (2^-4 and 2^-3) that puts half of the
    positive outputs exactly between two steps, and the ten of tinymind
    (C++)'s qelu_golden.hpp, some of which tell a division by the output scale
    from a product with its reciprocal. And the ELUs that are not one
    int8 table are refused: another reader of the float input, a float
    output, and 16x8."""
    bad = 0
    if tflm_runtime is None:
        print("elu tables: tflite-micro not installed, not checked")
    else:
        rng = np.random.default_rng(43)
        q = np.arange(-128, 128, dtype=np.int8).reshape(1, 256)
        wrong, distinct = 0, []
        golden = open(os.path.join(TINYMIND, "unit_test", "quantization", "qelu_golden.hpp")).read()
        golden = re.findall(r"\{0x([0-9A-F]{8})u, (-?\d+), 0x([0-9A-F]{8})u, (-?\d+), \{", golden)
        assert len(golden) == 10
        grids = [(float(np.array(int(a, 16), np.uint32).view(np.float32)), int(za),
                  float(np.array(int(b, 16), np.uint32).view(np.float32)), int(zb)) for a, za, b, zb in golden]
        grids.append((0.0625, 0, 0.125, 0))
        for _ in range(150):
            s = np.float32(10 ** rng.uniform(-3.5, 0))
            grids.append((float(s), int(rng.integers(-128, 128)),
                          float(np.float32(s * 10 ** rng.uniform(-1.0, 0.4))), int(rng.integers(-128, 128))))
        for k, (s_in, z_in, s_out, z_out) in enumerate(grids):
            g = tb.Graph(k, (1, 256), s_in, z_in)
            out = g.elu(g.input)
            g.tensors[out].scales, g.tensors[out].zps = [s_out], [z_out]
            blob = g.build(out)
            layers = tt.parse_tflite_model(blob)
            assert [l.op_type for l in layers] == ["Elu"]
            r = tflm_runtime.Interpreter.from_bytes(blob)
            r.set_input(q, 0)
            r.invoke()
            want = r.get_output(0).reshape(-1).astype(int).tolist()
            wrong += list(layers[0].lut) != want
            distinct.append(len(set(want)))
        bad += wrong > 0
        print(f"elu tables: {len(grids) - wrong} of {len(grids)} IDENTICAL to TFLite Micro's (median {int(np.median(distinct))} "
              "distinct values)")
    for what, sixteen, options, why in (
            ("another reader of its float input", False, dict(extra_reader=True), "a DEQUANTIZE inside the graph"),
            ("a float output", False, dict(keep_float=True), "output is float"),
            ("16x8", True, {}, "not supported in a 16x8 model")):
        g = tb.Graph(42, (1, 16), 0.0002 if sixteen else 0.02, 0, sixteen=sixteen)
        try:
            tt.parse_tflite_model(g.build(g.elu(g.dense(g.input, 8), **options)))
            print(f"elu with {what}: NOT refused")
            bad += 1
        except ValueError as e:
            bad += why not in str(e)
            print(f"elu with {what}: refused{'' if why in str(e) else ' for ANOTHER reason'} ({e})")
    return bad


def option_checks(tmp: str) -> int:
    """Options that are numbers refuse True, which Python takes as 1; and a 16x8 module
    imports `tinymind::int16x8` only when it uses it (rustc warns otherwise)."""
    bad = 0
    path, rs = os.path.join(tmp, "options.tflite"), os.path.join(tmp, "options.rs")
    for sixteen, build, options, want in (
            (False, lambda g: g.dense(g.input, 4), dict(fomo=True), "fomo= is a number"),
            (False, lambda g: g.dense(g.input, 4), dict(palette_bits=True), "palette_bits= is a number"),
            (False, lambda g: g.dense(g.input, 4), dict(overlap="all", overlap_band_rows=True),
             "overlap_band_rows= is a number"),
            (True, lambda g: g.relu(g.input), {}, "without the import"),
            (True, lambda g: g.dense(g.input, 4), {}, "with the import")):
        g = tb.Graph(43, (1, 16), 0.0002 if sixteen else 0.02, 0, sixteen=sixteen)
        with open(path, "wb") as f:
            f.write(g.build(build(g)))
        try:
            tt.import_tflite_model(path, rs, "options", **options)
            with open(rs) as f:
                got = "with the import" if "use tinymind::int16x8::*;" in f.read() else "without the import"
        except ValueError as e:
            got = str(e)
        if not got.startswith(want):
            bad += 1
            print(f"options: {options or ('16x8 module',)}: {got}, not {want}")
    print(f"options that are numbers, and the 16x8 import: {'as they should be' if not bad else f'{bad} WRONG'}")
    return bad


def size_checks() -> int:
    """Sizes that the model file does not fix: the converter writes 1 for them, and -1 in the
    shape signature, so a model taken with them computes with too few values. Only the batch may
    be open. Then what TILE, MEAN and a row-streamed stage do not take."""
    def sized(shape, signature, build=None, at=None):
        g = tb.Graph(44, shape, 0.02, 0)
        out = (build or (lambda g: g.conv(g.input, 2, 1)))(g)
        if signature is not None:
            g.tensors[g.input if at is None else at(g, out)].signature = signature
        return g.build(out)

    last = lambda g, out: out
    cases = [("an open batch", sized((1, 4, 4, 2), [-1, 4, 4, 2]), None),
             ("an open height", sized((1, 1, 4, 2), [-1, -1, 4, 2]), "axis 1 has no fixed size"),
             ("an open batch inside", sized((1, 4, 4, 2), [-1, 4, 4, 2], at=last), None),
             ("an open size inside", sized((1, 4, 4, 2), [-1, -1, 4, 2], at=last), "is not fixed in the model"),
             ("a TILE of two axes", sized((1, 4, 1, 1), None, lambda g: g.tile(g.input, (1, 2, 2, 1))), "tiling"),
             ("a TILE of a whole map", sized((1, 4, 3, 2), None, lambda g: g.tile(g.input, (1, 1, 2, 1))), "tiling"),
             ("a MEAN over the channels", sized((1, 4, 3, 2), None, lambda g: g.mean(g.input, over=(3,))),
              "MEAN over axes [3]")]
    bad = 0
    for what, model, want in cases:
        try:
            tt.parse_tflite_model(model)
            got = None
        except ValueError as e:
            got = str(e)
        if (got is None) != (want is None) or (want or "") not in (got or ""):
            bad += 1
            print(f"sizes: {what}: {got or 'taken'}, not {want or 'taken'}")
    # A Reshape between two layers ends a row-streamed stage: the next layer reads other rows.
    g = tb.Graph(45, (1, 6, 4, 2), 0.02, 0)
    out = g.conv(g.reshape(g.conv(g.conv(g.input, 3, 1), 4, 1), [1, 3, 8, 4]), 3, 1)
    layers = tt.parse_tflite_model(g.build(out))
    if tt.ti._codegen().row_stream_prefix(layers) != 2:
        bad += 1
        print("sizes: a row-streamed stage runs on through a Reshape")
    print(f"sizes that are not fixed, and shapes that are not supported: {'as they should be' if not bad else 'WRONG'}")
    return bad


def _parse(text: str) -> dict:
    """Sections: a line with a name, then one line of integers per input."""
    out, name = {}, None
    for line in text.strip().split("\n"):
        if not all(c in "-0123456789 " for c in line):
            name = line.strip()
            out[name] = []
        else:
            out[name].append([int(v) for v in line.split()])
    return out


def rounding_checks(tmp: str) -> int:
    """The constants that depend on how a program rounds its rescaling: the
    LEAKY_RELU tables for this run's kind against TFLite Micro, on every
    input; both kinds of softmax parameters against tinymind (C++)'s code
    generator; and that a module with a weight blob, which holds one kind,
    compiles only for that one."""
    bad = 0
    if tflm_runtime is None:
        print("leaky relu tables: tflite-micro not installed, not checked")
    else:
        rng = np.random.default_rng(45)
        q = np.arange(-128, 128, dtype=np.int8).reshape(1, 256)
        cases, wrong, dependent = 60, 0, 0
        for k in range(cases):
            s = np.float32(10 ** rng.uniform(-3.0, 0.0))
            g = tb.Graph(k, (1, 256), float(s), int(rng.integers(-128, 128)))
            out = g.leaky_relu(g.input, float(rng.uniform(-1.2, 1.2)))
            g.tensors[out].scales = [float(np.float32(s * 10 ** rng.uniform(-0.6, 0.5)))]
            g.tensors[out].zps = [int(rng.integers(-128, 128))]
            blob = g.build(out)
            layer, = tt.parse_tflite_model(blob)
            r = tflm_runtime.Interpreter.from_bytes(blob)
            r.set_input(q, 0)
            r.invoke()
            want = r.get_output(0).reshape(-1).astype(int).tolist()
            dependent += layer.lut_single is not None
            wrong += list(layer.lut_single if SINGLE_ROUNDING and layer.lut_single is not None else layer.lut) != want
        bad += wrong > 0 or not dependent
        print(f"leaky relu tables: {cases - wrong} of {cases} IDENTICAL to TFLite Micro's; {dependent} depend on "
              "the rounding")
    scales = [m * 2.0 ** e for e in range(-20, 8) for m in (1.0, 1.0 + 2.0 ** -23, 1.3, 1.999)]
    cg = tt.ti._codegen()
    wrong = sum(tt.ti.build_softmax(s, b, once) != cg.softmax_params(s, b, once)
                for s in scales for b in (0.5, 1.0, 2.5) for once in (False, True))
    wrong += any((tt.ti.build_softmax(s) != tt.ti.build_softmax(s, 1.0, True)) != (s >= 16) for s in scales)
    bad += wrong > 0
    print(f"softmax parameters: {'DIFFERENT from' if wrong else 'IDENTICAL to'} tinymind (C++)'s code generator, "
          "for one rounding and for two")
    rs = os.path.join(tmp, "rounding_refusal.rs")
    tt.import_tflite_model(os.path.join(tmp, "rounding.tflite"), rs, "rounding_refusal", weights_blob=True,
                           blob_path=os.path.join(tmp, "rounding_refusal.bin"))
    proj = os.path.join(tmp, "rust_rounding")
    os.makedirs(os.path.join(proj, "src"))
    with open(os.path.join(proj, "Cargo.toml"), "w") as f:
        f.write('[package]\nname = "verify_rounding"\nversion = "0.0.0"\nedition = "2024"\n\n'
                f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
    with open(os.path.join(proj, "src", "main.rs"), "w") as f:
        f.write(f"#[path = {_rust_str(rs)}]\nmod m;\nfn main() {{}}\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "tflite-import-test"))
    run = subprocess.run(["cargo", "build", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                         capture_output=True, text=True)
    refused = run.returncode != 0 and "holds constants for two roundings" in run.stderr
    ok = refused if SINGLE_ROUNDING else run.returncode == 0
    bad += not ok
    print(f"a weight blob with such constants: {'refused' if refused else 'compiles' if not run.returncode else run.stderr}"
          f" for {'one rounding' if SINGLE_ROUNDING else 'two roundings'}{'' if ok else ': WRONG'}")
    return bad


def main():
    bad = 0
    clamped = []
    with tempfile.TemporaryDirectory() as tmp:
        modules, cpp_models, ref, info = [], [], {}, {}
        row_streamed = {}  # row-streamed module -> its stage's length
        for name, build in MODELS + STREAM_MODELS + SIXTEEN_MODELS + SEQUENCE_MODELS + STATE_MODELS:
            streaming = (name, build) in STREAM_MODELS
            sixteen = (name, build) in SIXTEEN_MODELS
            stateful = (name, build) in STATE_MODELS
            sequence = stateful or (name, build) in SEQUENCE_MODELS
            dtype = "i16" if sixteen else "i8"
            g, out, io = build()
            blob = g.build(out, **io)
            path = os.path.join(tmp, name + ".tflite")
            with open(path, "wb") as f:
                f.write(blob)
            layers = tt.parse_tflite_model(path)
            if sixteen:
                # Records of a 16x8 model, with the bias type its file holds.
                bias_type = np.int32 if name == "s16_bias32" else np.int64
                assert all(l.activation_bits == 16 for l in layers), name
                assert all(l.bias.dtype == bias_type for l in layers if l.bias is not None), name
            clamped += [f"{name}/{l.name}" for l in layers if l.act_min > -128 or l.act_max < 127]
            int_in = (layers[0].input_scale, layers[0].input_zp)
            int_out = (layers[-1].output_scale, layers[-1].output_zp)
            # A sequence's [1, T, n] is a map (1, T, n) in the Rust module.
            out_map = len(g.tensors[out].shape) >= 3
            info[name] = [l.op_type for l in layers]
            xs = g.samples
            if streaming:
                # A recording of frames along the time axis; the whole-window
                # model sees each window of it that ends at a frame.
                shape = g.samples.shape[1:]
                axis = 0 if shape[0] > 1 else 1
                window = shape[axis]
                rng = np.random.default_rng(100 + len(name))
                frame_shape = tuple(1 if a == axis else d for a, d in enumerate(shape))
                frames = rng.integers(-128, 128, (STREAM_FRAMES,) + frame_shape).astype(np.int8)
                windows = np.array([np.concatenate(frames[t - window + 1:t + 1], axis=axis)
                                    for t in range(window - 1, STREAM_FRAMES)])
                rs = os.path.join(tmp, f"{name}_step.rs")
                tt.import_tflite_model(path, rs, f"{name}_step", streaming=True)
                modules.append(dict(name=f"{name}_step", path=rs, kind="step", xs=frames, shape=frame_shape,
                                    out_map=out_map))
                cpp_models.append(dict(name=f"{name}_step", path=path, xs=frames, streaming=True))
                info[f"{name}_step"] = info[name]
                xs = windows
                info[name + ":window"] = window
            if tflm_runtime is not None and name not in NO_TFLM:
                ref[name] = tflm(blob, xs, int_in, int_out, io.get("float_input", False),
                                 io.get("float_output", False), (-32768, 32767) if sixteen else (-128, 127),
                                 stateful=stateful)
            for kind in ("forward", "local") if name in ("cnn", "fomo") else ("forward",):
                key = name if kind == "forward" else f"{name}_local"
                rs = os.path.join(tmp, f"{key}.rs")
                tt.import_tflite_model(path, rs, key, arena=kind == "forward")
                modules.append(dict(name=key, path=rs, kind="state" if stateful else kind, xs=xs,
                                    shape=((1,) if len(xs.shape) == 3 else ()) + xs.shape[1:], out_map=out_map,
                                    dtype=dtype))
                info[key] = info[name]
            cpp_models.append(dict(name=name, path=path, xs=xs, streaming=False, dtype=dtype, stateful=stateful,
                                   args=["--fomo", "3"] if name == "fomo" else []))
            if name in OVERLAP_ALL:
                for rows in (1, 2):
                    key = f"{name}_overlap_all{rows}"
                    rs = os.path.join(tmp, f"{key}.rs")
                    tt.import_tflite_model(path, rs, key, overlap="all", overlap_band_rows=rows)
                    modules.append(dict(name=key, path=rs, kind="forward", xs=xs, shape=xs.shape[1:],
                                        out_map=out_map, dtype=dtype))
                    info[key] = info[name]
                    cpp_models.append(dict(name=key, path=path, xs=xs, streaming=False, dtype=dtype,
                                           args=["--overlap-all", "--overlap-band-rows", str(rows)]))
            limit = tt.ti._codegen().row_stream_prefix(layers)
            if not (streaming or sixteen or sequence) and limit >= 2:
                # Row-streamed stages (tinymind (C++) #378): every length the
                # chain allows, and the one the planner picks.
                for rows in ["auto"] + list(range(2, limit + 1)):
                    key = f"{name}_rows{rows}"
                    rs = os.path.join(tmp, f"{key}.rs")
                    _, gen = tt.import_tflite_model(path, rs, key, row_stream=True if rows == "auto" else rows,
                                                    return_generated=True)
                    if rows != "auto":
                        assert gen.row_stream == rows, (key, gen.row_stream)
                    row_streamed[key] = gen.row_stream
                    modules.append(dict(name=key, path=rs, kind="forward", xs=xs, shape=xs.shape[1:],
                                        out_map=out_map, dtype=dtype))
                    info[key] = info[name]
                    cpp_models.append(dict(name=key, path=path, xs=xs, streaming=False, dtype=dtype,
                                           args=["--row-stream"] + ([] if rows == "auto" else [str(rows)])))
            if sequence:
                key = f"{name}_blob"
                rs = os.path.join(tmp, f"{key}.rs")
                blob = os.path.join(tmp, f"{key}.bin")
                tt.import_tflite_model(path, rs, key, weights_blob=True, blob_path=blob)
                modules.append(dict(name=key, path=rs, kind="state" if stateful else "blob", xs=xs,
                                    shape=((1,) if len(xs.shape) == 3 else ()) + xs.shape[1:], out_map=out_map,
                                    blob=blob))
                info[key] = info[name]
                cpp_models.append(dict(name=key, path=path, xs=xs, streaming=False, blob=blob, stateful=stateful))
            if not streaming and not sixteen and not sequence:
                # Weight blobs: the module binds its trained values from the
                # blob our importer writes; tinymind (C++)'s importer, given
                # --weights-blob, binds its own; the two blobs must be the
                # same bytes, and the outputs the plain model's (and cnn's
                # palettized model in blob form too).
                # A blob holds the constants for two roundings, so a model
                # where they depend on it has no blob form for one
                # (rounding_checks).
                forms = ((f"{name}_blob", {}),) + (((f"{name}_palette_blob", dict(palette_bits=2)),)
                                                   if name == "cnn" else ())
                for key, opts in () if SINGLE_ROUNDING and rounding_dependent(layers) else forms:
                    rs = os.path.join(tmp, f"{key}.rs")
                    blob = os.path.join(tmp, f"{key}.bin")
                    tt.import_tflite_model(path, rs, key, weights_blob=True, blob_path=blob, **opts)
                    modules.append(dict(name=key, path=rs, kind="blob", xs=xs, shape=xs.shape[1:], out_map=out_map,
                                        blob=blob))
                    info[key] = info[name]
                    cpp_models.append(dict(name=key, path=path, xs=xs, streaming=False, blob=blob,
                                           args=["--palette-bits", "2"] if opts else []))
                # Palettized weights (2-bit, so most channels are clustered;
                # per tensor for the mlp): against the C++ importer's model,
                # not TFLite Micro, whose codes those are not.
                if any(tt.ti._is_general_conv(l) for l in layers):
                    continue   # a dilated or grouped convolution takes no palette
                key = f"{name}_palette"
                per_channel = name != "mlp"
                rs = os.path.join(tmp, f"{key}.rs")
                tt.import_tflite_model(path, rs, key, palette_bits=2, palette_per_channel=per_channel)
                modules.append(dict(name=key, path=rs, kind="palette", xs=xs, shape=xs.shape[1:], out_map=out_map))
                info[key] = info[name]
                cpp_models.append(dict(name=key, path=path, xs=xs, streaming=False,
                                       args=["--palette-bits", "2"] + ([] if per_channel else ["--palette-per-tensor"])))
        lut_bytes = {}
        if tflm_runtime is not None:
            bad += lut_checks(tmp, modules, cpp_models, ref, info, lut_bytes)
        else:
            print("LUT-compressed models: tflite-micro not installed, not checked")
        got = run_rust(modules, tmp)
        cpp = run_cpp(cpp_models, tmp)
        bad += detection_checks(tmp)
        bad += detection_refusals(tmp)
        bad += fomo_checks(tmp, got["fomo"])
        bad += uncertainty_checks(tmp, got)
        bad += reconstruction_checks(tmp)
        bad += row_stream_refusals(tmp)
        bad += wide_mean_checks(tmp)
        bad += weighted_sum_checks()
        bad += option_checks(tmp)
        bad += size_checks()
        bad += elu_checks()
        bad += rounding_checks(tmp)
        # A 16x8 softmax must take TFLite Micro's tables, as the C++ does: the
        # two tables differ in two reciprocal entries these models' rows do
        # not reach, so the outputs alone would not tell them apart.
        for name, _ in SIXTEEN_MODELS:
            hpp = open(os.path.join(tmp, "cpp", f"{name}_model.hpp")).read()
            rs = open(os.path.join(tmp, f"{name}.rs")).read()
            same = ("QSoftmaxInt16MicroTables" in hpp) == ("forward_micro(" in rs)
            bad += not same
            if "QSoftmaxInt16MicroTables" in hpp or not same:
                print(f"{name}: TFLite Micro's int16 softmax tables "
                      f"{'in both modules' if same else 'DIFFERENT from the C++ module'}")
        # TFLite Micro reads an int16 depthwise convolution's int32 bias as
        # int64, so the importer refuses such a model.
        g = tb.Graph(35, (1, 5, 5, 2), 0.0002, 0, sixteen=True, int32_bias=True)
        out = g.depthwise(g.input, 3)
        bad_model = os.path.join(tmp, "s16_dw_bias32.tflite")
        with open(bad_model, "wb") as f:
            f.write(g.build(out))
        try:
            tt.parse_tflite_model(bad_model)
            print("s16_dw_bias32: NOT refused (an int16 depthwise convolution with int32 biases)")
            bad += 1
        except ValueError as e:
            print(f"s16_dw_bias32: refused ({e})")
        for m in modules:
            if m.get("blob"):
                ours = open(m["blob"], "rb").read()
                theirs = open(os.path.join(tmp, "cpp", m["name"] + ".bin"), "rb").read()
                same = ours == theirs
                bad += not same
                print(f"{m['name']}.bin: {len(ours)} bytes, {'IDENTICAL' if same else 'DIFFERENT'} to "
                      "tinymind (C++)'s importer's blob")
        for m in modules:
            key = m["name"]
            name = (key.removesuffix("_local").removesuffix("_step").removesuffix("_blob").removesuffix("_decoded")
                    .removesuffix("_palette").removesuffix("_overlap_all1").removesuffix("_overlap_all2"))
            name = re.sub(r"_rows(auto|\d+)$", "", name)
            ops = info[key]
            cpp_key = key if m["kind"] != "local" else name
            ok = got[key] == cpp[cpp_key]
            notes = [f"{'IDENTICAL' if ok else 'DIFFERENT'} to tinymind (C++)'s importer"]
            if m["kind"] != "local":
                same = got[key + ":trace"] == cpp[cpp_key + ":trace"]
                ok = ok and same
                notes.append(f"every layer's output {'IDENTICAL' if same else 'DIFFERENT'}")
            if m["kind"] != "local":
                # The arena plan: the bytes tinymind (C++)'s model.hpp asks for.
                ours = re.search(r"pub const ARENA_BYTES: usize = (\d+);", open(m["path"]).read())
                theirs = re.search(r"kModelArenaSize\s*= (\d+);",
                                   open(os.path.join(tmp, "cpp", f"{cpp_key}_model.hpp")).read())
                same = bool(ours and theirs) and ours.group(1) == theirs.group(1)
                ok = ok and same
                notes.append(f"arena {ours.group(1) if ours else '?'} bytes"
                             + ("" if same else f", DIFFERENT from tinymind (C++)'s {theirs and theirs.group(1)}"))
            if key in lut_bytes:
                # Palettized at the tool's width, the weights take exactly
                # the bytes of TFLite Micro's compressed tensors.
                ours = re.search(r"pub const WEIGHT_BYTES: usize = (\d+);", open(m["path"]).read())
                same = bool(ours) and int(ours.group(1)) == lut_bytes[key]
                ok = ok and same
                notes.append(f"weights {ours.group(1) if ours else '?'} bytes, "
                             f"{'the same as' if same else 'DIFFERENT from'} TFLite Micro's compressed "
                             f"{lut_bytes[key]}")
            if key in row_streamed:
                # A row-streamed stage changes where values live, not what
                # they are.
                same = got[key] == got[name]
                ok = ok and same
                notes.append(f"stage of {row_streamed[key]} layers, "
                             f"{'IDENTICAL' if same else 'DIFFERENT'} to the model without one")
            if m["kind"] == "step":
                # From the window's last frame on, each streamed output is the
                # whole-window model's for the window ending at that frame.
                window = info[name + ":window"]
                same = got[key][window - 1:] == got[name]
                ok = ok and same
                notes.append(f"{'IDENTICAL' if same else 'DIFFERENT'} to forward() over each window")
            elif m["kind"] == "palette" or key.endswith("_palette_blob"):
                notes.append("palettized: not TFLite Micro's codes")
            elif name in NO_TFLM:
                notes.append("TFLite Micro has no kernel for it")
            elif name in ref:
                same = got[key] == ref[name]
                ok = ok and same
                notes.append(f"{'IDENTICAL' if same else 'DIFFERENT'} to TFLite Micro")
            else:
                notes.append("TFLite Micro not installed, not compared")
            bad += not ok
            values = [v for row in got[key] for v in row]
            print(f"{key}: {len(ops)} layers ({', '.join(ops)}), {len(values)} outputs, "
                  f"{len(set(values))} distinct values: {'; '.join(notes)}")
    if len(clamped) < 2:
        print(f"only {clamped} carry a fused-activation clamp narrower than int8's")
        bad += 1
    else:
        print(f"fused-activation clamps exercised in: {', '.join(clamped)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
