#!/usr/bin/env python3
"""The TFLite and ONNX importers on random small models, against tinymind (C++)'s importers and the
formats' own reference programs.

  python3 -I -B tools/import_tflite/test_random_models.py [--models N] [--seed S] [--only tflite|onnx] [--keep DIR]
                                         (needs numpy, tflite, flatbuffers, onnx, ai-edge-litert, cargo, g++)

test_import_tflite.py and the scripts of tools/import_onnx check each operator in models written
for it. This one checks how the operators are put together: which tensor a layer may write over,
a tensor read by several later layers, a layer that reads another shape of a tensor than the one
it was written with, a model that starts or ends with any operator. Every model is a random graph
with random weights, from its seed alone, and goes through both importers with one set of options:
the default, --no-overlap, --overlap-all, --row-stream, --weights-blob, --palette-bits, and the
form without an arena beside the default one.

tinymind (C++)'s importers share most of their reading of a model with this project's, so a mistake
there is in both. TensorFlow Lite's reference kernels and ONNX's reference evaluator do not share it:
they run the model file itself.

It fails when

  * this project's importer refuses a model that tinymind (C++)'s takes, unless the refusal is
    one of KNOWN_REFUSALS, or ends in anything but a ValueError with a message;
  * a module does not compile, or its `Input` or `Output` has not the dimensions that the model
    file gives them;
  * an output, a layer's output, the size of the arena or the form without an arena differs from
    tinymind (C++)'s, or forward_layer() from forward();
  * this project's importer takes a model that tinymind (C++)'s refuses, except for
    KNOWN_CPP_REFUSALS;
  * a TFLite model's output differs from TensorFlow Lite's reference kernels', by more than
    ROUNDED_ONCE_STEPS after a layer that those round once, and by anything in every other model;
  * an ONNX model's output, in a build with --cfg tinymind_single_rounding, differs from ONNX's
    reference evaluator's. That one computes in 32-bit floats, so a value at a tie between two
    integers can go the other way (51.49999 for 51.5, in 1 of 400 models): see EXPLAINED;
  * too few models were compared, so that a change of this file cannot make it check nothing.

A failure names the seed; --seed S --models 1 --keep DIR repeats that model and keeps its files.
"""

import argparse
import collections
import concurrent.futures
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TINYMIND = os.environ.get("TINYMIND_DIR", os.path.join(os.path.dirname(ROOT), "tinymind"))

# The importers' options a model is generated with, by its seed.
OPTIONS = [("default", {}), ("no_overlap", dict(overlap=False)), ("overlap_all", dict(overlap="all")),
           ("row_stream", dict(row_stream=True)), ("blob", dict(weights_blob=True)),
           ("palette", dict(palette_bits=3))]

# What this project's importers refuse although tinymind (C++)'s take it, as in the messages.
KNOWN_REFUSALS = []
# What tinymind (C++)'s importers refuse although this project's take it. TOO_FINE: a softmax over
# logits whose grid is too fine for its table, where both libraries give every class the same share;
# TensorFlow Lite's kernel stops the program.
TOO_FINE = "negative shift count"
KNOWN_CPP_REFUSALS = [TOO_FINE]

# TensorFlow Lite's reference kernels round these layers' products once: FULLY_CONNECTED and
# LEAKY_RELU. The default build rounds twice, so a value can be one step away after such a layer, and a
# later layer can multiply that. PRELU is here too: TensorFlow Lite divides its two scales in float and
# TensorFlow Lite Micro, which the importers follow, in double, which goes the other way at a tie. So
# it is for a RELU onto another grid, whose table equals TensorFlow Lite Micro's. Every other model has
# to give the reference's outputs.
ROUNDED_ONCE_STEPS = 4

# From this input scale on, the int8 LOGISTIC and TANH of TensorFlow Lite Micro, which the importers
# follow, saturate for every input but the smallest; the reference kernels do not.
STEEP = 4.0

# Seeds among the default ones whose larger difference was looked into and is no fault: that many steps,
# and why. A new one needs the same: print the layers of --keep's model and find the first value that
# differs.
EXPLAINED = {
    510: (16, "a RELU onto another grid one step from the reference, as TensorFlow Lite Micro's, and a "
              "SUB multiplies the step"),
}

SAMPLES = 6
PARTS = 4   # programs each side is built as, at the same time


# Random TFLite models.

def _prune(g, output) -> None:
    """Drop the operators the output does not depend on: an importer refuses those."""
    needed, kept = {output}, []
    for op in reversed(g.ops):
        if needed & set(op[2]):
            needed |= {t for t in op[1] if t >= 0}
            kept.append(op)
    g.ops = kept[::-1]


def random_tflite(seed: int):
    """(the model's bytes, its operators)."""
    import tflite_build as tb

    rng = np.random.default_rng(seed)
    np.seterr(over="ignore")   # a float sigmoid of a large value, in tflite_build's calibration

    def below(n):
        return int(rng.integers(n))

    flat_input = rng.random() < 0.15
    if flat_input:
        shape = [1, int(rng.integers(8, 40))]
    else:
        shape = [1, int(rng.integers(4, 11)), int(rng.integers(4, 11)), int(rng.integers(1, 5))]
    g = tb.Graph(seed, shape, 1 / 32, int(rng.integers(-9, 9)), samples=4)
    values, log = [g.input], []

    def dims(t):
        return g.tensors[t].shape

    def convolution(x):
        h, w, c = dims(x)[1:]
        filters = c if rng.random() < 0.5 else int(rng.integers(1, 6))
        groups = int(rng.choice([n for n in range(1, c + 1) if c % n == 0])) if rng.random() < 0.3 else 1
        dilation = 1 + (rng.random() < 0.25)
        stride = 1 + (dilation == 1 and rng.random() < 0.25 and min(h, w) > 3)
        return g.conv(x, filters * groups if filters % groups else filters, int(rng.integers(1, 4)), stride=stride,
                      dilation=dilation, groups=groups, act=str(rng.choice(["none", "none", "relu", "relu6"])))

    def depthwise(x):
        few = dims(x)[3] <= 4
        return g.depthwise(x, 1 + 2 * below(2), multiplier=1 + (few and rng.random() < 0.4),
                           dilation=1 + (rng.random() < 0.3), per_channel=bool(rng.random() < 0.7))

    def transposed(x):
        stride = 1 + below(2)
        if max(dims(x)[1:3]) > 10:
            return None
        return g.transpose_conv(x, int(rng.integers(1, 5)), stride + below(3), stride,
                                str(rng.choice(["same", "valid"])))

    def pair(x, same_grid=False):
        """Another tensor of x's shape, sometimes x itself."""
        others = [t for t in values if dims(t) == dims(x) and (not same_grid or g._q(t) == g._q(x))]
        others = [t for t in others if t != x] or others
        return others[below(len(others))]

    def two(x, op, **kw):
        y = pair(x, **kw)
        return op(x, y) if rng.random() < 0.5 else op(y, x)

    def part(x):
        """A slice along any axis."""
        d = dims(x)
        axis = 1 + below(len(d) - 1)
        if d[axis] < 2:
            return None
        size = int(rng.integers(1, d[axis]))
        begin = [0] * len(d)
        begin[axis] = below(d[axis] - size + 1)
        sizes = [-1] * len(d)
        sizes[axis] = size
        return g.slice(x, begin, sizes)

    def halves(x):
        axis = 1 + below(len(dims(x)) - 1)
        if dims(x)[axis] % 2:
            return None
        a, b = g.split(x, axis, 2)
        if len(dims(a)) == 4 and axis == 3 and rng.random() < 0.5:
            return g.concat(b, a)
        return g.add(a, b) if rng.random() < 0.7 else a

    def pool(x):
        if min(dims(x)[1:3]) < 2:
            return None
        return (g.max_pool if rng.random() < 0.5 else g.avg_pool)(x, 2, stride=1 + below(2),
                                                                  act=str(rng.choice(["none", "none", "relu", "relu6"])))

    def resize(x):
        h, w, _ = dims(x)[1:]
        return None if max(h, w) > 12 else g.resize(x, 2 * h, w, bilinear=bool(rng.random() < 0.5))

    def mean(x):
        return g.mean(x, keep_dims=bool(rng.random() < 0.5))

    def excite(x):
        """A map and its mean over height and width, as squeeze-and-excitation has them."""
        operands = [x, g.mean(x, keep_dims=True)]
        op = (g.mul, g.add, g.sub)[below(3)]
        return op(*(operands if rng.random() < 0.5 else operands[::-1]))

    def constant(x):
        """An operand that the model holds: one value per channel, or one for every value of x."""
        whole = rng.random() < 0.4
        c = g.constant(rng.uniform(-1, 1, dims(x) if whole else (dims(x)[-1],)))
        op = (g.add, g.mul, g.sub)[below(3)]
        return op(c, x) if whole and rng.random() < 0.5 else op(x, c)

    def sequence(x):
        """What Keras makes of a sequence: the map as [1, rows, channels], then a dense layer on
        every row, every row twice, or the mean of the rows."""
        h, w, c = dims(x)[1:]
        rows = g.reshape(x, [1, h * w, c])
        if rng.random() < 0.3:
            return g.mean(rows, over=(1,))
        rows = g.dense(rows, c, rows=True, per_channel=bool(rng.random() < 0.5))
        return g.reshape(rows, [1, h, w, c])

    def repeated(x):
        """Each row twice, as UpSampling2D does it."""
        h, w, c = dims(x)[1:]
        if h > 6:
            return None
        return g.reshape(g.tile(g.reshape(x, [1, h, 1, w * c]), (1, 1, 2, 1)), [1, 2 * h, w, c])

    anywhere = {
        "add": lambda x: two(x, g.add), "sub": lambda x: two(x, g.sub), "mul": lambda x: two(x, g.mul),
        "maximum": lambda x: two(x, g.maximum, same_grid=True),
        "minimum": lambda x: two(x, g.minimum, same_grid=True),
        "logistic": g.logistic, "tanh": g.tanh, "relu": g.relu, "leaky": lambda x: g.leaky_relu(x, 0.2),
        "relu_to": lambda x: g.relu_to(x, six=bool(rng.random() < 0.5)),
        "gelu": g.gelu, "slice": part, "split": halves, "constant": constant,
    }
    on_maps = {
        "conv": convolution, "conv2": convolution, "conv3": convolution,
        "depthwise": depthwise, "depthwise2": depthwise, "transposed": transposed, "pool": pool, "pool2": pool, "resize": resize,
        "pad": lambda x: g.pad(x, below(2), below(2), 1, 0),
        "concat": lambda x: two(x, g.concat, same_grid=True),
        "prelu": lambda x: g.prelu(x, (1, 1, dims(x)[3])),
        "transpose": lambda x: g.transpose(x, (0, 2, 1, 3)),
        "reduce_max": lambda x: g.reduce_max(x, (1 + below(2),), keep_dims=True), "mean": mean, "excite": excite,
        "sequence": sequence, "repeated": repeated,
    }
    on_vectors = {"dense": lambda x: g.dense(x, int(rng.integers(4, 20)))}
    for step in range(int(rng.integers(2, 9))):
        # Mostly the newest tensor, sometimes an older one, which is then read twice.
        x = values[-1] if rng.random() < 0.75 else values[below(len(values))]
        ops = {**anywhere, **(on_maps if len(dims(x)) == 4 else on_vectors)}
        kind = str(rng.choice(sorted(ops)))
        y = ops[kind](x)
        if y is not None and np.prod(dims(y)) <= 3000:
            values.append(y)
            log.append(kind.rstrip("23"))
    out, end = values[-1], rng.random()
    if end < 0.6 or out == g.input:
        n = int(np.prod(dims(out)))
        out = g.dense(out if len(dims(out)) == 2 else g.reshape(out, [1, n]), int(rng.integers(2, 6)))
        log.append("dense")
        if end < 0.2:
            out = g.softmax(out)
            log.append("softmax")
    _prune(g, out)
    return g.build(out), log


# Random ONNX models, in the QDQ form that ONNX Runtime's quantizer writes.

class _Onnx:
    """Nodes, initializers and the NCHW shape and grid of every quantized tensor."""

    def __init__(self, rng):
        self.rng, self.nodes, self.inits, self.count = rng, [], [], 0
        self.shape, self.grid = {}, {}

    def name(self):
        self.count += 1
        return f"t{self.count}"

    def init(self, value):
        from onnx import numpy_helper

        name = self.name()
        self.inits.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(self, kind, inputs, **attributes):
        from onnx import helper

        out = self.name()
        self.nodes.append(helper.make_node(kind, inputs, [out], name=f"{out}_{kind}", **attributes))
        return out

    def quantized(self, x, grid, shape):
        scale, zero = self.init(np.float32(grid[0])), self.init(np.int8(grid[1]))
        y = self.op("DequantizeLinear", [self.op("QuantizeLinear", [x, scale, zero]), scale, zero])
        self.shape[y], self.grid[y] = tuple(shape), grid
        return y

    def new_grid(self, scale):
        return float(np.float32(self.rng.uniform(0.5, 1.5) * scale)), int(self.rng.integers(-60, 60))

    def weights(self, shape, gain, axis, x):
        """The weight and bias inputs of a layer that reads x."""
        w = (self.rng.normal(size=shape) * gain).astype(np.float32)
        others = tuple(d for d in range(w.ndim) if d != axis)
        scales = (np.abs(w).max(axis=others) / 127).astype(np.float32)
        stored = np.clip(np.round(w / scales.reshape([-1 if d == axis else 1 for d in range(w.ndim)])), -127, 127)
        zeros = np.zeros(len(scales), np.int8)
        weight = self.op("DequantizeLinear", [self.init(stored.astype(np.int8)), self.init(scales), self.init(zeros)],
                         axis=axis)
        bias_scales = (scales * np.float32(self.grid[x][0])).astype(np.float32)
        bias = np.round(self.rng.normal(size=len(scales)) / bias_scales).astype(np.int32)
        return weight, self.op("DequantizeLinear", [self.init(bias), self.init(bias_scales),
                                                    self.init(zeros.astype(np.int32))], axis=0)


def random_onnx(seed: int):
    """(the model's bytes, its operators)."""
    from onnx import TensorProto, checker, helper

    rng = np.random.default_rng(seed)
    m = _Onnx(rng)
    shape = (1, int(rng.integers(1, 5)), int(rng.integers(4, 11)), int(rng.integers(4, 11)))
    values, log = [m.quantized("x", (1 / 32, int(rng.integers(-20, 20))), shape)], []

    def conv(x):
        _, c, h, w = m.shape[x]
        kernel = [int(rng.integers(1, min(h, 3) + 1)), int(rng.integers(1, min(w, 3) + 1))]
        same = rng.random() < 0.6
        kernel = [k | 1 if same else k for k in kernel]
        dilations = [1 + int(rng.random() < 0.25 and 2 * k - 1 <= d) for k, d in zip(kernel, (h, w))]
        pads = [d * (k // 2) if same else 0 for k, d in zip(kernel, dilations)]
        strides = [1 + int(rng.random() < 0.15) for _ in kernel]
        groups = int(rng.choice([n for n in range(1, c + 1) if c % n == 0])) if rng.random() < 0.5 else 1
        filters = groups * int(rng.integers(1, 3)) if groups > 1 else int(rng.integers(1, 6))
        weight, bias = m.weights((filters, c // groups, *kernel), 0.4, 0, x)
        y = m.op("Conv", [x, weight, bias], kernel_shape=kernel, pads=pads * 2, group=groups, strides=strides,
                 dilations=dilations)
        size = [(d + 2 * p - e * (k - 1) - 1) // t + 1
                for d, p, e, k, t in zip((h, w), pads, dilations, kernel, strides)]
        return m.quantized(y, m.new_grid(0.03), (1, filters, *size))

    def transposed(x):
        _, c, h, w = m.shape[x]
        stride, filters = int(rng.integers(1, 3)), int(rng.integers(1, 5))
        kernel = stride + int(rng.integers(0, 3))
        pad = (kernel - stride) // 2 if rng.random() < 0.5 else 0
        size = [(d - 1) * stride + kernel - 2 * pad for d in (h, w)]
        if max(h, w) > 10 or min(size) < 1:
            return None
        weight, bias = m.weights((c, filters, kernel, kernel), 0.4, 1, x)
        y = m.op("ConvTranspose", [x, weight, bias], kernel_shape=[kernel] * 2, strides=[stride] * 2, pads=[pad] * 4)
        return m.quantized(y, m.new_grid(0.03), (1, filters, *size))

    def constant(x, kind):
        """An operand that the model holds: of the map's size, one value per channel, or one value."""
        _, c, h, w = m.shape[x]
        size = [(1, c, h, w), (1, c, 1, 1), (1, 1, 1, 1)][int(rng.integers(3))]
        stored = rng.integers(-127, 128, size).astype(np.int8)
        k = m.op("DequantizeLinear", [m.init(stored), m.init(np.float32(0.01)), m.init(np.int8(0))])
        return m.quantized(m.op(kind, [x, k]), m.new_grid(0.03), m.shape[x])

    def pair(x, kind):
        others = [t for t in values if m.shape[t] == m.shape[x]]
        others = [t for t in others if t != x] or others
        y = others[int(rng.integers(len(others)))]
        operands = [x, y] if rng.random() < 0.5 else [y, x]
        if kind == "Concat":
            n, c, h, w = m.shape[x]
            return m.quantized(m.op(kind, operands, axis=1), m.new_grid(0.03), (n, 2 * c, h, w))
        return m.quantized(m.op(kind, operands), m.new_grid(0.04), m.shape[x])

    def pool(x, kind):
        n, c, h, w = m.shape[x]
        if min(h, w) < 2:
            return None
        y = m.op(kind, [x], kernel_shape=[2, 2], strides=[2, 2])
        return m.quantized(y, m.grid[x] if kind == "MaxPool" else m.new_grid(0.03), (n, c, h // 2, w // 2))

    def mean(x):
        n, c, _, _ = m.shape[x]
        y = (m.op("GlobalAveragePool", [x]) if rng.random() < 0.5
             else m.op("ReduceMean", [x, m.init(np.array([2, 3], np.int64))]))
        return m.quantized(y, m.new_grid(0.02), (n, c, 1, 1))

    def excite(x):
        """A map and its mean over height and width, as squeeze-and-excitation has them."""
        operands = [x, mean(x)]
        kind = ("Mul", "Add", "Sub")[int(rng.integers(3))]
        y = m.op(kind, operands if rng.random() < 0.5 else operands[::-1])
        return m.quantized(y, m.new_grid(0.03), m.shape[x])

    def table(x, kind, **attributes):
        grid = {"Sigmoid": (1 / 256, -128), "Tanh": (1 / 128, 0)}.get(kind) or m.new_grid(0.03)
        return m.quantized(m.op(kind, [x], **attributes), grid, m.shape[x])

    def part(x):
        axis = int(rng.integers(1, 4))
        n = m.shape[x][axis]
        if n < 2:
            return None
        size = int(rng.integers(1, n))
        begin = int(rng.integers(n - size + 1))
        bounds = [m.init(np.array([v], np.int64)) for v in (begin, begin + size, axis)]
        return m.quantized(m.op("Slice", [x, *bounds]), m.grid[x],
                           [size if d == axis else v for d, v in enumerate(m.shape[x])])

    ops = {"conv": conv, "conv2": conv, "conv3": conv, "slice": part, "transposed": transposed,
           "constant": lambda x: constant(x, "Add"), "constant2": lambda x: constant(x, "Mul"),
           "add": lambda x: pair(x, "Add"), "sub": lambda x: pair(x, "Sub"), "mul": lambda x: pair(x, "Mul"),
           "concat": lambda x: pair(x, "Concat"), "max": lambda x: pool(x, "MaxPool"),
           "average": lambda x: pool(x, "AveragePool"), "mean": mean, "excite": excite, "sigmoid": lambda x: table(x, "Sigmoid"),
           "tanh": lambda x: table(x, "Tanh"), "leaky": lambda x: table(x, "LeakyRelu", alpha=0.1),
           "transpose": lambda x: m.quantized(m.op("Transpose", [x], perm=[0, 1, 3, 2]), m.grid[x],
                                              [m.shape[x][d] for d in (0, 1, 3, 2)])}
    for step in range(int(rng.integers(2, 8))):
        x = values[-1] if rng.random() < 0.75 else values[int(rng.integers(len(values)))]
        kind = str(rng.choice(sorted(ops)))
        y = ops[kind](x)
        if y is not None and np.prod(m.shape[y]) <= 3000:
            values.append(y)
            log.append(kind.rstrip("23"))
    out = values[-1]
    if rng.random() < 0.7 or out == values[0]:
        n, units = int(np.prod(m.shape[out])), int(rng.integers(2, 6))
        flat = m.quantized(m.op("Flatten", [out]), m.grid[out], (1, n))
        if rng.random() < 0.3:
            # A constant for every value of the flattened map, whose order the two projects change.
            stored = rng.integers(-127, 128, (1, n)).astype(np.int8)
            stored[0, 0] = 127   # a Sub's constant is scaled to its largest value, here by one
            k = m.op("DequantizeLinear", [m.init(stored), m.init(np.float32(0.01)), m.init(np.int8(0))])
            kind = ("Add", "Mul", "Sub")[int(rng.integers(3))]
            operands = [flat, k] if kind != "Sub" or rng.random() < 0.5 else [k, flat]
            flat = m.quantized(m.op(kind, operands), m.new_grid(0.03), (1, n))
            log.append("flat_constant")
        weight, bias = m.weights((n, units), 0.1, 1, flat)
        out = m.quantized(m.op("Gemm", [flat, weight, bias]), m.new_grid(0.01 * n ** 0.5), (1, units))
        log.append("dense")
    needed, nodes = {out}, []
    for node in reversed(m.nodes):
        if needed & set(node.output):
            needed |= set(node.input)
            nodes.append(node)
    graph = helper.make_graph(nodes[::-1], "random", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info(out, TensorProto.FLOAT, m.shape[out])],
                              [i for i in m.inits if i.name in needed])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)
    checker.check_model(model, full_check=True)
    return model.SerializeToString(), log


# The two importers.

def boundary(path: str, kind: str) -> list:
    """The input's and the output's dimensions without the batch axis, channels last."""
    if kind == "tflite":
        import tflite_flatbuffer as fb

        file = fb.read_tflite(path)
        return [list(file.tensors[t[0]].shape)[1:] for t in (file.inputs, file.outputs)]
    import onnx

    graph = onnx.load(path).graph
    found = [[d.dim_value for d in v.type.tensor_type.shape.dim][1:] for v in (graph.input[0], graph.output[0])]
    return [[d[1], d[2], d[0]] if len(d) == 3 else d for d in found]


def quietly(call, *args, **options):
    """(what call returns, None), or (None, its error as 'Type: message')."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return call(*args, **options), None
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"


def cpp_worker(jobs_path: str) -> None:
    """In a process of its own, whose modules are tinymind (C++)'s: writes each job's headers."""
    for part in ("import_onnx", "import_tflite"):
        sys.path.insert(0, os.path.join(TINYMIND, "apps", part))
    import tinymind_import_tflite as tflite_importer
    import tinymind_model_codegen as codegen

    importers = {"tflite": tflite_importer.import_tflite_model_with_code,
                 "onnx": codegen.import_onnx_model_with_code}
    out = []
    for job in json.load(open(jobs_path)):
        generated, error = quietly(importers[job["kind"]], job["path"], job["weights"], job["header"],
                                   job["namespace"], **job["options"])
        if error is None and job["options"].get("weights_blob"):
            open(job["blob"], "wb").write(generated[1].blob.data)
        out.append(error)
    print(json.dumps(out))


def cpp_import(models: list, tmp: str) -> list:
    """Each model's error from tinymind (C++)'s importer, or None."""
    def run(part):
        jobs = os.path.join(tmp, f"jobs{part}.json")
        with open(jobs, "w") as f:
            json.dump([{k: m[k] for k in ("kind", "path", "options")}
                       | {"namespace": m["name"], "weights": os.path.join(tmp, "cpp", f"{m['name']}_weights.hpp"),
                          "header": os.path.join(tmp, "cpp", f"{m['name']}.hpp"),
                          "blob": os.path.join(tmp, "cpp", f"{m['name']}.bin")} for m in models[part::PARTS]], f)
        done = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), "--cpp-worker", jobs],
                              capture_output=True, text=True)
        if done.returncode:
            sys.exit("tinymind (C++)'s importer failed:\n" + done.stderr)
        return json.loads(done.stdout)

    errors = [None] * len(models)
    with concurrent.futures.ThreadPoolExecutor(PARTS) as pool:
        for part, found in enumerate(pool.map(run, range(PARTS))):
            errors[part::PARTS] = found
    return errors


def rust_import(m: dict, tmp: str) -> None:
    """Write the model's module (and the one without an arena), or set m["error"]."""
    import tinymind_import_onnx as onnx_importer
    import tinymind_import_tflite as tflite_importer

    take = tflite_importer.import_tflite_model if m["kind"] == "tflite" else onnx_importer.import_onnx_model
    options = dict(m["options"])
    if options.get("weights_blob"):
        options["blob_path"] = os.path.join(tmp, "rust", f"{m['name']}.bin")
    m["module"] = os.path.join(tmp, "rust", f"{m['name']}.rs")
    layers, m["error"] = quietly(take, m["path"], m["module"], m["name"], arena=True, **options)
    if layers:
        # Where the reference cannot follow: a map of zeros, such as x - x, whose grid is so fine that
        # a softmax of it stops TensorFlow Lite's kernel; and a steep table.
        m["unlike"] = any(layer.output_scale < 1e-6 or layer.op_type in ("Sigmoid", "Tanh")
                          and layer.input_scale >= STEEP for layer in layers)
        m["rounded_once"] = (any(layer.op_type in ("Dense", "LeakyRelu", "PRelu") for layer in layers)
                             # a dense layer on every row, which runs as a convolution, and a RELU's table
                             or not {"sequence", "relu_to"}.isdisjoint(m["ops"]))
        m["grids"] = [(layers[0].input_scale, layers[0].input_zp), (layers[-1].output_scale, layers[-1].output_zp)]
    if layers and all(layer.op_type == "Dense" for layer in layers if -1 in layer.sources):
        # A map that only a dense layer reads is taken as the vector that layer sees.
        m["dims"][0] = [int(np.prod(m["dims"][0]))]
    if layers and layers[-1].op_type == "Dense":
        m["dims"][1] = [int(np.prod(m["dims"][1]))]   # and what it writes is a vector too
    if m["error"] is None and not m["options"]:
        # Layers that need the arena refuse this form; a refusal is a ValueError.
        local = os.path.join(tmp, "rust", f"{m['name']}_local.rs")
        _, error = quietly(take, m["path"], local, m["name"], arena=False)
        if error is None:
            m["local"] = local
            # Without views, the input has the dimensions of the layer that reads it.
            kind = constant(local, r"pub type Input = ([^;]+(?:; \d+\])+);")
            m["local_dims"] = [int(n) for n in re.findall(r"; (\d+)\]", kind)][::-1]
        elif not error.startswith("ValueError: "):
            m["error"] = f"without an arena: {error}"


# Both sides' programs. Each prints one line per sample: the output, then a hash of every
# layer's output.

def _nested(dims, value: str) -> str:
    for d in reversed(dims):
        value = f"[{value}; {d}]"
    return value


def rust_program(models: list) -> str:
    out = ["#![allow(dead_code)]   // what a module offers and this program does not use",
           "fn fnv(h: u64, b: u8) -> u64 { (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3) }",
           "fn show(y: &[i8], hash: u64) { println!(\"{y:?} {hash}\"); }"]
    body = []
    for m in models:
        name, (ins, outs) = m["name"], m["dims"]
        flat_in, flat_out = (".as_flattened_mut()" * (len(ins) - 1), ".as_flattened()" * (len(outs) - 1))
        params = "&params, " if m["options"].get("weights_blob") else ""
        out += [f"#[path = {json.dumps(m['module'])}]", f"mod {name};", f"struct T{name}(u64);",
                f"impl {name}::Hook for T{name} {{", "    fn after(&mut self, layer: usize, output: &[i8]) {",
                "        self.0 = fnv(self.0, layer as u8);",
                "        for &v in output { self.0 = fnv(self.0, v as u8); }", "    }", "}"]
        body += ["{", f"    println!(\"{name}\");",
                 f"    let xs = std::fs::read({json.dumps(m['samples'])}).unwrap();"]
        if params:
            body += [f"    let blob = std::fs::read({json.dumps(m['module'][:-3] + '.bin')}).unwrap();",
                     "    let blob: Vec<i8> = blob.into_iter().map(|b| b as i8).collect();",
                     f"    let params = {name}::bind_weights(&blob).expect(\"{name}: the blob binds\");"]
        body += [f"    for x in xs.chunks_exact({int(np.prod(ins))}) {{",
                 f"        let mut input: {name}::Input = {_nested(ins, '0')};",
                 f"        for (d, &v) in input{flat_in}.iter_mut().zip(x) {{ *d = v as i8; }}",
                 f"        let mut arena: {name}::Arena = [0x5A; {name}::ARENA_BYTES];",
                 f"        let mut trace = T{name}(0xcbf2_9ce4_8422_2325);",
                 f"        let y: {_nested(outs, 'i8')} = "
                 f"{name}::forward_with_hook({params}&input, &mut arena, &mut trace);",
                 f"        let mut layered: {name}::Output = {_nested(outs, '0')};",
                 "        arena.fill(0x5A);",
                 f"        for layer in 0..{name}::LAYER_NAMES.len() {{",
                 f"            {name}::forward_layer(layer, {params}&input, &mut arena, &mut layered);", "        }",
                 f"        assert_eq!(layered, y, \"{name}: forward_layer\");"]
        if "local" in m:
            out += [f"#[path = {json.dumps(m['local'])}]", f"mod {name}_local;"]
            own = m["local_dims"]
            body += [f"        let mut same: {name}_local::Input = {_nested(own, '0')};",
                     f"        same{'.as_flattened_mut()' * (len(own) - 1)}.copy_from_slice("
                     f"{'&input' if len(ins) == 1 else 'input' + '.as_flattened()' * (len(ins) - 1)});",
                     f"        let z = format!(\"{{:?}}\", {name}_local::forward(&same)).replace(['[', ']'], \"\");",
                     f"        assert_eq!(z, format!(\"{{y:?}}\").replace(['[', ']'], \"\"), \"{name}: without an arena\");"]
        body += [f"        show(&y{flat_out}, trace.0);", "    }", "}"]
    return "\n".join(out + ["fn main() {"] + body + ["}"]) + "\n"


def run_rust(models: list, tmp: str, flags: str = "", folder: str = "") -> dict:
    """{model: its output lines}, of a build of the crate with these compiler flags."""
    proj = os.path.join(tmp, "rust_project", folder)
    os.makedirs(os.path.join(proj, "src", "bin"), exist_ok=True)
    with open(os.path.join(proj, "Cargo.toml"), "w") as f:
        f.write(f'[package]\nname = "random-models"\nversion = "0.0.0"\nedition = "2024"\n\n'
                f'[dependencies]\ntinymind = {{ path = {json.dumps(ROOT)} }}\n\n[workspace]\n')
    for part in range(PARTS):
        with open(os.path.join(proj, "src", "bin", f"part{part}.rs"), "w") as f:
            f.write(rust_program(models[part::PARTS]))
    # A debug build: it compiles faster, and an overflow or a wrong index stops it.
    target = os.path.join(os.environ.get("CARGO_TARGET_DIR", os.path.join(ROOT, "target", "random-models")), folder)
    flags = f"{os.environ.get('RUSTFLAGS', '')} -D warnings {flags}".strip()
    build = subprocess.run(["cargo", "build", "--quiet", "--offline"], cwd=proj,
                           env=dict(os.environ, CARGO_TARGET_DIR=target, RUSTFLAGS=flags), capture_output=True,
                           text=True)
    if build.returncode:
        errors = [e for e in build.stderr.split("\n\n") if e.startswith("error")]
        sys.exit("a generated module does not compile:\n" + "\n\n".join(errors)[:6000])
    return collect([os.path.join(target, "debug", f"part{part}") for part in range(PARTS)])


def cpp_program(models: list) -> str:
    out = ["#include <cstdio>", "#include <cstdint>", "#include <cstring>", "#include <cstddef>"]
    out += [f'#include "{m["name"]}.hpp"' for m in models]
    out += ["struct Trace", "{", "    uint64_t h = 0xcbf29ce484222325ull;",
            "    void put(uint8_t b) { h = (h ^ b) * 0x100000001b3ull; }", "    void before(std::size_t) {}",
            "    void after(std::size_t layer, const int8_t* y, std::size_t n)",
            "    { put(static_cast<uint8_t>(layer)); for (std::size_t i = 0; i < n; ++i) put(static_cast<uint8_t>(y[i])); }",
            "};", "int main()", "{"]
    for m in models:
        ns, blob = m["name"], m["options"].get("weights_blob")
        out += ["    {", f"        std::printf(\"{ns}\\n\");", f"        static int8_t x[{ns}::kModelInputSize];",
                f"        static int8_t y[{ns}::kModelOutputSize];",
                f"        alignas({ns}::kModelArenaAlignment) static int8_t arena[{ns}::kModelArenaSize];",
                f"        std::FILE* f = std::fopen({json.dumps(m['samples'])}, \"rb\");", "        if (!f) return 1;"]
        if blob:
            out += [f"        static uint8_t blob[{ns}::kModelBlobSize];",
                    f"        std::FILE* b = std::fopen(\"{ns}.bin\", \"rb\");", "        if (!b) return 1;",
                    "        const std::size_t n = std::fread(blob, 1, sizeof(blob), b);", "        std::fclose(b);",
                    f"        static {ns}::ModelParams params;",
                    f"        if ({ns}::bindWeights(blob, n, params) != tinymind::WeightBlobStatus::Ok) return 1;"]
        out += ["        while (std::fread(x, 1, sizeof(x), f) == sizeof(x))", "        {", "            Trace trace;",
                "            std::memset(arena, 0x5A, sizeof(arena));",
                f"            {ns}::forward({'params, ' if blob else ''}x, y, arena, trace);",
                "            for (std::size_t i = 0; i < sizeof(y); ++i) std::printf(\"%s%d\", i ? \", \" : \"[\", y[i]);",
                "            std::printf(\"] %llu\\n\", static_cast<unsigned long long>(trace.h));", "        }",
                "        std::fclose(f);", "    }"]
    return "\n".join(out + ["    return 0;", "}"]) + "\n"


def reference_worker(jobs_path: str) -> None:
    """In a process of its own: each job's outputs from TensorFlow Lite's or ONNX's reference kernels."""
    for job in json.load(open(jobs_path)):
        print(job["path"], flush=True)
        ins, outs = job["dims"]
        xs = np.fromfile(job["samples"], np.int8).reshape(-1, 1, *ins)
        if job["kind"] == "tflite":
            from ai_edge_litert.interpreter import Interpreter, OpResolverType

            run = Interpreter(job["path"], experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
            run.allocate_tensors()
            source, sink = run.get_input_details()[0], run.get_output_details()[0]
            ys = []
            for x in xs:
                run.set_tensor(source["index"], x.reshape(source["shape"]))
                run.invoke()
                ys.append(run.get_tensor(sink["index"]).copy())
        else:
            import onnx
            from onnx.reference import ReferenceEvaluator

            # The reference computes in float between the grids: in and out through the integers.
            run = ReferenceEvaluator(onnx.load(job["path"]))
            (s_in, z_in), (s_out, z_out) = job["grids"]
            ys = []
            for x in xs:
                y = run.run(None, {"x": ((x.transpose(0, 3, 1, 2).astype(np.float32) - z_in) * np.float32(s_in))})[0]
                y = np.round(y / np.float32(s_out)) + z_out
                ys.append((y.transpose(0, 2, 3, 1) if y.ndim == 4 else y).astype(np.int8))
        np.stack(ys).tofile(job["reference"])


def run_references(models: list, tmp: str) -> dict:
    """{model: its outputs, a row per sample}, by the format's own reference."""
    def run(part):
        jobs = os.path.join(tmp, f"reference{part}.json")
        with open(jobs, "w") as f:
            json.dump([{k: m.get(k) for k in ("kind", "path", "samples", "reference", "grids")}
                       | {"dims": m["file_dims"]} for m in models[part::PARTS]], f)
        done = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), "--reference-worker", jobs],
                              capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"the reference stopped with {done.returncode} in {done.stdout.splitlines()[-1:]}:\n"
                     + done.stderr[-3000:])

    with concurrent.futures.ThreadPoolExecutor(PARTS) as pool:
        list(pool.map(run, range(PARTS)))
    return {m["name"]: np.fromfile(m["reference"], np.int8).reshape(SAMPLES, -1) for m in models}


def run_cpp(models: list, tmp: str) -> dict:
    gen = os.path.join(tmp, "cpp")

    def build(part):
        source, program = os.path.join(gen, f"part{part}.cpp"), os.path.join(gen, f"part{part}")
        with open(source, "w") as f:
            f.write(cpp_program(models[part::PARTS]))
        subprocess.run(["g++", "-O1", "-std=c++17", "-o", program, source, f"-I{gen}", f"-I{TINYMIND}/cpp",
                        f"-I{TINYMIND}/cpp/include", f"-I{TINYMIND}/include", "-DTINYMIND_ENABLE_QUANTIZATION=1",
                        "-DTINYMIND_ENABLE_FLOAT=0", "-DTINYMIND_ENABLE_STD=0"], check=True)
        return program

    with concurrent.futures.ThreadPoolExecutor(PARTS) as pool:
        return collect(list(pool.map(build, range(PARTS))), cwd=gen)


def collect(programs: list, cwd=None) -> dict:
    """{model: its lines} from what the programs print."""
    out = {}
    for program in programs:
        run = subprocess.run([program], capture_output=True, text=True, cwd=cwd)
        for line in run.stdout.splitlines():
            if line.startswith("["):
                lines.append(line)
            else:
                lines = out.setdefault(line, [])
        if run.returncode:
            sys.exit(f"{program} stopped in {list(out)[-1] if out else 'its first model'}:\n{run.stderr[-3000:]}")
    return out


def constant(path: str, pattern: str) -> str:
    return re.search(pattern, open(path).read()).group(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", type=int, default=240, help="random models (default: 240)")
    ap.add_argument("--seed", type=int, default=0, help="the first model's seed (default: 0)")
    ap.add_argument("--only", choices=("tflite", "onnx"), help="one importer (default: every third model is ONNX)")
    ap.add_argument("--unexplained", type=float, default=0, metavar="PART",
                    help="how many of the models may differ from the reference without an entry in EXPLAINED "
                         "(default: 0; the nightly run on new seeds allows 0.005). They are printed all the same")
    ap.add_argument("--keep", help="write the models, modules and programs here, and keep them")
    ap.add_argument("--cpp-worker", help=argparse.SUPPRESS)
    ap.add_argument("--reference-worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.cpp_worker:
        cpp_worker(args.cpp_worker)
        return 0
    if args.reference_worker:
        reference_worker(args.reference_worker)
        return 0
    with tempfile.TemporaryDirectory() as made:
        tmp = os.path.abspath(args.keep) if args.keep else made
        for d in ("cpp", "rust", "models"):
            os.makedirs(os.path.join(tmp, d), exist_ok=True)
        return check(args, tmp)


def check(args, tmp: str) -> int:
    sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "import_onnx")]
    models = []
    for seed in range(args.seed, args.seed + args.models):
        kind = args.only or ("onnx" if seed % 3 == 2 else "tflite")
        data, log = (random_onnx if kind == "onnx" else random_tflite)(seed)
        form, options = OPTIONS[(seed // 3) % len(OPTIONS)]
        name = f"m{seed}"
        path, samples = (os.path.join(tmp, "models", name + end) for end in (f".{kind}", ".samples"))
        with open(path, "wb") as f:
            f.write(data)
        m = dict(name=name, kind=kind, form=form, options=options, path=path, samples=samples, ops=log)
        m["dims"] = boundary(path, kind)
        m["file_dims"], m["reference"] = list(m["dims"]), os.path.join(tmp, "models", name + ".reference")
        np.random.default_rng(seed).integers(-128, 128, (SAMPLES, *m["dims"][0])).astype(np.int8).tofile(samples)
        models.append(m)
    for m in models:
        rust_import(m, tmp)
    bad, counts, taken, compared = 0, collections.Counter(), [], []

    def what(m):
        return f"seed {m['name'][1:]} ({m['kind']}, {m['form']}: {' '.join(m['ops'])})"

    for m, theirs in zip(models, cpp_import(models, tmp)):
        ours = m["error"]
        if ours is not None and not ours.startswith("ValueError: "):
            bad += 1
            print(f"{what(m)}: the importer FAILED: {ours}")
        elif ours is None:
            taken.append(m)
            # A palette changes the weights, so such a model is not the file's any more.
            m["referred"] = "palette_bits" not in m["options"] and not m["unlike"]
            if theirs is None:
                compared.append(m)
                continue
            counts["taken here only"] += 1
            if not any(k in theirs for k in KNOWN_CPP_REFUSALS):
                bad += 1
                print(f"{what(m)}: TAKEN, and tinymind (C++)'s importer refuses it: {theirs}")
        elif theirs is None:
            known = next((k for k in KNOWN_REFUSALS if k in ours), None)
            counts[f"refused here only: {known}"] += known is not None
            if known is None:
                bad += 1
                print(f"{what(m)}: REFUSED, and tinymind (C++)'s importer takes it: {ours}")
        else:
            counts["refused by both"] += 1
    referred = [m for m in taken if m["referred"]]
    # Against the references: TensorFlow Lite's rounds as the default build does, and ONNX's once.
    # A weight blob holds the constants for two roundings, so those ONNX models are left out.
    lite = [m for m in taken if m["referred"] and m["kind"] == "tflite"]
    once = [m for m in taken if m["referred"] and m["kind"] == "onnx" and m["form"] != "blob"]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        runs = [pool.submit(run_cpp, compared, tmp), pool.submit(run_rust, taken, tmp),
                pool.submit(run_rust, once, tmp, "--cfg tinymind_single_rounding", "single"),
                pool.submit(run_references, lite + once, tmp)]
        cpp, rust, single, reference = (run.result() for run in runs)
    for m in compared:
        name = m["name"]
        arena = (constant(m["module"], r"pub const ARENA_BYTES: usize = (\d+);"),
                 constant(os.path.join(tmp, "cpp", f"{name}.hpp"), r"kModelArenaSize\s*= (\d+);"))
        wrong = ([] if len(rust.get(name, [])) == SAMPLES and rust[name] == cpp.get(name) else ["the outputs"]) \
            + ([] if arena[0] == arena[1] else [f"the arena ({arena[0]} bytes, {arena[1]} in C++)"])
        if wrong:
            bad += 1
            print(f"{what(m)}: {' and '.join(wrong)} DIFFER from tinymind (C++)'s")
    exact = unexplained = 0
    for m in lite + once:
        lines = (rust if m["kind"] == "tflite" else single).get(m["name"], [])
        ours = np.array([json.loads(line[:line.index("]") + 1]) for line in lines], int)
        theirs = reference[m["name"]].astype(int)
        off = int(np.abs(ours - theirs).max()) if ours.shape == theirs.shape else 256
        exact += off == 0
        allowed = ROUNDED_ONCE_STEPS if m["kind"] == "tflite" and m["rounded_once"] else 0
        if off > max(allowed, EXPLAINED.get(int(m["name"][1:]), (0, ""))[0]):
            unexplained += off <= 32
            bad += off > 32   # far past a tie, or another shape
            by = "TensorFlow Lite" if m["kind"] == "tflite" else "ONNX"
            print(f"{what(m)}: the outputs are up to {off} steps from {by}'s reference")
    if unexplained > args.unexplained * (len(lite) + len(once)):
        bad += unexplained
    print(f"{len(lite)} against TensorFlow Lite's reference kernels and {len(once)} against ONNX's reference "
          f"evaluator: {exact} equal, {len(lite) + len(once) - exact} within {ROUNDED_ONCE_STEPS} steps, explained or reported above")
    if args.models >= 100 and (len(lite) + len(once) < 0.6 * len(models) or exact < 0.9 * (len(lite) + len(once))):
        bad += 1
        print("too few models were compared with the references, or equal to them")
    forms = collections.Counter((m["kind"], m["form"]) for m in compared)
    locals_ = sum("local" in m for m in compared)
    print(f"{len(models)} random models: {len(compared)} compared with tinymind (C++)'s ({locals_} also without an "
          f"arena), {bad} wrong; " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items()) if n))
    print("  compared: " + ", ".join(f"{k} {f} {n}" for (k, f), n in sorted(forms.items())))
    if args.models >= 100 and len(compared) < 0.8 * args.models:
        print("fewer than 80% of the models were compared")
        bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
