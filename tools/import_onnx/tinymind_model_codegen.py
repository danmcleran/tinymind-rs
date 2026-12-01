"""
Copyright (c) 2026 Dan McLeran

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

tinymind (C++)'s ONNX code generator helpers, for this importer's int4 and
16x8 back ends.

Everything from the "Static memory planning" banner to the end of `pack_int4`
is copied verbatim from tinymind (C++)'s apps/import_onnx/
tinymind_model_codegen.py (scripts/compare-with-cpp.sh extracts that range
from both files and compares them): the arena planner (plan_memory,
check_plan: TFLite Micro's greedy-by-size placement, with element-wise layers
writing over an input that dies there), the int4 requantization of a record's weights (requantize_int4, pack_int4),
the move of a record to int16 activations (int16_grid, requantize_16x8), the
int16 tables (activation_lut16) and the int16 softmax and add parameters
(softmax16_params, qadd_params). tinymind (C++)'s generator writes a C++
model.hpp from these; tinymind_import_onnx.py writes Rust from the same
numbers. It names this importer `ti`, as tinymind (C++)'s does its own:
lround and quantize_multiplier are the parser's, verbatim in both.

A second range is verbatim too, from the "Streaming: one new input frame per
call." banner to the end of `plan_stream` (also compared by the script): how a
model over a window of frames runs one new frame per call (StreamPlan,
plan_stream), which tinymind_import_onnx.py's streaming back end follows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import tinymind_import_onnx as ti


# ----------------------------------------------------------------------------
# Static memory planning.
# ----------------------------------------------------------------------------


@dataclass
class PlannedBuffer:
    """One arena region. `layers` lists the records whose output lives in it:
    more than one when an element-wise layer writes over its input."""

    size: int
    first: int
    last: int
    layers: list = field(default_factory=list)
    offset: int = -1


@dataclass
class MemoryPlan:
    buffers: list
    offsets: dict            # layer index -> arena offset of its output
    arena_size: int          # bytes the planned arena needs
    unshared_size: int       # bytes if every output had its own buffer
    lower_bound: int         # bytes live at the busiest layer; no plan beats it
    alignment: int


def _align(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


# Records whose kernel reads element j before it writes element j and touches
# no other element, so the output may overwrite an input of the same size.
IN_PLACE_OPS = ("Relu", "Sigmoid", "Tanh", "HardSwish", "HardSigmoid", "Add", "Mul")

# Element-wise activations a 256-entry int8 table computes (layer.lut).
LUT_OPS = ("Sigmoid", "Tanh", "HardSwish", "HardSigmoid")


def plan_memory(layers, sizes: dict, alignment: int = 4, in_place: bool = True,
                skip: frozenset = frozenset()) -> MemoryPlan:
    """Give every intermediate output an offset into one arena.

    A layer's output is live from the layer that writes it to the last layer
    that reads it, both included, so a layer's inputs and output never share
    bytes unless the layer is element-wise and its input dies there (then the
    output takes over the input's buffer, which IN_PLACE_OPS lists). The last
    record writes the caller's output buffer and is not planned, and neither
    are the records in skip (a streaming model keeps their outputs in its
    state, see plan_stream).

    Placement is TFLite Micro's greedy-by-size: the largest buffer first,
    each at the lowest aligned offset that overlaps no buffer it is live
    beside. The result is never above the unshared total and is usually at
    or near lower_bound, the bytes live during the busiest layer.
    """
    n = len(layers)
    last_use = {i: i for i in range(n)}
    for i, layer in enumerate(layers):
        for j in layer.sources:
            if j >= 0:
                last_use[j] = max(last_use[j], i)

    owner: dict[int, PlannedBuffer] = {}
    buffers: list[PlannedBuffer] = []
    for i, layer in enumerate(layers[:-1]):
        if i in skip:
            continue
        target = None
        if in_place and layer.op_type in IN_PLACE_OPS:
            for j in layer.sources:
                if j < 0 or j not in owner:
                    continue
                buf = owner[j]
                if buf.last == i and sizes[j] == sizes[i]:
                    target = buf
                    break
        if target is None:
            target = PlannedBuffer(size=_align(sizes[i], alignment), first=i, last=last_use[i])
            buffers.append(target)
        else:
            target.last = last_use[i]
        target.layers.append(i)
        owner[i] = target

    placed: list[PlannedBuffer] = []
    for buf in sorted(buffers, key=lambda b: (-b.size, b.first)):
        clashes = sorted((p for p in placed if p.first <= buf.last and buf.first <= p.last),
                         key=lambda p: p.offset)
        offset = 0
        for p in clashes:
            if offset + buf.size <= p.offset:
                break
            offset = max(offset, p.offset + p.size)
        buf.offset = offset
        placed.append(buf)

    arena = max((b.offset + b.size for b in buffers), default=0)
    lower = max((sum(b.size for b in buffers if b.first <= t <= b.last) for t in range(n)), default=0)
    unshared = sum(_align(sizes[i], alignment) for i in range(n - 1) if i not in skip)
    offsets = {i: owner[i].offset for i in owner}
    return MemoryPlan(buffers=buffers, offsets=offsets, arena_size=arena,
                      unshared_size=unshared, lower_bound=lower, alignment=alignment)


def check_plan(plan: MemoryPlan) -> None:
    """Raise AssertionError if two buffers that are live together overlap."""
    for a in plan.buffers:
        assert a.offset >= 0 and a.offset % plan.alignment == 0, a
        for b in plan.buffers:
            if a is b:
                continue
            live_together = a.first <= b.last and b.first <= a.last
            disjoint = a.offset + a.size <= b.offset or b.offset + b.size <= a.offset
            assert not live_together or disjoint, (a, b)


# ----------------------------------------------------------------------------
# Mirrors of the host-only C++ builders.
# ----------------------------------------------------------------------------


def _f32(x: float) -> float:
    """Round a double to the nearest float, as a C++ float variable holds it."""
    import numpy as np
    return float(np.float32(x))


def qadd_params(a_scale: float, b_scale: float, out_scale: float, left_shift: int = 20) -> dict:
    """Mirror qcalibration.hpp::buildQAddParams (float scales in)."""
    a, b, o = _f32(a_scale), _f32(b_scale), _f32(out_scale)
    twice_max = 2.0 * (a if a > b else b)
    real_out = twice_max / (float(1 << left_shift) * o)
    am, ash = ti.quantize_multiplier(a / twice_max)
    bm, bsh = ti.quantize_multiplier(b / twice_max)
    om, osh = ti.quantize_multiplier(real_out)
    return dict(left_shift=left_shift, input_a_multiplier=am, input_a_shift=ash,
                input_b_multiplier=bm, input_b_shift=bsh, output_multiplier=om, output_shift=osh)


def softmax_params(input_scale: float, beta: float = 1.0) -> tuple[int, int, int]:
    """Mirror qcalibration.hpp::buildQSoftmaxFixedPointParams for a float
    input scale; returns (input_multiplier, input_left_shift, diff_min)."""
    integer_bits = 5
    real = beta * _f32(input_scale) * float(1 << (31 - integer_bits))
    real = min(real, float((1 << 31) - 1))
    mult, shift = ti.quantize_multiplier(real)
    left = -shift
    max_rescaled = float((1 << integer_bits) - 1) * float(1 << (31 - integer_bits)) / float(1 << left)
    return mult, left, -int(math.floor(max_rescaled))


def softmax16_params(input_scale: float, beta: float = 1.0) -> tuple[int, int]:
    """Mirror qsoftmax_fixedpoint.hpp::buildQSoftmaxInt16Params: the int16
    softmax's (input_multiplier, input_shift) for an int16 input of scale
    input_scale, as TFLite computes them (input_scale * beta / (10 / 65535)).
    input_shift has tinymind's sign (negative shifts left)."""
    return ti.quantize_multiplier(input_scale * beta / (10.0 / 65535.0))


SOFTMAX16_OUTPUT_SCALE = 1.0 / 32768.0


def activation_lut(kind: str, in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """Mirror qactivations.hpp::buildQSigmoidLUT / buildQTanhLUT: entry idx
    holds the output for the int8 input idx - 128. The builders compute in
    float; the products and quotients are rounded to float here in the same
    order, and exp / tanh are taken in double and rounded to float."""
    import numpy as np
    f = np.float32
    s_in, s_out, zp_out = f(in_scale), f(out_scale), f(out_zp)
    lut = []
    for idx in range(256):
        x = f(s_in * f(idx - 128 - in_zp))
        if kind == "Sigmoid":
            e = f(math.exp(-float(x)))
            y = f(f(1.0) / f(f(1.0) + e))
        elif kind == "Tanh":
            y = f(math.tanh(float(x)))
        else:
            raise ValueError(kind)
        q = f(zp_out + f(y / s_out))
        lut.append(max(-128, min(127, ti.lround(float(q)))))
    return lut


def round_half_away(x: float) -> int:
    """std::round semantics on a double (ties away from zero), exactly."""
    if x < 0.0:
        return -round_half_away(-x)
    r = math.floor(x)
    return int(r) + 1 if x - r >= 0.5 else int(r)


def activation_lut16(kind: str, in_scale: float, in_zp: int, out_scale: float) -> list:
    """Mirror qactivations.hpp::buildQLUT16 (buildQSigmoidLUT16 /
    buildQTanhLUT16): 513 int16 entries, entry i the function at int16 input
    -32768 + 128 i less half the interval's midpoint interpolation error,
    on the symmetric output grid of out_scale. All in double, as there."""
    if kind == "Sigmoid":
        def fn(x):
            return 1.0 / (1.0 + math.exp(-x))
    elif kind == "Tanh":
        fn = math.tanh
    else:
        raise ValueError(kind)
    inv = 1.0 / out_scale
    lut = []
    for i in range(513):
        x = in_scale * float(-32768 + 128 * i - in_zp)
        sample = float(round_half_away(fn(x) * inv))
        v = sample
        if i < 512:
            x_next = in_scale * float(-32768 + 128 * (i + 1) - in_zp)
            mid_interp = float(round_half_away((fn(x_next) * inv + sample) / 2))
            mid = float(round_half_away(fn((x + x_next) / 2) * inv))
            v = sample - float(round_half_away((mid_interp - mid) / 2))
        lut.append(int(max(-32768.0, min(32767.0, v))))
    return lut


@dataclass
class Grid16:
    """An int8 activation grid widened to int16: symmetric (zero point 0)
    over the same real range, with the int8 range's ends as clamp bounds."""
    scale: float
    qmin: int
    qmax: int


def int16_grid(scale: float, zp: int) -> Grid16:
    """The int16 grid for an int8 tensor of (scale, zp). The int8 tensor
    holds reals in [lo, hi] = [(-128 - zp) * scale, (127 - zp) * scale]; the
    int16 grid is symmetric with scale max(|lo|, |hi|) / 32767, and a layer
    writing the tensor clamps to [lo, hi] on it. The clamp keeps whatever
    the int8 grid implied: a ReLU fused into the requantizer (zero point
    -128, so lo = 0) still clamps at zero."""
    lo = (-128 - zp) * scale
    hi = (127 - zp) * scale
    s16 = max(abs(lo), abs(hi)) / 32767.0
    return Grid16(scale=s16, qmin=max(-32768, round_half_away(lo / s16)),
                  qmax=min(32767, round_half_away(hi / s16)))


@dataclass
class Wide16x8:
    """A weight layer moved to int16 activations: int64 biases at the int16
    input scale, and one 64-bit requantizer per output channel."""
    biases: Optional[list]
    multipliers: list
    shifts: list
    qmin: int
    qmax: int


def requantize_16x8(layer) -> Wide16x8:
    """Move a weight record (Conv, DepthwiseConv, AveragePool, Dense) to
    int16 activations, keeping its int8 weights: the bias b (at input_scale *
    weight_scale) becomes round(b * input_scale / s_in16) at s_in16 *
    weight_scale, and each requantizer's ratio becomes s_in16 *
    weight_scale / s_out16. Raises ValueError for a ratio of 2^7 or more,
    beyond the 64-bit Requantizer's (TFLite's) shift contract."""
    gin = int16_grid(layer.input_scale, layer.input_zp)
    gout = int16_grid(layer.output_scale, layer.output_zp)
    multipliers, shifts = [], []
    for ws in layer.weight_scales:
        m, sh = ti.quantize_multiplier(gin.scale * float(ws) / gout.scale)
        if sh < -7:
            raise ValueError(f"{layer.name}: scale ratio {gin.scale * float(ws) / gout.scale:g} is 2^7 or more, "
                             "beyond the int64 requantizer's range")
        multipliers.append(m)
        shifts.append(sh)
    biases = None
    if layer.bias is not None:
        ratio = layer.input_scale / gin.scale
        biases = [round_half_away(float(b) * ratio) for b in layer.bias.tolist()]
    return Wide16x8(biases=biases, multipliers=multipliers, shifts=shifts, qmin=gout.qmin, qmax=gout.qmax)


def float_reference(layers, x):
    """Run parsed records in float: dequantized int8 weights and biases,
    real activations, every layer's output clipped to the real range its
    int8 grid holds, and no other rounding. Both the int8 and the 16x8 model
    approximate exactly this, so their distance from it measures what their
    activation grids cost. x is the model input (reals, flattened NHWC);
    returns the output, flattened. A softmax's output is not clipped: its
    int8 and int16 grids hold different ranges, and only the model's output
    may be a softmax."""
    import numpy as np
    vals = {-1: np.asarray(x, dtype=np.float64)}
    for i, l in enumerate(layers):
        g = l.geometry
        src = vals[l.sources[0]]
        op = l.op_type
        if l.weight is not None:
            out_ch = l.weight.shape[0]
            ws = np.array(l.weight_scales, dtype=np.float64)
            ws = np.repeat(ws, out_ch) if ws.size == 1 else ws
            w = l.weight.astype(np.float64) * ws.reshape((-1,) + (1,) * (l.weight.ndim - 1))
            b = np.zeros(out_ch) if l.bias is None else l.bias.astype(np.float64) * l.input_scale * ws
        if op == "Dense":
            y = w @ src + b
        elif op in ("Conv", "DepthwiseConv", "AveragePool", "MaxPool"):
            H, W, C = g["InputHeight"], g["InputWidth"], g["InputChannels"]
            KH, KW, SH, SW = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
            pads = ((g.get("PadTop", 0), g.get("PadBottom", 0)), (g.get("PadLeft", 0), g.get("PadRight", 0)), (0, 0))
            xp = np.pad(src.reshape(H, W, C), pads)
            OH, OW = g["OutputHeight"], g["OutputWidth"]
            y = np.zeros((OH, OW, g.get("NumFilters", C)))
            for oh in range(OH):
                for ow in range(OW):
                    patch = xp[oh * SH:oh * SH + KH, ow * SW:ow * SW + KW, :]
                    if op == "Conv":
                        y[oh, ow] = np.tensordot(w, patch, axes=([1, 2, 3], [0, 1, 2])) + b
                    elif op == "MaxPool":
                        y[oh, ow] = patch.max(axis=(0, 1))
                    else:
                        y[oh, ow] = np.einsum("hwc,chw->c", patch, w.reshape(C, KH, KW)) + b
        elif op == "Add":
            y = src + vals[l.sources[1]]
        elif op == "Relu":
            y = np.maximum(src, 0.0)
        elif op == "Sigmoid":
            y = 1.0 / (1.0 + np.exp(-src))
        elif op == "Tanh":
            y = np.tanh(src)
        elif op == "Softmax":
            e = np.exp(src - src.max())
            vals[i] = e / e.sum()
            continue
        else:
            raise ValueError(op)
        lo = (-128 - l.output_zp) * l.output_scale
        hi = (127 - l.output_zp) * l.output_scale
        vals[i] = np.clip(np.asarray(y, dtype=np.float64).reshape(-1), lo, hi)
    return vals[len(layers) - 1]


# ----------------------------------------------------------------------------
# Emitter.
# ----------------------------------------------------------------------------


SOFTMAX_OUTPUT_SCALE = 1.0 / 256.0
SOFTMAX_OUTPUT_ZERO_POINT = -128


def output_size(layer, sizes: dict) -> int:
    g = layer.geometry
    if layer.op_type in ("Conv", "DepthwiseConv", "AveragePool"):
        return g["OutputHeight"] * g["OutputWidth"] * g["NumFilters"]
    if layer.op_type in ("MaxPool", "AvgPool2D"):
        return g["OutputHeight"] * g["OutputWidth"] * g["InputChannels"]
    if layer.op_type == "Mean":
        return g["InputChannels"]
    if layer.op_type == "Dense":
        return g["NumOutputs"]
    if layer.op_type == "Concat":
        return g["Pixels"] * g["OutputChannels"]
    if layer.op_type == "ConvTranspose":
        return g["OutputHeight"] * g["OutputWidth"] * g["NumFilters"]
    return sizes[layer.sources[0]]


def input_size(layer) -> Optional[int]:
    g = layer.geometry
    if layer.op_type == "Dense":
        return g["NumInputs"]
    if "InputHeight" in g:
        return g["InputHeight"] * g["InputWidth"] * g["InputChannels"]
    return None



def _concat_slices(layer, nm: str) -> list:
    """(C++ type, initializer, blob fields) of each input slice of a Concat
    record: a copy when the input is on the output's grid, else a requantized
    slice with input_scale / output_scale."""
    g = layer.geometry
    out, offset = [], 0
    for k, (c, sc, zp) in enumerate(zip(g["InputChannels"], g["InputScales"], g["InputZeroPoints"])):
        if _f32(sc) == _f32(layer.output_scale) and int(zp) == int(layer.output_zp):
            out.append((f"tinymind::QConcatSlice<int8_t, {g['Pixels']}, {c}, {g['OutputChannels']}, {offset}>",
                        None, []))
        else:
            m, sh = ti.quantize_multiplier(float(sc) / float(layer.output_scale))
            rq = _rq_tuple(m, sh, layer.output_zp)
            out.append((f"tinymind::QConcatSliceRequantized<int8_t, int8_t, {g['Pixels']}, {c}, "
                        f"{g['OutputChannels']}, {offset}>", (int(zp), rq),
                        [BlobField(f"{nm}_{k}_input_zp", "i8", 1, int(zp)),
                         BlobField(f"{nm}_{k}_requantizer", "rq", 1, [rq])]))
        offset += c
    return out


def _pool_pads(g) -> str:
    """The pad template arguments of a pooling layer: none when it is
    unpadded, so unpadded models generate the code they always did."""
    pads = [g.get(k, 0) for k in ("PadTop", "PadBottom", "PadLeft", "PadRight")]
    return "" if not any(pads) else ", " + ", ".join(str(int(v)) for v in pads)


def _rq(m: int, s: int, zp: int, qmin: int = -128, qmax: int = 127) -> str:
    return f"{{{m}, {s}, {zp}, {qmin}, {qmax}}}"


@dataclass
class Int4Dense:
    """A weight layer's weights requantized to per-channel int4 (a dense
    layer's, or a convolution's with each filter flattened)."""
    codes: object          # int8 numpy array [out][in], values -7..7
    scales: list           # per output channel
    biases: object         # int32 numpy array, or None
    multipliers: list
    shifts: list


def requantize_int4(layer) -> Int4Dense:
    """Requantize a Dense, Conv or DepthwiseConv record's int8 weights to
    symmetric per-channel int4: the float weights w = q8 * s8 of each output
    channel (a Dense row, a Conv filter [KH][KW][C], a depthwise channel's
    [KH][KW]) get scale max |w| / 7 and codes round(w / s4) in -7..7 (ties
    away from zero, as quantizeInt4PerChannel). The bias moves to the new
    accumulator scale input_scale * s4, and each requantizer to
    input_scale * s4 / output_scale. codes keeps the record's weight shape."""
    import numpy as np
    w8 = layer.weight.astype(np.float64).reshape(layer.weight.shape[0], -1)
    out_ch = w8.shape[0]
    s8 = layer.weight_scales if layer.per_channel else list(layer.weight_scales) * out_ch
    codes = np.zeros(w8.shape, dtype=np.int8)
    scales, multipliers, shifts = [], [], []
    biases = None if layer.bias is None else np.zeros(out_ch, dtype=np.int64)
    for o in range(out_ch):
        wf = w8[o] * float(s8[o])
        largest = float(np.max(np.abs(wf)))
        s4 = largest / 7.0 if largest > 0.0 else float(s8[o])
        scales.append(s4)
        codes[o] = [max(-7, min(7, ti.lround(v / s4))) for v in wf.tolist()]
        if biases is not None:
            biases[o] = max(-(1 << 31), min((1 << 31) - 1, ti.lround(float(layer.bias[o]) * float(s8[o]) / s4)))
        m, sh = ti.quantize_multiplier(layer.input_scale * s4 / layer.output_scale)
        multipliers.append(m)
        shifts.append(sh)
    return Int4Dense(codes=codes.reshape(layer.weight.shape), scales=scales, biases=biases,
                     multipliers=multipliers, shifts=shifts)


# The name #299 shipped, for dense layers.
requantize_dense_int4 = requantize_int4


def pack_int4(values) -> list:
    """TFLite / ONNX int4 packing: element k in the low nibble of byte k / 2
    when k is even, the high nibble when odd (as packInt4)."""
    flat = [int(v) & 15 for v in values]
    out = []
    for b in range((len(flat) + 1) // 2):
        low = flat[2 * b]
        high = flat[2 * b + 1] if 2 * b + 1 < len(flat) else 0
        out.append(low | (high << 4))
    return out


@dataclass
class Palette:
    """A weight layer's int8 codes clustered to at most 2^bits values per
    table (palettize_int8()): the per-element table indices, the tables (each
    padded to `stride` entries) and the codes the layer then computes with."""
    bits: int
    per_channel: bool
    stride: int            # entries per value table: the longest table
    indices: object        # uint8 numpy array, the record's weight shape
    tables: list           # one list of int8 values per table
    codes: object          # int8 numpy array: tables[...][indices], the weight shape


def _cluster_1d(values, counts, k: int):
    """Optimal 1-D k-means of the distinct sorted integers `values` with
    multiplicities `counts` into at most k contiguous groups (dynamic
    programming over the sorted values, exact minimum of the weighted sum of
    squared errors). Returns each value's group and each group's center,
    the weighted mean rounded to the nearest integer (ties to even)."""
    import numpy as np
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(counts, dtype=np.float64)
    u = len(v)
    if u <= k:
        return np.arange(u), [int(x) for x in values]
    s0 = np.concatenate(([0.0], np.cumsum(c)))
    s1 = np.concatenate(([0.0], np.cumsum(c * v)))
    s2 = np.concatenate(([0.0], np.cumsum(c * v * v)))
    # cost[i, j]: the error of one group holding values i..j (j >= i).
    i = np.arange(u)[:, None]
    j = np.arange(u)[None, :]
    w = s0[j + 1] - s0[i]
    m1 = s1[j + 1] - s1[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = (s2[j + 1] - s2[i]) - np.where(w > 0, m1 * m1 / w, 0.0)
    cost = np.where(j >= i, np.maximum(cost, 0.0), np.inf)
    # best[g][j]: least error of values 0..j in g + 1 groups; arg = start of the last group.
    best = cost[0].copy()
    starts = []
    for _ in range(1, k):
        total = best[:-1, None] + cost[1:, :]          # row i - 1: groups end at i - 1, the last is i..j
        total = np.vstack([np.full((1, u), np.inf), total])
        start = np.argmin(total, axis=0)
        best = total[start, np.arange(u)]
        starts.append(start)
    groups = np.zeros(u, dtype=np.int64)
    centers = []
    end = u - 1
    bounds = []
    for start in reversed(starts):
        first = int(start[end])
        bounds.append((first, end))
        end = first - 1
    bounds.append((0, end))
    bounds.reverse()
    for g, (a, b) in enumerate(bounds):
        groups[a:b + 1] = g
        mean = (s1[b + 1] - s1[a]) / (s0[b + 1] - s0[a])
        centers.append(int(np.clip(np.round(mean), -128, 127)))
    return groups, centers


def palettize_int8(codes, bits: int, per_channel: bool = True) -> Palette:
    """Cluster int8 weight codes (a record's weight array, output channels
    on axis 0) to at most 2^bits values per output channel (per_channel) or
    in the whole tensor, by optimal 1-D k-means over the codes themselves.
    The scales, biases and requantizers are untouched: the clustered codes
    are int8 codes on the same grid. A channel with at most 2^bits distinct
    codes keeps them exactly (TFLite Micro's lossless LUT compression)."""
    import numpy as np
    if not 1 <= bits <= 7:
        raise ValueError(f"palette bits must be 1 to 7, not {bits}")
    w = np.asarray(codes).astype(np.int64)
    flat = w.reshape(w.shape[0], -1) if per_channel else w.reshape(1, -1)
    indices = np.zeros(flat.shape, dtype=np.uint8)
    out = np.zeros(flat.shape, dtype=np.int8)
    tables = []
    for r in range(flat.shape[0]):
        values, inverse, counts = np.unique(flat[r], return_inverse=True, return_counts=True)
        groups, centers = _cluster_1d(values.tolist(), counts.tolist(), 1 << bits)
        idx = groups[inverse.reshape(-1)]
        indices[r] = idx
        out[r] = np.asarray(centers, dtype=np.int64)[idx]
        tables.append(centers)
    stride = max(len(t) for t in tables)
    tables = [t + [0] * (stride - len(t)) for t in tables]
    return Palette(bits=bits, per_channel=per_channel, stride=stride,
                   indices=indices.reshape(w.shape), tables=tables, codes=out.reshape(w.shape))


def pack_palette_indices(indices, bits: int) -> list:
    """TFLite Micro's LUT index packing (as packPaletteIndices): one
    big-endian bit stream, element 0 in the most significant bits of byte 0,
    trailing bits 0."""
    stream = 0
    n = 0
    for v in indices:
        stream = (stream << bits) | (int(v) & ((1 << bits) - 1))
        n += bits
    pad = (-n) % 8
    stream <<= pad
    return list(stream.to_bytes((n + pad) // 8, "big")) if n else []


# ----------------------------------------------------------------------------
# Streaming: one new input frame per call.
# ----------------------------------------------------------------------------

# Records that slide a window over their input; along the time axis the
# window is what a streaming model keeps a history for.
WINDOWED_OPS = ("Conv", "DepthwiseConv", "AveragePool", "MaxPool", "AvgPool2D")
PER_FRAME_OPS = ("Relu", "Sigmoid", "Tanh", "Add")


@dataclass
class StreamPlan:
    """How a model over a window of frames runs one new frame at a time.

    The whole-window model reads T frames along one spatial axis (time) and
    every layer is a function of the frames it covers. With stride 1 and no
    padding along time, the newest frame of each layer's output depends only
    on the newest frames of its input, so each call computes one frame per
    layer: a layer that slides a window of K frames over a tensor reads that
    tensor's last K frames, which the model keeps, between calls, in a
    history of frames (the state). Each output frame goes through the same
    kernel and the same requantizer as in the whole-window model, so the
    streamed output equals the whole-window output for the window that ends
    at the newest frame, bit for bit, once receptive_frames frames have
    arrived.

    time_axis    : "H" (tensors [T][W][C], a frame is W * C values) or "W"
                   (tensors [1][T][C], a frame is C values).
    frames       : tensor -> frames it spans in the whole-window model (-1 is
                   the model input).
    frame_size   : tensor -> values per frame.
    window       : layer -> frames of its first input it reads per call (1 for
                   a per-frame layer).
    history      : tensor -> frames kept, for every tensor some layer reads
                   more than one frame of.
    state_offset : tensor -> offset of its history in the state.
    state_size   : bytes of state.
    receptive_frames : input frames the newest output frame depends on.
    """

    time_axis: str
    frames: dict
    frame_size: dict
    window: dict
    history: dict
    state_offset: dict
    state_size: int
    receptive_frames: int


def _out_shape(layer, shapes: dict) -> tuple:
    g = layer.geometry
    if layer.op_type in ("Conv", "DepthwiseConv", "AveragePool"):
        return (g["OutputHeight"], g["OutputWidth"], g["NumFilters"])
    if layer.op_type in ("MaxPool", "AvgPool2D"):
        return (g["OutputHeight"], g["OutputWidth"], g["InputChannels"])
    if layer.op_type == "Mean":
        return (1, 1, g["InputChannels"])
    if layer.op_type == "Dense":
        return (1, 1, g["NumOutputs"])
    return shapes[layer.sources[0]]


def plan_stream(layers, alignment: int = 4):
    """Rewrite a whole-window model's records to run one frame per call.
    Returns (records, StreamPlan); the records are copies, the windowed ones
    covering K frames of time instead of the whole window.

    Raises ValueError for a model that cannot stream exactly: one whose input
    spans one frame, a layer that strides or pads along time, a softmax over
    more than one frame, or a reshape that moves the time axis."""
    import copy

    first = next(l for l in layers if -1 in l.sources)
    g0 = first.geometry
    if first.op_type not in WINDOWED_OPS or first.sources[0] != -1:
        raise ValueError(f"{first.name}: a streaming model's first layer must be a convolution or pool "
                         "over the time axis")
    in_shape = (g0["InputHeight"], g0["InputWidth"], g0["InputChannels"])
    if in_shape[0] > 1:
        axis = "H"
    elif in_shape[1] > 1:
        axis = "W"
    else:
        raise ValueError("the model's input is a single frame: there is nothing to stream")

    def split(shape):
        h, w, c = shape
        if axis == "H":
            return h, w * c
        if h != 1:
            raise ValueError("with time along W every tensor must have height 1")
        return w, c

    shapes = {-1: in_shape}
    frames, fsize = {}, {}
    frames[-1], fsize[-1] = split(in_shape)
    window, need = {}, {}
    receptive = {-1: 1}
    out = []
    for i, layer in enumerate(layers):
        rec = copy.copy(layer)
        rec.geometry = dict(layer.geometry)
        g = rec.geometry
        j = layer.sources[0]
        t_in = frames[j]
        win = 1
        if t_in == 1:
            # Every frame-1 tensor is the whole tensor: the layer runs as it is.
            shape = _out_shape(layer, shapes)
            t_out, f_out = 1, int(shape[0] * shape[1] * shape[2])
        elif layer.op_type in WINDOWED_OPS:
            view = (g["InputHeight"], g["InputWidth"], g["InputChannels"])
            if split(view) != (t_in, fsize[j]):
                raise ValueError(f"{layer.name}: reads its input with a different time layout "
                                 "(a reshape across the time axis cannot stream)")
            if axis == "H":
                k, stride = g["KernelHeight"], g["StrideH"]
                pads = (g.get("PadTop", 0), g.get("PadBottom", 0))
            else:
                k, stride = g["KernelWidth"], g["StrideW"]
                pads = (g.get("PadLeft", 0), g.get("PadRight", 0))
            if stride != 1:
                raise ValueError(f"{layer.name}: strides along time ({stride}); a streaming model "
                                 "needs stride 1 there")
            if pads != (0, 0):
                raise ValueError(f"{layer.name}: pads along time {pads}; a streaming model needs "
                                 "VALID padding there")
            if axis == "H":
                g["InputHeight"], g["OutputHeight"] = k, 1
            else:
                g["InputWidth"], g["OutputWidth"] = k, 1
            shape = _out_shape(layer, shapes)
            t_out, f_out = split(shape)
            win = k
        elif layer.op_type in ("Dense", "Mean"):
            if layer.op_type == "Dense" and g["NumInputs"] != t_in * fsize[j]:
                raise ValueError(f"{layer.name}: reads {g['NumInputs']} values of a "
                                 f"{t_in * fsize[j]}-value input")
            if layer.op_type == "Mean":
                view = (g["InputHeight"], g["InputWidth"], g["InputChannels"])
                if split(view) != (t_in, fsize[j]):
                    raise ValueError(f"{layer.name}: reads its input with a different time layout")
            shape = _out_shape(layer, shapes)
            t_out, f_out, win = 1, int(shape[0] * shape[1] * shape[2]), t_in
        elif layer.op_type in PER_FRAME_OPS:
            for s in layer.sources[1:]:
                if (frames[s], fsize[s]) != (t_in, fsize[j]):
                    raise ValueError(f"{layer.name}: adds tensors of different time extents")
            shape = shapes[j]
            t_out, f_out = t_in, fsize[j]
        else:
            raise ValueError(f"{layer.name}: a {layer.op_type} over {t_in} frames cannot stream")
        shapes[i] = shape
        frames[i], fsize[i] = t_out, f_out
        window[i] = win
        if win > 1:
            need[j] = max(need.get(j, 1), win)
        receptive[i] = max(receptive[s] for s in layer.sources) + win - 1
        out.append(rec)

    offsets, size = {}, 0
    for j in sorted(need):
        offsets[j] = size
        size += _align(need[j] * fsize[j], alignment)
    plan = StreamPlan(time_axis=axis, frames=frames, frame_size=fsize, window=window, history=need,
                      state_offset=offsets, state_size=size, receptive_frames=receptive[len(layers) - 1])
    return out, plan
