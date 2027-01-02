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

ONNX Runtime int8 model -> tinymind (Rust) module.

A port of tinymind (C++)'s apps/import_onnx/tinymind_import_onnx.py with a
Rust back end. It reads a model quantized by ONNX Runtime's
`onnxruntime.quantization.quantize_static` (QDQ, the default, or QOperator
format; int8 weights and activations, weights per tensor or per output
channel) and writes a `no_std`, integer-only Rust module with the model's
int8 weights, int32 biases, requantizers, activation tables and a `forward`
function.

Everything up to and including `check_layer_graph` is tinymind (C++)'s code,
unchanged: the same layers, scales, zero points, int8 weights (OHWI for
convolutions, [C][KH][KW] for depthwise convolutions and average pools,
[out][in] for dense layers, columns permuted to NHWC after a Flatten), int32
biases and requantizer (multiplier, shift) pairs, the same graph check (each
layer reads the model's input or an earlier layer's output in the grid that
layer wrote it in; `sources` names which) and the same refusals (see
`parse_onnx_model`). New here, after it:

  * a check that the model has one input and one output, written by the last
    layer, and that every other layer's output is read;
  * the Rust back end: QConv2D / QConv2DPerChannel (QPointwiseConv2D /
    ...PerChannel for a 1x1, stride 1, unpadded convolution),
    QDepthwiseConv2D for a depthwise convolution and for an average pool
    (tinymind (C++)'s importer records it as one, every tap weighing
    AVG_POOL_WEIGHT), QMaxPool2D, QAdd (parameters as tinymind (C++)'s
    buildQAddParams builds them), QDense / QDensePerChannel, 256-entry tables
    for Sigmoid and Tanh (tinymind (C++)'s buildQSigmoidLUT / buildQTanhLUT,
    step for step in float32), qrelu for a standalone Relu, and QSoftmax
    (TFLite Micro's int8 softmax, parameters from tinymind (C++)'s
    buildQSoftmaxFixedPointParams) for a Softmax or QLinearSoftmax.

A Softmax's output is on TFLite's probability grid (scale 1/256, zero point
-128), which is what QSoftmax computes, not on the 1/255 grid ONNX Runtime
gives it; the module's OUTPUT_SCALE says which. Feature maps are NHWC: feed
the module the transpose of the NCHW tensor the ONNX model takes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


# ----------------------------------------------------------------------------
# Shared helpers (mirror tinymind_import.py / cpp/qaffine.hpp).
# ----------------------------------------------------------------------------


def lround(x: float) -> int:
    """std::lround semantics: ties round away from zero."""
    if x < 0.0:
        return -lround(-x)
    whole = math.floor(x)
    return int(whole) + (1 if x - whole >= 0.5 else 0)  # x + 0.5 would itself round


def quantize_multiplier(ratio: float) -> tuple[int, int]:
    """Mirror cpp/qaffine.hpp::quantizeMultiplier (and tinymind_import.py).

    Decomposes a positive ratio into the Q0.31 (multiplier, shift) pair a
    Requantizer takes. shift > 0 right-shifts after the multiply; shift < 0
    left-shifts before it. The pair always satisfies -31 <= shift <= 31.
    """
    if ratio == 0.0:
        return 0, 0
    mantissa, exponent = math.frexp(ratio)
    q = lround(mantissa * float(1 << 31))
    if q == (1 << 31):
        q >>= 1
        exponent += 1
    shift = -int(exponent)
    if shift > 31:
        return 0, 0
    return int(q), max(shift, -31)


COPYRIGHT_BLOCK = """/**
* Copyright (c) 2026 Dan McLeran
*
* GENERATED FILE - do not edit by hand. Regenerate via tinymind_import_onnx.
*/"""


def copyright_block(generator: str = "tinymind_import_onnx") -> str:
    """COPYRIGHT_BLOCK naming the tool that writes the file."""
    return COPYRIGHT_BLOCK.replace("tinymind_import_onnx.", generator + ".")


# ----------------------------------------------------------------------------
# Parsed model representation.
# ----------------------------------------------------------------------------


@dataclass
class OnnxQuantizedLayer:
    """One tinymind layer recovered from a quantized ONNX graph.

    op_type      : "Conv" / "DepthwiseConv" / "Dense" for weight layers;
                   "AveragePool" for an average pool, weighted like a
                   depthwise convolution (every weight AVG_POOL_WEIGHT,
                   weight scale 1 / (AVG_POOL_WEIGHT * window area));
                   "MaxPool" and "Add" (two inputs);
                   "Relu" / "Sigmoid" / "Tanh" / "Softmax" / "HardSigmoid" /
                   "HardSwish" / "Gelu" / "Elu" for activation-only records.
    name         : C++-safe layer name (from the ONNX node name).
    input_name / output_name : ONNX tensor names of the quantized input and
                   output.
    input_scale / input_zp / output_scale / output_zp : per-tensor
                   activation quantization.
    weight       : int8 numpy array in tinymind layout -- OHWI
                   [F][KH][KW][C] for Conv, [C][KH][KW] for DepthwiseConv
                   and AveragePool, [out][in] for Dense.
    weight_scales: one scale per output channel when per_channel, else a
                   single-element list. weight_scale is weight_scales[0].
    bias         : int32 numpy array at scale input_scale * weight_scales[o],
                   or None.
    multipliers / shifts : the Requantizer (multiplier, shift) per output
                   channel (one entry when per-tensor), for ratio
                   input_scale * weight_scale / output_scale.
    geometry     : Conv, DepthwiseConv and AveragePool: H, W, C, KH, KW,
                   StrideH, StrideW, F (= C for the last two), PadTop,
                   PadBottom, PadLeft, PadRight, OutH, OutW. MaxPool: H, W,
                   C, KH, KW, StrideH, StrideW, OutH, OutW.
                   Dense: NumInputs, NumOutputs.
    input_b_name / input_b_scale / input_b_zp : an Add's second input.
    sources      : the index of the layer each input comes from (input, then
                   input_b for an Add); -1 for the model's input.
    act_min / act_max : the output clamp of a requantizing layer (Conv,
                   DepthwiseConv, Dense, Add, AvgPool2D), -128 / 127 unless a
                   fused activation narrows it (TFLite's fused RELU / RELU6).
    lut          : Sigmoid / Tanh only: the 256 outputs, indexed by input + 128,
                   when the source runtime defines them (TFLite's fixed-point
                   kernels) rather than tinymind's float-built tables.
    lut_single   : with lut, the outputs when the source runtime rounds its
                   int32 rescaling once (TINYMIND_SINGLE_ROUNDING=1), or None
                   where they are the same.
    beta         : Softmax only: the softmax's beta.
    time_weight  : SVDF only: the time weights, [filters][memory], int8 or
                   int16 (the type of the layer's state).
    activation_bits : 8, or 16 for a record of a 16x8 model whose int16
                   grids, clamps and int64 (or int32) biases come from the
                   source (the TFLite importer's), not from widening an int8
                   record; multipliers / shifts then hold the source runtime's
                   own parameters (for Sigmoid / Tanh, TFLite Micro's input
                   multiplier and shift).
    weight_lut_bits : Conv, DepthwiseConv and Dense: the index width (1 to 7)
                   when the source stored the weights as a lookup table
                   (TFLite Micro's DECODE LUT compression), else None. The
                   code generator then emits palettized layers with that
                   index width when the codes fit it losslessly.
    weight_lut_per_channel : with weight_lut_bits, whether the source kept
                   one value table per channel (True) or one for the tensor.
    model_input_size : on a layer that reads the model's input, how many
                   values the input has, for layers whose geometry does not
                   say it (a table, a concatenation).
    """

    op_type: str
    name: str
    input_name: str
    input_scale: float
    input_zp: int
    output_scale: float
    output_zp: int
    output_name: str = ""
    weight: object = None
    weight_scale: float = 0.0
    weight_scales: list = field(default_factory=list)
    per_channel: bool = False
    bias: object = None
    bias_scale: float = 0.0
    multipliers: list = field(default_factory=list)
    shifts: list = field(default_factory=list)
    geometry: dict = field(default_factory=dict)
    input_b_name: str = ""
    input_b_scale: float = 0.0
    input_b_zp: int = 0
    sources: list = field(default_factory=list)
    act_min: int = -128
    act_max: int = 127
    lut: object = None
    lut_single: object = None   # lut with one rounding, where it differs
    beta: float = 1.0
    inputs: list = field(default_factory=list)   # Concat: (name, scale, zero point) per input
    activation_bits: int = 8
    time_weight: object = None   # SVDF only: the time weights [filters][memory], int8 or int16
    weight_lut_bits: object = None   # Conv / DepthwiseConv / Dense: the source's LUT index width
    weight_lut_per_channel: bool = True
    model_input_size: object = None   # the model's input values, on the layers that read them


def set_model_input_size(layers: list, size: int) -> None:
    for layer in layers:
        if -1 in layer.sources:
            layer.model_input_size = size


# The weight an average pool's depthwise record gives every tap. With weight
# 1 the requantizer's ratio, about 1 / area, is often above 1/4: its shift is
# then 0 or 1, and the requantizer's rounding doubling multiply rounds the
# result to half a step before the shift rounds it again (round(round(x / 2)
# / 2) is not round(x / 4)). A weight of 64 puts the ratio below 1/4, where
# the multiply is exact for power-of-two areas and rounds at 2^-31 for the
# others, so the average rounds once. The window sum is at most
# area * 255 * weight, which with 64 fits int32 up to 131,586 taps; a larger
# window takes a smaller weight (avg_pool_weight).
AVG_POOL_WEIGHT = 64


def avg_pool_weight(area: int) -> int:
    """The tap weight of an average pool over area taps: AVG_POOL_WEIGHT, or
    the largest power of two whose window sum fits int32 for any input. The
    ratio of a window that large is far below 1/4 with any weight. Past
    8,421,504 taps not even weight 1 fits, which raises."""
    weight = AVG_POOL_WEIGHT
    while weight and area * 255 * weight >= 1 << 31:
        weight //= 2
    if not weight:
        raise ValueError(f"an average pool over {area} values is not supported: its sum can overflow int32")
    return weight


def sanitize(name: str) -> str:
    """Map an ONNX name to a C++ identifier fragment."""
    out = []
    for ch in name:
        out.append(ch if (ch.isalnum() or ch == "_") else "_")
    text = "".join(out).strip("_")
    return text if text else "layer"


def bias_to_int32(real: float, scale: float, name: str, channel: int) -> int:
    """A bias on the accumulator's grid. Raises when it does not fit int32,
    which takes weights that are nearly zero next to the bias: the scale is
    input scale * weight scale. Clamping it would import a layer whose output
    is wrong for every input.

    A bias that the source model stores at the int32 limit can come back a
    little past it, because a DequantizeLinear's scale is a float32. That
    much is clamped."""
    q = lround(real / scale)
    if abs(q) > (1 << 31) + (1 << 9):
        raise ValueError(f"{name}: the bias of output channel {channel} ({real:g}) does not fit int32 at scale "
                         f"{scale:g}; the layer's weights are too small next to it")
    return max(-(1 << 31), min((1 << 31) - 1, q))


def _finish_weight_layer(op_type, name, input_name, input_scale, input_zp,
                         output_name, output_scale, output_zp,
                         weight_q, weight_scales, bias_float, geometry):
    """Common tail: quantize the bias, build requantizers, fill the record."""
    import numpy as np

    out_channels = weight_q.shape[0]
    scales = [float(s) for s in weight_scales]
    per_channel = len(scales) > 1
    if per_channel and len(scales) != out_channels:
        raise ValueError(f"{name}: {len(scales)} weight scales for {out_channels} output channels")
    channel_scales = scales if per_channel else scales * out_channels

    bias_q = None
    if bias_float is not None:
        bias_float = np.asarray(bias_float, dtype=np.float64).reshape(-1)
        if bias_float.shape[0] != out_channels:
            raise ValueError(f"{name}: bias has {bias_float.shape[0]} values for {out_channels} outputs")
        bias_q = np.array([bias_to_int32(b, input_scale * s, name, o)
                           for o, (b, s) in enumerate(zip(bias_float.tolist(), channel_scales))], dtype=np.int32)

    multipliers, shifts = [], []
    for s in (scales if per_channel else scales[:1]):
        m, sh = quantize_multiplier(input_scale * s / output_scale)
        multipliers.append(m)
        shifts.append(sh)

    return OnnxQuantizedLayer(
        op_type=op_type, name=name, input_name=input_name,
        input_scale=input_scale, input_zp=input_zp,
        output_scale=output_scale, output_zp=output_zp, output_name=output_name,
        weight=weight_q.astype(np.int8), weight_scale=scales[0], weight_scales=scales,
        per_channel=per_channel, bias=bias_q, bias_scale=input_scale * scales[0],
        multipliers=multipliers, shifts=shifts, geometry=geometry)


def parse_onnx_model(model_path: str) -> list[OnnxQuantizedLayer]:
    """Parse a QDQ- or QOperator-format quantized ONNX model.

    Returns the tinymind layers in execution order. Raises ValueError for
    anything that cannot be mapped exactly (see the module docstring); a
    layer is never dropped silently.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(model_path)
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    inits[node.output[0]] = numpy_helper.to_array(a.t)
    # A QuantizeLinear of a constant (ONNX Runtime quantizes a Constant node
    # at run time, as for an Add of a scalar) is a constant too: evaluate it
    # as ONNX Runtime does, rounding half to even, and saturating.
    for node in graph.node:
        if (node.op_type == "QuantizeLinear" and node.input[0] in inits and node.input[1] in inits
                and (len(node.input) < 3 or not node.input[2] or node.input[2] in inits)):
            scale = np.asarray(inits[node.input[1]], dtype=np.float32)
            if scale.size != 1:
                continue
            zp_arr = inits[node.input[2]] if len(node.input) > 2 and node.input[2] else np.int8(0)
            dtype = np.asarray(zp_arr).dtype
            info = np.iinfo(dtype)
            x = np.asarray(inits[node.input[0]], dtype=np.float32)
            q = np.rint(x / scale.reshape(())) + int(np.asarray(zp_arr).reshape(-1)[0])
            inits[node.output[0]] = np.clip(q, info.min, info.max).astype(dtype)

    folded = fold_shape_arithmetic(model, inits)

    producer = {}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for out in node.output:
            producer[out] = node
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)

    def attrs(node):
        return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}

    def scalar_scale(tensor, what):
        arr = np.asarray(inits[tensor], dtype=np.float64).reshape(-1)
        if arr.size != 1:
            raise ValueError(f"{what}: per-channel activation scale is not supported")
        return float(arr[0])

    def zero_point(tensor, what, allow_int32=False):
        if tensor is None or tensor == "":
            return np.zeros(1, dtype=np.int64)
        arr = np.asarray(inits[tensor])
        if arr.dtype == np.uint8:
            raise ValueError(f"{what}: uint8 tensors are not supported; quantize with "
                             "activation_type=QuantType.QInt8 and weight_type=QuantType.QInt8")
        if arr.dtype != np.int8 and not (allow_int32 and arr.dtype == np.int32):
            raise ValueError(f"{what}: unsupported zero-point type {arr.dtype}")
        return arr.astype(np.int64).reshape(-1)

    def node_label(node):
        return sanitize(node.name if node.name else node.output[0])

    # Shapes, tracked in ONNX's NCHW convention. flat_chw[t] = (C, H, W) when
    # tensor t is a flattened 4D tensor, so the dense layer it feeds can
    # permute its weight columns to tinymind's NHWC flattening order.
    shapes: dict[str, list] = {}
    flat_chw: dict[str, tuple] = {}
    for vi in graph.input:
        if vi.name in inits:
            continue
        dims = []
        for axis, d in enumerate(vi.type.tensor_type.shape.dim):
            if d.HasField("dim_value") and d.dim_value > 0:
                dims.append(d.dim_value)
            elif axis == 0:
                dims.append(1)      # the batch
            else:
                raise ValueError(f"model input {vi.name}: axis {axis} has no fixed size"
                                 f"{f' ({d.dim_param})' if d.dim_param else ''}; a tinymind model has one size. Fix "
                                 "the shape first, for example with onnxruntime.tools.make_dynamic_shape_fixed")
        shapes[vi.name] = dims

    def same_shape(dst, src):
        if src in shapes:
            shapes[dst] = list(shapes[src])
        if src in flat_chw:
            flat_chw[dst] = flat_chw[src]

    def channels_last(tensor):
        """The channel count C of a [C, H, W] map, flattened or not, whose
        values tinymind holds in another order than ONNX (H, W, C instead of
        C, H, W); None when the two orders are the same. The order depends on
        C and H * W only."""
        shape = shapes.get(tensor) or []
        chw = tuple(shape[1:]) if len(shape) == 4 else flat_chw.get(tensor)
        if chw is None or chw[0] == 1 or chw[1] * chw[2] == 1:
            return None
        return int(chw[0])

    def same_order(label, kind, a, b):
        """Refuses an element-wise op of two activations of one size whose
        values tinymind holds in different orders."""
        if channels_last(a) != channels_last(b):
            raise ValueError(f"{label}: a {kind} of a map, which tinymind holds in H, W, C order, and a tensor in "
                             "another order is not supported")

    def flatten_to_2d(dst, src):
        shape = shapes.get(src)
        if shape is None:
            raise ValueError(f"cannot flatten {src}: its shape is unknown")
        if len(shape) == 4:
            flat_chw[dst] = (shape[1], shape[2], shape[3])
        elif src in flat_chw:
            flat_chw[dst] = flat_chw[src]
        shapes[dst] = [shape[0], int(np.prod(shape[1:]))]

    def explicit_pads(a, label, h, w, kh, kw, strides):
        """ONNX pads [top, left, bottom, right] from a node's pads or
        auto_pad: SAME_UPPER puts the odd row or column of padding at the
        end (TensorFlow's SAME), SAME_LOWER at the start."""
        auto_pad = a.get("auto_pad", b"NOTSET")
        auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else auto_pad
        if auto_pad == "NOTSET":
            return list(a.get("pads", [0, 0, 0, 0]))
        if auto_pad == "VALID":
            return [0, 0, 0, 0]
        if auto_pad not in ("SAME_UPPER", "SAME_LOWER"):
            raise ValueError(f"{label}: auto_pad={auto_pad} is not supported")
        out = []
        for size, k, s in ((h, kh, strides[0]), (w, kw, strides[1])):
            total = max(((size + s - 1) // s - 1) * s + k - size, 0)
            small, large = total // 2, total - total // 2
            out.append((small, large) if auto_pad == "SAME_UPPER" else (large, small))
        return [out[0][0], out[1][0], out[0][1], out[1][1]]

    def conv_geometry(node, x_name, weight_oihw):
        """(geometry, output shape, depthwise) of a Conv. A dilated or grouped
        Conv (other than depthwise, one filter per channel, undilated) gets
        DilationH / DilationW / Groups in its geometry, for QConv2DGeneral."""
        a = attrs(node)
        group = a.get("group", 1)
        dh, dw = (list(a.get("dilations", [1, 1])) + [1, 1])[:2]
        strides = a.get("strides", [1, 1])
        x_shape = shapes.get(x_name)
        if x_shape is None or len(x_shape) != 4:
            raise ValueError(f"{node.name}: Conv input shape is unknown or not 4D")
        _, c, h, w = x_shape
        f, wc, kh, kw = weight_oihw.shape
        eh, ew = dh * (kh - 1) + 1, dw * (kw - 1) + 1     # the dilated kernel's extent
        pads = explicit_pads(a, node.name, h, w, eh, ew, strides)
        if group < 1 or c % group != 0 or f % group != 0 or wc * group != c:
            raise ValueError(f"{node.name}: weight {list(weight_oihw.shape)} and group={group} do not match "
                             f"{c} input channels")
        depthwise = group != 1 and group == c and f == c and (dh, dw) == (1, 1)
        oh = (h + pads[0] + pads[2] - eh) // strides[0] + 1
        ow = (w + pads[1] + pads[3] - ew) // strides[1] + 1
        if oh < 1 or ow < 1:
            raise ValueError(f"{node.name}: a {eh}x{ew} kernel does not fit its {h}x{w} input; the output is empty")
        geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                    "KernelHeight": kh, "KernelWidth": kw,
                    "StrideH": strides[0], "StrideW": strides[1], "NumFilters": f,
                    "PadTop": pads[0], "PadLeft": pads[1], "PadBottom": pads[2], "PadRight": pads[3],
                    "OutputHeight": oh, "OutputWidth": ow}
        if not depthwise and ((dh, dw) != (1, 1) or group != 1):
            geometry.update({"DilationH": dh, "DilationW": dw, "Groups": group})
        return geometry, [x_shape[0], f, oh, ow], depthwise

    def conv_transpose_geometry(node, x_name, weight_io):
        """(geometry, output shape) of a ConvTranspose: output size
        (in - 1) * stride + kernel - pad_begin - pad_end + output_padding, an
        output pixel reached from input pixel i through tap k at
        i * stride - pad_begin + k."""
        a = attrs(node)
        label = node_label(node)
        if a.get("group", 1) != 1:
            raise ValueError(f"{label}: grouped ConvTranspose is not supported")
        if any(d != 1 for d in a.get("dilations", [1, 1])):
            raise ValueError(f"{label}: dilated ConvTranspose is not supported")
        auto_pad = a.get("auto_pad", b"NOTSET")
        auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else auto_pad
        if auto_pad not in ("NOTSET", "VALID") or "output_shape" in a:
            raise ValueError(f"{label}: ConvTranspose with auto_pad or output_shape is not supported; "
                             "export explicit pads")
        x_shape = shapes.get(x_name)
        if x_shape is None or len(x_shape) != 4:
            raise ValueError(f"{label}: ConvTranspose input shape is unknown or not 4D")
        _, c, h, w = x_shape
        wc, f, kh, kw = weight_io.shape
        if wc != c:
            raise ValueError(f"{label}: weight has {wc} input channels, input has {c}")
        sh, sw = a.get("strides", [1, 1])
        pads = list(a.get("pads", [0, 0, 0, 0])) if auto_pad == "NOTSET" else [0, 0, 0, 0]
        opad = list(a.get("output_padding", [0, 0]))
        oh = (h - 1) * sh + kh - pads[0] - pads[2] + opad[0]
        ow = (w - 1) * sw + kw - pads[1] - pads[3] + opad[1]
        return {"InputHeight": h, "InputWidth": w, "InputChannels": c, "KernelHeight": kh, "KernelWidth": kw,
                "StrideH": sh, "StrideW": sw, "NumFilters": f, "PadTop": pads[0], "PadLeft": pads[1],
                "OutputHeight": oh, "OutputWidth": ow}, [x_shape[0], f, oh, ow]

    def pool_geometry(node, x_name, global_pool=False):
        """(geometry, output shape) of a pooling node, its padding in
        PadTop / PadLeft / PadBottom / PadRight."""
        a = attrs(node)
        label = node_label(node)
        x_shape = shapes.get(x_name)
        if x_shape is None or len(x_shape) != 4:
            raise ValueError(f"{label}: pooling input shape is unknown or not 4D")
        if a.get("channels_last", 0) != 0:
            raise ValueError(f"{label}: channels_last pooling is not supported")
        _, c, h, w = x_shape
        pads = [0, 0, 0, 0]
        if global_pool:
            kh, kw, sh, sw = h, w, 1, 1
        else:
            if any(d != 1 for d in a.get("dilations", [1, 1])):
                raise ValueError(f"{label}: dilated pooling is not supported")
            kh, kw = a["kernel_shape"]
            sh, sw = a.get("strides", [1, 1])
            pads = explicit_pads(a, label, h, w, kh, kw, (sh, sw))
            if a.get("ceil_mode", 0) != 0:
                # ceil_mode rounds the output size up, so the last window may
                # run past the padded input; ONNX Runtime (as PyTorch) drops a
                # window that would start in the end padding. The overhang is
                # more end padding, whose taps are no taps.
                for axis, (size, k, st) in enumerate(((h, kh, sh), (w, kw, sw))):
                    lo, hi = pads[axis], pads[axis + 2]
                    out = -(-(size + lo + hi - k) // st) + 1
                    if (out - 1) * st >= size + lo:
                        out -= 1
                    pads[axis + 2] = max(hi, (out - 1) * st + k - size - lo)
            if pads[0] >= kh or pads[2] >= kh or pads[1] >= kw or pads[3] >= kw:
                raise ValueError(f"{label}: a padding of a whole window or more is not supported")
        oh = (h + pads[0] + pads[2] - kh) // sh + 1
        ow = (w + pads[1] + pads[3] - kw) // sw + 1
        if oh < 1 or ow < 1:
            raise ValueError(f"{label}: a {kh}x{kw} window does not fit its {h}x{w} input; the output is empty")
        return {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                "KernelHeight": kh, "KernelWidth": kw, "StrideH": sh, "StrideW": sw,
                "NumFilters": c, "PadTop": pads[0], "PadLeft": pads[1], "PadBottom": pads[2], "PadRight": pads[3],
                "OutputHeight": oh, "OutputWidth": ow}, [x_shape[0], c, oh, ow]

    def oihw_to_ohwi(weight):
        return np.ascontiguousarray(np.transpose(weight, (0, 2, 3, 1)))

    def conv_weight(weight_oihw, depthwise):
        """(tinymind weight layout, record op_type) of a Conv's weights."""
        if depthwise:
            return np.ascontiguousarray(weight_oihw[:, 0, :, :]), "DepthwiseConv"
        return oihw_to_ohwi(weight_oihw), "Conv"

    def dense_from_out_in(weight_out_in, x_name, label):
        """Permute the input columns of a [out][in] dense weight from NCHW
        flattening order to NHWC when the input is a flattened 4D tensor."""
        x_shape = shapes.get(x_name)
        n_in = weight_out_in.shape[1]
        if x_shape is not None and int(np.prod(x_shape[1:])) != n_in:
            raise ValueError(f"{label}: dense layer expects {n_in} inputs, its input has shape {x_shape}")
        if x_name in flat_chw:
            c, h, w = flat_chw[x_name]
            if c * h * w != n_in:
                raise ValueError(f"{label}: flattened input {c}x{h}x{w} does not match {n_in} weights")
            # tinymind index (y*W + x)*C + ch  <-  ONNX index ch*H*W + y*W + x
            perm = np.arange(n_in).reshape(c, h, w).transpose(1, 2, 0).reshape(-1)
            weight_out_in = weight_out_in[:, perm]
        return np.ascontiguousarray(weight_out_in)

    def check_weight_zero_points(zp, label):
        if np.any(zp != 0):
            raise ValueError(f"{label}: weight zero point {zp.tolist()} is not 0; tinymind's int8 "
                             "layers use symmetric weights (quantize with weight_type=QuantType.QInt8, "
                             "which is symmetric)")

    def weight_scales_for(scales, axis, n_out, out_axis, label):
        scales = np.asarray(scales, dtype=np.float64).reshape(-1)
        if scales.size == 1:
            return [float(scales[0])]
        if axis != out_axis or scales.size != n_out:
            raise ValueError(f"{label}: per-channel weight scales must run along the output channels")
        return [float(s) for s in scales]

    layers: list[OnnxQuantizedLayer] = []

    # ---------------------------------------------------------------- QDQ
    def dq_source(tensor):
        """(quantized tensor, scale tensor, zp tensor, axis) for a DQ output."""
        node = producer.get(tensor)
        if node is None or node.op_type != "DequantizeLinear":
            return None
        zp = node.input[2] if len(node.input) > 2 else ""
        return node.input[0], node.input[1], zp, attrs(node).get("axis", 1)

    def dq_activation(tensor, label):
        src = dq_source(tensor)
        if src is None or src[0] in inits:
            raise ValueError(f"{label}: input {tensor} is not a dequantized activation")
        return src[0], scalar_scale(src[1], label), int(zero_point(src[2], label)[0])

    def dq_constant(tensor, label, allow_int32=False):
        """Float value of a constant input: an initializer or the DQ of one.
        Returns (float array, raw quantized array or None, scales, zp, axis)."""
        if tensor in inits:
            return np.asarray(inits[tensor], dtype=np.float64), None, None, None, None
        src = dq_source(tensor)
        if src is None or src[0] not in inits:
            raise ValueError(f"{label}: {tensor} is not a constant")
        q = np.asarray(inits[src[0]])
        scales = np.asarray(inits[src[1]], dtype=np.float64)
        zp = zero_point(src[2], label, allow_int32=allow_int32)
        axis = src[3]
        if scales.size == 1:
            real = (q.astype(np.float64) - zp[0]) * scales.reshape(-1)[0]
        else:
            shape = [1] * q.ndim
            shape[axis % q.ndim] = -1
            real = (q.astype(np.float64) - zp.reshape(shape)) * scales.reshape(shape)
        return real, q, scales, zp, axis

    def quantized_output(tensor, label):
        """(scale, zp, quantized tensor name) of the QuantizeLinear consuming tensor."""
        users = consumers.get(tensor, [])
        qs = [n for n in users if n.op_type == "QuantizeLinear"]
        if len(users) != 1 or len(qs) != 1:
            return None
        q = qs[0]
        return scalar_scale(q.input[1], label), int(zero_point(q.input[2], label)[0]), q.output[0]

    skip_nodes: set[int] = set()

    def is_constant(tensor):
        if tensor in inits:
            return True
        src = dq_source(tensor)
        return src is not None and src[0] in inits

    def bias_add_after(tensor):
        """(Add node, constant operand) when tensor feeds a bias Add, directly
        or through a QuantizeLinear -> DequantizeLinear pair; else (None, None)."""
        hop = tensor
        for _ in range(2):
            users = consumers.get(hop, [])
            if len(users) != 1:
                return None, None
            user = users[0]
            if user.op_type == "Add":
                other = user.input[1] if user.input[0] == hop else user.input[0]
                if is_constant(other):
                    return user, other
                return None, None
            if user.op_type != "QuantizeLinear":
                return None, None
            dq_users = consumers.get(user.output[0], [])
            if len(dq_users) != 1 or dq_users[0].op_type != "DequantizeLinear":
                return None, None
            hop = dq_users[0].output[0]
        return None, None

    def parse_qdq_weight_node(node):
        label = node_label(node)
        x_q, x_scale, x_zp = dq_activation(node.input[0], label)
        _, w_q, w_scales, w_zp, w_axis = dq_constant(node.input[1], label)
        if w_q is None:
            raise ValueError(f"{label}: weights are float, not quantized")
        if w_q.dtype != np.int8:
            raise ValueError(f"{label}: weights must be int8, got {w_q.dtype}")
        check_weight_zero_points(w_zp, label)
        bias = None
        if node.op_type in ("Conv", "Gemm", "ConvTranspose") and len(node.input) > 2 and node.input[2]:
            bias = dq_constant(node.input[2], label, allow_int32=True)[0].reshape(-1)
        a = attrs(node)
        out_tensor = node.output[0]
        if node.op_type == "Conv":
            geometry, out_shape, depthwise = conv_geometry(node, x_q, w_q)
            scales = weight_scales_for(w_scales, w_axis, w_q.shape[0], 0, label)
            weight, kind = conv_weight(w_q, depthwise)
        elif node.op_type == "ConvTranspose":
            geometry, out_shape = conv_transpose_geometry(node, x_q, w_q)
            # Weights [C_in][C_out][KH][KW], per-channel along C_out (axis 1).
            scales = weight_scales_for(w_scales, w_axis, w_q.shape[1], 1, label)
            weight, kind = np.ascontiguousarray(np.transpose(w_q, (1, 2, 3, 0))), "ConvTranspose"
        else:
            if node.op_type == "Gemm":
                if a.get("transA", 0) != 0 or a.get("alpha", 1.0) != 1.0 or a.get("beta", 1.0) != 1.0:
                    raise ValueError(f"{label}: Gemm with transA/alpha/beta other than 0/1/1 is not supported")
                trans_b = a.get("transB", 0)
            else:
                trans_b = 0
            if trans_b:
                w_out_in, out_axis = w_q, 0
            else:
                w_out_in, out_axis = w_q.T, 1
            scales = weight_scales_for(w_scales, w_axis, w_out_in.shape[0], out_axis, label)
            weight = dense_from_out_in(w_out_in, x_q, label)
            if node.op_type == "MatMul":
                # A bias Add after the MatMul (Linear on a 3D input, or a
                # hand-built graph) folds into this layer's bias. ONNX Runtime
                # may quantize the MatMul output before the Add (Q -> DQ ->
                # Add); the folded layer then rounds once where ONNX Runtime
                # rounds twice, so it can differ from it by one more LSB.
                add, other = bias_add_after(out_tensor)
                if add is not None:
                    bias = dq_constant(other, label, allow_int32=True)[0].reshape(-1)
                    out_tensor = add.output[0]
                    skip_nodes.add(id(add))
            geometry = {"NumInputs": weight.shape[1], "NumOutputs": weight.shape[0]}
            out_shape = [shapes.get(x_q, [1])[0], weight.shape[0]]
            kind = "Dense"
        q_out = quantized_output(out_tensor, label)
        if q_out is None:
            raise ValueError(f"{label}: output {out_tensor} is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        shapes[y_name] = out_shape
        layers.append(_finish_weight_layer(kind, label, x_q, x_scale, x_zp, y_name, y_scale, y_zp,
                                           weight, scales, bias, geometry))

    def softmax_geometry(node, x_name, label):
        """The rows a Softmax runs over (and a 4-D map's grid): tinymind's softmax normalizes each
        row of the last axis in its NHWC layout. A 4-D map's channel axis
        (ONNX's axis 1) is that axis, one row per pixel; any other axis of a
        4-D map is refused, as is a rank-3 tensor of more than one row."""
        shape = shapes.get(x_name, [])
        rank = len(shape)
        axis = attrs(node).get("axis", -1)
        if rank and axis < 0:
            axis += rank
        if rank == 4:
            if axis != 1:
                raise ValueError(f"{label}: Softmax over axis {axis} of a 4-D map is not supported; "
                                 "only over its channels (axis 1)")
            geometry = {"Rows": int(shape[0] * shape[2] * shape[3])}
            if int(shape[0]) == 1:
                geometry.update(Height=int(shape[2]), Width=int(shape[3]))
            return geometry
        if rank and axis != rank - 1:
            raise ValueError(f"{label}: Softmax over axis {axis} is not supported; only the last axis")
        rows = int(np.prod(shape[:-1])) if rank else 1
        if rank == 3 and rows != 1:
            raise ValueError(f"{label}: Softmax over a rank-3 tensor of {rows} rows is not supported")
        return {"Rows": rows}

    def parse_qdq_activation(node):
        label = node_label(node)
        x_q, x_scale, x_zp = dq_activation(node.input[0], label)
        geometry = {}
        if node.op_type == "Softmax":
            geometry = softmax_geometry(node, x_q, label)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: {node.op_type} output is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        same_shape(y_name, x_q)
        lut = None
        if node.op_type in ("HardSigmoid", "HardSwish"):
            a = attrs(node)
            alpha = a.get("alpha", 0.2 if node.op_type == "HardSigmoid" else 1.0 / 6.0)
            beta = a.get("beta", 0.5)
            lut = hard_activation_lut(node.op_type, alpha, beta, x_scale, x_zp, y_scale, y_zp)
        elif node.op_type == "LeakyRelu":
            lut = leaky_relu_lut(attrs(node).get("alpha", 0.01), x_scale, x_zp, y_scale, y_zp)
        elif node.op_type == "Elu":
            lut = elu_lut(attrs(node).get("alpha", 1.0), x_scale, x_zp, y_scale, y_zp)
        elif node.op_type == "Gelu":
            approximate = attrs(node).get("approximate", b"none")
            approximate = approximate.decode() if isinstance(approximate, bytes) else str(approximate)
            if approximate not in ("none", "tanh"):
                raise ValueError(f"{label}: Gelu approximate={approximate!r} is not supported")
            lut = gelu_lut(x_scale, x_zp, y_scale, y_zp, approximate == "tanh")
        layers.append(OnnxQuantizedLayer(op_type=node.op_type, name=label, input_name=x_q,
                                         input_scale=x_scale, input_zp=x_zp, output_name=y_name,
                                         output_scale=y_scale, output_zp=y_zp, lut=lut, geometry=geometry))

    # ---------------------------------------------------------- QOperator
    def qop_activation_params(node, s_idx, z_idx, label):
        return scalar_scale(node.input[s_idx], label), int(zero_point(node.input[z_idx], label)[0])

    def parse_qop_weight_node(node):
        label = node_label(node)
        if node.op_type == "QLinearConv":
            x, xs, xz, w, ws, wz, ys, yz = node.input[:8]
            b = node.input[8] if len(node.input) > 8 and node.input[8] else None
        elif node.op_type == "QGemm":
            x, xs, xz, w, ws, wz = node.input[:6]
            b = node.input[6] if len(node.input) > 6 and node.input[6] else None
            if len(node.input) < 9 or not node.input[7]:
                raise ValueError(f"{label}: QGemm with a float output is not supported")
            ys, yz = node.input[7], node.input[8]
        else:  # QLinearMatMul
            x, xs, xz, w, ws, wz, ys, yz = node.input[:8]
            b = None
        if w not in inits:
            raise ValueError(f"{label}: weight input {w} is not a constant")
        x_scale = scalar_scale(xs, label)
        x_zp = int(zero_point(xz, label)[0])
        w_q = np.asarray(inits[w])
        if w_q.dtype != np.int8:
            raise ValueError(f"{label}: weights must be int8, got {w_q.dtype}")
        check_weight_zero_points(zero_point(wz, label), label)
        w_scales = np.asarray(inits[ws], dtype=np.float64).reshape(-1)
        y_scale = scalar_scale(ys, label)
        y_zp = int(zero_point(yz, label)[0])
        y_name = node.output[0]
        a = attrs(node)
        if node.op_type == "QLinearConv":
            geometry, out_shape, depthwise = conv_geometry(node, x, w_q)
            scales = weight_scales_for(w_scales, 0, w_q.shape[0], 0, label)
            bias = None
            if b is not None:
                bq = np.asarray(inits[b], dtype=np.float64).reshape(-1)
                bias = bq * x_scale * np.asarray(scales if len(scales) > 1 else scales * len(bq))
            weight, kind = conv_weight(w_q, depthwise)
        else:
            if node.op_type == "QGemm":
                if a.get("transA", 0) != 0 or a.get("alpha", 1.0) != 1.0:
                    raise ValueError(f"{label}: QGemm with transA/alpha other than 0/1 is not supported")
                trans_b = a.get("transB", 0)
            else:
                trans_b = 0
            if trans_b:
                w_out_in, out_axis = w_q, 0
            else:
                w_out_in, out_axis = w_q.T, 1
            n_out = w_out_in.shape[0]
            # QOperator weight scales carry no axis attribute; per-channel
            # scales always run along the output channels.
            scales = weight_scales_for(w_scales, out_axis, n_out, out_axis, label)
            weight = dense_from_out_in(w_out_in, x, label)
            channel_scales = np.asarray(scales if len(scales) > 1 else scales * n_out)
            bias = None
            if b is not None:
                bias = np.asarray(inits[b], dtype=np.float64).reshape(-1) * x_scale * channel_scales
            if node.op_type == "QLinearMatMul":
                users = consumers.get(y_name, [])
                if len(users) == 1 and users[0].op_type == "QLinearAdd":
                    add = users[0]
                    # QLinearAdd(A, As, Az, B, Bs, Bz, Cs, Cz)
                    if add.input[0] == y_name:
                        c_q, c_s, c_z = add.input[3], add.input[4], add.input[5]
                    else:
                        c_q, c_s, c_z = add.input[0], add.input[1], add.input[2]
                    if c_q not in inits:
                        raise ValueError(f"{label}: QLinearAdd after QLinearMatMul is not a constant bias")
                    bias = ((np.asarray(inits[c_q], dtype=np.float64).reshape(-1)
                             - zero_point(c_z, label)[0]) * scalar_scale(c_s, label))
                    y_scale = scalar_scale(add.input[6], label)
                    y_zp = int(zero_point(add.input[7], label)[0])
                    y_name = add.output[0]
            geometry = {"NumInputs": weight.shape[1], "NumOutputs": weight.shape[0]}
            out_shape = [shapes.get(x, [1])[0], weight.shape[0]]
            kind = "Dense"
        shapes[y_name] = out_shape
        layers.append(_finish_weight_layer(kind, label, x, x_scale, x_zp, y_name, y_scale, y_zp,
                                           weight, scales, bias, geometry))
        return y_name

    # ------------------------------------------- pooling, Add, QLinearSoftmax
    def int8_grid(tensor, label):
        """(scale, zp) of an int8 tensor a QOperator graph hands on as is:
        written by a layer recorded above or by a QuantizeLinear, possibly
        through Flatten / Reshape / Identity."""
        t = tensor
        while True:
            for layer in reversed(layers):
                if layer.output_name == t:
                    return layer.output_scale, layer.output_zp
            node = producer.get(t)
            if node is None:
                break
            if node.op_type == "QuantizeLinear":
                zp = node.input[2] if len(node.input) > 2 else ""
                return scalar_scale(node.input[1], label), int(zero_point(zp, label)[0])
            if node.op_type not in ("Identity", "Flatten", "Reshape"):
                break
            t = node.input[0]
        raise ValueError(f"{label}: the quantization of {tensor} is unknown")

    def parse_maxpool(node):
        label = node_label(node)
        if dq_source(node.input[0]) is not None:  # QDQ: DQ -> MaxPool -> Q
            x, x_scale, x_zp = dq_activation(node.input[0], label)
            q_out = quantized_output(node.output[0], label)
            if q_out is None:
                raise ValueError(f"{label}: MaxPool output is not quantized by a single QuantizeLinear")
            y_scale, y_zp, y_name = q_out
        else:  # QOperator: MaxPool on the int8 tensor itself
            x = node.input[0]
            x_scale, x_zp = int8_grid(x, label)
            y_scale, y_zp, y_name = x_scale, x_zp, node.output[0]
        if np.float32(x_scale) != np.float32(y_scale) or x_zp != y_zp:
            raise ValueError(f"{label}: MaxPool that changes the grid is not supported")
        geometry, out_shape = pool_geometry(node, x)
        del geometry["NumFilters"]
        if not any(geometry[k] for k in ("PadTop", "PadLeft", "PadBottom", "PadRight")):
            # Only a padded pool records its pads, so an unpadded model's
            # weights.hpp is what it was before padded pools were imported.
            for k in ("PadTop", "PadLeft", "PadBottom", "PadRight"):
                del geometry[k]
        shapes[y_name] = out_shape
        layers.append(OnnxQuantizedLayer(op_type="MaxPool", name=label, input_name=x,
                                         input_scale=x_scale, input_zp=x_zp, output_name=y_name,
                                         output_scale=y_scale, output_zp=y_zp, geometry=geometry))

    def parse_avgpool(node):
        label = node_label(node)
        global_pool = node.op_type in ("GlobalAveragePool", "QLinearGlobalAveragePool", "ReduceMean")
        keepdims = True
        if node.op_type == "ReduceMean":
            # PyTorch's x.mean((2, 3)): a global average pool.
            axes, keepdims = reduce_axes(node, label)
            shape = shapes.get(node.input[0]) or []
            if len(shape) != 4 or sorted(int(k) % 4 for k in axes) != [2, 3]:
                raise ValueError(f"{label}: ReduceMean over axes {sorted(axes)} of {shape} is not supported; only over "
                                 "the H and W of a [1, C, H, W] map")
        if node.op_type.startswith("QLinear"):  # (X, Xs, Xz, Ys, Yz)
            x = node.input[0]
            x_scale, x_zp = qop_activation_params(node, 1, 2, label)
            y_scale, y_zp = qop_activation_params(node, 3, 4, label)
            y_name = node.output[0]
        else:
            x, x_scale, x_zp = dq_activation(node.input[0], label)
            q_out = quantized_output(node.output[0], label)
            if q_out is None:
                raise ValueError(f"{label}: {node.op_type} output is not quantized by a single QuantizeLinear")
            y_scale, y_zp, y_name = q_out
        geometry, out_shape = pool_geometry(node, x, global_pool)
        if not keepdims:
            out_shape = out_shape[:2]
        c, kh, kw = geometry["InputChannels"], geometry["KernelHeight"], geometry["KernelWidth"]
        shapes[y_name] = out_shape
        padded = any(geometry[k] for k in ("PadTop", "PadLeft", "PadBottom", "PadRight"))
        if attrs(node).get("ceil_mode", 0) and attrs(node).get("count_include_pad", 0):
            # ONNX Runtime divides a window that runs past the padded input by
            # its clipped size; the depthwise form divides every window by the
            # whole kernel.
            raise ValueError(f"{label}: ceil_mode average pooling with count_include_pad=1 is not supported")
        if padded and not attrs(node).get("count_include_pad", 0):
            # Each window averages its input taps only (count_include_pad =
            # 0, ONNX's default), so a border window has its own divisor:
            # QAvgPool2D's padded form, which needs the grid unchanged.
            if np.float32(x_scale) != np.float32(y_scale) or x_zp != y_zp:
                raise ValueError(f"{label}: a padded AveragePool with count_include_pad=0 that changes the "
                                 "grid is not supported")
            del geometry["NumFilters"]
            layers.append(OnnxQuantizedLayer(op_type="AvgPool2D", name=label, input_name=x,
                                             input_scale=x_scale, input_zp=x_zp, output_name=y_name,
                                             output_scale=y_scale, output_zp=y_zp, geometry=geometry))
            return
        # count_include_pad = 1: padding counts as zero (the zero point), as
        # the depthwise layer pads.
        # The window sum of (x - x_zp) * weight, rescaled by
        # x_scale / (weight * area * y_scale): the average, in the output's
        # grid.
        try:
            weight = avg_pool_weight(kh * kw)
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from None
        layers.append(_finish_weight_layer("AveragePool", label, x, x_scale, x_zp, y_name, y_scale, y_zp,
                                           np.full((c, kh, kw), weight, dtype=np.int8),
                                           [1.0 / (weight * kh * kw)], None, geometry))

    def binary_record(kind, label, a, a_scale, a_zp, b, b_scale, b_zp, b_const, y_name, y_scale, y_zp):
        """An Add or Mul of activation a and b (an activation, or b_const:
        the int8 values of a constant), b possibly broadcast: a scalar, or a
        [1, C, 1, 1] vector over a [1, C, H, W] map (a squeeze-excite gate)."""
        sa = shapes.get(a)
        sb = list(b_const.shape) if b_const is not None else shapes.get(b)
        if sa is None or sb is None:
            raise ValueError(f"{label}: {kind} operand shapes are unknown ({a}: {sa}, {b}: {sb})")
        na, nb = int(np.prod(sa)), int(np.prod(sb))
        if nb > na and b_const is None:
            a, a_scale, a_zp, b, b_scale, b_zp = b, b_scale, b_zp, a, a_scale, a_zp
            sa, sb, na, nb = sb, sa, nb, na
        if nb > na:
            raise ValueError(f"{label}: a {kind} whose constant operand is the larger is not supported")
        b_values = None
        if b_const is not None:
            b_values = np.asarray(b_const).astype(np.int64)
        if nb == na:
            if list(sa) != list(sb):
                raise ValueError(f"{label}: {kind} of shapes {sa} and {sb} is not supported")
            if b_values is not None:
                b_values = nhwc_constant(b_values, a, na)
            else:
                same_order(label, kind, a, b)
        elif nb != 1:
            channel_vector = (len(sa) == 4 and len(sb) in (3, 4) and int(sa[1]) == nb
                              and [int(d) for d in sb[-2:]] == [1, 1])
            if not channel_vector:
                raise ValueError(f"{label}: {kind} broadcasting {sb} over {sa} is supported for a scalar or a "
                                 "[1, C, 1, 1] channel vector only")
        same_shape(y_name, a)
        extra = {}
        if kind == "Mul":
            m, sh = quantize_multiplier(a_scale * b_scale / y_scale)
            extra = {"multipliers": [m], "shifts": [sh]}
        plain = kind == "Add" and nb == na and b_const is None
        layers.append(OnnxQuantizedLayer(
            op_type=kind, name=label, input_name=a, input_scale=a_scale, input_zp=a_zp, output_name=y_name,
            output_scale=y_scale, output_zp=y_zp, input_b_name=b if b_const is None else "",
            input_b_scale=b_scale, input_b_zp=b_zp,
            weight=None if b_values is None else np.clip(b_values, -128, 127).astype(np.int8).reshape(-1),
            # A plain element-wise Add keeps no geometry, as before broadcasts
            # were imported (its weights.hpp is unchanged).
            geometry={} if plain else {"Size": na, "BroadcastSize": nb}, **extra))

    def mul_record(label, a, a_scale, a_zp, b, b_scale, b_zp, b_const, y_name, y_scale, y_zp):
        binary_record("Mul", label, a, a_scale, a_zp, b, b_scale, b_zp, b_const, y_name, y_scale, y_zp)

    def parse_qdq_mul(node, kind="Mul"):
        label = node_label(node)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: {kind} output is not quantized by a single QuantizeLinear")
        operands = []
        for t in node.input[:2]:
            if is_constant(t):
                real, q, scales, zp, _ = dq_constant(t, label)
                if q is None or np.asarray(scales).size != 1 or np.asarray(q).dtype != np.int8:
                    raise ValueError(f"{label}: a {kind} constant must be a per-tensor int8 DequantizeLinear")
                operands.append((None, float(np.asarray(scales).reshape(-1)[0]), int(zp[0]), q))
            else:
                x, xs, xz = dq_activation(t, label)
                operands.append((x, xs, xz, None))
        if operands[0][3] is not None:
            operands.reverse()
        (a, sa, za, qa), (b, sb, zb, qb) = operands
        if qa is not None:
            raise ValueError(f"{label}: a {kind} of two constants is not supported")
        binary_record(kind, label, a, sa, za, b, sb, zb, qb, q_out[2], q_out[0], q_out[1])

    def parse_qop_mul(node, kind="Mul"):
        label = node_label(node)
        a, b = node.input[0], node.input[3]  # (A, As, Az, B, Bs, Bz, Cs, Cz)
        a_scale, a_zp = qop_activation_params(node, 1, 2, label)
        b_scale, b_zp = qop_activation_params(node, 4, 5, label)
        y_scale, y_zp = qop_activation_params(node, 6, 7, label)
        if a in inits:
            a, b = b, a
            a_scale, a_zp, b_scale, b_zp = b_scale, b_zp, a_scale, a_zp
        if a in inits:
            raise ValueError(f"{label}: a QLinear{kind} of two constants is not supported")
        b_const = np.asarray(inits[b]) if b in inits else None
        if b_const is not None and b_const.dtype != np.int8:
            raise ValueError(f"{label}: a QLinear{kind} constant must be int8")
        binary_record(kind, label, a, a_scale, a_zp, b, b_scale, b_zp, b_const, node.output[0], y_scale, y_zp)

    def concat_record(label, node, ins, y_name, y_scale, y_zp):
        """ins: (tensor, scale, zero point) per input, concatenated along the
        channel axis of NCHW maps."""
        axis = attrs(node).get("axis", 1)
        shape0 = shapes.get(ins[0][0])
        if shape0 is None or len(shape0) != 4:
            raise ValueError(f"{label}: Concat is supported over 4D NCHW maps only")
        if axis % 4 != 1:
            raise ValueError(f"{label}: Concat along axis {axis} is not supported; only the channel axis (1)")
        channels = []
        for t, _, _ in ins:
            st = shapes.get(t)
            if t in inits or is_constant(t):
                raise ValueError(f"{label}: a constant Concat operand is not supported")
            if st is None or len(st) != 4 or st[0] != shape0[0] or st[2:] != shape0[2:]:
                raise ValueError(f"{label}: Concat input {t} has shape {st}, unlike {shape0} but for channels")
            channels.append(int(st[1]))
        shapes[y_name] = [shape0[0], sum(channels), shape0[2], shape0[3]]
        layers.append(OnnxQuantizedLayer(
            op_type="Concat", name=label, input_name=ins[0][0], input_scale=ins[0][1], input_zp=ins[0][2],
            output_name=y_name, output_scale=y_scale, output_zp=y_zp, inputs=list(ins),
            geometry={"Pixels": int(shape0[2] * shape0[3]), "InputChannels": channels,
                      "OutputChannels": sum(channels), "InputScales": [float(v[1]) for v in ins],
                      "InputZeroPoints": [int(v[2]) for v in ins]}))

    def parse_qdq_concat(node):
        label = node_label(node)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: Concat output is not quantized by a single QuantizeLinear")
        ins = [dq_activation(t, label) for t in node.input]
        concat_record(label, node, ins, q_out[2], q_out[0], q_out[1])

    def parse_qop_concat(node):
        label = node_label(node)  # (Ys, Yz, X1, X1s, X1z, X2, ...)
        y_scale, y_zp = qop_activation_params(node, 0, 1, label)
        if (len(node.input) - 2) % 3 != 0:
            raise ValueError(f"{label}: QLinearConcat inputs are not (X, scale, zero point) triples")
        ins = []
        for k in range(2, len(node.input), 3):
            xs, xz = qop_activation_params(node, k + 1, k + 2, label)
            ins.append((node.input[k], xs, xz))
        concat_record(label, node, ins, node.output[0], y_scale, y_zp)

    def parse_qop_softmax(node):
        label = node_label(node)  # (X, Xs, Xz, Ys, Yz)
        geometry = softmax_geometry(node, node.input[0], label)
        xs, xz = qop_activation_params(node, 1, 2, label)
        ys, yz = qop_activation_params(node, 3, 4, label)
        same_shape(node.output[0], node.input[0])
        layers.append(OnnxQuantizedLayer(op_type="Softmax", name=label, input_name=node.input[0],
                                         input_scale=xs, input_zp=xz, output_name=node.output[0],
                                         output_scale=ys, output_zp=yz, geometry=geometry))

    # -------------------------------------- float ops between DQ and Q
    # ONNX Runtime leaves Sub, Max, Min and PRelu in float in both formats:
    # DequantizeLinear -> op -> QuantizeLinear, every step in float32.
    def float_operands(node, label):
        """The two operands of a float binary op: (tensor, scale, zp, None)
        for a dequantized activation, (None, None, None, float32 values) for
        a constant (an initializer, or the DequantizeLinear of one, evaluated
        in float32 as ONNX Runtime does)."""
        if len(node.input) != 2:
            raise ValueError(f"{label}: a {node.op_type} of {len(node.input)} inputs is not supported (two)")
        out = []
        for t in node.input:
            if is_constant(t):
                if t in inits:
                    k = np.asarray(inits[t], dtype=np.float32)
                else:
                    _, q, scales, zp, axis = dq_constant(t, label)
                    if np.asarray(scales).size != 1:
                        raise ValueError(f"{label}: a per-axis quantized {node.op_type} constant is not supported")
                    k = ((np.asarray(q).astype(np.float32) - np.float32(zp.reshape(-1)[0]))
                         * np.float32(np.asarray(scales).reshape(-1)[0]))
                out.append((None, None, None, k))
            else:
                out.append(dq_activation(t, label) + (None,))
        if out[0][3] is not None and out[1][3] is not None:
            raise ValueError(f"{label}: a {node.op_type} of two constants is not supported")
        return out

    def broadcast_layout(label, kind, sa, sb, a, b=None):
        """(len(a), len(b)) for an element-wise op whose operand b is the
        same shape as a, a scalar, or a channel vector ([1, C, 1, 1] or
        [C, 1, 1]) over an NCHW map; tinymind pairs a[i] with b[i % len(b)]
        over NHWC, which is a channel vector's broadcast. b is the operand's
        tensor, or None for a constant."""
        na, nb = int(np.prod(sa)), int(np.prod(sb))
        if nb == na:
            if [d for d in sa if d != 1] != [d for d in sb if d != 1]:
                raise ValueError(f"{label}: {kind} of shapes {sa} and {sb} is not supported")
            if b is not None:
                same_order(label, kind, a, b)
        elif nb != 1:
            channel_vector = (len(sa) == 4 and int(sa[1]) == nb and len(sb) in (3, 4)
                              and [int(d) for d in sb[-2:]] == [1, 1])
            if not channel_vector:
                raise ValueError(f"{label}: {kind} broadcasting {sb} over {sa} is supported for a scalar or a "
                                 "[1, C, 1, 1] channel vector only")
        return na, nb

    def nhwc_constant(values, a, na):
        """A constant operand's values in the order in which tinymind holds
        activation a, of na values: one value for each of a map's, flattened
        or not, moved from C, H, W to H, W, C order; a scalar or channel
        vector as is."""
        v = np.asarray(values).reshape(-1)
        c = channels_last(a)
        if v.size == na and c is not None:
            v = v.reshape(shapes[a][0], c, -1).transpose(0, 2, 1).reshape(-1)
        return v

    lookup_count = [0]

    def lookup_record(label, src, s_in, z_in, y_scale, y_zp, lut, what):
        """A 256-entry table layer from src's grid; returns the tensor it
        writes, named after the op it serves."""
        lookup_count[0] += 1
        name = f"{label}_{what}"
        out = f"{label}::{what}{lookup_count[0]}"
        same_shape(out, src)
        layers.append(OnnxQuantizedLayer(op_type="Lookup", name=name, input_name=src, input_scale=s_in,
                                         input_zp=z_in, output_name=out, output_scale=y_scale,
                                         output_zp=y_zp, lut=lut,
                                         geometry={"Size": int(np.prod(shapes[src]))} if src in shapes else {}))
        return out

    def parse_float_minmax(node):
        """Max / Min onto the output's grid: QuantizeLinear never reorders
        two values, so Q(max(x, y)) = max(Q(x), Q(y)); each activation
        operand on another grid passes through a table to the output grid
        first, a constant is quantized onto it, and the comparison runs on
        one grid, which is ONNX Runtime's result for every input."""
        label = node_label(node)
        kind = "Maximum" if node.op_type == "Max" else "Minimum"
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: {node.op_type} output is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        ops_ = float_operands(node, label)
        if ops_[0][3] is not None or (ops_[1][3] is None and int(np.prod(shapes.get(ops_[0][0], [1])))
                                      < int(np.prod(shapes.get(ops_[1][0], [1])))):
            ops_.reverse()   # commutative: the activation, or the larger one, first
        (a, sa_, za, _), (b, sb_, zb, k) = ops_
        shape_a = shapes.get(a)
        shape_b = list(k.shape) if k is not None else shapes.get(b)
        if shape_a is None or shape_b is None:
            raise ValueError(f"{label}: {node.op_type} operand shapes are unknown")
        na, nb = broadcast_layout(label, node.op_type, shape_a, shape_b, a, b)
        if np.float32(sa_) != np.float32(y_scale) or za != y_zp:
            a = lookup_record(label, a, sa_, za, y_scale, y_zp, requantize_lut(sa_, za, y_scale, y_zp), "a")
        weight = None
        if k is not None:
            weight = np.clip(np.rint(nhwc_constant(k, a, na) / np.float32(y_scale)) + y_zp,
                             -128, 127).astype(np.int8)
        elif np.float32(sb_) != np.float32(y_scale) or zb != y_zp:
            b = lookup_record(label, b, sb_, zb, y_scale, y_zp, requantize_lut(sb_, zb, y_scale, y_zp), "b")
        same_shape(y_name, a)
        layers.append(OnnxQuantizedLayer(
            op_type=kind, name=label, input_name=a, input_scale=y_scale, input_zp=y_zp, output_name=y_name,
            output_scale=y_scale, output_zp=y_zp, input_b_name="" if k is not None else b,
            input_b_scale=y_scale, input_b_zp=y_zp, weight=weight, geometry={"Size": na, "BroadcastSize": nb}))

    def parse_float_sub(node):
        """Sub of two activations, or of an activation and a constant. A
        scalar constant is a table of ONNX Runtime's float result, exact;
        otherwise QSubBroadcast, TFLite's integer SUB, within one step of
        ONNX Runtime's float arithmetic, with a constant operand quantized
        symmetrically to int8 at its own scale."""
        label = node_label(node)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: Sub output is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        ops_ = float_operands(node, label)
        reversed_ = False
        if ops_[0][3] is not None or (ops_[1][3] is None and int(np.prod(shapes.get(ops_[0][0], [1])))
                                      < int(np.prod(shapes.get(ops_[1][0], [1])))):
            ops_.reverse()
            reversed_ = True    # the result is b - a
        (a, sa_, za, _), (b, sb_, zb, k) = ops_
        shape_a = shapes.get(a)
        shape_b = list(k.shape) if k is not None else shapes.get(b)
        if shape_a is None or shape_b is None:
            raise ValueError(f"{label}: Sub operand shapes are unknown")
        na, nb = broadcast_layout(label, "Sub", shape_a, shape_b, a, b)
        same_shape(y_name, a)
        if k is not None and k.size == 1:
            kv = np.float32(k.reshape(-1)[0])
            x = (np.arange(-128, 128, dtype=np.float32) - np.float32(za)) * np.float32(sa_)
            r = (kv - x) if reversed_ else (x - kv)
            lut = [int(v) for v in np.clip(np.rint(r / np.float32(y_scale)) + y_zp, -128, 127)]
            layers.append(OnnxQuantizedLayer(op_type="Lookup", name=label, input_name=a, input_scale=sa_,
                                             input_zp=za, output_name=y_name, output_scale=y_scale,
                                             output_zp=y_zp, lut=lut, geometry={"Size": na}))
            return
        weight, b_scale, b_zp = None, sb_, zb
        if k is not None:
            kv = nhwc_constant(k, a, na).astype(np.float64)
            peak = float(np.max(np.abs(kv)))
            b_scale, b_zp = (peak / 127.0 if peak > 0 else 1.0), 0
            weight = np.clip(np.rint(kv / b_scale), -127, 127).astype(np.int8)
        geometry = {"Size": na, "BroadcastSize": nb}
        if reversed_:
            geometry["Reversed"] = True
        layers.append(OnnxQuantizedLayer(
            op_type="Sub", name=label, input_name=a, input_scale=sa_, input_zp=za, output_name=y_name,
            output_scale=y_scale, output_zp=y_zp, input_b_name="" if k is not None else b,
            input_b_scale=b_scale, input_b_zp=b_zp, weight=weight, geometry=geometry))

    def parse_float_prelu(node):
        """PRelu with a constant slope (a scalar or one per channel):
        QPRelu, TFLite's integer PRELU, with the slope quantized
        symmetrically to int8, within one step of ONNX Runtime's float
        arithmetic."""
        label = node_label(node)
        q_out = quantized_output(node.output[0], label)
        if q_out is None:
            raise ValueError(f"{label}: PRelu output is not quantized by a single QuantizeLinear")
        y_scale, y_zp, y_name = q_out
        x, xs, xz = dq_activation(node.input[0], label)
        if not is_constant(node.input[1]):
            raise ValueError(f"{label}: a PRelu slope that is not a constant is not supported")
        (_, _, _, _), (_, _, _, slope) = float_operands(node, label)
        shape_x = shapes.get(x)
        if shape_x is None:
            raise ValueError(f"{label}: PRelu input shape is unknown")
        n, nb = broadcast_layout(label, "PRelu", shape_x, list(slope.shape), x)
        sv = nhwc_constant(slope, x, n).astype(np.float64)
        peak = float(np.max(np.abs(sv)))
        s_al = peak / 127.0 if peak > 0 else 1.0
        alpha = np.clip(np.rint(sv / s_al), -127, 127).astype(np.int8)
        m1, sh1 = quantize_multiplier(xs / y_scale)
        m2, sh2 = quantize_multiplier(xs * s_al / y_scale)
        same_shape(y_name, x)
        layers.append(OnnxQuantizedLayer(
            op_type="PRelu", name=label, input_name=x, input_scale=xs, input_zp=xz, output_name=y_name,
            output_scale=y_scale, output_zp=y_zp, input_b_name="", input_b_scale=s_al, input_b_zp=0,
            weight=alpha, multipliers=[m1, m2], shifts=[sh1, sh2], geometry={"Size": n, "BroadcastSize": nb}))

    def parse_qop_leaky_relu(node):
        label = node_label(node)  # (X, Xs, Xz, Ys, Yz)
        xs, xz = qop_activation_params(node, 1, 2, label)
        ys, yz = qop_activation_params(node, 3, 4, label)
        same_shape(node.output[0], node.input[0])
        layers.append(OnnxQuantizedLayer(
            op_type="LeakyRelu", name=label, input_name=node.input[0], input_scale=xs, input_zp=xz,
            output_name=node.output[0], output_scale=ys, output_zp=yz,
            lut=leaky_relu_lut(attrs(node).get("alpha", 0.01), xs, xz, ys, yz)))

    # ------------------------------------------- layout ops (Pad, Resize, ...)
    # They move values without changing them. In QDQ form ONNX Runtime puts
    # them between a DequantizeLinear and a QuantizeLinear, usually of the
    # same grid; in QOperator form it runs Pad, Resize, Split and Transpose
    # on the int8 tensor itself and leaves Slice in float, quantized onto a
    # grid of its own.
    # A float tensor that is an int8 tensor's values moved by layout ops
    # in float (DequantizeLinear -> Slice -> Transpose -> QuantizeLinear):
    # float_moved[t] = (the int8 tensor a record writes, scale, zp).
    float_moved: dict[str, tuple] = {}
    LAYOUT_OPS = ("Pad", "Resize", "Split", "Slice", "Transpose", "ReduceMax")

    def quantized_after_moves(tensor, label):
        """quantized_output, through a float Flatten, Reshape or Identity
        (a ReduceMax flattened for a Gemm): those move nothing, and the
        parser follows them on both sides."""
        t = tensor
        while True:
            users = consumers.get(t, [])
            if len(users) == 1 and users[0].op_type in ("Flatten", "Reshape", "Identity"):
                t = users[0].output[0]
                continue
            return quantized_output(t, label)

    def in_float(node):
        return dq_source(node.input[0]) is not None or node.input[0] in float_moved

    def grid_preserving_io(node, label, what):
        """(input tensor, scale, zp, [(output tensor, raw output, scale, zp)
        per output]); raw is the op's own output name, and the output tensor
        is None for an output nothing reads. An output that only another
        layout op reads, in float, stays on the input's grid."""
        if in_float(node):
            if node.input[0] in float_moved:
                x, xs, xz = float_moved[node.input[0]]
            else:
                x, xs, xz = dq_activation(node.input[0], label)
            outs = []
            for o in node.output:
                users = consumers.get(o, [])
                if not users:
                    outs.append((None, o, xs, xz))
                    continue
                if len(users) == 1 and users[0].op_type in LAYOUT_OPS:
                    float_moved[o] = (f"{o}::int8", xs, xz)
                    outs.append((f"{o}::int8", o, xs, xz))
                    continue
                q = quantized_after_moves(o, label)
                if q is None:
                    raise ValueError(f"{label}: {what} output {o} is not quantized by a single QuantizeLinear")
                outs.append((q[2], o, q[0], q[1]))
        else:
            x = node.input[0]
            xs, xz = int8_grid(x, label)
            outs = [(o if consumers.get(o) else None, o, xs, xz) for o in node.output]
        return x, xs, xz, outs

    def append_moved(layer, y, ys, yz, shape):
        """Append a layer that moves int8 values in its input's grid, writing
        y. When y's QuantizeLinear puts it on another grid (ONNX Runtime ran
        the op in float), the layer writes an intermediate tensor and a
        Lookup table requantizes it: QuantizeLinear(DequantizeLinear(v)) of
        each moved value, which is ONNX Runtime's result exactly."""
        if np.float32(ys) == np.float32(layer.input_scale) and yz == layer.input_zp:
            layer.output_name = y
            layers.append(layer)
            return
        mid = f"{y}::input_grid"
        shapes[mid] = list(shape)
        layer.output_name = mid
        layers.append(layer)
        layers.append(OnnxQuantizedLayer(
            op_type="Lookup", name=f"{layer.name}_requantize", input_name=mid, input_scale=layer.input_scale,
            input_zp=layer.input_zp, output_name=y, output_scale=ys, output_zp=yz,
            lut=requantize_lut(layer.input_scale, layer.input_zp, ys, yz), geometry={"Size": int(np.prod(shape))}))

    def memory_layout(tensor, label, what):
        """(dimensions in tinymind's memory order, ONNX axis -> memory axis)
        of a tensor: a 4-D NCHW map is held as NHWC; a lower rank as is,
        unless it is a flattened [C, H, W] map, which tinymind holds in H, W,
        C order and ONNX indexes in C, H, W order."""
        shape = shapes.get(tensor)
        if shape is None:
            raise ValueError(f"{label}: the shape of the {what} input is unknown")
        chw = flat_chw.get(tensor)
        if chw is not None and chw[0] != 1 and chw[1] * chw[2] != 1:
            raise ValueError(f"{label}: a {what} of a flattened [C, H, W] map, which tinymind holds in "
                             "H, W, C order, is not supported")
        if len(shape) == 4:
            return [shape[0], shape[2], shape[3], shape[1]], {0: 0, 1: 3, 2: 1, 3: 2}
        if 1 <= len(shape) <= 3:
            return list(shape), {d: d for d in range(len(shape))}
        raise ValueError(f"{label}: a {what} of a rank-{len(shape)} tensor is not supported")

    def const_ints(tensor, label, what):
        if tensor not in inits:
            raise ValueError(f"{label}: the {what} is not a constant")
        return [int(v) for v in np.asarray(inits[tensor]).reshape(-1)]

    def set_shape(names, shape):
        for n in names:
            if n is not None:
                shapes[n] = list(shape)

    def parse_pad(node):
        label = node_label(node)
        a = attrs(node)
        mode = a.get("mode", b"constant")
        mode = mode.decode() if isinstance(mode, bytes) else str(mode)
        if mode != "constant":
            raise ValueError(f"{label}: Pad mode={mode} is not supported (constant only)")
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "Pad")
        shape = shapes.get(node.input[0])
        mem, axis_of = memory_layout(node.input[0], label, "Pad")
        rank = len(shape)
        pads = const_ints(node.input[1], label, "pads") if len(node.input) > 1 and node.input[1] \
            else list(a.get("pads", []))
        axes = list(range(rank))
        if len(node.input) > 3 and node.input[3]:
            axes = [v % rank for v in const_ints(node.input[3], label, "axes")]
        if len(pads) != 2 * len(axes):
            raise ValueError(f"{label}: {len(pads)} pads for {len(axes)} axes")
        if any(v < 0 for v in pads):
            raise ValueError(f"{label}: negative pads (a crop) are not supported")
        before, after = [0] * rank, [0] * rank
        for i, ax in enumerate(axes):
            before[ax], after[ax] = pads[i], pads[i + len(axes)]
        mb, me = [0] * rank, [0] * rank
        for d in range(rank):
            mb[axis_of[d]], me[axis_of[d]] = before[d], after[d]
        pad4 = 4 - rank
        mem4, mb4, me4 = [1] * pad4 + mem, [0] * pad4 + mb, [0] * pad4 + me
        if mem4[0] != 1 or mb4[0] or me4[0]:
            raise ValueError(f"{label}: padding the batch axis, or a batch of more than one, is not supported")
        cv = node.input[2] if len(node.input) > 2 and node.input[2] else ""
        if in_float(node):
            # A float pad value, quantized by the QuantizeLinear after the Pad.
            value = 0.0
            if cv:
                if not is_constant(cv):
                    raise ValueError(f"{label}: the pad value is not a constant")
                value = float(np.asarray(dq_constant(cv, label)[0], dtype=np.float32).reshape(-1)[0])
            pad_value = int(np.clip(np.rint(np.float32(value) / np.float32(xs)) + xz, -128, 127))
            if value != 0.0 and (np.float32(ys) != np.float32(xs) or yz != xz or raw in float_moved):
                # Padded in the input's grid then requantized, the value
                # would round twice; 0 is exact on every grid.
                raise ValueError(f"{label}: a Pad with value {value} that is not quantized onto the input's "
                                 "grid is not supported")
        else:
            # Padding the int8 tensor itself: the value is int8 (0 without one).
            pad_value = 0
            if cv:
                v = np.asarray(inits.get(cv, np.zeros(2)))
                if v.dtype != np.int8 or v.size != 1:
                    raise ValueError(f"{label}: the pad value is not an int8 scalar constant")
                pad_value = int(v.reshape(-1)[0])
        h, w, c = mem4[1:]
        geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                    "PadTop": mb4[1], "PadBottom": me4[1], "PadLeft": mb4[2], "PadRight": me4[2],
                    "PadChannelFront": mb4[3], "PadChannelBack": me4[3], "PadValue": pad_value}
        out_shape = [shape[d] + before[d] + after[d] for d in range(rank)]
        set_shape((raw, y), out_shape)
        append_moved(OnnxQuantizedLayer(op_type="Pad", name=label, input_name=x, input_scale=xs, input_zp=xz,
                                        output_scale=xs, output_zp=xz, geometry=geometry),
                     y or raw, ys, yz, out_shape)

    def parse_resize(node):
        label = node_label(node)
        a = attrs(node)

        def text(key, default):
            v = a.get(key, default)
            return v.decode() if isinstance(v, bytes) else str(v)
        mode = text("mode", "nearest")
        transform = text("coordinate_transformation_mode", "half_pixel")
        nearest_mode = text("nearest_mode", "round_prefer_floor")
        if mode not in ("nearest", "linear"):
            raise ValueError(f"{label}: Resize mode={mode} is not supported (nearest and linear)")
        if a.get("antialias", 0) or a.get("exclude_outside", 0) or "axes" in a:
            raise ValueError(f"{label}: Resize with antialias, exclude_outside or axes is not supported")
        if text("keep_aspect_ratio_policy", "stretch") != "stretch":
            raise ValueError(f"{label}: keep_aspect_ratio_policy other than stretch is not supported")
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "Resize")
        shape = shapes.get(node.input[0])
        if shape is None or len(shape) != 4 or shape[0] != 1:
            raise ValueError(f"{label}: resizing {shape} is not supported; only the H and W of a [1, C, H, W] map")
        scales_t = node.input[2] if len(node.input) > 2 and node.input[2] else ""
        if len(node.input) == 2:    # opset 10: (X, scales)
            scales_t = node.input[1]
        sizes_t = node.input[3] if len(node.input) > 3 and node.input[3] else ""
        if sizes_t:
            out = const_ints(sizes_t, label, "sizes")
            if len(out) != 4:
                raise ValueError(f"{label}: {len(out)} sizes for a rank-4 input")
            ratio = [float(np.float32(o) / np.float32(i)) for i, o in zip(shape, out)]
        elif scales_t and scales_t in inits and np.asarray(inits[scales_t]).size == 4:
            ratio = [float(v) for v in np.asarray(inits[scales_t], dtype=np.float32).reshape(-1)]
            out = [int(np.float32(i) * np.float32(r)) for i, r in zip(shape, ratio)]
        else:
            raise ValueError(f"{label}: the Resize scales or sizes are not a constant")
        if out[0] != shape[0] or out[1] != shape[1]:
            raise ValueError(f"{label}: resizing {shape} to {out} is not supported; only H and W")
        h, w, c = shape[2], shape[3], shape[1]
        geometry = {"InputHeight": h, "InputWidth": w, "InputChannels": c,
                    "OutputHeight": out[2], "OutputWidth": out[3]}
        if mode == "nearest":
            geometry.update({"AlignCorners": False, "HalfPixelCenters": False,
                             "RowIndices": ort_nearest_indices(h, out[2], ratio[2], transform, nearest_mode),
                             "ColumnIndices": ort_nearest_indices(w, out[3], ratio[3], transform, nearest_mode)})
            kind = "ResizeNearest"
        else:
            flags = {"align_corners": (True, False), "asymmetric": (False, False), "half_pixel": (False, True),
                     "pytorch_half_pixel": (False, True)}
            if transform not in flags or (transform == "pytorch_half_pixel" and min(out[2], out[3]) < 2):
                raise ValueError(f"{label}: a linear Resize with coordinate_transformation_mode={transform} "
                                 "is not supported")
            if not in_float(node):
                raise ValueError(f"{label}: a linear Resize in QOperator form is not supported: ONNX Runtime "
                                 "interpolates the int8 tensor in float and truncates toward zero, which "
                                 "TFLite's kernel does not; quantize in QDQ form, where it rounds to nearest")
            if np.float32(ys) != np.float32(xs) or yz != xz or raw in float_moved:
                raise ValueError(f"{label}: a linear Resize whose result is not quantized onto its input's grid "
                                 "is not supported")
            align, half = flags[transform]
            for i, o, r in ((h, out[2], ratio[2]), (w, out[3], ratio[3])):
                if not sizes_t and o != i * r:
                    raise ValueError(f"{label}: a linear Resize by {r}, which does not give a whole output "
                                     f"size from {i}, is not supported")
                if bilinear_reads_past_input(i, o, align, half):
                    raise ValueError(f"{label}: resizing {i} to {o} reads past the input in TFLite's kernel")
            geometry.update({"AlignCorners": align, "HalfPixelCenters": half})
            kind = "ResizeBilinear"
        set_shape((raw, y), out)
        append_moved(OnnxQuantizedLayer(op_type=kind, name=label, input_name=x, input_scale=xs, input_zp=xz,
                                        output_scale=xs, output_zp=xz, geometry=geometry), y or raw, ys, yz, out)

    def slice_record(name, x, xs, xz, y, ys, yz, mem, axis, offset, length, shape):
        append_moved(OnnxQuantizedLayer(
            op_type="Slice", name=name, input_name=x, input_scale=xs, input_zp=xz,
            output_scale=xs, output_zp=xz,
            geometry={"Outer": int(np.prod(mem[:axis])), "AxisIn": mem[axis],
                      "Inner": int(np.prod(mem[axis + 1:])), "Offset": offset, "Length": length}),
            y, ys, yz, shape)

    def parse_split(node):
        label = node_label(node)
        a = attrs(node)
        x, xs, xz, outs = grid_preserving_io(node, label, "Split")
        shape = shapes.get(node.input[0])
        mem, axis_of = memory_layout(node.input[0], label, "Split")
        axis = a.get("axis", 0) % len(shape)
        n = len(node.output)
        if len(node.input) > 1 and node.input[1]:
            parts = const_ints(node.input[1], label, "split")
        elif "split" in a:
            parts = [int(v) for v in a["split"]]
        else:   # equal parts; opset 18's num_outputs makes the last one smaller
            step = -(-shape[axis] // n)
            parts = [min(step, shape[axis] - k * step) for k in range(n)]
        if len(parts) != n or sum(parts) != shape[axis] or min(parts) < 1:
            raise ValueError(f"{label}: split {parts} of an axis of {shape[axis]} into {n} outputs")
        offset = 0
        for k, ((y, raw, ys, yz), length) in enumerate(zip(outs, parts)):
            out_shape = list(shape)
            out_shape[axis] = length
            set_shape((raw, y), out_shape)
            if y is not None:
                slice_record(f"{label}_{k}", x, xs, xz, y, ys, yz, mem, axis_of[axis], offset, length, out_shape)
            offset += length

    def parse_slice(node):
        label = node_label(node)
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "Slice")
        shape = shapes.get(node.input[0])
        mem, axis_of = memory_layout(node.input[0], label, "Slice")
        rank = len(shape)
        if len(node.input) > 1:
            starts = const_ints(node.input[1], label, "starts")
            ends = const_ints(node.input[2], label, "ends")
            axes = const_ints(node.input[3], label, "axes") if len(node.input) > 3 and node.input[3] \
                else list(range(len(starts)))
            steps = const_ints(node.input[4], label, "steps") if len(node.input) > 4 and node.input[4] \
                else [1] * len(starts)
        else:   # opset < 10: attributes
            a = attrs(node)
            starts, ends = list(a["starts"]), list(a["ends"])
            axes = list(a.get("axes", range(len(starts))))
            steps = [1] * len(starts)
        if any(v != 1 for v in steps):
            raise ValueError(f"{label}: a Slice with steps {steps} is not supported (1 only)")
        spans = [(0, d) for d in shape]
        for st, en, ax in zip(starts, ends, axes):
            ax %= rank
            dim = shape[ax]
            st = min(max(st + dim if st < 0 else st, 0), dim)
            en = min(max(en + dim if en < 0 else en, 0), dim)
            spans[ax] = (st, en)
        if any(not 0 <= b < e <= d for (b, e), d in zip(spans, shape)):
            raise ValueError(f"{label}: an empty slice {spans} of {shape}")
        cut = [d for d in range(rank) if spans[d] != (0, shape[d])]
        if len(cut) > 1:
            raise ValueError(f"{label}: a Slice along {len(cut)} axes is not supported (one at most)")
        axis = cut[0] if cut else 0
        b, e = spans[axis]
        out_shape = list(shape)
        out_shape[axis] = e - b
        set_shape((raw, y), out_shape)
        slice_record(label, x, xs, xz, y or raw, ys, yz, mem, axis_of[axis], b, e - b, out_shape)

    def parse_transpose(node):
        label = node_label(node)
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "Transpose")
        shape = shapes.get(node.input[0])
        mem, axis_of = memory_layout(node.input[0], label, "Transpose")
        rank = len(shape)
        perm = [int(v) for v in attrs(node).get("perm", list(range(rank))[::-1])]
        if sorted(perm) != list(range(rank)):
            raise ValueError(f"{label}: {perm} is not a permutation of {rank} dimensions")
        out_shape = [shape[p] for p in perm]
        # Output memory axis k is ONNX output axis m_out[k], which reads ONNX
        # input axis perm[...], held at memory axis axis_of[...].
        m_out = [0, 2, 3, 1] if rank == 4 else list(range(rank))
        mem_perm = [axis_of[perm[m_out[k]]] for k in range(rank)]
        dims, p = transpose_canonical(mem, mem_perm)
        if len(dims) > 4:
            raise ValueError(f"{label}: a transpose that still has {len(dims)} dimensions after dropping the "
                             "size-1 ones and merging the ones that stay together is not supported (at most 4)")
        pad = 4 - len(dims)
        dims4 = [1] * pad + dims
        perm4 = list(range(pad)) + [v + pad for v in p]
        geometry = {f"D{k}": dims4[k] for k in range(4)}
        geometry.update({f"P{k}": perm4[k] for k in range(4)})
        set_shape((raw, y), out_shape)
        append_moved(OnnxQuantizedLayer(op_type="Transpose", name=label, input_name=x, input_scale=xs,
                                        input_zp=xz, output_scale=xs, output_zp=xz, geometry=geometry),
                     y or raw, ys, yz, out_shape)

    def reduced_layout(label, what, tensor, axes, keepdims):
        """(outer, reduced, inner, output shape) of a reduction over the ONNX
        axes of tensor, in tinymind's memory order: the reduced axes must be
        one run there (size-1 axes between them are taken along), and a
        result of rank below 4 must keep its axes in ONNX's order, since
        only a 4-D tensor is held as NHWC."""
        shape = shapes.get(tensor)
        mem, axis_of = memory_layout(tensor, label, what)
        rank = len(shape)
        reduced = sorted({a % rank for a in axes})
        lo = min(axis_of[a] for a in reduced)
        hi = max(axis_of[a] for a in reduced)
        inside = {axis_of[a] for a in reduced}
        if any(mem[d] != 1 for d in range(lo, hi + 1) if d not in inside):
            raise ValueError(f"{label}: a {what} over axes {reduced} of {shape}, which are not adjacent in "
                             "tinymind's NHWC order, is not supported")
        keep = [a for a in range(rank) if a not in reduced]
        out_shape = [1 if a in reduced else shape[a] for a in range(rank)] if keepdims else \
            [shape[a] for a in keep]
        if len(out_shape) != 4:
            order = [a for a in keep if shape[a] != 1]
            if order != sorted(order, key=lambda a: axis_of[a]):
                raise ValueError(f"{label}: a {what} whose result {out_shape} would be held in another order "
                                 "than ONNX's is not supported (keepdims=1 keeps a map's NHWC order)")
        return (int(np.prod(mem[:lo])), int(np.prod(mem[lo:hi + 1])), int(np.prod(mem[hi + 1:])), out_shape)

    def reduce_axes(node, label):
        a = attrs(node)
        rank = len(shapes.get(node.input[0]) or [])
        if len(node.input) > 1 and node.input[1]:
            axes = const_ints(node.input[1], label, "axes")
        else:
            axes = list(a.get("axes", []))
        if not axes:
            if a.get("noop_with_empty_axes", 0):
                raise ValueError(f"{label}: a {node.op_type} with no axes and noop_with_empty_axes is not "
                                 "supported")
            axes = list(range(rank))
        return axes, bool(a.get("keepdims", 1))

    def parse_reduce_max(node):
        """ReduceMax keeps its input's grid, as a move does: ONNX Runtime
        leaves it in float and quantizes the result onto a grid of its own,
        so the max runs on the input's grid and a Lookup table requantizes
        it (QuantizeLinear never reorders two values, so this is exact)."""
        label = node_label(node)
        x, xs, xz, ((y, raw, ys, yz),) = grid_preserving_io(node, label, "ReduceMax")
        axes, keepdims = reduce_axes(node, label)
        outer, middle, inner, out_shape = reduced_layout(label, "ReduceMax", node.input[0], axes, keepdims)
        set_shape((raw, y), out_shape)
        append_moved(OnnxQuantizedLayer(op_type="ReduceMax", name=label, input_name=x, input_scale=xs,
                                        input_zp=xz, output_scale=xs, output_zp=xz,
                                        geometry={"Outer": outer, "Reduce": middle, "Inner": inner}),
                     y or raw, ys, yz, out_shape)

    graph_outputs = {o.name for o in graph.output}

    def parse_argmax(node):
        """ArgMax over one axis, as the model's output: the index of the
        first largest int8 value, which is the first largest dequantized
        one (dequantizing never reorders two values)."""
        label = node_label(node)
        a = attrs(node)
        if a.get("select_last_index", 0):
            raise ValueError(f"{label}: ArgMax with select_last_index=1 is not supported (the first index)")
        t = node.output[0]
        while len(consumers.get(t, [])) == 1 and consumers[t][0].op_type == "Identity":
            t = consumers[t][0].output[0]
        if t not in graph_outputs or consumers.get(t):
            raise ValueError(f"{label}: ArgMax must write the model's output; its indices are not an "
                             "activation a later layer could read")
        if in_float(node):
            x, xs, xz = float_moved[node.input[0]] if node.input[0] in float_moved else \
                dq_activation(node.input[0], label)
        else:
            x = node.input[0]
            xs, xz = int8_grid(x, label)
        outer, middle, inner, out_shape = reduced_layout(label, "ArgMax", node.input[0], [a.get("axis", 0)],
                                                         bool(a.get("keepdims", 1)))
        if middle > 128:
            raise ValueError(f"{label}: ArgMax over {middle} values; the int8 output holds indices up to 127")
        shapes[node.output[0]] = out_shape
        layers.append(OnnxQuantizedLayer(op_type="ArgMax", name=label, input_name=x, input_scale=xs,
                                         input_zp=xz, output_name=node.output[0], output_scale=1.0, output_zp=0,
                                         geometry={"Outer": outer, "Axis": middle, "Inner": inner}))

    def to_onnx_order(label, tensor, scale, zp, mem, what):
        """The int8 tensor in ONNX's order: a 4-D map with more than one
        channel goes through a Transpose record from NHWC to NCHW."""
        if len(mem) != 4 or mem[3] == 1:
            return tensor
        dims, p = transpose_canonical(mem, [0, 3, 1, 2])
        pad = 4 - len(dims)
        geometry = {f"D{k}": ([1] * pad + dims)[k] for k in range(4)}
        geometry.update({f"P{k}": (list(range(pad)) + [v + pad for v in p])[k] for k in range(4)})
        out = f"{label}::{what}_nchw"
        layers.append(OnnxQuantizedLayer(op_type="Transpose", name=f"{label}_{what}_nchw", input_name=tensor,
                                         input_scale=scale, input_zp=zp, output_name=out, output_scale=scale,
                                         output_zp=zp, geometry=geometry))
        return out

    def parse_activation_matmul(node):
        """MatMul of two activations (QDQ: DequantizeLinear inputs and a
        QuantizeLinear; QOperator: QLinearMatMul): QBatchMatMul, TFLite's
        integer BATCH_MATMUL, within one step of ONNX Runtime. An operand
        that is a 4-D map with channels is moved to ONNX's NCHW order by a
        Transpose record, and the result moved back to NHWC."""
        label = node_label(node)
        if node.op_type == "QLinearMatMul":
            a_t, as_, az, b_t, bs, bz, ys_t, yz_t = node.input[:8]
            sa, za = scalar_scale(as_, label), int(zero_point(az, label)[0])
            sb, zb = scalar_scale(bs, label), int(zero_point(bz, label)[0])
            ys, yz = scalar_scale(ys_t, label), int(zero_point(yz_t, label)[0])
            ta, tb, y = a_t, b_t, node.output[0]
            sa_t, sb_t = a_t, b_t
        else:
            ta, sa, za = dq_activation(node.input[0], label)
            tb, sb, zb = dq_activation(node.input[1], label)
            q_out = quantized_output(node.output[0], label)
            if q_out is None:
                raise ValueError(f"{label}: MatMul output is not quantized by a single QuantizeLinear")
            ys, yz, y = q_out
            sa_t, sb_t = node.input[0], node.input[1]
        la, lb = shapes.get(sa_t), shapes.get(sb_t)
        if la is None or lb is None or len(la) < 2 or len(lb) < 2:
            raise ValueError(f"{label}: MatMul of shapes {la} and {lb} is not supported (matrices or batches "
                             "of them)")
        mem_a, _ = memory_layout(sa_t, label, "MatMul")
        mem_b, _ = memory_layout(sb_t, label, "MatMul")
        m, k = la[-2], la[-1]
        kb, n = lb[-2], lb[-1]
        if k != kb:
            raise ValueError(f"{label}: inner dimensions {k} and {kb} differ")
        if k > 33025:
            raise ValueError(f"{label}: an inner dimension of {k} could overflow the int32 sum")
        rank = max(len(la), len(lb))
        ba = [1] * (rank - len(la)) + la[:-2]
        bb = [1] * (rank - len(lb)) + lb[:-2]
        ob = [max(p, q) for p, q in zip(ba, bb)]
        flags = {}
        for side, bd in (("Lhs", ba), ("Rhs", bb)):
            if bd == ob:
                flags[f"{side}Broadcast"] = False
            elif int(np.prod(bd)) == 1:
                flags[f"{side}Broadcast"] = True
            else:
                raise ValueError(f"{label}: broadcasting batch dimensions {ba} and {bb} is supported only when "
                                 "each operand has all of them or none")
        out_shape = ob + [m, n]
        ta = to_onnx_order(label, ta, sa, za, mem_a, "a")
        tb = to_onnx_order(label, tb, sb, zb, mem_b, "b")
        q, sh = quantize_multiplier(sa * sb / ys)
        back = len(out_shape) == 4 and out_shape[1] != 1
        out = f"{y}::nchw" if back else y
        shapes[out] = out_shape
        layers.append(OnnxQuantizedLayer(
            op_type="BatchMatMul", name=label, input_name=ta, input_scale=sa, input_zp=za, output_name=out,
            output_scale=ys, output_zp=yz, input_b_name=tb, input_b_scale=sb, input_b_zp=zb,
            multipliers=[q], shifts=[sh],
            geometry={"Batches": int(np.prod(ob)) if ob else 1, "M": m, "K": k, "N": n, "AdjX": False,
                      "AdjY": False, **flags}))
        shapes[y] = out_shape
        if back:
            c, h, w = out_shape[1:]
            dims, p = transpose_canonical([1, c, h, w], [0, 2, 3, 1])
            pad = 4 - len(dims)
            geometry = {f"D{j}": ([1] * pad + dims)[j] for j in range(4)}
            geometry.update({f"P{j}": (list(range(pad)) + [v + pad for v in p])[j] for j in range(4)})
            layers.append(OnnxQuantizedLayer(op_type="Transpose", name=f"{label}_nhwc", input_name=out,
                                             input_scale=ys, input_zp=yz, output_name=y, output_scale=ys,
                                             output_zp=yz, geometry=geometry))

    # ------------------------------------------------------------- walk
    for node in graph.node:
        if id(node) in skip_nodes or (node.output and node.output[0] in folded):
            continue
        op = node.op_type
        if op in ("QuantizeLinear", "DequantizeLinear"):
            same_shape(node.output[0], node.input[0])
            continue
        if op == "Constant":
            continue
        if op in ("Identity",):
            same_shape(node.output[0], node.input[0])
            continue
        if op == "Flatten":
            if attrs(node).get("axis", 1) != 1:
                raise ValueError(f"{node_label(node)}: Flatten with axis != 1 is not supported")
            flatten_to_2d(node.output[0], node.input[0])
            continue
        if op == "Reshape":
            target = np.asarray(inits.get(node.input[1], [])).reshape(-1)
            if target.size != 2:
                raise ValueError(f"{node_label(node)}: only a Reshape to 2D (a flatten) is supported")
            flatten_to_2d(node.output[0], node.input[0])
            rows, columns = shapes[node.output[0]]
            first = shapes[node.input[0]][0] if int(target[0]) == 0 and not attrs(node).get("allowzero", 0) \
                else int(target[0])
            if first not in (rows, -1) or int(target[1]) not in (columns, -1):
                raise ValueError(f"{node_label(node)}: a Reshape of {shapes[node.input[0]]} to {target.tolist()} is "
                                 f"not a flatten ([{rows}, {columns}])")
            continue
        if op == "MatMul" and not is_constant(node.input[1]):
            parse_activation_matmul(node)
            continue
        if op == "QLinearMatMul" and node.input[3] not in inits:
            parse_activation_matmul(node)
            continue
        if op in ("Conv", "Gemm", "MatMul", "ConvTranspose"):
            parse_qdq_weight_node(node)
            continue
        if op in ("QLinearConv", "QGemm", "QLinearMatMul"):
            parse_qop_weight_node(node)
            if op == "QLinearMatMul":
                users = consumers.get(node.output[0], [])
                if len(users) == 1 and users[0].op_type == "QLinearAdd":
                    skip_nodes.add(id(users[0]))
            continue
        if op in ("Relu", "Sigmoid", "Tanh", "Softmax", "HardSigmoid", "HardSwish", "Gelu", "LeakyRelu",
                  "Elu"):
            parse_qdq_activation(node)
            continue
        if op == "QLinearLeakyRelu":
            parse_qop_leaky_relu(node)
            continue
        if op in ("Max", "Min"):
            parse_float_minmax(node)
            continue
        if op == "Sub":
            parse_float_sub(node)
            continue
        if op == "PRelu":
            parse_float_prelu(node)
            continue
        if op == "Pad":
            parse_pad(node)
            continue
        if op == "Resize":
            parse_resize(node)
            continue
        if op == "Split":
            parse_split(node)
            continue
        if op == "Slice":
            parse_slice(node)
            continue
        if op == "Transpose":
            parse_transpose(node)
            continue
        if op == "ReduceMax":
            parse_reduce_max(node)
            continue
        if op == "ArgMax":
            parse_argmax(node)
            continue
        if op == "Mul":
            parse_qdq_mul(node)
            continue
        if op == "QLinearMul":
            parse_qop_mul(node)
            continue
        if op == "Concat":
            parse_qdq_concat(node)
            continue
        if op == "QLinearConcat":
            parse_qop_concat(node)
            continue
        if op == "MaxPool":
            parse_maxpool(node)
            continue
        if op in ("AveragePool", "GlobalAveragePool", "QLinearAveragePool", "QLinearGlobalAveragePool", "ReduceMean"):
            parse_avgpool(node)
            continue
        if op == "Add":
            parse_qdq_mul(node, "Add")
            continue
        if op == "QLinearAdd":
            parse_qop_mul(node, "Add")
            continue
        if op == "QLinearSoftmax":
            parse_qop_softmax(node)
            continue
        if op == "QLinearSigmoid":
            label = node_label(node)
            xs, xz = qop_activation_params(node, 1, 2, label)
            ys, yz = qop_activation_params(node, 3, 4, label)
            same_shape(node.output[0], node.input[0])
            layers.append(OnnxQuantizedLayer(op_type="Sigmoid", name=label, input_name=node.input[0],
                                             input_scale=xs, input_zp=xz, output_name=node.output[0],
                                             output_scale=ys, output_zp=yz))
            continue
        raise ValueError(f"unsupported ONNX op {op} (node {node.name or node.output[0]}); "
                         "tinymind_import_onnx maps Conv (depthwise too), Gemm, MatMul(+Add), Add, "
                         "Mul, Sub, Max, Min, Concat, MaxPool, AveragePool, GlobalAveragePool, ReduceMean over H and W, Relu, Sigmoid, "
                         "Tanh, Softmax, HardSigmoid, HardSwish, LeakyRelu, PRelu, Elu, Gelu (opset 20), Pad, "
                         "Resize, Split, Slice, Transpose, ReduceMax, ArgMax, MatMul of two activations, "
                         "Flatten, Reshape-to-2D and their QOperator forms")
    for o in graph.output:
        if len(shapes.get(o.name) or []) != 4 and channels_last(o.name) is not None:
            raise ValueError(f"model output {o.name} is a flattened [C, H, W] map, which tinymind holds in H, W, C "
                             "order, unlike ONNX; end the model before the Flatten, at the map, whose output is NHWC")
    check_layer_graph(graph, inits, layers)
    set_model_input_size(layers, next(int(np.prod(shapes[vi.name])) for vi in graph.input if vi.name not in inits))
    return layers


def hard_activation_lut(kind: str, alpha: float, beta: float, in_scale: float, in_zp: int,
                        out_scale: float, out_zp: int) -> list:
    """The 256-entry int8 table of ONNX's HardSigmoid (max(0, min(1, alpha
    * x + beta))) or HardSwish (x times that) as ONNX Runtime evaluates it
    between a DequantizeLinear and a QuantizeLinear: float32 throughout,
    rounded half to even onto the output grid. Entry k is the output for the
    int8 input k - 128."""
    import numpy as np
    f = np.float32
    lut = []
    for idx in range(256):
        x = f(f(idx - 128 - in_zp) * f(in_scale))
        g = f(max(f(0.0), min(f(1.0), f(f(f(alpha) * x) + f(beta)))))
        y = g if kind == "HardSigmoid" else f(x * g)
        q = int(np.rint(f(y / f(out_scale)))) + int(out_zp)
        lut.append(max(-128, min(127, q)))
    return lut


def transpose_canonical(shape: list, perm: list) -> tuple[list, list]:
    """The same transpose with the size-1 dimensions dropped and the
    dimensions that stay adjacent and in order merged: (dims, perm) of the
    smallest equivalent rank. The copy is the same element for element.
    Shared by the ONNX and TFLite importers."""
    import numpy as np
    if sorted(perm) != list(range(len(shape))):
        raise ValueError(f"Transpose: {perm} is not a permutation of {len(shape)} dimensions")
    keep = [d for d in range(len(shape)) if shape[d] != 1]
    renum = {d: i for i, d in enumerate(keep)}
    dims = [shape[d] for d in keep]
    p = [renum[d] for d in perm if d in renum]
    # Merge output positions k, k + 1 that read input dimensions j, j + 1.
    groups = []
    for d in p:
        if groups and groups[-1][-1] + 1 == d:
            groups[-1].append(d)
        else:
            groups.append([d])
    order = sorted(range(len(groups)), key=lambda g: groups[g][0])
    new_dims = [int(np.prod([dims[d] for d in groups[g]])) for g in order]
    rank_of = {g: i for i, g in enumerate(order)}
    return new_dims, [rank_of[g] for g in range(len(groups))]


def bilinear_reads_past_input(in_size: int, out_size: int, align_corners: bool, half_pixel: bool) -> bool:
    """Whether TFLite's integer bilinear kernel (QResizeBilinear2D) reads
    past the end of the input when resizing in_size to out_size: it does
    not clamp the lower tap, so such sizes are refused."""
    import numpy as np
    if align_corners and out_size > 1:
        sc = ((1 << 10) * (in_size - 1) + (out_size - 1) // 2) // (out_size - 1)
    else:
        sc = ((1 << 10) * in_size + out_size // 2) // out_size
    last = (out_size - 1) * sc + ((sc // 2 - (1 << 9)) if half_pixel else 0)
    return int(np.trunc(last / (1 << 10))) > in_size - 1


def ort_nearest_indices(in_size: int, out_size: int, scale: float, transform: str, nearest_mode: str) -> list:
    """The input index ONNX Runtime's nearest Resize reads for each output
    coordinate, evaluated in float32 as it evaluates it: the coordinate
    transformation, then the rounding nearest_mode names, then a clamp to
    the input. scale is ONNX Runtime's float32 output/input ratio."""
    import numpy as np
    f = np.float32
    s, lo, lr = f(scale), f(in_size), f(out_size)
    out = []
    for xi in range(out_size):
        x = f(xi)
        if transform == "half_pixel":
            v = f(f(f(x + f(0.5)) / s) - f(0.5))
        elif transform == "pytorch_half_pixel":
            v = f(f(f(x + f(0.5)) / s) - f(0.5)) if out_size > 1 else f(0.0)
        elif transform == "tf_half_pixel_for_nn":
            v = f(f(x + f(0.5)) / s)
        elif transform == "align_corners":
            v = f(0.0) if out_size == 1 else f(f(x * f(lo - f(1))) / f(lr - f(1)))
        elif transform == "asymmetric":
            v = f(x / s)
        else:
            raise ValueError(f"coordinate_transformation_mode={transform} is not supported for a nearest Resize")
        fl = math.floor(float(v))
        if nearest_mode == "round_prefer_floor":
            index = fl if float(v) == fl + 0.5 else lround(float(v))
        elif nearest_mode == "round_prefer_ceil":
            index = lround(float(v))
        elif nearest_mode == "floor":
            index = fl
        elif nearest_mode == "ceil":
            index = math.ceil(float(v))
        else:
            raise ValueError(f"nearest_mode={nearest_mode} is not supported")
        out.append(min(max(index, 0), in_size - 1))
    return out


# Ops whose integer results the shape arithmetic torch exports (a Pad's
# pads, a Resize's sizes) is made of.
FOLDABLE_OPS = ("Shape", "ConstantOfShape", "Concat", "Slice", "Reshape", "Transpose", "Cast", "Gather",
                "Unsqueeze", "Squeeze", "Add", "Sub", "Mul", "Div", "Floor", "Ceil", "Neg", "Range", "Expand",
                "Identity", "Min", "Max", "Equal", "Where", "ReduceProd", "Size")


def fold_shape_arithmetic(model, inits: dict) -> set:
    """Evaluate the integer shape arithmetic in a graph, as
    onnxruntime.quantization's quant_pre_process would before quantizing:
    each node in FOLDABLE_OPS whose inputs are all constants and whose
    outputs are int32 or int64, and each Shape of a tensor whose shape
    shape inference knows. A shape that depends on folded values (the
    output of a Pad whose pads were computed) is known only once they are,
    so folding and shape inference alternate until nothing more folds.
    Their outputs go into inits; returns the folded nodes' first output
    names, by which the parser skips them (a node's Python wrapper, and so
    its id(), does not outlive the loop that made it)."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    folded: set = set()
    folded_values: list = []
    nodes = list(model.graph.node)
    while True:
        work = onnx.ModelProto()
        work.CopyFrom(model)
        del work.graph.node[:]
        work.graph.node.extend(n for n in nodes if n.output[0] not in folded)
        work.graph.initializer.extend(numpy_helper.from_array(np.asarray(inits[t]), t) for t in folded_values)
        static: dict[str, list] = {}
        try:
            inferred = onnx.shape_inference.infer_shapes(work)
            infos = list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)
        except Exception:  # noqa: BLE001 - a graph shape inference cannot read keeps its shape arithmetic
            infos = list(model.graph.input)
        for vi in infos:
            tt = vi.type.tensor_type
            if tt.HasField("shape"):
                static[vi.name] = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else None
                                   for d in tt.shape.dim]
        for vi in model.graph.input:   # a dynamic batch is 1, as the parser takes it
            if static.get(vi.name) and static[vi.name][0] is None:
                static[vi.name][0] = 1
        progress = False
        for node in nodes:
            if node.op_type not in FOLDABLE_OPS or node.output[0] in folded:
                continue
            ins = [t for t in node.input if t]
            if node.op_type == "Shape":
                if not ins or any(d is None for d in static.get(ins[0], [None])):
                    continue
                a = {x.name: onnx.helper.get_attribute_value(x) for x in node.attribute}
                shape = np.array(static[ins[0]], dtype=np.int64)
                outs = [shape[a.get("start", 0):a.get("end", len(shape))]]
            else:
                if not all(t in inits for t in ins):
                    continue
                try:
                    outs = ReferenceEvaluator(node).run(None, {t: inits[t] for t in ins})
                except Exception:  # noqa: BLE001 - a node the reference cannot run is left to the parser
                    continue
                if not all(np.asarray(o).dtype in (np.int32, np.int64) for o in outs):
                    continue
            for name, v in zip(node.output, outs):
                inits[name] = np.asarray(v)
                folded_values.append(name)
            folded.add(node.output[0])
            progress = True
        if not progress:
            return folded

def float_lut(fn, in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """The 256-entry int8 table of fn as ONNX Runtime evaluates it between a
    DequantizeLinear and a QuantizeLinear: each int8 input dequantized in
    float32, fn in float32, divided by the output scale and rounded half to
    even onto the output grid. Entry k is the output for the input k - 128."""
    import numpy as np
    f = np.float32
    x = (np.arange(-128, 128, dtype=np.float32) - f(in_zp)) * f(in_scale)
    y = np.asarray(fn(x), dtype=np.float32)
    return [int(v) for v in np.clip(np.rint(y / f(out_scale)) + int(out_zp), -128, 127)]


def requantize_lut(in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """DequantizeLinear then QuantizeLinear onto another grid, as a table."""
    return float_lut(lambda x: x, in_scale, in_zp, out_scale, out_zp)


def leaky_relu_lut(alpha: float, in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """LeakyRelu's table: ONNX Runtime fuses DequantizeLinear -> LeakyRelu ->
    QuantizeLinear into QLinearLeakyRelu, whose table is this float32
    evaluation (checked against ONNX Runtime for every input in the tests)."""
    import numpy as np
    a = np.float32(alpha)
    return float_lut(lambda x: np.where(x >= 0, x, x * a), in_scale, in_zp, out_scale, out_zp)


def elu_lut(alpha: float, in_scale: float, in_zp: int, out_scale: float, out_zp: int) -> list:
    """Elu's table: ONNX Runtime leaves Elu in float between a
    DequantizeLinear and a QuantizeLinear, and this is its float32 evaluation
    of the three (checked against ONNX Runtime for every input in the
    tests)."""
    import numpy as np
    a = np.float32(alpha)
    return float_lut(lambda x: np.where(x >= 0, x, a * (np.exp(np.minimum(x, 0)) - np.float32(1))),
                     in_scale, in_zp, out_scale, out_zp)


def elu_lut_tflite(in_scale: float, in_zp: int, out_scale: float, out_zp: int, alpha: float = 1.0) -> list:
    """Mirror qactivations.hpp::buildQEluLUT, which holds what TFLite Micro
    computes for DEQUANTIZE -> ELU -> QUANTIZE: ELU of every dequantized int8
    input in float32, expm1 taken in double and rounded to float32, divided by
    out_scale and rounded half away from zero onto the output grid. Entry k is
    the output for the int8 input k - 128."""
    import numpy as np
    f = np.float32
    s_in, s_out, a = f(in_scale), f(out_scale), f(alpha)
    lut = []
    for idx in range(256):
        x = f(s_in * f(idx - 128 - in_zp))
        y = f(a * f(math.expm1(float(x)))) if x < 0 else x
        r = float(f(y / s_out))
        q = float(lround(r)) + int(out_zp)
        lut.append(int(max(-128.0, min(127.0, q))))
    return lut


def gelu_lut(in_scale: float, in_zp: int, out_scale: float, out_zp: int, approximate: bool) -> list:
    """Mirror qactivations.hpp::buildQGeluLUT, which builds the table
    TensorFlow Lite's int8 GELU kernel builds: GELU (erf, or the tanh
    approximation) of every dequantized int8 input in float32, erf / tanh
    taken in double and rounded to float32, times 1 / out_scale and rounded
    half away from zero onto the output grid. Entry k is the output for the
    int8 input k - 128."""
    import numpy as np
    f = np.float32
    s_in, inv = f(in_scale), f(f(1.0) / f(out_scale))
    k, c, h = f(math.sqrt(2.0 / math.pi)), f(0.044715), f(math.sqrt(0.5))
    lut = []
    for idx in range(256):
        x = f(s_in * f(idx - 128 - in_zp))
        if approximate:
            inner = f(k * f(x + f(f(f(c * x) * x) * x)))
            g = f(math.tanh(float(inner)))
        else:
            g = f(math.erf(float(f(x * h))))
        y = f(f(f(0.5) * x) * f(f(1.0) + g))
        r = float(f(y * inv))
        q = float(lround(r)) + int(out_zp)
        lut.append(int(max(-128.0, min(127.0, q))))
    return lut


def check_layer_graph(graph, inits, layers: list[OnnxQuantizedLayer]) -> None:
    """Fill each layer's `sources`, and raise ValueError unless every layer
    reads the model's input or an earlier layer's output, in the (scale,
    zero_point) that layer wrote it in. Q / DQ / Flatten / Reshape / Identity
    move a tensor without changing its values, so a layer reading their output
    reads the tensor they were given; a QuantizeLinear that gives the tensor
    another grid on the way is a requantization, which no record carries."""
    import numpy as np

    moved = {node.output[0]: node.input[0] for node in graph.node
             if node.op_type in ("QuantizeLinear", "DequantizeLinear", "Identity", "Flatten", "Reshape")}

    def origin(tensor):
        while tensor in moved:
            tensor = moved[tensor]
        return tensor

    model_inputs = {origin(vi.name) for vi in graph.input if vi.name not in inits}
    written: dict[str, int] = {}
    for i, layer in enumerate(layers):
        reads = [(layer.input_name, layer.input_scale, layer.input_zp)]
        if layer.op_type in ("Add", "Mul", "Sub", "Maximum", "Minimum", "BatchMatMul") and layer.weight is None:
            reads.append((layer.input_b_name, layer.input_b_scale, layer.input_b_zp))
        if layer.op_type == "Concat":
            reads = list(layer.inputs)
        layer.sources = []
        for tensor, scale, zp in reads:
            src = origin(tensor)
            if src in written:
                prev = layers[written[src]]
                if np.float32(prev.output_scale) != np.float32(scale) or prev.output_zp != zp:
                    raise ValueError(f"{layer.name}: reads {prev.name}'s output in another grid (scale "
                                     f"{scale}, zero point {zp}; written as {prev.output_scale}, "
                                     f"{prev.output_zp}); a requantization between layers is not supported")
                layer.sources.append(written[src])
            elif src in model_inputs:
                layer.sources.append(-1)
            else:
                raise ValueError(f"{layer.name}: reads {tensor}, which no supported layer writes")
        written[origin(layer.output_name)] = i


# ----------------------------------------------------------------------------
# Everything below is new in tinymind-rs: the model-level checks and the Rust
# back end.
# ----------------------------------------------------------------------------

import argparse  # noqa: E402
import ctypes  # noqa: E402
import ctypes.util  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

# ONNX ops that move a tensor without changing its values: a layer reading
# their output reads the tensor they were given.
_PASS_THROUGH = ("QuantizeLinear", "DequantizeLinear", "Identity", "Flatten", "Reshape")


def _f32(x: float) -> float:
    """Round to float32, as a C++ `float` constant or a Rust `f32` stores it."""
    import numpy as np

    return float(np.float32(x))


def _libm_function(name: str):
    path = ctypes.util.find_library("m")
    if path is None:
        return None
    try:
        fn = getattr(ctypes.CDLL(path), name)
    except (OSError, AttributeError):
        return None
    fn.restype = ctypes.c_float
    fn.argtypes = [ctypes.c_float]
    return fn


_EXPF = _libm_function("expf")
_TANHF = _libm_function("tanhf")


def build_lut(kind: str, input_scale: float, input_zero_point: int,
              output_scale: float, output_zero_point: int) -> list[int]:
    """tinymind (C++)'s buildQSigmoidLUT / buildQTanhLUT, step for step in
    float32 with the C library's expf / tanhf (as tools/import_pytorch does)."""
    import numpy as np

    if _EXPF is None or _TANHF is None:
        print("tinymind_import_onnx: no C expf/tanhf found; activation tables use numpy's "
              "float32 math and may differ from tables built on the device in rare entries",
              file=sys.stderr)
    expf = (lambda v: np.float32(_EXPF(float(v)))) if _EXPF else (lambda v: np.exp(np.float32(v)))
    tanhf = (lambda v: np.float32(_TANHF(float(v)))) if _TANHF else (lambda v: np.tanh(np.float32(v)))
    one = np.float32(1.0)
    in_s, out_s = np.float32(input_scale), np.float32(output_scale)
    lut = []
    for idx in range(256):
        x_f = in_s * np.float32((idx - 128) - input_zero_point)
        y_f = one / (one + expf(-x_f)) if kind == "Sigmoid" else tanhf(x_f)
        y_q = np.float32(output_zero_point) + y_f / out_s
        lut.append(max(-128, min(127, lround(float(y_q)))))
    return lut


def build_softmax(input_scale: float, beta: float = 1.0, single: bool = False) -> tuple[int, int, int]:
    """tinymind (C++)'s buildQSoftmaxFixedPointParams on a float32 input scale:
    (input_multiplier, input_left_shift, diff_min). single: for a program that
    rounds once (int8::SINGLE_ROUNDING). The two differ only at the cap, for
    beta * input_scale of 16 and up."""
    input_integer_bits = 5
    real_multiplier = min(beta * _f32(input_scale) * float(1 << (31 - input_integer_bits)),
                          float((1 << (30 if single else 31)) - 1))
    multiplier, shift = quantize_multiplier(real_multiplier)
    if shift > 0:
        # No difference of two logits is worth a step of the exponent's argument.
        multiplier, shift = 0, 0
    left_shift = -shift
    max_input_rescaled = (float((1 << input_integer_bits) - 1)
                          * float(1 << (31 - input_integer_bits))
                          / math.ldexp(1.0, left_shift))
    return multiplier, left_shift, -int(math.floor(max_input_rescaled))


def build_qadd_params(input_a_scale: float, input_b_scale: float, output_scale: float,
                      left_shift: int = 20) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """tinymind (C++)'s buildQAddParams on float32 scales: the (multiplier,
    shift) pairs rescaling input a, input b and the sum."""
    a, b, out = _f32(input_a_scale), _f32(input_b_scale), _f32(output_scale)
    twice_max_input_scale = 2.0 * (a if a > b else b)
    real_out = twice_max_input_scale / (float(1 << left_shift) * out)
    return (quantize_multiplier(a / twice_max_input_scale),
            quantize_multiplier(b / twice_max_input_scale),
            quantize_multiplier(real_out))


def check_graph(model_path: str, layers: list[OnnxQuantizedLayer]) -> None:
    """Raise ValueError unless the model has one input and one output, the
    last layer writes that output, and every other layer's output is read by
    a later layer. parse_onnx_model (check_layer_graph) has checked that each
    layer reads the model's input or an earlier layer's output, in the grid it
    was written in, and recorded which in `sources`."""
    import onnx

    graph = onnx.load(model_path).graph
    inits = {i.name for i in graph.initializer}
    inputs = [i.name for i in graph.input if i.name not in inits]
    outputs = [o.name for o in graph.output]
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f"only models with one input and one output are supported "
                         f"(inputs {inputs}, outputs {outputs})")
    source = {node.output[0]: node.input[0] for node in graph.node if node.op_type in _PASS_THROUGH}

    def origin(tensor):
        while tensor in source:
            tensor = source[tensor]
        return tensor

    if not layers:
        raise ValueError(f"{model_path}: no quantized layers found")
    if origin(outputs[0]) != origin(layers[-1].output_name):
        raise ValueError(f"the model's output is not the last layer's ({layers[-1].name})")
    read = {j for layer in layers for j in layer.sources}
    for i, layer in enumerate(layers[:-1]):
        if i not in read:
            raise ValueError(f"{layer.name}: no layer reads its output, and it is not the model's output")


def check_reconstruction_order(model_path: str) -> None:
    """Refuse an ONNX autoencoder whose input and output values the generated
    model keeps in different orders. A map of several channels and pixels is
    NCHW in ONNX and NHWC in tinymind; a vector keeps the graph's order. So
    a map of several channels against a vector (an encoder of images whose
    last layer is dense) would compare unrelated values."""
    import onnx
    graph = onnx.load(model_path).graph
    constants = {t.name for t in graph.initializer}

    def shape(value) -> tuple:
        return tuple(d.dim_value for d in value.type.tensor_type.shape.dim)[1:]

    def reordered(dims: tuple) -> bool:
        # 0 is a dimension the graph does not fix: assume it is above 1.
        return len(dims) > 1 and dims[0] != 1 and any(d != 1 for d in dims[1:])
    x = shape(next(v for v in graph.input if v.name not in constants))
    y = shape(graph.output[0])
    if x != y and (reordered(x) or reordered(y)):
        raise ValueError(f"{graph.output[0].name}: reconstruction= needs an output of the input's shape; the graph "
                         f"gives {y} for an input of {x} (without the batch), and the generated model keeps a map "
                         "of several channels in NHWC order but a vector in the graph's order")


def _rust_nested(a) -> str:
    if a.ndim == 1:
        return "[" + ", ".join(str(int(v)) for v in a.tolist()) + "]"
    return "[" + ", ".join(_rust_nested(sub) for sub in a) + "]"


def _softmax_cells(act: str, statement: str) -> str:
    """The module function that runs a softmax over each pixel's channels of
    a map, as tinymind (C++)'s QSoftmaxFixedPoint1D<Rows, C> runs its rows."""
    return ("/// The softmax over each cell's classes: one row per pixel.\n"
            "fn softmax_cells<const H: usize, const W: usize, const C: usize>(\n"
            "    softmax: &QSoftmax,\n"
            f"    input: &[[[{act}; C]; W]; H],\n"
            f"    output: &mut [[[{act}; C]; W]; H],\n"
            ") {\n"
            "    for (row, out) in input.as_flattened().iter().zip(output.as_flattened_mut()) {\n"
            f"        {statement}\n"
            "    }\n"
            "}\n")


def _rust_type(shape, elem: str = "i8") -> str:
    t = elem
    for d in reversed(shape):
        t = f"[{t}; {d}]"
    return t


def _zeros(shape, elem: str = "i8") -> str:
    return _rust_type(shape, elem).replace(f"[{elem};", f"[0{elem};", 1)


def _f32_literal(x: float) -> str:
    """The shortest decimal that round-trips the float32 value."""
    import numpy as np

    s = np.format_float_positional(np.float32(x), unique=True, trim="0")
    return s + "0" if s.endswith(".") else s


def _f64_literal(x: float) -> str:
    """The shortest decimal that round-trips the float64 value, positional."""
    import numpy as np

    s = np.format_float_positional(np.float64(x), unique=True, trim="0")
    return s + "0" if s.endswith(".") else s


def _rq_literal(multiplier: int, shift: int, zero_point: int, qmin: int = -128, qmax: int = 127,
                type_name: str = "Requantizer") -> str:
    return (f"{type_name} {{ multiplier: {multiplier}, shift: {shift}, zero_point: {zero_point}, "
            f"qmin: {qmin}, qmax: {qmax} }}")


def _codegen():
    """tinymind_model_codegen.py beside this file: tinymind (C++)'s int4 and
    16x8 helpers, verbatim."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import tinymind_model_codegen
    return tinymind_model_codegen


def _shape_text(shape) -> str:
    return " x ".join(str(d) for d in shape[1:])


# The arena views a module with an arena declares (see _arena_forward).
ARENA_VIEWS = [
    "/// The map `[..; H]` of `[..; W]` of `[T; C]` stored at the start of `s` (NHWC).",
    "fn view<T, const H: usize, const W: usize, const C: usize>(s: &[T]) -> &[[[T; C]; W]; H] {",
    "    let (pixels, _) = s.as_chunks::<C>();",
    "    let (rows, _) = pixels.as_chunks::<W>();",
    "    rows.first_chunk::<H>().expect(\"the arena plan gives every map its size\")",
    "}",
    "",
    "/// [`view`], writable.",
    "fn view_mut<T, const H: usize, const W: usize, const C: usize>(s: &mut [T]) -> &mut [[[T; C]; W]; H] {",
    "    let (pixels, _) = s.as_chunks_mut::<C>();",
    "    let (rows, _) = pixels.as_chunks_mut::<W>();",
    "    rows.first_chunk_mut::<H>().expect(\"the arena plan gives every map its size\")",
    "}",
    "",
    "/// The vector `[T; N]` stored at the start of `s`.",
    "fn view1<T, const N: usize>(s: &[T]) -> &[T; N] {",
    "    s.first_chunk::<N>().expect(\"the arena plan gives every vector its size\")",
    "}",
    "",
    "/// [`view1`], writable.",
    "fn view1_mut<T, const N: usize>(s: &mut [T]) -> &mut [T; N] {",
    "    s.first_chunk_mut::<N>().expect(\"the arena plan gives every vector its size\")",
    "}",
    "",
]


# The checked views of the bands an overlapped layer runs in a loop (see
# _banded_layer).
BAND_VIEWS = [
    "/// [`view`], or `None` if `s` is too short.",
    "fn try_view<T, const H: usize, const W: usize, const C: usize>(s: &[T]) -> Option<&[[[T; C]; W]; H]> {",
    "    s.as_chunks::<C>().0.as_chunks::<W>().0.first_chunk::<H>()",
    "}",
    "",
    "/// [`view_mut`] of `s`, or `None` if there is no `s` or it is too short.",
    "fn try_view_mut<T, const H: usize, const W: usize, const C: usize>(",
    "    s: Option<&mut [T]>,",
    ") -> Option<&mut [[[T; C]; W]; H]> {",
    "    s?.as_chunks_mut::<C>().0.as_chunks_mut::<W>().0.first_chunk_mut::<H>()",
    "}",
    "",
]


# A window of a row-streamed tensor's rows (see _row_stage).
ROW_WINDOW = [
    "/// The last `CAP` rows of a tensor whose rows hold `ROW` values, kept in `N` (`ROW * CAP`)",
    "/// values of the arena (tinymind (C++)'s `QRowWindow`). A row-streamed stage computes",
    "/// each row of the tensor just before the next layer's band reads it, and that band reads",
    "/// at most `CAP` rows, so no row it needs has been dropped.",
    "struct RowWindow<'a, const ROW: usize, const CAP: usize, const N: usize> {",
    "    data: &'a mut [i8; N],",
    "    /// The tensor row at the start of `data`.",
    "    first: usize,",
    "    /// The rows `data` holds.",
    "    held: usize,",
    "}",
    "",
    "impl<const ROW: usize, const CAP: usize, const N: usize> RowWindow<'_, ROW, CAP, N> {",
    "    /// Room for row `first + held`, dropping the oldest row if the window is full.",
    "    fn push(&mut self) -> Option<&mut [i8]> {",
    "        const { assert!(CAP > 0 && ROW * CAP == N) };",
    "        if self.held == CAP {",
    "            // Each row down by one, value by value (as the C++); copy_within's range",
    "            // check survives an opt-level z build, these lookups have none to keep.",
    "            for i in ROW..N {",
    "                let v = self.data.get(i).copied();",
    "                if let (Some(v), Some(d)) = (v, self.data.get_mut(i - ROW)) {",
    "                    *d = v;",
    "                }",
    "            }",
    "            self.first += 1;",
    "            self.held -= 1;",
    "        }",
    "        let at = self.held * ROW;",
    "        self.held += 1;",
    "        self.data.get_mut(at..)",
    "    }",
    "",
    "    /// The rows from tensor row `r` on (`first <= r < first + held`).",
    "    fn rows(&self, r: usize) -> Option<&[i8]> {",
    "        self.data.get(r.wrapping_sub(self.first).wrapping_mul(ROW)..)",
    "    }",
    "}",
    "",
]


# TFLite's integer MEAN, for a module with a Mean record.
MEAN_FN = [
    "/// TFLite's integer MEAN over height and width (TFLite Micro's `QuantizedMeanOrSum`):",
    "/// per channel, the sum of `x - zero_point` over every pixel through one requantizer",
    "/// whose multiplier folds in 1 / (H * W).",
    "fn mean<const H: usize, const W: usize, const C: usize>(",
    "    input: &[[[i8; C]; W]; H],",
    "    zero_point: i32,",
    "    requantizer: &Requantizer,",
    "    output: &mut [i8; C],",
    ") {",
    "    let mut sums = [0i32; C];",
    "    for pixel in input.as_flattened() {",
    "        for (sum, &x) in sums.iter_mut().zip(pixel) {",
    "            *sum = sum.wrapping_add(i32::from(x) - zero_point);",
    "        }",
    "    }",
    "    *output = sums.map(|sum| requantizer.apply(sum));",
    "}",
    "",
]


# TFLite Micro's int16 MEAN, for a 16x8 module with a Mean record.
MEAN16_FN = [
    "/// TFLite Micro's int16 MEAN over height and width: per channel, the `i32` sum of",
    "/// `x - zero_point` over every pixel through one 32-bit requantizer whose multiplier",
    "/// folds in 1 / (H * W).",
    "fn mean<const H: usize, const W: usize, const C: usize>(",
    "    input: &[[[i16; C]; W]; H],",
    "    zero_point: i32,",
    "    requantizer: &Requantizer32,",
    "    output: &mut [i16; C],",
    ") {",
    "    let mut sums = [0i32; C];",
    "    for pixel in input.as_flattened() {",
    "        for (sum, &x) in sums.iter_mut().zip(pixel) {",
    "            *sum = sum.wrapping_add(i32::from(x) - zero_point);",
    "        }",
    "    }",
    "    *output = sums.map(|sum| requantizer.apply(sum));",
    "}",
    "",
]


# The mean of a map whose i32 sum could overflow (tinymind (C++)'s _mean_arith),
# where TFLite Micro has no result to match. The static keeps the ordinary
# requantizer type, so the weight-blob form binds it as it does the other one.
_MEAN_WIDE_BODY = [
    "    let requantizer = tinymind::int16x8::Requantizer {",
    "        multiplier: requantizer.multiplier,",
    "        shift: requantizer.shift,",
    "        zero_point: requantizer.zero_point@INTO@,",
    "        qmin: requantizer.qmin@INTO@,",
    "        qmax: requantizer.qmax@INTO@,",
    "    };",
    "    let mut sums = [0i64; C];",
    "    for pixel in input.as_flattened() {",
    "        for (sum, &x) in sums.iter_mut().zip(pixel) {",
    "            *sum = sum.wrapping_add(i64::from(i32::from(x) - zero_point));",
    "        }",
    "    }",
    "    *output = sums.map(|sum| requantizer.apply(sum)@NARROW@);",
    "}",
    "",
]
_MEAN_WIDE_DOC = [
    "/// The integer mean over height and width of a map so large that an `i32` sum could",
    "/// overflow, as TFLite Micro's does: per channel, the `i64` sum of `x - zero_point`",
    "/// over every pixel through one 64-bit requantizer whose multiplier folds in",
    "/// 1 / (H * W).",
    "fn mean_wide<const H: usize, const W: usize, const C: usize>(",
]
MEAN_WIDE_FN = _MEAN_WIDE_DOC + [
    "    input: &[[[i8; C]; W]; H],",
    "    zero_point: i32,",
    "    requantizer: &Requantizer,",
    "    output: &mut [i8; C],",
    ") {",
] + [line.replace("@INTO@", ".into()").replace("@NARROW@", " as i8") for line in _MEAN_WIDE_BODY]
MEAN16_WIDE_FN = _MEAN_WIDE_DOC + [
    "    input: &[[[i16; C]; W]; H],",
    "    zero_point: i32,",
    "    requantizer: &Requantizer32,",
    "    output: &mut [i16; C],",
    ") {",
] + [line.replace("@INTO@", "").replace("@NARROW@", "") for line in _MEAN_WIDE_BODY]


# Map-reading records: the window of their first input they read, as
# (InputHeight, InputWidth, InputChannels) in their geometry.
_MAP_READERS = ("Conv", "DepthwiseConv", "AveragePool", "MaxPool", "AvgPool2D", "Mean")


def _flat(expr: str, is_map: bool) -> str:
    return f"{expr}.as_flattened().as_flattened()" if is_map else f"&{expr}[..]"


def _flat_mut(expr: str, is_map: bool) -> str:
    return f"{expr}.as_flattened_mut().as_flattened_mut()" if is_map else f"&mut {expr}[..]"


def _boundary_shape(dims) -> Optional[tuple]:
    """The type of a model's input or output from the dimensions its file gives
    it, in memory order with the batch axis first: a feature map, a vector, or
    None when the file does not say or the batch is not one."""
    dims = [int(d) for d in dims or []]
    if not dims or min(dims) < 1:
        return None
    if len(dims) == 4 and dims[0] == 1:
        return ("map", *dims[1:])
    if len(dims) == 3:
        return ("map", *dims)
    if len(dims) == 2 and dims[0] == 1:
        return ("vec", dims[1])
    return ("vec", dims[0]) if len(dims) == 1 else None


# The records whose geometry gives the dimensions of the tensor they read. Any
# other record gives only a count (a table, an Add) or its own view of the values
# (a Slice: what lies before, along and after its axis), so the model's input
# takes its type from the model file when one of those reads it.
_SIZED_READERS = ("Conv", "DepthwiseConv", "ConvTranspose", "AveragePool", "MaxPool", "AvgPool2D", "Mean", "Pad",
                  "ResizeNearest", "ResizeBilinear", "Dense", "LSTMSequence", "SVDF")
# The records that write their output with their own view of it, and those that
# write with the dimensions of what they read.
_VIEW_WRITERS = ("Slice", "Transpose", "ReduceMax", "ArgMax", "BatchMatMul")
_SHAPE_KEEPERS = ("Add", "Sub", "Mul", "Maximum", "Minimum", "PRelu", "Concat", "Softmax", "Sigmoid", "Tanh", "Relu",
                  "HardSwish", "HardSigmoid", "Gelu", "LeakyRelu", "Elu", "Lookup")


def _arena_plan(layers, shapes, elem: int, stream=None, keep: frozenset = frozenset(), overlap=None,
                row_stream: int = 0):
    """tinymind (C++)'s arena plan for an arena module (emit_model_header's
    make_plan): plan_memory over the byte sizes its generator uses (elements
    times `elem`, alignment 4, element-wise layers in place, a streaming
    model's history tensors in the state instead), with the windows of a
    row-streamed stage of the first `row_stream` layers (plan_row_stream)
    and the overlaps of the layers after it. Returns (plan, the overlaps it
    was planned with)."""
    import numpy as np

    cg = _codegen()
    sizes = {j: int(np.prod(shapes[j][1:])) * elem for j in [-1] + list(range(len(layers)))}
    planned, live = cg.plan_row_stream(layers, sizes, row_stream, elem)
    ov = {i: d for i, d in (overlap or {}).items() if i >= row_stream}
    hist = stream.history if stream is not None else {}
    plan = cg.plan_memory(layers, planned, alignment=4, in_place=True, skip=frozenset(hist), keep=keep,
                          overlap=ov, live_until=live)
    return plan, ov


def _arena_forward(layers, steps, shapes, act: str, elem: int, weight_bytes: int, grids, stream=None,
                   keep: frozenset = frozenset(), flat_reads=None, overlap=None, static_types=None,
                   row_stream: int = 0, written=None):
    """The plan constants and the per-layer code of an arena module (see
    emit_rust_module's arena and streaming options): tinymind (C++)'s
    plan_memory over the same byte sizes its generator uses (elements times
    `elem`, alignment 4, element-wise layers in place; a streaming model's
    history tensors live in the state instead), then one block per layer
    that splits the arena (or the state) around the layer's output and views
    its inputs below or above it. The last layer writes `output`, as the C++
    writes the caller's output buffer.

    overlap maps a layer to the bytes its output must start below its input
    to share bytes with it (tinymind (C++)'s generator's `overlaps`, passed
    to plan_memory); a layer the plan does overlap runs in bands of rows
    (_banded_layer), and static_types gives its static's type.

    row_stream: the first `row_stream` layers run as one row-streamed stage
    (_row_stage), in layer 0's block; the outputs inside it never exist in
    full, so the hook gets none for them.

    flat_reads: (layer, tensor) -> the dimensions the layer reads the tensor
    with, where they are not the tensor's own. written: the dimensions the last
    layer writes with, where they are not the model's output's (None: they are).

    Returns (plan lines, per-layer code blocks, per-layer output slices for
    the hook)."""
    import numpy as np

    cg = _codegen()
    n = len(layers)
    last = n - 1
    sizes = {j: int(np.prod(shapes[j][1:])) for j in [-1] + list(range(n))}
    hist = stream.history if stream is not None else {}
    plan, overlap = _arena_plan(layers, shapes, elem, stream, keep, overlap, row_stream)
    cg.check_plan(plan, layers, overlap)
    # The layers whose output shares bytes with their input, and the bytes
    # from the output's start to the input's (the C++ generator's `overlapped`).
    overlapped = {}
    for i in sorted(overlap or {}):
        j = layers[i].sources[0]
        if i in plan.offsets and j in plan.offsets:
            gap = plan.offsets[j] - plan.offsets[i]
            if 0 <= gap < sizes[i] * elem:
                overlapped[i] = gap
    buffer_of = {i: b for b in plan.buffers for i in b.layers}
    inp = "frame" if stream is not None else "input"

    def dims(j, reader=None):
        """The dimensions tensor j is read with (by `reader`) or written with."""
        if flat_reads and (reader, j) in flat_reads:
            return flat_reads[(reader, j)]
        if reader is not None and layers[reader].op_type in _MAP_READERS and layers[reader].sources[0] == j:
            g = layers[reader].geometry
            return ("map", g["InputHeight"], g["InputWidth"], g["InputChannels"])
        return shapes[j]

    def loc(j, reader=None):
        """(buffer, start, count) of tensor j as `reader` reads it, or where
        its layer writes it (reader None); buffer is "arena", "state" or the
        input."""
        if j in hist:
            k, f, off = hist[j], stream.frame_size[j], stream.state_offset[j]
            w = stream.window[reader] if reader is not None and layers[reader].sources[0] == j else 1
            return "state", off + (k - w) * f, w * f
        if j < 0:
            return inp, 0, sizes[-1]
        return "arena", plan.offsets[j] // elem, sizes[j]

    def typed(d, s, mut=False):
        f = ("view" if d[0] == "map" else "view1") + ("_mut" if mut else "")
        return f"{f}::<_, {', '.join(str(v) for v in d[1:])}>({s})"

    def whole_input(reader):
        """The model's input, with the dimensions `reader` reads it with."""
        d = dims(-1, reader)
        return "input" if d == shapes[-1] else typed(d, _flat("input", shapes[-1][0] == "map"))

    names = [sanitize(l.name) for l in layers]
    lines = [f"/// Bytes of activation memory `{'step' if stream is not None else 'forward'}` uses: "
             "tinymind (C++)'s arena plan for",
             f"/// this model ({len(plan.buffers)} buffers; {plan.unshared_size} bytes if every output had its own,",
             f"/// {plan.lower_bound} live during the busiest layer, so no plan needs fewer).",
             f"pub const ARENA_BYTES: usize = {plan.arena_size};",
             "/// The plan's offset alignment, in bytes (tinymind (C++)'s `kModelArenaAlignment`).",
             "pub const ARENA_ALIGNMENT: usize = 4;",
             "/// Bytes if every layer's output had its own buffer.",
             f"pub const UNSHARED_BYTES: usize = {plan.unshared_size};",
             "/// Bytes live during the busiest layer: no plan needs fewer.",
             f"pub const PEAK_LIVE_BYTES: usize = {plan.lower_bound};",
             f"/// The activation arena `{'step' if stream is not None else 'forward'}` takes.",
             (f"pub type Arena = [{act}; ARENA_BYTES];" if elem == 1 else
              f"pub type Arena = [{act}; ARENA_BYTES / {elem}];"),
             f"/// The model's layers, in the order `{'step' if stream is not None else 'forward'}` runs them.",
             f"pub const LAYER_NAMES: [&str; {n}] = [{', '.join(repr(x).replace(chr(39), chr(34)) for x in names)}];",
             "/// Values each layer writes (what a hook's `after` receives).",
             f"pub const LAYER_OUTPUT_SIZES: [usize; {n}] = [{', '.join(str(sizes[i]) for i in range(n))}];",
             "/// Scale of each layer's output grid.",
             f"pub const LAYER_OUTPUT_SCALES: [f32; {n}] = [{', '.join(_f32_literal(s) for s, _ in grids)}];",
             "/// Zero point of each layer's output grid.",
             f"pub const LAYER_OUTPUT_ZERO_POINTS: [i32; {n}] = [{', '.join(str(int(z)) for _, z in grids)}];",
             "/// Bytes of weights the layers read (int4 layers count their packed bytes).",
             f"pub const WEIGHT_BYTES: usize = {weight_bytes};",
             "/// One region of the arena: the bytes it spans and the layers whose output",
             "/// lives there (more than one when an element-wise layer writes over its",
             "/// input), live from `first_layer` to `last_layer`.",
             "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
             "pub struct ArenaBuffer {",
             "    /// Offset into the arena, in bytes.",
             "    pub offset: usize,",
             "    /// Size in bytes (aligned).",
             "    pub size: usize,",
             "    /// The first layer that writes it.",
             "    pub first_layer: usize,",
             "    /// The last layer that reads it.",
             "    pub last_layer: usize,",
             "    /// The layers whose output lives here, in order (`a + b`).",
             "    pub outputs: &'static str,",
             "}",
             "/// The plan, by offset.",
             f"pub const BUFFERS: [ArenaBuffer; {len(plan.buffers)}] = ["]
    for b in sorted(plan.buffers, key=lambda b: (b.offset, b.first)):
        outs = " + ".join(names[i] for i in b.layers)
        lines.append(f"    ArenaBuffer {{ offset: {b.offset}, size: {b.size}, first_layer: {b.first}, "
                     f"last_layer: {b.last}, outputs: \"{outs}\" }},")
    lines += ["];", ""]

    chunks: dict[int, list[str]] = {}
    out_slices: dict[int, str] = {}
    if row_stream:
        stage_steps = {i: (kind, call) for i, kind, call, _ in steps if i < row_stream}
        chunks[0] = _row_stage(layers, row_stream, stage_steps, static_types or {}, shapes, plan,
                               _flat("input", shapes[-1][0] == "map"))
        for i in range(row_stream):
            if i > 0:
                chunks[i] = []
            o = plan.offsets[i] // elem
            out_slices[i] = "&[]" if i < row_stream - 1 else f"&arena[{o}..{o + sizes[i]}]"
    for i, kind, call, extra in steps:
        if i < row_stream:
            continue
        layer = layers[i]
        srcs = layer.sources
        code: list[str] = []
        if i in hist:
            k, f, off = hist[i], stream.frame_size[i], stream.state_offset[i]
            code.append(f"// Slide {names[i]}'s history one frame back.")
            code.append(f"state.copy_within({off + f}..{off + k * f}, {off});")
        if i == last:
            if i in hist:
                raise ValueError(f"{layer.name}: the model's output cannot keep a history")

            def read(j, reader=i):
                b, a, m = loc(j, reader)
                if b == "input":
                    return whole_input(reader)
                return typed(dims(j, reader), f"&{b}[{a}..{a + m}]")

            def read_flat(j, count):
                b, a, m = loc(j, i)
                if b == "input":
                    return _flat_input(shapes, count)
                return f"view1::<_, {count}>(&{b}[{a}..{a + count}])"

            # The output has the model's dimensions; the layer may write it with its own.
            y = "output"
            if written is not None and written != shapes[i]:
                y = typed(written, _flat_mut("output", shapes[i][0] == "map"), mut=True)
            if kind == "into":
                if "{x0flat}" in call:
                    call = call.replace("{x0flat}", read_flat(srcs[0], extra))
                code.append(call.replace("{x0}", read(srcs[0])).replace("{y}", y) + ";")
            elif kind == "add":
                b = f"&{extra}" if extra else read(srcs[1])
                code.append(f"{call}.forward({read(srcs[0])}, {b}, {y});")
            elif kind == "concat":
                for k, j in enumerate(srcs):
                    code.append(f"{call}_{k}.forward({read(j)}, {y});")
            elif kind == "detect":
                stride, ncb, nb = extra

                def heads(j, cols):
                    b, a, _ = loc(j, i)
                    return f"view2::<_, {nb}, {cols}>(&{b}[{a}..{a + nb * cols}])"

                code.append(f"{call}.forward({heads(srcs[0], stride)}, {heads(srcs[1], ncb)}, output, scratch);")
                out_slices[i] = "&[]"
                chunks[i] = code
                continue
            else:  # elementwise
                code.append(f"*{y} = *{read(srcs[0])};")
                code.append("for x in " + ("output.as_flattened_mut().as_flattened_mut()"
                                           if shapes[i][0] == "map" else "output.iter_mut()") + " {")
                code.append(f"    *x = {extra('*x')};")
                code.append("}")
            out_slices[i] = _flat("output", shapes[i][0] == "map")
            chunks[i] = code
            continue

        tb, o, m = loc(i)
        if i in overlapped:
            if kind != "into":
                raise AssertionError(f"{layer.name}: an overlapped layer must write a map")
            j = srcs[0]
            _, a, mj = loc(j, i)
            code += _banded_layer(layer, call, static_types or {}, dims(j, i), shapes[i], a, o,
                                  overlapped[i] // elem, typed(dims(j, i), f"&{tb}[{a}..{a + mj}]"), tb)
            out_slices[i] = f"&{tb}[{o}..{o + m}]"
            chunks[i] = code
            continue
        used = set()

        def part(j, tb=tb, o=o, m=m, used=used, reader=i):
            """Slice holding tensor j as `reader` reads it: from the halves of
            the target buffer around [o, o + m), or from another buffer."""
            b, oj, mj = loc(j, reader)
            if b != tb:
                return None if b == "input" else f"&{b}[{oj}..{oj + mj}]"
            if oj + mj <= o:
                used.add("lo")
                return f"&lo[{oj}..{oj + mj}]"
            if oj < o + m:
                raise AssertionError(f"{layer.name}: {names[j]}'s output and its own share bytes of the arena")
            used.add("hi")
            return f"&hi[{oj - o - m}..{oj - o - m + mj}]"

        def read(j, reader=i):
            s = part(j)
            if s is None:
                return whole_input(reader)
            return typed(dims(j, reader), s)

        def read_flat(j, count):
            s = part(j)
            if s is None:
                return _flat_input(shapes, count)
            return f"view1::<_, {count}>({s})"

        in_place = [j for j in srcs if j >= 0 and j in buffer_of and i in buffer_of
                    and buffer_of[j] is buffer_of[i]]
        y = typed(shapes[i], "y", mut=True)
        if kind == "into":
            if "{x0flat}" in call:
                call = call.replace("{x0flat}", read_flat(srcs[0], extra))
            stmt = call.replace("{x0}", read(srcs[0])).replace("{y}", y) + ";"
        elif kind == "add":
            # A broadcast or constant operand b is smaller than the output, so
            # the planner only ever writes over a (or over b when both are as
            # large: QAdd, QMul).
            # An operand that the layer writes over is `y` itself: it has no
            # view of its own.
            a, b = srcs[0], None if extra else srcs[1]
            if in_place and a == b:
                # Both operands are the tensor it writes over, which Rust cannot
                # borrow twice: one value at a time.
                stmt = (f"for v in y.iter_mut() {{ let x = [*v]; "
                        f"{call}.forward(&x, &x, core::array::from_mut(v)); }}")
            elif in_place and in_place[0] == b:
                stmt = f"{call}.forward_in_place_b({read(a)}, {y});"
            else:
                operand = f"&{extra}" if extra else read(b)
                stmt = (f"{call}.forward_in_place({y}, {operand});" if in_place
                        else f"{call}.forward({read(a)}, {operand}, {y});")
        elif kind == "concat":
            stmt = " ".join(f"{call}_{k}.forward({read(j)}, {y});" for k, j in enumerate(srcs))
        else:  # elementwise: flat, in place or from its input
            x = srcs[0]
            if in_place:
                stmt = f"for x in y.iter_mut() {{ *x = {extra('*x')}; }}"
            else:
                src = part(x)
                if src is None:
                    src = "input.as_flattened().as_flattened()" if shapes[-1][0] == "map" else "input"
                stmt = f"for (y, &x) in y.iter_mut().zip({src}) {{ *y = {extra('x')}; }}"
        lo = "lo" if "lo" in used else "_"
        hi = "hi" if "hi" in used else "_"
        code += ["{",
                 f"    let ({lo}, rest) = {tb}.split_at_mut({o});",
                 f"    let (y, {hi}) = rest.split_at_mut({m});",
                 f"    {stmt}",
                 "}"]
        out_slices[i] = f"&{tb}[{o}..{o + m}]"
        chunks[i] = code
    return lines, [chunks[i] for i in range(n)], [out_slices[i] for i in range(n)], plan

def _overlap_rows(h: int, oh: int, sh: int, pt: int, row_in: int, row_out: int, band: int) -> int:
    """Values a layer's output must start below its input when it runs in
    bands of `band` output rows: tinymind (C++)'s overlapDisplacement
    (cpp/qoverlap.hpp), in elements."""
    worst = 0
    r = 0
    while r * band < oh:
        start = r * band * sh
        lo = min(h, start - pt if start > pt else 0)
        done = min(oh, (r + 1) * band)
        worst = max(worst, done * row_out - lo * row_in)
        r += 1
    return worst


def _band_kernel(layer, call: str, static_types: dict, in_shape, out_shape, what: str = "band"):
    """What runs a layer one band of output rows at a time: the call's
    prefix and the expression its forward() is called on, the static's
    base type, the geometry, and band_type(top pad, bottom pad) giving a
    band's Rust type and the expression that builds it from `layer` (None
    and "layer" when the layer's type does not depend on its rows: a
    pointwise layer)."""
    m = re.fullmatch(r"(.*?)(\w+)\.forward\(\{x0\}, \{y\}\)", call, re.S)
    if m is None:
        raise AssertionError(f"{layer.name}: no forward() call to {what}: {call!r}")
    prefix, expr = m.group(1).strip(), m.group(2)
    tag = expr
    if expr == "layer":
        t = re.search(r"\.\.(\w+) \}", prefix)
        tag = t.group(1) if t else None
    ty = static_types.get(tag)
    if ty is None:
        raise AssertionError(f"{layer.name}: no static type for {tag}")
    base = ty.split("<")[0]
    short = base.rsplit("::", 1)[-1]
    g = layer.geometry
    _, h, w, c = in_shape
    _, oh, ow, f = out_shape
    if short in ("QPointwiseConv2D", "QPointwiseConv2DPerChannel"):
        kh = kw = sh = sw = 1
        pt = pb = pl = pr = 0
    else:
        kh, kw, sh, sw = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
        pt, pb, pl, pr = (g.get(k, 0) for k in ("PadTop", "PadBottom", "PadLeft", "PadRight"))

    def band_type(ptb, pbb):
        if short in ("QConv2D", "QConv2DPerChannel"):
            rq = "requantizers" if short.endswith("PerChannel") else "requantizer"
            return (f"{base}<'_, {c}, {kh}, {kw}, {f}, {sh}, {sw}, {ptb}, {pbb}, {pl}, {pr}>",
                    f"{base} {{ weights: layer.weights, biases: layer.biases, "
                    f"input_zero_point: layer.input_zero_point, {rq}: layer.{rq} }}")
        if short == "QDepthwiseConv2D":
            return (f"{base}<'_, {c}, {kh}, {kw}, {sh}, {sw}, {ptb}, {pbb}, {pl}, {pr}>",
                    f"{base} {{ weights: layer.weights, biases: layer.biases, "
                    "input_zero_point: layer.input_zero_point, requantizers: layer.requantizers }")
        if short == "QMaxPool2D":
            return f"{base}<{kh}, {kw}, {sh}, {sw}, {ptb}, {pbb}, {pl}, {pr}>", base
        if short == "QAvgPool2D":
            return (f"{base}<{kh}, {kw}, {sh}, {sw}, {ptb}, {pbb}, {pl}, {pr}>",
                    f"{base} {{ qmin: layer.qmin, qmax: layer.qmax }}")
        if short in ("QPointwiseConv2D", "QPointwiseConv2DPerChannel"):
            return None, "layer"
        raise AssertionError(f"{layer.name}: {base} cannot run in bands")

    return dict(prefix=prefix, expr=expr, short=short, h=h, w=w, c=c, oh=oh, ow=ow, f=f, kh=kh, kw=kw,
                sh=sh, sw=sw, pt=pt, pb=pb, band_type=band_type)


def _banded_layer(layer, call: str, static_types: dict, in_shape, out_shape, in_at: int, out_at: int,
                  gap: int, x0: str, arena: str) -> list:
    """The code of a layer whose output overlaps its input (tinymind (C++)'s
    QOverlap and QBanded): the layer runs one band of output rows at a time,
    each band the same kernel over the input rows it reads (the layer's top
    padding on the first band, its bottom padding on the last), so each band
    is a plain forward() over two slices of the arena that do not overlap:
    every byte of a band's output lies below the first input row it reads
    (the plan's gap is at least the displacement for those bands). Bands are
    as tall as the gap allows; the outputs are those of forward(), bit for
    bit, whatever the band height. `gap` and the offsets are in elements."""
    k = _band_kernel(layer, call, static_types, in_shape, out_shape)
    prefix, expr, short, band_type = k["prefix"], k["expr"], k["short"], k["band_type"]
    h, w, c, oh, ow, f = k["h"], k["w"], k["c"], k["oh"], k["ow"], k["f"]
    kh, sh, pt = k["kh"], k["sh"], k["pt"]
    row_in, row_out = w * c, ow * f
    fits = [b for b in range(1, oh) if _overlap_rows(h, oh, sh, pt, row_in, row_out, b) <= gap]
    if not fits:
        need = _overlap_rows(h, oh, sh, pt, row_in, row_out, 1)
        raise ValueError(f"{layer.name}: the arena plan puts its output {gap} values below its input, fewer "
                         f"than the {need} its kernel needs to write over it; generate the model with "
                         "overlap=False")
    band = max(fits)

    # Bands: (input row, input rows, output row, output rows, top pad, bottom pad).
    bands = []
    r0 = 0
    while r0 < oh:
        nb = min(oh, r0 + band) - r0
        start = r0 * sh - pt if r0 * sh > pt else 0
        end = (r0 + nb - 1) * sh + kh - pt
        bands.append((start, min(end, h) - start, r0, nb, pt - r0 * sh if r0 * sh < pt else 0,
                      end - h if end > h else 0))
        r0 += nb
    groups = []
    for b in bands:
        if groups and (groups[-1][0][1], *groups[-1][0][3:]) == (b[1], *b[3:]):
            groups[-1].append(b)
        else:
            groups.append([b])

    code = ["{"]
    if prefix:
        code.append("    " + prefix.replace("{x0}", x0))
    if expr != "layer" and short != "QMaxPool2D":
        code.append(f"    let layer = {expr};")
    code.append(f"    // `{layer.name}` writes its output {gap} values below its input, over it, "
                f"{band} row{'s' if band != 1 else ''} at a time.")
    for k, grp in enumerate(groups):
        start, rows, r, nb, ptb, pbb = grp[0]
        bty, init = band_type(ptb, pbb)
        name = f"band{k}"
        code.append(f"    let {name}: {bty} = {init};" if bty else f"    let {name} = {init};")
        src = f"view::<_, {rows}, {w}, {c}>(hi)"
        if len(grp) == 1:
            code += ["    {",
                     f"        let (lo, hi) = {arena}.split_at_mut({in_at + start * row_in});",
                     f"        {name}.forward({src}, view_mut::<_, {nb}, {ow}, {f}>(&mut lo[{out_at + r * row_out}..]));",
                     "    }"]
        else:
            if grp[0][4] != 0:
                raise AssertionError(f"{layer.name}: a repeated band with top padding")
            def at(base, step):
                return f"{base} + k * {step}" if base else f"k * {step}"

            # Offsets that depend on k: checked forms, so that no panic path
            # depends on LLVM proving them in range (the plan guarantees they
            # are; a band out of range would be skipped).
            code += [f"    for k in 0..{len(grp)} {{",
                     f"        if let Some((lo, hi)) = {arena}.split_at_mut_checked("
                     f"{at(in_at + start * row_in, band * sh * row_in)}) {{",
                     f"            if let (Some(x), Some(y)) = (try_view::<_, {rows}, {w}, {c}>(hi), "
                     f"try_view_mut::<_, {nb}, {ow}, {f}>(lo.get_mut({at(out_at + r * row_out, band * row_out)}..))) {{",
                     f"                {name}.forward(x, y);",
                     "            }",
                     "        }",
                     "    }"]
    code.append("}")
    return code


def _row_stage(layers, stage: int, steps: dict, static_types: dict, shapes, plan, flat_input: str) -> list:
    """forward()'s code for a row-streamed stage of the first `stage` layers
    (tinymind (C++)'s generator's _row_stage, with QRowBandRun<Layer, 1> and
    QRowWindow written out): a loop that runs, each turn, the last layer of
    the stage whose next output row's input rows exist. Each output row is
    one band: the layer's kernel over the input rows that row reads, with
    the layer's top padding on the first rows and its bottom padding on the
    last (a kernel type per band shape), so its values are the layer's, bit
    for bit. A layer runs only when the next one needs its row, so a window
    of the rows its reader reads at once (RowWindow) never drops a row still
    to be read; only the last layer's output exists in full. steps maps a
    stage layer to its (kind, call)."""
    cg = _codegen()
    names = [sanitize(layers[i].name) for i in range(stage)]
    kernels = []
    for i in range(stage):
        kind, call = steps[i]
        if kind != "into" or not re.fullmatch(r"\w+\.forward\(\{x0\}, \{y\}\)", call):
            raise ValueError(f"{layers[i].name}: a row-streamed stage runs only a layer's forward(), not "
                             f"{call!r}")
        tag = call.split(".")[0]
        short = static_types.get(tag, "").split("<")[0].rsplit("::", 1)[-1]
        if short not in ("QConv2D", "QConv2DPerChannel", "QDepthwiseConv2D", "QPointwiseConv2D",
                         "QPointwiseConv2DPerChannel", "QMaxPool2D", "QAvgPool2D"):
            raise ValueError(f"{layers[i].name}: its generated form is not one a row-streamed stage runs")
        g = layers[i].geometry
        in_shape = ("map", g["InputHeight"], g["InputWidth"], g["InputChannels"])
        kernels.append(_band_kernel(layers[i], call, static_types, in_shape, shapes[i]))

    def times(v: str, k: int) -> str:
        return v if k == 1 else f"{v} * {k}"

    def start(v: str, k) -> str:
        """The first input row output row v reads (QRowBandRun's Bands::start)."""
        s_ = times(v, k["sh"])
        return f"({s_}).saturating_sub({k['pt']})" if k["pt"] else s_

    def end(v: str, k) -> str:
        """One past the last input row output row v reads (inputEnd)."""
        return f"({times(v, k['sh'])} + {k['kh'] - k['pt']}).min({k['h']})"

    windows = {j: cg.row_stream_window_rows(layers[j + 1]) for j in range(stage - 1)}
    ind = "    "
    out = [f"// Layers 0 to {stage - 1}: one row-streamed stage. Each layer's output rows are",
           "// computed as the next layer needs them, into a window of the rows that layer",
           f"// reads at once; only {names[-1]}'s output exists in full.",
           "{"]
    # The band kernels: one per band shape of each layer.
    arms: dict = {}
    for i, k in enumerate(kernels):
        h, oh = k["h"], k["oh"]
        bands = []
        for b in range(oh):
            st = b * k["sh"] - k["pt"] if b * k["sh"] > k["pt"] else 0
            e = b * k["sh"] + k["kh"] - k["pt"]
            bands.append((b, min(e, h) - st, k["pt"] - b * k["sh"] if b * k["sh"] < k["pt"] else 0,
                          e - h if e > h else 0))
        groups = []
        for b in bands:
            if groups and groups[-1][-1][1:] == b[1:]:
                groups[-1].append(b)
            else:
                groups.append([b])
        uses_layer = False
        lines_i = []
        arms[i] = []
        for n_, grp in enumerate(groups):
            _, rows, ptb, pbb = grp[0]
            bty, init = k["band_type"](ptb, pbb)
            name = f"band{i}_{n_}"
            if bty is None:
                kernel = k["expr"]
            else:
                kernel = name
                if "layer." in init:
                    uses_layer = True
                lines_i.append(f"{ind}let {name}: {bty} = {init.replace('layer.', f'layer{i}.')};")
            lo, hi = grp[0][0], grp[-1][0]
            arms[i].append((str(lo) if lo == hi else f"{lo}..={hi}", rows, kernel))
        if uses_layer:
            lines_i.insert(0, f"{ind}let layer{i} = {k['expr']};")
        out += lines_i
    # The windows and the stage's output, as disjoint pieces of the arena.
    regions = [(plan.offsets[j], windows[j] * layers[j + 1].geometry["InputWidth"]
                * layers[j + 1].geometry["InputChannels"], f"w{j}") for j in range(stage - 1)]
    last = stage - 1
    regions.append((plan.offsets[last], math.prod(shapes[last][1:]), "y_last"))
    regions.sort()
    at = 0
    rest = "arena"
    for n_, (o, size, name) in enumerate(regions):
        if o < at:
            raise AssertionError(f"{names[last]}: the stage's windows overlap in the arena plan")
        tail = "rest" if n_ + 1 < len(regions) else "_"
        if o > at:
            out.append(f"{ind}let (_, rest) = {rest}.split_at_mut({o - at});")
            rest = "rest"
        out.append(f"{ind}let ({name}, {tail}) = {rest}.split_at_mut({size});")
        rest = "rest"
        at = o + size
    size_of = {name: size for _, size, name in regions}
    if stage > 1:
        binds = ", ".join(f"Some(w{j})" for j in range(stage - 1))
        chunks_ = ", ".join("w%d.first_chunk_mut::<%d>()" % (j, size_of["w%d" % j]) for j in range(stage - 1))
        out.append(f"{ind}if let ({binds},) = ({chunks_},) {{")
    else:
        out.append(f"{ind}{{")
    ind2 = ind + "    "
    for j in range(stage - 1):
        row = layers[j + 1].geometry["InputWidth"] * layers[j + 1].geometry["InputChannels"]
        out.append(f"{ind2}let mut window{j} = RowWindow::<{row}, {windows[j]}, {row * windows[j]}> "
                   f"{{ data: w{j}, first: 0, held: 0 }};")
    out.append(f"{ind2}let mut done = [0usize; {stage}];")
    out.append(f"{ind2}while done[{last}] < {kernels[last]['oh']} {{")
    ind3 = ind2 + "    "
    for i in range(last, -1, -1):
        k = kernels[i]
        if i == last:
            head = f"if done[{i - 1}] >= {end(f'done[{i}]', k)} {{"
        elif i > 0:
            head = f"}} else if done[{i - 1}] >= {end(f'done[{i}]', k)} {{"
        else:
            head = "} else {"
        out.append(ind3 + head)
        ind4 = ind3 + "    "
        out.append(f"{ind4}let b = done[{i}];")
        src = (f"{flat_input}.get({start('b', k)} * {k['w'] * k['c']}..)" if i == 0
               else f"window{i - 1}.rows({start('b', k)})")
        dst = (f"window{i}.push()" if i < last else f"y_last.get_mut({times('b', k['ow'] * k['f'])}..)")
        out.append(f"{ind4}let (x, y) = ({src}, {dst});")
        def run_band(at, rows, kernel):
            return [f"{at}if let (Some(x), Some(y)) = (",
                    f"{at}    x.and_then(try_view::<_, {rows}, {k['w']}, {k['c']}>),",
                    f"{at}    try_view_mut::<_, 1, {k['ow']}, {k['f']}>(y),",
                    f"{at}) {{",
                    f"{at}    {kernel}.forward(x, y);",
                    f"{at}}}"]
        if len(arms[i]) == 1:
            # One band shape covers every band.
            out += run_band(ind4, *arms[i][0][1:])
        else:
            out.append(f"{ind4}match b {{")
            for pat, rows, kernel in arms[i]:
                out += [f"{ind4}    {pat} => {{"] + run_band(ind4 + "        ", rows, kernel) + [f"{ind4}    }}"]
            out += [f"{ind4}    _ => {{}}", f"{ind4}}}"]
        out.append(f"{ind4}done[{i}] += 1;")
    out += [ind3 + "}", ind2 + "}", ind + "}", "}"]
    return out


# The weight-blob form (emit_rust_module's weights_blob): the layer types the
# accessors build, by the requantizer field they take.
_BLOB_PER_TENSOR = ("QConv2D", "QPointwiseConv2D", "QDense")
_BLOB_PER_CHANNEL = ("QConv2DPerChannel", "QPointwiseConv2DPerChannel", "QDensePerChannel", "QDepthwiseConv2D",
                     "QConv2DGeneral", "QConvTranspose2D")
_BLOB_PALETTE = ("QDensePalettized", "QConv2DPalettized", "QDepthwiseConv2DPalettized")
_BLOB_LAYER_TYPES = (_BLOB_PER_TENSOR + _BLOB_PER_CHANNEL + _BLOB_PALETTE
                     + ("QAvgPool2D", "QGlobalAvgPool2D", "QAdd", "QAddBroadcast", "QMul", "QMulBroadcast",
                        "QSoftmax", "QConcatSliceRequantized", "QLstmSequence", "QSvdf", "QSub", "QSubBroadcast",
                        "QPRelu", "QPad2D", "QBatchMatMul"))
# Statics of layers with no trained value that hold data (a nearest resize's
# index tables): kept in the weight-blob form, as the C++ keeps them.
_BLOB_KEPT_TYPES = ("QResizeNearest2D",)
_BLOB_DATA_SUFFIX = (("_REQUANTIZERS", "requantizers"), ("_REQUANTIZER", "requantizer"), ("_WEIGHTS", "weights"),
                     ("_BIASES", "biases"), ("_INDICES", "indices"), ("_VALUES", "values"), ("_LUT", "lut"),
                     ("_B", "b"), ("_RECURRENT", "recurrent"), ("_TIME", "time"), ("_ALPHA", "alpha"),
                     ("_RHS", "rhs"))
_STATIC_DECL = re.compile(r"static (\w+): (.+?) = (.*?);?\s*$", re.S)


def _blob_field_name(name: str) -> str:
    """A blob field's Params member: tinymind (C++)'s ModelParams name, lower
    case."""
    f = name.lower()
    return f if f[0].isalpha() else f"l_{f}"


def _blob_parts(layers, decls: list, decl_start: list, chunks: list, palette_bits, palette_per_channel) -> dict:
    """The weight-blob form of an arena module (emit_rust_module's
    weights_blob), from the module it would write otherwise: tinymind (C++)'s
    _blob_layers gives every record's fields in blob order, which become the
    members of `Params`; each layer static that holds trained values becomes
    a `Params` method building the layer from them, the statics of its data
    go, and the per-layer code reads `params` instead. Statics with no
    trained value (pools, plain concatenation slices) stay."""
    cg = _codegen()
    blob_layers = cg._blob_layers(layers, palette_bits, palette_per_channel)
    model_fields = cg._blob_model_fields(layers)
    fields = model_fields + [f for bl in blob_layers for f in bl.fields]
    offsets, payload_size = cg._blob_offsets(fields)
    layout_hash = cg._blob_layout_hash(layers, blob_layers, model_fields)
    rust_type: dict[str, str] = {}  # field name -> Params member type
    bounds = decl_start + [len(decls)]
    kept: list[str] = []
    methods: list[str] = []
    new_chunks: list[list[str]] = []
    for i, layer in enumerate(layers):
        nm = sanitize(layer.name)
        by = {f.name[len(nm) + 1:]: f for f in blob_layers[i].fields}

        def member(suffix, by=by, layer=layer):
            if suffix not in by:
                raise ValueError(f"{layer.name}: no blob field {suffix} (fields: {', '.join(by)})")
            return _blob_field_name(by[suffix].name)

        docs, statics = [], []
        for d in decls[bounds[i]:bounds[i + 1]]:
            for part in d.strip().split("\n"):
                if part.startswith("///"):
                    docs.append(part)
            body = "\n".join(x for x in d.strip().split("\n") if not x.startswith("///")).strip()
            if body:
                m = _STATIC_DECL.match(body)
                if m is None:
                    raise ValueError(f"{layer.name}: cannot read the static {body[:60]!r}")
                statics.append((m.group(1), m.group(2), m.group(3).strip()))
        code = list(chunks[i])
        layer_statics, units = [], []
        for name, ty, init in statics:
            base = ty.split("<")[0]
            if init == base or base in _BLOB_KEPT_TYPES or ty.startswith("[u16"):
                units.append(f"static {name}: {ty} = {init};")
            elif base in _BLOB_LAYER_TYPES:
                layer_statics.append((name, ty, base))
            else:
                suffix = next((sfx for end, sfx in _BLOB_DATA_SUFFIX if name.endswith(end)), None)
                if suffix is None:
                    raise ValueError(f"{layer.name}: no blob field for the static {name}")
                if suffix in ("weights", "recurrent", "time", "rhs") and by[suffix].kind == "i8v":
                    rust_type[by[suffix].name] = f"&'a {ty}"
                elif by[suffix].kind in ("i32a", "i16a") and ty.startswith("[["):
                    rust_type[by[suffix].name] = ty    # decoded into a nested array
                use = f"params.{member(suffix)}"
                if by[suffix].kind not in ("i8v",):
                    use = "&" + use
                code = [re.sub(rf"&{name}\b", use, c) for c in code]
        if layer.op_type == "Mean":
            code = [re.sub(r", (-?\d+), &params\.(\w+)\)",
                           f", i32::from(params.{member('input_zp')}), &params.\\2)", c) for c in code]
        if layer.op_type == "Relu":
            code = [re.sub(r"qrelu\(([^,]+), -?\d+\)", f"qrelu(\\1, params.{member('output_zp')})", c)
                    for c in code]
        kept += ([*docs, *units] if units and not layer_statics else units)
        for k, (name, ty, base) in enumerate(layer_statics):
            sl = name.rsplit("_", 1)[1] + "_" if layer.op_type == "Concat" else ""
            rq_one = f"requantizer: self.{member(sl + 'requantizer')}" if (sl + "requantizer") in by else None
            if base in _BLOB_PER_TENSOR + _BLOB_PER_CHANNEL + _BLOB_PALETTE:
                biases = f"Some(&self.{member('biases')})" if "biases" in by else "None"
                if base in _BLOB_PALETTE:
                    weights = (f"Palette {{ indices: &self.{member('indices')}, values: self.{member('values')}, "
                               f"table_stride: {1 << palette_bits}, "
                               f"per_channel: {'true' if palette_per_channel else 'false'} }}")
                else:
                    weights = f"self.{member('weights')}"
                if base in _BLOB_PER_TENSOR:
                    if rq_one is None:
                        raise ValueError(f"{layer.name}: {base} takes one requantizer; the blob has an array")
                    rq = rq_one
                else:
                    rq = f"requantizers: &self.{member('requantizers')}"
                init = (f"{base} {{ weights: {weights}, biases: {biases}, "
                        f"input_zero_point: self.{member('input_zp')}, {rq} }}")
            elif base in ("QAvgPool2D", "QGlobalAvgPool2D"):
                init = f"{base} {{ qmin: self.{member('qmin')}, qmax: self.{member('qmax')} }}"
            elif base in ("QAdd", "QAddBroadcast", "QSub", "QSubBroadcast"):
                init = (f"{base} {{ input_a_zero_point: self.{member('a_zp')}, "
                        f"input_b_zero_point: self.{member('b_zp')}, left_shift: self.{member('left_shift')}, "
                        f"input_a_multiplier: self.{member('a_multiplier')}, "
                        f"input_a_shift: self.{member('a_shift')}, "
                        f"input_b_multiplier: self.{member('b_multiplier')}, "
                        f"input_b_shift: self.{member('b_shift')}, "
                        f"output_requantizer: self.{member('requantizer')} }}")
            elif base in ("QMul", "QMulBroadcast"):
                init = (f"{base} {{ input_a_zero_point: self.{member('a_zp')}, "
                        f"input_b_zero_point: self.{member('b_zp')}, {rq_one} }}")
            elif base == "QPRelu":
                init = (f"QPRelu {{ input_zero_point: self.{member('input_zp')}, "
                        f"alpha_zero_point: self.{member('alpha_zp')}, positive: self.{member('positive')}, "
                        f"negative: self.{member('negative')} }}")
            elif base == "QBatchMatMul":
                init = (f"QBatchMatMul {{ lhs_zero_point: self.{member('lhs_zp')}, "
                        f"rhs_zero_point: self.{member('rhs_zp')}, "
                        f"output_requantizer: self.{member('requantizer')} }}")
            elif base == "QPad2D":
                init = f"QPad2D {{ pad_value: self.{member('pad_value')} }}"
            elif base == "QSoftmax":
                init = (f"QSoftmax {{ input_multiplier: self.{member('multiplier')}, "
                        f"input_left_shift: self.{member('left_shift')}, diff_min: self.{member('diff_min')} }}")
            elif base == "QLstmSequence":
                def arr(key, m=member):
                    return "[" + ", ".join(f"self.{m(f'{key}_{k}')}" for k in range(4)) + "]"
                scalars = ", ".join(f"{field}: self.{member(key)}" for field, key in (
                    ("forget_cell_multiplier", "ForgetCellMultiplier"), ("forget_cell_shift", "ForgetCellShift"),
                    ("input_cell_multiplier", "InputCellMultiplier"), ("input_cell_shift", "InputCellShift"),
                    ("cell_tanh_multiplier", "CellTanhMultiplier"), ("cell_tanh_shift", "CellTanhShift"),
                    ("output_multiplier", "OutputMultiplier"), ("output_shift", "OutputShift"),
                    ("cell_clip", "CellClip")))
                # The zero points are int32 fields checked to -128..=127.
                init = (f"QLstmSequence {{ input_weights: self.{member('weights')}, "
                        f"recurrent_weights: self.{member('recurrent')}, biases: &self.{member('biases')}, "
                        f"input_zero_point: self.{member('InputZeroPoint')} as i8, "
                        f"hidden_zero_point: self.{member('HiddenZeroPoint')} as i8, "
                        f"input_multipliers: {arr('InputMultipliers')}, input_shifts: {arr('InputShifts')}, "
                        f"recurrent_multipliers: {arr('RecurrentMultipliers')}, "
                        f"recurrent_shifts: {arr('RecurrentShifts')}, {scalars} }}")
            elif base == "QSvdf":
                time = by["time"]
                init = (f"QSvdf {{ feature_weights: self.{member('weights')}, "
                        f"time_weights: {'self.' if time.kind == 'i8v' else '&self.'}{member('time')}, "
                        f"biases: &self.{member('biases')}, "
                        f"input_zero_point: self.{member('InputZeroPoint')} as i8, "
                        f"state_zero_point: self.{member('StateZeroPoint')}, "
                        f"output_zero_point: self.{member('OutputZeroPoint')} as i8, "
                        f"feature_multiplier: self.{member('FeatureMultiplier')}, "
                        f"feature_shift: self.{member('FeatureShift')}, "
                        f"output_multiplier: self.{member('OutputMultiplier')}, "
                        f"output_shift: self.{member('OutputShift')} }}")
            elif base == "QConcatSliceRequantized":
                init = (f"QConcatSliceRequantized {{ input_zero_point: self.{member(sl + 'input_zp')}, "
                        f"{rq_one} }}")
            else:
                raise ValueError(f"{layer.name}: no weight-blob form for {base}")
            method = name.lower()
            methods += (docs if k == 0 else []) + ["#[inline]",
                                                    f"fn {method}(&self) -> {ty.replace(chr(39) + 'static', chr(39) + '_')} {{",
                                                    f"    {init}", "}"]
            code = [re.sub(rf"\b{name}(?=[.;,])", f"params.{method}()", c) for c in code]
        dropped = [name for name, ty, init in statics if init != ty.split("<")[0]
                   and ty.split("<")[0] not in _BLOB_KEPT_TYPES and not ty.startswith("[u16")]
        for c in code:
            for name in dropped:
                if re.search(rf"\b{name}\b", c):
                    raise ValueError(f"{layer.name}: {name} is still read: {c.strip()}")
        new_chunks.append(code)

    params = ["/// Every trained value of the model, filled by [`bind_weights`] from a weight blob",
              "/// (tinymind (C++)'s `ModelParams`, in its order): the int8 arrays are borrowed",
              "/// from the blob, which must outlive these params; the rest are copies.",
              "#[repr(C)]",
              "#[derive(Clone, Debug)]",
              "pub struct Params<'a> {"]
    binds = []
    nested: set = set()   # element types decoded into nested arrays (blob_*_array2 helpers)
    for f, off in zip(fields, offsets):
        m = _blob_field_name(f.name)
        if f.kind == "i8v":
            ty = rust_type.get(f.name, f"&'a [i8; {f.count}]")
            dims = [int(d) for d in re.findall(r"; (\d+)\]", ty)][::-1]
            if math.prod(dims) != f.count:
                raise ValueError(f"{f.name}: {ty} holds {math.prod(dims)} values, the blob {f.count}")
            get = f"blob_view{len(dims)}::<{', '.join(str(d) for d in dims)}>(p, {off})"
        elif f.kind == "u8v":
            ty, get = f"[u8; {f.count}]", f"weight_blob::u8_array::<{f.count}>(p, {off})"
        elif f.kind in ("i32a", "i16a"):
            et = "i32" if f.kind == "i32a" else "i16"
            ty = rust_type.get(f.name, f"[{et}; {f.count}]")
            dims = [int(d) for d in re.findall(r"; (\d+)\]", ty)][::-1]
            if math.prod(dims) != f.count:
                raise ValueError(f"{f.name}: {ty} holds {math.prod(dims)} values, the blob {f.count}")
            if len(dims) == 1:
                get = f"weight_blob::{et}_array::<{f.count}>(p, {off})"
            else:
                get = f"blob_{et}_array2::<{dims[0]}, {dims[1]}>(p, {off})"
                nested.add(et)
        elif f.kind == "rqa":
            ty, get = f"[Requantizer; {f.count}]", f"weight_blob::requantizer_array::<{f.count}>(p, {off})"
        elif f.kind == "rq":
            ty, get = "Requantizer", f"weight_blob::read_requantizer(p, {off})"
        elif f.kind == "i32":
            ty, get = "i32", f"weight_blob::read_i32(p, {off}, {f.lo}, {f.hi})"
        elif f.kind == "i8":
            ty, get = "i8", f"weight_blob::read_i8(p, {off})"
        elif f.kind == "f32":
            ty, get = "f32", f"weight_blob::read_f32(p, {off})"
        else:
            raise ValueError(f"{f.name}: unknown blob field kind {f.kind}")
        params.append(f"    /// `{f.name}` ({f.kind}, {f.count}), at payload byte {off}.")
        params.append(f"    pub {m}: {ty},")
        binds.append(f"        {m}: field({get})?,")
    if not any("'a" in p for p in params[6:]):
        params += ["    /// The model has no weights to borrow from the blob.",
                   "    pub borrows: core::marker::PhantomData<&'a [i8]>,"]
        binds.append("        borrows: core::marker::PhantomData,")
    params += ["}", ""]
    params += ["/// The architecture this module was generated for: a blob for any other is refused",
               "/// (tinymind (C++)'s `kModelLayoutHash`).",
               f"pub const LAYOUT_HASH: u32 = 0x{layout_hash:08X};",
               "/// Payload bytes of this architecture's blob (`kModelBlobPayloadSize`).",
               f"pub const BLOB_PAYLOAD_SIZE: u32 = {payload_size};",
               "/// Bytes of this architecture's blob, header included (`kModelBlobSize`).",
               "pub const BLOB_SIZE: usize = weight_blob::WEIGHT_BLOB_HEADER_SIZE + BLOB_PAYLOAD_SIZE as usize;",
               "",
               "/// Check a weight blob and fill [`Params`] from it (tinymind (C++)'s `bindWeights`).",
               "/// On an error the blob is refused; keep the params bound before to fall back to.",
               "pub fn bind_weights(blob: &[i8]) -> Result<Params<'_>, WeightBlobError> {",
               "    bind_weights_with_header(blob).map(|(params, _)| params)",
               "}",
               "",
               "/// [`bind_weights`], also returning the blob's header (its model version and CRC).",
               "pub fn bind_weights_with_header(blob: &[i8]) -> Result<(Params<'_>, WeightBlobHeader), WeightBlobError> {",
               "    let header = weight_blob::check_weight_blob(blob, LAYOUT_HASH, BLOB_PAYLOAD_SIZE)?;",
               "    let p = weight_blob::payload(blob);",
               "    let params = Params {"] + binds + ["    };",
               "    Ok((params, header))",
               "}",
               "",
               "/// A decoded field, or the blob refused as out of range.",
               "fn field<T>(value: Option<T>) -> Result<T, WeightBlobError> {",
               "    value.ok_or(WeightBlobError::ParameterOutOfRange)",
               "}",
               "",
               "impl Params<'_> {"] + ["    " + m if m else m for m in methods] + ["}", ""]
    for et in sorted(nested):
        params += [f"/// `[[{et}; B]; A]` decoded from byte `at` of the payload (C++ `readInt{et[1:]}s`).",
                   f"fn blob_{et}_array2<const A: usize, const B: usize>(p: &[i8], at: usize) -> Option<[[{et}; B]; A]> {{",
                   f"    let mut out = [[0; B]; A];",
                   f"    for (i, row) in out.iter_mut().enumerate() {{",
                   f"        *row = weight_blob::{et}_array(p, at + i * B * size_of::<{et}>())?;",
                   f"    }}",
                   f"    Some(out)",
                   "}", ""]
    weight_bytes = sum(bl.weight_bytes for bl in blob_layers)
    return dict(decls=kept, chunks=new_chunks, params=params + BLOB_VIEWS, weight_bytes=weight_bytes,
                layout_hash=layout_hash, payload_size=payload_size)


# The blob's int8 arrays as the layers' nested arrays, borrowed in place
# (`as_chunks`, Rust 1.88, as the arena views).
BLOB_VIEWS = """/// `[i8; A]` at byte `at` of the payload.
fn blob_view1<const A: usize>(p: &[i8], at: usize) -> Option<&[i8; A]> {
    p.get(at..)?.first_chunk::<A>()
}

/// `[[i8; B]; A]` at byte `at` of the payload.
fn blob_view2<const A: usize, const B: usize>(p: &[i8], at: usize) -> Option<&[[i8; B]; A]> {
    p.get(at..)?.as_chunks::<B>().0.first_chunk::<A>()
}

/// `[[[i8; C]; B]; A]` at byte `at` of the payload.
fn blob_view3<const A: usize, const B: usize, const C: usize>(p: &[i8], at: usize) -> Option<&[[[i8; C]; B]; A]> {
    p.get(at..)?.as_chunks::<C>().0.as_chunks::<B>().0.first_chunk::<A>()
}

/// `[[[[i8; D]; C]; B]; A]` at byte `at` of the payload.
fn blob_view4<const A: usize, const B: usize, const C: usize, const D: usize>(
    p: &[i8],
    at: usize,
) -> Option<&[[[[i8; D]; C]; B]; A]> {
    p.get(at..)?.as_chunks::<D>().0.as_chunks::<C>().0.as_chunks::<B>().0.first_chunk::<A>()
}
""".split("\n")


# On-device training (emit_rust_module's trainable): the layer types a
# trained layer runs as, all of which int8::train gives a backward pass.
_TRAIN_LAYER_TYPES = ("QDense", "QDensePerChannel", "QConv2D", "QConv2DPerChannel", "QPointwiseConv2D",
                      "QPointwiseConv2DPerChannel", "QDepthwiseConv2D")


def _train_value(value: float, value_type: str, what: str = "") -> str:
    """value as a TrainValue constant: tinymind (C++)'s _train_literal (its
    refusals, and for a qI.F type the same raw word, rounded to nearest)
    written in Rust."""
    import numpy as np

    cg = _codegen()
    cg._train_literal(value, value_type, what)
    if value_type == "float":
        return _f32_literal(value)
    if value_type == "double":
        return _f64_literal(value)
    _, frac = cg.train_format(value_type)
    return f"TrainValue::from_raw({int(round(value * (1 << frac)))})"


def _train_value_type(value_type: str) -> str:
    """The Rust type of a train_value_type: f32, f64, or the round-half-up
    QValue tinymind (C++)'s generator uses (QValue<I, F, true, RoundUpPolicy>)."""
    fmt = _codegen().train_format(value_type)
    if fmt is None:
        return "f32" if value_type == "float" else "f64"
    fixed, frac = fmt
    return f"QValueRoundUp<{'i32' if fixed + frac == 32 else 'i16'}, {frac}>"


def _train_parts(layers, train, decls: list, decl_start: list, chunks: list, shapes, plan,
                 value_type: str) -> dict:
    """The trainable form of an arena module (emit_rust_module's trainable),
    from the module it would write otherwise, as tinymind (C++)'s generator
    writes model.hpp's (its _make_trainable, _train_scales, _emit_training and
    _emit_backward, in tinymind_model_codegen.py): the trained layers' biases
    and weights move into a `Trainable` that `forward` reads, each trained
    layer static becomes a function building the layer over it, and
    `backward` walks train.path (plan_training, verbatim) with the deltas at
    the offsets plan_deltas (verbatim) gives them."""
    import numpy as np

    cg = _codegen()
    n = len(layers)
    last = n - 1
    sizes = {j: int(np.prod(shapes[j][1:])) for j in [-1] + list(range(n))}
    cg.plan_deltas(layers, sizes, train)
    bounds = decl_start + [len(decls)]

    # Each layer's statics: (index in decls, name, type, initializer).
    statics: dict[int, list] = {}
    for i in range(n):
        statics[i] = []
        for k in range(bounds[i], bounds[i + 1]):
            body = "\n".join(x for x in decls[k].strip().split("\n") if not x.startswith("///")).strip()
            if body.startswith("static "):
                m = _STATIC_DECL.match(body)
                if m is None:
                    raise ValueError(f"{layers[i].name}: cannot read the static {body[:60]!r}")
                statics[i].append((k, m.group(1), m.group(2), m.group(3).strip()))

    def layer_static(i):
        hits = [s for s in statics[i] if s[2].split("<")[0] in _TRAIN_LAYER_TYPES]
        if len(hits) != 1:
            raise AssertionError(f"{layers[i].name}: no single layer static")
        return hits[0]

    def weights_static(i):
        hits = [s for s in statics[i] if s[1].endswith("_WEIGHTS")]
        if len(hits) != 1:
            raise AssertionError(f"{layers[i].name}: no single weights static")
        return hits[0]

    decls = list(decls)
    chunks = [list(c) for c in chunks]
    weight_ops = cg.TRAIN_WEIGHT_OPS + ("AveragePool",)

    # The trained layers: a function over `params` in place of the static.
    names = _field_names(layers)
    fields = []
    trained_bytes = 0
    for i in sorted(train.specs):
        layer = layers[i]
        k, tag, ty, init = layer_static(i)
        t = tag.lower()
        channels = cg._train_channels(layer)
        _, wname, wty, _ = weights_static(i)
        name = names[i]
        fields.append((f"{name}_biases", f"[i32; {channels}]",
                       f"{tag}_BIASES" if layer.bias is not None else f"[0; {channels}]"))
        trained_bytes += 4 * channels
        if train.specs[i][1] is not None:
            fields.append((f"{name}_weights", wty, wname))
            trained_bytes += int(layer.weight.size)
            new = init.replace(f"weights: &{wname},", f"weights: &params.{name}_weights,", 1)
            if new == init:
                raise AssertionError(f"{layer.name}: no weights field in {init[:60]!r}")
            init = new
        old_b = f"biases: Some(&{tag}_BIASES)," if layer.bias is not None else "biases: None,"
        new = init.replace(old_b, f"biases: Some(&params.{name}_biases),", 1)
        if new == init:
            raise AssertionError(f"{layer.name}: no biases field in {init[:60]!r}")
        decls[k] = (f"fn {t}_layer(params: &Trainable) -> {ty.replace(chr(39) + 'static', chr(39) + '_')} {{\n"
                    f"    {new}\n}}\n")
        hit = False
        for c, line in enumerate(chunks[i]):
            new_line = re.sub(rf"\b{tag}\.forward\(", f"{t}_layer(params).forward(", line)
            new_line = re.sub(rf"= {tag};", f"= {t}_layer(params);", new_line)
            hit = hit or new_line != line
            chunks[i][c] = new_line
        if not hit:
            raise AssertionError(f"{layer.name}: no forward() call to make trainable")

    # Scales for backward(), as tinymind (C++)'s generator writes them: every
    # weight layer from the first trained one to the logits.
    tv = "TrainValue"
    scale_lines = ["// Scales for `backward` (tinymind (C++)'s generator writes the same values)."]
    scales_of = {}
    for i in range(train.first, train.logits + 1):
        layer = layers[i]
        if layer.op_type in weight_ops:
            k, tag, ty, _ = (layer_static(i) if layer.op_type != "AveragePool"
                             else next(s for s in statics[i] if s[2].startswith("QDepthwiseConv2D")))
            channels = cg._train_channels(layer)
            scales = (list(layer.weight_scales) if layer.per_channel
                      else [layer.weight_scales[0]] * channels)
            input_what = layer.name + "'s input scale"
            ws = ", ".join(_train_value(v, value_type, f"{layer.name}'s weight scale") for v in scales)
            iws = ", ".join(_train_value(1.0 / v, value_type, f"{layer.name}'s inverse weight scale")
                            for v in scales)
            scale_lines += [
                f"static {tag}_TRAIN_WEIGHT_SCALES: [{tv}; {channels}] = [{ws}];",
                f"static {tag}_TRAIN_INVERSE_WEIGHT_SCALES: [{tv}; {channels}] = [{iws}];",
                f"static {tag}_TRAIN_SCALES: QTrainScales<'static, {tv}, {channels}> = QTrainScales {{ "
                f"input_scale: {_train_value(layer.input_scale, value_type, input_what)}, "
                f"inverse_input_scale: "
                f"{_train_value(1.0 / layer.input_scale, value_type, 'the inverse of ' + input_what)}, "
                f"weight_scales: &{tag}_TRAIN_WEIGHT_SCALES, "
                f"inverse_weight_scales: &{tag}_TRAIN_INVERSE_WEIGHT_SCALES }};"]
            scales_of[i] = (tag, ty)
        spec = train.specs.get(i)
        if spec is not None and isinstance(spec[1], list):
            tag = layer_static(i)[1]
            scale_lines.append(f"static {tag}_TRAIN_CHANNELS: [u16; {len(spec[1])}] = "
                               f"[{', '.join(str(c) for c in spec[1])}];")
    scale_lines.append("")

    # The Trainable params, the constants, and the softmax cross-entropy deltas.
    lines = [f"/// The value type `backward` computes in ({value_type}).",
             f"pub type TrainValue = {_train_value_type(value_type)};",
             "/// The earliest layer `backward` reaches (the earliest trained one).",
             f"pub const TRAIN_FIRST_LAYER: usize = {train.first};",
             "/// The layer whose output the deltas `backward` takes are for (the logits).",
             f"pub const LOGIT_LAYER: usize = {train.logits};",
             "/// Values of the logits (the deltas `backward` takes first).",
             f"pub const LOGIT_SIZE: usize = {sizes[train.logits]};",
             "/// Values of delta scratch `backward` takes.",
             f"pub const DELTA_SIZE: usize = {train.delta_size};",
             "/// Bytes of trained values in a [`Trainable`].",
             f"pub const TRAINABLE_BYTES: usize = {trained_bytes};",
             "",
             "/// The trained biases and weights, in RAM: `forward` reads them, and `backward`",
             "/// takes one SGD step on them. [`Trainable::new`] gives the shipped values.",
             "#[derive(Clone, Debug)]",
             "pub struct Trainable {"]
    for name, ty, _ in fields:
        lines += [f"    /// `{name}`.", f"    pub {name}: {ty},"]
    lines += ["}", "",
              "impl Trainable {",
              "    /// The shipped values (`const`, so a `static` can hold them).",
              "    pub const fn new() -> Self {",
              "        Trainable {"]
    lines += [f"            {name}: {init}," for name, _, init in fields]
    lines += ["        }", "    }", "",
              "    /// Restore the shipped values in place (tinymind (C++)'s `initTrainable`).",
              "    pub fn reset(&mut self) {"]
    lines += [f"        self.{name} = {init};" for name, _, init in fields]
    lines += ["    }", "}", "",
              "impl Default for Trainable {",
              "    fn default() -> Self {",
              "        Self::new()",
              "    }",
              "}", ""]
    if layers[last].op_type == "Softmax":
        beta = layers[last].beta
        zp = cg.SOFTMAX_OUTPUT_ZERO_POINT
        fmt = cg.train_format(value_type)
        offset = f"(i32::from(y) - ({zp}))"
        if fmt is None:
            prob = f"{offset} as {tv} * {_train_value(cg.SOFTMAX_OUTPUT_SCALE, value_type)}"
        else:
            # The softmax grid is 1/256: the probability's raw word is the
            # output's offset from its zero point, shifted to the format.
            raw = offset if fmt[1] == 8 else f"{offset} * {1 << (fmt[1] - 8)}"
            prob = f"{tv}::from_raw({raw}{' as i16' if fmt[0] + fmt[1] == 16 else ''})"
        diff = "target - probability"
        lines += ["/// The logits' deltas for softmax cross-entropy against class `label`, from the",
                  "/// model's softmax output: beta x (target - probability) (tinymind (C++)'s",
                  "/// `crossEntropyDeltas`).",
                  "pub fn cross_entropy_deltas(output: &Output, label: usize, deltas: &mut [TrainValue]) {",
                  "    for (k, (d, &y)) in deltas.iter_mut().zip(output.iter()).enumerate() {",
                  f"        let probability = {prob};",
                  f"        let target = if k == label {{ {_train_value(1.0, value_type)} }} else {{ "
                  f"{_train_value(0.0, value_type)} }};",
                  f"        *d = {diff if beta == 1.0 else _train_value(beta, value_type) + ' * (' + diff + ')'};",
                  "    }", "}", ""]

    # backward(): tinymind (C++)'s _emit_backward, statement for statement.
    on_path = set(train.path)
    written = {train.logits}
    off = train.delta_offsets

    def target(j):
        accumulate = j in written
        written.add(j)
        return "true" if accumulate else "false"

    def typed(d, s, mut=False):
        f = ("view" if d[0] == "map" else "view1") + ("_mut" if mut else "")
        return f"{f}::<_, {', '.join(str(v) for v in d[1:])}>({s})"

    def out_flat(i):
        if i == last:
            return _flat("output", shapes[i][0] == "map")
        return f"&arena[{plan.offsets[i]}..{plan.offsets[i] + sizes[i]}]"

    def out_view(i):
        return "output" if i == last else typed(shapes[i], f"&arena[{plan.offsets[i]}..{plan.offsets[i] + sizes[i]}]")

    def in_dims(i):
        """The dimensions layer i reads its first input with."""
        g = layers[i].geometry
        if layers[i].op_type == "Dense":
            return ("vec", g["NumInputs"])
        return ("map", g["InputHeight"], g["InputWidth"], g["InputChannels"])

    def src_view(i):
        j, d = layers[i].sources[0], in_dims(i)
        if j < 0:
            return _flat_input(shapes, d[1]) if d[0] == "vec" else "input"
        return typed(d, f"&arena[{plan.offsets[j]}..{plan.offsets[j] + sizes[j]}]")

    def d_view(i, d=None):
        return typed(d or shapes[i], f"&deltas[{off[i]}..{off[i] + sizes[i]}]")

    def split(i, j, stmt, d_dims=None, dst_dims=None):
        """stmt with {d} (layer i's deltas) and {dst} (tensor j's, writable)
        from the two halves of the scratch."""
        ai, ni, aj, nj = off[i], sizes[i], off[j], sizes[j]
        if not (ai + ni <= aj or aj + nj <= ai):
            raise AssertionError(f"deltas of {layers[i].name} and {layers[j].name} overlap")
        if ai < aj:
            d, dst = f"&lo[{ai}..{ai + ni}]", f"&mut hi[..{nj}]"
        else:
            d, dst = f"&hi[..{ni}]", f"&mut lo[{aj}..{aj + nj}]"
        if d_dims is not None:
            d, dst = typed(d_dims, d), typed(dst_dims, dst, mut=True)
        return ["{", f"    let (lo, hi) = deltas.split_at_mut({max(ai, aj)});",
                "    " + stmt.replace("{d}", d).replace("{dst}", dst), "}"]

    def copy_down(i, j):
        if target(j) == "true":
            return split(i, j, "add_deltas({d}, {dst});")
        return split(i, j, "for (t, &s) in {dst}.iter_mut().zip({d}) { *t = s; }")

    def mask(i, lo, hi):
        return f"mask_clamped_deltas({out_flat(i)}, {lo}, {hi}, &mut deltas[{off[i]}..{off[i] + sizes[i]}]);"

    body = []
    for i in train.path:
        layer = layers[i]
        op = layer.op_type
        g = layer.geometry
        below = [j for j in layer.sources if j in on_path]
        reads = ", ".join("input" if j < 0 else sanitize(layers[j].name) for j in layer.sources)
        body.append(f"// [{i}] {op} {sanitize(layer.name)} <- {reads}")
        if op in weight_ops:
            tag, ty = scales_of[i]
            spec = train.specs.get(i)
            weights = (f"&params.{names[i]}_weights" if spec is not None and spec[1] is not None
                       else f"&{tag}_WEIGHTS")
            body.append(mask(i, layer.act_min, layer.act_max))
            if below:
                acc = target(below[0])
                body += split(i, below[0], f"<{ty}>::input_deltas({weights}, &{tag}_TRAIN_SCALES, {{d}}, "
                                           f"{{dst}}, {acc});", shapes[i], in_dims(i))
            if spec is not None:
                body.append(f"<{ty}>::update_biases(&mut params.{names[i]}_biases, &{tag}_TRAIN_SCALES, {d_view(i)}, "
                            "learning_rate);")
                if spec[1] is not None:
                    chans = "None" if spec[1] == "all" else f"Some(&{tag}_TRAIN_CHANNELS)"
                    body.append(f"<{ty}>::update_weights(&mut params.{names[i]}_weights, {src_view(i)}, {layer.input_zp}, "
                                f"&{tag}_TRAIN_SCALES, {d_view(i)}, learning_rate, {chans});")
        elif op == "Relu":
            body.append(mask(i, layer.output_zp, 127))
            if below:
                body += copy_down(i, below[0])
        elif op == "Add":
            body.append(mask(i, layer.act_min, layer.act_max))
            for j in below:
                body += copy_down(i, j)
        elif op == "MaxPool":
            if below:
                ty = next(s[2] for s in statics[i] if s[2].startswith("QMaxPool2D"))
                acc = target(below[0])
                body += split(i, below[0], f"<{ty}>::input_deltas({src_view(i)}, {out_view(i)}, {{d}}, {{dst}}, "
                                           f"{acc});", shapes[i], in_dims(i))
        else:  # AvgPool2D, Mean
            if op == "Mean":
                kh, kw, sh, sw, pads = g["InputHeight"], g["InputWidth"], 1, 1, (0, 0, 0, 0)
            else:
                kh, kw, sh, sw = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
                pads = tuple(g.get(x, 0) for x in ("PadTop", "PadBottom", "PadLeft", "PadRight"))
            # A mean at the end of the model can have a vector's type: see type_output.
            of = ("map", 1, 1, sizes[i]) if op == "Mean" else shapes[i]
            body.append(mask(i, layer.act_min, layer.act_max))
            if below:
                acc = target(below[0])
                ty = f"QAvgPool2D<{kh}, {kw}, {sh}, {sw}, {', '.join(str(p) for p in pads)}>"
                body += split(i, below[0], f"<{ty}>::input_deltas({{d}}, {{dst}}, {acc});", of, in_dims(i))
    backward = ["/// One SGD step on every trained value, from `deltas[..LOGIT_SIZE]`: the logits'",
                "/// deltas, -dL/dz in real units"
                + (" ([`cross_entropy_deltas`] writes them for this softmax" if layers[last].op_type == "Softmax"
                   else ""),
                *(["/// model)."] if layers[last].op_type == "Softmax" else []),
                "/// Run it after [`forward`] with the same `params`, `input`, `output` and `arena`,",
                "/// left as `forward` left them. `deltas` is scratch and is overwritten. The steps",
                "/// are those of the `backward` tinymind (C++)'s generator writes, in its order.",
                "pub fn backward(",
                "    params: &mut Trainable,",
                "    input: &Input,",
                "    output: &Output,",
                "    arena: &Arena,",
                f"    deltas: &mut [{tv}; DELTA_SIZE],",
                f"    learning_rate: {tv},",
                ") {",
                "    let _ = (input, output, arena);"]
    backward += ["    " + x if x else x for x in body] + ["}"]
    return {"decls": decls, "chunks": chunks, "scales": scale_lines, "lines": lines, "backward": backward,
            "trained_bytes": trained_bytes}


def _flat_input(shapes, count):
    if shapes[-1][0] == "map":
        return f"input.as_flattened().as_flattened().first_chunk::<{count}>().expect(\"{count} values\")"
    return "input"


def _is_general_conv(layer: OnnxQuantizedLayer) -> bool:
    """A Conv record with dilation or groups (QConv2DGeneral), as tinymind
    (C++)'s code generator tells them apart."""
    g = layer.geometry or {}
    return layer.op_type == "Conv" and (g.get("DilationH", 1) != 1 or g.get("DilationW", 1) != 1
                                        or g.get("Groups", 1) != 1)


def _pool_pads(g) -> str:
    """The pad const parameters of a pooling layer: none when it is unpadded,
    so unpadded models generate the code they always did."""
    pads = [g.get(k, 0) for k in ("PadTop", "PadBottom", "PadLeft", "PadRight")]
    return "" if not any(pads) else ", " + ", ".join(str(int(v)) for v in pads)


# A body of one layer reads the input and writes the output, and needs no arena.
_UNUSED_ARENA = ["    let _ = arena; // one layer"]


def _unused_arena(body: list) -> list:
    return [] if any("arena" in line for line in body) else _UNUSED_ARENA


def a_or_an(word: str) -> str:
    return f"{'an' if word[0] in 'AEIOU' else 'a'} {word}"


def _field_names(layers) -> list:
    """The start of each layer's field names in `Trainable` and `Adaptation`: the layer's
    own name, as tinymind (C++)'s generator has it, in lower case. The number of a static
    is the layer's position, which another layer's name can contain."""
    names = []
    for i, layer in enumerate(layers):
        name = sanitize(layer.name).lower()
        if name[0].isdigit() or name in _RUST_KEYWORDS:
            name = f"layer_{name}"
        names.append(name if name not in names else f"{name}_{i}")
    return names


_RUST_KEYWORDS = frozenset(
    "as async await break const continue crate dyn else enum extern false fn for gen if impl in let loop match mod "
    "move mut pub ref return self static struct super trait true type unsafe use where while abstract become box do "
    "final macro override priv try typeof unsized virtual yield".split())


def _adaptation_lines(layers, adapted, adapt_info, shapes, step: int, out_zeros: str, calibrate_body: list,
                      adapted_body: list) -> list:
    """The test-time adaptation API of an arena module (emit_rust_module's
    adapt): tinymind (C++)'s ModelAdaptationTargets, ModelCalibration,
    ModelAdaptation, calibrate(), calibrationTargets(), initAdaptation(),
    resetAdaptation() and forwardAdapted(), one field per adapted layer named
    after it."""
    names = _field_names(layers)
    fields = []
    for i in adapted:
        tag, ty, dims, ch = adapt_info[i]
        fields.append((names[i], tag, ch, shapes[i][1], shapes[i][2], layers[i].name))

    def doc(name):
        return f"    /// `{name}`."

    lines = ["",
             "/// Every `ADAPT_PIXEL_STEP`-th output pixel feeds an adapted layer's statistics.",
             f"pub const ADAPT_PIXEL_STEP: usize = {step};",
             "/// The layers [`forward_adapted`] adapts, in model order.",
             f"pub const ADAPTED_LAYERS: [&str; {len(fields)}] = ["
             + ", ".join('"' + sanitize(name) + '"' for *_, name in fields) + "];",
             "",
             "/// Each adapted layer's clean-data statistics ([`calibration_targets`]).",
             "#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]",
             "pub struct AdaptationTargets {"]
    for f, _, ch, _, _, name in fields:
        lines += [doc(name), f"    pub {f}: QTtaTargets<{ch}>,"]
    lines += ["}", "",
              "/// What [`calibrate`] has measured so far, per adapted layer.",
              "#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]",
              "pub struct Calibration {"]
    for f, _, ch, oh, ow, name in fields:
        lines += [doc(name), f"    pub {f}: QTtaCalibrator<{ch}, {oh}, {ow}, ADAPT_PIXEL_STEP>,"]
    lines += ["}", "",
              "impl Calibration {",
              "    /// No frames yet.",
              "    pub const fn new() -> Self {",
              "        Self {"]
    lines += [f"            {f}: QTtaCalibrator::new()," for f, *_ in fields]
    lines += ["        }", "    }", "}", "",
              "/// The adapted layers' running statistics and adapted parameters, from",
              "/// [`init_adaptation`]; it borrows the targets.",
              "#[derive(Clone, Copy, Debug)]",
              "pub struct Adaptation<'a> {"]
    for f, _, ch, oh, ow, name in fields:
        lines += [doc(name), f"    pub {f}: QTtaAdapter<'a, {ch}, {oh}, {ow}, ADAPT_PIXEL_STEP>,"]
    lines += ["}", "",
              "/// Forget every frame [`calibrate`] has seen.",
              "pub fn reset_calibration(calib: &mut Calibration) {"]
    lines += [f"    calib.{f}.reset();" for f, *_ in fields]
    lines += ["}", "",
              "/// [`forward`] on a clean frame, adding it to the adapted layers' targets.",
              "pub fn calibrate(calib: &mut Calibration, input: &Input, arena: &mut Arena) -> Output {",
              f"    let mut out = {out_zeros};",
              "    let output = &mut out;"] + _unused_arena(calibrate_body) + calibrate_body + ["    out", "}", "",
              "/// The targets measured over every frame [`calibrate`] has seen.",
              "pub fn calibration_targets(calib: &Calibration) -> AdaptationTargets {",
              "    AdaptationTargets {"]
    lines += [f"        {f}: calib.{f}.targets," for f, *_ in fields]
    lines += ["    }", "}", "",
              "/// Start adapting from the shipped parameters, the running statistics at",
              "/// `targets`; the running statistics move by `2^-momentum_shift` of a frame's.",
              "pub fn init_adaptation(targets: &AdaptationTargets, momentum_shift: u32) -> Adaptation<'_> {",
              "    Adaptation {"]
    lines += [f"        {f}: QTtaAdapter::new({tag}.requantizers, {tag}.biases, &targets.{f}, momentum_shift),"
              for f, tag, *_ in fields]
    lines += ["    }", "}", "",
              "/// Back to the shipped parameters, the running statistics back to the targets.",
              "pub fn reset_adaptation(adapt: &mut Adaptation<'_>) {"]
    lines += [f"    adapt.{f}.reset();" for f, *_ in fields]
    lines += ["}", "",
              "/// [`forward`] on the adapted parameters. With `observe`, each adapted layer first",
              "/// folds this frame into its running statistics and updates its parameters (a",
              "/// scalar pass over every `ADAPT_PIXEL_STEP`-th output pixel); without it the",
              "/// frame runs on the parameters as they are, at `forward`'s cost, so observing",
              "/// one frame in N spreads that cost.",
              "pub fn forward_adapted(adapt: &mut Adaptation<'_>, input: &Input, arena: &mut Arena, observe: bool) -> Output {",
              f"    let mut out = {out_zeros};",
              "    let output = &mut out;"] + _unused_arena(adapted_body) + adapted_body + ["    out", "}"]
    return lines


def _uncertainty_lines(last, shape, wide: bool) -> list:
    """`model_uncertainty`, as tinymind (C++)'s generator writes
    modelUncertainty, after the checks its emit_model_header makes."""
    import numpy as np
    size = int(np.prod(shape[1:]))
    if last.op_type == "ArgMax" or size < 2:
        raise ValueError(f"{last.name}: uncertainty= needs an output of at least two class scores, "
                         f"not a {last.op_type} with {size} value(s)")
    softmax_out = last.op_type == "Softmax"
    score_t, score_max = ("u16", 65535) if wide else ("u8", 255)
    what = ("the largest probability turned around (`max_prob_uncertainty`)" if softmax_out else
            "the gap between the two largest outputs turned around (`margin_uncertainty`)")
    flat = "output" + ".as_flattened()" * (len(shape) - 2)
    fn = "max_prob_uncertainty" if softmax_out else "margin_uncertainty"
    return ["/// Uncertainty of an output (`tinymind::int8::uncertainty`), larger is less",
            f"/// certain, in [0, {score_max}]: {what}; and the class,",
            "/// the index of the largest output.",
            f"pub fn model_uncertainty(output: &Output) -> tinymind::int8::uncertainty::Prediction<{score_t}> {{",
            f"    tinymind::int8::uncertainty::{fn}({flat})",
            "}"]


def _reconstruction_parameters(layers, in_shape, shape, grids: tuple, detection: bool, excluded: bool) -> tuple:
    """The QReconstructionError of reconstruction=, (multiplier, input zero
    point, output zero point), after the checks tinymind (C++)'s
    emit_model_header makes. grids: (input scale, input zero point, output
    scale, output zero point); excluded: streaming or weights_blob."""
    import numpy as np
    cg = _codegen()
    out = layers[-1]
    if detection or out.op_type in ("Softmax", "ArgMax"):
        raise ValueError(f"{out.name}: reconstruction= needs an autoencoder, whose output copies its input, "
                         f"not a model that ends in a {out.op_type}")
    if excluded:
        raise ValueError("reconstruction compares a whole input with a whole output on grids known when the "
                         "code is generated; it excludes streaming and weights_blob")
    in_map, out_map = cg._reconstruction_maps(layers)
    in_size, out_size = int(np.prod(in_shape[1:])), int(np.prod(shape[1:]))
    if out_size != in_size or (in_map and out_map and tuple(in_map) != tuple(out_map)):
        raise ValueError(f"{out.name}: reconstruction= needs an output of the input's shape, not "
                         f"{out_map or out_size} for an input of {in_map or in_size}")
    in_scale, in_zp, out_scale, out_zp = grids
    return cg.reconstruction_multiplier(in_scale, out_scale), int(in_zp), int(out_zp)


def _reconstruction_lines(recon: tuple, in_shape, shape, wide: bool) -> list:
    """`RECONSTRUCTION` and `model_reconstruction_error`, as tinymind
    (C++)'s generator writes kModelReconstruction and
    modelReconstructionError."""
    multiplier, in_zp, out_zp = recon
    ty = f"tinymind::int8::QReconstructionError<{'i16' if wide else 'i8'}>"
    x, y = ("input" + ".as_flattened()" * (len(in_shape) - 2), "output" + ".as_flattened()" * (len(shape) - 2))
    return ["/// The grids `model_reconstruction_error` compares this autoencoder's input and",
            "/// output on.",
            f"pub const RECONSTRUCTION: {ty} = {ty.replace('<', '::<')} {{",
            f"    multiplier: {multiplier},",
            f"    input_zero_point: {in_zp},",
            f"    output_zero_point: {out_zp},",
            "};",
            "/// Reconstruction error of this autoencoder, larger is more anomalous: the root",
            "/// mean squared difference between the input given to `forward` and the output it",
            f"/// returned, in {'steps' if wide else '1/256 steps'} of the output grid (65535 at most).",
            "pub fn model_reconstruction_error(input: &Input, output: &Output) -> u16 {",
            f"    RECONSTRUCTION.score({x}, {y})",
            "}"]


def _indented(code, pad):
    return [pad + c if c else c for c in code]


@dataclass
class _ModuleWriter:
    """Writes one Rust module: emit_rust_module, whose arguments are the fields.

    `write` runs the steps in order. Every layer kind has a method in `WRITERS`, which adds the
    layer's statics to `decls`, its call to `body` (`forward` without the arena) and to `steps`
    (what the arena form is planned from). The methods named `..._lines` return a part of the
    module."""

    path: str
    name: str
    layers: list[OnnxQuantizedLayer]
    model_note: str
    int4_dense: bool
    int4_conv: bool
    activation_bits: int
    arena: bool
    source: str
    streaming: bool
    palette_bits: Optional[int]
    palette_per_channel: bool
    weights_blob: bool
    trainable: Optional[dict]
    train_value_type: str
    adapt: Optional[list]
    adapt_pixel_step: int
    overlap: object
    overlap_band_rows: int
    lut_palettes: bool
    fomo: Optional[int]
    uncertainty: bool
    row_stream: object
    reconstruction: bool
    input_dims: Optional[tuple]
    output_dims: Optional[tuple]

    def write(self):
        """Check the options, write the module and return what emit_rust_module returns."""
        self.check_options()
        self.check_training()
        self.check_layers()
        self.check_arena_options()
        self.start()
        for i, layer in enumerate(self.layers):
            self.write_layer(i, layer)
        self.type_output()
        self.finish_body()
        if self.arena:
            self.plan_arena()
        self.find_grids()
        lines = self.header_lines() + self.input_lines() + self.output_lines() + self.grid_lines()
        if self.arena:
            lines += self.plan_lines
        if self.stream is not None:
            lines += self.stream_lines()
        elif self.arena:
            lines += self.arena_lines()
        lines += self.decls
        if self.stateful:
            lines += self.state_lines()
        lines += self.helper_lines() + self.forward_lines()
        self.save(self.stage_notes(lines) if self.stage else lines)
        # What tinymind (C++)'s emit_model_header returns that a caller reads:
        # the arena plan, the row-streamed stage and the reconstruction error's
        # parameters.
        return types.SimpleNamespace(
            plan=self.plan if self.arena else None, row_stream=self.stage, reconstruction=self.recon,
            row_windows={j: _codegen().row_stream_window_rows(self.layers[j + 1]) for j in range(self.stage - 1)})

    @property
    def other_widths(self):
        """Whether the options ask for int16 activations or int4 weights."""
        return self.wide or self.int4_dense or self.int4_conv

    def check_options(self):
        """The widths, and which options exclude each other."""
        if self.source not in ("onnx", "tflite"):
            raise ValueError(f"source must be onnx or tflite, not {self.source!r}")
        # In Python True is the number 1, so fomo=True would quietly mean one detection.
        for option in ("fomo", "palette_bits", "overlap_band_rows", "activation_bits"):
            if isinstance(getattr(self, option), bool):
                raise ValueError(f"{option}= is a number, not True or False")

        if self.activation_bits not in (8, 16):
            raise ValueError(f"activation_bits must be 8 or 16, not {self.activation_bits}")
        # A 16x8 TFLite model's records (activation_bits 16 on the record) carry
        # their own int16 grids, clamps, biases (int64, or int32 with an int32
        # accumulator) and requantizers, used as they are (tinymind (C++)
        # v22.0's _emit_layer_16x8_native); its checks:
        self.native = any(l.activation_bits == 16 for l in self.layers)
        if self.native and not all(l.activation_bits == 16 for l in self.layers):
            raise ValueError("a model mixes int8 records with records of a 16x8 model")
        if self.native and self.activation_bits != 16:
            raise ValueError("the records are a 16x8 model's (int16 activations); generate them with "
                             "activation_bits=16")
        if self.native:
            for layer in self.layers:
                if layer.op_type not in ("Conv", "DepthwiseConv", "Dense", "MaxPool", "AvgPool2D", "Mean", "Add",
                                         "Softmax", "Sigmoid", "Tanh", "Relu"):
                    raise ValueError(f"{layer.name}: no 16x8 code generation for {layer.op_type}")
        _codegen().check_weighted_sums(self.layers)
        self.wide = self.activation_bits == 16
        if self.wide and (self.int4_dense or self.int4_conv):
            raise ValueError("int4 layers take int8 activations; int4_dense and int4_conv need activation_bits=8")
        if self.palette_bits is not None:
            # tinymind (C++)'s emit_model_header's checks, and streaming, which
            # this back end does not combine with palettes.
            if not 1 <= self.palette_bits <= 7:
                raise ValueError(f"palette_bits must be 1 to 7, not {self.palette_bits}")
            if self.other_widths:
                raise ValueError("palettized layers take int8 activations and replace the int8 weights; "
                                 "palette_bits excludes activation_bits=16, int4_dense and int4_conv")
            if self.streaming:
                raise ValueError("streaming covers int8 activations with int8 weights")
        if self.weights_blob and (self.other_widths or self.streaming):
            # tinymind (C++)'s emit_model_header's check.
            raise ValueError("weights_blob covers int8 activations with int8 or palettized weights; it excludes "
                             "activation_bits=16, int4_dense, int4_conv and streaming")
        if self.weights_blob and not self.arena:
            raise ValueError("weights_blob needs the arena option")

    def check_training(self):
        """The trainable and adapt options."""
        self.train = None
        if self.trainable is not None:
            # tinymind (C++)'s emit_model_header's check (its detection option
            # has no counterpart here), and the arena its backward() reads.
            if self.other_widths or self.palette_bits is not None or self.streaming or self.weights_blob:
                raise ValueError("trainable covers int8 activations and weights; it excludes activation_bits=16, "
                                 "int4_dense, int4_conv, palette_bits, streaming and weights_blob")
            if not self.arena:
                raise ValueError("trainable needs the arena option")
            _codegen().train_format(self.train_value_type)
            self.train = _codegen().plan_training(self.layers, self.trainable)
        self.adapted: list = []
        # tinymind (C++)'s emit_model_header's check on a softmax over a map
        # (FOMO's per-cell class scores), before its adapt checks.
        if any(l.op_type == "Softmax" and _codegen().softmax_rows(l) > 1 for l in self.layers) and (
                self.streaming or self.trainable is not None or self.adapt is not None or self.uncertainty):
            raise ValueError("a softmax over more than one row (per-pixel class scores, as FOMO's) excludes "
                             "streaming, trainable, adapt and uncertainty, which read one vector of class scores")
        if self.adapt is not None:
            # tinymind (C++)'s emit_model_header's checks, and the arena
            # forward_adapted runs in.
            if (self.other_widths or self.palette_bits is not None or self.streaming or self.weights_blob
                    or self.trainable is not None
                    or any(l.op_type in ("SVDF", "DetectionPostProcess") for l in self.layers)):
                raise ValueError("adapt covers int8 activations and weights; it excludes activation_bits=16, "
                                 "int4_dense, int4_conv, palette_bits, streaming, weights_blob, trainable, "
                                 "detection and an SVDF")
            if not self.arena:
                raise ValueError("adapt needs the arena option")
            self.adapted = _codegen().plan_adaptation(self.layers, self.adapt)
            if self.adapt_pixel_step < 1:
                raise ValueError("adapt_pixel_step must be at least 1")
            for i in self.adapted:
                g = self.layers[i].geometry
                pixels = g["OutputHeight"] * g["OutputWidth"]
                if (pixels + self.adapt_pixel_step - 1) // self.adapt_pixel_step < 2:
                    raise ValueError(f"{self.layers[i].name}: adaptation needs at least two sampled output pixels "
                                     f"({pixels} pixels, adapt_pixel_step {self.adapt_pixel_step}); "
                                     "one has no variance")
        self.adapt_info: dict = {}  # adapted layer -> (static, type, dims, channels)

    def check_layers(self):
        """What the options and the layer kinds allow together, and the palettized layers."""
        # tinymind (C++)'s emit_model_header's checks on the v21.0 records.
        if any(l.op_type == "ConvTranspose" for l in self.layers) and (self.wide or self.streaming):
            raise ValueError("a transposed convolution takes int8 activations; it excludes activation_bits=16 and "
                             "streaming")
        if any(_is_general_conv(l) for l in self.layers) and (
                self.wide or self.int4_conv or self.streaming or self.palette_bits is not None):
            raise ValueError("a dilated or grouped convolution (QConv2DGeneral) takes int8 activations and weights; "
                             "it excludes activation_bits=16, int4_conv, palette_bits and streaming")
        kinds = {l.op_type for l in self.layers}
        if "SVDF" in kinds and (self.wide or self.streaming or self.trainable is not None):
            # tinymind (C++)'s emit_model_header's check (its detection option has
            # no counterpart here: a detection step is a record, refused below).
            svdf = next(l for l in self.layers if l.op_type == "SVDF")
            raise ValueError(f"{svdf.name}: an SVDF keeps a state between calls; it takes int8 activations "
                             "and excludes activation_bits=16, streaming, trainable and detection")
        if "SVDF" in kinds and "DetectionPostProcess" in kinds:
            raise ValueError("an SVDF keeps a state between calls; it takes int8 activations and excludes "
                             "activation_bits=16, streaming, trainable and detection")
        # tinymind (C++)'s emit_model_header's check on its fomo option.
        self.fomo_grid = None
        if self.fomo is not None:
            out = self.layers[-1]
            g = out.geometry or {}
            if out.op_type != "Softmax" or "Height" not in g or self.wide:
                raise ValueError(f"{out.name}: fomo= needs an int8 model whose output is a softmax over the classes "
                                 f"of every cell of a [1, H, W, C] map, not a {out.op_type}")
            # The class count comes with the softmax's input shape (below, with
            # the C++'s message).
            self.fomo_grid = (int(g["Height"]), int(g["Width"]))
            if self.fomo < 1:
                raise ValueError(f"{out.name}: fomo= needs at least two classes (background first) and fomo >= 1")
        # The layers that run over palettized weights, as tinymind (C++)'s
        # emit_model_header picks them (layer_palettes, verbatim): every weight
        # layer with palette_bits, else those whose source stored their weights
        # LUT-compressed (TFLite Micro's DECODE), at the source's index width.
        self.palettes = _codegen().layer_palettes(
            self.layers, self.palette_bits, self.palette_per_channel,
            lut_ok=not (self.other_widths or self.streaming or self.weights_blob or self.trainable is not None
                        or self.adapt is not None or not self.lut_palettes))
        self.cg = _codegen() if (self.other_widths or self.palettes or self.weights_blob) else None
        self.act = "i16" if self.wide else "i8"
        if self.wide and not self.native:
            for layer in self.layers:
                if (layer.op_type in ("AvgPool2D", "Mean") or layer.lut is not None or layer.beta != 1.0
                        or (layer.act_min, layer.act_max) != (-128, 127)):
                    raise ValueError(f"{layer.name}: activation_bits=16 does not cover this record "
                                     "(a TFLite pool, mean, fixed-point activation table, softmax beta or "
                                     "fused-activation clamp)")

    def check_arena_options(self):
        """Streaming, overlapping buffers and row streaming."""
        self.stream = None
        if self.streaming:
            if not self.arena:
                raise ValueError("streaming needs the arena option")
            if self.other_widths:
                raise ValueError("streaming covers int8 activations with int8 weights")
            for i, layer in enumerate(self.layers):
                if any(j >= i for j in layer.sources):
                    raise ValueError(f"{layer.name}: reads a layer that runs after it")
            self.layers, self.stream = _codegen().plan_stream(self.layers)

        if self.overlap not in (True, False, "all"):
            raise ValueError(f"overlap must be True, False or 'all', not {self.overlap!r}")
        if self.overlap_band_rows < 1:
            raise ValueError("overlap_band_rows must be at least 1")
        if self.row_stream is not True and self.row_stream is not False and \
                not (isinstance(self.row_stream, int) and self.row_stream >= 2):
            raise ValueError(f"row_stream must be True, False or a layer count of at least 2, not {self.row_stream!r}")
        if self.row_stream is not False and not self.arena:
            raise ValueError("row_stream needs the arena option")

    def start(self):
        """What the layers add to."""
        self.output_index = ""  # what `forward` returns of the last layer's value, if not all of it
        self.uses_mean = set()  # the mean helpers the module calls: "mean", "mean_wide"
        self.softmax_cells_fn = None  # the per-cell softmax helper, when a softmax runs over a map
        self.stateful: list = []  # (State field, layer static, Rust type, zeros) per SVDF
        self.detection = None  # (anchors, max detections, box stride, class columns) of a final detection step
        self.flat_reads: dict = {}  # (reader, tensor) -> the shape a whole-tensor Concat reads it as
        self.stage = 0  # layers 0 to stage - 1 run as one row-streamed stage

        self.decls: list[str] = []
        self.body: list[str] = []
        self.layer_count = len(self.layers)
        self.shapes: dict[int, tuple] = {}  # value -> ("map", h, w, c) or ("vec", n); -1 is the input
        self.last_use = {self.layer_count - 1: self.layer_count}  # the last layer's value is returned
        for i, layer in enumerate(self.layers):
            for j in layer.sources:
                self.last_use[j] = i
        self.buffers: list[list] = []  # [shape, value it holds]
        self.buffer_of: dict[int, int] = {}  # map value -> buffer
        self.out_scale, self.out_zp = self.layers[-1].output_scale, self.layers[-1].output_zp
        # What each layer runs, for the arena form of forward: (layer, kind,
        # call, extra). Calls name their operands {x0} (source 0, typed), {x0flat}
        # (source 0 as a flat vector), {y} (the output, written).
        self.steps: list[tuple] = []
        self.weight_bytes = 0
        self.double_only: list[str] = []  # layers whose constants in the weight blob need two roundings
        self.decl_start: list[int] = []  # where each layer's statics start in decls (weights_blob)
        if self.stream is not None:
            # One frame in per call; plan_stream has checked every windowed read.
            self.shapes[-1] = ("vec", self.stream.frame_size[-1])
        else:
            readers = [layer for layer in self.layers if -1 in layer.sources]
            kinds = {layer.op_type for layer in readers}
            size = next((n for n in map(_codegen().input_size, readers) if n is not None), None)
            declared = _boundary_shape(self.input_dims)
            if size is None and declared is None:
                raise ValueError("no layer that reads the model's input gives its size, and neither does the model")
            # A model that flattens its input and only then reads it keeps a vector. One
            # that reads a map as another map, such as the rows of a dense layer on a
            # sequence, keeps the file's map.
            if (declared is not None and size in (None, math.prod(declared[1:]))
                    and (not kinds <= set(_SIZED_READERS) or ("Dense" in kinds and len(kinds) > 1)
                         or (self.arena and declared[0] == "map" and "Dense" not in kinds))):
                self.shapes[-1] = declared

    def ref(self, j: int) -> str:
        """A reference to value j."""
        if j < 0:
            return "input"
        return f"&b{self.buffer_of[j]}" if j in self.buffer_of else f"&v{j}"

    def val(self, j: int) -> str:
        """Value j as a place a method can be called on."""
        if j < 0:
            return "input"
        return f"b{self.buffer_of[j]}" if j in self.buffer_of else f"v{j}"

    def new_buffer(self, i: int, shape) -> str:
        for k, (held_shape, held) in enumerate(self.buffers):
            if held_shape == shape and self.last_use.get(held, self.layer_count) < i:
                self.buffers[k][1] = i
                self.buffer_of[i] = k
                return f"b{k}"
        self.buffers.append([shape, i])
        self.buffer_of[i] = len(self.buffers) - 1
        return f"b{len(self.buffers) - 1}"

    def reads(self, layer: OnnxQuantizedLayer, j: int, shape, what: str) -> None:
        import numpy as np

        if self.stream is not None and (j < 0 or j in self.stream.history):
            # A frame is a vector: a layer that reads one frame as a map needs a view of it.
            if j < 0 and self.shapes[j] != shape and math.prod(self.shapes[j][1:]) == math.prod(shape[1:]):
                self.flat_reads[(next(k for k, other in enumerate(self.layers) if other is layer), j)] = shape
            return
        if j < 0 and -1 not in self.shapes:
            self.shapes[-1] = shape
        if (self.arena and self.shapes[j] != shape
                and int(np.prod(self.shapes[j][1:])) == int(np.prod(shape[1:]))):
            # The arena views a tensor with its reader's dimensions (as
            # tinymind (C++)'s flat pointers do): only the count must agree.
            self.flat_reads[(next(k for k, other in enumerate(self.layers) if other is layer), j)] = shape
            return
        if self.shapes[j] != shape:
            raise ValueError(f"{layer.name}: {what} over {_shape_text(self.shapes[j]) or self.shapes[j]}, "
                             f"expected {_shape_text(shape)}")

    def read_input(self, i: int, in_dims) -> None:
        """Layer i reads the model's input with the dimensions in_dims, through a view
        where they are not the input's own."""
        shape = self.shapes.setdefault(-1, in_dims)
        if math.prod(shape[1:]) != math.prod(in_dims[1:]):
            raise ValueError(f"{self.layers[i].name}: reads the model's input {_shape_text(shape)} as "
                             f"{_shape_text(in_dims)}")
        if shape != in_dims:
            self.flat_reads[(i, -1)] = in_dims

    def label(self, j: int) -> str:
        return "the input" if j < 0 else f"`{self.layers[j].name}`"

    def write_layer(self, i, layer):
        """One layer's statics, its line of `forward` and its step for the arena form."""
        self.decl_start.append(len(self.decls))
        what = f"`{layer.name}` ({layer.op_type}, reads {' and '.join(self.label(j) for j in layer.sources)})"
        write = self.WRITERS.get(layer.op_type)
        if write is None:
            raise ValueError(f"{layer.name}: no Rust back end for {layer.op_type}")
        weights = write(self, i, layer, what)
        if weights is not None:
            self.write_weight_layer(i, layer, *weights)

    def write_conv(self, i, layer, what):
        """A convolution, a depthwise convolution or an average pool that runs as one.

        Returns what write_weight_layer needs: the static's name, type and dimensions, the
        argument of `forward` (a dense layer's only) and the output shape."""
        g = layer.geometry
        x = layer.sources[0]
        h, w, c = g["InputHeight"], g["InputWidth"], g["InputChannels"]
        kh, kw, sh, sw = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
        f, oh, ow = g["NumFilters"], g["OutputHeight"], g["OutputWidth"]
        pt, pb, pl, pr = g["PadTop"], g["PadBottom"], g["PadLeft"], g["PadRight"]
        self.reads(layer, x, ("map", h, w, c), "a convolution")
        pads = f"{pt}, {pb}, {pl}, {pr}"
        geometry = (f"stride {sh}x{sw}, padding {pt}/{pb}/{pl}/{pr} (top/bottom/left/right), "
                    f"{h}x{w}x{c} -> {oh}x{ow}x{f}")
        if _is_general_conv(layer):
            dh, dw, groups = g.get("DilationH", 1), g.get("DilationW", 1), g.get("Groups", 1)
            tag = f"CONV{i}"
            self.decls.append(f"/// {what}: {kh}x{kw} convolution, dilation {dh}x{dw}, {groups} group"
                              f"{'s' if groups != 1 else ''} of {c // groups} channel"
                              f"{'s' if c // groups != 1 else ''}, "
                              f"{geometry}.")
            # The TFLite parser writes a depthwise one's filters with one axis too many
            # when the input has one channel (tinymind (C++)'s array is flat).
            weight = layer.weight.reshape(f, kh, kw, c // groups)
            self.decls.append(f"static {tag}_WEIGHTS: {_rust_type(weight.shape)} = {_rust_nested(weight)};")
            ty, dims = "QConv2DGeneral", f"{c // groups}, {kh}, {kw}, {f}, {sh}, {sw}, {pads}, {dh}, {dw}, {groups}"
        elif layer.op_type == "Conv":
            # int16x8 has no separate pointwise type: there a 1x1 kernel is a
            # QConv2D like any other.
            pointwise = kh == kw == 1 and sh == sw == 1 and pt == pb == pl == pr == 0 and not self.wide
            tag = ("PW" if pointwise else "CONV") + str(i)
            self.decls.append(f"/// {what}: {kh}x{kw} {'pointwise ' if pointwise else ''}convolution, "
                              f"{geometry}.")
            if pointwise:
                self.decls.append(f"static {tag}_WEIGHTS: {_rust_type((f, c))} = "
                                  f"{_rust_nested(layer.weight[:, 0, 0, :])};")
                ty, dims = "QPointwiseConv2D", f"{c}, {f}"
            else:
                self.decls.append(f"static {tag}_WEIGHTS: {_rust_type((f, kh, kw, c))} = "
                                  f"{_rust_nested(layer.weight)};")
                ty, dims = "QConv2D", f"{c}, {kh}, {kw}, {f}, {sh}, {sw}, {pads}"
            if layer.per_channel:
                ty += "PerChannel"
        else:
            if layer.op_type == "DepthwiseConv":
                tag = f"DW{i}"
                self.decls.append(f"/// {what}: {kh}x{kw} depthwise convolution, {geometry}.")
            else:
                tag = f"AVGPOOL{i}"
                self.decls.append(f"/// {what}: {kh}x{kw} average pool, {geometry}. A depthwise "
                                  f"convolution\n/// whose taps all weigh {int(layer.weight.flat[0])}: its "
                                  "requantizer divides by the window and moves to\n/// the output's "
                                  "grid in one rounding (tinymind (C++)'s importer does the same).")
            self.decls.append(f"static {tag}_WEIGHTS: {_rust_type((c, kh, kw))} = {_rust_nested(layer.weight)};")
            ty, dims = "QDepthwiseConv2D", f"{c}, {kh}, {kw}, {sh}, {sw}, {pads}"
        new_shape = ("map", oh, ow, f)
        return tag, ty, dims, None, new_shape

    def write_conv_transpose(self, i, layer, what):
        """A transposed convolution (returns as write_conv)."""
        g = layer.geometry
        x = layer.sources[0]
        h, w, c = g["InputHeight"], g["InputWidth"], g["InputChannels"]
        kh, kw, sh, sw = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
        f, oh, ow = g["NumFilters"], g["OutputHeight"], g["OutputWidth"]
        pt, pl = g["PadTop"], g["PadLeft"]
        self.reads(layer, x, ("map", h, w, c), "a transposed convolution")
        tag = f"TCONV{i}"
        self.decls.append(f"/// {what}: {kh}x{kw} transposed convolution, stride {sh}x{sw}, leading padding "
                          f"{pt}/{pl} (top/left), {h}x{w}x{c} -> {oh}x{ow}x{f}.")
        self.decls.append(f"static {tag}_WEIGHTS: {_rust_type((f, kh, kw, c))} = {_rust_nested(layer.weight)};")
        ty, dims = "QConvTranspose2D", f"{c}, {kh}, {kw}, {f}, {sh}, {sw}, {pt}, {pl}"
        new_shape = ("map", oh, ow, f)
        return tag, ty, dims, None, new_shape

    def write_dense(self, i, layer, what):
        """A fully connected layer (returns as write_conv)."""
        g = layer.geometry
        x = layer.sources[0]
        n_in, n_out = g["NumInputs"], g["NumOutputs"]
        if x < 0 and -1 not in self.shapes:
            self.shapes[-1] = ("vec", n_in)
        s = self.shapes[x]
        if s[0] == "map" and s[1] * s[2] * s[3] == n_in:
            # Weight columns are in NHWC order already (parse_onnx_model).
            arg = (f"{self.val(x)}.as_flattened().as_flattened()"
                   f".first_chunk::<{n_in}>().expect(\"{n_in} values\")")
        else:
            self.reads(layer, x, ("vec", n_in), "a dense layer")
            arg = self.ref(x)
        tag = f"FC{i}"
        self.decls.append(f"/// {what}: fully connected, {n_in} -> {n_out}.")
        self.decls.append(f"static {tag}_WEIGHTS: {_rust_type((n_out, n_in))} = {_rust_nested(layer.weight)};")
        ty, dims = ("QDensePerChannel" if layer.per_channel else "QDense"), f"{n_in}, {n_out}"
        new_shape = ("vec", n_out)
        return tag, ty, dims, arg, new_shape

    def write_max_pool(self, i, layer, what):
        """A max pool."""
        g = layer.geometry
        x = layer.sources[0]
        h, w, c = g["InputHeight"], g["InputWidth"], g["InputChannels"]
        kh, kw, sh, sw = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
        oh, ow = g["OutputHeight"], g["OutputWidth"]
        self.reads(layer, x, ("map", h, w, c), "a max pool")
        tag = f"MAXPOOL{i}"
        pads = _pool_pads(g)
        padding = (f", padding {g['PadTop']}/{g['PadBottom']}/{g['PadLeft']}/{g['PadRight']} "
                   "(top/bottom/left/right; a padded tap is no tap)") if pads else ""
        self.decls.append(f"/// {what}: {kh}x{kw} max pool, stride {sh}x{sw}{padding}, {h}x{w}x{c} -> "
                          f"{oh}x{ow}x{c}.")
        self.decls.append(f"static {tag}: QMaxPool2D<{kh}, {kw}, {sh}, {sw}{pads}> = QMaxPool2D;\n")
        self.shapes[i] = ("map", oh, ow, c)
        out = self.new_buffer(i, self.shapes[i])
        self.body.append(f"    {tag}.forward({self.ref(x)}, &mut {out});")
        self.steps.append((i, "into", f"{tag}.forward({{x0}}, {{y}})", None))

    def write_pad(self, i, layer, what):
        """A pad."""
        g = layer.geometry
        x = layer.sources[0]
        if self.wide:
            raise ValueError(f"{layer.name}: activation_bits=16 does not cover a Pad")
        h, w, c = g["InputHeight"], g["InputWidth"], g["InputChannels"]
        pt, pb, pl, pr = g["PadTop"], g["PadBottom"], g["PadLeft"], g["PadRight"]
        pcf, pcb = g["PadChannelFront"], g["PadChannelBack"]
        self.reads(layer, x, ("map", h, w, c), "a pad")
        oh, ow, oc = h + pt + pb, w + pl + pr, c + pcf + pcb
        tag = f"PAD{i}"
        params = f"{pt}, {pb}, {pl}, {pr}" + (f", {pcf}, {pcb}" if pcf or pcb else "")
        method = "forward_channels" if pcf or pcb else "forward"
        self.decls.append(f"/// {what}: padding {pt}/{pb}/{pl}/{pr} (top/bottom/left/right)"
                          + (f" and {pcf}/{pcb} channels (front/back)" if pcf or pcb else "")
                          + f" of {g['PadValue']}, {h}x{w}x{c} -> {oh}x{ow}x{oc}.")
        self.decls.append(f"static {tag}: QPad2D<{params}> = QPad2D {{ pad_value: {g['PadValue']} }};\n")
        self.shapes[i] = ("map", oh, ow, oc)
        out = self.new_buffer(i, self.shapes[i])
        self.body.append(f"    {tag}.{method}({self.ref(x)}, &mut {out});")
        self.steps.append((i, "into", f"{tag}.{method}({{x0}}, {{y}})", None))

    def write_average(self, i, layer, what):
        """An average pool or a mean."""
        g = layer.geometry
        x = layer.sources[0]
        h, w, c = g["InputHeight"], g["InputWidth"], g["InputChannels"]
        self.reads(layer, x, ("map", h, w, c), "an average" if layer.op_type == "Mean" else "an average pool")
        if layer.op_type == "Mean":
            acc, mult, shift = _codegen()._mean_arith(layer, 16 if self.native else 8)
            mean = "mean" if acc == "int32_t" else "mean_wide"
            self.uses_mean.add(mean)
            tag = f"MEAN{i}"
            self.decls.append(f"/// {what}: TFLite's integer MEAN over height and width, {h}x{w}x{c} -> "
                              f"1x1x{c}: per channel the sum of x - ({layer.input_zp}) through one requantizer "
                              f"whose multiplier folds in 1/{h * w}."
                              + (" The sum could pass an i32, as TFLite Micro's does, so it is an i64."
                                 if mean == "mean_wide" else ""))
            if self.native:
                # TFLite Micro's int16 MEAN: the int32 sum through a
                # 32-bit requantizer (zero points 0).
                self.decls.append(f"static {tag}_REQUANTIZER: Requantizer32 = "
                                  f"{_rq_literal(mult, shift, 0, layer.act_min, layer.act_max, 'Requantizer32')};\n")
            else:
                self.decls.append(f"static {tag}_REQUANTIZER: Requantizer = "
                                  f"{_rq_literal(mult, shift, layer.output_zp, layer.act_min, layer.act_max)};\n")
            call = f"{mean}({{x0}}, {layer.input_zp}, &{tag}_REQUANTIZER, &mut {{y}}[0][0])"
            self.shapes[i] = ("map", 1, 1, c)
        else:
            kh, kw, sh, sw = g["KernelHeight"], g["KernelWidth"], g["StrideH"], g["StrideW"]
            oh, ow = g["OutputHeight"], g["OutputWidth"]
            tag = f"AVGPOOL{i}"
            clamp = f"qmin: {layer.act_min}, qmax: {layer.act_max}"
            self.shapes[i] = ("map", oh, ow, c)
            pads = _pool_pads(g)
            if kh == h and kw == w and not pads:
                self.decls.append(f"/// {what}: global average pool, {h}x{w}x{c} -> 1x1x{c}.")
                self.decls.append(f"static {tag}: QGlobalAvgPool2D = QGlobalAvgPool2D {{ {clamp} }};\n")
                call = f"{tag}.forward({{x0}}, &mut {{y}}[0][0])"
            else:
                padding = (f", padding {g['PadTop']}/{g['PadBottom']}/{g['PadLeft']}/{g['PadRight']} "
                           "(top/bottom/left/right; a padded tap is no tap)") if pads else ""
                self.decls.append(f"/// {what}: {kh}x{kw} average pool, stride {sh}x{sw}{padding}, {h}x{w}x{c} -> "
                                  f"{oh}x{ow}x{c}.")
                self.decls.append(f"static {tag}: QAvgPool2D<{kh}, {kw}, {sh}, {sw}{pads}> = "
                                  f"QAvgPool2D {{ {clamp} }};\n")
                out = self.new_buffer(i, self.shapes[i])
                self.body.append(f"    {tag}.forward({self.ref(x)}, &mut {out});")
                self.steps.append((i, "into", f"{tag}.forward({{x0}}, {{y}})", None))
                return
        out = self.new_buffer(i, self.shapes[i])
        self.body.append(f"    {call.replace('{x0}', self.ref(x)).replace('{y}', out)};")
        self.steps.append((i, "into", call, None))

    def write_elementwise_pair(self, i, layer, what):
        """Two operands, element by element, the second one perhaps a constant or broadcast."""
        import numpy as np

        g = layer.geometry
        x = layer.sources[0]
        if self.wide and layer.op_type in ("Sub", "Maximum", "Minimum", "PRelu"):
            raise ValueError(f"{layer.name}: activation_bits=16 does not cover a {layer.op_type}")
        y = layer.sources[1] if len(layer.sources) > 1 else None
        # A broadcast operand does not have the dimensions of the other one, which is the input.
        size = (g or {}).get("Size")
        if x >= 0:
            shape = self.shapes[x]
        elif y is not None and y >= 0 and size in (None, int(np.prod(self.shapes[y][1:]))):
            shape = self.shapes[y]
        elif -1 in self.shapes:
            shape = self.shapes[-1]
        else:
            raise ValueError(f"{layer.name}: {a_or_an(layer.op_type)} reads the model's input first, and the model does "
                             "not give the input's dimensions")
        size = int(np.prod(shape[1:]))
        nb = (g or {}).get("BroadcastSize", size)
        broadcast = nb != size or layer.weight is not None
        self.reads(layer, x, shape, a_or_an(layer.op_type))
        if y is not None:
            if broadcast:
                if y < 0 or int(np.prod(self.shapes[y][1:])) != nb:
                    raise ValueError(f"{layer.name}: the broadcast operand of {a_or_an(layer.op_type)} must be a "
                                     f"layer's output of {nb} values")
            else:
                self.reads(layer, y, shape, a_or_an(layer.op_type))
        tag = f"{layer.op_type.upper()}{i}"
        const_b = None
        if layer.weight is not None:
            const_b = f"{tag}_ALPHA" if layer.op_type == "PRelu" else f"{tag}_B"
            vals = [int(v) for v in layer.weight.reshape(-1)]
            if len(vals) != nb:
                raise ValueError(f"{layer.name}: a constant operand of {len(vals)} values, expected {nb}")
            self.decls.append(f"/// `{layer.name}`'s constant operand, on the grid (scale "
                              f"{_f32_literal(layer.input_b_scale)}, zero point {layer.input_b_zp}).")
            self.decls.append(f"static {const_b}: [i8; {nb}] = {_rust_nested(np.array(vals))};")
            # tinymind (C++) counts a constant operand in kModelWeightBytes.
            self.weight_bytes += len(vals)
        b_text = ("a scalar" if nb == 1 else f"{nb} values") + (" (a constant)" if const_b else "")
        if layer.op_type == "Sub":
            (ma, sa), (mb, sb), (mo, so) = build_qadd_params(layer.input_scale, layer.input_b_scale,
                                                             layer.output_scale)
            reversed_ = bool(g.get("Reversed"))
            if broadcast or reversed_:
                ty = f"QSubBroadcast<{'true' if reversed_ else 'false'}>"
                how = (f"{b_text} minus it, repeated over it" if reversed_
                       else f"minus {b_text}, repeated over it")
            else:
                ty, how = "QSub", "elementwise difference"
            self.decls.append(f"/// {what}: {how}, {_shape_text(shape)}; parameters as tinymind "
                              "(C++)'s\n/// buildQAddParams builds them (TFLite prepares SUB as ADD).")
            self.decls.append(f"static {tag}: {ty} = {ty.split('<')[0]} {{ input_a_zero_point: {layer.input_zp}, "
                              f"input_b_zero_point: {layer.input_b_zp}, left_shift: 20, input_a_multiplier: {ma}, "
                              f"input_a_shift: {sa}, input_b_multiplier: {mb}, input_b_shift: {sb}, "
                              f"output_requantizer: "
                              f"{_rq_literal(mo, so, layer.output_zp, layer.act_min, layer.act_max)} "
                              "};\n")
        elif layer.op_type in ("Maximum", "Minimum"):
            maximum = layer.op_type == "Maximum"
            ty = f"QMinMaxBroadcast<{'true' if maximum else 'false'}>"
            how = ("larger" if maximum else "smaller") + (f" of each value and {b_text}" if broadcast
                                                           else " of the two, elementwise")
            self.decls.append(f"/// {what}: the {how}, {_shape_text(shape)} (one grid, so the stored values "
                              "compare).")
            self.decls.append(f"static {tag}: {ty} = QMinMaxBroadcast;\n")
        elif layer.op_type == "PRelu":
            if const_b is None:
                raise ValueError(f"{layer.name}: a PRelu needs a constant alpha")
            pos = _rq_literal(layer.multipliers[0], layer.shifts[0], layer.output_zp)
            neg = _rq_literal(layer.multipliers[1], layer.shifts[1], layer.output_zp)
            self.decls.append(f"/// {what}: PReLU, slopes from {b_text} (zero point {layer.input_b_zp}), "
                              f"{_shape_text(shape)}.")
            self.decls.append(f"static {tag}: QPRelu = QPRelu {{ input_zero_point: {layer.input_zp}, "
                              f"alpha_zero_point: {layer.input_b_zp}, positive: {pos}, negative: {neg} }};\n")
        elif layer.op_type == "Mul":
            if self.wide:
                raise ValueError(f"{layer.name}: activation_bits=16 does not cover a Mul")
            if g["Size"] != size:
                raise ValueError(f"{layer.name}: a Mul of {g['Size']} values over {_shape_text(shape)}")
            rq = _rq_literal(layer.multipliers[0], layer.shifts[0], layer.output_zp, layer.act_min,
                             layer.act_max)
            ty = "QMulBroadcast" if broadcast else "QMul"
            how = (f"times {b_text}, repeated over it" if broadcast else "elementwise product")
            self.decls.append(f"/// {what}: {how}, {_shape_text(shape)}.")
            self.decls.append(f"static {tag}: {ty} = {ty} {{ input_a_zero_point: {layer.input_zp}, "
                              f"input_b_zero_point: {layer.input_b_zp}, requantizer: {rq} }};\n")
        elif self.wide:
            if broadcast:
                raise ValueError(f"{layer.name}: activation_bits=16 does not cover a broadcast or constant Add")
            if self.native:
                # The record's own grids and clamp (zero points 0).
                a = self.cg.qadd_params(layer.input_scale, layer.input_b_scale, layer.output_scale, left_shift=15)
                go = self.cg.Grid16(layer.output_scale, layer.act_min, layer.act_max)
            else:
                ga, gb = self.cg.int16_grid(layer.input_scale, layer.input_zp), self.cg.int16_grid(layer.input_b_scale,
                                                                                        layer.input_b_zp)
                go = self.cg.int16_grid(layer.output_scale, layer.output_zp)
                a = self.cg.qadd_params(ga.scale, gb.scale, go.scale, left_shift=15)
            self.decls.append(f"/// {what}: elementwise sum, {_shape_text(shape)}; TFLite's int16 ADD.")
            self.decls.append(f"static {tag}: QAdd = QAdd {{ input_a_zero_point: 0, input_b_zero_point: 0, "
                              f"left_shift: 15, input_a_multiplier: {a['input_a_multiplier']}, "
                              f"input_a_shift: {a['input_a_shift']}, input_b_multiplier: {a['input_b_multiplier']}, "
                              f"input_b_shift: {a['input_b_shift']}, output_requantizer: "
                              + _rq_literal(a['output_multiplier'], a['output_shift'], 0, go.qmin, go.qmax,
                                            "Requantizer32") + " };\n")
        else:
            (ma, sa), (mb, sb), (mo, so) = build_qadd_params(layer.input_scale, layer.input_b_scale,
                                                             layer.output_scale)
            ty = "QAddBroadcast" if broadcast else "QAdd"
            how = f"plus {b_text}, repeated over it" if broadcast else "elementwise sum"
            self.decls.append(f"/// {what}: {how}, {_shape_text(shape)}; parameters as tinymind "
                              "(C++)'s\n/// buildQAddParams builds them.")
            self.decls.append(f"static {tag}: {ty} = {ty} {{ input_a_zero_point: {layer.input_zp}, "
                              f"input_b_zero_point: {layer.input_b_zp}, left_shift: 20, input_a_multiplier: {ma}, "
                              f"input_a_shift: {sa}, input_b_multiplier: {mb}, input_b_shift: {sb}, "
                              f"output_requantizer: "
                              f"{_rq_literal(mo, so, layer.output_zp, layer.act_min, layer.act_max)} "
                              "};\n")
        self.shapes[i] = shape
        if shape[0] == "map":
            out = self.new_buffer(i, shape)
        else:
            out = f"v{i}"
            self.body.append(f"    let mut {out} = {_zeros(shape[1:], self.act)};")
        b_ref = f"&{const_b}" if const_b else self.ref(y)
        self.body.append(f"    {tag}.forward({self.ref(x)}, {b_ref}, &mut {out});")
        self.steps.append((i, "add", tag, const_b))

    def write_concat(self, i, layer, what):
        """A concatenation along the channels."""
        import numpy as np

        g = layer.geometry
        if self.wide:
            raise ValueError(f"{layer.name}: activation_bits=16 does not cover a Concat")
        chans, out_c = g["InputChannels"], g["OutputChannels"]
        if len(chans) != len(layer.sources) or sum(chans) != out_c:
            raise ValueError(f"{layer.name}: a Concat of {chans} channels into {out_c}")
        if g["Pixels"] == 1 and not all(self.shapes.get(j) == ("map", 1, 1, c)
                                        for j, c in zip(layer.sources, chans)):
            # A join along the anchors of [1, N, k] tensors (TFLite's
            # CONCATENATION along axis 1 of an SSD's heads): each input
            # whole, read as a 1 x 1 x (N k) map.
            if not self.arena:
                raise ValueError(f"{layer.name}: a concatenation of whole tensors needs the arena option")
            for j, c in zip(layer.sources, chans):
                if j not in self.shapes or int(np.prod(self.shapes[j][1:])) != c:
                    raise ValueError(f"{layer.name}: input {self.label(j)} does not hold {c} values")
                self.flat_reads[(i, j)] = ("map", 1, 1, c)
        if self.arena:
            # An input of another shape holding its channels for every
            # pixel (a channel slice, H*W x C x 1) is viewed on the
            # concatenation's pixel grid, as tinymind (C++)'s flat
            # pointers read it.
            hw = next(((s_[1], s_[2]) for s_ in (self.shapes.get(j) for j in layer.sources)
                       if s_ is not None and s_[0] == "map" and s_[1] * s_[2] == g["Pixels"]),
                      (1, g["Pixels"]))
            for j, c in zip(layer.sources, chans):
                if (j in self.shapes and (i, j) not in self.flat_reads and self.shapes[j] != ("map", *hw, c)
                        and int(np.prod(self.shapes[j][1:])) == g["Pixels"] * c):
                    self.flat_reads[(i, j)] = ("map", *hw, c)
        first = self.shapes.get(layer.sources[0])
        if (i, layer.sources[0]) in self.flat_reads:
            first = self.flat_reads[(i, layer.sources[0])]
        if first is None or first[0] != "map" or first[1] * first[2] != g["Pixels"]:
            raise ValueError(f"{layer.name}: only a channel Concat of feature maps is supported")
        h, w = first[1], first[2]
        tag = f"CONCAT{i}"
        self.decls.append(f"/// {what}: channel concatenation, {' + '.join(str(c) for c in chans)} -> {out_c} "
                          f"channels over {h}x{w}; an input on the output's grid is copied, any other "
                          "rescaled.")
        offset = 0
        for k, (j, c, sc, zp) in enumerate(zip(layer.sources, chans, g["InputScales"], g["InputZeroPoints"])):
            if (i, j) not in self.flat_reads:
                self.reads(layer, j, ("map", h, w, c), "a Concat")
            if _f32(sc) == _f32(layer.output_scale) and int(zp) == int(layer.output_zp):
                self.decls.append(f"static {tag}_{k}: QConcatSlice<{offset}> = QConcatSlice;")
            else:
                m, sh = quantize_multiplier(float(sc) / float(layer.output_scale))
                self.decls.append(f"static {tag}_{k}: QConcatSliceRequantized<{offset}> = QConcatSliceRequantized "
                                  f"{{ input_zero_point: {int(zp)}, requantizer: "
                                  f"{_rq_literal(m, sh, layer.output_zp, -128, 127)} }};")
            offset += c
        self.decls[-1] += "\n"
        self.shapes[i] = ("map", h, w, out_c)
        out = self.new_buffer(i, self.shapes[i])
        for k, j in enumerate(layer.sources):
            self.body.append(f"    {tag}_{k}.forward({self.ref(j)}, &mut {out});")
        self.steps.append((i, "concat", tag, len(layer.sources)))

    def write_softmax(self, i, layer, what):
        """A softmax, over one vector or per cell of a map."""
        x = layer.sources[0]
        s = self.shapes.get(x)
        rows = _codegen().softmax_rows(layer)
        # A softmax over a map normalizes each pixel's channels (FOMO's
        # per-cell class scores): tinymind (C++)'s
        # QSoftmaxFixedPoint1D<Rows, C>, one row per pixel.
        cells = s is not None and s[0] == "map" and rows == s[1] * s[2]
        if s is None or not (cells or (s[0] == "vec" and rows == 1)):
            raise ValueError(f"{layer.name}: only a softmax over a vector or over the channels of every pixel "
                             "of a map is supported")
        if s[-1] >= 512:
            raise ValueError(f"{layer.name}: QSoftmax takes at most 511 logits")
        if i != self.layer_count - 1:
            raise ValueError(f"{layer.name}: a softmax is supported only as the last layer")
        if self.fomo is not None and s[-1] < 2:
            raise ValueError(f"{layer.name}: fomo= needs at least two classes (background first) and "
                             "fomo >= 1")
        tag = f"SOFTMAX{i}"
        self.shapes[i] = s
        over = f"the {s[3]} classes of each of the {s[1]}x{s[2]} cells" if cells else f"{s[1]} logits"
        if self.wide:
            if self.native:
                # TFLite Micro's int16 softmax: its float-built tables.
                mult, shift = self.cg.softmax16_params(layer.input_scale, layer.beta)
                fwd = "forward_micro"
                self.decls.append(f"/// {what}: TFLite Micro's int16 softmax over {over}, output on the "
                                  "2^-15 grid.")
            else:
                mult, shift = self.cg.softmax16_params(self.cg.int16_grid(layer.input_scale, layer.input_zp).scale)
                fwd = "forward"
                self.decls.append(f"/// {what}: TFLite's int16 softmax over {over}, output on the 2^-15 grid.")
            self.decls.append(f"static {tag}: QSoftmax = QSoftmax {{ input_multiplier: {mult}, "
                              f"input_shift: {shift} }};\n")
            self.out_scale, self.out_zp = self.cg.SOFTMAX16_OUTPUT_SCALE, 0
            if cells:
                self.softmax_cells_fn = _softmax_cells(self.act, f"softmax.{fwd}(row, out);")
                call = f"softmax_cells(&{tag}, {{x0}}, {{y}})"
                out = self.new_buffer(i, s)
                self.body.append(f"    softmax_cells(&{tag}, {self.ref(x)}, &mut {out});")
            else:
                call = f"{tag}.{fwd}({{x0}}, {{y}})"
                self.body.append(f"    let mut v{i} = {_zeros(s[1:], self.act)};")
                self.body.append(f"    {tag}.{fwd}({self.ref(x)}, &mut v{i});")
            self.steps.append((i, "into", call, None))
            return
        double, single = ("QSoftmax {{ input_multiplier: {}, input_left_shift: {}, diff_min: {} }}".format(
            *build_softmax(layer.input_scale, layer.beta, once)) for once in (False, True))
        self.decls.append(f"/// {what}: softmax over {over}, output on the 1/256 grid.")
        self.decls.append(f"static {tag}: QSoftmax = {self.per_rounding(layer, double, single)};\n")
        self.out_scale, self.out_zp = 1.0 / 256.0, -128
        if cells:
            self.softmax_cells_fn = _softmax_cells(self.act, "softmax.forward(row, out);")
            out = self.new_buffer(i, s)
            self.body.append(f"    softmax_cells(&{tag}, {self.ref(x)}, &mut {out});")
            self.steps.append((i, "into", f"softmax_cells(&{tag}, {{x0}}, {{y}})", None))
        else:
            self.body.append(f"    let mut v{i} = {_zeros(s[1:], self.act)};")
            self.body.append(f"    {tag}.forward({self.ref(x)}, &mut v{i});")
            self.steps.append((i, "into", f"{tag}.forward({{x0}}, {{y}})", None))

    def per_rounding(self, layer, double, single):
        """Rust for a constant that depends on how the program rounds its
        rescaling (`int8::SINGLE_ROUNDING`); the plain text where it does not."""
        if double == single:
            return double
        if self.weights_blob:
            # A blob holds one set of constants, those of the default.
            self.double_only.append(layer.name)
            return double
        return f"if SINGLE_ROUNDING {{ {single} }} else {{ {double} }}"

    def write_activation(self, i, layer, what):
        """An activation function, applied in place where its input is not read again."""
        import numpy as np

        x = layer.sources[0]
        if (layer.op_type in ("HardSwish", "HardSigmoid", "Gelu", "LeakyRelu", "Elu", "Lookup")
                and layer.lut is None):
            raise ValueError(f"{layer.name}: a {layer.op_type} needs the parser's table")
        if self.wide and layer.op_type in ("LeakyRelu", "Elu", "Lookup"):
            raise ValueError(f"{layer.name}: activation_bits=16 does not cover a {layer.op_type}")
        if x not in self.shapes:
            raise ValueError(f"{layer.name}: reads the model's input first, and the model does not give the "
                             "input's dimensions")
        if layer.op_type == "Relu":
            # A native 16x8 Relu is max(x, 0) as the C++ writes it, which
            # does not look at the grids.
            if not self.native and (np.float32(layer.input_scale) != np.float32(layer.output_scale)
                                    or layer.input_zp != layer.output_zp):
                raise ValueError(f"{layer.name}: a Relu that requantizes is not supported")

            if self.wide:
                def fn(v):
                    return f"({v}).max(0)"
            else:
                def fn(v):
                    return f"qrelu({v}, {layer.input_zp})"
        elif self.native:
            # TFLite Micro's int16 LOGISTIC / TANH, the record's
            # multiplier and shift (C++ qSigmoidInt16 / qTanhInt16).
            fname = "sigmoid_int16" if layer.op_type == "Sigmoid" else "tanh_int16"
            m16, s16 = layer.multipliers[0], layer.shifts[0]

            def fn(v, fname=fname, m16=m16, s16=s16):
                return f"{fname}({v}, InputRescale {{ multiplier: {m16}, shift: {s16} }})"
        elif self.wide:
            tag = f"{layer.op_type.upper()}{i}_LUT"
            gin = self.cg.int16_grid(layer.input_scale, layer.input_zp)
            gout = self.cg.int16_grid(layer.output_scale, layer.output_zp)
            lut = [max(gout.qmin, min(gout.qmax, v))
                   for v in self.cg.activation_lut16(layer.op_type, gin.scale, 0, gout.scale)]
            self.decls.append(f"/// {what}: {layer.op_type.lower()} as a 513-entry interpolated int16 table.")
            self.decls.append(f"static {tag}: [i16; LUT_SIZE] = {_rust_nested(np.array(lut))};\n")

            def fn(v, tag=tag):
                return f"apply_lut({v}, &{tag})"
        else:
            tag = f"{layer.op_type.upper()}{i}_LUT"
            single = None
            if layer.lut is not None:
                lut = [int(v) for v in layer.lut]
                single = lut if layer.lut_single is None else [int(v) for v in layer.lut_single]
                for values in (lut, single):
                    if len(values) != 256 or any(v < -128 or v > 127 for v in values):
                        raise ValueError(f"{layer.name}: a lookup table needs 256 int8 entries")
                how = {"Gelu": "the table TensorFlow Lite's int8 GELU kernel builds",
                       "LeakyRelu": "TFLite Micro's LEAKY_RELU results, as a table",
                       "Elu": "a table of the results of the float ELU the model file has",
                       "Lookup": "a table that requantizes it"}.get(
                    layer.op_type, "TFLite Micro's fixed-point results, as a table")
            else:
                lut = build_lut(layer.op_type, layer.input_scale, layer.input_zp,
                                layer.output_scale, layer.output_zp)
                how = "a table"
            self.decls.append(f"/// {what}: {layer.op_type.lower()} as {how} from the input grid "
                              f"(scale {_f32_literal(layer.input_scale)}, zero point {layer.input_zp}) to "
                              f"the output's ({_f32_literal(layer.output_scale)}, {layer.output_zp}).")
            table = self.per_rounding(layer, *(_rust_nested(np.array(v)) for v in (lut, single or lut)))
            self.decls.append(f"static {tag}: [i8; LUT_SIZE] = {table};\n")

            def fn(v, tag=tag):
                return f"apply_lut({v}, &{tag})"
        self.shapes[i] = self.shapes[x]
        self.steps.append((i, "elementwise", None, fn))
        if self.shapes[x][0] == "vec":
            self.body.append(f"    let v{i} = {self.val(x)}.map(|x| {fn('x')});")
            return
        if x >= 0 and self.last_use[x] == i and x in self.buffer_of:  # the input dies here: rewrite its buffer
            k = self.buffer_of[x]
            self.buffers[k][1] = i
            self.buffer_of[i] = k
            out = f"b{k}"
        else:
            out = self.new_buffer(i, self.shapes[i])
            self.body.append(f"    {out}.copy_from_slice({self.ref(x)});")
        self.body.append(f"    for x in {out}.as_flattened_mut().as_flattened_mut() {{")
        self.body.append(f"        *x = {fn('*x')};")
        self.body.append("    }")

    def write_layout(self, i, layer, what):
        """A resize, a transpose or a batch matrix multiply, which read their inputs through the arena's views."""
        import numpy as np

        g = layer.geometry
        x = layer.sources[0]
        # TFLite's layout layers (tinymind (C++) v24.0): each reads its
        # inputs with its own dimensions, through the arena's views.
        if not self.arena:
            raise ValueError(f"{layer.name}: a {layer.op_type} needs the arena option")
        if self.wide:
            raise ValueError(f"{layer.name}: activation_bits=16 does not cover a {layer.op_type}")
        if layer.op_type == "BatchMatMul":
            b_, m_, k_, n_ = g["Batches"], g["M"], g["K"], g["N"]
            lb = 1 if g["LhsBroadcast"] else b_
            rb = 1 if g["RhsBroadcast"] else b_
            lhs_dims = ("map", lb, *((k_, m_) if g["AdjX"] else (m_, k_)))
            rhs_dims = ("map", rb, *((n_, k_) if g["AdjY"] else (k_, n_)))
            operands = [(layer.sources[0], lhs_dims)]
            if layer.weight is None:
                operands.append((layer.sources[1], rhs_dims))
            out_shape = ("map", b_, m_, n_)
        elif layer.op_type == "Transpose":
            count = math.prod(g[f"D{k}"] for k in range(4))
            operands, out_shape = [(x, ("vec", count))], ("vec", count)
        else:
            operands = [(x, ("map", g["InputHeight"], g["InputWidth"], g["InputChannels"]))]
            out_shape = ("map", g["OutputHeight"], g["OutputWidth"], g["InputChannels"])
        for j, in_dims in operands:
            if j < 0:
                self.read_input(i, in_dims)
            else:
                if j not in self.shapes or int(np.prod(self.shapes[j][1:])) != int(np.prod(in_dims[1:])):
                    raise ValueError(f"{layer.name}: {self.label(j)} does not hold "
                                     f"{int(np.prod(in_dims[1:]))} values")
                if self.shapes[j] != in_dims:
                    self.flat_reads[(i, j)] = in_dims
        if layer.op_type == "BatchMatMul":
            tag = f"MATMUL{i}"
            adj = f"{'true' if g['AdjX'] else 'false'}, {'true' if g['AdjY'] else 'false'}"
            self.decls.append(f"/// {what}: TFLite's BATCH_MATMUL, {b_} x ({m_} x {k_}) . ({k_} x {n_})"
                              + (", the left operand transposed" if g["AdjX"] else "")
                              + (", the right operand transposed" if g["AdjY"] else "")
                              + (", one left matrix for every batch" if g["LhsBroadcast"] else "")
                              + (", one right matrix for every batch" if g["RhsBroadcast"] else "")
                              + (", by a constant" if layer.weight is not None else "") + ".")
            extra = None
            if layer.weight is not None:
                w = np.asarray(layer.weight).reshape(rhs_dims[1:])
                self.weight_bytes += int(w.size)
                self.decls.append(f"static {tag}_RHS: {_rust_type(rhs_dims[1:])} = {_rust_nested(w)};")
                extra = f"{tag}_RHS"
            rq = _rq_literal(layer.multipliers[0], layer.shifts[0], layer.output_zp,
                             layer.act_min, layer.act_max)
            self.decls.append(f"static {tag}: QBatchMatMul<{adj}> = QBatchMatMul {{ "
                              f"lhs_zero_point: {layer.input_zp}, rhs_zero_point: {layer.input_b_zp}, "
                              f"output_requantizer: {rq} }};\n")
            self.shapes[i] = out_shape
            self.steps.append((i, "add", tag, extra))
            return
        if layer.op_type == "Transpose":
            tag = f"TRANSPOSE{i}"
            dims = ", ".join(str(g[f"D{k}"]) for k in range(4))
            perm = ", ".join(str(g[f"P{k}"]) for k in range(4))
            self.decls.append(f"/// {what}: dimensions {' x '.join(str(g[f'D{k}']) for k in range(4))} permuted "
                              f"as {perm.replace(', ', ', ')}, copied.")
            self.decls.append(f"static {tag}: QTranspose<{dims}, {perm}> = QTranspose;\n")
        elif layer.op_type == "ResizeBilinear":
            tag = f"RESIZE{i}"
            flags = f"{'true' if g['AlignCorners'] else 'false'}, {'true' if g['HalfPixelCenters'] else 'false'}"
            self.decls.append(f"/// {what}: TFLite's integer bilinear resize, {g['InputHeight']} x "
                              f"{g['InputWidth']} -> {g['OutputHeight']} x {g['OutputWidth']}"
                              + (", align_corners" if g["AlignCorners"] else "")
                              + (", half_pixel_centers" if g["HalfPixelCenters"] else "") + ".")
            self.decls.append(f"static {tag}: QResizeBilinear2D<{flags}> = QResizeBilinear2D;\n")
        else:
            tag = f"RESIZE{i}"
            tables = []
            for axis, key, (n_i, n_o) in (("ROWS", "RowIndices", (g["InputHeight"], g["OutputHeight"])),
                                          ("COLUMNS", "ColumnIndices", (g["InputWidth"], g["OutputWidth"]))):
                idx = list(g[key]) if key in g else _codegen().nearest_indices(
                    n_i, n_o, g["AlignCorners"], g["HalfPixelCenters"])
                tables.append(f"static {tag}_{axis}: [u16; {n_o}] = "
                              f"[{', '.join(str(int(v)) for v in idx)}];")
            self.decls.append(f"/// {what}: nearest-neighbour resize, {g['InputHeight']} x {g['InputWidth']} -> "
                              f"{g['OutputHeight']} x {g['OutputWidth']}, by "
                              + ("the model's own index tables." if "RowIndices" in g
                                 else "TFLite's indices (computed in float32, as TFLite does)."))
            self.decls.append("\n".join(tables))
            self.decls.append(f"static {tag}: QResizeNearest2D<'static, {g['OutputHeight']}, {g['OutputWidth']}> = "
                              f"QResizeNearest2D {{ rows: &{tag}_ROWS, columns: &{tag}_COLUMNS }};\n")
        self.shapes[i] = out_shape
        self.steps.append((i, "into", f"{tag}.forward({{x0}}, {{y}})", None))

    def write_sequence(self, i, layer, what):
        """A sequence layer, a slice or a reduction, which read their input through the arena's views."""
        import numpy as np

        g = layer.geometry
        x = layer.sources[0]
        # TFLite's sequence layers and slices (tinymind (C++) v24.0): each
        # reads its input with its own dimensions, which the arena's views
        # give (a stack value cannot be reinterpreted on Rust 1.85).
        if not self.arena:
            raise ValueError(f"{layer.name}: a {layer.op_type} needs the arena option")
        if self.wide:
            raise ValueError(f"{layer.name}: activation_bits=16 does not cover a {layer.op_type}")
        if layer.op_type == "LSTMSequence":
            steps_t, n_in, hid = g["TimeSteps"], g["NumInputs"], g["NumHidden"]
            in_dims, out_shape = ("map", 1, steps_t, n_in), ("map", 1, steps_t, hid)
        elif layer.op_type == "SVDF":
            n_in = g["NumInputs"]
            in_dims, out_shape = ("vec", n_in), ("vec", g["NumUnits"])
        elif layer.op_type in ("ReduceMax", "ArgMax"):
            outer, axis, inner = g["Outer"], g["Reduce" if layer.op_type == "ReduceMax" else "Axis"], g["Inner"]
            in_dims, out_shape = ("map", outer, axis, inner), ("map", 1, outer, inner)
        else:
            outer, axis, inner = g["Outer"], g["AxisIn"], g["Inner"]
            in_dims, out_shape = ("map", outer, axis, inner), ("map", outer, g["Length"], inner)
        if x < 0:
            self.read_input(i, in_dims)
        else:
            if x not in self.shapes or int(np.prod(self.shapes[x][1:])) != int(np.prod(in_dims[1:])):
                raise ValueError(f"{layer.name}: {self.label(x)} does not hold {int(np.prod(in_dims[1:]))} values")
            if self.shapes[x] != in_dims:
                self.flat_reads[(i, x)] = in_dims
        if layer.op_type == "LSTMSequence":
            tag = f"LSTM{i}"
            w = np.asarray(layer.weight).reshape(-1)
            split = 4 * hid * n_in
            self.weight_bytes += int(w.size)
            self.decls.append(f"/// {what}: TFLite's integer LSTM over {steps_t} time steps, {n_in} inputs -> "
                              f"{hid} hidden units (gates i, f, g, o), every step's hidden state out"
                              + (f", the cell clipped to +-{g['CellClip']}" if g["CellClip"] else "") + ".")
            self.decls.append(f"static {tag}_WEIGHTS: {_rust_type((4, hid, n_in))} = "
                              f"{_rust_nested(w[:split].reshape(4, hid, n_in))};")
            self.decls.append(f"static {tag}_RECURRENT: {_rust_type((4, hid, hid))} = "
                              f"{_rust_nested(w[split:].reshape(4, hid, hid))};")
            self.decls.append(f"static {tag}_BIASES: [[i32; {hid}]; 4] = "
                              f"{_rust_nested(np.asarray(layer.bias).reshape(4, hid))};")

            def arr(key):
                return "[" + ", ".join(str(int(v)) for v in g[key]) + "]"
            self.decls.append(f"static {tag}: QLstmSequence<'static, {n_in}, {hid}> = QLstmSequence {{ "
                              f"input_weights: &{tag}_WEIGHTS, recurrent_weights: &{tag}_RECURRENT, "
                              f"biases: &{tag}_BIASES, input_zero_point: {layer.input_zp}, "
                              f"hidden_zero_point: {layer.output_zp}, "
                              f"input_multipliers: {arr('InputMultipliers')}, input_shifts: {arr('InputShifts')}, "
                              f"recurrent_multipliers: {arr('RecurrentMultipliers')}, "
                              f"recurrent_shifts: {arr('RecurrentShifts')}, "
                              f"forget_cell_multiplier: {g['ForgetCellMultiplier']}, "
                              f"forget_cell_shift: {g['ForgetCellShift']}, "
                              f"input_cell_multiplier: {g['InputCellMultiplier']}, "
                              f"input_cell_shift: {g['InputCellShift']}, "
                              f"cell_tanh_multiplier: {g['CellTanhMultiplier']}, "
                              f"cell_tanh_shift: {g['CellTanhShift']}, "
                              f"output_multiplier: {layer.multipliers[0]}, output_shift: {layer.shifts[0]}, "
                              f"cell_clip: {g['CellClip']} }};\n")
            call = f"{tag}.forward(&{{x0}}[0], &mut {{y}}[0])"
        elif layer.op_type == "SVDF":
            tag = f"SVDF{i}"
            units, rank, memory = g["NumUnits"], g["Rank"], g["MemorySize"]
            filters = units * rank
            st = "i16" if g["StateBits"] == 16 else "i8"
            self.weight_bytes += int(layer.weight.size) + int(layer.time_weight.size) * g["StateBits"] // 8
            self.decls.append(f"/// {what}: TFLite's SVDF, {n_in} inputs -> {units} units of rank {rank} over the "
                              f"last {memory} frames, {st} state (`State::{sanitize(layer.name)}`).")
            self.decls.append(f"static {tag}_WEIGHTS: {_rust_type((filters, n_in))} = "
                              f"{_rust_nested(np.asarray(layer.weight).reshape(filters, n_in))};")
            self.decls.append(f"static {tag}_TIME: {_rust_type((filters, memory), st)} = "
                              f"{_rust_nested(np.asarray(layer.time_weight).reshape(filters, memory))};")
            self.decls.append(f"static {tag}_BIASES: [i32; {units}] = {_rust_nested(np.asarray(layer.bias))};")
            self.decls.append(f"static {tag}: QSvdf<'static, {st}, {n_in}, {units}, {rank}, {memory}, {filters}> = "
                              f"QSvdf {{ feature_weights: &{tag}_WEIGHTS, time_weights: &{tag}_TIME, "
                              f"biases: &{tag}_BIASES, input_zero_point: {layer.input_zp}, "
                              f"state_zero_point: {g['StateZeroPoint']}, output_zero_point: {layer.output_zp}, "
                              f"feature_multiplier: {g['FeatureMultiplier']}, feature_shift: {g['FeatureShift']}, "
                              f"output_multiplier: {layer.multipliers[0]}, output_shift: {layer.shifts[0]} }};\n")
            self.stateful.append((sanitize(layer.name), tag, f"[[{st}; {memory}]; {filters}]",
                                  f"[[0; {memory}]; {filters}]"))
            call = f"{tag}.step({{x0}}, &mut state.{sanitize(layer.name)}, {{y}})"
        elif layer.op_type in ("ReduceMax", "ArgMax"):
            tag = f"{layer.op_type.upper()}{i}"
            ty = "QReduceMax" if layer.op_type == "ReduceMax" else "QArgMax"
            how = "the maximum" if layer.op_type == "ReduceMax" else "the index (i8) of the first maximum"
            self.decls.append(f"/// {what}: {how} over the middle axis of {outer} x {axis} x {inner} "
                              f"-> {outer} x {inner}.")
            self.decls.append(f"static {tag}: {ty} = {ty};\n")
            call = f"{tag}.forward({{x0}}, &mut {{y}}[0])"
        else:
            tag = f"SLICE{i}"
            self.decls.append(f"/// {what}: values {g['Offset']}..{g['Offset'] + g['Length']} of an axis of {axis} "
                              f"({outer} x {axis} x {inner} -> {outer} x {g['Length']} x {inner}), copied.")
            self.decls.append(f"static {tag}: QSlice<{g['Offset']}> = QSlice;\n")
            call = f"{tag}.forward({{x0}}, {{y}})"
        self.shapes[i] = out_shape
        self.steps.append((i, "into", call, None))

    def write_detection(self, i, layer, what):
        """The detection post-processing, always the last layer."""
        import numpy as np

        g = layer.geometry
        # TFLite_Detection_PostProcess, as tinymind (C++)'s generator
        # writes it (its _emit_detection: the same tables and constants),
        # with the scratch passed apart instead of placed in the arena.
        if i != self.layer_count - 1:
            raise ValueError(f"{layer.name}: a detection post-processing step must be the model's last layer")
        if self.other_widths or not self.arena or self.streaming or self.weights_blob or self.palettes:
            raise ValueError("a detection post-processing step takes int8 heads in the arena form; it "
                             "excludes activation_bits=16, int4, palettes (LUT-compressed weights: "
                             "lut_palettes=False), streaming and weights_blob")
        cgd = _codegen()
        nb, ncb, nc = g["NumBoxes"], g["NumClassesWithBackground"], g["NumClasses"]
        mx, stride = g["MaxDetections"], g["BoxStride"]
        for j, cols in ((layer.sources[0], stride), (layer.sources[1], ncb)):
            if j < 0 or j not in self.shapes or int(np.prod(self.shapes[j][1:])) != nb * cols:
                raise ValueError(f"{layer.name}: a head of {nb} x {cols} int8 values expected")
        tag = f"DET{i}"
        hh = cgd.detection_half_size_table(layer.input_scale, layer.input_zp, g["HScale"])
        ww = cgd.detection_half_size_table(layer.input_scale, layer.input_zp, g["WScale"])
        yy = cgd.detection_center_table(layer.input_scale, layer.input_zp, g["YScale"])
        xx = cgd.detection_center_table(layer.input_scale, layer.input_zp, g["XScale"])
        threshold = cgd.detection_score_threshold(layer.input_b_scale, layer.input_b_zp, g["ScoreThreshold"])
        nms = f"regular NMS ({g['DetectionsPerClass']} per class)" if g["RegularNms"] else "fast NMS"
        self.decls.append(f"/// {what}: TFLite's detection post-processing over {nb} anchors, {nc} classes"
                          f"{' after a background column' if ncb > nc else ''}, at most {mx} detections, "
                          f"{nms}"
                          ". Anchors (y, x, h, w), and per int8 box encoding y / y_scale, x / x_scale, "
                          "0.5 * exp(h / h_scale) and 0.5 * exp(w / w_scale) (a table shared when equal).")
        anchors = [_f32_literal(v) for v in g["Anchors"]]
        self.decls.append(f"static {tag}_ANCHORS: [[f32; 4]; {nb}] = ["
                          + ", ".join("[" + ", ".join(anchors[4 * k:4 * k + 4]) + "]" for k in range(nb)) + "];")
        names = {}
        for key, table in (("CENTER_Y", yy), ("CENTER_X", xx), ("HALF_H", hh), ("HALF_W", ww)):
            if next((nm_ for nm_, t in names.items() if t == table), None) is None:
                self.decls.append(f"static {tag}_{key}: [f64; 256] = ["
                                  + ", ".join(_f64_literal(v) for v in table) + "];")
                names[f"{tag}_{key}"] = table
        look = {k: next(nm_ for nm_, t in names.items() if t == table)
                for k, table in (("y", yy), ("x", xx), ("h", hh), ("w", ww))}
        self.decls.append(f"static {tag}: QDetectionPostProcess<'static, {nb}, {ncb}, {nc}, {mx}, "
                          f"{'true' if g['RegularNms'] else 'false'}, {g['DetectionsPerClass']}, {stride}> = "
                          f"QDetectionPostProcess {{ params: QDetectionParams {{ y_center_table: &{look['y']}, "
                          f"x_center_table: &{look['x']}, h_half_size_table: &{look['h']}, "
                          f"w_half_size_table: &{look['w']}, anchors: &{tag}_ANCHORS, "
                          f"score_scale: {_f32_literal(layer.input_b_scale)}, "
                          f"score_zero_point: {layer.input_b_zp}, score_threshold: {threshold}, "
                          f"iou_threshold: {_f32_literal(g['IouThreshold'])} }} }};\n")
        self.detection = (nb, mx, stride, ncb)
        self.shapes[i] = ("det", 0)
        self.steps.append((i, "detect", tag, (stride, ncb, nb)))

    WRITERS = {
        "Conv": write_conv, "DepthwiseConv": write_conv, "AveragePool": write_conv,
        "ConvTranspose": write_conv_transpose, "Dense": write_dense,
        "MaxPool": write_max_pool, "Pad": write_pad, "AvgPool2D": write_average, "Mean": write_average,
        **dict.fromkeys(("Add", "Mul", "Sub", "Maximum", "Minimum", "PRelu"), write_elementwise_pair),
        "Concat": write_concat, "Softmax": write_softmax,
        **dict.fromkeys(("Sigmoid", "Tanh", "Relu", "HardSwish", "HardSigmoid", "Gelu", "LeakyRelu", "Elu",
                         "Lookup"), write_activation),
        **dict.fromkeys(("ResizeNearest", "ResizeBilinear", "Transpose", "BatchMatMul"), write_layout),
        **dict.fromkeys(("LSTMSequence", "SVDF", "Slice", "ReduceMax", "ArgMax"), write_sequence),
        "DetectionPostProcess": write_detection,
    }

    def write_weight_layer(self, i, layer, tag, ty, dims, arg, new_shape):
        """The rest of a layer with weights: its biases, requantizers and static, and the call."""
        g, x = layer.geometry, layer.sources[0]
        n_out = layer.weight.shape[0]
        int4_here = ((layer.op_type == "Dense" and self.int4_dense)
                     or (layer.op_type in ("Conv", "DepthwiseConv") and self.int4_conv))
        palette_here = i in self.palettes
        if not (int4_here or palette_here):
            self.weight_bytes += int(layer.weight.size)
        if palette_here:
            self.write_palettized(i, layer, tag, n_out)
        elif int4_here:
            self.write_int4(layer, tag, n_out)
        elif self.native:
            self.write_native_16x8(layer, tag, ty, dims, n_out)
        elif self.wide:
            self.write_16x8(layer, tag, ty, dims, n_out)
        else:
            self.write_int8(i, layer, tag, ty, dims, n_out)
        self.shapes[i] = new_shape
        if new_shape[0] == "map":
            out = self.new_buffer(i, new_shape)
            self.body.append(f"    {tag}.forward({self.ref(x)}, &mut {out});")
            self.steps.append((i, "into", f"{tag}.forward({{x0}}, {{y}})", None))
        else:
            self.body.append(f"    let mut v{i} = {_zeros(new_shape[1:], self.act)};")
            self.body.append(f"    {tag}.forward({arg}, &mut v{i});")
            self.steps.append((i, "into", f"{tag}.forward({{x0flat}}, {{y}})", g["NumInputs"]))

    def write_palettized(self, i, layer, tag, n_out):
        """The layer over palette indices and a table of weights."""
        import numpy as np

        g = layer.geometry
        # As tinymind (C++)'s emit_model_header writes a palettized layer.
        pal_bits, pal_per_channel = self.palettes[i]
        pal = self.cg.palettize_int8(layer.weight, pal_bits, pal_per_channel)
        packed = self.cg.pack_palette_indices(pal.indices.reshape(-1).tolist(), pal_bits)
        table_values = [v for t in pal.tables for v in t]
        self.weight_bytes += len(packed) + len(table_values)
        changed = int((pal.codes.astype("int64") != layer.weight.astype("int64")).sum())
        # The int8 weights the layer would have read go unused.
        self.decls = [d for d in self.decls if not d.startswith(f"static {tag}_WEIGHTS:")]
        self.decls.append(f"/// {pal_bits}-bit palette, "
                          f"{'one table per channel' if pal_per_channel else 'one table'} of {pal.stride}: "
                          f"{len(packed)} index bytes + {len(table_values)} table bytes, against "
                          f"{layer.weight.size} as int8; {changed} of {layer.weight.size} codes moved.")
        self.decls.append(f"static {tag}_INDICES: [u8; {len(packed)}] = {_rust_nested(np.array(packed))};")
        self.decls.append(f"static {tag}_VALUES: [i8; {len(table_values)}] = "
                          f"{_rust_nested(np.array(table_values))};")
        biases = "None"
        if layer.bias is not None:
            self.decls.append(f"static {tag}_BIASES: [i32; {n_out}] = {_rust_nested(layer.bias)};")
            biases = f"Some(&{tag}_BIASES)"
        entries = [_rq_literal(m, s, layer.output_zp, layer.act_min, layer.act_max)
                   for m, s in zip(layer.multipliers, layer.shifts)]
        if len(entries) == 1:  # one requantizer for every channel
            entries = entries * n_out
        self.decls.append(f"static {tag}_REQUANTIZERS: [Requantizer; {n_out}] = [{', '.join(entries)}];")
        if layer.op_type == "Dense":
            ty, dims = "QDensePalettized", f"{g['NumInputs']}, {g['NumOutputs']}, {pal_bits}, {len(packed)}"
        elif layer.op_type == "Conv":
            ty = "QConv2DPalettized"
            dims = (f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['NumFilters']}, "
                    f"{pal_bits}, {len(packed)}, {g['StrideH']}, {g['StrideW']}, "
                    f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
        else:
            ty = "QDepthwiseConv2DPalettized"
            dims = (f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {pal_bits}, "
                    f"{len(packed)}, {g['StrideH']}, {g['StrideW']}, "
                    f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
        self.decls.append(f"static {tag}: {ty}<'static, {dims}> = {ty} {{ weights: Palette {{ "
                          f"indices: &{tag}_INDICES, values: &{tag}_VALUES, table_stride: {pal.stride}, "
                          f"per_channel: {'true' if pal_per_channel else 'false'} }}, "
                          f"biases: {biases}, input_zero_point: {layer.input_zp}, "
                          f"requantizers: &{tag}_REQUANTIZERS }};\n")

    def write_int4(self, layer, tag, n_out):
        """The layer with int4 weights, requantized per channel."""
        import numpy as np

        g = layer.geometry
        q4 = self.cg.requantize_int4(layer)
        packed = self.cg.pack_int4(q4.codes.reshape(-1).tolist())
        # The int8 weights the layer would have read go unused.
        self.decls = [d for d in self.decls if not d.startswith(f"static {tag}_WEIGHTS:")]
        self.weight_bytes += len(packed)
        self.decls.append(f"/// int4 per channel: {len(packed)} bytes, against {layer.weight.size} as int8.")
        self.decls.append(f"static {tag}_WEIGHTS: [u8; {len(packed)}] = {_rust_nested(np.array(packed))};")
        biases = "None"
        if q4.biases is not None:
            self.decls.append(f"static {tag}_BIASES: [i32; {n_out}] = {_rust_nested(np.array(q4.biases))};")
            biases = f"Some(&{tag}_BIASES)"
        rqs = "[" + ", ".join(_rq_literal(m, s, layer.output_zp, layer.act_min, layer.act_max)
                              for m, s in zip(q4.multipliers, q4.shifts)) + "]"
        self.decls.append(f"static {tag}_REQUANTIZERS: [Requantizer; {n_out}] = {rqs};")
        if layer.op_type == "Dense":
            ty, dims = "QDenseInt4", f"{g['NumInputs']}, {g['NumOutputs']}, {len(packed)}"
        elif layer.op_type == "Conv":
            ty = "QConv2DInt4"
            dims = (f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {g['NumFilters']}, "
                    f"{len(packed)}, {g['StrideH']}, {g['StrideW']}, "
                    f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
        else:
            ty = "QDepthwiseConv2DInt4"
            dims = (f"{g['InputChannels']}, {g['KernelHeight']}, {g['KernelWidth']}, {len(packed)}, "
                    f"{g['StrideH']}, {g['StrideW']}, "
                    f"{g['PadTop']}, {g['PadBottom']}, {g['PadLeft']}, {g['PadRight']}")
        self.decls.append(f"static {tag}: {ty}<'static, {dims}> = {ty} {{ weights: &{tag}_WEIGHTS, "
                          f"biases: {biases}, input_zero_point: {layer.input_zp}, "
                          f"requantizers: &{tag}_REQUANTIZERS }};\n")

    def write_native_16x8(self, layer, tag, ty, dims, n_out):
        """A layer of a 16x8 TFLite model, on the record's own grids."""
        import numpy as np

        # The record's own biases and requantizers: an int32 bias means an
        # i32 accumulator (int16x8::acc32, Requantizer32), else i64.
        acc = self.cg._bias_accumulator(layer)
        rq_type = "Requantizer32" if acc == "int32_t" else "Requantizer"
        prefix = "acc32::" if acc == "int32_t" else ""
        biases = "None"
        if layer.bias is not None:
            self.decls.append(f"static {tag}_BIASES: [{'i32' if acc == 'int32_t' else 'i64'}; {n_out}] = "
                              f"{_rust_nested(np.array(layer.bias))};")
            biases = f"Some(&{tag}_BIASES)"
        entries = [_rq_literal(m, s, 0, layer.act_min, layer.act_max, rq_type)
                   for m, s in zip(layer.multipliers, layer.shifts)]
        if layer.per_channel or layer.op_type == "DepthwiseConv":
            if len(entries) == 1:
                entries = entries * n_out
            self.decls.append(f"static {tag}_REQUANTIZERS: [{rq_type}; {n_out}] = [{', '.join(entries)}];")
            rq_field = f"requantizers: &{tag}_REQUANTIZERS"
            if ty == "QConv2D":
                ty = "QConv2DPerChannel"
            elif ty == "QDense":
                ty = "QDensePerChannel"
        else:
            rq_field = f"requantizer: {entries[0]}"
            ty = ty.replace("PerChannel", "")
        self.decls.append(f"static {tag}: {prefix}{ty}<'static, {dims}> = {prefix}{ty} {{ weights: &{tag}_WEIGHTS, "
                          f"biases: {biases}, input_zero_point: 0, {rq_field} }};\n")

    def write_16x8(self, layer, tag, ty, dims, n_out):
        """An int8 record's layer with int16 activations."""
        import numpy as np

        q = self.cg.requantize_16x8(layer)
        biases = "None"
        if q.biases is not None:
            self.decls.append(f"static {tag}_BIASES: [i64; {n_out}] = {_rust_nested(np.array(q.biases))};")
            biases = f"Some(&{tag}_BIASES)"
        entries = [_rq_literal(m, s, 0, q.qmin, q.qmax) for m, s in zip(q.multipliers, q.shifts)]
        per_channel = layer.per_channel or layer.op_type in ("DepthwiseConv", "AveragePool")
        if per_channel:
            if len(entries) == 1:
                entries = entries * n_out
            self.decls.append(f"static {tag}_REQUANTIZERS: [Requantizer; {n_out}] = [{', '.join(entries)}];")
            rq_field = f"requantizers: &{tag}_REQUANTIZERS"
            if ty == "QConv2D":
                ty = "QConv2DPerChannel"
            elif ty == "QDense":
                ty = "QDensePerChannel"
        else:
            rq_field = f"requantizer: {entries[0]}"
            ty = ty.replace("PerChannel", "")
        self.decls.append(f"static {tag}: {ty}<'static, {dims}> = {ty} {{ weights: &{tag}_WEIGHTS, "
                          f"biases: {biases}, input_zero_point: 0, {rq_field} }};\n")

    def write_int8(self, i, layer, tag, ty, dims, n_out):
        """The layer as the record has it."""
        biases = "None"
        if layer.bias is not None:
            self.decls.append(f"static {tag}_BIASES: [i32; {n_out}] = {_rust_nested(layer.bias)};")
            biases = f"Some(&{tag}_BIASES)"
        if i in self.adapted and not layer.per_channel and ty in ("QConv2D", "QPointwiseConv2D"):
            ty += "PerChannel"  # an adapted layer has a requantizer per channel
        if i in self.adapted:
            self.adapt_info[i] = (tag, ty, dims, n_out)
        if layer.per_channel or ty in ("QDepthwiseConv2D", "QConv2DGeneral", "QConvTranspose2D") or i in self.adapted:
            if layer.per_channel:
                rqs = "[" + ", ".join(_rq_literal(m, s, layer.output_zp, layer.act_min, layer.act_max)
                                      for m, s in zip(layer.multipliers, layer.shifts)) + "]"
            else:  # one requantizer for every channel
                rq = _rq_literal(layer.multipliers[0], layer.shifts[0], layer.output_zp, layer.act_min,
                                 layer.act_max)
                rqs = f"[{rq}; {n_out}]"
            self.decls.append(f"static {tag}_REQUANTIZERS: [Requantizer; {n_out}] = {rqs};")
            rq_field = f"requantizers: &{tag}_REQUANTIZERS"
        else:
            rq = _rq_literal(layer.multipliers[0], layer.shifts[0], layer.output_zp, layer.act_min,
                             layer.act_max)
            rq_field = f"requantizer: {rq}"
        self.decls.append(f"static {tag}: {ty}<'static, {dims}> = {ty} {{ weights: &{tag}_WEIGHTS, "
                          f"biases: {biases}, input_zero_point: {layer.input_zp}, {rq_field} }};\n")

    def type_output(self):
        """Give the output the dimensions the model file gives it, where the last
        layer has only its own view of them (a slice's, say)."""
        last = self.layer_count - 1
        self.written = self.shapes[last]
        declared = _boundary_shape(self.output_dims)

        def own_view(i):
            layer = self.layers[i]
            return layer.op_type in (*_VIEW_WRITERS, "Mean") or (
                layer.op_type in _SHAPE_KEEPERS and any(own_view(j) for j in layer.sources if j >= 0))

        def other_map():
            return self.arena and declared[0] == self.written[0] == "map"

        if declared is None or not (own_view(last) or other_map()) or math.prod(declared[1:]) != math.prod(self.written[1:]):
            return
        if self.arena and (self.stream is None or self.layers[last].op_type == "Mean"):
            self.shapes[last] = declared
        elif not self.arena and self.written[:3] == ("map", 1, 1) and declared[0] == "vec":
            self.shapes[last] = declared  # a mean without its kept dimensions: finish_body takes the vector out
            self.output_index = "[0][0]"

    def finish_body(self):
        """End `forward` with its value and start it with its buffers."""
        # The last value is the function's value (clippy::let_and_return).
        last = self.val(self.layer_count - 1) + self.output_index
        if self.body and self.body[-1].startswith(f"    let {last} = ") and self.body[-1].endswith(";"):
            self.body[-1] = "    " + self.body[-1][len(f"    let {last} = "):-1]
        else:
            self.body.append(f"    {last}")
        self.body = [f"    let mut b{k} = {_zeros(shape[1:], self.act)};"
                     for k, (shape, _) in enumerate(self.buffers)] + self.body

    def output_grid(self, i):
        """Scale and zero point of layer i's output."""
        if self.layers[i].op_type == "DetectionPostProcess":
            return (0.0, 0)  # its output is no activation
        if self.layers[i].op_type == "Softmax":
            return (self.cg.SOFTMAX16_OUTPUT_SCALE, 0) if self.wide else (1.0 / 256.0, -128)
        if self.wide and self.native:
            return (self.layers[i].output_scale, 0)
        if self.wide:
            return (self.cg.int16_grid(self.layers[i].output_scale, self.layers[i].output_zp).scale, 0)
        return (self.layers[i].output_scale, self.layers[i].output_zp)

    def output_grids(self):
        return [self.output_grid(i) for i in range(self.layer_count)]

    def overlapping_layers(self):
        """The layers that may write over their input, and by how many bytes."""
        # tinymind (C++)'s emit_model_header's overlap planning: a
        # convolution or pool whose input dies with it may write its output
        # over that input; with overlap="all" also a depthwise or pointwise
        # layer, run in bands of overlap_band_rows rows.
        overlaps = {}
        if self.overlap and self.stream is None:
            for i, layer in enumerate(self.layers[:-1]):
                if layer.op_type == "Conv" and (self.int4_conv or i in self.palettes):
                    continue
                d = _codegen().overlap_displacement(layer, 2 if self.wide else 1)
                if d is None and self.overlap == "all" and not self.wide and not self.int4_conv \
                        and i not in self.palettes and self.train is None and i not in self.adapted:
                    d = _codegen().overlap_displacement(layer, 1, self.overlap_band_rows)
                if d is not None:
                    overlaps[i] = d
        return overlaps

    def choose_row_stage(self, overlaps):
        """Set `stage`, the number of layers that run as one row-streamed stage."""
        # tinymind (C++)'s emit_model_header's row-streamed stage: True
        # tries every stage length the chain allows and keeps the smallest
        # arena (no stage unless smaller), an integer fixes the length.
        if self.row_stream is not False:
            if self.wide or self.int4_conv or self.weights_blob or self.train is not None or self.adapted \
                    or self.stream is not None \
                    or self.stateful:
                raise ValueError("row_stream covers int8 models without int4 convolutions, streaming, "
                                 "weights_blob, trainable, adapt or an SVDF")
            limit = _codegen().row_stream_prefix(self.layers, frozenset(self.palettes))
            keep_ = self.train.keep if self.train is not None else frozenset()
            if self.row_stream is True:
                best = _arena_plan(self.layers, self.shapes, 1, self.stream, keep_, overlaps)[0].arena_size
                for n_stage in range(2, limit + 1):
                    size = _arena_plan(self.layers, self.shapes, 1, self.stream, keep_, overlaps, n_stage)[0].arena_size
                    if size < best:
                        self.stage, best = n_stage, size
            elif self.row_stream > limit:
                raise ValueError(f"row_stream={self.row_stream}: only the first {limit} layers form a chain of "
                                 "convolutions, depthwise layers and pools that a stage can stream")
            else:
                self.stage = self.row_stream

    def arena_forward(self, steps, overlaps, static_types, **options):
        """_arena_forward for these layers."""
        return _arena_forward(self.layers, steps, self.shapes, self.act, 2 if self.wide else 1, self.weight_bytes,
                              self.output_grids(), self.stream, flat_reads=self.flat_reads, overlap=overlaps,
                              static_types=static_types, written=self.written, **options)

    def plan_arena(self):
        """Place every tensor in the arena and write the calls that work there."""
        overlaps = self.overlapping_layers()
        static_types = {}
        for decl in self.decls:
            body_ = "\n".join(x for x in decl.strip().split("\n") if not x.startswith("///")).strip()
            m = _STATIC_DECL.match(body_) if body_.startswith("static ") else None
            if m:
                static_types[m.group(1)] = m.group(2)
        self.choose_row_stage(overlaps)
        self.plan_lines, self.chunks, self.out_slices, self.plan = self.arena_forward(
            self.steps, overlaps, static_types, row_stream=self.stage,
            keep=self.train.keep if self.train is not None else frozenset())
        if self.adapted:
            self.plan_adapted_forms(overlaps, static_types)
        if self.train is not None:
            self.trn = _train_parts(self.layers, self.train, self.decls, self.decl_start, self.chunks, self.shapes,
                                    self.plan, self.train_value_type)
            self.decls, self.chunks = self.trn["decls"], self.trn["chunks"]
        if self.weights_blob:
            self.bind_weights()

    def plan_adapted_forms(self, overlaps, static_types):
        """The calls of `calibrate` and `forward_adapted`."""
        names = _field_names(self.layers)
        for i, kind, _, _ in self.steps:
            if i in self.adapted and (kind != "into" or i not in self.adapt_info):
                raise AssertionError(f"{self.layers[i].name}: no single forward() call to adapt")

        def adapt_variant(make):
            steps = [(i, k, make(i, c) if i in self.adapted else c, e) for i, k, c, e in self.steps]
            return self.arena_forward(steps, overlaps, static_types)[1]

        def calibrate_call(i, call):
            tag = self.adapt_info[i][0]
            return f"calib.{names[i]}.observe(&{tag}, {{x0}}); {call}"

        def adapted_call(i, call):
            tag, ty = self.adapt_info[i][:2]
            f = names[i]
            return (f"if observe {{ adapt.{f}.observe(&{tag}, {{x0}}); adapt.{f}.update(); }} "
                    f"let layer = {ty} {{ requantizers: &adapt.{f}.requantizers, "
                    f"biases: Some(&adapt.{f}.biases), ..{tag} }}; layer.forward({{x0}}, {{y}})")

        self.calibrate_chunks = adapt_variant(calibrate_call)
        self.adapted_chunks = adapt_variant(adapted_call)

    def bind_weights(self):
        """Read the trained values from a weight blob instead of statics."""
        self.blob = _blob_parts(self.layers, self.decls, self.decl_start, self.chunks, self.palette_bits,
                                self.palette_per_channel)
        self.decls, self.chunks = self.blob["decls"], self.blob["chunks"]
        # The grids are the bound blob's, as in tinymind (C++)'s blob
        # model.hpp, which has no kModelLayerOutputScale / ZeroPoint either.
        drop = ("/// Scale of each layer's output grid.", "/// Zero point of each layer's output grid.")
        kept_lines = []
        for line in self.plan_lines:
            if kept_lines and kept_lines[-1] in drop:
                kept_lines.pop()
                continue
            kept_lines.append(line)
        self.plan_lines = [re.sub(r"^pub const WEIGHT_BYTES: usize = \d+;",
                                  f"pub const WEIGHT_BYTES: usize = {self.blob['weight_bytes']};", line)
                           for line in kept_lines]

    def find_grids(self):
        """The shapes and grids of the model's input and output."""
        self.input_shape, self.output_shape = self.shapes[-1], self.shapes[self.layer_count - 1]
        first = self.layers[0]
        self.in_scale, self.in_zp = ((first.input_scale, first.input_zp) if first.sources[0] < 0
                                     else (first.input_b_scale, first.input_b_zp))
        if self.wide and self.native:
            self.in_zp = 0
            if self.layers[-1].op_type != "Softmax":
                self.out_zp = 0
        elif self.wide:
            self.in_scale, self.in_zp = self.cg.int16_grid(self.in_scale, self.in_zp).scale, 0
            if self.layers[-1].op_type != "Softmax":
                self.out_scale, self.out_zp = self.cg.int16_grid(self.out_scale, self.out_zp).scale, 0
        self.recon = None
        if self.reconstruction:
            grids = (self.in_scale, self.in_zp, self.out_scale, self.out_zp)
            self.recon = _reconstruction_parameters(self.layers, self.input_shape, self.output_shape, grids,
                                                    self.detection is not None, self.streaming or self.weights_blob)

    def header_lines(self):
        """The module's documentation, attributes and imports."""
        if self.source == "tflite":
            lines = [f"//! `{self.name}`: generated by tinymind-rs tools/import_tflite/tinymind_import_tflite.py",
                     f"//! from {'a 16x8' if self.native else 'an int8'} TensorFlow Lite model. Do not edit; regenerate "
                     "from the model",
                     "//! instead."]
        else:
            lines = [f"//! `{self.name}`: generated by tinymind-rs tools/import_onnx/tinymind_import_onnx.py",
                     "//! from an int8 ONNX model quantized by ONNX Runtime. Do not edit; regenerate",
                     "//! from the model instead."]
        if self.model_note:
            lines += [f"//! {line}".rstrip() for line in self.model_note.splitlines()]
        sums = self.train is not None and any("add_deltas(" in x for x in self.trn["backward"])
        adds = "add_deltas, " if sums else ""
        lines += ["//!",
                  *([f"//! Integer-only and `no_std`, with every trained value in a weight blob that",
                     "//! `bind_weights` checks and binds into `Params`: int8 input on the grid",
                     "//! `Params::input_scale` / `input_zero_point`, int8 output on `output_scale` /",
                     "//! `output_zero_point` (real value = `scale * (q - zero_point)`). Feature maps are NHWC"]
                    if self.weights_blob else
                    [f"//! Integer-only and `no_std`: {'int16' if self.wide else 'int8'} input in the `INPUT` grid, "
                     f"{'int16' if self.wide else 'int8'} output in the",
                     "//! `OUTPUT` grid (real value = `SCALE * (q - ZERO_POINT)`). Feature maps are NHWC"]),
                  *(["//! without the batch axis, `[row][column][channel]`, as the TFLite model",
                     "//! stores them."] if self.source == "tflite" else
                    ["//! without the batch axis, `[row][column][channel]`: the transpose of the NCHW",
                     "//! tensor the ONNX model takes."]),
                  "",
                  "// Not every program uses every constant.",
                  "#![allow(dead_code)]",
                  *(["// The arena views (`as_chunks`) need Rust 1.88, whatever MSRV the crate",
                     "// including this module declares.",
                     "#![allow(clippy::incompatible_msrv)]"] if self.arena else []),
                  "",
                  "use tinymind::int16x8::*;" if self.wide else "use tinymind::int8::*;",
                  *([f"use tinymind::int8::train::{{QTrainScales, {adds}mask_clamped_deltas}};"]
                    + (["use tinymind::QValueRoundUp;"] if _codegen().train_format(self.train_value_type) is not None
                       else [])
                    if self.train is not None else []),
                  *(["use tinymind::int8::weight_blob::{self, WeightBlobError, WeightBlobHeader};"]
                    if self.weights_blob else []),
                  *(["use tinymind::int8::detection::{",
                     "    QDetectionParams, QDetectionPostProcess, QDetectionScratch, QDetections,",
                     "};"] if self.detection is not None else []),
                  *(["",
                     "const _: () = assert!(",
                     "    !SINGLE_ROUNDING,",
                     f"    \"this model's weight blob holds constants for two roundings ({sanitize(self.double_only[0])}): "
                     "generate it without a blob, or build without --cfg tinymind_single_rounding\"",
                     ");"] if self.double_only else []),
                  ""]
        return lines

    def input_lines(self):
        """The input's type."""
        lines = []
        if self.stream is not None:
            part = "a row" if self.stream.time_axis == "H" else "a column"
            lines.append(f"/// One input frame: {self.stream.frame_size[-1]} values ({part}"
                         " of the whole-window model's input, NHWC).")
            lines.append(f"pub const FRAME_SIZE: usize = {self.stream.frame_size[-1]};")
            lines.append(f"/// One input frame, the values `step` takes.\npub type Frame = [{self.act}; FRAME_SIZE];")
        elif self.input_shape[0] == "map":
            lines.append(f"/// The input: {_shape_text(self.input_shape)} (height x width x channels, NHWC).")
        else:
            lines.append("/// The input vector.")
        if self.stream is None:
            lines.append(f"pub type Input = {_rust_type(self.input_shape[1:], self.act)};")
        return lines

    def output_lines(self):
        """The output's type and what reads it."""
        lines = []
        if self.uncertainty and self.detection is not None:
            # tinymind (C++)'s emit_model_header's check.
            raise ValueError(f"{self.layers[-1].name}: uncertainty= needs an output of at least two class scores, "
                             f"not a {self.layers[-1].op_type}")
        if self.detection is not None:
            nb, mx, _, _ = self.detection
            lines += [f"/// The output: at most {mx} detections (boxes in the anchors' normalized",
                      "/// coordinates, classes, scores), as TFLite_Detection_PostProcess writes them.",
                      f"pub type Output = QDetections<{mx}>;",
                      "/// Most detections `forward` reports.",
                      f"pub const MAX_DETECTIONS: usize = {mx};",
                      "/// The detection step's scratch, which the caller passes to `forward`. The",
                      "/// model.hpp tinymind (C++)'s generator writes places it in the arena instead,",
                      "/// which safe Rust cannot do.",
                      f"pub type DetectionScratch = QDetectionScratch<{nb}, {mx}>;"]
        else:
            lines.append("/// The output vector." if self.output_shape[0] == "vec" else
                         f"/// The output: {_shape_text(self.output_shape)} (NHWC).")
            lines.append(f"pub type Output = {_rust_type(self.output_shape[1:], self.act)};")
            if self.fomo is not None:
                # tinymind (C++)'s ModelFomoDecoder, with the work space its
                # decode takes.
                gh, gw = self.fomo_grid
                lines += [f"/// Centroid detection from the output (`QFomoDecoder`): a {gh} x {gw} grid of "
                          f"{self.output_shape[3]} class scores",
                          f"/// per cell, class 0 the background; at most {self.fomo} detections, strongest first.",
                          f"pub type FomoDecoder = QFomoDecoder<{gh}, {gw}, {self.output_shape[3]}, {self.fomo}>;",
                          "/// The work space `FomoDecoder::decode` takes.",
                          f"pub type FomoWorkspace = QFomoWorkspace<{gh}, {gw}>;"]
            if self.uncertainty:
                lines += _uncertainty_lines(self.layers[-1], self.output_shape, self.wide)
            if self.recon is not None:
                lines += _reconstruction_lines(self.recon, self.input_shape, self.output_shape, self.wide)
        return lines

    def grid_lines(self):
        """The input's and output's scales and zero points."""
        lines = []
        softmax_note = (" The last layer is a softmax: its output is on TFLite's\n/// probability grid, "
                        "1/256, not on the 1/255 grid ONNX Runtime gives it."
                        if self.layers[-1].op_type == "Softmax" and self.source == "onnx" else "")
        if not self.weights_blob:
            lines += [f"/// Scale of the input tensor.\npub const INPUT_SCALE: f32 = {_f32_literal(self.in_scale)};",
                      f"/// Zero point of the input tensor.\npub const INPUT_ZERO_POINT: {self.act} = {self.in_zp};"]
            if self.detection is None:
                lines += [f"/// Scale of the output tensor.{softmax_note}\npub const OUTPUT_SCALE: f32 = "
                          f"{_f32_literal(self.out_scale)};",
                          f"/// Zero point of the output tensor.\npub const OUTPUT_ZERO_POINT: {self.act} = {self.out_zp};"]
            lines.append("")
        return lines

    def stream_lines(self):
        """The constants and the state of a streaming model."""
        lines = []
        lines += [f"/// Frames the whole-window model's input spans (time along {self.stream.time_axis}).",
                  f"pub const WINDOW_FRAMES: usize = {self.stream.frames[-1]};",
                  "/// Input frames the newest output depends on: `step`'s output is the whole-window",
                  "/// model's from this many frames after `reset` on.",
                  f"pub const RECEPTIVE_FRAMES: usize = {self.stream.receptive_frames};",
                  "/// Bytes of state `step` keeps between calls: the last frames of every tensor a",
                  "/// layer reads several frames of, at these offsets:"]
        for j in sorted(self.stream.history):
            nmj = "input" if j < 0 else sanitize(self.layers[j].name)
            lines.append(f"///   {self.stream.state_offset[j]}: {self.stream.history[j]} frames x {self.stream.frame_size[j]} "
                         f"values of {nmj}")
        lines += [f"pub const STATE_BYTES: usize = {self.stream.state_size};",
                  "/// The state `step` keeps; `reset` it before the first frame.",
                  f"pub type State = [{self.act}; STATE_BYTES];",
                  ""]
        return lines

    def arena_lines(self):
        """The constants that go with `forward_layer` and a row-streamed stage."""
        lines = []
        input_last = max(i for i, l in enumerate(self.layers) if -1 in l.sources)
        lines += ["/// The last layer that reads the input: `forward_layer` needs the input until it has",
                  "/// run.",
                  f"pub const INPUT_LAST_READER: usize = {input_last};",
                  ""]
        if self.stage:
            lines += [f"/// Layers 0 to {self.stage - 1} run as one row-streamed stage: their outputs before the last",
                      "/// live in windows of a few rows and never exist in full.",
                      f"pub const ROW_STREAM_LAYERS: usize = {self.stage};",
                      ""]
        return lines

    def state_lines(self):
        """The state an SVDF keeps between calls."""
        lines = []
        lines += ["/// What the model keeps between calls, as TFLite Micro keeps its variable tensors",
                  "/// between `Invoke()` calls: each SVDF layer's history of its last values per filter,",
                  "/// oldest first. Owned by the caller; [`reset`] it before the first frame, and again",
                  "/// to start a new stream.",
                  "#[derive(Clone, Debug, PartialEq, Eq)]",
                  "pub struct State {"]
        for field, tag, ty, _ in self.stateful:
            lines += [f"    /// `{field}`'s history, `[filter][m]`.", f"    pub {field}: {ty},"]
        lines += ["}", "",
                  "impl State {",
                  "    /// A state of zeros; [`reset`] gives the one TFLite Micro starts from.",
                  "    pub const fn new() -> Self {",
                  "        Self {"]
        lines += [f"            {field}: {zeros}," for field, _, _, zeros in self.stateful]
        lines += ["        }", "    }", "}", "",
                  "impl Default for State {",
                  "    fn default() -> Self {",
                  "        Self::new()",
                  "    }",
                  "}", ""]
        rp = "params: &Params<'_>, " if self.weights_blob else ""
        lines += ["/// Write TFLite Micro's initial state (each SVDF history at its zero point for an",
                  "/// int8 state, 0 for an int16 one).",
                  f"pub fn reset({rp}state: &mut State) {{"]
        for field, tag, _, _ in self.stateful:
            layer_ref = f"params.{tag.lower()}()" if self.weights_blob else tag
            lines.append(f"    {layer_ref}.reset(&mut state.{field});")
        lines += ["}", ""]
        return lines

    def helper_lines(self):
        """The functions `forward` calls that are not in the crate."""
        lines = []
        if self.weights_blob:
            lines += self.blob["params"]
        if self.train is not None:
            lines += self.trn["scales"] + self.trn["lines"]
        if "mean" in self.uses_mean:
            lines += MEAN16_FN if self.native else MEAN_FN
        if "mean_wide" in self.uses_mean:
            lines += MEAN16_WIDE_FN if self.native else MEAN_WIDE_FN
        if self.softmax_cells_fn is not None:
            lines += self.softmax_cells_fn.split("\n")
        return lines

    def forward_lines(self):
        """`forward` and its variants."""
        if not self.arena:
            return [f"/// Run the network on an {'int16' if self.wide else 'int8'} input in the `INPUT` grid.",
                    "pub fn forward(input: &Input) -> Output {"] + self.body + ["}"]
        lines = self.hook_lines()
        hooked = []  # every layer, between the hook's two calls
        for i in range(self.layer_count):
            hooked.append(f"    hook.before({i});")
            hooked += _indented(self.chunks[i], "    ")
            hooked.append(f"    hook.after({i}, {self.out_slices[i]});")
        if self.stream is not None:
            return lines + self.step_lines(hooked)
        lines += self.whole_forward_lines(hooked)
        if self.train is not None:
            lines += [""] + self.trn["backward"]
        if self.adapted:
            lines += _adaptation_lines(
                self.layers, self.adapted, self.adapt_info, self.shapes, self.adapt_pixel_step, self.output_zeros(),
                [c for chunk in self.calibrate_chunks for c in _indented(chunk, "    ")],
                [c for chunk in self.adapted_chunks for c in _indented(chunk, "    ")])
        return lines

    def output_zeros(self):
        """The value the output starts from."""
        return "QDetections::default()" if self.detection is not None else _zeros(self.output_shape[1:], self.act)

    def hook_lines(self):
        """The arena's views, and the hook around every layer."""
        lines = []
        lines += ARENA_VIEWS
        if any("try_view" in c for chunk in self.chunks for c in chunk):
            lines += BAND_VIEWS
        if self.stage:
            lines += ROW_WINDOW
        if self.detection is not None:
            lines += ["/// The `[[T; C]; R]` stored at the start of `s` (a detection head: a row per",
                      "/// anchor).",
                      "fn view2<T, const R: usize, const C: usize>(s: &[T]) -> &[[T; C]; R] {",
                      "    let (rows, _) = s.as_chunks::<C>();",
                      "    rows.first_chunk::<R>().expect(\"the arena plan gives every head its size\")",
                      "}",
                      ""]
        lines += [f"/// Called around every layer of `{'step' if self.stream is not None else 'forward'}_with_hook`: "
                  "`before(layer)` before layer",
                  "/// `layer` (an index into `LAYER_NAMES`), `after(layer, output)` after it, with its",
                  *(["/// output (`LAYER_OUTPUT_SIZES[layer]` values on that layer's grid, which the bound",
                     "/// blob sets). Use it to time layers or to trace activations."] if self.weights_blob else
                    ["/// output (`LAYER_OUTPUT_SIZES[layer]` values on the grid `LAYER_OUTPUT_SCALES[layer]`",
                     "/// / `LAYER_OUTPUT_ZERO_POINTS[layer]`). Use it to time layers or to trace",
                     "/// activations."]),
                  "pub trait Hook {",
                  "    /// Before layer `layer`.",
                  "    fn before(&mut self, _layer: usize) {}",
                  "    /// After layer `layer`, with its output.",
                  f"    fn after(&mut self, _layer: usize, _output: &[{self.act}]) {{}}",
                  "}",
                  "/// The hook that does nothing (it compiles away).",
                  "pub struct NoHook;",
                  "impl Hook for NoHook {}",
                  ""]
        return lines

    def whole_forward_lines(self, hooked):
        """`forward`, `forward_with_hook` and `forward_layer`, whatever the model needs besides its input."""
        arguments = [("input", "&Input")]
        if self.weights_blob or self.train is not None:
            arguments.insert(0, ("params", "&Params<'_>" if self.weights_blob else "&Trainable"))
        if self.stateful:
            arguments.append(("state", "&mut State"))
        arguments.append(("arena", "&mut Arena"))
        if self.detection is not None:
            arguments.append(("scratch", "&mut DetectionScratch"))
        declared = ", ".join(f"{name}: {type_}" for name, type_ in arguments)
        passed = ", ".join(name for name, _ in arguments)
        # A model of one layer puts nothing in the arena, and one without weights reads no params.
        unread = [name for name in ("params", "arena")
                  if name in passed.split(", ") and not re.search(rf"\b{name}\b", "\n".join(hooked))]
        unread = [f"    let _ = {unread[0] if len(unread) == 1 else '(' + ', '.join(unread) + ')'};"] if unread else []
        if self.weights_blob:
            lines = ["/// Run the network with the bound `params` on an input on their input grid, with",
                     "/// every intermediate activation in `arena` (its contents need not be kept between",
                     "/// calls)."]
        elif self.train is not None:
            lines = ["/// Run the network with the trained values in `params` on an input in the `INPUT`",
                     "/// grid, with every intermediate activation in `arena` (`backward` reads it after",
                     "/// this call; otherwise its contents need not be kept between calls)."]
        elif self.detection is not None:
            lines = ["/// Run the network on an input in the `INPUT` grid, with every intermediate",
                     "/// activation in `arena` and the detection step's working state in `scratch`",
                     "/// (neither's contents need be kept between calls)."]
        else:
            lines = ["/// Run the network on an input in the `INPUT` grid, with every intermediate",
                     "/// activation in `arena` (its contents need not be kept between calls)"
                     + (";" if self.stateful else ".")]
            if self.stateful:
                lines.append("/// `state` carries each SVDF's history from one call (one frame) to the next.")
        lines += [f"pub fn forward({declared}) -> Output {{",
                  f"    forward_with_hook({passed}, &mut NoHook)",
                  "}",
                  ""]
        lines += (["/// [`forward`], calling `hook` around every layer (the detection step, the last,",
                   "/// reports no output)."] if self.detection is not None else
                  ["/// [`forward`], calling `hook` around every layer."])
        lines += [f"pub fn forward_with_hook<H: Hook>({declared}, hook: &mut H) -> Output {{",
                  f"    let mut out = {self.output_zeros()};",
                  "    let output = &mut out;"] + unread + hooked + ["    out", "}", ""]
        lines += ["/// Run one layer of [`forward`]: calling it for layer 0, 1, ..., `LAYER_NAMES.len() - 1`",
                  "/// in turn computes what `forward` does, the last layer writing `output`, so the",
                  "/// work can be spread across ticks or between other tasks. `arena` must be left",
                  "/// alone between the calls, and `input` must stay the same until layer",
                  "/// `INPUT_LAST_READER` has run. A layer index out of range does nothing.",
                  f"pub fn forward_layer(layer: usize, {declared}, output: &mut Output) {{"] + unread + [
                  "    match layer {"]
        for i in range(self.layer_count):
            lines += [f"        {i} => {{"] + _indented(self.chunks[i], "            ") + ["        }"]
        return lines + ["        _ => {}", "    }", "}"]

    def step_lines(self, hooked):
        """`reset` and `step` of a streaming model."""
        lines = []
        in_hist = -1 in self.stream.history
        reset = []
        for j in sorted(self.stream.history):
            zp = self.in_zp if j < 0 else self.layers[j].output_zp
            a = self.stream.state_offset[j]
            reset.append(f"    state[{a}..{a + self.stream.history[j] * self.stream.frame_size[j]}].fill({zp});")
        # A model whose layers all read one frame keeps none.
        stateless = [] if reset else ["    let _ = state; // no layer reads an earlier frame"]
        lines += ["/// Clear the state: every history frame becomes the real value 0 (its tensor's",
                  "/// zero point). Call it before the first `step`.",
                  "pub fn reset(state: &mut State) {"] + (reset or stateless) + ["}", ""]
        first = []
        if in_hist:
            k, f, off = self.stream.history[-1], self.stream.frame_size[-1], self.stream.state_offset[-1]
            first = ["    // Slide the input history one frame back and append the new frame.",
                     f"    state.copy_within({off + f}..{off + k * f}, {off});",
                     f"    state[{off + (k - 1) * f}..{off + k * f}].copy_from_slice(frame);"]
        lines += ["/// Feed one input frame (in the `INPUT` grid) and compute the output for the window",
                  "/// of `RECEPTIVE_FRAMES` frames that ends with it: the whole-window model's output for",
                  "/// that window, bit for bit, from the `RECEPTIVE_FRAMES`-th frame after [`reset`] on.",
                  "/// `state` carries the history between calls; `arena` is scratch.",
                  "pub fn step(frame: &Frame, state: &mut State, arena: &mut Arena) -> Output {",
                  "    step_with_hook(frame, state, arena, &mut NoHook)",
                  "}",
                  "",
                  "/// [`step`], calling `hook` around every layer.",
                  "pub fn step_with_hook<H: Hook>(frame: &Frame, state: &mut State, arena: &mut Arena, "
                  "hook: &mut H) -> Output {"] + first + [
                  f"    let mut out = {self.output_zeros()};",
                  "    let output = &mut out;"] + stateless + _unused_arena(hooked) + hooked + ["    out", "}"]
        return lines

    def stage_notes(self, lines):
        """The lines with notes on the row-streamed stage where the hook and `forward_layer` are."""
        # The C++ generator's notes on a row-streamed stage, on the hook and
        # on forward_layer.
        out_lines = []
        for line in lines:
            if line == "pub trait Hook {":
                out_lines += [f"/// Layers 0 to {self.stage - 1} run as one row-streamed stage, inside layer 0's block;",
                              f"/// the outputs of layers 0 to {self.stage - 2} never exist in full, so `after` gets an",
                              "/// empty slice for them."]
            out_lines.append(line)
            if line == "/// `INPUT_LAST_READER` has run. A layer index out of range does nothing.":
                out_lines += [f"/// Layer 0 runs layers 0 to {self.stage - 1}, the row-streamed stage, and layers 1 to",
                              f"/// {self.stage - 1} do nothing."]
        return out_lines

    def save(self, lines):
        """Write the file and format it."""
        # A 16x8 model of reshapes, slices and the like uses nothing of the module.
        glob = "use tinymind::int16x8::*;"
        if glob in lines and not any(re.search(r"\b(acc32|Q[A-Z]\w+|Requantizer(32)?|InputRescale|Tensor|LUT_SIZE|apply_lut|"
                                               r"sigmoid_int16|tanh_int16)\b", line.split("//")[0])
                                     for line in lines if line != glob):
            lines = [line for line in lines if line != glob]
        with open(self.path, "w") as f:
            f.write("\n".join(lines) + "\n")
        rustfmt = shutil.which("rustfmt")
        if rustfmt:
            subprocess.run([rustfmt, "--edition", "2024", self.path], check=True)
        else:
            print("tinymind_import_onnx: rustfmt not found; the module is valid but unformatted",
                  file=sys.stderr)


def emit_rust_module(path: str, name: str, layers: list[OnnxQuantizedLayer],
                     model_note: str = "", int4_dense: bool = False, int4_conv: bool = False,
                     activation_bits: int = 8, arena: bool = False, source: str = "onnx",
                     streaming: bool = False, palette_bits: Optional[int] = None,
                     palette_per_channel: bool = True, weights_blob: bool = False,
                     trainable: Optional[dict] = None, train_value_type: str = "float",
                     adapt: Optional[list] = None, adapt_pixel_step: int = 1, overlap=True,
                     overlap_band_rows: int = 1, lut_palettes: bool = True,
                     fomo: Optional[int] = None, uncertainty: bool = False, row_stream=False,
                     reconstruction: bool = False, input_dims: Optional[tuple] = None,
                     output_dims: Optional[tuple] = None):
    """Write the Rust module for the parsed layers (see check_graph): statics
    for every layer and `forward(&Input) -> Output`.

    The options are tinymind (C++)'s code generator's (emit_model_header), on
    the same numbers (tinymind_model_codegen.py):

    int4_dense: every Dense record runs as a `QDenseInt4` over packed,
    per-channel int4 weights (requantize_int4), its int8 weights unused.
    int4_conv: the same for every Conv record (1x1 ones included), as a
    `QConv2DInt4`, and every DepthwiseConv record, as a
    `QDepthwiseConv2DInt4`. Average pools keep their int8 form.
    palette_bits: run every Dense, Conv and DepthwiseConv record over
    palettized weights (`QDensePalettized`, `QConv2DPalettized`,
    `QDepthwiseConv2DPalettized`): its int8 codes clustered to at most
    2^palette_bits values per output channel (palette_per_channel) or in the
    whole tensor, by tinymind (C++)'s palettize_int8 (exact 1-D k-means, no
    retraining); the scales, biases and requantizers stay the int8 model's.
    activation_bits: 16 runs the model with int16 activations and its int8
    weights (TFLite's 16x8 scheme, `tinymind::int16x8`): every activation grid
    is widened to a symmetric int16 grid over the same real range
    (int16_grid), weight layers take i64 biases and 64-bit requantizers
    (requantize_16x8), Add uses TFLite's int16 parameters (left shift 15),
    Sigmoid and Tanh use 513-entry interpolated int16 tables, and a final
    Softmax becomes TFLite's int16 softmax (output grid 2^-15, zero point 0).

    Vectors are values on the stack. Feature maps live in buffers declared at
    the top of `forward`, one per shape at a time: a layer writes into a
    buffer of its output's shape whose tensor no later layer reads, or a new
    one, and a table or Relu on a map whose input is not read again rewrites
    that buffer in place. A chain needs a buffer per shape it passes through,
    and a residual block keeps its skip tensor until the Add.

    arena: keep every intermediate activation in one arena the caller passes,
    `forward(&Input, &mut Arena) -> Output`, planned by tinymind (C++)'s
    planner (plan_memory: TFLite Micro's greedy-by-size placement, an Add,
    Relu, Sigmoid or Tanh writing over an input that dies there), so the
    arena and its plan are the ones tinymind (C++)'s generated model.hpp
    uses: ARENA_BYTES, BUFFERS, UNSHARED_BYTES, PEAK_LIVE_BYTES, plus
    LAYER_NAMES and WEIGHT_BYTES. Each layer splits the arena around its
    output (`split_at_mut`) and views the parts as typed tensors with
    `as_chunks`, so the module needs Rust 1.88 (the crate itself builds on
    1.85).

    source: "onnx", or "tflite" for the records tools/import_tflite's
    parse_tflite_model writes. Those can carry what an ONNX model never does
    (TFLite's fused-activation clamps on a layer's requantizers, AvgPool2D,
    Mean, a softmax beta, LOGISTIC / TANH tables computed in TFLite Micro's
    fixed point); the back end runs each as tinymind (C++)'s code generator
    does: QAvgPool2D / QGlobalAvgPool2D with the clamp, TFLite's integer
    MEAN as a window sum through one requantizer, and the record's own table.
    None of them has an int16 form (activation_bits=16 refuses them, as the
    C++ generator does).

    Every arena module also has, as tinymind (C++)'s generated model.hpp:
    a `Hook` trait (`before(layer)` and `after(layer, output)` around every
    layer, for timing layers or tracing activations; `NoHook` does nothing and
    compiles away) taken by `forward_with_hook`, `forward_layer(i, ..)`, which
    runs one layer so the work can be spread across ticks, and the grids of
    every layer's output (LAYER_OUTPUT_SIZES, LAYER_OUTPUT_SCALES,
    LAYER_OUTPUT_ZERO_POINTS).

    streaming (needs arena, int8, int8 weights): the module runs a model over
    a window of frames one new frame per call, as tinymind (C++)'s generator
    does with the same option (plan_stream, verbatim in
    tinymind_model_codegen.py): `step(&frame, &mut state, &mut arena)` gives
    the whole-window model's output for the window that ends with that frame,
    bit for bit, from the RECEPTIVE_FRAMES-th frame after `reset(&mut state)`
    on. The state (STATE_BYTES) keeps, between calls, the last frames of every
    tensor a layer reads several frames of; each layer computes one frame.

    weights_blob (needs arena; int8 activations, int8 or palettized weights):
    keep no trained value in the module, as tinymind (C++)'s generator does
    with the same option. Every one (weights, biases, requantizers, zero
    points, the add and softmax parameters, tables, the model's input and
    output grids) lives in a `Params<'a>` that `bind_weights(&blob)` fills
    from a weight blob (`tinymind::int8::weight_blob`): the int8 arrays are
    borrowed from the blob, the rest decoded into `Params`. Its fields, their
    offsets and the LAYOUT_HASH come from tinymind (C++)'s own `_blob_layers`
    (tinymind_model_codegen.py, verbatim), so a blob written by either
    project's `weights_blob()` binds into the module, and `forward` takes the
    params: `forward(&params, &input, &mut arena)`.

    trainable (needs arena; int8 activations and weights, no streaming or
    weights_blob): train these layers on the device (`tinymind::int8::train`),
    as tinymind (C++)'s generator does with the same option and the same plan
    (plan_training and plan_deltas, verbatim in tinymind_model_codegen.py):
    trainable maps a layer name to "bias", "weights" or a list of output
    channels. Their biases (and weights) live in a `Trainable` that
    `forward(&params, &input, &mut arena)` reads; every tensor backward reads
    stays live in the arena to the end of the model; `backward(&mut params,
    &input, &output, &arena, &mut deltas, learning_rate)` takes the logits'
    deltas and one SGD step, in train_value_type ("float", "double" or a
    "qI.F" QValueRoundUp); a model ending in Softmax also gets
    `cross_entropy_deltas`.

    adapt (needs arena; int8 activations and weights, none of the options
    above): names of convolution and depthwise layers to adapt at test time
    (`tinymind::int8::QTtaAdapter`), checked by tinymind (C++)'s
    plan_adaptation (verbatim). The module then also has `calibrate`, which
    runs the model on a clean frame while measuring the adapted layers'
    per-channel accumulator statistics, `calibration_targets`,
    `init_adaptation` and `forward_adapted`, which runs the model with each
    adapted layer recalibrated toward those targets, as tinymind (C++)'s
    generator writes calibrate(), initAdaptation() and forwardAdapted(). An
    adapted layer keeps one requantizer per channel. adapt_pixel_step: the
    statistics read every adapt_pixel_step-th output pixel.

    lut_palettes: a record whose source stored its weights as a lookup
    table (weight_lut_bits: a TFLite model compressed by TFLite Micro's
    tool) runs over palettized weights at that index width when its codes
    fit it, as tinymind (C++)'s layer_palettes picks them, so the module
    keeps the source's compressed size; False stores the decoded int8
    weights (a palettized convolution never overlaps its input in the
    arena, so this can save arena). Without int8 activations and weights,
    or with streaming, weights_blob, trainable or adapt, such records keep
    plain int8 weights either way.

    A softmax over a map (a FOMO model's per-cell class scores; the record's
    Rows is the pixel count) normalizes each pixel's channels, as tinymind
    (C++)'s QSoftmaxFixedPoint1D<Rows, C>; it excludes streaming, trainable
    and adapt. fomo (int8 activations; the last layer such a softmax over a
    [1, H, W, C] map): also write `FomoDecoder`, `QFomoDecoder<H, W, C,
    fomo>`, and its `FomoWorkspace`, as tinymind (C++)'s generator writes
    ModelFomoDecoder.

    uncertainty: also write `model_uncertainty(&Output) -> Prediction`,
    the output's uncertainty score from `tinymind::int8::uncertainty`
    (larger is less certain), as tinymind (C++)'s generator writes
    modelUncertainty: the largest probability turned around when the model
    ends in a softmax, the gap between the two largest outputs turned
    around otherwise. A model whose output is not at least two class scores
    (detection post-processing, an argmax) is refused.

    reconstruction: the model is an autoencoder, whose output copies its
    input; also write `model_reconstruction_error(&Input, &Output) -> u16`,
    the root mean squared error between the two (larger is more anomalous),
    and the `tinymind::int8::QReconstructionError` it uses, `RECONSTRUCTION`,
    as tinymind (C++)'s generator writes modelReconstructionError and
    kModelReconstruction (reconstruction_scores(), in
    tinymind_model_codegen.py, computes the same scores on the host). The
    output must have the input's size and, where the records give them, its
    height, width and channels; a softmax, an argmax, detections, streaming
    and weights_blob are refused.

    input_dims, output_dims: the dimensions the model file gives its input and
    output, batch axis first and channels last. They type `Input` when a layer
    that reads it does not say what its dimensions are (a slice, an activation),
    and `Output` when the last layer does not say what its are. With an arena they
    also do when that layer sees the map with other dimensions (a dense layer on the
    rows of a sequence); without one the module has the layer's."""
    return _ModuleWriter(
        path=path,
        name=name,
        layers=layers,
        model_note=model_note,
        int4_dense=int4_dense,
        int4_conv=int4_conv,
        activation_bits=activation_bits,
        arena=arena,
        source=source,
        streaming=streaming,
        palette_bits=palette_bits,
        palette_per_channel=palette_per_channel,
        weights_blob=weights_blob,
        trainable=trainable,
        train_value_type=train_value_type,
        adapt=adapt,
        adapt_pixel_step=adapt_pixel_step,
        overlap=overlap,
        overlap_band_rows=overlap_band_rows,
        lut_palettes=lut_palettes,
        fomo=fomo,
        uncertainty=uncertainty,
        row_stream=row_stream,
        reconstruction=reconstruction,
        input_dims=input_dims,
        output_dims=output_dims).write()


def onnx_boundary_dims(model_path: str) -> tuple:
    """The dimensions of an ONNX model's input and output as the module holds them
    (emit_rust_module's input_dims and output_dims): a 4-D NCHW tensor as NHWC, and
    a dynamic batch as 1. None when the file leaves another dimension open: the parser
    refuses such an input."""
    import onnx

    graph = onnx.load(model_path, load_external_data=False).graph
    constants = {i.name for i in graph.initializer}

    def dims(value):
        sizes = value.type.tensor_type.shape.dim
        d = [x.dim_value if x.HasField("dim_value") and x.dim_value > 0 else None for x in sizes]
        if None in d[1:]:
            return None
        d[:1] = [1 if x is None else x for x in d[:1]]
        return [d[0], d[2], d[3], d[1]] if len(d) == 4 else d

    return (next((dims(v) for v in graph.input if v.name not in constants), None),
            dims(graph.output[0]) if graph.output else None)


def import_onnx_model(model_path: str, output_path: str, name: str,
                      model_note: str = "", int4_dense: bool = False, int4_conv: bool = False,
                      activation_bits: int = 8, arena: bool = False, palette_bits: Optional[int] = None,
                      palette_per_channel: bool = True, weights_blob: bool = False,
                      blob_path: Optional[str] = None, model_version: int = 0,
                      trainable: Optional[dict] = None, train_value_type: str = "float",
                      adapt: Optional[list] = None, adapt_pixel_step: int = 1, overlap=True,
                      overlap_band_rows: int = 1, fomo: Optional[int] = None,
                      uncertainty: bool = False, row_stream=False,
                      reconstruction: bool = False) -> list[OnnxQuantizedLayer]:
    """Top level: parse the quantized ONNX model, check its graph, and write
    the Rust module (options as emit_rust_module). With weights_blob and a
    blob_path, also write the model's weight blob there (write_weights_blob).
    With reconstruction, an autoencoder whose input and output the module
    keeps in different orders is refused (check_reconstruction_order).
    Returns the parsed layers."""
    if reconstruction:
        check_reconstruction_order(model_path)
    input_dims, output_dims = onnx_boundary_dims(model_path)
    layers = parse_onnx_model(model_path)
    check_graph(model_path, layers)
    emit_rust_module(output_path, name, layers, model_note, int4_dense=int4_dense, int4_conv=int4_conv,
                     activation_bits=activation_bits, arena=arena, palette_bits=palette_bits,
                     palette_per_channel=palette_per_channel, weights_blob=weights_blob,
                     trainable=trainable, train_value_type=train_value_type, adapt=adapt,
                     adapt_pixel_step=adapt_pixel_step, overlap=overlap, overlap_band_rows=overlap_band_rows,
                     fomo=fomo, uncertainty=uncertainty, row_stream=row_stream,
                     reconstruction=reconstruction, input_dims=input_dims, output_dims=output_dims)
    if weights_blob and blob_path is not None:
        write_weights_blob(blob_path, layers, palette_bits, palette_per_channel, model_version)
    return layers


def write_weights_blob(path: str, layers: list[OnnxQuantizedLayer], palette_bits: Optional[int] = None,
                       palette_per_channel: bool = True, model_version: int = 0,
                       layout_hash: Optional[int] = None):
    """Write the weight blob of these records to path: what a module written
    with weights_blob (and the same palette options) binds, byte for byte the
    blob tinymind (C++)'s generator writes (its weights_blob, verbatim in
    tinymind_model_codegen.py). layout_hash, when given (the LAYOUT_HASH of
    the code on the device), must be these records' architecture's, so a
    retrained model's blob is checked against the code before it ships.
    Returns the blob (data, layout_hash, payload_size, model_version)."""
    blob = _codegen().weights_blob(layers, palette_bits, palette_per_channel, model_version=model_version,
                                   layout_hash=layout_hash)
    with open(path, "wb") as f:
        f.write(blob.data)
    return blob


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import command_line  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Import an int8 ONNX model into a tinymind Rust module "
                                             "(layers and forward()).")
    command_line.add_module_options(ap)
    ap.add_argument("--arena", action="store_true",
                    help="one caller-owned arena for all activations: forward(&Input, &mut Arena) -> Output. "
                         "Most options need it, and so do some layers (a module that is not supported without "
                         "it says so)")
    ap.add_argument("--activation-bits", type=int, choices=(8, 16), default=8,
                    help="16: int16 activations with the model's int8 weights (default: 8)")
    args = ap.parse_args(argv)
    if args.blob_for is not None:
        command_line.write_blob_only(args, parse_onnx_model(args.model), write_weights_blob)
        return 0
    options = command_line.module_arguments(args, _codegen())
    layers = import_onnx_model(args.model, args.output, args.name, arena=args.arena,
                               activation_bits=args.activation_bits, **options)
    if args.weights_blob:
        print(f"wrote {options['blob_path']}")
    print(f"wrote {args.output}: {len(layers)} layers ({', '.join(layer.op_type for layer in layers)}) "
          f"from {os.path.basename(args.model)}")
    return 0


if __name__ == "__main__":
    command_line.run(main, "ONNX")
