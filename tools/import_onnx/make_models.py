#!/usr/bin/env python3
"""Build the ONNX importer's example models: tools/import_onnx/models/*.onnx.

  python3 -I tools/import_onnx/make_models.py      (needs torch, onnx, onnxruntime)
  python3 -I tools/import_onnx/make_models.py DIR ae ae_flat      (only these, into DIR)

Each model is a small PyTorch module with seeded random weights, exported to
ONNX (opset 13) and quantized by ONNX Runtime's
`quantize_static` (int8 weights and activations) from 32 seeded calibration
inputs, the way a user quantizes a trained model:

  cnn      QDQ format, per-channel weights. Conv 3x2 (stride 1x2, padding 1x0)
           + ReLU -> pointwise Conv + ReLU -> Conv 3x3 (stride 2) + ReLU ->
           Flatten -> Linear + Tanh -> Linear + Sigmoid -> Linear -> Softmax,
           on a 2 x 8 x 10 input.
  cnn_qop  QOperator format, per-tensor weights. Conv 3x3 (padding 1) + ReLU
           -> pointwise Conv + ReLU -> Flatten -> Linear + ReLU -> Linear
           without bias (QLinearMatMul) -> Sigmoid (QLinearSigmoid), on a
           1 x 6 x 6 input.
  mlp      QDQ format, per-tensor weights. A MatMul with a separate bias Add
           (which the importer folds into one dense layer) -> Tanh -> Linear
           -> Softmax, on 7 inputs.
  resnet   QDQ format, per-channel weights. Conv 3x3 (padding 1) + ReLU ->
           MaxPool 2x2 -> a residual block (depthwise Conv 3x3 + ReLU ->
           pointwise Conv, added to the Tanh of the block's input) ->
           Sigmoid -> AvgPool 2x2 -> global average pool -> Linear, on a
           2 x 8 x 24 input.
  resnet_qop  The same network in QOperator format, per-tensor weights,
           ending in a Softmax (QLinearSoftmax).

The quantized models are committed, so regenerating the Rust modules and the
C++ check needs only the `onnx` package. Rerun this only to change the
models; ONNX Runtime's calibration may differ between its versions.
"""

import os
import sys

import numpy as np
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                      QuantType, quantize_static)

HERE = os.path.dirname(os.path.abspath(__file__))
nn = torch.nn


class Cnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 6, kernel_size=(3, 2), stride=(1, 2), padding=(1, 0))
        self.c2 = nn.Conv2d(6, 4, kernel_size=1)
        self.c3 = nn.Conv2d(4, 5, kernel_size=3, stride=2)
        self.f1 = nn.Linear(5 * 3 * 2, 12)
        self.f2 = nn.Linear(12, 8)
        self.f3 = nn.Linear(8, 4)

    def forward(self, x):
        h = torch.relu(self.c1(x))
        h = torch.relu(self.c2(h))
        h = torch.relu(self.c3(h))
        h = torch.tanh(self.f1(h.flatten(1)))
        h = torch.sigmoid(self.f2(h))
        return torch.softmax(self.f3(h), dim=1)


class CnnQop(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.c2 = nn.Conv2d(4, 3, kernel_size=1)
        self.f1 = nn.Linear(3 * 6 * 6, 10)
        self.f2 = nn.Linear(10, 3, bias=False)

    def forward(self, x):
        h = torch.relu(self.c1(x))
        h = torch.relu(self.c2(h))
        h = torch.relu(self.f1(h.flatten(1)))
        return torch.sigmoid(self.f2(h))


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(7, 9) * 0.4)
        self.b = nn.Parameter(torch.randn(9) * 0.2)
        self.f = nn.Linear(9, 5)

    def forward(self, x):
        h = torch.tanh(torch.matmul(x, self.w) + self.b)
        return torch.softmax(self.f(h), dim=1)


class ResNet(nn.Module):
    """The residual network of tinymind (C++)'s importer tests (ResNetish in
    apps/import_onnx/test_import_onnx.py), with two activation tables on
    feature maps: a tanh of the block's input (which the block still reads
    after it) as the Add's first operand, and a sigmoid of the sum. Unequal
    channel counts and a 2x6 map after pooling catch a wrong depthwise layout,
    swapped Add operands and a wrong pooling window."""

    def __init__(self, softmax=False):
        super().__init__()
        self.softmax = softmax
        self.c1 = nn.Conv2d(2, 5, 3, padding=1)
        self.dw = nn.Conv2d(5, 5, 3, padding=1, groups=5)
        self.pw = nn.Conv2d(5, 5, 1)
        self.f = nn.Linear(5, 4)

    def forward(self, x):
        h = torch.nn.functional.max_pool2d(torch.relu(self.c1(x)), 2)
        h = torch.sigmoid(torch.tanh(h) + self.pw(torch.relu(self.dw(h))))
        h = torch.nn.functional.avg_pool2d(h, 2)
        h = torch.nn.functional.adaptive_avg_pool2d(h, 1).flatten(1)
        y = self.f(h)
        return torch.softmax(y, dim=1) if self.softmax else y


class ResNetSoftmax(ResNet):
    def __init__(self):
        super().__init__(softmax=True)


# The models of tinymind (C++) v21.0's records (from the test models of
# apps/import_onnx/test_import_onnx.py, which check them against ONNX
# Runtime): each exercises what the importer's back end writes as
# QConv2DGeneral, QConvTranspose2D, padded pools, QAddBroadcast,
# QMulBroadcast, QConcatSlice and the hard-swish / hard-sigmoid tables.


class SqueezeExcite(nn.Module):
    """A MobileNetV3 block and a YOLO-style concatenation: hard-swish, a
    squeeze-excite gate (global pool, 1x1 convolutions, hard-sigmoid, a
    [1, C, 1, 1] x [1, C, H, W] broadcast Mul), an element-wise Mul, a Mul by
    a constant, and a Concat of three branches."""

    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 8, 3, padding=1)
        self.a = nn.Conv2d(8, 4, 1)
        self.b = nn.Conv2d(4, 8, 1)
        self.z = nn.Conv2d(3, 6, 1)
        self.u = nn.Conv2d(3, 5, 1)
        self.v = nn.Conv2d(3, 5, 1)
        self.f = nn.Linear(19, 4)
        self.register_buffer("k", torch.tensor(0.75))

    def forward(self, x):
        y = nn.functional.hardswish(self.c(x))
        g = nn.functional.adaptive_avg_pool2d(y, 1)
        g = nn.functional.hardsigmoid(self.b(torch.relu(self.a(g))))
        y = y * g
        w = self.u(x) * self.v(x) * self.k
        y = torch.cat([y, self.z(x), w], 1)
        return self.f(nn.functional.adaptive_avg_pool2d(y, 1).flatten(1))


class DilatedGrouped(nn.Module):
    """A dilated 3x3 convolution, a grouped one (4 groups), a depthwise one
    with depth multiplier 2 and a dilated depthwise one."""

    def __init__(self):
        super().__init__()
        self.d = nn.Conv2d(3, 8, 3, padding=2, dilation=2)
        self.g = nn.Conv2d(8, 8, 3, padding=1, groups=4)
        self.m = nn.Conv2d(8, 16, 3, padding=1, groups=8)
        self.dd = nn.Conv2d(16, 16, 3, padding=(2, 3), dilation=(2, 3), groups=16)
        self.f = nn.Linear(16, 4)

    def forward(self, x):
        h = torch.relu(self.d(x))
        h = torch.relu(self.g(h))
        h = torch.relu(self.m(h))
        h = torch.relu(self.dd(h))
        return self.f(nn.functional.adaptive_avg_pool2d(h, 1).flatten(1))


class Transposed(nn.Module):
    """Transposed convolutions: a 3x3 at stride 2 with padding 1 and
    output_padding 1 (exact 2x upsampling), a 2x2 at stride 2, and a 3x3 at
    strides 1 and 2 with no padding."""

    def __init__(self):
        super().__init__()
        self.a = nn.ConvTranspose2d(3, 6, 3, stride=2, padding=1, output_padding=1)
        self.b = nn.ConvTranspose2d(6, 4, 2, stride=2)
        self.c = nn.ConvTranspose2d(4, 5, 3, stride=(1, 2))
        self.f = nn.Linear(5, 3)

    def forward(self, x):
        h = torch.relu(self.a(x))
        h = torch.relu(self.b(h))
        h = self.c(h)
        return self.f(nn.functional.adaptive_avg_pool2d(h, 1).flatten(1))


class Pools(nn.Module):
    """Padded and ceil_mode pooling over odd sizes: a padded 3x3 / 2 max pool,
    a 3x3 / 2 max pool whose last window runs past the input, and a padded
    3x3 / 2 average pool that averages its input taps only
    (count_include_pad=False)."""

    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(2, 6, 3, padding=1)
        self.pw = nn.Conv2d(6, 6, 1)
        self.f = nn.Linear(6, 4)

    def forward(self, x):
        h = torch.relu(self.c(x))
        h = nn.functional.max_pool2d(h, 3, 1, 1)
        h = nn.functional.max_pool2d(h, 3, 2, ceil_mode=True)
        h = nn.functional.avg_pool2d(h, 3, 2, 1, ceil_mode=True, count_include_pad=False)
        h = torch.relu(self.pw(h))
        return self.f(nn.functional.adaptive_avg_pool2d(h, 1).flatten(1))


class MaxPools(nn.Module):
    """Padded max pools for the 16x8 back end (int16 QMaxPool2D with
    padding): a padded 3x3 / 1 max pool and a ceil_mode 3x3 / 2 one, with only
    layers the 16x8 code generator covers around them."""

    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(2, 6, 3, padding=1)
        self.pw = nn.Conv2d(6, 5, 1)
        self.f = nn.Linear(5, 4)

    def forward(self, x):
        h = torch.relu(self.c(x))
        h = nn.functional.max_pool2d(h, 3, 1, 1)
        h = nn.functional.max_pool2d(h, 3, 2, ceil_mode=True)
        h = torch.relu(self.pw(h))
        return self.f(nn.functional.adaptive_avg_pool2d(h, 1).flatten(1))


class BroadcastAdds(nn.Module):
    """Adds with a constant or broadcast operand: a per-channel [1, C, 1, 1]
    parameter, a scalar constant, and a pooled [1, C, 1, 1] activation added
    to the map it came from (broadcast operand first)."""

    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 6, 3, padding=1)
        self.shift = nn.Parameter(torch.linspace(-0.6, 0.9, 6).reshape(1, 6, 1, 1))
        self.pw = nn.Conv2d(6, 6, 1)
        self.f = nn.Linear(6, 4)

    def forward(self, x):
        h = self.c(x) + self.shift
        h = torch.relu(h) + 0.5
        h = self.pw(h)
        h = nn.functional.adaptive_avg_pool2d(h, 1) + h
        return self.f(nn.functional.adaptive_avg_pool2d(torch.relu(h), 1).flatten(1))


class Gelu(nn.Module):
    """GELU, exact and with the tanh approximation (tinymind (C++) v22.0's
    test model): opset 20 exports each as a Gelu op, which ONNX Runtime
    quantizes as DequantizeLinear -> Gelu -> QuantizeLinear. It leaves an
    activation feeding a Flatten unquantized, so each GELU feeds a
    convolution."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(2, 6, 3)
        self.b = nn.Conv2d(6, 4, 3)
        self.c = nn.Conv2d(4, 4, 1)
        self.fc = nn.Linear(4 * 4 * 4, 5)

    def forward(self, x):
        y = nn.functional.gelu(self.a(x))
        y = nn.functional.gelu(self.b(y), approximate="tanh")
        return self.fc(torch.flatten(self.c(y), 1))


class Elu(nn.Module):
    """ELU with alpha 1 and 0.5 (tinymind (C++)'s test model): ONNX Runtime
    has no quantized Elu and leaves each in float, between a
    DequantizeLinear and the QuantizeLinear of the convolution after it."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(2, 6, 3)
        self.b = nn.Conv2d(6, 4, 3)
        self.c = nn.Conv2d(4, 4, 1)
        self.fc = nn.Linear(4 * 4 * 4, 5)

    def forward(self, x):
        y = nn.functional.elu(self.a(x))
        y = nn.functional.elu(self.b(y), alpha=0.5)
        return self.fc(torch.flatten(self.c(y), 1))


class ElementwiseOps(nn.Module):
    """tinymind (C++) v24.0's ElementwiseOps test model: the element-wise ops
    ONNX Runtime leaves in float (Sub, Max, Min, PRelu), each between
    DequantizeLinear inputs and the QuantizeLinear of the convolution after
    it, and LeakyRelu, which it quantizes. part 0: a Sub of two maps on
    different grids, then a Max whose operands are both on other grids than
    its output. part 1: a Min with a per-channel constant, a Sub of a scalar
    (a table) and a per-channel PRelu. part 2: a broadcast [1, C, 1, 1]
    minuend and a Sub of a per-channel constant."""

    def __init__(self, part):
        super().__init__()
        self.part = part
        self.a = nn.Conv2d(3, 6, 3, padding=1)
        self.b = nn.Conv2d(3, 6, 3, padding=1)
        self.k = nn.Parameter(torch.linspace(-0.5, 0.8, 6).reshape(1, 6, 1, 1))
        self.p = nn.PReLU(6)
        self.c = nn.ModuleList([nn.Conv2d(6, 6, 1) for _ in range(3)])
        self.f = nn.Linear(6 * 8 * 7, 5)

    def forward(self, x):
        a = self.a(x)
        if self.part == 0:
            b = self.b(x)
            h = self.c[0](a - b)
            h = self.c[1](torch.maximum(h, nn.functional.leaky_relu(b, 0.2)))
        elif self.part == 1:
            h = self.c[0](torch.minimum(a, self.k))
            h = self.c[1](h - 0.25)
            h = self.c[2](self.p(h))
        else:
            h = self.c[0](nn.functional.adaptive_avg_pool2d(a, 1) - a)
            h = self.c[1](h - self.k)
        return self.f(h.flatten(1))


class LayoutOps(nn.Module):
    """tinymind (C++) v24.0's LayoutOps test model: a pad of H and W, then of
    the channels (both exported by torch as shape arithmetic the importer
    folds), a nearest resize to a size (more shape arithmetic), a bilinear
    2x resize (QDQ only), a channel split recombined in reverse, a slice
    along H and a transpose of H and W."""

    def __init__(self, bilinear):
        super().__init__()
        self.bilinear = bilinear
        self.a = nn.Conv2d(3, 6, 3, padding=1)
        self.c = nn.ModuleList([nn.Conv2d(6, 6, 1), nn.Conv2d(6, 6, 1), nn.Conv2d(6, 6, 1),
                                nn.Conv2d(6, 6, 3)])
        self.f = nn.LazyLinear(5)

    def forward(self, x):
        h = nn.functional.pad(self.a(x), (1, 2, 0, 1))
        h = self.c[0](nn.functional.pad(h, (0, 0, 0, 0, 1, 1))[:, 1:7])
        h = nn.functional.interpolate(h, size=(13, 6), mode="nearest")
        if self.bilinear:
            h = nn.functional.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.c[1](torch.cat(torch.split(h, [2, 4], dim=1)[::-1], 1))
        h = self.c[2](h[:, :, 2:11, :].permute(0, 1, 3, 2))
        return self.f(self.c[3](h).flatten(1))


class AttentionReduce(nn.Module):
    """tinymind (C++) v24.0's AttentionReduce test model: MatMul of two
    activations, as attention scores (q @ k^T over each channel's H x W map,
    with an explicit transpose), a second MatMul against a one-channel map
    broadcast over the channels, and a ReduceMax over H and W (ONNX Runtime
    leaves it in float and quantizes the result onto a grid of its own)."""

    def __init__(self):
        super().__init__()
        self.q = nn.Conv2d(3, 4, 3, padding=1)
        self.k = nn.Conv2d(3, 4, 1)
        self.v = nn.Conv2d(3, 1, 1)
        self.c = nn.Conv2d(4, 6, 1)
        self.f = nn.Linear(6, 5)

    def forward(self, x):
        s = self.q(x) @ self.k(x).transpose(2, 3)
        s = s @ self.v(x)
        h = self.c(s).amax(dim=(2, 3), keepdim=True)
        return self.f(h.flatten(1))


class FomoNet(nn.Module):
    """tinymind (C++) v25.0's FOMO test model: two strided convolutions down
    to a 4 x 3 grid, a pointwise one to four class scores per cell (class 0
    the background) and a softmax over each cell's (dim 1, the channels)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(1, 8, 3, stride=2, padding=1)
        self.b = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.c = nn.Conv2d(16, 4, 1)

    def forward(self, x):
        return torch.softmax(self.c(torch.relu(self.b(torch.relu(self.a(x))))), dim=1)


class MapAutoencoder(nn.Module):
    """A convolutional autoencoder of 3-channel maps (reconstruction=)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 5, 3, padding=1)
        self.b = nn.Conv2d(5, 3, 3, padding=1)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


class FlatDecoder(nn.Module):
    """As many outputs as inputs, but a vector for a map of 3 channels, which
    the module keeps in another order: reconstruction= refuses it."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 2, 3, stride=2, padding=1)
        self.b = nn.Linear(2 * 3 * 3, 3 * 6 * 5)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)).flatten(1))


# name -> (module, input shape, ONNX Runtime format, per-channel weights,
# gain, torch seed, opset). PyTorch's default initialization shrinks the
# signal layer by layer, so the weights are scaled by the gain: otherwise the
# cnn's softmax gives nearly the same output for every input, and a
# comparison of outputs would check little. Opset 14 exports hard-swish as a
# HardSwish op (13 writes x * HardSigmoid(x)); opset 20 exports GELU as a Gelu
# op (below it, Erf or Tanh arithmetic, which the parser refuses).
MODELS = {
    "cnn": (Cnn, (1, 2, 8, 10), QuantFormat.QDQ, True, 3.0, 1, 13),
    "cnn_qop": (CnnQop, (1, 1, 6, 6), QuantFormat.QOperator, False, 2.0, 2, 13),
    "mlp": (Mlp, (1, 7), QuantFormat.QDQ, False, 1.0, 3, 13),
    "resnet": (ResNet, (1, 2, 8, 24), QuantFormat.QDQ, True, 2.0, 4, 13),
    "resnet_qop": (ResNetSoftmax, (1, 2, 8, 24), QuantFormat.QOperator, False, 2.0, 5, 13),
    "se": (SqueezeExcite, (1, 3, 8, 7), QuantFormat.QDQ, True, 1.0, 6, 14),
    "dilgroup": (DilatedGrouped, (1, 3, 9, 14), QuantFormat.QDQ, True, 1.0, 7, 13),
    "tconv": (Transposed, (1, 3, 5, 4), QuantFormat.QDQ, True, 1.0, 8, 13),
    "pools": (Pools, (1, 2, 9, 14), QuantFormat.QDQ, True, 1.0, 9, 13),
    "bcadd": (BroadcastAdds, (1, 3, 8, 7), QuantFormat.QOperator, True, 1.0, 10, 13),
    "maxpools": (MaxPools, (1, 2, 9, 14), QuantFormat.QDQ, True, 1.0, 11, 13),
    "gelu": (Gelu, (1, 2, 8, 8), QuantFormat.QDQ, True, 1.0, 12, 20),
    "gelu_qop": (Gelu, (1, 2, 8, 8), QuantFormat.QOperator, False, 1.0, 13, 20),
    "elt0": (lambda: ElementwiseOps(0), (1, 3, 8, 7), QuantFormat.QDQ, True, 1.0, 14, 13),
    "elt1": (lambda: ElementwiseOps(1), (1, 3, 8, 7), QuantFormat.QOperator, True, 1.0, 15, 13),
    "elt2": (lambda: ElementwiseOps(2), (1, 3, 8, 7), QuantFormat.QDQ, True, 1.0, 16, 13),
    "layout": (lambda: LayoutOps(True), (1, 3, 8, 7), QuantFormat.QDQ, True, 1.0, 17, 13),
    "layout_qop": (lambda: LayoutOps(False), (1, 3, 8, 7), QuantFormat.QOperator, True, 1.0, 18, 13),
    "attention": (AttentionReduce, (1, 3, 6, 5), QuantFormat.QDQ, True, 1.0, 19, 13),
    "attention_qop": (AttentionReduce, (1, 3, 6, 5), QuantFormat.QOperator, True, 1.0, 20, 13),
    "fomo": (FomoNet, (1, 1, 16, 12), QuantFormat.QDQ, False, 1.0, 21, 13),
    "fomo_qop": (FomoNet, (1, 1, 16, 12), QuantFormat.QOperator, False, 1.0, 22, 13),
    "ae": (MapAutoencoder, (1, 3, 6, 5), QuantFormat.QDQ, True, 2.0, 23, 13),
    "ae_flat": (FlatDecoder, (1, 3, 6, 5), QuantFormat.QDQ, True, 2.0, 24, 13),
    "elu": (Elu, (1, 2, 8, 8), QuantFormat.QDQ, True, 1.0, 25, 13),
    "elu_qop": (Elu, (1, 2, 8, 8), QuantFormat.QOperator, False, 1.0, 26, 13),
}


class Reader(CalibrationDataReader):
    def __init__(self, shape, seed):
        rng = np.random.default_rng(seed)
        self._it = iter([{"input": rng.standard_normal(shape).astype(np.float32)} for _ in range(32)])

    def get_next(self):
        return next(self._it, None)


def build(name: str, out_dir: str) -> str:
    module, shape, fmt, per_channel, gain, seed, opset = MODELS[name]
    torch.manual_seed(seed)
    model = module().eval()
    if any(isinstance(p, nn.parameter.UninitializedParameter) for p in model.parameters()):
        with torch.no_grad():
            model(torch.zeros(shape))   # a LazyLinear takes its size from one forward
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(gain)
    fp32 = os.path.join(out_dir, f"{name}_fp32.onnx")
    torch.onnx.export(model, torch.zeros(shape), fp32, input_names=["input"],
                      output_names=["output"], opset_version=opset, dynamo=False)
    out = os.path.join(out_dir, f"{name}.onnx")
    quantize_static(fp32, out, Reader(shape, 7), quant_format=fmt,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
                    per_channel=per_channel)
    os.remove(fp32)
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "models")
    os.makedirs(out_dir, exist_ok=True)
    for name in sys.argv[2:] or MODELS:
        path = build(name, out_dir)
        print(f"wrote {os.path.relpath(path)} ({os.path.getsize(path)} B)")


if __name__ == "__main__":
    main()
