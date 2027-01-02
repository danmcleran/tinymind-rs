"""Build small int8 TFLite models for testing the translator, without
TensorFlow: the flatbuffer is written with the `tflite` package's schema
builders.

A `Graph` holds tensors and operators; `conv`, `depthwise`, `dense`, `add`,
`mul`, `pad`, `concat`, the pools, `mean`, `softmax`, `logistic`, `tanh`,
`relu`, `reshape`, `lstm` (UNIDIRECTIONAL_SEQUENCE_LSTM), `svdf`, `slice` and
`strided_slice` add a layer, `concat_rows` joins [1, N, k] tensors
along N, and `detection` ends the model in TFLite_Detection_PostProcess (those with weights get deterministic random
int8 weights and int32 biases) and calibrate
each new activation's scale from a float forward pass over sample inputs, so
outputs spread over the int8 range rather than saturating; a fused ReLU's
output covers the values before the ReLU, so the ReLU clips. `build()` returns
the `.tflite` bytes, optionally behind a float input (QUANTIZE) and a float
output (DEQUANTIZE). Only what the tests need is supported.
"""

import flatbuffers
import math

import numpy as np
import tflite

_INT8 = tflite.TensorType.INT8
_INT16 = tflite.TensorType.INT16
_INT32 = tflite.TensorType.INT32
_INT64 = tflite.TensorType.INT64
_FLOAT32 = tflite.TensorType.FLOAT32
_ACT = {"none": tflite.ActivationFunctionType.NONE, "relu": tflite.ActivationFunctionType.RELU,
        "relu6": tflite.ActivationFunctionType.RELU6,
        "relu_n1_to_1": tflite.ActivationFunctionType.RELU_N1_TO_1}


def _apply_act(y: np.ndarray, act: str) -> np.ndarray:
    if act == "relu":
        return np.maximum(y, 0)
    if act == "relu6":
        return np.clip(y, 0, 6)
    if act == "relu_n1_to_1":
        return np.clip(y, -1, 1)
    return y


class _Tensor:
    def __init__(self, shape, dtype, scales=None, zps=None, data=None, qdim=0, name="", variable=False):
        self.shape, self.dtype, self.scales, self.zps = list(shape), dtype, scales, zps
        self.data, self.qdim, self.name, self.variable = data, qdim, name, variable
        self.signature = None   # the shape with -1 for a size the converter does not know


class Graph:
    def __init__(self, seed: int, input_shape, input_scale: float, input_zp: int, samples: int = 16,
                 sixteen: bool = False, int32_bias: bool = False):
        """sixteen: TFLite's 16x8 scheme (int16 activations with zero point
        0, int8 weights, int64 biases, or int32 ones with int32_bias)."""
        self.rng = np.random.default_rng(seed)
        self.sixteen = sixteen
        self.act = _INT16 if sixteen else _INT8
        self.qmin, self.qmax = (-32768, 32767) if sixteen else (-128, 127)
        self.bias_type, self.bias_np = ((_INT32, np.int32) if not sixteen or int32_bias else (_INT64, np.int64))
        self.tensors: list[_Tensor] = []
        self.ops: list[tuple] = []
        self.opcodes: list[int] = []
        # Float values of every activation over the sample inputs, for calibration.
        self.values: dict[int, np.ndarray] = {}
        x = self.rng.integers(self.qmin, self.qmax + 1, (samples,) + tuple(input_shape[1:]))
        x = x.astype(np.int16 if sixteen else np.int8)
        self.samples = x
        self.input = self._add(_Tensor(input_shape, self.act, [input_scale], [input_zp], name="input"))
        self.values[self.input] = (x.astype(np.float64) - input_zp) * np.float32(input_scale)

    def _add(self, t: _Tensor) -> int:
        self.tensors.append(t)
        return len(self.tensors) - 1

    def _activation(self, value: np.ndarray, name: str, cover=None) -> int:
        """A new int8 activation tensor whose scale covers `cover` (default
        `value`; float, with the batch of samples first)."""
        cover = value if cover is None else cover
        lo, hi = min(float(cover.min()), 0.0), max(float(cover.max()), 0.0)
        if self.sixteen:
            # int16 activations are symmetric, zero point 0.
            scale = np.float32(max(-lo, hi, 1e-6) / 32767.0)
            zp = 0
        else:
            scale = np.float32(max(hi - lo, 1e-6) / 255.0)
            zp = int(np.clip(round(-128 - lo / float(scale)), -128, 127))
        t = self._add(_Tensor((1,) + value.shape[1:], self.act, [float(scale)], [zp], name=name))
        self.values[t] = value
        return t

    def _q(self, t: int) -> tuple:
        return np.float32(self.tensors[t].scales[0]), self.tensors[t].zps[0]

    def _real(self, t: int) -> np.ndarray:
        """`values[t]` rounded onto t's int8 grid and back: what the next
        layer sees."""
        s, z = self._q(t)
        q = np.clip(np.round(self.values[t] / float(s)) + z, self.qmin, self.qmax)
        return (q - z) * float(s)

    def _op(self, code: int, inputs, outputs, options_type: int, options: dict):
        if code not in self.opcodes:
            self.opcodes.append(code)
        self.ops.append((self.opcodes.index(code), list(inputs), list(outputs), options_type, options))

    def conv(self, x: int, filters: int, k: int, padding: str = "same", act: str = "none",
             stride: int = 1, kw: int = None, dilation: int = 1, groups: int = 1) -> int:
        """CONV_2D, per-channel weights; a k x kw kernel (kw defaults to k). Filters
        split into groups, which must divide them and the input's channels."""
        _, H, W, C = self.tensors[x].shape
        kh, kw = k, k if kw is None else kw
        w = self.rng.integers(-127, 128, (filters, kh, kw, C // groups)).astype(np.int8)
        ws = (self.rng.uniform(0.005, 0.03, filters)).astype(np.float32)
        s_in, _ = self._q(x)
        b = self.rng.integers(-2000, 2000, filters).astype(self.bias_np)
        bs = (np.float64(s_in) * ws.astype(np.float64)).astype(np.float32)
        wt = self._add(_Tensor(w.shape, _INT8, [float(v) for v in ws], [0] * filters, w, 0, "w"))
        bt = self._add(_Tensor(b.shape, self.bias_type, [float(v) for v in bs], [0] * filters, b, 0, "b"))
        # Every filter over every input channel, with zeros for the channels of other
        # groups and between the taps of a dilated kernel.
        taps, c = w.astype(np.float64) * ws[:, None, None, None], C // groups
        kh, kw = dilation * (kh - 1) + 1, dilation * (kw - 1) + 1
        wf = np.zeros((filters, kh, kw, C))
        for f in range(filters):
            group = f // (filters // groups)
            wf[f, ::dilation, ::dilation, group * c:(group + 1) * c] = taps[f]
        xr = self._pad_same(self._real(x), kh, stride, kw) if padding == "same" else self._real(x)
        OH, OW = (xr.shape[1] - kh) // stride + 1, (xr.shape[2] - kw) // stride + 1
        y = np.zeros((xr.shape[0], OH, OW, filters))
        for i in range(OH):
            for j in range(OW):
                win = xr[:, i * stride:i * stride + kh, j * stride:j * stride + kw, :]
                y[:, i, j, :] = np.einsum("nhwc,fhwc->nf", win, wf)
        y += b * bs.astype(np.float64)
        # A fused activation's output is calibrated over the values before it,
        # so it clips something (a real converter calibrates after it, where a
        # fused ReLU changes nothing).
        out = self._activation(_apply_act(y, act), "conv", cover=y)
        opts = {"padding": tflite.Padding.SAME if padding == "same" else tflite.Padding.VALID,
                "act": _ACT[act], "stride": stride, "dilation": dilation}
        self._op(tflite.BuiltinOperator.CONV_2D, [x, wt, bt], [out], tflite.BuiltinOptions.Conv2DOptions, opts)
        return out

    def transpose_conv(self, x: int, filters: int, k: int, stride: int = 1, padding: str = "same",
                       act: str = "none") -> int:
        """TRANSPOSE_CONV, a square kernel (at least as large as the stride) with per-channel
        weights, and a constant output shape."""
        _, H, W, C = self.tensors[x].shape
        w = self.rng.integers(-127, 128, (filters, k, k, C)).astype(np.int8)
        ws = (self.rng.uniform(0.005, 0.03, filters)).astype(np.float32)
        b = self.rng.integers(-2000, 2000, filters).astype(self.bias_np)
        bs = (np.float64(self._q(x)[0]) * ws.astype(np.float64)).astype(np.float32)
        wt = self._add(_Tensor(w.shape, _INT8, [float(v) for v in ws], [0] * filters, w, 0, "tc_w"))
        bt = self._add(_Tensor(b.shape, self.bias_type, [float(v) for v in bs], [0] * filters, b, 0, "tc_b"))
        xr, full = self._real(x), [(n - 1) * stride + k for n in (H, W)]
        size = [H * stride, W * stride] if padding == "same" else full
        y = np.zeros((xr.shape[0], *full, filters))
        taps = w.astype(np.float64) * ws[:, None, None, None]
        for i in range(H):
            for j in range(W):
                y[:, i * stride:i * stride + k, j * stride:j * stride + k] += np.einsum(
                    "nc,fhwc->nhwf", xr[:, i, j], taps)
        before = (k - stride) // 2 if padding == "same" else 0
        y = y[:, before:before + size[0], before:before + size[1]] + b * bs.astype(np.float64)
        shape = np.array([1, *size, filters], np.int32)
        st = self._add(_Tensor((4,), _INT32, data=shape, name="tc_shape"))
        out = self._activation(_apply_act(y, act), "tconv", cover=y)
        opts = {"padding": tflite.Padding.SAME if padding == "same" else tflite.Padding.VALID,
                "act": _ACT[act], "stride": stride}
        self._op(tflite.BuiltinOperator.TRANSPOSE_CONV, [st, wt, x, bt], [out],
                 tflite.BuiltinOptions.TransposeConvOptions, opts)
        return out

    @staticmethod
    def _pad_same(xr: np.ndarray, k: int, stride: int, kw: int = None) -> np.ndarray:
        """TFLite's SAME padding of a [N, H, W, C] float map for a k x kw
        kernel (extra row and column at the bottom and right)."""
        pads = []
        for size, k in zip(xr.shape[1:3], (k, k if kw is None else kw)):
            out = (size + stride - 1) // stride
            total = max((out - 1) * stride + k - size, 0)
            pads.append((total // 2, total - total // 2))
        return np.pad(xr, ((0, 0), pads[0], pads[1], (0, 0)))

    def depthwise(self, x: int, k: int, padding: str = "same", act: str = "none", stride: int = 1,
                  per_channel: bool = True, kw: int = None, multiplier: int = 1, dilation: int = 1) -> int:
        """DEPTHWISE_CONV_2D; a k x kw kernel (kw defaults to k) and a depth
        multiplier (output channel o reads input channel o // multiplier)."""
        _, H, W, C_in = self.tensors[x].shape
        C = C_in * multiplier
        kh, kw = k, k if kw is None else kw
        w = self.rng.integers(-127, 128, (1, kh, kw, C)).astype(np.int8)
        n_scales = C if per_channel else 1
        ws = (self.rng.uniform(0.01, 0.05, n_scales)).astype(np.float32)
        s_in, _ = self._q(x)
        b = self.rng.integers(-2000, 2000, C).astype(self.bias_np)
        bs = (np.float64(s_in) * np.resize(ws, C).astype(np.float64)).astype(np.float32)
        wt = self._add(_Tensor(w.shape, _INT8, [float(v) for v in ws], [0] * n_scales, w, 3, "dw_w"))
        bt = self._add(_Tensor(b.shape, self.bias_type, [float(v) for v in bs], [0] * C, b, 0, "dw_b"))
        taps = w[0].astype(np.float64) * np.resize(ws, C)[None, None, :]
        kh, kw = dilation * (kh - 1) + 1, dilation * (kw - 1) + 1
        wf = np.zeros((kh, kw, C))
        wf[::dilation, ::dilation] = taps
        xr = self._pad_same(self._real(x), kh, stride, kw) if padding == "same" else self._real(x)
        xr = np.repeat(xr, multiplier, axis=3)
        OH, OW = (xr.shape[1] - kh) // stride + 1, (xr.shape[2] - kw) // stride + 1
        y = np.zeros((xr.shape[0], OH, OW, C))
        for i in range(OH):
            for j in range(OW):
                win = xr[:, i * stride:i * stride + kh, j * stride:j * stride + kw, :]
                y[:, i, j, :] = np.einsum("nhwc,hwc->nc", win, wf)
        y += b * bs.astype(np.float64)
        out = self._activation(_apply_act(y, act), "dwconv", cover=y)
        opts = {"padding": tflite.Padding.SAME if padding == "same" else tflite.Padding.VALID,
                "act": _ACT[act], "stride": stride, "multiplier": multiplier,
                "dilation": dilation}
        self._op(tflite.BuiltinOperator.DEPTHWISE_CONV_2D, [x, wt, bt], [out],
                 tflite.BuiltinOptions.DepthwiseConv2DOptions, opts)
        return out

    def dense(self, x: int, units: int, per_channel: bool = False, act: str = "none",
              bias: bool = True, gain: float = 1.0, rows: bool = False) -> int:
        """FULLY_CONNECTED over the input flattened (NHWC order), batch 1.
        gain scales the weight scales (and so the outputs), e.g. to keep a
        following softmax or LOGISTIC off its rails. rows: the same layer on
        every row of values along the last axis, as a Keras Dense on a sequence."""
        kept = list(self.tensors[x].shape[1:-1]) if rows else []
        n_in = int(np.prod(self.tensors[x].shape[1:])) // int(np.prod(kept))
        w = self.rng.integers(-127, 128, (units, n_in)).astype(np.int8)
        n_scales = units if per_channel else 1
        ws = (gain * self.rng.uniform(0.003, 0.02, n_scales)).astype(np.float32)
        s_in, _ = self._q(x)
        inputs = [x, self._add(_Tensor(w.shape, _INT8, [float(v) for v in ws], [0] * n_scales, w, 0, "fc_w"))]
        xr = self._real(x).reshape(len(self.samples), *kept, n_in)
        y = xr @ (w.astype(np.float64) * np.resize(ws, units)[:, None]).T
        if bias:
            b = self.rng.integers(-3000, 3000, units).astype(self.bias_np)
            bs = (np.float64(s_in) * np.resize(ws, units).astype(np.float64)).astype(np.float32)
            # A per-tensor layer's bias has one scale (TFLite reads a bias with
            # several as per channel and checks its first scale against 0).
            bias_scales = [float(v) for v in bs] if per_channel else [float(bs[0])]
            inputs.append(self._add(_Tensor(b.shape, self.bias_type, bias_scales, [0] * len(bias_scales), b, 0,
                                            "fc_b")))
            y += b * bs.astype(np.float64)
        else:
            inputs.append(-1)
        out = self._activation(_apply_act(y, act), "fc", cover=y)
        self._op(tflite.BuiltinOperator.FULLY_CONNECTED, inputs, [out],
                 tflite.BuiltinOptions.FullyConnectedOptions, {"act": _ACT[act], "keep_dims": rows})
        return out

    def add(self, a: int, b: int, act: str = "none") -> int:
        y = self._real(a) + self._real(b)
        out = self._activation(_apply_act(y, act), "add", cover=y)
        self._op(tflite.BuiltinOperator.ADD, [a, b], [out], tflite.BuiltinOptions.AddOptions, {"act": _ACT[act]})
        return out

    def _pool(self, code: int, x: int, k: int, stride: int, act: str, reduce, kw: int = None) -> int:
        xr = self._real(x)
        n, H, W, C = xr.shape
        kh, kw = k, k if kw is None else kw
        OH, OW = (H - kh) // stride + 1, (W - kw) // stride + 1
        y = np.zeros((n, OH, OW, C))
        for i in range(OH):
            for j in range(OW):
                y[:, i, j, :] = reduce(xr[:, i * stride:i * stride + kh, j * stride:j * stride + kw, :])
        s, z = self._q(x)
        out = self._add(_Tensor((1, OH, OW, C), self.act, [float(s)], [z], name="pool"))
        self.values[out] = _apply_act(y, act)
        self._op(code, [x], [out], tflite.BuiltinOptions.Pool2DOptions,
                 {"kh": kh, "kw": kw, "stride": stride, "act": _ACT[act]})
        return out

    def max_pool(self, x: int, k: int, stride: int = None, kw: int = None, act: str = "none") -> int:
        """MAX_POOL_2D, VALID, a k x kw window (kw defaults to k); the output
        keeps the input's quantization."""
        return self._pool(tflite.BuiltinOperator.MAX_POOL_2D, x, k, stride or k, act,
                          lambda win: win.max(axis=(1, 2)), kw)

    def avg_pool(self, x: int, k: int, stride: int = None, act: str = "none", kw: int = None) -> int:
        """AVERAGE_POOL_2D, VALID, a k x kw window (kw defaults to k); the
        output keeps the input's quantization."""
        return self._pool(tflite.BuiltinOperator.AVERAGE_POOL_2D, x, k, stride or k, act,
                          lambda win: win.mean(axis=(1, 2)), kw)

    def mean(self, x: int, keep_dims: bool = False, over=(1, 2)) -> int:
        """MEAN over H and W, as Keras' GlobalAveragePooling2D converts, or over
        other axes."""
        axes = self._add(_Tensor((len(over),), _INT32, None, None, np.array(over, np.int32), name="axes"))
        y = self._real(x).mean(axis=tuple(over), keepdims=keep_dims)
        out = self._activation(y, "mean")
        self._op(tflite.BuiltinOperator.MEAN, [x, axes], [out], tflite.BuiltinOptions.ReducerOptions,
                 {"keep_dims": keep_dims})
        return out

    def _fixed(self, x: int, code: int, y: np.ndarray, scale: float, zp: int, name: str,
               otype: int = 0, options: dict = None) -> int:
        if self.sixteen and code in (tflite.BuiltinOperator.SOFTMAX, tflite.BuiltinOperator.LOGISTIC,
                                     tflite.BuiltinOperator.TANH):
            # int16 SOFTMAX, LOGISTIC and TANH output on the 2^-15 grid.
            scale, zp = 1.0 / 32768.0, 0
        out = self._add(_Tensor((1,) + y.shape[1:], self.act, [scale], [zp], name=name))
        self.values[out] = y
        self._op(code, [x], [out], otype, options or {})
        return out

    def softmax(self, x: int, beta: float = 1.0) -> int:
        xr = self._real(x) * beta
        e = np.exp(xr - xr.max(axis=-1, keepdims=True))
        return self._fixed(x, tflite.BuiltinOperator.SOFTMAX, e / e.sum(axis=-1, keepdims=True), 1.0 / 256, -128,
                           "softmax", tflite.BuiltinOptions.SoftmaxOptions, {"beta": beta})

    def logistic(self, x: int) -> int:
        return self._fixed(x, tflite.BuiltinOperator.LOGISTIC, 1 / (1 + np.exp(-self._real(x))), 1.0 / 256, -128,
                           "sigmoid")

    def tanh(self, x: int) -> int:
        return self._fixed(x, tflite.BuiltinOperator.TANH, np.tanh(self._real(x)), 1.0 / 128, 0, "tanh")

    def gelu(self, x: int, approximate: bool = False) -> int:
        """GELU (exact, or the tanh approximation), its output grid
        calibrated over the samples (about [-0.17, max input])."""
        xr = self._real(x)
        if approximate:
            y = 0.5 * xr * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (xr + 0.044715 * xr ** 3)))
        else:
            y = 0.5 * xr * (1.0 + np.vectorize(math.erf)(xr / math.sqrt(2.0)))
        out = self._activation(y, "gelu_tanh" if approximate else "gelu")
        self._op(tflite.BuiltinOperator.GELU, [x], [out], tflite.BuiltinOptions.GeluOptions,
                 {"approximate": approximate})
        return out

    def elu(self, x: int, extra_reader: bool = False, keep_float: bool = False) -> int:
        """ELU as TFLiteConverter writes it, which has no quantized form of
        it: DEQUANTIZE -> ELU -> QUANTIZE, the output grid calibrated over the
        samples. For the refusal tests, extra_reader gives the DEQUANTIZE's
        output a second reader (a float LOGISTIC), and keep_float returns ELU's float output."""
        xr = self._real(x)
        shape = self.tensors[x].shape
        real = self._add(_Tensor(shape, _FLOAT32, name="elu_in"))
        self._op(tflite.BuiltinOperator.DEQUANTIZE, [x], [real], 0, {})
        y = self._add(_Tensor(shape, _FLOAT32, name="elu_out"))
        self._op(tflite.BuiltinOperator.ELU, [real], [y], 0, {})
        if keep_float:
            return y
        out = self._activation(np.where(xr > 0, xr, np.expm1(np.minimum(xr, 0))), "elu")
        self._op(tflite.BuiltinOperator.QUANTIZE, [y], [out], 0, {})
        if extra_reader:
            sigmoid = self._add(_Tensor(shape, _FLOAT32, name="sigmoid"))
            self._op(tflite.BuiltinOperator.LOGISTIC, [real], [sigmoid], 0, {})
            again = self._add(_Tensor(shape, self.act, [1.0 / 256.0], [-128], name="again"))
            self._op(tflite.BuiltinOperator.QUANTIZE, [sigmoid], [again], 0, {})
        return out

    def relu(self, x: int) -> int:
        s, z = self._q(x)
        return self._fixed(x, tflite.BuiltinOperator.RELU, np.maximum(self._real(x), 0), float(s), z, "relu")

    def relu_to(self, x: int, six: bool = False) -> int:
        """RELU, or RELU6, onto a grid of its own, as the converter writes one
        that it does not fuse into the layer before it."""
        y = _apply_act(self._real(x), "relu6" if six else "relu")
        out = self._activation(y, "relu")
        self._op(tflite.BuiltinOperator.RELU6 if six else tflite.BuiltinOperator.RELU, [x], [out], 0, {})
        return out

    def tile(self, x: int, times) -> int:
        """TILE, as Keras' UpSampling1D and UpSampling2D convert."""
        times = [int(n) for n in times]
        m = self._add(_Tensor((len(times),), _INT32, None, None, np.array(times, np.int32), name="multiples"))
        s, z = self._q(x)
        y = np.tile(self._real(x), (1, *times[1:]))
        out = self._add(_Tensor((1,) + y.shape[1:], self.act, [float(s)], [z], name="tile"))
        self.values[out] = y
        self._op(tflite.BuiltinOperator.TILE, [x, m], [out], tflite.BuiltinOptions.TileOptions, {})
        return out

    def reshape(self, x: int, shape) -> int:
        """RESHAPE to `shape` (batch first), with the shape as a constant
        operand; the output keeps the input's quantization."""
        st = self._add(_Tensor((len(shape),), _INT32, None, None, np.array(shape, np.int32), name="shape"))
        s, z = self._q(x)
        out = self._add(_Tensor(shape, self.act, [float(s)], [z], name="reshape"))
        self.values[out] = self._real(x).reshape((len(self.samples),) + tuple(shape[1:]))
        self._op(tflite.BuiltinOperator.RESHAPE, [x, st], [out], tflite.BuiltinOptions.ReshapeOptions,
                 {"shape": list(shape)})
        return out

    def mul(self, a: int, b: int, act: str = "none") -> int:
        y = self._real(a) * self._real(b)
        out = self._activation(np.maximum(y, 0) if act == "relu" else y, "mul", cover=y)
        self._op(tflite.BuiltinOperator.MUL, [a, b], [out], tflite.BuiltinOptions.MulOptions, {"act": _ACT[act]})
        return out

    def pad(self, x: int, top: int, bottom: int, left: int, right: int, front: int = 0, back: int = 0,
            value: int = None) -> int:
        """PAD over H, W and (front/back) the channels with the zero point;
        value: PADV2 with that stored int8 value instead."""
        p = np.array([[0, 0], [top, bottom], [left, right], [front, back]], np.int32)
        pt = self._add(_Tensor(p.shape, _INT32, None, None, p, name="paddings"))
        s, z = self._q(x)
        fill = 0.0 if value is None else (value - z) * float(s)
        y = np.pad(self._real(x), ((0, 0), (top, bottom), (left, right), (front, back)), constant_values=fill)
        out = self._add(_Tensor((1,) + y.shape[1:], _INT8, [float(s)], [z], name="pad"))
        self.values[out] = y
        if value is None:
            self._op(tflite.BuiltinOperator.PAD, [x, pt], [out], tflite.BuiltinOptions.PadOptions, {})
        else:
            v = self._add(_Tensor((), _INT8, [float(s)], [z], np.array(value, np.int8), name="pad_value"))
            self._op(tflite.BuiltinOperator.PADV2, [x, pt, v], [out], tflite.BuiltinOptions.PadV2Options, {})
        return out

    def constant(self, value, like: int = None, name: str = "constant") -> int:
        """An int8 constant operand holding `value` (float, any shape): on
        `like`'s grid when given, else on its own (range including 0)."""
        value = np.asarray(value, np.float64)
        if like is not None:
            s, z = self._q(like)
            s = float(s)
        else:
            lo, hi = min(float(value.min()), 0.0), max(float(value.max()), 0.0)
            s = float(np.float32(max(hi - lo, 1e-6) / 255.0))
            z = int(np.clip(round(-128 - lo / s), -128, 127))
        q = np.clip(np.round(value / s) + z, -128, 127).astype(np.int8)
        t = self._add(_Tensor(value.shape, _INT8, [s], [z], q, name=name))
        self.values[t] = (q.astype(np.float64) - z) * s
        return t

    def sub(self, a: int, b: int, act: str = "none") -> int:
        """SUB, either operand broadcast (a scalar or a channel vector)."""
        y = self._real(a) - self._real(b)
        out = self._activation(_apply_act(y, act), "sub", cover=y)
        self._op(tflite.BuiltinOperator.SUB, [a, b], [out], tflite.BuiltinOptions.SubOptions, {"act": _ACT[act]})
        return out

    def _minmax(self, code: int, a: int, b: int, pick, name: str) -> int:
        # TFLite compares the stored values: every operand on one grid.
        s, z = self._q(a)
        assert self._q(b) == (s, z), f"{name} operands must share their quantization"
        y = pick(self._real(a), self._real(b))
        out = self._add(_Tensor((1,) + y.shape[1:], _INT8, [float(s)], [z], name=name))
        self.values[out] = y
        self._op(code, [a, b], [out], tflite.BuiltinOptions.MaximumMinimumOptions, {})
        return out

    def maximum(self, a: int, b: int) -> int:
        return self._minmax(tflite.BuiltinOperator.MAXIMUM, a, b, np.maximum, "maximum")

    def minimum(self, a: int, b: int) -> int:
        return self._minmax(tflite.BuiltinOperator.MINIMUM, a, b, np.minimum, "minimum")

    def leaky_relu(self, x: int, alpha: float) -> int:
        xr = self._real(x)
        out = self._activation(np.where(xr >= 0, xr, alpha * xr), "leaky_relu")
        self._op(tflite.BuiltinOperator.LEAKY_RELU, [x], [out], tflite.BuiltinOptions.LeakyReluOptions,
                 {"alpha": alpha})
        return out

    def prelu(self, x: int, alpha_shape, lo: float = -0.5, hi: float = 0.8) -> int:
        """PRELU with random slopes in [lo, hi] of shape alpha_shape (Keras:
        (1, 1, C) with shared_axes=[1, 2], or the whole (H, W, C))."""
        alpha = self.constant(self.rng.uniform(lo, hi, tuple(alpha_shape)), name="alpha")
        xr = self._real(x)
        out = self._activation(np.where(xr >= 0, xr, self.values[alpha] * xr), "prelu")
        self._op(tflite.BuiltinOperator.PRELU, [x, alpha], [out], 0, {})
        return out

    def reduce_max(self, x: int, axes, keep_dims: bool = False) -> int:
        """REDUCE_MAX over `axes` (of the batched shape); the output keeps
        the input's quantization."""
        at = self._add(_Tensor((len(axes),), _INT32, None, None, np.array(axes, np.int32), name="axes"))
        y = self._real(x).max(axis=tuple(axes), keepdims=keep_dims)
        s, z = self._q(x)
        out = self._add(_Tensor((1,) + y.shape[1:], _INT8, [float(s)], [z], name="reduce_max"))
        self.values[out] = y
        self._op(tflite.BuiltinOperator.REDUCE_MAX, [x, at], [out], tflite.BuiltinOptions.ReducerOptions,
                 {"keep_dims": keep_dims})
        return out

    def arg_max(self, x: int, axis: int) -> int:
        """ARG_MAX over `axis`, int32 indices (the model's output)."""
        at = self._add(_Tensor((1,), _INT32, None, None, np.array([axis], np.int32), name="axis"))
        y = self._real(x).argmax(axis=axis)
        out = self._add(_Tensor((1,) + y.shape[1:], _INT32, name="arg_max"))
        self.values[out] = y
        self._op(tflite.BuiltinOperator.ARG_MAX, [x, at], [out], tflite.BuiltinOptions.ArgMaxOptions, {})
        return out

    def concat(self, a: int, b: int) -> int:
        """CONCATENATION along channels; `a` and `b` must share one
        quantization, which the output takes."""
        s, z = self._q(a)
        assert self._q(b) == (s, z), "concat inputs must share their quantization"
        y = np.concatenate([self._real(a), self._real(b)], axis=3)
        out = self._add(_Tensor((1,) + y.shape[1:], _INT8, [float(s)], [z], name="concat"))
        self.values[out] = y
        self._op(tflite.BuiltinOperator.CONCATENATION, [a, b], [out],
                 tflite.BuiltinOptions.ConcatenationOptions, {"axis": 3})
        return out

    def concat_rows(self, a: int, b: int) -> int:
        """CONCATENATION along axis 1 of two [1, N, k] tensors on one
        quantization (an SSD's heads joined along the anchors)."""
        s, z = self._q(a)
        assert self._q(b) == (s, z), "concat inputs must share their quantization"
        y = np.concatenate([self._real(a), self._real(b)], axis=1)
        out = self._add(_Tensor((1,) + y.shape[1:], _INT8, [float(s)], [z], name="concat_rows"))
        self.values[out] = y
        self._op(tflite.BuiltinOperator.CONCATENATION, [a, b], [out],
                 tflite.BuiltinOptions.ConcatenationOptions, {"axis": 1})
        return out

    def detection(self, boxes: int, scores: int, anchors, **options) -> list:
        """TFLite_Detection_PostProcess over int8 heads `boxes` [1, N, 4] and
        `scores` [1, N, classes]: a DEQUANTIZE per head, a constant float
        anchor tensor (N x 4: y, x, h, w) and the custom operator with its
        flexbuffer options (max_detections, use_regular_nms, ... as TFLite
        names them), as a converter writes it. Returns the four float outputs
        (boxes, classes, scores, count) for `build(outputs=...)`."""
        from flatbuffers import flexbuffers
        floats = []
        for t in (boxes, scores):
            f = self._add(_Tensor(self.tensors[t].shape, _FLOAT32, name=self.tensors[t].name + "_float"))
            self._op(tflite.BuiltinOperator.DEQUANTIZE, [t], [f], 0, {})
            floats.append(f)
        n = self.tensors[boxes].shape[1]
        a = self._add(_Tensor((n, 4), _FLOAT32, None, None, np.asarray(anchors, np.float32), name="anchors"))
        m = options["max_detections"]
        outs = [self._add(_Tensor((1, m, 4), _FLOAT32, name="detection_boxes")),
                self._add(_Tensor((1, m), _FLOAT32, name="detection_classes")),
                self._add(_Tensor((1, m), _FLOAT32, name="detection_scores")),
                self._add(_Tensor((1,), _FLOAT32, name="num_detections"))]
        fbb = flexbuffers.Builder()
        with fbb.Map():
            for k, v in options.items():
                if isinstance(v, bool):
                    fbb.Bool(k, v)
                elif isinstance(v, int):
                    fbb.Int(k, v)
                else:
                    fbb.Float(k, v)
        self._op(("CUSTOM", "TFLite_Detection_PostProcess"), floats + [a], outs, 0,
                 {"custom": bytes(fbb.Finish())})
        return outs

    def lstm(self, x: int, units: int, cell_clip: float = 0.0, gain: float = 1.0) -> int:
        """UNIDIRECTIONAL_SEQUENCE_LSTM over x [1, T, IN] (batch major), every
        step's hidden state out [1, T, units]: as TFLiteConverter writes a
        Keras LSTM, without peepholes, projection or layer norm. Per-tensor
        int8 gate weights, int32 biases on the input's grid times the input
        weights', an int8 hidden state on the output's grid and an int16 cell
        state on a power-of-two scale, both variable tensors. cell_clip clips
        the cell (TFLM clips on the cell's grid; calibration does not)."""
        _, steps, n_in = self.tensors[x].shape
        s_x, _ = self._q(x)
        ws = (gain * self.rng.uniform(0.01, 0.04, 8)).astype(np.float32)
        wx = [self.rng.integers(-127, 128, (units, n_in)).astype(np.int8) for _ in range(4)]
        wh = [self.rng.integers(-127, 128, (units, units)).astype(np.int8) for _ in range(4)]
        bs = [(np.float64(s_x) * np.float64(ws[g])) for g in range(4)]
        b = [self.rng.integers(-int(0.5 / v), int(0.5 / v), units).astype(np.int32) for v in bs]
        xr = self._real(x)
        n = len(self.samples)
        h = np.zeros((n, units))
        c = np.zeros((n, units))
        out = np.zeros((n, steps, units))
        cells = []

        def sig(v):
            return 1.0 / (1.0 + np.exp(-v))
        for t in range(steps):
            pre = [xr[:, t] @ (wx[g].astype(np.float64) * float(ws[g])).T
                   + h @ (wh[g].astype(np.float64) * float(ws[4 + g])).T + b[g] * float(np.float32(bs[g]))
                   for g in range(4)]
            c = sig(pre[1]) * c + sig(pre[0]) * np.tanh(pre[2])
            if cell_clip > 0:
                c = np.clip(c, -cell_clip, cell_clip)
            cells.append(c)
            h = sig(pre[3]) * np.tanh(c)
            out[:, t] = h
        y = self._activation(out, "lstm")
        s_y, z_y = self._q(y)
        c_max = max(float(np.abs(np.array(cells)).max()), 1e-3)
        s_c = 2.0 ** math.ceil(math.log2(c_max / 32767.0))
        tensors = [x]
        for g in range(4):
            tensors.append(self._add(_Tensor(wx[g].shape, _INT8, [float(ws[g])], [0], wx[g], 0, f"lstm_wx{g}")))
        for g in range(4):
            tensors.append(self._add(_Tensor(wh[g].shape, _INT8, [float(ws[4 + g])], [0], wh[g], 0, f"lstm_wh{g}")))
        tensors += [-1, -1, -1]
        for g in range(4):
            tensors.append(self._add(_Tensor(b[g].shape, _INT32, [float(np.float32(bs[g]))], [0], b[g], 0,
                                             f"lstm_b{g}")))
        tensors += [-1, -1]
        tensors.append(self._add(_Tensor((1, units), _INT8, [float(s_y)], [z_y], name="lstm_h", variable=True)))
        tensors.append(self._add(_Tensor((1, units), _INT16, [s_c], [0], name="lstm_c", variable=True)))
        tensors += [-1, -1, -1, -1]
        self._op(tflite.BuiltinOperator.UNIDIRECTIONAL_SEQUENCE_LSTM, tensors, [y],
                 tflite.BuiltinOptions.UnidirectionalSequenceLSTMOptions, {"cell_clip": cell_clip})
        return y

    def svdf(self, x: int, units: int, rank: int, memory: int, state_bits: int = 16,
             state_zp: int = 0, gain: float = 1.0) -> int:
        """SVDF over x [1, IN], one frame per invocation; the state is a
        variable tensor [1, units * rank * memory] of state_bits. Calibrated
        on the samples taken as consecutive frames from a zero state (as
        `tflm(..., stateful=True)` runs them)."""
        n_in = self.tensors[x].shape[1]
        nf = units * rank
        s_x, _ = self._q(x)
        st, st_np = (_INT16, np.int16) if state_bits == 16 else (_INT8, np.int8)
        lim = 2047 if state_bits == 16 else 127
        s_wf = np.float32(gain * 0.01)
        s_wt = np.float32(1.0 / lim)
        wf = self.rng.integers(-127, 128, (nf, n_in)).astype(np.int8)
        wt = self.rng.integers(-lim, lim + 1, (nf, memory)).astype(st_np)
        xr = self._real(x).reshape(len(self.samples), n_in)
        feat = xr @ (wf.astype(np.float64) * float(s_wf)).T          # [frames, filters]
        # An int16 state covers the feature values; an int8 one two thirds of
        # them, so the largest clamp to the int8 range. With a nonzero state
        # zero point such a value would leave the range when stored, where
        # TFLM's kernel wraps and tinymind's QSvdf holds it, so there the state
        # covers them all.
        steps = 32767.0 if state_bits == 16 else 126.0 - abs(state_zp) if state_zp else 190.0
        s_s = np.float32(max(float(np.abs(feat).max()), 1e-6) / steps)
        bias_scale = np.float32(np.float64(s_s) * np.float64(s_wt))
        b = self.rng.integers(-int(0.5 / float(bias_scale)), int(0.5 / float(bias_scale)), units).astype(np.int32)
        hist = np.zeros((nf, memory))
        out = []
        for f in range(len(self.samples)):
            hist = np.concatenate([hist[:, 1:], feat[f][:, None]], axis=1)
            per = (hist * wt.astype(np.float64) * float(s_wt)).sum(axis=1)
            out.append(per.reshape(units, rank).sum(axis=1) + b * float(bias_scale))
        y = self._activation(np.array(out), "svdf")
        inputs = [x, self._add(_Tensor(wf.shape, _INT8, [float(s_wf)], [0], wf, 0, "svdf_wf")),
                  self._add(_Tensor(wt.shape, st, [float(s_wt)], [0], wt, 0, "svdf_wt")),
                  self._add(_Tensor(b.shape, _INT32, [float(bias_scale)], [0], b, 0, "svdf_b")),
                  self._add(_Tensor((1, nf * memory), st, [float(s_s)], [state_zp], name="svdf_state",
                                    variable=True))]
        self._op(tflite.BuiltinOperator.SVDF, inputs, [y], tflite.BuiltinOptions.SVDFOptions, {"rank": rank})
        return y

    def _copy(self, x: int, value: np.ndarray, name: str) -> int:
        """A new activation on x's grid holding value (a slice of x)."""
        t = self._add(_Tensor((1,) + value.shape[1:], self.act, list(self.tensors[x].scales),
                              list(self.tensors[x].zps), name=name))
        self.values[t] = value
        return t

    def slice(self, x: int, begin, size) -> int:
        """SLICE (size -1: to the end) with constant int32 begin and size."""
        shape = self.tensors[x].shape
        ends = [shape[d] if size[d] < 0 else begin[d] + size[d] for d in range(len(shape))]
        value = self.values[x][tuple([slice(None)] + [slice(b, e) for b, e in zip(begin[1:], ends[1:])])]
        y = self._copy(x, value, "slice")
        bt = self._add(_Tensor((len(begin),), _INT32, data=np.asarray(begin, np.int32), name="slice_begin"))
        st = self._add(_Tensor((len(size),), _INT32, data=np.asarray(size, np.int32), name="slice_size"))
        self._op(tflite.BuiltinOperator.SLICE, [x, bt, st], [y], tflite.BuiltinOptions.SliceOptions, {})
        return y

    def strided_slice(self, x: int, begin, end, begin_mask: int = 0, end_mask: int = 0,
                      shrink_axis_mask: int = 0) -> int:
        """STRIDED_SLICE with unit strides (what the importer supports)."""
        shape = self.tensors[x].shape
        spans = []
        for d, n in enumerate(shape):
            b = 0 if (begin_mask >> d) & 1 else (begin[d] + n if begin[d] < 0 else begin[d])
            if (shrink_axis_mask >> d) & 1:
                e = b + 1
            else:
                e = n if (end_mask >> d) & 1 else (end[d] + n if end[d] < 0 else end[d])
            spans.append((b, e))
        value = self.values[x][tuple([slice(None)] + [slice(b, e) for b, e in spans[1:]])]
        keep = [d for d in range(1, len(shape)) if not (shrink_axis_mask >> d) & 1]
        value = value.reshape((value.shape[0],) + tuple(value.shape[d] for d in keep))
        y = self._copy(x, value, "strided_slice")
        ts = [self._add(_Tensor((len(v),), _INT32, data=np.asarray(v, np.int32), name=nm))
              for v, nm in ((begin, "ss_begin"), (end, "ss_end"), ([1] * len(shape), "ss_strides"))]
        self._op(tflite.BuiltinOperator.STRIDED_SLICE, [x] + ts, [y], tflite.BuiltinOptions.StridedSliceOptions,
                 {"begin_mask": begin_mask, "end_mask": end_mask, "shrink_axis_mask": shrink_axis_mask})
        return y

    def resize(self, x: int, height: int, width: int, bilinear: bool = False, align_corners: bool = False,
               half_pixel_centers: bool = False) -> int:
        """RESIZE_BILINEAR or RESIZE_NEAREST_NEIGHBOR to height x width; the
        output keeps the input's quantization. The float values (for the
        layers after) follow TFLite's coordinate rules in float64."""
        _, H, W, C = self.tensors[x].shape
        xr = self._real(x)

        def coords(n_in, n_out):
            if align_corners and n_out > 1:
                scale = (n_in - 1) / (n_out - 1)
            else:
                scale = n_in / n_out
            off = 0.5 if half_pixel_centers else 0.0
            return [(o + off) * scale - (off if bilinear else 0.0) for o in range(n_out)]

        if bilinear:
            def taps(n_in, n_out):
                out = []
                for v in coords(n_in, n_out):
                    lo = max(int(np.floor(v)), 0)
                    out.append((min(lo, n_in - 1), min(lo + 1, n_in - 1), v - np.floor(v) if v >= 0 else 0.0))
                return out
            y = np.zeros((xr.shape[0], height, width, C))
            for r, (r0, r1, fr) in enumerate(taps(H, height)):
                for c, (c0, c1, fc) in enumerate(taps(W, width)):
                    y[:, r, c] = ((1 - fr) * ((1 - fc) * xr[:, r0, c0] + fc * xr[:, r0, c1])
                                  + fr * ((1 - fc) * xr[:, r1, c0] + fc * xr[:, r1, c1]))
        else:
            def idx(n_in, n_out):
                f = np.floor if not align_corners else (lambda v: np.floor(v + 0.5))
                return [min(max(int(f(v)), 0), n_in - 1) for v in coords(n_in, n_out)]
            y = xr[:, idx(H, height)][:, :, idx(W, width)]
        st = self._add(_Tensor((2,), _INT32, data=np.array([height, width], np.int32), name="size"))
        out = self._copy(x, y, "resize")
        code = tflite.BuiltinOperator.RESIZE_BILINEAR if bilinear else tflite.BuiltinOperator.RESIZE_NEAREST_NEIGHBOR
        otype = (tflite.BuiltinOptions.ResizeBilinearOptions if bilinear
                 else tflite.BuiltinOptions.ResizeNearestNeighborOptions)
        self._op(code, [x, st], [out], otype, {"align_corners": align_corners,
                                               "half_pixel_centers": half_pixel_centers})
        return out

    def transpose(self, x: int, perm) -> int:
        """TRANSPOSE by `perm` (of the batched shape, perm[0] = 0)."""
        assert perm[0] == 0
        y = np.transpose(self.values[x], perm)
        pt = self._add(_Tensor((len(perm),), _INT32, data=np.asarray(perm, np.int32), name="perm"))
        out = self._copy(x, y, "transpose")
        self._op(tflite.BuiltinOperator.TRANSPOSE, [x, pt], [out], tflite.BuiltinOptions.TransposeOptions, {})
        return out

    def split(self, x: int, axis: int, sizes) -> list:
        """SPLIT into equal pieces (sizes an int: their count) or SPLIT_V
        (sizes a list) along `axis` of the batched shape; each output keeps
        the input's quantization."""
        n = self.tensors[x].shape[axis]
        lengths = [n // sizes] * sizes if isinstance(sizes, int) else list(sizes)
        assert sum(lengths) == n
        outs, at = [], 0
        for k, length in enumerate(lengths):
            sl = [slice(None)] * len(self.tensors[x].shape)
            sl[axis] = slice(at, at + length)
            outs.append(self._copy(x, self.values[x][tuple(sl)], f"split_{k}"))
            at += length
        at_t = self._add(_Tensor((), _INT32, data=np.array(axis, np.int32), name="split_axis"))
        if isinstance(sizes, int):
            self._op(tflite.BuiltinOperator.SPLIT, [at_t, x], outs, tflite.BuiltinOptions.SplitOptions,
                     {"num_splits": sizes})
        else:
            st = self._add(_Tensor((len(lengths),), _INT32, data=np.array(lengths, np.int32), name="size_splits"))
            self._op(tflite.BuiltinOperator.SPLIT_V, [x, st, at_t], outs, tflite.BuiltinOptions.SplitVOptions,
                     {"num_splits": len(lengths)})
        return outs

    def batch_matmul(self, a: int, b: int, adj_x: bool = False, adj_y: bool = False) -> int:
        """BATCH_MATMUL of two activations, or of an activation by a constant
        (`b` from `constant`, its batch dimensions without the leading 1)."""
        av, bv = self._real(a), self._real(b)
        if adj_x:
            av = np.swapaxes(av, -1, -2)
        if adj_y:
            bv = np.swapaxes(bv, -1, -2)
        y = np.matmul(av, bv)
        out = self._activation(y, "batch_matmul")
        self._op(tflite.BuiltinOperator.BATCH_MATMUL, [a, b], [out], tflite.BuiltinOptions.BatchMatMulOptions,
                 {"adj_x": adj_x, "adj_y": adj_y})
        return out

    def share(self, *ts: int):
        """Give activations `ts` one quantization covering them all (as a
        converter does before concatenating them, or for MAXIMUM)."""
        lo = min(min(float(self.values[t].min()) for t in ts), 0.0)
        hi = max(max(float(self.values[t].max()) for t in ts), 0.0)
        scale = float(np.float32(max(hi - lo, 1e-6) / 255.0))
        zp = int(np.clip(round(-128 - lo / scale), -128, 127))
        for t in ts:
            self.tensors[t].scales, self.tensors[t].zps = [scale], [zp]

    def build(self, output, float_input: bool = False, float_output: bool = False) -> bytes:
        """The model's bytes. float_input: the model takes a float32 tensor and
        QUANTIZEs it onto the int8 input's grid; float_output: it DEQUANTIZEs
        its int8 output to float32. output may be a list of tensors (the
        outputs of `detection`)."""
        model_in, model_out = self.input, output
        saved = (list(self.tensors), list(self.ops), list(self.opcodes))
        if float_input:
            model_in = self._add(_Tensor(self.tensors[self.input].shape, _FLOAT32, name="float_input"))
            self._op(tflite.BuiltinOperator.QUANTIZE, [model_in], [self.input], 0, {})
            self.ops.insert(0, self.ops.pop())
        if float_output:
            model_out = self._add(_Tensor(self.tensors[output].shape, _FLOAT32, name="float_output"))
            self._op(tflite.BuiltinOperator.DEQUANTIZE, [output], [model_out], 0, {})
        try:
            return self._build(model_in, model_out)
        finally:
            self.tensors, self.ops, self.opcodes = saved

    def _build(self, model_input: int, output: int) -> bytes:
        b = flatbuffers.Builder(1024)

        def ivec(values, dtype=np.int32):
            return b.CreateNumpyVector(np.asarray(values, dtype))

        # Buffers: 0 is the empty sentinel; constant tensors get their own.
        buffer_data = [None]
        tensor_buffer = []
        for t in self.tensors:
            if t.data is not None:
                buffer_data.append(np.ascontiguousarray(t.data).astype(t.data.dtype.newbyteorder("<")).tobytes())
                tensor_buffer.append(len(buffer_data) - 1)
            else:
                tensor_buffer.append(0)
        buffers = []
        for data in buffer_data:
            vec = b.CreateNumpyVector(np.frombuffer(data, np.uint8)) if data else None
            tflite.BufferStart(b)
            if vec is not None:
                tflite.BufferAddData(b, vec)
            buffers.append(tflite.BufferEnd(b))

        tensors = []
        for t, buf in zip(self.tensors, tensor_buffer):
            name = b.CreateString(t.name)
            shape = ivec(t.shape)
            signature = None if t.signature is None else ivec(t.signature)
            quant = None
            if t.scales is not None:
                sv = b.CreateNumpyVector(np.asarray(t.scales, np.float32))
                zv = b.CreateNumpyVector(np.asarray(t.zps, np.int64))
                tflite.QuantizationParametersStart(b)
                tflite.QuantizationParametersAddScale(b, sv)
                tflite.QuantizationParametersAddZeroPoint(b, zv)
                tflite.QuantizationParametersAddQuantizedDimension(b, t.qdim)
                quant = tflite.QuantizationParametersEnd(b)
            tflite.TensorStart(b)
            tflite.TensorAddShape(b, shape)
            if signature is not None:
                tflite.TensorAddShapeSignature(b, signature)
            tflite.TensorAddType(b, t.dtype)
            tflite.TensorAddBuffer(b, buf)
            tflite.TensorAddName(b, name)
            if quant is not None:
                tflite.TensorAddQuantization(b, quant)
            if t.variable:
                tflite.TensorAddIsVariable(b, True)
            tensors.append(tflite.TensorEnd(b))

        ops = []
        for opcode, inputs, outputs, otype, o in self.ops:
            shape_vec = ivec(o["shape"]) if otype == tflite.BuiltinOptions.ReshapeOptions else None
            custom = b.CreateNumpyVector(np.frombuffer(o["custom"], np.uint8)) if "custom" in o else None
            opt = None
            if otype == tflite.BuiltinOptions.Conv2DOptions:
                tflite.Conv2DOptionsStart(b)
                tflite.Conv2DOptionsAddPadding(b, o["padding"])
                tflite.Conv2DOptionsAddStrideW(b, o.get("stride", 1))
                tflite.Conv2DOptionsAddStrideH(b, o.get("stride", 1))
                tflite.Conv2DOptionsAddFusedActivationFunction(b, o["act"])
                tflite.Conv2DOptionsAddDilationWFactor(b, o["dilation"])
                tflite.Conv2DOptionsAddDilationHFactor(b, o["dilation"])
                opt = tflite.Conv2DOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.TransposeConvOptions:
                tflite.TransposeConvOptionsStart(b)
                tflite.TransposeConvOptionsAddPadding(b, o["padding"])
                tflite.TransposeConvOptionsAddStrideW(b, o["stride"])
                tflite.TransposeConvOptionsAddStrideH(b, o["stride"])
                tflite.TransposeConvOptionsAddFusedActivationFunction(b, o["act"])
                opt = tflite.TransposeConvOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.TileOptions:
                tflite.TileOptionsStart(b)
                opt = tflite.TileOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.MulOptions:
                tflite.MulOptionsStart(b)
                tflite.MulOptionsAddFusedActivationFunction(b, o["act"])
                opt = tflite.MulOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.PadOptions:
                tflite.PadOptionsStart(b)
                opt = tflite.PadOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.PadV2Options:
                tflite.PadV2OptionsStart(b)
                opt = tflite.PadV2OptionsEnd(b)
            elif otype == tflite.BuiltinOptions.SubOptions:
                tflite.SubOptionsStart(b)
                tflite.SubOptionsAddFusedActivationFunction(b, o["act"])
                opt = tflite.SubOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.MaximumMinimumOptions:
                tflite.MaximumMinimumOptionsStart(b)
                opt = tflite.MaximumMinimumOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.LeakyReluOptions:
                tflite.LeakyReluOptionsStart(b)
                tflite.LeakyReluOptionsAddAlpha(b, o["alpha"])
                opt = tflite.LeakyReluOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.ArgMaxOptions:
                tflite.ArgMaxOptionsStart(b)
                tflite.ArgMaxOptionsAddOutputType(b, _INT32)
                opt = tflite.ArgMaxOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.DepthwiseConv2DOptions:
                tflite.DepthwiseConv2DOptionsStart(b)
                tflite.DepthwiseConv2DOptionsAddPadding(b, o["padding"])
                tflite.DepthwiseConv2DOptionsAddStrideW(b, o["stride"])
                tflite.DepthwiseConv2DOptionsAddStrideH(b, o["stride"])
                tflite.DepthwiseConv2DOptionsAddDepthMultiplier(b, o.get("multiplier", 1))
                tflite.DepthwiseConv2DOptionsAddFusedActivationFunction(b, o["act"])
                tflite.DepthwiseConv2DOptionsAddDilationWFactor(b, o["dilation"])
                tflite.DepthwiseConv2DOptionsAddDilationHFactor(b, o["dilation"])
                opt = tflite.DepthwiseConv2DOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.FullyConnectedOptions:
                tflite.FullyConnectedOptionsStart(b)
                tflite.FullyConnectedOptionsAddFusedActivationFunction(b, o["act"])
                tflite.FullyConnectedOptionsAddKeepNumDims(b, o["keep_dims"])
                opt = tflite.FullyConnectedOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.AddOptions:
                tflite.AddOptionsStart(b)
                tflite.AddOptionsAddFusedActivationFunction(b, o["act"])
                opt = tflite.AddOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.Pool2DOptions:
                tflite.Pool2DOptionsStart(b)
                tflite.Pool2DOptionsAddPadding(b, tflite.Padding.VALID)
                tflite.Pool2DOptionsAddStrideW(b, o["stride"])
                tflite.Pool2DOptionsAddStrideH(b, o["stride"])
                tflite.Pool2DOptionsAddFilterWidth(b, o["kw"])
                tflite.Pool2DOptionsAddFilterHeight(b, o["kh"])
                tflite.Pool2DOptionsAddFusedActivationFunction(b, o["act"])
                opt = tflite.Pool2DOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.ReducerOptions:
                tflite.ReducerOptionsStart(b)
                tflite.ReducerOptionsAddKeepDims(b, o["keep_dims"])
                opt = tflite.ReducerOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.SoftmaxOptions:
                tflite.SoftmaxOptionsStart(b)
                tflite.SoftmaxOptionsAddBeta(b, o["beta"])
                opt = tflite.SoftmaxOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.ReshapeOptions:
                tflite.ReshapeOptionsStart(b)
                tflite.ReshapeOptionsAddNewShape(b, shape_vec)
                opt = tflite.ReshapeOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.GeluOptions:
                tflite.GeluOptionsStart(b)
                tflite.GeluOptionsAddApproximate(b, o["approximate"])
                opt = tflite.GeluOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.ConcatenationOptions:
                tflite.ConcatenationOptionsStart(b)
                tflite.ConcatenationOptionsAddAxis(b, o["axis"])
                tflite.ConcatenationOptionsAddFusedActivationFunction(b, tflite.ActivationFunctionType.NONE)
                opt = tflite.ConcatenationOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.UnidirectionalSequenceLSTMOptions:
                tflite.UnidirectionalSequenceLSTMOptionsStart(b)
                tflite.UnidirectionalSequenceLSTMOptionsAddFusedActivationFunction(
                    b, tflite.ActivationFunctionType.TANH)
                tflite.UnidirectionalSequenceLSTMOptionsAddCellClip(b, o["cell_clip"])
                tflite.UnidirectionalSequenceLSTMOptionsAddTimeMajor(b, False)
                opt = tflite.UnidirectionalSequenceLSTMOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.SVDFOptions:
                tflite.SVDFOptionsStart(b)
                tflite.SVDFOptionsAddRank(b, o["rank"])
                tflite.SVDFOptionsAddFusedActivationFunction(b, tflite.ActivationFunctionType.NONE)
                opt = tflite.SVDFOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.ResizeBilinearOptions:
                tflite.ResizeBilinearOptionsStart(b)
                tflite.ResizeBilinearOptionsAddAlignCorners(b, o["align_corners"])
                tflite.ResizeBilinearOptionsAddHalfPixelCenters(b, o["half_pixel_centers"])
                opt = tflite.ResizeBilinearOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.ResizeNearestNeighborOptions:
                tflite.ResizeNearestNeighborOptionsStart(b)
                tflite.ResizeNearestNeighborOptionsAddAlignCorners(b, o["align_corners"])
                tflite.ResizeNearestNeighborOptionsAddHalfPixelCenters(b, o["half_pixel_centers"])
                opt = tflite.ResizeNearestNeighborOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.TransposeOptions:
                tflite.TransposeOptionsStart(b)
                opt = tflite.TransposeOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.SplitOptions:
                tflite.SplitOptionsStart(b)
                tflite.SplitOptionsAddNumSplits(b, o["num_splits"])
                opt = tflite.SplitOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.SplitVOptions:
                tflite.SplitVOptionsStart(b)
                tflite.SplitVOptionsAddNumSplits(b, o["num_splits"])
                opt = tflite.SplitVOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.BatchMatMulOptions:
                tflite.BatchMatMulOptionsStart(b)
                tflite.BatchMatMulOptionsAddAdjX(b, o["adj_x"])
                tflite.BatchMatMulOptionsAddAdjY(b, o["adj_y"])
                opt = tflite.BatchMatMulOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.SliceOptions:
                tflite.SliceOptionsStart(b)
                opt = tflite.SliceOptionsEnd(b)
            elif otype == tflite.BuiltinOptions.StridedSliceOptions:
                tflite.StridedSliceOptionsStart(b)
                tflite.StridedSliceOptionsAddBeginMask(b, o["begin_mask"])
                tflite.StridedSliceOptionsAddEndMask(b, o["end_mask"])
                tflite.StridedSliceOptionsAddShrinkAxisMask(b, o["shrink_axis_mask"])
                opt = tflite.StridedSliceOptionsEnd(b)
            iv, ov = ivec(inputs), ivec(outputs)
            tflite.OperatorStart(b)
            tflite.OperatorAddOpcodeIndex(b, opcode)
            tflite.OperatorAddInputs(b, iv)
            tflite.OperatorAddOutputs(b, ov)
            tflite.OperatorAddBuiltinOptionsType(b, otype)
            if opt is not None:
                tflite.OperatorAddBuiltinOptions(b, opt)
            if custom is not None:
                tflite.OperatorAddCustomOptions(b, custom)
                tflite.OperatorAddCustomOptionsFormat(b, tflite.CustomOptionsFormat.FLEXBUFFERS)
            ops.append(tflite.OperatorEnd(b))

        def table_vector(items):
            b.StartVector(4, len(items), 4)
            for item in reversed(items):
                b.PrependUOffsetTRelative(item)
            return b.EndVector()

        tv, opv = table_vector(tensors), table_vector(ops)
        inv, outv = ivec([model_input]), ivec(output if isinstance(output, list) else [output])
        tflite.SubGraphStart(b)
        tflite.SubGraphAddTensors(b, tv)
        tflite.SubGraphAddInputs(b, inv)
        tflite.SubGraphAddOutputs(b, outv)
        tflite.SubGraphAddOperators(b, opv)
        sub = tflite.SubGraphEnd(b)

        codes = []
        for code in self.opcodes:
            name = None
            if isinstance(code, tuple):  # ("CUSTOM", its name)
                name, code = b.CreateString(code[1]), tflite.BuiltinOperator.CUSTOM
            tflite.OperatorCodeStart(b)
            tflite.OperatorCodeAddDeprecatedBuiltinCode(b, min(code, 127))
            tflite.OperatorCodeAddBuiltinCode(b, code)
            if name is not None:
                tflite.OperatorCodeAddCustomCode(b, name)
            tflite.OperatorCodeAddVersion(b, 1)
            codes.append(tflite.OperatorCodeEnd(b))
        cv, sv, bv = table_vector(codes), table_vector([sub]), table_vector(buffers)
        tflite.ModelStart(b)
        tflite.ModelAddVersion(b, 3)
        tflite.ModelAddOperatorCodes(b, cv)
        tflite.ModelAddSubgraphs(b, sv)
        tflite.ModelAddBuffers(b, bv)
        model = tflite.ModelEnd(b)
        b.Finish(model, file_identifier=b"TFL3")
        return bytes(b.Output())
