#!/usr/bin/env python3
"""Parity of this importer's calibration and quantization with tinymind's
(apps/import_pytorch/tinymind_import.py, from TINYMIND_DIR, default
../tinymind): on several models, every tensor's (scale, zero point), every weight
scale, and every int8 weight and int32 bias must be identical. The models are
dense chains, and the convolutional examples of example_cnn.py (tinymind's
importer has no pooling or flatten layers, so there each one runs inside the
next layer's float forward, as example_cnn.py --cpp does), and the LSTM
models of example_lstm.py (hidden and cell scales, per-gate weight scales,
int8 weights and int32 gate biases too). Also: the softmax
parameters it bakes equal tinymind's C++ buildQSoftmaxFixedPointParams on the
504 calibrations of tests/golden/softmax/stdout.txt. And: layers whose i32 sum
some input could overflow are refused, layers at the limit are not. And: the ELU
table equals the ten tables tinymind (C++) took from TFLite Micro
(unit_test/quantization/qelu_golden.hpp), and its importer's at 200 random
grids and alphas.

  python3 -I -B tools/import_pytorch/test_parity.py      (needs numpy)
"""

import importlib.util
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def model(mod, sizes, observers, final, seed):
    """A chain Dense(+ReLU) ... Dense (+final activation) with formula weights."""
    layers = []
    current = "input"
    n = len(sizes) - 1
    for l in range(n):
        n_in, n_out = sizes[l], sizes[l + 1]
        w = np.array([[((o * 7 + i * 13 + l * 5 + seed) % 23 - 11) / (9.0 + seed)
                       for i in range(n_in)] for o in range(n_out)], dtype=np.float32)
        b = np.array([((o * 3 + l + seed) % 7 - 3) / 5.0 for o in range(n_out)], dtype=np.float32)
        name = f"fc{l + 1}"
        layers.append(mod.Dense(name=name, weight=w, bias=b, input_name=current,
                                forward=(lambda x, w=w, b=b: x @ w.T + b),
                                observer=observers[l](mod)))
        current = name
        if l + 1 < n:
            layers.append(mod.ReLU(name=f"h{l + 1}", input_name=current, observer=observers[l](mod)))
            current = f"h{l + 1}"
    if final == "sigmoid":
        layers.append(mod.Sigmoid(name="out", input_name=current))
    elif final == "tanh":
        layers.append(mod.Tanh(name="out", input_name=current))
    elif final == "softmax":
        layers.append(mod.Softmax(name="out", input_name=current))
    return layers


def dataset(n_in, seed, lo=-1.0):
    return [np.array([((s * 31 + k * 17 + seed) % 41) / 20.0 * (1.0 - lo) / 2.0 + lo
                      for k in range(n_in)], dtype=np.float32) for s in range(48)]


MINMAX = lambda m: m.MinMaxObserver()
PCT = lambda m: m.PercentileObserver(0.05, 99.95)
KL = lambda m: m.KLDivergenceObserver()

CASES = [
    ([3, 8, 4, 2], [MINMAX, PCT, KL], "sigmoid", 0, -1.0),
    ([5, 6, 3], [KL, MINMAX], "tanh", 3, -2.0),
    ([2, 4, 1], [MINMAX, MINMAX], "sigmoid", 1, 0.0),
    ([4, 16, 8, 8, 3], [PCT, KL, MINMAX, PCT], None, 7, -0.5),
    ([6, 12, 5], [KL, PCT], "softmax", 5, -1.0),
]


def run(mod, case):
    sizes, observers, final, seed, lo = case
    layers = model(mod, sizes, observers, final, seed)
    ranges = mod.calibrate(layers, "input", mod.MinMaxObserver(), dataset(sizes[0], seed, lo))
    mod.quantize_weights(layers, ranges)
    dense = [(l.name, l.weight_scale, l.q_weight.tolist(), l.q_bias.tolist())
             for l in layers if type(l).__name__ == "Dense"]
    return ranges, dense


def main():
    tm = os.environ.get("TINYMIND_DIR", os.path.join(ROOT, "..", "tinymind"))
    ours = load(os.path.join(HERE, "tinymind_import.py"), "tm_import_rs")
    theirs = load(os.path.join(tm, "apps", "import_pytorch", "tinymind_import.py"), "tm_import_cpp")
    failures = 0
    for i, case in enumerate(CASES):
        a, b = run(ours, case), run(theirs, case)
        same = a == b
        failures += not same
        print(f"case {i} {case[0]} final={case[2]}: {'IDENTICAL' if same else 'DIFFERENT'}"
              f" ({len(a[0])} tensors, {sum(len(d[2]) * len(d[2][0]) for d in a[1])} weights)")
    failures += not conv_models_match(ours, theirs)
    failures += not lstm_models_match(ours, theirs)
    failures += not softmax_params_match(ours)
    failures += not weighted_sums_checked(ours)
    failures += not values_that_are_not_finite_are_refused(ours)
    failures += not reversed_ranges_are_refused(ours)
    failures += not relu_after_any_layer(ours)
    failures += not lstm_biases_beyond_int32_are_refused(ours)
    failures += not elu_tables_match(ours, tm)
    sys.exit(1 if failures else 0)


def conv_models_match(ours, theirs):
    """example_cnn.py's models: every tensor tinymind's importer calibrates has
    the same (scale, zero point) in ours, and every Conv2D and Dense the same
    weight scale, int8 weights and int32 biases."""
    ex = load(os.path.join(HERE, "example_cnn.py"), "example_cnn")
    ok = True
    for name, (build, shape, _) in sorted(ex.MODELS.items()):
        data = ex.calibration_set(shape)
        a_layers = ours.fuse_layers(build(ours, False))
        a_ranges = ours.calibrate(a_layers, "input", ours.MinMaxObserver(), data)
        ours.quantize_weights(a_layers, a_ranges)
        b_layers = theirs.fuse_layers(build(theirs, True))
        b_ranges = theirs.calibrate(b_layers, "input", theirs.MinMaxObserver(), data)
        theirs.quantize_weights(b_layers, b_ranges)

        def weights(layers):
            return {l.name: (l.weight_scale, l.q_weight.tolist(),
                             None if l.q_bias is None else l.q_bias.tolist())
                    for l in layers if type(l).__name__ in ("Conv2D", "Dense")}

        same_ranges = all(a_ranges.get(k) == v for k, v in b_ranges.items())
        a_w, b_w = weights(a_layers), weights(b_layers)
        same = same_ranges and a_w == b_w
        ok &= same
        n = sum(len(np.array(w[1]).reshape(-1)) for w in a_w.values())
        print(f"case {name}: {'IDENTICAL' if same else 'DIFFERENT'} ({len(b_ranges)} tensors, "
              f"{n} weights, {len(a_w)} conv/dense layers)")
    return ok


class _TheirLstm:
    """tinymind's importer module with example_lstm.py's builders' spelling:
    its LSTM takes bias_ih and bias_hh where ours takes their sum, and the
    float dense reference is ours (plain float arithmetic, no quantization)."""

    def __init__(self, theirs, ours):
        self._theirs, self.dense_ref = theirs, ours.dense_ref

    def __getattr__(self, name):
        return getattr(self._theirs, name)

    def LSTM(self, bias, **kwargs):
        return self._theirs.LSTM(bias_ih=bias, bias_hh=None, **kwargs)


def lstm_models_match(ours, theirs):
    """example_lstm.py's models (int16 and int8 cell state): the same ranges,
    LSTM cell scale, per-gate input and recurrent weight scales, int8 weights
    and int32 gate biases, and the same weights for every Dense after it."""
    ex = load(os.path.join(HERE, "example_lstm.py"), "example_lstm")
    shim = _TheirLstm(theirs, ours)
    ok = True
    for name, (build, steps, features) in sorted(ex.MODELS.items()):
        data = ex.calibration_set(steps, features)
        a_layers, b_layers = build(ours), build(shim)
        a_ranges = ours.calibrate(a_layers, "input", ours.MinMaxObserver(), data)
        ours.quantize_weights(a_layers, a_ranges)
        b_ranges = theirs.calibrate(b_layers, "input", theirs.MinMaxObserver(), data)
        theirs.quantize_weights(b_layers, b_ranges)

        def params(layers):
            out = {}
            for l in layers:
                kind = type(l).__name__
                if kind == "LSTM":
                    out[l.name] = (l.cell_scale, list(l.input_weight_scales),
                                   list(l.recurrent_weight_scales), l.q_weight_ih.tolist(),
                                   l.q_weight_hh.tolist(), [int(v) for v in np.ravel(l.q_bias)])
                elif kind == "Dense":
                    out[l.name] = (l.weight_scale, l.q_weight.tolist(), l.q_bias.tolist())
            return out

        a_p, b_p = params(a_layers), params(b_layers)
        same = a_ranges == b_ranges and a_p == b_p
        ok &= same
        print(f"case {name}: {'IDENTICAL' if same else 'DIFFERENT'} ({len(b_ranges)} tensors, "
              f"{len(a_p)} LSTM/dense layers)")
    return ok


def softmax_params_match(mod):
    """build_softmax vs the C++ parameters in the softmax sweep golden, whose
    input scales (1 + j/8) * 2^e are exact in float32."""
    betas = [1.0, 0.5, 2.5]
    n = bad = 0
    with open(os.path.join(ROOT, "tests", "golden", "softmax", "stdout.txt")) as f:
        for line in f:
            fields = dict(kv.split("=") for kv in line.split())
            e, j, b = int(fields["e"]), int(fields["j"]), int(fields["beta"])
            want = tuple(int(v) for v in fields["params"].split(","))
            got = mod.build_softmax((1.0 + j / 8.0) * 2.0 ** e, betas[b])
            n += 1
            bad += got != want
            # Rounding once changes them only at the cap.
            once = mod.build_softmax((1.0 + j / 8.0) * 2.0 ** e, betas[b], single=True)
            capped = betas[b] * (1.0 + j / 8.0) * 2.0 ** e >= 16.0
            bad += once != ((2147483646, 30, -1) if capped else got)
    print(f"softmax params: {n - bad} of {n} IDENTICAL")
    return bad == 0


def elu_tables_match(mod, tm):
    text = open(os.path.join(tm, "unit_test", "quantization", "qelu_golden.hpp")).read()
    cases = re.findall(r"\{0x([0-9A-F]{8})u, (-?\d+), 0x([0-9A-F]{8})u, (-?\d+), \{([^}]*)\}\}", text)
    wrong = 0
    for s_in, z_in, s_out, z_out, table in cases:
        s_in, s_out = (float(np.array(int(v, 16), np.uint32).view(np.float32)) for v in (s_in, s_out))
        want = [int(v) for v in table.split(",") if v.strip()]
        assert len(want) == 256
        wrong += mod.build_elu_lut(s_in, int(z_in), s_out, int(z_out), 1.0) != want
    ok = wrong == 0 and len(cases) == 10
    print(f"elu: {len(cases) - wrong} of {len(cases)} tables IDENTICAL to TFLite Micro's (tinymind (C++)'s golden)")
    sys.path.insert(0, os.path.join(tm, "apps", "import_onnx"))
    theirs = load(os.path.join(tm, "apps", "import_onnx", "tinymind_import_onnx.py"), "tm_import_onnx_cpp")
    rng = np.random.default_rng(44)
    wrong = 0
    for _ in range(200):
        s_in = float(np.float32(10 ** rng.uniform(-3, 0)))
        s_out = float(np.float32(s_in * 10 ** rng.uniform(-1.0, 0.4)))
        z_in, z_out = int(rng.integers(-128, 128)), int(rng.integers(-128, 128))
        alpha = float(np.float32(rng.uniform(0.1, 3.0)))
        wrong += (mod.build_elu_lut(s_in, z_in, s_out, z_out, alpha)
                  != theirs.elu_lut_tflite(s_in, z_in, s_out, z_out, alpha))
    print(f"elu: {200 - wrong} of 200 random tables IDENTICAL to tinymind (C++)'s importer's")
    return ok and wrong == 0


def weighted_sums_checked(mod):
    """Layers whose i32 sum some input overflows are refused before anything is
    written, and layers just inside the limit are not."""
    limit = 0x7FFFFFFF // (127 * 255)      # inputs of weight 127, zero point -128 or 127
    spare = 0x7FFFFFFF - limit * 127 * 255
    centred = 0x7FFFFFFF // (127 * 128)    # zero point 0
    full = lambda *shape, v=127: np.full(shape, v, dtype=np.int8)
    ranges = {"low": (1.0, -128), "mid": (1.0, 0), "high": (1.0, 127), "out": (1.0, 0)}

    def dense(weight, source="low", bias=None):
        return mod.Dense(name="out", input_name=source, weight=weight, weight_scale=1.0, q_weight=weight,
                         q_bias=None if bias is None else np.array(bias, dtype=np.int32))

    def conv(weight, **options):
        return mod.Conv2D(name="out", input_name="low", weight=weight, weight_scale=1.0, q_weight=weight, **options)

    def lstm(n_in, hid, source="low", v_in=127, v_rec=127):
        return mod.LSTM(name="out", input_name=source, sequence_length=1, q_weight_ih=full(4, hid, n_in, v=v_in),
                        q_weight_hh=np.broadcast_to(np.int8(v_rec), (4, hid, hid)),
                        input_weight_scales=[0.0] * 4, recurrent_weight_scales=[0.0] * 4,
                        q_bias=np.zeros((4, hid), dtype=np.int32))

    two = full(2, limit + 1, v=1)
    two[1] = -127
    cases = [
        ("a dense layer at the limit", dense(full(1, limit)), None),
        ("one input more", dense(full(1, limit + 1)), "output 0 "),
        ("the second output's negative weights", dense(two), "output 1 "),
        ("zero point 127", dense(full(1, limit + 1), "high"), "output 0 "),
        ("small weights", dense(full(1, 1000000, v=8)), None),
        ("a centred input at its limit", dense(full(1, centred), "mid"), None),
        ("a centred input past it", dense(full(1, centred + 1), "mid"), "output 0 "),
        ("a bias that just fits", dense(full(1, limit), bias=[-spare]), None),
        ("a negative bias past it", dense(full(1, limit), bias=[-spare - 1]), "output 0 "),
        ("a positive bias past it", dense(full(1, limit), bias=[spare + 1]), "output 0 "),
        ("a convolution", conv(full(1, 67, 33, 32, v=-127)), "output 0 "),
        ("a depthwise convolution", conv(full(3, 266, 266, 1), depthwise=True), "output 0 "),
        ("a small convolution", conv(full(8, 3, 3, 64)), None),
        ("an LSTM's input at the limit", lstm(limit, 1), None),
        ("an LSTM's input past it", lstm(limit + 1, 1), "input sum of gate unit 0 "),
        ("a pooling layer", mod.MaxPool2D(name="out", input_name="low"), None),
    ]
    bad = 0
    for what, layer, want in cases:
        try:
            mod.check_weighted_sums([layer], ranges)
            got = None
        except ValueError as e:
            got = str(e)
        if (got is None) != (want is None) or (want and (want not in got or "past the int32 accumulator" not in got)):
            print(f"weighted sums: {what}: {got}")
            bad += 1
    # A bias past int32 is refused, not clamped, even beside a row of zero
    # weights, whose sum stays in range.
    for value, fits in ((2147483647.0, True), (2147483648.0, False), (-2147483648.0, True), (-2147483649.0, False)):
        try:
            got = mod.quantize_bias_int32(np.array([0.0, value]), 1.0).tolist()
        except ValueError:
            got = None
        if got != ([0, int(value)] if fits else None):
            print(f"weighted sums: a bias of {value}: {'refused' if got is None else got}")
            bad += 1
    # An LSTM's recurrent sum: a hidden state of 132,105 units would take 70 GB
    # of weights, so the check sees one row of them.
    layer = lstm(1, 1)
    for hid, refused in ((centred, False), (centred + 1, True)):
        layer.q_weight_hh = full(4, 1, hid, v=-127)
        try:
            mod.check_weighted_sums([layer], ranges)
            got = False
        except ValueError as e:
            got = "recurrent sum of gate unit 0 " in str(e)
        if got != refused:
            print(f"weighted sums: an LSTM of {hid} units: refused {got}, not {refused}")
            bad += 1
    # Importing a model runs the check, and leaves no file behind.
    with tempfile.TemporaryDirectory() as tmp:
        for n, refused in ((limit, False), (limit + 1, True)):
            path = os.path.join(tmp, f"{n}.rs")
            weight = np.ones((1, n), dtype=np.float32)
            layer = mod.Dense(name="out", input_name="input", weight=weight,
                              forward=lambda x, w=weight: x @ w.T)
            try:
                mod.import_pytorch_model([layer], "input", mod.MinMaxObserver(),
                                         [np.ones(n, dtype=np.float32)], path, "m")
                got = False
            except ValueError as e:
                got = "past the int32 accumulator" in str(e)
            if got != refused or os.path.exists(path) == refused:
                print(f"weighted sums: importing {n} inputs: refused {got}, file {os.path.exists(path)}")
                bad += 1
    # An LSTM bias near the limit fits alone, and overflows once the gate's
    # rescaled input sum is added.
    bias = np.zeros(4, dtype=np.float32)
    bias[2] = np.nextafter(np.float32(0x7FFFFFFF * mod.LSTM_LUT_INPUT_SCALE), np.float32(0))
    for n, refused in ((1, False), (1000, True)):
        weight = np.zeros((4, n), dtype=np.float32)
        weight[2] = 1.0
        layer = mod.LSTM(name="out", input_name="input", sequence_length=1, weight_ih=weight,
                         weight_hh=np.zeros((4, 1), dtype=np.float32), bias=bias)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                mod.import_pytorch_model([layer], "input", mod.MinMaxObserver(),
                                         [np.zeros((1, n), np.float32), np.ones((1, n), np.float32)],
                                         os.path.join(tmp, "m.rs"), "m")
                got = "accepted"
            except ValueError as e:
                got = str(e)
        if (got == "accepted") == refused or (refused and "gate g's sum of unit 0" not in got):
            print(f"weighted sums: an LSTM of {n} inputs with a large bias: {got}")
            bad += 1
    print(f"weighted sums: {len(cases) + 10} layers at and past the i32 limit, "
          f"{'as expected' if not bad else f'{bad} WRONG'}")
    return bad == 0


def values_that_are_not_finite_are_refused(mod):
    """A NaN or an infinity in one calibration sample, a weight or a bias stops the
    import with a message that names where it is, and no module is written."""
    bad = 0
    places = {"sample": "the calibration data of 'input'", "weight": "layer 'out'", "bias": "layer 'out'", None: None}
    for value in (np.nan, np.inf, -np.inf):
        for place, named in places.items():
            weight, bias = np.ones((2, 3), np.float32), np.zeros(2, np.float32)
            samples = [np.full(3, k, np.float32) for k in range(5)]
            target = {"sample": samples[2], "weight": weight[1], "bias": bias, None: np.zeros(2)}[place]
            target[1] = value
            # As a model whose own forward hides the bad weight, too.
            for forward in (lambda x: x @ weight.T + bias, lambda x: np.nan_to_num(x[:2])):
                layer = mod.Dense(name="out", input_name="input", weight=weight, bias=bias, forward=forward)
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "m.rs")
                    try:
                        with np.errstate(invalid="ignore"):
                            mod.import_pytorch_model([layer], "input", mod.MinMaxObserver(), samples, path, "m")
                        got = None
                    except ValueError as e:
                        got = str(e)
                    ok = got is None if named is None else named in str(got) and "NaN or an infinity" in str(got)
                    if not ok or os.path.exists(path) != (named is None):
                        print(f"not finite: {value} in {place}: {got}")
                        bad += 1
    print(f"not finite: 18 models refused, 6 accepted: {'as expected' if not bad else f'{bad} WRONG'}")
    return bad == 0


def reversed_ranges_are_refused(mod):
    """Percentiles in the wrong order give a range that ends before it starts."""
    bad = 0
    layer = mod.Dense(name="out", input_name="input", weight=np.ones((2, 2), np.float32),
                      bias=np.zeros(2, np.float32), forward=lambda x: x)
    for lower, upper in ((99.95, 0.05), (100.0, 0.0)):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.rs")
            try:
                mod.import_pytorch_model([layer], "input", mod.PercentileObserver(lower, upper),
                                         [np.array([-1.0, 2.0], np.float32)], path, "m")
                got = None
            except ValueError as e:
                got = str(e)
            if "reversed" not in str(got) or os.path.exists(path):
                print(f"reversed range: percentiles {lower} to {upper}: {got}")
                bad += 1
    print(f"reversed range: 2 models refused: {'as expected' if not bad else f'{bad} WRONG'}")
    return bad == 0


def relu_after_any_layer(mod):
    """A ReLU that no Dense or Conv2D can take over clamps at its input's zero point, and the
    next layer reads the clamped values. Versions 0.2.0 to 0.10.0 left such a ReLU out."""
    rng = np.random.default_rng(3)

    def weights(*shape):
        return rng.normal(size=shape).astype(np.float32)

    def dense(name, reads, n_in):
        w = weights(3, n_in)
        return mod.Dense(name=name, weight=w, bias=None, input_name=reads, forward=lambda x: mod.dense_ref(x, w, None))

    def convolution():
        w = weights(2, 1, 1, 1)
        return mod.Conv2D(name="before", weight=w, bias=None, input_name="input",
                          forward=lambda x: mod.conv2d_nhwc(x, w, None, (1, 1), (0, 0, 0, 0), False))

    def after_dense(layer, **more):
        return [dense("before", "input", 4), layer(name="layer", input_name="before", **more)], (4,), 3

    def after_conv(layer, n_out, **more):
        return [convolution(), layer(name="layer", input_name="before", **more)], (4, 4, 1), n_out

    bad = 0
    cases = [after_dense(mod.Tanh), after_dense(mod.ELU), after_conv(mod.ELU, None),
             after_conv(mod.MaxPool2D, None, kernel=(2, 2)), after_conv(mod.AvgPool2D, None, kernel=(2, 2)),
             after_conv(mod.GlobalAvgPool2D, 2), after_conv(mod.Flatten, 32)]
    for layers, shape, n_out in cases:
        layers.append(mod.ReLU(name="clamped", input_name="layer"))
        reads = "clamped"
        if n_out is None:
            layers.append(mod.Flatten(name="flat", input_name=reads))
            n_out, reads = 32 if isinstance(layers[1], mod.ELU) else 8, "flat"
        layers.append(dense("after", reads, n_out))
        samples = [weights(*shape) for _ in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.rs")
            ranges = mod.import_pytorch_model(layers, "input", mod.MinMaxObserver(), samples, path, "m",
                                              **(dict(input_shape=shape) if len(shape) == 3 else {}))
            text = open(path).read()
        var = re.search(r"let (x\d+) = x\d+\.map\([^;]*qrelu\(v, CLAMPED_ZERO_POINT\)[^;]*;", text)
        if (ranges["clamped"] != ranges["layer"] or var is None
                or not re.search(rf"AFTER\.forward\(&{var[1]}\b|= {var[1]}\b|\({var[1]}\.iter\(", text)):
            print(f"ReLU after {type(layers[1]).__name__}: not in the module")
            bad += 1
    print(f"ReLU after another layer: {len(cases)} models keep it: {'as expected' if not bad else f'{bad} WRONG'}")
    return bad == 0


def lstm_biases_beyond_int32_are_refused(mod):
    """They wrapped before, which changed their sign."""
    lut = mod.LSTM_LUT_INPUT_SCALE
    limit = 2.0 ** 31 * lut
    fits = mod.quantize_lstm_biases(np.array([0.99 * limit, -0.99 * limit], np.float32), lut)
    bad = int(not 2.1e9 < fits[0] == -fits[1])
    for value in (1.01 * limit, -1.01 * limit):
        try:
            mod.quantize_lstm_biases(np.array([value], np.float32), lut)
            bad += 1
        except ValueError:
            pass
    print(f"LSTM biases beyond int32: {'refused' if not bad else 'WRONG'}")
    return bad == 0


if __name__ == "__main__":
    main()
