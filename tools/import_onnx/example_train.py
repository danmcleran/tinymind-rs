#!/usr/bin/env python3
"""The ONNX importer's trainable models (tinymind (C++) v23.0's trainable=
option, on-device training through `tinymind::int8::train`).

  python3 -I tools/import_onnx/example_train.py --rust tests/onnx_train
  python3 -I tools/import_onnx/example_train.py --cpp DIR

--rust writes, for each case, the arena module this repository's importer
(the ONNX one, or for the TFLite case tools/import_tflite's) writes with
trainable= and train_value_type= (DIR/<case>.rs; needs Rust 1.88). --cpp writes DIR/train_<case>.hpp with tinymind (C++)'s own code
generator (apps/import_onnx/tinymind_model_codegen.py in the checkout at
$TINYMIND_DIR, default ../tinymind), run in a fresh interpreter so its
importer module, which shares this one's name, is the checkout's, and
DIR/train_fields.hpp, which lists each case's trained arrays for
scripts/cpp/onnx_train.cpp. That program and tests/onnx_train_golden.rs run
the same steps (forward, the logits' deltas, backward) and print the same
hashes; scripts/compare-with-cpp.sh compares the C++ output with
tests/golden/onnx_train/stdout.txt. Needs numpy and onnx.

The cases cover every record backward() passes deltas through: padded max pools,
a padded average pool over input taps only, an average pool run as a
depthwise convolution (global average pool), TFLite's MEAN, pointwise, 3x3
and depthwise convolutions, Dense, a residual Add (a tensor two layers read takes the sum
of their deltas), a Relu of its own (the ONNX models here fuse theirs into
their convolutions), a final Softmax (cross_entropy_deltas), every trainable=
form (bias, weights, a channel list) and the value types double, float,
q12.20 and q16.16.
"""

import argparse
import inspect
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import tinymind_import_onnx as ti  # noqa: E402


def tinymind_dir() -> str:
    return os.environ.get("TINYMIND_DIR", os.path.join(ROOT, "..", "tinymind"))


def digits_path() -> str:
    return os.path.join(tinymind_dir(), "examples", "onnx_digits_int8", "models", "digits_int8.onnx")


def tflite_digits_path() -> str:
    return os.path.join(tinymind_dir(), "examples", "tflite_digits_int8", "models", "digits_int8.tflite")


def tflite():
    """tools/import_tflite's importer (its records feed the same back end)."""
    path = os.path.join(ROOT, "tools", "import_tflite")
    if path not in sys.path:
        sys.path.insert(0, path)
    import tinymind_import_tflite
    return tinymind_import_tflite


def pools_spec(layers):
    """Conv 3x3 biases, the pointwise convolution's channels 1 and 4, every
    Dense weight: backward() runs every layer down to the first."""
    return {layers[0].name: "bias", layers[4].name: [1, 4], layers[6].name: "weights"}


def digits_spec(layers):
    """Every weight layer of the digits model (Conv, Conv, Add, MaxPool,
    depthwise, pointwise, Dense) in a different form."""
    forms = ["bias", "weights", "bias", [0, 2, 5], "weights"]
    weight_layers = [layer for layer in layers if layer.op_type in ("Conv", "DepthwiseConv", "Dense")]
    return {layer.name: form for layer, form in zip(weight_layers, forms)}


def tflite_digits_spec(layers):
    """The TFLite digits model (Conv, depthwise, Conv, Add, MaxPool, Conv,
    MEAN, Dense, Softmax): its first two layers' biases, channels 0 and 2 of
    the last convolution, every Dense weight, so backward() passes deltas
    through the Add, the max pool and the MEAN."""
    return {layers[0].name: "bias", layers[1].name: "bias", layers[5].name: [0, 2], layers[7].name: "weights"}


def mlp_spec(layers):
    """The last Dense (after a Tanh, which backward() cannot pass through)."""
    return {layers[2].name: "weights"}


def residual_layers(ti, np):
    """first -> relu -> add(relu, first) -> last, built from records: first
    takes the sum of two layers' deltas, which add_deltas forms. The weights
    are large (up to 254 in real units), so that sum passes the ends of
    Q16.16. It runs against this repository's importer
    and, for --cpp, tinymind (C++)'s (`ti`), whose records have the same
    fields."""
    def dense(name, reads, writes, in_scale, out_scale, weight, source):
        w_scale = 2.0
        rows, cols = len(weight), len(weight[0])
        mult, shift = ti.quantize_multiplier(in_scale * w_scale / out_scale)
        return ti.OnnxQuantizedLayer(
            op_type="Dense", name=name, input_name=reads, input_scale=in_scale, input_zp=0, output_name=writes,
            output_scale=out_scale, output_zp=0, weight=np.array(weight, dtype=np.int8), weight_scale=w_scale,
            weight_scales=[w_scale], bias=np.zeros(rows, dtype=np.int32), bias_scale=in_scale * w_scale,
            multipliers=[mult], shifts=[shift], geometry={"NumInputs": cols, "NumOutputs": rows}, sources=[source])

    relu = ti.OnnxQuantizedLayer(op_type="Relu", name="relu", input_name="a", input_scale=20.0, input_zp=0,
                                 output_name="r", output_scale=20.0, output_zp=0, sources=[0])
    add = ti.OnnxQuantizedLayer(op_type="Add", name="res", input_name="r", input_scale=20.0, input_zp=0,
                                output_name="s", output_scale=40.0, output_zp=0, input_b_name="a",
                                input_b_scale=20.0, input_b_zp=0, sources=[1, 0])
    first = [[90, -40, 25], [-70, 60, 10], [30, 80, -95], [-15, -55, 100]]
    last = [[127, -90, 60, -20], [-110, 45, 100, 75]]
    return [dense("first", "x", "a", 0.1, 20.0, first, -1), relu, add,
            dense("last", "s", "y", 40.0, 16000.0, last, 2)]


def residual_spec(layers):
    """Every value of both Dense layers."""
    return {"first": "weights", "last": "weights"}


# case -> (model path, "tflite" or "residual", spec builder, train_value_type,
# note)
CASES = {
    "pools_double": (os.path.join(HERE, "models", "pools.onnx"), pools_spec, "double",
                     "tools/import_onnx/models/pools.onnx (padded max and average pools, pointwise\n"
                     "and 3x3 convolutions, global average pool, Linear), trained in double."),
    "pools_q12_20": (os.path.join(HERE, "models", "pools.onnx"), pools_spec, "q12.20",
                     "The same model, trained in Q12.20 (round half up)."),
    "digits_float": (None, digits_spec, "float",
                     "tinymind (C++)'s examples/onnx_digits_int8/models/digits_int8.onnx (a residual\n"
                     "Add, max pool, depthwise and pointwise convolutions, Linear), trained in float."),
    "digits_q12_20": (None, digits_spec, "q12.20",
                      "The same model, trained in Q12.20 (round half up)."),
    "tflite_digits_double": ("tflite", tflite_digits_spec, "double",
                             "tinymind (C++)'s examples/tflite_digits_int8/models/digits_int8.tflite (a\n"
                             "residual Add, max pool, TFLite's MEAN, Linear, Softmax), trained in double from\n"
                             "softmax cross-entropy."),
    "mlp_q16_16": (os.path.join(HERE, "models", "mlp.onnx"), mlp_spec, "q16.16",
                   "tools/import_onnx/models/mlp.onnx (Linear, Tanh, Linear, Softmax), its last Linear\n"
                   "trained in Q16.16 (round half up) from softmax cross-entropy."),
    "residual_q16_16": ("residual", residual_spec, "q16.16",
                        "A residual network built from records (residual_layers in\n"
                        "tools/import_onnx/example_train.py), trained in Q16.16 (round half up): the\n"
                        "sum of two layers' deltas passes the ends of the format."),
}


def case_model(case: str) -> str:
    path = CASES[case][0]
    if path == "residual":
        return path
    if path == "tflite":
        return tflite_digits_path()
    return path if path is not None else digits_path()


def case_spec(case: str):
    if CASES[case][0] == "tflite":
        layers = tflite().parse_tflite_model(case_model(case))
    elif CASES[case][0] == "residual":
        layers = residual_layers(ti, np)
    else:
        layers = ti.parse_onnx_model(case_model(case))
    return layers, CASES[case][1](layers)


def write_cpp(case: str, out_dir: str) -> None:
    _, spec = case_spec(case)
    value_type = CASES[case][2]
    weights = os.path.join(out_dir, f"train_{case}_weights.hpp")
    model = os.path.join(out_dir, f"train_{case}.hpp")
    if CASES[case][0] == "tflite":
        importer = ("sys.path.insert(0, "
                    f"{os.path.join(tinymind_dir(), 'apps', 'import_tflite')!r})\n"
                    "import tinymind_import_tflite as cg\n")
        call = "cg.import_tflite_model_with_code("
    else:
        importer = "import tinymind_model_codegen as cg\n"
        if CASES[case][0] == "residual":
            importer += "import numpy as np\nimport tinymind_import_onnx as ti\n" + inspect.getsource(residual_layers)
        call = "cg.import_onnx_model_with_code("
    script = (
        "import sys\n"
        f"sys.path.insert(0, {os.path.join(tinymind_dir(), 'apps', 'import_onnx')!r})\n"
        + importer
        + (f"layers = residual_layers(ti, np)\nti.emit_weights_header({weights!r}, {('train_' + case)!r}, layers)\n"
           f"cg.emit_model_header({model!r}, {('train_' + case)!r}, layers, {os.path.basename(weights)!r}, "
           if CASES[case][0] == "residual" else
           f"{call}{case_model(case)!r}, {weights!r}, {model!r}, {('train_' + case)!r}, ")
        + f"trainable={spec!r}, train_value_type={value_type!r})\n")
    subprocess.run([sys.executable, "-I", "-B", "-c", script], check=True)


def fields(case: str):
    """The case's trained arrays, as (layer index, kind, C++ member)."""
    layers, spec = case_spec(case)
    out = []
    for i, layer in enumerate(layers):
        if layer.name in spec or ti.sanitize(layer.name) in spec:
            what = spec.get(layer.name, spec.get(ti.sanitize(layer.name)))
            out.append((i, "biases", f"{ti.sanitize(layer.name)}_biases"))
            if what != "bias":
                out.append((i, "weights", f"{ti.sanitize(layer.name)}_weights"))
    return out


def write_fields(out_dir: str) -> None:
    lines = ["// Written by tools/import_onnx/example_train.py --cpp: each case's trained",
             "// arrays, as F(layer, \"kind\", member).", "#pragma once", ""]
    for case in CASES:
        items = " ".join(f"F({i}, \"{kind}\", {member})" for i, kind, member in fields(case))
        lines.append(f"#define TRAIN_FIELDS_{case}(F) {items}")
    with open(os.path.join(out_dir, "train_fields.hpp"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust", help="write <case>.rs into this directory")
    ap.add_argument("--cpp", help="write tinymind (C++)'s train_<case>.hpp into this directory")
    args = ap.parse_args()
    if not args.rust and not args.cpp:
        ap.error("give --rust and/or --cpp")
    for case, (_, _, value_type, note) in CASES.items():
        if args.rust:
            os.makedirs(args.rust, exist_ok=True)
            _, spec = case_spec(case)
            path, name = os.path.join(args.rust, f"{case}.rs"), f"train_{case}"
            if CASES[case][0] == "tflite":
                tflite().import_tflite_model(case_model(case), path, name,
                                             "The importer's trainable test model: " + note,
                                             trainable=spec, train_value_type=value_type)
            elif CASES[case][0] == "residual":
                ti.emit_rust_module(path, name, residual_layers(ti, np),
                                    "The importer's trainable test model: " + note,
                                    arena=True, trainable=spec, train_value_type=value_type)
            else:
                ti.import_onnx_model(case_model(case), path, name, "The importer's trainable test model: " + note,
                                     arena=True, trainable=spec, train_value_type=value_type)
            print(f"wrote {case}.rs: trains {', '.join(f'{k}={v}' for k, v in spec.items())}")
        if args.cpp:
            os.makedirs(args.cpp, exist_ok=True)
            write_cpp(case, args.cpp)
            print(f"wrote {args.cpp}/train_{case}.hpp")
    if args.cpp:
        write_fields(args.cpp)


if __name__ == "__main__":
    main()
