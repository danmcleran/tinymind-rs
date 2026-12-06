#!/usr/bin/env python3
"""The importers' adaptive models (tinymind (C++) v24.0's adapt= option,
test-time adaptation through `tinymind::int8::QTtaAdapter`).

  python3 -I tools/import_onnx/example_adapt.py --rust tests/onnx_adapt
  python3 -I tools/import_onnx/example_adapt.py --cpp DIR
  python3 -I tools/import_onnx/example_adapt.py --refusals TMP

--rust writes, for each case, the arena module this repository's importer
(the ONNX one, or for the TFLite case tools/import_tflite's) writes with
adapt= and adapt_pixel_step= (DIR/<case>.rs; needs Rust 1.88). --cpp writes
DIR/adapt_<case>.hpp with tinymind (C++)'s own code generator
(apps/import_onnx/tinymind_model_codegen.py in the checkout at $TINYMIND_DIR,
default ../tinymind), run in a fresh interpreter so its importer module,
which shares this one's name, is the checkout's, and DIR/adapt_fields.hpp,
which lists each case's adapted layers for scripts/cpp/onnx_adapt.cpp. scripts/cpp/onnx_adapt.cpp
and tests/onnx_adapt_golden.rs run the same frames through calibrate(),
forward_adapted() (observing or not) and reset_adaptation() and print the
same hashes; scripts/compare-with-cpp.sh compares the C++ output with
tests/golden/onnx_adapt/stdout.txt. --refusals runs bad adapt= options
through both generators and requires the same error message from each.
Needs numpy and onnx.

The cases cover every layer type adapt= takes (a 3x3 convolution, a
pointwise one, a depthwise one), layers with a requantizer per channel and
per-tensor ones the option turns per channel, layers named as in the
records and sanitized, both importers, and pixel steps 1, 2 and 3.
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tinymind_import_onnx as ti  # noqa: E402


def tinymind_dir() -> str:
    return os.environ.get("TINYMIND_DIR", os.path.join(ROOT, "..", "tinymind"))


def tflite():
    """tools/import_tflite's importer (its records feed the same back end)."""
    path = os.path.join(ROOT, "tools", "import_tflite")
    if path not in sys.path:
        sys.path.insert(0, path)
    import tinymind_import_tflite
    return tinymind_import_tflite


# case -> (model path relative to this directory, or "digits"/"tflite";
# adapted layers; pixel step; note)
CASES = {
    "pools": ("models/pools.onnx", ["c_Conv", "pw_Conv"], 2,
              "tools/import_onnx/models/pools.onnx, its 3x3 and pointwise convolutions adapted\n"
              "(every second output pixel sampled)."),
    "gelu": ("models/gelu_qop.onnx", ["a_Conv_quant", "c_Conv_quant"], 1,
             "tools/import_onnx/models/gelu_qop.onnx (QOperator, per-tensor requantizers),\n"
             "its first and last convolutions adapted, which gives them one requantizer per\n"
             "channel."),
    "digits": ("digits", ["c1_Conv", "dw_Conv", "pw_Conv"], 3,
               "tinymind (C++)'s examples/onnx_digits_int8/models/digits_int8.onnx, its first\n"
               "convolution and its depthwise and pointwise ones adapted (every third output\n"
               "pixel sampled)."),
    "tflite_digits": ("tflite", ["conv0", "dwconv1", "conv5"], 1,
                      "tinymind (C++)'s examples/tflite_digits_int8/models/digits_int8.tflite, its\n"
                      "first convolution, its depthwise one and its last convolution adapted."),
}


def case_model(case: str) -> str:
    path = CASES[case][0]
    if path == "tflite":
        return os.path.join(tinymind_dir(), "examples", "tflite_digits_int8", "models", "digits_int8.tflite")
    if path == "digits":
        return os.path.join(tinymind_dir(), "examples", "onnx_digits_int8", "models", "digits_int8.onnx")
    return os.path.join(HERE, path)


def write_cpp(case: str, out_dir: str) -> None:
    _, adapt, step, _ = CASES[case]
    if CASES[case][0] == "tflite":
        importer = ("sys.path.insert(0, "
                    f"{os.path.join(tinymind_dir(), 'apps', 'import_tflite')!r})\n"
                    "import tinymind_import_tflite as cg\n")
        call = "cg.import_tflite_model_with_code("
    else:
        importer = "import tinymind_model_codegen as cg\n"
        call = "cg.import_onnx_model_with_code("
    # overlap=False: tinymind (C++) v24.0 overlaps a layer's output with its
    # input by default, which shrinks the arena; the Rust modules do not
    # overlap yet (outputs are the same either way). TEMPORARY, until the
    # overlap port.
    script = (
        "import sys\n"
        f"sys.path.insert(0, {os.path.join(tinymind_dir(), 'apps', 'import_onnx')!r})\n"
        + importer +
        f"{call}{case_model(case)!r}, "
        f"{os.path.join(out_dir, f'adapt_{case}_weights.hpp')!r}, "
        f"{os.path.join(out_dir, f'adapt_{case}.hpp')!r}, {('adapt_' + case)!r}, "
        f"adapt={adapt!r}, adapt_pixel_step={step!r}, overlap=False)\n")
    subprocess.run([sys.executable, "-I", "-B", "-c", script], check=True)


def adapted_names(case: str) -> list:
    """The adapted layers' sanitized names in model order (the C++ fields)."""
    if CASES[case][0] == "tflite":
        layers = tflite().parse_tflite_model(case_model(case))
    else:
        layers = ti.parse_onnx_model(case_model(case))
    wanted = set(CASES[case][1])
    return [ti.sanitize(layer.name) for layer in layers
            if layer.name in wanted or ti.sanitize(layer.name) in wanted]


def write_fields(out_dir: str) -> None:
    lines = ["// Written by tools/import_onnx/example_adapt.py --cpp: each case's adapted",
             "// layers, as F(member).", "#pragma once", ""]
    for case in CASES:
        lines.append(f"#define ADAPT_FIELDS_{case}(F) " + " ".join(f"F({nm})" for nm in adapted_names(case)))
    with open(os.path.join(out_dir, "adapt_fields.hpp"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# The refusals: (model, options). Each goes through this importer's back end
# and tinymind (C++)'s generator, which must refuse it with the same message.
REFUSALS = [
    ("models/pools.onnx", dict(adapt=["f_Gemm"])),  # a dense layer
    ("models/pools.onnx", dict(adapt=["MaxPool"])),  # a pool
    ("models/dilgroup.onnx", dict(adapt=["d_Conv"])),  # a dilated convolution
    ("models/dilgroup.onnx", dict(adapt=["g_Conv"])),  # a grouped one
    ("models/pools.onnx", dict(adapt=["nope"])),
    ("models/pools.onnx", dict(adapt=[])),
    ("models/pools.onnx", dict(adapt=["c_Conv"], adapt_pixel_step=0)),
    ("models/pools.onnx", dict(adapt=["pw_Conv"], adapt_pixel_step=11)),  # 12 pixels: 2 sampled
    ("models/pools.onnx", dict(adapt=["pw_Conv"], adapt_pixel_step=12)),  # 12 pixels: 1 sampled
    ("models/pools.onnx", dict(adapt=["c_Conv"], weights_blob=True)),
    ("models/pools.onnx", dict(adapt=["c_Conv"], int4_conv=True)),
    ("models/pools.onnx", dict(adapt=["c_Conv"], palette_bits=3)),
    # (pools.onnx's average pool would refuse 16x8 first, in tinymind (C++)'s
    # generator, before its adapt= check.)
    ("models/cnn.onnx", dict(adapt=["c1_Conv"], activation_bits=16)),
    ("models/pools.onnx", dict(adapt=["c_Conv"], trainable={"c_Conv": "bias"})),
]


def check_refusals(tmp: str) -> int:
    """Run REFUSALS through both generators; print each message and return
    the number that differ."""
    import json

    ours = []
    for model, opts in REFUSALS:
        try:
            ti.import_onnx_model(os.path.join(HERE, model), os.path.join(tmp, "refused.rs"), "refused",
                                 arena=True, **opts)
            ours.append(None)
        except ValueError as e:
            ours.append(str(e))
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {os.path.join(tinymind_dir(), 'apps', 'import_onnx')!r})\n"
        "import tinymind_model_codegen as cg\n"
        "out = []\n"
        f"for model, opts in json.loads({json.dumps([[os.path.join(HERE, m), o] for m, o in REFUSALS])!r}):\n"
        "    try:\n"
        f"        cg.import_onnx_model_with_code(model, {os.path.join(tmp, 'w.hpp')!r}, "
        f"{os.path.join(tmp, 'm.hpp')!r}, 'refused', overlap=False, **opts)\n"
        "        out.append(None)\n"
        "    except ValueError as e:\n"
        "        out.append(str(e))\n"
        "print(json.dumps(out))\n")
    theirs = json.loads(subprocess.run([sys.executable, "-I", "-B", "-c", script], check=True,
                                       capture_output=True, text=True).stdout)
    differ = 0
    for (model, opts), a, b in zip(REFUSALS, ours, theirs):
        same = a == b
        differ += not same
        print(f"{'same' if same else 'DIFFERENT'} {os.path.basename(model)} {opts}: {a!r}"
              + ("" if same else f" (tinymind (C++): {b!r})"))
    return differ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust", help="write <case>.rs into this directory")
    ap.add_argument("--cpp", help="write tinymind (C++)'s adapt_<case>.hpp into this directory")
    ap.add_argument("--refusals", metavar="TMP",
                    help="check that both generators refuse the same bad options with the same message "
                         "(scratch files in TMP); exits 1 if any differs")
    args = ap.parse_args()
    if args.refusals:
        os.makedirs(args.refusals, exist_ok=True)
        sys.exit(1 if check_refusals(args.refusals) else 0)
    if not args.rust and not args.cpp:
        ap.error("give --rust, --cpp or --refusals")
    for case, (_, adapt, step, note) in CASES.items():
        if args.rust:
            os.makedirs(args.rust, exist_ok=True)
            path, name = os.path.join(args.rust, f"{case}.rs"), f"adapt_{case}"
            note = "The importers' adaptive test model: " + note
            if CASES[case][0] == "tflite":
                tflite().import_tflite_model(case_model(case), path, name, note, adapt=adapt,
                                             adapt_pixel_step=step)
            else:
                ti.import_onnx_model(case_model(case), path, name, note, arena=True, adapt=adapt,
                                     adapt_pixel_step=step)
            print(f"wrote {case}.rs: adapts {', '.join(adapt)}")
        if args.cpp:
            os.makedirs(args.cpp, exist_ok=True)
            write_cpp(case, args.cpp)
            print(f"wrote {args.cpp}/adapt_{case}.hpp")
    if args.cpp:
        write_fields(args.cpp)


if __name__ == "__main__":
    main()
