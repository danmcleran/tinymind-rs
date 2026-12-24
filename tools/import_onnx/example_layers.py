#!/usr/bin/env python3
"""The ONNX importer's models of tinymind (C++) v21.0's records: one model per
group of new layers, quantized by ONNX Runtime (see make_models.py).

  python3 -I tools/import_onnx/example_layers.py --rust tests/onnx_layers
  python3 -I tools/import_onnx/example_layers.py --cpp DIR

--rust writes, for each model, the module this repository's importer writes
by default (DIR/<model>.rs: a buffer per shape on the stack) and its arena
form (DIR/<model>_arena.rs: tinymind (C++)'s memory plan, hooks and
forward_layer; needs Rust 1.88). One model runs with int16 activations
(maxpools_16x8, activation_bits=16). The <model>_blob variants are the int8
models with weights_blob (DIR/<model>_blob.rs, arena form only, and the blob
it binds, DIR/<model>_blob.bin, which write_weights_blob writes);
pools_palette_blob also has 3-bit palettized weights. The <model>_rows variants
run their first layers as one row-streamed stage (row_stream; arena form
only, DIR/<model>_rows*_arena.rs). The ae models, an autoencoder, are written
with reconstruction=True. tests/onnx_layers_golden.rs
runs every form on 16 inputs per model, requires them to agree, and compares
the arena form's per-layer output hashes (through its hook) and the outputs
with tests/golden/onnx_layers/stdout.txt.

--cpp writes DIR/onnx_<model>.hpp (and its weights header, or for a blob
variant its weight blob, DIR/onnx_<model>.bin) with tinymind (C++)'s own code
generator (apps/import_onnx/tinymind_model_codegen.py in the
checkout at $TINYMIND_DIR, default ../tinymind), run in a fresh interpreter
so its importer module, which shares this one's name, is the checkout's.
scripts/cpp/onnx_layers.cpp runs those headers and prints what the Rust test
prints; scripts/compare-with-cpp.sh compares it with the golden. Needs numpy
and onnx.
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tinymind_import_onnx as ti  # noqa: E402

MODELS = {
    "se": "A MobileNetV3-style block and a three-way concatenation: Conv 3x3 + hard-swish, a\n"
          "squeeze-excite gate (global average pool, two pointwise convolutions, hard-sigmoid,\n"
          "a per-channel broadcast Mul), an element-wise Mul, a Mul by a constant, a Concat of\n"
          "three branches, global average pool, Linear, on a 3 x 8 x 7 input\n"
          "(tools/import_onnx/models/se.onnx: QDQ format, per-channel weights, opset 14).",
    "dilgroup": "A dilated 3x3 convolution, a grouped one (4 groups), a depthwise one with depth\n"
                "multiplier 2 and a dilated depthwise one (QConv2DGeneral), global average pool,\n"
                "Linear, on a 3 x 9 x 14 input\n"
                "(tools/import_onnx/models/dilgroup.onnx: QDQ format, per-channel weights).",
    "tconv": "Transposed convolutions (QConvTranspose2D): 3x3 stride 2 padding 1 with output\n"
             "padding 1, 2x2 stride 2, 3x3 stride 1x2, global average pool, Linear, on a\n"
             "3 x 5 x 4 input (tools/import_onnx/models/tconv.onnx: QDQ format, per-channel weights).",
    "pools": "Padded and ceil_mode pools: Conv 3x3, a padded 3x3 max pool, a 3x3 / 2 max pool\n"
             "whose last window runs past the input, a padded 3x3 / 2 average pool over input\n"
             "taps only, pointwise Conv, global average pool, Linear, on a 2 x 9 x 14 input\n"
             "(tools/import_onnx/models/pools.onnx: QDQ format, per-channel weights).",
    "bcadd": "Adds of a broadcast or constant operand (QAddBroadcast): a per-channel constant,\n"
             "a scalar constant, and a pooled 1 x 1 x C map added to the map it came from, on a\n"
             "3 x 8 x 7 input (tools/import_onnx/models/bcadd.onnx: QOperator format,\n"
             "per-channel weights).",
    "gelu": "GELU, exact and with the tanh approximation (tinymind (C++) v22.0's Gelu record, a\n"
            "256-entry table as TensorFlow Lite's int8 GELU kernel builds it): Conv 3x3 + GELU,\n"
            "Conv 3x3 + GELU (tanh), pointwise Conv, Linear, on a 2 x 8 x 8 input\n"
            "(tools/import_onnx/models/gelu.onnx: QDQ format, per-channel weights, opset 20).",
    "gelu_qop": "The GELU model in QOperator form\n"
                "(tools/import_onnx/models/gelu_qop.onnx: per-tensor weights, opset 20).",
    "elu": "ELU with alpha 1 and 0.5 (tinymind (C++)'s Elu record, a 256-entry table of ONNX\n"
           "Runtime's float results): Conv 3x3 + ELU, Conv 3x3 + ELU (alpha 0.5), pointwise\n"
           "Conv, Linear, on a 2 x 8 x 8 input\n"
           "(tools/import_onnx/models/elu.onnx: QDQ format, per-channel weights).",
    "elu_qop": "The ELU model in QOperator form\n"
               "(tools/import_onnx/models/elu_qop.onnx: per-tensor weights).",
    "maxpools_16x8": "Padded max pools with int16 activations (16x8): Conv 3x3, a padded 3x3 max pool,\n"
                     "a 3x3 / 2 max pool whose last window runs past the input, pointwise Conv, global\n"
                     "average pool, Linear, on a 2 x 9 x 14 input\n"
                     "(tools/import_onnx/models/maxpools.onnx: QDQ format, per-channel weights).",
    "elt0": "tinymind (C++) v24.0's element-wise ops, part 0: a Sub of two maps on different\n"
            "grids, then a Max of two tables' outputs, one a LeakyRelu, on a 3 x 8 x 7 input\n"
            "(tools/import_onnx/models/elt0.onnx: QDQ format, per-channel weights).",
    "elt1": "tinymind (C++) v24.0's element-wise ops, part 1: a Min with a per-channel constant,\n"
            "a Sub of a scalar (a table) and a per-channel PRelu, on a 3 x 8 x 7 input\n"
            "(tools/import_onnx/models/elt1.onnx: QOperator format, per-channel weights).",
    "elt2": "tinymind (C++) v24.0's element-wise ops, part 2: a broadcast [1, C, 1, 1] minuend\n"
            "and a Sub of a per-channel constant, on a 3 x 8 x 7 input\n"
            "(tools/import_onnx/models/elt2.onnx: QDQ format, per-channel weights).",
    "layout": "tinymind (C++) v24.0's layout ops: Pad of H and W, then of the channels, a slice,\n"
              "a nearest resize to 13 x 6 and a bilinear 2x resize (ONNX Runtime's index tables),\n"
              "a channel split recombined in reverse, a slice along H and a transpose of H and W,\n"
              "on a 3 x 8 x 7 input (tools/import_onnx/models/layout.onnx: QDQ format, per-channel\n"
              "weights).",
    "layout_qop": "The layout model in QOperator form, without the bilinear resize\n"
                  "(tools/import_onnx/models/layout_qop.onnx: per-channel weights).",
    "attention": "tinymind (C++) v24.0's MatMul and ReduceMax: attention scores q @ k^T over each\n"
                 "channel's map, a MatMul by a one-channel map broadcast over the channels, a\n"
                 "ReduceMax over H and W, on a 3 x 6 x 5 input\n"
                 "(tools/import_onnx/models/attention.onnx: QDQ format, per-channel weights).",
    "attention_qop": "The attention model in QOperator form\n"
                     "(tools/import_onnx/models/attention_qop.onnx: per-channel weights).",
    "fomo": "tinymind (C++) v25.0's FOMO shape: strided convolutions down to a 4 x 3 grid of four\n"
            "class scores per cell and a softmax over each cell's\n"
            "(tools/import_onnx/models/fomo.onnx: QDQ format, per-tensor weights).",
    "fomo_qop": "The FOMO model in QOperator form\n"
                "(tools/import_onnx/models/fomo_qop.onnx: per-tensor weights).",
    "ae": "A convolutional autoencoder of 3-channel maps, with its reconstruction error\n"
          "(tinymind (C++) v28.0's): Conv 3x3 + ReLU, Conv 3x3, on a 3 x 6 x 5 input\n"
          "(tools/import_onnx/models/ae.onnx: QDQ format, per-channel weights).",
    "ae_16x8": "The autoencoder with int16 activations (16x8), with its reconstruction error\n"
               "(tools/import_onnx/models/ae.onnx: QDQ format, per-channel weights).",
}

# Models whose records only the arena form takes (tinymind (C++) v24.0's
# layout and reduction records read their inputs through the arena's views):
# example_layers writes only <model>_arena.rs for them.
ARENA_ONLY = ("elt0", "elt1", "elt2", "layout", "layout_qop", "attention", "attention_qop")

# model -> (its .onnx file, options of emit_rust_module / tinymind (C++)'s
# emit_model_header, the C++ generator's nested namespace); a model not
# listed is its own file with no options.
VARIANTS = {
    "maxpools_16x8": ("maxpools", dict(activation_bits=16), "int16x8"),
    "ae": ("ae", dict(reconstruction=True), "recon"),
    "ae_16x8": ("ae", dict(reconstruction=True, activation_bits=16), "recon"),
    **{f"{m}_blob": (m, dict(weights_blob=True), "blob") for m in ("se", "dilgroup", "tconv", "pools", "bcadd")},
    "pools_palette_blob": ("pools", dict(palette_bits=3, weights_blob=True), "blob"),
    "gelu_blob": ("gelu", dict(weights_blob=True), "blob"),
    "elu_blob": ("elu", dict(weights_blob=True), "blob"),
    **{f"{m}_blob": (m, dict(weights_blob=True), "blob") for m in ("elt1", "layout", "attention")},
}
# tinymind (C++) v26.0's row-streamed stage (row_stream), arena form only.
ROWS = {
    "pools_rows": ("pools", True, "the stage the planner picks"),
    "pools_rows6": ("pools", 6, "its first six layers"),
    "maxpools_rows5": ("maxpools", 5, "its first five layers"),
    "cnn_rows": ("cnn", True, "the stage the planner picks"),
}
MODELS["cnn"] = ("The importer's first example: Conv 3x2 (stride 1x2, padding 1x0) + ReLU, pointwise\n"
                 "Conv + ReLU, Conv 3x3 (stride 2) + ReLU, Linear + Tanh, Linear + Sigmoid, Linear,\n"
                 "Softmax, on a 2 x 8 x 10 input\n"
                 "(tools/import_onnx/models/cnn.onnx: QDQ format, per-channel weights).")
MODELS["maxpools"] = MODELS["maxpools_16x8"].replace(" with int16 activations (16x8)", "")
for _rows, (_model, _stage, _what) in ROWS.items():
    VARIANTS[_rows] = (_model, dict(row_stream=_stage), "rows")
    MODELS[_rows] = (MODELS[_model].rstrip(".") + f";\n{_what} row-streamed: its outputs before the "
                     "stage's last live in windows of rows.")
del MODELS["cnn"], MODELS["maxpools"]
ARENA_ONLY += tuple(ROWS)
for _blob, (_model, _opts, _) in VARIANTS.items():
    if _opts.get("weights_blob"):
        MODELS[_blob] = (MODELS[_model].rstrip(".") + ";\n"
                         + ("3-bit palettized weights, " if "palette_bits" in _opts else "")
                         + "every trained value bound at run time from a weight blob.")


def variant(model: str):
    return VARIANTS.get(model, (model, {}, ""))


def model_path(model: str) -> str:
    return os.path.join(HERE, "models", f"{model}.onnx")


def write_cpp(model: str, out_dir: str) -> None:
    tm = os.environ.get("TINYMIND_DIR", os.path.join(ROOT, "..", "tinymind"))
    onnx, opts, nested = variant(model)
    extra = f", nested_namespace={nested!r}, **{opts!r}" if nested else ""
    script = (
        "import sys\n"
        f"sys.path.insert(0, {os.path.join(tm, 'apps', 'import_onnx')!r})\n"
        "import tinymind_model_codegen as cg\n"
        f"layers, gen = cg.import_onnx_model_with_code({model_path(onnx)!r}, "
        f"{os.path.join(out_dir, f'onnx_{model}_weights.hpp')!r}, "
        f"{os.path.join(out_dir, f'onnx_{model}.hpp')!r}, {('onnx_' + model)!r}{extra})\n"
        "if gen.blob is not None:\n"
        f"    open({os.path.join(out_dir, f'onnx_{model}.bin')!r}, 'wb').write(gen.blob.data)\n")
    subprocess.run([sys.executable, "-I", "-B", "-c", script], check=True)


# reconstruction='s refusals on ONNX models (the TFLite importer's test has
# the others): (model, options).
REFUSALS = [
    ("ae_flat", {}),  # a map of several channels against a vector of as many values
    ("mlp", {}),  # a softmax
    ("se", {}),  # a map of several channels against a shorter vector
    ("ae", dict(weights_blob=True)),
]


def check_refusals(tmp: str) -> int:
    """Run REFUSALS through both generators; print each message and return
    the number that differ or are not refused."""
    tm = os.environ.get("TINYMIND_DIR", os.path.join(ROOT, "..", "tinymind"))
    differ = 0
    for model, opts in REFUSALS:
        opts = dict(opts, reconstruction=True)
        try:
            ti.import_onnx_model(model_path(model), os.path.join(tmp, "refused.rs"), "refused", arena=True, **opts)
            ours = "not refused"
        except ValueError as e:
            ours = str(e)
        script = (
            "import sys\n"
            f"sys.path.insert(0, {os.path.join(tm, 'apps', 'import_onnx')!r})\n"
            "import tinymind_model_codegen as cg\n"
            "try:\n"
            f"    cg.import_onnx_model_with_code({model_path(model)!r}, {os.path.join(tmp, 'w.hpp')!r}, "
            f"{os.path.join(tmp, 'm.hpp')!r}, 'refused', **{opts!r})\n"
            "    print('not refused')\n"
            "except ValueError as e:\n"
            "    print(e)\n")
        theirs = subprocess.run([sys.executable, "-I", "-B", "-c", script], check=True, capture_output=True,
                                text=True).stdout.strip()
        same = ours == theirs and ours != "not refused"
        differ += not same
        print(f"{'same' if same else 'DIFFERENT'} {model} {opts}: {ours}"
              + ("" if same else f" (tinymind (C++): {theirs})"))
    return differ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust", help="write <model>.rs and <model>_arena.rs into this directory")
    ap.add_argument("--cpp", help="write tinymind (C++)'s onnx_<model>.hpp into this directory")
    ap.add_argument("--refusals", metavar="TMP",
                    help="check that both generators refuse the same bad reconstruction= models with the same "
                         "message (scratch files in TMP); exits 1 if any differs")
    args = ap.parse_args()
    if args.refusals:
        os.makedirs(args.refusals, exist_ok=True)
        sys.exit(1 if check_refusals(args.refusals) else 0)
    if not args.rust and not args.cpp:
        ap.error("give --rust, --cpp or --refusals")
    for model, note in MODELS.items():
        if args.rust:
            os.makedirs(args.rust, exist_ok=True)
            onnx, opts, _ = variant(model)
            if opts.get("weights_blob"):
                path = os.path.join(args.rust, f"{model}.rs")
                layers = ti.import_onnx_model(model_path(onnx), path, f"onnx_{model}",
                                              "The importer's test model " + note, arena=True,
                                              blob_path=os.path.join(args.rust, f"{model}.bin"), **opts)
                print(f"wrote {model}.rs, {model}.bin: {', '.join(layer.op_type for layer in layers)}")
                continue
            for arena in ((True,) if model in ARENA_ONLY else (False, True)):
                path = os.path.join(args.rust, f"{model}{'_arena' if arena else ''}.rs")
                layers = ti.import_onnx_model(model_path(onnx), path, f"onnx_{model}",
                                              "The importer's test model " + note, arena=arena, **opts)
            print(f"wrote {'' if model in ARENA_ONLY else f'{model}.rs, '}{model}_arena.rs: "
                  f"{', '.join(layer.op_type for layer in layers)}")
        if args.cpp:
            write_cpp(model, args.cpp)
            print(f"wrote {args.cpp}/onnx_{model}.hpp")


if __name__ == "__main__":
    main()
