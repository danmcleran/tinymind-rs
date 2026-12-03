#!/usr/bin/env python3
"""The Rust side of tinymind (C++)'s examples/int8_on_device_training: its
trainable models, one per adaptation method, from the int8 digits model that
examples/onnx_digits_int8 commits (models/digits_int8.onnx).

  python3 -I tools/import_onnx/example_training.py [OUT_DIR]

Writes OUT_DIR/on_device_training_<method>_model.rs (default
examples/common/), each the arena module this importer writes with that
method's trainable= spec and float deltas, and on_device_training_<method>_q_model.rs
with q12.20 deltas (QValueRoundUp<i32, 20>: no floating point on the
target), as the C++ example's generate.py writes model_<method>.hpp and
model_<method>_q.hpp with tinymind (C++)'s code generator. The methods and
their specs are generate.py's. The model comes from the tinymind (C++)
checkout at $TINYMIND_DIR (default ../tinymind). Needs numpy and onnx.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tinymind_import_onnx as ti  # noqa: E402

# tinymind (C++)'s examples/int8_on_device_training/generate.py.
SPARSE_CHANNELS = [0, 4, 8, 12]
METHODS = {
    "head": {"fc_Gemm": "weights"},
    "bias": {"dw_Conv": "bias", "pw_Conv": "bias", "fc_Gemm": "bias"},
    "bias_head": {"dw_Conv": "bias", "pw_Conv": "bias", "fc_Gemm": "weights"},
    "sparse": {"dw_Conv": "bias", "pw_Conv": SPARSE_CHANNELS, "fc_Gemm": "weights"},
    "last_two": {"pw_Conv": "weights", "fc_Gemm": "weights"},
    "all_bias_head": {"c1_Conv": "bias", "c2_Conv": "bias", "dw_Conv": "bias", "pw_Conv": "bias",
                      "fc_Gemm": "weights"},
}

NOTE = ("tinymind (C++)'s examples/onnx_digits_int8/models/digits_int8.onnx (a residual CNN on\n"
        "the UCI optical digits), trainable as examples/int8_on_device_training's\n"
        "\"{method}\" method ({spec}), with {what} deltas.")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "examples", "common")
    tinymind = os.environ.get("TINYMIND_DIR", os.path.join(os.path.dirname(ROOT), "tinymind"))
    model = os.path.join(tinymind, "examples", "onnx_digits_int8", "models", "digits_int8.onnx")
    os.makedirs(out_dir, exist_ok=True)
    for method, spec in METHODS.items():
        text = ", ".join(f"{k}={v}" for k, v in spec.items())
        for suffix, value_type, what in (("", "float", "f32"), ("_q", "q12.20", "Q12.20")):
            name = f"on_device_training_{method}{suffix}"
            ti.import_onnx_model(model, os.path.join(out_dir, f"{name}_model.rs"), name,
                                 NOTE.format(method=method, spec=text, what=what), arena=True,
                                 trainable=spec, train_value_type=value_type)
        print(f"wrote on_device_training_{method}_model.rs and _q: {text}")


if __name__ == "__main__":
    main()
