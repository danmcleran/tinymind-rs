#!/usr/bin/env python3
"""Every tool's "nearest integer, ties away from zero" against the C library's
lround, which tinymind (C++) uses.

  python3 -I -B tools/test_rounding.py   (needs numpy, scikit-learn)

Adding 0.5 and dropping the fraction is not enough: the sum is itself rounded,
so it takes the largest double below 0.5 to 1 and moves odd numbers from 2^52
on by one. The values are the whole numbers and halves around every power of
two up to 2^53, the doubles next to them, and their negatives.
tinymind_qat.py rounds a torch tensor the same way; it is not checked here.
"""

import ctypes
import ctypes.util
import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HELPERS = [
    ("features/tinymind_features.py", "_lround"),
    ("import_onnx/tinymind_import_onnx.py", "lround"),
    ("import_onnx/tinymind_model_codegen.py", "round_half_away"),
    ("import_pytorch/tinymind_import.py", "lround"),
    ("import_trees/tinymind_import_trees.py", "_round_half_away"),
]


def load(path):
    path = os.path.join(HERE, path)
    sys.path.insert(0, os.path.dirname(path))
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def values():
    out = set()
    for k in range(54):
        for whole in range(2 ** k - 3, 2 ** k + 4):
            for x in (float(whole), whole + 0.5):
                out.update((x, math.nextafter(x, -math.inf), math.nextafter(x, math.inf)))
    return sorted(out | {-x for x in out})


def main():
    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    libm.llround.argtypes, libm.llround.restype = [ctypes.c_double], ctypes.c_longlong
    xs = values()
    failed = False
    for path, name in HELPERS:
        rounded = getattr(load(path), name)
        wrong = [x for x in xs if rounded(x) != libm.llround(x)]
        failed |= bool(wrong)
        print(f"{path} {name}: {len(xs)} values, {len(wrong)} wrong"
              + (f", first {wrong[0]!r}: {rounded(wrong[0])}, not {libm.llround(wrong[0])}" if wrong else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
