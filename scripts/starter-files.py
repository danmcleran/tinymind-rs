#!/usr/bin/env python3
"""The starter firmware's generated files (starter/nucleo-f411re/src).

  python3 -I scripts/starter-files.py           check that they are current
  python3 -I scripts/starter-files.py --write   write them

src/model.rs is examples/common/tflite_digits_model.rs, the TFLite importer's
output, unchanged, and examples/float_to_int8/model.rs is what the crate's
float_to_int8 example writes. samples.rs holds the first test digit of each class from
data/optdigits.tes, the input grid and TensorFlow Lite Micro's outputs for
those digits (both from examples/common/tflite_digits_reference.rs).
scripts/check-docs.sh runs the check.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMON = os.path.join(ROOT, "examples", "common")
OUT = os.path.join(ROOT, "starter", "nucleo-f411re")


def read(path):
    with open(path) as f:
        return f.read()


def table(text, name):
    body = re.search(r"pub static %s: \[[^\]]*\] = \[(.*?)\];" % name, text, re.S).group(1)
    return [int(v) for v in re.findall(r"-?\d+", body)]


def rows(values, indent, width):
    """`values` as rustfmt lays a long array out."""
    lines, line = [], ""
    for v in values:
        item = "%d," % v
        if line and len(indent) + len(line) + 1 + len(item) > width:
            lines.append(indent + line)
            line = item
        else:
            line = (line + " " + item).strip()
    return "\n".join(lines + [indent + line])


def samples():
    reference = read(os.path.join(COMMON, "tflite_digits_reference.rs"))
    grid = table(reference, "PIXEL_TO_INPUT")
    outputs = table(reference, "TFLM_OUTPUT")
    digits = [[int(v) for v in line.split(",")]
              for line in read(os.path.join(ROOT, "data", "optdigits.tes")).split()]
    if len(outputs) != 10 * len(digits):
        raise SystemExit("starter-files: %d outputs for %d digits" % (len(outputs), len(digits)))
    first = [next(n for n, d in enumerate(digits) if d[64] == label) for label in range(10)]
    text = """//! Ten test digits and the network's input grid: written by tinymind-rs's
//! scripts/starter-files.py.
//!
//! The digits are from the UCI "Optical Recognition of Handwritten Digits"
//! dataset (E. Alpaydin and C. Kaynak, 1998, https://doi.org/10.24432/C50P49),
//! licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

/// One test digit.
pub struct Sample {
    /// The digit it shows.
    pub label: u8,
    /// Its 8x8 pixels, row by row, from 0 (white) to 16 (black).
    pub pixels: [u8; 64],
    /// What TensorFlow Lite Micro computes for it from the same model.
    pub expected: [i8; 10],
}

/// Pixel value 0..=16 to the network's input grid.
pub static PIXEL_TO_INPUT: [i8; 17] = [
%s
];

/// The first test digit of each class.
pub static SAMPLES: [Sample; 10] = [
""" % rows(grid, "    ", 100)
    for n in first:
        text += """    Sample {
        label: %d,
        pixels: [
%s
        ],
        expected: [%s],
    },
""" % (digits[n][64], rows(digits[n][:64], " " * 12, 99),
       ", ".join(map(str, outputs[10 * n:10 * n + 10])))
    return text + "];\n"


def main():
    files = {"src/model.rs": read(os.path.join(COMMON, "tflite_digits_model.rs")),
             "src/samples.rs": samples(),
             "examples/float_to_int8/model.rs": read(os.path.join(COMMON, "float_to_int8_model.rs"))}
    stale = 0
    for name, text in files.items():
        path = os.path.join(OUT, name)
        if "--write" in sys.argv[1:]:
            with open(path, "w") as f:
                f.write(text)
        elif not os.path.exists(path) or read(path) != text:
            print("starter-files: %s is stale: run scripts/starter-files.py --write"
                  % os.path.relpath(path, ROOT), file=sys.stderr)
            stale = 1
    return stale


if __name__ == "__main__":
    sys.exit(main())
