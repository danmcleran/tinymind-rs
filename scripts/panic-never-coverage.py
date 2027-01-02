#!/usr/bin/env python3
"""Check that ci/panic-never names every public function that runs on a device.

    python3 -I scripts/panic-never-coverage.py

The image links only if no panic is reachable from what it calls, which says nothing about a
function that it leaves out. This lists the `pub fn` names under src/ (not the host's
calibration, the proofs or the unit tests) that the image's source does not have. It compares
names: one that two types share counts as called when either is.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Host-side modules and proofs, which need `std` or Kani.
SKIP = re.compile(r"(^|/)(calibration|kani_proofs)(/|\.rs$)")
FUNCTION = re.compile(r"^ *pub (?:const )?fn (\w+)", re.M)
TESTS = re.compile(r"^#\[cfg\(test\)\]\n(?:#\[.*\]\n)*mod ", re.M)


def public_functions():
    """{name: [where]} of the functions a device can call."""
    found = {}
    for path in sorted((ROOT / "src").rglob("*.rs")):
        where = path.relative_to(ROOT / "src").as_posix()
        if SKIP.search(where):
            continue
        text = TESTS.split(path.read_text())[0]
        for m in FUNCTION.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            found.setdefault(m[1], []).append(f"src/{where}:{line}")
    return found


def main():
    called = set(re.findall(r"\w+", (ROOT / "ci/panic-never/src/main.rs").read_text()))
    functions = public_functions()
    if len(functions) < 200:
        sys.exit(f"only {len(functions)} public functions found under src/: has the layout changed?")
    missing = {name: where for name, where in functions.items() if name not in called}
    for name, where in missing.items():
        print(f"{name} ({', '.join(where)})")
    if missing:
        sys.exit("ci/panic-never/src/main.rs does not call the functions above")


if __name__ == "__main__":
    main()
