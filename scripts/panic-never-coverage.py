#!/usr/bin/env python3
"""Check that ci/panic-never reaches every public function that runs on a device.

    python3 -I scripts/panic-never-coverage.py      (about 20 s; needs the thumbv7em-none-eabihf target)

The image links only if no panic is reachable from what it calls, which says nothing about a
function that it leaves out. In a copy of the crate this makes every `pub fn` call an external
function of its own, which nothing defines. The linker then names each one that the image
reaches, and those that it does not name are missing from the image.

A `pub const fn` cannot make such a call. For those the script only checks that the image's source
has the name, which two types may share. The host's calibration, the proofs and the unit tests
are left out.
"""

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGET = "thumbv7em-none-eabihf"
# Host-side modules and proofs, which need `std` or Kani.
SKIP = re.compile(r"(^|/)(calibration|kani_proofs)(/|\.rs$)")
FUNCTION = re.compile(r"^ *pub (const )?fn (\w+)", re.M)
TESTS = re.compile(r"^#\[cfg\(test\)\]\n(?:#\[.*\]\n)*mod ", re.M)


def body_start(text, i):
    """The index after the `{` that opens the body of the function whose name ends at i."""
    depth = 0
    for i in range(i, len(text)):
        if text[i] in "([":
            depth += 1
        elif text[i] in ")]":
            depth -= 1
        elif text[i] == "{" and depth == 0:
            return i + 1
    raise ValueError("a function without a body")


def mark(source):
    """Add the calls to the copy. Returns (where of each marked function, {name of a const one: where})."""
    marked, constant = [], {}
    for path in sorted(source.rglob("*.rs")):
        where = path.relative_to(source).as_posix()
        if SKIP.search(where):
            continue
        text = path.read_text()
        tests = TESTS.search(text)
        end = tests.start() if tests else len(text)
        out, done = [], 0
        for m in FUNCTION.finditer(text, 0, end):
            place = f"src/{where}:{text.count(chr(10), 0, m.start()) + 1} {m[2]}"
            if m[1]:
                constant.setdefault(m[2], []).append(place)
                continue
            start = body_start(text, m.end())
            symbol = f"reached_{len(marked)}_"
            out.append(f'{text[done:start]} unsafe extern "C" {{ fn {symbol}(); }} unsafe {{ {symbol}() }};')
            done = start
            marked.append(place)
        path.write_text("".join(out) + text[done:])
    lib = source / "lib.rs"
    lib.write_text(lib.read_text().replace("#![forbid(unsafe_code)]", ""))
    return marked, constant


def main():
    with tempfile.TemporaryDirectory() as tmp:
        copy = pathlib.Path(tmp)
        for part in ("src", "ci/panic-never"):
            shutil.copytree(ROOT / part, copy / part, ignore=shutil.ignore_patterns("target"))
        for part in ("data", "examples", "tests"):   # the image takes models from these
            (copy / part).symlink_to(ROOT / part)
        # The library alone: no tests, benches or examples.
        manifest = (ROOT / "Cargo.toml").read_text()
        (copy / "Cargo.toml").write_text(re.sub(r"^\[\[.*?(?=^\[(?!\[)|\Z)", "", manifest, flags=re.M | re.S))
        marked, constant = mark(copy / "src")
        target = os.environ.get("CARGO_TARGET_DIR", str(ROOT / "target" / "panic-never-coverage"))
        # RUSTFLAGS takes the place of the flags in the image's .cargo/config.toml.
        flags = "-C link-arg=--entry=_start -C link-arg=--error-limit=0"
        env = dict(os.environ, CARGO_TARGET_DIR=target, CARGO_PROFILE_RELEASE_OPT_LEVEL="s", RUSTFLAGS=flags)
        link = subprocess.run(["cargo", "build", "--release", "--target", TARGET], cwd=copy / "ci/panic-never",
                              env=env, capture_output=True, text=True)
    reached = {int(n) for n in re.findall(r"undefined symbol: reached_(\d+)_", link.stderr)}
    if len(marked) < 300 or not reached:
        sys.exit(f"{len(marked)} functions marked and {len(reached)} reached: this check no longer works\n"
                 + link.stderr[-3000:])
    missing = [place for n, place in enumerate(marked) if n not in reached]
    named = set(re.findall(r"\w+", (ROOT / "ci/panic-never/src/main.rs").read_text()))
    missing += [f"{', '.join(places)} (const)" for name, places in constant.items() if name not in named]
    for place in missing:
        print(place)
    if missing:
        sys.exit(f"functions that ci/panic-never does not reach: {len(missing)}, listed above")
    print(f"ci/panic-never reaches all {len(marked)} public functions that run on a device, "
          f"and names {len(constant)} const ones")


if __name__ == "__main__":
    main()
