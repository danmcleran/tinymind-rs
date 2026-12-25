#!/usr/bin/env python3
"""Translate an MLPerf Tiny reference model with the TFLite translator and check
it against tinymind (C++).

  python3 -I tools/import_tflite/mlperf.py kws [--out mlperf_kws.rs] [--model path.tflite]

Fetches the model from github.com/mlcommons/tiny at the commit tinymind (C++)'s
benchmark pins (benchmarks/framework_comparison_f411/gen/make_mlperf.py) and
checks its SHA-256, unless --model gives a local copy. Translates it, draws the
same seeded random int8 test inputs as make_mlperf.py, runs the generated
module with cargo against this repository's crate, and compares the FNV-1a hash
of every output byte with tinymind (C++)'s expected hash (TM_MLPERF_*_HASH in
fw/backend.hpp, from TINYMIND_DIR, default ../tinymind). tinymind (C++) and
TFLite's reference kernels produce that hash, on the host and on the F411.

  python3 -I tools/import_tflite/mlperf.py person [--out person.rs] [--out-all person_all.rs]
                                                  [--out-rows person_rows.rs] [--data person_data.rs]

`person` is TFLite Micro's person detection model (not an MLPerf Tiny one;
tinymind (C++) v26.0's person benchmark, gen/make_person.py), fetched from
github.com/tensorflow/tflite-micro at the commit that benchmark pins, imported
three times with the TFLite importer: the default arena plan, overlap="all"
and row_stream=True. All three must give tinymind (C++)'s TM_PERSON_HASH.

The models are Apache-2.0 (MLCommons; the person model the TensorFlow
Authors); neither they nor the modules generated from them are committed here.
Downloads are cached in target/tflite-models. One that fails is retried for about
two minutes; if it still fails, the exit status is 3 (1: a check failed).
"""

import argparse
import hashlib
import http.client
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tflite_translator as tt  # noqa: E402
import tinymind_import_tflite as ti  # noqa: E402

# As tinymind's gen/make_mlperf.py pins them.
MLPERF_TINY_COMMIT = "4addd0fa08d216e20637637874e084895f289da4"
MODELS = {
    "kws": ("benchmark/training/keyword_spotting/trained_models/kws_ref_model.tflite",
            "aeea436800704fce17b17292e4412630ad856e9d777c044c64ef748a880bd0ae"),
    "ic": ("benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite",
           "3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415"),
    # The streaming wake word model (MLPerf Tiny v1.3): through the TFLite
    # importer only, whole-window and streaming, as make_mlperf.py runs it.
    "sww": ("benchmark/training/streaming_wakeword/trained_models/str_ww_ref_model.tflite",
            "3af8550895ba7d5c584277102b5075c52dcfa63ba9d2b2240f37c4e6abd5dd2b"),
}
# TFLite Micro's person detection model, at the TFLM commit tinymind (C++)'s
# benchmark Makefile pins (TFLM_REV).
TFLM_COMMIT = "18811372beeed5d8a05f9b356f079a369c099540"
PERSON = ("tensorflow/lite/micro/models/person_detect.tflite",
          "808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d")
MODELS["person"] = PERSON
PERSON_N_TEST = 4
PERSON_NOTE = ("Derived from TFLite Micro's person detection model (github.com/tensorflow/tflite-micro,\n"
               f"commit {TFLM_COMMIT}), Apache License 2.0, Copyright The TensorFlow Authors.\n"
               "Not committed: regenerate with tools/import_tflite/mlperf.py person.")
SWW_FRAMES, SWW_FRAME, SWW_OUT = 30, 40, 3
N_TEST = 8
NOTE = ("Derived from an MLPerf Tiny reference model (github.com/mlcommons/tiny,\n"
        f"commit {MLPERF_TINY_COMMIT}), Apache License 2.0, Copyright MLCommons.\n"
        "Not committed: regenerate with tools/import_tflite/mlperf.py.")


# Seconds to wait before each new attempt, and the exit status if all fail.
DOWNLOAD_WAITS = (5, 15, 30, 60)
DOWNLOAD_FAILED = 3


def download(url: str) -> bytes:
    """The file at `url`. Retries what can pass on its own (no connection, a
    broken transfer, a busy or failing server), but not, say, a 404."""
    for wait in (*DOWNLOAD_WAITS, None):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException) as e:
            busy = not isinstance(e, urllib.error.HTTPError) or e.code in (408, 429) or e.code >= 500
            if wait is None or not busy:
                print(f"download failed: {url}: {e}", file=sys.stderr)
                sys.exit(DOWNLOAD_FAILED)
            print(f"download failed ({e}), trying again in {wait} s", file=sys.stderr, flush=True)
            time.sleep(wait)


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fetch(name: str, local: str = None) -> str:
    """The path of a model whose SHA-256 is the pinned one: `local`, the cached
    file, or a new download if there is none or it is not that model."""
    path, sha = MODELS[name]
    if local is None:
        cache = os.path.join(ROOT, "target", "tflite-models")
        os.makedirs(cache, exist_ok=True)
        local = os.path.join(cache, os.path.basename(path))
        if not os.path.exists(local) or sha256(local) != sha:
            url = (f"https://raw.githubusercontent.com/tensorflow/tflite-micro/{TFLM_COMMIT}/{path}"
                   if name == "person" else
                   f"https://raw.githubusercontent.com/mlcommons/tiny/{MLPERF_TINY_COMMIT}/{path}")
            print("fetching", url)
            data = download(url)
            with open(local + ".part", "wb") as f:
                f.write(data)
            os.replace(local + ".part", local)
    got = sha256(local)
    if got != sha:
        sys.exit(f"{local}: sha256 {got}, expected {sha}")
    return local


def test_inputs(name: str, n_in: int, n_test: int = N_TEST) -> np.ndarray:
    """make_mlperf.py's (and make_person.py's) seeded random int8 inputs."""
    rng = np.random.default_rng(1234 + len(name))
    return rng.integers(-128, 128, (n_test, n_in), dtype=np.int64).astype(np.int8)


def sww_frames() -> np.ndarray:
    """make_mlperf.py's frames for the streaming wake word model: quiet
    (low log-mel energies), as uniform random frames saturate the softmax.
    Window s is frames s .. s + 29; its output comes at frame s + 29."""
    rng = np.random.default_rng(1234 + 3)
    return rng.integers(-128, -60, (SWW_FRAMES + N_TEST - 1, SWW_FRAME), dtype=np.int64).astype(np.int8)


def run_stream(module: str, frames: np.ndarray, target_dir: str = None) -> bytes:
    """The streaming module's step() outputs at the end of each full window,
    frames fed one per call from reset()."""
    main = [f"#[path = {_rust_str(os.path.abspath(module))}]\nmod model;\n",
            f"static FRAMES: [[i8; {frames.shape[1]}]; {len(frames)}] = {tt._rust_nested(frames)};",
            "fn main() {",
            "    let mut state = [0i8; model::STATE_BYTES];",
            "    let mut arena = [0i8; model::ARENA_BYTES];",
            "    model::reset(&mut state);",
            "    for (t, frame) in FRAMES.iter().enumerate() {",
            "        let y = model::step(frame, &mut state, &mut arena);",
            "        if t + 1 >= model::WINDOW_FRAMES {",
            "            for v in y { print!(\"{v} \"); }",
            "            println!();",
            "        }",
            "    }",
            "}"]
    return _cargo_run(main, target_dir)


def expected_hash(name: str) -> int:
    tm = os.environ.get("TINYMIND_DIR", os.path.join(ROOT, "..", "tinymind"))
    backend = os.path.join(tm, "benchmarks", "framework_comparison_f411", "fw", "backend.hpp")
    macro = "TM_PERSON_HASH" if name == "person" else f"TM_MLPERF_{name.upper()}_HASH"
    m = re.search(r"#define %s (0x[0-9A-Fa-f]+)u" % macro, open(backend).read())
    if not m:
        sys.exit(f"{macro} not found in {backend}")
    return int(m.group(1), 16)


def _rust_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def run_module(module: str, xs: np.ndarray, input_shape: list, target_dir: str = None,
               output_map: bool = False, arena: bool = False) -> bytes:
    """Every output byte of the module's forward on each input, in order.
    `input_shape` is the model's input shape without the batch axis;
    `output_map` says the output is a feature map (NHWC) rather than a vector;
    `arena`: the module's forward takes an activation arena (the TFLite
    importer's modules)."""
    shaped = xs.reshape([len(xs)] + list(input_shape))
    call = ("        let y = model::forward(x, arena);" if arena else
            "        let y = model::forward(x);")
    main = [f"#[path = {_rust_str(os.path.abspath(module))}]\nmod model;\n",
            f"static X: {tt._rust_type([len(xs)] + list(input_shape))} = {tt._rust_nested(shaped)};",
            "fn main() {",
            *(["    let mut storage = vec![0i8; model::ARENA_BYTES];",
               "    let arena: &mut model::Arena = storage.as_mut_slice().try_into().unwrap();"] if arena else []),
            "    for x in &X {",
            call,
            ("        for v in y.as_flattened().as_flattened() {" if output_map else "        for v in y {"),
            "            print!(\"{v} \");",
            "        }",
            "        println!();",
            "    }",
            "}"]
    return _cargo_run(main, target_dir)


def _cargo_run(main: list, target_dir: str = None) -> bytes:
    """Build and run `main` (lines of a main.rs) against this repository's
    crate; the integers it prints, one output row per line, as int8 bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "src"))
        with open(os.path.join(tmp, "Cargo.toml"), "w") as fh:
            fh.write('[package]\nname = "verify"\nversion = "0.0.0"\nedition = "2024"\n\n'
                     f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
        with open(os.path.join(tmp, "src", "main.rs"), "w") as fh:
            fh.write("\n".join(main) + "\n")
        env = dict(os.environ, CARGO_TARGET_DIR=target_dir or os.path.join(tmp, "target"))
        built = subprocess.run(["cargo", "run", "--release", "--quiet", "--offline"], cwd=tmp, env=env,
                               capture_output=True, text=True)
        if built.returncode != 0:
            sys.exit("cargo failed:\n" + built.stderr)
    rows = [[int(v) for v in row.split()] for row in built.stdout.strip().split("\n")]
    return np.array(rows, dtype=np.int8).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=sorted(MODELS))
    ap.add_argument("--model", help="a local copy of the model (checked against the pinned SHA-256)")
    ap.add_argument("--out", help="where to write the module (default: a temporary file)")
    ap.add_argument("--data", help="also write the test inputs and the expected hash as Rust "
                                   "(for the board benchmark, bench/src/gen)")
    ap.add_argument("--target-dir", help="a cargo target directory to share between runs")
    ap.add_argument("--importer", action="store_true",
                    help="generate the module with tinymind_import_tflite.py (the port of tinymind (C++)'s "
                         "importer, in its planned arena) instead of the translator")
    ap.add_argument("--out-stream", help="sww: where to write the streaming (step) module")
    ap.add_argument("--out-all", help="person: where to write the overlap=\"all\" module")
    ap.add_argument("--out-rows", help="person: where to write the row_stream=True module")
    args = ap.parse_args()
    model = fetch(args.name, args.model)
    if args.name == "sww":
        return streaming_wakeword(model, args)
    if args.name == "person":
        return person(model, args)
    with tempfile.TemporaryDirectory() as tmp:
        out = args.out or os.path.join(tmp, f"mlperf_{args.name}.rs")
        if args.importer:
            if args.data:
                sys.exit("--data goes with the translator's module (the board benchmark's)")
            layers = ti.import_tflite_model(model, out, f"mlperf_{args.name}", NOTE)
            ops = [layer.op_type for layer in layers]
            shape = [1] + list(ti.fb.read_tflite(model).tensors[ti.fb.read_tflite(model).inputs[0]].shape[1:])
        else:
            tr = tt.translate(model, out, f"mlperf_{args.name}", NOTE)
            ops, shape = tr.ops, list(tr.input.shape)
        n_in = int(np.prod(shape))
        xs = test_inputs(args.name, n_in)
        outputs = run_module(out, xs, shape[1:], args.target_dir, arena=args.importer)
    got, want = tt.fnv1a(outputs), expected_hash(args.name)
    if args.data:
        shape = [N_TEST] + list(shape[1:])
        with open(args.data, "w") as f:
            f.write("// Generated by tools/import_tflite/mlperf.py. Do not edit, do not commit.\n"
                    "// Test inputs: make_mlperf.py's seeded random int8 values, not dataset samples.\n"
                    f"pub const N_TEST: usize = {N_TEST};\n"
                    f"pub static X: {tt._rust_type(shape)} = {tt._rust_nested(xs.reshape(shape))};\n"
                    f"/// tinymind (C++)'s expected output hash (TM_MLPERF_{args.name.upper()}_HASH).\n"
                    f"pub const EXPECT_HASH: u32 = 0x{want:08X};\n")
    print(f"mlperf {args.name}{' (importer)' if args.importer else ''}: {len(ops)} operators "
          f"({', '.join(sorted(set(ops)))}), "
          f"{N_TEST} inputs, hash 0x{got:08X}, tinymind (C++) 0x{want:08X}: "
          f"{'IDENTICAL' if got == want else 'DIFFERENT'}")
    sys.exit(0 if got == want else 1)


def streaming_wakeword(model: str, args) -> None:
    """The streaming wake word model through the TFLite importer, as
    make_mlperf.py runs it: forward() over each of 8 windows of seeded quiet
    frames, and step() fed the frames one at a time; both hashes (FNV-1a over
    every output byte) must equal tinymind (C++)'s TM_MLPERF_SWW_HASH."""
    frames = sww_frames()
    windows = np.array([frames[s:s + SWW_FRAMES].ravel() for s in range(N_TEST)])
    with tempfile.TemporaryDirectory() as tmp:
        whole = args.out or os.path.join(tmp, "mlperf_sww.rs")
        stream = args.out_stream or os.path.join(tmp, "mlperf_sww_stream.rs")
        layers = ti.import_tflite_model(model, whole, "mlperf_sww", NOTE)
        ti.import_tflite_model(model, stream, "mlperf_sww_stream", NOTE, streaming=True)
        shape = list(ti.fb.read_tflite(model).tensors[ti.fb.read_tflite(model).inputs[0]].shape)
        got_whole = tt.fnv1a(run_module(whole, windows, shape[1:], args.target_dir, arena=True))
        got_stream = tt.fnv1a(run_stream(stream, frames, args.target_dir))
    want = expected_hash("sww")
    if args.data:
        with open(args.data, "w") as f:
            f.write("// Generated by tools/import_tflite/mlperf.py. Do not edit, do not commit.\n"
                    "// Test inputs: make_mlperf.py's seeded random int8 frames, not dataset samples.\n"
                    f"pub const N_TEST: usize = {N_TEST};\n"
                    f"pub static FRAMES: [[i8; {SWW_FRAME}]; {len(frames)}] = {tt._rust_nested(frames)};\n"
                    "/// tinymind (C++)'s expected output hash (TM_MLPERF_SWW_HASH).\n"
                    f"pub const EXPECT_HASH: u32 = 0x{want:08X};\n")
    ok = got_whole == want and got_stream == want
    print(f"mlperf sww (importer): {len(layers)} operators ({', '.join(sorted(set(l.op_type for l in layers)))}), "
          f"{N_TEST} windows, forward() hash 0x{got_whole:08X}, step() hash 0x{got_stream:08X}, "
          f"tinymind (C++) 0x{want:08X}: {'IDENTICAL' if ok else 'DIFFERENT'}")
    sys.exit(0 if ok else 1)


def person(model: str, args) -> None:
    """TFLite Micro's person detection model through the TFLite importer under
    the three arena plans tinymind (C++)'s gen/make_person.py writes (default,
    overlap="all", row_stream=True): forward() on make_person.py's 4 seeded
    random inputs; each hash (FNV-1a over every output byte) must equal
    tinymind (C++)'s TM_PERSON_HASH. TensorFlow Lite's interpreter refuses
    this model (per-channel depthwise scales on axis 3), so that hash comes
    from tinymind (C++) on the host, and TFLite Micro reproduces it on the
    F411."""
    plans = (("default", args.out, {}), ("all", args.out_all, {"overlap": "all"}),
             ("rows", args.out_rows, {"row_stream": True}))
    got, arenas = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for plan, out, opts in plans:
            out = out or os.path.join(tmp, f"person_{plan}.rs")
            name = "person" if plan == "default" else f"person_{plan}"
            layers, gen = ti.import_tflite_model(model, out, name, PERSON_NOTE, return_generated=True, **opts)
            arenas[plan] = (gen.plan.arena_size, gen.row_stream)
            shape = list(ti.fb.read_tflite(model).tensors[ti.fb.read_tflite(model).inputs[0]].shape)
            xs = test_inputs("person", int(np.prod(shape[1:])), PERSON_N_TEST)
            got[plan] = tt.fnv1a(run_module(out, xs, shape[1:], args.target_dir, output_map=True, arena=True))
    want = expected_hash("person")
    if args.data:
        shape = [PERSON_N_TEST] + shape[1:]
        with open(args.data, "w") as f:
            f.write("// Generated by tools/import_tflite/mlperf.py person. Do not edit, do not commit.\n"
                    "// Test inputs: make_person.py's seeded random int8 values, not camera images.\n"
                    f"pub const N_TEST: usize = {PERSON_N_TEST};\n"
                    f"pub static X: {tt._rust_type(shape)} = {tt._rust_nested(xs.reshape(shape))};\n"
                    "/// tinymind (C++)'s expected output hash (TM_PERSON_HASH).\n"
                    f"pub const EXPECT_HASH: u32 = 0x{want:08X};\n")
    ok = all(h == want for h in got.values())
    print(f"person (importer): {len(layers)} operators ({', '.join(sorted(set(l.op_type for l in layers)))}), "
          f"{PERSON_N_TEST} inputs; " + "; ".join(
              f"{plan} arena {arenas[plan][0]} B" + (f" (stage of {arenas[plan][1]} layers)" if arenas[plan][1] else "")
              + f" hash 0x{got[plan]:08X}" for plan, _, _ in plans)
          + f"; tinymind (C++) 0x{want:08X}: {'IDENTICAL' if ok else 'DIFFERENT'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
