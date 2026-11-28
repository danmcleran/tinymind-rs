#!/usr/bin/env python3
"""The TFLite importer (tinymind_import_tflite.py) on every operator it
supports, against tinymind (C++)'s importer and against TFLite.

  python3 -I -B tools/import_tflite/test_import_tflite.py   (needs numpy, tflite, flatbuffers, cargo, g++;
                                                            tflite-micro optional)

Small int8 models are built with tflite_build.py (deterministic weights,
scales calibrated from a float pass, fused activations calibrated before the
clamp so the clamp cuts something): convolutions with SAME and VALID padding
and stride 2, per-channel and per-tensor depthwise convolutions, dense layers
per channel and per tensor, with and without a bias, ADD, max and average
pools (one global), MEAN with and without keep_dims, RESHAPE, a softmax with
beta 0.5, LOGISTIC, TANH, RELU, the fused activations RELU, RELU6 and
RELU_N1_TO_1, and float inputs and outputs behind QUANTIZE / DEQUANTIZE. For
each model and 16 random int8 inputs:

  * the Rust module this importer writes (with its arena, and once without)
    is built with cargo against this repository's crate;
  * tinymind (C++)'s own importer ($TINYMIND_DIR/apps/import_tflite, default
    ../tinymind, run from its checkout, read only) writes model.hpp, built
    with g++;
  * with the tflite-micro package installed (TFLite Micro's Python
    interpreter; its wheels need Python 3.12), TFLite Micro runs the model.

Every Rust output byte must equal the C++ one and, when TFLite Micro runs, its
output too. tinymind (C++) checks its importer against TFLite Micro the same
way (locally, as here: CI has no Python 3.12). TensorFlow Lite's own
reference kernels (LiteRT) are not the reference: its per-channel
FULLY_CONNECTED rounds differently from TFLite Micro's on some outputs. The
test also fails unless layers carry clamps narrower than int8's, so the fused
activations are exercised.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tflite_build as tb  # noqa: E402
import tinymind_import_tflite as tt  # noqa: E402

try:
    from tflite_micro.python.tflite_micro import runtime as tflm_runtime
except ImportError:
    tflm_runtime = None

TINYMIND = os.environ.get("TINYMIND_DIR", os.path.join(os.path.dirname(ROOT), "tinymind"))


def cnn():
    """Strided SAME conv + RELU6, per-tensor depthwise + RELU_N1_TO_1,
    pointwise (signed, so the sum can go below 0), a residual ADD with a fused
    RELU, max pool, MEAN,
    per-channel dense, softmax with beta 0.5; float input and output."""
    g = tb.Graph(21, (1, 10, 10, 2), 0.04, 5)
    a = g.conv(g.input, 6, 3, act="relu6", stride=2)
    b = g.depthwise(a, 3, act="relu_n1_to_1", per_channel=False)
    b = g.conv(b, 6, 1)
    c = g.add(a, b, act="relu")
    c = g.max_pool(c, 2)
    m = g.mean(c)
    d = g.dense(m, 7, per_channel=True, gain=0.05)
    return g, g.softmax(d, beta=0.5), dict(float_input=True, float_output=True)


def pools():
    """VALID conv, a 2x2 stride-1 average pool with a fused RELU, a global
    average pool, RESHAPE to a vector, dense + RELU_N1_TO_1, LOGISTIC."""
    g = tb.Graph(22, (1, 7, 6, 3), 0.05, -20)
    x = g.conv(g.input, 5, 3, padding="valid")
    x = g.avg_pool(x, 2, stride=1, act="relu")
    x = g.avg_pool(x, 3)
    x = g.reshape(x, [1, 5])
    x = g.dense(x, 8, act="relu_n1_to_1")
    return g, g.logistic(x), {}


def mlp():
    """A vector input: dense + RELU6, TANH, dense without a bias, RELU,
    per-channel dense; float output."""
    g = tb.Graph(23, (1, 12), 0.02, 0)
    x = g.dense(g.input, 16, act="relu6")
    x = g.tanh(x)
    x = g.dense(x, 10, bias=False)
    x = g.relu(x)
    return g, g.dense(x, 4, per_channel=True), dict(float_output=True)


def strided():
    """Strided per-channel depthwise (SAME, so an odd padding), MEAN keeping
    its dims, dense from that 1x1 map, LOGISTIC."""
    g = tb.Graph(24, (1, 9, 8, 4), 0.03, 10)
    x = g.depthwise(g.input, 3, act="relu", stride=2)
    x = g.conv(x, 8, 3, padding="valid")
    x = g.mean(x, keep_dims=True)
    x = g.dense(x, 6, gain=0.005)
    return g, g.logistic(x), {}


MODELS = [("cnn", cnn), ("pools", pools), ("mlp", mlp), ("strided", strided)]


def tflm(model: bytes, xs: np.ndarray, int_in: tuple, int_out: tuple, float_in: bool, float_out: bool) -> bytes:
    """TFLite Micro on each int8 input; a float input is fed the input's real
    value (which QUANTIZE maps back exactly), a float output is read back onto
    its int8 grid."""
    out = []
    for x in xs:
        if float_in:
            s, z = int_in
            x = ((x.astype(np.float32) - z) * np.float32(s)).astype(np.float32)
        it = tflm_runtime.Interpreter.from_bytes(model)
        it.set_input(x[None], 0)
        it.invoke()
        y = np.array(it.get_output(0)).reshape(-1)
        if float_out:
            s, z = int_out
            y = np.clip(np.rint(y / np.float32(s)) + z, -128, 127)
        out.append(y.astype(np.int8))
    return np.array(out, np.int8).tobytes()


def _rust_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def run_rust(modules: list, xs: dict, tmp: str) -> dict:
    """Every module's outputs on its inputs, from one cargo program. modules:
    (name, path, arena, input shape, output is a map)."""
    main = []
    for name, path, _, _, _ in modules:
        main.append(f"#[path = {_rust_str(path)}]\nmod {name};")
    main.append("fn main() {")
    for name, _, arena, shape, out_map in modules:
        flat = ", ".join(str(int(v)) for v in xs[name].reshape(-1))
        n = len(xs[name])
        main.append(f"    let xs: [i8; {xs[name].size}] = [{flat}];")
        main.append(f"    println!(\"{name}\");")
        main.append(f"    for x in xs.chunks_exact({xs[name].size // n}) {{")
        main.append(f"        let mut input: {name}::Input = Default::default();")
        main.append("        for (d, &v) in input" + ".as_flattened_mut()" * (len(shape) - 1)
                    + ".iter_mut().zip(x) { *d = v; }")
        if arena:
            main.append(f"        let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES];")
            main.append(f"        let y = {name}::forward(&input, &mut arena);")
        else:
            main.append(f"        let y = {name}::forward(&input);")
        main.append("        for v in y" + (".as_flattened().as_flattened()" if out_map else ".iter()")
                    + " { print!(\"{v} \"); }")
        main.append("        println!();")
        main.append("    }")
    main.append("}")
    proj = os.path.join(tmp, "rust")
    os.makedirs(os.path.join(proj, "src"))
    with open(os.path.join(proj, "Cargo.toml"), "w") as fh:
        fh.write('[package]\nname = "verify"\nversion = "0.0.0"\nedition = "2024"\n\n'
                 f'[dependencies]\ntinymind = {{ path = {_rust_str(ROOT)} }}\n\n[workspace]\n')
    with open(os.path.join(proj, "src", "main.rs"), "w") as fh:
        fh.write("\n".join(main) + "\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "tflite-import-test"))
    run = subprocess.run(["cargo", "run", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit("cargo failed:\n" + run.stderr)
    return _parse(run.stdout)


def run_cpp(names: list, models: dict, xs: dict, tmp: str) -> dict:
    """tinymind (C++)'s importer on each model, its model.hpp built with g++
    and run on the same inputs."""
    gen = os.path.join(tmp, "cpp")
    os.makedirs(gen)
    script = os.path.join(TINYMIND, "apps", "import_tflite", "tinymind_import_tflite.py")
    lines = ["#include <cstdio>", "#include <cstdint>"]
    for name in names:
        subprocess.run([sys.executable, "-I", "-B", script, models[name], "--namespace", f"m_{name}",
                        "--out-dir", gen, "--weights", f"{name}_weights.hpp",
                        "--model-header", f"{name}_model.hpp"], check=True, capture_output=True)
        lines.append(f'#include "{name}_model.hpp"')
    lines.append("int main()\n{")
    for name in names:
        x = xs[name]
        flat = ", ".join(str(int(v)) for v in x.reshape(-1))
        lines += [f"    {{ static const int8_t xs[{x.size}] = {{{flat}}};",
                  f"      alignas(m_{name}::kModelArenaAlignment) static int8_t arena[m_{name}::kModelArenaSize];",
                  f"      int8_t y[m_{name}::kModelOutputSize];",
                  f"      std::printf(\"{name}\\n\");",
                  f"      for (int n = 0; n < {len(x)}; ++n)",
                  f"      {{ m_{name}::forward(xs + n * m_{name}::kModelInputSize, y, arena);",
                  f"        for (std::size_t c = 0; c < m_{name}::kModelOutputSize; ++c) std::printf(\"%d \", y[c]);",
                  "        std::printf(\"\\n\"); } }"]
    lines.append("    return 0;\n}")
    src = os.path.join(gen, "main.cpp")
    with open(src, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    exe = os.path.join(gen, "main")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-o", exe, src, f"-I{gen}",
                    f"-I{TINYMIND}/cpp", f"-I{TINYMIND}/cpp/include", f"-I{TINYMIND}/include",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0",
                    "-DTINYMIND_ENABLE_STD=0"], check=True)
    return _parse(subprocess.run([exe], check=True, capture_output=True, text=True).stdout)


def _parse(text: str) -> dict:
    out, name = {}, None
    for line in text.strip().split("\n"):
        if line and not line[0].lstrip("-").isdigit() and " " not in line.strip():
            name = line.strip()
            out[name] = []
        else:
            out[name].append([int(v) for v in line.split()])
    return {k: np.array(v, np.int8).tobytes() for k, v in out.items()}


def main():
    bad = 0
    clamped = []
    with tempfile.TemporaryDirectory() as tmp:
        paths, xs, want, modules, names = {}, {}, {}, [], []
        for name, build in MODELS:
            g, out, io = build()
            blob = g.build(out, **io)
            path = os.path.join(tmp, name + ".tflite")
            with open(path, "wb") as f:
                f.write(blob)
            layers = tt.parse_tflite_model(path)
            clamped += [f"{name}/{l.name}" for l in layers if l.act_min > -128 or l.act_max < 127]
            paths[name], xs[name] = path, g.samples
            int_in = (layers[0].input_scale, layers[0].input_zp)
            int_out = (layers[-1].output_scale, layers[-1].output_zp)
            ref = (tflm(blob, g.samples, int_in, int_out, io.get("float_input", False), io.get("float_output", False))
                   if tflm_runtime is not None else None)
            want[name] = (ref, [l.op_type for l in layers])
            names.append(name)
            for arena in (True, False) if name == "cnn" else (True,):
                rs = os.path.join(tmp, f"{name}{'' if arena else '_local'}.rs")
                tt.import_tflite_model(path, rs, name, arena=arena)
                key = name if arena else f"{name}_local"
                xs[key] = g.samples
                modules.append((key, rs, arena, g.samples.shape[1:], len(g.tensors[out].shape) == 4))
        got = run_rust(modules, xs, tmp)
        cpp = run_cpp(names, paths, xs, tmp)
        for key, _, arena, _, _ in modules:
            name = key.removesuffix("_local")
            ref, ops = want[name]
            spread = len(set(np.frombuffer(got[key], np.int8).tolist()))
            ok = got[key] == cpp[name]
            if ref is None:
                vs = "TFLite Micro not installed, not compared"
            else:
                ok = ok and got[key] == ref
                vs = f"{'IDENTICAL' if got[key] == ref else 'DIFFERENT'} to TFLite Micro"
            bad += not ok
            print(f"{key}: {len(ops)} layers ({', '.join(ops)}), {len(got[key])} outputs, {spread} distinct values: "
                  f"{'IDENTICAL' if got[key] == cpp[name] else 'DIFFERENT'} to tinymind (C++)'s importer; {vs}")
    if len(clamped) < 2:
        print(f"only {clamped} carry a fused-activation clamp narrower than int8's")
        bad += 1
    else:
        print(f"fused-activation clamps exercised in: {', '.join(clamped)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
