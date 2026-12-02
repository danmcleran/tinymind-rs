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


def gelu():
    """GELU, exact and with the tanh approximation (tinymind (C++) v22.0's
    Gelu record: a 256-entry table as TensorFlow Lite's int8 GELU kernel
    builds it), each after a convolution, then a dense layer. TFLite Micro
    has no GELU kernel, so the reference is the C++ importer only."""
    g = tb.Graph(25, (1, 6, 6, 2), 0.03, 4)
    x = g.conv(g.input, 6, 3)
    x = g.gelu(x)
    x = g.conv(x, 4, 3, padding="valid")
    x = g.gelu(x, approximate=True)
    x = g.reshape(x, [1, 64])
    return g, g.dense(x, 5), {}


MODELS = [("cnn", cnn), ("pools", pools), ("mlp", mlp), ("strided", strided), ("gelu", gelu)]

# TFLite Micro has no kernel for these models' operators (it refuses GELU at
# allocation).
NO_TFLM = ("gelu",)


def s16_cnn():
    """16x8 (tinymind (C++) v22.0): a SAME conv + fused RELU, depthwise, a
    pointwise conv, a residual ADD + RELU, max and average pools,
    per-channel dense, softmax (TFLite Micro's int16 tables)."""
    g = tb.Graph(31, (1, 8, 8, 2), 0.0002, 0, sixteen=True)
    a = g.conv(g.input, 6, 3, act="relu")
    b = g.depthwise(a, 3)
    b = g.conv(b, 6, 1)
    c = g.add(a, b, act="relu")
    c = g.max_pool(c, 2)
    c = g.avg_pool(c, 2)
    d = g.dense(c, 7, per_channel=True, gain=0.001)
    return g, g.softmax(d), {}


def s16_gap():
    """16x8: VALID conv, depthwise + RELU6, MEAN, dense, LOGISTIC."""
    g = tb.Graph(32, (1, 7, 6, 3), 0.0003, 0, sixteen=True)
    x = g.conv(g.input, 5, 3, padding="valid")
    x = g.depthwise(x, 3, act="relu6")
    x = g.mean(x)
    x = g.dense(x, 4, gain=0.05)
    return g, g.logistic(x), {}


def s16_mlp():
    """16x8 with float input and output: dense, TANH, dense, dense."""
    g = tb.Graph(33, (1, 12), 0.0001, 0, sixteen=True)
    x = g.dense(g.input, 16)
    x = g.tanh(x)
    x = g.dense(x, 10)
    return g, g.dense(x, 4, per_channel=True), dict(float_input=True, float_output=True)


def s16_bias32():
    """16x8 with int32 biases (TFLite Micro then accumulates and requantizes
    in 32 bits): conv + RELU, a global average pool, per-channel dense."""
    g = tb.Graph(34, (1, 6, 6, 2), 0.0002, 0, sixteen=True, int32_bias=True)
    x = g.conv(g.input, 6, 3, act="relu")
    x = g.avg_pool(x, 6)
    x = g.reshape(x, [1, 6])
    return g, g.dense(x, 5, per_channel=True, gain=0.1), {}


# 16x8 models (int16 activations): no weight-blob or palettized form (both
# take int8 activations), and their modules' element type is i16.
SIXTEEN_MODELS = [("s16_cnn", s16_cnn), ("s16_gap", s16_gap), ("s16_mlp", s16_mlp), ("s16_bias32", s16_bias32)]


def stream_h():
    """Time along H (a [T][1][C] input): VALID convolutions over time, a
    per-channel depthwise one over 4 frames with RELU6, a pointwise one, a
    residual ADD of two tensors over the same frames, MEAN over the frames
    left, dense, softmax."""
    g = tb.Graph(31, (1, 12, 1, 4), 0.05, 3)
    a = g.conv(g.input, 6, 3, padding="valid", act="relu", kw=1)
    b = g.depthwise(a, 4, padding="valid", act="relu6", kw=1)
    c = g.conv(b, 6, 1)
    d = g.conv(b, 6, 1, act="relu")
    x = g.add(c, d)
    x = g.mean(x)
    x = g.dense(x, 5, per_channel=True, gain=0.1)
    return g, g.softmax(x), {}


def stream_w():
    """Time along W (a [1][T][C] input): a 1x2 convolution, max and average
    pools over time with stride 1, a dense layer over the 4 frames left (it
    reads its input's whole history), LOGISTIC."""
    g = tb.Graph(32, (1, 1, 10, 3), 0.04, -7)
    x = g.conv(g.input, 5, 1, padding="valid", act="relu6", kw=2)
    x = g.max_pool(x, 1, stride=1, kw=2)
    x = g.avg_pool(x, 1, stride=1, kw=4)
    x = g.dense(x, 6, gain=0.02)
    return g, g.logistic(x), {}


STREAM_MODELS = [("stream_h", stream_h), ("stream_w", stream_w)]
# Frames fed to each streaming model: a few windows' worth.
STREAM_FRAMES = 30


def tflm(model: bytes, xs: np.ndarray, int_in: tuple, int_out: tuple, float_in: bool, float_out: bool,
         qrange: tuple = (-128, 127)) -> list:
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
            y = np.clip(np.rint(y / np.float32(s)) + z, *qrange)
        out.append([int(v) for v in y])
    return out


def _rust_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


FNV = ("fn fnv(h: u64, b: u8) -> u64 {\n"
       "    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)\n"
       "}\n")


def run_rust(modules: list, tmp: str) -> dict:
    """Every module's outputs on its inputs, from one cargo program. modules:
    dicts with name, path, kind ("forward", "palette", "local" or "step"), xs (the
    inputs, or the frames for "step"), shape (the input's shape without the
    batch axis) and out_map (the output is a feature map). An arena module
    also prints a hash of every layer's output, from its hook, under
    "<name>:trace", and asserts that forward_layer gives forward's output."""
    main = [FNV]
    for m in modules:
        main.append(f"#[path = {_rust_str(m['path'])}]\nmod {m['name']};")
        if m["kind"] != "local":
            main.append(f"struct Trace{m['name']}(u64);\n"
                        f"impl {m['name']}::Hook for Trace{m['name']} {{\n"
                        f"    fn after(&mut self, layer: usize, output: &[{m.get('dtype', 'i8')}]) {{\n"
                        "        self.0 = fnv(self.0, layer as u8);\n"
                        "        for &v in output { for b in v.to_le_bytes() { self.0 = fnv(self.0, b); } }\n"
                        "    }\n}")
    main.append("fn main() {")
    for m in modules:
        name, xs = m["name"], m["xs"]
        flat = ", ".join(str(int(v)) for v in xs.reshape(-1))
        each = xs.size // len(xs)
        flat_out = (".as_flattened().as_flattened()" if m["out_map"] else ".iter()")
        dtype = m.get("dtype", "i8")
        elem = 2 if dtype == "i16" else 1
        main.append(f"    let xs: [{dtype}; {xs.size}] = [{flat}];")
        if m["kind"] == "blob":
            main += [f"    let blob: Vec<i8> = std::fs::read({_rust_str(m['blob'])}).unwrap()"
                     ".into_iter().map(|b| b as i8).collect();",
                     f"    let params = {name}::bind_weights(&blob).expect(\"{name}: the blob binds\");"]
        main.append("    let mut traces: Vec<u64> = Vec::new();")
        main.append(f"    println!(\"{name}\");")
        if m["kind"] == "step":
            main += [f"    let mut state: {name}::State = [0; {name}::STATE_BYTES];",
                     f"    let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES];",
                     f"    {name}::reset(&mut state);",
                     f"    for x in xs.chunks_exact({each}) {{",
                     f"        let frame: &{name}::Frame = x.try_into().unwrap();",
                     "        arena.fill(0x5A);",
                     f"        let mut trace = Trace{name}(0xcbf2_9ce4_8422_2325);",
                     f"        let y = {name}::step_with_hook(frame, &mut state, &mut arena, &mut trace);",
                     "        traces.push(trace.0);"]
        else:
            main += [f"    for x in xs.chunks_exact({each}) {{",
                     f"        let mut input: {name}::Input = Default::default();",
                     "        for (d, &v) in input" + ".as_flattened_mut()" * (len(m["shape"]) - 1)
                     + ".iter_mut().zip(x) { *d = v; }"]
            if m["kind"] == "blob":
                main += [f"        let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES / {elem}];",
                         f"        let mut trace = Trace{name}(0xcbf2_9ce4_8422_2325);",
                         f"        let y = {name}::forward_with_hook(&params, &input, &mut arena, &mut trace);",
                         "        traces.push(trace.0);",
                         f"        assert_eq!(y, {name}::forward(&params, &input, &mut arena));",
                         "        let mut by_layer = y;",
                         "        arena.fill(0x5A);",
                         f"        for layer in 0..{name}::LAYER_NAMES.len() {{",
                         f"            {name}::forward_layer(layer, &params, &input, &mut arena, &mut by_layer);",
                         "        }",
                         f"        assert_eq!(by_layer, y, \"{name}: forward_layer\");"]
            elif m["kind"] in ("forward", "palette"):
                main += [f"        let mut arena: {name}::Arena = [0; {name}::ARENA_BYTES / {elem}];",
                         f"        let mut trace = Trace{name}(0xcbf2_9ce4_8422_2325);",
                         f"        let y = {name}::forward_with_hook(&input, &mut arena, &mut trace);",
                         "        traces.push(trace.0);",
                         f"        assert_eq!(y, {name}::forward(&input, &mut arena));",
                         "        let mut by_layer = y;",
                         "        arena.fill(0x5A);",
                         f"        for layer in 0..{name}::LAYER_NAMES.len() {{",
                         f"            {name}::forward_layer(layer, &input, &mut arena, &mut by_layer);",
                         "        }",
                         f"        assert_eq!(by_layer, y, \"{name}: forward_layer\");"]
            else:
                main.append(f"        let y = {name}::forward(&input);")
        main += [f"        for v in y{flat_out} {{ print!(\"{{v}} \"); }}",
                 "        println!();",
                 "    }"]
        if m["kind"] != "local":
            main += [f"    println!(\"{name}:trace\");",
                     "    for t in traces { println!(\"{t}\"); }"]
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


def run_cpp(models: list, tmp: str) -> dict:
    """tinymind (C++)'s importer on each model (dicts with name, path, xs,
    streaming and optional extra args), its model.hpp built with g++ and run on the same inputs, with
    a hook hashing every layer's output as the Rust one does."""
    gen = os.path.join(tmp, "cpp")
    os.makedirs(gen)
    script = os.path.join(TINYMIND, "apps", "import_tflite", "tinymind_import_tflite.py")
    lines = ["#include <cstdio>", "#include <cstdint>", "#include <cstring>"]
    for m in models:
        name = m["name"]
        subprocess.run([sys.executable, "-I", "-B", script, m["path"], "--namespace", f"m_{name}",
                        "--out-dir", gen, "--weights", f"{name}_weights.hpp",
                        "--model-header", f"{name}_model.hpp"] + (["--streaming"] if m["streaming"] else [])
                       + m.get("args", []) + (["--weights-blob", "--blob", f"{name}.bin"] if m.get("blob") else []),
                       check=True, capture_output=True)
        lines.append(f'#include "{name}_model.hpp"')
    lines.append("#include <type_traits>")
    lines.append("struct Trace\n{\n    uint64_t h = 0xcbf29ce484222325ull;\n"
                 "    void put(uint8_t b) { h = (h ^ b) * 0x100000001b3ull; }\n"
                 "    void before(std::size_t) {}\n"
                 "    template<typename T>\n"
                 "    void after(std::size_t layer, const T* out, std::size_t n)\n"
                 "    {\n        put(static_cast<uint8_t>(layer));\n"
                 "        for (std::size_t i = 0; i < n; ++i)\n        {\n"
                 "            const auto u = static_cast<typename std::make_unsigned<T>::type>(out[i]);\n"
                 "            for (std::size_t b = 0; b < sizeof(T); ++b) put(static_cast<uint8_t>(u >> (8 * b)));\n"
                 "        }\n    }\n};")
    lines.append("int main()\n{")
    for m in models:
        name, x = m["name"], m["xs"]
        ns = f"m_{name}"
        flat = ", ".join(str(int(v)) for v in x.reshape(-1))
        ct = "int16_t" if m.get("dtype") == "i16" else "int8_t"
        lines += [f"    {{ static const {ct} xs[{x.size}] = {{{flat}}};",
                  f"      alignas({ns}::kModelArenaAlignment) static {ct} arena[{ns}::kModelArenaSize / sizeof({ct}) + 1];",
                  f"      {ct} y[{ns}::kModelOutputSize];",
                  f"      static uint64_t traces[{len(x)}];",
                  f"      std::printf(\"{name}\\n\");"]
        if m["streaming"]:
            lines += [f"      alignas({ns}::kModelStateAlignment) static int8_t state[{ns}::kModelStateSize];",
                      f"      {ns}::reset(state);"]
        if m.get("blob"):
            lines += [f"      static uint8_t blob[{ns}::kModelBlobSize];",
                      f"      std::FILE* bf = std::fopen(\"{os.path.join(gen, name + '.bin')}\", \"rb\");",
                      "      const std::size_t bn = bf ? std::fread(blob, 1, sizeof(blob), bf) : 0;",
                      "      if (bf) std::fclose(bf);",
                      f"      static {ns}::ModelParams params;",
                      f"      if ({ns}::bindWeights(blob, bn, params) != tinymind::WeightBlobStatus::Ok) return 1;"]
        lines.append(f"      for (int n = 0; n < {len(x)}; ++n)\n      {{ Trace trace;")
        if m["streaming"]:
            lines.append(f"        std::memset(arena, 0x5A, sizeof(arena));\n"
                         f"        {ns}::step(xs + n * {ns}::kModelInputSize, y, state, arena, trace);")
        elif m.get("blob"):
            lines.append(f"        {ns}::forward(params, xs + n * {ns}::kModelInputSize, y, arena, trace);")
        else:
            lines.append(f"        {ns}::forward(xs + n * {ns}::kModelInputSize, y, arena, trace);")
        lines += ["        traces[n] = trace.h;",
                  f"        for (std::size_t c = 0; c < {ns}::kModelOutputSize; ++c) std::printf(\"%d \", y[c]);",
                  "        std::printf(\"\\n\"); }",
                  f"      std::printf(\"{name}:trace\\n\");",
                  f"      for (int n = 0; n < {len(x)}; ++n) std::printf(\"%llu\\n\", (unsigned long long)traces[n]); }}"]
    lines.append("    return 0;\n}")
    src = os.path.join(gen, "main.cpp")
    with open(src, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    exe = os.path.join(gen, "main")
    # -Wno-maybe-uninitialized: g++ 15 at -O2 (CI's Ubuntu 26.04) reports the
    # int16 depthwise convolution's FastRequantizer64 (qdepthwiseconv2d.hpp)
    # as maybe used uninitialized; it is read only when initWindow returned
    # true, which set every field. g++ 13 is silent.
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-maybe-uninitialized",
                    "-o", exe, src, f"-I{gen}",
                    f"-I{TINYMIND}/cpp", f"-I{TINYMIND}/cpp/include", f"-I{TINYMIND}/include",
                    "-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=0",
                    "-DTINYMIND_ENABLE_STD=0"], check=True)
    return _parse(subprocess.run([exe], check=True, capture_output=True, text=True).stdout)


def _parse(text: str) -> dict:
    """Sections: a line with a name, then one line of integers per input."""
    out, name = {}, None
    for line in text.strip().split("\n"):
        if not all(c in "-0123456789 " for c in line):
            name = line.strip()
            out[name] = []
        else:
            out[name].append([int(v) for v in line.split()])
    return out


def main():
    bad = 0
    clamped = []
    with tempfile.TemporaryDirectory() as tmp:
        modules, cpp_models, ref, info = [], [], {}, {}
        for name, build in MODELS + STREAM_MODELS + SIXTEEN_MODELS:
            streaming = (name, build) in STREAM_MODELS
            sixteen = (name, build) in SIXTEEN_MODELS
            dtype = "i16" if sixteen else "i8"
            g, out, io = build()
            blob = g.build(out, **io)
            path = os.path.join(tmp, name + ".tflite")
            with open(path, "wb") as f:
                f.write(blob)
            layers = tt.parse_tflite_model(path)
            if sixteen:
                # Records of a 16x8 model, with the bias type its file holds.
                bias_type = np.int32 if name == "s16_bias32" else np.int64
                assert all(l.activation_bits == 16 for l in layers), name
                assert all(l.bias.dtype == bias_type for l in layers if l.bias is not None), name
            clamped += [f"{name}/{l.name}" for l in layers if l.act_min > -128 or l.act_max < 127]
            int_in = (layers[0].input_scale, layers[0].input_zp)
            int_out = (layers[-1].output_scale, layers[-1].output_zp)
            out_map = len(g.tensors[out].shape) == 4
            info[name] = [l.op_type for l in layers]
            xs = g.samples
            if streaming:
                # A recording of frames along the time axis; the whole-window
                # model sees each window of it that ends at a frame.
                shape = g.samples.shape[1:]
                axis = 0 if shape[0] > 1 else 1
                window = shape[axis]
                rng = np.random.default_rng(100 + len(name))
                frame_shape = tuple(1 if a == axis else d for a, d in enumerate(shape))
                frames = rng.integers(-128, 128, (STREAM_FRAMES,) + frame_shape).astype(np.int8)
                windows = np.array([np.concatenate(frames[t - window + 1:t + 1], axis=axis)
                                    for t in range(window - 1, STREAM_FRAMES)])
                rs = os.path.join(tmp, f"{name}_step.rs")
                tt.import_tflite_model(path, rs, f"{name}_step", streaming=True)
                modules.append(dict(name=f"{name}_step", path=rs, kind="step", xs=frames, shape=frame_shape,
                                    out_map=out_map))
                cpp_models.append(dict(name=f"{name}_step", path=path, xs=frames, streaming=True))
                info[f"{name}_step"] = info[name]
                xs = windows
                info[name + ":window"] = window
            if tflm_runtime is not None and name not in NO_TFLM:
                ref[name] = tflm(blob, xs, int_in, int_out, io.get("float_input", False),
                                 io.get("float_output", False), (-32768, 32767) if sixteen else (-128, 127))
            for kind in ("forward", "local") if name == "cnn" else ("forward",):
                key = name if kind == "forward" else f"{name}_local"
                rs = os.path.join(tmp, f"{key}.rs")
                tt.import_tflite_model(path, rs, key, arena=kind == "forward")
                modules.append(dict(name=key, path=rs, kind=kind, xs=xs, shape=xs.shape[1:], out_map=out_map,
                                    dtype=dtype))
                info[key] = info[name]
            cpp_models.append(dict(name=name, path=path, xs=xs, streaming=False, dtype=dtype))
            if not streaming and not sixteen:
                # Weight blobs: the module binds its trained values from the
                # blob our importer writes; tinymind (C++)'s importer, given
                # --weights-blob, binds its own; the two blobs must be the
                # same bytes, and the outputs the plain model's (and cnn's
                # palettized model in blob form too).
                for key, opts in ((f"{name}_blob", {}),) + (((f"{name}_palette_blob", dict(palette_bits=2)),)
                                                             if name == "cnn" else ()):
                    rs = os.path.join(tmp, f"{key}.rs")
                    blob = os.path.join(tmp, f"{key}.bin")
                    tt.import_tflite_model(path, rs, key, weights_blob=True, blob_path=blob, **opts)
                    modules.append(dict(name=key, path=rs, kind="blob", xs=xs, shape=xs.shape[1:], out_map=out_map,
                                        blob=blob))
                    info[key] = info[name]
                    cpp_models.append(dict(name=key, path=path, xs=xs, streaming=False, blob=blob,
                                           args=["--palette-bits", "2"] if opts else []))
                # Palettized weights (2-bit, so most channels are clustered;
                # per tensor for the mlp): against the C++ importer's model,
                # not TFLite Micro, whose codes those are not.
                key = f"{name}_palette"
                per_channel = name != "mlp"
                rs = os.path.join(tmp, f"{key}.rs")
                tt.import_tflite_model(path, rs, key, palette_bits=2, palette_per_channel=per_channel)
                modules.append(dict(name=key, path=rs, kind="palette", xs=xs, shape=xs.shape[1:], out_map=out_map))
                info[key] = info[name]
                cpp_models.append(dict(name=key, path=path, xs=xs, streaming=False,
                                       args=["--palette-bits", "2"] + ([] if per_channel else ["--palette-per-tensor"])))
        got = run_rust(modules, tmp)
        cpp = run_cpp(cpp_models, tmp)
        # A 16x8 softmax must take TFLite Micro's tables, as the C++ does: the
        # two tables differ in two reciprocal entries these models' rows do
        # not reach, so the outputs alone would not tell them apart.
        for name, _ in SIXTEEN_MODELS:
            hpp = open(os.path.join(tmp, "cpp", f"{name}_model.hpp")).read()
            rs = open(os.path.join(tmp, f"{name}.rs")).read()
            same = ("QSoftmaxInt16MicroTables" in hpp) == ("forward_micro(" in rs)
            bad += not same
            if "QSoftmaxInt16MicroTables" in hpp or not same:
                print(f"{name}: TFLite Micro's int16 softmax tables "
                      f"{'in both modules' if same else 'DIFFERENT from the C++ module'}")
        # TFLite Micro reads an int16 depthwise convolution's int32 bias as
        # int64, so the importer refuses such a model.
        g = tb.Graph(35, (1, 5, 5, 2), 0.0002, 0, sixteen=True, int32_bias=True)
        out = g.depthwise(g.input, 3)
        bad_model = os.path.join(tmp, "s16_dw_bias32.tflite")
        with open(bad_model, "wb") as f:
            f.write(g.build(out))
        try:
            tt.parse_tflite_model(bad_model)
            print("s16_dw_bias32: NOT refused (an int16 depthwise convolution with int32 biases)")
            bad += 1
        except ValueError as e:
            print(f"s16_dw_bias32: refused ({e})")
        for m in modules:
            if m["kind"] == "blob":
                ours = open(m["blob"], "rb").read()
                theirs = open(os.path.join(tmp, "cpp", m["name"] + ".bin"), "rb").read()
                same = ours == theirs
                bad += not same
                print(f"{m['name']}.bin: {len(ours)} bytes, {'IDENTICAL' if same else 'DIFFERENT'} to "
                      "tinymind (C++)'s importer's blob")
        for m in modules:
            key = m["name"]
            name = (key.removesuffix("_local").removesuffix("_step").removesuffix("_blob")
                    .removesuffix("_palette"))
            ops = info[key]
            cpp_key = key if m["kind"] != "local" else name
            ok = got[key] == cpp[cpp_key]
            notes = [f"{'IDENTICAL' if ok else 'DIFFERENT'} to tinymind (C++)'s importer"]
            if m["kind"] != "local":
                same = got[key + ":trace"] == cpp[cpp_key + ":trace"]
                ok = ok and same
                notes.append(f"every layer's output {'IDENTICAL' if same else 'DIFFERENT'}")
            if m["kind"] == "step":
                # From the window's last frame on, each streamed output is the
                # whole-window model's for the window ending at that frame.
                window = info[name + ":window"]
                same = got[key][window - 1:] == got[name]
                ok = ok and same
                notes.append(f"{'IDENTICAL' if same else 'DIFFERENT'} to forward() over each window")
            elif m["kind"] == "palette" or key.endswith("_palette_blob"):
                notes.append("palettized: not TFLite Micro's codes")
            elif name in NO_TFLM:
                notes.append("TFLite Micro has no kernel for it")
            elif name in ref:
                same = got[key] == ref[name]
                ok = ok and same
                notes.append(f"{'IDENTICAL' if same else 'DIFFERENT'} to TFLite Micro")
            else:
                notes.append("TFLite Micro not installed, not compared")
            bad += not ok
            values = [v for row in got[key] for v in row]
            print(f"{key}: {len(ops)} layers ({', '.join(ops)}), {len(values)} outputs, "
                  f"{len(set(values))} distinct values: {'; '.join(notes)}")
    if len(clamped) < 2:
        print(f"only {clamped} carry a fused-activation clamp narrower than int8's")
        bad += 1
    else:
        print(f"fused-activation clamps exercised in: {', '.join(clamped)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
