#!/usr/bin/env python3
"""The TFLite importer's streaming, trainable and adaptive modules for random small models, against
tinymind (C++)'s importer.

  python3 -I -B tools/import_tflite/test_random_forms.py [--models N] [--seed S] [--only FORM] [--keep DIR]
                                                                   (needs numpy, tflite, flatbuffers, cargo, g++)

test_random_models.py covers the forms that run a whole input with constant weights. Here each
model, from its seed alone, goes through both importers with one of

  * streaming=True: reset(), then one step() per frame for three windows, each output compared;
  * trainable=: random layers, each with its biases, all its weights or some channels, in one of four
    value types; four steps of forward(), deltas and backward(), comparing the output, the deltas and
    every trained value;
  * adapt=: random convolutions; calibrate() on twelve inputs, then forward_adapted() on inputs that
    drift, with and without `observe`, and after reset_adaptation().

It fails when only one of the importers takes a model, this one ends in anything but a ValueError, a
module does not compile or gives a warning, a value differs from tinymind (C++)'s, a field of
`Trainable` is not named as there, or too few models were compared. A failure names the seed;
--seed S --models 1 --keep DIR repeats that model and keeps its files.
"""

import argparse
import collections
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "import_onnx")]
import test_random_models as whole  # noqa: E402

FORMS = ("streaming", "trainable", "adaptive")
VALUE_TYPES = ("float", "double", "q12.20", "q16.16")
PARTS = 4   # programs each side is built as, at the same time
# plan_deltas, which both importers share, can give two live ranges the same place: about one trainable
# model in 800. The importer here notices. Remove this with the port of tinymind's fix.
PLANNER_FAULT = re.compile(r"AssertionError: deltas of \w+ and \w+ overlap")


def random_model(seed: int, streaming: bool):
    """(the model's bytes, its operators, the generator that made it). A streaming model's maps have
    their rows in time, or their columns with a height of 1, and nothing pads that axis."""
    import tflite_build as tb

    rng = np.random.default_rng(seed)

    def up_to(n):
        return int(rng.integers(1, n + 1))

    def chance(p):
        return bool(rng.random() < p)

    rows = chance(0.5)   # streaming: time is the height
    if streaming:
        frames, width, channels = int(rng.integers(6, 16)), 1 if chance(0.6) else up_to(5), up_to(4)
        shape = [1, frames, width, channels] if rows else [1, 1, frames, channels]
    else:
        shape = [1, int(rng.integers(4, 9)), int(rng.integers(4, 9)), up_to(3)]
    if not streaming and chance(0.15):
        shape = [1, int(rng.integers(4, 12))]
    g = tb.Graph(seed, shape, 1 / 32, int(rng.integers(-9, 9)), samples=4)
    values, log = [g.input], []

    def dims(t):
        return g.tensors[t].shape

    def window(x):
        """A kernel's height and width, and its padding and stride."""
        h, w = dims(x)[1:3]
        if not streaming:
            return up_to(min(3, h)), up_to(min(3, w)), dict(padding=str(rng.choice(["same", "valid"])),
                                                            stride=1 + chance(0.25))
        return up_to(min(3, h)), up_to(min(3, w)), dict(padding="valid")

    def act():
        return str(rng.choice(["none", "relu", "relu6"]))

    def conv(x):
        k, kw, options = window(x)
        return g.conv(x, up_to(5), k, kw=kw, act=act(), **options)

    def depthwise(x):
        k, kw, options = window(x)
        return g.depthwise(x, k, kw=kw, act=act(), per_channel=chance(0.6),
                           multiplier=1 + (not streaming and dims(x)[3] > 1 and chance(0.1)), **options)

    def pool(x):
        k, kw, _ = window(x)
        return (g.max_pool if chance(0.5) else g.avg_pool)(x, k, kw=kw, stride=1 if streaming else up_to(2))

    def pair(x, op):
        same = [t for t in values if dims(t) == dims(x)]
        operands = [x, same[int(rng.integers(len(same)))]]
        return op(*(operands if chance(0.5) else operands[::-1]))

    def channels_of(x):
        return g.constant(rng.uniform(-1, 1, (dims(x)[-1],)))

    maps = {"conv": conv, "conv2": conv, "conv3": conv, "depthwise": depthwise, "depthwise2": depthwise, "pool": pool,
            "prelu": lambda x: g.prelu(x, (1, 1, dims(x)[3]))}
    if chance(0.8):   # backward() does not pass deltas through these, and a PRELU seldom streams
        del maps["prelu"]
    both = {"add": lambda x: pair(x, g.add), "relu": g.relu}
    if streaming or chance(0.15):
        both["leaky"] = lambda x: g.leaky_relu(x, 0.2)
    if streaming:
        both |= {"tanh": g.tanh, "constant": lambda x: g.add(x, channels_of(x)),
                 "constant2": lambda x: g.mul(x, channels_of(x))}
        if chance(0.2):   # over several frames these do not stream
            both |= {"sub": lambda x: pair(x, g.sub), "mul": lambda x: pair(x, g.mul)}
    vectors = {"dense": lambda x: g.dense(x, int(rng.integers(2, 9)), act=act(), per_channel=chance(0.5),
                                          bias=chance(0.9))}
    for step in range(int(rng.integers(1, 7))):
        x = values[-1] if rng.random() < 0.75 else values[int(rng.integers(len(values)))]
        ops = both | (maps if len(dims(x)) == 4 else vectors)
        # Training and adapting need a layer with weights, mostly near the start.
        first = [k for k in ops if k.startswith(("conv", "depthwise", "dense"))]
        kind = str(rng.choice(sorted(first if step == 0 and chance(0.9 if streaming else 0.7) else ops)))
        y = ops[kind](x)
        if min(dims(y)) > 0 and np.prod(dims(y)) <= 1500:
            values.append(y)
            log.append(kind.rstrip("23"))
    out = values[-1]
    if len(dims(out)) == 4 and chance(0.3):
        out = g.mean(out, keep_dims=chance(0.5))
        log.append("mean")
    if chance(0.8) or out == g.input:
        n = int(np.prod(dims(out)))
        out = g.dense(out if len(dims(out)) == 2 else g.reshape(out, [1, n]), int(rng.integers(2, 6)), gain=0.1,
                      per_channel=chance(0.5))
        log.append("dense")
        if chance(0.5):
            out = g.softmax(out)
            log.append("softmax")
    whole._prune(g, out)
    return g.build(out), log, rng


def form_options(form: str, path: str, rng):
    """The importers' options for this form, or None when the model has no layer for it."""
    import tinymind_import_tflite as importer

    if form == "streaming":
        return dict(streaming=True)
    layers, error = whole.quietly(importer.parse_tflite_model, path)
    if error:
        return None
    if form == "adaptive":
        names = [layer.name for layer in layers if layer.op_type in ("Conv", "DepthwiseConv") and rng.random() < 0.7]
        return dict(adapt=names, adapt_pixel_step=int(rng.integers(1, 5))) if names else None
    spec = {}
    for layer in layers:
        if layer.op_type in ("Conv", "DepthwiseConv", "Dense") and rng.random() < 0.6:
            channels = sorted({int(v) for v in rng.integers(0, len(layer.bias) if layer.bias is not None else 1, 2)})
            spec[layer.name] = ["bias", "weights", channels][int(rng.integers(3))]
    return dict(trainable=spec, train_value_type=str(rng.choice(VALUE_TYPES))) if spec else None


# Both sides' programs print `name`, then a line `[step] hash...` per step.

RUST_START = """
use tinymind::QValueRoundUp;
fn next(s: &mut u32) -> i32 { *s = s.wrapping_mul(1664525).wrapping_add(1013904223); (*s >> 24) as i32 }
trait Flat { fn flat(&self, h: &mut u64); fn fill(&mut self, f: &mut dyn FnMut() -> i8); }
impl Flat for i8 {
    fn flat(&self, h: &mut u64) { add(h, i64::from(*self)) }
    fn fill(&mut self, f: &mut dyn FnMut() -> i8) { *self = f(); }
}
impl Flat for i32 {
    fn flat(&self, h: &mut u64) { add(h, i64::from(*self)) }
    fn fill(&mut self, _: &mut dyn FnMut() -> i8) {}
}
impl<T: Flat, const N: usize> Flat for [T; N] {
    fn flat(&self, h: &mut u64) { for v in self { v.flat(h); } }
    fn fill(&mut self, f: &mut dyn FnMut() -> i8) { for v in self { v.fill(f); } }
}
fn add(h: &mut u64, v: i64) { for b in v.to_le_bytes() { *h = (*h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3); } }
fn hash(v: &impl Flat) -> u64 { let mut h = 0xcbf2_9ce4_8422_2325; v.flat(&mut h); h }
trait Real: Copy { fn of(n: i32, bits: u32) -> Self; fn bits(self) -> i64; }
impl Real for f32 { fn of(n: i32, b: u32) -> Self { n as f32 / (1 << b) as f32 } fn bits(self) -> i64 { self.to_bits().into() } }
impl Real for f64 { fn of(n: i32, b: u32) -> Self { f64::from(n) / f64::from(1 << b) } fn bits(self) -> i64 { self.to_bits() as i64 } }
impl<const F: u32> Real for QValueRoundUp<i32, F> {
    fn of(n: i32, b: u32) -> Self { Self::from_raw(n << (F - b)) }
    fn bits(self) -> i64 { self.raw().into() }
}
fn reals<V: Real>(d: &[V]) -> u64 { let mut h = 0xcbf2_9ce4_8422_2325; for v in d { add(&mut h, v.bits()); } h }
"""

CPP_START = """
#include <cstdint>
#include <cstdio>
#include <cstring>
static int32_t next(uint32_t& s) { s = s * 1664525u + 1013904223u; return static_cast<int32_t>(s >> 24); }
static void add(uint64_t& h, int64_t v)
{ for (int i = 0; i < 8; ++i) { h ^= static_cast<uint64_t>(v >> (8 * i)) & 255u; h *= 0x100000001b3ull; } }
template<typename T> static unsigned long long hash(const T* p, size_t n)
{ uint64_t h = 0xcbf29ce484222325ull; for (size_t i = 0; i < n; ++i) add(h, p[i]); return h; }
static int64_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
static int64_t bits(double v) { int64_t u; std::memcpy(&u, &v, 8); return u; }
template<typename Q> static int64_t bits(const Q& v) { return v.getValue(); }
template<typename V> struct Real
{ static V of(int32_t n, unsigned b) { return V(static_cast<typename V::FullWidthFieldType>(n * (1 << (V::NumberOfFractionalBits - b)))); } };
template<> struct Real<float> { static float of(int32_t n, unsigned b) { return static_cast<float>(n) / static_cast<float>(1 << b); } };
template<> struct Real<double> { static double of(int32_t n, unsigned b) { return static_cast<double>(n) / (1 << b); } };
template<typename V> static unsigned long long reals(const V* p, size_t n)
{ uint64_t h = 0xcbf29ce484222325ull; for (size_t i = 0; i < n; ++i) add(h, bits(p[i])); return h; }
"""


def trained_fields(m: dict, tmp: str) -> list:
    """The fields of Trainable, which both modules have to name alike but for upper case."""
    rust = re.findall(r"^    pub (\w+_(?:biases|weights)): ", open(m["module"]).read(), re.M)
    header = open(os.path.join(tmp, "cpp", m["name"] + ".hpp")).read()
    header = header[header.index("struct ModelTrainable"):]
    return rust, re.findall(r"^ +int\w+ (\w+_(?:biases|weights))\[", header[:header.index("};")], re.M)


def rust_program(models: list) -> str:
    out, calls = ["#![deny(warnings)]", "#![allow(dead_code)]", RUST_START], []
    for m in models:
        n = m["name"]
        frame = "Frame" if m["form"] == "streaming" else "Input"
        kind = re.search(rf"^pub type {frame} = (.*?);$", open(m["module"]).read(), re.M).group(1)
        zero = re.sub(r"\bi8\b", "0i8", kind).replace("FRAME_SIZE", f"{n}::FRAME_SIZE")
        fill = f"let mut x: {n}::{frame} = {zero}; x.fill(&mut || (next(&mut s) - 128) as i8);"
        out += [f"#[path = {json.dumps(m['module'])}]", f"mod {n};", f"fn run_{n}() {{",
                f"    println!(\"{n}\"); let mut s = 1u32; let mut arena: {n}::Arena = [0x5A; {n}::ARENA_BYTES];"]
        if m["form"] == "streaming":
            out += [f"    let mut state: {n}::State = [0x33; _]; {n}::reset(&mut state);",
                    f"    for t in 0..3 * {n}::WINDOW_FRAMES {{ {fill}",
                    f"        println!(\"[{{t}}] {{:x}}\", hash(&{n}::step(&x, &mut state, &mut arena))); }}"]
        elif m["form"] == "trainable":
            deltas = (f"{n}::cross_entropy_deltas(&y, t % {n}::LOGIT_SIZE, &mut d);" if m["softmax"] else
                      f"for v in &mut d[..{n}::LOGIT_SIZE] {{ *v = Real::of(next(&mut s) - 128, 9); }}")
            values = " ".join(f"p.{f}.flat(&mut h);" for f in trained_fields(m, m["tmp"])[0])
            out += [f"    let mut p = {n}::Trainable::new();",
                    f"    let mut d = [<{n}::TrainValue as Real>::of(0, 0); {n}::DELTA_SIZE];",
                    f"    for t in 0..4usize {{ {fill} let y = {n}::forward(&p, &x, &mut arena); {deltas}",
                    f"        {n}::backward(&mut p, &x, &y, &mut arena, &mut d, Real::of(1, 7));",
                    f"        let mut h = 0xcbf2_9ce4_8422_2325; {values}",
                    "        println!(\"[{t}] {:x} {:x} {h:x}\", hash(&y), reals(&d)); }"]
        else:
            out += [f"    let mut c = {n}::Calibration::new(); {n}::reset_calibration(&mut c);",
                    f"    for t in 0..12 {{ {fill} let y = {n}::calibrate(&mut c, &x, &mut arena);",
                    f"        assert!(y == {n}::forward(&x, &mut arena)); println!(\"[{{t}}] {{:x}}\", hash(&y)); }}",
                    f"    let targets = {n}::calibration_targets(&c); let mut a = {n}::init_adaptation(&targets, 2);",
                    f"    for t in 12..40 {{ {fill.replace('(next(&mut s) - 128) as i8', '((next(&mut s) - 128) / 2 + 20) as i8')}",
                    f"        if t == 34 {{ {n}::reset_adaptation(&mut a); }}",
                    f"        let y = {n}::forward_adapted(&mut a, &x, &mut arena, t % 3 != 0 && t < 34);",
                    f"        assert!(t < 34 || y == {n}::forward(&x, &mut arena));",
                    "        println!(\"[{t}] {:x}\", hash(&y)); }"]
        out.append("}")
        calls.append(f"run_{n}();")
    return "\n".join(out + ["fn main() {"] + calls + ["}"]) + "\n"


def cpp_program(models: list) -> str:
    out = [CPP_START] + [f'#include "{m["name"]}.hpp"' for m in models]
    calls = []
    for m in models:
        n = m["name"]
        fill = "for (auto& v : x) v = static_cast<int8_t>(next(s) - 128);"
        size = "kModelFrameSize" if m["form"] == "streaming" else "kModelInputSize"
        if m["form"] == "streaming" and size not in open(os.path.join(m["tmp"], "cpp", n + ".hpp")).read():
            size = "kModelInputSize"
        out += [f"static void run_{n}()", "{", f"    namespace m = {n}; std::printf(\"{n}\\n\"); uint32_t s = 1;",
                "    alignas(8) static int8_t arena[m::kModelArenaSize]; std::memset(arena, 0x5A, sizeof(arena));",
                f"    static int8_t x[m::{size}], y[m::kModelOutputSize]; const size_t n = sizeof(y);"]
        if m["form"] == "streaming":
            out += ["    alignas(8) static int8_t state[m::kModelStateSize]; m::reset(state);",
                    f"    for (size_t t = 0; t < 3 * m::kModelWindowFrames; ++t) {{ {fill} m::step(x, y, state, arena);",
                    "        std::printf(\"[%zu] %llx\\n\", t, hash(y, n)); }"]
        elif m["form"] == "trainable":
            deltas = ("m::crossEntropyDeltas(y, t % m::kModelLogitSize, d);" if m["softmax"] else
                      "for (size_t i = 0; i < m::kModelLogitSize; ++i) d[i] = Real<V>::of(next(s) - 128, 9);")
            values = " ".join(f"for (auto v : p.{f}) add(h, v);" for f in trained_fields(m, m["tmp"])[1])
            out += ["    typedef m::ModelTrainValue V; static m::ModelTrainable p; m::initTrainable(p);",
                    "    static V d[m::kModelDeltaSize]; for (auto& v : d) v = Real<V>::of(0, 0);",
                    f"    for (size_t t = 0; t < 4; ++t) {{ {fill} m::forward(p, x, y, arena); {deltas}",
                    "        m::backward(p, x, y, arena, d, Real<V>::of(1, 7));",
                    f"        uint64_t h = 0xcbf29ce484222325ull; {values}",
                    "        std::printf(\"[%zu] %llx %llx %llx\\n\", t, hash(y, n), reals(d, m::kModelDeltaSize), "
                    "static_cast<unsigned long long>(h)); }"]
        else:
            drift = fill.replace("next(s) - 128", "(next(s) - 128) / 2 + 20")
            out += ["    static m::ModelCalibration c; m::resetCalibration(c);",
                    f"    for (size_t t = 0; t < 12; ++t) {{ {fill} m::calibrate(c, x, y, arena);",
                    "        std::printf(\"[%zu] %llx\\n\", t, hash(y, n)); }",
                    "    static m::ModelAdaptationTargets targets; m::calibrationTargets(c, targets);",
                    "    static m::ModelAdaptation a; m::initAdaptation(a, targets, 2);",
                    f"    for (size_t t = 12; t < 40; ++t) {{ {drift} if (t == 34) m::resetAdaptation(a);",
                    "        m::forwardAdapted(a, x, y, arena, t % 3 != 0 && t < 34);",
                    "        std::printf(\"[%zu] %llx\\n\", t, hash(y, n)); }"]
        out.append("}")
        calls.append(f"    run_{n}();")
    return "\n".join(out + ["int main()", "{"] + calls + ["    return 0;", "}"]) + "\n"


def run_rust(models: list, tmp: str) -> dict:
    proj = os.path.join(tmp, "rust_project")
    os.makedirs(os.path.join(proj, "src", "bin"), exist_ok=True)
    with open(os.path.join(proj, "Cargo.toml"), "w") as f:
        f.write(f'[package]\nname = "random-forms"\nversion = "0.0.0"\nedition = "2024"\n\n'
                f'[dependencies]\ntinymind = {{ path = {json.dumps(whole.ROOT)} }}\n\n[workspace]\n')
    for part in range(PARTS):
        with open(os.path.join(proj, "src", "bin", f"form{part}.rs"), "w") as f:
            f.write(rust_program(models[part::PARTS]))
    target = os.environ.get("CARGO_TARGET_DIR", os.path.join(whole.ROOT, "target", "random-models"))
    build = subprocess.run(["cargo", "build", "--quiet", "--offline"], cwd=proj,
                           env=dict(os.environ, CARGO_TARGET_DIR=target), capture_output=True, text=True)
    if build.returncode:
        errors = [e for e in build.stderr.split("\n\n") if e.startswith("error")]
        sys.exit("a generated module does not compile, or not without a warning:\n" + "\n\n".join(errors)[:6000])
    return whole.collect([os.path.join(target, "debug", f"form{part}") for part in range(PARTS)])


def run_cpp(models: list, tmp: str) -> dict:
    gen = os.path.join(tmp, "cpp")

    def build(part):
        source, program = os.path.join(gen, f"form{part}.cpp"), os.path.join(gen, f"form{part}")
        with open(source, "w") as f:
            f.write(cpp_program(models[part::PARTS]))
        subprocess.run(["g++", "-O1", "-std=c++17", "-o", program, source, f"-I{gen}", f"-I{whole.TINYMIND}/cpp",
                        f"-I{whole.TINYMIND}/cpp/include", f"-I{whole.TINYMIND}/include",
                        "-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=1", "-DTINYMIND_ENABLE_STD=1",
                        f"{whole.TINYMIND}/cpp/lookupTables.cpp"], check=True)
        return program

    with concurrent.futures.ThreadPoolExecutor(PARTS) as pool:
        return whole.collect(list(pool.map(build, range(PARTS))))


def check(args, tmp: str) -> int:
    import tinymind_import_tflite as importer

    models, bad, counts = [], 0, collections.Counter()
    for seed in range(args.seed, args.seed + args.models):
        form = args.only or FORMS[seed % len(FORMS)]
        data, log, rng = random_model(seed, form == "streaming")
        name = f"f{seed}"
        path = os.path.join(tmp, "models", name + ".tflite")
        with open(path, "wb") as f:
            f.write(data)
        options = form_options(form, path, rng)
        if options is None:
            counts["without a layer for the form"] += 1
            continue
        m = dict(name=name, kind="tflite", form=form, options=options, path=path, ops=log, tmp=tmp,
                 module=os.path.join(tmp, "rust", name + ".rs"), softmax=log[-1] == "softmax")
        _, m["error"] = whole.quietly(importer.import_tflite_model, path, m["module"], name, **options)
        models.append(m)

    def what(m):
        return f"seed {m['name'][1:]} ({m['form']}: {' '.join(m['ops'])}; {m['options']})"

    compared = []
    for m, theirs in zip(models, whole.cpp_import(models, tmp)):
        ours = m["error"]
        if PLANNER_FAULT.match(ours or ""):
            counts["with overlapping deltas"] += 1
        elif ours is not None and not ours.startswith("ValueError: "):
            bad += 1
            print(f"{what(m)}: the importer FAILED: {ours}")
        elif ours is None and any(k in (theirs or "") for k in whole.KNOWN_CPP_REFUSALS):
            counts["taken here only"] += 1
        elif (ours is None) != (theirs is None):
            bad += 1
            print(f"{what(m)}: only one importer takes it: ours {ours}, tinymind (C++)'s {theirs}")
        elif ours is None:
            compared.append(m)
        else:
            counts["refused by both"] += 1
    for m in compared:
        if m["form"] == "trainable":
            ours, theirs = trained_fields(m, tmp)
            if ours != [f.lower() for f in theirs]:
                bad += 1
                print(f"{what(m)}: the fields {ours} are not tinymind (C++)'s {theirs}")
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        rust, cpp = (run.result() for run in (pool.submit(run_rust, compared, tmp), pool.submit(run_cpp, compared, tmp)))
    for m in compared:
        ours, theirs = rust.get(m["name"], []), cpp.get(m["name"], [])
        if not ours or ours != theirs:
            bad += 1
            first = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
            print(f"{what(m)}: DIFFERS from tinymind (C++)'s in line {first}: {ours[first:first + 1]} {theirs[first:first + 1]}")
    forms = collections.Counter(m["form"] for m in compared)
    print(f"{args.models} random models: {len(compared)} compared with tinymind (C++)'s ("
          + ", ".join(f"{n} {f}" for f, n in sorted(forms.items())) + f"), {bad} wrong; "
          + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
    if args.models >= 100 and (len(compared) < 0.5 * args.models
                               or min(forms[f] for f in ([args.only] if args.only else FORMS)) < 0.12 * args.models):
        print("too few models were compared")
        bad += 1
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", type=int, default=150, help="random models (default: 150)")
    ap.add_argument("--seed", type=int, default=0, help="the first model's seed (default: 0)")
    ap.add_argument("--only", choices=FORMS, help="one form (default: each for every third model)")
    ap.add_argument("--keep", help="write the models, modules and programs here, and keep them")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as made:
        tmp = os.path.abspath(args.keep) if args.keep else made
        for d in ("cpp", "rust", "models"):
            os.makedirs(os.path.join(tmp, d), exist_ok=True)
        return check(args, tmp)


if __name__ == "__main__":
    sys.exit(main())
