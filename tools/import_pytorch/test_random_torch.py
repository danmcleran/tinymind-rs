#!/usr/bin/env python3
"""The PyTorch importer on random small models, against PyTorch itself.

  python3 -I -B tools/import_pytorch/test_random_torch.py [--models N] [--seed S] [--keep DIR]   (needs torch, cargo)

Each model, from its seed alone, is a chain of dense, convolution, pooling, batch norm and
activation modules, or an LSTM and dense ones, with options drawn from those PyTorch has, also
ones the importer does not support. It must be refused with a plain message, or

  * from_torch's layers compute in float what the module computes, to within rounding. An option
    that is ignored shows here;
  * the Rust module that import_pytorch_model writes compiles without a warning, and its int8
    outputs stay near the module's float ones: --bound says how near.

A failure names the seed; --seed S --models 1 --keep DIR repeats that model and keeps its module.
"""

import argparse
import collections
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tinymind_import as ti  # noqa: E402

nn = torch.nn
SAMPLES = 40
PARTS = 4   # programs the modules are built as, at the same time


def random_model(seed: int):
    """(modules, from_torch's options, one input's shape in PyTorch's order, the modules' names)"""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    modules, log = [], []

    def up_to(n):
        return int(rng.integers(1, n + 1))

    def chance(p):
        return bool(rng.random() < p)

    def add(module, name):
        """Appends a module that this input allows and that leaves a small output."""
        nonlocal x
        try:
            with torch.no_grad():
                y = module.eval()(x)
        except (RuntimeError, ValueError, IndexError):
            return False
        if not isinstance(y, torch.Tensor) or min(y.shape) < 1 or y.numel() > 3000:
            return False
        x = y
        modules.append(module)
        log.append(name)
        return True

    def activation(last=False):
        kinds = [nn.ReLU, nn.ReLU, lambda: nn.ELU(float(rng.choice([0.5, 1, 2])))]
        if last:
            kinds += [nn.Tanh, nn.Sigmoid, lambda: nn.Softmax(-1)]
        module = kinds[int(rng.integers(len(kinds)))]()
        add(module, type(module).__name__.lower())

    def dense(n):
        add(nn.Linear(x.shape[-1], up_to(n), bias=chance(0.8)), "linear")

    options = {}
    if chance(0.2):
        features, hidden, steps = up_to(4), up_to(7), up_to(11)
        modules.append(nn.LSTM(features, hidden, bias=chance(0.8)))
        log.append("lstm")
        shape, x = (steps, features), torch.zeros(1, hidden)
        options = dict(sequence_length=steps, cell_bits=int(rng.choice([8, 16])))
    elif chance(0.3):
        shape = (up_to(19),)
        x = torch.zeros(1, *shape)
    else:
        shape = (up_to(3), int(rng.integers(5, 12)), int(rng.integers(5, 12)))
        x = torch.zeros(1, *shape)
        options = dict(input_shape=shape)
    while x.dim() == 4:
        kind = str(rng.choice(["conv", "conv", "depthwise", "same", "max", "average", "global", "flatten"]))
        before = len(modules)
        channels, kernel, stride = x.shape[1], (up_to(3), up_to(3)), (up_to(2), up_to(2))
        odd = chance(0.04)   # an option that the importer has to refuse, or to get right
        if kind in ("conv", "depthwise", "same"):
            out = channels if kind == "depthwise" else up_to(5)
            more = dict(stride=stride, padding=(up_to(2) - 1, up_to(3) - 1)) if kind != "same" else dict(padding="same")
            if odd:
                more |= [dict(dilation=2), dict(padding_mode="reflect")][up_to(2) - 1]
            if add(nn.Conv2d(channels, out, kernel, groups=channels if kind == "depthwise" else 1, bias=chance(0.7),
                             **more), kind):
                if chance(0.4):
                    norm = nn.BatchNorm2d(out, affine=chance(0.8))
                    norm.running_mean.normal_()
                    norm.running_var.uniform_(0.3, 2)
                    add(norm, "batchnorm")
                if chance(0.7):
                    activation()
        elif not modules:
            continue
        elif kind == "max":
            more = [dict(padding=1), dict(dilation=2), dict(ceil_mode=True)][up_to(3) - 1] if odd else {}
            add(nn.MaxPool2d(kernel, stride, **more), kind)
        elif kind == "average":
            more = [dict(padding=1), dict(divisor_override=up_to(9)), dict(ceil_mode=True)][up_to(3) - 1] if odd else {}
            add(nn.AvgPool2d(kernel, stride, **more), kind)
        elif kind == "global":
            add(nn.AdaptiveAvgPool2d((1, None) if odd else 1), kind)
            add(nn.Flatten(), "flatten")
        else:
            add(nn.Flatten(2) if odd else nn.Flatten(), kind)
        # After a pool or a Flatten too: nothing before it there can take a ReLU over.
        if len(modules) > before and log[-1] in ("max", "average", "flatten") and chance(0.4):
            activation()
    for _ in range(up_to(3)):
        if chance(0.1):
            add(nn.Dropout(0.3) if chance(0.5) else nn.Identity(), "idle")
        dense(9)
        if chance(0.6):
            activation(last=True)
    return modules, options, shape, log


def run_torch(modules, options, x):
    """The modules' output for a batch of inputs, maps in the importer's order (NHWC)."""
    with torch.no_grad():
        if "sequence_length" in options:
            x = modules[0](x.transpose(0, 1))[0][-1]
            modules = modules[1:]
        for module in modules:
            x = module(x)
    return (x.permute(0, 2, 3, 1) if x.dim() == 4 else x).reshape(len(x), -1).numpy()


def grid(text: str, name: str) -> float:
    """The value of a generated constant, which can be another constant's name."""
    value = re.search(rf"pub const {name}: \w+ = ([^;]+);", text).group(1)
    return grid(text, value) if re.match(r"[A-Z]", value) else float(value)


def rust_program(models: list) -> str:
    out, calls = ["#![deny(warnings)]", "#![allow(dead_code)]",
                  "trait Fill { fn fill(&mut self, b: &mut dyn Iterator<Item = u8>); }",
                  "impl Fill for i8 { fn fill(&mut self, b: &mut dyn Iterator<Item = u8>) { *self = b.next().unwrap() as i8; } }",
                  "impl<T: Fill, const N: usize> Fill for [T; N] {",
                  "    fn fill(&mut self, b: &mut dyn Iterator<Item = u8>) { for v in self { v.fill(b); } }", "}"], []
    for m in models:
        zero = "0i8"
        for d in reversed(m["shape"]):
            zero = f"[{zero}; {d}]"
        out += [f"#[path = {json.dumps(m['module'])}]", f"mod {m['name']};", f"fn run_{m['name']}() {{",
                f"    println!(\"{m['name']}\"); let mut x = {zero};",
                f"    let mut b = std::fs::read({json.dumps(m['inputs'])}).unwrap().into_iter();",
                f"    for _ in 0..{SAMPLES} {{ x.fill(&mut b); println!(\"{{:?}}\", {m['name']}::forward(&x)); }}", "}"]
        calls.append(f"run_{m['name']}();")
    return "\n".join(out + ["fn main() {"] + calls + ["}"]) + "\n"


def run_rust(models: list, tmp: str) -> dict:
    proj = os.path.join(tmp, "project")
    os.makedirs(os.path.join(proj, "src", "bin"), exist_ok=True)
    with open(os.path.join(proj, "Cargo.toml"), "w") as f:
        f.write(f'[package]\nname = "random-torch"\nversion = "0.0.0"\nedition = "2024"\n\n'
                f'[dependencies]\ntinymind = {{ path = {json.dumps(ROOT)} }}\n\n[workspace]\n')
    for part in range(PARTS):
        with open(os.path.join(proj, "src", "bin", f"torch{part}.rs"), "w") as f:
            f.write(rust_program(models[part::PARTS]))
    target = os.environ.get("CARGO_TARGET_DIR", os.path.join(ROOT, "target", "random-models"))
    build = subprocess.run(["cargo", "build", "--quiet", "--offline"], cwd=proj,
                           env=dict(os.environ, CARGO_TARGET_DIR=target), capture_output=True, text=True)
    if build.returncode:
        errors = [e for e in build.stderr.split("\n\n") if e.startswith("error")]
        sys.exit("a generated module does not compile, or not without a warning:\n" + "\n\n".join(errors)[:6000])
    out = {}
    for part in range(PARTS):
        run = subprocess.run([os.path.join(target, "debug", f"torch{part}")], capture_output=True, text=True)
        if run.returncode:
            sys.exit(f"a generated module stopped:\n{run.stderr[-3000:]}")
        for line in run.stdout.splitlines():
            if line.startswith("["):
                rows.append(np.array(json.loads(line)).ravel())
            else:
                rows = out.setdefault(line, [])
    return out


def check(args, tmp: str) -> int:
    models, bad, refused = [], 0, collections.Counter()
    for seed in range(args.seed, args.seed + args.models):
        modules, options, shape, log = random_model(seed)
        x = torch.tensor(np.random.default_rng(seed + 10 ** 9).normal(size=(SAMPLES, *shape)).astype(np.float32))
        inputs = [v.permute(1, 2, 0).numpy() if v.dim() == 3 else v.numpy() for v in x]
        what = f"seed {seed} ({' '.join(log)})"
        m = dict(name=f"t{seed}", module=os.path.join(tmp, f"t{seed}.rs"), inputs=os.path.join(tmp, f"t{seed}.bin"),
                 shape=inputs[0].shape, what=what)
        try:
            layers = ti.from_torch(modules, **options)
            m["float"] = run_torch(modules, options, x)
            ours = np.stack([np.ravel(ti.run_float(ti.fuse_layers(layers), v)) for v in inputs])
            if ours.shape != m["float"].shape or np.abs(ours - m["float"]).max() > 1e-4 * max(1, np.abs(ours).max()):
                bad += 1
                print(f"{what}: from_torch's layers do not compute what the module computes")
                continue
            more = dict(input_shape=inputs[0].shape) if len(shape) == 3 else {}
            with contextlib.redirect_stdout(io.StringIO()):
                ti.import_pytorch_model(layers, "input", ti.MinMaxObserver(), inputs, m["module"], m["name"], **more)
        except (NotImplementedError, ValueError) as error:
            refused[re.sub(r"\b[a-z]+\d+\b", "a layer", str(error)).split(";")[0][:90]] += 1
            continue
        text = open(m["module"]).read()
        stored = np.round(np.stack(inputs) / grid(text, "INPUT_SCALE")) + grid(text, "INPUT_ZERO_POINT")
        np.clip(stored, -128, 127).astype(np.int8).tofile(m["inputs"])
        m["out"] = grid(text, "OUTPUT_SCALE"), grid(text, "OUTPUT_ZERO_POINT")
        models.append(m)
    outputs = run_rust(models, tmp)
    errors = []
    for m in models:
        scale, zero = m["out"]
        # The mean error of an output, as a part of what its grid covers of the outputs and 0, at least 32 steps.
        span = max(float(m["float"].max(initial=0) - m["float"].min(initial=0)), 32 * scale)
        errors.append(float(np.abs((np.stack(outputs[m["name"]]) - zero) * scale - m["float"]).mean()) / span)
        if errors[-1] > args.bound:
            bad += 1
            print(f"{m['what']}: the int8 outputs are {100 * errors[-1]:.1f}% of their range from the float ones")
    for reason, n in refused.most_common():
        print(f"  refused {n}: {reason}")
    worst = max(errors, default=0)
    print(f"{args.models} random models: {len(models)} compared with PyTorch ({torch.__version__}), {bad} wrong; mean "
          f"distance of the int8 outputs {100 * np.median(errors):.2f}% of their range (the median model), "
          f"{100 * worst:.1f}% (the worst)")
    if args.models >= 100 and len(models) < 0.7 * args.models:
        print("too few models were compared")
        bad += 1
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", type=int, default=300, help="random models (default: 300)")
    ap.add_argument("--seed", type=int, default=0, help="the first model's seed (default: 0)")
    ap.add_argument("--bound", type=float, default=0.1,
                    help="the largest mean error of a model's int8 outputs, as a part of their range (default: 0.1)")
    ap.add_argument("--keep", help="write the modules and programs here, and keep them")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="Using padding='same'")
    with tempfile.TemporaryDirectory() as made:
        tmp = os.path.abspath(args.keep) if args.keep else made
        os.makedirs(tmp, exist_ok=True)
        return check(args, tmp)


if __name__ == "__main__":
    sys.exit(main())
