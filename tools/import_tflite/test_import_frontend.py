#!/usr/bin/env python3
"""The audio front end importer (tinymind_import_frontend.py) and
tinymind::int8::microfrontend: an audio preprocessor model of TFLite Micro's
signal library, imported into a Rust module, must give the features of
tinymind (C++)'s importer and QMicroFrontend and, with tflite-micro
installed, TFLite Micro's, bit for bit, on every frame of a stream, the noise
estimate carried from frame to frame and cleared by reset().

  python3 -I -B tools/import_tflite/test_import_frontend.py   (needs numpy, flatbuffers, cargo, g++ and
                                                              the TFLite schema from ai-edge-litert or
                                                              tflite-micro; tflite-micro optional)

The models are built with tinymind (C++)'s test helpers (copied below
unchanged, the TFLite schema read from ai-edge-litert or tflite-micro instead
of TensorFlow): micro_speech's parameters (a 480-sample window, a 512-point
FFT of radix-4 stages only, 40 channels, int8 output); a 256-point FFT, whose
128-point complex FFT ends in a radix-2 stage, with int16 output and the
noise estimate clamped; 64- and 1024-point FFTs with random gain tables and
windows above 1.0; channels reading the zeroed bins outside the energy range;
and micro_speech's own audio_preprocessor_int8.tflite (from the tinymind (C++)
checkout at $TINYMIND_DIR, default ../tinymind) on its four bundled
recordings. For each, the Rust module is built with cargo against this
repository's crate, tinymind (C++)'s importer (run from its checkout, read
only) writes frontend.hpp, built with g++ and tinymind (C++)'s test driver,
and both run the same stream of frames and resets. Then the refusals.
"""

import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import tinymind_import_frontend as tf_frontend  # noqa: E402

import flatbuffers  # noqa: E402
from flatbuffers import flexbuffers  # noqa: E402

try:
    from ai_edge_litert import schema_py_generated as schema
except ImportError:
    from tflite_micro.tensorflow.lite.micro.python import schema_py_generated as schema

try:
    from tflite_micro.python.tflite_micro import runtime as tflm_runtime
except ImportError:
    tflm_runtime = None

TINYMIND = os.environ.get("TINYMIND_DIR", os.path.join(os.path.dirname(ROOT), "tinymind"))
EXAMPLE = os.path.join(TINYMIND, "examples", "tflite_micro_speech_int8")
UINT32, UINT64 = 15, 12

# tinymind (C++)'s test driver (apps/import_tflite/test_import_frontend.py),
# unchanged: 'R' resets, 'F' and a frame of int16 samples gives one row.
CPP_DRIVER = r"""
#include <cstdio>
#include <cstdint>
#include "frontend.hpp"
using namespace fe_test;
int main()
{
    static Frontend fe;
    fe.init(kFrontendConfig);
    static int16_t frame[kFrontendWindowSize];
    for (;;)
    {
        uint8_t cmd;
        if (std::fread(&cmd, 1, 1, stdin) != 1)
        {
            break;
        }
        if (cmd == 'R')
        {
            fe.reset();
            continue;
        }
        if (std::fread(frame, sizeof(int16_t), kFrontendWindowSize, stdin) != kFrontendWindowSize)
        {
            return 2;
        }
        if (kFrontendInt8Output)
        {
            int8_t out[kFrontendChannels];
            fe.process(frame, out);
            std::fwrite(out, 1, kFrontendChannels, stdout);
        }
        else
        {
            int16_t out[kFrontendChannels];
            fe.processLog(frame, out);
            std::fwrite(out, sizeof(int16_t), kFrontendChannels, stdout);
        }
    }
    return 0;
}
"""

# The same protocol in Rust, one arm per generated module.
RUST_DRIVE = r"""
macro_rules! drive {
    ($m:ident, $input:expr, $out:expr) => {{
        let mut fe = Box::new($m::Frontend::new(&$m::CONFIG));
        let mut frame = [0i16; $m::WINDOW_SIZE];
        let mut rest: &[u8] = $input;
        while let Some((&cmd, tail)) = rest.split_first() {
            rest = tail;
            if cmd == b'R' {
                fe.reset();
                continue;
            }
            let (bytes, tail) = rest.split_at(2 * $m::WINDOW_SIZE);
            rest = tail;
            for (s, b) in frame.iter_mut().zip(bytes.chunks_exact(2)) {
                *s = i16::from_le_bytes([b[0], b[1]]);
            }
            if $m::INT8_OUTPUT {
                let mut y = [0i8; $m::CHANNELS];
                fe.process(&frame, &mut y);
                $out.extend(y.iter().map(|&v| v as u8));
            } else {
                let mut y = [0i16; $m::CHANNELS];
                fe.process_log(&frame, &mut y);
                $out.extend(y.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
    }};
}
"""


# ----------------------------------------------------------------------------
# Tables, as TFLite Micro's Python ops compute them.
# ----------------------------------------------------------------------------


def hann_window(n, shift):
    i = np.arange(n)
    return np.round((0.5 - 0.5 * np.cos(2 * np.pi / n * (i + 0.5))) * (1 << shift)).astype(np.int16)


def pcan_gain_table(strength=0.95, offset=80.0, input_bits=7, gain_bits=21):
    """TFLite Micro's wide_dynamic_func_lut (125 entries)."""
    def gain(x):
        g = np.float32(1 << gain_bits) * np.power(np.float32(x) / np.float32(1 << input_bits) + np.float32(offset),
                                                  np.float32(-strength), dtype=np.float32)
        return 32767 if g > 32767 else int(np.float32(g) + np.float32(0.5))

    lut = [0] * 126
    lut[0], lut[1] = gain(0), gain(1)
    for interval in range(2, 33):
        x0 = 1 << (interval - 1)
        x1 = x0 + (x0 >> 1)
        x2 = x0 + (x0 - 1) if interval == 32 else 2 * x0
        y0, y1, y2 = gain(x0), gain(x1), gain(x2)
        a1 = 4 * (y1 - y0) - (y2 - y0)
        a2 = (y2 - y0) - a1
        b = 4 * interval - 6
        lut[b:b + 4] = [y0, ((a1 + 32768) & 0xFFFF) - 32768, ((a2 + 32768) & 0xFFFF) - 32768, 0]
    return lut[:125]


def filter_bank_tables(start, end, channels, rng=None, zero_width=()):
    """A valid filter bank over spectrum bins [start, end): channel entry c
    (0..channels) covers a run of bins, weights rising from 0 to 4096 and
    unweights their complement, as TFLite Micro's tables are laid out
    (with some entries given width 0 when zero_width names them)."""
    edges = np.linspace(start, end, channels + 2).astype(int)
    freq, wstart, width, weights, unweights = [], [], [], [], []
    for c in range(channels + 1):
        w = 0 if c in zero_width else int(edges[c + 1] - edges[c])
        freq.append(int(edges[c]))
        wstart.append(len(weights))
        width.append(w)
        for j in range(w):
            v = int(4096 * (j + 1) / (w + 1))
            if rng is not None:
                v = int(rng.integers(0, 4097))
            weights.append(v)
            unweights.append(4096 - v)
        weights += [0] * ((-len(weights)) % 4)
        unweights += [0] * ((-len(unweights)) % 4)
    return dict(weights=weights, unweights=unweights, frequency_starts=freq, weight_starts=wstart, widths=width)


MICRO_SPEECH_NOISE = dict(alternate_one_minus_smoothing=15401, alternate_smoothing=983, clamping=False,
                          min_signal_remaining=819, one_minus_smoothing=15975, smoothing=409, smoothing_bits=10,
                          spectral_subtraction_bits=14)


# ----------------------------------------------------------------------------
# A preprocessor model, operator by operator.
# ----------------------------------------------------------------------------


def build_frontend_model(window, shift, fft_length, start, end, fb_tables, noise, lut, snr_shift=6,
                         correction_bits=3, output_scale=64, int8_tail=(256, 333, 666, -128, 127, -128),
                         zero_outside=True, input_shape=None):
    m = schema.ModelT()
    m.version = 3
    m.buffers = [schema.BufferT()]
    sg = schema.SubGraphT()
    sg.tensors, sg.operators = [], []
    m.operatorCodes = []

    def tensor(name, shape, ttype, data=None):
        b = schema.BufferT()
        if data is not None:
            b.data = list(np.frombuffer(np.ascontiguousarray(data).tobytes(), np.uint8))
        m.buffers.append(b)
        t = schema.TensorT()
        t.name, t.shape, t.type, t.buffer = name.encode(), list(shape), ttype, len(m.buffers) - 1
        sg.tensors.append(t)
        return len(sg.tensors) - 1

    def opcode(builtin, custom=None):
        for k, oc in enumerate(m.operatorCodes):
            if oc.builtinCode == builtin and (custom is None or oc.customCode == custom.encode()):
                return k
        oc = schema.OperatorCodeT()
        oc.builtinCode, oc.deprecatedBuiltinCode, oc.version = builtin, min(builtin, 127), 1
        if custom is not None:
            oc.customCode = custom.encode()
        m.operatorCodes.append(oc)
        return len(m.operatorCodes) - 1

    def op(builtin, inputs, outputs, custom=None, options=None, opt_type=None, opt=None):
        o = schema.OperatorT()
        o.opcodeIndex = opcode(builtin, custom)
        o.inputs, o.outputs = list(inputs), list(outputs)
        if custom is not None:
            fbb = flexbuffers.Builder()
            with fbb.Map():
                for k, v in (options or {}).items():
                    if isinstance(v, bool):
                        fbb.Bool(k, v)
                    else:
                        fbb.Int(k, int(v))
            o.customOptions = list(fbb.Finish())
            o.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
        if opt_type is not None:
            o.builtinOptionsType, o.builtinOptions = opt_type, opt
        sg.operators.append(o)

    B = schema.BuiltinOperator
    T = schema.TensorType
    W = len(window)
    C = len(fb_tables["frequency_starts"]) - 1
    bins = fft_length // 2 + 1
    x = tensor("audio_frame", input_shape or (1, W), T.INT16)
    sg.inputs = [x]
    y = tensor("window_out", input_shape or (1, W), T.INT16)
    op(B.CUSTOM, [x, tensor("window", (W,), T.INT16, np.asarray(window, np.int16))], [y], "SignalWindow",
       dict(shift=shift))
    r = tensor("reshape", (W,), T.INT16)
    rs = schema.ReshapeOptionsT()
    rs.newShape = [W]
    op(B.RESHAPE, [y, tensor("shape", (1,), T.INT32, np.array([W], np.int32))], [r],
       opt_type=schema.BuiltinOptions.ReshapeOptions, opt=rs)
    a, sb = tensor("scaled", (W,), T.INT16), tensor("scale_bits", (), T.INT32)
    op(B.CUSTOM, [r], [a, sb], "SignalFftAutoScale", {})
    f = tensor("rfft", (2 * bins,), T.INT16)
    op(B.CUSTOM, [a], [f], "SignalRfft", dict(T=T.INT16, fft_length=fft_length))
    e = tensor("energy", (bins,), UINT32)
    op(B.CUSTOM, [f], [e], "SignalEnergy", dict(end_index=end, start_index=start))
    if zero_outside:
        c1 = tensor("cast", (bins,), T.INT32)
        op(B.CAST, [e], [c1])
        sl = tensor("slice", (end - start,), T.INT32)
        so = schema.StridedSliceOptionsT()
        op(B.STRIDED_SLICE, [c1, tensor("b", (1,), T.INT32, np.array([start], np.int32)),
                             tensor("e", (1,), T.INT32, np.array([end], np.int32)),
                             tensor("s", (1,), T.INT32, np.array([1], np.int32))], [sl],
           opt_type=schema.BuiltinOptions.StridedSliceOptions, opt=so)
        cat = tensor("concat", (bins,), T.INT32)
        co = schema.ConcatenationOptionsT()
        co.axis = 0
        op(B.CONCATENATION, [tensor("z0", (start,), T.INT32, np.zeros(start, np.int32)), sl,
                             tensor("z1", (bins - end,), T.INT32, np.zeros(bins - end, np.int32))], [cat],
           opt_type=schema.BuiltinOptions.ConcatenationOptions, opt=co)
        e = tensor("cast_back", (bins,), UINT32)
        op(B.CAST, [cat], [e])
    fbo = tensor("filter_bank", (C,), UINT64)
    tabs = [tensor(k, (len(fb_tables[k]),), T.INT16, np.asarray(fb_tables[k], np.int16))
            for k in ("weights", "unweights", "frequency_starts", "weight_starts", "widths")]
    op(B.CUSTOM, [e] + tabs, [fbo], "SignalFilterBank", dict(num_channels=C))
    sq = tensor("sqrt", (C,), UINT32)
    op(B.CUSTOM, [fbo, sb], [sq], "SignalFilterBankSquareRoot", {})
    ss, ne = tensor("reduced", (C,), UINT32), tensor("noise", (C,), UINT32)
    op(B.CUSTOM, [sq], [ss, ne], "SignalFilterBankSpectralSubtraction", dict(noise, num_channels=C))
    pc = tensor("pcan", (C,), UINT32)
    op(B.CUSTOM, [ss, ne, tensor("lut", (len(lut),), T.INT16, np.asarray(lut, np.int16))], [pc], "SignalPCAN",
       dict(snr_shift=snr_shift))
    lg = tensor("log", (C,), T.INT16)
    op(B.CUSTOM, [pc], [lg], "SignalFilterBankLog", dict(input_correction_bits=correction_bits,
                                                         output_scale=output_scale))
    out = lg
    if int8_tail is not None:
        mul, add, div, offset, high, low = int8_tail
        v = tensor("v", (C,), T.INT32)
        op(B.CAST, [lg], [v])
        for name, builtin, k, ot, oo in (
                ("mul", B.MUL, mul, schema.BuiltinOptions.MulOptions, schema.MulOptionsT()),
                ("add", B.ADD, add, schema.BuiltinOptions.AddOptions, schema.AddOptionsT()),
                ("div", B.DIV, div, schema.BuiltinOptions.DivOptions, schema.DivOptionsT()),
                ("offset", B.ADD, offset, schema.BuiltinOptions.AddOptions, schema.AddOptionsT()),
                ("min", B.MINIMUM, high, None, None),
                ("max", B.MAXIMUM, low, None, None)):
            w = tensor(name, (C,), T.INT32)
            op(builtin, [v, tensor(name + "_c", (), T.INT32, np.array(k, np.int32))], [w], opt_type=ot, opt=oo)
            v = w
        out = tensor("features", (C,), T.INT8)
        op(B.CAST, [v], [out])
    sg.outputs = [out]
    m.subgraphs = [sg]
    b = flatbuffers.Builder(1 << 16)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def micro_speech_like(**over):
    args = dict(window=hann_window(480, 12), shift=12, fft_length=512, start=5, end=241,
                fb_tables=filter_bank_tables(5, 241, 40), noise=MICRO_SPEECH_NOISE, lut=pcan_gain_table())
    args.update(over)
    return build_frontend_model(**args)


# ----------------------------------------------------------------------------
# Streams and the comparison.
# ----------------------------------------------------------------------------


def test_frames(n, rng, count=120):
    """Silence, quiet and loud noise, tones, full-scale and -32768 frames
    (which trip TFLite Micro's largest-magnitude search), then random frames
    at random levels."""
    t = np.arange(n)
    frames = [np.zeros(n)]
    for a in (1, 3, 30, 300, 3000, 20000, 32767):
        frames += [rng.normal(0, a, n) for _ in range(3)]
    for f in (50, 440, 1000, 3000, 7000):
        for a in (100, 10000, 32767):
            frames.append(a * np.sin(2 * np.pi * f * t / 16000))
    frames += [np.full(n, -32768), np.full(n, 32767), np.zeros(n)]
    x = rng.integers(-32768, 32768, n)
    x[n // 3] = -32768
    frames.append(x)
    for _ in range(count):
        frames.append(rng.integers(-32768, 32768, n) >> int(rng.integers(0, 16)))
    return [np.clip(np.asarray(f), -32768, 32767).astype(np.int16) for f in frames]


def wav_frames(path, n, stride=320):
    with wave.open(path) as w:
        d = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return [d[s:s + n].copy() for s in range(0, len(d) - n + 1, stride)]


# ----------------------------------------------------------------------------
# The cases and the comparison.
# ----------------------------------------------------------------------------


def cases() -> list:
    """(tag, model bytes, frames, resets), as tinymind (C++)'s tests."""
    out = []
    rng = np.random.default_rng(1)
    out.append(("micro_speech_like", micro_speech_like(), test_frames(480, rng), (60,)))
    rng = np.random.default_rng(2)
    noise = dict(MICRO_SPEECH_NOISE, clamping=True, smoothing=2000, one_minus_smoothing=14384,
                 alternate_smoothing=100, alternate_one_minus_smoothing=16284, min_signal_remaining=3000)
    blob = build_frontend_model(window=hann_window(200, 14), shift=14, fft_length=256, start=3, end=120,
                                fb_tables=filter_bank_tables(3, 120, 20, zero_width=(0, 7)), noise=noise,
                                lut=pcan_gain_table(0.8, 40.0, 8, 22), snr_shift=7, correction_bits=2,
                                output_scale=100, int8_tail=None)
    out.append(("fft256", blob, test_frames(200, rng), (5, 90)))
    rng = np.random.default_rng(3)
    for fft, w, ch in ((64, 64, 8), (1024, 1000, 64)):
        window = rng.integers(0, 32767, w).astype(np.int16)
        lut = rng.integers(-32768, 32768, 125).astype(np.int16)
        blob = build_frontend_model(window=window, shift=11, fft_length=fft, start=1, end=fft // 2 + 1,
                                    fb_tables=filter_bank_tables(1, fft // 2 + 1, ch, rng=rng),
                                    noise=MICRO_SPEECH_NOISE, lut=lut, snr_shift=5, correction_bits=4,
                                    output_scale=50, int8_tail=(300, 100, 500, -100, 127, -128),
                                    zero_outside=False)
        out.append((f"fft{fft}", blob, test_frames(w, rng, count=80), ()))
    rng = np.random.default_rng(5)
    blob = micro_speech_like(start=20, end=200, fb_tables=filter_bank_tables(2, 250, 40))
    out.append(("zeroed_bins", blob, test_frames(480, rng, count=40), ()))
    model = os.path.join(EXAMPLE, "models", "audio_preprocessor_int8.tflite")
    frames = []
    for name in ("yes", "no", "silence", "noise"):
        frames += wav_frames(os.path.join(EXAMPLE, "testdata", f"{name}_1000ms.wav"), 480)
    frames += test_frames(480, np.random.default_rng(4))
    out.append(("micro_speech", open(model, "rb").read(), frames, (49, 98, 147)))
    return out


def stream(frames: list, resets) -> bytes:
    data = b""
    for k, f in enumerate(frames):
        if k in resets:
            data += b"R"
        data += b"F" + np.asarray(f, np.int16).tobytes()
    return data


def run_rust(specs: list, tmp: str) -> dict:
    """Every case's output bytes from one cargo program."""
    proj = os.path.join(tmp, "rust")
    os.makedirs(os.path.join(proj, "src"))
    main = ["use std::io::Read;", "", RUST_DRIVE]
    for tag, *_ in specs:
        main.append(f'#[path = "{tag}.rs"]\nmod {tag};')
    main += ["", "fn main() {",
             "    let tag = std::env::args().nth(1).unwrap();",
             "    let mut input = Vec::new();",
             "    std::io::stdin().read_to_end(&mut input).unwrap();",
             "    let mut out: Vec<u8> = Vec::new();",
             "    match tag.as_str() {"]
    for tag, *_ in specs:
        main.append(f'        "{tag}" => drive!({tag}, &input, out),')
    main += ['        _ => panic!("unknown module"),', "    }",
             "    std::io::Write::write_all(&mut std::io::stdout(), &out).unwrap();", "}"]
    for tag, blob, *_ in specs:
        model = os.path.join(tmp, f"{tag}.tflite")
        with open(model, "wb") as fh:
            fh.write(blob)
        tf_frontend.write_frontend_module(tf_frontend.parse_frontend(blob), os.path.join(proj, "src", f"{tag}.rs"),
                                          f"{tag}.tflite")
    with open(os.path.join(proj, "src", "main.rs"), "w") as fh:
        fh.write("\n".join(main) + "\n")
    with open(os.path.join(proj, "Cargo.toml"), "w") as fh:
        fh.write('[package]\nname = "verify"\nversion = "0.0.0"\nedition = "2024"\n\n'
                 f'[dependencies]\ntinymind = {{ path = "{ROOT}" }}\n\n[workspace]\n')
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(ROOT, "target", "frontend-import-test"))
    build = subprocess.run(["cargo", "build", "--release", "--quiet", "--offline"], cwd=proj, env=env,
                           capture_output=True, text=True)
    if build.returncode != 0:
        sys.exit("cargo failed:\n" + build.stderr)
    exe = os.path.join(env["CARGO_TARGET_DIR"], "release", "verify")
    return {tag: subprocess.run([exe, tag], input=stream(frames, resets), capture_output=True,
                                check=True).stdout
            for tag, _, frames, resets in specs}


def run_cpp(tag: str, tmp: str, frames: list, resets) -> bytes:
    """tinymind (C++)'s importer and QMicroFrontend on one case."""
    d = os.path.join(tmp, "cpp", tag)
    os.makedirs(d)
    subprocess.run([sys.executable, "-I", "-B", os.path.join(TINYMIND, "apps", "import_tflite",
                                                             "tinymind_import_frontend.py"),
                    os.path.join(tmp, f"{tag}.tflite"), "--namespace", "fe_test",
                    "--out", os.path.join(d, "frontend.hpp")], check=True, capture_output=True)
    with open(os.path.join(d, "driver.cpp"), "w") as fh:
        fh.write(CPP_DRIVER)
    exe = os.path.join(d, "driver")
    subprocess.run(["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpedantic", "-I", d,
                    "-I", os.path.join(TINYMIND, "cpp"), os.path.join(d, "driver.cpp"), "-o", exe], check=True)
    return subprocess.run([exe], input=stream(frames, resets), capture_output=True, check=True).stdout


def run_tflm(blob: bytes, frames: list, resets) -> bytes:
    it = tflm_runtime.Interpreter.from_bytes(blob)
    shape = it.get_input_details(0)["shape"]
    out = []
    for k, f in enumerate(frames):
        if k in resets:
            it.reset()
        it.set_input(np.asarray(f, np.int16).reshape(shape), 0)
        it.invoke()
        out.append(np.array(it.get_output(0)).ravel().tobytes())
    return b"".join(out)


def refusals() -> list:
    """tinymind (C++)'s refusal tests: (what, error) for each one that was not
    refused with its message."""
    bad = []

    def refused(name, blob, text):
        try:
            tf_frontend.parse_frontend(blob)
        except ValueError as e:
            if text not in str(e):
                bad.append(f"{name}: refused with '{e}', not '{text}'")
            return
        bad.append(f"{name}: not refused")

    def rebuild(m):
        b = flatbuffers.Builder(1 << 16)
        b.Finish(m.Pack(b), file_identifier=b"TFL3")
        return bytes(b.Output())

    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(micro_speech_like(), 0))
    sg = m.subgraphs[0]
    for o in sg.operators:
        if m.operatorCodes[o.opcodeIndex].builtinCode == schema.BuiltinOperator.STRIDED_SLICE:
            buf = m.buffers[sg.tensors[o.inputs[1]].buffer]
            buf.data = list(np.frombuffer(np.array([6], np.int32).tobytes(), np.uint8))
    refused("energy range", rebuild(m), "not the energy range")
    refused("unwritten bins", micro_speech_like(fb_tables=filter_bank_tables(2, 241, 40), zero_outside=False),
            "outside the energy range")
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(
        micro_speech_like(int8_tail=(256, 333, 666, -128, 127, -128)), 0))
    for oc in m.operatorCodes:
        if oc.customCode == b"SignalPCAN":
            oc.customCode = b"SignalSomethingElse"
    refused("other operator", rebuild(m), "expected CUSTOM:SignalPCAN")
    return bad


def main() -> int:
    specs = cases()
    failures = []
    with tempfile.TemporaryDirectory(prefix="tinymind_frontend_") as tmp:
        rust = run_rust(specs, tmp)
        for tag, blob, frames, resets in specs:
            spec = tf_frontend.parse_frontend(blob)
            dtype = np.int8 if spec.int8_output else np.int16
            mine = np.frombuffer(rust[tag], dtype)
            if mine.size != len(frames) * spec.channels:
                failures.append(f"{tag}: {mine.size} features, not {len(frames) * spec.channels}")
                continue
            # The stream must not be trivially constant.
            distinct = len(np.unique(mine))
            if distinct <= 20:
                failures.append(f"{tag}: only {distinct} distinct features")
            refs = [("tinymind (C++)", run_cpp(tag, tmp, frames, resets))]
            if tflm_runtime is not None:
                refs.append(("TFLite Micro", run_tflm(blob, frames, resets)))
            for who, ref in refs:
                ref = np.frombuffer(ref, dtype)
                bad = np.flatnonzero(mine != ref) if ref.size == mine.size else [0]
                if len(bad):
                    failures.append(f"{tag}: {len(bad)} of {mine.size} features differ from {who}'s, "
                                    f"first at frame {bad[0] // spec.channels}")
            print(f"{tag}: {len(frames)} frames x {spec.channels} {'int8' if spec.int8_output else 'int16'} "
                  f"features ({distinct} distinct) = " + " = ".join(w for w, _ in refs))
    failures += refusals()
    tw, sup = tf_frontend.kiss_twiddles(512)
    if tw[:2] != [32767, 0] or tw[128:130] != [0, -32767] or len(sup) != 256 or any(
            abs(tw[2 * i] - 32767 * math.cos(-2 * math.pi * i / 256)) > 0.5 for i in range(256)):
        failures.append("kissfft twiddles")
    for f in failures:
        print("FAIL", f)
    if tflm_runtime is None:
        print("tflite-micro not installed: compared with tinymind (C++) only")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
