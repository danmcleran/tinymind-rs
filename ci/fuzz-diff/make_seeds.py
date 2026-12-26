#!/usr/bin/env python3
"""Seed inputs for the differential fuzzer's own harnesses (ci/fuzz-diff/harness/).

tinymind (C++)'s harnesses come with corpora; the ones written here start from
these seeds, which put the fuzzer at the interesting states from the first
input: real blobs that pass every check, and each kind of refusal.

    python3 -I ci/fuzz-diff/make_seeds.py   # rewrites ci/fuzz-diff/corpus/

The layer seeds (harness/fuzz_layers.cpp) are one input per configuration
of its table: requantizers in the range calibration produces (shifts 6 to
12, the full int8 range or a fused ReLU), then random bytes from a fixed
seed for the biases, weights and input. A configuration with fewer than 16
requantizers reads the rest of them as biases and weights.

The front-end seeds (harness/fuzz_frontends.cpp) are two per
configuration, a loud and a quiet signal, through tables like the ones the
importers and the host builders write: a Hann window, the FFT's twiddles,
triangular filter banks and mel bands, TFLite Micro's noise-reduction
defaults and micro_speech's int8 mapping, an orthonormal DCT. Then one
input of scalar operations.

The post-processing seeds (harness/fuzz_postprocess.cpp) are two per
configuration: SSD-like box tables and a grid of anchors with a strict and
a loose score threshold, FOMO grids of background with a few blobs (4- and
8-connected), temporal trackers fed eight frames with and without a
combiner, and one input of gate, quantile and histogram operations.

The training seeds (harness/fuzz_train.cpp) are one or two per
configuration: layers with calibration-like scales, weights, biases and
inputs taking four SGD steps (each mask kind and channel lists among them),
pools fed tied inputs, adapters calibrated on clean frames and then fed
drifted ones (with the calibrator's targets and with targets given), and
anomaly models with clustered tables, a trainer that learns, calibrates
and reports, float fits for the Gaussian builders, and reconstruction
errors of outputs close to their inputs, int8 and int16.
The ops seeds (harness/fuzz_ops.cpp) are one input per configuration of
its table (OPS below lists them in the same order), with parameters in the
range calibration produces: TFLite's left shift of 20 and input multipliers
near 1/2 for additions, requantizer shifts that keep the outputs off the
rails, int4 weights in -7..7, palette indices below their stride. The
binary operations rotate through the three forms (separate output, in place
over a, in place over b).
The 16x8 seeds (harness/fuzz_int16x8.cpp) are two per configuration:
calibration-like requantizers, biases and tables (a sigmoid table, TFLite
Micro's activation parameters, TFLite's int16 ADD with one input halved
exactly, the sequence sweep's LSTM and SVDF parameters) with zero points of
0 and not, then random tensors.
The heads seeds (harness/fuzz_heads.cpp) are two per configuration:
balanced trees and ensembles over heap-ordered pools (and, as the second,
a pool whose last split points back at the root), dense and prototype
heads trained on small one-hot problems (the float ones once as int32 /
65536 and once as raw IEEE bits), schedules and early stopping fed a
falling then flat error, scheduled sampling over a short and a long
window, and networks trained on XOR or a 4-input argmax with small
initial weights.

The weight-blob seeds wrap data/digits_int8.bin and data/digits_qat_int8.bin
(the digits example's blobs) in the harness's input layout, described in
harness/fuzz_weight_blob.cpp.
"""
import math
import os
import random
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "ci", "fuzz-diff", "corpus")


def blob_seed(flags, layout_hash, payload_size, ops, blob):
    head = struct.pack("<BIHB", flags, layout_hash, payload_size, len(ops))
    body = b"".join(struct.pack("<BHB", kind, offset, count) for kind, offset, count in ops)
    return head + body + blob


def weight_blob_seeds():
    # Every decoder at a few offsets, and one read past the payload.
    ops = [(0, 0, 16), (1, 4, 16), (2, 8, 31), (3, 12, 0), (4, 16, 0), (5, 20, 8), (6, 0, 200), (0, 65535, 1)]
    seeds = {}
    for name in ("digits_int8", "digits_qat_int8"):
        blob = open(os.path.join(ROOT, "data", name + ".bin"), "rb").read()
        layout_hash, payload_size = struct.unpack_from("<II", blob, 8)
        assert payload_size < 65536 and len(blob) == 32 + payload_size
        seeds[name + "_ok"] = blob_seed(0, layout_hash, payload_size, ops, blob)
        seeds[name + "_other_layout"] = blob_seed(0, layout_hash ^ 1, payload_size, ops, blob)
        seeds[name + "_other_size"] = blob_seed(0, layout_hash, payload_size - 4, ops, blob)
        seeds[name + "_short"] = blob_seed(0, layout_hash, payload_size, ops, blob[:-1])
        flipped = bytearray(blob)
        flipped[100] ^= 0x10
        seeds[name + "_payload_flip"] = blob_seed(0, layout_hash, payload_size, ops, bytes(flipped))
        seeds[name + "_payload_flip_fixed"] = blob_seed(8, layout_hash, payload_size, ops, bytes(flipped))
    # Small blobs built by the harness's repair flags: every check passes.
    small = bytes(32) + bytes(range(64))
    seeds["small_repaired"] = blob_seed(31, 0x12345678, 64, ops, small)
    seeds["small_unrepaired"] = blob_seed(0, 0x12345678, 64, ops, small)
    seeds["header_only"] = blob_seed(31, 7, 0, ops[:2], bytes(32))
    seeds["empty"] = blob_seed(0, 0, 0, [], b"")
    return seeds


# The number of entries in kConfigs (fuzz_layers.cpp) and LAYERS (layers.rs).
LAYER_CONFIGS = 86
LAYER_SEED_BYTES = 1600


def layer_seeds():
    rng = random.Random(0x5EED0030)
    seeds = {}
    for config in range(LAYER_CONFIGS):
        data = bytearray([config, config % 4 != 3, rng.randrange(256)])
        for k in range(16):
            multiplier = rng.randrange(1 << 32)
            shift = 31 + 6 + rng.randrange(7)
            data += struct.pack("<IBbBbb", multiplier, shift, rng.randrange(-128, 128), k % 2, -128, 127)
        data += bytes(rng.randrange(256) for _ in range(LAYER_SEED_BYTES - len(data)))
        seeds[f"config_{config:02d}"] = bytes(data)
    return seeds


# The configurations of kConfigs (fuzz_frontends.cpp) and CONFIGS
# (frontends.rs), in order: (window, fft, channels), then (n, bands, coeffs),
# then the scalars.
MICRO_FRONTENDS = [(4, 4, 1), (6, 8, 3), (16, 16, 4), (25, 32, 6), (48, 64, 10), (100, 128, 16), (480, 512, 40)]
MELS = [(4, 1, 1), (8, 3, 2), (16, 5, 5), (32, 8, 4), (64, 10, 10), (128, 16, 13), (256, 20, 13), (512, 40, 13)]
PCAN_TABLE = 125


def i16s(values):
    return struct.pack(f"<{len(values)}h", *values)


def clamp16(v):
    return max(-32768, min(32767, int(v)))


def hann(n, scale):
    return [clamp16(round(scale * (0.5 - 0.5 * math.cos(2 * math.pi * i / n)))) for i in range(n)]


def signal(rng, n, amplitude, period):
    """A sine at `period` samples plus a little noise."""
    return [clamp16(amplitude * math.sin(2 * math.pi * i / period) + rng.randrange(-64, 65)) for i in range(n)]


def pcan_gain_table():
    # Falling with the noise level, as TFLite Micro's is (its values come from
    # the model; these only need to be plausible).
    return [clamp16(32767 / (1 + 0.15 * k)) for k in range(PCAN_TABLE)]


def micro_frontend_seed(config, window, fft, channels, rng, amplitude):
    bins = fft // 2 + 1
    half = fft // 2
    data = bytearray([config])
    data += i16s(hann(window, 4096))
    data += bytes([12])  # window shift
    tw = []
    for i in range(half):
        phase = -2 * math.pi * i / half
        tw += [math.floor(0.5 + 32767 * math.cos(phase)), math.floor(0.5 + 32767 * math.sin(phase))]
    data += i16s(tw)
    stw = []
    for i in range(half // 2):
        phase = -math.pi * ((i + 1) / half + 0.5)
        stw += [math.floor(0.5 + 32767 * math.cos(phase)), math.floor(0.5 + 32767 * math.sin(phase))]
    data += i16s(stw)
    data += struct.pack("<HH", 1, bins)  # energy range
    # Channels + 1 runs splitting bins 1.. evenly; each bin's weight rises
    # through its run, its unweight falls.
    starts = [1 + c * (bins - 1) // (channels + 1) for c in range(channels + 2)]
    weights = [0] * bins
    unweights = [0] * bins
    for c in range(channels + 1):
        start, width = starts[c], max(starts[c + 1] - starts[c], 0)
        data += struct.pack("<HHh", start, start, width)
        for j in range(width):
            weights[start + j] = (4096 * (j + 1)) // (width + 1)
            unweights[start + j] = 4096 - weights[start + j]
    data += i16s(weights) + i16s(unweights)
    # TFLite Micro's defaults: smoothing 0.025 and 0.06 in Q14, minimum
    # signal 0.05, 10 smoothing bits, 14 subtraction bits.
    data += struct.pack("<IIIIIBBB", 410, 16384 - 410, 983, 16384 - 983, 819, 10, 14, 0)
    data += i16s(pcan_gain_table())
    data += bytes([6, 3])  # SNR shift, log correction bits
    data += struct.pack("<I", 64)  # log output scale
    # micro_speech's mapping: (v * 256 + 333) / 666 - 128 in [-128, 127].
    data += struct.pack("<hhIIhh", 256, 666, 333 << 3, (-128 << 3) & 0xFFFFFFFF, -128, 127)
    data += bytes([3])  # four frames
    for flags in (0, 2, 1, 2):
        data += bytes([flags])
        data += i16s(signal(rng, window, amplitude, max(window / 3, 2)))
    return bytes(data)


def mel_seed(config, n, bands, coeffs, rng, amplitude):
    bins = n // 2 + 1
    data = bytearray([config])
    data += i16s(hann(n, 32767))
    cos = [clamp16(round(32768 * math.cos(-2 * math.pi * k / n))) for k in range(n // 2)]
    sin = [clamp16(round(32768 * math.sin(-2 * math.pi * k / n))) for k in range(n // 2)]
    data += i16s(cos) + i16s(sin)
    # Triangular bands over bins 1.., overlapping their neighbours.
    edges = [1 + m * (bins - 1) // (bands + 1) for m in range(bands + 2)]
    weights = []
    for m in range(bands):
        start, length = edges[m], max(edges[m + 2] - edges[m], 1)
        length = min(length, bins - start)
        data += struct.pack("<HH", start, length)
        weights += [min(65535, round(65536 * (1 - abs(2 * (j + 0.5) / length - 1)))) for j in range(length)]
    data += struct.pack("<hh", 31785, -2048)  # pre-emphasis 0.97, log floor
    data += struct.pack(f"<{len(weights)}H", *weights)
    dct = []
    for c in range(coeffs):
        for m in range(bands):
            dct.append(clamp16(round(32768 * math.sqrt(2 / bands) * math.cos(math.pi / bands * (m + 0.5) * c))))
    data += i16s(dct)
    data += bytes([3])  # four frames
    for _ in range(4):
        data += struct.pack("<h", rng.randrange(-1000, 1001))
        data += i16s(signal(rng, n, amplitude, max(n / 5, 2)))
    return bytes(data)


def scalar_seed(config, rng):
    data = bytearray([config]) + i16s(pcan_gain_table()) + bytes([63])
    for k in range(63):
        x = (1 << rng.randrange(64)) + rng.randrange(1 << 16) if k % 3 else rng.randrange(1 << 64)
        data += struct.pack("<BQ", k % 5, x & 0xFFFFFFFFFFFFFFFF)
    return bytes(data)


def frontend_seeds():
    rng = random.Random(0x5EED0040)
    seeds = {}
    config = 0
    for window, fft, channels in MICRO_FRONTENDS:
        for level, amplitude in (("loud", 20000), ("quiet", 300)):
            seeds[f"micro_{window}_{fft}_{channels}_{level}"] = micro_frontend_seed(
                config, window, fft, channels, rng, amplitude)
        config += 1
    for n, bands, coeffs in MELS:
        for level, amplitude in (("loud", 20000), ("quiet", 30)):
            seeds[f"mel_{n}_{bands}_{coeffs}_{level}"] = mel_seed(config, n, bands, coeffs, rng, amplitude)
        config += 1
    seeds["scalars"] = scalar_seed(config, rng)
    return seeds


# The configurations of kConfigs (fuzz_postprocess.cpp) and CONFIGS
# (postprocess.rs), in order.
DETECTIONS = [(1, 1, 4), (4, 2, 4), (8, 3, 4), (16, 4, 4), (16, 5, 6), (32, 2, 4), (64, 7, 4), (100, 4, 5)]
FOMOS = [(1, 1, 2), (2, 3, 3), (4, 4, 2), (5, 7, 4), (8, 8, 3), (12, 12, 5), (32, 32, 2)]
TEMPORALS = [(2, 0, "b"), (4, 3, "b"), (10, 8, "b"), (3, 2, "h"), (5, 0, "h")]


def detection_seed(config, boxes, classes_bg, stride, rng, threshold, raw=False):
    data = bytearray([config, 0])
    if raw:
        # The tables as the host builders compute them: (i - 128) * 0.05 / 10
        # for the centers, 0.5 * exp((i - 128) * 0.05 / 5) for the sizes.
        for k in range(2):
            data += bytes([2]) + struct.pack("<256d", *[(i - 128) * 0.005 for i in range(256)])
        for k in range(2):
            data += bytes([2]) + struct.pack("<256d", *[0.5 * math.exp((i - 128) * 0.01) for i in range(256)])
    else:
        # Center tables (i - 128) * 0.005, half sizes growing to about 1.
        data += struct.pack("<Bhh", 0, 20, 0) * 2
        data += struct.pack("<BH", 1, 32) * 2
    data += bytes([0])  # no table patches
    side = max(1, round(math.sqrt(boxes)))
    for k in range(boxes):
        y, x = (k // side + 0.5) / side, (k % side + 0.5) / side
        data += struct.pack("<hhhh", round(y * 1024), round(x * 1024), 205, 205)
    data += bytes([0])  # no anchor patches
    # Score scale 1/256, zero point -128, the threshold, IoU 0.5.
    data += struct.pack("<hhhH", 16, -128, threshold, 32768)
    data += bytes(rng.randrange(-20, 21) & 0xFF for _ in range(boxes * stride))
    data += bytes(rng.choice([rng.randrange(-128, -100), rng.randrange(0, 128)]) & 0xFF
                  for _ in range(boxes * classes_bg))
    return bytes(data)


def fomo_seed(config, height, width, classes, rng, diagonals):
    data = bytearray([config]) + struct.pack("<bHBI", 0, 1, diagonals, 8)
    # Background everywhere, then a few rectangles of one foreground class.
    cells = [[[127] + [-128] * (classes - 1) for _ in range(width)] for _ in range(height)]
    for _ in range(3):
        cls = rng.randrange(1, classes)
        r0, c0 = rng.randrange(height), rng.randrange(width)
        for r in range(r0, min(height, r0 + rng.randrange(1, 4))):
            for c in range(c0, min(width, c0 + rng.randrange(1, 4))):
                cells[r][c][0] = -100
                cells[r][c][cls] = rng.randrange(10, 128)
    for row in cells:
        for cell in row:
            data += bytes(v & 0xFF for v in cell)
    return bytes(data)


def temporal_seed(config, classes, features, kind, rng, combiner):
    lo, hi = (-128, 127) if kind == "b" else (-32768, 32767)
    zero = lo
    data = bytearray([config]) + struct.pack("<hhB", zero, zero, combiner)
    if combiner:
        data += struct.pack("<iiiii", 8192, 4096, 8192, 12288, -16384)
    data += bytes([7])  # eight frames
    for f in range(8):
        data += bytes([[0, 2, 2, 6, 10, 2, 3, 8][f]])
        winner = rng.randrange(classes) if f % 3 == 0 else 0
        probs = [lo + rng.randrange(0, (hi - lo) // 8) for _ in range(classes)]
        probs[winner] = hi - rng.randrange(0, (hi - lo) // 8)
        data += struct.pack(f"<{classes}{kind}", *probs)
        data += struct.pack(f"<{features}{kind}", *[rng.randrange(lo, hi + 1) for _ in range(features)])
        data += struct.pack("<I", 0xFFFFFFFF if f % 2 else rng.randrange(65537))
    return bytes(data)


def gates_seed(config, rng):
    data = bytearray([config, 63])
    ops = [(5, 10, 6554, 256, 255), (7, 30, 6, 0, 0)]
    for k in range(61):
        kind = k % 13
        score = rng.randrange(40)
        ops.append((kind, score if kind not in (3, 4) else rng.randrange(65537),
                    rng.randrange(1 << 32), rng.randrange(1 << 16), rng.randrange(1 << 16)))
    for op in ops:
        data += struct.pack("<BIIII", *op)
    return bytes(data)


def postprocess_seeds():
    rng = random.Random(0x5EED0050)
    seeds = {}
    config = 0
    for boxes, classes_bg, stride in DETECTIONS:
        for name, threshold in (("strict", 0), ("loose", -128)):
            seeds[f"detection_{boxes}_{classes_bg}_{name}"] = detection_seed(
                config, boxes, classes_bg, stride, rng, threshold)
        if boxes == 100:
            # Raw tables: the largest seed, so the fuzzer may grow inputs
            # that long.
            seeds[f"detection_{boxes}_{classes_bg}_raw"] = detection_seed(
                config, boxes, classes_bg, stride, rng, 0, raw=True)
        config += 1
    for height, width, classes in FOMOS:
        for diagonals in (0, 1):
            seeds[f"fomo_{height}_{width}_{classes}_{diagonals}"] = fomo_seed(
                config, height, width, classes, rng, diagonals)
        config += 1
    for classes, features, kind in TEMPORALS:
        for combiner in (0, 1):
            seeds[f"temporal_{classes}_{features}_{kind}_{combiner}"] = temporal_seed(
                config, classes, features, kind, rng, combiner)
        config += 1
    seeds["gates"] = gates_seed(config, rng)
    return seeds


# The number of entries in kConfigs (fuzz_train.cpp) and CONFIGS (train.rs).
TRAIN_CONFIGS = 39

# fuzz_train.cpp's value types: fractional bits of a QValue, or None for a
# float. A value is 4 bytes; Q8.8 reads its low 16 bits.
TRAIN_FRAC = {"f32": None, "f64": None, "q16": 16, "q12r": 20, "q8": 8}


def train_value(vt, role, real):
    frac = TRAIN_FRAC[vt]
    if frac is not None:
        raw = int(round(real * (1 << frac)))
        bits = 16 if vt == "q8" else 32
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        return struct.pack("<I", max(lo, min(hi, raw)) & 0xFFFFFFFF)
    if role == "delta":
        word = max(-32768, min(32767, int(round(real * 1024)))) & 0xFFFF
    elif role == "scale":
        word = max(0, min(65535, int(round(real * 65536)) - 1))
    elif role == "inverse":
        word = max(0, min(65535, int(round(real * 16)) - 1))
    else:
        word = max(-32768, min(32767, int(round(real * 4096)))) & 0xFFFF
    return struct.pack("<I", word)


def train_out(n, pad, k, s):
    return (n + pad - k) // s + 1


# (kind, value type, dims) in kConfigs order.
TRAIN_LAYERS = [
    ("dense", "f32", (12, 5)), ("dense", "q16", (7, 3)), ("dense", "q12r", (1, 1)), ("dense", "f64", (33, 4)),
    ("pointwise", "q8", (3, 4, 6, 5)), ("pointwise", "f32", (2, 2, 4, 3)),
    ("conv", "f32", (6, 7, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1)), ("conv", "q12r", (7, 6, 2, 3, 2, 2, 1, 3, 1, 0, 0, 1)),
    ("conv", "q16", (4, 4, 1, 2, 2, 1, 1, 2, 0, 0, 0, 0)), ("conv", "f64", (5, 5, 2, 3, 3, 2, 2, 3, 1, 1, 1, 1)),
    ("depthwise", "f32", (6, 5, 4, 3, 3, 1, 1, 1, 1, 1, 1)), ("depthwise", "q16", (7, 7, 3, 3, 3, 2, 2, 0, 1, 1, 0)),
    ("depthwise", "q8", (4, 4, 2, 2, 2, 1, 1, 0, 0, 0, 0)),
]
TRAIN_POOLS = [
    ("max", "f32", (6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0)), ("max", "q16", (5, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1)),
    ("avg", "f64", (6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0)), ("avg", "q12r", (5, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1)),
    ("avg", "f32", (4, 3, 5, 4, 3, 1, 1, 0, 0, 0, 0)), ("avg", "q8", (2, 2, 3, 2, 2, 1, 1, 0, 0, 0, 0)),
]
# (kind, step, dims): conv (H, W, C, KH, KW, SH, SW, F, PT, PB, PL, PR),
# depthwise (H, W, C, KH, KW, SH, SW, PT, PB, PL, PR), pointwise (H, W, C, F).
TRAIN_TTAS = [
    ("conv", 1, (6, 6, 2, 3, 3, 1, 1, 3, 0, 0, 0, 0)), ("conv", 4, (5, 7, 3, 3, 2, 2, 1, 2, 1, 1, 0, 1)),
    ("depthwise", 2, (5, 5, 3, 3, 3, 1, 1, 1, 1, 1, 1)), ("depthwise", 3, (4, 4, 2, 2, 2, 2, 2, 0, 0, 0, 0)),
    ("pointwise", 3, (3, 3, 4, 2)), ("pointwise", 1, (1, 2, 8, 5)),
]
TRAIN_ANOMALIES = [
    ("kmeans", (4, 3)), ("kmeans", (16, 5)), ("trainer", (3, 2)), ("trainer", (8, 4)), ("trainer", (1, 3)),
    ("diag", (5, 2)), ("diag", (1, 1)), ("gaussian", (3, 2)), ("gaussian", (6, 1)), ("diag_build", (4, 2)),
    ("gaussian_build", (3, 2)), ("gaussian_build", (5, 1)),
]
# (bits, values) of the reconstruction errors.
TRAIN_RECONSTRUCTIONS = [(8, 9), (16, 6)]


def i8b(values):
    return bytes(v & 0xFF for v in values)


def layer_shape(kind, dims):
    """(input size, output pixels, channels, weights)."""
    if kind == "dense":
        n_in, n_out = dims
        return n_in, 1, n_out, n_in * n_out
    if kind == "pointwise":
        h, w, c, f = dims
        return h * w * c, h * w, f, f * c
    if kind == "conv":
        h, w, c, kh, kw, sh, sw, f, pt, pb, pl, pr = dims
        return h * w * c, train_out(h, pt + pb, kh, sh) * train_out(w, pl + pr, kw, sw), f, f * kh * kw * c
    h, w, c, kh, kw, sh, sw, pt, pb, pl, pr = dims
    return h * w * c, train_out(h, pt + pb, kh, sh) * train_out(w, pl + pr, kw, sw), c, c * kh * kw


def train_layer_seed(config, kind, vt, dims, rng, big_rate):
    n_in, pixels, channels, weights = layer_shape(kind, dims)
    # Q8.8 holds inverse scales up to 127 only: coarser scales there.
    lo_s, hi_s = (0.02, 0.1) if vt == "q8" else (0.002, 0.06)
    out = bytes([config, rng.randrange(256)])
    sx = rng.uniform(lo_s, hi_s)
    out += train_value(vt, "scale", sx) + train_value(vt, "inverse", 1 / sx)
    for _ in range(channels):
        sw = rng.uniform(lo_s / 2, hi_s / 2)
        out += train_value(vt, "scale", sw) + train_value(vt, "inverse", 1 / sw)
    out += i8b(rng.randrange(-127, 128) for _ in range(weights))
    out += b"".join(struct.pack("<i", rng.randrange(-(1 << 20), 1 << 20)) for _ in range(channels))
    out += i8b(rng.randrange(-128, 128) for _ in range(n_in))
    out += bytes([3])  # four steps
    for step in range(4):
        mask = step % 4 if step < 3 else 3
        listed = step in (1, 2)
        out += bytes([mask | (4 if listed else 0)])
        out += train_value(vt, "rate", (4.0 if big_rate else 0.01) * (1 if step != 2 else -1))
        for _ in range(pixels * channels):
            real = 0.0 if rng.randrange(4) == 0 else rng.uniform(-2.0, 2.0)
            out += train_value(vt, "delta", real)
        if mask == 1:
            clamps = [(rng.randrange(-128, -96), rng.randrange(96, 128)) for _ in range(channels)]
            out += b"".join(i8b(pair) for pair in clamps)
            out += i8b(clamps[k % channels][rng.randrange(2)] if rng.randrange(2) else rng.randrange(-128, 128)
                       for k in range(pixels * channels))
        elif mask >= 2:
            qmin, qmax = rng.randrange(-128, -96), rng.randrange(96, 128)
            out += i8b((qmin, qmax))
            out += i8b((qmin, qmax)[rng.randrange(2)] if rng.randrange(2) else rng.randrange(-128, 128)
                       for _ in range(pixels * channels))
        if listed:
            entries = [channels - 1, channels, 0] if step == 1 else [channels // 2, 65535]
            out += bytes([len(entries)]) + b"".join(struct.pack("<H", e) for e in entries)
    return out


def train_pool_seed(config, kind, vt, dims, rng, raw_output):
    h, w, c, kh, kw, sh, sw, pt, pb, pl, pr = dims
    outputs = train_out(h, pt + pb, kh, sh) * train_out(w, pl + pr, kw, sw) * c
    out = bytes([config])
    if kind == "max":
        # Inputs from -4..3, so windows hold ties.
        out += i8b(rng.randrange(-4, 4) for _ in range(h * w * c))
        out += bytes([0 if raw_output else 1])
        if raw_output:
            out += i8b(rng.randrange(-4, 4) for _ in range(outputs))
    out += bytes([3])
    for _ in range(4):
        for _ in range(outputs):
            real = 0.0 if rng.randrange(4) == 0 else rng.uniform(-2.0, 2.0)
            out += train_value(vt, "delta", real)
    return out


def tta_shape(kind, dims):
    """(input size, weights, channels)."""
    if kind == "conv":
        h, w, c, kh, kw, sh, sw, f, pt, pb, pl, pr = dims
        return h * w * c, f * kh * kw * c, f
    if kind == "depthwise":
        h, w, c, kh, kw = dims[:5]
        return h * w * c, c * kh * kw, c
    h, w, c, f = dims
    return h * w * c, f * c, f


def train_tta_seed(config, kind, dims, rng, given_targets):
    n_in, weights, channels = tta_shape(kind, dims)
    out = bytes([config, rng.randrange(-8, 8) & 0xFF])
    for _ in range(channels):
        # Calibration-like: 2^30 | m >> 2, shift 6..10, the full int8 range.
        out += struct.pack("<I", rng.getrandbits(32)) + bytes([31 + rng.randrange(6, 11), 0, 0, 0, 0])
    out += bytes([1])
    out += b"".join(struct.pack("<i", rng.randrange(-4096, 4096)) for _ in range(channels))
    out += i8b(rng.randrange(-64, 64) for _ in range(weights))

    def frame(gain, offset):
        return i8b(max(-128, min(127, int(rng.gauss(0, 30) * gain + offset))) for _ in range(n_in))

    out += bytes([3]) + b"".join(frame(1.0, 0) for _ in range(3))
    out += bytes([1 if given_targets else 0])
    if given_targets:
        for _ in range(channels):
            out += struct.pack("<iI", rng.randrange(-4096, 4096), rng.randrange(1 << 20)) + bytes([8])
    out += bytes([5])  # momentum 2^-5
    flags = [0, 2, 2, 3, 2, 2]
    out += bytes([len(flags) - 1])
    for f in flags:
        out += bytes([f]) + frame(1.6, 20)
    return out


def anomaly_samples(rng, centers, spread, count=8):
    out = bytes([count - 1])
    for k in range(count):
        center = centers[k % len(centers)]
        far = 60 if k == count - 1 else 0
        out += i8b(max(-128, min(127, v + rng.randrange(-spread, spread + 1) + far)) for v in center)
    return out


def train_anomaly_seed(config, kind, dims, rng, variant):
    f, k = dims
    out = bytes([config])
    centers = [[rng.randrange(-80, 80) for _ in range(f)] for _ in range(k)]
    if kind == "kmeans":
        out += i8b(v for c in centers for v in c)
        out += b"".join(struct.pack("<I", (1 << 32) // (f * 64) if j != 1 or variant == 0 else 0) for j in range(k))
        out += bytes([variant & 1])
        if variant & 1:
            out += b"".join(struct.pack("<H", rng.randrange(64, 1024)) for _ in range(f))
        return out + anomaly_samples(rng, centers, 8)
    if kind == "trainer":
        ops = []

        def op(kind_byte, x, parameter=0):
            ops.append(bytes([kind_byte]) + i8b(x) + struct.pack("<H", parameter))

        def sample(spread=6):
            c = centers[rng.randrange(k)]
            return [max(-128, min(127, v + rng.randrange(-spread, spread + 1))) for v in c]

        if variant:
            op(4, sample(), 0)  # plain Euclidean distance
        op(5, sample(), 12)  # maximum count 12
        for _ in range(22):
            op(0, sample())
        op(7, sample())
        for _ in range(12):
            op(3, sample())
        op(0, sample())  # frozen: ignored
        op(7, [max(-128, min(127, v + 50)) for v in sample()])
        op(6, sample())
        op(3, sample())  # calibrate with nothing seeded
        op(7, sample())
        return out + bytes([len(ops)]) + b"".join(ops)
    if kind == "diag":
        out += i8b(v for c in centers for v in c)
        out += b"".join(struct.pack("<I", (1 << 24) // (2 * rng.randrange(4, 200))) for _ in range(k * f))
        out += b"".join(struct.pack("<i", rng.randrange(0, 4000)) for _ in range(k))
        return out + anomaly_samples(rng, centers, 10)
    if kind == "gaussian":
        s = 10
        sigma = 8.0
        rows = []
        for c in centers:
            whitening = []
            for i in range(f):
                for j in range(i + 1):
                    whitening.append(int(round((1 << s) / sigma)) if i == j else rng.randrange(-8, 9))
            rows.append(whitening)
        for whitening in rows:
            out += b"".join(struct.pack("<h", v) for v in whitening)
        for c, whitening in zip(centers, rows):
            offsets = []
            at = 0
            for i in range(f):
                offsets.append(sum(whitening[at + j] * c[j] for j in range(i + 1)))
                at += i + 1
            out += b"".join(struct.pack("<i", o) for o in offsets)
        out += bytes([2 * s - 7] * k)
        out += b"".join(struct.pack("<i", rng.randrange(0, 2000)) for _ in range(k))
        return out + anomaly_samples(rng, centers, 10)
    # Builders: a fit in real units on a grid of scale 0.05, zero point 3.
    scale, zp = 0.05, 3
    out += b"".join(struct.pack("<h", int(round((v - zp) * scale * 64))) for c in centers for v in c)
    if kind == "diag_build":
        out += b"".join(struct.pack("<H", rng.randrange(1, 200)) for _ in range(k * f))
    else:
        for _ in range(k):
            for i in range(f):
                for j in range(f):
                    v = rng.uniform(1.5, 3.0) if i == j else rng.uniform(-0.3, 0.3)
                    out += struct.pack("<h", int(round(v * 256)))
    out += bytes(rng.randrange(40, 256) for _ in range(k))
    out += struct.pack("<H", int(scale * 4096) - 1) + bytes([zp, 16 if kind == "diag_build" else 3])
    return out + anomaly_samples(rng, centers, 10)


def train_reconstruction_seed(config, bits, n, rng, variant):
    """Variant 0: a copy within a few steps; 1: unrelated values and a sum on
    the edge of the saturation."""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    code = "<b" if bits == 8 else "<h"
    s_in, s_out = (1 / 255, 1 / 256) if variant == 0 else (0.05, 0.03)
    m = int((1 << 20) * s_in / s_out + 0.5)
    zx, zy = (lo, lo) if variant == 0 else (5, -7)
    x = [rng.randint(lo, hi) for _ in range(n)]
    if variant == 0:
        y = [max(lo, min(hi, (((v - zx) * m) >> 20) + zy + rng.randint(-3, 3))) for v in x]
    else:
        y = [rng.randint(lo, hi) for _ in range(n)]
    out = bytes([config]) + struct.pack("<I", m - 1)
    out += b"".join(struct.pack(code, v) for v in [zx, zy] + x + y)
    count = 64
    total = (count << (24 if bits == 8 else 32)) - variant
    return out + struct.pack("<QI", total // (1 if variant else 900), count) + struct.pack("<ff", s_in, s_out)


def train_seeds():
    rng = random.Random(0x5EED0060)
    seeds = {}
    config = 0
    for kind, vt, dims in TRAIN_LAYERS:
        name = f"{kind}_{vt}_" + "x".join(map(str, dims))
        seeds[name] = train_layer_seed(config, kind, vt, dims, rng, False)
        if kind == "dense":
            # A large rate, so weights and biases saturate.
            seeds[name + "_big"] = train_layer_seed(config, kind, vt, dims, rng, True)
        config += 1
    for kind, vt, dims in TRAIN_POOLS:
        name = f"{kind}pool_{vt}_" + "x".join(map(str, dims[:3]))
        seeds[name] = train_pool_seed(config, kind, vt, dims, rng, False)
        if kind == "max":
            seeds[name + "_raw"] = train_pool_seed(config, kind, vt, dims, rng, True)
        config += 1
    for kind, step, dims in TRAIN_TTAS:
        for given in (False, True):
            name = f"tta_{kind}_{step}_" + "x".join(map(str, dims)) + ("_given" if given else "")
            seeds[name] = train_tta_seed(config, kind, dims, rng, given)
        config += 1
    for kind, dims in TRAIN_ANOMALIES:
        for variant in (0, 1):
            seeds[f"{kind}_{dims[0]}x{dims[1]}_{variant}"] = train_anomaly_seed(config, kind, dims, rng, variant)
        config += 1
    for bits, n in TRAIN_RECONSTRUCTIONS:
        for variant in (0, 1):
            seeds[f"reconstruction_int{bits}_{n}_{variant}"] = train_reconstruction_seed(config, bits, n, rng, variant)
        config += 1
    assert config == TRAIN_CONFIGS
    return seeds
# kConfigs in harness/fuzz_ops.cpp, in the same order.
OPS = (
    [("add", n, n) for n in (1, 37, 255, 256, 300)]
    + [("add", 12, 3), ("add", 256, 16), ("add", 300, 1), ("add", 64, 64)]
    + [("add", n, n) for n in (1, 37, 256, 700)]
    + [("add", 12, 4), ("add", 12, 4), ("add", 512, 8), ("add", 256, 256)]
    + [("mul", 1, 1), ("mul", 37, 37), ("mul", 300, 300), ("mul", 12, 3), ("mul", 256, 1)]
    + [("prelu", 1, 1), ("prelu", 48, 8), ("prelu", 30, 30), ("prelu", 64, 1)]
    + [("pick", 16, 16), ("pick", 16, 16), ("pick", 24, 4), ("pick", 24, 1)]
    + [("tensor", o * a * i) for _ in range(2) for o, a, i in ((1, 1, 1), (3, 5, 4), (2, 128, 3 if _ == 0 else 2))]
    + [("concat", h * w, ca, cb) for h, w, ca, cb in ((2, 3, 4, 5), (1, 1, 1, 1), (4, 4, 8, 3))]
    + [("cslice", 6, 3, 8), ("cslice", 4, 1, 1), ("cslice_rq", 6, 3, 8), ("cslice_rq", 9, 4, 4)]
    + [("pad", 3 * 4 * 2), ("pad", 1), ("pad", 2 * 2 * 3)]
    + [("tensor", 2 * 7 * 3), ("tensor", 5), ("tensor", 4 * 9 * 2)]
    + [("tensor", 120), ("tensor", 120), ("tensor", 42)]
    + [("nearest", 4, 5, 3, 7, 2), ("nearest", 1, 1, 2, 3, 3), ("nearest", 6, 6, 1, 6, 6)]
    + [("tensor", h * w * c) for h, w, c in ((2, 2, 1), (4, 5, 3), (5, 4, 2), (3, 7, 2), (1, 1, 3), (6, 6, 1))]
    + [("matmul", b, m, k, n, lb, rb) for b, m, k, n, lb, rb in (
        (1, 1, 1, 1, 0, 0), (2, 3, 5, 4, 0, 0), (2, 3, 5, 4, 0, 0), (2, 3, 5, 4, 0, 0), (2, 3, 5, 4, 0, 0),
        (3, 2, 7, 3, 1, 0), (3, 2, 7, 3, 0, 1), (1, 4, 300, 2, 0, 0))]
    # (int4 or palette, input size, weights, output channels, taps; palette: bits, per channel, stride)
    + [("int4", i, i * o, o, i) for i, o in ((3, 2), (16, 10), (64, 5), (33, 7))]
    + [("int4", h * w * c, f * kh * kw * c, f, kh * kw * c) for h, w, c, kh, kw, f in (
        (6, 6, 2, 3, 3, 4), (5, 5, 8, 3, 3, 16), (4, 4, 16, 3, 3, 8), (3, 5, 40, 1, 3, 10), (5, 4, 3, 3, 3, 41))]
    + [("int4", h * w * c, c * kh * kw, c, kh * kw) for h, w, c, kh, kw in (
        (6, 6, 4, 3, 3), (8, 8, 40, 5, 6), (5, 7, 3, 2, 3))]
    + [("pack4", n) for n in (1, 7, 32)]
    + [("palette", i, i * o, o, i, bits, pc, stride) for i, o, bits, pc, stride in (
        (3, 2, 1, 1, 2), (16, 8, 3, 1, 8), (17, 5, 3, 0, 6), (33, 7, 7, 1, 128), (5, 3, 4, 1, 11),
        (1100, 2, 2, 1, 4))]
    + [("palette", h * w * c, f * kh * kw * c, f, kh * kw * c, bits, pc, stride)
       for h, w, c, kh, kw, f, bits, pc, stride in (
        (6, 6, 2, 3, 3, 4, 3, 1, 8), (4, 4, 8, 1, 1, 8, 4, 1, 16), (5, 7, 3, 2, 3, 5, 1, 0, 2),
        (8, 8, 16, 3, 3, 8, 5, 1, 32))]
    + [("palette", h * w * c, c * kh * kw, c, kh * kw, bits, pc, stride)
       for h, w, c, kh, kw, bits, pc, stride in (
        (6, 6, 4, 3, 3, 2, 1, 4), (5, 4, 7, 3, 2, 6, 0, 50), (5, 5, 130, 3, 3, 3, 1, 5))]
    + [("ppack", n, bits) for n, bits in ((9, 3), (16, 7), (5, 1))]
)


def requantizer(rng, shift, relu=False):
    """readRq's 9 bytes: a multiplier in [2^30, 2^31) and a shift -31..31."""
    return struct.pack("<IBbBbb", rng.randrange(1 << 32), shift + 31, rng.randrange(-16, 17), int(relu), -128, 127)


def i8s(rng, n, lo=-128, hi=127):
    return bytes(rng.randrange(lo, hi + 1) & 0xFF for _ in range(n))


def packed_palette(rng, n, bits, stride):
    if stride == 1 << bits:
        value, have = 0, 0
        for _ in range(n):
            value = (value << bits) | rng.randrange(stride)
            have += bits
        pad = -have % 8
        return (value << pad).to_bytes((have + pad) // 8, "big")
    return bytes(rng.randrange(stride) for _ in range(n))


def op_seed(config, op, rng):
    kind = op[0]
    data = bytearray([config, 1 | ((config % 3) << 1)])
    if kind == "add":
        _, n, nb = op
        data += struct.pack("<bbB", rng.randrange(-20, 21), rng.randrange(-20, 21), 20)
        for _ in range(2):
            data += struct.pack("<IB", rng.randrange(1 << 32), rng.randrange(3))
        data += requantizer(rng, 19 + rng.randrange(2), relu=config % 5 == 4)
        data += i8s(rng, n) + i8s(rng, nb)
    elif kind == "mul":
        _, n, nb = op
        data += struct.pack("<bb", rng.randrange(-8, 9), rng.randrange(-8, 9)) + requantizer(rng, 8)
        data += i8s(rng, n) + i8s(rng, nb)
    elif kind == "prelu":
        _, n, nb = op
        data += struct.pack("<bb", rng.randrange(-8, 9), rng.randrange(-8, 9))
        data += requantizer(rng, 1) + requantizer(rng, 8)
        data += i8s(rng, n) + i8s(rng, nb, 0, 64)
    elif kind == "pick":
        _, n, nb = op
        data += i8s(rng, n) + i8s(rng, nb)
    elif kind == "tensor":
        data += i8s(rng, op[1])
    elif kind == "concat":
        _, pixels, ca, cb = op
        data += struct.pack("<bb", rng.randrange(-8, 9), rng.randrange(-8, 9))
        data += requantizer(rng, 1) + requantizer(rng, 2)
        data += i8s(rng, pixels * ca) + i8s(rng, pixels * cb)
    elif kind in ("cslice", "cslice_rq"):
        _, pixels, ci, c = op
        if kind == "cslice_rq":
            data += struct.pack("<b", rng.randrange(-8, 9)) + requantizer(rng, 1)
        data += i8s(rng, pixels * c) + i8s(rng, pixels * ci)
    elif kind == "pad":
        data += i8s(rng, 1 + op[1])
    elif kind == "nearest":
        _, h, w, c, oh, ow = op
        data += struct.pack(f"<{oh}H", *[y * h // oh for y in range(oh)])
        data += struct.pack(f"<{ow}H", *[x * w // ow for x in range(ow)])
        data += i8s(rng, h * w * c)
    elif kind == "matmul":
        _, b, m, k, n, lb, rb = op
        data += struct.pack("<bb", rng.randrange(-8, 9), rng.randrange(-8, 9))
        data += requantizer(rng, 7 + math.ceil(math.log2(k)) if k > 1 else 7)
        data += i8s(rng, (1 if lb else b) * m * k) + i8s(rng, (1 if rb else b) * k * n)
    elif kind in ("int4", "palette"):
        _, inputs, weights, channels, taps = op[:5]
        shift = 3 + math.ceil(math.log2(taps) / 2) if kind == "int4" else 5 + math.ceil(math.log2(taps) / 2)
        data += struct.pack("<b", rng.randrange(-8, 9))
        for _ in range(channels):
            data += requantizer(rng, shift)
        data += struct.pack(f"<{channels}i", *[rng.randrange(-2000, 2001) for _ in range(channels)])
        if kind == "int4":
            data += bytes((rng.randrange(-7, 8) & 15) | ((rng.randrange(-7, 8) & 15) << 4)
                          for _ in range((weights + 1) // 2))
        else:
            bits, per_channel, stride = op[5:]
            data += packed_palette(rng, weights, bits, stride)
            data += i8s(rng, (channels if per_channel else 1) * stride)
        data += i8s(rng, inputs)
    elif kind == "pack4":
        data += i8s(rng, op[1], -8, 7)
    elif kind == "ppack":
        _, n, bits = op
        data += bytes(rng.randrange(1 << bits) for _ in range(n))
    else:
        raise ValueError(kind)
    return bytes(data)


def ops_seeds():
    rng = random.Random(0x5EED0070)
    return {f"op_{config:03d}_{op[0]}": op_seed(config, op, rng) for config, op in enumerate(OPS)}
# The configurations of kConfigs (fuzz_int16x8.cpp) and CONFIGS (int16x8.rs),
# in order. A layer with weights is ("w", accumulator bits, requantizers,
# biases, weights, inputs).
def _window(n, pad, extent, stride):
    return (n + pad - extent) // stride + 1


def _conv(acc, per_channel, h, w, c, kh, kw, sh, sw, f, pt, pb, pl, pr):
    return ("w", acc, f if per_channel else 1, f, f * kh * kw * c, h * w * c)


def _dense(acc, per_channel, n_in, n_out):
    return ("w", acc, n_out if per_channel else 1, n_out, n_in * n_out, n_in)


def _depthwise(acc, h, w, c, kh, kw, *_):
    return ("w", acc, c, c, c * kh * kw, h * w * c)


_CONVS64 = [(5, 6, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1), (7, 7, 1, 3, 2, 2, 1, 3, 2, 0, 1, 1),
            (4, 4, 9, 1, 1, 1, 1, 5, 0, 0, 0, 0), (6, 5, 2, 2, 3, 2, 2, 6, 0, 1, 2, 0),
            (7, 7, 2, 3, 3, 1, 1, 3, 0, 0, 0, 0), (2, 2, 1, 2, 2, 1, 1, 2, 2, 2, 2, 2)]
_POOLS = [(6, 6, 3, 2, 2, 2, 2, 0, 0, 0, 0), (7, 5, 2, 3, 2, 2, 1, 0, 0, 0, 0), (7, 5, 2, 3, 3, 2, 2, 1, 1, 1, 1),
          (6, 9, 3, 3, 3, 2, 2, 0, 1, 0, 1), (5, 4, 2, 2, 3, 1, 1, 1, 0, 2, 0)]
INT16X8_CONFIGS = (
    [("rq", 64), ("rq", 32)]
    + [_dense(64, False, *s) for s in [(1, 1), (7, 5), (64, 10), (300, 3)]]
    + [_dense(64, True, *s) for s in [(1, 1), (16, 10), (33, 5)]]
    + [_conv(64, pc, *s) for s in _CONVS64 for pc in (False, True)]
    + [_conv(64, True, 5, 17, 3, 5, 17, 1, 1, 3, 0, 0, 0, 0), _conv(64, True, 4, 4, 16, 4, 4, 1, 1, 2, 0, 0, 0, 0),
       _conv(64, False, 9, 9, 4, 9, 9, 1, 1, 2, 0, 0, 0, 0)]
    + [_depthwise(64, *s) for s in [(6, 5, 3, 3, 3), (8, 8, 4, 5, 5), (3, 3, 4, 3, 3), (15, 17, 1, 15, 17),
                                    (16, 16, 1, 16, 16), (17, 18, 2, 17, 17)]]
    + [("max", h * w * c) for h, w, c, *_ in _POOLS]
    + [("avg", h * w * c) for h, w, c, *_ in _POOLS]
    + [("avg", h * w * c) for h, w, c in [(4, 5, 3), (1, 1, 6), (16, 16, 2)]]
    + [_dense(32, False, 7, 5), _dense(32, False, 300, 3), _dense(32, True, 1, 1), _dense(32, True, 16, 10),
       _conv(32, False, 5, 6, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1), _conv(32, True, 5, 6, 3, 3, 3, 1, 1, 4, 1, 1, 1, 1),
       _conv(32, False, 7, 7, 1, 3, 2, 2, 1, 3, 2, 0, 1, 1), _conv(32, True, 9, 9, 4, 9, 9, 1, 1, 2, 0, 0, 0, 0),
       _depthwise(32, 6, 5, 3, 3, 3), _depthwise(32, 17, 18, 2, 17, 17)]
    + [("add", n) for n in (257, 15, 24)]
    + [("lut",), ("act",)]
    + [("softmax16", n) for n in (1, 2, 10, 300)]
    + [("softmax8", n) for n in (1, 2, 10, 100, 511)]
    + [("lstm", i, h) for i, h in [(1, 1), (3, 4), (6, 10), (10, 8), (16, 16)]]
    + [("svdf", wide, i, u, r, m) for wide in (True, False)
       for i, u, r, m in [(1, 1, 1, 1), (12, 5, 2, 6), (40, 8, 1, 8), (7, 3, 3, 4)]]
)


def _rq16(rng, wide_acc, shift, full=True):
    """A requantizer as calibration writes one: 2^30 plus 30 random bits."""
    shift_byte = shift & 0xFF if wide_acc else shift + 31
    zero_point = 0 if rng.randrange(2) else rng.randrange(-4000, 4001)
    return struct.pack("<IBhBhh", rng.randrange(1 << 32), shift_byte, zero_point, 0 if full else 1, -32768, 32767)


def _i16s(rng, n, bits=16):
    return struct.pack(f"<{n}h", *[rng.randrange(-(1 << (bits - 1)), 1 << (bits - 1)) for _ in range(n)])


def _i8s(rng, n, lo=-128, hi=127):
    return bytes(rng.randrange(lo, hi + 1) & 0xFF for _ in range(n))


def _weighted_seed(rng, config, acc, n_rq, n_bias, n_weights, n_in, zero):
    data = bytearray([config, 1])
    data += struct.pack("<h", 0 if zero else rng.randrange(-2000, 2001))
    for k in range(n_rq):
        # int16 times int8 products sum to about 2^22 a window: shifts 8 to 16.
        data += _rq16(rng, acc == 64, 8 + rng.randrange(9), k % 3 != 2)
    for _ in range(n_bias):
        if acc == 64:
            data += struct.pack("<QB", rng.randrange(1 << 64), 40 + rng.randrange(8))
        else:
            data += struct.pack("<IB", rng.randrange(1 << 32), 8 + rng.randrange(8))
    data += _i8s(rng, n_weights)
    data += _i16s(rng, n_in, 15)
    return bytes(data)


def _sigmoid_table():
    # buildQSigmoidLUT16-like: input scale 1/4096, output 1/32768, on the knots.
    return [clamp16(round(32768 / (1 + math.exp(-((-32768 + 128 * i) / 4096))))) for i in range(513)]


def _lstm_seed(rng, config, n_in, hidden, from_input):
    data = bytearray([config])
    data += _i8s(rng, 4 * hidden * n_in, -127, 127) + _i8s(rng, 4 * hidden * hidden, -127, 127)
    data += struct.pack(f"<{4 * hidden}i", *[rng.randrange(-20000, 20001) for _ in range(4 * hidden)])
    data += _i8s(rng, 2)
    for _ in range(8):  # per gate: input, then recurrent (shifts -1 to 5)
        data += struct.pack("<IB", rng.randrange(1 << 32), 31 + rng.randrange(-1, 6))
    p = rng.randrange(-15, -8)
    data += struct.pack("<IB", rng.randrange(1 << 32), 31 + 14 + rng.randrange(2))
    data += struct.pack("<IB", rng.randrange(1 << 32), 31 + 29 + p + rng.randrange(2))
    left = 12 + p
    data += struct.pack("<IB", (3 << left) if left >= 0 else 3, 0 if left >= 0 else -left)
    data += struct.pack("<IB", rng.randrange(1 << 32), 31 + rng.randrange(21, 25))
    data += struct.pack("<I", rng.randrange(1000, 20001) if from_input else 0)
    data += bytes([from_input, 7])
    data += _i8s(rng, hidden) + _i16s(rng, hidden)
    data += _i8s(rng, 8 * n_in)
    return bytes(data)


def _svdf_seed(rng, config, wide, n_in, units, rank, memory, from_input):
    filters = units * rank
    data = bytearray([config])
    data += _i8s(rng, filters * n_in, -127, 127)
    if wide:
        data += struct.pack(f"<{filters * memory}h", *[rng.randrange(-2047, 2048) for _ in range(filters * memory)])
    else:
        data += _i8s(rng, filters * memory, -127, 127)
    data += struct.pack(f"<{units}i", *[rng.randrange(-50000, 50001) for _ in range(units)])
    data += _i8s(rng, 1)
    data += struct.pack("<I", 0 if wide else rng.randrange(-40, 41) & 0xFFFFFFFF)
    data += _i8s(rng, 1)
    data += struct.pack("<IB", rng.randrange(1 << 32), 31 + (rng.randrange(-1, 5) if wide else rng.randrange(5, 11)))
    data += struct.pack("<IB", rng.randrange(1 << 32), 31 + (rng.randrange(16, 22) if wide else rng.randrange(4, 10)))
    data += bytes([from_input, 7])
    data += _i16s(rng, filters * memory) if wide else _i8s(rng, filters * memory)
    data += _i8s(rng, 8 * n_in)
    return bytes(data)


def int16x8_seed(rng, config, kind, variant):
    head = kind[0]
    if head == "rq":
        data = bytearray([config, 31])
        for _ in range(32):
            if kind[1] == 64:
                data += _rq16(rng, True, rng.randrange(-2, 16) if variant else rng.randrange(-20, 50), variant == 1)
                data += struct.pack("<QB", rng.randrange(1 << 64), rng.randrange(12, 40))
            else:
                data += _rq16(rng, False, rng.randrange(-3, 20), variant == 1)
                data += struct.pack("<IB", rng.randrange(1 << 32), rng.randrange(0, 12))
        return bytes(data)
    if head == "w":
        _, acc, n_rq, n_bias, n_weights, n_in = kind
        return _weighted_seed(rng, config, acc, n_rq, n_bias, n_weights, n_in, variant == 0)
    if head == "max":
        return bytes([config]) + _i16s(rng, kind[1])
    if head == "avg":
        lo, hi = ((-32768, 32767), (-9000, 12000))[variant]
        return bytes([config]) + struct.pack("<hh", lo, hi) + _i16s(rng, kind[1])
    if head == "add":
        n = kind[1]
        data = bytearray([config])
        if variant == 0:
            # TFLite's int16 ADD: zero points 0, left shift 15, input a halved
            # exactly (2^30, shift 0), b rescaled, output shift 15ish.
            data += struct.pack("<hhB", 0, 0, 15)
            data += struct.pack("<IBIB", 0, 0, rng.randrange(1 << 32), rng.randrange(0, 4))
            data += _rq16(rng, False, 14 + rng.randrange(3))
        else:
            data += struct.pack("<hhB", rng.randrange(-100, 101), rng.randrange(-100, 101), 10 + rng.randrange(5))
            data += struct.pack("<IBIB", rng.randrange(1 << 32), rng.randrange(4), rng.randrange(1 << 32),
                                rng.randrange(4))
            data += _rq16(rng, False, rng.randrange(-2, 18), False)
        data += bytes([variant])
        return bytes(data + _i16s(rng, 2 * n))
    if head == "lut":
        table = _sigmoid_table() if variant == 0 else [rng.randrange(-32768, 32768) for _ in range(513)]
        return bytes([config]) + i16s(table) + bytes([63]) + _i16s(rng, 64)
    if head == "act":
        data = bytearray([config, 63])
        for k in range(64):
            data += struct.pack("<BhIB", k % 2, rng.randrange(-32768, 32768),
                                (3, 6, 1, 32767)[k % 4] if variant == 0 else rng.randrange(1, 32768),
                                0 if variant == 0 else rng.randrange(31))
        return bytes(data)
    if head == "softmax16":
        n = kind[1]
        return (bytes([config]) + struct.pack("<IBB", (1 << 30) + rng.randrange(1 << 30), 31 + rng.randrange(-1, 3),
                                              variant) + _i16s(rng, n))
    if head == "softmax8":
        n = kind[1]
        diff_min = rng.randrange(100, 300) if variant == 0 else 0x80000000 | rng.randrange(1 << 31)
        return (bytes([config]) + struct.pack("<IBI", (1 << 30) + rng.randrange(1 << 30), 20 + rng.randrange(4),
                                              diff_min) + _i8s(rng, n))
    if head == "lstm":
        return _lstm_seed(rng, config, kind[1], kind[2], variant)
    if head == "svdf":
        return _svdf_seed(rng, config, *kind[1:], variant)
    raise ValueError(kind)


def int16x8_seeds():
    rng = random.Random(0x5EED0080)
    seeds = {}
    for config, kind in enumerate(INT16X8_CONFIGS):
        for variant in range(2):
            seeds[f"{config:02d}_{kind[0]}_{variant}"] = int16x8_seed(rng, config, kind, variant)
    return seeds


# fuzz_heads.cpp's kConfigs, in order. Value types: q16, q8, f32, f64.
HEAD_TREES = [("i8", "i8", 7, 3), ("u8", "u8", 15, 4), ("i16", "i16", 31, 8)]
HEAD_GBDTS = [("i8", "i8", 4, 3, 15, 4), ("u8", "u8", 6, 1, 21, 5), ("i16", "i16", 10, 5, 40, 8),
              ("i16", "i8", 3, 2, 9, 2)]
HEAD_DENSES = [("q16", 4, 3), ("q16", 3, 2), ("q16", 1, 1), ("q8", 4, 3), ("q8", 5, 4), ("f64", 4, 3),
               ("f32", 3, 5), ("f64", 2, 2), ("f32", 6, 3)]
HEAD_PROTOTYPES = [("q16", 3, 4), ("q16", 4, 3), ("q8", 3, 3), ("q8", 2, 5), ("f64", 3, 3), ("f32", 4, 2)]
HEAD_SCHEDULES = ["q16", "q8", "q16", "q16", "q8"]
HEAD_STOPPINGS = ["f32", "f64"]
# (value type, layer sizes, learning rate)
HEAD_MLPS = [("q16", [2, 4, 4, 1], 0.25), ("q8", [4, 8, 6, 3], 0.25), ("q16", [2, 4, 1], 1 / 32),
             ("q16", [2, 4, 4, 1], 1 / 64)]


def storage(kind, v):
    return struct.pack({"i8": "<b", "u8": "<B", "i16": "<h"}[kind], v)


def storage_value(kind, rng):
    return {"i8": rng.randint(-128, 127), "u8": rng.randint(0, 255), "i16": rng.randint(-2000, 2000)}[kind]


def head_value(kind, x, raw=False):
    """x as the harness reads a value of type `kind`."""
    if kind == "q16":
        return struct.pack("<i", max(-2**31, min(2**31 - 1, round(x * 65536))))
    if kind == "q8":
        return struct.pack("<h", max(-32768, min(32767, round(x * 256))))
    if raw:
        return struct.pack("<f" if kind == "f32" else "<d", x)
    return struct.pack("<i", max(-2**31, min(2**31 - 1, round(x * 65536))))


def tree_pool(nodes, features, thresh, rng, leaf_range, cyclic):
    """A heap-ordered pool: node k splits to 2k + 1 and 2k + 2 while both
    exist, the rest are leaves."""
    out = b""
    for k in range(nodes):
        if 2 * k + 2 < nodes:
            left, right = 2 * k + 1, 2 * k + 2
            if cyclic and 2 * k + 4 >= nodes:
                right = 0
            out += struct.pack("<h", k % features) + storage(thresh, storage_value(thresh, rng) // 2)
            out += struct.pack("<hhi", left, right, 0)
        else:
            out += struct.pack("<h", -1) + storage(thresh, 0) + struct.pack("<hhi", 0, 0, rng.randint(-leaf_range,
                                                                                                    leaf_range))
    return out


def tree_seed(config, kind, rng, cyclic):
    inp, thresh, nodes, features = kind
    data = bytes([config]) + tree_pool(nodes, features, thresh, rng, 1000, cyclic)
    data += bytes([7])
    for _ in range(8):
        data += b"".join(storage(inp, storage_value(inp, rng)) for _ in range(features))
        data += struct.pack("<HB", rng.randrange(nodes), rng.choice([0, 1, 3, 255]))
    return data


def gbdt_seed(config, kind, rng, cyclic):
    inp, thresh, trees, classes, nodes, features = kind
    data = bytes([config]) + tree_pool(nodes, features, thresh, rng, 5000, cyclic)
    internal = max(1, (nodes - 1) // 2)
    data += b"".join(struct.pack("<H", rng.randrange(internal)) for _ in range(trees))
    data += b"".join(struct.pack("<H", t % classes) for t in range(trees))
    data += bytes([1]) + b"".join(struct.pack("<i", rng.randint(-100, 100)) for _ in range(classes))
    data += bytes([7])
    for _ in range(8):
        data += b"".join(storage(inp, storage_value(inp, rng)) for _ in range(features))
    return data


def dense_seed(config, kind, rng, raw):
    v, n_in, n_out = kind
    val = lambda x: head_value(v, x, raw)
    data = bytes([config, 1 if raw else 0])
    data += b"".join(val(rng.uniform(-0.5, 0.5)) for _ in range(n_in * n_out))
    data += b"".join(val(0.0) for _ in range(n_out))
    data += val(1 / 16)
    ops = [1, 1 | 0x80, 2, 2 | 0x80, 3, 0, 4, 1, 7, 1, 0, 6, 0, 5, 0, 1]
    data += bytes([len(ops)])
    for op in ops:
        data += bytes([op])
        kind_ = op % 8
        if kind_ == 1:
            data += bytes([rng.randrange(n_out + 1)])
        if kind_ in (0, 1, 2, 3):
            data += b"".join(val(rng.uniform(-1, 1)) for _ in range(n_in))
        if kind_ in (2, 3):
            hot = rng.randrange(n_out)
            data += b"".join(val(1.0 if o == hot else 0.0) for o in range(n_out))
        if kind_ == 4:
            data += b"".join(val(rng.uniform(-8, 8)) for _ in range(n_out))
        if kind_ == 6:
            data += b"".join(val(rng.uniform(-0.5, 0.5)) for _ in range(n_in * n_out + n_out))
        if kind_ == 7:
            data += val(1 / 8)
    return data


def prototype_seed(config, kind, rng, raw):
    v, n_in, classes = kind
    val = lambda x: head_value(v, x, raw)
    centers = [[rng.uniform(-2, 2) for _ in range(n_in)] for _ in range(classes)]
    ops = []
    for _ in range(12):
        c = rng.randrange(classes)
        ops.append(bytes([0, c]) + b"".join(val(x + rng.uniform(-0.3, 0.3)) for x in centers[c]))
    ops.append(bytes([4]) + b"".join(val(x) for x in centers[0]))
    ops.append(bytes([2]) + struct.pack("<H", 3))
    ops.append(bytes([3, classes - 1]) + b"".join(val(x) for x in centers[0]) + struct.pack("<H", 9))
    ops.append(bytes([6]))
    ops.append(bytes([1, 0]))
    ops.append(bytes([4]) + b"".join(val(x) for x in centers[-1]))
    ops.append(bytes([2]) + struct.pack("<H", 0))
    ops.append(bytes([0, 0]) + b"".join(val(x) for x in centers[0]))
    ops.append(bytes([6]))
    return bytes([config, 1 if raw else 0, len(ops)]) + b"".join(ops)


def schedule_seed(config, v, rng):
    ops = []
    error = 2.0
    for k in range(40):
        kind = k % 4 if k < 36 else 1
        if kind in (0, 3):
            ops.append(bytes([kind]) + head_value(v, rng.uniform(0.01, 0.5)))
        elif kind == 1:
            error = error * 0.8 if k < 20 else error
            ops.append(bytes([1]) + head_value(v, error))
        elif k % 16 == 2:
            ops.append(bytes([2]))
        else:
            ops.append(bytes([1]) + head_value(v, error))
    return bytes([config, len(ops)]) + b"".join(ops)


def stopping_seed(config, v, rng, raw):
    ops = []
    error = 1.0
    for k in range(30):
        if k == 25:
            ops.append(bytes([1]))
            continue
        error = error * 0.7 if k < 10 else error + rng.choice([0.0, 0.1])
        ops.append(bytes([0]) + head_value(v, error, raw))
    ops.append(bytes([0]) + head_value(v, float("nan"), True) if raw else bytes([0]) + head_value(v, 0.0))
    return bytes([config, 1 if raw else 0, len(ops)]) + b"".join(ops)


def sampling_seed(config, rng, total):
    ops = []
    for k in range(60):
        kind = [0, 1, 0, 3][k % 4] if k != 50 else 2
        if kind == 0:
            ops.append(bytes([0]) + struct.pack("<ii", 1000 + k, -k))
        else:
            ops.append(bytes([kind]))
    return bytes([config]) + struct.pack("<II", rng.getrandbits(32), total) + bytes([len(ops)]) + b"".join(ops)


def mlp_seed(config, kind, rng, problem):
    v, sizes, rate = kind
    draws = sum((a + 1) * b for a, b in zip(sizes, sizes[1:])) + sizes[-1]
    data = bytes([config]) + b"".join(head_value(v, rng.uniform(-0.5, 0.5)) for _ in range(draws))
    data += head_value(v, rate) + bytes([5])
    for _ in range(6):
        if sizes[0] == 2:
            a, b = rng.randrange(2), rng.randrange(2)
            data += head_value(v, a) + head_value(v, b) + head_value(v, a ^ b if problem else 1 - (a ^ b))
        else:
            x = [rng.random() for _ in range(sizes[0])]
            sums = [x[0] + x[1], x[2] + x[3], x[0] + x[3]]
            best = sums.index(max(sums)) if problem else 0
            data += b"".join(head_value(v, xi) for xi in x)
            data += b"".join(head_value(v, 1.0 if o == best else 0.0) for o in range(sizes[-1]))
    return data


def heads_seeds():
    rng = random.Random(0x5EED0090)
    seeds = {}
    config = 0
    for kind in HEAD_TREES:
        for cyclic in (False, True):
            seeds[f"tree_{kind[2]}_{kind[3]}_{'cyclic' if cyclic else 'balanced'}"] = tree_seed(config, kind, rng,
                                                                                               cyclic)
        config += 1
    for kind in HEAD_GBDTS:
        for cyclic in (False, True):
            seeds[f"gbdt_{kind[2]}_{kind[3]}_{kind[4]}_{'cyclic' if cyclic else 'balanced'}"] = gbdt_seed(
                config, kind, rng, cyclic)
        config += 1
    for kind in HEAD_DENSES:
        for raw in (False, True):
            if raw and kind[0] not in ("f32", "f64"):
                seeds[f"dense_{config}_{kind[0]}_{kind[1]}x{kind[2]}_b"] = dense_seed(config, kind, rng, False)
                continue
            seeds[f"dense_{config}_{kind[0]}_{kind[1]}x{kind[2]}_{'raw' if raw else 'a'}"] = dense_seed(
                config, kind, rng, raw)
        config += 1
    for kind in HEAD_PROTOTYPES:
        for second in (False, True):
            raw = second and kind[0] in ("f32", "f64")
            suffix = "raw" if raw else ("b" if second else "a")
            seeds[f"prototype_{config}_{kind[0]}_{kind[1]}x{kind[2]}_{suffix}"] = prototype_seed(config, kind, rng, raw)
        config += 1
    for v in HEAD_SCHEDULES:
        seeds[f"schedule_{config}_{v}"] = schedule_seed(config, v, rng)
        config += 1
    for v in HEAD_STOPPINGS:
        for raw in (False, True):
            seeds[f"stopping_{config}_{v}_{'raw' if raw else 'a'}"] = stopping_seed(config, v, rng, raw)
        config += 1
    for total in (10, 1000):
        seeds[f"sampling_{total}"] = sampling_seed(config, rng, total)
    config += 1
    for kind in HEAD_MLPS:
        for problem in (True, False):
            seeds[f"mlp_{config}_{kind[0]}_{'-'.join(map(str, kind[1]))}_{'learn' if problem else 'flip'}"] = \
                mlp_seed(config, kind, rng, problem)
        config += 1
    assert config == HEAD_CONFIGS
    return seeds


# The number of entries in kConfigs (fuzz_heads.cpp) and CONFIGS (heads.rs).
HEAD_CONFIGS = 34


def main():
    seeds = {"weight_blob": weight_blob_seeds(), "layers": layer_seeds(), "frontends": frontend_seeds(),
             "postprocess": postprocess_seeds(), "train": train_seeds(),
             "ops": ops_seeds(), "int16x8": int16x8_seeds(), "heads": heads_seeds()}
    for harness, files in seeds.items():
        directory = os.path.join(OUT, harness)
        os.makedirs(directory, exist_ok=True)
        for old in os.listdir(directory):
            os.remove(os.path.join(directory, old))
        for name, data in sorted(files.items()):
            with open(os.path.join(directory, name), "wb") as f:
                f.write(data)
        print(f"{harness}: {len(files)} seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
