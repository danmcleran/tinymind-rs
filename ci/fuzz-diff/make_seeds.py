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


def main():
    seeds = {"weight_blob": weight_blob_seeds(), "layers": layer_seeds(), "frontends": frontend_seeds(),
             "postprocess": postprocess_seeds()}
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
