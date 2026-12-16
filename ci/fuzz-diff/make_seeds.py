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

The weight-blob seeds wrap data/digits_int8.bin and data/digits_qat_int8.bin
(the digits example's blobs) in the harness's input layout, described in
harness/fuzz_weight_blob.cpp.
"""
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


def main():
    seeds = {"weight_blob": weight_blob_seeds(), "layers": layer_seeds()}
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
