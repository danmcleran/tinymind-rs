#!/usr/bin/env bash
# Differential fuzzing against tinymind (C++).
#
#   scripts/fuzz-diff.sh <harness> [seconds]   fuzz for `seconds` (default 60)
#   scripts/fuzz-diff.sh --replay <harness>    run the seeds and the grown
#                                              corpus once, no fuzzing
#   scripts/fuzz-diff.sh <harness> <file>...   rerun saved inputs (a crash)
#
# Environment:
#   FUZZ_JOBS=n       fuzz in n processes (libFuzzer -fork; default: every
#                     core). They share the corpus, so n cores find about n
#                     times as much in the same time.
#   FUZZ_ARCH=i686    build both halves for 32-bit x86 (needs the Rust
#                     target i686-unknown-linux-gnu and 32-bit C and C++
#                     libraries, Debian's g++-multilib). Firmware has a
#                     32-bit usize and size_t; a 64-bit host can hide an
#                     index or length computation that overflows only there.
#   FUZZ_SHAPES=armv6m  build the Rust with --cfg tinymind_armv6m_paths:
#                     the kernels take the code shapes they use on a
#                     Cortex-M0+ (src/lib.rs), which an x86 host never would.
#   FUZZ_CXX, TINYMIND_DIR, FUZZ_DIFF_DIR   see below.
#
# <harness> is one of tinymind (C++)'s harnesses (qlstm, qgru, qfft1d,
# qlayernorm, qattention_softmax, qmha:
# fuzz/fuzz_<harness>.cpp, unmodified, with the Rust decoders in
# tests/fuzz_harness/) or one of this repository's, for ported code tinymind
# (C++) has none for (weight_blob, layers, frontends, postprocess, train,
# ops, int16x8, heads:
# ci/fuzz-diff/harness/fuzz_<harness>.cpp, with its Rust half in
# ci/fuzz-diff/src/). One libFuzzer binary holds the C++ harness and the
# Rust half (through ci/fuzz-diff); for every input it
# generates, the two digests of the emitted outputs must be equal
# (ci/fuzz-diff/diff_main.cpp). The C++ is built with clang++,
# -fsanitize=fuzzer,address,undefined, as tinymind (C++)'s nightly fuzz run
# builds it; the Rust with overflow checks and debug assertions on, and with
# libFuzzer's coverage instrumentation (stable rustc flags), so both sides
# steer the search.
#
# Seeds: tinymind (C++)'s committed corpus at TINYMIND_DIR (default
# ../tinymind), copied out first so nothing is written there, or for this
# repository's harnesses ci/fuzz-diff/corpus/<harness>/ (written by
# ci/fuzz-diff/make_seeds.py). Inputs the
# fuzzer finds go to target/fuzz-diff/<harness>/corpus (kept between runs;
# FUZZ_DIFF_DIR moves it), and a failing input to
# target/fuzz-diff/<harness>/crash-*. What a failure means:
#   "fuzz-diff: tinymind-rs differs"  a real difference: fix the Rust, or
#                                     write up the C++ bug for Dan
#   "runtime error:" (UBSan)          the input left the C++ contract; the
#                                     Rust wraps there (equivalence rule 9)
#   "property failed:"                one of the C++ harness's own checks
#   a Rust panic                      an overflow or assertion in the Rust
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TINYMIND_DIR="$(cd "${TINYMIND_DIR:-$ROOT/../tinymind}" && pwd)"
OUT="${FUZZ_DIFF_DIR:-$ROOT/target/fuzz-diff}"

replay=0
if [ "${1:-}" = "--replay" ]; then
  replay=1
  shift
fi
harness="${1:-}"
shift || true
case "$harness" in
  qlstm | qgru | qfft1d | qlayernorm | qattention_softmax | qmha)
    harness_dir="$TINYMIND_DIR/fuzz"
    seed_dir="$TINYMIND_DIR/fuzz/corpus/$harness"
    ;;
  weight_blob | layers | frontends | postprocess | train | ops | int16x8 | heads)
    harness_dir="$ROOT/ci/fuzz-diff/harness"
    seed_dir="$ROOT/ci/fuzz-diff/corpus/$harness"
    ;;
  *)
    echo "usage: $0 [--replay] qlstm|qgru|qfft1d|qlayernorm|qattention_softmax|qmha|weight_blob|layers|frontends|postprocess|train|ops|int16x8|heads [seconds | input files...]" >&2
    exit 2
    ;;
esac
seconds=60
files=()
if [ $# -eq 1 ] && [[ "$1" =~ ^[0-9]+$ ]]; then
  seconds="$1"
elif [ $# -gt 0 ]; then
  files=("$@")
fi

if [ -n "${FUZZ_CXX:-}" ]; then
  cxx="$FUZZ_CXX"
elif command -v clang++-18 > /dev/null; then
  cxx=clang++-18
else
  cxx=clang++
fi

REF="$(tr -d '[:space:]' < "$ROOT/TINYMIND_REF")"
HEAD="$(git -C "$TINYMIND_DIR" rev-parse HEAD)"
echo "tinymind: $TINYMIND_DIR at ${HEAD:0:7}; TINYMIND_REF ${REF:0:7}; $($cxx --version | head -1)"
if [ "$HEAD" != "$REF" ]; then
  echo "note: fuzzing against tinymind ${HEAD:0:7}, not the pinned ${REF:0:7}"
fi

case "${FUZZ_ARCH:-}" in
  "")
    target=()
    rustlib=release/libfuzz_diff.a
    m32=()
    suffix=""
    ;;
  i686)
    target=(--target i686-unknown-linux-gnu)
    rustlib=i686-unknown-linux-gnu/release/libfuzz_diff.a
    # SSE2 for float arithmetic, as Rust's i686 target uses: clang's -m32
    # default is the x87 unit, whose 80-bit intermediates round differently
    # (the post-processing harness compares float outputs bit for bit).
    m32=(-m32 -msse2 -mfpmath=sse)
    suffix="_i686"
    ;;
  *)
    echo "FUZZ_ARCH must be empty or i686" >&2
    exit 2
    ;;
esac
case "${FUZZ_SHAPES:-}" in
  "") shapes=() ;;
  armv6m)
    shapes=(--cfg tinymind_armv6m_paths)
    suffix="${suffix}_armv6m"
    ;;
  *)
    echo "FUZZ_SHAPES must be empty or armv6m" >&2
    exit 2
    ;;
esac
jobs="${FUZZ_JOBS:-$(nproc)}"

# One corpus per harness, shared by both architectures: an input is bytes,
# and the decoders read it the same way on both.
work="$OUT/$harness"
mkdir -p "$work/corpus" "$work/seeds"

# The Rust half. The sancov flags are the ones cargo-fuzz passes; they are
# stable rustc codegen options, and the clang libFuzzer runtime reads the
# counters they emit.
RUSTFLAGS="-Cpasses=sancov-module \
-Cllvm-args=-sanitizer-coverage-level=4 \
-Cllvm-args=-sanitizer-coverage-inline-8bit-counters \
-Cllvm-args=-sanitizer-coverage-pc-table \
-Cllvm-args=-sanitizer-coverage-trace-compares \
-Cforce-frame-pointers=yes ${shapes[*]}" \
  CARGO_TARGET_DIR="$OUT/cargo$suffix" \
  cargo build --release --quiet "${target[@]}" --manifest-path "$ROOT/ci/fuzz-diff/Cargo.toml"

# The C++ half, linked with the Rust static library.
bin="$work/fuzz_diff_$harness$suffix"
"$cxx" "${m32[@]}" -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -O1 -g -std=c++17 -ffp-contract=off \
  -Wall -Wextra -Wpedantic \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 \
  "-DTINYMIND_HARNESS=\"fuzz_$harness.cpp\"" "-DTINYMIND_RS_DIGEST=tinymind_rs_fuzz_$harness" \
  -I"$harness_dir" -I"$TINYMIND_DIR/fuzz" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -o "$bin" "$ROOT/ci/fuzz-diff/diff_main.cpp" "$OUT/cargo$suffix/$rustlib" \
  -lpthread -ldl -lm

# Every mode writes a failing input under $work, never to the current
# directory, and fails on an input that runs longer than this.
timeout=25
if [ ${#files[@]} -gt 0 ]; then
  exec "$bin" -timeout="$timeout" -artifact_prefix="$work/" "${files[@]}"
fi

# libFuzzer writes new inputs only to the first corpus directory; the seeds
# are a copy all the same, so the tinymind checkout is never written to.
cp -R "$seed_dir/." "$work/seeds/"

if [ "$replay" = 1 ]; then
  echo "replaying $(find "$work/seeds" "$work/corpus" -type f | wc -l) inputs"
  exec "$bin" -runs=0 -timeout="$timeout" -artifact_prefix="$work/" "$work/corpus" "$work/seeds"
fi
# -fork runs the inputs in child processes that report back new coverage;
# a crash in any of them stops the run with the crash file written, as in a
# single process. A hang is a failure too: an input running longer than
# $timeout s stops the run with a timeout-* file (fork mode ignores timeouts
# unless told not to, and libFuzzer's default limit is 20 minutes; the
# slowest legitimate input takes well under a second).
fork=()
if [ "$jobs" -gt 1 ]; then
  fork=(-fork="$jobs" -ignore_timeouts=0)
fi
echo "fuzzing $harness for ${seconds} s in $jobs process(es)"
exec "$bin" "${fork[@]}" -max_total_time="$seconds" -timeout="$timeout" -print_final_stats=1 -artifact_prefix="$work/" \
  "$work/corpus" "$work/seeds"
