#!/usr/bin/env bash
# Differential fuzzing against tinymind (C++).
#
#   scripts/fuzz-diff.sh <harness> [seconds]   fuzz for `seconds` (default 60)
#   scripts/fuzz-diff.sh --replay <harness>    run the seed corpus only
#   scripts/fuzz-diff.sh <harness> <file>...   rerun saved inputs (a crash)
#
# <harness> is qlstm, qgru or qfft1d. One libFuzzer binary holds tinymind
# (C++)'s own fuzz harness (fuzz/fuzz_<harness>.cpp, unmodified) and the Rust
# decoders in tests/fuzz_harness/ (through ci/fuzz-diff); for every input it
# generates, the two digests of the emitted outputs must be equal
# (ci/fuzz-diff/diff_main.cpp). The C++ is built with clang++,
# -fsanitize=fuzzer,address,undefined, as tinymind (C++)'s nightly fuzz run
# builds it; the Rust with overflow checks and debug assertions on, and with
# libFuzzer's coverage instrumentation (stable rustc flags), so both sides
# steer the search.
#
# Seeds: tinymind (C++)'s committed corpus at TINYMIND_DIR (default
# ../tinymind), copied out first so nothing is written there. Inputs the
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
  qlstm | qgru | qfft1d) ;;
  *)
    echo "usage: $0 [--replay] qlstm|qgru|qfft1d [seconds | input files...]" >&2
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
-Cforce-frame-pointers=yes" \
  CARGO_TARGET_DIR="$OUT/cargo" \
  cargo build --release --quiet --manifest-path "$ROOT/ci/fuzz-diff/Cargo.toml"

# The C++ half, linked with the Rust static library.
bin="$work/fuzz_diff_$harness"
"$cxx" -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -O1 -g -std=c++17 \
  -Wall -Wextra -Wpedantic \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 \
  "-DTINYMIND_HARNESS=\"fuzz_$harness.cpp\"" "-DTINYMIND_RS_DIGEST=tinymind_rs_fuzz_$harness" \
  -I"$TINYMIND_DIR/fuzz" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -o "$bin" "$ROOT/ci/fuzz-diff/diff_main.cpp" "$OUT/cargo/release/libfuzz_diff.a" \
  -lpthread -ldl -lm

# Every mode writes a failing input under $work, never to the current
# directory.
if [ ${#files[@]} -gt 0 ]; then
  exec "$bin" -artifact_prefix="$work/" "${files[@]}"
fi

# libFuzzer writes new inputs only to the first corpus directory; the seeds
# are a copy all the same, so the tinymind checkout is never written to.
cp -R "$TINYMIND_DIR/fuzz/corpus/$harness/." "$work/seeds/"

if [ "$replay" = 1 ]; then
  exec "$bin" -runs=0 -artifact_prefix="$work/" "$work/seeds"
fi
exec "$bin" -max_total_time="$seconds" -print_final_stats=1 -artifact_prefix="$work/" \
  "$work/corpus" "$work/seeds"
