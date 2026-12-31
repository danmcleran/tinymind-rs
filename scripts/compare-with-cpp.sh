#!/usr/bin/env bash
# Compare this crate with tinymind (the C++ library), bit for bit: build the C++
# examples, sweeps and importer models, run both sides and compare every output.
# The comparisons are in scripts/compare/, one file per group; a line of output
# per comparison says IDENTICAL or DIFFERENT, and one difference fails the run.
#
#   scripts/compare-with-cpp.sh             every group
#   scripts/compare-with-cpp.sh GROUP...    only these, e.g. networks trees
#
# TINYMIND_DIR     the tinymind checkout (default ../tinymind)
# PYTHON           a Python with numpy, scikit-learn, XGBoost, LightGBM and onnx
# KEEP_CPP_OUTPUT  a directory for the C++ outputs, laid out as tests/golden: the
#                  only valid source of the goldens (needs every group)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TINYMIND_DIR
TINYMIND_DIR="$(cd "${TINYMIND_DIR:-$ROOT/../tinymind}" && pwd)"
PYTHON="${PYTHON:-python3}"
ALL=(examples networks int8_blocks int8_layers int8_signal single_rounding pytorch onnx onnx_examples tflite trees)
GROUPS_TO_RUN=("$@")
[ $# -gt 0 ] || GROUPS_TO_RUN=("${ALL[@]}")
for group in "${GROUPS_TO_RUN[@]}"; do
  if [[ " ${ALL[*]} " != *" $group "* ]]; then
    echo "no group '$group'; there are: ${ALL[*]}" >&2
    exit 2
  fi
done
if [ -n "${KEEP_CPP_OUTPUT:-}" ] && [ $# -gt 0 ]; then
  echo "KEEP_CPP_OUTPUT needs every group" >&2
  exit 2
fi

REF="$(tr -d '[:space:]' < "$ROOT/TINYMIND_REF")"
HEAD="$(git -C "$TINYMIND_DIR" rev-parse HEAD)"
echo "tinymind: $TINYMIND_DIR at ${HEAD:0:7}; TINYMIND_REF ${REF:0:7}"
if [ "$HEAD" != "$REF" ]; then
  echo "note: comparing against tinymind ${HEAD:0:7}, not the pinned ${REF:0:7} (see scripts/upstream-changes.sh)"
fi
if ! "$PYTHON" -c "import numpy, sklearn" 2>/dev/null; then
  echo "the importer checks need numpy and scikit-learn: set PYTHON to a Python that has them (e.g. a venv)" >&2
  exit 1
fi

TMP="$(mktemp -d)"
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$TMP"' EXIT

(cd "$ROOT" && cargo build --release --examples --features std)

# The groups run at the same time, each in a subshell with its own counts and
# its output in a file, printed in order. So a group must not use files or
# variables of another, nor build the examples again. One that stops early
# leaves no result, which fails the run.
run_group() (
  source "$ROOT/scripts/compare/lib.sh"
  source "$ROOT/scripts/compare/$1.sh"
  echo "$status $identical" > "$TMP/$1.result"
)
pids=()
for group in "${GROUPS_TO_RUN[@]}"; do
  run_group "$group" > "$TMP/$group.log" 2>&1 &
  pids+=($!)
done
status=0
identical=0
for i in "${!GROUPS_TO_RUN[@]}"; do
  group="${GROUPS_TO_RUN[i]}"
  rc=0
  wait "${pids[i]}" || rc=$?
  cat "$TMP/$group.log"
  if [ "$rc" -ne 0 ] || [ ! -f "$TMP/$group.result" ]; then
    echo "the comparison stopped early in $group (exit status $rc)" >&2
    status=1
    continue
  fi
  read -r group_status group_identical < "$TMP/$group.result"
  [ "$group_status" -eq 0 ] || status=1
  identical=$((identical + group_identical))
done

if [ -n "${KEEP_CPP_OUTPUT:-}" ]; then
  source "$ROOT/scripts/compare/keep.sh"
fi
# Every comparison passed: the count that the docs quote must be this one.
if [ "$status" -eq 0 ] && [ $# -eq 0 ]; then
  "$ROOT/scripts/check-counts.sh" comparisons "$identical" || status=1
fi
exit "$status"
