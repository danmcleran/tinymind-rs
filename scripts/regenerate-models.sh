#!/usr/bin/env bash
# Regenerate every committed Rust module that an importer in tools/ writes: the
# models of the examples (examples/common/*_model.rs) and of the tests
# (tests/onnx_layers, tests/onnx_train, tests/onnx_adapt). Run it after a change
# of what an importer generates, then read `git diff`.
#
#   PYTHON=<python with the importers' packages> scripts/regenerate-models.sh
#
# The generators run at the same time, in a few seconds. Each writes to a temporary
# directory first; a module is replaced only when its content changed, and a
# generator that fails leaves its modules as they are. Needs a tinymind (C++)
# checkout (TINYMIND_DIR, default ../tinymind) for the model files, and what
# scripts/compare-with-cpp.sh needs in Python. That script checks the same modules.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
export TINYMIND_DIR="${TINYMIND_DIR:-$ROOT/../tinymind}"
EXAMPLES="$ROOT/examples/common"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

run() { "$PYTHON" -I -B "$ROOT/tools/$@" >/dev/null; }

# Copy the files of directory $1 that changed over those in $2. Only files the
# repository has are replaced; the generators also write some it does not commit.
install_changed() {
  local new old
  for new in "$1"/*.rs "$1"/*.bin; do
    old="$2/$(basename "$new")"
    if [ -f "$new" ] && [ -f "$old" ] && ! cmp -s "$new" "$old"; then
      cp "$new" "$old"
      echo "changed: ${old#"$ROOT"/}"
    fi
  done
}

# tools/$1 with the arguments after $2 writes one file, examples/common/$2.
one() {
  local script="$1" name="$2" dir="$TMP/$2"
  shift 2
  mkdir "$dir"
  run "$script" "$@" "$dir/$name" && install_changed "$dir" "$EXAMPLES"
}

# tools/$1 with the arguments after $2 writes a directory of modules, for $2,
# and perhaps a second directory of data files, for data/.
many() {
  local script="$1" target="$2" dir="$TMP/${1//\//_}"
  shift 2
  mkdir "$dir" "$dir.data"
  # The scripts with --rust take the one directory.
  if [ "$#" -eq 0 ]; then set -- "$dir" "$dir.data"; else set -- "$@" "$dir"; fi
  run "$script" "$@" && install_changed "$dir" "$target" \
    && install_changed "$dir.data" "$ROOT/data"
}

pids=()
names=()
start() {
  "$@" 2>"$TMP/${#pids[@]}.err" &
  pids+=($!)
  names+=("tools/$2")
}

for model in mlp classifier; do
  start one import_pytorch/example_mlp.py "imported_${model}_model.rs" --model "$model" --rust
done
for model in cnn cnn_flat cnn_elu; do
  start one import_pytorch/example_cnn.py "imported_${model}_model.rs" --model "$model" --rust
done
for model in lstm lstm_i8; do
  start one import_pytorch/example_lstm.py "imported_${model}_model.rs" --model "$model" --rust
done
for model in cnn cnn_qop mlp resnet resnet_qop cnn_int4 resnet_int4 cnn_16x8 resnet_qop_16x8; do
  start one import_onnx/example_onnx.py "imported_onnx_${model}_model.rs" --model "$model" --rust
done
for model in gbdt forest; do
  start one import_trees/example_trees.py "imported_trees_${model}_model.rs" --model "$model" --rust
done
for cases in layers train adapt; do
  start many "import_onnx/example_$cases.py" "$ROOT/tests/onnx_$cases" --rust
done
for script in import_onnx/example_{digits,training}.py \
              import_tflite/example_{digits,fomo,autoencoder,ecg,eegnet,micro_speech,mobilenet_v3,streaming}.py; do
  start many "$script" "$EXAMPLES"
done

status=0
for k in "${!pids[@]}"; do
  if ! wait "${pids[$k]}"; then
    echo "FAILED: ${names[$k]}" >&2
    tail -n 5 "$TMP/$k.err" >&2
    status=1
  fi
done
# The starter project's model is the digits example's.
python3 -I "$ROOT/scripts/starter-files.py" --write >/dev/null || status=1
exit "$status"
