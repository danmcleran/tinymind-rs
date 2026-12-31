# shellcheck shell=bash
# Models written by the PyTorch importer.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== imported_mlp (PyTorch importer)"
export TINYMIND_DIR
mkdir -p "$TMP/imported"
# Same example model through tinymind's importer -> weights.hpp -> tinymind's C++ runtime.
"$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_mlp.py" --cpp "$TMP/imported/weights.hpp" >/dev/null
"$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_mlp.py" --model classifier --cpp "$TMP/imported/classifier.hpp" >/dev/null
cxx "$TMP/imported/imported_mlp" "$ROOT/scripts/cpp/imported_mlp.cpp" -I"$TMP/imported" \
  -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
"$TMP/imported/imported_mlp" > "$TMP/imported/cpp.txt"
"$EXAMPLES/imported_mlp" > "$TMP/imported/rust.txt"
compare "imported_mlp stdout.txt" "$TMP/imported/cpp.txt" "$TMP/imported/rust.txt"
# The committed generated modules are exactly what this repo's importer writes.
for model in mlp classifier; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_mlp.py" --model "$model" --rust "$TMP/imported/$model.rs" >/dev/null
  compare "imported_mlp examples/common/imported_${model}_model.rs (regenerated)" "$TMP/imported/$model.rs" "$ROOT/examples/common/imported_${model}_model.rs"
done
# Calibration and quantization parity with tinymind's importer on more models.
if "$PYTHON" -I -B "$ROOT/tools/import_pytorch/test_parity.py" > "$TMP/imported/parity.txt"; then
  same "importer parity ($(grep -c "^case.*IDENTICAL" "$TMP/imported/parity.txt") models, $(grep "softmax params" "$TMP/imported/parity.txt" | cut -d" " -f3-5) softmax calibrations)"
else
  differs "importer parity" "$TMP/imported/parity.txt"
fi

echo "== imported_cnn (PyTorch importer, convolutional models)"
mkdir -p "$TMP/cnn"
# The same models through tinymind's importer -> headers -> tinymind's C++ runtime.
for model in cnn cnn_flat cnn_elu; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_cnn.py" --model "$model" --cpp "$TMP/cnn/$model.hpp" >/dev/null
done
cxx "$TMP/cnn/imported_cnn" "$ROOT/scripts/cpp/imported_cnn.cpp" -I"$TMP/cnn" \
  -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
"$TMP/cnn/imported_cnn" > "$TMP/cnn/cpp.txt"
"$EXAMPLES/imported_cnn" > "$TMP/cnn/rust.txt"
compare "imported_cnn stdout.txt" "$TMP/cnn/cpp.txt" "$TMP/cnn/rust.txt"
# The committed generated modules are exactly what this repo's importer writes.
for model in cnn cnn_flat cnn_elu; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_cnn.py" --model "$model" --rust "$TMP/cnn/$model.rs" >/dev/null
  compare "imported_cnn examples/common/imported_${model}_model.rs (regenerated)" "$TMP/cnn/$model.rs" "$ROOT/examples/common/imported_${model}_model.rs"
done

echo "== imported_lstm (PyTorch importer, LSTM models)"
# tinymind's importer has no LSTM: example_lstm.py --cpp writes the float scales,
# float LSTM biases and int8 weights, and imported_lstm.cpp builds every integer
# parameter with tinymind's calibration functions and runs its QLSTMCell.
mkdir -p "$TMP/lstm_import"
for model in lstm lstm_i8; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_lstm.py" --model "$model" --cpp "$TMP/lstm_import/$model.hpp" >/dev/null
done
cxx "$TMP/lstm_import/imported_lstm" "$ROOT/scripts/cpp/imported_lstm.cpp" -I"$TMP/lstm_import" \
  -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
"$TMP/lstm_import/imported_lstm" > "$TMP/lstm_import/cpp.txt"
"$EXAMPLES/imported_lstm" > "$TMP/lstm_import/rust.txt"
compare "imported_lstm stdout.txt" "$TMP/lstm_import/cpp.txt" "$TMP/lstm_import/rust.txt"
require "imported_lstm stdout.txt (C++ vs tests/golden/imported_lstm)" "$TMP/lstm_import/cpp.txt" "$ROOT/tests/golden/imported_lstm/stdout.txt"
# The committed generated modules are exactly what this repo's importer writes.
for model in lstm lstm_i8; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_lstm.py" --model "$model" --rust "$TMP/lstm_import/$model.rs" >/dev/null
  compare "imported_lstm examples/common/imported_${model}_model.rs (regenerated)" "$TMP/lstm_import/$model.rs" "$ROOT/examples/common/imported_${model}_model.rs"
done
