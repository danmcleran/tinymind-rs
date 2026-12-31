# shellcheck shell=bash
# Models written by the tree importer.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== imported_trees (tree importer)"
# Needs scikit-learn in PYTHON; XGBoost and LightGBM for all of test_parity.py.
mkdir -p "$TMP/trees"
# The same models through tinymind's importer -> headers -> tinymind's C++ runtime.
for model in gbdt forest; do
  "$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --model "$model" --cpp "$TMP/trees/$model.hpp" >/dev/null
done
"$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --data-cpp "$TMP/trees/trees_data.hpp"
cxx "$TMP/trees/imported_trees" "$ROOT/scripts/cpp/imported_trees.cpp" -I"$TMP/trees" \
  -O2 -DENABLE_FLOAT
"$TMP/trees/imported_trees" > "$TMP/trees/cpp.txt"
"$EXAMPLES/imported_trees" > "$TMP/trees/rust.txt"
compare "imported_trees stdout.txt" "$TMP/trees/cpp.txt" "$TMP/trees/rust.txt"
golden "imported_trees stdout.txt (C++ vs tests/golden/imported_trees)" "$TMP/trees/cpp.txt" imported_trees/stdout.txt
# The committed generated modules are exactly what this repo's importer writes.
for model in gbdt forest; do
  "$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --model "$model" --rust "$TMP/trees/$model.rs" >/dev/null
  compare "imported_trees examples/common/imported_trees_${model}_model.rs (regenerated)" "$TMP/trees/$model.rs" "$ROOT/examples/common/imported_trees_${model}_model.rs"
done
# The packed trees (QTreeCompactEval) the Rust modules carry: this repo's
# packer against tinymind's compile-time tables, read from a program built on
# each header.
for model in gbdt forest; do
  "$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --model "$model" --compact-dump "$TMP/trees/${model}_compact_rust.txt"
  "$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --model "$model" --compact-cpp "$model.hpp" > "$TMP/trees/${model}_compact.cpp"
  cxx "$TMP/trees/${model}_compact" "$TMP/trees/${model}_compact.cpp" -I"$TMP/trees" \
    -O2 -DENABLE_FLOAT
  "$TMP/trees/${model}_compact" > "$TMP/trees/${model}_compact_cpp.txt"
  compare "imported_trees $model packed trees (QTreeCompactEval tables)" "$TMP/trees/${model}_compact_cpp.txt" "$TMP/trees/${model}_compact_rust.txt"
done
"$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --data-rust "$TMP/trees/data.rs"
compare "imported_trees examples/common/imported_trees_data.rs (regenerated)" "$TMP/trees/data.rs" "$ROOT/examples/common/imported_trees_data.rs"
# Integer-model parity with tinymind's importer, and both runtimes, on more models.
if "$PYTHON" -I -B "$ROOT/tools/import_trees/test_parity.py" > "$TMP/trees/parity.txt"; then
  same "tree importer parity ($(grep -c "^case.*IDENTICAL" "$TMP/trees/parity.txt") models)"
else
  differs "tree importer parity" "$TMP/trees/parity.txt"
fi
