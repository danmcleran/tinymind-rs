# shellcheck shell=bash
# The ONNX digits example and on-device training.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== onnx_digits_int8 (ONNX importer, arena-planned models)"
# tinymind's example runs the models its train.py generated (model.hpp,
# model_int4.hpp, model_palette.hpp, model_int16x8.hpp, and model_blob.hpp
# bound from its models/*.bin weight blobs) from the ONNX models it commits;
# ours runs the modules tools/import_onnx/example_digits.py generates from
# the same models, in the same planned arenas, its blob module bound from the
# very same .bin files (tinymind's, not our copies). Flags from
# examples/onnx_digits_int8/Makefile's release target, plus -ffp-contract=off
# (the logit error is double arithmetic). The C++ reads its test set from
# ../../optical_digits, relative to where it runs.
mkdir -p "$TMP/onnx_digits/optical_digits" "$TMP/onnx_digits/run/cpp" "$TMP/onnx_digits/rust"
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TMP/onnx_digits/optical_digits/"
cxx "$TMP/onnx_digits/onnx_digits_int8" "$TINYMIND_DIR/examples/onnx_digits_int8/onnx_digits_int8.cpp" -I"$TINYMIND_DIR/examples/onnx_digits_int8" \
  -O3 -ffp-contract=off -DENABLE_QUANTIZATION -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
mkdir -p "$TMP/onnx_digits/run/models"
cp "$TINYMIND_DIR"/examples/onnx_digits_int8/models/*.bin "$TMP/onnx_digits/run/models/"
(cd "$TMP/onnx_digits/run/cpp" && ../../onnx_digits_int8 > stdout.txt)
"$EXAMPLES/onnx_digits_int8" "$TMP/onnx_digits/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TINYMIND_DIR/examples/onnx_digits_int8/models" \
  > "$TMP/onnx_digits/rust/stdout.txt"
for f in stdout.txt onnx_digits_int8.csv onnx_digits_int8_plan.csv onnx_digits_int8_summary.csv \
         onnx_digits_int8_logits.csv; do
  compare "onnx_digits_int8 $f" "$TMP/onnx_digits/run/cpp/$f" "$TMP/onnx_digits/rust/$f"
done
# The drift study (--drift, tinymind #358): the adaptive model (model_adapt.hpp
# / onnx_digits_adapt_model.rs) on the test digits through 20 simulated
# sensor drifts and a growing one, calibrated on 256 training digits, which
# the C++ reads from ../../optical_digits as well.
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TMP/onnx_digits/optical_digits/"
mkdir -p "$TMP/onnx_digits/run/drift" "$TMP/onnx_digits/rust_drift"
(cd "$TMP/onnx_digits/run/drift" && ../../onnx_digits_int8 --drift > stdout.txt)
"$EXAMPLES/onnx_digits_int8" --drift "$TMP/onnx_digits/rust_drift" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" \
  > "$TMP/onnx_digits/rust_drift/stdout.txt"
for f in stdout.txt onnx_digits_int8_drift.csv onnx_digits_int8_drift_stream.csv; do
  compare "onnx_digits_int8 --drift $f" "$TMP/onnx_digits/run/drift/$f" "$TMP/onnx_digits/rust_drift/$f"
done
# The uncertainty study: the training frames for the combiner's fitter
# (--uncertainty-train) and the three scores on a simulated camera stream
# (--uncertainty), with the combiner tinymind (C++) commits.
mkdir -p "$TMP/onnx_digits/run/uncertainty" "$TMP/onnx_digits/rust_uncertainty"
(cd "$TMP/onnx_digits/run/uncertainty" && ../../onnx_digits_int8 --uncertainty-train > stdout_train.txt \
  && ../../onnx_digits_int8 --uncertainty > stdout.txt)
"$EXAMPLES/onnx_digits_int8" --uncertainty-train "$TMP/onnx_digits/rust_uncertainty" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" > "$TMP/onnx_digits/rust_uncertainty/stdout_train.txt"
"$EXAMPLES/onnx_digits_int8" --uncertainty "$TMP/onnx_digits/rust_uncertainty" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" \
  > "$TMP/onnx_digits/rust_uncertainty/stdout.txt"
for f in stdout_train.txt onnx_digits_int8_uncertainty_train.csv stdout.txt onnx_digits_int8_uncertainty.csv \
         onnx_digits_int8_uncertainty_curve.csv; do
  compare "onnx_digits_int8 --uncertainty $f" "$TMP/onnx_digits/run/uncertainty/$f" "$TMP/onnx_digits/rust_uncertainty/$f"
done
# The combiner, fitted again by our fitter from the Rust frames: the mirror
# must give the tracker's features on every frame, and the fit the module
# we commit, whose constants must be the ones tinymind (C++) commits.
if "$PYTHON" -I -B "$ROOT/tools/uncertainty/example_digits.py" \
     "$TMP/onnx_digits/rust_uncertainty/onnx_digits_int8_uncertainty_train.csv" \
     "$TMP/onnx_digits/rust_uncertainty/combiner.rs" > "$TMP/onnx_digits/rust_uncertainty/fit.txt" \
   && cmp -s "$TMP/onnx_digits/rust_uncertainty/combiner.rs" "$ROOT/examples/common/onnx_digits_uncertainty_combiner.rs" \
   && [ "$(sed -n 's/.*Weights\[4\] = {\(.*\)};/\1/p; s/.*Bias = \(.*\);/\1/p' \
           "$TINYMIND_DIR/examples/onnx_digits_int8/uncertainty_combiner.hpp")" \
        = "$(sed -n 's/.*_WEIGHTS: \[i32; 4\] = \[\(.*\)\];/\1/p; s/.*_BIAS: i32 = \(.*\);/\1/p' \
           "$ROOT/examples/common/onnx_digits_uncertainty_combiner.rs")" ]; then
  same "onnx_digits_int8 uncertainty combiner (mirror = Rust tracker on every frame, refit = tinymind's)"
else
  differs "onnx_digits_int8 uncertainty combiner" "$TMP/onnx_digits/rust_uncertainty/fit.txt"
fi
mkdir -p "$TMP/onnx_digits/gen" "$TMP/onnx_digits/blobs"
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_digits.py" "$TMP/onnx_digits/gen" \
  "$TMP/onnx_digits/blobs" >/dev/null
for f in onnx_digits_model.rs onnx_digits_int4_model.rs onnx_digits_16x8_model.rs onnx_digits_palette_model.rs \
         onnx_digits_blob_model.rs onnx_digits_adapt_model.rs onnx_digits_reference.rs; do
  compare "onnx_digits_int8 examples/common/$f (regenerated)" "$TMP/onnx_digits/gen/$f" "$ROOT/examples/common/$f"
done
# The weight blobs our writer (tinymind's weights_blob, verbatim) writes are
# tinymind's committed ones, byte for byte, and so are our copies in data/
# (which the golden test binds).
for f in digits_int8.bin digits_qat_int8.bin; do
  compare "onnx_digits_int8 data/$f (written by our importer = tinymind's)" \
    "$TINYMIND_DIR/examples/onnx_digits_int8/models/$f" "$TMP/onnx_digits/blobs/$f" "$ROOT/data/$f"
done

echo "== int8_on_device_training (ONNX importer, trainable models)"
# tinymind's example adapts the onnx_digits_int8 model on a few shifted
# digits per class through the backward() of the models its generate.py
# wrote with trainable= (model_<method>.hpp and model_<method>_q.hpp, one per
# method, f32 and q12.20 deltas); ours runs the modules
# tools/import_onnx/example_training.py generates from the same .onnx file.
# The whole experiment runs on both sides (about two minutes each in
# release, at the same time): every output file must be byte-identical. Flags from its
# Makefile's release target, plus -ffp-contract=off (the sensor shift and
# the softmax deltas are float arithmetic). The C++ reads both data files
# from ../../optical_digits, relative to where it runs.
mkdir -p "$TMP/odt/optical_digits" "$TMP/odt/run/cpp" "$TMP/odt/rust" "$TMP/odt/gen"
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" \
  "$TMP/odt/optical_digits/"
cxx "$TMP/odt/int8_on_device_training" "$TINYMIND_DIR/examples/int8_on_device_training/int8_on_device_training.cpp" -I"$TINYMIND_DIR/examples/int8_on_device_training" \
  -O3 -ffp-contract=off -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
(cd "$TMP/odt/run/cpp" && ../../int8_on_device_training > stdout.txt) &
odt_cpp=$!
"$EXAMPLES/int8_on_device_training" "$TMP/odt/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" \
  > "$TMP/odt/rust/stdout.txt"
wait "$odt_cpp"
for f in stdout.txt int8_on_device_training.csv int8_on_device_training_summary.csv \
         int8_on_device_training_memory.csv; do
  compare "int8_on_device_training $f" "$TMP/odt/run/cpp/$f" "$TMP/odt/rust/$f"
done
passes "int8_on_device_training Rust vs tests/golden/on_device_training (memory, shipped model, six runs)" rust_test --test on_device_training_golden
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_training.py" "$TMP/odt/gen" >/dev/null
odt_models=0
for f in "$ROOT"/examples/common/on_device_training_*_model.rs; do
  b="$(basename "$f")"
  odt_models=$((odt_models + 1))
  cmp -s "$TMP/odt/gen/$b" "$f" || differs "int8_on_device_training examples/common/$b (regenerated)"
done
if [ "$odt_models" -eq 12 ] && [ "$(ls "$TMP/odt/gen" | wc -l)" -eq 12 ]; then
  same "int8_on_device_training examples/common/on_device_training_*_model.rs (12 regenerated)"
else
  differs "int8_on_device_training: $odt_models committed modules, $(ls "$TMP/odt/gen" | wc -l) generated"
fi
