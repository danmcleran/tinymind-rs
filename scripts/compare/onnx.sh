# shellcheck shell=bash
# Models written by the ONNX importer, layer by layer.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== imported_onnx (ONNX importer)"
# Needs onnx in PYTHON. The quantized example models in tools/import_onnx/models
# go through tinymind's own ONNX importer (from the checkout) into its headers;
# example_onnx.py --cpp wires its layers into a forward pass reading every
# constant from them, wiring each layer to the ones its record's `sources`
# name, and imported_onnx.cpp runs the five models.
mkdir -p "$TMP/onnx"
# The variants (int4 weights, int16 activations) come whole from tinymind's
# own code generator (apps/import_onnx/tinymind_model_codegen.py).
for model in cnn cnn_qop mlp resnet resnet_qop cnn_int4 resnet_int4 cnn_16x8 resnet_qop_16x8; do
  "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_onnx.py" --model "$model" --cpp "$TMP/onnx" >/dev/null
done
cxx "$TMP/onnx/imported_onnx" "$ROOT/scripts/cpp/imported_onnx.cpp" -I"$TMP/onnx" \
  -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
"$TMP/onnx/imported_onnx" > "$TMP/onnx/cpp.txt"
"$EXAMPLES/imported_onnx" > "$TMP/onnx/rust.txt"
compare "imported_onnx stdout.txt" "$TMP/onnx/cpp.txt" "$TMP/onnx/rust.txt"
require "imported_onnx stdout.txt (C++ vs tests/golden/imported_onnx)" "$TMP/onnx/cpp.txt" "$ROOT/tests/golden/imported_onnx/stdout.txt"
for model in cnn cnn_qop mlp resnet resnet_qop cnn_int4 resnet_int4 cnn_16x8 resnet_qop_16x8; do
  "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_onnx.py" --model "$model" --rust "$TMP/onnx/$model.rs" >/dev/null
  compare "imported_onnx examples/common/imported_onnx_${model}_model.rs (regenerated)" "$TMP/onnx/$model.rs" "$ROOT/examples/common/imported_onnx_${model}_model.rs"
done
# The importer's parser is tinymind's, unchanged: everything from its
# `from __future__` line to the end of check_layer_graph (which
# parse_onnx_model calls) appears verbatim in ours.
onnx_parser() { sed -n '/^from __future__/,/^        written\[origin(layer.output_name)\] = i$/p' "$1"; }
verbatim "import_onnx parser (tinymind's parse_onnx_model and check_layer_graph, verbatim)" \
  onnx_parser "$TINYMIND_DIR/apps/import_onnx/tinymind_import_onnx.py" onnx_parser "$ROOT/tools/import_onnx/tinymind_import_onnx.py"

echo "== onnx_layers (ONNX importer, tinymind v21.0's records)"
# Needs onnx in PYTHON. The models of tools/import_onnx/example_layers.py
# (general and transposed convolutions, padded pools, broadcast and constant
# adds and multiplications, concatenation, hard-swish and hard-sigmoid) go
# through tinymind's own code generator into onnx_<model>.hpp, and
# onnx_layers.cpp traces every layer of each through its forward()'s hook.
# tests/onnx_layers_golden.rs runs the Rust modules (stack and arena forms)
# against the same golden.
mkdir -p "$TMP/onnx_layers"
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_layers.py" --cpp "$TMP/onnx_layers" >/dev/null
cxx "$TMP/onnx_layers/onnx_layers" "$ROOT/scripts/cpp/onnx_layers.cpp" -I"$TMP/onnx_layers" \
  -O3 -DENABLE_QUANTIZATION
"$TMP/onnx_layers/onnx_layers" "$TMP/onnx_layers" > "$TMP/onnx_layers/stdout.txt"
golden "onnx_layers stdout.txt (C++ vs tests/golden/onnx_layers)" "$TMP/onnx_layers/stdout.txt" onnx_layers/stdout.txt
passes "onnx_layers Rust vs tests/golden/onnx_layers" rust_test --test onnx_layers_golden
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_layers.py" --rust "$TMP/onnx_layers/rs" >/dev/null
for f in se se_arena dilgroup dilgroup_arena tconv tconv_arena pools pools_arena bcadd bcadd_arena maxpools_16x8 maxpools_16x8_arena \
         se_blob dilgroup_blob tconv_blob pools_blob bcadd_blob pools_palette_blob \
         gelu gelu_arena gelu_qop gelu_qop_arena gelu_blob \
         elt0_arena elt1_arena elt2_arena layout_arena layout_qop_arena attention_arena attention_qop_arena elt1_blob layout_blob attention_blob \
         fomo fomo_arena fomo_qop fomo_qop_arena \
         pools_rows_arena pools_rows6_arena maxpools_rows5_arena cnn_rows_arena \
         ae ae_arena ae_16x8 ae_16x8_arena \
         elu elu_arena elu_qop elu_qop_arena elu_blob; do
  compare "onnx_layers tests/onnx_layers/$f.rs (regenerated)" "$TMP/onnx_layers/rs/$f.rs" "$ROOT/tests/onnx_layers/$f.rs"
done
if "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_layers.py" \
     --refusals "$TMP/onnx_layers/refusals" > "$TMP/onnx_layers/refusals.txt"; then
  same "onnx_layers refusals ($(wc -l < "$TMP/onnx_layers/refusals.txt") models reconstruction= refuses, same message)"
else
  grep DIFFERENT "$TMP/onnx_layers/refusals.txt"
  differs "onnx_layers refusals:"
fi
# The order check of reconstruction= is tinymind's, verbatim.
order_check() { sed -n '/^def check_reconstruction_order/,/^                         "of several channels in NHWC/p' "$1"; }
verbatim "import_onnx reconstruction order check (tinymind's check_reconstruction_order, verbatim)" \
  order_check "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py" order_check "$ROOT/tools/import_onnx/tinymind_import_onnx.py"
# The weight blobs: tinymind's generator's (which onnx_layers.cpp bound), ours
# regenerated, and the committed ones the Rust test binds, byte for byte.
for f in se_blob dilgroup_blob tconv_blob pools_blob bcadd_blob pools_palette_blob gelu_blob \
         elt1_blob layout_blob attention_blob elu_blob; do
  compare "onnx_layers tests/onnx_layers/$f.bin (= tinymind's weight blob)" \
    "$TMP/onnx_layers/rs/$f.bin" "$TMP/onnx_layers/onnx_$f.bin" "$ROOT/tests/onnx_layers/$f.bin"
done

echo "== onnx_train (ONNX importer, tinymind v23.0's trainable models)"
# Needs onnx in PYTHON. The cases of tools/import_onnx/example_train.py (the
# pools model trained in double and Q12.20, tinymind's digits model, with its
# residual Add, in float and Q12.20, its TFLite digits model, with MEAN, in
# double, the MLP's last Linear in Q16.16, those two from softmax
# cross-entropy, and a residual network where a sum of two layers' deltas
# passes the ends of Q16.16) go through tinymind's own code generator with
# trainable= into train_<case>.hpp; onnx_train.cpp runs four forward and
# backward() steps of each and hashes the output, the delta scratch and every
# trained array. tests/onnx_train_golden.rs runs the Rust modules against the
# same golden. -ffp-contract=off: the float and double cases must not fuse
# multiply-adds (g++ 15 on CI builds for x86-64-v3, which has FMA).
mkdir -p "$TMP/onnx_train"
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_train.py" --cpp "$TMP/onnx_train" >/dev/null
cxx "$TMP/onnx_train/onnx_train" "$ROOT/scripts/cpp/onnx_train.cpp" -I"$TMP/onnx_train" \
  -O3 -ffp-contract=off -DENABLE_QUANTIZATION -DENABLE_FLOAT
"$TMP/onnx_train/onnx_train" > "$TMP/onnx_train/stdout.txt"
golden "onnx_train stdout.txt (C++ vs tests/golden/onnx_train)" "$TMP/onnx_train/stdout.txt" onnx_train/stdout.txt
passes "onnx_train Rust vs tests/golden/onnx_train" rust_test --test onnx_train_golden
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_train.py" --rust "$TMP/onnx_train/rs" >/dev/null
for f in pools_double pools_q12_20 digits_float digits_q12_20 tflite_digits_double mlp_q16_16 residual_q16_16; do
  compare "onnx_train tests/onnx_train/$f.rs (regenerated)" "$TMP/onnx_train/rs/$f.rs" "$ROOT/tests/onnx_train/$f.rs"
done

echo "== onnx_adapt (both importers, tinymind v24.0's adaptive models)"
# Needs onnx in PYTHON. The cases of tools/import_onnx/example_adapt.py (the
# pools model's 3x3 and pointwise convolutions at pixel step 2, gelu_qop's
# per-tensor convolutions adapted with a requantizer per channel, and its middle
# one, which overlaps its input in the arena, tinymind's
# ONNX digits model's 3x3, depthwise and pointwise convolutions at step 3 and
# its TFLite digits model's convolutions and depthwise layer) go through
# tinymind's own code generator with adapt= into adapt_<case>.hpp;
# onnx_adapt.cpp runs calibrate(), forwardAdapted() (observing or not) and
# resetAdaptation() on the same frames as tests/onnx_adapt_golden.rs and hashes
# the outputs, the targets and every adapter's state. --refusals: bad adapt=
# options refused by both generators with the same message.
mkdir -p "$TMP/onnx_adapt"
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_adapt.py" --cpp "$TMP/onnx_adapt" >/dev/null
cxx "$TMP/onnx_adapt/onnx_adapt" "$ROOT/scripts/cpp/onnx_adapt.cpp" -I"$TMP/onnx_adapt" \
  -O3 -DENABLE_QUANTIZATION
"$TMP/onnx_adapt/onnx_adapt" > "$TMP/onnx_adapt/stdout.txt"
golden "onnx_adapt stdout.txt (C++ vs tests/golden/onnx_adapt)" "$TMP/onnx_adapt/stdout.txt" onnx_adapt/stdout.txt
passes "onnx_adapt Rust vs tests/golden/onnx_adapt" rust_test --test onnx_adapt_golden
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_adapt.py" --rust "$TMP/onnx_adapt/rs" >/dev/null
for f in pools gelu gelu_mid digits tflite_digits; do
  compare "onnx_adapt tests/onnx_adapt/$f.rs (regenerated)" "$TMP/onnx_adapt/rs/$f.rs" "$ROOT/tests/onnx_adapt/$f.rs"
done
if "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_adapt.py" \
     --refusals "$TMP/onnx_adapt/refusals" > "$TMP/onnx_adapt/refusals.txt"; then
  same "onnx_adapt refusals ($(wc -l < "$TMP/onnx_adapt/refusals.txt") bad adapt= options, same message)"
else
  grep DIFFERENT "$TMP/onnx_adapt/refusals.txt"
  differs "onnx_adapt refusals:"
fi

# The arena planner, the int4 and 16x8 helpers and the palette clustering
# are tinymind's code generator's, unchanged: everything from its "Static
# memory planning" banner to the end of pack_palette_indices (v21.0, #319).
cg_range() { awk '/^# Static memory planning/{p=1} p{print} p && /^def pack_palette_indices/{q=1} q && /^    return list\(stream/{exit}' "$1"; }
verbatim "import_onnx code generator helpers (tinymind's planner, int4, 16x8 and palette, verbatim)" \
  cg_range "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py" cg_range "$ROOT/tools/import_onnx/tinymind_model_codegen.py"
# So are the detection tables and the check of the anchors.
cg_detection() { awk '/^def _dequantized_quotients/{p=1} p{print} /^def detection_invalid_anchor/{q=1} q && /^    return None/{exit}' "$1"; }
if [ "$(cg_detection "$ROOT/tools/import_onnx/tinymind_model_codegen.py" | grep -c '^def ')" = 6 ] \
   && cmp -s <(cg_detection "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py") \
             <(cg_detection "$ROOT/tools/import_onnx/tinymind_model_codegen.py"); then
  same "import_onnx detection helpers (tinymind's tables and anchor check, verbatim)"
else
  differs "import_onnx detection helpers (tinymind's tables and anchor check, verbatim)"
fi
# tinymind's int4 quantization-aware training helper, copied whole.
compare "import_onnx tinymind_qat.py (tinymind's int4 QAT, verbatim)" "$TINYMIND_DIR/apps/import_onnx/tinymind_qat.py" "$ROOT/tools/import_onnx/tinymind_qat.py"
# Both importers as commands: options, refused and damaged models, weight blobs.
tool "importer commands (options, errors, weight blobs)" "$TMP/onnx/command_lines.txt" \
  "$PYTHON" -I -B "$ROOT/tools/test_command_lines.py"
