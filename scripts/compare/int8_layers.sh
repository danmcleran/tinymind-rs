# shellcheck shell=bash
# Sweeps of the int8, int4, palettized and 16x8 layers, of training and adaptation.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== fuzz corpora"
# tinymind's libFuzzer corpora for the layers this crate ports, replayed through
# its own harnesses and fuzz/replay_main.cpp (no libFuzzer, no sanitizers,
# g++ -O3), which print an FNV-1a digest of each input's outputs. The golden
# line per input is that digest, the file name and the input bytes in hex
# ("-" when empty); tests/fuzz_replay.rs decodes each input as the harness does
# and checks the Rust layers give the same digest.
mkdir -p "$TMP/fuzz"
for harness in qfft1d qlstm qgru qlayernorm qattention_softmax qmha; do
  cxx "$TMP/fuzz/fuzz_$harness" "$TINYMIND_DIR/fuzz/fuzz_$harness.cpp" "$TINYMIND_DIR/fuzz/replay_main.cpp" \
    -std=c++17 -O3 -ffp-contract=off -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
  # Run from the corpus directory so the printed names are "<harness>/<file>".
  (cd "$TINYMIND_DIR/fuzz/corpus" && "$TMP/fuzz/fuzz_$harness" "$harness") > "$TMP/fuzz/$harness.digests"
  while read -r digest path; do
    bytes="$(od -An -v -tx1 "$TINYMIND_DIR/fuzz/corpus/$path" | tr -d ' \n')"
    printf '%s %s %s\n' "$digest" "${path#*/}" "${bytes:--}"
  done < "$TMP/fuzz/$harness.digests" > "$TMP/fuzz/$harness.txt"
  golden "fuzz $harness corpus digests (C++ vs tests/golden/fuzz)" "$TMP/fuzz/$harness.txt" "fuzz/$harness.txt"
  passes "fuzz $harness Rust vs tests/golden/fuzz" \
    rust_test --features std --test fuzz_replay "${harness}_corpus_matches_tinymind_cpp"
done

echo "== int4"
# tinymind's packed int4 layers and helpers on random tensors;
# tests/int4_sweep.rs checks the Rust side against the committed golden.
sweep int4 int4_sweep int4_sweep -O3 -DENABLE_QUANTIZATION

echo "== int16x8"
# tinymind's int16 (16x8) paths on random parameters and tensors;
# tests/int16x8_sweep.rs checks the Rust side against the committed golden.
sweep int16x8 int16x8_sweep int16x8_sweep -O3 -DENABLE_QUANTIZATION

echo "== int16_micro"
# tinymind v22.0's TFLite Micro int16 LOGISTIC / TANH (qSigmoidInt16,
# qTanhInt16) and softmax tables (QSoftmaxInt16MicroTables), with their
# builders, over every int16 input and tinymind's TFLM golden
# (unit_test/quantization/qint16_micro_golden.hpp, whose inputs the program
# prints); tests/int16_micro_sweep.rs checks the Rust side against the
# committed golden.
mkdir -p "$TMP/int16_micro"
cxx "$TMP/int16_micro/int16_micro_sweep" "$ROOT/scripts/cpp/int16_micro_sweep.cpp" -I"$TINYMIND_DIR/unit_test/quantization" \
  -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
"$TMP/int16_micro/int16_micro_sweep" > "$TMP/int16_micro/stdout.txt"
golden "int16_micro stdout.txt (C++ vs tests/golden/int16_micro)" "$TMP/int16_micro/stdout.txt" int16_micro/stdout.txt
passes "int16_micro Rust vs tests/golden/int16_micro" rust_test --features std --test int16_micro_sweep

echo "== qtrain"
# tinymind v23.0's on-device training (qtrain.hpp: the backward passes,
# sparse updates and delta masks) in double, float, Q16.16 and Q12.20 with
# RoundUpPolicy, qformat.hpp's RoundUpPolicy products and QValue * int, and
# (since tinymind #436) sums and steps past the ends of Q16.16, Q12.20 and Q8.8;
# tests/qtrain_sweep.rs checks the Rust int8::train and QValueRoundUp against
# the committed golden.
mkdir -p "$TMP/qtrain"
# -ffp-contract=off: the f32/f64 cases must not fuse multiply-adds. g++ 15
# on Ubuntu 26.04 (CI) defaults to -march=x86-64-v3, which has FMA, and
# contracted them, changing 47 lines in their last bits; Rust never fuses.
cxx "$TMP/qtrain/qtrain_sweep" "$ROOT/scripts/cpp/qtrain_sweep.cpp" \
  -O3 -ffp-contract=off -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
"$TMP/qtrain/qtrain_sweep" > "$TMP/qtrain/stdout.txt"
golden "qtrain stdout.txt (C++ vs tests/golden/qtrain)" "$TMP/qtrain/stdout.txt" qtrain/stdout.txt
passes "qtrain Rust vs tests/golden/qtrain" rust_test --test qtrain_sweep

echo "== head"
# tinymind's DenseHead and PrototypeHead (Q16.16, Q8.8, f64, f32);
# tests/head_sweep.rs checks the Rust heads against the committed golden, so the
# golden must still be what the C++ prints. -ffp-contract=off: the float heads'
# multiply-adds must not fuse.
sweep head head_sweep head_sweep "$LUTS" -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DUSE_EXP_16_16 -DUSE_EXP_8_8

echo "== conv"
# tinymind's int8 convolution and pooling layers over random tensors;
# tests/conv_sweep.rs checks the Rust layers against the committed golden, so
# the golden must still be what the C++ prints.
sweep conv conv_sweep conv_sweep -O3 -DENABLE_QUANTIZATION

echo "== add"
# tinymind's int8 elementwise addition and its calibration;
# tests/add_sweep.rs checks the Rust layer against the committed golden.
sweep add add_sweep add_sweep -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD

echo "== compose"
# tinymind's int8 QMul, QConcat2_2D and QPad2D with their calibration;
# tests/compose_sweep.rs checks the Rust layers against the committed golden.
sweep compose compose_sweep compose_sweep -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD

echo "== conv_general"
# tinymind's QConv2DGeneral (dilation, groups, depth multiplier),
# QConvTranspose2D and padded QMaxPool2D / QAvgPool2D (v21.0) over random
# tensors; tests/conv_general_sweep.rs checks the Rust layers against the
# committed golden.
sweep conv_general conv_general_sweep conv_general_sweep -O3

echo "== broadcast"
# tinymind's QAddBroadcast, QMulBroadcast, QConcatSlice and
# QConcatSliceRequantized (v21.0); tests/broadcast_sweep.rs checks the Rust
# layers (and their in-place forms) against the committed golden.
sweep broadcast broadcast_sweep broadcast_sweep -O3

echo "== weight_blob"
# tinymind's weight-blob runtime (qweightblob.hpp, v21.0, #320): CRC-32,
# checkWeightBlob on valid and damaged blobs, and the field decoders;
# tests/weight_blob_sweep.rs checks the Rust int8::weight_blob against the
# committed golden.
sweep weight_blob weight_blob_sweep weight_blob_sweep -O3 -DENABLE_QUANTIZATION

echo "== palette"
# tinymind's palettized int8 layers (qpalette.hpp, v21.0): packPaletteIndices,
# QDensePalettized, QConv2DPalettized and QDepthwiseConv2DPalettized over
# random tensors; tests/palette_sweep.rs checks the Rust layers against the
# committed golden.
sweep palette palette_sweep palette_sweep -O3 -DENABLE_QUANTIZATION

echo "== recurrent_int8"
# tinymind's int8 QLSTMCell (int8 and int16 cell state) and QGRUCell with
# their calibration; tests/recurrent_int8_sweep.rs checks the Rust cells
# against the committed golden.
sweep recurrent_int8 recurrent_sweep recurrent_int8_sweep -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD

echo "== sequence"
# tinymind's QLSTMSequence (TFLite's integer UNIDIRECTIONAL_SEQUENCE_LSTM) and
# QSVDF (int8 and int16 state); tests/sequence_sweep.rs checks the Rust layers
# against the committed golden.
sweep sequence sequence_sweep sequence_sweep -O3 -DENABLE_QUANTIZATION

echo "== pool_wide"
# tinymind's average pools at and past the sizes whose sum fits 32 bits
# (#399), with an int64_t accumulator; tests/pool_wide_sweep.rs checks the Rust
# layers against the committed golden.
sweep pool_wide pool_wide_sweep pool_wide_sweep -O3 -DENABLE_QUANTIZATION

echo "== elementwise"
# tinymind's QSub[Broadcast] (with buildQAddParams), QMinMaxBroadcast,
# QReduceMax, QArgMax, QPRelu and channel-padding QPad2D (v24.0);
# tests/elementwise_sweep.rs checks the Rust layers against the committed
# golden.
sweep elementwise elementwise_sweep elementwise_sweep -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD

echo "== layout"
# tinymind's QTranspose, QResizeNearest2D, QResizeBilinear2D and
# QBatchMatMul (v24.0); tests/layout_sweep.rs checks the Rust layers against
# the committed golden.
sweep layout layout_sweep layout_sweep -O3 -DENABLE_QUANTIZATION

echo "== tta"
# tinymind's integer test-time adaptation, QTTACalibrator and QTTAAdapter
# (cpp/qtta.hpp, v24.0); tests/tta_sweep.rs checks the Rust ones against the
# committed golden.
sweep tta tta_sweep tta_sweep -O3 -DENABLE_QUANTIZATION
