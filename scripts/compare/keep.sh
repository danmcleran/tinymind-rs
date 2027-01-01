# shellcheck shell=bash
# KEEP_CPP_OUTPUT=dir: copy what the C++ wrote to dir, laid out as tests/golden,
# so that new goldens come from the C++ build. `golden` in lib.sh has collected
# its files below $TMP/golden; this adds the outputs that a group compares with
# Rust's directly. Sourced by scripts/compare-with-cpp.sh.

# golden directory, then what the C++ wrote: a directory, or one file for stdout.txt.
while read -r name source; do
  mkdir -p "$TMP/golden/$name"
  if [ -d "$TMP/$source" ]; then
    find "$TMP/$source" -maxdepth 1 -type f ! -executable -exec cp -t "$TMP/golden/$name" {} +
  else
    cp "$TMP/$source" "$TMP/golden/$name/stdout.txt"
  fi
done << 'END'
q16_16 q16.16/cpp
q8_8 q8.8/cpp
iris iris/cpp
digits digits/cpp
energy energy/cpp
int8_xor int8_xor/cpp
gbdt gbdt/cpp
state_space ssm/cpp
mixed_precision mixed_precision_mlp_int8_qformat/cpp
transformer_encoder_int8 transformer_encoder_int8/cpp
transformer_encoder_stack_int8 transformer_encoder_stack_int8/cpp
transformer_encoder_stack_softmax_int8 transformer_encoder_stack_softmax_int8/cpp
seq2seq_int8 seq2seq_int8/cpp
seq2seq_softmax_int8 seq2seq_softmax_int8/cpp
tiny_generate_int8 tiny_generate_int8/cpp
logmel logmel/cpp
vibration vibration/cpp11
vibration_faults vibration_faults/cpp
vibration_faults/fleet11 vibration_faults/cpp11
maze maze/cpp
dqn_maze dqn_maze/cpp
har har/cpp
airq airq/cpp
gas gas/cpp
imported_mlp imported/cpp.txt
imported_cnn cnn/cpp.txt
imported_lstm lstm_import/cpp.txt
imported_onnx onnx/cpp.txt
imported_trees trees/cpp.txt
on_device_training odt/run/cpp
onnx_digits onnx_digits/run/cpp
tflite_digits tflite_digits/run/cpp
tflite_fomo_digits tflite_fomo/run/cpp
tflite_autoencoder_digits tflite_ae/run/cpp
tflite_ecg tflite_ecg/cpp
tflite_eegnet tflite_eegnet/cpp
tflite_micro_speech micro_speech/run/cpp
tflite_mobilenet_v3 mnv3/run/cpp
tflite_streaming tflite_streaming/cpp
END
cp "$TMP/onnx_digits/run/drift/stdout.txt" "$TMP/golden/onnx_digits/drift_stdout.txt"
cp "$TMP/onnx_digits/run/drift/onnx_digits_int8_drift.csv" "$TMP/golden/onnx_digits/"
uncertainty="$TMP/onnx_digits/run/uncertainty"
cp "$uncertainty/stdout.txt" "$TMP/golden/onnx_digits/uncertainty_stdout.txt"
cp "$uncertainty/stdout_train.txt" "$TMP/golden/onnx_digits/uncertainty_train_stdout.txt"
cp "$uncertainty/"onnx_digits_int8_uncertainty{,_curve}.csv "$TMP/golden/onnx_digits/"

mkdir -p "$KEEP_CPP_OUTPUT"
cp -r "$TMP/golden/." "$KEEP_CPP_OUTPUT/"
echo "C++ outputs copied to $KEEP_CPP_OUTPUT"
