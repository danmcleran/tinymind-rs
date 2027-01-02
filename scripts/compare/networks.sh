# shellcheck shell=bash
# Networks, optimizers and arithmetic in fixed point and in real numbers: sweeps.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== deep_mlp"
# tinymind's NeuralNetwork with one, two and three hidden layers, trained; every weight
# hashed after every step. tests/deep_mlp.rs checks the Rust network against the
# committed golden, so the golden must still be what the C++ prints.
sweep deep_mlp deep_mlp deep_mlp "$LUTS" -O2 -DENABLE_STD -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16 -DUSE_SIGMOID_8_8 -DUSE_TANH_8_8

echo "== output_error"
# tinymind's networks trained on targets anywhere in the format, so that the
# output error and the mean squared error often do not fit it.
# tests/output_error_sweep.rs checks the Rust networks against the committed
# golden, so the golden must still be what the C++ prints.
sweep output_error output_error_sweep output_error_sweep "$LUTS" -O2 -DENABLE_STD -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16 -DUSE_SIGMOID_8_8 -DUSE_TANH_8_8

echo "== wide_arithmetic"
# The once-rounded steps of Adam, RMSprop, weight decay and Q-learning on values
# anywhere in nine formats. tests/wide_arithmetic_sweep.rs checks the Rust
# operations against the committed golden and against exact arithmetic.
sweep wide_arithmetic wide_arithmetic_sweep wide_arithmetic_sweep -O2

echo "== saturating"
# QValue under MinMaxSaturatePolicy (seven formats, both rounding policies) and
# the tanh and sigmoid policies in saturating Q8.8 and Q16.16;
# tests/saturating_sweep.rs checks tinymind::Saturating against the golden.
sweep saturating saturating_sweep saturating_sweep "$LUTS" -O3 -DENABLE_STD -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16 -DUSE_SIGMOID_8_8 -DUSE_TANH_8_8

echo "== float_mlp"
# tinymind's NeuralNetwork in double and float with its floating-point
# activations; tests/float_mlp.rs checks the Rust f64/f32 networks against the
# committed golden. -ffp-contract=off: fused multiply-adds would change the sums.
mkdir -p "$TMP/float_mlp"
cxx "$TMP/float_mlp/float_mlp" "$ROOT/scripts/cpp/float_mlp.cpp" \
  -O2 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_HOSTED_RAND
"$TMP/float_mlp/float_mlp" > "$TMP/float_mlp/stdout.txt"
# The golden holds the double runs only: the float ones depend on the C
# library's tanhf/expf (correctly rounded since glibc 2.41), so they are
# compared live below, C++ and Rust on this machine.
grep '^f64 ' "$TMP/float_mlp/stdout.txt" > "$TMP/float_mlp/f64.txt"
golden "float_mlp double runs (C++ vs tests/golden/float_mlp)" "$TMP/float_mlp/f64.txt" float_mlp/stdout.txt
TINYMIND_FLOAT_MLP_CPP="$TMP/float_mlp/stdout.txt" \
  passes "float_mlp Rust vs C++ on this host (float and double, every step)" \
  rust_test --features std --test float_mlp

echo "== inference_mlp"
# tinymind's inference-only MultilayerPerceptron (IsTrainable = false) with loaded
# weights; tests/inference_mlp.rs checks InferencePerceptron against the committed
# golden, so the golden must still be what the C++ prints.
sweep inference_mlp inference_mlp inference_mlp "$LUTS" -O2 -DENABLE_STD -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16 -DUSE_SIGMOID_8_8 -DUSE_TANH_8_8

echo "== inference_deep"
# tinymind's inference-only NeuralNetwork (IsTrainable = false) with one to
# three hidden layers and loaded weights; tests/inference_deep.rs checks
# InferenceNetwork against the committed golden.
sweep inference_deep inference_deep inference_deep "$LUTS" -O2 -DENABLE_STD -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16 -DUSE_SIGMOID_8_8 -DUSE_TANH_8_8

echo "== qlearn"
# tinymind's QLearner on the maze and random environments, Q table hashed after
# every update; tests/qlearn_sweep.rs checks the Rust learner against the
# committed golden, so the golden must still be what the C++ prints.
sweep qlearn qlearn_sweep qlearn_sweep -O2

echo "== lstm"
# tinymind's LstmNeuralNetwork on short sequences, every weight hashed after
# every step; tests/lstm_sweep.rs checks the Rust network against the committed
# golden, so the golden must still be what the C++ prints.
sweep lstm lstm_sweep lstm_sweep "$LUTS" -O2 -DENABLE_STD -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16 -DUSE_SIGMOID_8_8 -DUSE_TANH_8_8

echo "== rnn"
# tinymind's ElmanNeuralNetwork and GruNeuralNetwork on short sequences, every weight hashed after
# every step; tests/rnn_sweep.rs checks the Rust network against the committed
# golden, so the golden must still be what the C++ prints.
sweep rnn rnn_sweep rnn_sweep "$LUTS" -O2 -DENABLE_STD -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16 -DUSE_SIGMOID_8_8 -DUSE_TANH_8_8

echo "== scheduled sampling"
# tinymind's ScheduledSampling on its own and while training an LSTM on its own
# predictions; tests/scheduled_sampling.rs checks the Rust against the
# committed golden, so the golden must still be what the C++ prints.
sweep sampling scheduled_sampling scheduled_sampling "$LUTS" -O2 -DENABLE_STD -DENABLE_HOSTED_IO -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16

echo "== tree"
# tinymind's QDecisionTree and QGBDT over random ensembles; tests/tree_sweep.rs
# checks the Rust trees against the committed golden, so the golden must still
# be what the C++ prints.
sweep tree tree_sweep tree_sweep -O2
