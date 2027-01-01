#!/usr/bin/env bash
# List tinymind commits since the pinned TINYMIND_REF that touch the C++ sources
# this crate ports. Extra arguments go to `git log` (e.g. --stat, -p).
#
# Keep PORTED in sync with the module table in CLAUDE.md: when a new tinymind
# file is ported (or a ported path starts depending on another header), add it.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TINYMIND_DIR="${TINYMIND_DIR:-$ROOT/../tinymind}"
REF="$(tr -d '[:space:]' < "$ROOT/TINYMIND_REF")"

PORTED=(
  cpp/qformat.hpp
  cpp/include/tinymind_rounding.hpp
  cpp/typeChooser.hpp
  cpp/tanh.hpp
  cpp/sigmoid.hpp
  cpp/activation.hpp
  cpp/activationFunctions.hpp
  cpp/lookupTable.hpp
  cpp/interpolate.hpp
  cpp/lookupTables.cpp
  cpp/neuralnet.hpp
  cpp/fixedPointTransferFunctions.hpp
  cpp/nninit.hpp
  cpp/error.hpp
  cpp/widearithmetic.hpp
  cpp/zeroTolerance.hpp
  cpp/constants.hpp
  cpp/learningRateSchedule.hpp
  cpp/gradientClipping.hpp
  cpp/weightDecay.hpp
  cpp/adam.hpp
  cpp/weightDecay.hpp
  cpp/learningRateSchedule.hpp
  cpp/earlyStopping.hpp
  cpp/teacherForcing.hpp
  cpp/rmsprop.hpp
  cpp/densehead.hpp
  cpp/prototypehead.hpp
  cpp/expValues16Bit.hpp
  cpp/expValues32Bit.hpp
  cpp/qlearn.hpp
  cpp/include/nnproperties.hpp
  examples/xor
  examples/iris
  examples/optical_digits
  examples/energy_efficiency
  examples/maze
  examples/dqn_maze
  examples/har_activity
  examples/air_quality
  examples/elman_temporal_xor
  examples/elman_vowels
  examples/gru_xor
  examples/lstm_sinusoid
  examples/lstm_sinusoid_float
  examples/gas_sensor_drift
  examples/logmel_vibration
  examples/vibration_anomaly
  examples/vibration_faults
  examples/onnx_digits_int8
  examples/tflite_digits_int8
  examples/tflite_mobilenet_v3_int8
  examples/tflite_streaming_int8
  examples/tflite_fomo_digits_int8
  examples/tflite_autoencoder_digits_int8
  examples/tflite_ecg_int8
  examples/tflite_eegnet_int8
  examples/tflite_micro_speech_int8
  benchmarks/tier1_onboard
  examples/pytorch_quant/xor
  apps/import_pytorch
  apps/import_onnx
  apps/import_tflite
  apps/import_trees
  cpp/qaffine.hpp
  cpp/qexactsum.hpp
  cpp/qdense.hpp
  cpp/qpointwiseconv2d.hpp
  cpp/qconv2d.hpp
  cpp/qdepthwiseconv2d.hpp
  cpp/qpool2d.hpp
  cpp/qadd.hpp
  cpp/qmul.hpp
  cpp/qpad.hpp
  cpp/qlstm.hpp
  cpp/qgru.hpp
  cpp/qlstmsequence.hpp
  cpp/qsvdf.hpp
  cpp/qssm.hpp
  cpp/qbatchnorm.hpp
  cpp/qbridge.hpp
  cpp/qlayernorm.hpp
  cpp/qembedding.hpp
  cpp/qpositional.hpp
  cpp/qattention1d.hpp
  cpp/qattention_softmax.hpp
  cpp/qcausalattention1d.hpp
  cpp/qcausalattention_softmax.hpp
  cpp/qkvcache.hpp
  cpp/qmha.hpp
  cpp/qcrossattention.hpp
  cpp/qsoftmax.hpp
  cpp/qlayout.hpp
  cpp/qminmax.hpp
  cpp/qresize.hpp
  cpp/qbatchmatmul.hpp
  cpp/qtta.hpp
  cpp/qoverlap.hpp
  cpp/qbanded.hpp
  cpp/qrowband.hpp
  cpp/qprelu.hpp
  cpp/qconcat.hpp
  cpp/qconvgeneral.hpp
  cpp/qconvtranspose2d.hpp
  cpp/qpalette.hpp
  cpp/qweightblob.hpp
  cpp/qdetection.hpp
  cpp/qfomo.hpp
  cpp/qmicrofrontend.hpp
  cpp/quncertainty.hpp
  apps/uncertainty
  apps/features
  cpp/qtrain.hpp
  benchmarks/framework_comparison_f411/gen/out/mlp_tinymind.hpp
  cpp/qactivations.hpp
  cpp/qsoftmax_fixedpoint.hpp
  cpp/qfft1d.hpp
  cpp/qsoftmax16_tables.hpp
  cpp/qmel.hpp
  cpp/qfeatures.hpp
  cpp/include/tinymind_isqrt.hpp
  cpp/qint4.hpp
  cpp/qanomaly.hpp
  cpp/qtree.hpp
  examples/gbdt_tabular_int8
  examples/state_space_int8
  examples/mixed_precision_mlp_int8_qformat
  examples/kws_cortex_m_int8
  cpp/include/qcalibration.hpp
  cpp/include/simd/simd_dispatch.hpp
  unit_test/qformat_oracle
  fuzz/fuzz_qfft1d.cpp
  fuzz/fuzz_qlstm.cpp
  fuzz/fuzz_qgru.cpp
  fuzz/fuzz_check.hpp
  fuzz/replay_main.cpp
  fuzz/corpus/qfft1d
  fuzz/corpus/qlstm
  fuzz/corpus/qgru
)

if ! git -C "$TINYMIND_DIR" cat-file -e "$REF^{commit}" 2>/dev/null; then
  echo "TINYMIND_REF $REF is not in $TINYMIND_DIR (fetch it, or check TINYMIND_DIR)" >&2
  exit 1
fi

echo "tinymind: $TINYMIND_DIR at $(git -C "$TINYMIND_DIR" rev-parse --short HEAD) ($(git -C "$TINYMIND_DIR" rev-parse --abbrev-ref HEAD)); pinned TINYMIND_REF: ${REF:0:7}"
if [ -n "$(git -C "$TINYMIND_DIR" status --porcelain -- "${PORTED[@]}")" ]; then
  echo "warning: tinymind has uncommitted changes in ported sources" >&2
fi

changes="$(git -C "$TINYMIND_DIR" log --oneline "$@" "$REF..HEAD" -- "${PORTED[@]}")"
if [ -z "$changes" ]; then
  echo "No changes to ported sources since TINYMIND_REF."
else
  echo "Commits since TINYMIND_REF touching ported sources:"
  echo "$changes"
fi
