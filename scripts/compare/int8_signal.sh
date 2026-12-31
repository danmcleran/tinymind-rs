# shellcheck shell=bash
# Sweeps of what surrounds the int8 layers: audio and sensor features, detection,
# anomaly scores and uncertainty; and the keyword-spotting example.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== fft"
# tinymind's QFFT1D and buildQFFTTwiddles over lengths 2 to 1024;
# tests/fft_sweep.rs checks the Rust layer against the committed golden, so the
# golden must still be what the C++ prints.
sweep fft fft_sweep fft_sweep -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD

echo "== detection"
# tinymind v22.0's detection post-processing (qdetection.hpp) on its TFLite
# Micro golden (unit_test/quantization/qdetection_golden.hpp, whose inputs the
# program prints) and random cases; tests/detection_sweep.rs checks the Rust
# int8::detection against the committed golden.
mkdir -p "$TMP/detection"
cxx "$TMP/detection/detection_sweep" "$ROOT/scripts/cpp/detection_sweep.cpp" -I"$TINYMIND_DIR/unit_test/quantization" \
  -O3 -DENABLE_FLOAT -DENABLE_STD
"$TMP/detection/detection_sweep" > "$TMP/detection/stdout.txt"
golden "detection stdout.txt (C++ vs tests/golden/detection)" "$TMP/detection/stdout.txt" detection/stdout.txt
passes "detection Rust vs tests/golden/detection" rust_test --features std --test detection_sweep

echo "== features (tinymind's tier1 on-board benchmark)"
# tinymind's benchmarks/tier1_onboard/gen_tables.cpp, unchanged, writes the
# features workload's tables and hashes (and the digits model's inputs);
# tests/features_bench.rs checks this crate builds the same tables and hashes,
# and bench/ runs the workload on the boards from this header.
mkdir -p "$TMP/features"
g++ -std=c++14 -O2 -Wall -Wextra -Werror -o "$TMP/features/gen_tables" \
  "$TINYMIND_DIR/benchmarks/tier1_onboard/gen_tables.cpp" -I"$TINYMIND_DIR/benchmarks/tier1_onboard" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -I"$TINYMIND_DIR/examples/onnx_digits_int8" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/features/gen_tables" "$ROOT/data/optdigits.tes" "$TMP/features/tables.h" \
  "$TINYMIND_DIR/examples/onnx_digits_int8/models/digits_int8.bin" > /dev/null
# Since v22.0 the header also holds the SSD detector's inputs (1917 anchors x
# 91 classes, 1.9 MB of the 2 MB): those three arrays (kDetSsd*) are not
# kept in the golden; every other line, the small detection inputs and the
# training hashes among them, is. Their hash (HASH_DET_SSD) stays.
grep -v '^static const [a-z0-9_]* kDetSsd' "$TMP/features/tables.h" > "$TMP/features/tables_golden.h"
golden "features tables.h (C++ vs tests/golden/features)" "$TMP/features/tables_golden.h" features/tables.h
passes "features Rust tables and hashes vs tests/golden/features" rust_test --features std --test features_bench

echo "== qanomaly"
# tinymind's QKMeansAnomaly, QKMeansAnomalyTrainer, QDiagGaussianAnomaly,
# QGaussianAnomaly and QReconstructionError, with their builders, on random
# tables and streams; tests/qanomaly_sweep.rs checks the Rust side against the committed golden.
sweep qanomaly anomaly_sweep qanomaly_sweep -O3

echo "== mel"
# tinymind's QLogMelSpectrogram, QMfcc and their table builders over frame
# lengths 4 to 1024; tests/mel_sweep.rs checks the Rust side against the
# committed golden.
sweep mel mel_sweep mel_sweep -O3

echo "== qfeatures"
# tinymind's QTimeStats, QBandEnergies and their band-table builders;
# tests/qfeatures_sweep.rs checks the Rust side against the committed golden.
sweep qfeatures qfeatures_sweep qfeatures_sweep -O3
# The Python mirror is tinymind's, unchanged: from its `import math` line to
# the C++ back end (`def write_tables_header(`), in ours to the Rust back end.
features_cpp() { awk '/^import math/{p=1} /^def write_tables_header\(/{exit} p' "$1"; }
features_rust() { awk '/^import math/{p=1} /^# The Rust back end/{exit} p' "$1"; }
verbatim "sensor-feature mirror (tinymind's tinymind_features.py, verbatim)" \
  features_cpp "$TINYMIND_DIR/apps/features/tinymind_features.py" features_rust "$ROOT/tools/features/tinymind_features.py"
# Its tests, with the Rust layers in place of the C++ header.
tool "sensor-feature mirror tests (mirror vs the Rust layers, emitted module)" "$TMP/qfeatures/tool.txt" \
  env -C "$ROOT/tools/features" "$PYTHON" -I -B test_features.py

# The tools' rounding helpers against the C library's lround (tinymind #461).
tool "rounding helpers of the importers and the feature mirror (vs lround)" "$TMP/qfeatures/rounding.txt" \
  "$PYTHON" -I -B "$ROOT/tools/test_rounding.py"

echo "== fomo"
# tinymind's FOMO centroid decoder, QFomoDecoder (cpp/qfomo.hpp, v25.0);
# tests/fomo_sweep.rs checks the Rust one against the committed golden.
sweep fomo fomo_sweep fomo_sweep -O3 -DENABLE_QUANTIZATION

echo "== microfrontend"
# tinymind's micro_speech audio front end, QMicroFrontend and its signal
# steps (cpp/qmicrofrontend.hpp, v25.0; float and std for its host-side
# twiddle builder); tests/microfrontend_sweep.rs checks the Rust one against
# the committed golden.
sweep microfrontend microfrontend_sweep microfrontend_sweep -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD

echo "== uncertainty"
# tinymind's uncertainty scores, gates, divergences and temporal tracker
# (cpp/quncertainty.hpp, v25.0); tests/uncertainty_sweep.rs checks the Rust
# ones against the committed golden.
sweep uncertainty uncertainty_sweep uncertainty_sweep -O3 -DENABLE_QUANTIZATION
# The combiner fitter's mirror and fit are tinymind's, unchanged: from its
# `import argparse` line to the C++ back end (`def emit_cpp(`), in ours to
# the Rust back end.
uncertainty_cpp() { awk '/^import argparse/{p=1} /^def emit_cpp\(/{exit} p' "$1"; }
uncertainty_rust() { awk '/^import argparse/{p=1} /^# The Rust back end/{exit} p' "$1"; }
verbatim "uncertainty combiner fitter (tinymind's tinymind_uncertainty.py, verbatim)" \
  uncertainty_cpp "$TINYMIND_DIR/apps/uncertainty/tinymind_uncertainty.py" uncertainty_rust "$ROOT/tools/uncertainty/tinymind_uncertainty.py"
# Its tests, with the Rust tracker in place of the C++ header: the mirror
# against QTemporalUncertainty on random streams, the emitted module, the fit.
tool "uncertainty combiner fitter tests (mirror vs the Rust tracker, emitted module, fit)" "$TMP/uncertainty/tool.txt" \
  env -C "$ROOT/tools/uncertainty" "$PYTHON" -I -B test_uncertainty.py

echo "== kws_int8"
# tinymind's examples/kws_cortex_m_int8, compiled unchanged inside
# scripts/cpp/kws_int8_dump.cpp, which prints every tensor (its own stdout
# carries host timings). tests/kws_int8_golden.rs checks the Rust port against
# the committed golden, so the golden must still be what the C++ prints.
# -ffp-contract=off: the example draws its float weights as u * (b - a) + a,
# and a compiler that targets FMA by default (g++ 15 on Ubuntu 26.04) fuses
# that into one rounding, which moves a per-channel scale by an ulp. Rust,
# like ISO C++, rounds each operation; so does g++ without FMA.
mkdir -p "$TMP/kws_int8"
cxx "$TMP/kws_int8/kws_int8_dump" "$ROOT/scripts/cpp/kws_int8_dump.cpp" -I"$TINYMIND_DIR/examples/kws_cortex_m_int8" \
  -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION
"$TMP/kws_int8/kws_int8_dump" > "$TMP/kws_int8/tensors.txt"
golden "kws_int8 tensors.txt (C++ vs tests/golden/kws_int8)" "$TMP/kws_int8/tensors.txt" kws_int8/tensors.txt
passes "kws_int8 Rust vs tests/golden/kws_int8" rust_test --features std --test kws_int8_golden
