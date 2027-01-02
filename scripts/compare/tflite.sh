# shellcheck shell=bash
# Models written by the TFLite importer and the TFLite translator.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

echo "== tflite_digits_int8 (TFLite importer)"
# tinymind's example runs the model.hpp its train.py generated from the
# .tflite file it commits; ours runs the module
# tools/import_tflite/example_digits.py generates from the same file. Flags
# from examples/tflite_digits_int8/Makefile's release target. The C++ reads its
# test set from ../../optical_digits, relative to where it runs, and exits
# with 1 if any output differs from TFLite Micro's.
mkdir -p "$TMP/tflite_digits/optical_digits" "$TMP/tflite_digits/run/cpp" "$TMP/tflite_digits/rust"
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TMP/tflite_digits/optical_digits/"
cxx "$TMP/tflite_digits/tflite_digits_int8" "$TINYMIND_DIR/examples/tflite_digits_int8/tflite_digits_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_digits_int8" \
  -O3 -DENABLE_QUANTIZATION -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
(cd "$TMP/tflite_digits/run/cpp" && ../../tflite_digits_int8 > stdout.txt) ||
  differs "tflite_digits_int8: the C++ example's outputs differ from TFLite Micro's"
if ! "$EXAMPLES/tflite_digits_int8" "$TMP/tflite_digits/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" > "$TMP/tflite_digits/rust/stdout.txt"; then
  differs "tflite_digits_int8: the Rust example's outputs differ from TFLite Micro's"
fi
for f in stdout.txt tflite_digits_int8.csv tflite_digits_int8_plan.csv tflite_digits_int8_summary.csv; do
  compare "tflite_digits_int8 $f" "$TMP/tflite_digits/run/cpp/$f" "$TMP/tflite_digits/rust/$f"
done
compare "data/digits_int8.tflite (the model to try the importer on)" "$ROOT/data/digits_int8.tflite" "$TINYMIND_DIR/examples/tflite_digits_int8/models/digits_int8.tflite"
mkdir -p "$TMP/tflite_digits/gen"
"$PYTHON" -I -B "$ROOT/tools/import_tflite/example_digits.py" "$TMP/tflite_digits/gen" >/dev/null
for f in tflite_digits_model.rs tflite_digits_reference.rs; do
  compare "tflite_digits_int8 examples/common/$f (regenerated)" "$TMP/tflite_digits/gen/$f" "$ROOT/examples/common/$f"
done

# The importer's front end is tinymind's, unchanged: tflite_flatbuffer.py
# whole, and tinymind_import_tflite.py from its `from __future__` line to the
# end of model_io (the TFLite Micro arithmetic and parse_tflite_model).
compare "import_tflite tflite_flatbuffer.py (tinymind's flatbuffer reader, verbatim)" "$TINYMIND_DIR/apps/import_tflite/tflite_flatbuffer.py" "$ROOT/tools/import_tflite/tflite_flatbuffer.py"
tflite_front() { awk '/^from __future__/{p=1} /^def import_tflite_model\(/{exit} p' "$1"; }
verbatim "import_tflite parser (tinymind's TFLM arithmetic and parse_tflite_model, verbatim)" \
  tflite_front "$TINYMIND_DIR/apps/import_tflite/tinymind_import_tflite.py" tflite_front "$ROOT/tools/import_tflite/tinymind_import_tflite.py"
# The audio front end importer's parser is tinymind's, unchanged: from its
# `from __future__` line to the C++ back end (`def _array(`), in ours to the
# Rust back end.
frontend_cpp() { awk '/^from __future__/{p=1} /^def _array\(/{exit} p' "$1"; }
frontend_rust() { awk '/^from __future__/{p=1} /^# The Rust back end/{exit} p' "$1"; }
verbatim "import_tflite audio front end parser (tinymind's tinymind_import_frontend.py, verbatim)" \
  frontend_cpp "$TINYMIND_DIR/apps/import_tflite/tinymind_import_frontend.py" frontend_rust "$ROOT/tools/import_tflite/tinymind_import_frontend.py"

echo "== tflite_fomo_digits_int8 (TFLite importer: per-cell softmax, FOMO decoder)"
# tinymind's example runs the model.hpp its train.py generated (with fomo=10)
# from the .tflite file it commits; ours runs the module
# tools/import_tflite/example_fomo.py generates from the same file. Flags from
# examples/tflite_fomo_digits_int8/Makefile's release target. The C++ reads
# its test set from ../../optical_digits, relative to where it runs, and exits
# with 1 if any output or detection count differs from TFLite Micro's.
mkdir -p "$TMP/tflite_fomo/optical_digits" "$TMP/tflite_fomo/run/cpp" "$TMP/tflite_fomo/rust"
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TMP/tflite_fomo/optical_digits/"
cxx "$TMP/tflite_fomo/tflite_fomo_digits_int8" "$TINYMIND_DIR/examples/tflite_fomo_digits_int8/tflite_fomo_digits_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_fomo_digits_int8" \
  -O3 -DENABLE_QUANTIZATION -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
(cd "$TMP/tflite_fomo/run/cpp" && ../../tflite_fomo_digits_int8 > stdout.txt \
      && ../../tflite_fomo_digits_int8 --golden > golden.txt) ||
  differs "tflite_fomo_digits_int8: the C++ example differs from TFLite Micro"
if ! "$EXAMPLES/tflite_fomo_digits_int8" "$TMP/tflite_fomo/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" > "$TMP/tflite_fomo/rust/stdout.txt" \
  || ! "$EXAMPLES/tflite_fomo_digits_int8" --golden "$TMP/tflite_fomo/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" > "$TMP/tflite_fomo/rust/golden.txt"; then
  differs "tflite_fomo_digits_int8: the Rust example differs from TFLite Micro"
fi
for f in stdout.txt golden.txt tflite_fomo_digits_int8.csv tflite_fomo_digits_int8_thresholds.csv \
         tflite_fomo_digits_int8_scenes.csv; do
  compare "tflite_fomo_digits_int8 $f" "$TMP/tflite_fomo/run/cpp/$f" "$TMP/tflite_fomo/rust/$f"
done
mkdir -p "$TMP/tflite_fomo/gen"
"$PYTHON" -I -B "$ROOT/tools/import_tflite/example_fomo.py" "$TMP/tflite_fomo/gen" >/dev/null
for f in tflite_fomo_digits_model.rs tflite_fomo_digits_reference.rs; do
  compare "tflite_fomo_digits_int8 examples/common/$f (regenerated)" "$TMP/tflite_fomo/gen/$f" "$ROOT/examples/common/$f"
done

echo "== tflite_autoencoder_digits_int8 (TFLite importer: reconstruction error)"
# tinymind's example runs the model.hpp its train.py generated (with
# reconstruction=True) from the .tflite file it commits; ours runs the module
# tools/import_tflite/example_autoencoder.py generates from the same file.
# Flags from examples/tflite_autoencoder_digits_int8/Makefile's release
# target. The C++ reads its digits from ../../optical_digits, relative to where
# it runs, and exits with 1 if any output or score differs from TFLite Micro's.
mkdir -p "$TMP/tflite_ae/optical_digits" "$TMP/tflite_ae/run/cpp" "$TMP/tflite_ae/rust"
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" \
  "$TMP/tflite_ae/optical_digits/"
cxx "$TMP/tflite_ae/tflite_autoencoder_digits_int8" "$TINYMIND_DIR/examples/tflite_autoencoder_digits_int8/tflite_autoencoder_digits_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_autoencoder_digits_int8" \
  -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
(cd "$TMP/tflite_ae/run/cpp" && ../../tflite_autoencoder_digits_int8 > stdout.txt \
      && ../../tflite_autoencoder_digits_int8 --golden > golden.txt) ||
  differs "tflite_autoencoder_digits_int8: the C++ example differs from TFLite Micro"
ae_digits=("$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes")
if ! "$EXAMPLES/tflite_autoencoder_digits_int8" "$TMP/tflite_ae/rust" \
  "${ae_digits[@]}" > "$TMP/tflite_ae/rust/stdout.txt" \
  || ! "$EXAMPLES/tflite_autoencoder_digits_int8" --golden "$TMP/tflite_ae/rust" \
  "${ae_digits[@]}" > "$TMP/tflite_ae/rust/golden.txt"; then
  differs "tflite_autoencoder_digits_int8: the Rust example differs from TFLite Micro"
fi
for f in stdout.txt golden.txt tflite_autoencoder_digits_int8.csv tflite_autoencoder_digits_int8_scores.csv \
         tflite_autoencoder_digits_int8_images.csv tflite_autoencoder_digits_int8_stream.csv; do
  compare "tflite_autoencoder_digits_int8 $f" "$TMP/tflite_ae/run/cpp/$f" "$TMP/tflite_ae/rust/$f"
done
mkdir -p "$TMP/tflite_ae/gen"
"$PYTHON" -I -B "$ROOT/tools/import_tflite/example_autoencoder.py" "$TMP/tflite_ae/gen" >/dev/null
for f in tflite_autoencoder_digits_model.rs tflite_autoencoder_digits_reference.rs; do
  compare "tflite_autoencoder_digits_int8 examples/common/$f (regenerated)" "$TMP/tflite_ae/gen/$f" "$ROOT/examples/common/$f"
done

echo "== tflite_eegnet_int8 (TFLite importer: ELU, two layer orders)"
# tinymind's example runs the two models its train.py generated from the .tflite
# files it commits; ours runs the modules tools/import_tflite/example_eegnet.py
# generates from the same files. Flags from examples/tflite_eegnet_int8/Makefile's
# release target. The C++ exits with 1 if any output differs from TFLite
# Micro's. Its --test-set file (every test trial, 7 MB) is in neither
# repository, so both sides get one built from the 20 committed trials.
mkdir -p "$TMP/tflite_eegnet/cpp" "$TMP/tflite_eegnet/rust" "$TMP/tflite_eegnet/gen"
"$PYTHON" -I -B "$ROOT/tools/import_tflite/example_eegnet.py" \
  "$TMP/tflite_eegnet/gen" "$TMP/tflite_eegnet/gen" >/dev/null
"$PYTHON" -I -B - "$TINYMIND_DIR/examples/tflite_eegnet_int8/reference.hpp" "$TMP/tflite_eegnet/test_set.bin" <<'EOF'
import re
import sys

text = open(sys.argv[1]).read()


def table(name):
    body = re.search(r"\b" + name + r"\[\d+\]\s*=\s*\{(.*?)\};", text, re.S).group(1)
    return bytes(int(v) & 0xFF for v in body.split(",") if v.strip())


inputs, labels, published, swapped = (table(n) for n in ("kInput", "kLabel", "kTflmPublished", "kTflmSwapped"))
size = len(inputs) // len(labels)
with open(sys.argv[2], "wb") as f:
    for t, label in enumerate(labels):
        f.write(inputs[t * size:(t + 1) * size] + bytes([label]) + published[4 * t:4 * t + 4] + swapped[4 * t:4 * t + 4])
EOF
cxx "$TMP/tflite_eegnet/tflite_eegnet_int8" "$TINYMIND_DIR/examples/tflite_eegnet_int8/tflite_eegnet_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_eegnet_int8" \
  -O3 -DENABLE_QUANTIZATION -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
(cd "$TMP/tflite_eegnet/cpp" && ../tflite_eegnet_int8 > stdout.txt \
      && ../tflite_eegnet_int8 --golden > golden.txt \
      && ../tflite_eegnet_int8 --test-set ../test_set.bin > test_set.txt) ||
  differs "tflite_eegnet_int8: the C++ example differs from TFLite Micro"
eegnet="$EXAMPLES/tflite_eegnet_int8"
if ! "$eegnet" "$TMP/tflite_eegnet/rust" > "$TMP/tflite_eegnet/rust/stdout.txt" \
  || ! "$eegnet" --golden > "$TMP/tflite_eegnet/rust/golden.txt" \
  || ! "$eegnet" --test-set "$TMP/tflite_eegnet/test_set.bin" "$TMP/tflite_eegnet/rust" \
  > "$TMP/tflite_eegnet/rust/test_set.txt"; then
  differs "tflite_eegnet_int8: the Rust example differs from TFLite Micro"
fi
for f in stdout.txt golden.txt test_set.txt tflite_eegnet_int8.csv tflite_eegnet_int8_summary.csv \
         tflite_eegnet_int8_test_set.csv; do
  compare "tflite_eegnet_int8 $f" "$TMP/tflite_eegnet/cpp/$f" "$TMP/tflite_eegnet/rust/$f"
done
for f in examples/common/tflite_eegnet_published_model.rs examples/common/tflite_eegnet_swapped_model.rs \
         examples/common/tflite_eegnet_reference.rs data/eeg_trials.bin; do
  compare "tflite_eegnet_int8 $f (regenerated)" "$TMP/tflite_eegnet/gen/$(basename "$f")" "$ROOT/$f"
done

echo "== tflite_ecg_int8 (TFLite importer: slices of the input, a concatenation)"
# tinymind's example runs the model its train.py generated from the .tflite file
# it commits; ours runs the module tools/import_tflite/example_ecg.py generates
# from the same file. Flags from examples/tflite_ecg_int8/Makefile's release
# target. The C++ exits with 1 if any output differs from TFLite Micro's. Its
# --test-set file (every test beat, 8 MB) is in neither repository, so both
# sides get one built from the 60 committed beats.
mkdir -p "$TMP/tflite_ecg/cpp" "$TMP/tflite_ecg/rust" "$TMP/tflite_ecg/gen"
"$PYTHON" -I -B "$ROOT/tools/import_tflite/example_ecg.py" "$TMP/tflite_ecg/gen" "$TMP/tflite_ecg/gen" >/dev/null
"$PYTHON" -I -B - "$TINYMIND_DIR/examples/tflite_ecg_int8/reference.hpp" "$TMP/tflite_ecg/test_set.bin" <<'EOF'
import re
import sys

text = open(sys.argv[1]).read()


def table(name):
    body = re.search(r"\b" + name + r"\[\d+\]\s*=\s*\{(.*?)\};", text, re.S).group(1)
    return bytes(int(v) & 0xFF for v in body.split(",") if v.strip())


inputs, labels, tflm = (table(n) for n in ("kInput", "kLabel", "kTflm"))
size = len(inputs) // len(labels)
with open(sys.argv[2], "wb") as f:
    for b, label in enumerate(labels):
        f.write(inputs[b * size:(b + 1) * size] + bytes([label]) + tflm[3 * b:3 * b + 3])
EOF
cxx "$TMP/tflite_ecg/tflite_ecg_int8" "$TINYMIND_DIR/examples/tflite_ecg_int8/tflite_ecg_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_ecg_int8" \
  -O3 -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
(cd "$TMP/tflite_ecg/cpp" && ../tflite_ecg_int8 > stdout.txt \
      && ../tflite_ecg_int8 --golden > golden.txt \
      && ../tflite_ecg_int8 --test-set ../test_set.bin > test_set.txt) ||
  differs "tflite_ecg_int8: the C++ example differs from TFLite Micro"
ecg="$EXAMPLES/tflite_ecg_int8"
if ! "$ecg" "$TMP/tflite_ecg/rust" > "$TMP/tflite_ecg/rust/stdout.txt" \
  || ! "$ecg" --golden > "$TMP/tflite_ecg/rust/golden.txt" \
  || ! "$ecg" --test-set "$TMP/tflite_ecg/test_set.bin" "$TMP/tflite_ecg/rust" \
  > "$TMP/tflite_ecg/rust/test_set.txt"; then
  differs "tflite_ecg_int8: the Rust example differs from TFLite Micro"
fi
for f in stdout.txt golden.txt test_set.txt tflite_ecg_int8.csv tflite_ecg_int8_summary.csv \
         tflite_ecg_int8_signals.csv tflite_ecg_int8_test_set.csv; do
  compare "tflite_ecg_int8 $f" "$TMP/tflite_ecg/cpp/$f" "$TMP/tflite_ecg/rust/$f"
done
for f in examples/common/tflite_ecg_model.rs examples/common/tflite_ecg_reference.rs data/ecg_beats.bin; do
  compare "tflite_ecg_int8 $f (regenerated)" "$TMP/tflite_ecg/gen/$(basename "$f")" "$ROOT/$f"
done

echo "== tflite_micro_speech_int8 (audio front end importer, TFLite importer)"
# tinymind's example runs the frontend.hpp and model.hpp its regenerate.py
# generated from the two .tflite files it commits; ours runs the modules
# tools/import_tflite/example_micro_speech.py generates from the same files.
# Flags from examples/tflite_micro_speech_int8/Makefile's release target. The
# C++ reads the recordings from ../testdata, relative to where it runs, and
# exits with 1 if any feature or score differs from TFLite Micro's. Our
# data/*.wav must be tinymind's recordings byte for byte.
mkdir -p "$TMP/micro_speech/run/cpp" "$TMP/micro_speech/rust" "$TMP/micro_speech/gen"
cp -r "$TINYMIND_DIR/examples/tflite_micro_speech_int8/testdata" "$TMP/micro_speech/run/"
for n in yes no silence noise; do
  compare "tflite_micro_speech_int8 data/${n}_1000ms.wav (tinymind's recording)" "$TINYMIND_DIR/examples/tflite_micro_speech_int8/testdata/${n}_1000ms.wav" "$ROOT/data/${n}_1000ms.wav"
done
cxx "$TMP/micro_speech/tflite_micro_speech_int8" "$TINYMIND_DIR/examples/tflite_micro_speech_int8/tflite_micro_speech_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_micro_speech_int8" \
  -O3 -DENABLE_QUANTIZATION -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
(cd "$TMP/micro_speech/run/cpp" && ../../tflite_micro_speech_int8 > stdout.txt \
      && ../../tflite_micro_speech_int8 --golden > golden.txt) ||
  differs "tflite_micro_speech_int8: the C++ example differs from TFLite Micro"
if ! "$EXAMPLES/tflite_micro_speech_int8" "$TMP/micro_speech/rust" \
  > "$TMP/micro_speech/rust/stdout.txt" \
  || ! "$EXAMPLES/tflite_micro_speech_int8" --golden > "$TMP/micro_speech/rust/golden.txt"; then
  differs "tflite_micro_speech_int8: the Rust example differs from TFLite Micro"
fi
for f in stdout.txt golden.txt tflite_micro_speech_int8_features.csv tflite_micro_speech_int8_stream.csv; do
  compare "tflite_micro_speech_int8 $f" "$TMP/micro_speech/run/cpp/$f" "$TMP/micro_speech/rust/$f"
done
"$PYTHON" -I -B "$ROOT/tools/import_tflite/example_micro_speech.py" "$TMP/micro_speech/gen" >/dev/null
for f in tflite_micro_speech_frontend.rs tflite_micro_speech_model.rs tflite_micro_speech_reference.rs; do
  compare "tflite_micro_speech_int8 examples/common/$f (regenerated)" "$TMP/micro_speech/gen/$f" "$ROOT/examples/common/$f"
done

echo "== tflite_mobilenet_v3_int8 (TFLite importer: hard-swish, squeeze-excite, broadcast multiply)"
# tinymind's example runs the model.hpp its train.py generated from the
# .tflite file it commits; ours runs the module
# tools/import_tflite/example_mobilenet_v3.py generates from the same file.
# Flags from examples/tflite_mobilenet_v3_int8/Makefile's release target. The
# C++ reads its test set from ../../optical_digits, relative to where it runs,
# and exits with 1 if any output differs from TFLite Micro's. The gates file
# holds what each side's forward() hook saw.
mkdir -p "$TMP/mnv3/optical_digits" "$TMP/mnv3/run/cpp" "$TMP/mnv3/rust" "$TMP/mnv3/gen"
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TMP/mnv3/optical_digits/"
cxx "$TMP/mnv3/tflite_mobilenet_v3_int8" "$TINYMIND_DIR/examples/tflite_mobilenet_v3_int8/tflite_mobilenet_v3_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_mobilenet_v3_int8" \
  -O3 -DENABLE_QUANTIZATION -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
(cd "$TMP/mnv3/run/cpp" && ../../tflite_mobilenet_v3_int8 > stdout.txt) ||
  differs "tflite_mobilenet_v3_int8: the C++ example's outputs differ from TFLite Micro's"
if ! "$EXAMPLES/tflite_mobilenet_v3_int8" "$TMP/mnv3/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" > "$TMP/mnv3/rust/stdout.txt"; then
  differs "tflite_mobilenet_v3_int8: the Rust example's outputs differ from TFLite Micro's"
fi
for f in stdout.txt tflite_mobilenet_v3_int8.csv tflite_mobilenet_v3_int8_gates.csv tflite_mobilenet_v3_int8_summary.csv; do
  compare "tflite_mobilenet_v3_int8 $f" "$TMP/mnv3/run/cpp/$f" "$TMP/mnv3/rust/$f"
done
"$PYTHON" -I -B "$ROOT/tools/import_tflite/example_mobilenet_v3.py" "$TMP/mnv3/gen" >/dev/null
for f in tflite_mobilenet_v3_model.rs tflite_mobilenet_v3_reference.rs; do
  compare "tflite_mobilenet_v3_int8 examples/common/$f (regenerated)" "$TMP/mnv3/gen/$f" "$ROOT/examples/common/$f"
done

echo "== tflite_streaming_int8 (TFLite importer, step())"
# tinymind's example runs the model.hpp (forward over a window) and
# model_stream.hpp (step, one frame per call) its train.py generated from the
# .tflite file it commits; ours runs the two modules
# tools/import_tflite/example_streaming.py generates from the same file. Flags
# from examples/tflite_streaming_int8/Makefile's release target. Both exit
# with 1 if any output of step() or forward() differs from TFLite Micro's.
mkdir -p "$TMP/tflite_streaming/cpp" "$TMP/tflite_streaming/rust"
cxx "$TMP/tflite_streaming/tflite_streaming_int8" "$TINYMIND_DIR/examples/tflite_streaming_int8/tflite_streaming_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_streaming_int8" \
  -O3 -DENABLE_QUANTIZATION -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
(cd "$TMP/tflite_streaming/cpp" && ../tflite_streaming_int8 > stdout.txt) ||
  differs "tflite_streaming_int8: the C++ example's outputs differ from TFLite Micro's"
if ! "$EXAMPLES/tflite_streaming_int8" "$TMP/tflite_streaming/rust" \
  > "$TMP/tflite_streaming/rust/stdout.txt"; then
  differs "tflite_streaming_int8: the Rust example's outputs differ from TFLite Micro's"
fi
for f in stdout.txt tflite_streaming_int8.csv tflite_streaming_int8_summary.csv; do
  compare "tflite_streaming_int8 $f" "$TMP/tflite_streaming/cpp/$f" "$TMP/tflite_streaming/rust/$f"
done
mkdir -p "$TMP/tflite_streaming/gen"
"$PYTHON" -I -B "$ROOT/tools/import_tflite/example_streaming.py" "$TMP/tflite_streaming/gen" >/dev/null
for f in tflite_streaming_model.rs tflite_streaming_step_model.rs tflite_streaming_reference.rs; do
  compare "tflite_streaming_int8 examples/common/$f (regenerated)" "$TMP/tflite_streaming/gen/$f" "$ROOT/examples/common/$f"
done
# The streaming planner and the weight-blob layout and writer are tinymind's
# code generator's, unchanged: from its "Streaming: one new input frame per
# call." banner through plan_stream, the helpers after it, and the weight-blob
# section (_blob_layers, the layout hash, weights_blob) to the end of
# weights_blob_for (v21.0, #320).
# The range ends before tinymind's emit_model_header (in ours, at the end of
# the file): it takes in the weight blob and the on-device training planner.
stream_range() {
  awk '/^# Streaming: one new input frame per call\./{p=1} /^def emit_model_header/{exit} p{print}' "$1"
}
verbatim "import_onnx streaming planner, weight-blob writer and training planner (tinymind's plan_stream, weights_blob and plan_training, verbatim)" \
  stream_range "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py" stream_range "$ROOT/tools/import_onnx/tinymind_model_codegen.py"

echo "== import_tflite (TFLite translator)"
# Needs tflite and flatbuffers in PYTHON. The MLPerf Tiny keyword-spotting and
# image-classification models are downloaded at tinymind's pinned commit
# (cached in target/tflite-models, which CI keeps between runs).
tool "TFLite translator softmax and ADD params, activation ranges, model download retries" "$TMP/tflite_unit.txt" \
  "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_translator.py"
# mlperf.py failed: exit status 3 means that its model could not be downloaded,
# so nothing was compared. The script fails either way.
mlperf_failed() { # exit-status label output-file
  cat "$3"
  if [ "$1" = 3 ]; then
    echo "NOT COMPARED (download failed)  $2"
  else
    echo "DIFFERENT  $2"
  fi
  status=1
}
if "$PYTHON" -I -B "$ROOT/tools/import_tflite/mlperf.py" kws --target-dir "$TMP/tflite_target" > "$TMP/tflite_kws.txt"; then
  same "MLPerf Tiny keyword spotting (DS-CNN): output hash = tinymind's"
else
  mlperf_failed $? "MLPerf Tiny keyword spotting (DS-CNN)" "$TMP/tflite_kws.txt"
fi
if "$PYTHON" -I -B "$ROOT/tools/import_tflite/mlperf.py" ic --target-dir "$TMP/tflite_target" > "$TMP/tflite_ic.txt"; then
  same "MLPerf Tiny image classification (ResNet-8): output hash = tinymind's"
else
  mlperf_failed $? "MLPerf Tiny image classification (ResNet-8)" "$TMP/tflite_ic.txt"
fi
# PAD, MUL and CONCATENATION, which the MLPerf models do not use: small models
# built by tools/import_tflite/tflite_build.py, against TFLite's reference
# kernels (LiteRT, ai-edge-litert in PYTHON).
tool "TFLite translator PAD, MUL, CONCATENATION: output = TFLite reference kernels" "$TMP/tflite_ops.txt" \
  "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_ops.py"

echo "== import_tflite (TFLite importer)"
# The port of tinymind's apps/import_tflite on every operator it supports:
# small models from tools/import_tflite/tflite_build.py, imported by ours
# (arena and local-buffer forms) and by tinymind's importer (model.hpp, built
# here), every output byte equal; with tflite-micro in PYTHON (Python 3.12;
# a build that rounds twice, see tools/import_tflite/README.md) also equal to
# TFLite Micro's. Then the MLPerf models through our importer,
# against tinymind's hashes.
tool "TFLite importer, every supported operator, SSD detection, hooks, forward_layer and step(): output = tinymind's importer (model.hpp)" "$TMP/tflite_import.txt" \
  "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_import_tflite.py"
# How the operators are put together, which the models above do not vary: random graphs from a
# fixed seed, through both projects' importers and the formats' own reference programs.
tool "TFLite and ONNX importers on 600 random models: every layer's output = tinymind's importers', the model's = the reference kernels'" "$TMP/random_models.txt" \
  "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_random_models.py" --models 600
tool "TFLite importer's streaming, trainable and adaptive modules on 300 random models: outputs, deltas and trained values = tinymind's importer's" "$TMP/random_forms.txt" \
  "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_random_forms.py" --models 300
for m in kws ic; do
  label="keyword spotting (DS-CNN)"
  [ "$m" = ic ] && label="image classification (ResNet-8)"
  if "$PYTHON" -I -B "$ROOT/tools/import_tflite/mlperf.py" "$m" --importer --target-dir "$TMP/tflite_target" \
       > "$TMP/tflite_import_$m.txt"; then
    same "MLPerf Tiny $label through the TFLite importer: output hash = tinymind's"
  else
    mlperf_failed $? "MLPerf Tiny $label through the TFLite importer" "$TMP/tflite_import_$m.txt"
  fi
done
# The MLPerf Tiny streaming wake word model (v1.3), as tinymind's
# make_mlperf.py runs it: forward() over 8 windows of seeded frames and step()
# fed the frames one at a time must both give tinymind's hash.
if "$PYTHON" -I -B "$ROOT/tools/import_tflite/mlperf.py" sww --target-dir "$TMP/tflite_target" \
     > "$TMP/tflite_sww.txt"; then
  same "MLPerf Tiny streaming wake word, forward() and step(): output hash = tinymind's"
else
  mlperf_failed $? "MLPerf Tiny streaming wake word" "$TMP/tflite_sww.txt"
fi
# TFLite Micro's person detection model, as tinymind's make_person.py imports
# it: the default arena plan, overlap="all" and row_stream=True, each over 4
# seeded inputs, must all give tinymind's TM_PERSON_HASH.
if "$PYTHON" -I -B "$ROOT/tools/import_tflite/mlperf.py" person --target-dir "$TMP/tflite_target" \
     > "$TMP/tflite_person.txt"; then
  same "TFLite Micro person detection, three arena plans: output hash = tinymind's"
else
  mlperf_failed $? "TFLite Micro person detection" "$TMP/tflite_person.txt"
fi

# The audio front end importer: TFLite Micro audio preprocessor models (built
# here, and the micro_speech example's) through ours and tinymind's importer,
# every feature equal to tinymind's QMicroFrontend and, with tflite-micro in
# PYTHON, to TFLite Micro's.
tool "audio front end importer: features = tinymind's importer and QMicroFrontend" "$TMP/frontend_import.txt" \
  "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_import_frontend.py"
