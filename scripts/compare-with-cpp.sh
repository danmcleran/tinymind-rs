#!/usr/bin/env bash
# Build tinymind's C++ examples and their Rust ports (xor in Q16.16 and Q8.8,
# iris, optical_digits, energy_efficiency, gas_sensor_drift, air_quality, maze, dqn_maze, the int8 pytorch_quant xor, gbdt_tabular_int8, state_space_int8, mixed_precision_mlp_int8_qformat, the six int8 transformer examples, logmel_vibration, vibration_anomaly, vibration_faults, onnx_digits_int8, tflite_digits_int8, tflite_mobilenet_v3_int8, tflite_streaming_int8), plus
# the C++ programs in scripts/cpp/ (deep networks (wrapping and saturating), saturating Q-format arithmetic, inference-only networks, the
# fine-tuning heads, the int8 softmax, the general and transposed convolutions, padded pools, broadcasts and concatenation slices, FFT, int4, 16x8, log-mel, sensor-feature and anomaly sweeps, scheduled sampling, the Q-learning and tree sweeps, tinymind's fuzz corpora for the FFT, LSTM, GRU, layer norm, softmax attention and multi-head attention, the PyTorch importer's models (LSTM included), the ONNX importer's and the tree importer's), run both sides, and cmp every output file. Set TINYMIND_DIR to the
# tinymind checkout (default ../tinymind). Set KEEP_CPP_OUTPUT=dir to keep the
# C++ outputs, the only valid source for tests/golden.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TINYMIND_DIR="$(cd "${TINYMIND_DIR:-$ROOT/../tinymind}" && pwd)"
REF="$(tr -d '[:space:]' < "$ROOT/TINYMIND_REF")"
HEAD="$(git -C "$TINYMIND_DIR" rev-parse HEAD)"
echo "tinymind: $TINYMIND_DIR at ${HEAD:0:7}; TINYMIND_REF ${REF:0:7}"
if [ "$HEAD" != "$REF" ]; then
  echo "note: comparing against tinymind ${HEAD:0:7}, not the pinned ${REF:0:7} (see scripts/upstream-changes.sh)"
fi

TMP="$(mktemp -d)"
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$TMP"' EXIT

CXXFLAGS=(-O2 -Wall -Wextra -Werror -Wpedantic -DTINYMIND_ENABLE_OSTREAMS=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1)

# Needs a Python with numpy (PYTHON, default python3), e.g. a venv.
PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c "import numpy, sklearn" 2>/dev/null; then
  echo "the importer checks need numpy and scikit-learn: set PYTHON to a Python that has them (e.g. a venv)" >&2
  exit 1
fi

(cd "$ROOT" && cargo build --release --examples --features std)

# The comparisons below are in four groups (group_1 to group_4) that run at the
# same time; each takes about as long as the others on CI's 4 cores. A section
# must not use files or variables of a section in another group, nor build the
# examples again: they are built above, once.
status=0
identical=0
# One passed comparison: report it and count it (the docs quote the count).
same() {
  echo "IDENTICAL  $*"
  identical=$((identical + 1))
}
group_1() {
# Each format: the Rust --format value, the Q-format bit count for xornet.h, and
# the tinymind table macros it needs.
for spec in "q16.16 16 16_16" "q8.8 8 8_8"; do
  read -r format bits tables <<< "$spec"
  echo "== $format"
  mkdir -p "$TMP/$format/src" "$TMP/$format/cpp" "$TMP/$format/rust"

  # The C++ example is Q16.16. For other formats, build a copy whose xornet.h
  # sets both bit counts; everything else is tinymind's code unchanged.
  # Glob, not a file list: older tinymind revisions also have examples/xor/xornet.cpp.
  cp "$TINYMIND_DIR"/examples/xor/*.cpp "$TINYMIND_DIR"/examples/xor/*.h "$TMP/$format/src/"
  hdr="$TMP/$format/src/xornet.h"
  sed -i -E "s/^(static const size_t NUMBER_OF_(FIXED|FRACTIONAL)_BITS = )16;$/\1$bits;/" "$hdr"
  n="$(grep -cE "^static const size_t NUMBER_OF_(FIXED|FRACTIONAL)_BITS = $bits;$" "$hdr")"
  if [ "$n" != 2 ]; then
    echo "xornet.h: expected 2 bit-count lines set to $bits, found $n (did tinymind change the header?)" >&2
    exit 1
  fi

  g++ "${CXXFLAGS[@]}" "-DTINYMIND_USE_SIGMOID_$tables=1" "-DTINYMIND_USE_TANH_$tables=1" \
    -o "$TMP/$format/cpp/xor" "$TMP/$format/src/"*.cpp "$TINYMIND_DIR/cpp/lookupTables.cpp" \
    -I"$TMP/$format/src" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include/"
  (cd "$TMP/$format/cpp" && ./xor > stdout.txt)
  "$ROOT/target/release/examples/xor" --format "$format" "$TMP/$format/rust" > "$TMP/$format/rust/stdout.txt"

  for f in stdout.txt nn_fixed_xor.txt xor_training.csv xor_decision_surface.csv; do
    if cmp -s "$TMP/$format/cpp/$f" "$TMP/$format/rust/$f"; then
      same "$format $f"
    else
      echo "DIFFERENT  $format $f"
      status=1
    fi
  done
done

echo "== iris"
# The data file must be tinymind's, byte for byte: both programs read it.
if cmp -s "$ROOT/data/iris.data" "$TINYMIND_DIR/examples/iris/iris.data"; then
  same "iris data/iris.data vs tinymind examples/iris/iris.data"
else
  echo "DIFFERENT  iris data/iris.data vs tinymind examples/iris/iris.data"
  status=1
fi
mkdir -p "$TMP/iris/cpp" "$TMP/iris/rust"
# Flags from examples/iris/Makefile's release target.
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/iris/iris" \
  "$TINYMIND_DIR/examples/iris/iris.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include/" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 -DTINYMIND_USE_SIGMOID_16_16=1
cp "$TINYMIND_DIR/examples/iris/iris.data" "$TMP/iris/cpp/"
(cd "$TMP/iris/cpp" && ../iris > stdout.txt)
rm "$TMP/iris/cpp/iris.data"
"$ROOT/target/release/examples/iris" "$TMP/iris/rust" "$ROOT/data/iris.data" > "$TMP/iris/rust/stdout.txt"
for f in stdout.txt iris_loss.csv iris_scatter.csv iris_confusion.csv; do
  if cmp -s "$TMP/iris/cpp/$f" "$TMP/iris/rust/$f"; then
    same "iris $f"
  else
    echo "DIFFERENT  iris $f"
    status=1
  fi
done

echo "== optical_digits"
# The data files must be tinymind's, byte for byte: both programs read them.
for f in optdigits.tra optdigits.tes; do
  if cmp -s "$ROOT/data/$f" "$TINYMIND_DIR/examples/optical_digits/$f"; then
    same "digits data/$f vs tinymind examples/optical_digits/$f"
  else
    echo "DIFFERENT  digits data/$f vs tinymind examples/optical_digits/$f"
    status=1
  fi
done
mkdir -p "$TMP/digits/cpp" "$TMP/digits/rust"
# Flags from examples/optical_digits/Makefile's release target.
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/digits/optical_digits" \
  "$TINYMIND_DIR/examples/optical_digits/optical_digits.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include/" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 -DTINYMIND_USE_SIGMOID_16_16=1
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TMP/digits/cpp/"
(cd "$TMP/digits/cpp" && ../optical_digits > stdout.txt)
rm "$TMP/digits/cpp/optdigits.tra" "$TMP/digits/cpp/optdigits.tes"
"$ROOT/target/release/examples/optical_digits" "$TMP/digits/rust" "$ROOT/data" > "$TMP/digits/rust/stdout.txt"
for f in stdout.txt digits_loss.csv digits_confusion.csv digits_samples.csv; do
  if cmp -s "$TMP/digits/cpp/$f" "$TMP/digits/rust/$f"; then
    same "digits $f"
  else
    echo "DIFFERENT  digits $f"
    status=1
  fi
done

echo "== energy_efficiency"
# The data file must be tinymind's, byte for byte (CRLF in both working trees).
if cmp -s "$ROOT/data/ENB2012_data.csv" "$TINYMIND_DIR/examples/energy_efficiency/ENB2012_data.csv"; then
  same "energy data/ENB2012_data.csv vs tinymind examples/energy_efficiency/ENB2012_data.csv"
else
  echo "DIFFERENT  energy data/ENB2012_data.csv vs tinymind examples/energy_efficiency/ENB2012_data.csv"
  status=1
fi
mkdir -p "$TMP/energy/cpp" "$TMP/energy/rust"
# Flags from examples/energy_efficiency/Makefile's release target.
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/energy/energy_efficiency" \
  "$TINYMIND_DIR/examples/energy_efficiency/energy_efficiency.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include/" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 -DTINYMIND_USE_SIGMOID_16_16=1
cp "$TINYMIND_DIR/examples/energy_efficiency/ENB2012_data.csv" "$TMP/energy/cpp/"
(cd "$TMP/energy/cpp" && ../energy_efficiency > stdout.txt)
rm "$TMP/energy/cpp/ENB2012_data.csv"
"$ROOT/target/release/examples/energy_efficiency" "$TMP/energy/rust" "$ROOT/data/ENB2012_data.csv" > "$TMP/energy/rust/stdout.txt"
for f in stdout.txt energy_loss.csv energy_pred.csv; do
  if cmp -s "$TMP/energy/cpp/$f" "$TMP/energy/rust/$f"; then
    same "energy $f"
  else
    echo "DIFFERENT  energy $f"
    status=1
  fi
done

echo "== int8_xor"
mkdir -p "$TMP/int8_xor/cpp" "$TMP/int8_xor/rust"
# Flags from examples/pytorch_quant/xor/Makefile's release target.
g++ -ggdb -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/int8_xor/xor_quant" \
  "$TINYMIND_DIR/examples/pytorch_quant/xor/xor_quant.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
(cd "$TMP/int8_xor/cpp" && ../xor_quant > stdout.txt)
"$ROOT/target/release/examples/int8_xor" "$TMP/int8_xor/rust" > "$TMP/int8_xor/rust/stdout.txt"
for f in stdout.txt xor_decision_surface.csv; do
  if cmp -s "$TMP/int8_xor/cpp/$f" "$TMP/int8_xor/rust/$f"; then
    same "int8_xor $f"
  else
    echo "DIFFERENT  int8_xor $f"
    status=1
  fi
done

echo "== deep_mlp"
# tinymind's NeuralNetwork with one, two and three hidden layers, trained; every weight
# hashed after every step. tests/deep_mlp.rs checks the Rust network against the
# committed golden, so the golden must still be what the C++ prints.
mkdir -p "$TMP/deep_mlp"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/deep_mlp/deep_mlp" "$ROOT/scripts/cpp/deep_mlp.cpp" \
  "$TINYMIND_DIR/cpp/lookupTables.cpp" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 \
  -DTINYMIND_USE_SIGMOID_8_8=1 -DTINYMIND_USE_TANH_8_8=1
"$TMP/deep_mlp/deep_mlp" > "$TMP/deep_mlp/stdout.txt"
if cmp -s "$TMP/deep_mlp/stdout.txt" "$ROOT/tests/golden/deep_mlp/stdout.txt"; then
  same "deep_mlp stdout.txt (C++ vs tests/golden/deep_mlp)"
else
  echo "DIFFERENT  deep_mlp stdout.txt (C++ vs tests/golden/deep_mlp)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test deep_mlp >/dev/null 2>&1 \
  && same "deep_mlp Rust vs tests/golden/deep_mlp" \
  || { echo "DIFFERENT  deep_mlp Rust vs tests/golden/deep_mlp"; status=1; }

echo "== output_error"
# tinymind's networks trained on targets anywhere in the format, so that the
# output error and the mean squared error often do not fit it.
# tests/output_error_sweep.rs checks the Rust networks against the committed
# golden, so the golden must still be what the C++ prints.
mkdir -p "$TMP/output_error"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/output_error/output_error" "$ROOT/scripts/cpp/output_error_sweep.cpp" \
  "$TINYMIND_DIR/cpp/lookupTables.cpp" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 \
  -DTINYMIND_USE_SIGMOID_8_8=1 -DTINYMIND_USE_TANH_8_8=1
"$TMP/output_error/output_error" > "$TMP/output_error/stdout.txt"
if cmp -s "$TMP/output_error/stdout.txt" "$ROOT/tests/golden/output_error/stdout.txt"; then
  same "output_error stdout.txt (C++ vs tests/golden/output_error)"
else
  echo "DIFFERENT  output_error stdout.txt (C++ vs tests/golden/output_error)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test output_error_sweep >/dev/null 2>&1 \
  && same "output_error Rust vs tests/golden/output_error" \
  || { echo "DIFFERENT  output_error Rust vs tests/golden/output_error"; status=1; }

echo "== saturating"
# QValue under MinMaxSaturatePolicy (seven formats, both rounding policies) and
# the tanh and sigmoid policies in saturating Q8.8 and Q16.16;
# tests/saturating_sweep.rs checks tinymind::Saturating against the golden.
mkdir -p "$TMP/saturating"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/saturating/saturating_sweep" \
  "$ROOT/scripts/cpp/saturating_sweep.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 \
  -DTINYMIND_USE_SIGMOID_8_8=1 -DTINYMIND_USE_TANH_8_8=1
"$TMP/saturating/saturating_sweep" > "$TMP/saturating/stdout.txt"
if cmp -s "$TMP/saturating/stdout.txt" "$ROOT/tests/golden/saturating/stdout.txt"; then
  same "saturating stdout.txt (C++ vs tests/golden/saturating)"
else
  echo "DIFFERENT  saturating stdout.txt (C++ vs tests/golden/saturating)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test saturating_sweep >/dev/null 2>&1 \
  && same "saturating Rust vs tests/golden/saturating" \
  || { echo "DIFFERENT  saturating Rust vs tests/golden/saturating"; status=1; }

echo "== float_mlp"
# tinymind's NeuralNetwork in double and float with its floating-point
# activations; tests/float_mlp.rs checks the Rust f64/f32 networks against the
# committed golden. -ffp-contract=off: fused multiply-adds would change the sums.
mkdir -p "$TMP/float_mlp"
g++ -O2 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/float_mlp/float_mlp" "$ROOT/scripts/cpp/float_mlp.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1
"$TMP/float_mlp/float_mlp" > "$TMP/float_mlp/stdout.txt"
# The golden holds the double runs only: the float ones depend on the C
# library's tanhf/expf (correctly rounded since glibc 2.41), so they are
# compared live below, C++ and Rust on this machine.
if cmp -s <(grep '^f64 ' "$TMP/float_mlp/stdout.txt") "$ROOT/tests/golden/float_mlp/stdout.txt"; then
  same "float_mlp double runs (C++ vs tests/golden/float_mlp)"
else
  echo "DIFFERENT  float_mlp double runs (C++ vs tests/golden/float_mlp)"
  status=1
fi
TINYMIND_FLOAT_MLP_CPP="$TMP/float_mlp/stdout.txt" \
  cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test float_mlp >/dev/null 2>&1 \
  && same "float_mlp Rust vs C++ on this host (float and double, every step)" \
  || { echo "DIFFERENT  float_mlp Rust vs C++ on this host"; status=1; }

echo "== inference_mlp"
# tinymind's inference-only MultilayerPerceptron (IsTrainable = false) with loaded
# weights; tests/inference_mlp.rs checks InferencePerceptron against the committed
# golden, so the golden must still be what the C++ prints.
mkdir -p "$TMP/inference_mlp"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/inference_mlp/inference_mlp" "$ROOT/scripts/cpp/inference_mlp.cpp" \
  "$TINYMIND_DIR/cpp/lookupTables.cpp" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 \
  -DTINYMIND_USE_SIGMOID_8_8=1 -DTINYMIND_USE_TANH_8_8=1
"$TMP/inference_mlp/inference_mlp" > "$TMP/inference_mlp/stdout.txt"
if cmp -s "$TMP/inference_mlp/stdout.txt" "$ROOT/tests/golden/inference_mlp/stdout.txt"; then
  same "inference_mlp stdout.txt (C++ vs tests/golden/inference_mlp)"
else
  echo "DIFFERENT  inference_mlp stdout.txt (C++ vs tests/golden/inference_mlp)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test inference_mlp >/dev/null 2>&1 \
  && same "inference_mlp Rust vs tests/golden/inference_mlp" \
  || { echo "DIFFERENT  inference_mlp Rust vs tests/golden/inference_mlp"; status=1; }

echo "== inference_deep"
# tinymind's inference-only NeuralNetwork (IsTrainable = false) with one to
# three hidden layers and loaded weights; tests/inference_deep.rs checks
# InferenceNetwork against the committed golden.
mkdir -p "$TMP/inference_deep"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/inference_deep/inference_deep" "$ROOT/scripts/cpp/inference_deep.cpp" \
  "$TINYMIND_DIR/cpp/lookupTables.cpp" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 \
  -DTINYMIND_USE_SIGMOID_8_8=1 -DTINYMIND_USE_TANH_8_8=1
"$TMP/inference_deep/inference_deep" > "$TMP/inference_deep/stdout.txt"
if cmp -s "$TMP/inference_deep/stdout.txt" "$ROOT/tests/golden/inference_deep/stdout.txt"; then
  same "inference_deep stdout.txt (C++ vs tests/golden/inference_deep)"
else
  echo "DIFFERENT  inference_deep stdout.txt (C++ vs tests/golden/inference_deep)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test inference_deep >/dev/null 2>&1 \
  && same "inference_deep Rust vs tests/golden/inference_deep" \
  || { echo "DIFFERENT  inference_deep Rust vs tests/golden/inference_deep"; status=1; }

echo "== gbdt"
mkdir -p "$TMP/gbdt/cpp" "$TMP/gbdt/rust"
# Flags from examples/gbdt_tabular_int8/Makefile's release target. The C++
# writes its CSV to the working directory in both modes.
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/gbdt/gbdt_tabular_int8" \
  "$TINYMIND_DIR/examples/gbdt_tabular_int8/gbdt_tabular_int8.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
(cd "$TMP/gbdt/cpp" && ../gbdt_tabular_int8 > stdout.txt && ../gbdt_tabular_int8 --golden > gbdt_tabular_int8.golden)
"$ROOT/target/release/examples/gbdt_tabular_int8" "$TMP/gbdt/rust" > "$TMP/gbdt/rust/stdout.txt"
"$ROOT/target/release/examples/gbdt_tabular_int8" --golden "$TMP/gbdt/rust" > "$TMP/gbdt/rust/gbdt_tabular_int8.golden"
for f in stdout.txt gbdt_tabular_int8.csv gbdt_tabular_int8.golden; do
  if cmp -s "$TMP/gbdt/cpp/$f" "$TMP/gbdt/rust/$f"; then
    same "gbdt $f"
  else
    echo "DIFFERENT  gbdt $f"
    status=1
  fi
done

echo "== state_space_int8"
mkdir -p "$TMP/ssm/cpp" "$TMP/ssm/rust"
# Flags from examples/state_space_int8/Makefile's release target, plus
# -ffp-contract=off: g++ on an FMA-default target would contract the float
# reference's a*s + b*x (as for har, airq and gas). The C++ writes its CSV to
# the working directory in both modes.
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -o "$TMP/ssm/state_space_int8" \
  "$TINYMIND_DIR/examples/state_space_int8/state_space_int8.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
(cd "$TMP/ssm/cpp" && ../state_space_int8 > stdout.txt && ../state_space_int8 --golden > state_space_int8.golden)
"$ROOT/target/release/examples/state_space_int8" "$TMP/ssm/rust" > "$TMP/ssm/rust/stdout.txt"
"$ROOT/target/release/examples/state_space_int8" --golden "$TMP/ssm/rust" > "$TMP/ssm/rust/state_space_int8.golden"
for f in stdout.txt state_space_int8.csv state_space_int8.golden; do
  if cmp -s "$TMP/ssm/cpp/$f" "$TMP/ssm/rust/$f"; then
    same "state_space_int8 $f"
  else
    echo "DIFFERENT  state_space_int8 $f"
    status=1
  fi
done

echo "== mixed_precision_mlp_int8_qformat"
# The int8 <-> Q8.8 bridges in a three-layer MLP. Flags from the example's
# Makefile release target, plus -ffp-contract=off (float reference). The C++
# writes its CSV to the working directory.
ex=mixed_precision_mlp_int8_qformat
mkdir -p "$TMP/$ex/cpp" "$TMP/$ex/rust"
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -o "$TMP/$ex/$ex" \
  "$TINYMIND_DIR/examples/$ex/$ex.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
(cd "$TMP/$ex/cpp" && "../$ex" > stdout.txt && "../$ex" --golden > "$ex.golden")
"$ROOT/target/release/examples/$ex" "$TMP/$ex/rust" > "$TMP/$ex/rust/stdout.txt"
"$ROOT/target/release/examples/$ex" --golden "$TMP/$ex/rust" > "$TMP/$ex/rust/$ex.golden"
for f in stdout.txt "$ex.csv" "$ex.golden"; do
  if cmp -s "$TMP/$ex/cpp/$f" "$TMP/$ex/rust/$f"; then
    same "$ex $f"
  else
    echo "DIFFERENT  $ex $f"
    status=1
  fi
done

echo "== transformer examples"
# tinymind (C++)'s int8 transformer examples: each writes stdout, a CSV of
# the first sample (float against int8) and, with --golden, the int8 outputs.
# Flags from their Makefiles' release targets, plus -ffp-contract=off as for
# state_space_int8 (float references).
for ex in transformer_encoder_int8 transformer_encoder_stack_int8 transformer_encoder_stack_softmax_int8 \
  seq2seq_int8 seq2seq_softmax_int8 tiny_generate_int8; do
  mkdir -p "$TMP/$ex/cpp" "$TMP/$ex/rust"
  g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -o "$TMP/$ex/$ex" \
    "$TINYMIND_DIR/examples/$ex/$ex.cpp" \
    -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
    -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
  (cd "$TMP/$ex/cpp" && "../$ex" > stdout.txt && "../$ex" --golden > "$ex.golden")
  "$ROOT/target/release/examples/$ex" "$TMP/$ex/rust" > "$TMP/$ex/rust/stdout.txt"
  "$ROOT/target/release/examples/$ex" --golden "$TMP/$ex/rust" > "$TMP/$ex/rust/$ex.golden"
  for f in stdout.txt "$ex.csv" "$ex.golden"; do
    if cmp -s "$TMP/$ex/cpp/$f" "$TMP/$ex/rust/$f"; then
      same "$ex $f"
    else
      echo "DIFFERENT  $ex $f"
      status=1
    fi
  done
done

echo "== ssm"
# The state-space layers and builders (cpp/qssm.hpp, buildQSSMParams,
# buildQSelectiveGateParams); tests/ssm_sweep.rs checks the Rust ones against
# the committed golden.
mkdir -p "$TMP/ssm/sweep"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/ssm/sweep/ssm_sweep" \
  "$ROOT/scripts/cpp/ssm_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/ssm/sweep/ssm_sweep" > "$TMP/ssm/sweep/stdout.txt"
if cmp -s "$TMP/ssm/sweep/stdout.txt" "$ROOT/tests/golden/ssm/stdout.txt"; then
  same "ssm stdout.txt (C++ vs tests/golden/ssm)"
else
  echo "DIFFERENT  ssm stdout.txt (C++ vs tests/golden/ssm)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --all-features --test ssm_sweep >/dev/null 2>&1 \
  && same "ssm Rust vs tests/golden/ssm" \
  || { echo "DIFFERENT  ssm Rust vs tests/golden/ssm"; status=1; }

echo "== bridge"
# Batch norm (cpp/qbatchnorm.hpp), its builders (buildQBatchNormChannelParams,
# foldBatchNorm) and the int8 <-> Q-format bridges (cpp/qbridge.hpp);
# tests/bridge_sweep.rs checks the Rust ones against the committed golden.
mkdir -p "$TMP/bridge"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -o "$TMP/bridge/bridge_sweep" \
  "$ROOT/scripts/cpp/bridge_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/bridge/bridge_sweep" > "$TMP/bridge/stdout.txt"
if cmp -s "$TMP/bridge/stdout.txt" "$ROOT/tests/golden/bridge/stdout.txt"; then
  same "bridge stdout.txt (C++ vs tests/golden/bridge)"
else
  echo "DIFFERENT  bridge stdout.txt (C++ vs tests/golden/bridge)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --all-features --test bridge_sweep >/dev/null 2>&1 \
  && same "bridge Rust vs tests/golden/bridge" \
  || { echo "DIFFERENT  bridge Rust vs tests/golden/bridge"; status=1; }

echo "== host values"
# Real values that do not fit the integer they are converted to, in the host-side
# builders (cpp/include/qcalibration.hpp and beside the layers) and the float
# bridges; tests/host_values_sweep.rs checks the Rust ones against the committed
# golden.
mkdir -p "$TMP/host_values"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -o "$TMP/host_values/host_values_sweep" \
  "$ROOT/scripts/cpp/host_values_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/host_values/host_values_sweep" > "$TMP/host_values/stdout.txt"
if cmp -s "$TMP/host_values/stdout.txt" "$ROOT/tests/golden/host_values/stdout.txt"; then
  same "host_values stdout.txt (C++ vs tests/golden/host_values)"
else
  echo "DIFFERENT  host_values stdout.txt (C++ vs tests/golden/host_values)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --all-features --test host_values_sweep >/dev/null 2>&1 \
  && same "host_values Rust vs tests/golden/host_values" \
  || { echo "DIFFERENT  host_values Rust vs tests/golden/host_values"; status=1; }

echo "== stated limits"
# Token ids, shifts and scales outside the ranges the layers document
# (cpp/qembedding.hpp, cpp/qadd.hpp, cpp/qsoftmax_fixedpoint.hpp);
# tests/stated_limits_sweep.rs checks the Rust ones against the committed golden.
mkdir -p "$TMP/stated_limits"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -o "$TMP/stated_limits/stated_limits_sweep" \
  "$ROOT/scripts/cpp/stated_limits_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/stated_limits/stated_limits_sweep" > "$TMP/stated_limits/stdout.txt"
if cmp -s "$TMP/stated_limits/stdout.txt" "$ROOT/tests/golden/stated_limits/stdout.txt"; then
  same "stated_limits stdout.txt (C++ vs tests/golden/stated_limits)"
else
  echo "DIFFERENT  stated_limits stdout.txt (C++ vs tests/golden/stated_limits)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --all-features --test stated_limits_sweep >/dev/null 2>&1 \
  && same "stated_limits Rust vs tests/golden/stated_limits" \
  || { echo "DIFFERENT  stated_limits Rust vs tests/golden/stated_limits"; status=1; }

echo "== transformer"
# The transformer building blocks and builders (cpp/qlayernorm.hpp,
# cpp/qembedding.hpp, cpp/qpositional.hpp); tests/transformer_sweep.rs checks
# the Rust ones against the committed golden. -ffp-contract=off: the
# sinusoidal table and the builders are float arithmetic.
mkdir -p "$TMP/transformer"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -o "$TMP/transformer/transformer_sweep" \
  "$ROOT/scripts/cpp/transformer_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/transformer/transformer_sweep" > "$TMP/transformer/stdout.txt"
if cmp -s "$TMP/transformer/stdout.txt" "$ROOT/tests/golden/transformer/stdout.txt"; then
  same "transformer stdout.txt (C++ vs tests/golden/transformer)"
else
  echo "DIFFERENT  transformer stdout.txt (C++ vs tests/golden/transformer)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --all-features --test transformer_sweep >/dev/null 2>&1 \
  && same "transformer Rust vs tests/golden/transformer" \
  || { echo "DIFFERENT  transformer Rust vs tests/golden/transformer"; status=1; }

echo "== attention"
# The self-attention layers, KV caches and builders (cpp/qattention1d.hpp,
# cpp/qattention_softmax.hpp, cpp/qcausalattention1d.hpp,
# cpp/qcausalattention_softmax.hpp, cpp/qkvcache.hpp, cpp/qmha.hpp);
# tests/attention_sweep.rs checks the Rust ones against the committed golden.
mkdir -p "$TMP/attention"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -o "$TMP/attention/attention_sweep" \
  "$ROOT/scripts/cpp/attention_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/attention/attention_sweep" > "$TMP/attention/stdout.txt"
if cmp -s "$TMP/attention/stdout.txt" "$ROOT/tests/golden/attention/stdout.txt"; then
  same "attention stdout.txt (C++ vs tests/golden/attention)"
else
  echo "DIFFERENT  attention stdout.txt (C++ vs tests/golden/attention)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --all-features --test attention_sweep >/dev/null 2>&1 \
  && same "attention Rust vs tests/golden/attention" \
  || { echo "DIFFERENT  attention Rust vs tests/golden/attention"; status=1; }

echo "== logmel_vibration"
mkdir -p "$TMP/logmel/cpp" "$TMP/logmel/rust"
# Flags from examples/logmel_vibration/Makefile's release target, plus
# -ffp-contract=off: the synthetic recording and the float reference are
# double arithmetic, and a compiler that targets FMA (g++ 15 on Ubuntu 26.04)
# would contract it.
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/logmel/logmel_vibration" \
  "$TINYMIND_DIR/examples/logmel_vibration/logmel_vibration.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
(cd "$TMP/logmel/cpp" && ../logmel_vibration > stdout.txt)
"$ROOT/target/release/examples/logmel_vibration" "$TMP/logmel/rust" > "$TMP/logmel/rust/stdout.txt"
for f in stdout.txt logmel_vibration.csv logmel_vibration_mfcc.csv logmel_vibration_error.csv; do
  if cmp -s "$TMP/logmel/cpp/$f" "$TMP/logmel/rust/$f"; then
    same "logmel_vibration $f"
  else
    echo "DIFFERENT  logmel_vibration $f"
    status=1
  fi
done

echo "== vibration_anomaly"
mkdir -p "$TMP/vibration/cpp" "$TMP/vibration/rust"
# Flags from examples/vibration_anomaly/Makefile's release target, plus
# -ffp-contract=off (as logmel_vibration). The report's last line gives the
# trainer's size, 1,264 bytes in the C++ and 1,248 in Rust (field order), so
# stdout is compared with that number masked.
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/vibration/vibration_anomaly" \
  "$TINYMIND_DIR/examples/vibration_anomaly/vibration_anomaly.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
# The default machine (seed 11) and another (13): the seed is an argument
# of both programs (the C++ its only one, Rust's after the output directory).
for seed in 11 13; do
  mkdir -p "$TMP/vibration/cpp$seed" "$TMP/vibration/rust$seed"
  (cd "$TMP/vibration/cpp$seed" && ../vibration_anomaly "$seed" > stdout.txt)
  "$ROOT/target/release/examples/vibration_anomaly" "$TMP/vibration/rust$seed" "$seed" \
    > "$TMP/vibration/rust$seed/stdout.txt"
  for side in cpp rust; do
    sed 's/k-means trainer [0-9]* bytes/k-means trainer N bytes/' "$TMP/vibration/$side$seed/stdout.txt" \
      > "$TMP/vibration/$side$seed/stdout.masked.txt"
  done
  for f in stdout.masked.txt vibration_anomaly.csv vibration_anomaly_summary.csv; do
    if cmp -s "$TMP/vibration/cpp$seed/$f" "$TMP/vibration/rust$seed/$f"; then
      same "vibration_anomaly seed $seed $f"
    else
      echo "DIFFERENT  vibration_anomaly seed $seed $f"
      status=1
    fi
  done
done

echo "== vibration_faults"
mkdir -p "$TMP/vibration_faults"
# examples/vibration_faults/Makefile's release flags. The default run (five
# fleets), then the first fleet alone, its seed the C++'s only argument and
# Rust's after the output directory. The goldens must be what the C++ writes.
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/vibration_faults/vibration_faults" \
  "$TINYMIND_DIR/examples/vibration_faults/vibration_faults.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
for seed in "" 11; do
  cpp="$TMP/vibration_faults/cpp$seed"; rust="$TMP/vibration_faults/rust$seed"
  golden="$ROOT/tests/golden/vibration_faults${seed:+/fleet$seed}"
  mkdir -p "$cpp" "$rust"
  (cd "$cpp" && ../vibration_faults $seed > stdout.txt)
  "$ROOT/target/release/examples/vibration_faults" "$rust" $seed > "$rust/stdout.txt"
  for f in stdout.txt vibration_faults.csv vibration_faults_summary.csv vibration_faults_confusion.csv; do
    if cmp -s "$cpp/$f" "$rust/$f" && { [ "$f" = vibration_faults.csv ] || cmp -s "$cpp/$f" "$golden/$f"; }; then
      same "vibration_faults${seed:+ (fleet $seed)} $f"
    else
      echo "DIFFERENT  vibration_faults${seed:+ (fleet $seed)} $f (C++, Rust or golden)"
      status=1
    fi
  done
done

echo "== maze"
mkdir -p "$TMP/maze/cpp" "$TMP/maze/rust"
# Flags from examples/maze/Makefile's release target, plus -ffp-contract=off:
# the example computes Q* by value iteration in double, and a compiler that
# fuses multiply-adds (g++ 15 on CI does) changes it.
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/maze/maze" \
  "$TINYMIND_DIR/examples/maze/maze.cpp" "$TINYMIND_DIR/examples/maze/mazelearner.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
(cd "$TMP/maze/cpp" && ../maze > stdout.txt)
"$ROOT/target/release/examples/maze" "$TMP/maze/rust" > "$TMP/maze/rust/stdout.txt"
for f in stdout.txt maze_training.csv maze_qtable.csv maze_test.csv; do
  if cmp -s "$TMP/maze/cpp/$f" "$TMP/maze/rust/$f"; then
    same "maze $f"
  else
    echo "DIFFERENT  maze $f"
    status=1
  fi
done

echo "== dqn_maze"
mkdir -p "$TMP/dqn_maze/cpp" "$TMP/dqn_maze/rust"
# Flags from examples/dqn_maze/Makefile's release target, plus
# -ffp-contract=off: the weights come from a double distribution and Q* from
# value iteration in double, and a compiler that fuses multiply-adds changes
# them.
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/dqn_maze/dqn_maze" \
  "$TINYMIND_DIR/examples/dqn_maze/dqn_maze.cpp" "$TINYMIND_DIR/examples/dqn_maze/dqn_mazelearner.cpp" \
  "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_USE_TANH_16_16=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1
(cd "$TMP/dqn_maze/cpp" && ../dqn_maze > stdout.txt 2> stderr.txt)
"$ROOT/target/release/examples/dqn_maze" "$TMP/dqn_maze/rust" > "$TMP/dqn_maze/rust/stdout.txt" \
  2> "$TMP/dqn_maze/rust/stderr.txt"
for f in stdout.txt stderr.txt dqn_maze_training.csv dqn_maze_qtable.csv dqn_maze_test.csv; do
  if cmp -s "$TMP/dqn_maze/cpp/$f" "$TMP/dqn_maze/rust/$f"; then
    same "dqn_maze $f"
  else
    echo "DIFFERENT  dqn_maze $f"
    status=1
  fi
done

echo "== qlearn"
# tinymind's QLearner on the maze and random environments, Q table hashed after
# every update; tests/qlearn_sweep.rs checks the Rust learner against the
# committed golden, so the golden must still be what the C++ prints.
mkdir -p "$TMP/qlearn"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/qlearn/qlearn_sweep" "$ROOT/scripts/cpp/qlearn_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
"$TMP/qlearn/qlearn_sweep" > "$TMP/qlearn/stdout.txt"
if cmp -s "$TMP/qlearn/stdout.txt" "$ROOT/tests/golden/qlearn/stdout.txt"; then
  same "qlearn stdout.txt (C++ vs tests/golden/qlearn)"
else
  echo "DIFFERENT  qlearn stdout.txt (C++ vs tests/golden/qlearn)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test qlearn_sweep >/dev/null 2>&1 \
  && same "qlearn Rust vs tests/golden/qlearn" \
  || { echo "DIFFERENT  qlearn Rust vs tests/golden/qlearn"; status=1; }

echo "== lstm"
# tinymind's LstmNeuralNetwork on short sequences, every weight hashed after
# every step; tests/lstm_sweep.rs checks the Rust network against the committed
# golden, so the golden must still be what the C++ prints.
mkdir -p "$TMP/lstm"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/lstm/lstm_sweep" "$ROOT/scripts/cpp/lstm_sweep.cpp" \
  "$TINYMIND_DIR/cpp/lookupTables.cpp" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 \
  -DTINYMIND_USE_SIGMOID_8_8=1 -DTINYMIND_USE_TANH_8_8=1
"$TMP/lstm/lstm_sweep" > "$TMP/lstm/stdout.txt"
if cmp -s "$TMP/lstm/stdout.txt" "$ROOT/tests/golden/lstm/stdout.txt"; then
  same "lstm stdout.txt (C++ vs tests/golden/lstm)"
else
  echo "DIFFERENT  lstm stdout.txt (C++ vs tests/golden/lstm)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test lstm_sweep >/dev/null 2>&1 \
  && same "lstm Rust vs tests/golden/lstm" \
  || { echo "DIFFERENT  lstm Rust vs tests/golden/lstm"; status=1; }

echo "== rnn"
# tinymind's ElmanNeuralNetwork and GruNeuralNetwork on short sequences, every weight hashed after
# every step; tests/rnn_sweep.rs checks the Rust network against the committed
# golden, so the golden must still be what the C++ prints.
mkdir -p "$TMP/rnn"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/rnn/rnn_sweep" "$ROOT/scripts/cpp/rnn_sweep.cpp" \
  "$TINYMIND_DIR/cpp/lookupTables.cpp" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 \
  -DTINYMIND_USE_SIGMOID_8_8=1 -DTINYMIND_USE_TANH_8_8=1
"$TMP/rnn/rnn_sweep" > "$TMP/rnn/stdout.txt"
if cmp -s "$TMP/rnn/stdout.txt" "$ROOT/tests/golden/rnn/stdout.txt"; then
  same "rnn stdout.txt (C++ vs tests/golden/rnn)"
else
  echo "DIFFERENT  rnn stdout.txt (C++ vs tests/golden/rnn)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test rnn_sweep >/dev/null 2>&1 \
  && same "rnn Rust vs tests/golden/rnn" \
  || { echo "DIFFERENT  rnn Rust vs tests/golden/rnn"; status=1; }

echo "== elman_temporal_xor"
# Flags from examples/elman_temporal_xor/Makefile's release target. The C++
# writes its CSV to the working directory.
mkdir -p "$TMP/elman/cpp" "$TMP/elman/rust"
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/elman/elman_temporal_xor" \
  "$TINYMIND_DIR/examples/elman_temporal_xor/elman_temporal_xor.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_OSTREAMS=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
  -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1
(cd "$TMP/elman/cpp" && ../elman_temporal_xor > stdout.txt)
"$ROOT/target/release/examples/elman_temporal_xor" "$TMP/elman/rust" > "$TMP/elman/rust/stdout.txt"
for f in stdout.txt elman_temporal_xor.csv; do
  if cmp -s "$TMP/elman/cpp/$f" "$TMP/elman/rust/$f"; then
    same "elman_temporal_xor $f"
  else
    echo "DIFFERENT  elman_temporal_xor $f"
    status=1
  fi
  if cmp -s "$TMP/elman/cpp/$f" "$ROOT/tests/golden/elman/$f"; then
    same "elman_temporal_xor $f (C++ vs tests/golden/elman)"
  else
    echo "DIFFERENT  elman_temporal_xor $f (C++ vs tests/golden/elman)"
    status=1
  fi
done

echo "== elman_vowels"
# Flags from examples/elman_vowels/Makefile's release target, with
# -ffp-contract=off as for lstm_sinusoid_float. The C++ reads the data from,
# and writes to, the working directory. Its Q4.4 network has no Rust
# counterpart (no 8-bit Q storage), so its line is left out of the C++ files.
for f in ae.train ae.test; do
  if cmp -s "$ROOT/data/$f" "$TINYMIND_DIR/examples/elman_vowels/$f"; then
    same "data/$f (vs tinymind's copy)"
  else
    echo "DIFFERENT  data/$f (vs tinymind's copy)"
    status=1
  fi
done
mkdir -p "$TMP/vowels/run" "$TMP/vowels/cpp" "$TMP/vowels/rust"
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/vowels/elman_vowels" \
  "$TINYMIND_DIR/examples/elman_vowels/elman_vowels.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
  -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 -DTINYMIND_USE_SIGMOID_8_8=1 \
  -DTINYMIND_USE_TANH_8_8=1 -DTINYMIND_USE_SIGMOID_4_4=1 -DTINYMIND_USE_TANH_4_4=1
cp "$TINYMIND_DIR/examples/elman_vowels/ae.train" "$TINYMIND_DIR/examples/elman_vowels/ae.test" "$TMP/vowels/run/"
(cd "$TMP/vowels/run" && ../elman_vowels > stdout.txt)
"$ROOT/target/release/examples/elman_vowels" "$TMP/vowels/rust" > "$TMP/vowels/rust/stdout.txt"
for f in stdout.txt vowels_loss.csv vowels_accuracy.csv vowels_confusion.csv; do
  sed '/^ *Q4\.4/d' "$TMP/vowels/run/$f" > "$TMP/vowels/cpp/$f"
  if cmp -s "$TMP/vowels/cpp/$f" "$TMP/vowels/rust/$f"; then
    same "elman_vowels $f"
  else
    echo "DIFFERENT  elman_vowels $f"
    status=1
  fi
  if cmp -s "$TMP/vowels/cpp/$f" "$ROOT/tests/golden/vowels/$f"; then
    same "elman_vowels $f (C++ vs tests/golden/vowels)"
  else
    echo "DIFFERENT  elman_vowels $f (C++ vs tests/golden/vowels)"
    status=1
  fi
done

echo "== gru_xor"
# Flags from examples/gru_xor/Makefile's release target. The C++ writes its
# CSVs to the working directory.
mkdir -p "$TMP/gru_xor/cpp" "$TMP/gru_xor/rust"
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/gru_xor/gru_xor" \
  "$TINYMIND_DIR/examples/gru_xor/gru_xor.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_OSTREAMS=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
  -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1
(cd "$TMP/gru_xor/cpp" && ../gru_xor > stdout.txt)
"$ROOT/target/release/examples/gru_xor" "$TMP/gru_xor/rust" > "$TMP/gru_xor/rust/stdout.txt"
for f in stdout.txt gru_xor_results.csv gru_xor_decision_surface.csv; do
  if cmp -s "$TMP/gru_xor/cpp/$f" "$TMP/gru_xor/rust/$f"; then
    same "gru_xor $f"
  else
    echo "DIFFERENT  gru_xor $f"
    status=1
  fi
  if cmp -s "$TMP/gru_xor/cpp/$f" "$ROOT/tests/golden/gru_xor/$f"; then
    same "gru_xor $f (C++ vs tests/golden/gru_xor)"
  else
    echo "DIFFERENT  gru_xor $f (C++ vs tests/golden/gru_xor)"
    status=1
  fi
done

echo "== lstm_sinusoid, lstm_sinusoid_float"
# Flags from each example's Makefile release target (the float one adds
# TINYMIND_ENABLE_FLOAT), with -ffp-contract=off as for har_activity: the
# signal is double sin(), the float network all double arithmetic. The C++
# writes its CSV to the working directory.
for ex in lstm_sinusoid lstm_sinusoid_float; do
  mkdir -p "$TMP/$ex/cpp" "$TMP/$ex/rust"
  float_flag=""
  [ "$ex" = lstm_sinusoid_float ] && float_flag="-DTINYMIND_ENABLE_FLOAT=1"
  g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/$ex/$ex" \
    "$TINYMIND_DIR/examples/$ex/$ex.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
    -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
    -DTINYMIND_ENABLE_OSTREAMS=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
    -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1 $float_flag
  (cd "$TMP/$ex/cpp" && "../$ex" > stdout.txt)
  "$ROOT/target/release/examples/$ex" "$TMP/$ex/rust" > "$TMP/$ex/rust/stdout.txt"
  # Golden names in tests/golden/sinusoid/: the float example's stdout is
  # float_stdout.txt.
  golden_stdout=stdout.txt
  [ "$ex" = lstm_sinusoid_float ] && golden_stdout=float_stdout.txt
  for f in stdout.txt "$ex.csv"; do
    if cmp -s "$TMP/$ex/cpp/$f" "$TMP/$ex/rust/$f"; then
      same "$ex $f"
    else
      echo "DIFFERENT  $ex $f"
      status=1
    fi
    g="$f"
    [ "$f" = stdout.txt ] && g="$golden_stdout"
    if cmp -s "$TMP/$ex/cpp/$f" "$ROOT/tests/golden/sinusoid/$g"; then
      same "$ex $f (C++ vs tests/golden/sinusoid/$g)"
    else
      echo "DIFFERENT  $ex $f (C++ vs tests/golden/sinusoid/$g)"
      status=1
    fi
  done
done

echo "== har_activity"
mkdir -p "$TMP/har/cpp" "$TMP/har/rust"
# Flags from examples/har_activity/Makefile's release target, plus
# -ffp-contract=off: the example synthesizes its windows in double arithmetic,
# and a compiler that fuses multiply-adds (g++ 15 on CI does) changes them.
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/har/har_activity" \
  "$TINYMIND_DIR/examples/har_activity/har_activity.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include/" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
  -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1
(cd "$TMP/har/cpp" && ../har_activity > stdout.txt)
(cd "$TMP/har/rust" && "$ROOT/target/release/examples/har_activity" . > stdout.txt)
for f in stdout.txt har_samples.csv har_loss.csv har_confusion.csv; do
  if cmp -s "$TMP/har/cpp/$f" "$TMP/har/rust/$f"; then
    same "har_activity $f"
  else
    echo "DIFFERENT  har_activity $f"
    status=1
  fi
  if ! cmp -s "$TMP/har/cpp/$f" "$ROOT/tests/golden/har/$f"; then
    echo "DIFFERENT  har_activity $f (C++ vs tests/golden/har)"
    status=1
  fi
done
# --readout-only (only the hidden-to-output weights train): compared live, no
# golden. Only stdout and the files training changes.
mkdir -p "$TMP/har/cpp_ro" "$TMP/har/rust_ro"
(cd "$TMP/har/cpp_ro" && ../har_activity --readout-only > stdout.txt) &
(cd "$TMP/har/rust_ro" && "$ROOT/target/release/examples/har_activity" --readout-only . > stdout.txt) &
wait
for f in stdout.txt har_loss.csv har_confusion.csv; do
  if cmp -s "$TMP/har/cpp_ro/$f" "$TMP/har/rust_ro/$f"; then
    same "har_activity --readout-only $f"
  else
    echo "DIFFERENT  har_activity --readout-only $f"
    status=1
  fi
done

echo "== air_quality"
mkdir -p "$TMP/airq/cpp" "$TMP/airq/rust"
# Flags from examples/air_quality/Makefile's release target, plus
# -ffp-contract=off: the example synthesizes its series in double arithmetic,
# and a compiler that fuses multiply-adds changes it.
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/airq/air_quality" \
  "$TINYMIND_DIR/examples/air_quality/air_quality.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include/" \
  -DTINYMIND_ENABLE_OSTREAMS=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
  -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1
# The default run (up to 15000 epochs; it stops once no sample trains), compared
# live and against the goldens the golden test reads.
(cd "$TMP/airq/cpp" && ../air_quality > stdout.txt)
"$ROOT/target/release/examples/air_quality" "$TMP/airq/rust" > "$TMP/airq/rust/stdout.txt"
for f in stdout.txt airq_loss.csv airq_forecast.csv; do
  if cmp -s "$TMP/airq/cpp/$f" "$TMP/airq/rust/$f"; then
    same "air_quality $f"
  else
    echo "DIFFERENT  air_quality $f"
    status=1
  fi
  if ! cmp -s "$TMP/airq/cpp/$f" "$ROOT/tests/golden/airq/$f"; then
    echo "DIFFERENT  air_quality $f (C++ vs tests/golden/airq)"
    status=1
  fi
done

echo "== scheduled sampling"
# tinymind's ScheduledSampling on its own and while training an LSTM on its own
# predictions; tests/scheduled_sampling.rs checks the Rust against the
# committed golden, so the golden must still be what the C++ prints.
mkdir -p "$TMP/sampling"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/sampling/scheduled_sampling" "$ROOT/scripts/cpp/scheduled_sampling.cpp" \
  "$TINYMIND_DIR/cpp/lookupTables.cpp" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
  -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_TANH_16_16=1
"$TMP/sampling/scheduled_sampling" > "$TMP/sampling/stdout.txt"
if cmp -s "$TMP/sampling/stdout.txt" "$ROOT/tests/golden/sampling/stdout.txt"; then
  same "scheduled sampling stdout.txt (C++ vs tests/golden/sampling)"
else
  echo "DIFFERENT  scheduled sampling stdout.txt (C++ vs tests/golden/sampling)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test scheduled_sampling >/dev/null 2>&1 \
  && same "scheduled sampling Rust vs tests/golden/sampling" \
  || { echo "DIFFERENT  scheduled sampling Rust vs tests/golden/sampling"; status=1; }

echo "== gas_sensor_drift"
mkdir -p "$TMP/gas/cpp" "$TMP/gas/rust"
# Flags from examples/gas_sensor_drift/Makefile's release target, plus
# -ffp-contract=off: the example synthesizes its data in double arithmetic, and
# a compiler that fuses multiply-adds changes it.
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/gas/gas_sensor_drift" \
  "$TINYMIND_DIR/examples/gas_sensor_drift/gas_sensor_drift.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include/" \
  -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_HOSTED_IO=1 -DTINYMIND_ENABLE_HOSTED_RAND=1 \
  -DTINYMIND_USE_SIGMOID_16_16=1 -DTINYMIND_USE_EXP_16_16=1
(cd "$TMP/gas/cpp" && ../gas_sensor_drift > stdout.txt) &
"$ROOT/target/release/examples/gas_sensor_drift" "$TMP/gas/rust" > "$TMP/gas/rust/stdout.txt" &
wait
for f in stdout.txt gas_loss.csv gas_confusion.csv gas_drift.csv gas_adapt.csv; do
  if cmp -s "$TMP/gas/cpp/$f" "$TMP/gas/rust/$f"; then
    same "gas_sensor_drift $f"
  else
    echo "DIFFERENT  gas_sensor_drift $f"
    status=1
  fi
  if ! cmp -s "$TMP/gas/cpp/$f" "$ROOT/tests/golden/gas/$f"; then
    echo "DIFFERENT  gas_sensor_drift $f (C++ vs tests/golden/gas)"
    status=1
  fi
done

echo "== tree"
# tinymind's QDecisionTree and QGBDT over random ensembles; tests/tree_sweep.rs
# checks the Rust trees against the committed golden, so the golden must still
# be what the C++ prints.
mkdir -p "$TMP/tree"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/tree/tree_sweep" "$ROOT/scripts/cpp/tree_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
"$TMP/tree/tree_sweep" > "$TMP/tree/stdout.txt"
if cmp -s "$TMP/tree/stdout.txt" "$ROOT/tests/golden/tree/stdout.txt"; then
  same "tree stdout.txt (C++ vs tests/golden/tree)"
else
  echo "DIFFERENT  tree stdout.txt (C++ vs tests/golden/tree)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test tree_sweep >/dev/null 2>&1 \
  && same "tree Rust vs tests/golden/tree" \
  || { echo "DIFFERENT  tree Rust vs tests/golden/tree"; status=1; }

echo "== softmax"
# tinymind's QSoftmaxFixedPoint1D over a sweep of calibrations; tests/softmax_sweep.rs
# checks the Rust kernel against the committed golden, so the golden must still be
# what the C++ prints.
mkdir -p "$TMP/softmax"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/softmax/softmax_sweep" "$ROOT/scripts/cpp/softmax_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/softmax/softmax_sweep" > "$TMP/softmax/stdout.txt"
if cmp -s "$TMP/softmax/stdout.txt" "$ROOT/tests/golden/softmax/stdout.txt"; then
  same "softmax stdout.txt (C++ vs tests/golden/softmax)"
else
  echo "DIFFERENT  softmax stdout.txt (C++ vs tests/golden/softmax)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test softmax_sweep >/dev/null 2>&1 \
  && same "softmax Rust vs tests/golden/softmax" \
  || { echo "DIFFERENT  softmax Rust vs tests/golden/softmax"; status=1; }

}

group_2() {
echo "== fft"
# tinymind's QFFT1D and buildQFFTTwiddles over lengths 2 to 1024;
# tests/fft_sweep.rs checks the Rust layer against the committed golden, so the
# golden must still be what the C++ prints.
mkdir -p "$TMP/fft"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/fft/fft_sweep" "$ROOT/scripts/cpp/fft_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/fft/fft_sweep" > "$TMP/fft/stdout.txt"
if cmp -s "$TMP/fft/stdout.txt" "$ROOT/tests/golden/fft/stdout.txt"; then
  same "fft stdout.txt (C++ vs tests/golden/fft)"
else
  echo "DIFFERENT  fft stdout.txt (C++ vs tests/golden/fft)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test fft_sweep >/dev/null 2>&1 \
  && same "fft Rust vs tests/golden/fft" \
  || { echo "DIFFERENT  fft Rust vs tests/golden/fft"; status=1; }

echo "== fuzz corpora"
# tinymind's libFuzzer corpora for the layers this crate ports, replayed through
# its own harnesses and fuzz/replay_main.cpp (no libFuzzer, no sanitizers,
# g++ -O3), which print an FNV-1a digest of each input's outputs. The golden
# line per input is that digest, the file name and the input bytes in hex
# ("-" when empty); tests/fuzz_replay.rs decodes each input as the harness does
# and checks the Rust layers give the same digest.
mkdir -p "$TMP/fuzz"
for harness in qfft1d qlstm qgru qlayernorm qattention_softmax qmha; do
  g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/fuzz/fuzz_$harness" \
    "$TINYMIND_DIR/fuzz/fuzz_$harness.cpp" "$TINYMIND_DIR/fuzz/replay_main.cpp" \
    -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
    -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
  # Run from the corpus directory so the printed names are "<harness>/<file>".
  (cd "$TINYMIND_DIR/fuzz/corpus" && "$TMP/fuzz/fuzz_$harness" "$harness") > "$TMP/fuzz/$harness.digests"
  while read -r digest path; do
    bytes="$(od -An -v -tx1 "$TINYMIND_DIR/fuzz/corpus/$path" | tr -d ' \n')"
    printf '%s %s %s\n' "$digest" "${path#*/}" "${bytes:--}"
  done < "$TMP/fuzz/$harness.digests" > "$TMP/fuzz/$harness.txt"
  if [ -s "$TMP/fuzz/$harness.txt" ] && cmp -s "$TMP/fuzz/$harness.txt" "$ROOT/tests/golden/fuzz/$harness.txt"; then
    same "fuzz $harness corpus digests (C++ vs tests/golden/fuzz)"
  else
    echo "DIFFERENT  fuzz $harness corpus digests (C++ vs tests/golden/fuzz)"
    status=1
  fi
  cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test fuzz_replay \
    "${harness}_corpus_matches_tinymind_cpp" >/dev/null 2>&1 \
    && same "fuzz $harness Rust vs tests/golden/fuzz" \
    || { echo "DIFFERENT  fuzz $harness Rust vs tests/golden/fuzz"; status=1; }
done

echo "== int4"
# tinymind's packed int4 layers and helpers on random tensors;
# tests/int4_sweep.rs checks the Rust side against the committed golden.
mkdir -p "$TMP/int4"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/int4/int4_sweep" "$ROOT/scripts/cpp/int4_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/int4/int4_sweep" > "$TMP/int4/stdout.txt"
if cmp -s "$TMP/int4/stdout.txt" "$ROOT/tests/golden/int4/stdout.txt"; then
  same "int4 stdout.txt (C++ vs tests/golden/int4)"
else
  echo "DIFFERENT  int4 stdout.txt (C++ vs tests/golden/int4)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test int4_sweep >/dev/null 2>&1 \
  && same "int4 Rust vs tests/golden/int4" \
  || { echo "DIFFERENT  int4 Rust vs tests/golden/int4"; status=1; }
echo "== int16x8"
# tinymind's int16 (16x8) paths on random parameters and tensors;
# tests/int16x8_sweep.rs checks the Rust side against the committed golden.
mkdir -p "$TMP/int16x8"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/int16x8/int16x8_sweep" "$ROOT/scripts/cpp/int16x8_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/int16x8/int16x8_sweep" > "$TMP/int16x8/stdout.txt"
if cmp -s "$TMP/int16x8/stdout.txt" "$ROOT/tests/golden/int16x8/stdout.txt"; then
  same "int16x8 stdout.txt (C++ vs tests/golden/int16x8)"
else
  echo "DIFFERENT  int16x8 stdout.txt (C++ vs tests/golden/int16x8)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test int16x8_sweep >/dev/null 2>&1 \
  && same "int16x8 Rust vs tests/golden/int16x8" \
  || { echo "DIFFERENT  int16x8 Rust vs tests/golden/int16x8"; status=1; }
echo "== int16_micro"
# tinymind v22.0's TFLite Micro int16 LOGISTIC / TANH (qSigmoidInt16,
# qTanhInt16) and softmax tables (QSoftmaxInt16MicroTables), with their
# builders, over every int16 input and tinymind's TFLM golden
# (unit_test/quantization/qint16_micro_golden.hpp, whose inputs the program
# prints); tests/int16_micro_sweep.rs checks the Rust side against the
# committed golden.
mkdir -p "$TMP/int16_micro"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/int16_micro/int16_micro_sweep" "$ROOT/scripts/cpp/int16_micro_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -I"$TINYMIND_DIR/unit_test/quantization" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/int16_micro/int16_micro_sweep" > "$TMP/int16_micro/stdout.txt"
if cmp -s "$TMP/int16_micro/stdout.txt" "$ROOT/tests/golden/int16_micro/stdout.txt"; then
  same "int16_micro stdout.txt (C++ vs tests/golden/int16_micro)"
else
  echo "DIFFERENT  int16_micro stdout.txt (C++ vs tests/golden/int16_micro)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test int16_micro_sweep >/dev/null 2>&1 \
  && same "int16_micro Rust vs tests/golden/int16_micro" \
  || { echo "DIFFERENT  int16_micro Rust vs tests/golden/int16_micro"; status=1; }
echo "== detection"
# tinymind v22.0's detection post-processing (qdetection.hpp) on its TFLite
# Micro golden (unit_test/quantization/qdetection_golden.hpp, whose inputs the
# program prints) and random cases; tests/detection_sweep.rs checks the Rust
# int8::detection against the committed golden.
mkdir -p "$TMP/detection"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/detection/detection_sweep" "$ROOT/scripts/cpp/detection_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -I"$TINYMIND_DIR/unit_test/quantization" -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/detection/detection_sweep" > "$TMP/detection/stdout.txt"
if cmp -s "$TMP/detection/stdout.txt" "$ROOT/tests/golden/detection/stdout.txt"; then
  same "detection stdout.txt (C++ vs tests/golden/detection)"
else
  echo "DIFFERENT  detection stdout.txt (C++ vs tests/golden/detection)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test detection_sweep >/dev/null 2>&1 \
  && same "detection Rust vs tests/golden/detection" \
  || { echo "DIFFERENT  detection Rust vs tests/golden/detection"; status=1; }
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
g++ -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/qtrain/qtrain_sweep" "$ROOT/scripts/cpp/qtrain_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/qtrain/qtrain_sweep" > "$TMP/qtrain/stdout.txt"
if cmp -s "$TMP/qtrain/stdout.txt" "$ROOT/tests/golden/qtrain/stdout.txt"; then
  same "qtrain stdout.txt (C++ vs tests/golden/qtrain)"
else
  echo "DIFFERENT  qtrain stdout.txt (C++ vs tests/golden/qtrain)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test qtrain_sweep >/dev/null 2>&1 \
  && same "qtrain Rust vs tests/golden/qtrain" \
  || { echo "DIFFERENT  qtrain Rust vs tests/golden/qtrain"; status=1; }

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
if cmp -s "$TMP/features/tables_golden.h" "$ROOT/tests/golden/features/tables.h"; then
  same "features tables.h (C++ vs tests/golden/features)"
else
  echo "DIFFERENT  features tables.h (C++ vs tests/golden/features)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test features_bench >/dev/null 2>&1 \
  && same "features Rust tables and hashes vs tests/golden/features" \
  || { echo "DIFFERENT  features Rust tables and hashes vs tests/golden/features"; status=1; }

echo "== qanomaly"
# tinymind's QKMeansAnomaly, QKMeansAnomalyTrainer, QDiagGaussianAnomaly,
# QGaussianAnomaly and QReconstructionError, with their builders, on random
# tables and streams; tests/qanomaly_sweep.rs checks the Rust side against the committed golden.
mkdir -p "$TMP/qanomaly"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/qanomaly/anomaly_sweep" "$ROOT/scripts/cpp/anomaly_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
"$TMP/qanomaly/anomaly_sweep" > "$TMP/qanomaly/stdout.txt"
if cmp -s "$TMP/qanomaly/stdout.txt" "$ROOT/tests/golden/qanomaly/stdout.txt"; then
  same "qanomaly stdout.txt (C++ vs tests/golden/qanomaly)"
else
  echo "DIFFERENT  qanomaly stdout.txt (C++ vs tests/golden/qanomaly)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test qanomaly_sweep >/dev/null 2>&1 \
  && same "qanomaly Rust vs tests/golden/qanomaly" \
  || { echo "DIFFERENT  qanomaly Rust vs tests/golden/qanomaly"; status=1; }

echo "== mel"
# tinymind's QLogMelSpectrogram, QMfcc and their table builders over frame
# lengths 4 to 1024; tests/mel_sweep.rs checks the Rust side against the
# committed golden.
mkdir -p "$TMP/mel"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/mel/mel_sweep" "$ROOT/scripts/cpp/mel_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
"$TMP/mel/mel_sweep" > "$TMP/mel/stdout.txt"
if cmp -s "$TMP/mel/stdout.txt" "$ROOT/tests/golden/mel/stdout.txt"; then
  same "mel stdout.txt (C++ vs tests/golden/mel)"
else
  echo "DIFFERENT  mel stdout.txt (C++ vs tests/golden/mel)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test mel_sweep >/dev/null 2>&1 \
  && same "mel Rust vs tests/golden/mel" \
  || { echo "DIFFERENT  mel Rust vs tests/golden/mel"; status=1; }

echo "== qfeatures"
# tinymind's QTimeStats, QBandEnergies and their band-table builders;
# tests/qfeatures_sweep.rs checks the Rust side against the committed golden.
mkdir -p "$TMP/qfeatures"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/qfeatures/qfeatures_sweep" \
  "$ROOT/scripts/cpp/qfeatures_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
"$TMP/qfeatures/qfeatures_sweep" > "$TMP/qfeatures/stdout.txt"
if cmp -s "$TMP/qfeatures/stdout.txt" "$ROOT/tests/golden/qfeatures/stdout.txt"; then
  same "qfeatures stdout.txt (C++ vs tests/golden/qfeatures)"
else
  echo "DIFFERENT  qfeatures stdout.txt (C++ vs tests/golden/qfeatures)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test qfeatures_sweep >/dev/null 2>&1 \
  && same "qfeatures Rust vs tests/golden/qfeatures" \
  || { echo "DIFFERENT  qfeatures Rust vs tests/golden/qfeatures"; status=1; }
# The Python mirror is tinymind's, unchanged: from its `import math` line to
# the C++ back end (`def write_tables_header(`), in ours to the Rust back end.
features_cpp() { awk '/^import math/{p=1} /^def write_tables_header\(/{exit} p' "$1"; }
features_rust() { awk '/^import math/{p=1} /^# The Rust back end/{exit} p' "$1"; }
if [ -n "$(features_cpp "$TINYMIND_DIR/apps/features/tinymind_features.py")" ] && \
   cmp -s <(features_cpp "$TINYMIND_DIR/apps/features/tinymind_features.py") \
          <(features_rust "$ROOT/tools/features/tinymind_features.py"); then
  same "sensor-feature mirror (tinymind's tinymind_features.py, verbatim)"
else
  echo "DIFFERENT  sensor-feature mirror vs tinymind's apps/features/tinymind_features.py"
  status=1
fi
# Its tests, with the Rust layers in place of the C++ header.
if (cd "$ROOT/tools/features" && "$PYTHON" -I -B test_features.py) > "$TMP/qfeatures/tool.txt" 2>&1; then
  same "sensor-feature mirror tests (mirror vs the Rust layers, emitted module)"
else
  echo "DIFFERENT  sensor-feature mirror tests (see below)"
  cat "$TMP/qfeatures/tool.txt"
  status=1
fi

# The tools' rounding helpers against the C library's lround (tinymind #461).
if "$PYTHON" -I -B "$ROOT/tools/test_rounding.py" > "$TMP/qfeatures/rounding.txt" 2>&1; then
  same "rounding helpers of the importers and the feature mirror (vs lround)"
else
  echo "DIFFERENT  rounding helpers of the importers and the feature mirror (see below)"
  cat "$TMP/qfeatures/rounding.txt"
  status=1
fi

echo "== head"
# tinymind's DenseHead and PrototypeHead (Q16.16, Q8.8, f64, f32);
# tests/head_sweep.rs checks the Rust heads against the committed golden, so the
# golden must still be what the C++ prints. -ffp-contract=off: the float heads'
# multiply-adds must not fuse.
mkdir -p "$TMP/head"
g++ -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/head/head_sweep" \
  "$ROOT/scripts/cpp/head_sweep.cpp" "$TINYMIND_DIR/cpp/lookupTables.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_USE_EXP_16_16=1 -DTINYMIND_USE_EXP_8_8=1
"$TMP/head/head_sweep" > "$TMP/head/stdout.txt"
if cmp -s "$TMP/head/stdout.txt" "$ROOT/tests/golden/head/stdout.txt"; then
  same "head stdout.txt (C++ vs tests/golden/head)"
else
  echo "DIFFERENT  head stdout.txt (C++ vs tests/golden/head)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test head_sweep >/dev/null 2>&1 \
  && same "head Rust vs tests/golden/head" \
  || { echo "DIFFERENT  head Rust vs tests/golden/head"; status=1; }

echo "== conv"
# tinymind's int8 convolution and pooling layers over random tensors;
# tests/conv_sweep.rs checks the Rust layers against the committed golden, so
# the golden must still be what the C++ prints.
mkdir -p "$TMP/conv"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/conv/conv_sweep" "$ROOT/scripts/cpp/conv_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/conv/conv_sweep" > "$TMP/conv/stdout.txt"
if cmp -s "$TMP/conv/stdout.txt" "$ROOT/tests/golden/conv/stdout.txt"; then
  same "conv stdout.txt (C++ vs tests/golden/conv)"
else
  echo "DIFFERENT  conv stdout.txt (C++ vs tests/golden/conv)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test conv_sweep >/dev/null 2>&1 \
  && same "conv Rust vs tests/golden/conv" \
  || { echo "DIFFERENT  conv Rust vs tests/golden/conv"; status=1; }

echo "== add"
# tinymind's int8 elementwise addition and its calibration;
# tests/add_sweep.rs checks the Rust layer against the committed golden.
mkdir -p "$TMP/add"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/add/add_sweep" "$ROOT/scripts/cpp/add_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/add/add_sweep" > "$TMP/add/stdout.txt"
if cmp -s "$TMP/add/stdout.txt" "$ROOT/tests/golden/add/stdout.txt"; then
  same "add stdout.txt (C++ vs tests/golden/add)"
else
  echo "DIFFERENT  add stdout.txt (C++ vs tests/golden/add)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test add_sweep >/dev/null 2>&1 \
  && same "add Rust vs tests/golden/add" \
  || { echo "DIFFERENT  add Rust vs tests/golden/add"; status=1; }

echo "== compose"
# tinymind's int8 QMul, QConcat2_2D and QPad2D with their calibration;
# tests/compose_sweep.rs checks the Rust layers against the committed golden.
mkdir -p "$TMP/compose"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/compose/compose_sweep" "$ROOT/scripts/cpp/compose_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/compose/compose_sweep" > "$TMP/compose/stdout.txt"
if cmp -s "$TMP/compose/stdout.txt" "$ROOT/tests/golden/compose/stdout.txt"; then
  same "compose stdout.txt (C++ vs tests/golden/compose)"
else
  echo "DIFFERENT  compose stdout.txt (C++ vs tests/golden/compose)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test compose_sweep >/dev/null 2>&1 \
  && same "compose Rust vs tests/golden/compose" \
  || { echo "DIFFERENT  compose Rust vs tests/golden/compose"; status=1; }

echo "== conv_general"
# tinymind's QConv2DGeneral (dilation, groups, depth multiplier),
# QConvTranspose2D and padded QMaxPool2D / QAvgPool2D (v21.0) over random
# tensors; tests/conv_general_sweep.rs checks the Rust layers against the
# committed golden.
mkdir -p "$TMP/conv_general"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/conv_general/conv_general_sweep" \
  "$ROOT/scripts/cpp/conv_general_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
"$TMP/conv_general/conv_general_sweep" > "$TMP/conv_general/stdout.txt"
if cmp -s "$TMP/conv_general/stdout.txt" "$ROOT/tests/golden/conv_general/stdout.txt"; then
  same "conv_general stdout.txt (C++ vs tests/golden/conv_general)"
else
  echo "DIFFERENT  conv_general stdout.txt (C++ vs tests/golden/conv_general)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test conv_general_sweep >/dev/null 2>&1 \
  && same "conv_general Rust vs tests/golden/conv_general" \
  || { echo "DIFFERENT  conv_general Rust vs tests/golden/conv_general"; status=1; }

echo "== broadcast"
# tinymind's QAddBroadcast, QMulBroadcast, QConcatSlice and
# QConcatSliceRequantized (v21.0); tests/broadcast_sweep.rs checks the Rust
# layers (and their in-place forms) against the committed golden.
mkdir -p "$TMP/broadcast"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/broadcast/broadcast_sweep" \
  "$ROOT/scripts/cpp/broadcast_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include"
"$TMP/broadcast/broadcast_sweep" > "$TMP/broadcast/stdout.txt"
if cmp -s "$TMP/broadcast/stdout.txt" "$ROOT/tests/golden/broadcast/stdout.txt"; then
  same "broadcast stdout.txt (C++ vs tests/golden/broadcast)"
else
  echo "DIFFERENT  broadcast stdout.txt (C++ vs tests/golden/broadcast)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test broadcast_sweep >/dev/null 2>&1 \
  && same "broadcast Rust vs tests/golden/broadcast" \
  || { echo "DIFFERENT  broadcast Rust vs tests/golden/broadcast"; status=1; }

echo "== weight_blob"
# tinymind's weight-blob runtime (qweightblob.hpp, v21.0, #320): CRC-32,
# checkWeightBlob on valid and damaged blobs, and the field decoders;
# tests/weight_blob_sweep.rs checks the Rust int8::weight_blob against the
# committed golden.
mkdir -p "$TMP/weight_blob"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/weight_blob/weight_blob_sweep" "$ROOT/scripts/cpp/weight_blob_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/weight_blob/weight_blob_sweep" > "$TMP/weight_blob/stdout.txt"
if cmp -s "$TMP/weight_blob/stdout.txt" "$ROOT/tests/golden/weight_blob/stdout.txt"; then
  same "weight_blob stdout.txt (C++ vs tests/golden/weight_blob)"
else
  echo "DIFFERENT  weight_blob stdout.txt (C++ vs tests/golden/weight_blob)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test weight_blob_sweep >/dev/null 2>&1 \
  && same "weight_blob Rust vs tests/golden/weight_blob" \
  || { echo "DIFFERENT  weight_blob Rust vs tests/golden/weight_blob"; status=1; }

echo "== palette"
# tinymind's palettized int8 layers (qpalette.hpp, v21.0): packPaletteIndices,
# QDensePalettized, QConv2DPalettized and QDepthwiseConv2DPalettized over
# random tensors; tests/palette_sweep.rs checks the Rust layers against the
# committed golden.
mkdir -p "$TMP/palette"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/palette/palette_sweep" "$ROOT/scripts/cpp/palette_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/palette/palette_sweep" > "$TMP/palette/stdout.txt"
if cmp -s "$TMP/palette/stdout.txt" "$ROOT/tests/golden/palette/stdout.txt"; then
  same "palette stdout.txt (C++ vs tests/golden/palette)"
else
  echo "DIFFERENT  palette stdout.txt (C++ vs tests/golden/palette)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test palette_sweep >/dev/null 2>&1 \
  && same "palette Rust vs tests/golden/palette" \
  || { echo "DIFFERENT  palette Rust vs tests/golden/palette"; status=1; }

echo "== recurrent_int8"
# tinymind's int8 QLSTMCell (int8 and int16 cell state) and QGRUCell with
# their calibration; tests/recurrent_int8_sweep.rs checks the Rust cells
# against the committed golden.
mkdir -p "$TMP/recurrent_int8"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/recurrent_int8/recurrent_sweep" \
  "$ROOT/scripts/cpp/recurrent_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/recurrent_int8/recurrent_sweep" > "$TMP/recurrent_int8/stdout.txt"
if cmp -s "$TMP/recurrent_int8/stdout.txt" "$ROOT/tests/golden/recurrent_int8/stdout.txt"; then
  same "recurrent_int8 stdout.txt (C++ vs tests/golden/recurrent_int8)"
else
  echo "DIFFERENT  recurrent_int8 stdout.txt (C++ vs tests/golden/recurrent_int8)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test recurrent_int8_sweep >/dev/null 2>&1 \
  && same "recurrent_int8 Rust vs tests/golden/recurrent_int8" \
  || { echo "DIFFERENT  recurrent_int8 Rust vs tests/golden/recurrent_int8"; status=1; }

echo "== sequence"
# tinymind's QLSTMSequence (TFLite's integer UNIDIRECTIONAL_SEQUENCE_LSTM) and
# QSVDF (int8 and int16 state); tests/sequence_sweep.rs checks the Rust layers
# against the committed golden.
mkdir -p "$TMP/sequence"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/sequence/sequence_sweep" \
  "$ROOT/scripts/cpp/sequence_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/sequence/sequence_sweep" > "$TMP/sequence/stdout.txt"
if cmp -s "$TMP/sequence/stdout.txt" "$ROOT/tests/golden/sequence/stdout.txt"; then
  same "sequence stdout.txt (C++ vs tests/golden/sequence)"
else
  echo "DIFFERENT  sequence stdout.txt (C++ vs tests/golden/sequence)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test sequence_sweep >/dev/null 2>&1 \
  && same "sequence Rust vs tests/golden/sequence" \
  || { echo "DIFFERENT  sequence Rust vs tests/golden/sequence"; status=1; }

echo "== pool_wide"
# tinymind's average pools at and past the sizes whose sum fits 32 bits
# (#399), with an int64_t accumulator; tests/pool_wide_sweep.rs checks the Rust
# layers against the committed golden.
mkdir -p "$TMP/pool_wide"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/pool_wide/pool_wide_sweep" \
  "$ROOT/scripts/cpp/pool_wide_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/pool_wide/pool_wide_sweep" > "$TMP/pool_wide/stdout.txt"
if cmp -s "$TMP/pool_wide/stdout.txt" "$ROOT/tests/golden/pool_wide/stdout.txt"; then
  same "pool_wide stdout.txt (C++ vs tests/golden/pool_wide)"
else
  echo "DIFFERENT  pool_wide stdout.txt (C++ vs tests/golden/pool_wide)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test pool_wide_sweep >/dev/null 2>&1 \
  && same "pool_wide Rust vs tests/golden/pool_wide" \
  || { echo "DIFFERENT  pool_wide Rust vs tests/golden/pool_wide"; status=1; }

echo "== elementwise"
# tinymind's QSub[Broadcast] (with buildQAddParams), QMinMaxBroadcast,
# QReduceMax, QArgMax, QPRelu and channel-padding QPad2D (v24.0);
# tests/elementwise_sweep.rs checks the Rust layers against the committed
# golden.
mkdir -p "$TMP/elementwise"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/elementwise/elementwise_sweep" \
  "$ROOT/scripts/cpp/elementwise_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/elementwise/elementwise_sweep" > "$TMP/elementwise/stdout.txt"
if cmp -s "$TMP/elementwise/stdout.txt" "$ROOT/tests/golden/elementwise/stdout.txt"; then
  same "elementwise stdout.txt (C++ vs tests/golden/elementwise)"
else
  echo "DIFFERENT  elementwise stdout.txt (C++ vs tests/golden/elementwise)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test elementwise_sweep >/dev/null 2>&1 \
  && same "elementwise Rust vs tests/golden/elementwise" \
  || { echo "DIFFERENT  elementwise Rust vs tests/golden/elementwise"; status=1; }

echo "== layout"
# tinymind's QTranspose, QResizeNearest2D, QResizeBilinear2D and
# QBatchMatMul (v24.0); tests/layout_sweep.rs checks the Rust layers against
# the committed golden.
mkdir -p "$TMP/layout"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/layout/layout_sweep" \
  "$ROOT/scripts/cpp/layout_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/layout/layout_sweep" > "$TMP/layout/stdout.txt"
if cmp -s "$TMP/layout/stdout.txt" "$ROOT/tests/golden/layout/stdout.txt"; then
  same "layout stdout.txt (C++ vs tests/golden/layout)"
else
  echo "DIFFERENT  layout stdout.txt (C++ vs tests/golden/layout)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test layout_sweep >/dev/null 2>&1 \
  && same "layout Rust vs tests/golden/layout" \
  || { echo "DIFFERENT  layout Rust vs tests/golden/layout"; status=1; }

echo "== tta"
# tinymind's integer test-time adaptation, QTTACalibrator and QTTAAdapter
# (cpp/qtta.hpp, v24.0); tests/tta_sweep.rs checks the Rust ones against the
# committed golden.
mkdir -p "$TMP/tta"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/tta/tta_sweep" \
  "$ROOT/scripts/cpp/tta_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/tta/tta_sweep" > "$TMP/tta/stdout.txt"
if cmp -s "$TMP/tta/stdout.txt" "$ROOT/tests/golden/tta/stdout.txt"; then
  same "tta stdout.txt (C++ vs tests/golden/tta)"
else
  echo "DIFFERENT  tta stdout.txt (C++ vs tests/golden/tta)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test tta_sweep >/dev/null 2>&1 \
  && same "tta Rust vs tests/golden/tta" \
  || { echo "DIFFERENT  tta Rust vs tests/golden/tta"; status=1; }

echo "== fomo"
# tinymind's FOMO centroid decoder, QFomoDecoder (cpp/qfomo.hpp, v25.0);
# tests/fomo_sweep.rs checks the Rust one against the committed golden.
mkdir -p "$TMP/fomo"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/fomo/fomo_sweep" \
  "$ROOT/scripts/cpp/fomo_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/fomo/fomo_sweep" > "$TMP/fomo/stdout.txt"
if cmp -s "$TMP/fomo/stdout.txt" "$ROOT/tests/golden/fomo/stdout.txt"; then
  same "fomo stdout.txt (C++ vs tests/golden/fomo)"
else
  echo "DIFFERENT  fomo stdout.txt (C++ vs tests/golden/fomo)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test fomo_sweep >/dev/null 2>&1 \
  && same "fomo Rust vs tests/golden/fomo" \
  || { echo "DIFFERENT  fomo Rust vs tests/golden/fomo"; status=1; }

echo "== microfrontend"
# tinymind's micro_speech audio front end, QMicroFrontend and its signal
# steps (cpp/qmicrofrontend.hpp, v25.0; float and std for its host-side
# twiddle builder); tests/microfrontend_sweep.rs checks the Rust one against
# the committed golden.
mkdir -p "$TMP/microfrontend"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/microfrontend/microfrontend_sweep" \
  "$ROOT/scripts/cpp/microfrontend_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/microfrontend/microfrontend_sweep" > "$TMP/microfrontend/stdout.txt"
if cmp -s "$TMP/microfrontend/stdout.txt" "$ROOT/tests/golden/microfrontend/stdout.txt"; then
  same "microfrontend stdout.txt (C++ vs tests/golden/microfrontend)"
else
  echo "DIFFERENT  microfrontend stdout.txt (C++ vs tests/golden/microfrontend)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test microfrontend_sweep >/dev/null 2>&1 \
  && same "microfrontend Rust vs tests/golden/microfrontend" \
  || { echo "DIFFERENT  microfrontend Rust vs tests/golden/microfrontend"; status=1; }

echo "== uncertainty"
# tinymind's uncertainty scores, gates, divergences and temporal tracker
# (cpp/quncertainty.hpp, v25.0); tests/uncertainty_sweep.rs checks the Rust
# ones against the committed golden.
mkdir -p "$TMP/uncertainty"
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/uncertainty/uncertainty_sweep" \
  "$ROOT/scripts/cpp/uncertainty_sweep.cpp" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/uncertainty/uncertainty_sweep" > "$TMP/uncertainty/stdout.txt"
if cmp -s "$TMP/uncertainty/stdout.txt" "$ROOT/tests/golden/uncertainty/stdout.txt"; then
  same "uncertainty stdout.txt (C++ vs tests/golden/uncertainty)"
else
  echo "DIFFERENT  uncertainty stdout.txt (C++ vs tests/golden/uncertainty)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test uncertainty_sweep >/dev/null 2>&1 \
  && same "uncertainty Rust vs tests/golden/uncertainty" \
  || { echo "DIFFERENT  uncertainty Rust vs tests/golden/uncertainty"; status=1; }
# The combiner fitter's mirror and fit are tinymind's, unchanged: from its
# `import argparse` line to the C++ back end (`def emit_cpp(`), in ours to
# the Rust back end.
uncertainty_cpp() { awk '/^import argparse/{p=1} /^def emit_cpp\(/{exit} p' "$1"; }
uncertainty_rust() { awk '/^import argparse/{p=1} /^# The Rust back end/{exit} p' "$1"; }
if [ -n "$(uncertainty_cpp "$TINYMIND_DIR/apps/uncertainty/tinymind_uncertainty.py")" ] && \
   cmp -s <(uncertainty_cpp "$TINYMIND_DIR/apps/uncertainty/tinymind_uncertainty.py") \
          <(uncertainty_rust "$ROOT/tools/uncertainty/tinymind_uncertainty.py"); then
  same "uncertainty combiner fitter (tinymind's tinymind_uncertainty.py, verbatim)"
else
  echo "DIFFERENT  uncertainty combiner fitter vs tinymind's apps/uncertainty/tinymind_uncertainty.py"
  status=1
fi
# Its tests, with the Rust tracker in place of the C++ header: the mirror
# against QTemporalUncertainty on random streams, the emitted module, the fit.
if (cd "$ROOT/tools/uncertainty" && "$PYTHON" -I -B test_uncertainty.py) > "$TMP/uncertainty/tool.txt" 2>&1; then
  same "uncertainty combiner fitter tests (mirror vs the Rust tracker, emitted module, fit)"
else
  echo "DIFFERENT  uncertainty combiner fitter tests (see below)"
  cat "$TMP/uncertainty/tool.txt"
  status=1
fi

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
g++ -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/kws_int8/kws_int8_dump" "$ROOT/scripts/cpp/kws_int8_dump.cpp" \
  -I"$TINYMIND_DIR/examples/kws_cortex_m_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1 -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/kws_int8/kws_int8_dump" > "$TMP/kws_int8/tensors.txt"
if cmp -s "$TMP/kws_int8/tensors.txt" "$ROOT/tests/golden/kws_int8/tensors.txt"; then
  same "kws_int8 tensors.txt (C++ vs tests/golden/kws_int8)"
else
  echo "DIFFERENT  kws_int8 tensors.txt (C++ vs tests/golden/kws_int8)"
  # Which tensors: one line each, so the names say where it starts.
  diff "$ROOT/tests/golden/kws_int8/tensors.txt" "$TMP/kws_int8/tensors.txt" | cut -c1-200 | head -20
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --features std --test kws_int8_golden >/dev/null 2>&1 \
  && same "kws_int8 Rust vs tests/golden/kws_int8" \
  || { echo "DIFFERENT  kws_int8 Rust vs tests/golden/kws_int8"; status=1; }

echo "== imported_mlp (PyTorch importer)"
export TINYMIND_DIR
mkdir -p "$TMP/imported"
# Same example model through tinymind's importer -> weights.hpp -> tinymind's C++ runtime.
"$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_mlp.py" --cpp "$TMP/imported/weights.hpp" >/dev/null
"$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_mlp.py" --model classifier --cpp "$TMP/imported/classifier.hpp" >/dev/null
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/imported/imported_mlp" "$ROOT/scripts/cpp/imported_mlp.cpp" \
  -I"$TMP/imported" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/imported/imported_mlp" > "$TMP/imported/cpp.txt"
"$ROOT/target/release/examples/imported_mlp" > "$TMP/imported/rust.txt"
if cmp -s "$TMP/imported/cpp.txt" "$TMP/imported/rust.txt"; then
  same "imported_mlp stdout.txt"
else
  echo "DIFFERENT  imported_mlp stdout.txt"
  status=1
fi
# The committed generated modules are exactly what this repo's importer writes.
for model in mlp classifier; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_mlp.py" --model "$model" --rust "$TMP/imported/$model.rs" >/dev/null
  if cmp -s "$TMP/imported/$model.rs" "$ROOT/examples/common/imported_${model}_model.rs"; then
    same "imported_mlp examples/common/imported_${model}_model.rs (regenerated)"
  else
    echo "DIFFERENT  imported_mlp examples/common/imported_${model}_model.rs (regenerated)"
    status=1
  fi
done
# Calibration and quantization parity with tinymind's importer on more models.
if "$PYTHON" -I -B "$ROOT/tools/import_pytorch/test_parity.py" > "$TMP/imported/parity.txt"; then
  same "importer parity ($(grep -c "^case.*IDENTICAL" "$TMP/imported/parity.txt") models, $(grep "softmax params" "$TMP/imported/parity.txt" | cut -d" " -f3-5) softmax calibrations)"
else
  cat "$TMP/imported/parity.txt"
  echo "DIFFERENT  importer parity"
  status=1
fi

echo "== imported_cnn (PyTorch importer, convolutional models)"
mkdir -p "$TMP/cnn"
# The same models through tinymind's importer -> headers -> tinymind's C++ runtime.
for model in cnn cnn_flat cnn_elu; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_cnn.py" --model "$model" --cpp "$TMP/cnn/$model.hpp" >/dev/null
done
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/cnn/imported_cnn" "$ROOT/scripts/cpp/imported_cnn.cpp" \
  -I"$TMP/cnn" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/cnn/imported_cnn" > "$TMP/cnn/cpp.txt"
"$ROOT/target/release/examples/imported_cnn" > "$TMP/cnn/rust.txt"
if cmp -s "$TMP/cnn/cpp.txt" "$TMP/cnn/rust.txt"; then
  same "imported_cnn stdout.txt"
else
  echo "DIFFERENT  imported_cnn stdout.txt"
  status=1
fi
# The committed generated modules are exactly what this repo's importer writes.
for model in cnn cnn_flat cnn_elu; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_cnn.py" --model "$model" --rust "$TMP/cnn/$model.rs" >/dev/null
  if cmp -s "$TMP/cnn/$model.rs" "$ROOT/examples/common/imported_${model}_model.rs"; then
    same "imported_cnn examples/common/imported_${model}_model.rs (regenerated)"
  else
    echo "DIFFERENT  imported_cnn examples/common/imported_${model}_model.rs (regenerated)"
    status=1
  fi
done

echo "== imported_lstm (PyTorch importer, LSTM models)"
# tinymind's importer has no LSTM: example_lstm.py --cpp writes the float scales,
# float LSTM biases and int8 weights, and imported_lstm.cpp builds every integer
# parameter with tinymind's calibration functions and runs its QLSTMCell.
mkdir -p "$TMP/lstm_import"
for model in lstm lstm_i8; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_lstm.py" --model "$model" --cpp "$TMP/lstm_import/$model.hpp" >/dev/null
done
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/lstm_import/imported_lstm" "$ROOT/scripts/cpp/imported_lstm.cpp" \
  -I"$TMP/lstm_import" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/lstm_import/imported_lstm" > "$TMP/lstm_import/cpp.txt"
"$ROOT/target/release/examples/imported_lstm" > "$TMP/lstm_import/rust.txt"
if cmp -s "$TMP/lstm_import/cpp.txt" "$TMP/lstm_import/rust.txt"; then
  same "imported_lstm stdout.txt"
else
  echo "DIFFERENT  imported_lstm stdout.txt"
  status=1
fi
if ! cmp -s "$TMP/lstm_import/cpp.txt" "$ROOT/tests/golden/imported_lstm/stdout.txt"; then
  echo "DIFFERENT  imported_lstm stdout.txt (C++ vs tests/golden/imported_lstm)"
  status=1
fi
# The committed generated modules are exactly what this repo's importer writes.
for model in lstm lstm_i8; do
  "$PYTHON" -I -B "$ROOT/tools/import_pytorch/example_lstm.py" --model "$model" --rust "$TMP/lstm_import/$model.rs" >/dev/null
  if cmp -s "$TMP/lstm_import/$model.rs" "$ROOT/examples/common/imported_${model}_model.rs"; then
    same "imported_lstm examples/common/imported_${model}_model.rs (regenerated)"
  else
    echo "DIFFERENT  imported_lstm examples/common/imported_${model}_model.rs (regenerated)"
    status=1
  fi
done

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
  TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_onnx.py" --model "$model" --cpp "$TMP/onnx" >/dev/null
done
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/onnx/imported_onnx" "$ROOT/scripts/cpp/imported_onnx.cpp" \
  -I"$TMP/onnx" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
"$TMP/onnx/imported_onnx" > "$TMP/onnx/cpp.txt"
"$ROOT/target/release/examples/imported_onnx" > "$TMP/onnx/rust.txt"
if cmp -s "$TMP/onnx/cpp.txt" "$TMP/onnx/rust.txt"; then
  same "imported_onnx stdout.txt"
else
  echo "DIFFERENT  imported_onnx stdout.txt"
  status=1
fi
if ! cmp -s "$TMP/onnx/cpp.txt" "$ROOT/tests/golden/imported_onnx/stdout.txt"; then
  echo "DIFFERENT  imported_onnx stdout.txt (C++ vs tests/golden/imported_onnx)"
  status=1
fi
for model in cnn cnn_qop mlp resnet resnet_qop cnn_int4 resnet_int4 cnn_16x8 resnet_qop_16x8; do
  "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_onnx.py" --model "$model" --rust "$TMP/onnx/$model.rs" >/dev/null
  if cmp -s "$TMP/onnx/$model.rs" "$ROOT/examples/common/imported_onnx_${model}_model.rs"; then
    same "imported_onnx examples/common/imported_onnx_${model}_model.rs (regenerated)"
  else
    echo "DIFFERENT  imported_onnx examples/common/imported_onnx_${model}_model.rs (regenerated)"
    status=1
  fi
done
# The importer's parser is tinymind's, unchanged: everything from its
# `from __future__` line to the end of check_layer_graph (which
# parse_onnx_model calls) appears verbatim in ours.
cpp_onnx="$TINYMIND_DIR/apps/import_onnx/tinymind_import_onnx.py"
parser_end='^        written\[origin(layer.output_name)\] = i$'
sed -n "/^from __future__/,/$parser_end/p" "$cpp_onnx" > "$TMP/onnx/parser_cpp.py"
sed -n "/^from __future__/,/$parser_end/p" "$ROOT/tools/import_onnx/tinymind_import_onnx.py" > "$TMP/onnx/parser_rs.py"
if [ -s "$TMP/onnx/parser_cpp.py" ] && cmp -s "$TMP/onnx/parser_cpp.py" "$TMP/onnx/parser_rs.py"; then
  same "import_onnx parser (tinymind's parse_onnx_model and check_layer_graph, verbatim)"
else
  echo "DIFFERENT  import_onnx parser vs tinymind's apps/import_onnx/tinymind_import_onnx.py"
  status=1
fi

echo "== onnx_layers (ONNX importer, tinymind v21.0's records)"
# Needs onnx in PYTHON. The models of tools/import_onnx/example_layers.py
# (general and transposed convolutions, padded pools, broadcast and constant
# adds and multiplications, concatenation, hard-swish and hard-sigmoid) go
# through tinymind's own code generator into onnx_<model>.hpp, and
# onnx_layers.cpp traces every layer of each through its forward()'s hook.
# tests/onnx_layers_golden.rs runs the Rust modules (stack and arena forms)
# against the same golden.
mkdir -p "$TMP/onnx_layers"
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_layers.py" --cpp "$TMP/onnx_layers" >/dev/null
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/onnx_layers/onnx_layers" "$ROOT/scripts/cpp/onnx_layers.cpp" \
  -I"$TMP/onnx_layers" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/onnx_layers/onnx_layers" "$TMP/onnx_layers" > "$TMP/onnx_layers/stdout.txt"
if cmp -s "$TMP/onnx_layers/stdout.txt" "$ROOT/tests/golden/onnx_layers/stdout.txt"; then
  same "onnx_layers stdout.txt (C++ vs tests/golden/onnx_layers)"
else
  echo "DIFFERENT  onnx_layers stdout.txt (C++ vs tests/golden/onnx_layers)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test onnx_layers_golden >/dev/null 2>&1 \
  && same "onnx_layers Rust vs tests/golden/onnx_layers" \
  || { echo "DIFFERENT  onnx_layers Rust vs tests/golden/onnx_layers"; status=1; }
"$PYTHON" -I -B "$ROOT/tools/import_onnx/example_layers.py" --rust "$TMP/onnx_layers/rs" >/dev/null
for f in se se_arena dilgroup dilgroup_arena tconv tconv_arena pools pools_arena bcadd bcadd_arena maxpools_16x8 maxpools_16x8_arena \
         se_blob dilgroup_blob tconv_blob pools_blob bcadd_blob pools_palette_blob \
         gelu gelu_arena gelu_qop gelu_qop_arena gelu_blob \
         elt0_arena elt1_arena elt2_arena layout_arena layout_qop_arena attention_arena attention_qop_arena elt1_blob layout_blob attention_blob \
         fomo fomo_arena fomo_qop fomo_qop_arena \
         pools_rows_arena pools_rows6_arena maxpools_rows5_arena cnn_rows_arena \
         ae ae_arena ae_16x8 ae_16x8_arena \
         elu elu_arena elu_qop elu_qop_arena elu_blob; do
  if cmp -s "$TMP/onnx_layers/rs/$f.rs" "$ROOT/tests/onnx_layers/$f.rs"; then
    same "onnx_layers tests/onnx_layers/$f.rs (regenerated)"
  else
    echo "DIFFERENT  onnx_layers tests/onnx_layers/$f.rs (regenerated)"
    status=1
  fi
done
if TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_layers.py" \
     --refusals "$TMP/onnx_layers/refusals" > "$TMP/onnx_layers/refusals.txt"; then
  same "onnx_layers refusals ($(wc -l < "$TMP/onnx_layers/refusals.txt") models reconstruction= refuses, same message)"
else
  echo "DIFFERENT  onnx_layers refusals:"
  grep DIFFERENT "$TMP/onnx_layers/refusals.txt"
  status=1
fi
# The order check of reconstruction= is tinymind's, verbatim.
order_check() { sed -n '/^def check_reconstruction_order/,/^                         "of several channels in NHWC/p' "$1"; }
if [ -n "$(order_check "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py")" ] && \
   cmp -s <(order_check "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py") \
          <(order_check "$ROOT/tools/import_onnx/tinymind_import_onnx.py"); then
  same "import_onnx reconstruction order check (tinymind's check_reconstruction_order, verbatim)"
else
  echo "DIFFERENT  import_onnx reconstruction order check vs tinymind's apps/import_onnx/tinymind_model_codegen.py"
  status=1
fi
# The weight blobs: tinymind's generator's (which onnx_layers.cpp bound), ours
# regenerated, and the committed ones the Rust test binds, byte for byte.
for f in se_blob dilgroup_blob tconv_blob pools_blob bcadd_blob pools_palette_blob gelu_blob \
         elt1_blob layout_blob attention_blob elu_blob; do
  if cmp -s "$TMP/onnx_layers/onnx_$f.bin" "$TMP/onnx_layers/rs/$f.bin" \
     && cmp -s "$TMP/onnx_layers/rs/$f.bin" "$ROOT/tests/onnx_layers/$f.bin"; then
    same "onnx_layers tests/onnx_layers/$f.bin (= tinymind's weight blob)"
  else
    echo "DIFFERENT  onnx_layers tests/onnx_layers/$f.bin vs tinymind's weight blob"
    status=1
  fi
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
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_train.py" --cpp "$TMP/onnx_train" >/dev/null
g++ -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/onnx_train/onnx_train" "$ROOT/scripts/cpp/onnx_train.cpp" \
  -I"$TMP/onnx_train" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1
"$TMP/onnx_train/onnx_train" > "$TMP/onnx_train/stdout.txt"
if cmp -s "$TMP/onnx_train/stdout.txt" "$ROOT/tests/golden/onnx_train/stdout.txt"; then
  same "onnx_train stdout.txt (C++ vs tests/golden/onnx_train)"
else
  echo "DIFFERENT  onnx_train stdout.txt (C++ vs tests/golden/onnx_train)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test onnx_train_golden >/dev/null 2>&1 \
  && same "onnx_train Rust vs tests/golden/onnx_train" \
  || { echo "DIFFERENT  onnx_train Rust vs tests/golden/onnx_train"; status=1; }
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_train.py" --rust "$TMP/onnx_train/rs" >/dev/null
for f in pools_double pools_q12_20 digits_float digits_q12_20 tflite_digits_double mlp_q16_16 residual_q16_16; do
  if cmp -s "$TMP/onnx_train/rs/$f.rs" "$ROOT/tests/onnx_train/$f.rs"; then
    same "onnx_train tests/onnx_train/$f.rs (regenerated)"
  else
    echo "DIFFERENT  onnx_train tests/onnx_train/$f.rs (regenerated)"
    status=1
  fi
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
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_adapt.py" --cpp "$TMP/onnx_adapt" >/dev/null
g++ -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/onnx_adapt/onnx_adapt" "$ROOT/scripts/cpp/onnx_adapt.cpp" \
  -I"$TMP/onnx_adapt" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1
"$TMP/onnx_adapt/onnx_adapt" > "$TMP/onnx_adapt/stdout.txt"
if cmp -s "$TMP/onnx_adapt/stdout.txt" "$ROOT/tests/golden/onnx_adapt/stdout.txt"; then
  same "onnx_adapt stdout.txt (C++ vs tests/golden/onnx_adapt)"
else
  echo "DIFFERENT  onnx_adapt stdout.txt (C++ vs tests/golden/onnx_adapt)"
  status=1
fi
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test onnx_adapt_golden >/dev/null 2>&1 \
  && same "onnx_adapt Rust vs tests/golden/onnx_adapt" \
  || { echo "DIFFERENT  onnx_adapt Rust vs tests/golden/onnx_adapt"; status=1; }
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_adapt.py" --rust "$TMP/onnx_adapt/rs" >/dev/null
for f in pools gelu gelu_mid digits tflite_digits; do
  if cmp -s "$TMP/onnx_adapt/rs/$f.rs" "$ROOT/tests/onnx_adapt/$f.rs"; then
    same "onnx_adapt tests/onnx_adapt/$f.rs (regenerated)"
  else
    echo "DIFFERENT  onnx_adapt tests/onnx_adapt/$f.rs (regenerated)"
    status=1
  fi
done
if TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_adapt.py" \
     --refusals "$TMP/onnx_adapt/refusals" > "$TMP/onnx_adapt/refusals.txt"; then
  same "onnx_adapt refusals ($(wc -l < "$TMP/onnx_adapt/refusals.txt") bad adapt= options, same message)"
else
  echo "DIFFERENT  onnx_adapt refusals:"
  grep DIFFERENT "$TMP/onnx_adapt/refusals.txt"
  status=1
fi

# The arena planner, the int4 and 16x8 helpers and the palette clustering
# are tinymind's code generator's, unchanged: everything from its "Static
# memory planning" banner to the end of pack_palette_indices (v21.0, #319).
cg_range() { awk '/^# Static memory planning/{p=1} p{print} p && /^def pack_palette_indices/{q=1} q && /^    return list\(stream/{exit}' "$1"; }
if cmp -s <(cg_range "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py") \
          <(cg_range "$ROOT/tools/import_onnx/tinymind_model_codegen.py"); then
  same "import_onnx code generator helpers (tinymind's planner, int4, 16x8 and palette, verbatim)"
else
  echo "DIFFERENT  import_onnx code generator helpers (tinymind's planner, int4, 16x8 and palette, verbatim)"
  status=1
fi
# So are the detection tables and the check of the anchors.
cg_detection() { awk '/^def _dequantized_quotients/{p=1} p{print} /^def detection_invalid_anchor/{q=1} q && /^    return None/{exit}' "$1"; }
if [ "$(cg_detection "$ROOT/tools/import_onnx/tinymind_model_codegen.py" | grep -c '^def ')" = 6 ] \
   && cmp -s <(cg_detection "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py") \
             <(cg_detection "$ROOT/tools/import_onnx/tinymind_model_codegen.py"); then
  same "import_onnx detection helpers (tinymind's tables and anchor check, verbatim)"
else
  echo "DIFFERENT  import_onnx detection helpers (tinymind's tables and anchor check, verbatim)"
  status=1
fi
# tinymind's int4 quantization-aware training helper, copied whole.
if cmp -s "$TINYMIND_DIR/apps/import_onnx/tinymind_qat.py" "$ROOT/tools/import_onnx/tinymind_qat.py"; then
  same "import_onnx tinymind_qat.py (tinymind's int4 QAT, verbatim)"
else
  echo "DIFFERENT  import_onnx tinymind_qat.py (tinymind's int4 QAT, verbatim)"
  status=1
fi

}

group_3() {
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
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/onnx_digits/onnx_digits_int8" \
  "$TINYMIND_DIR/examples/onnx_digits_int8/onnx_digits_int8.cpp" -I"$TINYMIND_DIR/examples/onnx_digits_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
mkdir -p "$TMP/onnx_digits/run/models"
cp "$TINYMIND_DIR"/examples/onnx_digits_int8/models/*.bin "$TMP/onnx_digits/run/models/"
(cd "$TMP/onnx_digits/run/cpp" && ../../onnx_digits_int8 > stdout.txt)
"$ROOT/target/release/examples/onnx_digits_int8" "$TMP/onnx_digits/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TINYMIND_DIR/examples/onnx_digits_int8/models" \
  > "$TMP/onnx_digits/rust/stdout.txt"
for f in stdout.txt onnx_digits_int8.csv onnx_digits_int8_plan.csv onnx_digits_int8_summary.csv \
         onnx_digits_int8_logits.csv; do
  if cmp -s "$TMP/onnx_digits/run/cpp/$f" "$TMP/onnx_digits/rust/$f"; then
    same "onnx_digits_int8 $f"
  else
    echo "DIFFERENT  onnx_digits_int8 $f"
    status=1
  fi
done
# The drift study (--drift, tinymind #358): the adaptive model (model_adapt.hpp
# / onnx_digits_adapt_model.rs) on the test digits through 20 simulated
# sensor drifts and a growing one, calibrated on 256 training digits, which
# the C++ reads from ../../optical_digits as well.
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TMP/onnx_digits/optical_digits/"
mkdir -p "$TMP/onnx_digits/run/drift" "$TMP/onnx_digits/rust_drift"
(cd "$TMP/onnx_digits/run/drift" && ../../onnx_digits_int8 --drift > stdout.txt)
"$ROOT/target/release/examples/onnx_digits_int8" --drift "$TMP/onnx_digits/rust_drift" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" \
  > "$TMP/onnx_digits/rust_drift/stdout.txt"
for f in stdout.txt onnx_digits_int8_drift.csv onnx_digits_int8_drift_stream.csv; do
  if cmp -s "$TMP/onnx_digits/run/drift/$f" "$TMP/onnx_digits/rust_drift/$f"; then
    same "onnx_digits_int8 --drift $f"
  else
    echo "DIFFERENT  onnx_digits_int8 --drift $f"
    status=1
  fi
done
# The uncertainty study: the training frames for the combiner's fitter
# (--uncertainty-train) and the three scores on a simulated camera stream
# (--uncertainty), with the combiner tinymind (C++) commits.
mkdir -p "$TMP/onnx_digits/run/uncertainty" "$TMP/onnx_digits/rust_uncertainty"
(cd "$TMP/onnx_digits/run/uncertainty" && ../../onnx_digits_int8 --uncertainty-train > stdout_train.txt \
  && ../../onnx_digits_int8 --uncertainty > stdout.txt)
"$ROOT/target/release/examples/onnx_digits_int8" --uncertainty-train "$TMP/onnx_digits/rust_uncertainty" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" > "$TMP/onnx_digits/rust_uncertainty/stdout_train.txt"
"$ROOT/target/release/examples/onnx_digits_int8" --uncertainty "$TMP/onnx_digits/rust_uncertainty" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" \
  > "$TMP/onnx_digits/rust_uncertainty/stdout.txt"
for f in stdout_train.txt onnx_digits_int8_uncertainty_train.csv stdout.txt onnx_digits_int8_uncertainty.csv \
         onnx_digits_int8_uncertainty_curve.csv; do
  if cmp -s "$TMP/onnx_digits/run/uncertainty/$f" "$TMP/onnx_digits/rust_uncertainty/$f"; then
    same "onnx_digits_int8 --uncertainty $f"
  else
    echo "DIFFERENT  onnx_digits_int8 --uncertainty $f"
    status=1
  fi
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
  echo "DIFFERENT  onnx_digits_int8 uncertainty combiner"
  cat "$TMP/onnx_digits/rust_uncertainty/fit.txt"
  status=1
fi
mkdir -p "$TMP/onnx_digits/gen" "$TMP/onnx_digits/blobs"
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_digits.py" "$TMP/onnx_digits/gen" \
  "$TMP/onnx_digits/blobs" >/dev/null
for f in onnx_digits_model.rs onnx_digits_int4_model.rs onnx_digits_16x8_model.rs onnx_digits_palette_model.rs \
         onnx_digits_blob_model.rs onnx_digits_adapt_model.rs onnx_digits_reference.rs; do
  if cmp -s "$TMP/onnx_digits/gen/$f" "$ROOT/examples/common/$f"; then
    same "onnx_digits_int8 examples/common/$f (regenerated)"
  else
    echo "DIFFERENT  onnx_digits_int8 examples/common/$f (regenerated)"
    status=1
  fi
done
# The weight blobs our writer (tinymind's weights_blob, verbatim) writes are
# tinymind's committed ones, byte for byte, and so are our copies in data/
# (which the golden test binds).
for f in digits_int8.bin digits_qat_int8.bin; do
  if cmp -s "$TMP/onnx_digits/blobs/$f" "$TINYMIND_DIR/examples/onnx_digits_int8/models/$f" \
     && cmp -s "$ROOT/data/$f" "$TINYMIND_DIR/examples/onnx_digits_int8/models/$f"; then
    same "onnx_digits_int8 data/$f (written by our importer = tinymind's)"
  else
    echo "DIFFERENT  onnx_digits_int8 data/$f vs tinymind's examples/onnx_digits_int8/models/$f"
    status=1
  fi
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
g++ -g -O3 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -o "$TMP/odt/int8_on_device_training" \
  "$TINYMIND_DIR/examples/int8_on_device_training/int8_on_device_training.cpp" \
  -I"$TINYMIND_DIR/examples/int8_on_device_training" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" \
  -I"$TINYMIND_DIR/include" -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
(cd "$TMP/odt/run/cpp" && ../../int8_on_device_training > stdout.txt) &
odt_cpp=$!
"$ROOT/target/release/examples/int8_on_device_training" "$TMP/odt/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" \
  > "$TMP/odt/rust/stdout.txt"
wait "$odt_cpp"
for f in stdout.txt int8_on_device_training.csv int8_on_device_training_summary.csv \
         int8_on_device_training_memory.csv; do
  if cmp -s "$TMP/odt/run/cpp/$f" "$TMP/odt/rust/$f"; then
    same "int8_on_device_training $f"
  else
    echo "DIFFERENT  int8_on_device_training $f"
    status=1
  fi
done
cargo test -q --manifest-path "$ROOT/Cargo.toml" --test on_device_training_golden >/dev/null 2>&1 \
  && same "int8_on_device_training Rust vs tests/golden/on_device_training (memory, shipped model, six runs)" \
  || { echo "DIFFERENT  int8_on_device_training Rust vs tests/golden/on_device_training"; status=1; }
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_onnx/example_training.py" "$TMP/odt/gen" >/dev/null
odt_models=0
for f in "$ROOT"/examples/common/on_device_training_*_model.rs; do
  b="$(basename "$f")"
  odt_models=$((odt_models + 1))
  cmp -s "$TMP/odt/gen/$b" "$f" || { echo "DIFFERENT  int8_on_device_training examples/common/$b (regenerated)"; status=1; }
done
if [ "$odt_models" -eq 12 ] && [ "$(ls "$TMP/odt/gen" | wc -l)" -eq 12 ]; then
  same "int8_on_device_training examples/common/on_device_training_*_model.rs (12 regenerated)"
else
  echo "DIFFERENT  int8_on_device_training: $odt_models committed modules, $(ls "$TMP/odt/gen" | wc -l) generated"
  status=1
fi

}

group_4() {
echo "== tflite_digits_int8 (TFLite importer)"
# tinymind's example runs the model.hpp its train.py generated from the
# .tflite file it commits; ours runs the module
# tools/import_tflite/example_digits.py generates from the same file. Flags
# from examples/tflite_digits_int8/Makefile's release target. The C++ reads its
# test set from ../../optical_digits, relative to where it runs, and exits
# with 1 if any output differs from TFLite Micro's.
mkdir -p "$TMP/tflite_digits/optical_digits" "$TMP/tflite_digits/run/cpp" "$TMP/tflite_digits/rust"
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TMP/tflite_digits/optical_digits/"
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/tflite_digits/tflite_digits_int8" \
  "$TINYMIND_DIR/examples/tflite_digits_int8/tflite_digits_int8.cpp" -I"$TINYMIND_DIR/examples/tflite_digits_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
if ! (cd "$TMP/tflite_digits/run/cpp" && ../../tflite_digits_int8 > stdout.txt); then
  echo "DIFFERENT  tflite_digits_int8: the C++ example's outputs differ from TFLite Micro's"
  status=1
fi
if ! "$ROOT/target/release/examples/tflite_digits_int8" "$TMP/tflite_digits/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" > "$TMP/tflite_digits/rust/stdout.txt"; then
  echo "DIFFERENT  tflite_digits_int8: the Rust example's outputs differ from TFLite Micro's"
  status=1
fi
for f in stdout.txt tflite_digits_int8.csv tflite_digits_int8_plan.csv tflite_digits_int8_summary.csv; do
  if cmp -s "$TMP/tflite_digits/run/cpp/$f" "$TMP/tflite_digits/rust/$f"; then
    same "tflite_digits_int8 $f"
  else
    echo "DIFFERENT  tflite_digits_int8 $f"
    status=1
  fi
done
if cmp -s "$ROOT/data/digits_int8.tflite" "$TINYMIND_DIR/examples/tflite_digits_int8/models/digits_int8.tflite"; then
  same "data/digits_int8.tflite (the model to try the importer on)"
else
  echo "DIFFERENT  data/digits_int8.tflite"
  status=1
fi
mkdir -p "$TMP/tflite_digits/gen"
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/example_digits.py" "$TMP/tflite_digits/gen" >/dev/null
for f in tflite_digits_model.rs tflite_digits_reference.rs; do
  if cmp -s "$TMP/tflite_digits/gen/$f" "$ROOT/examples/common/$f"; then
    same "tflite_digits_int8 examples/common/$f (regenerated)"
  else
    echo "DIFFERENT  tflite_digits_int8 examples/common/$f (regenerated)"
    status=1
  fi
done

# The importer's front end is tinymind's, unchanged: tflite_flatbuffer.py
# whole, and tinymind_import_tflite.py from its `from __future__` line to the
# end of model_io (the TFLite Micro arithmetic and parse_tflite_model).
if cmp -s "$TINYMIND_DIR/apps/import_tflite/tflite_flatbuffer.py" "$ROOT/tools/import_tflite/tflite_flatbuffer.py"; then
  same "import_tflite tflite_flatbuffer.py (tinymind's flatbuffer reader, verbatim)"
else
  echo "DIFFERENT  import_tflite tflite_flatbuffer.py vs tinymind's apps/import_tflite"
  status=1
fi
tflite_front() { awk '/^from __future__/{p=1} /^def import_tflite_model\(/{exit} p' "$1"; }
if [ -n "$(tflite_front "$TINYMIND_DIR/apps/import_tflite/tinymind_import_tflite.py")" ] && \
   cmp -s <(tflite_front "$TINYMIND_DIR/apps/import_tflite/tinymind_import_tflite.py") \
          <(tflite_front "$ROOT/tools/import_tflite/tinymind_import_tflite.py"); then
  same "import_tflite parser (tinymind's TFLM arithmetic and parse_tflite_model, verbatim)"
else
  echo "DIFFERENT  import_tflite parser vs tinymind's apps/import_tflite/tinymind_import_tflite.py"
  status=1
fi
# The audio front end importer's parser is tinymind's, unchanged: from its
# `from __future__` line to the C++ back end (`def _array(`), in ours to the
# Rust back end.
frontend_cpp() { awk '/^from __future__/{p=1} /^def _array\(/{exit} p' "$1"; }
frontend_rust() { awk '/^from __future__/{p=1} /^# The Rust back end/{exit} p' "$1"; }
if [ -n "$(frontend_cpp "$TINYMIND_DIR/apps/import_tflite/tinymind_import_frontend.py")" ] && \
   cmp -s <(frontend_cpp "$TINYMIND_DIR/apps/import_tflite/tinymind_import_frontend.py") \
          <(frontend_rust "$ROOT/tools/import_tflite/tinymind_import_frontend.py"); then
  same "import_tflite audio front end parser (tinymind's tinymind_import_frontend.py, verbatim)"
else
  echo "DIFFERENT  import_tflite audio front end parser vs tinymind's apps/import_tflite/tinymind_import_frontend.py"
  status=1
fi

echo "== tflite_fomo_digits_int8 (TFLite importer: per-cell softmax, FOMO decoder)"
# tinymind's example runs the model.hpp its train.py generated (with fomo=10)
# from the .tflite file it commits; ours runs the module
# tools/import_tflite/example_fomo.py generates from the same file. Flags from
# examples/tflite_fomo_digits_int8/Makefile's release target. The C++ reads
# its test set from ../../optical_digits, relative to where it runs, and exits
# with 1 if any output or detection count differs from TFLite Micro's.
mkdir -p "$TMP/tflite_fomo/optical_digits" "$TMP/tflite_fomo/run/cpp" "$TMP/tflite_fomo/rust"
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TMP/tflite_fomo/optical_digits/"
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/tflite_fomo/tflite_fomo_digits_int8" \
  "$TINYMIND_DIR/examples/tflite_fomo_digits_int8/tflite_fomo_digits_int8.cpp" \
  -I"$TINYMIND_DIR/examples/tflite_fomo_digits_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
if ! (cd "$TMP/tflite_fomo/run/cpp" && ../../tflite_fomo_digits_int8 > stdout.txt \
      && ../../tflite_fomo_digits_int8 --golden > golden.txt); then
  echo "DIFFERENT  tflite_fomo_digits_int8: the C++ example differs from TFLite Micro"
  status=1
fi
if ! "$ROOT/target/release/examples/tflite_fomo_digits_int8" "$TMP/tflite_fomo/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" > "$TMP/tflite_fomo/rust/stdout.txt" \
  || ! "$ROOT/target/release/examples/tflite_fomo_digits_int8" --golden "$TMP/tflite_fomo/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" > "$TMP/tflite_fomo/rust/golden.txt"; then
  echo "DIFFERENT  tflite_fomo_digits_int8: the Rust example differs from TFLite Micro"
  status=1
fi
for f in stdout.txt golden.txt tflite_fomo_digits_int8.csv tflite_fomo_digits_int8_thresholds.csv \
         tflite_fomo_digits_int8_scenes.csv; do
  if cmp -s "$TMP/tflite_fomo/run/cpp/$f" "$TMP/tflite_fomo/rust/$f"; then
    same "tflite_fomo_digits_int8 $f"
  else
    echo "DIFFERENT  tflite_fomo_digits_int8 $f"
    status=1
  fi
done
mkdir -p "$TMP/tflite_fomo/gen"
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/example_fomo.py" "$TMP/tflite_fomo/gen" >/dev/null
for f in tflite_fomo_digits_model.rs tflite_fomo_digits_reference.rs; do
  if cmp -s "$TMP/tflite_fomo/gen/$f" "$ROOT/examples/common/$f"; then
    same "tflite_fomo_digits_int8 examples/common/$f (regenerated)"
  else
    echo "DIFFERENT  tflite_fomo_digits_int8 examples/common/$f (regenerated)"
    status=1
  fi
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
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/tflite_ae/tflite_autoencoder_digits_int8" \
  "$TINYMIND_DIR/examples/tflite_autoencoder_digits_int8/tflite_autoencoder_digits_int8.cpp" \
  -I"$TINYMIND_DIR/examples/tflite_autoencoder_digits_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=1 -DTINYMIND_ENABLE_STD=1
if ! (cd "$TMP/tflite_ae/run/cpp" && ../../tflite_autoencoder_digits_int8 > stdout.txt \
      && ../../tflite_autoencoder_digits_int8 --golden > golden.txt); then
  echo "DIFFERENT  tflite_autoencoder_digits_int8: the C++ example differs from TFLite Micro"
  status=1
fi
ae_digits=("$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes")
if ! "$ROOT/target/release/examples/tflite_autoencoder_digits_int8" "$TMP/tflite_ae/rust" \
  "${ae_digits[@]}" > "$TMP/tflite_ae/rust/stdout.txt" \
  || ! "$ROOT/target/release/examples/tflite_autoencoder_digits_int8" --golden "$TMP/tflite_ae/rust" \
  "${ae_digits[@]}" > "$TMP/tflite_ae/rust/golden.txt"; then
  echo "DIFFERENT  tflite_autoencoder_digits_int8: the Rust example differs from TFLite Micro"
  status=1
fi
for f in stdout.txt golden.txt tflite_autoencoder_digits_int8.csv tflite_autoencoder_digits_int8_scores.csv \
         tflite_autoencoder_digits_int8_images.csv tflite_autoencoder_digits_int8_stream.csv; do
  if cmp -s "$TMP/tflite_ae/run/cpp/$f" "$TMP/tflite_ae/rust/$f"; then
    same "tflite_autoencoder_digits_int8 $f"
  else
    echo "DIFFERENT  tflite_autoencoder_digits_int8 $f"
    status=1
  fi
done
mkdir -p "$TMP/tflite_ae/gen"
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/example_autoencoder.py" "$TMP/tflite_ae/gen" >/dev/null
for f in tflite_autoencoder_digits_model.rs tflite_autoencoder_digits_reference.rs; do
  if cmp -s "$TMP/tflite_ae/gen/$f" "$ROOT/examples/common/$f"; then
    same "tflite_autoencoder_digits_int8 examples/common/$f (regenerated)"
  else
    echo "DIFFERENT  tflite_autoencoder_digits_int8 examples/common/$f (regenerated)"
    status=1
  fi
done

echo "== tflite_eegnet_int8 (TFLite importer: ELU, two layer orders)"
# tinymind's example runs the two models its train.py generated from the .tflite
# files it commits; ours runs the modules tools/import_tflite/example_eegnet.py
# generates from the same files. Flags from examples/tflite_eegnet_int8/Makefile's
# release target. The C++ exits with 1 if any output differs from TFLite
# Micro's. Its --test-set file (every test trial, 7 MB) is in neither
# repository, so both sides get one built from the 20 committed trials.
mkdir -p "$TMP/tflite_eegnet/cpp" "$TMP/tflite_eegnet/rust" "$TMP/tflite_eegnet/gen"
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/example_eegnet.py" \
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
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/tflite_eegnet/tflite_eegnet_int8" \
  "$TINYMIND_DIR/examples/tflite_eegnet_int8/tflite_eegnet_int8.cpp" \
  -I"$TINYMIND_DIR/examples/tflite_eegnet_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
if ! (cd "$TMP/tflite_eegnet/cpp" && ../tflite_eegnet_int8 > stdout.txt \
      && ../tflite_eegnet_int8 --golden > golden.txt \
      && ../tflite_eegnet_int8 --test-set ../test_set.bin > test_set.txt); then
  echo "DIFFERENT  tflite_eegnet_int8: the C++ example differs from TFLite Micro"
  status=1
fi
eegnet="$ROOT/target/release/examples/tflite_eegnet_int8"
if ! "$eegnet" "$TMP/tflite_eegnet/rust" > "$TMP/tflite_eegnet/rust/stdout.txt" \
  || ! "$eegnet" --golden > "$TMP/tflite_eegnet/rust/golden.txt" \
  || ! "$eegnet" --test-set "$TMP/tflite_eegnet/test_set.bin" "$TMP/tflite_eegnet/rust" \
  > "$TMP/tflite_eegnet/rust/test_set.txt"; then
  echo "DIFFERENT  tflite_eegnet_int8: the Rust example differs from TFLite Micro"
  status=1
fi
for f in stdout.txt golden.txt test_set.txt tflite_eegnet_int8.csv tflite_eegnet_int8_summary.csv \
         tflite_eegnet_int8_test_set.csv; do
  if cmp -s "$TMP/tflite_eegnet/cpp/$f" "$TMP/tflite_eegnet/rust/$f"; then
    same "tflite_eegnet_int8 $f"
  else
    echo "DIFFERENT  tflite_eegnet_int8 $f"
    status=1
  fi
done
for f in examples/common/tflite_eegnet_published_model.rs examples/common/tflite_eegnet_swapped_model.rs \
         examples/common/tflite_eegnet_reference.rs data/eeg_trials.bin; do
  if cmp -s "$TMP/tflite_eegnet/gen/$(basename "$f")" "$ROOT/$f"; then
    same "tflite_eegnet_int8 $f (regenerated)"
  else
    echo "DIFFERENT  tflite_eegnet_int8 $f (regenerated)"
    status=1
  fi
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
  if cmp -s "$TINYMIND_DIR/examples/tflite_micro_speech_int8/testdata/${n}_1000ms.wav" "$ROOT/data/${n}_1000ms.wav"; then
    same "tflite_micro_speech_int8 data/${n}_1000ms.wav (tinymind's recording)"
  else
    echo "DIFFERENT  tflite_micro_speech_int8 data/${n}_1000ms.wav vs tinymind's recording"
    status=1
  fi
done
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/micro_speech/tflite_micro_speech_int8" \
  "$TINYMIND_DIR/examples/tflite_micro_speech_int8/tflite_micro_speech_int8.cpp" \
  -I"$TINYMIND_DIR/examples/tflite_micro_speech_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
if ! (cd "$TMP/micro_speech/run/cpp" && ../../tflite_micro_speech_int8 > stdout.txt \
      && ../../tflite_micro_speech_int8 --golden > golden.txt); then
  echo "DIFFERENT  tflite_micro_speech_int8: the C++ example differs from TFLite Micro"
  status=1
fi
if ! "$ROOT/target/release/examples/tflite_micro_speech_int8" "$TMP/micro_speech/rust" \
  > "$TMP/micro_speech/rust/stdout.txt" \
  || ! "$ROOT/target/release/examples/tflite_micro_speech_int8" --golden > "$TMP/micro_speech/rust/golden.txt"; then
  echo "DIFFERENT  tflite_micro_speech_int8: the Rust example differs from TFLite Micro"
  status=1
fi
for f in stdout.txt golden.txt tflite_micro_speech_int8_features.csv tflite_micro_speech_int8_stream.csv; do
  if cmp -s "$TMP/micro_speech/run/cpp/$f" "$TMP/micro_speech/rust/$f"; then
    same "tflite_micro_speech_int8 $f"
  else
    echo "DIFFERENT  tflite_micro_speech_int8 $f"
    status=1
  fi
done
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/example_micro_speech.py" "$TMP/micro_speech/gen" >/dev/null
for f in tflite_micro_speech_frontend.rs tflite_micro_speech_model.rs tflite_micro_speech_reference.rs; do
  if cmp -s "$TMP/micro_speech/gen/$f" "$ROOT/examples/common/$f"; then
    same "tflite_micro_speech_int8 examples/common/$f (regenerated)"
  else
    echo "DIFFERENT  tflite_micro_speech_int8 examples/common/$f (regenerated)"
    status=1
  fi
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
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/mnv3/tflite_mobilenet_v3_int8" \
  "$TINYMIND_DIR/examples/tflite_mobilenet_v3_int8/tflite_mobilenet_v3_int8.cpp" \
  -I"$TINYMIND_DIR/examples/tflite_mobilenet_v3_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
if ! (cd "$TMP/mnv3/run/cpp" && ../../tflite_mobilenet_v3_int8 > stdout.txt); then
  echo "DIFFERENT  tflite_mobilenet_v3_int8: the C++ example's outputs differ from TFLite Micro's"
  status=1
fi
if ! "$ROOT/target/release/examples/tflite_mobilenet_v3_int8" "$TMP/mnv3/rust" \
  "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" > "$TMP/mnv3/rust/stdout.txt"; then
  echo "DIFFERENT  tflite_mobilenet_v3_int8: the Rust example's outputs differ from TFLite Micro's"
  status=1
fi
for f in stdout.txt tflite_mobilenet_v3_int8.csv tflite_mobilenet_v3_int8_gates.csv tflite_mobilenet_v3_int8_summary.csv; do
  if cmp -s "$TMP/mnv3/run/cpp/$f" "$TMP/mnv3/rust/$f"; then
    same "tflite_mobilenet_v3_int8 $f"
  else
    echo "DIFFERENT  tflite_mobilenet_v3_int8 $f"
    status=1
  fi
done
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/example_mobilenet_v3.py" "$TMP/mnv3/gen" >/dev/null
for f in tflite_mobilenet_v3_model.rs tflite_mobilenet_v3_reference.rs; do
  if cmp -s "$TMP/mnv3/gen/$f" "$ROOT/examples/common/$f"; then
    same "tflite_mobilenet_v3_int8 examples/common/$f (regenerated)"
  else
    echo "DIFFERENT  tflite_mobilenet_v3_int8 examples/common/$f (regenerated)"
    status=1
  fi
done

echo "== tflite_streaming_int8 (TFLite importer, step())"
# tinymind's example runs the model.hpp (forward over a window) and
# model_stream.hpp (step, one frame per call) its train.py generated from the
# .tflite file it commits; ours runs the two modules
# tools/import_tflite/example_streaming.py generates from the same file. Flags
# from examples/tflite_streaming_int8/Makefile's release target. Both exit
# with 1 if any output of step() or forward() differs from TFLite Micro's.
mkdir -p "$TMP/tflite_streaming/cpp" "$TMP/tflite_streaming/rust"
g++ -g -O3 -Wall -Wextra -Werror -Wpedantic -o "$TMP/tflite_streaming/tflite_streaming_int8" \
  "$TINYMIND_DIR/examples/tflite_streaming_int8/tflite_streaming_int8.cpp" \
  -I"$TINYMIND_DIR/examples/tflite_streaming_int8" \
  -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" \
  -DTINYMIND_ENABLE_QUANTIZATION=1 -DTINYMIND_ENABLE_FLOAT=0 -DTINYMIND_ENABLE_STD=0
if ! (cd "$TMP/tflite_streaming/cpp" && ../tflite_streaming_int8 > stdout.txt); then
  echo "DIFFERENT  tflite_streaming_int8: the C++ example's outputs differ from TFLite Micro's"
  status=1
fi
if ! "$ROOT/target/release/examples/tflite_streaming_int8" "$TMP/tflite_streaming/rust" \
  > "$TMP/tflite_streaming/rust/stdout.txt"; then
  echo "DIFFERENT  tflite_streaming_int8: the Rust example's outputs differ from TFLite Micro's"
  status=1
fi
for f in stdout.txt tflite_streaming_int8.csv tflite_streaming_int8_summary.csv; do
  if cmp -s "$TMP/tflite_streaming/cpp/$f" "$TMP/tflite_streaming/rust/$f"; then
    same "tflite_streaming_int8 $f"
  else
    echo "DIFFERENT  tflite_streaming_int8 $f"
    status=1
  fi
done
mkdir -p "$TMP/tflite_streaming/gen"
TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/example_streaming.py" "$TMP/tflite_streaming/gen" >/dev/null
for f in tflite_streaming_model.rs tflite_streaming_step_model.rs tflite_streaming_reference.rs; do
  if cmp -s "$TMP/tflite_streaming/gen/$f" "$ROOT/examples/common/$f"; then
    same "tflite_streaming_int8 examples/common/$f (regenerated)"
  else
    echo "DIFFERENT  tflite_streaming_int8 examples/common/$f (regenerated)"
    status=1
  fi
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
if [ -n "$(stream_range "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py")" ] && \
   cmp -s <(stream_range "$TINYMIND_DIR/apps/import_onnx/tinymind_model_codegen.py") \
          <(stream_range "$ROOT/tools/import_onnx/tinymind_model_codegen.py"); then
  same "import_onnx streaming planner, weight-blob writer and training planner (tinymind's plan_stream, weights_blob and plan_training, verbatim)"
else
  echo "DIFFERENT  import_onnx streaming planner, weight-blob writer and training planner vs tinymind's apps/import_onnx/tinymind_model_codegen.py"
  status=1
fi

echo "== import_tflite (TFLite translator)"
# Needs tflite and flatbuffers in PYTHON. The MLPerf Tiny keyword-spotting and
# image-classification models are downloaded at tinymind's pinned commit
# (cached in target/tflite-models, which CI keeps between runs).
if "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_translator.py" > "$TMP/tflite_unit.txt"; then
  same "TFLite translator softmax and ADD params, activation ranges, model download retries"
else
  cat "$TMP/tflite_unit.txt"
  echo "DIFFERENT  TFLite translator softmax and ADD params, activation ranges, model download retries"
  status=1
fi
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
if "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_ops.py" > "$TMP/tflite_ops.txt" 2>&1; then
  same "TFLite translator PAD, MUL, CONCATENATION: output = TFLite reference kernels"
else
  cat "$TMP/tflite_ops.txt"
  echo "DIFFERENT  TFLite translator PAD, MUL, CONCATENATION"
  status=1
fi

echo "== import_tflite (TFLite importer)"
# The port of tinymind's apps/import_tflite on every operator it supports:
# small models from tools/import_tflite/tflite_build.py, imported by ours
# (arena and local-buffer forms) and by tinymind's importer (model.hpp, built
# here), every output byte equal; with tflite-micro in PYTHON (Python 3.12;
# a build that rounds twice, see tools/import_tflite/README.md) also equal to
# TFLite Micro's. Then the MLPerf models through our importer,
# against tinymind's hashes.
if TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_import_tflite.py" \
     > "$TMP/tflite_import.txt" 2>&1; then
  same "TFLite importer, every supported operator, SSD detection, hooks, forward_layer and step(): output = tinymind's importer (model.hpp)"
else
  cat "$TMP/tflite_import.txt"
  echo "DIFFERENT  TFLite importer operator models vs tinymind's importer"
  status=1
fi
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
if TINYMIND_DIR="$TINYMIND_DIR" "$PYTHON" -I -B "$ROOT/tools/import_tflite/test_import_frontend.py" \
     > "$TMP/frontend_import.txt" 2>&1; then
  same "audio front end importer: features = tinymind's importer and QMicroFrontend"
else
  cat "$TMP/frontend_import.txt"
  echo "DIFFERENT  audio front end importer vs tinymind's"
  status=1
fi

echo "== imported_trees (tree importer)"
# Needs scikit-learn in PYTHON; XGBoost and LightGBM for all of test_parity.py.
mkdir -p "$TMP/trees"
# The same models through tinymind's importer -> headers -> tinymind's C++ runtime.
for model in gbdt forest; do
  "$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --model "$model" --cpp "$TMP/trees/$model.hpp" >/dev/null
done
"$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --data-cpp "$TMP/trees/trees_data.hpp"
g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/trees/imported_trees" "$ROOT/scripts/cpp/imported_trees.cpp" \
  -I"$TMP/trees" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" -DTINYMIND_ENABLE_FLOAT=1
"$TMP/trees/imported_trees" > "$TMP/trees/cpp.txt"
"$ROOT/target/release/examples/imported_trees" > "$TMP/trees/rust.txt"
if cmp -s "$TMP/trees/cpp.txt" "$TMP/trees/rust.txt"; then
  same "imported_trees stdout.txt"
else
  echo "DIFFERENT  imported_trees stdout.txt"
  status=1
fi
if cmp -s "$TMP/trees/cpp.txt" "$ROOT/tests/golden/imported_trees/stdout.txt"; then
  same "imported_trees stdout.txt (C++ vs tests/golden/imported_trees)"
else
  echo "DIFFERENT  imported_trees stdout.txt (C++ vs tests/golden/imported_trees)"
  status=1
fi
# The committed generated modules are exactly what this repo's importer writes.
for model in gbdt forest; do
  "$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --model "$model" --rust "$TMP/trees/$model.rs" >/dev/null
  if cmp -s "$TMP/trees/$model.rs" "$ROOT/examples/common/imported_trees_${model}_model.rs"; then
    same "imported_trees examples/common/imported_trees_${model}_model.rs (regenerated)"
  else
    echo "DIFFERENT  imported_trees examples/common/imported_trees_${model}_model.rs (regenerated)"
    status=1
  fi
done
# The packed trees (QTreeCompactEval) the Rust modules carry: this repo's
# packer against tinymind's compile-time tables, read from a program built on
# each header.
for model in gbdt forest; do
  "$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --model "$model" --compact-dump "$TMP/trees/${model}_compact_rust.txt"
  "$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --model "$model" --compact-cpp "$model.hpp" > "$TMP/trees/${model}_compact.cpp"
  g++ -O2 -Wall -Wextra -Werror -Wpedantic -o "$TMP/trees/${model}_compact" "$TMP/trees/${model}_compact.cpp" \
    -I"$TMP/trees" -I"$TINYMIND_DIR/cpp" -I"$TINYMIND_DIR/cpp/include" -I"$TINYMIND_DIR/include" -DTINYMIND_ENABLE_FLOAT=1
  "$TMP/trees/${model}_compact" > "$TMP/trees/${model}_compact_cpp.txt"
  if cmp -s "$TMP/trees/${model}_compact_cpp.txt" "$TMP/trees/${model}_compact_rust.txt"; then
    same "imported_trees $model packed trees (QTreeCompactEval tables)"
  else
    echo "DIFFERENT  imported_trees $model packed trees (QTreeCompactEval tables)"
    status=1
  fi
done
"$PYTHON" -I -B "$ROOT/tools/import_trees/example_trees.py" --data-rust "$TMP/trees/data.rs"
if cmp -s "$TMP/trees/data.rs" "$ROOT/examples/common/imported_trees_data.rs"; then
  same "imported_trees examples/common/imported_trees_data.rs (regenerated)"
else
  echo "DIFFERENT  imported_trees examples/common/imported_trees_data.rs (regenerated)"
  status=1
fi
# Integer-model parity with tinymind's importer, and both runtimes, on more models.
if "$PYTHON" -I -B "$ROOT/tools/import_trees/test_parity.py" > "$TMP/trees/parity.txt"; then
  same "tree importer parity ($(grep -c "^case.*IDENTICAL" "$TMP/trees/parity.txt") models)"
else
  cat "$TMP/trees/parity.txt"
  echo "DIFFERENT  tree importer parity"
  status=1
fi

}

# Run the groups at the same time, each with its own counts and its output in a
# file, and print the outputs in order. A group that stops early leaves no
# result, which fails the run.
run_group() {
  "group_$1"
  echo "$status $identical" > "$TMP/group$1.result"
}
pids=()
for g in 1 2 3 4; do
  run_group "$g" > "$TMP/group$g.log" 2>&1 &
  pids+=($!)
done
for g in 1 2 3 4; do
  rc=0
  wait "${pids[g - 1]}" || rc=$?
  cat "$TMP/group$g.log"
  if [ "$rc" -ne 0 ] || [ ! -f "$TMP/group$g.result" ]; then
    echo "group $g of the comparison stopped early (exit status $rc)" >&2
    status=1
    continue
  fi
  read -r group_status group_identical < "$TMP/group$g.result"
  [ "$group_status" -eq 0 ] || status=1
  identical=$((identical + group_identical))
done

if [ -n "${KEEP_CPP_OUTPUT:-}" ]; then
  # For refreshing goldens: tests/golden must come from the C++ build.
  mkdir -p "$KEEP_CPP_OUTPUT"
  for format in q16.16 q8.8; do
    cp -r "$TMP/$format/cpp" "$KEEP_CPP_OUTPUT/$format"
    rm "$KEEP_CPP_OUTPUT/$format/xor"
  done
  cp -r "$TMP/iris/cpp" "$KEEP_CPP_OUTPUT/iris"
  cp -r "$TMP/digits/cpp" "$KEEP_CPP_OUTPUT/digits"
  cp -r "$TMP/int8_xor/cpp" "$KEEP_CPP_OUTPUT/int8_xor"
  cp -r "$TMP/energy/cpp" "$KEEP_CPP_OUTPUT/energy"
  mkdir -p "$KEEP_CPP_OUTPUT/deep_mlp"
  cp "$TMP/deep_mlp/stdout.txt" "$KEEP_CPP_OUTPUT/deep_mlp/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/output_error"
  cp "$TMP/output_error/stdout.txt" "$KEEP_CPP_OUTPUT/output_error/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/inference_mlp"
  cp "$TMP/inference_mlp/stdout.txt" "$KEEP_CPP_OUTPUT/inference_mlp/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/float_mlp"
  grep '^f64 ' "$TMP/float_mlp/stdout.txt" > "$KEEP_CPP_OUTPUT/float_mlp/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/inference_deep"
  cp "$TMP/inference_deep/stdout.txt" "$KEEP_CPP_OUTPUT/inference_deep/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/softmax"
  cp "$TMP/softmax/stdout.txt" "$KEEP_CPP_OUTPUT/softmax/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/fft"
  cp "$TMP/fft/stdout.txt" "$KEEP_CPP_OUTPUT/fft/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/int4"
  cp "$TMP/int4/stdout.txt" "$KEEP_CPP_OUTPUT/int4/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/features"
  cp "$TMP/features/tables_golden.h" "$KEEP_CPP_OUTPUT/features/tables.h"
  mkdir -p "$KEEP_CPP_OUTPUT/int16x8"
  cp "$TMP/int16x8/stdout.txt" "$KEEP_CPP_OUTPUT/int16x8/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/detection"
  cp "$TMP/detection/stdout.txt" "$KEEP_CPP_OUTPUT/detection/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/qtrain"
  cp "$TMP/qtrain/stdout.txt" "$KEEP_CPP_OUTPUT/qtrain/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/int16_micro"
  cp "$TMP/int16_micro/stdout.txt" "$KEEP_CPP_OUTPUT/int16_micro/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/qanomaly" "$KEEP_CPP_OUTPUT/mel"
  mkdir -p "$KEEP_CPP_OUTPUT/onnx_digits"
  cp "$TMP/onnx_digits/run/cpp/stdout.txt" "$TMP/onnx_digits/run/cpp/onnx_digits_int8_plan.csv" \
    "$TMP/onnx_digits/run/cpp/onnx_digits_int8_summary.csv" "$KEEP_CPP_OUTPUT/onnx_digits/"
  cp "$TMP/onnx_digits/run/drift/stdout.txt" "$KEEP_CPP_OUTPUT/onnx_digits/drift_stdout.txt"
  cp "$TMP/onnx_digits/run/drift/onnx_digits_int8_drift.csv" "$KEEP_CPP_OUTPUT/onnx_digits/"
  mkdir -p "$KEEP_CPP_OUTPUT/on_device_training"
  cp "$TMP/odt/run/cpp/stdout.txt" "$TMP/odt/run/cpp/int8_on_device_training.csv" \
    "$TMP/odt/run/cpp/int8_on_device_training_summary.csv" "$TMP/odt/run/cpp/int8_on_device_training_memory.csv" \
    "$KEEP_CPP_OUTPUT/on_device_training/"
  mkdir -p "$KEEP_CPP_OUTPUT/logmel" "$KEEP_CPP_OUTPUT/vibration"
  cp "$TMP/logmel/cpp/stdout.txt" "$TMP/logmel/cpp/logmel_vibration_error.csv" "$KEEP_CPP_OUTPUT/logmel/"
  cp "$TMP/vibration/cpp/stdout.txt" "$TMP/vibration/cpp/vibration_anomaly_summary.csv" "$KEEP_CPP_OUTPUT/vibration/"
  cp "$TMP/qanomaly/stdout.txt" "$KEEP_CPP_OUTPUT/qanomaly/stdout.txt"
  cp "$TMP/mel/stdout.txt" "$KEEP_CPP_OUTPUT/mel/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/imported_mlp"
  cp "$TMP/imported/cpp.txt" "$KEEP_CPP_OUTPUT/imported_mlp/stdout.txt"
  cp -r "$TMP/gbdt/cpp" "$KEEP_CPP_OUTPUT/gbdt"
  mkdir -p "$KEEP_CPP_OUTPUT/imported_trees"
  cp "$TMP/trees/cpp.txt" "$KEEP_CPP_OUTPUT/imported_trees/stdout.txt"
  cp -r "$TMP/maze/cpp" "$KEEP_CPP_OUTPUT/maze"
  cp -r "$TMP/dqn_maze/cpp" "$KEEP_CPP_OUTPUT/dqn_maze"
  mkdir -p "$KEEP_CPP_OUTPUT/qlearn"
  cp "$TMP/qlearn/stdout.txt" "$KEEP_CPP_OUTPUT/qlearn/stdout.txt"
  cp -r "$TMP/har/cpp" "$KEEP_CPP_OUTPUT/har"
  cp -r "$TMP/gas/cpp" "$KEEP_CPP_OUTPUT/gas"
  cp -r "$TMP/airq/cpp" "$KEEP_CPP_OUTPUT/airq"
  cp -r "$TMP/elman/cpp" "$KEEP_CPP_OUTPUT/elman"
  cp -r "$TMP/vowels/cpp" "$KEEP_CPP_OUTPUT/vowels"
  cp -r "$TMP/gru_xor/cpp" "$KEEP_CPP_OUTPUT/gru_xor"
  mkdir -p "$KEEP_CPP_OUTPUT/sinusoid"
  cp "$TMP/lstm_sinusoid/cpp/"{stdout.txt,lstm_sinusoid.csv} "$KEEP_CPP_OUTPUT/sinusoid/"
  cp "$TMP/lstm_sinusoid_float/cpp/lstm_sinusoid_float.csv" "$KEEP_CPP_OUTPUT/sinusoid/"
  cp "$TMP/lstm_sinusoid_float/cpp/stdout.txt" "$KEEP_CPP_OUTPUT/sinusoid/float_stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/rnn"
  cp "$TMP/rnn/stdout.txt" "$KEEP_CPP_OUTPUT/rnn/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/sampling"
  cp "$TMP/sampling/stdout.txt" "$KEEP_CPP_OUTPUT/sampling/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/head"
  cp "$TMP/head/stdout.txt" "$KEEP_CPP_OUTPUT/head/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/lstm"
  cp "$TMP/lstm/stdout.txt" "$KEEP_CPP_OUTPUT/lstm/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/tree"
  cp "$TMP/tree/stdout.txt" "$KEEP_CPP_OUTPUT/tree/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/kws_int8"
  cp "$TMP/kws_int8/tensors.txt" "$KEEP_CPP_OUTPUT/kws_int8/tensors.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/imported_cnn"
  cp "$TMP/cnn/cpp.txt" "$KEEP_CPP_OUTPUT/imported_cnn/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/imported_lstm"
  cp "$TMP/lstm_import/cpp.txt" "$KEEP_CPP_OUTPUT/imported_lstm/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/imported_onnx"
  cp "$TMP/onnx/cpp.txt" "$KEEP_CPP_OUTPUT/imported_onnx/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/onnx_layers"
  cp "$TMP/onnx_layers/stdout.txt" "$KEEP_CPP_OUTPUT/onnx_layers/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/onnx_train"
  cp "$TMP/onnx_train/stdout.txt" "$KEEP_CPP_OUTPUT/onnx_train/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/onnx_adapt"
  cp "$TMP/onnx_adapt/stdout.txt" "$KEEP_CPP_OUTPUT/onnx_adapt/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/conv"
  cp "$TMP/conv/stdout.txt" "$KEEP_CPP_OUTPUT/conv/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/attention"
  cp "$TMP/attention/stdout.txt" "$KEEP_CPP_OUTPUT/attention/"
  mkdir -p "$KEEP_CPP_OUTPUT/transformer"
  cp "$TMP/transformer/stdout.txt" "$KEEP_CPP_OUTPUT/transformer/"
  mkdir -p "$KEEP_CPP_OUTPUT/bridge"
  cp "$TMP/bridge/stdout.txt" "$KEEP_CPP_OUTPUT/bridge/"
  mkdir -p "$KEEP_CPP_OUTPUT/mixed_precision"
  cp "$TMP/mixed_precision_mlp_int8_qformat/cpp/"{stdout.txt,mixed_precision_mlp_int8_qformat.csv,mixed_precision_mlp_int8_qformat.golden} "$KEEP_CPP_OUTPUT/mixed_precision/"
  mkdir -p "$KEEP_CPP_OUTPUT/state_space"
  cp "$TMP/ssm/cpp/"{stdout.txt,state_space_int8.csv,state_space_int8.golden} "$KEEP_CPP_OUTPUT/state_space/"
  for ex in transformer_encoder_int8 transformer_encoder_stack_int8 transformer_encoder_stack_softmax_int8 \
    seq2seq_int8 seq2seq_softmax_int8 tiny_generate_int8; do
    mkdir -p "$KEEP_CPP_OUTPUT/$ex"
    cp "$TMP/$ex/cpp/"{stdout.txt,"$ex.csv","$ex.golden"} "$KEEP_CPP_OUTPUT/$ex/"
  done
  mkdir -p "$KEEP_CPP_OUTPUT/fuzz"
  cp "$TMP/fuzz/"{qfft1d,qlstm,qgru,qlayernorm,qattention_softmax,qmha}.txt "$KEEP_CPP_OUTPUT/fuzz/"
  mkdir -p "$KEEP_CPP_OUTPUT/compose"
  cp "$TMP/compose/stdout.txt" "$KEEP_CPP_OUTPUT/compose/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/add"
  cp "$TMP/add/stdout.txt" "$KEEP_CPP_OUTPUT/add/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/recurrent_int8"
  cp "$TMP/recurrent_int8/stdout.txt" "$KEEP_CPP_OUTPUT/recurrent_int8/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/conv_general" "$KEEP_CPP_OUTPUT/broadcast"
  cp "$TMP/conv_general/stdout.txt" "$KEEP_CPP_OUTPUT/conv_general/stdout.txt"
  cp "$TMP/broadcast/stdout.txt" "$KEEP_CPP_OUTPUT/broadcast/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/palette" "$KEEP_CPP_OUTPUT/weight_blob"
  cp "$TMP/palette/stdout.txt" "$KEEP_CPP_OUTPUT/palette/stdout.txt"
  cp "$TMP/weight_blob/stdout.txt" "$KEEP_CPP_OUTPUT/weight_blob/stdout.txt"
  mkdir -p "$KEEP_CPP_OUTPUT/tflite_mobilenet_v3"
  for f in stdout.txt tflite_mobilenet_v3_int8_gates.csv tflite_mobilenet_v3_int8_summary.csv; do
    cp "$TMP/mnv3/run/cpp/$f" "$KEEP_CPP_OUTPUT/tflite_mobilenet_v3/$f"
  done
  echo "C++ outputs copied to $KEEP_CPP_OUTPUT"
fi
# Every comparison passed: the count the docs quote must be this one.
if [ "$status" -eq 0 ]; then
  "$ROOT/scripts/check-counts.sh" comparisons "$identical" || status=1
fi
exit $status
