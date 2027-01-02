# shellcheck shell=bash
# The example programs: the C++ one and its Rust port write the same files.
# Sourced by scripts/compare-with-cpp.sh; the helpers are in lib.sh.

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
  # Not part of the program: `make size` compiles it to measure memory, for Q16.16 only.
  rm -f "$TMP/$format/src/xornet_size.cpp"
  hdr="$TMP/$format/src/xornet.h"
  sed -i -E "s/^(static const size_t NUMBER_OF_(FIXED|FRACTIONAL)_BITS = )16;$/\1$bits;/" "$hdr"
  n="$(grep -cE "^static const size_t NUMBER_OF_(FIXED|FRACTIONAL)_BITS = $bits;$" "$hdr")"
  if [ "$n" != 2 ]; then
    echo "xornet.h: expected 2 bit-count lines set to $bits, found $n (did tinymind change the header?)" >&2
    exit 1
  fi

  cxx "$TMP/$format/cpp/xor" "$TMP/$format/src/"*.cpp "$LUTS" -I"$TMP/$format/src" \
    -O2 -DENABLE_OSTREAMS -DENABLE_STD -DENABLE_HOSTED_IO -DENABLE_HOSTED_RAND "-DUSE_SIGMOID_$tables" "-DUSE_TANH_$tables"
  (cd "$TMP/$format/cpp" && ./xor > stdout.txt)
  "$EXAMPLES/xor" --format "$format" "$TMP/$format/rust" > "$TMP/$format/rust/stdout.txt"

  for f in stdout.txt nn_fixed_xor.txt xor_training.csv xor_decision_surface.csv; do
    compare "$format $f" "$TMP/$format/cpp/$f" "$TMP/$format/rust/$f"
  done
done

echo "== iris"
# The data file must be tinymind's, byte for byte: both programs read it.
compare "iris data/iris.data vs tinymind examples/iris/iris.data" "$ROOT/data/iris.data" "$TINYMIND_DIR/examples/iris/iris.data"
mkdir -p "$TMP/iris/cpp" "$TMP/iris/rust"
# Flags from examples/iris/Makefile's release target.
cxx "$TMP/iris/iris" "$TINYMIND_DIR/examples/iris/iris.cpp" "$LUTS" \
  -O3 -DENABLE_STD -DENABLE_HOSTED_IO -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16
cp "$TINYMIND_DIR/examples/iris/iris.data" "$TMP/iris/cpp/"
(cd "$TMP/iris/cpp" && ../iris > stdout.txt)
rm "$TMP/iris/cpp/iris.data"
"$EXAMPLES/iris" "$TMP/iris/rust" "$ROOT/data/iris.data" > "$TMP/iris/rust/stdout.txt"
for f in stdout.txt iris_loss.csv iris_scatter.csv iris_confusion.csv; do
  compare "iris $f" "$TMP/iris/cpp/$f" "$TMP/iris/rust/$f"
done

echo "== optical_digits"
# The data files must be tinymind's, byte for byte: both programs read them.
for f in optdigits.tra optdigits.tes; do
  compare "digits data/$f vs tinymind examples/optical_digits/$f" "$ROOT/data/$f" "$TINYMIND_DIR/examples/optical_digits/$f"
done
mkdir -p "$TMP/digits/cpp" "$TMP/digits/rust"
# Flags from examples/optical_digits/Makefile's release target.
cxx "$TMP/digits/optical_digits" "$TINYMIND_DIR/examples/optical_digits/optical_digits.cpp" "$LUTS" \
  -O3 -DENABLE_STD -DENABLE_HOSTED_IO -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16
cp "$TINYMIND_DIR/examples/optical_digits/optdigits.tra" "$TINYMIND_DIR/examples/optical_digits/optdigits.tes" "$TMP/digits/cpp/"
(cd "$TMP/digits/cpp" && ../optical_digits > stdout.txt)
rm "$TMP/digits/cpp/optdigits.tra" "$TMP/digits/cpp/optdigits.tes"
"$EXAMPLES/optical_digits" "$TMP/digits/rust" "$ROOT/data" > "$TMP/digits/rust/stdout.txt"
for f in stdout.txt digits_loss.csv digits_confusion.csv digits_samples.csv; do
  compare "digits $f" "$TMP/digits/cpp/$f" "$TMP/digits/rust/$f"
done

echo "== energy_efficiency"
# The data file must be tinymind's, byte for byte (CRLF in both working trees).
compare "energy data/ENB2012_data.csv vs tinymind examples/energy_efficiency/ENB2012_data.csv" "$ROOT/data/ENB2012_data.csv" "$TINYMIND_DIR/examples/energy_efficiency/ENB2012_data.csv"
mkdir -p "$TMP/energy/cpp" "$TMP/energy/rust"
# Flags from examples/energy_efficiency/Makefile's release target.
cxx "$TMP/energy/energy_efficiency" "$TINYMIND_DIR/examples/energy_efficiency/energy_efficiency.cpp" "$LUTS" \
  -O3 -DENABLE_STD -DENABLE_HOSTED_IO -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16
cp "$TINYMIND_DIR/examples/energy_efficiency/ENB2012_data.csv" "$TMP/energy/cpp/"
(cd "$TMP/energy/cpp" && ../energy_efficiency > stdout.txt)
rm "$TMP/energy/cpp/ENB2012_data.csv"
"$EXAMPLES/energy_efficiency" "$TMP/energy/rust" "$ROOT/data/ENB2012_data.csv" > "$TMP/energy/rust/stdout.txt"
for f in stdout.txt energy_loss.csv energy_pred.csv; do
  compare "energy $f" "$TMP/energy/cpp/$f" "$TMP/energy/rust/$f"
done

echo "== int8_xor"
mkdir -p "$TMP/int8_xor/cpp" "$TMP/int8_xor/rust"
# Flags from examples/pytorch_quant/xor/Makefile's release target.
cxx "$TMP/int8_xor/xor_quant" "$TINYMIND_DIR/examples/pytorch_quant/xor/xor_quant.cpp" -ggdb \
  -O3 -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
(cd "$TMP/int8_xor/cpp" && ../xor_quant > stdout.txt)
"$EXAMPLES/int8_xor" "$TMP/int8_xor/rust" > "$TMP/int8_xor/rust/stdout.txt"
for f in stdout.txt xor_decision_surface.csv; do
  compare "int8_xor $f" "$TMP/int8_xor/cpp/$f" "$TMP/int8_xor/rust/$f"
done

echo "== gbdt"
mkdir -p "$TMP/gbdt/cpp" "$TMP/gbdt/rust"
# Flags from examples/gbdt_tabular_int8/Makefile's release target. The C++
# writes its CSV to the working directory in both modes.
cxx "$TMP/gbdt/gbdt_tabular_int8" "$TINYMIND_DIR/examples/gbdt_tabular_int8/gbdt_tabular_int8.cpp" \
  -O3 -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION
(cd "$TMP/gbdt/cpp" && ../gbdt_tabular_int8 > stdout.txt && ../gbdt_tabular_int8 --golden > gbdt_tabular_int8.golden)
"$EXAMPLES/gbdt_tabular_int8" "$TMP/gbdt/rust" > "$TMP/gbdt/rust/stdout.txt"
"$EXAMPLES/gbdt_tabular_int8" --golden "$TMP/gbdt/rust" > "$TMP/gbdt/rust/gbdt_tabular_int8.golden"
for f in stdout.txt gbdt_tabular_int8.csv gbdt_tabular_int8.golden; do
  compare "gbdt $f" "$TMP/gbdt/cpp/$f" "$TMP/gbdt/rust/$f"
done

echo "== state_space_int8"
mkdir -p "$TMP/ssm/cpp" "$TMP/ssm/rust"
# Flags from examples/state_space_int8/Makefile's release target, plus
# -ffp-contract=off: g++ on an FMA-default target would contract the float
# reference's a*s + b*x (as for har, airq and gas). The C++ writes its CSV to
# the working directory in both modes.
cxx "$TMP/ssm/state_space_int8" "$TINYMIND_DIR/examples/state_space_int8/state_space_int8.cpp" \
  -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION
(cd "$TMP/ssm/cpp" && ../state_space_int8 > stdout.txt && ../state_space_int8 --golden > state_space_int8.golden)
"$EXAMPLES/state_space_int8" "$TMP/ssm/rust" > "$TMP/ssm/rust/stdout.txt"
"$EXAMPLES/state_space_int8" --golden "$TMP/ssm/rust" > "$TMP/ssm/rust/state_space_int8.golden"
for f in stdout.txt state_space_int8.csv state_space_int8.golden; do
  compare "state_space_int8 $f" "$TMP/ssm/cpp/$f" "$TMP/ssm/rust/$f"
done

echo "== mixed_precision_mlp_int8_qformat"
# The int8 <-> Q8.8 bridges in a three-layer MLP. Flags from the example's
# Makefile release target, plus -ffp-contract=off (float reference). The C++
# writes its CSV to the working directory.
ex=mixed_precision_mlp_int8_qformat
mkdir -p "$TMP/$ex/cpp" "$TMP/$ex/rust"
cxx "$TMP/$ex/$ex" "$TINYMIND_DIR/examples/$ex/$ex.cpp" \
  -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION
(cd "$TMP/$ex/cpp" && "../$ex" > stdout.txt && "../$ex" --golden > "$ex.golden")
"$EXAMPLES/$ex" "$TMP/$ex/rust" > "$TMP/$ex/rust/stdout.txt"
"$EXAMPLES/$ex" --golden "$TMP/$ex/rust" > "$TMP/$ex/rust/$ex.golden"
for f in stdout.txt "$ex.csv" "$ex.golden"; do
  compare "$ex $f" "$TMP/$ex/cpp/$f" "$TMP/$ex/rust/$f"
done

echo "== transformer examples"
# tinymind (C++)'s int8 transformer examples: each writes stdout, a CSV of
# the first sample (float against int8) and, with --golden, the int8 outputs.
# Flags from their Makefiles' release targets, plus -ffp-contract=off as for
# state_space_int8 (float references).
for ex in transformer_encoder_int8 transformer_encoder_stack_int8 transformer_encoder_stack_softmax_int8 \
  seq2seq_int8 seq2seq_softmax_int8 tiny_generate_int8; do
  mkdir -p "$TMP/$ex/cpp" "$TMP/$ex/rust"
  cxx "$TMP/$ex/$ex" "$TINYMIND_DIR/examples/$ex/$ex.cpp" \
    -O3 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION
  (cd "$TMP/$ex/cpp" && "../$ex" > stdout.txt && "../$ex" --golden > "$ex.golden")
  "$EXAMPLES/$ex" "$TMP/$ex/rust" > "$TMP/$ex/rust/stdout.txt"
  "$EXAMPLES/$ex" --golden "$TMP/$ex/rust" > "$TMP/$ex/rust/$ex.golden"
  for f in stdout.txt "$ex.csv" "$ex.golden"; do
    compare "$ex $f" "$TMP/$ex/cpp/$f" "$TMP/$ex/rust/$f"
  done
done

echo "== logmel_vibration"
mkdir -p "$TMP/logmel/cpp" "$TMP/logmel/rust"
# Flags from examples/logmel_vibration/Makefile's release target, plus
# -ffp-contract=off: the synthetic recording and the float reference are
# double arithmetic, and a compiler that targets FMA (g++ 15 on Ubuntu 26.04)
# would contract it.
cxx "$TMP/logmel/logmel_vibration" "$TINYMIND_DIR/examples/logmel_vibration/logmel_vibration.cpp" \
  -O3 -ffp-contract=off -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
(cd "$TMP/logmel/cpp" && ../logmel_vibration > stdout.txt)
"$EXAMPLES/logmel_vibration" "$TMP/logmel/rust" > "$TMP/logmel/rust/stdout.txt"
for f in stdout.txt logmel_vibration.csv logmel_vibration_mfcc.csv logmel_vibration_error.csv; do
  compare "logmel_vibration $f" "$TMP/logmel/cpp/$f" "$TMP/logmel/rust/$f"
done

echo "== vibration_anomaly"
mkdir -p "$TMP/vibration/cpp" "$TMP/vibration/rust"
# Flags from examples/vibration_anomaly/Makefile's release target, plus
# -ffp-contract=off (as logmel_vibration). The report's last line gives the
# trainer's size, 1,264 bytes in the C++ and 1,248 in Rust (field order), so
# stdout is compared with that number masked.
cxx "$TMP/vibration/vibration_anomaly" "$TINYMIND_DIR/examples/vibration_anomaly/vibration_anomaly.cpp" \
  -O3 -ffp-contract=off -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
# The default machine (seed 11) and another (13): the seed is an argument
# of both programs (the C++ its only one, Rust's after the output directory).
for seed in 11 13; do
  mkdir -p "$TMP/vibration/cpp$seed" "$TMP/vibration/rust$seed"
  (cd "$TMP/vibration/cpp$seed" && ../vibration_anomaly "$seed" > stdout.txt)
  "$EXAMPLES/vibration_anomaly" "$TMP/vibration/rust$seed" "$seed" \
    > "$TMP/vibration/rust$seed/stdout.txt"
  for side in cpp rust; do
    sed 's/k-means trainer [0-9]* bytes/k-means trainer N bytes/' "$TMP/vibration/$side$seed/stdout.txt" \
      > "$TMP/vibration/$side$seed/stdout.masked.txt"
  done
  for f in stdout.masked.txt vibration_anomaly.csv vibration_anomaly_summary.csv; do
    compare "vibration_anomaly seed $seed $f" "$TMP/vibration/cpp$seed/$f" "$TMP/vibration/rust$seed/$f"
  done
done

echo "== vibration_faults"
mkdir -p "$TMP/vibration_faults"
# examples/vibration_faults/Makefile's release flags. The default run (five
# fleets), then the first fleet alone, its seed the C++'s only argument and
# Rust's after the output directory. The goldens must be what the C++ writes.
cxx "$TMP/vibration_faults/vibration_faults" "$TINYMIND_DIR/examples/vibration_faults/vibration_faults.cpp" \
  -O3 -ffp-contract=off -DENABLE_QUANTIZATION -DENABLE_FLOAT -DENABLE_STD
for seed in "" 11; do
  cpp="$TMP/vibration_faults/cpp$seed"; rust="$TMP/vibration_faults/rust$seed"
  golden="$ROOT/tests/golden/vibration_faults${seed:+/fleet$seed}"
  mkdir -p "$cpp" "$rust"
  (cd "$cpp" && ../vibration_faults $seed > stdout.txt)
  "$EXAMPLES/vibration_faults" "$rust" $seed > "$rust/stdout.txt"
  for f in stdout.txt vibration_faults.csv vibration_faults_summary.csv vibration_faults_confusion.csv; do
    if [ "$f" = vibration_faults.csv ]; then # too large for a golden
      compare "vibration_faults${seed:+ (fleet $seed)} $f" "$cpp/$f" "$rust/$f"
    else
      compare "vibration_faults${seed:+ (fleet $seed)} $f" "$cpp/$f" "$rust/$f" "$golden/$f"
    fi
  done
done

echo "== maze"
mkdir -p "$TMP/maze/cpp" "$TMP/maze/rust"
# Flags from examples/maze/Makefile's release target, plus -ffp-contract=off:
# the example computes Q* by value iteration in double, and a compiler that
# fuses multiply-adds (g++ 15 on CI does) changes it.
cxx "$TMP/maze/maze" "$TINYMIND_DIR/examples/maze/maze.cpp" "$TINYMIND_DIR/examples/maze/mazelearner.cpp" \
  -O3 -ffp-contract=off
(cd "$TMP/maze/cpp" && ../maze > stdout.txt)
"$EXAMPLES/maze" "$TMP/maze/rust" > "$TMP/maze/rust/stdout.txt"
for f in stdout.txt maze_training.csv maze_qtable.csv maze_test.csv; do
  compare "maze $f" "$TMP/maze/cpp/$f" "$TMP/maze/rust/$f"
done

echo "== dqn_maze"
mkdir -p "$TMP/dqn_maze/cpp" "$TMP/dqn_maze/rust"
# Flags from examples/dqn_maze/Makefile's release target, plus
# -ffp-contract=off: the weights come from a double distribution and Q* from
# value iteration in double, and a compiler that fuses multiply-adds changes
# them.
cxx "$TMP/dqn_maze/dqn_maze" "$TINYMIND_DIR/examples/dqn_maze/dqn_maze.cpp" "$TINYMIND_DIR/examples/dqn_maze/dqn_mazelearner.cpp" "$LUTS" \
  -O3 -ffp-contract=off -DUSE_TANH_16_16 -DENABLE_FLOAT -DENABLE_STD -DENABLE_HOSTED_RAND
(cd "$TMP/dqn_maze/cpp" && ../dqn_maze > stdout.txt 2> stderr.txt)
"$EXAMPLES/dqn_maze" "$TMP/dqn_maze/rust" > "$TMP/dqn_maze/rust/stdout.txt" \
  2> "$TMP/dqn_maze/rust/stderr.txt"
for f in stdout.txt stderr.txt dqn_maze_training.csv dqn_maze_qtable.csv dqn_maze_test.csv; do
  compare "dqn_maze $f" "$TMP/dqn_maze/cpp/$f" "$TMP/dqn_maze/rust/$f"
done

echo "== elman_temporal_xor"
# Flags from examples/elman_temporal_xor/Makefile's release target. The C++
# writes its CSV to the working directory.
mkdir -p "$TMP/elman/cpp" "$TMP/elman/rust"
cxx "$TMP/elman/elman_temporal_xor" "$TINYMIND_DIR/examples/elman_temporal_xor/elman_temporal_xor.cpp" "$LUTS" \
  -O3 -DENABLE_OSTREAMS -DENABLE_STD -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16
(cd "$TMP/elman/cpp" && ../elman_temporal_xor > stdout.txt)
"$EXAMPLES/elman_temporal_xor" "$TMP/elman/rust" > "$TMP/elman/rust/stdout.txt"
for f in stdout.txt elman_temporal_xor.csv; do
  compare "elman_temporal_xor $f" "$TMP/elman/cpp/$f" "$TMP/elman/rust/$f"
  golden "elman_temporal_xor $f (C++ vs tests/golden/elman)" "$TMP/elman/cpp/$f" elman/$f
done

echo "== elman_vowels"
# Flags from examples/elman_vowels/Makefile's release target, with
# -ffp-contract=off as for lstm_sinusoid_float. The C++ reads the data from,
# and writes to, the working directory. Its Q4.4 network has no Rust
# counterpart (no 8-bit Q storage), so its line is left out of the C++ files.
for f in ae.train ae.test; do
  compare "data/$f (vs tinymind's copy)" "$ROOT/data/$f" "$TINYMIND_DIR/examples/elman_vowels/$f"
done
mkdir -p "$TMP/vowels/run" "$TMP/vowels/cpp" "$TMP/vowels/rust"
cxx "$TMP/vowels/elman_vowels" "$TINYMIND_DIR/examples/elman_vowels/elman_vowels.cpp" "$LUTS" \
  -O3 -ffp-contract=off -DENABLE_STD -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16 -DUSE_SIGMOID_8_8 -DUSE_TANH_8_8 -DUSE_SIGMOID_4_4 -DUSE_TANH_4_4
cp "$TINYMIND_DIR/examples/elman_vowels/ae.train" "$TINYMIND_DIR/examples/elman_vowels/ae.test" "$TMP/vowels/run/"
(cd "$TMP/vowels/run" && ../elman_vowels > stdout.txt)
"$EXAMPLES/elman_vowels" "$TMP/vowels/rust" > "$TMP/vowels/rust/stdout.txt"
for f in stdout.txt vowels_loss.csv vowels_accuracy.csv vowels_confusion.csv; do
  sed '/^ *Q4\.4/d' "$TMP/vowels/run/$f" > "$TMP/vowels/cpp/$f"
  compare "elman_vowels $f" "$TMP/vowels/cpp/$f" "$TMP/vowels/rust/$f"
  golden "elman_vowels $f (C++ vs tests/golden/vowels)" "$TMP/vowels/cpp/$f" vowels/$f
done

echo "== gru_xor"
# Flags from examples/gru_xor/Makefile's release target. The C++ writes its
# CSVs to the working directory.
mkdir -p "$TMP/gru_xor/cpp" "$TMP/gru_xor/rust"
cxx "$TMP/gru_xor/gru_xor" "$TINYMIND_DIR/examples/gru_xor/gru_xor.cpp" "$LUTS" \
  -O3 -DENABLE_OSTREAMS -DENABLE_STD -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16
(cd "$TMP/gru_xor/cpp" && ../gru_xor > stdout.txt)
"$EXAMPLES/gru_xor" "$TMP/gru_xor/rust" > "$TMP/gru_xor/rust/stdout.txt"
for f in stdout.txt gru_xor_results.csv gru_xor_decision_surface.csv; do
  compare "gru_xor $f" "$TMP/gru_xor/cpp/$f" "$TMP/gru_xor/rust/$f"
  golden "gru_xor $f (C++ vs tests/golden/gru_xor)" "$TMP/gru_xor/cpp/$f" gru_xor/$f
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
  cxx "$TMP/$ex/$ex" "$TINYMIND_DIR/examples/$ex/$ex.cpp" "$LUTS" $float_flag \
    -O3 -ffp-contract=off -DENABLE_OSTREAMS -DENABLE_STD -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16
  (cd "$TMP/$ex/cpp" && "../$ex" > stdout.txt)
  "$EXAMPLES/$ex" "$TMP/$ex/rust" > "$TMP/$ex/rust/stdout.txt"
  # Golden names in tests/golden/sinusoid/: the float example's stdout is
  # float_stdout.txt.
  golden_stdout=stdout.txt
  if [ "$ex" = lstm_sinusoid_float ]; then golden_stdout=float_stdout.txt; fi
  for f in stdout.txt "$ex.csv"; do
    compare "$ex $f" "$TMP/$ex/cpp/$f" "$TMP/$ex/rust/$f"
    g="$f"
    [ "$f" = stdout.txt ] && g="$golden_stdout"
    golden "$ex $f (C++ vs tests/golden/sinusoid/$g)" "$TMP/$ex/cpp/$f" sinusoid/$g
  done
done

echo "== har_activity"
mkdir -p "$TMP/har/cpp" "$TMP/har/rust"
# Flags from examples/har_activity/Makefile's release target, plus
# -ffp-contract=off: the example synthesizes its windows in double arithmetic,
# and a compiler that fuses multiply-adds (g++ 15 on CI does) changes them.
cxx "$TMP/har/har_activity" "$TINYMIND_DIR/examples/har_activity/har_activity.cpp" "$LUTS" \
  -O3 -ffp-contract=off -DENABLE_STD -DENABLE_HOSTED_IO -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16
(cd "$TMP/har/cpp" && ../har_activity > stdout.txt)
(cd "$TMP/har/rust" && "$EXAMPLES/har_activity" . > stdout.txt)
for f in stdout.txt har_samples.csv har_loss.csv har_confusion.csv; do
  compare "har_activity $f" "$TMP/har/cpp/$f" "$TMP/har/rust/$f"
  require "har_activity $f (C++ vs tests/golden/har)" "$TMP/har/cpp/$f" "$ROOT/tests/golden/har/$f"
done
# --readout-only (only the hidden-to-output weights train): compared live, no
# golden. Only stdout and the files training changes.
mkdir -p "$TMP/har/cpp_ro" "$TMP/har/rust_ro"
(cd "$TMP/har/cpp_ro" && ../har_activity --readout-only > stdout.txt) &
(cd "$TMP/har/rust_ro" && "$EXAMPLES/har_activity" --readout-only . > stdout.txt) &
wait
for f in stdout.txt har_loss.csv har_confusion.csv; do
  compare "har_activity --readout-only $f" "$TMP/har/cpp_ro/$f" "$TMP/har/rust_ro/$f"
done

echo "== air_quality"
mkdir -p "$TMP/airq/cpp" "$TMP/airq/rust"
# Flags from examples/air_quality/Makefile's release target, plus
# -ffp-contract=off: the example synthesizes its series in double arithmetic,
# and a compiler that fuses multiply-adds changes it.
cxx "$TMP/airq/air_quality" "$TINYMIND_DIR/examples/air_quality/air_quality.cpp" "$LUTS" \
  -O3 -ffp-contract=off -DENABLE_OSTREAMS -DENABLE_STD -DENABLE_HOSTED_IO -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_TANH_16_16
# The default run (up to 15000 epochs; it stops once no sample trains), compared
# live and against the goldens the golden test reads.
(cd "$TMP/airq/cpp" && ../air_quality > stdout.txt)
"$EXAMPLES/air_quality" "$TMP/airq/rust" > "$TMP/airq/rust/stdout.txt"
for f in stdout.txt airq_loss.csv airq_forecast.csv; do
  compare "air_quality $f" "$TMP/airq/cpp/$f" "$TMP/airq/rust/$f"
  require "air_quality $f (C++ vs tests/golden/airq)" "$TMP/airq/cpp/$f" "$ROOT/tests/golden/airq/$f"
done

echo "== gas_sensor_drift"
mkdir -p "$TMP/gas/cpp" "$TMP/gas/rust"
# Flags from examples/gas_sensor_drift/Makefile's release target, plus
# -ffp-contract=off: the example synthesizes its data in double arithmetic, and
# a compiler that fuses multiply-adds changes it.
cxx "$TMP/gas/gas_sensor_drift" "$TINYMIND_DIR/examples/gas_sensor_drift/gas_sensor_drift.cpp" "$LUTS" \
  -O3 -ffp-contract=off -DENABLE_STD -DENABLE_HOSTED_IO -DENABLE_HOSTED_RAND -DUSE_SIGMOID_16_16 -DUSE_EXP_16_16
(cd "$TMP/gas/cpp" && ../gas_sensor_drift > stdout.txt) &
"$EXAMPLES/gas_sensor_drift" "$TMP/gas/rust" > "$TMP/gas/rust/stdout.txt" &
wait
for f in stdout.txt gas_loss.csv gas_confusion.csv gas_drift.csv gas_adapt.csv; do
  compare "gas_sensor_drift $f" "$TMP/gas/cpp/$f" "$TMP/gas/rust/$f"
  require "gas_sensor_drift $f (C++ vs tests/golden/gas)" "$TMP/gas/cpp/$f" "$ROOT/tests/golden/gas/$f"
done
