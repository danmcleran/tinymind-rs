# shellcheck shell=bash
# The sweeps whose results depend on how an int32 value is rescaled, once more with
# one rounding on both sides: tinymind's TINYMIND_SINGLE_ROUNDING=1 and this crate's
# `--cfg tinymind_single_rounding`. Sourced by scripts/compare-with-cpp.sh; the helpers
# are in lib.sh.

echo "== single rounding"
# The Rust tests read tests/golden. So they are built in a tree that is this one but
# for those files, where the C++ output with the option on takes the place of the
# committed one. Nothing of it is committed: the C++ is run every time.
SINGLE="$TMP/single_rounding"
mkdir -p "$SINGLE/tree" "$SINGLE/twice" "$SINGLE/once"
for entry in Cargo.toml Cargo.lock src examples data tools; do
  ln -s "$ROOT/$entry" "$SINGLE/tree/$entry"
done
cp -r "$ROOT/tests" "$SINGLE/tree/tests"

# The directory below tests/golden; the program and the test are called
# <directory>_sweep, but for a program in SINGLE_PROGRAM.
SINGLE_SWEEPS=(add attention bridge broadcast compose conv conv_general elementwise host_values
  int16_micro int16x8 int4 layout palette recurrent_int8 sequence softmax ssm stated_limits tta)
declare -A SINGLE_PROGRAM=([recurrent_int8]=recurrent_sweep)

# Whether the option changes what a sweep prints: if not, the sweep would show nothing.
build_single() { # sweep
  local name=$1 program="${SINGLE_PROGRAM[$1]:-$1_sweep}" kind
  for kind in twice once; do
    cxx "$SINGLE/$kind/$program" "$ROOT/scripts/cpp/$program.cpp" -I"$TINYMIND_DIR/unit_test/quantization" \
      -std=c++17 -O2 -ffp-contract=off -DENABLE_FLOAT -DENABLE_STD -DENABLE_QUANTIZATION \
      "-DTINYMIND_SINGLE_ROUNDING=$([ "$kind" = once ] && echo 1 || echo 0)" || return 1
    "$SINGLE/$kind/$program" > "$SINGLE/$kind/$name.txt" || return 1
  done
  if cmp -s "$SINGLE/twice/$name.txt" "$SINGLE/once/$name.txt"; then
    echo "TINYMIND_SINGLE_ROUNDING changes nothing in $program" >&2
    return 1
  fi
  cp "$SINGLE/once/$name.txt" "$SINGLE/tree/tests/golden/$name/stdout.txt"
}
builds=()
for name in "${SINGLE_SWEEPS[@]}"; do
  build_single "$name" &
  builds+=($!)
done
for pid in "${builds[@]}"; do wait "$pid"; done

# All tests are built at once, in $TMP: cargo would keep the files of every such tree.
single_test() { # cargo test arguments
  RUSTFLAGS="--cfg tinymind_single_rounding" CARGO_TARGET_DIR="$SINGLE/target" \
    cargo test -q --manifest-path "$SINGLE/tree/Cargo.toml" --all-features "$@"
}
tests=("${SINGLE_SWEEPS[@]/%/_sweep}")
single_test --no-run "${tests[@]/#/--test=}"
for name in "${SINGLE_SWEEPS[@]}"; do
  passes "single rounding: $name Rust vs C++" single_test --test "${name}_sweep"
done
