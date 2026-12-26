#!/usr/bin/env bash
# Build every on-board benchmark image (bench/), for all three boards at once,
# to keep them building; bench/run.sh builds and runs them on the boards. A
# warning fails the build. Needs the images' generated sources in
# bench/src/gen (bench/README.md) and the two embedded Rust targets.
#
#   scripts/bench-images.sh [board ...]     default: f411 l031 h753
set -euo pipefail
cd "$(dirname "$0")/../bench"

WORKLOADS=("" ,mlp ,profile ,xor-q16 ,xor-q8 ,anomaly ,fft ,fft-runtime ,features ,features-mel
  ,features-anomaly ,faults ,faults-mel ,faults-bands ,autoencoder ,trees ,trees-compact ,kws
  ,kws-profile ,digits-int8 ,digits-int4 ,digits-palette ,digits-16x8 ,digits-blob ,mnv3 ,tta
  ,tta-small ,detect ,detect-ssd ,train ,train-q ,train,train-only-bias ,train-q,train-only-bias
  ,mlperf-kws ,mlperf-ic ,mlperf-sww ,person ,person-all ,person-rows)

build_board() { # board
  local board=$1 target=thumbv7em-none-eabihf wl opt log
  [ "$board" = l031 ] && target=thumbv6m-none-eabi
  # Each board has its own target directory, so that none waits for another.
  export CARGO_TARGET_DIR="target/images-$board"
  log="$TMP/$board.build"
  # Not RUSTFLAGS="-D warnings": it would replace bench/.cargo's -Tlink.x.
  # The H753 is built as run.sh builds it: for the Cortex-M7, its flags set
  # whole through RUSTFLAGS (cargo would join them with the config's).
  [ "$board" = h753 ] &&
    export RUSTFLAGS="-C link-arg=-Tlink.x -C target-cpu=cortex-m7 -C llvm-args=-align-loops=16"
  for wl in "${WORKLOADS[@]}"; do
    # The MLPerf and person models, the MobileNetV3 and the SSD detector do not
    # fit the L031, nor the whole features and faults workloads at opt-level 3
    # (run.sh runs their two halves there), nor a training image with
    # every method (one per method there; only bias fits its RAM),
    # nor the whole test-time adaptation image (tta-small there).
    case "$board$wl" in l031,mlperf-*|l031,person*|l031,mnv3|l031,features|l031,faults|l031,detect-ssd|l031,train|l031,train-q|l031,tta) continue ;; esac
    # As run.sh: the L031 trees image fits 32 KB only at opt-level s,
    # the weight-blob digits, test-time adaptation and training images at 2.
    opt=3
    case "$board$wl" in
      l031,trees) opt=s ;;
      l031,digits-blob|l031,tta-small|l031,train,train-only-bias|l031,train-q,train-only-bias) opt=2 ;;
    esac
    # No colours: they would hide a warning from the grep below.
    if CARGO_TERM_COLOR=never CARGO_PROFILE_RELEASE_OPT_LEVEL=$opt cargo build --release --target "$target" \
         --features "$board$wl" > "$log" 2>&1 && ! grep -q '^warning' "$log"; then
      echo "ok    $board$wl"
      echo "$board$wl" >> "$TMP/$board.built"
    else
      cat "$log"
      echo "FAIL  $board$wl: does not build, or builds with a warning"
      return 1
    fi
  done
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
boards=("$@")
[ $# -gt 0 ] || boards=(f411 l031 h753)
pids=()
for board in "${boards[@]}"; do
  build_board "$board" &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[ "$status" -eq 0 ] && echo "bench-images: $(cat "$TMP"/*.built | wc -l) images build"
exit "$status"
