#!/usr/bin/env bash
# Build, flash and run the on-board checks, and print each board's report.
#
#   bench/run.sh [board ...]       boards: f411 l031 h753 (default: f411 l031,
#                                  the two tinymind (C++) is measured on)
#   WORKLOADS="anomaly" bench/run.sh f411    only some workloads
#   OPT=s bench/run.sh                       every image at opt-level s
#   SINGLE_ROUNDING=1 bench/run.sh           built with --cfg tinymind_single_rounding
#                                            (the expected hashes are for two roundings)
#
# Needs: the thumbv7em-none-eabihf and thumbv6m-none-eabi Rust targets, openocd,
# arm-none-eabi-size, a tinymind checkout (TINYMIND_DIR, default ../tinymind; the
# MLP is generated from its benchmark) and the boards on ST-LINKs. The probes
# are picked by serial number; the VCP port follows the serial, so replugging
# (which renumbers /dev/ttyACM*) does not matter. Override with
# F411_STLINK=<serial> / L031_STLINK=<serial> / H753_STLINK=<serial>.
#
# The H753 shares the F411's target triple but is built for the Cortex-M7
# (target-cpu=cortex-m7, which also gives it its double-precision FPU) in its
# own target directory. Cargo joins rustflags from the environment with
# .cargo/config.toml's instead of replacing them, so the H753's are set whole
# through RUSTFLAGS, which replaces every configured flag.
set -euo pipefail

ROUNDING=""
if [ "${SINGLE_ROUNDING:-0}" = 1 ]; then
  ROUNDING="--cfg tinymind_single_rounding"
  export CARGO_TARGET_THUMBV7EM_NONE_EABIHF_RUSTFLAGS="$ROUNDING"
  export CARGO_TARGET_THUMBV6M_NONE_EABI_RUSTFLAGS="$ROUNDING"
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${BENCH_OUT:-$HERE/results}"
mkdir -p "$OUT"

F411_STLINK="${F411_STLINK:-0667FF3833584B3043112826}"
L031_STLINK="${L031_STLINK:-066DFF485652867187112939}"
H753_STLINK="${H753_STLINK:-004300393335510135383531}"

board_info() {
  case "$1" in
    f411) echo "thumbv7em-none-eabihf target/stm32f4x.cfg $F411_STLINK 360" ;;
    l031) echo "thumbv6m-none-eabi target/stm32l0.cfg $L031_STLINK 32" ;;
    h753) echo "thumbv7em-none-eabihf target/stm32h7x_dual_bank.cfg $H753_STLINK 360" ;;
    *) echo "unknown board $1" >&2; exit 2 ;;
  esac
}

run_image() { # board target cfg serial features name
  local board=$1 target=$2 cfg=$3 serial=$4 features=$5 name=$6
  local port elf raw
  # ST-LINK/V2-1 ports are named *_STLink_<serial>-if02, STLINK-V3 ones
  # *_STLINK-V3_<serial>-if02.
  port="$(ls /dev/serial/by-id/*_"$serial"-if02 2>/dev/null | head -1)"
  [ -n "$port" ] || { echo "no VCP for ST-LINK $serial" >&2; exit 1; }
  # The trees image fits the L031's 32 KB only at opt-level s: at 3 the
  # nested-if form of the 90-tree model is expanded further. OPT=s (or z, 2)
  # builds every image at that level instead.
  local opt=${OPT:-3}
  [ -z "${OPT:-}" ] && [ "$board-$name" = l031-trees ] && opt=s
  # The weight-blob digits image is 42.6 KB at 3 on the M0+ (with the
  # weights and requantizers run-time data, every layer keeps both
  # requantizer paths) and 28.5 KB at 2; tinymind (C++)'s tier1 measured -O2
  # too, so that is the comparison.
  [ -z "${OPT:-}" ] && [ "$board-$name" = l031-digits-blob ] && opt=2
  # The L031's test-time adaptation image (forward_adapted alone, as the
  # C++'s TTA_BOARD_SMALL) overflows its flash at 3 and fits at 2 (32,504
  # B), the level tinymind (C++)'s tier1 measured it at.
  [ -z "${OPT:-}" ] && [ "$board-$name" = l031-tta ] && opt=2
  # The L031's training images fit its flash at 2 only, as the C++'s float
  # ones (its Makefile runs them at -O2).
  [ -z "${OPT:-}" ] && [ "$board" = l031 ] && [[ "$name" =~ ^train(-q)?-(head|bias|bias-head|sparse|last-two)$ ]] && opt=2
  local tdir="$HERE/target"
  if [ "$board" = h753 ]; then
    tdir="$HERE/target/h753"
    (cd "$HERE" && CARGO_TARGET_DIR="$tdir" \
      RUSTFLAGS="-C link-arg=-Tlink.x -C target-cpu=cortex-m7 -C llvm-args=-align-loops=16 $ROUNDING" \
      CARGO_PROFILE_RELEASE_OPT_LEVEL=$opt cargo build -q --release --target "$target" --features "$features")
  else
    (cd "$HERE" && CARGO_PROFILE_RELEASE_OPT_LEVEL=$opt cargo build -q --release --target "$target" --features "$features")
  fi
  elf="$tdir/$target/release/tinymind-bench"
  cp "$elf" "$OUT/$board-$name.elf"
  arm-none-eabi-size "$elf" | tail -1 | awk -v n="$board-$name" '{print n": text="$1" data="$2" bss="$3}' >> "$OUT/sizes.txt"
  raw="$OUT/$board-$name.txt"
  openocd -f interface/stlink.cfg -c "adapter serial $serial" -f "$cfg" \
    -c "program $elf verify exit" >/dev/null 2>&1 \
    || { echo "flashing $board-$name failed (rerun the openocd line to see why)" >&2; exit 1; }
  stty -F "$port" 115200 raw -echo
  ( timeout 300 awk '{ sub(/\r$/, ""); print } /^# end bench/ { exit }' < "$port" > "$raw" ) &
  local reader=$!
  sleep 0.5
  openocd -f interface/stlink.cfg -c "adapter serial $serial" -f "$cfg" \
    -c "init; reset run; exit" >/dev/null 2>&1
  wait "$reader" || true
  sed -n '/^# begin bench/,/^# end bench/p' "$raw"
}

: > "$OUT/sizes.txt"
for board in "${@:-f411 l031}"; do
  for b in $board; do
    read -r target cfg serial n <<< "$(board_info "$b")"
    python3 -I "$HERE/gen.py" "$n" >/dev/null
    wls="${WORKLOADS:-baseline mlp profile xor-q16 xor-q8 anomaly fft head features faults autoencoder ecg trees trees-compact kws kws-profile digits-int8 digits-int4 digits-palette digits-16x8 digits-blob mnv3 tta detect-ssd train train-q}"
    # The MobileNetV3 needs more than the L031's 32 KB of flash (as the C++).
    [ "$b" = l031 ] && wls="${wls/ mnv3/}"
    # Detection: the SSD's 1,917 anchors are the F411's alone (as the C++).
    [ "$b" = l031 ] && wls="${wls/detect-ssd/detect}"
    # Training: the L031's 8 KB of RAM holds one method at a time, so one
    # image per method (train-<method>, train-q-<method>), as the C++. Only
    # the biases-only method fits it here: the others need 9.4 to 11.6 KB
    # (the generated forward's stack on the M0+, about 4 KB, plus the trained
    # values, deltas and arena), where the C++'s need 7 to 7.4 KB. Name any
    # other train-<method> in WORKLOADS to try it.
    [ "$b" = l031 ] && wls="${wls/ train train-q/ train-bias train-q-bias}"
    # The whole features image overflows the L031's 32 KB at opt-level 3: run
    # it there as two images, the log-mel front end and the anomaly scores.
    [ "$b" = l031 ] && [[ " $wls " == *" features "* ]] && wls="${wls/features/features-mel features-anomaly}"
    # Nor does the whole faults image fit it (the C++'s does): the log-mel
    # front ends with the 32-feature classifier, and the bands, statistics
    # and 9-feature classifier.
    [ "$b" = l031 ] && [[ " $wls " == *" faults "* ]] && wls="${wls/faults/faults-mel faults-bands}"
    for wl in $wls; do
      features="$b"; [ "$wl" = baseline ] || features="$b,$wl"
      [ "$b-$wl" = l031-tta ] && features="$b,tta-small"
      if [[ "$wl" =~ ^(train|train-q)-(head|bias|bias-head|sparse|last-two)$ ]]; then
        features="$b,${BASH_REMATCH[1]},train-only-${BASH_REMATCH[2]}"
      fi
      echo "### $b $wl"
      run_image "$b" "$target" "$cfg" "$serial" "$features" "$wl"
    done
  done
done
echo "### sizes"
cat "$OUT/sizes.txt"
