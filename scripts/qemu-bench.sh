#!/usr/bin/env bash
# Run the on-board checks (bench/) under QEMU, on the instruction sets of both
# boards, without the boards: every workload's hash must match, as on the
# chips. QEMU does not model cycles, so this checks correctness only; timings
# stay with bench/run.sh.
#
#   scripts/qemu-bench.sh                     every workload, both cores, opt 3/s/z
#   CORES=m4 OPTS=3 WORKLOADS="mlp kws" scripts/qemu-bench.sh
#
# Cores: m4 = QEMU mps2-an386 (Cortex-M4, thumbv7em-none-eabihf, the F411's
# instruction set), m0 = QEMU microbit (Cortex-M0, thumbv6m-none-eabi: the
# L031's Cortex-M0+ runs the same ARMv6-M instructions), given 2M of flash and
# 256K of RAM for the sweeps image (the chip has 256K and 16K). The `sweeps`
# workload runs the host test sweeps (tests/sweeps/) against their goldens.
# The MLPerf workloads run on m4 only, and only when their generated sources
# exist (see bench/README.md). Needs qemu-system-arm, the two Rust targets and a tinymind
# (C++) checkout (TINYMIND_DIR, default ../tinymind) for bench/gen.py.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/bench"
OUT="${QEMU_OUT:-$ROOT/target/qemu-bench}"
mkdir -p "$OUT"

python3 -I gen.py "${MLP_SAMPLES:-360}" >/dev/null

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Every workload of one core at one opt-level, in its own target directory.
run_level() { # core opt
  local core=$1 opt=$2 target machine default workloads wl name log problem status
  case "$core" in
    m4) target=thumbv7em-none-eabihf machine=(-machine mps2-an386 -cpu cortex-m4) ;;
    m0) target=thumbv6m-none-eabi machine=(-machine microbit -global nrf51-soc.flash-size=2097152 -global nrf51-soc.sram-size=262144) ;;
  esac
  default="mlp profile xor-q16 xor-q8 anomaly fft head features faults autoencoder ecg trees trees-compact kws kws-profile digits-int8 digits-int4 digits-palette digits-16x8 digits-blob mnv3 tta detect-ssd train train-q sweeps"
  # The L031's test-time adaptation image too (forward_adapted alone).
  [ "$core" = m0 ] && default="$default tta-small"
  if [ "$core" = m4 ]; then
    for wl in mlperf-kws mlperf-ic mlperf-sww; do
      [ -f "src/gen/${wl//-/_}.rs" ] && default="$default $wl"
    done
    [ -f src/gen/person.rs ] && default="$default person person-all person-rows"
  fi
  workloads=" ${WORKLOADS:-$default} "
  # The whole sweeps image passed QEMU's 2 MB of nRF51 flash at opt 3 when
  # the GRU sweep joined it (2026-12-18), so the M0 runs its two halves as
  # separate images, as the F411 does.
  [ "$core" = m0 ] && workloads="${workloads/ sweeps / sweeps-a sweeps-b }"
  for wl in $workloads; do
    name="$core-$wl-O$opt"
    log="$OUT/$name.txt"
    # Not RUSTFLAGS: it would replace bench/.cargo's -Tlink.x.
    CARGO_PROFILE_RELEASE_OPT_LEVEL=$opt cargo build -q --release --target "$target" \
      --features "qemu-$core,$wl" --target-dir "target/qemu-$core-O$opt" 2> "$TMP/$name.build" ||
      { cat "$TMP/$name.build"; echo "FAIL  $name: does not build"; return 1; }
    status=0
    timeout "${QEMU_TIMEOUT:-600}" qemu-system-arm "${machine[@]}" -nographic -monitor none \
      -serial none -semihosting-config enable=on,target=native \
      -kernel "target/qemu-$core-O$opt/$target/release/tinymind-bench" > "$log" 2>&1 || status=$?
    problem=""
    [ "$status" -eq 0 ] || problem="qemu exit $status"
    grep -q '^# PANIC' "$log" && problem="panic"
    grep -q '^# end bench' "$log" || problem="${problem:-no end marker}"
    grep -qE '^[a-z0-9_]*match(es)?=0' "$log" && problem="mismatch: $(grep -E '^[a-z0-9_]*match(es)?=0' "$log" | tr '\n' ' ')"
    grep -qE '^[a-z0-9_]*match(es)?=1' "$log" || problem="${problem:-no hash check in the report}"
    if [ -n "$problem" ]; then
      echo "FAIL  $name: $problem (report: $log)"
      echo "$name" >> "$TMP/$core-$opt.failed"
    else
      echo "ok    $name"
      echo "$name" >> "$TMP/$core-$opt.passed"
    fi
  done
  touch "$TMP/$core-$opt.done"
  [ ! -f "$TMP/$core-$opt.failed" ]
}

for core in ${CORES:-m4 m0}; do
  case "$core" in m4 | m0) ;; *) echo "qemu-bench: unknown core '$core'" >&2; exit 2 ;; esac
done
# JOBS of the core and opt-level pairs at once (default: one per CPU).
max="${JOBS:-$(nproc)}"
fail=0
running=0
for core in ${CORES:-m4 m0}; do
  for opt in ${OPTS:-3 s z}; do
    if [ "$running" -ge "$max" ]; then
      wait -n || fail=1
      running=$((running - 1))
    fi
    run_level "$core" "$opt" &
    running=$((running + 1))
  done
done
while [ "$running" -gt 0 ]; do
  wait -n || fail=1
  running=$((running - 1))
done
for core in ${CORES:-m4 m0}; do
  for opt in ${OPTS:-3 s z}; do
    [ -f "$TMP/$core-$opt.done" ] || { echo "FAIL  $core-O$opt stopped early"; fail=1; }
  done
done
runs="$(cat "$TMP"/*.passed 2>/dev/null | wc -l)"
[ "$fail" -eq 0 ] || { echo "qemu-bench: failures above" >&2; exit 1; }
echo "qemu-bench: $runs runs, every hash matched"
