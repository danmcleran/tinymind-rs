#!/usr/bin/env bash
# Run the Kani proofs (src/kani_proofs.rs), several at a time.
#
#   scripts/kani.sh               every proof
#   scripts/kani.sh PART          one of PARTS below
#   scripts/kani.sh PART INDEX N  the same in CI's matrix, whose job INDEX of N
#                                 it is: fails if the matrix is not PARTS
#
# CI runs the parts as separate jobs, on machines with 4 cores and 16 GB. The
# proofs come from `cargo kani list`, so one that is not in LARGE_1 or LARGE_2 is
# always in one of the `rest` parts, and each part fails unless every one of
# its proofs succeeded.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# The proofs that need more than 3 GB of memory (up to 8.3), in two groups
# of which any two fit a CI machine at once. The others need at most 2.5 GB, so
# that four fit. If a `rest` part runs out of memory in CI, add the new proof that
# needs too much here.
LARGE_1=(
  kani_proofs::conv::pointwise_pairs_never_panic
  kani_proofs::int8::broadcast_never_panics
)
LARGE_2=(
  kani_proofs::anomaly::trainer_calibrate_never_panics
  kani_proofs::int8::sub_and_prelu_never_panic
  kani_proofs::train::train_dense_never_panics
)
# Proofs per `cargo kani` run. Kani's own process keeps the solver's output of
# every proof until the run ends: with all 62 of a part in one run it grew to
# 16 GB, the whole memory of a CI machine, which then stopped answering
# (2026-12-26). In runs of 16 it needs up to 12.4 GB. One proof can take several GB
# of that by itself, as one of three layers did (9 GB): split such a proof.
BATCH=16
# `rest-K` is every REST-th proof of the others.
REST=4
PARTS=(large-1 large-2 rest-1 rest-2 rest-3 rest-4)

if [ $# -eq 0 ]; then
  parts=("${PARTS[@]}")
elif [[ " ${PARTS[*]} " == *" $1 "* ]]; then
  parts=("$1")
  if [ $# -gt 1 ] && { [ "${PARTS[$2]:-}" != "$1" ] || [ "$3" -ne "${#PARTS[@]}" ]; }; then
    echo "kani.sh: CI's matrix is not (${PARTS[*]}): job $2 of $3 is $1" >&2
    exit 1
  fi
else
  echo "usage: kani.sh [${PARTS[*]}]" >&2
  exit 2
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP" "$ROOT/kani-list.json"' EXIT
cargo kani list --format json > "$TMP/list.log" 2>&1 || { cat "$TMP/list.log" >&2; exit 1; }
python3 -I - "$TMP" "$REST" "${LARGE_1[*]}" "${LARGE_2[*]}" <<'PY'
import json, sys
tmp, rest = sys.argv[1], int(sys.argv[2])
groups = [g.split() for g in sys.argv[3:]]
listed = json.load(open("kani-list.json"))
if listed["totals"]["contract-harnesses"]:
    sys.exit("kani.sh: contract harnesses are not handled here")
proofs = sorted(h for hs in listed["standard-harnesses"].values() for h in hs)
large = [p for g in groups for p in g]
missing = sorted(set(large) - set(proofs))
if missing:
    sys.exit(f"kani.sh: not a proof: {', '.join(missing)}")
others = [p for p in proofs if p not in large]
parts = {f"large-{k}": g for k, g in enumerate(groups, 1)}
parts |= {f"rest-{k + 1}": others[k::rest] for k in range(rest)}
if sorted(p for g in parts.values() for p in g) != proofs:
    sys.exit("kani.sh: the parts are not every proof once")
for part, names in {**parts, "all": proofs}.items():
    open(f"{tmp}/{part}", "w").write("".join(n + "\n" for n in names))
PY
# The docs quote the number of proofs.
scripts/check-counts.sh harnesses "$(wc -l < "$TMP/all")"

for part in "${parts[@]}"; do
  case "$part" in large-*) jobs=2 ;; *) jobs=4 ;; esac
  mapfile -t proofs < "$TMP/$part"
  echo "== $part: ${#proofs[@]} proofs, $jobs at a time"
  for ((first = 0; first < ${#proofs[@]}; first += BATCH)); do
    batch=("${proofs[@]:first:BATCH}")
    args=()
    for proof in "${batch[@]}"; do args+=(--harness "$proof"); done
    cargo kani --output-format terse -j "$jobs" --exact "${args[@]}" 2>&1 | tee "$TMP/$part.log"
    got="$(sed -nE 's/^Complete - ([0-9]+) successfully verified harnesses, 0 failures.*/\1/p' "$TMP/$part.log")"
    [ "$got" = "${#batch[@]}" ] \
      || { echo "kani.sh: $part: '$got' proofs of a batch succeeded, not ${#batch[@]}" >&2; exit 1; }
  done
done
