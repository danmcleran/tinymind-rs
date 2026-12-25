#!/usr/bin/env bash
# Run the Kani proofs (src/kani_proofs.rs), several at a time.
#
#   scripts/kani.sh          every proof
#   scripts/kani.sh large    only those of LARGE below, one at a time
#   scripts/kani.sh rest     every other proof, JOBS at a time (default 4)
#
# CI runs `large` and `rest` as two jobs, on machines with 4 cores and 16 GB.
# The proofs come from `cargo kani list`, so one that is not in LARGE is always
# in `rest`, and each part fails unless every one of its proofs succeeded.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# The proofs that need more than 3 GB of memory (up to 8.3). The others need at
# most 2.5 GB, so that four fit a CI machine at once. If `rest` runs out of memory
# there, add the new proof that needs too much.
LARGE=(
  kani_proofs::anomaly::trainer_calibrate_never_panics
  kani_proofs::conv::pointwise_pairs_never_panic
  kani_proofs::int8::broadcast_never_panics
  kani_proofs::int8::sub_and_prelu_never_panic
  kani_proofs::train::train_depthwise_never_panics
)

case "${1:-all}" in
  large) parts=(large) ;;
  rest) parts=(rest) ;;
  all) parts=(large rest) ;;
  *) echo "usage: kani.sh [large|rest]" >&2; exit 2 ;;
esac

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP" "$ROOT/kani-list.json"' EXIT
cargo kani list --format json > "$TMP/list.log" 2>&1 || { cat "$TMP/list.log" >&2; exit 1; }
python3 -I - "$TMP" "${LARGE[@]}" <<'PY'
import json, sys
tmp, large = sys.argv[1], sys.argv[2:]
listed = json.load(open("kani-list.json"))
if listed["totals"]["contract-harnesses"]:
    sys.exit("kani.sh: contract harnesses are not handled here")
proofs = sorted(h for hs in listed["standard-harnesses"].values() for h in hs)
missing = sorted(set(large) - set(proofs))
if missing:
    sys.exit(f"kani.sh: LARGE names proofs that do not exist: {', '.join(missing)}")
for part, names in (("large", large), ("rest", [p for p in proofs if p not in large])):
    open(f"{tmp}/{part}", "w").write("".join(n + "\n" for n in names))
open(f"{tmp}/all", "w").write("".join(p + "\n" for p in proofs))
PY
# The docs quote the number of proofs.
scripts/check-counts.sh harnesses "$(wc -l < "$TMP/all")"

for part in "${parts[@]}"; do
  jobs=1
  [ "$part" = rest ] && jobs="${JOBS:-4}"
  args=()
  while read -r proof; do args+=(--harness "$proof"); done < "$TMP/$part"
  want=$((${#args[@]} / 2))
  echo "== $part: $want proofs, $jobs at a time"
  cargo kani --output-format terse -j "$jobs" --exact "${args[@]}" 2>&1 | tee "$TMP/$part.log"
  got="$(sed -nE 's/^Complete - ([0-9]+) successfully verified harnesses, 0 failures.*/\1/p' "$TMP/$part.log")"
  [ "$got" = "$want" ] || { echo "kani.sh: $part: '$got' proofs succeeded, not $want" >&2; exit 1; }
done
