---
paths:
  - "src/tree.rs"
  - "bench/src/trees_compact.rs"
  - "examples/gbdt_tabular_int8.rs"
  - "examples/common/gbdt_driver.rs"
  - "tests/tree_sweep.rs"
  - "tests/gbdt_golden.rs"
  - "scripts/cpp/tree_sweep.cpp"
---

# Decision trees (`src/tree.rs`)

Porting notes moved out of CLAUDE.md (2026-11-11). They load when a file under
`paths:` is read. The Rust <- C++ map is the layout table in CLAUDE.md; add new
hard-won detail here, and new files to `paths:`.
The tree importer and `imported_trees` are in `importers.md`.

## `src/tree.rs`

C++ source: `cpp/qtree.hpp` (`QTreeNode`, `walkQTree`, `QDecisionTree`, `QGBDT`)

Runtime trees over a borrowed pool (`&[QTreeNode<T>; N]`), generic over threshold and input types (`Copy + Into<i32>`, compared in `i32` as the C++ casts). `QGBDT` -> `QGbdt` (Rust acronym style). Out-of-contract indices (child/root/feature/class), UB in the C++, are total here: the walk stops with 0, a bad class is skipped; `is_valid` is the `const fn` form of `qtreePoolIsValid` plus root/class checks. Sums wrap. `predict` carries the running best by value (indexing `scores[best]` kept a bounds check at opt s/z, found by the panic gate). Not ported: `QStatic*` (C++ template expansion); the importer writes all three policies' forms instead (pool = Walk, nested ifs = Inline, `QCompactTree` = Compact). Checked by `tests/tree_sweep.rs` (golden from `scripts/cpp/tree_sweep.cpp`: 72 random ensembles, i8/u8/i16, base scores, ties, inputs at thresholds); planted defects (`<` for `<=`, ties to the highest class, base score 1) each fail it

### `QCompactTree` (2026-12-17, `QTreeCompactEval`)

The C++ packs the table at compile time (`detail::qtreeShape`,
`qtreeBuildCompact`, `QCompactTree<Pool, Root>` choosing u8/u16 refs and
features, i8/i16/i32 leaves from the shape). Rust cannot pick types from a
pool, so `tools/import_trees` packs (`_compact`, a step-for-step port) and the
library only walks: `QCompactTree<'a, F, T, R, L, NODES, LEAVES, FEATURES>`
with `CompactRef` (sealed, u8/u16, `LEAF_TAG`). A leaf root has no nodes
(`[]`, root = tag); the C++ pads its table to one node. Total walk without a
step count: pre-order means a decision child's index is above its parent's,
so `r < next` ends the walk with 0 (a back edge); `is_valid` (`const fn`, a
macro per F/R pair: const fn cannot call generic `Into`) requires root 0 or a
leaf ref, child > parent, refs and features in range. Checks: the packed
tables vs the C++ build's (`compact_dump` vs a generated C++ program reading
`detail::QCompactTree<Pool, Root>::table`): example models in
compare-with-cpp, `test_parity.py`'s 20 models + 12 synthetic trees (every
type choice, a shared subtree, a leaf root), identical first run; plants that
fail: left pushed first, refs u8 to 128, no leaf dedup, i8 leaves to 128,
u8 features below 255. Walk plants (`<` for `<=`) fail the unit tests, the
example and test_parity. Kani `compact_walk_never_panics` (any 3-node table
and root; is_valid implies the result is a leaf value): plants dropping the
child > parent rule or the back-edge stop fail it. panic-never: both widths
opaque plus both modules' `predict_compact`; a planted `leaves[r - tag]`
fails the link. Board: bench `trees-compact` (bench.md).

## `examples/gbdt_tabular_int8.rs`, `examples/common/gbdt_driver.rs`

C++ source: `examples/gbdt_tabular_int8/gbdt_tabular_int8.cpp`

Feature `std` (`affine_params_asymmetric`, `quantize`). stdout, CSV and `--golden` report byte-identical. The C++ README says feature 1 "nudges the boundaries"; it never changes the winner (bands are pure vertical; 48 cells flip at f0 = -0.149)
