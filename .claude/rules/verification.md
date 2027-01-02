---
paths:
  - "src/kani_proofs.rs"
  - "src/kani_proofs/**"
  - "ci/**"
  - "tests/qformat_oracle.rs"
  - "tests/sweeps/**"
  - "bench/src/sweeps.rs"
  - ".github/workflows/*.yml"
  - "scripts/check-counts.sh"
  - "scripts/compare-with-cpp.sh"
  - "scripts/compare/**"
  - "tests/fuzz_replay.rs"
  - "tests/fuzz_harness/**"
  - "scripts/fuzz-diff.sh"
  - "tests/golden/fuzz/**"
---

# Verification beyond the goldens

Porting notes moved out of CLAUDE.md (2026-11-11). They load when a file under
`paths:` is read. The Rust <- C++ map is the layout table in CLAUDE.md; add new
hard-won detail here, and new files to `paths:`.

The goldens only prove the paths the examples execute. For the arithmetic:

- **Oracle** (`tests/qformat_oracle.rs`): a port of tinymind's qformat oracle. Its
  known-defect list is empty at `TINYMIND_REF`, so any mismatch is a port bug. If
  tinymind adds a known defect affecting a ported format, port its model too (the
  C++ oracle is in `PORTED`). CI runs the sampled oracle in `cargo test`, the
  exhaustive Q8.8 sweep on every PR, and a nightly soak with a fresh seed
  (`oracle-soak.yml`); a soak failure prints the seed and scale to reproduce with.
- **Overflow checks on in release** for the exhaustive run. Rust overflow is not
  UB, but release builds wrap silently, so a plain `+` that should have been
  `wrapping_add` gives the right answer and passes; with checks on it panics. (A
  planted plain `+` passed with checks off and failed with them on.) Debug-built
  tests (`cargo test`) always have them on.
- **No reachable panics.** `ci/panic-never` is a `no_std` Cortex-M image that calls
  every public function with `black_box` inputs and whose panic handler is an
  undefined symbol: if any panic path survives optimisation, linking fails. CI
  builds it for M0+ and M4F at opt-level 3, s and z. That every public function is in it
  is checked by `scripts/panic-never-coverage.py` (CI, `rust-release`): in a copy of the
  crate each `pub fn` calls an undefined function of its own, and the linker's errors name
  the reached ones. Comparing names, as it did at first (#369), missed ten (`reset`, `new`,
  `decay`, .. of types that share the name). `const fn`s cannot make the call and are still
  compared by name. The image covers the instantiated
  configurations (both formats, the xor and iris shapes, the int8 path); add new public API and
  new configurations to it. Planted panics (an assert, a dropped index clamp in
  the table lookup) fail it. To keep it passing, total functions over panicking
  ones: `pow2_neg(n > FRAC)` returns `ZERO` (the truncated value) and the weight
  getters return whole matrices instead of taking indices. Only the caller's
  weight-init closure can panic. Panic-freedom must not depend on inlining: a
  helper that takes an index or divisor from its caller keeps its check when it
  is not inlined. 2C found two (the MLP's `weighted_sum` index at opt-level s/z
  once a new network shape was instantiated, and `Sqrt`'s Newton division at every
  level); both now use total lookups (`get(..).map_or`, `checked_div`). Find the
  site by emitting the object (`cargo rustc --release --target .. -- --emit=obj=..`)
  and listing which functions relocate to `core::panicking::*`. An invalid format (`FRAC` 0 or >= the storage
  width) is a compile error wherever its arithmetic is used. Debug builds still
  have overflow-check panics; the oracle and the debug-built golden runs have
  never triggered one.
- **Sanitizers / Miri / MSan / TSan: not needed** while the library is
  `#![forbid(unsafe_code)]` and single-threaded; safe Rust cannot have the UB they
  detect. `unsafe` is ruled out for good in the library (Dan, 2026-11-11;
  CLAUDE.md), SIMD intrinsics and `asm!` included; only unpublished FFI test
  tooling has it (`tests/glibc_rand.rs`, `ci/fuzz-diff`).
- **The C++ comparison** (`scripts/compare-with-cpp.sh`, `scripts/compare/`, 2026-12-31): one file
  per group, all groups at once, steps from `lib.sh` (`compare`, `golden`, `sweep`, `passes`,
  `tool`, `verbatim`, `cxx`). A new sweep is one `sweep GOLDEN PROGRAM TEST` line; a new golden
  also needs its line in `keep.sh`, which `KEEP_CPP_OUTPUT` reads. A group that stops early is
  reported and fails the run. Planted and caught: a golden's last digit (the program and the
  Rust test both), a helper copied from tinymind with one line changed, a failing Python test.
- **Kani proofs** (`src/kani_proofs/`, one file per module; `cfg(kani)` only; CI job `kani`, 53 to
  77 minutes on CI over 12 successful runs on 2026-12-13 (the harnesses' own verification times sum to 74 minutes, so the run is nearly
  all proving; slowest in PR #197's run: `fomo_decoder_never_panics` 344 s,
  `conv::pointwise_pairs_never_panic` 324 s, `int8::broadcast_never_panics`
  247 s, `trainer_calibrate_never_panics` 203 s,
  `int8::sub_and_prelu_never_panic` 193 s; the job has no `timeout-minutes`,
  so GitHub's 6-hour default bounds it), 17 to 21 minutes before v19.0's
  additions, 16 before the recurrent cells; 86 minutes on 2026-12-25, one proof
  at a time. Since then `scripts/kani.sh` runs them in six CI jobs at once:
  `large-1` and `large-2`, the five proofs that need 3.5 to 8.3 GB, grouped so
  that any two of a group fit 16 GB together, and `rest-1` to `rest-4`, all
  others, four at a time (on the runners' 4 cores about twice as fast as one at
  a time); `kani` passes only if every part does. All proofs four
  at a time ran out of memory under a 15 GB limit. A new proof over about 3 GB
  goes in `LARGE_1` or `LARGE_2`: a `rest` part failing with a killed process means
  that one is missing there, or that Kani's driver, which keeps every proof's
  solver output until its run ends, grew too large: 15.4 to 16.3 GB for the 62
  proofs of `rest-4` in one run, which cost PR #285 its CI machine on
  2026-12-26. Hence runs of `BATCH` = 16 proofs, and one palette proof per
  layer (all three in one took the driver 8.9 GB alone, now 0.6 to 2.2):
  `rest-4` peaks at 9.2 GB, in the same time, `rest-1` at 12.4 GB, in the batch
  with the LSTM, LSTM sequence, Elman and training pool proofs): 272 harnesses (`mod sums`, 2027-01-02, with tinymind #494, replacing `head::limited_dot_`: `wide_sum_adds_and_compares_exactly` 1.4 s for any `i64` term (with two symbolic 32-bit products in it, no answer in 90 s), `wide_sum_rounds_to_nearest_q16_16` 0.5 s and `sum_rounds_to_nearest_q8_8` 0.2 s against an i128 spec, `nearest_product_is_the_nearest_value_q8_8` 3 s, `momentum_step_is_exact_q8_8` 13 s, `training_products_never_panic_q16_16` 3 s; `scripts/kani.sh` checks the count first and then runs nothing if it is wrong: look for `Complete -` lines; `single_rounding_is_the_nearest_value`, `both_roundings_agree_without_a_right_shift`, `conv::fast_requantizer_matches_apply_with_one_rounding` and `conv::fast_add_input_rounds_once`, both kinds of rounding in one build, 2026-12-31; `bridge::float_to_qvalue_rounds_to_nearest`, every `f32`, 2 s, 2026-12-29; `tta::mean_and_variance_never_overflow` and `_dividing`, under 1 s, any sums, and `tta::equal_deviations_have_no_variance`, 9 s, 2026-12-28; `conv::fast_add_input_matches_two_steps`, 143 s with kissat, 2026-12-26; `palette_dense_`, `palette_conv_` and `palette_depthwise_never_panics`, 43 to 75 s, 2026-12-26, were `palette_layers_never_panic`; `trainer_sums_stay_below_their_counts`, 55 s, and `fomo_pixels_are_exact_or_the_largest`, 10 s, 2026-12-25; `head::limited_dot_`, `head::limited_product_` and `head::limited_step_is_exact_or_the_nearest_end_q8_8`, 9 to 14 s, 2026-12-25: the dot asserts the wide sum itself, from which the comparison of two logits follows; asserting that comparison on two symbolic sums gave no answer in 280 s; `acc32_sum_is_the_exact_sum_held`, `held_total_is_the_exact_sum_held` and `a_bias_with_headroom_never_overflows`, 2026-12-25; `head::limited_difference_is_exact_or_the_nearest_end_q8_8` and `head::mean_squared_error_is_exact_or_the_largest_q8_8`, 1 and 5 s, 2026-12-25; `head::prototype_moves_by_the_exact_step_q8_8`, 138 s, and `head::prototype_distances_are_exact_or_the_largest_q8_8`, 10 s, 2026-12-25; `sequence::svdf_output_saturates`, 2026-12-23, 0.2 s: `add_zero_point` for every i32 and i8; through a whole `QSvdf` with a symbolic multiplier it took 208 s, so the step is its own function; the old order fails it; `wide_mean_rounds_half_away`, 2026-12-22, 3 s: the average pools' 64-bit mean on a 1x3 int16 map, any columns, remainder spec; a doubled tap count fails it; `tta::div_round_rounds_half_away`, 2026-12-22, 59 s: every i32 `n` and u16 `d`, remainder spec in i64; from the tinymind-rattle handoff; plants with ties toward zero (29 s), no rounding and a lost sign each fail it; the calibrator's `n` is an i64 and its `d` a u32, so wider values rest on the unit test and the sweep (the i128 spec for every i64 took 236 s, and gave no answer on a plant in 300 s); 2 for `Saturating::div_int`, `saturating_div_int_i16` and `saturating_div_int_round_up_i16`, 2026-12-21, 8 s each: remainder spec in `i32` (in `i64`, with both types in one harness, it took 59-148 s), one format since `div_int` never uses `FRAC`; the same proof on `i32` storage timed out at 240 s for all three formats, so `i32` rests on `saturating_sweep`; plants with no clamp, a quotient one too low for negative dividends and a zero divisor's bound of the wrong sign each fail it; a floored quotient timed out instead, inconclusive; 2 for the dense layers' four rows, `dot_rows4_is_four_dot_products` 47 s and `dense_four_rows_never_panics` 18 s, 2026-12-19; 3 for the reconstruction error, `mod anomaly`, 2026-12-19: `reconstruction_square_is_exact_int8` (i64 spec, in-contract multiplier), `reconstruction_error_never_panics` 26 s and `reconstruction_score_total_saturates` 7 s (any 64-bit count; since 2026-12-25 in two parts, because one proof of `score` ran past 280 s once the count was 64 bits, and the runner was shut down); 1 for the full Gaussian's split square, `capped_square_from_halves_never_panics`, 0.04 s, 2026-12-19; 4 for the sensor features, `mod features`, 2026-12-19: `helpers_never_panic` 2.6 s, `div_frac_never_panics` 0.1 s, `band_energies_never_panics` 53 s (N=4, every field), `time_stats_never_panics` 61 s (two samples of -8..8 in Q0; any i16 timed out at 290 s, as did narrow = wide power sums, now an exhaustive unit test); an index for `get`, a plain division and an unguarded crest division fail them; 5 for batch norm and the Q-format bridges, `mod bridge`, 2026-12-18: per format (Q8.8, Q16.16, saturating Q16.16) `integer_bridges_stay_in_range` ~1 s (no panic; int8 output in an ordered int8 qmin..=qmax), `saturate_raw_clamps` 0.1 s (16-bit formats clamp, not wrap; dropping the upper clamp fails it; with the rescale spelled out in the spec each per-format harness took 240-330 s, so the clamp got its own helper), `batch_norm_never_panics` 2.7 s (both forms, one channel, output in range; an upper clamp one high fails it); 2 for cross-attention, `mod attention`, 2026-12-18: `cross_attention_never_panics` 22 s (1x1x1x1, forward), `cross_softmax_never_panics` 60 s (a query against a 2-row cache holding 0-2 rows, then a prefill); a planted `&score[..=n]` fails the second; 5 for the attention layers, `mod attention`, 2026-12-18, all 1x1x1 with every field symbolic: `linear_attention_never_panics` 27 s, `causal_attention_never_panics` 27 s (any state), `multi_head_never_panics` 35 s (fixed requantizers, heads equal), `softmax_attention_never_panics` 41 s (any table; weights within an ordered attention range), `causal_softmax_never_panics` 59 s (a 2-row cache holding 0-2 rows); a first draft at 2x1x2 with all five layers in two harnesses ran past 25 minutes (about 30 symbolic requantizer multiplies); a planted `&score[..=n]` fails the causal softmax one; 3 for the transformer blocks, `mod transformer`, 2026-12-18: `inv_sqrt_q30_never_panics` 9 s (range, 0 saturates), `layer_norm_never_panics` 33 s (1x3, every field symbolic, output in range when qmin <= qmax), `embedding_and_positional_never_panic` 65 s (unwind 6; 4 was short for QAdd's loops); plants: an indexed table row fails the embedding one, a plain divide with the x == 0 guard removed the inv-sqrt one; 2 for the GRU network, `mod recurrent`, 2026-12-18: `gru_never_panics` 82 s, `gru_round_up_never_panics` 85 s, a planted reachable assert fails it; 2 for the Elman network, `mod recurrent`, 2026-12-18: Q8.8 41 s, round-up Q8.8 47 s; 12 for `Saturating`, 2026-12-17: per format `saturating_sums_clamp` 6-13 s (sums, `+=`, `mul_int` exact-then-clamped; RoundUp sub; div and div_int never panic) and `saturating_products_round_then_clamp` 6-55 s (floor, half up, toward zero, nearest; i128 spec; Q1.31 slowest); `ssm::ssm_steps_never_panic`, 2026-12-17, 14 s: one step of either state-space layer, one channel, everything symbolic, output in range when qmin <= qmax; plants dropping the upper clamp or forming the gate product in i32 fail it; `int16x8::conv16_blocks_never_panic`, 2026-12-13, 53 s: the 2x2-blocked gathered 16x8 convolution (three filters: one pair and an odd last one; three output columns: one pixel pair and a single pixel), a planted out-of-bounds window read fails it; its equality with the 64-bit requantizer (`FastRequantizer` vs `apply_general`) ran past 15 minutes, dropped for the unit test `wide_apply_equals_general`; 2 for the full-covariance Gaussian anomaly score, `mod anomaly`, 2026-12-12: `full_gaussian_score_never_panics` 5 s (2 features, 2 components, every table symbolic, shifts past 64 bits too), `full_gaussian_score_rounds_and_caps` 15 s (one feature and component against an i128 spec of the cap, the half-up shift and the saturation; a missing cap fails it); 3 for uncertainty gating, `mod uncertainty`, 2026-12-10: `scores_follow_their_definitions` 3.0 s (n <= 4 int8 outputs against a first-max, margin and max-probability spec), `gates_stay_in_range` 1.6 s (a `QScoreHistogram<4, u8>`'s counts sum to its total and its threshold is at most 4; a streaming quantile's estimate >= 0 and threshold <= its max score; a gate's rate <= 65536), `log2_and_sigmoid` 6.3 s (log2 <= 64 << 16; sigmoid <= 65536 and antisymmetric); the temporal tracker's divergences (symbolic 64-bit divisions and isqrt) are left to the sweep and panic-never; 3 for the micro_speech front end, `mod microfrontend`, 2026-12-10: `square_roots_never_panic`, `signal_steps_never_panic`, `rfft16_never_panics` (FFT 8, tables of any length); the functional square-root spec (`r*r <= x + r`, symbolic 64-bit multiplies) and a whole-front-end harness (`<4,4,2,3,2>`, unwind 33) ran past 11 minutes and the session was reaped for memory, so both were dropped: rounding is a unit test (every input below 200,000 and both edges of every root; a plant moving the saturation to 0xFFFE fails only the edge sweep), the whole front end is panic-never's two configurations; `fomo::fomo_decoder_never_panics`, 2026-12-10: a 2x2 grid of 3 classes, every score and option symbolic, unwind 6; count, classes, sizes, centroids, threshold and order asserted; 4 for test-time adaptation, `mod tta`, 2026-12-06: `shift_round_is_exact` 4 s (i128 spec, every x, k <= 30), `scale_stays_in_range` 7 s, `adapted_channel_is_normalized` 6 s (multiplier in [2^30, 2^31) and shift in [-31, 31], or 0/0, or the source), `adapter_never_panics` 32 s (calibrator frame, observe, update, reset; every value symbolic); plants: shift unclamped, no lower scale clamp, calibrator `biases.unwrap()` each fail one; functional `div_round` over every i64 (> 10 min; since 2026-12-22 proved for i32 by u16) and `sqrt_u64` (> 12 min) dropped for the unit test and the sweep; 3 for the TFLite layout layers, 2026-12-05: `transpose_moves_each_element` 5 s, `bilinear_keeps_a_constant_map` 24 s (unwind 7), `resize_and_matmul_never_panic` 23 s; swapped transpose strides, `wx0` from the row weight and an indexed nearest row each fail one; an indexed matmul read passes, as it should: const shapes make every index provable; 4 for the TFLite sequence layers, `mod sequence`, 2026-12-05: LSTM step, two SVDF (unwind 6), `slice_copies_its_window` 4 s; `decoders_never_panic` now covers `i16_array`, 6 s; 18 for the training arithmetic, 2026-12-02: per format `round_up_mul_rounds_half_up_then_wraps` 4-10 s, `mul_int_wraps` 4-13 s, `round_product_rounds_half_away` 7-27 s; 4 for the training passes, `mod train`, 2026-12-02: dense 35 s, conv 17 s, depthwise 129 s, pools 38 s, Q8.8r and 2x1 windows because Q12.20r over 2x2 windows ran out of memory, details in `int8.md`; `avg_pool16_never_panics`, `acc32_layers_never_panic`, 2026-12-02, 54 s; `int16x8::sigmoid_tanh_int16_never_panic` and `softmax16_micro_never_panics`, 2026-12-02, 7.6 s together; `one_output_depthwise_never_panics`, 2026-12-01, 32 s: the unpadded window-covers-input path; a planted `pixel[c + 1]` there fails it; `mod weight_blob`, 2026-12-01: `check_weight_blob_never_panics` 7 s (any 0-40 bytes; Ok implies the payload fits), `decoders_never_panic` 5 s (any offset), `crc32_is_the_bitwise_crc` 1 s; an unchecked slice in `le32` fails the decoders proof, a wrong CRC table entry the CRC one; `int16x8::max_pool16_never_panics`, 2026-11-30, 2 s, unpadded and padded, a planted `x[c + PT]` fails it; `mod palette`, 2026-11-30: `palette_index_reads_the_big_endian_stream` 2 s, `palette_layers_never_panic` 97 s; `split_scale_never_overflows`, 2026-11-25, 0.2 s: the ARMv6-M 32-bit requantizer form; its equality proof ran past 25 min, dropped for the unit test and the M0 sweep; `conv16_never_panics` now unwind 6 (the gathered window's dot), 16 s; `add_in_place_never_panics`, 2026-11-25, 11 s; 7 for the 16x8 layers, `mod int16x8`, 2026-11-25: 64-bit requantizer in range 2 s, LUT 3 s, softmax 6 s, add 14 s, dense 4 s, conv 11 s, depthwise 18 s; dense and conv first failed on `bias + dot` overflowing i64 (UB in the C++), now wrapping; 4 for the int4 layers, `mod int4`, 2026-11-25: nibbles 1 s, dense 7 s, depthwise 85 s, conv 28 s once the unpack loops were plain nested `for`s instead of `flatten()` chains, which ran past 15 minutes; 6 for the anomaly scores and trainer, `mod anomaly`, and 3 for the log-mel front end, `mod mel`, 2026-11-25: locally log_mel 46 s, normalize_distance 41 s, trainer_calibrate 177 s (F=1, K=1: the freeze's three symbolic u64 divisions), the rest < 11 s; a functional `rounded_divide` proof took 395 s even over |a| <= 65,280 (its spec's i64 multiplies) and was dropped for the sweep plus `trainer_step_stays_between` (0.4 s); 3 for the real FFT, `mod fft`, 2026-11-15; 4 for the fine-tuning heads, `mod head`, 2026-11-13; 5 for the training controls, `mod training`, 2026-11-14, scheduled sampling the fifth), for every input. For Q8.8, Q15.1, Q1.15, Q16.16, Q31.1
  and Q1.31: `Saturating` clamps every exactly rounded result; add/sub wrap, multiply floors then wraps, the SGD products
  (`mul_round_toward_zero`, `mul_round_nearest`) round then wrap, division never panics,
  `from_int`, `pow2_neg`, zero tolerance and comparisons match their definitions.
  Tanh and sigmoid (both formats) stay within their tables' range and never index
  out of bounds; ReLU is max(0, x). FFT (2026-11-12, `mod fft`, 19 s for all
  five): `q15_mul` floors (remainder inequality in i64), `saturate_i16`
  clamps, forward and inverse at N=4 never panic or overflow for any samples
  and twiddles (-32768 included; unwind 5), magnitudes = min(exact, i32::MAX)
  (i128 spec). Plants: rounding q15, i16 butterfly sum (overflow), an
  out-of-range bot index, a magnitude threshold 100,000 low; `>=` for `>` is an
  equivalent mutant (2^31 - 1 is not a sum of two squares). Int8: the requantizer's fused path equals
  gemmlowp's two-step rounding (written as tinymind's unit test writes it) for
  every input in its domain; the requantizer, the dense layer, the LUT and the
  softmax (its exp and reciprocal on every `i32`, and the layer for any
  parameters and logits, about 90 s) never panic for any field values; so do
  every convolution and pooling layer on small shapes with taps in the padding
  and the elementwise addition (any parameters),
  and the pooling divide rounds half away from zero (spec in i64; a planted
  round-toward-zero fails it). The conv harnesses need `#[kani::unwind(4)]`:
  without a bound, CBMC unwound the pointwise layer's `flatten`/`zip` loops for
  30+ minutes; with it each harness takes under 90 s. Trees:
  the walk, the ensemble and `is_valid` never panic for any 3-4 node pool
  (indices in or out of range, cycles), root, class, base score and input.
  The Q-learner never panics for any Q values, rates, exploration percent,
  states, actions, valid-action count (above `ACTIONS` too) or random integer. Specs
  avoid the operations they check
  (congruences, remainder inequalities, i128 where the spec could overflow).
  Planted defects (rounding multiply, `pow2_neg` off by one, no table-index
  clamp, interpolation from the upper entry, an unchecked `<<` in the softmax)
  each fail their proof.
  **Not proved: functional division** (truncation towards zero), except
  `Saturating::div_int` on `i16`. A symbolic
  64-bit division timed out (> 5 min, MiniSat and Kissat); it is covered by the
  oracle instead, exhaustively for Q8.8. Kani also checks the specs: two of mine
  overflowed (`p - scaled`, `q.abs()` on `i64::MIN`) before they were right.
  Local setup: `cargo install --locked kani-verifier --version 0.68.0`, then
  `cargo kani setup`, which needs `curl` (not on Dan's machine: download the
  release bundle with `gh release download`, check its sha256 against the asset
  `digest` from the GitHub API, then `cargo kani setup --use-local-bundle <file>`).
  Bump `KANI_VERSION` in `ci.yml` and here together.
- **QEMU** (2026-11-11): `scripts/qemu-bench.sh` runs the bench/ workloads on
  QEMU `mps2-an386` (Cortex-M4) and `microbit` (Cortex-M0 = the M0+'s ARMv6-M),
  opt 3/s/z, boards `qemu-m4`/`qemu-m0` in bench/src/board.rs (semihosting
  output and exit; `cycles()` is 0), in CI's `bench-qemu` job after the
  bench build, `scripts/bench-images.sh` (part of `cpp-equivalence` until
  2026-12-25). Both build and run several images at once. Until then the image
  build could not fail in CI: its pipe into `tee` hid a failed build, and
  coloured output hid warnings from its `grep`. GitHub runs about 20 jobs at
  once for the whole account, tinymind included, so a pull request's fuzz
  targets share five jobs. Workload `sweeps` (bench/src/sweeps.rs, 2026-11-11) runs the
  conv, lstm, tree and qlearn sweeps and the oracle on the device: their bodies
  moved to `tests/sweeps/*.rs` (no_std, no alloc; `#[path]`-included by the
  host tests and bench), output streamed into an `Expect` sink compared with
  `include_str!` goldens (first differing golden line reported). conv's big
  tensors are `Box` on the host, an `OnStack` newtype under `target_os =
  "none"`. qlearn's maze line stays host-only (maze_driver is std); the device
  skips the golden's first line. Oracle: `run_format(seed, scale)`; Vecs became
  fixed `Values` (<= 31) and a 20-failure `Tally`; the random single values
  are replayed from a cloned splitmix64 instead of buffered, so the sample is
  unchanged (fingerprint of every checked (inputs, expected) identical to the
  old code, fcb3714dd9b56b5f on Q8.8/Q16.16/Q31.1; counts equal at seed
  12345 scale 3 too). Default sample pinned: `CHECKS_16BIT` 105,792,
  `CHECKS_32BIT` 134,485 (141,176 / 179,518 since 2026-12-29, without `ONE` in Q1.15 and Q1.31;
  141,178 / 179,520 since 2026-12-17: the SGD products
  and `mul_int` joined the checks; `run_16bit_policies`/`run_32bit_policies`
  run the other three policy pairs on the host; on the device
  `run_device_policies`, Q8.8 and Q16.16 only, `CHECKS_DEVICE_POLICIES`
  230,619, line `oracle_policies_match`: all nine formats took the M0 O3
  sweeps image 27.7 KB past QEMU's 2 MB flash; a wrapping saturating add
  fails m0-Os) (host asserts at seed 0 scale 1; device requires them).
  Sizes: M0 O3 image > 256K (conv alone overflowed by 4.3 KB) and LSTM stack
  73 KB, so QEMU's nRF51 gets flash-size 1M, sram-size 256K (2M flash since
  2026-11-12: the FFT sweep took the M0 O3 sweeps image 1.4 KB past 1M; QEMU
  8.2 accepts 2M). Real F411: all
  match, 679,290,763 cycles, 477 KB. qemu-bench.sh's match regex was
  `^[a-z_]*match`, blind to `oracle_16bit_match=0`; now `[a-z0-9_]`, shown by
  an oracle-only plant (positive / 0 -> MAX-1). Other plants: tree `<`,
  rounding multiply. 60 QEMU runs ~2 min locally.
  Then (same day) add, compose, softmax and recurrent_int8 too: each shared
  module has a `Calibrate` trait (host = `int8::calibration`, device = bench).
  Device reads the C++'s params from the golden (`GoldenLines` by prefix,
  `ints::<N>(line, "key=", occurrence)`; add `calibrated `, compose `mul
  calibrated ` + 2 rq per `concat ` line, softmax every `e=` line) and asserts
  the drawn zero points/range equal the line's (out-of-step guard). recurrent's
  calibrated weights/biases/LUTs are only hashes in the golden (and need
  round/exp/tanh): device `Calibrate` returns None, trial runs zeroed for RNG
  sync, `Expect::keeping(!contains(" calibrated "))` compares the 26 direct
  lines. `powi` (std) replaced by exact `pow2_neg`/`pow2` via from_bits; goldens
  unchanged. `Expect` is line-based now (1 KB line buffer, keep-filter on both
  sides; reports `<sweep>_lines=`). Plants (each fails only its sweep): add b
  minus a's zp (line 2), pad 0 (line 101), softmax `>` for `>=` diff_min (line
  402), GRU 1-z +1 (line 39). Full image: F411 767 KB at O3 (> 512 KB), 321 KB
  at s; `OPT=s WORKLOADS=sweeps bench/run.sh f411` all match, 293,084,567
  cycles, 72 KB stack. With the FFT sweep (2026-11-12): 411 KB at s, all match,
  355,889,556 cycles, 73,280 B stack. QEMU 6 sweep runs ~2 min.
  **Those cycle totals were all modulo 2^32** (found 2026-11-14, release
  0.3.6 audit): DWT_CYCCNT is 32 bits and the run takes ~50 s at 100 MHz, so
  `end - start` lost one wrap (0.3.5's 351,627,680 was 4,646,594,976).
  sweeps.rs now sums per-sweep laps in u64 (`Laps`) and prints
  `<sweep>_cycles=`; 0.3.6: 4,969,033,191 total, softmax 2,854,448,321 (66%
  of 2^32: one sweep past 2^32 would wrap again unseen), lstm 1,326,788,950,
  add 492,388,819, the rest < 100M each; 435,108 B, 73,288 B stack. Shown by
  per-section instrumentation summing to the wrapped total + 2^32, and by
  wall clock (63 s for build check, flash and run).
  2026-11-25: the v19.0 sweeps (mel, qanomaly, int4, int16x8) moved into
  `tests/sweeps/` too, each with a `Calibrate`/`Quantize` trait for the std
  part (device: 16x8 add/softmax params read from the golden; mel twiddles
  from the FFT golden's `twiddles n=N` lines; built mel tables, Gaussians,
  int4 quantizer, 16x8 LUTs return None and their lines are filtered, the
  draws still made). Whole image overflowed the F411 by 71 KB at s, so bench
  features `sweeps-a` (old) / `sweeps-b` (new), `sweeps` = both (QEMU). F411
  at s: a 463,552 B, 4,986,218,402 cycles, 73,304 B stack; b 205,796 B,
  136,165,700 cycles, 44,760 B stack; all match. Plants caught on QEMU:
  int4 `byte >> 3`, int16x8 add left shift + 1, anomaly negative rounding
  without b/2, mel offset -105.
  2026-12-18: the GRU sweep (rnn) took the M0 O3 whole sweeps image 25.6 KB
  past QEMU's 2 MB flash, so qemu-bench.sh runs `sweeps` on m0 as the two
  images `sweeps-a` and `sweeps-b` (reports `m0-sweeps-{a,b}-O*.txt`); m4
  still runs the whole image. All six m0 runs match, rnn 152 lines.
- **Fuzz corpus replay** (2026-12-14, tier A of the plan Dan approved that
  day; tinymind at `ee0b926`). tinymind's `fuzz/` has 10 libFuzzer
  harnesses with committed corpora; `fuzz/replay_main.cpp` replays one
  without libFuzzer and prints per input the FNV-1a digest of every
  `tinymind_fuzz::emit` (`fuzz_check.hpp`). Three harnesses emit only
  ported outputs: qfft1d (552 inputs incl. the empty `.gitkeep`), qlstm
  (488), qgru (386). `compare-with-cpp.sh` builds each harness + replay_main
  with g++ -O3 `-ffp-contract=off` (no libFuzzer, no sanitizers), replays
  the corpus from `fuzz/corpus/` (names `<harness>/<file>`) and writes
  `digest name hex` lines (`-` for an empty input), which must equal
  `tests/golden/fuzz/<harness>.txt` (124 KB of input bytes; 330 KB of
  goldens); `tests/fuzz_replay.rs` (std) decodes each input as the harness
  does up to its last emit (the permuted-replay and accuracy checks after
  it read more bytes that never reach the digest) and folds the Rust
  outputs into the same digest. 6 comparisons (311 -> 317). Matched the C++
  on the first run, all 1,426 inputs (1,612 with qlayernorm, below). Distinct digests: 533 / 375 / 182;
  the test asserts floors (inputs and distinct digests) so a truncated
  golden fails. qlstm seeds the cell state with
  `int32_t(br.u8()) << 8 | br.u8()`: operand order is unspecified in C++;
  g++ 13, g++ 15.2 and tinymind's `make agree` (gcc and clang) all read the
  high byte first, and a low-first decoder fails 71 inputs, so the golden
  pins it. CI's g++ 15.2 (tinymind-ci image) gives the same digests with
  and without FP contraction. Plants that fail it: FFT inverse without its
  final negate (548 of 552), LSTM cell zp not added (100 of 488), LSTM
  upper cell rail one low (60), GRU `1 - z` off by one (33 of 386).
  Not portable as is: requantize (also emits `Requantizer<int32_t,
  uint8_t>`, not ported), qsoftmax (`qsoftmax.hpp`'s `QSoftmax1D`, not
  ported); qcfc is an unported layer (qlayernorm, qattention_softmax and
  qmha joined the replay with their layers, below);
  simd_avx2_diff is C++ only. The decoders live in `tests/fuzz_harness/`
  (shared with the differential fuzzer below; `pub fn *_input`).
- **Differential fuzzing** (2026-12-14, tier B; Dan approved `unsafe` in an
  unpublished CI crate that day). `scripts/fuzz-diff.sh <harness> [s]`
  builds one libFuzzer binary: `ci/fuzz-diff/diff_main.cpp` `#include`s
  tinymind's `fuzz/fuzz_<harness>.cpp` unmodified with
  `LLVMFuzzerTestOneInput` `#define`d to `tinymind_cpp_harness`, runs it
  (resetting `tinymind_fuzz::digest()` first), then calls the Rust
  `tinymind_rs_fuzz_<harness>` from `ci/fuzz-diff` (staticlib, `#[path]`s
  `tests/fuzz_harness/mod.rs`, one `unsafe` `from_raw_parts`) and traps on a
  digest mismatch. C++: clang++ `-fsanitize=fuzzer,address,undefined
  -fno-sanitize-recover=all -O1`, as tinymind's nightly. Rust: release with
  `overflow-checks`, `debug-assertions`, `panic = "abort"` (a panic shows as
  libFuzzer's "deadly signal"), and cargo-fuzz's sancov flags, which are
  stable rustc options (`-Cpasses=sancov-module` + `-Cllvm-args=
  -sanitizer-coverage-*`): the clang runtime reads them, and the seed
  corpus's coverage went from 712 edges (C++ only) to 1,198 (qlstm).
  Seeds: a copy of tinymind's corpus (`target/fuzz-diff/<h>/seeds`, so
  tinymind is never written); found inputs in `target/fuzz-diff/<h>/corpus`;
  every mode passes `-artifact_prefix` (replay mode once dropped a crash
  file in the repo root without it). Results: all seeds match (qlstm 488,
  qgru 387, qfft1d 552 runs); 300 s each, clean: qlstm 6.68M execs, qgru
  7.14M, ~22k exec/s, no new edges, no UBSan report, no panic. Plants that
  the corpus replay (`tests/fuzz_replay.rs`) passes but the fuzzer found
  from the seeds alone, both within ~1 s of fuzzing (15 s with the build):
  GRU `r*h` saturated to -127 instead of -128 (qgru, ~2,600 execs); LSTM
  tanh-of-cell index capped at 126 instead of 127 (qlstm, ~36k execs).
  Each crash input reproduced with `fuzz-diff.sh <h> <file>` and passed once
  the plant was removed. A planted `debug_assert!` in the GRU fails the
  seed replay as a Rust panic. CI: `.github/workflows/fuzz-diff.yml`, not a
  required check: 60 s on PRs touching `src/int8*`, the fuzzer or
  `TINYMIND_REF`; corpus kept in actions/cache like tinymind's; crash
  inputs uploaded. A confirmed difference becomes a regression input: fix
  it, then add the input to the corpus replay with its digest from the C++
  build.
  **Throughput and 32-bit** (2026-12-15, Dan: "attack the firmware as much
  as possible within a reasonable time"). `FUZZ_JOBS` (default `nproc`)
  runs libFuzzer `-fork=N`: qlstm 4 processes 4.13M execs in 60 s here
  (single process ~22k/s, so ~3.1x); the planted GRU `r*h` -127 was found
  in 1 s in fork mode, exit 77, crash file written. Schedule: qlstm, qgru,
  qfft1d every night, 1800 s Mon-Sat, 10800 s Sundays (`LONG_RUN_CRON`;
  `github.event.schedule` picks the length). `--replay` now runs the
  grown corpus too, and `FUZZ_ARCH=i686` builds both halves for 32-bit x86
  (Rust target i686-unknown-linux-gnu, clang `-m32`; needs g++-multilib,
  not installed on Dan's machine, so checked in CI only): CI replays the
  whole corpus through it after fuzzing. Firmware's usize/size_t is 32-bit.
  The library's only target cfg is `target_has_atomic = "32"`, picking
  ARMv6-M code shapes (fft SKIP_SATURATION, int16x8 SPLIT_MULTIPLY and
  BLOCKS_2X2, anomaly SQUARE_IN_32_BITS and TWO_ROWS) that an x86 host never
  took: `--cfg tinymind_armv6m_paths` (check-cfg in Cargo.toml, comment in
  lib.rs; a test switch, not a feature) selects them anywhere, and
  `FUZZ_SHAPES=armv6m` builds with it (own cargo dir `cargo_armv6m`, so the
  variants do not rebuild each other). CI replays the corpus twice on
  i686: default shapes (M4/M7) and armv6m (M0+). Plant: `fits_i16` with
  `>> 16` (M0+-only path) passes the default qfft1d seed replay and fails
  the armv6m one (exit 77). In CI (dispatch run 49542059374, a temporary
  commit since dropped): GRU `r*h + 1` only when `usize::BITS == 32`
  passed 64-bit fuzzing and failed the qgru 32-bit replay. PR #204.
  **Own harnesses** (2026-12-15, phase 2): `ci/fuzz-diff/harness/
  fuzz_<h>.cpp` (ours, tinymind harness style, `fuzz_check.hpp` emit;
  Allman) + Rust half `ci/fuzz-diff/src/<h>.rs` (uses `fuzz_harness::Digest`,
  now pub(crate)); seeds `ci/fuzz-diff/corpus/<h>/` from
  `ci/fuzz-diff/make_seeds.py` (rerun it to rewrite them). Script picks
  harness and seed dirs per name. First: `weight_blob` (`cpp/
  qweightblob.hpp`): flag byte repairs magic/version/size/hash and either
  CRC (each side with its own crc32) so inputs reach the decoders; up to 16
  decoder ops (i32s, i16s, i32 in bounds, i8, f32, requantizers, crc32
  update) inside the payload only (C++ decoders do not check bounds). Rust
  half then, outside the digest, calls every decoder at 4 offsets per op
  (incl. past the end and `usize::MAX - offset`) and on blob prefixes, and
  asserts the documented behaviour (false/None past the end, LE values
  inside, prefix shorter than header+payload -> TooSmall, bytes after the
  payload ignored). Seeds: the digits example's two blobs (ok, other
  layout, other size, short, payload bit flipped with/without CRC repair)
  + small repaired/unrepaired, header only, empty (16). First fuzz run
  stopped on my own oracle: `read_requantizer` accepts a last requantizer
  whose 12th (padding) byte is past the end; both libraries read only 11
  bytes, so the harness now expects `12n - 1`. Then 120 s on 8 processes:
  14.4M execs, cov 1313, clean. Plants: payload CRC unchecked and a CRC
  table entry fail the seed replay (digest); requantizer shift `-31..=30`
  and `read_i8` accepting 128 found by fuzzing (~22 s incl. build, by the
  Rust-side assertions); `read_f32` past the end = 1 (Rust only) fails the
  seed replay. Nightly matrix + `weight_blob`.
  **Layers** (2026-12-15, phase 3): `fuzz_layers.cpp` + `layers.rs`, one
  harness, a table of 86 configurations picked by byte 0 (C++ `kConfigs`,
  Rust `LAYERS`, same order; both emit the table size and the index first,
  so drift fails every input): QConv2D/PerChannel x10 shapes, depthwise x9
  (two one-output), pointwise/PerChannel x6 (pairs, odd filter, one pixel
  C=16 and C=32), QDense/QDensePerChannel x4 (C++ per-channel = 1x1
  `QPointwiseConv2DPerChannel`), QConv2DGeneral x9 and QConvTranspose2D x7
  (conv_general sweep's shapes), max/avg pools x9 (5 padded), global x3.
  Requantizer 9 bytes: multiplier (bit 7 of the shift byte: raw i32, else
  2^30 | m >> 2), shift (b & 0x7F) % 63 - 31, range kind (full = the fast
  form, ReLU, raw lo/hi). Biases: any since tinymind
  #432 (2026-12-25); before, clamped to +-(2^31 - 2^24): sums stayed
  < 2^23, folds < 2^22, so accumulators get near the rails without
  overflowing. First draft used `bias >> 2` (|acc| < 2^29): the planted
  FastRequantizer zp-term limit 2^30 (could carry out of the nudge's high
  word) then survived 60 s; with the clamp it is found at once. Rust half
  then reruns the layer on the same bytes in `Mode::Wide` (raw multiplier,
  shift -128..=127 plus i32::MIN/MAX, raw biases), outside the digest: a
  panic is the only failure. Seeds: one per configuration from
  make_seeds.py (16 calibration-like requantizers then random bytes, 1600
  B; `LAYER_CONFIGS` there must equal the table size). Results: all 86
  seeds match first run; 120 s on 16 processes 9.36M execs, cov 13,632,
  clean (no UBSan). Plants (each from the seeds, 8 processes, 60 s budget, found within
  ~4k-44k execs): folded bias plain `-` (wide mode only, panic; conv and
  conv_general sweeps pass), FastRequantizer zp limit 2^30 (both sweeps
  pass), pool `rounded_divide` half = (d - 1) / 2 and transposed source row
  `i + 1 < size` (conv_general sweep fails too). Nightly matrix + `layers`.
  **Front ends and post-processing** (2026-12-15, phase 4): two harnesses,
  same table pattern (C++ `kConfigs`, Rust `CONFIGS`; byte 0 picks one;
  count + index emitted first). Shared Rust `Reader`/`Mode` now in
  `ci/fuzz-diff/src/reader.rs` (layers uses it too). `frontends` (16):
  `QMicroFrontend` <4,4,1> .. <480,512,40> x7 (whole config fuzzed:
  window, shift, twiddles, energy range, filter-bank runs, weights,
  noise reduction, 125-entry PCAN table, SNR shift, log bits/scale, int8
  mapping; 1-4 frames, each reset?/process()/processLog(), noise emitted),
  `QLogMelSpectrogram`+`QMfcc` N 4..512 x8 (bands, weights, pre-emphasis,
  floor, DCT; 1-4 frames), and a scalar op list (sqrt32/64, log32, PCAN
  gain/shrink). C++ contract enforced by decoding: shifts < width,
  twiddles != -32768 (kissfft `cmul` m.i overflows int32 at four
  -32768s), runs and bands inside their tables, log32 x >= 1 (x = 0 reads
  past `logTable`), int8 mapping |mul| <= 2^15, add/offset `>> 3`, div 0
  -> 1. Wide (Rust only): 9 table lengths and a channel count read first,
  shifts raw (0xFF = u32::MAX, 0xFE = 2^31), raw ranges/bands/mapping,
  -32768 twiddles. Seeds (31): per config loud and quiet signals through
  builder-like tables (Hann, real twiddles, triangular banks, TFLM NR
  defaults, micro_speech mapping, orthonormal DCT) + scalars. Clean: 120 s,
  16 processes, 1.74M execs, cov 4,943. Plants (8 processes, from seeds,
  all found in 10-30 s incl. build): auto-scale -32768 quirk dropped
  (sweep fails too), int8 mapping saturating instead of wrapping out of
  int8 low/high (sweeps pass), sqrt32 0xFFFE edge (sweep fails), mel cap
  32766 (sweep fails), mel `real[start..]` unchecked (Wide panic; sweeps
  pass). `postprocess` (21): `QDetectionPostProcess` x8 (fast and regular,
  DPC 2..100, stride 4..6; tables linear/growing/raw doubles + raw patches,
  anchors int16/1024 + raw float patches, raw-bit score scale and IoU by
  flag; emits boxes, classes, scores, count and
  `qDetectionBoxesAlwaysValid`; NaN emitted canonical), `QFomoDecoder` x7
  (1x1 .. 32x32), `QTemporalUncertainty` x5 (i8/i16, F 0..8; reset,
  features, confidence, update() per frame flag; margin/max-prob each
  frame), and a gates op list (histograms <16,u8> <256,u16>, quantile,
  gate, log2, sigmoid, entropy). Contract: zero points int16; tracker
  features and the feature zero point within L = isqrt((2^31-1)/F) (the
  stored history starts at 0, so zp must be within L of 0 too): the C++
  `qCosineDriftQ16` hang (int8.md; still unfixed at v26.2) was found by the
  first fuzz run in seconds (11 timeout inputs, all <3,2,i16>), first with
  features clamped only, then again via the zero-filled history. Wide: zero
  points and score threshold any i32, unclamped features, margin/max-prob
  of any prefix (empty too). **Real Rust bug found** (Wide, 7 s):
  `dequantize_score` plain `-` with zp near the rails panicked with overflow
  checks; now `wrapping_sub` + unit test (fails on the old line). Clean
  after: 120 s, 3.76M execs, cov 15,442. Plants (all found, 10-70 s; the
  sweeps fail all five too): fast-form best class `>=`, FOMO centroid
  without `+ w/2`, FOMO tie order `<=`, sigmoid `> 32 << 10` (needs z =
  +-32768 exactly), margin `logits[0]` on an empty slice (Wide panic).
  Plant-runner trap: it restores the planted file with `git checkout`, so
  an uncommitted fix in that file is lost (happened with detection.rs;
  commit before planting). Script: `-timeout=25` everywhere and
  `-ignore_timeouts=0` in fork mode (fork mode ignores timeouts by default
  and libFuzzer's limit is 1200 s: the first hang sat "wrapping up" for
  10 min); a both-sides plant (`featureLimit` 65535) fails the run with a
  timeout file, rc 70, after 71 s. `-ffp-contract=off` always and, for
  FUZZ_ARCH=i686, `-msse2 -mfpmath=sse` (clang -m32 defaults to x87, whose
  80-bit intermediates would break the float digests; Rust's i686 target is
  SSE2). gdb cannot attach here (yama ptrace_scope); get a hang's stack by
  `kill -SEGV` on the process (ASan prints it). Nightly matrix + both.
  **Phase 5: training and the rest** (2026-12-16): four harnesses, built in
  parallel by forks in worktrees (FUZZ_JOBS=4 each, TINYMIND_DIR set
  explicitly: the script's default ../tinymind is wrong inside
  .claude/worktrees) and cherry-picked together (the shared lines in
  lib.rs, fuzz-diff.sh and make_seeds.py `main()` conflict every time;
  make_seeds must still regenerate every corpus unchanged). No real bug in
  either library found by any of them. PR smoke-run paths widened to `src/**`.
  `train` (39 since the reconstruction error, int8 and int16, 2026-12-19; 37 at first): qtrain backward + SGD for dense, pointwise, conv, depthwise
  (f32, f64, Q16.16, Q12.20 round-up, Q8.8), max/avg pool backward (full
  window via QGlobalAvgPool2D), masks (none, per channel, per tensor,
  bounds; channel lists with out-of-range entries); TTA calibrator +
  adapter on per-channel conv/depthwise/pointwise at steps 1-4; anomaly
  k-means, trainer op lists, diag and full Gaussian scores, both builders.
  Contract: float deltas int16/1024, scales (u16+1)/65536, inverses
  (u16+1)/16, rates int16/4096 (finite, so no NaN reaches
  `QTrainValue<float>::round`'s int32 cast); any TTA bias (since tinymind #433,
  2026-12-25; before, +-2^25), targets and momentum bounded; Gaussian offsets +-2^30, shift % 65. Wide: raw float
  bits, mask outputs cut short, raw multipliers/shifts, raw TTA targets and
  momentum. 61 seeds; clean 2.37M execs, cov 11,345. Plants 9/9 (TTA
  `frame_mean - mean` Wide panic missed by tta_sweep; Q8.8 `round_product`
  half - 1 missed by qtrain_sweep, caught by a unit test). Not covered:
  per-tensor TTA layers (the C++ TTA is per channel only).
  `ops` (100): QAdd/QAddBroadcast/QSub/QSubBroadcast<REV>, QMul(+Broadcast),
  PReLU, QMinMaxBroadcast, QReduceMax, QArgMax, QConcat(+Slice,
  +SliceRequantized), QPad2D (+channels), QSlice, QTranspose, nearest and
  bilinear resize, QBatchMatMul (all adj, broadcast), int4 dense/conv
  (every packed path)/depthwise + pack/unpack, palettized dense/conv/
  depthwise (bits 1-7, above the decode limit) + pack/index. Flags byte:
  bias on, output form (separate, in place over a, over b). Contract: any
  bias (since tinymind #432; before +-(2^31-1-65536 taps)); add
  left shift % 23 and rescaled sum < 2^30;
  nearest tables mod extent; palette indices < stride. Wide: raw
  multipliers/shifts/biases, raw resize tables, palette stride from u16,
  per-channel flag flipped, value table cut short. 100 seeds; clean 2.08M
  execs, cov 14,018. Plants 6/6; sweeps miss three (PReLU `x > 0`, nearest
  resize unchecked row index, `Palette::weight` unchecked).
  `int16x8` (80): Requantizer and Requantizer32 lists, dense (+per channel),
  conv (6 shapes x plain/per channel, 255/256/324 taps), depthwise, int16
  max/avg/global pools, int32-accumulator layers, QAdd (all three forms on
  the Rust side, C++ `forward`), apply_lut, sigmoid/tanh_int16 (any
  multiplier and shift since tinymind #444, 2026-12-27), int16
  softmax (both tables), int8 QSoftmax (first fuzz coverage), QLstmSequence
  (forward::<3> then step()), QSvdf (i8 and i16 state). Contract: int32
  layers take any input, zero point and bias, and the SVDF any state zero
  point, since tinymind #430 (2026-12-25; before, narrowed so that no sum
  overflowed); SVDF: any time weights, biases and output shift since
  tinymind #404 (2026-12-23; the zero point added before the clamp fails it
  within 50 s); LSTM: any bias and output shift since tinymind #433 (before,
  +-2^30 and 0..31);
  both softmax layers: any multiplier, shift and radius since tinymind #442
  (2026-12-27). 160 seeds; clean 3.72M execs, cov 12,487.
  Plants 7/7; tests miss two (int64 requantizer multiplier threshold
  0x7FFE_0000; SVDF `state_zero_point + v` Wide panic).
  `heads` (34): QDecisionTree x3, QGBDT x4 (balanced and cyclic tables;
  children/features/classes taken modulo; GBDT leaves +-(2^31-1)/(T+1)),
  DenseHead x9 (Q16, Q8, f32, f64; SCE and SE), PrototypeHead x6 (both
  distances), StepDecay + EarlyStopping (Q16, Q8), EarlyStopping on floats
  (NaN included), ScheduledSampling (glibc `rand`, next draw emitted to
  prove equal draw counts), and NeuralNetwork training with L2 decay and a
  step-decay schedule (SGD, ReLU, Adam, RMSprop; initial weights read from
  the input through both init policies). The harness `#define`s the LUT
  macros and includes lookupTables.cpp itself. Wide: raw tree tables,
  walk_tree on prefixes, `is_valid` against a spelled-out check (the C++
  check is compile-time only), prototype classes raw. 63 seeds; clean
  9.84M execs, cov 10,523. Plants 9/9; tests miss one (ScheduledSampling
  unchecked `* 1000`, Wide panic). Skipped: float weight decay/schedules
  (fixed point only in the C++), AdamFloat/RmsPropFloat, gradient clipping.
- **Not done yet:** a coverage report. The sweeps on Cortex-M were first meant
  as the prerequisite for an opt-in `unsafe` DSP feature; Dan ruled `unsafe`
  out in any form (2026-11-11, CLAUDE.md), so they guard Arm code generation
  of safe code instead (target-cpu, opt-level, LLVM changes).
- **qlayernorm fuzz harness** (2026-12-18, with the transformer blocks,
  tinymind at `b082c67`). `fuzz/fuzz_qlayernorm.cpp` emits only the
  `QLayerNorm1D` output (its later accuracy and shift-invariance checks
  read more bytes that never reach the digest), so it joined the corpus
  replay (`layer_norm_input` in `tests/fuzz_harness/mod.rs`; 186 inputs,
  137 distinct digests, floor 150/100; +2 comparisons, 346 -> 350 with the
  transformer sweep) and `scripts/fuzz-diff.sh qlayernorm` (nightly matrix
  too). Matched on the first run. 120 s fuzzing, 8 jobs, ~59M execs:
  clean. Plants: variance truncating fails 5 of 186 replay inputs and the
  fuzzer within seconds; `weighted` wrapping instead of saturating passes
  both (the harness's gamma is at most 4.0 and inputs are int8, so the
  product never leaves i32: equivalent there), caught by the sweep's
  outlier rows.
- **qattention_softmax and qmha fuzz harnesses** (2026-12-18, with the
  attention layers, tinymind at `b082c67`). Both emit only the layer output
  (`fuzz_qattention_softmax.cpp`'s later checks read nothing that reaches
  the digest), so both joined the corpus replay (`attention_softmax_input`,
  `mha_input` in `tests/fuzz_harness/mod.rs`; 215 inputs / 63 distinct
  digests, floor 200/55; 253 / 94, floor 240/85; +4 comparisons, 350 ->
  356 with the attention sweep) and `scripts/fuzz-diff.sh` (nightly matrix
  too). Decoded as the C++: biases `int32_t(b / (s_in s_w))` truncating,
  the score requantizer from `quantizeMultiplier` of `s_q s_k / sqrt(P) /
  s_score`, MHA heads drawn one after the other (`MhaHead` holds a head's
  decoded parameters until the borrowed arrays are complete). Matched on
  the first run. 90 s each, 8 jobs, ~14M execs: clean. Plants: MHA heads
  reversed fails 118 of 253 replay inputs; softmax not rounded fails only
  1 of 215 replay inputs, and the fuzzer finds it within a minute.

