# Roadmap and history

Moved out of CLAUDE.md (2026-11-11). Not loaded automatically: read it when choosing
what to port next, and update it when a step is done.

## Next steps

- **After v29.5 (2027-01-01; `0bbbb75`):** #489, the heartbeat example
  `tflite_ecg_int8`, ported with its board benchmark (importers.md, bench.md). The commits
  before it are docs only. Open: on the F411 its first convolution and first depthwise layer are
  slower than the C++'s (bench.md "Heartbeat classifier").
- **v29.5 (2026-12-31; `c429bd2`):** #478 (actions and new states of an experience), #479
  (ranges and rates that describe nothing) and #480 (a NaN with an empty integer range)
  ported, then #481 (2026-12-31, `6ea6bb5`, untagged: a lower limit on a feature's variance in
  the k-means trainer). Then #482 (`57110c9`), one rounding as an option, ported (int8.md "One rounding or two"); its importer half, #483 (`8ebfa38`), too. #484 (`7545cd7`) only renames there. All in v29.6 (`4d68a12`), the pin; nothing to port.
- **After v29.4 (2026-12-30; `3c7bf92`):** #474 (pools refuse a map without rows or
  columns) ported; #472 (the error bound in `qLog2Q16`'s comment) was already right
  here since #330. The pool check refuses code that compiled, so the next release is
  a minor one.
- **After v29.3 (2026-12-29; `f938cfb`):** #467 (NaNs and falling tables that
  host-side checks let pass), ported (int8.md "Host-side checks and NaN").
  `build_diag_gaussian_anomaly` returns an `Option`, so the next release is a
  minor bump.
- **After v29.2 (2026-12-29; `e57aa5c`):** #458 (class limits), #460 (no `ONE`
  in Q1.15 and Q1.31) and #461 (exact float rounding), ported (core.md,
  importers.md "Rounding"). `ONE` can break a build, so the next release is a
  minor bump. #462 (`a7fe419`), the same rounding in the tree importer, and #464
  (mel filter tables past 65,535 bins, a one-sample Hann window), ported
  after it.
- **After v28.0 (2026-12-22):** tinymind #399 (`86708c4`), average pools past
  32 bits, ported (int8.md "Average pools past 32 bits"), and Kani harnesses
  for `tta::div_round` and `wide_mean`; #400 (`992785e`), docs only: which
  TFLM build we equal (importers.md, "Pin `tflite-micro`"); #401 and #405
  (`f956a2b`), the importers' wide mean, pool weight and weighted-sum check
  (importers.md, "Sums past 32 bits"); #402 (fixed-point pools, ternary layer,
  batch statistics) not needed: none of that is ported; #403 (`98064fd`), the
  linear attention's running sum (int8.md). Released as 0.4.9.
- **0.4.10 plan (Dan, 2026-12-23), in this order:** tinymind #404 (SVDF output
  clamp), the PyTorch importer's `i32` sum check, `elman_vowels` with
  `InferenceElman` (recurrent.md), the F411RE starter firmware
  (`starter/nucleo-f411re`, CLAUDE.md). Left until asked: int8 mixture of
  experts, CfC, recurrent networks with two or more hidden layers;
  `predictive_maintenance` needs its dataset, which is not in the C++ repo.
- **v28.1 (2026-12-23; `c85771b`):** #404, the SVDF's output clamp and the
  importers' warning about its time sum, ported (int8.md "#404",
  importers.md). After it, #410 (`54d9ed8`), the importers' refusal of a bias
  past int32, which we reported (#409), ported (importers.md).
- **After v28.2 (2026-12-23; `3874475`, versions and docs only):** #412
  (`b75df3a`), ELU through the importers, ported (importers.md "ELU"); #413
  (`d19555c`), the EEGNet example, ported (importers.md "Example
  `tflite_eegnet_int8`") without its framework benchmark (`SUITE=eeg`).
- **After v28.3 (2026-12-24; `70a6aa5`):** #414, the EEGNet example's
  cross-validation results, a CSV file only; #416 (`5d95bf2`), the head's
  softmax with logits too far apart, ported (core.md), for 0.4.12. Its ANFIS
  fix is not needed: ANFIS is not ported. 0.4.12 also limits the softmax's
  classes at compile time (#253; C++: #418). #417 (`0f63d70`), faster 1D
  depthwise filters with bit-identical results, not looked at yet for speed
  here; its SMLAD kernel cannot be ported. #419 (`39ec6c9`) fixes
  `SoftmaxActivationPolicy`, not ported. **v28.4 = `d556a79`** (#416-#420):
  nothing left to port, 434/434 identical. Checked by hand too, not committed:
  ten 1D depthwise shapes (43, 20, 17, 16, 11, 10, 4 and 3 taps) through
  `conv_sweep`, the same in the C++ before and after #417 and in Rust; if that speed-up is
  tried here, add such shapes to the sweep.
  After it, #421 (`773cec2`, PrototypeHead for far values), #422 (`50bd0f6`,
  mean squared error) and #424 (`9e66f44`, output errors) are ported
  2026-12-25 (core.md).
- **v28.0 plan (2026-12-19; tinymind v28.0 = `e341404`, #396-#397 since
  d122c96).** Dan approved two PRs, merged when green (released as
  0.4.8):
  1. `QReconstructionError`, its builder and the importers'
     `reconstruction=`, pin (done: int8.md "Reconstruction error",
     importers.md "Reconstruction error");
  2. `examples/tflite_autoencoder_digits_int8` and the tier1
     `IMG=autoencoder` bench (done: importers.md "Example
     `tflite_autoencoder_digits_int8`", bench.md 2026-12-19), which led to
     four-row dense layers (int8.md "Four rows at a time"). Left out: the
     C++ example's host timing mode and the Keras training script.
- **v27.0 plan (2026-12-19; tinymind v27.0 = `d122c96`, #392-#394 since
  b082c67).** Dan approved three PRs, one after another, merged when green
  (released as 0.4.7):
  1. `qfeatures.hpp`: `QTimeStats`, `QBandEnergies`, band builders, pin and
     features golden (done: int8.md "features.rs");
  2. `apps/features/tinymind_features.py` with Rust table output (done:
     `tools/features`, importers.md);
  3. `examples/vibration_faults` and the tier1 `IMG=faults` bench (done:
     int8.md, bench.md).

- **ROI slice (2026-12-17, after 0.4.4).** Dan approved three items, one
  PR each without per-step asks (release needs his go-ahead; all additive,
  so 0.4.5):
  1. `QTreeCompactEval` packed trees (done, #214: trees.md "QCompactTree",
     bench `trees-compact`);
  2. `qssm.hpp` + `examples/state_space_int8` (done: int8.md "ssm");
  3. saturating Q-format arithmetic (C++ `MinMaxSaturatePolicy`) as a
     `Saturating<Q>` wrapper, saturation only (done: core.md "Saturating").
  Released in 0.4.5.
- **Recurrent, transformer and bridge slice (2026-12-18, after 0.4.5).** Dan
  approved all three ranked items ("let's do 1,2 and 3"), one PR each,
  merged when green (release needs his go-ahead):
  1a. `ElmanNetwork` + `elman_temporal_xor` (done: recurrent.md "ElmanNetwork");
  1b. trainable GRU + `gru_xor` (done: recurrent.md "GruNetwork");
  1c. `lstm_sinusoid` + `lstm_sinusoid_float` (done: recurrent.md "LSTM sinusoid");
  2a. layer norm, embedding, positional encoding (done: int8.md
  "transformer building blocks"); 2b. attention (plain,
  softmax, causal, multi-head, KV cache) (done: int8.md "self-attention"); 2c. cross-attention (done: int8.md "cross-attention"); 2d. the
  transformer_encoder, encoder_stack, seq2seq and tiny_generate examples
  (done: int8.md "The six transformer examples");
  3. `qbatchnorm.hpp` and `qbridge.hpp` + `mixed_precision_mlp_int8_qformat`
  (done: int8.md "batch norm and the Q-format bridges"; fp16 bridges and
  `mixed_precision_kws` left out: no f16 on stable Rust).
- **v25.0 plan (2026-12-10; tinymind v25.0 = `8b13400`, #366-#373).** Dan
  approved the order A -> C -> B -> D, one PR each without per-step asks
  (release needs his go-ahead):
  A. LUT-compressed TFLite models (#366) (done, #181; verbatim ranges
     re-spliced, TINYMIND_REF 8b13400);
  C. FOMO (#372 `qfomo.hpp`, the importers' per-cell softmax and `fomo=`,
     #373 tflite_fomo_digits_int8) (done: int8.md and importers.md "FOMO");
  B. micro_speech front end and example (#370/#371) (done: int8.md
     "microfrontend", importers.md "Audio front end importer");
  D. uncertainty (#367-#369) (done: int8.md "uncertainty", importers.md
     "Uncertainty"). Next: release 0.4.1 or 0.5.0 on Dan's go-ahead (all
     four steps additive, so 0.4.1 unless something else lands).
  The tinymind checkout was seen on a feature branch (f97667b, full-covariance
  anomaly, 2026-12-10): unreleased C++ work, not ported; compare runs used
  an export of 8b13400.
- **v24.0 plan (2026-12-05; tinymind v24.0 = `ac3e306`, #346-#362 since
  f581b97).** Dan approved steps 1-6 without per-step asks (releases still
  need his go-ahead). One PR each, additive:
  1. re-sync the verbatim ranges + TINYMIND_REF, #361, QLstmSequence / QSvdf
     / QSlice and their TFLite import (#349-#351) (done, see int8.md and
     importers.md "v24.0 sync");
  2. QSub (qadd.hpp), qminmax, qprelu, PAD import (#346) (done, #169);
  3. qresize, qlayout transpose/split, qbatchmatmul (#347, #348) (done, #170);
  4. ONNX importer ops (#352-#354) (done, #171);
  5. test-time adaptation (qtta.hpp, #355-#358): library (#172) and the
     importers' `adapt=` + the digits `--drift` study (#174) and #357's board
     timings (bench `tta`, bench.md 2026-12-06) done. Follow-up: the
     observing pass costs 2.1x (M4F) / 1.4x (M0+) the C++'s;
  6. in-place codegen (qoverlap.hpp, qbanded.hpp, #359/#360) (done: codegen
     only, overlapped layers as bands of rows; importers.md "Overlapped
     layers"); tinymind #364's one-row fix ported (OVERLAP_REFUSED gone).
     Board timings done (bench.md 2026-12-06: ResNet-8 -24% RAM for +3.8%
     cycles; `overlap="all"` +30% on the wake word model, not tuned).
  Skipped: #362 (RVV intrinsics).
- **v23.0 plan (2026-12-02; tinymind v22.0 + v23.0 = `aeb687c`, #329-#340
  since 63aa6bb).** Dan: "import all relevant features for the next release",
  merge each phase's PR when green. One PR per phase, additive:
  A. re-sync the verbatim ranges, TINYMIND_REF, refusals (done, see importers.md);
  B. int16 TFLM activations (`qSigmoidInt16`/`qTanhInt16`, table) and the
     Micro softmax tables (`QSoftmaxInt16MicroTables`), with host builders
     behind `std`; sweep from a C++ program over the upstream golden inputs,
     exhaustive over int16 for the activations;
  C. GELU through both importers (back end only: the record's int8 table);
  D. native 16x8 TFLite import (i32-accumulator 16x8 dense/conv, int16 avg
     and global pools, the back end, tflite_build 16x8 fixtures);
  E. `QDetectionPostProcess` (qdetection.hpp; f64/f32 basic arithmetic in
     core; Scratch with an extra const for the accumulator size) + sweep;
  F. qtrain.hpp backward passes and sparse SGD (needs `QValue * int`, a
     round-half-up multiply, a sealed train-value trait) + Kani. Dan chose
     (2026-12-02) option (a): a new type `QValueRoundUp` beside `QValue`
     (not a policy parameter on `QValue`, not floats only), a sealed
     `TrainValue`; done, see int8.md "On-device training";
  G. `trainable=` back end (backward(), copy the training planner verbatim;
     done, see importers.md "Trainable models");
  H. `int8_on_device_training` example (MT19937, generated models; done,
     see importers.md);
  I. TFLite SSD import (after E; done, see importers.md); J. bench detect and
     train groups (done, see bench.md). Follow-ups from J: the generated arena
     forward's M0+ stack (~4 KB; only the bias training image fits the L031),
     and F411 detection's soft-f64 cost (compiler_builtins 2x libgcc;
     2026-12-03: half the gap was `decoded` not inlined, fixed; the rest
     closes with libgcc's objects linked by the application, see bench.md).
  Not ported: `buildQGeluLUT` (erf: not in core/std at MSRV; the importers
  compute the table in Python), qformat constexpr (C++ only), the
  arena-overlaid detection scratch (needs unsafe; pass the scratch apart).
- **v21.0 plan (2026-11-30; tinymind v21.0 = `63aa6bb`, #319-#328 since
  dd53070).** Dan agreed the order and blob design option (d). Read of the
  diffs: nothing ported changes output (162/162 identical before any work).
  Phases: (1) **sync + layers** (this PR, branch `port-v21-layers`):
  TINYMIND_REF -> v21.0, verbatim ranges re-copied, compare-with-cpp fixes
  (gen_tables blob arg, C++ digits blob path, TEMPORARY filter of the
  palette/blob lines), `QConv2DGeneral`, `QConvTranspose2D`, padded pools,
  `QAddBroadcast`, `QMulBroadcast`, `QConcatSlice[Requantized]`, QMul in-place;
  CI needs the bump because the new sweeps include v21.0-only headers.
  Merged as #146 (2bf182f). (2) `qpalette.hpp` (#319): `QDensePalettized`, `QConv2DPalettized`,
  depthwise; packed size as a const param like int4; stack decode buffer;
  codegen `palette_bits` (k-means verbatim); drop the palette filter rules.
  Done on branch `port-v21-palette` (169 checks, 135 harnesses).
  (3) importers: Rust back end for the new records (drop
  `_check_rust_back_end_covers` rules as they are covered), hard-swish table
  (TFLM int16 kernel port is in the C++ importer), SPACE_TO_BATCH fold.
  Done on branch `port-v21-importers` (ONNX fixtures + tests/onnx_layers;
  the TFLite front end's hard-swish and SPACE_TO_BATCH records use the same
  back end, exercised end to end by phase 4's MobileNetV3); padding for
  `int16x8::QMaxPool2D` (missed in phase 1: the C++ 16x8 generator emits it)
  added with a 16x8 fixture (183 checks, 136 harnesses).
  (4) `tflite_mobilenet_v3_int8` example + tier1 `HASH_MNV3` on the F411, palette
  workloads on both boards. Done on branch `port-v21-mnv3` (189 checks; the
  palette decoder tuned, TFLite palette options, WEIGHT_BYTES counting
  constant operands; see importers.md, bench.md, int8.md). (5) weight blobs, option (d) (done on branch `port-v21-blobs`; see importers.md, int8.md, bench.md): binder over
  `&[i8]` (user's `unsafe` makes the flash slice; a safe `const fn` u8 -> i8
  array converter for `include_bytes!`), int8 borrowed in place via
  `as_chunks` (Rust 1.88, as the arena modules), int32/requantizers decoded
  into a RAM params struct, same wire format (CRC-32, layout hash) as the
  C++ so its Python writer works; generated `bind_weights(blob) ->
  Result<Model<'a>, WeightBlobStatus>`; drop the blob filter rules.
  (6) #326's zero-point fold for one-output depthwise in `step()` (its SMLA
  path is not portable); measure on the MLPerf SWW step. Done on branch `port-v21-dwfold`
  (step 285,102 -> 274,092; int8.md, bench.md). Nothing for #327
  (host TFLM bench), #328 (packaging). All additive: 0.3.11.

- **v20.0 plan (2026-11-28; tinymind v20.0 = `dd53070`, #314-#318 since
  af9b655).** Dan's go-ahead to do all three steps. (1) Sync: verbatim
  importer ranges, TINYMIND_REF, C++ figures from v20.0 results (PR #142).
  (2) TFLite importer #314 + `tflite_digits_int8` (done on branch
  `port-tflite-importer`; see importers.md). (3) Streaming #315: generated
  `step(frame, &mut State, &mut Arena)` (plan_stream verbatim, already in
  the codegen range), a no-op-by-default hook trait, `forward_layer(i)`, the
  `tflite_streaming_int8` example, maybe the MLPerf streaming wake word on the
  F411. Not portable: #317's SMLAD kernel (no `unsafe`); its single-output
  depthwise path is plain C++, worth measuring with step(). Nothing for #316
  (packaging), #318 (header include). Release: additions only -> 0.3.10.

- **v19.0 sync plan (2026-11-25; tinymind v19.0 = `cf3e9ef`, 14 commits
  #295-#312 since 65c6160).** Read of the diffs: nothing already ported changes
  output. `qaffine`/`qconv2d`/`qpointwiseconv2d`/`qdepthwiseconv2d`/`qadd`
  changes are 16x8/int4 generality: `FastRequantizer::init` now refuses a
  non-int32 accumulator, `initWindow` ignores its extra args for int32, the
  depthwise `DepthwiseWindow` is the identity unless int16 x int8 x int64;
  release says int8 workloads unchanged to the cycle. `qactivations`,
  `qsoftmax_fixedpoint` additions only; the ONNX parser's verbatim range
  unchanged; PyTorch importer `Conv2D` gains defaulted fields +
  `generate_model`; tree importer adds IsolationForest. SMLAD/SMLAL perf
  commits (#303-#306) not portable (no `unsafe`); their safe shapes (int32
  depthwise window, one-multiply requantizer when the accumulator fits int32)
  apply once 16x8 exists. Phases (Dan agreed, 2026-11-25):
  0. **Done 2026-11-25:** compare-with-cpp at `cf3e9ef` 111/111 identical,
     regenerated importer modules unchanged; `TINYMIND_REF` -> `cf3e9ef`. New
     files go into `PORTED` as they are ported.
  1. **Done 2026-11-25** (qmel + qanomaly + both examples, #130: 122
     comparisons, 116 Kani harnesses, notes in `.claude/rules/int8.md`;
     IsolationForest in the tree importer, #131). Not done yet: device sweeps for mel/anomaly
     under QEMU (bench `sweeps`), board timings (phase 5).
     Sensor front end + anomaly (all additive, possible 0.3.9): libstdc++
     `normal_distribution` (Marsaglia polar) in `examples/common/std_random.rs`,
     checked against compiled C++; `qanomaly.hpp` (`QKMeansAnomaly`,
     `QKMeansAnomalyTrainer`, `QDiagGaussianAnomaly`, host builder under `std`)
     + `vibration_anomaly`; `qmel.hpp` (`QLogMelSpectrogram`, `QMfcc` on our
     `QRFft1D`; Hann/filterbank/DCT builders use double -> `std`) +
     `logmel_vibration`; IsolationForest export in `tools/import_trees`. Covers
     the old "flashable sensor example" item.
  2. **Done 2026-11-25 (#132).** int4 (`qint4.hpp`: `QDenseInt4`, `QConv2DInt4`, `QDepthwiseConv2DInt4`,
     pack/unpack, `quantizeInt4PerChannel`). Packed size `(N+1)/2` is a
     generic const expression: caller spells it as a const param, checked at
     compile time; the conv unpack scratch has the same issue.
  3. **Done 2026-11-25 (#133, additive after all: 0.3.x).** 16x8: i64 requantizer = TFLite 64-bit
     `MultiplyByQuantizedMultiplier`, `qApplyLUT16` + builders,
     `QSoftmaxInt16` (tables from `qsoftmax16_tables.hpp` by script, never by
     hand), layers over i16. **Dan's call (2026-11-25): a new `int16x8`
     module** with the C++ names inside it (`int16x8::{QDense,
     QConv2DPerChannel, QDepthwiseConv2D, QMaxPool2D, QAdd, Requantizer,
     QSoftmax, apply_lut, ...}`), arithmetic shared with int8 internally;
     additive, can ship in 0.3.x. Not generic int8 layers (inference break
     risk), not suffixed types.
  4. **Importer options done 2026-11-25** (this PR: verbatim helpers in
     `tools/import_onnx/tinymind_model_codegen.py`, `tinymind_qat.py`
     verbatim, four variants checked against tinymind's own generator).
     **Digits done 2026-11-25** against tinymind PR #313 (`416ec06`, the
     handoff: the four `.onnx` files): `onnx_digits_int8` byte-identical,
     tinymind's planner verbatim as the importer's opt-in `arena=True`
     (Dan's call 2026-11-25: arena modules need Rust 1.88, crate MSRV stays
     1.85, MSRV CI skips the digits targets), `QAdd::forward_in_place[_b]`,
     tier1 digits workloads on both boards (all hashes match; 16x8 14%/31%
     behind the C++ scalar build: tune). Set `TINYMIND_REF` to #313's merge
     commit once it lands (done: `af9b655`). Not done: PyTorch `generate_model` (our importer
     already writes the whole model).
     Original plan: ONNX codegen options `int4_dense`/`int4_conv`/
     `activation_bits=16`, `tinymind_qat.py` (verbatim), maybe the greedy
     arena plan; `onnx_digits_int8` needs the `.onnx` models, which tinymind
     does not commit (only generated headers). **Dan's call (2026-11-25):**
     hand off a tested tinymind patch committing the fp32, int8 and QAT int4
     `.onnx` files train.py writes; he lands it in a tinymind session, then
     port the example against them. PyTorch `generate_model`: check
     ReLU folding against ours.
  5. bench/: tinymind's `benchmarks/tier1_onboard` workloads on both boards,
     C++ at -O3. **Features group done 2026-11-25 (#134)**: every hash
     matches; log-mel 5-7% behind the C++, MFCC/learning ahead on the M4F.
     Digits groups (int8/int4/16x8) done 2026-11-25. Follow-ups:
     log-mel tuned 2026-11-25 (F411 43,645 vs C++ 46,878, L031 156,410 vs
     185,172); the 16x8 layers tuned 2026-11-25 (digits 16x8: F411 408,880
     vs C++ 452,807, L031 854,511 vs 853,668). int4 and 16x8 timed on the boards
     2026-11-25 (digits groups). **Device sweeps done 2026-11-25** (#136):
     mel/anomaly/int4/16x8 in `tests/sweeps/`, bench `sweeps-b` (QEMU + F411,
     all match).
- **v18.6 sync (2026-11-20, TINYMIND_REF 65c6160 = tag v18.6):** #293 `getPredictedClass` ported to all three trained networks + 4 examples (goldens: gas, digits); #288/#292 regenerated `src/lut.rs` (Q8.8 exp tail only); #291 (log/sin/cos range reduction) not applicable. Merged as #127; released in 0.3.8.
- **ONNX importer (done, 2026-11-16):** `tools/import_onnx`, Dan's pick ("#1")
  from the ROI review after v18.5: tinymind's `apps/import_onnx` parser
  verbatim plus a Rust back end with a runnable `forward`, three committed
  ORT-quantized fixtures, byte-identical with tinymind's importer + C++
  layers. Notes in `.claude/rules/importers.md`. Next in that review: the
  v18.5 sync (TINYMIND_REF a88af9f: #284/#285 change C++ speed only, outputs
  identical; docs/benchmarks.md's FFT C++ figures and its "about half" claim
  are stale: C++ v18.5 `QFFT1D<256>` -O3 F411 50,165 / L031 124,247,
  `QRFFT1D` 24,103 / 60,255 on its own harness and signal, so re-time on ours
  first), then a flashable firmware example (sensor -> `QRFft1D` features ->
  int8 classifier / `DenseHead`), then the int8 attention family. ONNX
  follow-ups (tinymind's importer first, so both stay matched): pooling /
  global average pool, depthwise (group = C), Add (residuals),
  `QLinearSoftmax`, a chain/grid check in tinymind's importer.
  **Handed off 2026-11-16** (Dan: "close the gaps with tinymind C++"): a
  tested patch to tinymind's `apps/import_onnx` for all five, in
  `~/Documents/tinymind/tinymind-rs-findings-2026-11-16/` (README + patch,
  applies to `a88af9f`, 19 tests pass, 7 plants fail them). Design:
  `check_layer_graph` + `sources` per record; depthwise -> `DepthwiseConv`
  ([C][KH][KW]); MaxPool same grid; average pools as a depthwise record with
  every weight 64 (weight 1 put the requantizer at shift 0-1, where its
  doubling multiply rounds first: 77% vs 98.6% exact); `Add` with
  `input_b_*`; `QLinearSoftmax`. **Landed** as tinymind #286 (`f63f8ae`);
  synced here 2026-11-17 (TINYMIND_REF f63f8ae, parser re-copied, Rust back
  end for depthwise / pools / Add / QLinearSoftmax with liveness-reused map
  buffers, two residual fixtures; details in `.claude/rules/importers.md`).

- **Upstream sync to `7336296` (done, 2026-11-15):** tinymind #279-#281,
  from this repo's review handoff: `int8::QRFft1D` (C++ `QRFFT1D`, #281;
  F411 23,083 / L031 55,823 cycles at N=256 vs QFft1D 41,991 / 91,430),
  air_quality's early stop (#280: 28 epochs), and the C++ importer's LSTM
  path (#279), now in `test_parity.py` (our float LSTM reference follows
  theirs). #280's q15Mul comment and narrowed bit-reversal tables need
  nothing here (no table). Not timed: C++ `QRFFT1D` on the boards.

- **optical_digits, air_quality + ScheduledSampling, LSTM import (done,
  2026-11-14):** the three highest-ROI items after the training controls
  (Dan: "1, 2, and 3 before we create the next release"). `optical_digits`
  (iris scaled up; data excluded from the crate), `air_quality` (plain 1-16-1
  LSTM; the C++ includes `teacherForcing.hpp`/`earlyStopping.hpp` but uses
  neither; its loss is flat from epoch 27) with `training::ScheduledSampling`
  checked by its own C++ program (no C++ example uses it), and the PyTorch
  importer emitting `QLstmCell` (no C++ importer counterpart: checked against
  tinymind's calibration functions + runtime). Left from that review:
  `predictive_maintenance` (needs libstdc++'s mt19937/normal/shuffle/
  uniform_int/bernoulli reimplemented for its synthetic data; low value),
  `QTreeCompactEval`, trainable GRU/Elman (`RoundUpPolicy`, an API break),
  and a GRU importer (needs a reset-after cell, tinymind first).

- **FFT speed (done, 2026-11-12):** C++ timed on both boards (a scratch
  backend in tinymind's harness; gcc's -O3 code depends on the caller, best
  found): gcc -O3 F411 ~82,900, L031 ~101,600; -Os ~85,200 / 142,482. Rust
  (twiddle by twiddle, constant stage sizes, saturation skip on ARMv6-M):
  opt 3 41,991 / 91,430, opt s 44,255 / 96,784. **Open:** a bit-reversal table (~5K of the L031's ~9.3K reversal cycles, 512 B
  at N=256). Notes in `.claude/rules/int8.md`.

- **Training controls (done, 2026-11-14):** `tinymind::training`: L2 weight
  decay (`WeightDecay`) and step-decay schedule (`Scheduled` + `StepDecay`) as
  optimizer wrappers, and `EarlyStopping` (C++ `weightDecay.hpp`,
  `learningRateSchedule.hpp`, `earlyStopping.hpp`). Chosen as the highest-ROI
  next port (2026-11-14): small, strengthens the on-device training story. It
  unblocks the early-stopping half of `air_quality` and `lstm_sinusoid`
  (both also need `teacherForcing.hpp`; `lstm_sinusoid` also `RoundUpPolicy`).
  Other candidates from that review, in order: `predictive_maintenance` and
  `optical_digits` (plain Q16.16 MLPs, API already there), the PyTorch
  importer emitting the int8 LSTM, `QTreeCompactEval`, trainable GRU/Elman.

- **Head-only fine-tuning (done, 2026-11-13):** tinymind #277 added
  `DenseHead`/`PrototypeHead` and the gas_sensor_drift adaptation; ported as
  `tinymind::head` and `examples/gas_sensor_drift.rs` (notes in
  `.claude/rules/core.md`). This was report priority 2's last item. Timed on
  both boards with the C++ alongside (2026-11-13, workload `head`): level on
  the L031, 37% behind on the F411 step. The cheaper `mul_round_nearest` plus
  a never-inlined row update (2026-11-13) took the F411 step to 9,371 (27%
  behind) and the L031 to 51,252 (2% ahead); with the M4 machine scheduler off
  the F411 step is 8,001 (8% behind), so the rest is mostly
  llvm/llvm-project#241851. The MLP (xor) clips in a pass before the update
  since 2026-11-13 (no unswitched copy); `optimizer::update_all` (anomaly)
  still has two copies (+340 B on the L031): every fix tried cost cycles or
  bytes (`.claude/rules/bench.md`).

Next steps follow `reports/Embedded Rust ML priorities.md` (local, not committed):
Dan chose to port what matters most to embedded Rust developers, not the smallest
piece. Done: int8 dense + softmax, the PyTorch importer, multiple hidden layers
(2A), linear output + gradient clipping (2B, `examples/energy_efficiency`),
Adam/RMSprop (2C), the on-device anomaly-detection demo on both boards (2D).
Priority 2 is complete, head-only fine-tuning included (2026-11-13). Trees: the runtime (`src/tree.rs`, 3A) and
the importer (`tools/import_trees`, 3B) are done; tinymind's packed
`QTreeCompactEval` form is not. Int8 conv (priority 4): the layers are done
(4A, 2026-11-08: output sizes spelled out by the caller and checked at compile
time). 4B, `examples/kws_cortex_m_int8`, is done (every tensor and the logits
report, including tinymind #255's per-layer calibration). 4C, the
framework-comparison KWS CNN on both boards, is done and tuned (13-27% fewer
cycles than the C++ scalar build). 4D, convolutions in the PyTorch importer, is
done, including BatchNorm folding (tinymind #256 ported). The TFLite translator (4E) runs the MLPerf DS-CNN with tinymind's hash on the
F411, and ResNet-8 too (`QAdd` ported, ADD in the translator), with RAM and cycles tuned (arena, 16-bit band path, ADD tables). Possible next: the same 16-bit pairing for pointwise/depthwise/dense (the DS-CNN's pointwise layers), and 2x2 register blocking that LLVM does not spill. The int8 LSTM and GRU cells (`src/int8/recurrent.rs`) are done (2026-11-10); next for them: emitting them from the PyTorch importer (`nn.LSTM`/`nn.GRU`). The inference-only
multi-layer network is done (`InferenceNetwork`, 2026-11-09). Report rank 6:
tabular Q-learning and the maze are done (2026-11-09); the DQN can be ported
now that tinymind #258 fixed `getQValue`. Rank 7 (LSTM/GRU/Elman from
`neuralnet.hpp`) waited for Dan's C++ fixes, which landed in tinymind #257
(2026-11-09, `68ddd9c`; the recurrent probe then showed every LSTM/GRU weight
changing). The LSTM and `har_activity` are ported (2026-11-09, see the layout
row); GRU and Elman are next. Found here, verified in the source and by a probe at 02bea40: (R1) `computeGateDeltas()` is never
called (dropped in 681b804), so LSTM/GRU gate weights (input, input bias,
recurrent) never change, only hidden->output trains, and the hidden->output
bias of LSTM/GRU is never trained (`NumberOfBiasNeuronsInLayer = 0`); (R2) the
forward pass writes each neuron's h_t into the recurrent layer inside the
loop, so later neurons mix h_t and h_{t-1}; (R3) the fixed-point GRU's
`ValueType(1)` is raw 1 = 2^-16; (R4) Elman's recurrent gradient uses h_t, not
the h_{t-1} fed in; (R5) LSTM `resetState` clears only the cell state.
Lower priority, from a read only: Adam `step()` 3x per recurrent train step,
`RecurrentConnectionDepth > 1` a no-op, batch bookkeeping ignores recurrent
gradients, `setWeights` copies only H of G*H input connections; #257 fixed
R1-R5 (plus the LSTM gate deltas' raw 1 and the GRU candidate's missing
reset-gate factor), and #263/#264 (2026-11-10) fixed these too: stacked
recurrent layers now train (single-layer outputs bit-identical, so porting the
multi-layer recurrent chain is now possible), `RecurrentConnectionDepth != 1`
is a static_assert, BatchSize > 1 averages per batch, setWeights copies every
weight, and the optimizer steps once per training step. Write-ups and probes for Dan:
`~/Documents/tinymind/tinymind-rs-findings-2026-11-09/`. Port against the
fixed code: `har_activity` (LSTM, default truncating Q16.16) is done; `gru_xor`,
`lstm_sinusoid` and `elman_temporal_xor` also need `RoundUpPolicy`, which is
not ported (a policy parameter on `QValue` is an API change).

### Performance without `unsafe` (2026-11-11)

**After tinymind (C++) v26.1 (2026-12-13):** its portable kernels took this
crate's blocked shapes (#386), and the C++ scalar build now takes fewer
cycles than the Rust on: the digits CNN on the F411 (int8 +15%, int4 +20%,
palette +27%, 16x8 +26%) and the H753 (level to +13%), 16x8 on the L031
(+27%: the C++ adds 16x8 products in i32 blocks of up to 256 before
widening, even on Thumb-1), ResNet-8 on the F411 (+19%), the log-mel frame
(+12% / +19%), the L031 real FFT (+14%), TTA observing (+50%) and the
training forward (+23%). Per layer, F411 int8 digits: C++ stem 36,394,
c2 157,948, dw 12,353, pw 15,757, fc 17,402 (its `raw_int8_f411_O3_layers`);
the Rust's c2 was 200,293 (2026-12-01 profile), so the second convolution
is the gap. Candidates, by expected gain: int8 c2 (8-channel 3x3, 72 taps);
16x8 on ARMv6-M (i32 blocks); ResNet-8's 16- and 32-channel 3x3 convolutions
(C++ conv1 9.12M vs 16.6M before #386). Full figures: bench.md 2026-12-13.

**After tinymind (C++) `d5311e3` (#388, 2026-12-14):** tuned on the H753
against this crate. Its portable DotRows4 (dense and single-pixel pointwise,
four weight rows per input read, from 16 inputs, not on Thumb-1) now beats
the Rust MLP (F411 19,149 vs 13,464, +42%; H753 7,837 vs 7,483, +5%) and the
SWW `step` (F411 274,092 vs 235,568, +16%); its strided depthwise and
128+-channel pointwise kernels flipped person detection on the F411 (+3%)
and the MobileNetV3 (+4%). New candidates, ahead of the list above: the
dense/single-pixel kernel (the Rust's `pointwise_pixel` already runs four
filters per pass from 32 channels, so compare the inner loops first; the
MLP's 64- and 32-input layers are where it shows; C++ digits fc 17,402 ->
12,287), then the person model's stride-2 depthwise layers (compare per
layer first; the Rust reads in-bounds windows as slices, no ring). Full
figures: bench.md 2026-12-14.

**After tinymind (C++) v26.2 (`b082c67`, #389/#390, 2026-12-15):**
one-channel convolutions of up to 16 taps compute four outputs at a time
from the input rows (scalar and SMLAD builds, not Thumb-1; #390 is its
AVX2 form, x86 only, out of reach without `unsafe`). The Rust stem is still
faster per layer (KWS F411 98,406 vs 109,339, H753 52,116 vs 67,333; digits
int8 stem 22,496 vs C++ c1 26,455 on the F411), but the whole KWS network
flipped on the F411: 189,015 vs 178,691 (+6%; was -19%). The gap there is
pointwise (43,652 vs 35,710) and dense (1,601 vs 1,057), i.e. the
llvm#241851 scheduler effect (top-down took KWS to 175,319) and the
dense/single-pixel candidate above. Digits F411 now +23/+26/+35% (int8,
int4, palette), H753 +9/+13/+25%. Full figures: bench.md 2026-12-15.
Investigated the same day (Dan asked to close the F411 KWS gap) and left
as is, Dan's call: the kernels alone are ahead (layer sum 177,752 vs the
C++'s 179,412); the gap is whole-model codegen (the stem inlined into
`infer` 105K vs 98K alone, scheduler spills) plus the harness zeroing and
moving tensors (~3.7K). Every fix tried is a trade-off or worse; details
and figures in bench.md ("2026-12-15, F411 KWS gap"). The fix that would
help is upstream (llvm#241851).

Dan ruled out `unsafe` in any form, including an opt-in feature (see
CLAUDE.md). The `asm!` SMLAD experiment (F411: MLP 15,419, KWS 176,194,
DS-CNN 9.93M, ResNet-8 38.9M cycles) is therefore closed; Dan kept it for
reference as the branch `archive/exp-smlad-asm` on GitHub (never to be
merged). Its numbers only show the gap to the C++ +SMLAD build. Safe routes
left, roughly by expected gain:

- 16-bit pairs that LLVM's ARMParallelDSP pass turns into `SMLAD` (already the
  conv band path: ResNet-8 with `-arm-parallel-dsp-load-limit=512`), extended to
  dense and pointwise layers (the int8 MLP is 20,437 vs C++ +SMLAD 10,241).
- 2x2 register blocking where LLVM does not spill (pointwise done: #91).
- The two smaller regressions from `target-cpu=cortex-m4` (#89): KWS pointwise
  (C = 8) +15% for that layer, the 36-tree subset +7%. Not investigated.
- The small-Q16.16-layer spills (anomaly +37% under cortex-m4) are LLVM's
  CortexM4Model scheduler; no safe code shape fixed them (`.claude/rules/bench.md`).
  Filed upstream as llvm/llvm-project#241851 (2026-11-12); watch it, and
  re-measure the anomaly workload when a fix reaches rustc's LLVM.
- **Toolchain for board timings:** every table was re-measured on 2026-11-14
  with rustc 1.100.0 (LLVM 23.1.5), the stable CI runs. Most figures moved by
  0-0.3%; the largest moves were L031 KWS at opt s +0.9% and its max pool
  -4.9%. When stable moves again, update and re-measure every workload, not
  just the changed one, so a table never mixes compilers (raw notes in
  `.claude/rules/bench.md`).

## Release history (as CLAUDE.md recorded it; CHANGELOG.md is the full record)

Releases, each with a tag and a GitHub release: 0.1.0 (2026-11-07, `601098f`),
0.1.1 (2026-11-07, `ab43794`: int8 softmax), 0.1.2 (2026-11-07, `7dd0423`:
`InferencePerceptron`), 0.1.3 (2026-11-07, tag `v0.1.3`: `NeuralNetwork` with any
number of hidden layers, `Linear`, gradient clipping, `energy_efficiency`), 0.1.4
(2026-11-07, tag `v0.1.4`: Adam/RMSprop, `Sqrt`, the `anomaly` example, panic fixes), 0.1.5
(2026-11-08, tag `v0.1.5`: `tinymind::tree`, the tree importer, `gbdt_tabular_int8` and
`imported_trees`) and 0.2.0 (2026-11-09, tag `v0.2.0`: int8 conv/pool, `QAdd`,
`QMul`, `QPad2D`, `QConcat`, `InferenceNetwork`, `f32`/`f64` networks with
`AdamFloat`/`RmsPropFloat`, the optional `libm` feature, and the breaking rename
`Fixed` -> `Scalar` with `Fixed` kept as a deprecated alias) and 0.3.0 (2026-11-10,
tag `v0.3.0`: tabular Q-learning and the maze, the LSTM and `har_activity`,
the syncs to tinymind #261-#267: optimizers train biases with one step per
update, SGD momentum rounds toward zero and its step to nearest; `Default`
Adam/RmsProp constants, `mul_round_toward_zero`, `mul_round_nearest`; minor bump because results change and `Scalar` gained
a method), 0.3.1 (2026-11-11, tag `v0.3.1`: the int8 LSTM and GRU cells,
`int8::QLstmCell` and `int8::QGruCell`, with their calibration), and 0.3.2
(2026-11-12, tag `v0.3.2`: the quantized FFT, `int8::QFft1D` and
`calibration::build_fft_twiddles`; 2x2 pointwise pairs; QEMU runs in CI), and 0.3.3
(2026-11-12, tag `v0.3.3`: the deep Q-network `qlearn::QNetwork` and
`dqn_maze`; QDense one-rounding loop; FFT twiddle-outer, constant stage sizes
and the ARMv6-M saturation skip; TINYMIND_REF v18.2), and 0.3.4 (2026-11-13, tag `v0.3.4`:
head-only fine-tuning, `tinymind::head` with `DenseHead` and `PrototypeHead`,
`MultilayerPerceptron::hidden_values` and `gas_sensor_drift`; heads timed on
both boards; TINYMIND_REF 3d89270).
