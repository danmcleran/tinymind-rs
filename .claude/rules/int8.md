---
paths:
  - "src/int8.rs"
  - "src/int16x8.rs"
  - "src/int16x8/**"
  - "tests/int16x8_sweep.rs"
  - "scripts/cpp/int16x8_sweep.cpp"
  - "src/int8/**"
  - "tests/weight_blob_sweep.rs"
  - "tests/elementwise_sweep.rs"
  - "tests/pool_wide_sweep.rs"
  - "scripts/cpp/pool_wide_sweep.cpp"
  - "scripts/cpp/elementwise_sweep.cpp"
  - "src/int8/resize.rs"
  - "src/int8/matmul.rs"
  - "tests/tta_sweep.rs"
  - "scripts/cpp/tta_sweep.cpp"
  - "src/int8/fomo.rs"
  - "tests/fomo_sweep.rs"
  - "scripts/cpp/fomo_sweep.cpp"
  - "tests/ssm_sweep.rs"
  - "tests/transformer_sweep.rs"
  - "scripts/cpp/transformer_sweep.cpp"
  - "tests/attention_sweep.rs"
  - "scripts/cpp/attention_sweep.cpp"
  - "scripts/cpp/ssm_sweep.cpp"
  - "tests/state_space_golden.rs"
  - "examples/state_space_int8.rs"
  - "examples/common/state_space_driver.rs"
  - "src/int8/batchnorm.rs"
  - "src/int8/bridge.rs"
  - "tests/bridge_sweep.rs"
  - "tests/host_values_sweep.rs"
  - "scripts/cpp/host_values_sweep.cpp"
  - "tests/stated_limits_sweep.rs"
  - "scripts/cpp/stated_limits_sweep.cpp"
  - "scripts/cpp/bridge_sweep.cpp"
  - "examples/mixed_precision_mlp_int8_qformat.rs"
  - "examples/common/mixed_precision_driver.rs"
  - "tests/mixed_precision_golden.rs"
  - "examples/transformer_encoder_int8.rs"
  - "examples/transformer_encoder_stack_int8.rs"
  - "examples/transformer_encoder_stack_softmax_int8.rs"
  - "examples/seq2seq_int8.rs"
  - "examples/seq2seq_softmax_int8.rs"
  - "examples/tiny_generate_int8.rs"
  - "examples/common/transformer_parts.rs"
  - "examples/common/transformer_encoder_driver.rs"
  - "examples/common/transformer_stack_driver.rs"
  - "examples/common/seq2seq_driver.rs"
  - "examples/common/tiny_generate_driver.rs"
  - "tests/transformer_examples_golden.rs"
  - "tests/uncertainty_sweep.rs"
  - "scripts/cpp/uncertainty_sweep.cpp"
  - "src/int8/microfrontend.rs"
  - "tests/microfrontend_sweep.rs"
  - "scripts/cpp/microfrontend_sweep.cpp"
  - "tests/layout_sweep.rs"
  - "scripts/cpp/layout_sweep.cpp"
  - "tests/qtrain_sweep.rs"
  - "scripts/cpp/qtrain_sweep.cpp"
  - "scripts/cpp/weight_blob_sweep.cpp"
  - "examples/kws_cortex_m_int8.rs"
  - "examples/int8_xor.rs"
  - "examples/common/kws_int8_driver.rs"
  - "examples/common/std_random.rs"
  - "examples/common/int8_xor_driver.rs"
  - "tests/conv_sweep.rs"
  - "tests/add_sweep.rs"
  - "tests/compose_sweep.rs"
  - "tests/recurrent_int8_sweep.rs"
  - "tests/softmax_sweep.rs"
  - "tests/mel_sweep.rs"
  - "tests/qfeatures_sweep.rs"
  - "scripts/cpp/qfeatures_sweep.cpp"
  - "tests/int4_sweep.rs"
  - "scripts/cpp/int4_sweep.cpp"
  - "tests/palette_sweep.rs"
  - "tests/sweeps/palette.rs"
  - "scripts/cpp/palette_sweep.cpp"
  - "tests/logmel_golden.rs"
  - "tests/vibration_golden.rs"
  - "tests/vibration_faults_golden.rs"
  - "examples/vibration_faults.rs"
  - "examples/common/vibration_faults_driver.rs"
  - "examples/logmel_vibration.rs"
  - "examples/vibration_anomaly.rs"
  - "examples/common/logmel_driver.rs"
  - "examples/common/vibration_driver.rs"
  - "tests/qanomaly_sweep.rs"
  - "scripts/cpp/mel_sweep.cpp"
  - "scripts/cpp/anomaly_sweep.cpp"
  - "tests/softmax_tflite.rs"
  - "tests/kws_int8_golden.rs"
  - "tests/int8_xor_golden.rs"
  - "tests/sequence_sweep.rs"
  - "scripts/cpp/sequence_sweep.cpp"
  - "scripts/cpp/conv_sweep.cpp"
  - "scripts/cpp/add_sweep.cpp"
  - "scripts/cpp/compose_sweep.cpp"
  - "scripts/cpp/recurrent_sweep.cpp"
  - "scripts/cpp/softmax_sweep.cpp"
  - "scripts/cpp/kws_int8_dump.cpp"
  - "tests/fft_sweep.rs"
  - "tests/conv_general_sweep.rs"
  - "tests/sweeps/conv_general.rs"
  - "scripts/cpp/conv_general_sweep.cpp"
  - "tests/broadcast_sweep.rs"
  - "tests/sweeps/broadcast.rs"
  - "scripts/cpp/broadcast_sweep.cpp"
  - "tests/sweeps/fft.rs"
  - "scripts/cpp/fft_sweep.cpp"
---

# Int8 inference (`src/int8`)

Porting notes moved out of CLAUDE.md (2026-11-11). They load when a file under
`paths:` is read. The Rust <- C++ map is the layout table in CLAUDE.md; add new
hard-won detail here, and new files to `paths:`.

**Files since 2026-12-31:** `src/int8.rs` is the module's page and its re-exports; its code is
in `requantize.rs`, `dense.rs`, `activation.rs` and `softmax.rs`. `conv`, `calibration`,
`anomaly`, `train` and `tta` are directories with one file per topic and their unit tests in
`tests.rs`. The sections below name the files as they were; the code only moved.

**One API style** (2026-12-31, breaking, no counterpart in the C++; the sections below show the
older forms):
- `forward(&input, .., &mut output)` for every integer layer, and `step` for a layer that keeps
  a state between calls (`QLstmCell`, `QGruCell`, `QSvdf`, the state-space and causal attention
  layers). A layer that returns its output is not an integer layer: `feed_forward`.
- The LSTM and GRU cells hold `params: LstmParams` / `GruParams`, what their builder returns.
  The builder has the C++'s field names; the C++ copies them into the cell one by one. The
  C++ LSTM cell has the hidden state's zero point a second time, in its output requantizer;
  here it is `hidden_zero_point` alone, and the sweep's C++ gives both the same value.
- A `build_` function returns `Result<_, CalibrationError>`; the error names the argument.
  Where a section below says `Option`, read that. `unusable_scales_are_refused` has the
  name that every builder's error has to give: a new builder needs a row.
- A builder refuses `qmin > qmax` (`check_range`), also where the C++ takes it: the sweeps
  build with -128 to 127 and set inverted bounds on the result, on both sides.
- The attention layers have no `q_zero_point` and so on: the requantizer has it. The C++ has
  both, and the sweep's C++ gives them the same value.
- `QStreamingQuantile::new` and `QAbstentionGate::new` return a `Result` with a `SettingError`
  (C++ `init` -> bool), and `QEmbedding::forward` one with the first `UnknownToken`.
- Test outputs start from 0x55, not 0, so a layer that reads its output fails its golden.
  Zeros only where a layer leaves some elements alone (`QConcatSlice`, unused token rows).
- After a change of what an importer writes, `scripts/regenerate-models.sh` rewrites every
  committed module.

## `src/int8.rs`

C++ source: `cpp/qaffine.hpp`, `cpp/qdense.hpp`, `cpp/qactivations.hpp`, `cpp/include/simd/simd_dispatch.hpp` (scalar dot)

`TINYMIND_REF` 4cccbcd (v18.2, 2026-11-12): #272 (loop invariants to locals
in QAdd/QPad2D/QEmbedding), #273 (QAdd one-rounding input rescaling +
FastRequantizer output) and #275 (Thumb-1 split of QDense/pointwise loops,
`applyOneRounding`) change C++ code shape only; all 78 comparisons identical,
nothing to port (the Rust kernels have their own loop structure).

Int8 affine inference: gemmlowp primitives, `Requantizer` (i8 output only; both C++ paths, fused and saturating), `QDense<'a, IN, OUT>` borrowing `&[[i8; IN]; OUT]` weights (flash-friendly), `qrelu`/`qrelu6`, 256-entry LUT. Integer only, no_std

## (same, `QSoftmax`)

C++ source: `cpp/qsoftmax_fixedpoint.hpp`

TFLite-exact int8 softmax (`QSoftmaxFixedPoint1D`), one row per `forward::<N>` (the C++ `Rows` loop is the caller's); `N` in `1..512` checked at compile time. tinymind's other softmax, `QSoftmax1D` (exp LUT + int64 divide, TFLite to within rounding), is deliberately not ported. Checked by `tests/softmax_tflite.rs` (TFLite Micro goldens and sweep hashes, extracted by script from tinymind's unit test) and `tests/softmax_sweep.rs` (golden from `scripts/cpp/softmax_sweep.cpp`: tinymind's kernel + `buildQSoftmaxFixedPointParams`, 504 calibrations, rows of 1 to 511)

## `src/int8/calibration.rs`

C++ source: `cpp/include/qcalibration.hpp`, `cpp/qactivations.hpp`

Feature `std`: `quantize_multiplier` (with a ported `frexp`), `build_requantizer`, `quantize`/`dequantize`, sigmoid/tanh LUT builders, `build_softmax` (`buildQSoftmaxFixedPointParams`)

## (same, `QDensePerChannel`)

C++ source: `cpp/qpointwiseconv2d.hpp` (1x1, per channel)

Dense with one requantizer per output, as TFLite quantizes dense layers; verified on the boards against tinymind's benchmark hash

**One-rounding loop** (2026-11-12, mirrors tinymind #275): `QDense` and
`QDensePerChannel` check `Requantizer::one_rounding()` (all requantizers) once
per call and run `forward_with(apply_one_rounding)`, else `forward_with(apply)`
(generic closure, `#[inline(always)]`: two loop copies). With `apply`'s general
path inlined in the output loop, LLVM on the M0+ kept the unrolled dot
product's index constants (1..15, Thumb-1 `ldrsb` takes only a register
offset) in spilled stack slots: L031 MLP 42,514 -> 35,710 cycles, RAM 472 ->
232 B (stack 1,076 -> 836), +536 B flash; F411 20,437 -> 19,149, +784 B; KWS
unchanged; same hashes. The M0+ MAC is now 6 instructions like gcc's (C++
32,644: 9% gap left, per-output work and placement; profile image 36,811).
`apply_one_rounding` masks the shift into 2..=31 so it is total; Kani
`apply_one_rounding_matches_apply` (17 s; a planted `shift.min(30)` fails);
unit test `dense_requantizer_forms` (all fast, mixed, all general; planted
`any` for `all` fails). The `all` check is not folded for const layers (LLVM
reads the requantizers at run time, ~8 instructions each per call).

**Four rows at a time** (2026-12-19, the C++'s portable `DotRows4`, its #388):
`dense_outputs::<FOUR_ROWS, ..>` (both dense types) takes four weight rows per
pass from 16 inputs, so each input is read and loses its zero point once for
four sums. `FOUR_ROWS` is `target_has_atomic = "32"`, as `TWO_ROWS` in
`anomaly.rs`: ARMv6-M keeps one row (`tinymind_armv6m_paths` selects that form
on the host). Found by the `autoencoder` bench (F411 54,144 against the C++'s
37,309). Cycles and what was tried: `bench.md`, 2026-12-19. `#[inline(never)]`
on `dot_rows4` lost all of the gain; adding the biases after the sums instead
of starting from them cost 2%. `target_feature = "thumb2"` is not visible to
stable `cfg` (always false), hence the atomics test. Unit test
`dense_four_rows_match_one_row` (both forms, 15 to 64 inputs, every remainder);
Kani `dot_rows4_is_four_dot_products` and `dense_four_rows_never_panics` (47 s,
18 s). Plants that fail: a row's weights from another row, one bias for four
rows, the remainder's rows from the start. Pointwise layers on one pixel have
their own four-row loop (`pointwise_pixel`, from 32 channels).
Rows per pass, F411, Rust 1.101.0, -O3 (2026-12-29, a reader's question):
the whole digit autoencoder with 1 / 2 / 4 / 8 rows takes 54,398 / 42,010 /
38,490 / 45,410 cycles, every hash matching. Eight rows run out of registers:
per 32 MACs, 97-106 instructions with 11-15 stack loads and 9-13 stores,
against 86-89 with 1-3 and 0-1 for four. With a zero point known only at run
time two rows beat four slightly. M7 and L031 not measured.

## `src/int8/conv.rs`, `src/int8/pool.rs` (re-exported from `int8`)

C++ source: `cpp/qconv2d.hpp`, `cpp/qdepthwiseconv2d.hpp`, `cpp/qpointwiseconv2d.hpp`, `cpp/qpool2d.hpp`

`QConv2D`/`QConv2DPerChannel`, `QDepthwiseConv2D`, `QPointwiseConv2D`/`...PerChannel`, `QMaxPool2D`, `QAvgPool2D`, `QGlobalAvgPool2D`. NHWC nested arrays (`[[[i8; C]; W]; H]`, conv weights OHWI); kernel, strides and padding are layer const params (defaults: stride 1 / pool stride = window, no padding); `forward(&self, input, &mut output)` takes H, W, OH, OW from the arrays and checks `OH == (H+PT+PB-KH)/SH+1` etc. in an inline `const { assert!() }` (stable since 1.79), so a wrong size or invalid layer is a compile error: this is how stable Rust gets around `OutputHeight` arithmetic. Loops tuned on the boards (4C, then 2026-11-09): conv is pixel-outer (window read once for all filters; filter-outer measured 20% slower for the Cin=1 stem), now as `conv2d_gather` (C=1) or `conv2d_band` (C>=2); the original per-tap `conv2d` was removed; depthwise and pointwise run filter-outer with the zero point folded into the bias (`bias - zp*sum w`, equal mod 2^32), weights held across pixels, interior windows read as slices (padded ones take the general per-tap path), and the requantizer prepared once per filter: `int8::FastRequantizer` (crate-private) is the C++ FastRequantizer extended to any qmin/qmax (fused ReLU), proved equal to `Requantizer::apply` by Kani (`fast_requantizer_matches_apply`); filters without a fast form run a `#[cold]` out-of-line loop (one loop branching per output cost depthwise 27%). Pointwise on one pixel keeps the per-output form. **Pointwise 2x2** (2026-11-11): with `C >= PAIR_MIN_CHANNELS` (32) filters run in pairs, two pixels per pass (`dot2x2`, four accumulators; a pair needs both requantizers' fast form, else one at a time); `C` is checked first so short-row layers compile only the old loop (a runtime-gated version still cost KWS +1.9% F411 and ~1 KB flash). F411 with target-cpu: DS-CNN 11,850,835 -> 10,790,589 (-9%, +3,840 B flash); with C=8 pairs made KWS pointwise 43,652 -> 55,682 (+28%; L031 138,649 -> 150,631). C=16-31 and C>=32 on the M0+ not measured. **Without target-cpu (generic
thumbv7em tuning) pairs cost the DS-CNN 8%** (2026-11-12, F411, same day:
13,225,965 at 93cc218 -> 14,277,919): the generic tuning runs no pre-RA machine
scheduler, and the 2x2 inner loop (8x unrolled, 4 sums) spills 28 stack accesses
per 32 MACs (0 with cortex-m4); generic + `-C llvm-args=-enable-misched=true`
gives 13,379,028. Not the CortexM4Model bug (llvm#241851); the opposite case.
No cfg can tell the tunings apart (`rustc --print cfg` identical), so kept,
documented on docs/benchmarks.md. **Layers built at run time** (2026-11-12, F411,
cortex-m4; each KWS layer behind `black_box(&LAYER)`, per-layer cycle stamps
inside the fused `infer`): stem (`conv2d_gather`) 106,987 -> 222,117 (2.08x),
pointwise 43,809 -> 48,428 (+10.5%), depthwise 22,901 -> 24,156 (+5.5%), pools
and fc ~0; whole MLP 20,437 -> 20,685 (+1.2%). `static` layers are as fast as
`const`. Cause in the stem: LICM hoists the 72 weights out of the pixel loop as
sign-extended i32 stack slots (274 stack loads per pixel, ~1,000 instructions)
and `Requantizer::apply`'s general path is inlined 8 times. Tried and dropped:
prepared `[Option<FastRequantizer>; F]` in the gather (runtime 254K, worse; const
-3% stem, +2 KB flash); `apply`'s general path `#[cold] #[inline(never)]`
(runtime -1.7%, const unchanged, +2.3 KB). Documented (docs/int8.md, int8 module
docs), not fixed. Same session: inside the fused KWS `infer` the stem takes
106,987 vs 98,406 timed alone; top-down scheduling gives 99,591 (that is where
the KWS gain under top-down comes from). Tried: filter pairs one pixel at a time
(`dot2` per pixel): DS-CNN cortex-m4 13,627,172, generic 15,645,174, worse both. conv_sweep's `wide` (C=40) and `odd` (C=33, 5 filters, 9 pixels) reach pair/odd-filter/odd-pixel; plants (a01 from w1*x0, odd pixel against w0 twice) fail it; panic-never has a C=32 instance (planted `o1[f1]` fails the link); Kani `pointwise_pairs_never_panic` (C=32, 2 filters, 3 pixels, unwind 34; 286 s locally, 355 s with 3 filters; a planted out-of-range `o1[f1 + 1]` fails it). Same `i32` sums as the C++ modulo 2^32. Checked by `tests/conv_sweep.rs` (golden from `scripts/cpp/conv_sweep.cpp`: 57 configurations x 3 trials, every C++ path incl. patch/row/tiles/odd filters/all-padding windows, both requantizer paths and the C++ FastRequantizer vs general form, pool ranges with qmin > qmax); ten planted defects each fail it. **16-bit band path** (2026-11-09, for ResNet-8): `QConv2D`/`QConv2DPerChannel` with `C >= BAND_MIN_CHANNELS` (2) run `conv2d_band`: per output row the KH input rows widen to an i16 band (`x - zp`), per (row, filter) the weights to i16, interior windows are KH `dot16` calls over contiguous KW*C, edges tap by tap, cold general-requantizer rows tap by tap (small code). Scratch on stack ~2*KH*(W+KW)*C B; not size-limited. LLVM's ARMParallelDSP pass makes `SMLAD` from `acc + x[i]*w[i] + x[i+1]*w[i+1]` over i16 loads (plain safe Rust, opt 3), but it analyses at most 16 loads (`-arm-parallel-dsp-load-limit`, default 16), and fully unrolled constant-length sums exceed it, so by default the code is ldrsh/ldrsh/smlabb (~4.7 c/MAC); `-C llvm-args=-arm-parallel-dsp-load-limit=512` gives pure ldr/ldr/smlad (opt-in, documented; not in bench config). Tried and dropped: packed u32 words (needs `[u32; W*C/2]`, inexpressible; assembling words from i16 folds back to ldrsh), `black_box` length + multi-exit loop (SMLAD but loop overhead ~2.75 c/MAC), unsigned byte lanes (UXTB16 trick: LLVM splits to per-byte uxtb, worse), 2 filters x 2 pixels (68.0M default, 48.1M with flag vs 45.9M, +68 KB flash). Stable Rust exposes no Arm target features in cfg, so no DSP gate: measured on the L031 a 10x10x8 3x3 conv 675,064 vs 835,734 cycles on the old path (F411 303,574 vs 451,012), so the band path is used everywhere; C=3 stem also faster (2.75M vs 3.88M). Kani `conv_band_never_panics` (C=2, unwind 6, 69 s); conv_sweep plants (odd tail, zp not subtracted, band rows off by one) fail. These layers pad internally, so they never need `QPad2D` (tinymind's translator inserts it only when a padded band exceeds its buffer limit); `QPad2D` itself is ported in `src/int8/compose.rs`
**SMLAD by default** (2026-12-26; not on ARMv6-M or with `tinymind_armv6m_paths` or `tinymind_unrolled_rows`, `BLOCKS`): windows inside the input run `interior_blocks`, the others `edge_blocks` (clipped to the input's columns, was tap by tap), both `dot16_blocks`, when a row has 8 values or more. What LLVM's pass needs, read off its output shape by shape: at most 16 i16 loads per basic block; and a chain whose accumulator is a PHI of that block or no instruction, else its first pair stays two `smlabb`. LLVM knows the row length and unrolls the loop fully whatever is tried, so the passes only have to stay separate blocks: a branch on `blocks`, hidden with `black_box` once per layer call, plus `black_box(())` in the body (without it ResNet-8 62.2M instead of 46.5M). So 3 of 4 pairs become `smlad`. Both functions are `#[inline(never)]`: inlined, the registers run out. F411 digits int8 283,742 -> 238,543 with the addition's change. Tried, F411 digits / ResNet-8 (final form 238.5k / 46.5M): `zip().take()` 243.3k / 46.9M (H753 117.8k / 24.5M, better than the final 134.3k / 25.8M, but at `"z"` a call per pass: H753 627.6k / 175.2M against 359.5k / 77.4M); `zip` with a counter 249.0k / 47.4M; `fold` 245.4k / 49.8M; `chunks_exact` `next()` with `else break` 256.8k / 54.8M, with no early exit (the accumulator gets a select, nothing pairs) 360.9k / 85.0M; the block as `dot16` of eight 229.6k / 50.8M (H753 139.0k / 27.3M; `"s"` 337k / 68.2M against 247k / 35.4M); a real loop over rows whose length LLVM cannot see 294.1k / 56.9M; 2 filters x 2 pixels (half the pairs, spills). At `"z"` ResNet-8 is slower than before on the H753 (60.8M -> 77.4M): LLVM outlines the load sequences its instances share; the digits CNN is faster there (408k -> 360k). `--cfg tinymind_unrolled_rows` gives back the old whole rows for builds with the load-limit option (ResNet-8 38.56M, digits 278,750). Plants (no remainder, weights not skipped with the columns, unclipped first column, one column or one block short) each fail conv_sweep and onnx_layers_golden.

## `src/int8/add.rs` (re-exported from `int8`)

C++ source: `cpp/qadd.hpp`, `buildQAddParams` in `cpp/include/qcalibration.hpp`

`QAdd` (TFLite ADD): not size-parameterized; `forward<T: Tensor>(&a, &b, &mut out)` over the sealed `int8::Tensor` (`[i8; N]`, `[[i8; C]; W]`, `[[[i8; C]; W]; H]`), one `T` so shapes must match at compile time (compile_fail doctest). The C++ `(a - zp) * (1 << left_shift)` is UB outside `0..=23`; here a negative left shift is 0 and a larger one saturates (`saturating_shl`, the same shift as in `multiply_by_quantized_multiplier`, Kani `saturating_shl_saturates` vs an i128 spec); the sum wraps. `multiply_by_quantized_multiplier` keeps its own copy: calling `saturating_shl` from it moved code by 10 bytes and the F411 DS-CNN took 11% more cycles (17.88M vs 16.12M; with `-C llvm-args=-align-loops=16` both builds take 16.197M: F411 timings depended on hot-loop alignment against flash lines; the bench now aligns loops, see On-board checks). A Kani proof that the two shifts agree took 566 s (symbolic 32x32 multiply), too slow for CI. On ARMv6-M, and for parameters without a fast form, `forward` tabulates from 256 elements `scaled_a`/`scaled_b` for all 256 int8 values (2 KB stack) and uses `FastRequantizer`: ResNet-8 adds 185 -> 22 cycles/element; `add_sweep` checks the element-wise path (chunks of 8) equals the table path; plants (table b from a, table off by one) fail; panic-never covers both paths. `calibration::build_add((scale, zp), (scale, zp), (scale, zp), qmin, qmax)` = `buildQAddParams` (f64 from f32 scales, left shift 20). Note make_mlperf.py computes the ADD parameters differently (TFLM's float32 `twice_max` and denominator), so the translator must follow it, not `build_add`. Checked by `tests/add_sweep.rs` (golden from `scripts/cpp/add_sweep.cpp`, built with UBSan clean: 48 calibrated layers x all 65,536 input pairs, 64 direct random-parameter layers, 16 saturating the requantizer's left shift); plants (b with a's multiplier or zero point, left shift 0 as 1, min for max scale, real_out off by 1e-7, real_a in f32, wrapping instead of saturating left shift) each fail it. Before this sweep nothing exercised the left-shift saturation of `multiply_by_quantized_multiplier` (a wrapping plant passed every suite)
**`FastAddInput`** (2026-12-26, C++ `detail::FastAddInput`): one 64-bit rounding per input in place of the tables, for every element count, where the 64-bit product is one instruction (`DIRECT`: not on ARMv6-M or with `tinymind_armv6m_paths`, which keep the code above) and both inputs and the requantizer have fast forms; the rest runs `combine_general`, out of line. Inlined always, so constant parameters fold: without it the training image with six copies of the layer took 43,714 cycles against 40,386 with tables, a 1% slower `forward` in 0.6.0 than in 0.5.0. F411 digits Add 43,714 -> 8,992 (per layer, profiled). On ARMv6-M the forms keep their old inlining (`cfg_attr`): out of line, the L031 test-time adaptation image overflowed its flash by 472 B. Kani `fast_add_input_matches_two_steps` (every input and parameter `new` accepts; 143 s with kissat, 265 s with cadical, no answer from minisat in 580 s; the two forms must share one symbolic product, or it does not finish) and unit test `fast_input_equals_two_steps` (ties counted): a nudge one low fails both, and nothing in the sweeps; no negative step fails add_sweep and elementwise_sweep.

## `src/int8/compose.rs` (re-exported from `int8`)

C++ source: `cpp/qmul.hpp`, `cpp/qpad.hpp`, `cpp/qconcat.hpp`, `buildQMulRequantizer`/`buildRescaler`

`QMul` (`forward<T: Tensor>`, FastRequantizer prepared once; product fits i32), `QPad2D<PT, PB, PL, PR> { pad_value }` (const assert OH = H+PT+PB, OW = W+PL+PR with checked adds), `QConcat` (C++ `QConcat2_2D`; const assert CA, CB > 0 and C = CA + CB). `calibration::build_mul_requantizer` and `build_rescaler` are thin wrappers over `build_requantizer` (same f64 ratio as the C++). Checked by `tests/compose_sweep.rs` (golden from `scripts/cpp/compose_sweep.cpp`, UBSan clean: 32 calibrated QMul on all 65,536 pairs, 48 direct, 5 concat shapes x 4, 6 pad shapes x 3); plants (b with a's zp, pad rows offset by PL, pad with 0, concat b with a's requantizer, rescaler scale nudged, both compile_fail doctests made valid) fail; Kani `compose_never_panics` (22 s); panic-never covers all three. Translator support: PAD (H/W only, pad value = output zp, input/output quantization equal) -> QPad2D, MUL (same shapes; ratio via `rq`) -> QMul, CONCATENATION (2 maps on channels, all quantized as the output: TFLite int8 copies then, else rescales in float) -> QConcat with identity requantizers; checked end to end by `tools/import_tflite/test_ops.py` against LiteRT's reference kernels (ai-edge-litert 2.3.0, `OpResolverType.BUILTIN_REF`) on three models built by `tflite_build.py` (flatbuffers via the `tflite` package's builders, no TensorFlow); plants (MUL ratio +0.1%, MUL ReLU dropped (visible only because fused-ReLU outputs are calibrated before the ReLU), pad 0, pad L/R swapped, concat order swapped) fail it

## `src/int8/recurrent.rs` (re-exported from `int8`)

C++ source: `cpp/qlstm.hpp`, `cpp/qgru.hpp`, `buildQLSTMParams`/`buildQGRUParams`/`quantizeQLSTMBiases`/`quantizeQGRUBiases` in `cpp/include/qcalibration.hpp`

2026-11-10, against `TINYMIND_REF` 7e83cb4. `QLstmCell<'a, IN, HID, C = i8>` (C++ `QLSTMCell`; cell state `C` through the sealed `CellStorage`, `i8` or `i16`) and `QGruCell<'a, IN, HID>` (`QGRUCell`, reset before the R_n multiply): one step, state updated in place, caller runs the time loop. Gate-major weights as nested arrays (`[[[i8; IN]; HID]; 4]`, gates i f g o / r z n), so no `4 * HID` const arithmetic. Field names = the C++ ones (as `QAdd`); C++ storage template params other than the cell state are fixed (int8 in/weights/hidden, i32 acc), the only instantiations tinymind uses. LUT output grids fixed (sigmoid 1/256 zp -128, tanh 1/128 zp 0). Both share `gate_preactivations` (`dot_with_zero_point` + two `multiply_by_quantized_multiplier` + bias, saturated to i8); all gates computed before any unit is written (as the C++). Sums the C++ leaves to UB wrap; clamps are two `if`s (qmin > qmax gives qmax). Calibration: `LstmScales`/`LstmParams`/`build_lstm_params`, `GruScales`/`GruParams`/`build_gru_params`, `quantize_gate_biases` (generic over G; f64 divide, round half away, `as i64 as i32` = lround + int32 cast), `SIGMOID_LUT_OUTPUT_SCALE`/`TANH_LUT_OUTPUT_SCALE`. Checked by `tests/recurrent_int8_sweep.rs` (golden from `scripts/cpp/recurrent_sweep.cpp`, UBSan+ASan clean: LSTM 3x4 i8/i16, 1x1 i8, 2x3 i16, 8x16 i8, 16x8 i16, 5x7 i8; GRU 3x4, 1x1, 2x3, 8x16, 16x8, 5x7; 2 calibrated + 2 direct trials each, 32 steps, state hashed per step; shifts >= -3 so no C++ sum overflows); matched the C++ on the first run. Plants that fail it: g gate on the cell tanh LUT, cell zp not added, LSTM clamp order swapped, GRU 1-z off by one, n gate reading h not r*h, r*h without zp, LSTM output rescale with cell scale, biases truncated. Kani `lstm_int8_cell_never_panics`, `lstm_int16_cell_never_panics`, `gru_cell_never_panics` (1 input, 2 units, every field symbolic incl. LUTs; also state within [qmin, qmax] when qmin <= qmax; ~70-105 s each); panic-never covers i8/i16 LSTM and GRU at 3x16 and 5x7 (planted reachable index panics in each fail the link). The PyTorch importer emits the LSTM cell since 2026-11-14 (`importers.md`); not the GRU. PyTorch `nn.LSTM` gate order (i f g o) matches; `nn.GRU` is reset-after (`r * (R_n h + b_hn)`), tinymind's is reset-before, so a PyTorch GRU does not map. TFLite's integer LSTM kernel was not compared with QLSTMCell here; translating one needs a check against TFLite

## `src/int8/fft.rs` (re-exported from `int8`)

C++ source: `cpp/qfft1d.hpp`, `buildQFFTTwiddles` in `cpp/include/qcalibration.hpp`

2026-11-12, against `TINYMIND_REF` 7e83cb4 (qfft1d.hpp unchanged since #222's
C++14 guard; #127 saturates magnitudeSquared). `QFft1D<'a,
N, HALF> { twiddle_cos: &[i16; HALF], twiddle_sin }`: public fields, usable in a
`static`; `HALF` is a second const param because `[i16; N / 2]` needs
`generic_const_exprs`; `STAGES` associated const asserts N >= 2, power of two,
HALF == N/2 (post-mono error; compile_fail doctest). `forward` (scaled,
`saturate((top ± t) >> 1)`), `inverse` (wrapping_neg imag, unscaled, negate
again), `magnitude_squared(&self, ..)` (C++ static; a method here
because an associated fn would need HALF spelled out). q15 = `(a*b) >> 15` in
i32: |a|,|b| <= 32768 so no overflow anywhere (Kani). Bit reversal without the
C++ `size_t[N]` table: reverse-carry increment of j (no RBIT on v6-M),
swapped by masked indices; `slice::swap` kept a panic path at opt-level z (not
inlined). Butterfly indices masked (`& (N-1)`, twiddle `& (HALF-1)`) so no
bounds checks: identity masks, no panic path at 3/s/z. Tried: groups via
`chunks_exact_mut` + `split_at_mut_checked` + zipped iterators: slower (F411
73,938 vs 71,628; L031 174,112 vs 172,685) and kept a panic at z; dropped.
`magnitude_squared(&self, re, im, &mut [i32; N])` fills the caller's array as
the C++ does (returning it cost the copy: L031 7,267 vs 4,863 cycles).
**Twiddle-outer loop** (2026-11-12): per stage `for pair` then `top in
(pair..N).step(full)` (each twiddle loaded once per stage; `butterfly()`
helper, `#[inline(always)]`): F411 71,627 -> 59,965, L031 172,683 -> 153,696,
flash -80/+12 B, same hashes; sweep plants (top start `pair & !1`, twiddle
index +1) fail it; panic-never 3/s/z ok. **C++ timed on the boards**: copy
of tinymind's benchmark harness in a scratch dir (board/, fw/harness.cpp,
Makefile with TM=../tinymind read-only) plus a `be_fft.cpp` backend
(`QFFT1D<256>`, tables and input from tests/golden/fft, hash 0xEFABBA1C
matched): F411 107,265, L031 166,833 at -O3 (image +3.3 KB over baseline incl.
1 KB input array and the 1 KB `size_t[256]` bit-reversal table). Rust 44% /
8% fewer. The static `ldr` count (Rust 116 vs gcc 42 on M0+) was a poor
predictor: the C++ was the slower one. **Constant stage sizes** (2026-11-12):
`transform` dispatches `stage::<SCALE, H>` for H = 1, 2, 4, ...,
2^30 (`if H < N`, folded; a macro over literals, since stable Rust cannot
compute const params), so offsets/strides/trip counts are immediates. L031
static 153,698 -> 117,640 (opt 3), 157,939 -> 135,233 (s); F411 59,965 ->
41,991, 53,565 -> 44,255. Code (L031): 380 -> 1,852 B (s), 1,040 -> 4,676 B
(3). Layer built at run time (bench feature `fft-runtime`, black_box tables):
L031 138,456 (3) / 141,600 (s), F411 45,619 / 43,864. C++ matrix in the
scratch harness (gcc 13.2.1, prefetch on): const object -O3 F411 107,292 L031
166,833; -Os 113,125 / 143,245; run-time object -O3 104,509 / 152,747; -Os
115,202 / 142,482; the sweep's two-tone signal changed no C++ timing by more
than 27 cycles. gcc -O3's code for the const object is generic (no unrolled
stages, no constant twiddles; per-stage __udivsi3 for the stride): the
"gcc specialises a constant FFT object" explanation does not hold here.
**Correction (same day): those C++ -O3 figures were an unlucky caller.** gcc's
register allocation of the same stock loop depends on the function `forward`
is inlined into: in the harness's `be_invoke` (global arrays) a 184 B loop with
10 [sp] loads, 3 stores, 2 literal loads per butterfly (158,603-166,833); a
noinline `(int16_t*, int16_t*)` function 193,277; noinline `Scratch&` 158,224;
a processing function that copies the input into a `Scratch&` then calls
forward (`fw/be_fft_app.cpp` in the scratch harness) a 138 B loop with 4 [sp]
loads, 0 stores, 0 literal loads: 103,492 incl. a 1,861-cycle copy (F411
84,200 incl. 1,278). With a prep pass in that function 114,315 at -O3 and
176,393 at -Os. Not alignment (-falign-loops=8/16: 3%), not -std=c++14
-ffreestanding, not data. Best C++ now quoted: -O3 L031 ~101,600, F411
~82,900; -Os L031 142,482 (first harness, run-time object; ~152,200 in the
processing function), F411 ~85,200 (processing function). Rust vs best:
L031 +16% at 3, -5% at s; F411 about half. Staged C++ in the processing
function: -O3 L031 ~97,700 (only -4%), F411 ~63,200 (-24%); -Os L031 ~166,000
(+9%), F411 ~85,300. Rust's L031 loops still reload the clamp bounds from the
literal pool (13-34 per loop) and spill: that is the remaining gap.
**Saturation skip** (same day): in the scaled butterfly, if both products fit
in i16 (`fits_i16`: `((v >> 15) + 1) as u32 <= 1`, immediates only), all four
halved sums fit (top+t in [-65536, 65534], top-t in [-65535, 65535]) and are
stored with `as i16`; otherwise the saturating path. `const SKIP_SATURATION =
cfg!(not(target_has_atomic = "32"))` (the only cfg differing between thumbv6m
and thumbv7em; ARMv6-M has no ldrex/strex): L031 static 117,640 -> 91,430
(3), 135,233 -> 96,784 (s); run-time layer 97,221 / 98,389; F411 unchanged
(ungated it cost 41,991 -> 48,363 at 3 and 44,255 -> 59,420 at s: ssat is one
cycle). M0+ code 1,852 -> 2,056 B (s), 4,676 -> 3,808 B (3). vs best gcc on the
L031: -10% at -O3 (101,600), -32% at -Os (142,482). `transform::<SCALE, SKIP>`
is pub(crate) so the host checks both: unit test
`saturation_skip_changes_nothing` (lengths 2-1024, random samples/twiddles at
three scales; plants: skip formula `+ 1`, check `>> 16` fail it) and Kani
`fft_saturation_skip_is_exact` (one butterfly, every input, 21 s; compare
elementwise, array `==` is a memcmp loop that needs more unwinding; the `>> 16`
plant gives a counterexample). The host sweep runs SKIP = false; QEMU's M0
sweep runs SKIP = true against the C++ golden (247 lines match). Inverse
(unscaled) keeps the saturating path: top +- t can overflow even with t in
range.
Dropped: `(v >> 15) + 1 <= 1` saturation (LLVM folds `as i16` round trips
back into the clamp; the shift form kept constants out of the M0+ loop but
was no faster there and lost `ssat` on the F411: 85,251), real outputs before
imaginary (F411 -4%, L031 +4%), constant stages for H <= 8 only (141,374 at s
for 764 B less). Bit reversal (reverse-carry, no table) ~9,300 cycles on the
L031; a u16 table would cost 512 B at N=256. Plants (start `pair & !1`, step
2H + (H >> 7), stride + (H >> 6)) fail the sweep. Kani FFT proofs, panic-never
3/s/z, QEMU all pass. Calibration: `build_fft_twiddles::<N, HALF>() ->
FftTwiddles { cos, sin }`: `-TAU * k / N` (TAU == the C++ literal as f64), `round()` = lround,
clamp to i16; matched glibc's cos/sin output on the first run. Checked by
`tests/fft_sweep.rs` (golden from `scripts/cpp/fft_sweep.cpp`, UBSan+ASan
clean, identical at -O1 and -O3; N = 2..1024: tables in lines of 16, 9 signals
(impulse, offset impulse, dc, tone, two tones, random, rails, all -32768,
32767/-32768) x {input, mag of input, forward, mag, inverse(forward), inverse}
on built and on random twiddles (-32768 included)); matched on the first run.
Twelve plants each fail it (no >>1 in one stage, sin sign, saturate before
shift, bit reversal off by one, builder trunc, magnitude wraps, inverse
missing final negate, rounding q15, unscaled path wraps, scaled path no
saturation (only from line 55), stride off, no clamp at 32767). Device: bench
`sweeps` reads the tables from the golden (`twiddles ` lines); bench `fft`
(N=256 forward on the random signal; tables and expected hash written by
bench/build.rs from the golden). panic-never: N=2 and N=256
**QRFft1D** (2026-11-15, tinymind #281 at `7336296`): `QRFft1D<'a, N, HALF>`
(same fields and tables as QFft1D; `BINS = HALF + 1` assoc const; methods
generic over `BINS` with `const { check::<BINS>() }`, a wrong length is a
post-mono error, compile_fail doctest). Output arrays double as the inner
work space: `split_first_chunk_mut::<HALF>()` + `first_mut()` for the
Nyquist bin (Option, never None). Load fused with the first stage `(a +- b) >>
2` (plain `as i16`, exact: Kani `rfft_first_stage_fits`); bit reversal of the
packed index by reverse-carry over HALF/2 (rev(2m) over log2(HALF) bits =
rev(m) over one fewer; rev(2m+1) = that + HALF/2). Remaining inner stages are
QFft1D's: `stage`/`run_stages` became free fns over buffer length L and table
length T (stride T/H; QFft1D L=N,T=HALF; QRFft L=T=HALF, FIRST=2), with the
same SKIP_SATURATION. Split = C++ `qrfftSplitBin` (`split_bin`), no halving;
N=2 halves DC/Nyquist (edge shift). **Inlining trap:** after the refactor LLVM
inlined `QFft1D::transform` into the bench's main: L031 91,430 -> 103,209,
F411 41,991 -> 43,604, +4 KB; `#[inline(never)]` on `transform` restores
master's bytes and cycles exactly (run_stages never-inlined instead: 91,807 /
42,015). `forward_impl` is `#[inline(never)]` too. Boards (`fft` workload now
also runs QRFft on the signal's real part, hash 0x316EE142 from the golden's
`rfft` line): F411 23,083, L031 55,823 at opt 3 (QFft1D 41,989 / 91,426 in
the same image); opt s 27,124 / 60,428 (QFft1D 44,241 / 95,758; master's
image 44,255 / 96,784); code L031 3,524 B (3), 2,208 B (s); fft workload
text L031 21,692 (3, baseline 12,436), 12,884 (s, baseline 7,276). C++ x86
said 2.3-2.4x; on the boards 1.8x / 1.6x. C++ QRFFT1D not timed on the
boards. Sweep: each signal's real part through QRFft (forward + magnitude
hashes, `n=N <label> rfft signal=...` lines, no new rng draws so the 247 old
lines are unchanged; 427 lines, UBSan+ASan clean, identical at -O1); matched
first run. Plants failing the sweep: odd sign, mirrored-bin twiddle, Nyquist
as a sum, N=2 halving dropped, first stage >> 1, inner stride (FIRST=4),
even/odd swapped, j1 = j ^ 1, split loop short; split without saturation
passed it (unreachable with built tables), so unit test
`rfft_split_saturates` (values from C++ qrfftSplitBin). Also
`tests/fft_sweep.rs::rfft_is_close_to_the_exact_dft` (C++ test bounds: 2
log2 N + 1 LSB vs f64 DFT/N, log2 N vs QFft1D, N=4..256; DC/Nyquist/impulse);
the end-halving layout fails it (N=64, 70 LSB). Unit tests: N=2 exact,
skip/no-skip identical. Kani: `rfft_forward_never_panics_4`, `_8`,
`rfft_first_stage_fits` (an i16 first-stage plant fails). panic-never N=2, 8,
256 at 3/s/z.

## `src/int8/int4.rs` (re-exported from `int8`)

C++ source: `cpp/qint4.hpp` (tinymind #299, #306, #307; v19.0)

2026-11-25 at `cf3e9ef`. `QDenseInt4<'a, IN, OUT, PACKED>` (forward returns
`[i8; OUT]` like `QDensePerChannel`), `QConv2DInt4<'a, C, KH, KW, F, PACKED,
SH, SW, PT, PB, PL, PR>` and `QDepthwiseConv2DInt4<'a, C, KH, KW, PACKED, ...>`:
`weights: &[u8; PACKED]`, `PACKED == (n + 1) / 2` in the inline const assert
(the one const param stable Rust cannot derive). `pack_int4::<N, PACKED>`,
`unpack_int4(&[u8], index) -> Option<i8>`, `int4_packed_bytes`,
`INT4_UNPACK_MAX_WEIGHTS` (1024 = C++ `TINYMIND_INT4_CONV_UNPACK_MAX_BYTES`).
Unpacking into the nested int8 weight array is expressible on stable (no
`F*KH*KW*C` arithmetic: the nesting is the size), so layers up to the
threshold unpack onto the stack in a `#[inline(never)]` fn and delegate to
`QConv2DPerChannel` / `QDepthwiseConv2D`; larger ones run a tap-by-tap
packed path (padding taps skipped: zp - zp contributes 0). C++ depthwise
always unpacks per channel; ours uses the same threshold (results identical).
Sums wrap in i32 as the int8 layers'. `calibration::quantize_int4_per_channel
<C, N>` (f32 max |w| / 7, lround on the double quotient, clamp -7..7). No SMLAD
speed-ups (no `unsafe`); not timed yet. Checked by `tests/int4_sweep.rs`
(golden from `scripts/cpp/int4_sweep.cpp`, UBSan+ASan clean, -O1 = -O3): 6
dense shapes (odd rows), 7 convs (3 unpack, packed via the C++'s patch,
patch-odd, rows-odd (window 135 > 128) and one-row paths), 2 depthwise (unpack;
C=40 5x6 = 1200 weights packed on our side), pack/unpack all 16 values both
nibbles + odd length + out of range, quantize incl. a zero channel and ties;
every layer also == the int8 layer on unpacked weights (`same=1`, both
sides). Matched first run. Plants that fail it: nibbles swapped, no sign
extension, padded tap not advancing k, depthwise taps transposed, trailing
nibble 15, ties to even, threshold 1200, dense zp dropped. panic-never: dense
64x16 and 3x3 (odd), conv 288 weights (unpack) and 1296 (packed, strided,
padded), depthwise 144 and 1296; planted `packed[k / 2]` fails the link. Kani
`mod int4`: nibbles sign-extend (spec via `<< 4 >> 4`), dense 3x2, conv
(conv_never_panics' shape), depthwise 2 channels (unwind 5); planted OOB
`packed[(k + 1) / 2]` fails dense.
## `src/int16x8/`: one implementation for `i64` and `i32` sums (2026-12-30)

`src/int16x8.rs` is the module's page and its re-exports. The code is in `requantize.rs`,
`dense.rs`, `conv.rs`, `pool.rs`, `add.rs` and `activation.rs`. The weight layers take their
requantizer as a type parameter `R: LayerRequantizer` (sealed), which decides the type of the
biases and how a sum becomes an output: `Requantizer` (`i64`, wrapping, then `settle` for the
biases beyond 2^62) or `Requantizer32` (`i32`, the exact total held). `acc32` is five aliases
with `Requantizer32`; the copies it held are gone, and its layers got the gathered and 2x2
paths. The int16 pools call the int8 pools' passes (`PoolValue`: `i8` or `i16`, with each
type's `MAX_TAPS`). The sections below predate this; the arithmetic did not change.

**Borrow the requantizer in `conv2d`, copy it in `dense`** (three boards, digits 16x8):

| | F411 | L031 | H753 |
|---|---|---|---|
| before | 317,503 | 858,766 | 155,954 |
| copied in both | 357,023 | 895,619 | 171,509 |
| borrowed in both | 316,054 | 858,992 | 155,155 |
| as it is | 309,951 | 851,536 | 156,632 |

Text on the F411: 30,420 / 24,660 / 30,404 / 27,396 B. With a copy LLVM stops unrolling the
convolutions' constant weights. Looking the bias up once per filter pair instead of once per
output changed nothing. int8 images: the same size and cycles (KWS within 7 cycles).
The `acc32` convolutions now take about 1.2 KB of stack for their two gathered windows (3x3x4
to 8, thumbv7em at 3: 152 -> 1,376 B). Pools on the host, 32x32x16: the global average takes
twice as long (channel by channel, 1.15 -> 2.35 us), the padded 3x3 maximum a ninth.

## `src/int16x8.rs`, `src/int16x8/{calibration,softmax_tables}.rs`

C++ source: the int16 paths of `cpp/qaffine.hpp` (`Requantizer<int64_t, int16_t>`), `qdense.hpp`, `qconv2d.hpp`, `qdepthwiseconv2d.hpp`, `qpool2d.hpp`, `qadd.hpp`, `qactivations.hpp` (`qApplyLUT16`, `buildQLUT16`, sigmoid/tanh 16), `qsoftmax_fixedpoint.hpp` (`QSoftmaxInt16`, `populateTFLiteLUT16`, `buildQSoftmaxInt16Params`), `qsoftmax16_tables.hpp` (tinymind #300, #303-#305, #308; v19.0)

2026-11-25 at `cf3e9ef`. Dan's call (2026-11-25): a new top-level module
`int16x8` with the C++/int8 names inside it, not generic int8 layers (struct
literal inference break) and not suffixed types. `Requantizer` (i64 -> i16):
the C++'s 32-bit-halves algorithm is `floor((x * m16 + 2^(t-1)) / 2^t)`
saturated to i32, written directly in i64 (product < 2^62); clamps acc to
+-2^47 and shift to -14..=47 as the C++; then rail +-2^30, zp, two-`if`
clamp. `Requantizer32` = the int8 requantizer's arithmetic with i16 bounds,
for `QAdd` (C++ `Requantizer<int32_t, int16_t>`). Layers: `QDense`,
`QDensePerChannel`, `QConv2D`, `QConv2DPerChannel` (one `conv_layer!` macro
over a shared tap-by-tap `conv2d`), `QDepthwiseConv2D`, `QMaxPool2D`, `QAdd`
(+ sealed `int16x8::Tensor` for i16 arrays; saturating_shl like int8),
`apply_lut` (`LUT_SIZE` 513, slope wrapped to i16 as TFLite), `QSoftmax`
(`forward::<N>`, N 1..65536, tables `softmax_tables::{EXP, RECIPROCAL}`
extracted by `scripts/extract-luts.py` from qsoftmax16_tables.hpp; CI's LUT
step diffs both files; `calibration::build_softmax_luts` = TFLite's
LUTPopulateInt16 and a unit test checks it equals the constants: glibc exp
matched). Straightforward loops, i64 sums wrapping (Kani found bias + dot
overflowing for any i64 bias; the C++ is UB there); no SMLAD.
**Tuned 2026-11-25** on the digits 16x8 model (F411 517,458 -> 408,880,
C++ -O3 scalar 452,807; L031 1,122,048 -> 854,511, C++ 853,668), each step
result-identical: `SUM32_TERMS` = 255 products (|(x - zp) * w| <= 65,535 *
128 < 2^23) summed in i32 (`dot32`, `dot` in i32 chunks); `Requantizer::scale`
uses `i32::try_from(acc)` for a 32x32 -> 64 product (smull); conv windows
<= 255 taps gathered once per pixel into `[i16; 255]` (padding = zp) + one
`dot32`/`dot32_zp0` per filter (larger windows tap by tap); depthwise
windows <= 255 look each tap up once per pixel into `[i32; C]` sums;
`QAdd` (int16): `FastAddInputWide` ported (one nudged 32x32 -> 64 per input;
`half` = shift for TFLite's exactly halved input; three loops; reference
loop otherwise; `add_elements` `#[inline(never)]`); ARMv6-M only
(`SPLIT_MULTIPLY = cfg!(not(target_has_atomic = "32"))`):
`Requantizer::scale_split` (r = 16-bit multiplier < 2^15, acc = ah 2^16 + al,
(A + 2^(t-17) + (B >> 16)) >> (t - 16), t = 15 + shift in 16..=47). F411
per layer (profiled copy): stem 112,077 -> 86,903, c2 284,660 -> 223,954,
add 80,034 -> 34,912, depthwise 25,970 -> 6,221, pointwise 42,068 -> 40,026,
fc 18,891 -> 14,582. The zp-0 dot alone: L031 -3k; the split requantizer:
L031 1,016,150 -> 854,511. Unit tests: `fast_add_input_equals_reference`
(43 parameter sets x every int16 input; plant: no negative nudge),
`split_scale_equals_scale` (shifts -16..50 x 40 multipliers x 200 accs;
plant: high round 2^(t-16)), `conv_paths_equal_direct_sum` (gathered and
tap-by-tap vs an i64 sum; plants: padding 0, a skipped kernel row); the M0
QEMU sweep (`sweeps-b`) runs the split path (the same plant fails it). L031
16x8 image 32,648 B: 120 B under 32 KB. An i8 `forward` before/after
alignment-only change of the plain image moved 470k -> 489k once (the
FastAddInput step alone, profile said faster): F411 layout effects.
Pointwise not a separate type (a 1x1 `QConv2DPerChannel`). `calibration`:
`build_requantizer`, `build_add` (left shift 15, as the C++ code generator's
16x8 ADD), `build_lut`/`build_sigmoid_lut`/`build_tanh_lut` (buildQLUT16, on
the knots), `build_softmax_luts`, `build_softmax`. Checked by
`tests/int16x8_sweep.rs` (golden from `scripts/cpp/int16x8_sweep.cpp`, 78
lines, UBSan+ASan clean; -O1 first differed from -O3: two draws in one C++
expression (unspecified order), now one per statement): rq64 corners x20000,
dense/conv/depthwise (trial 1 = inputs >> 9 with fine requantizers: random
16x8 accumulators mostly saturate or round an error of one away, so a
depthwise tap off by one first passed), 289-tap depthwise (C++ int64 window),
maxpool, add (16 calibrated + 8 random), lut over all 65536 inputs (2 random
tables, 4 built), softmax N 1/2/10/300 (t=7 alternating rails). Matched on
the first run. Plants that fail: acc/shift not clamped, m16 truncated,
rounding term off by one, slope unwrapped, lookup unrounded, reciprocal
recentred +1, depthwise tap +1, dot term +1, padding sides swapped, add left
shift 16, table without midpoint correction; extra i16 clamp before qmin/qmax
is equivalent. panic-never: every layer (planted `lut[x >> 6]` fails the
link). Kani `mod int16x8` (7).
**Padded max pool** (2026-11-30, `63aa6bb`): `int16x8::QMaxPool2D` gained
`PT, PB, PL, PR` (default 0, as the int8 pools in phase 1; missed then, found
when the 16x8 ONNX back end met a padded MaxPool the C++ generator emits).
Same loop, `tap(.., PT, PL)` (None in the padding), const assert
`padding_fits` (int8's, now pub(crate)) so every window has a tap. Sweep: 3
padded cases appended after softmax (old 78 lines unchanged; 81, ASan+UBSan
clean, -O1 = -O3). Plants that fail: PL/PT swapped, PT dropped, padded tap as
0. Kani `max_pool16_never_panics` (2 s; planted `x[c + PT]` fails); panic-never
3x3/2 pad 1 on 5x6 (same plant fails the link).

## `src/int8/mel.rs` (re-exported from `int8`)

C++ source: `cpp/qmel.hpp` (tinymind #296, v19.0)

2026-11-25 at `cf3e9ef`. `QLogMelSpectrogram<'a, N, HALF, BANDS, LOG_FRAC_BITS: u32 = 8>`
(HALF as QRFft1D's; `forward::<BINS>` with `const { check::<BINS>() }`: N >= 4
power of two, HALF = N/2, BINS = HALF+1 <= 65535, BANDS > 0, FRAC <= 14),
`QMelWorkspace<N, BINS>` (pub arrays, `const fn new`), `QMfcc<'a, BANDS,
COEFFS> { dct: &[[i16; BANDS]; COEFFS] }` (const assert 1..=BANDS coeffs;
panic-never's first try with BANDS 1 / 2 coeffs did not compile, as meant).
`weights: &'a [u16]` (variable total); band tables that reach past the bins or
the weights (UB in the C++) sum only what exists (`get(..).unwrap_or(&[])` +
zip/take). Arithmetic as the C++: z = (x*2^15 - a*prev)*w exact in i64, shift
in -14..=31, `z << -shift` for quiet frames, offset `(2 log2 N - 106 + 2r) <<
30`, log2 via the 33-entry Q2.30 table (pub(crate) `log2_q30`,
`natural_log_from_log2_q30`), clamps `max(floor).min(32767)` (no `clamp`,
which panics if min > max). Builders in `calibration` (std):
`build_hann_window::<N>(periodic)`, `mel_filter_weight` (pub, C++
`qmelFilterWeight`), `build_mel_filterbank::<N, BANDS, CAP>(sr, fmin, fmax) ->
Option<MelFilterbank>` (C++ returns 0 used when out of room; here None; tables
+ `weight_storage: [u16; CAP]` + `len`, `weights()` slice),
`build_dct_matrix::<BANDS, COEFFS>()`. Since tinymind #464 (2026-12-29, its
#463, found by tinymind-rattle) a one-sample Hann window is 32767, and more than
65,535 bins are refused: there 0, here a `const` assert, since `N` is a const
parameter. The sweep covers windows of 1 to 3 and the largest FFT (131,069).
`10f64.powf`/`log10`/`cos` reach glibc
like the C++: matched on the first run. Checked by `tests/mel_sweep.rs`
(golden from `scripts/cpp/mel_sweep.cpp`, 269 lines, UBSan+ASan clean,
identical at -O1/-O3): N 4/64/128/256/512/1024, bands leaving 7 empty
(n128-narrow), FRAC 0/8/14, floors -32768..32767, symmetric window once;
10 integer signals (no libm) x pre-emphasis 0 / 31785 (/ -32768 with prev
32767, / 1 with prev 1 = tiny silent frame for the negative block shift); two
random-table configs (rand16 has w[0] = 100 so pre 1 gives a frame below 2^14
in Q8; in Q14 it hit the floor and hid the shift). Plants that fail it: block
shift -13, pre-emphasis from x not prev, no interpolation, log truncated,
weights not advancing, floor dropped, MFCC truncated, offset -105, symmetric =
periodic, DCT row 0 scaled as the rest, `z << (-shift - 1)`. Equivalent or
unreached (pass): mel_to_hz via `exp(x ln 10)` (ulps never flip a rounded
weight), band edge `> 1` instead of `> 0`, weight clamp 65534 (no weight
rounds to exactly 1/65536 or 65536 in these configs). panic-never N=4 (2
bands) and N=256 (32 bands), a short weights slice; planted `LOG2_TABLE[x >>
58]` fails the M0+ link. **Tuned 2026-11-25:** y = x * 2^15 - a * prev formed in i32 (range
[-2^31, 2^31 - 2^15], exact; `wrapping_sub` only matters at -2^31) so z = y
* w is one 32x32 -> 64 multiply: features log-mel F411 49,183 -> 43,645
(C++ 46,878), L031 197,936 -> 156,410 (185,172); same hashes; plant `<< 14`
fails the mel sweep. Kani `mod mel`: `log2_q30_brackets`,
`natural_log_never_overflows` (|arg| < 200 << 30), `log_mel_never_panics` (N=4,
every field symbolic, unwind 6).

## `src/int8/features.rs` (re-exported from `int8`)

C++ source: `cpp/qfeatures.hpp` (tinymind #392, #394, v27.0)

2026-12-19 at `d122c96`. `QTimeStats<N, FRAC_BITS: u32 = 8>` is a unit struct
with an associated `forward(&[i16; N]) -> QTimeStatsResult` (nothing to hold);
`QBandEnergies<'a, N, HALF, BANDS, LOG_FRAC_BITS: u32 = 8>` as
`QLogMelSpectrogram` (same `QMelWorkspace`; the C++ alias `QSpectrumWorkspace`
was not ported), `forward` returns the `QSpectralSummary`. `bands_from_edges`
is a `const fn` outside `calibration` (integer only, no std); the edge
builders are in `calibration`, `build_log_spaced_band_edges` gives `None`
where the C++ leaves the precondition to the caller. Bands and summary range
past the bins (UB in the C++) sum what exists.

The C++'s U128 and SignedSum128 are `u128`/`i128` here: every term of a3/a4 is
below 2^121. `NARROW_PRODUCTS` picks the 32-bit power sums on ARMv6-M
(`target_has_atomic`, `tinymind_armv6m_paths`), as the C++'s
`TINYMIND_FEATURES_NARROW_PRODUCTS`. Divisors are `NonZeroU64` or
`checked_div`, so no panic path depends on inlining. `isqrt64` is the C++'s
(core's `u64::isqrt` is the oracle in its unit test).

Checked by `tests/qfeatures_sweep.rs` (golden from
`scripts/cpp/qfeatures_sweep.cpp`, 503 lines; -O1 ASan+UBSan with the narrow
form = -O3 wide; matched on the first run, both shapes) and on device in
`sweeps-b` (the `stats` and random-table lines, 240+). 26 plants: 24 fail it.
Not caught: `0x3FFF` for the narrow split mask (host takes the wide form; the
unit tests catch it, and QEMU m0 `sweeps-b` alone fails on it), and no pull
from the top in the log-spaced edges (unreachable: geometric edges are convex,
so the last gap is at least one bin). A 30-bit ratio passed until the 40
sparse-impulse windows (kurtosis near N in Q14) were added.

## `src/int8/anomaly.rs` (re-exported from `int8`)

C++ source: `cpp/qanomaly.hpp` (tinymind #297, v19.0)

2026-11-25 at `cf3e9ef`. `QKMeansAnomaly<'a, F, K> { centroids: &[[i8; F]; K],
inv_radius_sq: &[u32; K], feature_weight: Option<&[u16; F]> }`,
`QDiagGaussianAnomaly<'a, F, K> { means, precision: &[[u32; F]; K], bias: &[i32;
K] }`, `QKMeansAnomalyTrainer<F, K>` (`const fn new`, `Default`; C++ index
getters became whole-array getters `learn_counts`, `calibration_counts`,
`centroids`, `feature_weights`; `reset` keeps cap and weighting as the C++).
`check::<F, K>()` = C++ static_asserts (F, K > 0, F <= 65536). Sums the C++
does in unsigned wrap (`wrapping_add`); UB made total: `rounded_divide` b <= 0
-> 0 and saturating on i32::MIN; a calibration count wrapped to 0 leaves the
radius (checked_div); freeze's `numerator*256 + d/2` wraps as the C++
unsigned. Host builder `calibration::build_diag_gaussian_anomaly(&[[f64; F];
K], &[[f64; F]; K], &[f64; K], scale: f32, zp, floor) -> Option<(means, precision,
bias)>` (lround -> `round() as i64`, saturating where the C++ is UB). Checked by
`tests/qanomaly_sweep.rs` (golden from `scripts/cpp/anomaly_sweep.cpp`, 138
lines, UBSan+ASan clean, -O1 = -O3): direct k-means (inv 0 / MAX / small <
1024 so d2 > 2^32 still scores below MAX / any; weights null or random or
65535), trainers 1x1, 4x3, 7x2, 32x8, 600x2 x 9 runs (caps 65535/0/5/40,
weighting on/off, K/2 samples only, calibrate-before-learn, learn after
freeze, run 8 a constant stream: every distance ties, residuals 0 -> weight
65535), feature 1 never moves (weight 65535 path), with F >= 512 feature 0
spread 127 and the rest 1 (weight < 0.5 -> clamp 1); gaussians direct (incl.
precision MAX, bias MIN) and built from random fits (variances under the
floor, floor 0.0001). Matched on the first run. Plants that fail it: division
toward zero, large-distance form dropped (needed the small inv), settled >= 9,
radius floored, Gaussian not rounded, weight clamp at 0 (needed F = 600),
`<=` ties in learn and calibrate (needed the constant stream), cap `<=`, zero
residual -> 1, bias without scale^2, means truncated. **Plant script trap:**
restoring a file with `mv` from a `cp` backup gives it an mtime older than the
last build, so cargo keeps the planted binary; `touch` after restoring.
panic-never F/K 1/1 and 32/8 (planted unchecked `count[seeded]` fails the
link). Kani `mod anomaly`: `normalize_distance_is_exact` (u128 spec, d2 <
2^48), score and Gaussian never panic, `trainer_learn_never_panics` (2x2) and
`trainer_calibrate_never_panics` (1x1, 177 s: the freeze's u64 divisions;
2x2 learn-or-calibrate took 339 s), both from `any_state()` (a cfg(kani)
constructor with every field symbolic), `trainer_step_stays_between`. A
functional `rounded_divide` proof was dropped (395 s even bounded).

**Full-covariance Gaussian** (2026-12-12, tinymind #375 at `270fa67`,
step P1 of the v26.0 plan). `QGaussianAnomaly<'a, F, K, W> { whitening:
&[[i16; W]; K], offset: &[[i32; F]; K], shift: &[u8; K], bias: &[i32; K] }`:
`W` is a const param (`F * (F + 1) / 2` is not expressible; const assert, as
int4's PACKED); F <= 255 const-asserted (the C++ static_assert). Score as
the C++: row sums in i32 wrapping, z = acc - o in i64, `(z * z).min(2^54)`,
`(sum >> (s - 1)) + 1 >> 1` with `checked_shr` (a shift >= 65, outside the
contract, gives 0; the C++ would be UB), best of quadratic + bias clamped to
i32. **Two rows per pass** on Armv7-M (`TWO_ROWS = cfg!(target_has_atomic =
"32")`, as fft/int16x8): rows i and i + 1 share each x load. Features bench
F411 6,113 -> 5,332 (C++ 5,683), H753 2,801 -> 2,501 (C++ 2,417); on the
L031 the pairs spill (12,678 vs one row 12,039; C++ 12,153), so ARMv6-M
keeps one row. An index-range row (`get(start..=start + i)`) instead of
`split_at_checked` was worse (6,316 / 2,977). `score_rows::<TWO>` is
pub(crate); unit test `full_gaussian_row_forms_agree` (F 1, 2, 5, 32, 33,
big tables that cap and saturate) fails on three plants (pair's last term
dropped, a1 with row i's offset, one-row rows misaligned). Builder
`calibration::build_gaussian_anomaly::<F, K, W>(means, covariances, weights,
scale, zp, reg) -> Option<(whitening, offset, shift, bias)>` (Cholesky of
Sigma/scale^2 + reg I, W = L^-1 by forward substitution, s from 30 down to 4
while round(max |W| 2^s) > 32767; None on a non-positive pivot or s < 4;
pow2 via `from_bits`). Sweep: `fullGaussians<F, K, Trials>` appended to
`scripts/cpp/anomaly_sweep.cpp` (1x1, 2x1, 3x2, 8x3, 32x1 with 6 trials,
255x1 with 3; trials 0-2 direct (shift 0, shifts past 32, rail tables, bias
INT32_MAX), 3-5 built (huge means, a rank-1 unregularized covariance the
builder refuses for F >= 2)); golden 138 -> 186 lines, ASan+UBSan clean,
-O1 = -O3, first 138 unchanged; UBSan first flagged a shift of 76 in the
C++ score (sweep shifts kept <= 64). Matched on the first run. Plants that
fail it (8): no cap, truncating final shift, shift 0 halved, log-det
without scale^2, offset without zp, shift 2s - 6, forward substitution from
j + 1, offset clamp 2^31. Device (`sweeps-b`) skips the built trials'
lines (`fullgaussian ` trials 3-5). Kani `full_gaussian_score_never_panics`
(5 s), `full_gaussian_score_rounds_and_caps` (15 s; F = K = 1, i128 spec;
the no-cap plant fails it). panic-never `int8_full_gaussian::<1,1,1>` and
`<32,2,528>` with shift 200 (a planted index past the bias array fails the
M0+ link at s). vibration_anomaly: fullcov detector (reg 0.01; the
features sum to ~0) and the seed argument; compare-with-cpp runs seeds 11
and 13 (byte-identical but the masked trainer line); CSV 477 KB now.

**Reconstruction error** (2026-12-19, tinymind #396 at `e341404`, v28.0).
`QReconstructionError<T = i8> { multiplier, input_zero_point,
output_zero_point }`, T the sealed `ReconstructionValue` (i8, i16; C++
`ReconstructionTraits`). C++ `score(x, y, n)` -> `score(&[T], &[T])` (common
length), `score(sum, count)` -> `score_sum`, `squaredError` ->
`squared_error`. i8: e in Q4, i32 product (wraps outside the documented
multiplier range [1, 2^23]), score Q8 steps; i16: whole steps, i64 product.
Root is `features::isqrt32` (C++ moved it to `tinymind_isqrt.hpp`). Builder
`calibration::build_reconstruction_error -> Option` (f64, half up; ratio
[2^-21, 8]; C++ returns bool and leaves the model alone). Sweep: int8/int16
at n = 1, 7, 64, 784, `score(sum, count)` edges, builder lines (host only:
the device sweep skips `reconstruction build `; float edge pairs through
`from_bits`, since `next_up` is 1.86). Golden 186 -> 346 lines, old ones
unchanged. Plants, all caught: i8 and i16 rounding dropped, SCORE_SHIFT 7,
`>` for `>=` at saturation, zero points swapped, count 0 saturating, i16
square in 32 bits, builder flooring, its upper bound exclusive, builder in
f32. Kani 3, panic-never `int8_reconstruction`, fuzz `train` configs 37-38.
**Long inputs** (2026-12-25, tinymind #425): C++ `squaredError(x, y, n, total)`
-> `add_squared_error(total, x, y)` (`squared_error` = from 0), held at
`u64::MAX`; more than `SAFE_COUNT` values (i8 2^33, i16 2^25) take a cold block
loop, tested through its own `block` argument. `score(sum, uint64 count)` ->
`score_total` (`score_sum` keeps its u32 for semver): beyond u32 counts halve
sum and count together, a total at `u64::MAX` scores 65535. Golden 346 -> 362
lines (`total trial=`).
**Small limits** (2026-12-25, tinymind #429, `624f2d3`): the k-means trainer
stops its two measurements at `SAFE_SAMPLES` = `u32::MAX / F`. The C++ template
parameter `MaximumSamples` is not ported: a const parameter whose default
depends on `F` is not possible in Rust, and one without a default would break
callers; the tests pass a smaller limit to the private `learn_up_to` and
`calibrate_up_to`, with the numbers the C++ trainers give. The inverse FFT
negates with `saturating_neg`; `fomo_to_pixels` multiplies in 64 bits. The
Gaussian's out-of-range offsets and shifts and the reconstruction error's
fields already gave the C++'s new results.

**Least variance** (2026-12-31, tinymind #481, `6ea6bb5`): `freeze` raises each residual sum to
`residual_count * 5461` (1/12 LSB^2) before the total. Found through a reader's comment on stuck
sensors: a constant feature got weight 65535. Golden: 18 lines changed (run 8, a constant
stream, and trainers with a feature that never moved); the vibration example is the same. The unit test
`a_constant_feature_counts_as_varying_by_the_rounding` has the C++'s numbers.

## `examples/logmel_vibration.rs`, `examples/vibration_anomaly.rs` (+ `examples/common/{logmel,vibration}_driver.rs`)

C++ source: `examples/logmel_vibration`, `examples/vibration_anomaly` (tinymind #296, #297)

2026-11-25 at `cf3e9ef`. Feature `std`. Both draw from `std::mt19937` +
`std::normal_distribution<double>`: `std_random.rs` gained `canonical_f64`
(libstdc++ `generate_canonical<double, 53>`: two draws, `(lo + hi*2^32) /
2^64`, 1.0 -> nextafter) and `NormalF64` (Marsaglia polar, the second value
saved for the next call, `ret * stddev + mean`); checked against g++ 13
libstdc++ on 35 values incl. 20,001 draws (bit patterns), matched first try.
Signals use glibc sin/cos/pow/fmod (`%` on f64 = fmod) in the C++ expression
order; compare-with-cpp builds both with `-ffp-contract=off` (as har/airq/gas).
All outputs byte-identical on the first run, except by design the
`vibration_anomaly` stdout line "k-means trainer N bytes": C++ 1264 (field
order + padding), Rust 1248 (rustc reorders); the golden test substitutes it,
compare-with-cpp masks it with sed. Large CSVs pinned by length/lines/FNV-1a
in the golden tests (logmel 183 KB + 69 KB, vibration 390 KB); committed:
stdout + small CSVs. Plants that fail: feature rounding +15, AUC ties not
halved, normal's saved value dropped, error bucket rounded; `previous_sample`
off by one passes (pre-emphasis is 0 in that example: equivalent). Plots:
`scripts/plot-examples.py` `logmel`/`vibration` = tinymind's two plot.py.
Site pages `docs/logmel.md`, `docs/vibration.md` (nav 12, 13).

## `examples/vibration_faults.rs` (+ `examples/common/vibration_faults_driver.rs`)

C++ source: `examples/vibration_faults` (tinymind #393, v27.0), 2026-12-19 at
`d122c96`. Feature `std`. The machine's parameters are drawn in the C++
constructor's order (`canonical_f64`), which the `let`s in `Machine::new`
keep; signals as in vibration_anomaly, 4 pi phase wrap. `Classifier<F, W>` is
generic over the feature count, with `W` spelled through `triangle()`.
`hz_to_mel`/`mel_to_hz` became public for the band edges (C++ `qmelHzToMel`,
`qmelMelToHz`). All four outputs byte-identical on the first run, five fleets
and fleet 11 alone. Goldens: stdout, summary and confusion of both runs; the
3.4 MB per-frame CSV (the first fleet's in both) by length/lines/FNV-1a. One
fleet runs in the debug tests (13 s); the five are `--ignored`, run in
release by CI. Plants that fail: ties to the last class, the baseline
truncated, regularization 1/11, mel_to_hz's constant. Plot:
`vibration_faults` in plot-examples.py = the C++ plot.py.

`QBandEnergies`'s summary and `QGaussianAnomaly`'s square were reworked after
the board run (bench.md, 2026-12-19): `spectral_moments` (running totals from
the last bin down) and `capped_square_as::<HALVES>` (ARMv6-M). Unit tests
compare each with the definition; plants (first_bin term dropped, total not
subtracted, ties upwards, last bin left out, cap at 2^26 or 2^28, cross term
once) each fail them. Kani `capped_square_from_halves_never_panics`; its
equality with the 64-bit product did not finish in 500 s.

## `examples/kws_cortex_m_int8.rs`, `examples/common/kws_int8_driver.rs`, `examples/common/std_random.rs`, `scripts/cpp/kws_int8_dump.cpp`

C++ source: `examples/kws_cortex_m_int8/kws_cortex_m_int8.cpp`

Feature `std`. Draws from `std::mt19937(42)` + libstdc++'s `uniform_real_distribution<float>` (`std_random.rs`: GCC 13's `generate_canonical<float,24>` is one draw, `float(u) / 2^32`, then `u * (b - a) + a` in f32; x86-64 has no FMA by default, but g++ 15 on CI's Ubuntu 26.04 targets FMA and contracts it, moving three depthwise scales by an ulp: the dump is built with `-ffp-contract=off`). Since tinymind #255 (ported, `TINYMIND_REF` 1389e8f) each layer's activation scale is fitted from a float reference forward pass over 32 calibration inputs (`RangeObserver`, `affine_params_symmetric`); the float sums follow the C++ loop order exactly. The C++ stdout starts with host-ns timings, so the check is a dump: `kws_int8_dump.cpp` `#define main`s and `#include`s the example source unchanged, captures its cout, prints input, weights, requantizers and every layer output, then the stdout from "Logits (int8" on; `tests/kws_int8_golden.rs` compares the driver's `dump()` plus that report. Two plants (31 calibration inputs; observer starting at 0) do not change this model's output, so `RangeObserver` has unit tests. Rust weight_bytes differ only for max pool (ZST 0 vs C++ 1). Planted defects (f64 distribution, per-channel scale off, transposed dw kernel, per-tensor dw requantizer) each fail it

## `examples/int8_xor.rs`, `examples/common/int8_xor_driver.rs`

C++ source: `examples/pytorch_quant/xor/xor_quant.cpp`, `weights.hpp`

Weights and scales copied from `weights.hpp` (the goldens catch any mistake)

**Single-pixel pointwise** (2026-11-28, `pointwise_pixel` in conv.rs): for
H*W == 1 and C >= PAIR_MIN_CHANNELS, x - zp widened to `[i32; C]` once, four
filter rows per pass (acc[0..4]), remainder per output; shorter rows keep the
per-output `dot_with_zero_point` loop (measured worse on KWS's 16-in head).
MLPerf streaming wake word step 386,669 -> 285,102 on the F411 (see bench.md).
Unit test `one_pixel_pointwise_equals_dense` (vs QDensePerChannel, C 8..128,
F with every remainder, random requantizers incl. negative shifts; plants: row
1 reading row 0's weights, remainder bias index stuck, zp added: all fail).
panic-never: 1-pixel C=32 F=5 instance (both types), 3/s/z both cores. No new
Kani harness (no new arithmetic; the pointwise harnesses cover multi-pixel).


## `src/int8/conv_general.rs`, padded pools, broadcasts, concat slices (tinymind v21.0)

C++ source: `cpp/qconvgeneral.hpp` (#324), `cpp/qconvtranspose2d.hpp` (#325),
`cpp/qpool2d.hpp` padding (#321), `cpp/qadd.hpp` `QAddBroadcast` (#323),
`cpp/qmul.hpp` `QMulBroadcast` and `cpp/qconcat.hpp` `QConcatSlice[Requantized]` (#322)

2026-11-30 at `63aa6bb` (tag v21.0). `QConv2DGeneral<'a, GC, KH, KW, F, SH,
SW, PT, PB, PL, PR, DH = 1, DW = 1, G = 1>`: `GC` = C / G is a const param
(the weight array's inner size, `[i8; C / G]` is not expressible); const
assert `GC * G == C` (checked_mul), `F % G == 0`, `window_fits` on the dilated
extent. `QConvTranspose2D<'a, C, KH, KW, F, SH, SW, PT, PL>`: output size from
the output array, any `OH`, `OW` > 0. Both plain per-tap `dot_with_zero_point`
loops like the C++ (no tuning yet; the C++ says use the fast layers when they
apply), sums `wrapping_add`. Pools: `PT, PB, PL, PR` defaulted const params
on the existing types (in value position `QMaxPool2D::<2, 2>` still takes the
defaults), const assert each pad < window; unpadded keeps the old loop,
padded runs `forward_padded` (window clipped as C++ `poolWindow`, count
divisor). **The C++ padded average clamps `avg < lo ? lo : (avg > hi ? hi :
avg)`**, the unpadded two `if`s: with qmin > qmax a value below qmin gives qmin
padded but qmax unpadded. The sweep found it (3 of 15 avg lines); mirrored by
`saturate_low_first`. Written up for Dan with a repro and a tested patch
(two `if`s, as every other int8 clamp):
`~/Documents/tinymind/tinymind-rs-findings-2026-11-30/`. When it lands, drop
`saturate_low_first` and regenerate the conv_general golden. `QAddBroadcast` /
`QMulBroadcast`: same fields as `QAdd`/`QMul`, `forward<A: Tensor, B:
Tensor>` (b cycled over a, `const { broadcasts(A::LEN, B::LEN) }`; `Tensor`
gained `const LEN`, sealed so additive), reusing `QAdd::add_elements` (so the
256-element table path too) and the new `QMul::mul_elements` (`QMul` also
gained `forward_in_place[_b]`, the C++ planner's IN_PLACE_OPS has Mul).
In-place broadcast forms over `a` only (the planner needs equal sizes, so
the broadcast operand is never the target). `QConcatSlice<OFFSET>` (unit
struct) and `QConcatSliceRequantized<OFFSET> { input_zero_point, requantizer
}`: 3D `[[[i8; CI]; W]; H]` -> `[[[i8; C]; W]; H]`, const assert `CI > 0`,
`OFFSET + CI <= C`. Checked by `tests/conv_general_sweep.rs` (78 lines: 9
general, 7 transposed, 5 padded pool shapes x 3 trials) and
`tests/broadcast_sweep.rs` (102 lines: 7 add and 7 mul shapes x 6 trials
incl. N >= 256 and per-row NB, 3 concat layouts x 6; in-place forms asserted
equal to `forward` inside the sweep), goldens from
`scripts/cpp/{conv_general,broadcast}_sweep.cpp` (ASan+UBSan clean, -O1 =
-O3). Matched on the first run apart from the clamp order above. Plants that
fail: group from `f % G`, dilation dropped across, PL for PT in the transposed
rows, no stride-divisibility check, pool window one row early, divide by
area, max starting at 0, broadcast b not cycling (forward; in place via
`skip(1)`), mul b with a's zp, slice not subtracting zp, slice at OFFSET - 1,
padded clamp as `saturate`. Unit tests: `QConv2DGeneral` == `QConv2DPerChannel`
(G=1, D=1) and == `QDepthwiseConv2D` (G=C); transposed == a direct TFLM-style
scatter. Kani: `broadcast_never_panics` (215 s), `conv_general_never_panics`
(30 s), `conv_transpose_never_panics` (47 s), `padded_pools_never_panic`
(10 s; a planted `&input[ih0..ih1 + 1]` fails it). panic-never: every new
type (reachable plants in each failed the M0+ link at s; first tries with
`[2..]` of a 2-element slice were unreachable, i.e. empty, not panics).
Device: bench `sweeps-b` runs both sweeps.

## `src/int8/palette.rs` (re-exported from `int8`)

C++ source: `cpp/qpalette.hpp` (tinymind #319, v21.0)

2026-11-30 at `63aa6bb`. `Palette<'a, BITS, PACKED> { indices: &[u8;
PACKED], values: &[i8], table_stride, per_channel }` (C++ template params
`PerChannelTables`/`TableStride` became runtime fields: a const bool/stride would
add two more params to every layer and the importer writes them as literals
anyway; so the C++ `static_assert(1 <= TableStride <= 2^Bits)` has no
counterpart (a bad stride reads other tables or 0, never panics); the values slice length is not checked against channels * stride:
past the end reads 0, C++ UB). `QDensePalettized<'a, IN, OUT, BITS, PACKED>`
(forward returns `[i8; OUT]` like `QDensePerChannel`): one `BitReader` per
row (u32 accumulator, refilled a byte at a time), no buffer, so no chunking:
the C++'s 1024-byte chunked path gives the same sums (sweep case
`1100x2_b2_chunked`). `QConv2DPalettized` / `QDepthwiseConv2DPalettized`:
`DECODES_WEIGHTS` = total <= `PALETTE_DECODE_MAX_WEIGHTS` (1024 = C++
`TINYMIND_PALETTE_DECODE_MAX_BYTES`), then decode into the nested int8 array
on the stack in an `#[inline(never)]` fn and call `QConv2DPerChannel` /
`QDepthwiseConv2D`; above, tap by tap via `Palette::weight` (padding taps
skipped). C++ conv above the limit decodes one filter at a time and
depthwise reads through a random-access `WeightArray`; results identical.
`palette_fits` const assert: 1 <= BITS <= 7, PACKED == ceil(n*BITS/8).
`pack_palette_indices::<BITS, N, PACKED>` masks each index to BITS (C++
too); `palette_index(&[u8], bits, k) -> Option<u8>` (None for bad width or
past the end). Checked by `tests/palette_sweep.rs` (54 lines, golden from
`scripts/cpp/palette_sweep.cpp`, seed 0x5EED0023, ASan+UBSan clean, -O1 =
-O3): 9 dense (bits 1-7, tensor tables, strides 6/11/40 < 2^bits, 1100-wide
chunked), 5 conv (decoded general + pointwise, above the limit padded and
strided), 4 depthwise (small, 130 and 110 channels above the limit, a 2x5
kernel). CI's g++ 15.2 (Ubuntu 26.04) at -O3 -Werror flagged
`-Wstringop-overflow` in qpalette.hpp `decodeRun` (dense 12x4 b5 tensor
case, 12-byte row buffer): false positive, every write bounded; the sweep
built with `-Wno-stringop-overflow` (g++ 13 here is silent) until tinymind
#341 (`11e5b82`) added a pragma. Matched on the first run. Plants that fail it: straddle test `> 9`,
table stride as `1 << BITS`, bit offset ignored, refill `<< 7`, every filter
decoded with table 0, dense row start + 1, depthwise taps transposed (only
with the non-square 2x5 case: the first large case was square, plant passed),
large-conv index missing `* C`, pack mask `- 2`. Kani `mod palette`:
`palette_index_reads_the_big_endian_stream` (2 s, vs a bit-by-bit spec),
`palette_layers_never_panic` (97 s). panic-never: dense, conv decoded and
indexed (1,080 weights), depthwise small and 1,170, `palette_index`,
`pack_palette_indices`; 3/s/z both cores; reachable plants (`values[index]`
in `weight`, `table[reader.next()]` in `decode` and the dense row,
`&values[table..]`) each fail the M0+ link at s. Device: bench `sweeps-b` runs
the sweep. Not tuned or timed on the boards yet (phase 4: tier1 palette
workloads).
**Decoder tuned** (2026-12-01, phase 4, on the tier1 palette workload): the
bit-at-a-time `BitReader` with a bounds-checked table read cost ~26 cycles a
weight (F411 fc 68,181 vs int8 17,247). Now `decode_run::<BITS>` (free fn,
generic over BITS only, `#[inline(never)]`: inlined it was unrolled into every
layer and the L031 image overflowed; per (BITS, PACKED) it was 1.5 KB a copy)
copies the channel's table into a local `[i8; 128]` (zip over
`values.get(table..)`: the harness's 5-entry values bound Kani's loop; with
`take(1 << BITS)` Kani needed unwind 33), decodes the head one index at a
time until an index starts a byte (k % 8 == 0), then 8 indices from each
BITS bytes (u64, constant shifts), then the tail. `QDensePalettized` decodes
a row onto the stack and calls `dot_with_zero_point` when IN <=
PALETTE_DECODE_MAX_WEIGHTS (C++ decodes row chunks of that size too), else
the old row-by-row path (`forward_indexed`). fc 68,181 -> 33,588 (C++
29,507); per-element `index_at` through the local table was small (628 B)
but slow (69,326). Sweep plants that fail: group shift order, group byte +1,
tail start +1, head length (9 - k%8), table offset +1. Kani
`palette_layers_never_panic` (one proof per layer since 2026-12-26) 97 -> 142 s; planted `lut[index * 32]` fails it
and the M0+ panic-never link. panic-never gained a 1100-input dense (the
row-by-row path; planted `table[reader.next() + 64]` fails the link).

## `src/int8/weight_blob.rs` (`int8::weight_blob`, a public module)

C++ source: `cpp/qweightblob.hpp` (tinymind #320, v21.0)

2026-12-01 at `63aa6bb`, phase 5 of the v21.0 plan, option (d) as agreed:
the blob is `&[i8]` (int8 arrays borrowed in place without `unsafe`; a
flash partition is the application's own `from_raw_parts`; `blob_from_bytes`
is a `const fn` for `include_bytes!`). `WeightBlobError` = C++
`WeightBlobStatus` without `Ok` (`name()` = `weightBlobStatusName`),
`WeightBlobHeader`, `crc32`/`crc32_update` (`&[u8]`; the 16-entry nibble
table, 64 B, as the C++), `check_weight_blob(blob, layout, payload_size) ->
Result<header>` in the C++ check order, `payload`, decoders by payload
offset: `read_i32s`, `read_i32(lo, hi) -> Option`, `read_i8 -> Option`
(C++ clamps and flags; Option is the flag), `read_f32`, `read_u8s`,
`read_requantizers` (12 B: m, s, zp, qmin, qmax, pad; ok iff m >= 0, s in
-31..=31, qmin <= qmax, as the C++), `read_requantizer`, and the
array forms the generated binder uses (`i32_array`, `u8_array`,
`requantizer_array`, `view_i8`). Bytes past a payload give false/None (a
checked blob of the right layout never has them). Checked by
`tests/weight_blob_sweep.rs` (golden from `scripts/cpp/weight_blob_sweep.cpp`,
540 lines, ASan+UBSan clean, -O1 = -O3): 40 CRCs (whole and split), 300 blobs
(intact with spare bytes, a bit flipped, cut short, other layout, other
payload size, version / header size with the header CRC rewritten, announced
size past the bytes, a payload byte changed): every status reached; 200
decoder rows. First version drew `next() % 2` from an LCG whose low bit
alternates: no requantizer pair and no int8 ever decoded in range; draws
now from the high bits (`pick`). Matched on the first run. Plants that
fail: zero point from byte 9, header size unchecked, `read_i32` lower bound
exclusive. Kani `mod weight_blob` (3, see verification.md). panic-never: the
checks and decoders at a black-boxed offset, the digits blob module's bind,
forward and forward_layer (a planted `value.unwrap()` in the generated
`field` fails the M0+ link). Palette indices are copied into `Params`
(`[u8; N]`, RAM) where the C++ points into the blob: `Palette::indices` is
`&[u8]` and a `&[i8]` blob cannot lend one without `unsafe`.

**One-output depthwise** (2026-12-01, phase 6 of the v21.0 plan, tinymind
#326): with `OH * OW == 1` (const) `QDepthwiseConv2D::forward` does not fold
the zero point (`folded = bias`) and the interior arm subtracts it per tap
(`w * (x - zp)`); equal modulo 2^32. #326's SMLA four-channel path is the
C++'s Arm DSP backend (not portable without intrinsics), not ported. The
conv sweep has no one-output depthwise case (a planted `- zp + 1` passed
it; the streaming and onnx_layers goldens failed), so unit test
`one_output_depthwise_is_the_direct_sum` (3x1 C=4, 1x5 C=7, 3x3 C=16, 10x1
C=2, a negative-multiplier channel for the general path) against `bias +
sum w (x - zp)`; the same plant fails it. Kani
`one_output_depthwise_never_panics` (32 s). Board figures in bench.md.

**TFLite Micro int16 activations and softmax** (2026-12-02, phase B of the
v23.0 plan, tinymind #329 at `aeb687c`): `int16x8::sigmoid_int16` /
`tanh_int16` (C++ `qSigmoidInt16` / `qTanhInt16`; table `SIGMOID_INT16` in
`src/int16x8/sigmoid_table.rs`, extracted from qactivations.hpp by
extract-luts.py's new `sigmoid16()`), and `QSoftmax::forward_micro` (a
method, not a new type or a table field: same parameters, and a field would
break struct literals; both forms share an `#[inline(always)]`
`forward_with(.., reciprocal_table)`; `RECIPROCAL_MICRO` extracted with the
other two). Any multiplier gives the exact
result and the shift is clamped to 0..=31 since tinymind #444 (2026-12-27; found
from the conditions of rattle's sequence LSTM proof). Before, the multiplier was
clamped to i16, which was wrong for the builders' own values from an input scale
of 2.67 up (TFLM's i32 product holds up to 5.33). Multipliers past 32767 go to
`sigmoid_int16_input_wide`, out of line, so the usual path stays 32-bit. Builders behind
`std`: `build_sigmoid_int16_params` / `build_tanh_int16_params` (TFLite's
CheckedLog2 in f32 with `ln`, then the f64 doubling loop),
`build_sigmoid_int16_table` (f64 exp), `build_softmax_micro_luts`
(`populate_tflite_lut_f32`, expf). Checked by `tests/int16_micro_sweep.rs`
(golden from `scripts/cpp/int16_micro_sweep.cpp`, 900 lines, the last 134 the
#444 cases, which includes
tinymind's `unit_test/quantization/qint16_micro_golden.hpp` and prints its
inputs; the test reads them back and asserts the golden says the C++ matched
TFLM): every int16 input at 82 parameter pairs (hash + 16 samples), 78
scales' parameters, 8 TFLM activation cases, 3 TFLM softmax cases (which hit
reciprocal entries 160/294: TFLite tables miss 11/14/11 outputs), 120 random
rows. The built softmax tables are not hashed in the golden (expf differs
after glibc 2.41); the unit tests compare our builders with our constants
(glibc here: equal). Matched on the first run. Plants that fail: sigmoid or
tanh rounding term, micro using TFLite's table, input not rounded, index
off past 60000, tanh pot shift 0. `<` for `<=` in the parameter loop is
equivalent (m = 16383.5 needs a scale of 32767 / (3 * 2^k)). Kani
`sigmoid_tanh_int16_never_panic` (any input and parameters:
sigmoid >= 0, tanh >= -32767) and `softmax16_micro_never_panics` (7.6 s
together); panic-never calls all three; a planted `table[index]` fails both.
Not on the device sweeps (host test only).

**int16 average pools and `int16x8::acc32`** (2026-12-02, phase D of the
v23.0 plan, library half; tinymind #329's native 16x8 TFLite records use
`QAvgPool2D<int16_t, int32_t>`, `QGlobalAvgPool2D<int16_t, int32_t>` and,
for an int32-bias model, `QDense`/`QConv2D[PerChannel]`/`QDepthwiseConv2D`
with an `int32_t` accumulator and `Requantizer<int32_t, int16_t>`).
`int16x8::QAvgPool2D` (PT..PR defaulted, as int8) and `QGlobalAvgPool2D`:
written apart from the int8 pools (not made generic) so the int8 code and
bench images cannot move; one loop for padded and unpadded via
`pool_window` (now pub(crate)), unpadded divides by the area and clamps
with two `if`s, padded by the tap count, low-first clamp (as the C++ and
int8). `acc32` (submodule, C++/parent names, Dan's int16x8 naming rule):
`bias + sum (x - zp) * w`, the exact total held at the ends of i32 (2026-12-25,
tinymind #430; it wrapped before),
`Requantizer32`; not tuned (no consumer on the boards yet); the parent's
i64 layers untouched. Sweep: 19 lines appended to tests/golden/int16x8
(dense32 x3 incl. a per-channel 1x1 as the C++ generator writes it, conv32 x5
incl. 324 taps, depthwise32 x3 incl. 289 taps, avgpool x5 incl. padded,
global x3; three ranges incl. qmin > qmax); inputs < 2^11 and biases < 2^23
so the C++ int32 sums never overflow (ASan+UBSan clean); first 81 lines
unchanged (100 now). Matched on the first run. Plants that fail: dense zp
dropped (line 82), depthwise PT/PL swapped (91), conv bias of filter 0
(85), padded average divided by the area (95), clamp order swapped (93),
global area + 1 (98). `limit-` lines (2026-12-25): zero points and inputs near opposite ends of
int16, |weights| > 95, biases within 2^24 of the ends of i32, so sums pass it.
Kani `avg_pool16_never_panics`,
`acc32_layers_never_panic` (54 s together); panic-never: every new type.
The bench `sweeps-b` image runs the shared sweep, so these lines run on the
M0/M4 under QEMU too.

**The softmax attention's sums past 32 bits** (2026-12-25, found by rattle's
proofs, `56ccaa1`; tinymind #426): a score sums `P` products; past 33,025 it
wrapped (score 127 came out -128). The output sum cannot get there with
`attn_qmin <= attn_zero_point`: rounded shares of 256 add up to 512 at most. Every
attention sum now goes through `centered_sum::<N>` (was `kv_sum`, for `K^T V`
only, over `dot_centered`), `i64` and clamped past 33,025, decided at compile
time. The C++ has no check there (signed overflow). Checked by
`long_softmax_sums_stay_in_range` in `attention_sweep`; the old code and four
plants (each sum with `N` = 1) fail it. `project` still wraps for more inputs
than an `i32` holds (over 65,000), like every int8 dense or conv sum.

**The linear attention's `K^T V` sum past 32 bits** (2026-12-22, tinymind
#403, `98064fd`): `QLinearKvState` wrapped after 33,025 tokens with projections
at their extremes and the output flipped sign. Now `saturating_add` per token,
as the C++ `QLinearKVState::add`. `QAttention1D` and `QCrossAttention1D` sum
over a const length, which the C++ refuses past 33,025 with an `int32_t`
accumulator; a new compile error is not a patch release here, so `centered_sum::<N>`
sums in `i64` past it and clamps once (`N` decides at compile time). Checked by
`causal_long` in `attention_sweep` (last 20 golden lines), the test
`long_sequences_hold_the_kv_sum_in_range`, and the Kani causal harness, which
now states the sum.

**Pools need rows and columns** (2026-12-30, tinymind #473/#474, found by rattle's
proof that every window holds a tap): a padded pool took an input of 0 rows or 0
columns. The check is in `padding_fits`, which the four `forward`s and the two
training passes share; `pool_needs_pixels!` in `sum_limits.rs` (12 `compile_fail`
doctests, all fail without it). The convolutions still accept such an input, as in
the C++: the output is the bias.

**Average pools past 32 bits** (2026-12-22, found by the tinymind-rattle
proofs; tinymind #399, `86708c4`): the pools summed in `i32` with nothing
bounding the tap count, so large pools wrapped (int16 512x512 of 10000 ->
-6384; int8 4097x4096 of -128 -> -127). PR #235 first refused such sizes at
compile time; that never shipped. Now `averages_in_32_bits` picks the path in
an inline `const`: up to 16,711,935 taps (int8, `n * 128 + n / 2 <= i32::MAX`)
or 65,535 (int16, `n * 32768 + n / 2`), both exact, the old `i32` code, and
past that `wide_mean` (i64 sum, `tta::div_round`). These are the C++'s
`PoolSum::DivideFits32` limits, on the window clipped to the input as there. The
C++ also needs an `AccumType` that holds the sum (`int64_t` past 65,536 int16
or 16,777,216 int8); Rust has no such parameter. The limits are `u32` and the
product `u64`, as 16,711,935 does not fit a 16-bit `usize`. Checked by
`tests/pool_wide_sweep.rs` (golden from `scripts/cpp/pool_wide_sweep.cpp`,
216 lines, ~12 s in debug; int8 shapes seeded apart so they run in parallel).
Plants that fail it: either limit one too high, no wide path, a doubled tap
count, the unpadded clamp order in the padded wide path. Average pools of
ordinary size compile to the same assembly as 0.4.8 on thumbv6m and thumbv7em
at opt 3 and s, so the boards were not re-timed.

## `src/int8/detection.rs` (`int8::detection`, a public module)

C++ source: `cpp/qdetection.hpp` (tinymind #331, #333; v22.0)

2026-12-02 at `aeb687c`, phase E of the v23.0 plan. `QDetectionPostProcess<'a,
NB, NCB, NC, MAX, REGULAR: bool, DPC = 100, STRIDE = 4> { params }` (the
C++ `NmsForm<bool>` overload is an `if REGULAR`), `QDetectionParams<'a, NB>`
(four `&[f64; 256]` tables, `&[[f32; 4]; NB]` anchors, score grid,
threshold, IoU), `QDetectionScratch<NB, MAX>` (opaque, `const fn new`;
~29 B per anchor + 512), `QDetections<MAX>` (`const fn new`),
`QDetectionBox`; methods `forward`, `decode` (a zero box past NB),
`dequantize_score`, `boxes_always_valid` (C++ `qDetectionBoxesAlwaysValid`,
core-only: abs through the bits, `next_up` written out since
`f32::next_up` needs 1.86). **The regular form's accumulator holds `MAX`,
not the C++ `MAX + min(DPC, NB)`** (which needs const arithmetic): an entry
inserted past MAX can never move back up (later insertions only push
down), and the C++ truncates to MAX after each class, so results are equal;
the golden's truncating cases (RegularTies, RegularAsymmetric,
RegularNearThreshold) cover it. f64/f32 basic arithmetic only (core);
Rust never contracts, which the C++ `volatile`s ensure. Host builders in
`int8::calibration` (std): `build_detection_center_table`,
`build_detection_half_size_table` (f64 exp), `detection_score_threshold`.
Checked by `tests/detection_sweep.rs` against
`scripts/cpp/detection_sweep.cpp` (golden 3,925 lines, 284 KB; ASan+UBSan
clean): tinymind's TFLM golden (`unit_test/quantization/
qdetection_golden.hpp`, 11 cases / 44 sets / 1,287 detections; the program
prints parameters, anchors and inputs, which the test reads back, and its
mismatches with TFLM, asserted 0) plus 4 random cases (1,220 detections;
inputs from a shared LCG, outputs only); every slot as float bits, table
hashes (f64 exp: glibc's double exp, stable across 2.39 / 2.41 as far as
known), threshold_q, valid. Matched on the first run. Plants that fail:
IoU `>=` (line 814, the duplicates case), fast class last of equal, regular
ties before equal, half_h from anchor w, sort ascending, background column
ignored, center sum in f32, threshold `>`. panic-never (fast and regular,
decode past NB, boxes_always_valid) first failed to link at s/z on both
cores: `centers[k]` over `for k in [0, 255]` kept a bounds check; constant
indices fixed it. **No Kani harness**: `forward` with every field symbolic
(unwind 258 for the counting sort's 256 buckets) ran CBMC past 14 minutes
and 10 GB, and a decode-only harness failed Kani's NaN check (`inf + -inf`
in the decode is a NaN, valid float behaviour, as in the C++; the check
cannot be turned off per harness) after 5 minutes. Panic-freedom rests on
panic-never (all 6 builds) and results on the sweep.

## `src/int8/train.rs` (`int8::train`, a public module): on-device training

C++ source: `cpp/qtrain.hpp` (tinymind #335-#339, v23.0); `RoundUpPolicy`
and `operator*(QValue, int)` in `cpp/qformat.hpp`

2026-12-02 at `aeb687c`, phase F of the v23.0 plan. **Dan's call
(2026-12-02), option (a):** the q12.20 deltas tinymind (C++) generates use
`QValue<12, 20, true, RoundUpPolicy>`, so a new type `QValueRoundUp<S,
FRAC>` beside `QValue` (src/qformat.rs; `impl_qvalue!` now takes the type
name and a `round_up` flag: only `*` differs, `(p + half) >> FRAC`, which is
RoundUpPolicy's `p + ((p & half) << 1)` then `>>`), not a policy parameter
on `QValue` (touches every use) and not floats only. `QValue::mul_int`
(both types): `(raw as i64 * n as i64) as S`, C++ applyInteger. Sealed
`TrainValue: Scalar + sealed::TrainArith` (`mul_int`, `round_product`;
`sealed` is `pub(crate)` so Kani can call it) for f32, f64, QValue and
QValueRoundUp in i16/i32. Float `round_product` = C++ `round(a * b)`:
clamp to +-2^30, `(v + 0.5) as i32` or `-((0.5 - v) as i32)` (NaN 0);
Q: raw words' i64 product, shift 2 FRAC, ties away.
**API: associated functions on the forward layer types** (C++
`QBackward<Layer, V>`; the geometry is in the type, the arrays are the
caller's, `&mut` where updated, since a layer only borrows its weights):
`input_deltas`, `update_biases`, `update_weights` on QDense,
QDensePerChannel, QPointwiseConv2D[PerChannel], QConv2D[PerChannel],
QDepthwiseConv2D; `input_deltas` on QMaxPool2D, QAvgPool2D,
QGlobalAvgPool2D. Same const asserts as `forward`. `channels:
Option<&[u16]>` (None = all; an index past the count is skipped, C++ UB).
`QTrainScales<'a, V, C>` with `&[V; C]` scale arrays. Masks over slices:
`mask_saturated_deltas_per_channel(&[[i8; C]], &[Requantizer; C], &mut
[[V; C]])`, `mask_saturated_deltas`, `mask_clamped_deltas`. A 1x1
QConv2DPerChannel trains exactly as the pointwise type (same loop order as
C++ QPointwiseBackward; unit test `pointwise_equals_1x1_convolution`).
Plain loops with `get`/`zip` (total), not tuned (phase J times them).
**Limits (2026-12-26, tinymind #436; exact input deltas: `49b64ea`).** Weight
steps: `Sums<V>`, `Direct` (the value type, as before; always for floats) or
`Limited` (`i64`, stopped at the ends of the format). Input deltas: the loops in
the value type (`add_scaled`), or `exact_deltas`, which visits each input, walks
back to the outputs that read it (`output_of`, C++ `qTrainOutputOf`), sums in
`i64` and limits once. #436 limited after every term, so 100 + 100 - 100 gave
27.996 in Q8.8. In an exact sum `delta * weight_scale` is rounded as the format
rounds it but may leave it, up to `tap_limit(taps)` = 2^62 / 128 / taps LSBs
(only extreme deltas and scales get there: with few taps, formats of few
fractional bits, the sweep's Q28.4; Q16.16 past 512 taps). `deltas_fit`
(one call: largest delta x largest weight scale against `delta_limits(taps)`),
`pool_deltas_fit` (only where windows overlap: `windows_per_input`) and
`steps_fit` (one output channel: rate <= 1 and largest delta against
`step_limit(pixels)`) choose; both ways give the same results where they hold, so
a wrong "fits" is the only dangerous direction. Limited at each step, not summed:
`step * inverse_input_scale`, `input_scale * inverse_weight_scale`, `add_deltas`
(C++ `qAddDeltas`). Refused at compile time (doctests in `train::step_limits` and
`train::sum_limits`): more than 2^24 output pixels, more than 2^55 weights per
input, a pool window of 2^31 taps or more (C++ `PoolBackwardGeometry`). Sweep:
`limit` lines (random values of any size, plus Q8.8 and Q8.8r), `edge` lines
(every weight 127, deltas just small enough for 1 to 6 taps or pixels; the random
cases missed a layer passing too few taps), `overlap` lines (pools whose windows
share inputs) and `back` lines (sums that leave the format and return, printed
raw, with pool deltas just past each check). 20 planted defects fail the sweep or
the doctests. Kani: `train_direct_deltas_equal_exact_ones` and
`train_direct_steps_equal_limited_ones`, which alone catch a wrong `share` for
the layers, a missing check of the deltas added to and the missing `+ 1` for
rounding; `train_exact_terms_fit`; `train_overlapping_pools_sum_exactly`.
The training harnesses grew with the second path: dense 35 -> 106 s and 3.7 GB
(now in kani.sh's LARGE_2), depthwise 129 -> 443 s and 11.7 GB with a channel
list, so it runs with `None` now, as conv does.
Checked by `tests/qtrain_sweep.rs` (golden from
`scripts/cpp/qtrain_sweep.cpp`, 1,179 lines, ASan+UBSan clean, -O1 = -O3;
built with `-ffp-contract=off`: CI's g++ 15 defaults to x86-64-v3 with FMA
and changed 47 float lines without it, 2026-12-02, reproduced in the
`tinymind-ci` podman image; since tinymind #341 steps 1 and 2 also list
out-of-range channels (the count, 65535), skipped by both sides, so the
golden is unchanged; at aeb687c the C++ sweep then overflows (ASan)):
RoundUp products and `* int` on 13 edge + 200 random words in q12.20r,
q16.16r, q8.8r, q1.15r, q16.16, q8.8; 12 layer cases (dense 12x5 per-tensor
mask, dense 7x3 lr 4 (saturating), pointwise 3x4x6->5, conv 3x3 pad 1, conv
3x2 stride 2x1 asymmetric pad, depthwise pad 1, depthwise stride 2
asymmetric pad lr 2, max pools with ties (unpadded, 3x3/2 pad 1), avg pools
(same), global avg) x 4 steps (masked deltas 1/4 zero, input deltas, again
with accumulate, biases, weights of all / last+first / middle / all) in f64,
f32, Q16.16, Q12.20r; hashes of bits. A C++ static_assert ties each case's
pixel count to the struct's output plane (my first counts for the strided
cases were wrong; the Rust const assert caught it). Matched on the first
run. Plants that fail: RoundUp ties down, mul_int saturating, float round
not symmetric, weight clamp -128, bias step factors swapped, bias step
plain `*`, conv tap PL for PT, depthwise weights from channel 0, max pool
last equal, avg taps + 1, mask only qmin, per-channel mask only qmax,
channel list skipping its first, accumulate ignored, pointwise factor
1/s_x. Equivalent: mul_int narrowing n first (same mod 2^16/2^32), not
skipping zero deltas (an input delta is never -0.0). Q `round_product`
ties toward +inf passed the sweep (2F-bit ties never occur in random data):
unit test `round_product_ties_away_from_zero` (values from the C++
expression) fails it. Kani: per format (six) `round_up_mul_rounds_half_up_then_wraps`
(4-10 s), `mul_int_wraps` (4-13 s), `round_product_rounds_half_away` (7-27 s);
`mod train` (2026-12-02, Q8.8r `QValueRoundUp<i16, 8>`, every value
symbolic): `train_dense_never_panics` 35 s, `train_conv_never_panics` 17 s,
`train_depthwise_never_panics` 129 s, `train_pools_never_panic` 38 s (1.2 GB).
First drafted as two Q12.20r harnesses over 2x2 windows: the depthwise and
pools one ran 3810 s of symex and then exhausted memory (twice). Conv and
depthwise are now 2x1 input, 2x1 kernel, top pad 1, one channel. Conv's
`update_weights` runs with `channels = None`: with a list, even a constant
`[1, 0]`, it took 370-470 s and 14 GB (concrete scales and rate did not help;
without the list 16 s); the list path is `for_each_channel`, proven over a
symbolic list in dense and depthwise, and panic-never runs conv with a list.
Plants that fail them: `input_tap` plain `- PT` (conv, depthwise); the
channel filter dropped plus direct `weights[o]` (dense); the max pool window
`..=ih1` with direct indexing (pools). Not reachable, so not plants: a
non-saturating bias add (i32 + small i64 cannot overflow) and an
out-of-range max-pool row read through `get` (never matches). panic-never: `training::<V>` for f32, f64, Q16.16,
Q12.20r (every pass, a channel list with an out-of-range entry, the masks)
and QValueRoundUp/`mul_int` in `arithmetic`; a planted `input_deltas[r][c]`
in the conv pass fails the M0+ link at s.


## `src/int8/sequence.rs`, `src/int8/layout.rs` (re-exported from `int8`): TFLite sequence layers

C++ source: `cpp/qlstmsequence.hpp` (`QLSTMSequence`), `cpp/qsvdf.hpp`
(`QSVDF`), `cpp/qlayout.hpp` (`QSlice` only) (tinymind #349-#351, v24.0)

2026-12-05 at `ac3e306`, step 1 of the v24.0 plan. `QLstmSequence<'a, IN,
HID>` (C++ `T` is the forward input's outer array length, not a type param):
TFLM's integer LSTM, gates rescaled into Q3.12, `sigmoid_int16`/`tanh_int16`
with TFLM's fixed parameters, int16 cell on a power-of-two scale (forget and
input products rescaled separately), optional clip, hidden = output grid
(variable tensor). `forward` from zero state, `step` from the caller's
`(hidden, cell)`, `reset`. `QSvdf<'a, S: SvdfState, IN, UNITS, RANK, MEMORY,
FILTERS>`: FILTERS = UNITS * RANK is a const param (`[..; F]` arrays; const
assert); sealed `SvdfState`; the feature is clamped to the state type's range,
then the state zp added and the sum narrowed with `as` (TFLM's kernel: an i8
state with a nonzero zp wraps; i16 zp is 0, so it never does); state
`[[S; MEMORY]; FILTERS]`, history shift `for m in 1..MEMORY` (a
`copy_within` kept a panic path at opt z); `reset` fills the state zp.
`QSlice<OFFSET>` over `[OUTER][AXIS][INNER]` (TFLite SLICE, unit-stride
STRIDED_SLICE, SPLIT pieces), generic over T. LSTM `step` written as zips
(index loops kept bounds checks at z). Checked by `tests/sequence_sweep.rs`
(golden `scripts/cpp/sequence_sweep.cpp`, seed 0x5EED0024, ASan+UBSan clean,
-O1 = -O3): LSTM 1x1..16x16 x 3 trials (trial 1 clipped), forward + step from
a random state; SVDF i16 and i8 state, ranks 1-3, from reset and a random
state, 20 frames, output and state hashed per frame; > 150 distinct outputs
each asserted. Matched on the first run. **#404 (2026-12-23, `6ff7a3d`, v28.1):**
the output's zero point was added before the clamp, so an output rescaled to an
end of `i32` flipped sign; now `add_zero_point` clamps first. The time sum
wrapped here until 2026-12-25 and in tinymind until its #430, so the sweep has 30 more lines
(`svdf-limit`, `svdf-rail`: full-scale weights, states and biases; the test
asserts > 100 held sums and > 100 outputs past an end of `i32` per state
type). The per-filter scratch is gone, as in the C++. Plants: the old order, a
sum that wraps or is held at every step, a clamp bound off by one, an `i16` state's
zero point used, an `i8` one not clamped. Kani `mod sequence`: LSTM step and
two SVDF harnesses (unwind 6), `svdf_output_saturates`,
`slice_copies_its_window`. panic-never:
`int8_sequence::<6,10,12>` and `<1,1,1>` (LSTM forward/step/reset, both SVDF
states, three slices), 3/s/z both cores. `weight_blob::read_i16s` /
`i16_array` (C++ `readInt16s`, #349, for SVDF int16 time weights): 40 `i16s`
rows appended to the weight_blob sweep (first 540 lines unchanged, 580),
plus a past-the-end unit check; in Kani `decoders_never_panic` and
panic-never. Plant `(u as u16).swap_bytes()` (big-endian) fails both the
unit check and, with that check off, the golden at line 541.

## `src/int8/minmax.rs`, `src/int8/prelu.rs`, `QSub[Broadcast]`, channel `QPad2D` (TFLite elementwise ops)

C++ source: `cpp/qminmax.hpp`, `cpp/qprelu.hpp`, `QSub`/`QSubBroadcast` in
`cpp/qadd.hpp`, channel padding in `cpp/qpad.hpp` (tinymind #346, v24.0)

2026-12-05 at `ac3e306`, step 2 of the v24.0 plan. `QSub` (QAdd's fields;
`forward`, `forward_in_place`, `forward_in_place_b`) and
`QSubBroadcast<REVERSED = false>` (b cycled; `REVERSED` computes b - a, as
the importer swaps a broadcast first operand; in place over a only):
`QAdd::add_elements` became `combine_elements(.., combine)`
(`#[inline(always)]`, element and 256-table paths) with `wrapping_add` /
`wrapping_sub`. `QMinMaxBroadcast<MAXIMUM>` (unit struct; stored values
compared, so one grid; `forward_in_place`, and `forward_in_place_b` for
equal sizes), `QReduceMax` (starts at i8::MIN) and `QArgMax` (i8 index,
first maximum, AXIS <= 128) over `[OUTER][AXIS][INNER]`. `QPRelu`
(two requantizers, `x * (alpha - zp)` wrapping; alpha cycled).
`QPad2D<PT, PB, PL, PR, PCF = 0, PCB = 0>`: semver forced the shape:
`forward` keeps its signature and const-asserts PCF == PCB == 0;
`forward_channels` pads the channels (output pixel filled with the pad
value, input copied at PCF). Checked by `tests/elementwise_sweep.rs`
(feature std; golden `scripts/cpp/elementwise_sweep.cpp`, seed
0x5EED0025, 143 lines, ASan+UBSan clean, -O1 = -O3): 24 calibrated SUB
(buildQAddParams, all 65,536 pairs), 16 direct SUB at N 256 (table path) and
37, 4 SUB broadcast shapes (both orders), 5 min/max, 5 reduction shapes
(ties drawn from -2..2), 4 PReLU (per channel, element, scalar), 3 channel
pads; in-place forms asserted equal to `forward` (minmax `_b` at 16x16).
Matched on the first run. Plants that fail: SUB operands swapped, REVERSED
ignored, ArgMax ties last, ReduceMax from 0, PReLU alpha zp dropped, pad
channels from the back, minmax b not cycling, minmax `_b` as pick(x, x).
Kani: `sub_and_prelu_never_panic` (unwind 5, 146 s),
`reductions_find_the_maximum` (functional, 12 s; ArgMax `>=` fails it),
`compose_never_panics` gained `forward_channels` (23 s). panic-never: every
new form, 3/s/z both cores (planted reachable `alpha.as_flat()[k % 2]`
fails the M0+ link at s).

## TFLite layout layers (step 3 of the v24.0 plan, 2026-12-05, `ac3e306`, tinymind #347, #348)

`QTranspose<D0..D3, P0..P3>` (layout.rs; flat `[T; N]` in and out, N a
const-asserted product: arena views are 3-D at most), `QResizeNearest2D<'a,
OH, OW>` (resize.rs; borrows `rows`/`columns` u16 tables, an index past the
input skips its pixels where the C++ reads out of bounds), `QResizeBilinear2D
<ALIGN_CORNERS, HALF_PIXEL_CENTERS>` (TFLite's ResizeBilinearInteger: Q10
scales rounded to nearest, both taps from `taps`, the lower one clamped
after its weight is computed, as the C++; sum rounded half away / 2^20;
sizes <= 65536 const-asserted), `QBatchMatMul<ADJ_X, ADJ_Y>` (matmul.rs;
operand batches LB/RB each B or 1, K <= 33025, flat strided `get` reads,
wrapping i32 sum). Sweep `scripts/cpp/layout_sweep.cpp` /
`tests/layout_sweep.rs` (seed 0x5EED0026, 102 lines, ASan+UBSan clean,
-O1 = -O3): matched on the first run. Distinct-value bars run after the
golden compare (nearest > 100, bilinear > 200, matmul > 150: half the matmul
cases draw a random narrow output range and sit on its rails; the k=300 case
spreads little because the zero-point bias dominates the sum; the hash still
covers every byte). Matmul shift `7 + ceil(log2 K) +- 1`; the first draft's
`6 + bits/2` saturated whole cases. The drafted 2x2 -> 82x3 "lower tap past
the input" case never reached it (scale 25, max low 1): 2x2 -> 65x65 does
(smallest overrun for a 2-row input; found by a passing plant). The
half-pixel `low < 0` clamp is unreachable under truncating division (C++
too), so no case. Plants that fail the golden (10): transpose strides
swapped, nearest rows reversed, bilinear round half up, half-pixel offset
dropped, lower tap unclamped, scale truncated, lhs broadcast ignored, adj_y
and adj_x strides, rhs zero point = lhs's. Kani: three harnesses (see
verification.md). panic-never: `int8_layout()` with opaque tables and
parameters, an overrunning bilinear and both adj forms; a planted indexed
nearest row fails the link.
## `src/int8/tta.rs` (re-exported from `int8`): test-time adaptation

C++ source: `cpp/qtta.hpp` (`QTTACalibrator`, `QTTAAdapter`, `QTTATargets`;
tinymind #355, #357's rewrite; v24.0)

2026-12-06 at `ac3e306`, step 5a of the v24.0 plan (5b: the importers'
`adapt=` and the onnx_digits drift example). Rust shape: the input and output
sizes of the Rust conv types come from `forward`'s arrays, not the type, so
the output grid is a const parameter: `QTtaAdapter<'a, CH, OH, OW, STEP = 1>`,
`QTtaCalibrator<CH, OH, OW, STEP = 1>`; `observe<L: TtaLayer<CH>, C, H, W>`
const-asserts the layer's geometry (`window_fits`, input channels) and at
least two sampled pixels (also in `new`). `TtaLayer<CH>` is sealed
(`sealed::Kernel<CH>`: geometry consts, `parameters()`, `accumulate` over the
flat input with `get`), for `QConv2DPerChannel`, `QDepthwiseConv2D`,
`QPointwiseConv2DPerChannel`. No `attach`/`init`: `new(requantizers, biases,
&targets, momentum)` is a `const fn`, and the adapted layer is a struct update
(`QConv2DPerChannel { requantizers: &tta.requantizers, biases:
Some(&tta.biases), ..LAYER }`; covariance lets a `'static` layer fill a
shorter-lived one). Adapter fields `requantizers`, `biases`, `mean_q16`,
`var_q8` are pub as in the C++; source pointers, targets and momentum private
(`momentum_shift()` getter). UB made total: accumulators wrap; the
calibrator's frame count saturates (C++ wraps to 0, then divides by it);
`adapt_channel`'s shift saturates, a wrapped product of 0 keeps the source;
bias update `saturating_add`; divisions through `NonZeroU64` (no panic path).
Sweep `scripts/cpp/tta_sweep.cpp` / `tests/tta_sweep.rs` (seed 0x5EED0027,
363 lines, ASan+UBSan clean, -O1 = -O3): 7 layer cases (conv 3x3 padded,
strided asymmetric pad step 2, 1x3 no bias step 3; depthwise strided padded
momentum 31 -> 30, step 3 no bias; pointwise; pointwise with exactly two
samples), 5 clean frames then 6 with gain and offset, every statistic,
scale, requantizer, bias and the adapted layer's output hash per frame, then
reset; edge block with statistics and targets set directly (19 cases: dead,
negative target, running 0, both clamps, num shifting, a = 65537 so channel
3's product rounds to 2^31 and renormalizes, shift past 31, shift clamp -31,
saturated biases, a case where num's 2^30 threshold moves a by one), non-
positive multipliers, statistics far from the running mean (saturating
sums), a two-frame calibrator, and a 10,000-input pointwise with E[d^2] in
[2^54, 2^55). First draft's edge biases near i32::MAX overflowed the C++
accumulator (UBSan; the layers' own contract), moved in by 2^20. Matched on
the first run. Plants that fail (19): shift_round / div_round truncating,
sqrt `>`, min scale 1/32, halving floors, renormalization dropped, shift
limit 30, clamp -30, bias delta sign, bias wrapping, pixel row from OW + 1,
squared mean truncating, depthwise taps transposed, conv PL for PT,
calibrator's first center 0, momentum clamp 31, scale num threshold 2^31 and
mean-square limit 2^54 (each after its case was added: both passed first).
Equivalent then (the statistics were rewritten since, below): scale guard `>> 7` (a ratio >= 64 clamps to 8 anyway); squares
saturating from 2^31 (with int32 accumulators a deviation >= 2^31 forces the
mean deviation past 2^20, so the frame variance is 0 either way).
panic-never `int8_tta()`: three layers, step 2, opaque everything incl.
`scale_q16(5)`; 3/s/z both cores; a planted `self.var_q8[c]` in `scale_q16`
fails the M0+ link at s. Kani: see verification.md. Functional proofs of
`div_round` (symbolic 64-bit division, > 10 min) and `sqrt_u64` (u128 spec,
> 12 min) were dropped: unit test `sqrt_is_the_floor` (every value < 5000,
edges, 200,000 random values over every bit width) and the sweep cover them.
Board timings: bench.md.
**Variance around the frame's own mean** (2026-12-28, tinymind #451/#452,
`cc0262a`; found by rattle's proofs of 0.6.2). `frame_statistics` squared the
deviations from `center` and subtracted the squared mean deviation in Q12, which
gave 0 from a distance of 2^20 on (a calibrator's first center is the bias),
`i64::MIN` for a mean square past 2^55, and a rounding error of about distance /
2^12 below that. Now the C++'s `ttaMeanAndVariance`: squares as `u64` plus a carry
count, moved from 0 to the mean's whole part exactly (`whole * factor`, modulo
2^64; `wide_quotient` only after a carry), then less `(part / count)^2`. Center
limited to `i32`, target means too (`limit_mean`, in `new` and `adapt_channel`),
negative target variances 0, 2^31 samples at most (doctests in `sum_limits.rs`).
The C++ makes the count a template argument, so divisions by a power of two
become shifts. Here one copy takes the shift (`PowerOfTwo`) and one divides
(`NonZeroU64`), chosen in `const`: a copy per output grid, and the limit loops
unrolled into `new` (964 B in the image's `main`), overflowed the L031's tta image,
which now has 68 B free. The `onnx_adapt` golden changed too (hashes of variances only; every
output the same). The sweep grew to 1,166 lines: `statistics` (every size
of bias, running mean, target and spread) and `rails` (up to 1,024 pixels at both
ends of `i8`, without which nothing reached the carry count: that plant passed
until then). Plants, each caught by the sweep, the unit tests or the doctests:
mean limit off by one or missing in `update`, borrow ignored, carries not counted,
high product without the low one's carry, limit at 2^54, the rest dropped or
truncated, the part not subtracted or truncated, center unlimited, negative
variance kept, count floored, factor without the part, every count taken as a
power of two, twice the samples. In `rails`, keep the rows short: `vec!` builds
one row on the test thread's stack.
`an_offset_does_not_change_the_variance` (same file, suggested by Emanuel
Martinez) states its expected values instead of comparing with the C++: channels
alternating `k`, `k + 2` against a constant `k + 1`, `k` over almost all of
`i32`, and which of them is adapted. It fails on 0.6.2 from `k` = 1,068,705.

## `src/int8/fomo.rs` (re-exported from `int8`): FOMO centroid detection

C++ source: `cpp/qfomo.hpp` (`QFomoDecoder`, its `Workspace`,
`QFomoDetection`, `qFomoToPixels`; tinymind #372, v25.0)

2026-12-10 at `8b13400`, step C of the v25.0 plan. `QFomoDecoder<GH, GW, C,
MAX> { threshold: i8, min_cells: u16, connect_diagonals: bool }` (C++ public
fields; a struct literal, no constructor), `decode(&self, &[[[i8; C]; GW];
GH], &mut [QFomoDetection; MAX], &mut QFomoWorkspace<GH, GW>) -> usize`.
The C++ nested `Workspace` (`cellClass[Cells]`, `stack[Cells]`) is a
separate `QFomoWorkspace<GH, GW>` with private `[[u8; GW]; GH]` /
`[[u16; GW]; GH]` (no `GH * GW` const arithmetic), `const fn new`. Const
`check()` = the C++ static_asserts (grid not empty, 2 <= C <= 255, MAX >= 1,
each side <= 255 so a cell index fits u16 and a centroid u16). Algorithm as
the C++: per cell the best class from 1 with strict `>` (ties to the lower
class), kept when >= threshold; a stack flood fill per unvisited seed (4- or
8-connected; visited cells set to 0); w = score + 128; sums u32 wrapping
(`w * (2r + 1)` as the C++ unsigned), centroid `(sum * 128 + w / 2) / w` in
u64 through `NonZeroU64` (all weights 0 -> the plain sums); groups below
`min_cells` dropped; `insert` keeps the MAX strongest, later equal scores
after earlier ones. All indexing through get/get_mut. `fomo_to_pixels` =
`(c * p + 128) >> 8` wrapping u32 (C++ unsigned). Checked by
`tests/fomo_sweep.rs` (golden from `scripts/cpp/fomo_sweep.cpp`, 117 lines,
ASan+UBSan clean, -O1 = -O3): 9 grids 1x1x2 .. 64x48x2, 12 trials each,
four score modes (uniform, blobs on background, few values so classes and
groups tie, all -128 so w = 0), thresholds -128/-64/0/50/random, min_cells
1-3, both connectivities, `fomo_to_pixels` incl. the wrap. The Rust test also
asserts each path was reached (plain centroid, truncation at MAX, dropped
groups, multi-cell groups, ties). Matched on the first run. Plants that
fail: diagonals ignored, `>` threshold, centroid truncating, insert before
equal scores, background counted as a class, class ties to the later,
min_cells `<=`, weight without +128, pixels unrounded. Kani `fomo::fomo_decoder_never_panics`
(2x2x3, MAX 2, every score and option symbolic, unwind 6; 269 s locally):
count <= 2, classes 1..=2, cells 1..=4 and >= min_cells, y/x < 512, score >=
threshold, strongest first; threshold dropped (cells always take their best
class) fails it. panic-never: 1x1x2x1 and 12x16x4x5.


## `src/int8/microfrontend.rs` (`int8::microfrontend`, a public module): the micro_speech audio front end

C++ source: `cpp/qmicrofrontend.hpp` (tinymind #370, v25.0)

2026-12-10 at `8b13400`, step B of the v25.0 plan. Public steps with the
C++ names in snake case (`signal_window`, `signal_fft_auto_scale`,
`QSignalRfft16<'a, FFT, HALF>` with `apply::<BINS>`, `signal_energy`,
`QSignalFilterBank<'a>` (slices; num_channels a field), `signal_sqrt32` /
`signal_sqrt64`, `QSignalNoiseReductionParams` + `signal_spectral_subtraction`,
`signal_pcan_gain` / `signal_pcan_shrink` / `signal_pcan`, `signal_log32`,
`signal_filter_bank_log`, `QSignalInt8Output`), and `QMicroFrontend<'a,
WINDOW, FFT, HALF, BINS, CHANNELS>` (`const fn new(&config)`, `reset`,
`noise()`, `process_log`, `process`) borrowing a `QMicroFrontendConfig<'a>`
(HALF and BINS are const params: `FFT / 2` and `FFT / 2 + 1` are not
expressible). TFLM quirks mirrored: the auto scale's largest-magnitude
search with `wrapping_neg` (-32768 stays negative, as TFLM), Sqrt32
saturating at 0xFFFF (one short above 0xFFFF^2 + 0xFFFF), energy bins
outside [start, end) left unwritten by the kernel and zeroed by the frame
(`self.energy = [0; BINS]` each frame, as the C++). `build_signal_rfft_twiddles
::<HALF, QUARTER>` (std) = kissfft's `floor(0.5 + 32767 cos/sin)` with the C++
PI literal; doctest impulse -> flat 125. **panic-never** first failed all six
links: the FFT's divisions by stage sizes and `chunks_exact_mut(p * m)`;
rewritten with `trailing_zeros`, shifts, `checked_shr/shl` and
`chunks_exact_mut(block.max(1))`; a planted `gain_table[x as usize]` fails the
link. Sweep `scripts/cpp/microfrontend_sweep.cpp` / `tests/microfrontend_sweep.rs`
(seed 0x5EED0029, 224 lines; the C++ needs FLOAT and STD for its twiddle
builder; first draft had two LCG draws in one C++ expression, unspecified
order: `wideShifted`/`wideShifted64` helpers, one draw per statement):
every step on random input, the FFT at 4..1024 on built and random twiddles,
QMicroFrontend 480/512/40, 200/256/16, 64/64/8 (wideBank: a filter bank over
every bin, so unwritten energy bins count), 1000/1024/32 over streams with
resets. Matched the C++ on the first run. 14 plants fail it; "energy not
zeroed" passed until wideBank (equivalent without a bank reading outside
the range), then an "energy range ignored" plant fails. Kani `mod
microfrontend`: `square_roots_never_panic`, `signal_steps_never_panic`,
`rfft16_never_panics` (FFT 8). A functional square-root spec (`r*r <= x + r`,
and `x <= r*r + r` below saturation; its first form failed at r = 65535,
the saturation) and `micro_frontend_never_panics` (`<4,4,2,3,2>`, unwind 33)
ran past 11 minutes and were dropped for the unit test (edges of every
root) and panic-never. panic-never:
`<4,4,2,3,1>` and `<480,512,256,257,40>`, opaque tables, every step.


## `src/int8/uncertainty.rs` (`int8::uncertainty`, a public module): uncertainty gating

C++ source: `cpp/quncertainty.hpp` (tinymind #367, #368; v25.0)

2026-12-10 at `8b13400`, step D of the v25.0 plan. Sealed
`UncertaintyValue` (i8 -> u8 scores, i16 -> u16) and `ScoreCount` (u8, u16,
u32). `margin_uncertainty` / `max_prob_uncertainty` take slices and return
`Prediction { class, uncertainty }`, as `observe` and `update` do (C++ out-parameter; empty or one-element input gives 0 and
0, as the C++ for n < 2 margin). `QScoreHistogram<BINS = 256, C = u16>`
(const assert 2..=65536 bins; counts saturate; `conformal_threshold(alpha)`
= k-th smallest with k = ceil((n + 1)(1 - alpha))), `QStreamingQuantile`
and `QAbstentionGate` (`init` -> bool as the C++; fields private, getters).
`QTemporalUncertainty<C, F = 0, T = i8>`: `const fn new(pz, fz)` (and
`init`), `observe(&[T; C], Option<&[T; F]>, Option<u32>)` (Option for the
C++ 0xFFFFFFFF sentinel; `F == 0` ignores features), history of 4 frames
in fixed arrays, `QTemporalScores` with pub fields. Helpers `log2_q16`,
`entropy_q16`, `jensen_shannon_q16`, `cosine_drift_q16`, `sigmoid_q16`.
**C++ bug (written up for Dan, `~/Documents/tinymind/tinymind-rs-findings-2026-12-10/`):
`qCosineDriftQ16` hangs** when one norm is >= 2^31 and the other < 4^k: the
joint `>>= 2` empties the small norm, product = 0 and `while (product <
2^60) product <<= 2` never ends (int16 a = {32767 x3}, b = {1, 0, 0}, zp 0;
`timeout 5` exit 124; the Python mirror in apps/uncertainty hangs the same
way). Rust returns 32768 there (the zero-norm answer); the sweep skips
those cases (`cosineHangs` in the C++). Still unfixed at v26.2 (b082c67);
the differential fuzzer found it again on its own (2026-12-15), also via
`reset()`'s zero-filled feature history against a far zero point, so its
harness keeps features and the feature zero point within
isqrt((2^31-1)/F) (verification.md). Also the qLog2Q16 comment says
error < 3 LSB; it reaches 3.51 over all u32 inputs, at 2230839295 (our doc says < 4, proved by rattle; tinymind #470). When the fix lands,
regenerate the golden. Checked by `tests/uncertainty_sweep.rs` (golden from
`scripts/cpp/uncertainty_sweep.cpp`, seed 0x5EED002A, 609 lines,
ASan+UBSan clean, -O1 = -O3): scores i8 x120 / i16 x80, histograms
<2,u8> <16,u8> <16,u16> <256,u16> <256,u32>, quantile x24, gate x24,
log2/sigmoid edges, entropy x30, divergences i8 N 2/10/37 and i16 N 2/3/10,
trackers <10,0,i8> <10,8,i8> <3,256,i8> <2,4,i16> <5,0,i16> (int16 features
within 20000 of zp; combiner weights mostly within +-20000 so scores do
not all saturate), a `logitEdges` block for the logit clamp. Matched on the
first run. 17 plants fail it (margin second not updated, maxprob last max,
histogram no saturation, conformal k floor, quantile no ceiling, gate no
round-up, log2 last hi, sigmoid truncating, entropy truncating, jsd own
floor, masses truncating, lag weights reversed, slot off by one, confidence
truncating, logit floor, score truncating, features not stored); cosine
`dot >>= 2` (arithmetic shift for the C++ truncating `/ 4`) is equivalent
on the data. Kani `mod uncertainty` (3; see verification.md; margin's second
not updated fails `scores_follow_their_definitions`). panic-never
`int8_uncertainty::<C, F, T>` at `<2,0,i8>`, `<10,256,i8>`, `<3,4,i16>`, 3/s/z
both cores; a planted indexed `self.counts[bin]` in `QScoreHistogram::add`
fails the M0+ link at s. No board timings.


**Learning-step squares** (2026-12-13, tinymind #383 at `73a8a75`, which
made the C++ square in 32 bits: `int32_t d`, `int64_t(d) * d`, same
results). `learn`'s distance term `x * 256 - c` (i8 x, i16 c: |d| <=
65,535, so d^2 < 2^32) goes through `learn_square`: on Armv7-M
`i64::from(d) * i64::from(d)` (smull/smlal), on ARMv6-M
(`SQUARE_IN_32_BITS = cfg!(not(target_has_atomic = "32"))`) `|d|` squared
in a u32 (one `muls`; the i64 product is `__aeabi_lmul`). Features
learn: L031 30,241 -> 29,009 (32x32 form) -> 11,450 (u32 form; C++ #383
25,550); F411 2,729 -> 2,509 (u32 form 2,774; C++ 2,930); H753 1,616 ->
1,274 (u32 form 1,661; C++ 2,058). The old i64 `d` was already narrowed
by LLVM on the M4 (2,729 vs the C++'s old 5,461). Unit test
`learn_square_forms_agree` (every d in +-65,535; plant: low bit masked
fails it); host runs the 32x32 form against the sweep golden, QEMU m0 the
u32 form (`sweeps`, 3/s/z). MFCC two rows per pass (#383's other change)
not ported: the Rust already beats the new C++ (LLVM unrolls the 13 x 32
sum completely; F411 2,449 vs 2,742, H753 1,009 vs 1,187, L031 34,650 vs
33,567, where the C++ keeps one row too).

**16x8 blocks and fast requantizer** (2026-12-13; tinymind (C++)'s perf
branch `perf/gcc-clang-gaps-2` had made its 16x8 digits model 246,343 cycles
on the F411, from 452,807, with `ConvRows2x2` blocks taken from our int8
kernels and `FastRequantizer64`). `conv2d`'s gathered path (window <= 255
taps): with `BLOCKS_2X2` (`cfg!(target_has_atomic = "32")`), zp == 0 and F
>= 2, output pixels in pairs (two windows gathered) and filters in pairs
by index (`dot2x2_zp0`, four i32 sums), an odd last filter per pixel, an
odd last pixel through the old loop. The filter pairs index with
`get_mut(f0..f0 + 2)`: a zip of `chunks_exact` iterators kept a division
by the chunk size at opt z on the M4F (panic-never link failure, found
locally). `Requantizer::apply` for an i32 accumulator: ARMv6-M the split
form as before, others `FastRequantizer` (multiplier >= 0, shift 1..=17: M
= m16 << (17 - shift), nudge = zp << 32 | 2^31, high word, clamp16), else
`apply_general` (`#[cold] #[inline(never)]`). Digits 16x8: F411 408,880 ->
309,392, H753 188,965 -> 155,414, L031 854,511 -> 853,464; text F411 25,872
-> 29,472, L031 28,612 -> 27,052; stack F411 4,000 -> 4,640 (second
window), L031 4,600 -> 4,540. Steps on the boards (whole model, F411 /
H753): blocks alone 347,377 / 169,483; + fast requantizer 321,109 /
151,861 (profiling build); general path cold 310,655 / 155,486, inlined
317,421 / 147,532 (+4.7 KB F411, +1.6 KB L031): cold kept; per-filter
prepared `[Option<FastRequantizer>; F]` in conv2d (as the C++) changed
nothing (315,560 / 155,658), dropped. Per layer F411 (profile build, cold):
stem 52,809 (C++ perf branch, merged as #386 in v26.1: 35,172), c2 177,987 (139,465), add 34,905
(17,322, untouched), pw 24,734 (18,299), dw 7,245 (9,897), fc 14,640
(23,616). Remaining gap: the 72-tap c2 loop does one load per MAC,
reloads constants (movw/movt) and spills (147 stores in the function);
the stem's 9-tap block unrolls into four separate dots; QAdd int16 2x.
Unit test `wide_apply_equals_general` (shifts -2..=20, 40 multipliers incl.
edges, zp/qmin/qmax edges, 300 accs; > 100,000 fast cases; plants: nudge
2^31 - 1, shift range 1..=18 fail it). Kani `conv16_blocks_never_panic`
(53 s); the equality proof timed out at 15 min (dropped, as the split
form's). panic-never 3/s/z both cores; a planted index past the window in
the pair loop fails the M4F link. QEMU digits-16x8 + sweeps all match. Unit test
`conv_paths_equal_direct_sum`'s `<2, 3, 3>` case (zp 0, a filter pair plus
an odd filter, a pixel pair plus a single pixel) fails on `a01` from x0
and on the second pixel's filter outputs swapped.
Profile hook: temporary `Prof` in bench/src/digits.rs (not committed; a
git stash in the session).

## `src/int8/ssm.rs` (re-exported from `int8`): diagonal state-space layers

C++ source: `cpp/qssm.hpp` (tinymind #144), `buildQSSMParams` and
`buildQSelectiveGateParams` in `cpp/include/qcalibration.hpp`,
`examples/state_space_int8`

2026-12-17 at `b082c67`, item 3 of the slice Dan approved that day.
`QStateSpace1D<'a, C>` and `QSelectiveStateSpace1D<'a, C>`: only the int8 /
int32 / int8 instantiation (the only one tinymind uses); `SeqLength` is
`forward::<T>`'s array length, not a type parameter. Per-channel (multiplier,
shift) pairs are `&'a SsmCoefficients<C>` (`multiplier`, `shift` arrays) for
`a`, `b`, `c`, `d: Option<..>` (the C++ `d_multiplier == nullptr`), `gate`,
plus `gate_bias: &[i32; C]`. The state is a plain `[i32; C]` (no
`QSSMState` type: `forward` zeroes it, a stream starts from zeros). One
private `Core::step` with a gate closure (identity for LTI). Sums the C++
leaves to UB wrap; output clamps are two `if`s (the gate uses `clamp(0, GATE_ONE)`: constant bounds, cannot panic; clippy's manual_clamp asked for it); gated product in i64 then `as i32`
(|gated| <= |b_term|). Builders: `build_ssm_params(&a, &b, &c, Option<&d>,
x, s, y) -> SsmParams { a, b, c, d: Option }` (`(r * x) / s` in f64, the C++
order) and `build_selective_gate_params(&wg, &bg, x) -> SelectiveGateParams` (bias
`round() as i64 as i32` = lround + cast); private
`signed_quantize_multiplier`. gemmlowp trap for hand checks: the doubling
high multiply rounds a negative half toward zero (-7.5 -> -7), so my first
hand-computed unit-test values were wrong, not the code. Checked by
`tests/ssm_sweep.rs` (golden `scripts/cpp/ssm_sweep.cpp`, seed 0x55D1A2B3,
530 lines, UBSan clean, -O3 = plain): 7 shapes (C x T: 1x1, 1x40, 2x7, 3x16,
4x32, 7x5, 16x24) x 3 reps x {LTI, selective} x {skip, none}; decays < 0.99,
input drive shifts from -8 (the builders give -5 to -7), readout < 1, skip <
8, so no C++ sum overflows; `forward` from a garbage state, then `step` from
zeros, must agree; gate biases -40000..70000 (both clamps, asserted); then
40 builder rows. Matched on the first run. Plants that fail (9): gate
rounding dropped, gate one 32768, gate floor 1, skip reading x - 1, readout
from the decayed state, LTI forward not clearing, gate bias truncated, sign
dropped, gate scale 32767; `r * (x / s)` passes (an f64 ulp the 31-bit
multiplier absorbs: equivalent). Example `state_space_int8` (feature std):
stdout, CSV and `--golden` byte-identical on the first run; compare-with-cpp
builds it with `-ffp-contract=off` (g++ 15 FMA default). Kani
`ssm::ssm_steps_never_panic` (14 s; see verification.md). panic-never
`int8_ssm::<1, 1>` and `<16, 24>` (inverted range, shifts +-31, i32::MAX
state); a planted `gate_bias[c + 1]` fails the M0+ link at s. Not on the
boards, the device sweeps or the differential fuzzer (no C++ fuzz harness
for qssm).

## `src/int8/layernorm.rs`, `src/int8/embedding.rs` (re-exported from `int8`): transformer building blocks

C++ source: `cpp/qlayernorm.hpp` (`qInvSqrtQ30`, `QLayerNorm1D`),
`cpp/qembedding.hpp` (`QEmbedding`), `cpp/qpositional.hpp`
(`QPositionalEncoding1D`), `quantizeLayerNormGamma`, `quantizeLayerNormBeta`,
`buildQLayerNormOutputParams`, `quantizeLayerNormEpsilon`,
in `cpp/include/qcalibration.hpp`; `sinusoidalPositionalTable` in `cpp/qpositional.hpp`

2026-12-18 at `b082c67`, step 2a of the slice Dan approved that day. Only
the int8 instantiations (the only ones tinymind uses). `inv_sqrt_q30(x)` =
`2^44 / floor(sqrt(x << 28))` saturated to 0x7FFF_FFFF (0 too); the floor
root is `tta::sqrt_u64` (exact, unit-tested), which equals the C++ Newton
iteration for every input below 2^60; the division through `checked_div`.
`QLayerNorm1D<'a, ROWS, FEATURES>` with the C++ public fields (`gamma: &[i16;
F]` Q1.14, `beta: &[i32; F]` on the output grid, `epsilon_q`, output
multiplier/shift/zp, qmin/qmax); `forward(&[[i8; F]; R], &mut [[i8; F]; R])`
as the C++ step by step: mean rounded half away (truncating division with a
signed half), variance `(ssum + N/2) / N` capped at 0x7FFF_FFFF, denominator
`var + eps` clamped to [0, u32::MAX] (a negative epsilon can push it to 0 ->
inv sqrt saturates), `normalized = (dev * inv) >> 16` (Q.14), `weighted = normalized
* gamma` (Q.28) saturated to i32, `multiply_by_quantized_multiplier`, then
`wrapping_add` beta and zp (C++ UB past i32), two-`if` clamp.
`QEmbedding<'a, VOCAB, DIM> { table, requantizer: Option<Requantizer> }`
(C++ `requantize` flag + fields): zips tokens with output rows; a token
outside `0..VOCAB` leaves its row (C++ reads out of bounds).
`QPositionalEncoding1D<'a, SEQ, DIM> { table, adder: QAdd }`: `forward` =
`adder.forward(input, table, output)` (input is operand a, as the C++).
Builders (std): `quantize_layer_norm_gamma` (lround of g * 16384, clamped
to i16), `quantize_layer_norm_beta` (lround of b / scale),
`build_layer_norm_output_params(scale)` (`quantize_multiplier` of 1 / (2^28
scale)),
`quantize_layer_norm_epsilon(eps, input_scale)` (>= 1; non-positive input
scale gives 1), `sinusoidal_positional_table(seq, dim, &mut [f32])`
(`10000f32.powf`, f32 `sin`/`cos`, as the C++ float expressions; glibc). Checked by
`tests/transformer_sweep.rs` (golden `scripts/cpp/transformer_sweep.cpp`,
seed 0x7A5F0C31, 262 lines, ASan+UBSan identical to plain): inv sqrt edges
(every 2^k, 2^k +- 1 for k = 0, 3, .., 30, 0, u32::MAX) + 4,000 random
(half below 4096); 120 layer norms over 1x1 .. 1x64 (gammas over the whole
int16 range, betas mostly within +-100 and a quarter near +-2^29, eps
negative / tiny / medium / near 2^31, shifts mostly 20..26 and a quarter
1..31; rows constant, at the rails, near-constant, one outlier, random;
ranges full, half, single-value, inverted) + 16 saturating ones (beta 0,
shifts -3..0, so the weighted product saturates); per line `clamped=` (only
35% of non-saturating outputs are interior: first draft had betas up to
2^29 and shifts 16..24, 80% clamped); 26 embeddings (5x4, 16x8, 3x1, 1x3,
requantized or not, up to 12 tokens into 12 rows, rest left 0); 18
positional encodings from buildQAddParams; 40 builder rows + sinusoidal
tables at six shapes hashed by bits. Matched on the first run. Plants that
fail (11): mean rounding without sign, variance truncating, clamp order
swapped, inv sqrt `<< 27`, embedding requantizer skipped, gamma wrapping,
epsilon allowed 0, angle by reciprocal (f32 ulps), `weighted` wrapping
(only after the outlier rows were added; it passed before). Equivalent:
denominator clamp one low (u32::MAX - 1: the sqrt floors the same),
`weighted` rail one low (an LSB at 2^31 vanishes in the rescale), pow in
f64 (rounds to the same f32 at these shapes). Kani `mod transformer` (3,
see verification.md). panic-never `int8_transformer::<1, 1>` and `<4, 33>`
(gamma i16::MIN, beta i32::MAX, eps both rails, shifts +-31, inverted range,
tokens -1 / past the table, a QAdd with shifts of 40); an indexed embedding
row fails the M4F link. Fuzz: tinymind's `fuzz_qlayernorm.cpp` corpus
replayed and in `scripts/fuzz-diff.sh` (verification.md).

## `src/int8/attention.rs` (re-exported from `int8`): self-attention

C++ source: `cpp/qattention1d.hpp`, `cpp/qattention_softmax.hpp`,
`cpp/qcausalattention1d.hpp`, `cpp/qcausalattention_softmax.hpp`,
`cpp/qkvcache.hpp`, `cpp/qmha.hpp`, `qSoftmaxLUTIndex` in
`cpp/qsoftmax.hpp`, `buildQSoftmaxExpLUT` and `qAttentionInvSqrt` in
`cpp/include/qcalibration.hpp`

2026-12-18 at `b082c67`, step 2b of the slice Dan approved that day. Only the
int8 / int32 instantiations. Weights `&[[[i8; P]; E]; 3]` (`[W_q, W_k, W_v]`,
the C++ flat `3 * E * P` order), biases `Option<&[[i32; P]; 3]>` (C++
nullptr). The C++ scratch pointers became caller-owned types:
`QAttentionScratch<S, P>` (q, k, v rows and the requantized `kv` P x P; `S
= 1` serves the causal step), `QAttentionSoftmaxScratch<S, P>` (q, k, v,
score and attn S x S), `QCausalSoftmaxScratch<S, P, MAX>` (score and attn of
MAX). `QLinearKvState<P>` (pub `kv: [[i32; P]; P]`) and `QSoftmaxKvCache<MAX,
P>` (pub k, v; length private; `append -> Option<usize>`, None when full:
C++ returns false). `QCausalAttentionSoftmax1D<.., MAX = S>` const-asserts
MAX >= S; `QMultiHeadLinearAttention1D<.., HD, H, TOTAL>` const-asserts H >
0 and HD * H == TOTAL (checked_mul; `is_some_and` is not const, `matches!`).
`forward` of the causal forms resets the state/cache first (as the C++).
QAttention1DScales / QAttentionSoftmaxScales (unused calibration records)
not ported. Sums wrapping (projection terms summed gate-outer, input-inner:
order is free under wrapping). `lut_softmax` = the C++ loop: max score, i64
sum of table entries, sum <= 0 -> every weight clamp(zp), else `((entry <<
8) + sum / 2) / sum + zp`, two-`if` clamp. **panic-never at opt z** first
failed both cores: `i32::clamp` in `softmax_lut_index` stays out of line
with its `min <= max` assert (now `max().min()`), and `&r[j]` column reads
inside closures plus `scratch.q[t]` kept bounds checks (now zips, a
`column()` helper with `get`, `get(..n)`); the lut read is `get` too.
Builders (std): `build_softmax_exp_lut(scale) -> [i32; 256]` (f64 exp *
2^30, clamped, rounded), `attention_inv_sqrt(n) -> f64`. Checked by
`tests/attention_sweep.rs` (golden `scripts/cpp/attention_sweep.cpp`, seed
0xA77E0001, 141 lines, ASan+UBSan identical): linear (6 shapes), softmax
(6), causal linear (4), causal softmax (5, MAX >= S, MAX == S included),
MHA (5); trials: calibrated (jitter 0.5-2 around an expected accumulator
magnitude), no bias, wild (random multipliers/shifts/zp and output ranges);
the softmax types add trial 3 (all-zero table, random attn zp: every weight
is the zp) and 4 (wild with the full attention range: with random ranges
the lut-index clamp plant was clamped away). Wild q/k/score requantizers
use the full int8 range so a score row spans 255 (both table ends read).
Random tables are never negative: the C++ shifts each entry left (UB for
a negative one; UBSan found it). Causal cases: forward from a stale state
(random kv) or a cache prefilled by `append`, then step from reset over S
+ 4 (linear) or MAX - S + 2 (softmax) extra rows; `agree=` (step == forward
over the first S), extra rows, final state/cache and `full=` hashed.
`rails=` per line: calibrated trials ~75% interior. Matched on the first
run. Plants that fail (17): lut index -254, softmax not rounded, zero-sum
row gives 0, grid 1/128, projection zp off by one, all biases from q,
column off by one, projection weights reversed, KV transposed, causal kv
before the current token, token not scoring itself, MHA heads reversed,
full cache dropping its last row, causal forward keeping state, keeping
cache, exp table truncated, inv sqrt as sqrt of the reciprocal. Fuzz:
tinymind's `fuzz_qattention_softmax.cpp` and `fuzz_qmha.cpp` replayed and
differentially fuzzed (verification.md). Kani `mod attention` (5, see
verification.md). panic-never `int8_attention::<1,1,1,1,2>` and
`<4,8,5,6,10>` (inverted ranges, shifts +-40, a full cache stepped MAX + 2
times); a planted `&score[..=n]` fails the M0+ link at s.

**Cross-attention** (2026-12-18, `cpp/qcrossattention.hpp`, step 2c):
`src/int8/cross_attention.rs`, `QCrossAttention1D<'a, DEC, ENC, E, P>` and
`QCrossAttentionSoftmax1D<'a, DEC, ENC, E, P>` with the C++ fields (two input
zero points: decoder rows and encoder memory). C++ methods kept: linear
`prefill(memory, k, v, kv)`, `query(x, kv, q, out)`; softmax
`prefill(memory, &mut QSoftmaxKvCache<ENC, P>)` (resets, ENC appends),
`query(x, &cache, q, score, attn, out)` (7 inputs with self: clippy's
limit); `forward` with `QCrossAttentionScratch<DEC, ENC, P>` (q, k, v, kv) or
`QCrossSoftmaxScratch<DEC, ENC, P>` (q rows, one score/attn row reused, as
the C++). The query sees only `cache.len()` rows (an empty cache gives
apply(0); the C++ reads `score_scratch[0]` uninitialized there, unused).
attention.rs's `project` (one projection of one row, now shared by
`Projection::row`), `column`, `centered_sum`, `lut_softmax` and
`QSoftmaxKvCache::rows` are `pub(super)`. Sweep: appended to
`attention_sweep` after the builders (first 141 lines unchanged, 191 then, 209 with `causal_long`,
ASan+UBSan identical): cross linear 5 shapes x 3 trials (draws as a
self-attention layer over the memory: `linear_layer::<ENC, ..>`), cross
softmax 7 shapes x 5 trials (`softmax_parts`), DEC + 1 decoder rows (the
last queried after forward), the softmax cache prefilled with `stale`
appended rows, then a `part`-row cache (0..=ENC) queried. Matched on the
first run. Plants that fail (8): linear query with the memory zp, keys with
the value requantizer, query reading KV rows, KV diagonal, prefill keeping
stale rows, keys from W_v, scores past the cache length, query bias
dropped. No C++ fuzz harness. Kani 2 (verification.md); panic-never in
`int8_attention` (DEC = S, ENC = MAX; partly filled cache, inverted attention
range); a planted `&score[..=n]` fails the M0+ link at s.

## The six transformer examples (2026-12-18, step 2d)

`transformer_encoder_int8`, `transformer_encoder_stack_int8`,
`transformer_encoder_stack_softmax_int8`, `seq2seq_int8`,
`seq2seq_softmax_int8`, `tiny_generate_int8` (feature `std`; `--golden`
first, then out_dir). Drivers in `examples/common/`: the two stacks share
`transformer_stack_driver.rs` and the two seq2seq `seq2seq_driver.rs`, each
with `enum Attention { Linear, Softmax }` (the C++ files are near copies);
float reference ops, quantization helpers and the table holders are in
`transformer_parts.rs` (`#![allow(dead_code)]`, included by `#[path]`).
All byte-identical (stdout, CSV, `--golden`) on the first run, but for one
driver slip (seq2seq `zeros` too short, a panic). What had to match:
- The float reference is f32 in the C++ loop and sum order (`std::exp(float)`
  = `f32::exp`); layer norm `1/sqrt(v + eps)` then `gamma * (x - m) * inv + beta`.
- Weight quantization `lround(double(w) / double(scale))`, clamped +-127;
  scale = absmax / 127 in f32. The encoder's attention biases round in f64;
  the softmax seq2seq's in f32 (`lround(float / (float * float))`), as the C++ writes them.
- Grids: `computeAffineParamsAsymmetric(min, max, -128, 127)`, ReLU tensors
  from 0 (which tensors differ per example: see the drivers). Linear q/k
  requantizers clamp at `qmin = zp`. Softmax blocks: q/k/v zero point 0,
  probabilities on 1/256 with zero point -128, score multiplier
  `quantize_multiplier((qs*ks)/score_scale * attention_inv_sqrt(E))` in f64.
- The tolerance `percent / 100 * range` in f32 equals the C++ literals 0.40f/0.50f.
- tiny_generate's argmax ties to the first index (float and int8).
Checked by `tests/transformer_examples_golden.rs` (one test per example,
goldens in `tests/golden/<example>/` from the C++ build) and the compare
script's "transformer examples" loop (18 comparisons). Plants (13): fail:
weights truncated, float layer norm without eps, causal softmax over every
row, softmax score without 1/sqrt(E), stack block input grid, encoder add
operands swapped, cross keys on the decoder grid, stale incremental state,
head reading h[c]. Pass (outputs absorb them): softmax biases in f64 (the
f32/f64 roundings agree for these values), tiny_generate's positions x0.07,
its int8 positional row off by one, its argmax ties to the last (no ties
occur): the token stream is the counter's either way, and the golden only
has tokens. Site page `docs/transformers.md`.

## `src/int8/batchnorm.rs`, `src/int8/bridge.rs` (`int8::bridge`): batch norm and the Q-format bridges

C++ source: `cpp/qbatchnorm.hpp`, `cpp/qbridge.hpp`,
`buildQBatchNormChannelParams`, `foldBatchNorm`,
`buildAffineToQValueIntParams`, `buildQValueToAffineIntParams` in
`cpp/include/qcalibration.hpp`, `examples/mixed_precision_mlp_int8_qformat`

2026-12-18 at `b082c67`, item 3 of the slice Dan approved that day.
`QBatchNorm2D<'a, C>` / `QBatchNorm1D<'a, C>` (int8 only, the C++'s only
instantiation): `params: &[QBatchNormChannelParams; C]` (multiplier, shift,
bias_addend), zero points, qmin/qmax; element = `mbqm(x - zp_in)`,
`wrapping_add` bias and zp_out (C++ int32 UB), two-`if` clamp; const
assert non-empty. Bridges are generic over a new sealed public trait
`QFormat` (src/qformat.rs; `sealed::QFormatRaw` gives FRAC, MIN_RAW,
MAX_RAW, `raw_i32`, `from_raw_i32`), implemented for QValue and
QValueRoundUp over i32/i16 and `Saturating` of each by `impl_qformat!`.
Integer bridges: `affine_to_qvalue_int` (`q - zp` wrapping, mbqm,
`saturate_raw`) and `qvalue_to_affine_int` (mbqm, `wrapping_add` zp,
low-first clamp, `as i8`); buffer forms zip (shorter slice wins; C++ takes
n). Float bridges (core only): `quantize_by_reciprocal` multiplies by `1/scale`
(not `x / scale`: the sweep's half-step values tell them apart) and rounds
`(x +- 0.5) as i32` (saturating cast where the C++ is UB),
`qvalue_to_float` = raw * `pow2_neg(FRAC)`, `float_to_qvalue` through
`saturate_raw`. fp16/bf16 bridges not ported (no f16 type on stable).
Builders (std): `build_batch_norm_params` (ratio in f64 from f32 scale,
offset `beta - s*mean` in f32, bias `lround(f64(offset)/f64(out))`),
`fold_batch_norm(&mut weights, &mut biases, ..)` (an error, and nothing changed, when the
weights are not a multiple of the filters or a filter's scale, mean or beta is not finite,
which the C++ takes; C++ takes a nullable bias, here zeros), the two bridge builders (ratio `f64(scale) * 2^FRAC`, and its
reciprocal). Checked by `tests/bridge_sweep.rs` (golden
`scripts/cpp/bridge_sweep.cpp`, seed 0xB71D6E01, 364 lines, ASan+UBSan
identical, -O1 = -O3; one LCG draw per statement via `shiftedRange`,
`scaleOver`, `randomWord`): batch norm 7 shapes x 4 trials (calibrated
with in/out scale ratio 0.1-0.6 so outputs are interior, random with 3 of
4 channels near unity gain, narrow/inverted ranges, shift -31 saturating;
offsets < 2^29 so the C++ sum never overflows), 60 builder rows (a third
with output scales near 1e-8 so an f32 ulp of the offset moves the bias),
6 fold cases, six formats (Q8.8, Q16.16, Q1.15, Q24.8, Q8.8r, saturating
Q16.16) x {20 built grids over all int8 and 2,005 raw words, 12 random
parameter sets (to-Q shifts near -FRAC: wider random shifts gave the same
all-saturated hash), float->Q on 600 reals below 2^30 / 2^FRAC and 13
edges, Q->float, 6 compositions (|x| < 1 so the C++ float->int cast stays
defined)}, then 30 affine grids with half the values exactly between two
steps. Matched the C++ on the first run. Plants that fail (14): bn zp
added, bn clamp order, bn channel params reversed, bn offset in f64, bn
ratio in f32, fold bias distributed, fold scale in f64, to-Q no clamp,
to-i8 clamp order, ties to even, floor for the negative half, quantize by
division, float->Q no upper clamp, buffer skipping its first. Equivalent:
the to-affine ratio divided twice and the to-Q ratio in f32 (2^FRAC is
exact either way). Example `mixed_precision_mlp_int8_qformat` (feature
std): stdout, CSV, `--golden` byte-identical on the first run (built with
`-ffp-contract=off`); the Q8.8 layer is a driver function (C++
`qFormatDenseTanh`, identity activation, half-away rounding). Plants that
fail (7): ReLU dropped, to-Q bridge on h2's grid, mid rounding truncating
or half up, weight scale /128, mid weights transposed, to-i8 zp 0. Pass:
the h1_relu observer (unused: the C++ reuses p_h1), zero biases truncated,
input phase in f64. Kani `mod bridge` (5, ~9 s; see verification.md).
panic-never `int8_batch_norm::<1,1,1>` and `<3,5,17>`, `int8_bridge::<Q>`
for Q8.8, Q16.16, saturating Q16.16, Q8.8r (NaN/inf floats, zero scale,
shifts +-31); a planted `[zp_out][shift & 1]` fails the M0+ link at s.

## Sum limits: `weight_sum_fits` and `src/int8/sum_limits.rs` (2026-12-25)

Every layer that adds up `i8` weight x `i8` input products in an `i32` asserts
`weight_sum_fits(&[sizes])` at compile time: at most 65,793 products
(`i32::MAX / (128 * 255)`). A new such layer needs the assert and an entry in
`sum_limits.rs` (doctests only, `cfg(doctest)`): the layer at the limit with every
product at its largest must give 127, and one input more must not compile.
Convolutions split the products over kernel rows there, because a single long
row is already refused by `dot_with_zero_point` and would hide a missing check.
A transposed convolution counts the taps that land on one output
(`KH.div_ceil(SH)`), not the whole kernel. Turning all 13 checks off leaves all 19
entries unprotected; each check alone protects its own layers; a limit one
product lower or for a zero point one smaller fails all 19.

The int4 convolutions carry the same limit (since 0.5.0's audit, 2026-12-25):
their `forward` holds the unpacked branch too, whose int8 layer's `const` check
is evaluated even when the branch is never taken, so more than 65,793 taps
never compiled, whatever the int4 check said (it named 2^20, or nothing for the
depthwise one). `QDenseInt4` has no such branch: fewer than 2^20 inputs. Three
more entries in `sum_limits.rs`; `weight_sum_fits` always true, or the dense
limit doubled, fails them.

Not covered, because the size does not decide it: QSvdf's sum over its history
and the `int16x8::acc32` layers, whose exact total is held at run time (Dan,
2026-12-25: rather than TFLite Micro's wrap, so the outputs differ from TFLite
Micro's there; the importers warn). Only the total is held, once: a partial sum
may leave `i32` and come back. Up to 255 products (`SUM32_TERMS`) add up in
`i32`, more in `i64`. A new `i8` history entry
(`zero point + value`) is held too, and so is the zero point itself. tinymind
has the same since #430, so `sequence_sweep`, `int16x8_sweep` and the int16x8 fuzz
harness compare such outputs directly. int4 (`1 << 20`), `QBatchMatMul` (33,025) and the pools have
their own.

## Run-time parameters: `held_total`, `prepared`, `tests/parameter_limits.rs` (2026-12-25)

A bias (or `bias_addend`, `beta`, zero point as `i32`) near the end of its type is
never allowed to wrap a sum. The weight sum alone always fits (above), so:

- where the bias is added last: `bias.saturating_add(sum)`;
- where a loop starts from the (folded) bias: `held_total(total, bias)`, which
  gets the weight sum back as `total.wrapping_sub(bias)`;
- in the band, depthwise and pointwise convolutions, `prepared` tests the bias
  once per filter (`bias_never_overflows`) and sends the rare filter to the cold
  general form, which calls `held_total`; the hot loops are untouched;
- in `conv2d_gather` (one input channel) and the 16x8 layers, the loops still
  wrap, and the outputs of a channel whose bias is too large are computed again
  afterwards (`conv2d_large_bias`, cold; `settle_far_biases`, beyond 2^62, from
  the bias alone). Do not move this into the loops: with constant weights LLVM
  unrolls the stem completely, and one more instruction per output stops it.
  Three forms were timed on the H753 (int4 / 16x8 digits): `held_total` per
  output +13% / +9%, a saturating add of the bias last +13% / +9%, this one
  +1.4% / +0.5%. Everything else moved by at most 3% (dense layers one `QADD`
  per output).
- the cold paths cost flash, and the L031's `tta` image had 32 bytes free (it
  overflowed by 912). `settle_far_biases` is one out-of-line function on flat
  slices with sizes as values (inlined per layer: 2 KB of the 16x8 image). The same
  shape for `conv2d_large_bias` was larger (792 B against 652: a model has one
  such stem, so nothing is shared), so that one stays per layer shape. The bench
  images print strings with `put`, not `{}` (1.3 KB of `Formatter::pad`).

Three terms that can each reach a rail (`gate_preactivations`) add up in `i64`: a
chain of saturating additions is wrong when the signs differ. Chains ending in
an `i8` zero point are fine, because the result is clamped to 8 bits.
Test-time adaptation samples the same sums (`accumulate`), so it holds them too.
`tests/parameter_limits.rs` compares every layer with an `i64` reference on such
parameters; each saturation, and each call and test of the large-bias paths, was
put back to wrapping and failed it
(`dequantize_score` fails its unit test).

tinymind (C++) has the same since #432 (`cpp/qexactsum.hpp`, 2026-12-25): every
weight layer's `forward` tests its biases and sends the rare layer to one
64-bit kernel. The `limit` lines at the end of the conv, conv_general, int4,
palette and int16x8 sweeps compare the two (biases within 2^0 to 2^23, or 2^31
for `int64_t`, of an end; shifts 21 to 28, so that a held, a wrapped and an exact
sum differ), and the fuzzers `layers`, `ops` and `int16x8` take any bias. First
run matched. 20 plants (each saturating add wrapped, each call and test of the
large-bias paths off, one side of `settle_far_biases`): the sweeps fail on 19;
`bias_never_overflows` with an eighth of the room needs the largest products,
which only `parameter_limits.rs` has. A first draft missed the wide one-pixel
pointwise layer (no such shape) and `settle_far_biases` (biases too far from the
end), hence `limit_pixel_wide` and the drawn distance. The C++ also computes
layers of more than 65,793 products exactly; here they do not compile. The other
layers (recurrent, attention, state-space, normalization, the Q -> int8 bridge,
sequence LSTM, TTA statistics) follow since #433 (same day; `limitedSum`,
`biasedSum` in `cpp/qexactsum.hpp`); no library change was needed here. The
`limit` cases at the end of the recurrent, attention, transformer, ssm, bridge,
sequence and tta sweeps compare them (a flag in the generator, `gLimit` in the
C++; nothing drawn before them changed), and the fuzzers `int16x8` and `train`
take any LSTM and TTA bias. The C++ before #433 trips UBSan on them at every sum
the PR changed. Only a multiplier of `INT32_MAX` with a left shift rescales to
the very end of `int32`, which the one-byte zero point after it needs to pass
the range, hence that value in a quarter of the draws. 20 plants (each saturating
add wrapped): the sweeps fail on all. A first draft missed the GRU's `r * h` and
state sums: the candidate's large bias hid the first, and both need rescales
that reach the end, so trials 4 to 11 force them and odd trials keep the
candidate's biases small.

Real values that do not fit their integer (tinymind #434, 2026-12-26):
`tests/host_values_sweep.rs`, with special values, any exponent, values near
2^31 and zero points anywhere in `i32`. Rust's `as` already saturates and gives
0 for a NaN, so most of it matched, but the sweep failed on 16 of 34 lines of
0.5.0: `quantize_multiplier` of an infinity gave (-1, 0),
`quantize_layer_norm_epsilon` cut an `i64` to `i32`, `dequantize` overflowed
(a panic in debug builds) and `affine_dequantize` wrapped for a zero point near
the ends, `quantize` with `qmin > qmax` clamped in the other order and a NaN
mean came out as the zero point. All conversions go through `round_to_range`
and `offset_from` now. Beyond the C++, whose subtraction still overflows there:
the activation tables (`buildQLUT16` too) and the detection tables and score
threshold take any zero point (unit tests `zero_points_at_the_ends_of_i32`).
The C++ before #434 trips UBSan (`float-cast-overflow`) all over the sweep.

Limits the C++ headers stated and nothing enforced (tinymind #435, 2026-12-26):
`tests/stated_limits_sweep.rs`. On 0.5.0 it differs on 37 embeddings (unknown
tokens left their rows; now the code for 0 and `false`), 15 softmaxes (shift
limit 31, now 30) and 31 scales (`build_softmax` gave a negative left shift;
outputs equal). `QAdd`/`QSub` matched already on all 400. Nothing to port for
the rest: the borrow checker rules out `QRFFT1D`'s overlapping buffers, states
and caches have only constructors that start empty, `QArgMax` writes `i8` and
checks its axis at compile time, and the PINN bridge is not ported. The C++
before #435 crashes on the sweep's first unknown token.
Output bounds and zero points past `i8` (tinymind #446, 2026-12-27), same sweep,
`bounds` lines: `limited_to_i8` in `src/int8/bridge.rs` replaces every `as i8` on
a caller's `i32` in the bridges and the builders. `build_add` has it too, with no
C++ counterpart (`buildQAddParams` takes no zero points): `add_builder_bounds` in
`tests/parameter_limits.rs`. #445 (state-space inputs wider than 16 bits) needs
nothing here: those layers take `i8`.
Bands past the last bin, impossible band tables, MFCCs of 65,536 bands (tinymind
#447, 2026-12-27), same sweep, `bins`, `log`, `hz` and `mfcc` lines: the Rust
matched already but for `QMfcc`, which now refuses more than 65,535 bands at
compile time (`compile_fail` doctest). Found by rattle (a0f50d8): 65,536 products
of 2^30 round to 2^31.
The int16 `QAdd`'s sum (2026-12-28, from rattle's list of conditions the crate
does not enforce), same sweep, `sum16` lines: the reference loop wrapped where
the C++ stops at the ends of `i32` (`limitedSum`, since tinymind #435); the port
of #435 had covered only the int8 sweep. 0.6.2 differs on 66 of the 400. The fast
forms need nothing: each input is within 2^30 there. From the same list:
`Palette::table` saturates (an absurd stride wrapped onto an earlier table) and
`GlibcRand::pos` stays below 34. The list's `ScheduledSampling` wrap is in
`core.md`.
Requantizer shifts past 31 (tinymind #437, 2026-12-26), same sweep, `rq` lines: a
right shift above 31 gives 0 (it counted as 31: +-1 on large values, 57 of the
200 lines). The C++ tests a layer's shifts once per `forward`
(`needsExactForward`), because a test per output cost it up to 8%; here the check
is in `multiply_by_quantized_multiplier`, only on the path that is not
`one_rounding`, where it replaces the `min(31)` that inlining used to keep. The
`shift` lines at the end of the conv, conv_general, int4 and palette sweeps
compare every weight layer, with biases near the ends of `i32`, without which
31 and 0 give the same output. The old rule fails all five sweeps. The 64-bit `int16x8::Requantizer` has its own range
(-14..=47) and did not change. `requantizer_never_panics` proves the 0 (6 s); do
not add "below -31 equals -31" to it: comparing two multiplications ran past
6 minutes. From tinymind #438 (weight files) nothing applies: no weight-file
loader is ported, and `build_add_params` has no shift parameter.

Softmax parameters outside their ranges (tinymind #442, 2026-12-27, reported by
`tinymind-cpp`, found from the conditions of rattle's int8 softmax proof), same
sweep, `any` lines (300, int8 and int16 with both tables): `diff_min` above 0
counts as 0 (the sum was 0 and every output -128; undefined in the C++), a
negative `input_multiplier` as 0 in both. 0.6.1 differs on 243 of the lines. The
fuzz harness `int16x8` reads all softmax fields raw in both halves now.

Host-built values, same file, same day: `QReconstructionError`'s multiplier,
`QSoftmax`'s shift, the temporal combiner's features and zero points,
`round_to_i32` and `quantize_gate_biases`, `QGbdt`'s scores (its unit test).
`QGaussianAnomaly`'s offset needs nothing: a difference that wraps is still past
the cap (Kani: `full_gaussian_score_rounds_and_caps`, any offset). Left as the
C++ defines them, until it changes (reported 2026-12-25): `QFft1D::inverse`
negates -32768 to itself, `fomo_to_pixels` wraps in `u32`, and
`QKMeansAnomalyTrainer`'s sums and counts wrap after 2^32 samples (fewer with
many features).

Host-side checks and NaN (tinymind #467, 2026-12-29, its #466; found by rattle's
contract for `boxes_always_valid`, the falling table by `tinymind-cpp`):
`boxes_always_valid` said true for a NaN center (`magnitude > largest` is false for
it) and for a table that falls (`h_scale` or `w_scale` negative or -0.0), because it
took entry 0 for the narrowest. Checked by the `valid` lines of the detection sweep
(8 places x 14 special values, 1,024 random cases). Both Gaussian builders refuse a
fit without usable tables; `build_diag_gaussian_anomaly` returned a tuple and is an
`Option` now. Checked by the `diag_gaussian` and `gaussian` lines of
`tests/host_values_sweep.rs` (12 special values in every place of a fit, then 4,000
random ones each). Twelve plants fail there. Removing the test of the two end half
sizes does not: the later checks refuse the same values, here and in the C++. The
table builders that #467 changed (`int4`, `softmax_exp`, `lut16` lines) needed
nothing here, since `as` gives 0 for a NaN. The importer's helpers are compared with
tinymind's in `compare-with-cpp.sh`, and `detection_refusals` in
`test_import_tflite.py` covers what it refuses.

Unusable scales are refused (2026-12-30, from the clean-slate review; in tinymind since its
#476 and #477, whose builders return `false` and whose `isUsableScale` is our rule): every `build_` function that takes a scale returns an error, with
`check_scale` in `src/int8/calibration/error.rs` as the one rule (finite and
above zero); `affine_params_*` too. The four functions that compute a scale from values
(`affine_params_*`, `per_channel_symmetric_scales`, `quantize_int4_per_channel`) give 1 where it
would be 0. `RangeObserver` keeps a NaN for good and `per_channel_symmetric_scales` gives a NaN scale for a channel
with one, so both reach a refusal. The `quantize*` functions still saturate. Five
sweeps draw such scales on purpose: their C++ programs print `refused` where the C++ builder
returns `false` (`Hash::refuse` in `host_values_sweep.cpp` counts them), so both sides refuse
the same cases. One difference: `affine_params_*` refuse every infinite bound, the C++ takes one
on the wrong side of 0 as 0 (`[+inf, -5]`). A new builder that takes a scale needs a
row in `unusable_scales_are_refused`. The rule
is for `build_` functions; `quantize*` stay total, except that `quantize_int4_per_channel`
also gives a channel with a NaN the scale NaN. A scale that underflows to 0 counts as a channel
of zeros (1.0). The PyTorch importer stops at the first tensor that is not finite
(`require_finite`). Eleven planted defects fail the unit tests;
the sweep alone misses five of them (LSTM recurrent scales, the 16x8 ones, lost NaNs).

`calibration::build_dense` and `examples/float_to_int8.rs` (2026-12-30, no C++
counterpart): the reviewer of 2026-12-30 had to transpose, scale and quantize a trained
layer by hand. Weights come in as `Dense::weights()` returns them (`[input][output]`)
and leave as `QDensePerChannel` wants them. An output whose bias is large for its weights
gets a larger weight scale, so that the bias stays below 2^30. The example uses no libm
function, so its goldens (its own output) hold on every platform. The module it writes ran
on the F411 in the starter project, with the three changes its page lists (115 us, 19 KB):
after a change of the module's shape, run that again.

`int8::Quantization { scale: f32, zero_point: i32 }` and one `RangeInclusive<i32>` for the
limits (for 0.10.0, Dan's choice of 2026-12-31): every builder and the float bridge take
them, for 16x8 too. The C++ keeps its loose arguments. Read a range only with `start()`, `end()` or
`into_inner()` and compare the ends yourself: `rattle` has contracts for those, not for
`contains()`. Not changed: the fields of the layers (every imported module names them),
`mask_clamped_deltas` (generated training code calls it) and the 16x8 table builders, whose
scales are `f64` as in the C++ (`f32` would change their tables). Tests write
`low..=high` with variables where the range is reversed: clippy refuses the literal.

`int8::Multiplier` (Q0.31 and a shift, `apply` = the C++'s `multiplyByQuantizedMultiplier`;
the free function of three `i32` is crate-private, for the layers' own fields) and
`int16x8::InputRescale` (an integer and a right shift, for `sigmoid_int16` and
`tanh_int16`) are two types on purpose: the numbers mean different things. Imported 16x8
modules with LOGISTIC or TANH write the second one.

Ranges and rates that describe nothing (2026-12-31, from the sixth review; the same in
tinymind since its #479):
`affine_params_asymmetric` refuses `fmin > fmax` unless an end is exactly 0 (what a ReLU makes of
negative inputs), the symmetric one and the per-channel scales a negative `qmax`,
`build_mel_filterbank` and `build_band_edges_from_hz` a rate that is not finite and above 0 and
frequencies out of order. Infinite and equal band edges are fine. Unit tests
`impossible_ranges_are_refused` and `impossible_frequencies_are_refused`. Both
sides print what they refuse: `affine_ends` in `host_values_sweep` (eight ends, six quantized bounds),
`hz` and `mel` in `stated_limits_sweep`. A NaN end is refused even with `qmin == qmax` or a symmetric
`qmax` of 0, as in tinymind since v29.5. The Python mirrors (`band_edges_from_hz`,
`affine_asymmetric`) raise a `ValueError`.

**Several arrays from one builder are a struct** (`FftTwiddles`, `SignalRfftTwiddles`,
`BandTable` (outside `calibration`, no `std`), `DiagGaussianParams` and `GaussianParams` with
`model()`, `Int4Weights`, `SelectiveGateParams`, `int16x8::calibration::SoftmaxLuts`): `cos` and
`sin`, or `start` and `length`, had one type and could change places. The traits in
`tests/sweeps/` keep tuples, since a board implements them without `std`.

## One rounding or two (tinymind #482, `57110c9`), `SINGLE_ROUNDING` in `src/int8/requantize.rs`, `scripts/compare/single_rounding.sh`

2026-12-31. `--cfg tinymind_single_rounding` is the C++ `TINYMIND_SINGLE_ROUNDING`. Not
a Cargo feature: features add up over a dependency tree and `--all-features` would turn
it on, in our own gates too. Not a type parameter as in the C++ primitives: every layer
would need one, and `Requantizer { .. }` literals would stop inferring.
Both forms are in one build as `*_as::<ONCE>` (`multiply_as`, `Requantizer::apply_as`,
`FastRequantizer::apply_as`, both `FastAddInput::apply_as`, `round_q20`), and the public
functions call them with `SINGLE_ROUNDING`; the prepared fields are the same for both.
Kani proves the two forms (`single_rounding_is_the_nearest_value`,
`both_roundings_agree_without_a_right_shift`,
`fast_requantizer_matches_apply_with_one_rounding`, `fast_add_input_rounds_once`).
**The default's object code must not change:** checked function by function on the
Cortex-M4 and M0 bench images (O3: digits-int8, digits-16x8, mnv3, kws). Computing the
product before the nudge in `FastRequantizer::apply_as` for both forms changed mnv3's
`forward`; with the old order in the double branch nothing differs. The upper limit of
the softmax multiplier (`build_softmax`) depends on it too. On the boards (2026-12-31) the
default takes exactly the documented cycles; one rounding is up to 14% faster (KWS).
The importers write
both forms of the two constants that depend on it (importers.md).
