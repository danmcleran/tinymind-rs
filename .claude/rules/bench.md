---
paths:
  - "bench/**"
  - "tests/tta_bench.rs"
  - "tests/sweeps/tta_bench.rs"
  - "tests/features_bench.rs"
  - "tests/sweeps/faults_bench.rs"
---

# On-board checks (`bench/`)

Porting notes moved out of CLAUDE.md (2026-11-11). They load when a file under
`paths:` is read. The Rust <- C++ map is the layout table in CLAUDE.md; add new
hard-won detail here, and new files to `paths:`.

`bench/` is a separate firmware crate (not published; CI only builds it) that runs
on Dan's NUCLEO-F411RE (Cortex-M4F, ST-LINK serial `0667FF3833584B3043112826`) and
NUCLEO-L031K6 (Cortex-M0+, `066DFF485652867187112939`), both on USB, and since
2026-12-12 a NUCLEO-H753ZI (Cortex-M7, STLINK-V3 `004300393335510135383531`;
STM32H753 rev V, DBGMCU_IDCODE 0x20036450, 2 MB flash). `bench/run.sh`
builds, flashes (OpenOCD, probe by serial) and reads the VCP. It mirrors tinymind's
`benchmarks/framework_comparison_f411` (same clocks, timing, weights, samples):
the int8 digits MLP must hash-match tinymind's expected hash, and xor training on
the board must reproduce the golden trajectory hash. The `anomaly` workload (2D)
runs `examples/common/anomaly_demo.rs`, shared with `examples/anomaly.rs`: its
hash must equal `EXPECT_HASH` in `bench/src/anomaly.rs`, which
`tests/anomaly_golden.rs` pins to the host run. That golden is the one exception
to "goldens come from the C++": the demo has no tinymind counterpart, so it is a
regression pin, said so in the test. The L031 anomaly image is tight on its 32 KB
flash (2026-11-10: 30,000 B, ~2.7 KB free): library growth can overflow it, and CI's
bench build will say so (`train_step` and `score` are `#[inline(never)]` for this
reason, and so is `optimizer::update_all`: the #264 sync's separate bias path
overflowed it by 952 B; inlined weight + bias loops by 928 B; a single chained
iterator fit but cost the F411 32% per step; the never-inlined slice helper costs
10%). #266's round-toward-zero momentum costs the F411 anomaly step +37%
(4,730 -> 6,460 cycles); its hash changed to 0xE57781D0 (stall 39/64, was 30)
and the xor trajectories too, all reproduced on both boards 2026-11-10.
#267's round-to-nearest SGD step: anomaly hash 0x7C074DAD (threshold 128,
stall 46/64), F411 step 6,437, L031 39,763 cycles; Q8.8 xor solves XOR again;
all reproduced on both boards 2026-11-10.
MLP after the dense one-rounding loop (2026-11-12): F411 19,149 (generic
20,073, misched off 20,358, top-down 18,930), L031 35,710 (profile image
36,811), RAM 232 B; raw in the session scratchpad only.
C++ figures refreshed to tinymind v18.2's re-measured `raw_*_O3.txt` (#274,
2026-11-12; RAM recomputed as above). Changes that moved a conclusion: L031
MLP C++ 35,963 -> 32,644 (#275 restored its -O2/-O3 speed), so Rust's 42,514 is
30% slower (was 18%); F411 MLP C++ 20,486 -> 21,002 (Rust 2.7% faster, was
level); KWS L031 Rust 12% fewer cycles (was 13%), flash +2% vs C++ (was -1%);
ResNet-8 flash +5% (was +8%), parallel-DSP 1.45x SMLAD (was 1.43x). The dated
history lines in these notes keep the figures of their day.
The `fft` workload (2026-11-12): `int8::QFft1D` forward at N=256 on the FFT
sweep's random signal, tinymind's twiddle tables and the expected hash
(0xEFABBA1C) generated into OUT_DIR by build.rs from tests/golden/fft (an
`include_str!` of the whole golden overflowed the L031 by 23 KB). F411 41,991
cycles forward at opt 3 (59,965 twiddle-outer, 71,627 first port), 2,731
magnitudes; L031 91,430 (117,640 before the saturation skip; 153,696; 172,683) and 4,863; opt s 44,255 / 96,784;
flash over baseline L031 +5,920 (3) / +2,716 (s); `fft-runtime` feature
(layer behind black_box) for the run-time shape; C++ `QFFT1D` matrix in
int8.md (scratch backend; gcc's -O3 code depends on the caller, so quote the
best caller: L031 ~101,600, F411 ~82,900); stack is the workload's buffers (~4 KB), the transform
uses none. `magnitude_squared` returning `[i32; N]` instead of filling the
caller's array took 4,539 / 7,267 (the copy out). Raw in bench/results/fft-2026-11-12. C++ FFT timed on the boards since (see int8.md).
The `head` workload (2026-11-13): `DenseHead`/`PrototypeHead<Q16_16, 32, 6>` on `tests/sweeps/head_bench.rs` (const-fn data in flash, shared with `tests/head_sweep.rs`; expected hashes = the C++ `bench` lines of tests/golden/head, extracted by build.rs into `head_expect.rs`). Rust opt 3 F411/L031: step 10,129/52,389, step+gradient 13,339/68,785, predict 2,866/15,580, proto learn 501/7,760, proto predict 3,245/15,693, adapt (900 steps) 8,867,482/46,221,901; text 31,692/30,960 (baseline 13,316/12,436), stack 3,404/3,600. C++ -O3 (scratch backend `fw/be_head.cpp`, one image per op, `run_cpp_head.sh`; data header from `gen_head_data.py`): 7,391/52,223, 9,190/68,591, 2,247/15,864, 3,894/20,074, 2,281/16,063, 6,453,948/46,510,967, all hashes matched (the L031 adapt image first overflowed 8 KB RAM in my harness and mismatched; dropped its prototype heads). Rust proto learn wins because LLVM narrows `div_int`'s i64 division to `__aeabi_idiv`/`sdiv` (32 calls in the unrolled loop) where the C++ calls `__aeabi_ldivmod`. F411 gap: `-enable-misched=false` gives predict 2,136, proto predict 2,565, step 9,385. Cheaper `mul_round_nearest` (2026-11-13, own PR): `(p + half + (p >> (BITS-1))) >> FRAC` (Kani-proved for all six formats; a no-sign plant fails). Alone it gave step 9,339 / 51,804 but grew the head image 1,440 / 1,524 B: at opt 3 the cheaper body made LLVM fully unroll `DenseHead::update`'s 6-row loop (out-of-line `update` 412 -> 1,944 B on the L031; same unroll remarks either way); `#[inline(never)]` on `update` alone made it worse (32,552 B). Landed with a never-inlined `update_row` per row: step 9,371 / 51,252, step+gradient 12,524 / 67,508, adapt 8,173,070 / 45,194,924, predict/proto unchanged, text 31,868 / 31,176 (+176 / +216), stack unchanged; at opt s step 9,867 / 52,984 (base 10,366 / 55,177). Anomaly (patch only matters there) step 8,489 / 38,569 (-3.7% / -3.0%), train 27,291,491 / 143,252,336, text 31,936 / 30,732 (-48 / +340; L031 2.0 KB free), L031 stack 4,232; xor-q16 1,233 / 5,961, xor-q8 479 / 3,050, text +240 / +768 and +576 / +440. The anomaly/xor growth is loop unswitching on the invariant `clip` Option in `update_all` (two loop copies): with `-C llvm-args=-unswitch-threshold=0` the patched L031 anomaly is 29,840 vs base 29,872, xor-q16 25,848 vs 25,904. Follow-up (2026-11-13, same day): `MultilayerPerceptron::update_weights` clips every gradient in a pass of its own, then updates with no clip option (safe: only `train` updates, right after computing the gradients; clipping twice is not idempotent for min > max). xor text F411 33,088 -> 32,144 / 26,128 -> 25,840, L031 26,672 -> 25,972 / 23,448 -> 22,956; cycles F411 1,232 / 478, L031 5,957 / 3,046, trajectories matched. With a clip set (xor + [-1, 1], never fires): F411 1,238 -> 1,237, 476 -> 491; L031 5,974 -> 5,968, 3,078 -> 3,067. A plant skipping the input-bias clip fails `two_layers_match_perceptron_with_clipping`. For `update_all` (anomaly) the same pre-pass saved 232 / 288 B but cost the F411 step 8,489 -> 8,862 (+4.4%, L031 +0.5%), and clipping inside `Dense::gradients` instead grew the image to 32,400 B (the inlined gradient loop got unswitched): both dropped. A select instead of the match (`clip.unwrap_or((g, g))`-style) compiles to the same bytes. A generic fix needs MIN/MAX on `Scalar`, a public (unsealed) trait. At opt s the patch is byte-neutral (+-20 B). F411 anomaly under the other settings: generic 6,279, misched off 6,479, top-down 8,182 (was 6,518: top-down no longer avoids the step's spills), detect 1,332 / 1,350 / 1,326 unchanged; F411 head misched off: step 8,001 (was 9,385; C++ 7,391), predict 2,136, proto predict 2,565. All hashes and trajectories matched; rustc 1.99.1 (no toolchain update, so the tables do not mix compilers). Study scripts and raw runs: session scratchpad `rn-study/`, `pr-runs/`, `pr-var/`. QEMU runs `head` (6 runs; a floored-step plant fails m0-Os). After the softmax's check for a wrapped difference (2026-12-24, core.md): hashes match on the three boards; F411 step 9,350, adapt 8,165,254 (-0.1%), L031 51,224, 45,181,023 (+0.02%), H753 4,398, 3,784,952 (-1.5%); README table left as measured. Prototype head in 64-bit sums (2026-12-25, core.md): update 792 / 7,568 / 609, predict 3,128 / 17,909 / 1,987 (F411 / L031 / H753; with a saturating add per element 4,030 / 20,293 / 2,731), text 31,756 / 31,264 / 31,660; hashes match. The C++ after its #421 is unmeasured.
The `kws` workload (4C) is tinymind's framework-comparison KWS-shaped CNN
(`gen/out/kws_tinymind.hpp`, generated into `bench/src/gen/kws.rs` by `gen.py`;
hash `TM_KWS_HASH`), with per-layer cycles in `kws-profile`. After tuning, Rust
takes 13-27% fewer cycles than the C++ scalar build (F411 186,257 vs 254,900,
2.6% behind +SMLAD's 181,568; L031 649,286 vs 746,112; these are generic-core
figures, with target-cpu since 2026-11-11 F411 189,097: 26% fewer, 4.1% behind), in less RAM, 19% more
flash on the F411 and 2% less on the L031 (at `OPT=s bench/run.sh` 4.1-4.3 KB but
1.8-2.9x slower). 2026-11-09: one-channel stems gather each window once
(`conv2d_gather`: zp-filled padding, folded biases, filter pairs, `Requantizer::apply`
per output: an array of 64 prepared FastRequantizers cost the DS-CNN 3.1 KB of
stack for 0.4% speed) and pointwise runs two pixels per pass (`dot2_pixels`;
four spill on the M4; on the M0+ pointwise is 1% slower). DS-CNN 16.15M ->
13.23M; per layer stem 3.09M -> 1.77M, pointwise 2.60M -> 2.17M, depthwise 0.65M
(82 cycles/output: LLVM unrolls the 25x5 pixel loop and keeps the 9 weights on
the stack; a range-based edge path was slower, 0.70M). Tried and dropped: band
path for C=1 (KWS 286K), word loads + sign-extended lanes (LLVM narrows back to
ldrsb). Also measured worse (2026-11-09), so not adopted: depthwise two
adjacent pixels per pass (DS-CNN 13.23M -> 13.94M; KWS dw 22,807 -> 23,009);
depthwise pixel-outer with every channel's window gathered once (14.68M: the
channel-outer loop with weights and a prepared requantizer per channel wins
despite its per-tap edge checks); dense with the input widened to i16 once and
outputs in pairs (F411 MLP 21,517 vs 21,502, fc1/fc2 slower; L031 43,650 vs
42,514; +244 B stack); 16-bit blocked pointwise (only pays with the opt-in
parallel-DSP flag; by estimate 5-10% slower by default from re-widening the
weights per pixel block). Typed tensors cannot
share a ping-pong buffer, so `infer` scopes them (LLVM overlaps the slots); the
profile runs in its own `#[inline(never)]` frame, or the L031 overflows 8 KB.
The `mlperf-kws` and `mlperf-ic` workloads (F411 only) run the MLPerf DS-CNN
and ResNet-8 translated by `tools/import_tflite`: generate
`bench/src/gen/mlperf_{kws,ic}*.rs` with `tools/import_tflite/mlperf.py kws|ic
--out ... --data ...` first (needs a Python with `tflite`), so they are not in
run.sh's default workloads; CI generates them.
**F411 loop alignment** (2026-11-09): F411 timings depended on where hot loops
fall against the ART accelerator's 16-byte flash lines: a 10-byte code shift
moved the DS-CNN by 11%, and shifting all code by 4/8/12 bytes (cortex-m-rt's
`_stext` in memory.x) moved workloads by up to 1.9%. `bench/.cargo/config.toml`
now builds thumbv7em with `-C llvm-args=-align-loops=16` (Cargo joins it with
the cfg table's `-Tlink.x`; an env `CARGO_TARGET_..._RUSTFLAGS` also joins, so
repeating `-Tlink.x` there fails with "region 'FLASH' already defined"). With
it every timing was identical at offsets 0/4/8/12. Cost: 0-2% on most
workloads at opt 3, trees 2% (flash) / 7.8% (SRAM pool: short loops entered
per tree run the padding), 12% for KWS at opt s (744,585 vs 664,196), up to
1.7 KB flash. All F411 figures were re-measured with it. Not on the L031: 32-bit
flash fetches and 4-byte function alignment mean `_stext` cannot shift code by
2, so there is no sweep to show a gain, and its flash is nearly full.
**Build settings match the C++ Makefile** (Dan, 2026-11-11): `bench/.cargo/config.toml`
sets `-C target-cpu=cortex-m4` / `cortex-m0plus` (the C++ `-mcpu`); before that the
triples tuned for a generic core. Same-day A/B on the F411 (hashes all matched):
DS-CNN 13,225,965 -> 11,850,835, ResNet-8 64,407,536 -> 58,807,476 (parallel-DSP
41,401,469 -> 38,273,811), MLP 21,502 -> 20,437, trees inline 1,841 -> 1,680, pool
9,276 -> 8,828 (flash +5.4 KB); worse: KWS 186,257 -> 189,097 (pointwise 37,789 ->
43,652), 36-tree subset 3,549 -> 3,793, anomaly step 6,437 -> 8,811 (+37%), detect
1,332 -> 1,611. **Anomaly cause (2026-11-11): LLVM's pre-RA machine scheduler**,
which `cortex-m4` enables (generic thumbv7em does not). Same unrolling (76
`smull` in `score` both ways), but it issues a neuron's 8 i64 products before
narrowing any: `score` frame 36 -> 260 B, sp loads 32 -> 131; `train_step` frame
164 -> 580 B, sp loads 47 -> 226. `-enable-post-misched=false` changes nothing;
`-enable-misched=false` (target-cpu kept) on the board: step 6,415, detect 1,350,
train/step 6,994, but MLP 20,437 -> 22,428 (+9.7%), KWS 189,097 -> 196,624 (+4.0%),
xor/trees within 1.3%, all hashes matched. So the bench keeps the scheduler on;
documented as a trade-off. Per-function or per-crate `target-cpu`/scheduler
settings do not exist on stable Rust (Cargo profiles vary opt-level per package,
not rustflags). Code shapes tried to survive the scheduler (2026-11-11), all
dropped: `Dense::forward`'s per-neuron sum `#[inline(never)]` (bit-exact) made
the F411 anomaly worse under both settings (cortex-m4 step 9,042, detect 1,784;
generic 6,887 / 1,695: call overhead and inputs reloaded per neuron outweigh
the spills saved); on a standalone 8x4 Q16.16 reproducer, input-outer order
(acc[o] += x[i]*w[i][o]) and an opaque neuron-loop bound (`black_box`) left
cortex-m4 at 88-90 stack accesses (generic 15). Root cause is in LLVM:
CortexM4Model (cortex-m3/m4/m33/m35p) with FeatureUseMISched; `generic` uses
CortexA8Model without it. Reproduced on clang trunk and llc 18; clang's
default CPU for `-march=armv7e-m` is cortex-m4. Forcing top-down scheduling
(`-misched-topdown` on llc 18, `-misched-prera-direction=topdown` on newer
LLVM) removes nearly all spills on the reproducer (llc 18: 9 stack accesses vs
88; clang trunk: none); bottom-up equals the default, so the bottom-up side
hoists the products. F411 with `-C llvm-args=-misched-prera-direction=topdown`
(2026-11-12, target-cpu kept, hashes matched): anomaly step 6,518, detect
1,326; MLP 20,437 -> 20,835 (+1.9%); KWS
189,097 -> 175,319 (-7.3%, below the C++ +SMLAD 181,568); text anomaly 30,848,
mlp 42,216, kws 24,668. Full A/B the same day (bench/results/topdown-2026-11-12/,
local): DS-CNN 10,790,589 -> 11,875,413 (+10.1%), ResNet-8 58,807,476 ->
59,614,538 (+1.4%), MLP profile +1.7%, KWS profile 182,002 -> 180,069, trees
-2.4%..+0.5% (subset flash 3,793 -> 3,807), xor within 0.3%; anomaly stack
4,304 -> 3,680 B, xor-q16 flash -960 B. L031: every ELF byte-identical: cortex-m0plus
lacks `use-misched`, so the pre-RA machine scheduler skips every function and the
direction flag has nothing to steer (llc 18 on repro.ll: default output ==
`-enable-misched=false`, byte for byte). Forced on (`-enable-misched=true`), it
reorders code but spills the same: ARMv6-M has no SMULL, so every 64-bit
product is a `bl __aeabi_lmul` call, and calls end scheduling regions. Not adopted: the DS-CNN loss outweighs the KWS gain, and the
C++ Makefile has no counterpart. Filed by Dan as
llvm/llvm-project#241851 (2026-11-12; LLVM's AI Tool Use Policy: agents draft,
the human reviews and submits, with a disclosure line). Reproducer and
run.sh: ~/code/llvm-m4-misched/ (local, outside the repo). Re-measured
2026-11-12 before filing, all to the cycle: anomaly step/detect generic
6,437/1,332, cortex-m4 8,811/1,611, misched off 6,415/1,350; MLP 20,437 ->
22,428 and KWS 189,097 -> 196,624 with misched off.
Results (local, gitignored): bench/results/misched-off-2026-11-11/. L031: code differs (KWS +416 B, 224 of
9,406 instructions) but every timing identical to the cycle; anomaly image 30,392 B
(2.3 KB free). `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` joins the config's flags, so to
measure without `target-cpu` edit the config, do not override by env. The
parallel-DSP flag changes only ResNet-8 (KWS and DS-CNN identical with it).
**C++ figures are `-O3` only** (Dan, 2026-11-09): every tinymind (C++) or TFLM number compared with this crate must come from an `-O3` build (host timings too: the examples' Makefile release flags, never `-O2`). tinymind's `results/REPORT*.md` print RAM as max(O2, O3) (`report.py`), so take RAM from `results/raw_*_O3.txt` as (static_ram - baseline) + (stack_bytes - baseline); cycles and flash there are per level. An audit on 2026-11-09 found every cycle figure at `-O3` and fixed eight RAM cells and three L031 flash ranges that had come from the summary. `WORKLOADS="anomaly" bench/run.sh f411 l031` runs one workload. Results and method are in
`bench/README.md`; rerun after changing arithmetic and update the tables.
`bench/gen.py` generates the MLP from tinymind's headers (never hand-copied).
probe-rs is not installed; OpenOCD and arm-none-eabi binutils are.

Toolchain re-measure (2026-11-14, rustc 1.100.0 / LLVM 23.1.5, was 1.99.1 / 23.1.1): every default workload on both boards, plus FFT and KWS at opt s, fft-runtime at 3 and s, MLPerf (F411, and ResNet-8 with parallel-DSP), the F411 settings table (generic / misched off / top-down for MLP, KWS, both MLPerf, anomaly; head with misched off) and the F411 sweeps at opt s; every hash matched. Moves: F411 KWS 189,097 -> 189,015 (max pool 9,527 -> 9,446), DS-CNN 10,790,589 -> 10,806,923, ResNet-8 58,807,476 -> 58,755,508, parallel-DSP 38,273,811 -> 38,519,503, KWS at s 537,118 -> 537,193, head step 9,371 -> 9,374; L031 KWS 649,286 -> 649,090 (max pool 20,192 -> 19,210), KWS at s 1,171,205 -> 1,181,849, xor-q16 5,957 -> 5,942 (inference 4,149 -> 4,134), anomaly 38,569 -> 38,557 / detect 8,096 -> 8,084, head 51,252 -> 51,222, trees quantize 11,292 -> 11,241, MLP 35,710 -> 35,711, FFT static magnitudes 4,863 -> 4,895 (the runtime image still 4,863); settings table DS-CNN generic +32.2% / top-down +9.9%, ResNet-8 generic +10.0% / top-down +0.7%, KWS top-down -7.2%; sweeps 355,889,556 -> 351,627,680 cycles (both modulo 2^32, see verification.md), 424,448 B. Unchanged to the cycle: F411 MLP, xor, anomaly, FFT, trees, MLP profile, misched/top-down MLP and anomaly. Text with 1.99.1 vs 1.100.0 for the same tree differs by at most 16 B (built side by side), so the stale size figures this found were older drift, not the compiler: KWS code+weights F411 8,056 -> 8,072, L031 8,352 / 4,848 RAM -> 8,096 / 4,592; DS-CNN 49,712 -> 46,952; ResNet-8 130,504 -> 128,160 (parallel-DSP 125,496 -> 123,216); all from #89/#91 (2026-11-11), not re-measured by later library PRs. Re-measure sizes with timings. 1.100.0's cargo warns `unused dependency tinymind` for the bench's baseline image (no workload feature); harmless. Gotcha: `bench/src/gen/` is gitignored, so a fresh worktree needs it created and the MLPerf files copied before `mlperf-*` builds. Raw runs: session scratchpad `tc/`.

The `features` workload (2026-11-25, tinymind v19.0 tier1): tinymind's
`benchmarks/tier1_onboard` features group on `tests/sweeps/features_bench.rs`
(make_frame/make_features/hashes/trainer warm-up ported from
tier1_common.hpp; the generators and hash helpers `#[inline(never)]`, else
`main` was 10.8 KB on the M0+). Tables from `tests/golden/features/tables.h`
= tinymind's `gen_tables.cpp` output unchanged (compare-with-cpp rebuilds it
and cmps; `tests/features_bench.rs` builds every table with this crate's
calibration and matches them and all five hashes: first run). build.rs
writes `features_tables.rs`. At opt 3 the one image is 33,628 B on the F411
but overflowed the L031 by 3.6 KB (9.3 KB before the never-inlines), so cargo
features `features-mel` / `features-anomaly` (`features` = both) and run.sh
runs the two on the L031 (24,488 / 23,028 B text; baseline 12,436). Rust opt 3
vs C++ -O3 scalar (raw_features_*_O3*): F411 logmel 49,183 / 46,878, mfcc
2,450 / 4,112, kmeans 3,699 / 3,569, gaussian 1,788 / 1,967, learn 2,728 /
5,461; L031 197,936 / 185,172, 34,650 / 33,567, 24,678 / 23,571, 12,167 /
12,436, 30,244 / 30,700; all match=1. Big code: QKMeansAnomalyTrainer::learn
4.8 KB and run_mfcc 3.5 KB on the M0+ (full unroll). Not tuned yet: log-mel
is the gap (5-7%). Raw: session scratchpad `bench-features/`.

2026-11-25, tier1 digits workloads (`bench/src/digits.rs`, features `digits-int8`/`digits-int4`/`digits-16x8`, one image each; inputs `kDigitPixels` and `HASH_INT8/INT4/16X8` from tests/golden/features/tables.h via build.rs, whose parser now strips nested braces). Timing as tier1_bench.cpp: one untimed call, 33 calls cycling 8 digits, `run_one` `#[inline(never)]`, arena on the stack. All hashes match (QEMU 18 runs, both boards). F411 opt 3: int8 287,802 (C++ -O3 scalar 479,524; DSP 171,384), int4 304,367 (454,157), 16x8 517,458 (452,807); L031: 719,369 (760,608), 742,524 (778,803), 1,122,048 (853,668). Text F411 30,312 / 32,424 / 27,920, L031 29,036 / 31,240 / 26,732 (int4 closest to 32 KB); stack F411 4,688 / 5,864 / 3,592, L031 5,160 / 6,264 / 4,124 (C++ keeps arena and inputs static: 3,128 / 1,684 B static RAM). C++ figures: tinymind's results/raw_*_O3*.txt. 16x8 untuned (roadmap). 2026-11-28: C++ figures refreshed to tinymind v20.0's raw files (#317 changed its kernels, same outputs): int8 F411 477,010 (DSP 166,055), L031 755,739; int4 F411 454,288; C++ text int8 25,096 / 22,016, int4 22,612 / 22,656; stack 828 / 1,620 int8, 1,552 int4 F411. 16x8 O3 unchanged.

2026-11-25, log-mel tuned (y formed in i32, z = y * w one smull): features logmel F411 49,183 -> 43,645, L031 197,936 -> 156,410 (C++ 46,878 / 185,172), hashes match. Supersedes "Not tuned yet: log-mel" above.

2026-11-28, `mlperf-sww` (bench/src/sww.rs, F411 only; gen files from `mlperf.py sww --out/--out-stream/--data`, CI generates them; compare-with-cpp runs the host check and caches the model). Both modules in one image (163,112 B). forward 3,554,643 (C++ -O3 scalar 5,477,628, SMLAD 2,121,407), step 285,102 (348,939 / 170,473); hashes 0x9D79D229 both. Per-layer step cycles through the generated Hook (the first real user of hooks). Started at step 386,669 (pointwise 1-pixel 7.4 c/MAC); single-pixel pointwise kernel (conv.rs `pointwise_pixel`, C >= PAIR_MIN_CHANNELS): widened x once -> 342,039, four filters/pass -> 285,102. Without the C gate KWS's 16-in dense head went 1,601 -> 2,034 (F411) / 3,347 -> 3,794 (L031) and the image +1.1 KB; gated, KWS images byte-size identical to master. Digits, MLPerf kws/ic images unchanged in size. M0+ not measured for C >= 32 single pixel. Raw: session scratchpad `bench-sww/`, `bench-kws/`.

2026-12-01, tier1 `digits-palette` (both boards) and `mnv3` (F411 only; >32
KB like the C++), phase 4 of the v21.0 plan. build.rs counts the five model
features (one per image) and sets `cfg(digits)` (replaces the pairwise
`compile_error!`s); hashes HASH_PALETTE 0x7779D53D, HASH_MNV3 0xBAA285DC
(TFLM's outputs) from tables.h. All hashes match (QEMU 30 runs, both boards).
F411 opt 3: int8 287,801, int4 304,366, palette 335,273 (C++ 482,218; DSP
183,503), 16x8 409,122, mnv3 1,275,193 (C++ 1,415,032; DSP 910,571); L031:
719,369, 742,524, 792,859 (823,192), 854,511. **digits.rs has its own
insertion-sort median**: `sort_unstable` (quicksort 3.3 KB + ipnsort 0.7 KB
on the M0+) made the L031 palette image 33.5 KB at opt 3; at opt s it took
1,214,209 cycles. With the local median every model image is 3.3-4.0 KB
smaller and no timing moved (int8 719,369 both ways; 16x8 F411 408,880 ->
409,122 vs 2026-11-25). Harness-wide (`crate::median`) would shrink every
image but invalidate every recorded size: not done, a candidate with a full
re-measure. Text F411 26,824 / 28,936 / 32,600 / 25,880 / 94,628, L031
25,020 / 27,228 / 30,480 / 28,612; stack F411 4,592 / 5,768 / 5,992 / 4,000 /
6,160, L031 5,072 / 6,176 / 6,412 / 4,600. C++ (raw_*_O3, v21.0): palette F411
29,420 / 3,128 static / 1,472 stack (raw `stack=`, as the
int8/int4/16x8 rows; 1,240 above the harness), L031 24,752 / 1,684 /
2,164; mnv3 62,096 / 3,348 / 612 (corrected 2026-12-01, 0.3.11 audit). mnv3 Rust image: rodata 34.5 KB (weights
21.7 KB + requantizers + tables), `forward` fully inlined 35.7 KB. Palette
per layer on the F411 (hook profile, temporary): int8 / palette stem
22,496 / 29,813, c2 200,293 / 212,599, dw 10,439 / 14,403, pw 15,560 /
26,862, fc 17,247 / 33,588 (68,181 before the group decoder); the conv gap
is run-time weights vs constants folded into code, not decoding. Raw:
session scratchpad `bench-final/`, `bench-final2/`, `prof-*/`.

2026-12-01, `digits-blob` (phase 5): the int8 model's blob module bound
from gen_tables.cpp's `kDigitsBlob` (build.rs table `DIGITS_BLOB`, u8 ->
`blob_from_bytes`), bind timed as tier1_bench.cpp (`bind` never inlined;
one untimed, 33 timed), then forward through a closure over the params (the
other images' `run_one` unchanged). Hash = HASH_INT8. F411 opt 3: bind
78,732 (C++ -O3 72,502), forward 335,057 (478,564), text 40,564, stack
6,904; L031 at opt 2 (42.6 KB at 3: run-time requantizers keep both paths
in every layer, `run_one` 8.2 KB -> 21.1 KB on the M0+; 28.5 KB at 2, 18.3 KB
at s): bind 123,884 (C++ -O2 118,001), forward 887,720 (851,486), int8 at
opt 2 823,478 (788,671), text 29,168, stack 6,316; params_ram 892 both (=
C++). run.sh / CI build `l031,digits-blob` at 2. QEMU 6 runs match. Raw:
session scratchpad `bench-blob/`, `bench-blob-o2/`.

2026-12-01, one-output depthwise (phase 6): `mlperf-sww` step 285,102 ->
274,092 (dw layers 5,335 / 17,739 / 23,911 / 29,241 -> 4,630 / 15,473 /
19,305 / 25,808), forward 3,554,643 -> 3,551,210, text +32 B; baseline
re-measured first, to the cycle of 11-28. Every other image byte-identical
(objcopy binaries of digits-int8, digits-palette, kws, mlp, mnv3 on the F411,
digits-int8, digits-palette, kws on the L031, before/after). C++ SWW figures
now v21.0's (REPORT_mlperf.md at 63aa6bb: forward 5,351,521 / SMLAD
2,110,104, step 343,037 / 164,422; TFLM unchanged). Raw: session scratchpad
`sww-base/`, `sww-new/`.

2026-12-02, tier1 `detect` / `detect-ssd` and `train` / `train-q`
(phase J of the v23.0 plan; bench/src/detect.rs, train.rs). Tables and
hashes from tables.h via build.rs (floats: strip `f`, add `.0` to whole
numbers or rustc types `0` as an integer); the SSD inputs (left out of the
golden) regenerated by build.rs's port of gen_tables.cpp's `anchors` and
tier1_common's `lcg`/`makeDetectionInput`, asserted first against the
golden's small set (anchors, boxes, scores). Both use an insertion-sort
median (`crate::median`'s sort_unstable put 4 KB on the M0+: the L031
detect image overflowed by 3.9 KB with it). All hashes match (F411 15,
L031 detect + bias images). **Detection, F411 was 1.6-1.8x the C++**
(corrected 2026-12-03, see below: half of it was `decoded` not inlined)
(fast 134,601 / 75,411; regular 137,530 / 88,855; SSD 6,273,200 /
3,663,992), L031 within 5% (649,525 / 616,184; 722,127 / 700,163). Cause
measured: compiler_builtins soft f64 is 1.96x libgcc's on the F411 (1,000
dmul+dadd: 320,796 vs 164,040 via a C++ micro-image built with the
framework_comparison board code in the scratchpad); SSD decode of all
1,917 anchors 2.46M of a 4.94M call. WRONG (2026-12-03): "with LTO
compiler_builtins' __aeabi_* are local, so libgcc cannot override them".
They are LOCAL in the ELF only because the linker always makes
STV_HIDDEN symbols local in its output. `-C link-arg=libgcc.a` does nothing
because an archive is searched only for undefined symbols; libgcc's
OBJECT files as link-args do override (see 2026-12-03). The "layout
sensitivity" (4,943,103 with an extra profiling function) was inlining. Four running maxima
(library, as the C++ #333) moved nothing measurable. **Training**: the
generated Trainable is now `const fn new` + in-place `reset`; bench keeps
params, deltas (per method's DELTA_SIZE) and arena in statics through
`cortex_m::singleton!` (cortex-m `critical-section-single-core`), else a
by-value `M::init()` temp doubled the 2.6 KB params on the stack. F411
forward 310,822 vs C++ 436,604; backward f32 from +9% (head) to -22%
(bias), Q12.20 +35% (head) to -25% (bias). **L031: only bias fits 8 KB
RAM** (QEMU m0, stack + static: f32/q bias 7,432/7,712; head 9,384/9,672;
bias_head 11,080/11,360; sparse 11,344/11,632; last_two 10,800/11,088; the
C++ 7.0-7.4 KB): the generated digits forward keeps ~4 KB on the M0+
stack. Follow-up: shrink the arena forward's M0+ stack. bias f32 opt 2:
fwd 827,553 / 789,093, bwd 2,048,176 / 1,654,986; bias q opt 3: fwd
720,483 / 786,797, bwd 80,662 / 372,237. Raw: session scratchpad
`bench-final/`, `bench-j/`, `prof/`, `micro/`.

2026-12-03, detection gap re-examined (Dan asked after 0.3.12). (1) libgcc
override works: extract `_arm_muldivdf3.o _arm_addsubdf3.o
_arm_truncdfsf2.o` from `thumb/v7e-m+fp/hard/libgcc.a` and pass each as
`-C link-arg=<obj>` (CARGO_TARGET_THUMBV7EM_NONE_EABIHF_RUSTFLAGS joins the
config's flags); LTO on, no duplicate-symbol error: compiler_builtins'
routines are WEAK (`nm` on its rlib: W __aeabi_dmul etc.; rustc puts
link-arg objects after the rlib, so the weak copies are pulled, then lose
to libgcc's strong ones and are gc'd; corrected by the 0.3.13 audit), ELF then has libgcc's 596 B dmul / 630 B dadd instead of
the 22 B `__aeabi_dmul` shim + 792 B generic `__muldf3` (864 B `__adddf3`).
addsubdf3.o also carries f2d/i2d/l2d/ui2d/ul2d. (2) Profiling (C++ image in
scratchpad `detprof/`: framework_comparison board code + tier1_common.hpp +
tables.h, built like `micro/`): decode of all 192 anchors C++ 126,700, Rust
~246,000 (Rust routines) / ~143,000 (libgcc). Adding the profiling code
(even never called) moved Rust fast 133,932 -> 108,045: not placement but
inlining. In the stock image `run_one` inlined `forward` (3,292 B) with
`decoded` out of line (a call per NMS candidate per kept box, box returned
through memory); in the profiling image `forward` was out of line with
`decoded` inlined. Fix (library, PR detection-decoded-inline):
`#[inline(always)] decoded` + `#[inline(never)] decode_into`. F411 fast
134,601 -> 107,082, regular 137,530 -> 111,942, SSD 6,273,200 -> 4,873,167
(detect-ssd image fast/regular 107,662 / 112,420); profiling layout 110,191
(layout-independent now). With libgcc + fix: 79,937 / 84,923 / 3,817,734
(C++ 75,411 / 88,855 / 3,663,992: +6% / -4.4% / +4.2%). L031 +0.6%
(653,218 / 726,710; was 649,525 / 722,127). Sizes F411 SSD image 433,788
(libgcc 433,740), L031 32,408; stack 57,080 / 7,196. v6-m libgcc double
routines are soft-fp C (muldf3.o etc., need __clzsi2): L031 detect image
overflowed flash by 1,144 B with them; not measured. Bench default stays
Rust's routines (users get those); libgcc is a documented recipe and an
extra column. Raw: session scratchpad `detfix/`, `detprof/`.

2026-12-06, tier1 `tta` / `tta-small` (#357; v24.0 plan step 5's board
timings). Helpers `tests/sweeps/tta_bench.rs` (driftInput8, calibrateDigits,
hashDigitsAdapted, kTtaTargets word order = per layer mean_q16 then var_q8,
`const fn targets_from_words`), host check `tests/tta_bench.rs` (targets ==
kTtaTargets, hash == HASH_TTA 0x40B50EEA, first run; MSRV-skipped: arena
views). Plants failing it: drift offset 25, momentum 2, observe on odd frames;
drift rounding +1 for +2 is EQUIVALENT (every input's (x+128)*3 mod 4 is 0 or
1). build.rs: TTA_TARGETS (i64, `LL` stripped), HASH_TTA. Arena and frames in
`cortex_m::singleton!` statics, as the C++'s globals: on the stack the L031
small image needed 9,080 B (QEMU m0; 5,528 + 1,548 static after). L031
`tta-small` = forward_adapted only, targets a flash static (C++
TTA_BOARD_SMALL); 32.6 KB at 3 (overflow 284 B), 32,744 B at 2 (fits with
24 B to spare after sharing one `expect` message; never-inlining the input
helpers made it worse): run.sh and CI build it at 2, beside the C++ O2 (no
C++ L031 O3 raw). F411 opt 3 / C++ O3 / O3 SMLAD: forward 288,621 / 440,221
/ 165,651; calibrate 496,817 / 538,222 / 266,603; adapted observing 555,604
/ 560,572 / 287,965; not observing 301,742 / 438,990 / 164,494. L031 opt 2 /
C++ O2: 1,374,516 / 1,163,952; 836,189 / 790,783. RAM structs = C++ (1,344,
640, 672). Text F411 51,628 (C++ 50,324), L031 32,744 (29,396). Observing
costs 2.1x (M4F) / 1.4x (M0+) the C++'s: not tuned (follow-up). With frames
on the stack the F411 forward was 294,641 (statics moved it to 288,621).

2026-12-06, overlapped layers (step 6), F411 only, not a standing
workload: importer modules swapped into the mlperf-ic image (temporary
harness: forward(x, arena) with a singleton arena) and mlperf-sww. ResNet-8
importer overlap off 57,801,819 cycles, arena 49,152, RAM 49,156 static +
8,804 stack, text 164,776; default (10 layers banded) 60,022,390 (+3.8%),
33,792, 33,796 + 9,964, text 182,952 (+18 KB: a kernel copy per band
shape). SWW forward default 3,551,210 (no overlap), `overlap="all"` 1-row
4,628,997 (+30%, arena 4,008), 4-row 4,237,441 (4,992). Digits and
MobileNetV3: no layer overlaps in any mode (arenas unchanged). DS-CNN
importer: 16,000 -> 11,840 with "all" (not timed). Raw: session scratchpad
`ovb/`.

## NUCLEO-H753ZI (2026-12-12)

The third board. tinymind (C++) has no H7 board support, so `board.rs`'s
`h753` module is this crate's own (RM0433): LDO supply (PWR_CR3 is
write-once per power-on), VOS1, HSI 64 MHz -> PLL1 M=4 N=50 P=2 -> 400 MHz,
AXI/AHB 200, every APB 100, FLASH_ACR 2 WS + WRHIGHFREQ 2; USART3 TX on PD8
AF7 (the VCP; BRR 868 from PCLK1); DWT needs its LAR unlocked (0xC5ACCE55) on
the M7 or CYCCNT stays 0; I- and D-cache on (cortex-m `SCB::enable_dcache`).
RAM = the 128 KB DTCM (the F411's size), flash 2 MB.

- Build: same triple as the F411, `target-cpu=cortex-m7` (FPv5-D16: f64 in
  hardware), own target dir `target/h753`. Cargo 1.100 *joins*
  `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` with `.cargo/config.toml`'s (checked with
  `cargo build -v`: both `target-cpu=cortex-m4` and `cortex-m7` on the rustc
  line), so run.sh, CI and emit-intermediates.sh set the whole set through
  `RUSTFLAGS` (which replaces every configured flag, `-Tlink.x` included).
- OpenOCD: `target/stm32h7x_dual_bank.cfg`. The plain `stm32h7x.cfg` maps bank 1
  only: the 1.76 MB sweeps image "programmed" with `no flash bank found for
  address 0x08100000` and failed verify. run.sh now says when flashing fails.
- STLINK-V3 VCP is `/dev/serial/by-id/*_STLINK-V3_<serial>-if02` (V2-1:
  `*_STLink_<serial>-if02`); run.sh globs `*_<serial>-if02`.
- Cargo 1.100's new build-dir layout (fresh target dirs) puts `--emit` output
  in `<release>/build/<pkg>/<hash>/out/<stem>.<ext>`, not `deps/`;
  emit-intermediates.sh's `collect` searches both.
- First run 2026-12-12: every workload's hash matches (24 images, the three
  MLPerf, the whole `sweeps` image, 18 sweeps); most workloads ~2x fewer cycles
  than the F411 (MLP 7,837 vs 19,149). Not investigated: five of six `f32`-delta
  training backward passes take ~F411 cycles (0.85-1.09) while forwards are
  1.9x faster; trees quantize 716 vs 637. Raw: scratchpad only.
  bench/results/f411-*.txt are stale (2026-11-10 and older, gitignored): never
  compare against them; xor-q8 there is 190 cycles from between #266 and #267
  (other trained weights), which first made the H753 look slower.
- xor Q8.8 only 1.42x (Q16.16 1.79x), measured 2026-12-12 with temporary
  loops in xor.rs (not kept): same 309-instruction `feed_forward` on both
  cores (5 `sdiv`, one per neuron: `(x - x0) / (x1 - x0)` in
  `activation::linear_interpolation`, divisor opaque to LLVM). 1,000-step
  dependent chains: `add.w r,r,r,lsl #3; eor` M7 3,102 / M4 2,091; plain
  `add; eor` 2,089 both (M7 shifted-operand +1 cycle when the shifted register
  was just written); `add.w lsl #8; and; sdiv` M7 11,022 / M4 9,057 (shift in
  place of sdiv 4,106 / 3,137: sdiv ~8 vs ~7 on these operands). Fixed input
  vs cycling 4 inputs: both cores save 25-55 cycles (not a predictor issue).
  Not tried: making the interpolation's divide a shift (delta_x is a power of
  two; the C++ divides too, and the result must stay bit-exact).

2026-12-12, re-measure of every default workload on all three boards (F411
also MLPerf), rustc 1.100.0 as before, all hashes match. Against the docs
(checked figure by figure, not by spot checks: an earlier "reproduced
exactly" from spot checks was wrong): unchanged to the cycle except F411
features logmel 43,645 -> 43,612, mfcc 2,450 -> 2,447, kmeans 3,699 -> 3,625,
gaussian 1,788 -> 1,780 (learn 2,728 same); digits-blob forward 335,057 ->
337,138 (bind same; 17% over int8, was 16%); mnv3 1,275,193 -> 1,275,749;
train forward head 310,822 -> 312,489, bias 313,842 -> 315,510, bias_head
310,737 -> 312,402, sparse 310,695 -> 312,360, last_two 310,780 -> 312,447
(all_bias_head and every backward same); MLP profile fc2 1,344 -> 1,348; FFT
forward 41,991 -> 41,989, magnitudes 2,731 -> 2,701; L031 FFT forward 91,430
-> 91,426. Not re-run: the F411 `detect` image (detect-ssd runs by default),
FFT at opt s and fft-runtime, the L031 opt-s variants. Library code changed
between their dates and now (0.4.0/0.4.1), not the compiler. Raw: session
scratchpad `f411/`, `f411b/`, `l031/`, `h753/`.

2026-12-12, tinymind (C++) H753 figures (its #381, cc9ed68): every C++
figure in the H753 tables is from its `raw_*_h753_O3*.txt` (digits models
from the `_layers` images, as for the F411: int8 244,187 / SMLAD 101,201;
the non-layers image says 242,472). Its float backward is ~F411 cycles too
(head 125,708 F411 / 144,163 H753), so not port-specific. Rust slower than
C++ scalar on the M7: TTA observing +5%, head backward f32 +12%, Q12.20 +13%;
SSD detection level (f64 in hardware on both). The same pass found the C++
FFT figures stale: "best measured" F411 ~82,900 / L031 ~101,600 was
pre-#284 code (#284, 2026-11-15, SSAT + out-of-line stages). Now quoted:
fft_onboard raw_{f411,l031,h753}_O3 N=256, QFFT1D 50,165 / 124,247 /
27,117, QRFFT1D 24,103 / 60,255 / 12,969 (its own full-scale random input,
imaginary zero; not our samples). And the 2026-12-12 re-measure check had
missed F411 16x8 409,122 -> 408,880 and image sizes (it compared cycles
only): F411 16x8 25,880 -> 25,872, blob 40,564 -> 40,004, mnv3 94,628 ->
94,632, train 84,980 / 80,132 -> 84,388 / 79,540, features 33,628 ->
33,416; L031 palette 30,480 -> 30,484, blob 29,168 -> 29,164, tta 32,744
-> 32,736, features 24,488 / 23,028 -> 24,548 / 23,024. Compare sizes too
(scratchpad `*/sizes.txt` against the docs), and check each cell, not
mere presence of the number anywhere.

2026-12-12, trees quantize on the M7 (Dan asked). Cause: float compares.
Temporary asm probes in trees.rs (not kept), 1,000-step dependent chains,
cycles/step M4 / M7: `vcmp; vmrs APSR_nzcv; it; vmov` 4.3 / 9.0, with a
dependent vadd 6.2 / 12.0, `vcmp; vmrs; vselgt` (M7) 10.0, vdiv.f32 15 /
18 (two independent chains 28 / 33: not pipelined on either), vadd 2.2 /
3.0, `vcvt; vmov r; vmov s; vcvt` 6.2 / 10. `quantize_features` had three
compare rounds per feature in one dependent chain. Importer now emits
`half = from_bits(0.5.to_bits() | sign(v))`, `((v + half) as i32).clamp(+-1e9)
+ zp`: equal to the old float if/clamp for all 2^32 f32 (host, 11 zp/range
pairs incl. +-_ZP_LIMIT; `as` saturates, NaN -> 0 both ways); test_parity
20/20 identical; a plant (sign bit dropped) fails it. Boards: quantize F411
637 -> 535, L031 11,241 -> 9,304, H753 716 -> 472; text F411 56,388 ->
56,084, L031 32,512 -> 32,384, H753 51,284 -> 50,964. `main` (whole
workload inlined) got other register allocation, so other trees cells
moved: F411 pool flash 8,828 -> 8,708, SRAM 7,751 -> 7,724, inline 1,680
-> 1,679, forest pool 2,054 -> 2,050, subset flash 3,793 -> 3,955 (+4.3%,
pool 16-aligned both times), SRAM 3,345 -> 3,363; H753 pool 5,520 -> 5,522,
inline 812 -> 814, subset 2,323 / 2,324 -> 2,359 / 2,396, pool RAM 5,790
-> 5,702; L031 unchanged but quantize. Raw: scratchpad `qprobe*/`, `qfinal/`.

2026-12-12, full-covariance Gaussian in the `features` workload (tinymind
#375): `full_gaussian_score_32x1` (`QGaussianAnomaly<32, 1, 528>`, tables
kFull* and HASH_FULL_GAUSSIAN 0xAF586801 from tables.h via build.rs; the
host test builds the same tables from the 400 learning samples' population
covariance, first run). All three boards, every hash: F411 5,332 (C++ -O3
5,683), L031 12,039 (12,153), H753 2,501 (2,417); see int8.md for the
two-row form. Same run, other features cells (layout moves): F411 logmel
43,626, mfcc 2,448, kmeans 3,702, gaussian 1,782, learn 2,729; L031 kmeans
24,672, gaussian 12,170, learn 30,241 (mel unchanged); H753 logmel 21,292,
mfcc 995, kmeans 1,737, gaussian 792, learn 1,616. C++ F411/L031 figures
refreshed to #375's raw files (moved by 1-16 cycles). Text F411 35,048,
L031 24,548 / 25,112, H753 35,576. Raw: session scratchpad `feat/`.

2026-12-12, `person` / `person-all` / `person-rows` (tinymind #380, v26.0
`SUITE=person`), F411 and H753 (C++ has both; L031 skipped, as the C++).
`mlperf.py person`: TFLM's person_detect.tflite fetched from
tensorflow/tflite-micro at TFLM_REV 18811372 (sha256 808cfdfc...; the file in
tinymind's TFLM checkout has the same hash), three importer modules (default,
overlap "all", row_stream True: stage of 12 layers, windows 3/1 rows),
make_person.py's inputs (rng 1234 + len("person"), 4 x 9216), hash vs
`TM_PERSON_HASH` 0x9602DBF1 from backend.hpp: all three IDENTICAL on the
first run; arenas 55,296 / 46,080 / 17,664 = the C++ generator's. One image
per plan (`person-all`/`person-rows` imply `person`; the three would need
~1 MB of weights in one image), arena in a singleton static, X in flash
(the C++ memcpys into a 9,216 B gIn). Every hash matches on both boards and
QEMU m4 3/s/z (9 runs, 26 s for 6). F411 opt 3: 32,066,794 / 32,209,421 /
34,742,936 (C++ O3 scalar 48,068,165 / 48,238,327 / 54,104,943; SMLAD
22,725,002 / 22,588,093 / 25,873,814; TFLM CMSIS 29,257,710); H753
15,788,154 / 15,875,625 / 17,841,606 (C++ 26,745,747 / 26,845,236 /
29,285,568; SMLAD 14,318,208 / 14,006,499 / 15,215,845; TFLM CMSIS
16,486,785: the Rust default 4% fewer). Text F411 377,168 / 377,332 /
396,860 (baseline 13,316), H753 377,504 / 377,540 / 396,396 (13,408); stack
3,964 / 3,964 / 4,620 (H753 4,628; baseline 512 / 564). Code+weights =
text - baseline - 36,864 inputs: Rust 326,988 vs C++ 280,212 (weights
207,968 both; rest 119 KB vs 72 KB, not investigated). Stage through the
hook 17,717,795 vs its 12 layers' 15,031,431 in the default plan (+18%);
C++ SMLAD 12,647,183 vs 11,329,898 (+12%). Raw: scratchpad `person/run`,
`person/h753`.

2026-12-13, every workload on the H753 again (Dan asked whether every
benchmark and comparison had run on the M7; the docs had a 19-row summary).
One run at opt 3 (30 images incl. detect, MLPerf, the three person plans),
every hash matching. Moved against the 12-12 figures with the library
unchanged (bench main.rs/person.rs and Cargo features changed): mnv3
661,779 -> 658,104 (image +4 B), logmel 21,292 -> 21,346, mfcc 995 ->
1,008, full-cov 2,501 -> 2,528, FFT 25,318 -> 25,301, person 15,788,154 ->
15,788,218; repeated twice to the cycle. Code-offset sweep (memory-h753.x
`_stext = ADDR(.vector_table) + SIZEOF(.vector_table) + N`, temporary):
N = 4/8/12 moved mlp, kws, digits-int8, mnv3, mlperf-kws, features by
<= 0.03% (align-loops absorbs it; `main` stays put for 4 and 8). Settings
(temporary copy of run.sh with other RUSTFLAGS): no target-cpu / misched
off / top-down vs cortex-m7: MLP +19.7/+31.4/+7.6%, KWS +16.8/+26.2/+3.1,
DS-CNN +49.6/+8.9/+21.5, ResNet-8 +11.2/+3.5/+1.8, person +42.7/+16.4/+19.6,
anomaly step +18.2/+19.7/+23.7, detect +13.6/+8.6/-2.9: no llvm#241851
effect on the M7 (CortexM7Model). Generic build's ELF says VFPv4-D16.
Parallel-DSP flag: ResNet-8 24,364,332 (-7.2%, F411 -34%), text -4,864;
KWS, DS-CNN, person unchanged. opt s and z for all 30 images (table in
bench/README.md). Rust slower than C++ scalar on the M7: blob bind +5%,
TTA observing +5%, full-cov +5%, 6 of 12 training backward (f32 head
+11.5%, last_two +5.1%; Q head +13.1%, bias_head +5.3%, last_two +4.3%,
sparse +0.1%). The 12-12 H753 table's "xor Q8.8, one training step 260"
was the inference figure (step 307). Trees subset: flash 2,359 vs DTCM copy
2,396 (D-cache). Not on the H753: C++ heads (the F411/L031 harness is gone),
micro_speech (no Rust workload on any board; C++ tier1 `speech`). The H753
STLINK-V3 dropped off USB once mid-run (topdown ResNet-8); after a replug
everything reran clean. Raw: session scratchpad `m7full/`.

2026-12-13, `features` on all three boards after the learning-step squares
(see int8.md), every hash matching; QEMU features + sweeps on m4/m0 at
3/s/z all match. F411 logmel 43,635, mfcc 2,449, kmeans 3,718, gaussian
1,786, full 5,334, learn 2,509; L031 156,410, 34,650, 24,672, 12,170,
12,039, 11,450; H753 21,354, 1,009, 1,736, 783, 2,501, 1,274. Text F411
34,344, L031 24,548 / 23,684, H753 34,664; stack 2,916 / 2,708 / 2,628 /
2,916. C++ figures now tinymind #383's raw_features_*_O3*.txt (F411 46,947
/ 2,742 / 3,577 / 1,964 / 5,686 / 2,930; L031 only learn moved, 25,550;
H753 27,082 / 1,187 / 2,026 / 1,022 / 2,463 / 2,058: its H753 score rows
rose with code placement only, per #383's message). Raw: session
scratchpad `sync383/`. The compare script ran against a clone of tinymind
at 73a8a75 in the scratchpad (`TINYMIND_DIR`), since ../tinymind's working
tree was on another branch.

2026-12-13, `digits-16x8` on all three boards after the 16x8 2x2 blocks and
fast requantizer (details and every intermediate figure in `int8.md`, "16x8
blocks and fast requantizer"): F411 309,392, H753 155,414, L031 853,464, all
hashes matching. Per-layer figures came from a temporary `Prof` hook in
bench/src/digits.rs (cycle stamps between layers, printed after the run),
kept out of the tree; its patch was in the session scratchpad (`b16/`).
The H753 is the board where inlining the 64-bit requantizer path helps
(147,532 inlined vs 155,414 cold); F411 and image size favour cold.

2026-12-13, C++ figures refreshed to tinymind (C++) v26.1 (`ee0b926`: #385
FFT clamp skip on Thumb-1, #386 blocked portable kernels + 32-bit log-mel
pre-emphasis, every board re-measured). No Rust figure moved (no board run:
the library did not change). Every C++ cell in docs/benchmarks.md,
bench/README.md, README.md, docs/bit-for-bit.md, docs/int8.md and
docs/tflite-mobilenet-v3.md re-read from the v26.1 raw files (framework
comparison: cycles from `raw_*_O3.txt`, flash from the `REPORT*.md` O3
column, RAM recomputed as before; tier1: `med=`, text/static/`stack=` from
the raw `size` line; old -> new map by diffing raw files, then each cell
checked against the raw file itself, since the same old number can map to
several new ones). Conclusions that flipped (Rust / C++ scalar, F411 unless
said): digits int8 287,801 / 250,088 (+15%), int4 +20%, palette +27%, 16x8
+26% (L031 16x8 853,464 / 673,564: +27%; H753 int8 level, int4 +8%,
palette +13%, 16x8 +5%), MobileNetV3 level (+0.1%), ResNet-8 58.76M /
49.25M (+19%; H753 -3%), SWW forward +4%, log-mel +12% / L031 +19%, L031
real FFT 55,823 / 48,943 (+14%), TTA observing +50% (H753 +46%), training
forward +23% (H753 +15%), blob forward 337,138 / 266,052. Still ahead:
MLP, KWS (20% / 10% / 35%), DS-CNN 7% (H753 20%), person 6% (H753 16%),
SWW step 20%, L031 digits int8/int4/palette 4/5/3%. Pre-existing staleness
found on the way: the F411 MLP +SMLAD row was v18.2's 10,227 cycles /
5,896 B / 124 B; #317 (v20.0) made it 9,664 / 7,676 B / 180 B. C++ FFT
code on the M0+ re-measured (arm-none-eabi-g++ 13.2.1, `run()` wrapper +
`butterflyStage<true>` compiled alone): 416 B at -Os, 696 B at -O3, plus a
256 B bit-reversal table (the old 392 / 584 B + "1 KB table" was pre-#284).
Raw maps: session scratchpad `v261/`.

2026-12-14, C++ figures refreshed to tinymind (C++) `d5311e3` (#388, after
v26.1: portable DotRows4 for int8 dense and single-pixel pointwise layers
from 16 inputs, not Thumb-1; out-of-line 2x2 pointwise for >= 128 channels
under GCC; zero point folded into the bias for pointwise <= 16 channels;
strided padded depthwise reads windows directly instead of through a ring;
every board re-measured; tuned on the H753 against this crate, per its
message). No Rust figure moved (library unchanged, no board run). Same
method as the v26.1 refresh (raw diff 1,763 values in 86 files, then each
cell read from the raw file). Conclusions that flipped (Rust / C++ scalar):
F411 MLP 19,149 / 13,464 (+42%, was -9%; C++ code 9,352 B, RAM 124 B), H753
MLP 7,837 / 7,483 (+5%, was -27%); F411 person 32,066,794 / 31,048,123
(+3%, was -6%; H753 -7%, was -16%); F411 SWW step 274,092 / 235,568 (+16%,
was -20%; forward +9%, was +4%; H753 both -3%, were -17% / -23%);
MobileNetV3 F411 1,275,749 / 1,229,680 (+4%, was level; H753 -18%); KWS
flash F411 Rust 8,072 vs C++ 8,196 B (-1.5%, was +21%). Moved without
flipping: KWS -19 / -9 / -33% (was -20 / -10 / -35%), digits F411 int8 +18%
(243,584), palette +30%, H753 int8 +3% (was level), int4 +7%, palette +18%,
L031 int8 -3%, ResNet-8 flash +15%, TTA observing +53% (H753 +47%), blob
forward +30% (H753 +16%), training forward +14 to +27% (H753 +8 to +19%),
head backward f32 +11%. Unchanged: DS-CNN cycles within 0.1%, ResNet-8
within 0.1%, int4 F411/L031, 16x8, FFT, features, detection, TFLM, the
SMLAD rows of the MLP, KWS, DS-CNN, ResNet-8, SWW, digits int8/palette and
TTA (moved: person 22,484,824 / H753 13,869,474, MNV3 913,010 / 583,421,
int4 H753 107,148).
tier1 `speech` raw files moved too (H753 frame 83,894, model 692,445): no
doc quotes them. Docs changed: docs/benchmarks.md, bench/README.md,
README.md, docs/bit-for-bit.md, docs/int8.md, docs/tflite-mobilenet-v3.md,
CHANGELOG [Unreleased]. Raw maps: session scratchpad `sync388/`.

2026-12-15, C++ figures refreshed to tinymind (C++) v26.2 (`b082c67`: #389
one-channel convolutions of up to 16 taps compute four outputs at a time
from the input rows, scalar and SMLAD builds, not Thumb-1, so no L031 raw
file moved; #390 the AVX2 form, x86 only; #391 release; every Cortex-M board
re-measured, outputs bit-exact). No Rust figure moved (library unchanged, no
board run). Same method as the d5311e3 refresh (raw diff: 1,639 values in 88
files; rawdiff.py now drops `toolchain=` from tier1 `img=` lines, which v26.2
added and which had left every tier1 value unpaired; each cell then read from
the raw file). Conclusions that flipped (Rust / C++ scalar): F411 KWS 189,015
/ 178,691 (+6%, was -19%; vs SMLAD 166,194 14% behind, was 4%); H753 person
row-streamed 17,841,085 / 17,598,152 (+1%, was -1%). The Rust stem is still
faster per layer: KWS F411 98,406 / 109,339 (-10%, was -35%), L031 400,956 /
480,397 (-17%, unchanged), H753 52,116 / 67,333 (-23%, was -49%); the F411
KWS gap is pointwise 43,652 / 35,710 and dense 1,601 / 1,057. Moved without
flipping: KWS H753 -19% (was -33%; vs SMLAD 104,839 12% ahead, was 17%),
KWS C++ flash F411 10,808 B (Rust 25% less, was 1.5%), H753 11,048 B (28%
less), C++ RAM 5,120 / 5,124 B; digits F411 int8 +23% (233,161), int4 +26%,
palette +35%, H753 int8 +9% (130,357), int4 +13%, palette +25%; MobileNetV3
F411 +5% (1,213,197), H753 -16% (786,761); person F411 +4% (30,691,215; rows
+4%), H753 -5% (16,678,296); blob forward F411 +37% (245,498), H753 +25%
(136,212), the C++'s blob-over-int8 overhead 5% / 4% (was 7% / 5%); TTA
forward F411 +24%, observing +57% (C++ observing pass 121,658 cycles), H753
+14% / +54%, calibrate +41%; training forward F411 +20 to +32% (head +31%),
H753 +15 to +27%; head backward f32 F411 +9% (125,706; was +11%). ResNet-8
H753 C++ 26,941,647 -> 26,941,550 (no % change). Unchanged: everything on the
L031, MLP, DS-CNN, ResNet-8 F411, SWW, 16x8 (all boards), FFT, features,
detection, TFLM, and the SMLAD rows of MLP, DS-CNN, ResNet-8, SWW and 16x8.
Docs changed: docs/benchmarks.md, bench/README.md, README.md,
docs/bit-for-bit.md, docs/int8.md, docs/tflite-mobilenet-v3.md, CHANGELOG
[Unreleased] (the d5311e3 entry rewritten for v26.2), roadmap. Raw maps:
session scratchpad `sync262/`.

2026-12-15, F411 KWS gap (after the v26.2 sync made the C++ 178,691 against
Rust 189,015; Dan asked to close it, then chose to leave it). Re-measured
on master: 189,018. Per layer the Rust is ahead in sum (177,752 vs C++
179,412: stem -10.9K, pool -0.7K; pointwise +7.9K, depthwise +1.4K, dense
+0.5K, GAP +0.3K). Cycle stamps inside the real `infer` (temporary
AtomicU32 stamps, `black_box` on each tensor): zero c1 1,823, stem 105,179
(98,407 alone), pool + zero p1 9,927, depthwise + zero + copy 23,543,
pointwise 43,813, GAP + the 784 B copy 3,583, dense 1,675. So ~6.8K is the
stem inlined into `infer` (scheduler spills; top-down recovers it, see
above) and ~3.7K the harness's zeroing and scope copies (the C++ harness
reuses two static buffers). The profile image, where every layer is out of
line (two call sites each), runs `infer` in 181,926 (174,123 with both
changes below): below the C++. Its stem has weights and requantizer
multipliers folded to immediates and reads the input rows directly (no
window copy): near the best shape for this layer. Tried (F411 unless said):
(1) pointwise one pixel per pass for C <= 16 (the C++'s form;
`pointwise_filter`): pointwise 43,650 -> 39,943, KWS 186,735; L031
646,764 (pointwise 138,649 -> 136,739); **H753 92,690 -> 97,250**
(pointwise 23,467 -> 26,124: the M7 prefers the pair). No cfg tells the
M4 from the M7, so not adopted. The two-pixel form spills its 8 weights
(~14 `ldr [sp]` per pair); one pixel still reloads them (8 per output).
(2) Persistent tensors passed into `infer` (no zeroing, no copies):
187,947 alone; with (1) 181,386 (superadditive: codegen context); costs
~1.2 KB RAM unless one byte arena is viewed as typed tensors. (3) Weights
packed as i16 pairs for `smlabb`/`smlabt` (behind `black_box`): LLVM
unpacked them, pointwise 42,539. (4) `#[inline(never)]` on
`conv2d_gather`: stem 144,848 (needs its constants folded). Patches:
session scratchpad `kwsgap/`.

2026-12-17, `trees-compact` (bench/src/trees_compact.rs, its own image: the
packed forms alone, same EXPECT_HASH as `trees`). All three boards, opt 3,
hashes match (QEMU trees + trees-compact 3/s/z both cores too). gbdt / forest
packed: F411 6,876 / 1,949, L031 8,223 / 2,176, H753 4,590 / 1,410 (pool
8,708 / 2,050, 17,780 / 3,936, 5,522 / 1,265). Text F411 31,484, L031
30,156 (fits at 3), H753 31,452. Tables 2,512 + 645 B vs pools 7,560 +
2,580 B. `gbdt::forward_compact` is 8,808 B on the F411: every tree's walk
inlined (as the C++ policy's eval). `#[inline(never)]` on the walk: text
25,484 / 25,472 / 25,564, cycles F411 9,103 / 2,340, L031 11,683 / 2,840,
H753 6,165 / 1,596 (slower than the pool on F411 and H753): not adopted.
Every `trees` cell reproduced to the cycle on all three boards. Raw:
scratchpad `bench-ct/`, `bench-ct-noinline/`.
L031 `trees-compact` at opt s (2026-12-17, release 0.4.5 audit: the pool
figures are from the `trees` image at s, so the docs had compared s with 3):
gbdt / forest 11,810 / 3,092, text 19,848, stack 704; docs now quote these
(-34% / -21% vs the pool), the opt-3 figures beside them.

2026-12-19, `faults` (bench/src/faults.rs on tests/sweeps/faults_bench.rs;
C++ tier1 `IMG=faults`, v27.0): first run, every hash matching on the three
boards; tables and hashes from the features golden via build.rs, rebuilt by
`tests/features_bench.rs`. First figures F411 / L031 / H753: bands 37,527 /
92,439 / 19,164, 9-feature classifier 3,071 / 9,843 / 1,717, 32-feature
22,230 / 50,808 / 10,408. Then (a) the centroid's moment from running totals,
bins walked with `enumerate().rev()`: 35,603 / 79,671 / 18,480. The same sum
walked with `(first..=last).zip(..).rev()` was worse on Armv7-M (40,485 /
84,668 / 21,487): the iterator shape, not the idea. (b) capped square from
halves on ARMv6-M: 7,591 and 43,463, features image full Gaussian 12,039 ->
9,826. Tried, no: one whitening row at a time for F = 9 (F411 4,317, H753
2,466). L031 needs two images (whole: 9.1 KB over). `run.sh` now expands
`features`/`faults` for the L031 only as whole words, so a half can be named
in WORKLOADS. QEMU features + faults + sweeps, both cores, 3/s/z: 21 runs
match.

2026-12-19: the whole `sweeps` image (a + b) no longer fits the H753 either
(121 KB over its 2 MB); run `WORKLOADS="sweeps-a sweeps-b" bench/run.sh h753`
(1,451,436 and 845,896 B of text; every report matched).

2026-12-19, `autoencoder` (bench/src/autoencoder.rs; C++ tier1
`IMG=autoencoder`, v28.0): every hash matching on the first run. One row per
output: F411 54,144, L031 95,707, H753 22,968 against the C++'s 37,309 / 94,010
/ 20,117. Four rows at a time (int8.md "Four rows at a time"): 38,171 / 95,502
/ 15,585. Re-measured with it: MLP 14,257 / 35,577 / 5,665 (RAM by difference
76 / 232 / 8 B: the H753 baseline's own stack, 564 B, is nearly the MLP's 572);
digits, MobileNetV3, blob, TTA, training `forward` 1-6% fewer (tables).
Thresholds of 8, 16 and 32 inputs: 16 best on the MLP and autoencoder, no
difference on KWS, digits, MNV3, TTA. KWS, MLPerf, person, heads, xor, and
every other L031 figure moved under 0.2% and keep their published values (the
wake word's `step` on the H753, 143,914 -> 142,060, updated). Settings: F411
the scheduler off is now 5% faster for the MLP (13,564) and 1% for the
autoencoder (37,644); H753 `target-cpu=cortex-m7` still beats everything.
Opt s/z rows re-run for MLP, digits, MNV3 (the H753 digits at s, 270,765 on
2026-12-13, was 287,617 on 0.4.7's code and is 286,135 now: older drift, not
this change). Raw: scratchpad `ae_final.txt`, `all_boards.txt`,
`rest_boards.txt`, `l031_all.txt`, `opt_*.txt`, `set_*.txt`, `base_*.txt`.

## Release 0.5.0 (2026-12-25)

Every workload ran on the three boards (rustc 1.100.0, tree `e3f2161d`), and
again from `v0.4.12` the same day, so the CHANGELOG's percentages compare the two
versions, not tables of mixed dates. All hashes match. Whole models -3.4%
(streaming wake word `forward`, F411) to +3.3% (row-streamed person detection,
F411); single layers up to +9.3% (person `conv24` row-streamed, H753). Person
detection's images grew 13 to 16 KB on the F411 and the H753, the MobileNetV3's
4 KB, the wake word's 4.7 KB; the KWS network's shrank 1.0 to 1.5 KB net of
the baseline's growth. The secondary tables (opt-level `"s"`/`"z"`, compiler
settings on the F411 and the H753, `fft-runtime`, the parallel-DSP flag) were
measured again too; the overlap table and the libgcc column were not. On the
DS-CNN the F411's "scheduler off" and "top-down" swapped places against the
2026-11-14 table (+9.2% and +0.9%, were +1.0% and +9.9%); not investigated.
A whole default run takes 3 minutes on the H753 and 4.5 on the F411.

## Training with limited Q-format sums (2026-12-26, #280)

`train`/`train-q` measured again on the three boards after the #436 port, against
the C++'s raw files at `e0e2a57`; all hashes match. Q12.20 backward against the
previous figures: F411 -8% (head) to +7% (bias), H753 -1.4% to +10.2% (bias).
The previous F411 figures date from several versions back, so not all of the
F411's difference is this change; the f32 ones moved up to +5.6% (last_two).
The L031's `train-q-bias` image overflows at opt 3 by 16 B (1.8 KB more code) and
is built at 2: 80,662 -> 84,541 backward, 726,641 -> 839,169 forward. Tried and
dropped: the limited path in a `#[cold]` closure (120 B bigger), one shared
`deltas_fit` (does not fit at 3 either), one shared scan too (40 B smaller at 2).
Its WORKLOADS name is `train-q-bias`; `train-q` on the L031 builds every method and
cannot link.

Measured again with exact input deltas (C++ `49b64ea`, whose raw files the tables
now quote) and rustc 1.101.0: only Q12.20 `backward` moves, F411 -1.3% to +0.1%,
H753 +0.1% to +4.4% (bias), L031 +2.6%. The F411's Q12.20 image grows 3.3 KB (one
sum per layer in `i64`), and the L031's at opt 3 is 2.1 KB too large.

## Release 0.6.0 (2026-12-26)

Every workload and every secondary table (opt levels, compiler settings,
`fft-runtime`, the parallel-DSP flag) ran on the three boards with rustc 1.101.0
(LLVM 23.1.8) on #281's code; all hashes match. Not measured again: the overlap
table and the libgcc column. Compiler alone, same code, against 1.100.0: F411 80
of 82 timings within 1% (largest +2.0%, k-means score), L031 56 of 57, H753 80
of 82. Code alone, against 0.5.0 with 1.100.0: whole models within 2%, training
`backward` -8% to +10% (+15% with exact input deltas), the L031's Q12.20 training `forward` +16% (opt 2 since
#280). The F411 training `forward` takes about 1% more than in #280's tables
(315,978 against 312,701) with either compiler; not investigated.

## Faster multi-channel convolutions and additions (2026-12-26, for 0.6.1)

The F411 training `forward`, 1% slower in 0.6.0 than in 0.5.0: only the image with
six training methods, and only its Add layer (40,386 -> 43,714 cycles; its
parameters are not constants there); one method alone took 277,040 in both. The
fix and the convolution's are in `int8.md` (`FastAddInput`, "SMLAD by default").
Measured again on the three boards with 1.101.0, all hashes matching: kws,
digits (all forms), mnv3, tta, train, train-q, mlperf-*, person; the build
options and `"s"`/`"z"` only for the images whose code changed (ResNet-8, digits
int8, mnv3). Unchanged to the cycle or within 0.2%: kws, 16x8, mnv3, mlperf-kws,
mlperf-sww, person. L031: within 0.1%, the weight-blob model +1.0%. The overlap
table was not measured again. Per layer, F411, one method (C++ in brackets):
c1 21,784 (26,455), c2 201,064 -> 172,064 with the `zip().take()` form, the final one not profiled (157,498), add 15,634 -> 9,003
(12,350), maxpool 2,323 (2,066), dw 9,004 (9,020), pw 16,403 (14,120), fc 10,966
(12,296). What is left in c2 is widening the weights once per output row.

## Test-time adaptation's variance fix (2026-12-28, for 0.6.3)

`tta` before (`e18f36c8`, which gives the published figures of 0.6.1 to the
cycle) and after, rustc 1.101.0, hashes match: observing F411 513,843 ->
512,721, L031 1,373,370 -> 1,393,188, H753 305,020 -> 290,008; `calibrate` F411
455,814 -> 454,476, H753 264,873 -> 251,514; the rest within 0.2%. The L031
image fits by 68 B (32,700): the first forms overflowed it by 744 B (a copy of
the variance per output grid) and 560 B (the limit loops unrolled into
`QTtaAdapter::new`). Library growth or another compiler can overflow it. The
first timings that day came from rustc 1.100.0, since the local `stable` was
behind CI's: run `rustup update stable --no-self-update` before measuring, and
check `strings <elf> | grep 'rustc version'`. The C++'s H753 figures are of its
commit 4d331b2 (v29.2).

**Outputs written by `forward` instead of returned** (2026-12-31, the API change of 0.9.0),
old and new tree built with the same compiler, 35 images on the three boards, every hash
matching. Dense layers no longer copy their result: the digits MLP takes 14,616 -> 14,167
cycles on the F411, 5,719 -> 5,891 on the H753 (stack 760 -> 572 B) and 36,066 -> 36,521 on
the L031; the autoencoder 38,490 -> 37,847, 16,018 -> 15,705 and 93,008 -> 92,505. Everything
else moved by 1.1% at most, and most images are up to 160 B smaller.

**One perceptron, `feed_forward` returns the outputs, the final code of 0.9.0** (2026-12-31).
Every workload was run again on the three boards with rustc 1.101.0, and every published figure
is from that run, but for the dated ones. Master before the change against after: xor Q8.8
training step F411 -11%, H753 -8%, L031 -2%; xor Q16.16 L031 -8%, F411 +1.4%, H753 +1.9%; the
int8 images did not change. `mlperf.py` needs `TINYMIND_DIR` when
tinymind is not the sibling directory.

## Heartbeat classifier (`ecg`, `ecg-profile`; 2027-01-01, C++ `SUITE=ecg` at `0bbbb75`)

F411 121,620 (C++ scalar 110,107, SMLAD 86,588), L031 300,711 (292,703), H753 63,217
(63,997, SMLAD 53,962); every hash matches. The L031 image holds 12 beats, as the C++'s, and
`ecg-profile` overflows its flash by 2 KB. On the F411 the loss is in the first convolution
(7x1, 2 channels to 8: 83,905 against 73,607) and the first depthwise layer (11,885 against
8,733); the two narrower depthwise layers, the dense layers and the softmax are faster than the
C++'s. Not worked on yet: a candidate for the 7-tap shapes with few input channels.
