---
paths:
  - "src/recurrent.rs"
  - "src/recurrent/**"
  - "examples/har_activity.rs"
  - "examples/common/har_driver.rs"
  - "tests/lstm_sweep.rs"
  - "tests/har_golden.rs"
  - "scripts/cpp/lstm_sweep.cpp"
  - "examples/air_quality.rs"
  - "examples/common/airq_driver.rs"
  - "tests/airq_golden.rs"
  - "examples/elman_temporal_xor.rs"
  - "examples/common/elman_driver.rs"
  - "tests/elman_golden.rs"
  - "tests/rnn_sweep.rs"
  - "tests/sweeps/rnn.rs"
  - "scripts/cpp/rnn_sweep.cpp"
  - "examples/elman_vowels.rs"
  - "examples/common/vowels_driver.rs"
  - "tests/vowels_golden.rs"
  - "examples/gru_xor.rs"
  - "examples/common/gru_xor_driver.rs"
  - "tests/gru_xor_golden.rs"
  - "examples/lstm_sinusoid.rs"
  - "examples/lstm_sinusoid_float.rs"
  - "examples/common/sinusoid_driver.rs"
  - "tests/sinusoid_golden.rs"
---

# LSTM (`LstmNetwork`), Elman (`ElmanNetwork`), GRU (`GruNetwork`) and their examples

Porting notes moved out of CLAUDE.md (2026-11-11). They load when a file under
`paths:` is read. The Rust <- C++ map is the layout table in CLAUDE.md; add new
hard-won detail here, and new files to `paths:`.
The history of the C++ recurrent fixes (R1-R5) and what is next
is in `.claude/notes/roadmap.md`. The int8 cells are in `int8.md`.

## One network, three kinds of cells (2026-12-30)

`LstmNetwork`, `GruNetwork` and `ElmanNetwork` were three copies of one network. Now
`src/recurrent.rs` holds `RecurrentNetwork<V, C, O, IN, HID, OUT, G, Opt>` and the three
names are aliases; `src/recurrent/cells.rs` holds what differs (sealed `CellKind` for the
associated types, `Cell` and `GatedCell` for the arithmetic; `Lstm<H>`, `Gru`,
`Elman<H>`), and `src/recurrent/inference.rs` holds `InferenceElman`. `CellKind` is apart
from `Cell` so that a user's struct naming a network needs no activation bounds. The sections
below still describe the arithmetic, which did not change: every recurrent sweep and golden
passes unchanged. Host times of the four recurrent examples: equal or up to 6% faster.
Kani: the five recurrent proofs take 68 to 187 s each.

**Never copy the cells to the stack** (2026-12-30, found in review): `self.hidden.map(..)` moves
the whole layer, and an array of gate deltas is as large as the gates. `set_gradients` takes an
iterator that computes each cell's deltas as they are needed. Frames of `train` on thumbv7em at
3 (`objdump`, LSTM 9-32-6 / Elman 1-32-6 / GRU 2-8-1): 248 / 144 / 648 B in 0.8.0, 5,704 / 432 /
352 B with arrays, 240 / 136 / 648 B now. Getters use `each_ref()`.

## `src/recurrent.rs`, `examples/har_activity.rs`, `examples/common/har_driver.rs`

C++ source: `cpp/neuralnet.hpp` (`LstmNeuralNetwork`, `LstmHiddenLayer`, `TrainableLstmHiddenLayerNeuron`, `ChainBackPropagationThruTimePolicy` and the recurrent chain calculators), `examples/har_activity`

2026-11-09, against tinymind #257 (`TINYMIND_REF` 0425b66). `LstmNetwork<V, H, O, IN, HID, OUT, Opt = Sgd>`, one hidden layer (the C++ multi-layer recurrent chain is not ported; it trains since tinymind #263, so it can be). Stable Rust cannot write `[_; 4 * HID]`, so gate connections are `[[Connection; 4]; HID]` (`GatedNeuron`); nesting order = the C++ flat index `n * 4 + g`, so init draws line up. Gate order candidate (H = TF hidden activation), input, forget, output (Sigmoid), cell output `Tanh(c) * o`; `c = (f * c_prev) + (cand * i)`. Init order: inputs, input bias, cells (OUT each), hidden bias, outputs (1 unused each), recurrent (last). Forward latches h[t-1] into the recurrent layer first (#257's `latchPreviousOutputs`), sums are bias + inputs + recurrent, accumulated source-outer (same per-target order). Train: output deltas, raw dL/dh (`calculateAndSetRawNodeDeltas`), `computeGateDeltas` with each activation's derivative (left-assoc products as written), gradients output/hidden-bias, recurrent (`h[t-1] * gate delta`, LSTM recurrent delta = gate delta), input and input bias; recurrent-layer and input node deltas skipped (nothing reads them). Updates layer by layer (output, recurrent, input) with one optimizer step first (since #264); bias clipped like the weights (since #264); recurrent layer has no bias. `reset_state` zeroes c, h and the latched h. Checked by `tests/lstm_sweep.rs` (golden from `scripts/cpp/lstm_sweep.cpp`, UBSan clean: 7 configs incl. har's 3-16-4, Q8.8, ReLU/linear, asymmetric clip, Adam; sequences 1-12 with resets, every 7th step untrained, outputs + all weights hashed per step), 4 float LSTM runs in `tests/float_mlp.rs` (f64 golden, f32 live), and `tests/har_golden.rs` (stdout + 3 CSVs, byte-identical first run; 31 s debug). Plants that fail the sweep: in-place h write (R2), reset keeping h (R5), hidden bias untrained, forget delta with c[t], dL/dc regrouped, recurrent gradient with h[t] (R4), Adam stepping twice, recurrent sum dropped, cell init reversed. har's C++ is built with `-ffp-contract=off` (double sin/cos data). tinymind #262 (`965f00f`) rewrote har: classes walking/upstairs/downstairs/sitting (stairs are time reversals: sawtooth, only sample order separates them), lr 0.05 with no momentum (`HarNetworkInitializer`), trains every step (the zero-tolerance skip is gone), 60 epochs, nearest-centroid + chance baselines, `--readout-only` (input, input-bias and recurrent weights restored after every step; compared live by compare-with-cpp.sh, no golden). Ported byte-identical first run, 91.5% (readout-only 50%); 92.5% (185/200) since #264's bias-gradient clipping; #267 (SGD step rounded to nearest) raised the learning rate 0.05 -> 0.1 (at 0.05 the unbiased steps left 8 of 10 C++ seeds at chance): 76.5% (153/200, a weak data seed; the C++ README reports 89.6% over 10). C++ `SAWTOOTH_RMS` literal is 0x1.279a74590331cp-1, one ulp below 1/sqrt(3) rounded: copy literals, don't recompute (an ulp there is an equivalent mutant at this output resolution anyway). Host timing (best of 5, at 965f00f): Rust release 4.16 s vs C++ -O3 5.37 s. Kani `lstm_never_panics` (Q8.8 1-1-1, unwind 6, ~80 s; a reachable planted assert fails it; an unreachable one, `h != 1`, passed, so plants must be reachable). panic-never covers Q16.16 3-16-4, Q8.8 ReLU/linear, Adam, f32, f64 AdamFloat. `output_pre_activations`/`predicted_class` (tinymind #293, 2026-11-20): see core.md's neuralnet notes; har picks its class with it (output byte-identical, as the C++ said). Not ported: inference-only LSTM, `setWeights` (GRU and Elman since 2026-12-18, below)

## `examples/air_quality.rs`, `examples/common/airq_driver.rs`, `tests/airq_golden.rs`

C++ source: `examples/air_quality/air_quality.cpp`

Ported 2026-11-14 at `3d89270`, byte-identical first run (stdout, `airq_loss.csv`, `airq_forecast.csv`). 1-16-1 LSTM, Tanh/Sigmoid, `GradientClipByValue` [-1, 1], lr 0.5 (`toQ` truncates here, unlike the MLP examples' `lround`), momentum/acceleration at the C++ defaults, zero-tolerance skip before `train`, state reset every 24 steps, 15000 epochs (Rust release 19.4 s, C++ -O3 18.1 s). Synthetic series: glibc `rand()` seeded 7 after the seed-1 weight init; `std::pow(x, 2.0)` is written `x * x` (gcc folds it; compare-with-cpp confirms with -ffp-contract=off); `rand() / RAND_MAX` = `/ i32::MAX`. The loss is flat from epoch 27 (0.00156059): every error is inside the 1/128 zero-tolerance band, so nothing trains. tinymind #280 (ported 2026-11-15 at `7336296`, byte-identical first run) stops at the first epoch with no trained sample: 28 epochs, stdout says "up to 15000" and "Training complete after 28 epochs (...)", forecast unchanged, loss CSV = first 28 rows; the unused includes are gone. Golden test runs the default (was `air_quality 100`); compare-with-cpp checks the goldens against the fresh C++ default run. Plant: reset at `t % 24 == 1` fails (stdout line 4). The real-data path (`AirQualityUCI.csv`, `;`-separated, decimal commas, -200 missing, `istringstream >> double` = `parse_leading_f64`) matched the C++ once by hand (UCI zip, 7674 values, 20 epochs, all three files); the file is not in the repo, so CI does not check it.

## `ElmanNetwork`, `examples/elman_temporal_xor.rs`, `tests/rnn_sweep.rs`

C++ source: `cpp/neuralnet.hpp` (`ElmanNeuralNetwork` = `RecurrentNeuralNetwork` with `RecurrentHiddenLayerConfig`, depth 1), `examples/elman_temporal_xor`

Ported 2026-12-18 at `b082c67` (item 1a of the plan Dan approved that day: GRU/Elman training, int8 transformers, qbridge/qbatchnorm). C++ order that matters: hidden sum = bias term, `+=` the inputs' sum (from 0, by source), `+=` the recurrent sum (from 0); in fixed point the grouping is exact, but floats see it (a planted swap of the two `+=` passes rnn_sweep and elman_golden and fails float_mlp). `latchPreviousOutputs` runs at the start of `feedForward`, so `reset_state` not zeroing the recurrent outputs is an equivalent mutant only if nothing reads them before the next forward pass (nothing does). Hidden delta = `(sum_o w * delta_o) * H'(y)`; recurrent gradient = h[t-1] * hidden delta (R4, fixed upstream); update order output, recurrent, input (+bias), irrelevant since each connection reads only itself. Weight init order: inputs, input bias, hidden, hidden bias, output neurons (one unused draw each), recurrent. Forward sums are accumulated source-outer (`accumulate`, no indexing): the first draft indexed `n.connections[j]` and failed the panic-never link at opt z on both targets.

`QValueRoundUp` got `Tanh`/`Sigmoid` (same tables, `TableFormat` for round-up i32/i16): all three C++ recurrent examples use `QValue<16,16,true,RoundUpPolicy>`; a Q16r sigmoid on the tanh table fails rnn_sweep (line 33) and elman_golden.

Checks: `tests/rnn_sweep.rs` + `tests/sweeps/rnn.rs` (golden from `scripts/cpp/rnn_sweep.cpp`, 76 lines; `Kind` struct with `Gates`, so GRU joins as a second Kind; ten configs: q16.16r 1-8-1, q16.16 2-6-3, relu/linear scale 3, q8.8 clip, q8.8r relu/sigmoid asymmetric clip, q8.8r tanh/linear, 1-1-1, Adam, decay schedule, q16.16r Adam + decay); on the device in bench `sweeps-a` (`rnn_match=1` m4/m0 3/s/z; a dropped recurrent sum fails m0-Os). `tests/elman_golden.rs` (stdout + `elman_temporal_xor.csv`; Elman 100%, MLP 51.0851%; both byte-identical first run). `tests/float_mlp.rs` 4 Elman runs (f64/f32, SGD, Adam, RMSprop; C++ `runRecurrent<Kind>`), first run. Plants that fail rnn_sweep: recurrent sum dropped, hidden delta without the derivative, input-bias update dropped, recurrent gradients skipped. Kani `elman_never_panics` (Q8.8, 41 s) and `elman_round_up_never_panics` (`QValueRoundUp<i16, 8>`, 47 s): two steps with training and a reset, everything symbolic, unwind 6; a planted assert fails it. panic-never: five Elman configurations plus a round-up MLP.

## `GruNetwork`, `examples/gru_xor.rs`, `tests/gru_xor_golden.rs`

C++ source: `cpp/neuralnet.hpp` (`GruNeuralNetwork`, `GruHiddenLayer` ~2348, `TrainableGruHiddenLayerNeuron` ~1410), `examples/gru_xor`

Ported 2026-12-18 at `b082c67` (item 1b). `GruNetwork<V, O, IN, HID, OUT, Opt = Sgd>`: no `H` parameter, because the C++ GRU layer uses `SigmoidActivationPolicy` for both gates and `TanhActivationPolicy` for the candidate whatever the bundle's hidden activation (the sweep's "relu" runs train the same GRU). `GatedNeuron` is now generic over the gate count `G` (LSTM 4, GRU 3), `set_gradients` takes an iterator of per-cell delta arrays (no copy). Gate order update (z), reset (r), candidate (n) = C++ `n*3 + g`. Forward, per cell after the latch: `prev = cell.output`; z and r sums = bias + inputs + recurrent; candidate sum = bias + inputs, then `+= r * U_n h` after r is computed; `h = prev + z * (n - prev)` (C++ writes it without a literal 1, R3). Deltas (`computeGateDeltas`, products left to right): `dn = dLdh * z * tanh'(n)`; z: `dLdh * (n - prev) * sig'(z)`; r: `dn * recurrentSum * sig'(r)`; n: `dn`. Recurrent gradients use `getRecurrentGateDeltaForNeuron`: the candidate's is `dn * r`, the others the gate delta (precomputed once per cell as `recurrent_deltas`; the C++ recomputes the same product per source neuron). `reset_state` zeroes h, the saved h[t-1] and the latched recurrent outputs. Checks: rnn_sweep's `Gru` Kind (C++ `GruNeuralNetwork<V, IN, HiddenLayers<HID>, OUT, TF>`, Gates 3), same ten configs as Elman, golden 152 lines (Elman lines unchanged), ASan+UBSan clean, matched first run; the Rust sweep's runs come from one `runs!` macro over a type macro per network. Plants failing it (all at line 77, the first GRU line): candidate recurrent delta without r, r applied to the whole candidate sum, z and 1-z swapped, update delta with h[t] for h[t-1], reset delta regrouped, candidate delta regrouped, reset keeping h. Float: 4 GRU runs in float_mlp (f64/f32, SGD, Adam, RMSprop), first run. `gru_xor`: 2-8-1, round-up Q16.16, lr 0.5, momentum 0.9, acceleration 0, `GradientClipByValue` [-1, 1], weights [-0.5, 0.5] (seed 1), samples seed 7, `toQ` = lround, inputs `ValueType(x, 0)` = `from_int`; stdout and both CSVs byte-identical first run. Its error curve is flat at 0.065815 from the first report (iteration 500): every case's squared error is under the zero tolerance (1/128; worst 0.0836^2 = 0.0070), so no later sample trains; same in the C++. Kani `gru_never_panics` 82 s, `gru_round_up_never_panics` 85 s; panic-never five GRU configurations; a planted reachable assert fails both. Not ported: multi-layer GRU, PyTorch GRU import for the float network (conventions differ: PyTorch z = 1 - z here, and its b_hn sits inside r).

## `InferenceElman`, `examples/elman_vowels.rs`, `tests/vowels_golden.rs`

C++ source: `ElmanNeuralNetwork<..., false>` in `cpp/neuralnet.hpp`, `examples/elman_vowels/elman_vowels.cpp`

Ported 2026-12-23 at `c85771b`. `InferenceElman` follows `InferencePerceptron` (public weight fields, `const fn new`, hand-written derives), but the state is an argument (`feed_forward(&self, x, &mut state)`), so the network can sit in flash; the C++ keeps it in the network (`resetState` = a state of zeros). Swept in `rnn_sweep` (`runInference`: 4 configurations x 4 weight sets x 40 sequences, the last with Q8.8 sums that wrap), beside a trainable network with the same weights. Example: one `GlibcRand(2)` for the weights then the shuffles; rates 0.01, 0.5, 0.1 from the example's own float bundle, not the defaults; the class is the arg-max of the outputs summed in `f64`. The C++ Q4.4 network needs 8-bit Q storage: its lines (`/^ *Q4\.4/`) are cut from the C++ files in `compare-with-cpp.sh` and from the goldens. All files matched on the first run. Plants: no recurrent sum, no output bias, the output activation in the hidden layer fail the sweep (only the first and last also fail the example: its accuracies are coarse); no `reset_state` in training fails the example; truncated conversions pass every golden, so the driver has its own unit test for them.

## LSTM sinusoid: `examples/lstm_sinusoid.rs`, `examples/lstm_sinusoid_float.rs`, `tests/sinusoid_golden.rs`

C++ source: `examples/lstm_sinusoid/lstm_sinusoid.cpp`, `examples/lstm_sinusoid_float/lstm_sinusoid_float.cpp`

Ported 2026-12-18 at `b082c67` (item 1c), no library change: both run on `LstmNetwork` (1-16-1, Tanh/Sigmoid, round-up Q16.16 and `f64`). One driver, `sinusoid_driver.rs`, `run` and `run_float` (the float half `cfg(feature = "std")`; each example and the test `#[allow(dead_code)]` the module). `lstm_sinusoid`: init seed 1 (`srand(1)` before the static network; `srand(7)` after, but nothing draws), `SinusoidNetworkInitializer` lr raw 6554 (= `VT(0, 6554)`, not `toQ(0.1)` = 6554 too), momentum and acceleration 0, `GradientClipByValue`, trains every step (no zero-tolerance skip), 20,000 epochs over 20 samples with the state carried across the wrap; last-epoch error measured after feed_forward, before train; held-out phase 0.5, warm-up 19 steps then 40 predictions (one-step and free-run, each from `resetState`). `lstm_sinusoid_float`: each network built after `srand(7)` (no separate init seed), Q weights `RandomGen` in [-0.5, 0.5], f64 `rand() / RAND_MAX - 0.5`; lr `toVal(0.2)` (lround -> 13107), momentum and acceleration 0 on both; Q clipped [-1, 1], f64 not (the float bundle has no clip policy); evaluation on phase 0. The float bundle is the same one `scripts/cpp/float_mlp.cpp` uses, so the f64 LSTM matched without changes. All four files byte-identical on the first run (C++ -O3 with and without `-ffp-contract=off`: same bytes; the compare script uses it). Release Rust 1.3 s vs C++ 1.6 s (fixed). Golden test 57 s in debug (the two tests in parallel). Plants: f64 weights `/ (RAND_MAX + 1)` PASSES (weights move ~2e-10; equivalent at `%g` output resolution, float_mlp pins f64 bits); acceleration left at its default fails the float stdout at line 3; persistence on phase 0 fails the fixed stdout.
