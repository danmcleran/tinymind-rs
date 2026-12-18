---
paths:
  - "src/recurrent.rs"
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
---

# LSTM (`LstmNetwork`), Elman (`ElmanNetwork`) and their examples

Porting notes moved out of CLAUDE.md (2026-11-11). They load when a file under
`paths:` is read. The Rust <- C++ map is the layout table in CLAUDE.md; add new
hard-won detail here, and new files to `paths:`.
The history of the C++ recurrent fixes (R1-R5) and what is next (GRU)
is in `.claude/notes/roadmap.md`. The int8 cells are in `int8.md`.

## `src/recurrent.rs`, `examples/har_activity.rs`, `examples/common/har_driver.rs`

C++ source: `cpp/neuralnet.hpp` (`LstmNeuralNetwork`, `LstmHiddenLayer`, `TrainableLstmHiddenLayerNeuron`, `ChainBackPropagationThruTimePolicy` and the recurrent chain calculators), `examples/har_activity`

2026-11-09, against tinymind #257 (`TINYMIND_REF` 0425b66). `LstmNetwork<V, H, O, IN, HID, OUT, Opt = Sgd>`, one hidden layer (the C++ multi-layer recurrent chain is not ported; it trains since tinymind #263, so it can be). Stable Rust cannot write `[_; 4 * HID]`, so gate connections are `[[Connection; 4]; HID]` (`GatedNeuron`); nesting order = the C++ flat index `n * 4 + g`, so init draws line up. Gate order candidate (H = TF hidden activation), input, forget, output (Sigmoid), cell output `Tanh(c) * o`; `c = (f * c_prev) + (cand * i)`. Init order: inputs, input bias, cells (OUT each), hidden bias, outputs (1 unused each), recurrent (last). Forward latches h[t-1] into the recurrent layer first (#257's `latchPreviousOutputs`), sums are bias + inputs + recurrent, accumulated source-outer (same per-target order). Train: output deltas, raw dL/dh (`calculateAndSetRawNodeDeltas`), `computeGateDeltas` with each activation's derivative (left-assoc products as written), gradients output/hidden-bias, recurrent (`h[t-1] * gate delta`, LSTM recurrent delta = gate delta), input and input bias; recurrent-layer and input node deltas skipped (nothing reads them). Updates layer by layer (output, recurrent, input) with one optimizer step first (since #264); bias clipped like the weights (since #264); recurrent layer has no bias. `reset_state` zeroes c, h and the latched h. Checked by `tests/lstm_sweep.rs` (golden from `scripts/cpp/lstm_sweep.cpp`, UBSan clean: 7 configs incl. har's 3-16-4, Q8.8, ReLU/linear, asymmetric clip, Adam; sequences 1-12 with resets, every 7th step untrained, outputs + all weights hashed per step), 4 float LSTM runs in `tests/float_mlp.rs` (f64 golden, f32 live), and `tests/har_golden.rs` (stdout + 3 CSVs, byte-identical first run; 31 s debug). Plants that fail the sweep: in-place h write (R2), reset keeping h (R5), hidden bias untrained, forget delta with c[t], dL/dc regrouped, recurrent gradient with h[t] (R4), Adam stepping twice, recurrent sum dropped, cell init reversed. har's C++ is built with `-ffp-contract=off` (double sin/cos data). tinymind #262 (`965f00f`) rewrote har: classes walking/upstairs/downstairs/sitting (stairs are time reversals: sawtooth, only sample order separates them), lr 0.05 with no momentum (`HarNetworkInitializer`), trains every step (the zero-tolerance skip is gone), 60 epochs, nearest-centroid + chance baselines, `--readout-only` (input, input-bias and recurrent weights restored after every step; compared live by compare-with-cpp.sh, no golden). Ported byte-identical first run, 91.5% (readout-only 50%); 92.5% (185/200) since #264's bias-gradient clipping; #267 (SGD step rounded to nearest) raised the learning rate 0.05 -> 0.1 (at 0.05 the unbiased steps left 8 of 10 C++ seeds at chance): 76.5% (153/200, a weak data seed; the C++ README reports 89.6% over 10). C++ `SAWTOOTH_RMS` literal is 0x1.279a74590331cp-1, one ulp below 1/sqrt(3) rounded: copy literals, don't recompute (an ulp there is an equivalent mutant at this output resolution anyway). Host timing (best of 5, at 965f00f): Rust release 4.16 s vs C++ -O3 5.37 s. Kani `lstm_never_panics` (Q8.8 1-1-1, unwind 6, ~80 s; a reachable planted assert fails it; an unreachable one, `h != 1`, passed, so plants must be reachable). panic-never covers Q16.16 3-16-4, Q8.8 ReLU/linear, Adam, f32, f64 AdamFloat. `output_pre_activations`/`predicted_class` (tinymind #293, 2026-11-20): see core.md's neuralnet notes; har picks its class with it (output byte-identical, as the C++ said). Not ported: GRU, Elman, inference-only LSTM, `setWeights`

## `examples/air_quality.rs`, `examples/common/airq_driver.rs`, `tests/airq_golden.rs`

C++ source: `examples/air_quality/air_quality.cpp`

Ported 2026-11-14 at `3d89270`, byte-identical first run (stdout, `airq_loss.csv`, `airq_forecast.csv`). 1-16-1 LSTM, Tanh/Sigmoid, `GradientClipByValue` [-1, 1], lr 0.5 (`toQ` truncates here, unlike the MLP examples' `lround`), momentum/acceleration at the C++ defaults, zero-tolerance skip before `train`, state reset every 24 steps, 15000 epochs (Rust release 19.4 s, C++ -O3 18.1 s). Synthetic series: glibc `rand()` seeded 7 after the seed-1 weight init; `std::pow(x, 2.0)` is written `x * x` (gcc folds it; compare-with-cpp confirms with -ffp-contract=off); `rand() / RAND_MAX` = `/ i32::MAX`. The loss is flat from epoch 27 (0.00156059): every error is inside the 1/128 zero-tolerance band, so nothing trains. tinymind #280 (ported 2026-11-15 at `7336296`, byte-identical first run) stops at the first epoch with no trained sample: 28 epochs, stdout says "up to 15000" and "Training complete after 28 epochs (...)", forecast unchanged, loss CSV = first 28 rows; the unused includes are gone. Golden test runs the default (was `air_quality 100`); compare-with-cpp checks the goldens against the fresh C++ default run. Plant: reset at `t % 24 == 1` fails (stdout line 4). The real-data path (`AirQualityUCI.csv`, `;`-separated, decimal commas, -200 missing, `istringstream >> double` = `parse_leading_f64`) matched the C++ once by hand (UCI zip, 7674 values, 20 epochs, all three files); the file is not in the repo, so CI does not check it.

## `ElmanNetwork`, `examples/elman_temporal_xor.rs`, `tests/rnn_sweep.rs`

C++ source: `cpp/neuralnet.hpp` (`ElmanNeuralNetwork` = `RecurrentNeuralNetwork` with `RecurrentHiddenLayerConfig`, depth 1), `examples/elman_temporal_xor`

Ported 2026-12-18 at `b082c67` (item 1a of the plan Dan approved that day: GRU/Elman training, int8 transformers, qbridge/qbatchnorm). C++ order that matters: hidden sum = bias term, `+=` the inputs' sum (from 0, by source), `+=` the recurrent sum (from 0); in fixed point the grouping is exact, but floats see it (a planted swap of the two `+=` passes rnn_sweep and elman_golden and fails float_mlp). `latchPreviousOutputs` runs at the start of `feedForward`, so `reset_state` not zeroing the recurrent outputs is an equivalent mutant only if nothing reads them before the next forward pass (nothing does). Hidden delta = `(sum_o w * delta_o) * H'(y)`; recurrent gradient = h[t-1] * hidden delta (R4, fixed upstream); update order output, recurrent, input (+bias), irrelevant since each connection reads only itself. Weight init order: inputs, input bias, hidden, hidden bias, output neurons (one unused draw each), recurrent. Forward sums are accumulated source-outer (`accumulate`, no indexing): the first draft indexed `n.connections[j]` and failed the panic-never link at opt z on both targets.

`QValueRoundUp` got `Tanh`/`Sigmoid` (same tables, `TableFormat` for round-up i32/i16): all three C++ recurrent examples use `QValue<16,16,true,RoundUpPolicy>`; a Q16r sigmoid on the tanh table fails rnn_sweep (line 33) and elman_golden.

Checks: `tests/rnn_sweep.rs` + `tests/sweeps/rnn.rs` (golden from `scripts/cpp/rnn_sweep.cpp`, 76 lines; `Kind` struct with `Gates`, so GRU joins as a second Kind; ten configs: q16.16r 1-8-1, q16.16 2-6-3, relu/linear scale 3, q8.8 clip, q8.8r relu/sigmoid asymmetric clip, q8.8r tanh/linear, 1-1-1, Adam, decay schedule, q16.16r Adam + decay); on the device in bench `sweeps-a` (`rnn_match=1` m4/m0 3/s/z; a dropped recurrent sum fails m0-Os). `tests/elman_golden.rs` (stdout + `elman_temporal_xor.csv`; Elman 100%, MLP 51.0851%; both byte-identical first run). `tests/float_mlp.rs` 4 Elman runs (f64/f32, SGD, Adam, RMSprop; C++ `runRecurrent<Kind>`), first run. Plants that fail rnn_sweep: recurrent sum dropped, hidden delta without the derivative, input-bias update dropped, recurrent gradients skipped. Kani `elman_never_panics` (Q8.8, 41 s) and `elman_round_up_never_panics` (`QValueRoundUp<i16, 8>`, 47 s): two steps with training and a reset, everything symbolic, unwind 6; a planted assert fails it. panic-never: five Elman configurations plus a round-up MLP.
