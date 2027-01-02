---
paths:
  - "tests/onnx_adapt/gelu_mid.rs"
  - "tools/import_onnx/example_adapt.py"
  - "tests/onnx_adapt_golden.rs"
  - "tests/onnx_adapt/**"
  - "scripts/cpp/onnx_adapt.cpp"
  - "tools/**"
  - "examples/imported_*.rs"
  - "examples/common/imported_*.rs"
  - "tests/imported_*.rs"
  - "scripts/cpp/imported_*.cpp"
  - "bench/src/mlperf.rs"
  - "examples/onnx_digits_int8.rs"
  - "examples/common/onnx_digits_*.rs"
  - "tests/onnx_digits_golden.rs"
  - "bench/src/digits.rs"
  - "examples/tflite_mobilenet_v3_int8.rs"
  - "examples/common/tflite_mobilenet_v3_*.rs"
  - "tests/tflite_mobilenet_v3_golden.rs"
  - "examples/tflite_digits_int8.rs"
  - "examples/common/tflite_digits_*.rs"
  - "tests/tflite_digits_golden.rs"
  - "examples/tflite_streaming_int8.rs"
  - "examples/common/tflite_streaming_*.rs"
  - "tests/tflite_streaming_golden.rs"
  - "examples/tflite_fomo_digits_int8.rs"
  - "examples/common/tflite_fomo_digits_*.rs"
  - "tests/tflite_fomo_digits_golden.rs"
  - "tools/import_tflite/example_fomo.py"
  - "examples/tflite_autoencoder_digits_int8.rs"
  - "examples/tflite_ecg_int8.rs"
  - "examples/common/tflite_ecg_*.rs"
  - "tests/tflite_ecg_golden.rs"
  - "examples/tflite_eegnet_int8.rs"
  - "examples/common/tflite_eegnet_*.rs"
  - "tests/tflite_eegnet_golden.rs"
  - "examples/common/tflite_autoencoder_digits_*.rs"
  - "tests/tflite_autoencoder_digits_golden.rs"
  - "tools/import_tflite/example_autoencoder.py"
  - "examples/tflite_micro_speech_int8.rs"
  - "examples/common/tflite_micro_speech_*.rs"
  - "tests/tflite_micro_speech_golden.rs"
  - "tools/import_tflite/example_micro_speech.py"
  - "tools/import_tflite/tinymind_import_frontend.py"
  - "tools/import_tflite/test_import_frontend.py"
  - "tests/onnx_layers/fomo*.rs"
  - "tests/onnx_layers_golden.rs"
  - "tests/onnx_layers/**"
  - "scripts/cpp/onnx_layers.cpp"
  - "tests/onnx_train_golden.rs"
  - "tests/onnx_train/**"
  - "scripts/cpp/onnx_train.cpp"
  - "tools/import_onnx/example_train.py"
  - "examples/int8_on_device_training.rs"
  - "examples/common/on_device_training_driver.rs"
  - "tools/import_onnx/example_training.py"
  - "tests/on_device_training_golden.rs"
---

# Importers (PyTorch, TFLite, trees) and their examples

Porting notes moved out of CLAUDE.md (2026-11-11). They load when a file under
`paths:` is read. The Rust <- C++ map is the layout table in CLAUDE.md; add new
hard-won detail here, and new files to `paths:`.

## `tools/import_pytorch/tinymind_import.py`

C++ source: `apps/import_pytorch/tinymind_import.py`

PyTorch importer emitting Rust. Calibration/quantization/observers copied unchanged (Dense/ReLU/Sigmoid/Tanh/Softmax subset); new: integer requantizers (`buildRequantizer` on float32 scales), LUTs via libm `expf`/`tanhf` over ctypes, softmax params (`buildQSoftmaxFixedPointParams` on the float32 scale; tinymind's importer leaves softmax to the hand-written C++), `forward`, `from_torch`, rustfmt'd output. `test_parity.py` vs tinymind's module; `example_mlp.py` (no torch) and `torch_xor.py` (torch)

## `tools/import_pytorch` conv support (4D), `examples/imported_cnn.rs`, `examples/common/imported_cnn{,_flat}_model.rs`, `examples/common/imported_cnn_driver.rs`, `scripts/cpp/imported_cnn.cpp`, `tools/import_pytorch/{example_cnn,torch_cnn}.py`

C++ source: (tinymind importer's Conv2D descriptor + C++ runtime)

`Conv2D` gains `stride`/`padding` (t,b,l,r)/`depthwise` (tinymind's leaves layer types to hand-written C++); new `MaxPool2D`, `AvgPool2D`, `GlobalAvgPool2D`, `Flatten` (pass-through: range = input's). `_plan` follows ("vec", n)/("map", h, w, c); conv emits `QConv2D`/`QDepthwiseConv2D` (per-channel rq array, all equal)/`QPointwiseConv2D` (1x1, stride 1, no pad) with the output size spelled out; a ReLU after a conv is folded into the requantizer's qmin (= qrelu after it). `from_torch(model, input_shape=(C,H,W))`: OIHW->OHWI, NCHW->NHWC, Linear-after-Flatten columns reordered, "same" padding; `torch_cnn.py` checks it against PyTorch (needs torch, local only; four planted layout bugs fail it). Parity: tinymind's importer has no pools/flatten, so `example_cnn.py --cpp` folds each into the next layer's forward (same ranges). The C++ check prints a hash of every intermediate tensor (the models' outputs vary little). A ReLU's range starts at 0, so its zero point is -128 unless a KL observer gives a symmetric range: `cnn`'s relu3 uses KL so the qmin fold is exercised. The float references (`conv2d_nhwc`, `dense_ref`, the average pools) accumulate in float64 without BLAS (`einsum(optimize=False)`) and round to float32: with float32 einsum/`@` the calibrated ranges depended on the CI runner's CPU (BLAS summation order), moved by an ulp, changed requantizer multipliers, and the regenerated `cnn` module differed on CI (2026-11-09; #50 had passed on another runner). `BatchNorm2D` after a `Conv2D` is folded by tinymind's `fold_conv_bn`/`fuse_layers` (copied, with the fused layer also keeping stride/padding/depthwise), including tinymind #256 (2026-11-09, `TINYMIND_REF` 02bea40): before it the fused layer kept `forward=conv.forward` and calibration fitted the pre-BN range (found here, reported). `import_pytorch_model` and `run_float` fuse first; `cnn` folds two BNs (one depthwise); `torch_cnn.py` also runs each conv from its folded weights.

## `examples/imported_mlp.rs`, `examples/common/imported_{mlp,classifier}_model.rs`, `examples/common/imported_mlp_driver.rs`, `scripts/cpp/imported_mlp.cpp`

C++ source: (tinymind importer + C++ runtime)

The importer's two example models (sigmoid MLP, softmax classifier); the C++ program runs tinymind's headers for the same models, with `QSoftmaxFixedPoint1D`. The `*_model.rs` files are generated: regenerate with `example_mlp.py [--model classifier] --rust`, never edit

## `tools/import_tflite/tflite_translator.py` (was `tinymind_import_tflite.py` until 2026-11-28), `mlperf.py`, `test_translator.py`, `bench/src/mlperf.rs`

C++ source: `benchmarks/framework_comparison_f411/gen/make_mlperf.py`

int8 .tflite -> Rust module (4E). tinymind's helpers copied unchanged (`quantize_multiplier` with Python `round`, `act_range`, `rq`, `same_pads`, softmax params); reads the flatbuffer with the `tflite` package (pinned 2.18.0 + flatbuffers 25.12.19; no TensorFlow). Ops: CONV_2D, DEPTHWISE_CONV_2D, global AVERAGE_POOL_2D, per-tensor FULLY_CONNECTED, one-row SOFTMAX, RESHAPE, ADD (same shapes; `add_params` copied from make_mlperf.py's add(), TFLM's float32 `twice_max`, emitted by `add_literal`). The graph may branch: steps record input/output tensor indices (RESHAPE without a copy is an alias), and `forward` keeps feature maps in buffers per shape, a buffer reused once no later step reads its tensor (liveness), so a chain ping-pongs between two and a residual block keeps its skip tensor: nesting each layer in a block peaked at 3 tensors (the returned value got its own slot), 24.5 KB vs 16.3 KB for the DS-CNN. Since 2026-11-09 the maps share one byte arena planned first-fit by liveness (as make_mlperf.py's planner; ResNet-8 49,152 B = the C++'s); each step does `split_at_mut` around its output and views slots with generated `view`/`view_mut` (`as_chunks` + `first_chunk`, safe; the generated module needs Rust 1.88, the crate stays 1.85). Per-shape typed buffers had needed 86.5 KB. `mlperf.py kws` fetches the pinned DS-CNN (sha256; cached in target/tflite-models; Apache-2.0, never committed), runs make_mlperf.py's seeded inputs through cargo and compares with `TM_MLPERF_KWS_HASH` (0xF623A166) from tinymind's `fw/backend.hpp`; `--out/--data` write the bench files. `test_ops.py` (needs ai-edge-litert) checks PAD/MUL/CONCATENATION against TFLite's reference kernels on generated models; `mlperf.run_module(output_map=True)` flattens map outputs. `mlperf.py ic` does the same for ResNet-8 (`TM_MLPERF_IC_HASH` 0x8897F6ED; matched on the first run). Four planted translator bugs change the DS-CNN hash; on ResNet-8, ADD with b's multiplier for a, a's zero point for b, left shift 19, and the old ping-pong buffer rule (overwrites the skip tensor) each change it. Fused ReLU (also on ADD), the softmax radius and nudges to `twice_max` do not show on these models (every activation zero point is -128), so `test_translator.py` checks them (softmax params vs the 504-calibration golden, `add_params` vs the 48 calibrated `buildQAddParams` lines of tests/golden/add: the scaling by 2 and 2^20 is exact, so TFLM's float32 and the C++'s double agree). F411 DS-CNN: 13,225,965 cycles (C++ scalar 15,736,026, +SMLAD 8,193,064, TFLM CMSIS-NN 9,583,099), 46,416 B flash, 16,680 B RAM. F411 ResNet-8 (`mlperf-ic`): 64,407,536 cycles (C++ scalar 85,467,754, +SMLAD 26,753,191, TFLM CMSIS-NN 37,372,049), 130,184 B flash, 57,692 B RAM; with `-arm-parallel-dsp-load-limit=512` 41,401,469 cycles. Before the band path, ADD tables and arena: 91,085,417 / 101,076 B / 86,520 B. Per layer (default, before ADD tables): conv1/2 11.1M each, conv5 13.3M, conv9 11.4M, conv4 5.7M, conv8 6.6M, conv0 2.7M, adds 3.0/1.5/0.76M

## `tools/import_trees/tinymind_import_trees.py`

C++ source: `apps/import_trees/tinymind_import_trees.py`

Tree importer emitting Rust. Everything up to `export_trees` (FeatureQuant, readers, plan, threshold/leaf/base rules) copied unchanged from tinymind (only `namespace` -> `name`, docstrings); new: `_render` (Rust: `quantize_features`, pool form via `QGbdt` or one `QDecisionTree` per voting tree, nested-`if` `tree_k` fns, `const _: () = assert!(..is_valid())`), rustfmt, `verify` via cargo (temp crate, path dep, optional shared `target_dir`). `test_parity.py`: 20 models (2 IsolationForest since 2026-11-25), integer model identical to tinymind's + tinymind's g++ verify + our cargo verify. `FeatureQuant.from_data` used to clip the zero point to `[qmin, qmax]` (found here 2026-11-08: features far from 0 saturated; iris sepal length all at 127); tinymind #254 stopped clipping it (bounded by `_ZP_LIMIT` so `quantize_features`' `i32` sum cannot overflow, else the feature's range is widened to include 0), ported here with the example modules regenerated; `test_parity.py` has an offset case and a far-offset (fallback) case. 2026-12-17: `_compact` (QTreeCompactEval's packing, see trees.md),
`compact_dump`, `compact_dump_cpp`, `_compact_statics` (const fn `packed`
helper: struct literals made rustfmt spread each node over six lines),
`forward_compact`/`predict_compact`, `_verify` runs all three forms;
example_trees.py `--compact-dump`, `--compact-cpp`. 2026-12-12: `_render`'s `quantize_features` has no float compare (sign of 0.5 from the bits, clamp on the truncated i32; equal for all 2^32 f32): M7 716 -> 472 cycles, details in bench.md

tinymind #298 (IsolationForest export, v19.0) ported 2026-11-25 at `cf3e9ef`: the shared part (`_iforest_average_path_length`, `_iforest_tree`, the `_plan` branch with task "anomaly", `ExportedModel.anomaly_threshold`/`average_path`/`score_samples`, the threshold in `export_trees`) copied unchanged; Rust `_render`: `ANOMALY_THRESHOLD: i32`, `predict`/`predict_inline` = `usize::from(raw < ANOMALY_THRESHOLD)`, `AVERAGE_PATH_LENGTH: f64`. `test_parity.py` cases: 20 trees default (int16 grid) and 12 trees with max_features 0.6, max_samples 64, contamination 0.1 (integer grid); both identical with tinymind's integer model and pass both runtimes' verify. Plant `>` for `<` in the Rust predict fails both.

2027-01-02, written here first (fourth review), C++ told: XGBoost wrapper cut at `best_iteration` (a bare Booster keeps all trees), `num_parallel_tree` classes, `_LINKS`/`_find_link` (the function from sum to prediction is *measured* against the library's `predict()`, not looked up by objective name; unknown -> ValueError), classifiers' classes checked against `predict()` where the margin is clear (`binary:logitraw` refused: its `predict()` compares the margin with 0.5), dart by the saved model's `weight_drop` (3.4 and 3.5 name it gbtree), categorical `split_condition` lists, LightGBM `zero_as_missing`. `test_parity.py` `library_predictions`: 18 models against `predict()`; the old importer gets 9 of the first 10 wrong and fails on the 11th. Until the C++ has these, `same_integer_model` compares only models both read the same way.

## `examples/imported_trees.rs`, `examples/common/imported_trees_{driver,gbdt_model,forest_model,data}.rs`, `scripts/cpp/imported_trees.cpp`

C++ source: (tinymind tree importer + C++ runtime)

Wine (sklearn `load_wine`, CC BY 4.0, `NOTICE`), 70/30 split: GradientBoosting (int8) and RandomForest (int16). `*_model.rs` and `imported_trees_data.rs` are generated by `tools/import_trees/example_trees.py`, never edit; CI retrains with pinned numpy/scipy/scikit-learn and checks they are current

## `tools/import_pytorch` LSTM support, `examples/imported_lstm.rs`, `examples/common/imported_lstm{,_i8}_model.rs`, `examples/common/imported_lstm_driver.rs`, `scripts/cpp/imported_lstm.cpp`, `tools/import_pytorch/{example_lstm,torch_lstm}.py`

C++ source: tinymind's importer has had an LSTM path since #279 (`050cd24`, 2026-11-15; written after this one: `LSTM.from_state_dict`, `lstm_float_forward`, `quantize_lstm_biases`); also checked against `cpp/qlstm.hpp` + `buildQLSTMParams`/`quantizeQLSTMBiases`/LUT builders in `cpp/include/qcalibration.hpp`

2026-11-14, new here (roadmap: "emitting them from the PyTorch importer"). `LSTM` descriptor (first layer only; `("seq", T, IN)` -> `("vec", H)`): weight_ih [4H, IN], weight_hh [4H, H], bias = bias_ih + bias_hh (summed in f64, rounded to f32), `sequence_length`, `cell_bits` 16 (default) or 8, `cell_observer`. Float reference `lstm_ref`: matvecs via `dense_ref` (f64, no BLAS, to f32), gates via Python `math.exp`/`math.tanh` (libm; numpy's SIMD exp/tanh could differ by CPU), h and c rounded to f32 per step. Calibration observes every h and c over every step; hidden scale = max|h|/127, cell = max|c|/qmax, both zp 0 (zero initial state; hidden zp is also the output requantizer's); LUT input scale fixed `8/127` (`LSTM_LUT_INPUT_SCALE`, C++ tests + TFLite Q3.12 gates), not calibrated. Weights per gate symmetric (input and recurrent separately; `LstmScales` supports per-gate). `build_lstm_params` = buildQLSTMParams on f32 scales in double; `quantize_lstm_biases` = lround(double(b)/double(lut)) then int32 wrap. One shared tanh LUT for g and the cell (the C++ tests build two identical). Emitted: `{ID}_HIDDEN`, `_CELL_SCALE`, `_LUT_INPUT_SCALE`, weights/biases/LUT statics, `QLstmCell<'static, IN, H, i16|i8>` (cell_qmin/qmax full range), `head(&[i8; H])` for the rest of the chain, `forward(&Input)` stepping from zero state. `from_torch(..., sequence_length=T, cell_bits=16)`: nn.LSTM only as module 0 (the Sequential is never run: nn.LSTM returns a tuple); num_layers 1, not bidirectional, no proj_size; nn.GRU rejected (reset-after vs QGruCell's reset-before). Check: `example_lstm.py --cpp` writes float scales/LSTM biases + int8 weights + int32 dense biases as hex-float C++ (what a C++ importer would emit); `scripts/cpp/imported_lstm.cpp` derives every integer param with tinymind's functions and runs QLSTMCell/QDense/QSoftmaxFixedPoint1D/qrelu/tanh LUT; compare-with-cpp: stdout + 2 regenerated modules (3 comparisons; 104 total). Matched first run; UBSan+ASan clean. Plants that fail (golden test): bias truncated, i*g with hidden scale, recurrent rescale with input scale, sigmoid LUT for the cell, input zp 0. The int8 weights themselves come from the shared Python, so a weight-quantization bug common to both sides would not show here (the weight quantizer is tinymind's, copied, and test_parity covers it for Dense). `torch_lstm.py` (torch, local): 3 models vs nn.LSTM after scaling params x3 (gates saturate), worst error 1.2e-7 (8.9e-8 when writing the module, which draws calibration data first); 4 rejections; plants (bias_hh dropped, i/f swapped) fail. Accuracy on the 16 test sequences (float on the dequantized input vs dequantized int8): classifier max 0.057 mean 0.011, argmax 16/16; i8-cell regressor max 0.038 mean 0.009. panic-never: both modules' `forward`, the classifier's `head`. Not done: stacked/bidirectional LSTM, GRU (needs a reset-after cell, i.e. tinymind first), LSTM after other layers, variable-length sequences other than stepping the cell.

tinymind #279 (ported 2026-11-15 at `7336296`): `test_parity.py` `lstm_models_match` runs example_lstm.py's two models through both importers (a shim maps our summed `bias=` to their `bias_ih=`, `bias_hh=None`; float dense reference is ours) and compares ranges, cell scale, per-gate weight scales, int8 weights, int32 gate biases and the dense layers after. First run: `lstm` identical, `lstm_i8` fc2 range one float32 ulp apart: our `lstm_ref` rounded `W_ih x + bias` to float32 before adding `W_hh h`; theirs rounds `W_ih x` and adds the bias in float64. Ours now follows theirs; `imported_lstm_i8_model.rs` regenerated (FC2_SCALE 0.0007289051 -> 0.000728905, fc2 multiplier 2037554330 -> 2037554492) and the golden's `lstm_i8 fc2 rq=` line from the C++ run; every output unchanged. Their `quantize_lstm_biases` raises when a bias does not fit int32; ours wraps as the C++ conversion does (never reached by the examples). Their importer emits C++ (`emit_weights_header`), not compared; the C++ runtime check (`scripts/cpp/imported_lstm.cpp` on our `--cpp` header) stays.

## `tools/import_onnx/`, `examples/imported_onnx.rs`, `examples/common/imported_onnx_*`, `scripts/cpp/imported_onnx.cpp`

C++ source: `apps/import_onnx/tinymind_import_onnx.py` (at `f63f8ae`, #286)

2026-11-16, Dan's pick from the ROI review ("#1"). Parser = tinymind's lines from `from __future__` to the end of `parse_onnx_model`, verbatim (compare-with-cpp extracts that range from both files with sed and cmps: a comparison). tinymind's importer only emits per-layer constants (`weights.hpp`) for a hand-written network and never checks that its layers chain; ours adds `check_chain` (one input, one output; each layer's input `origin` = previous output's through Q/DQ/Identity/Flatten/Reshape; same float32 scale and zp, else "another grid"; last layer's output = graph output) and a Rust back end: chain of stack values (`let mut v{i}` for maps; no arena: fine for small models, the TFLite translator's arena is the model if needed), Dense after a map reads `as_flattened().as_flattened().first_chunk::<N>()` (no copy; weights already NHWC-permuted by the parser), LUTs via `build_lut` (copied from import_pytorch: float32 steps, libm expf/tanhf via ctypes), softmax only last and over a vector, `build_softmax` on f32 input scale, output grid 1/256 -128 (ORT says 1/255). Per-channel Dense -> `QDensePerChannel` (C++ side uses `QConv2DPerChannel` 1x1, as their test harness). 1x1/stride 1/unpadded conv -> `QPointwiseConv2D[PerChannel]` (C++ side `QConv2D`; same integers). Fixtures `tools/import_onnx/models/{cnn,cnn_qop,mlp}.onnx` (committed, 4-11 KB) from `make_models.py` (torch 2.15 + onnxruntime 1.32.0, legacy exporter `dynamo=False`, opset 13, seeds; byte-reproducible on rerun); weights scaled by a gain (cnn 3, cnn_qop 2) because with PyTorch's default init the cnn's softmax gave 11 of 16 identical outputs. ORT removed every Relu after Conv/Gemm (zp -128 output). C++ side: `example_onnx.py --cpp` loads tinymind's importer from the checkout with importlib (module must be in sys.modules before exec, dataclasses look it up) and runs its `import_onnx_model` -> `onnx_<m>_weights.hpp`, then generates `onnx_<m>_net.hpp` (static buffers, tinymind layers, `buildQSigmoidLUT`/`buildQTanhLUT` + `qApplyLUT`, `buildQSoftmaxFixedPointParams` + `QSoftmaxFixedPoint1D<1, N>`); `scripts/cpp/imported_onnx.cpp` runs 16 inputs per model (LCG, even samples full range, odd within 48 of the input zp), prints the input grid (scale bits) and outputs. Matched on the first run. compare-with-cpp: stdout + 3 regenerated modules + parser verbatim = 5 (109 total). CI pins onnx 1.23.2, protobuf 7.36.2, ml_dtypes 0.6.0. `test_onnx.py` (local; onnxruntime): cnn_qop within 1 step of ORT, 46/48 equal; softmax models within 1.49/256; refuses a Q/DQ requantization inserted before a Gemm and a second graph output. Plants failing both checks: per-channel rq reversed, LUT zps swapped, softmax from output scale, parser NHWC column permutation dropped (C++ side keeps tinymind's unplanted parser). panic-never: the three `forward`s (a planted short slice before `first_chunk` fails the link). Gaps found in tinymind's importer (for Dan): no chain/grid check; QLinearSoftmax (QOperator softmax) refused; no pooling, depthwise (group > 1) or Add. Handed off as a tested patch, landed as tinymind #286 (`f63f8ae`, identical to the patch).

2026-11-17, synced to #286 (TINYMIND_REF a88af9f... -> f63f8ae; also takes #284/#285, FFT speed only). Verbatim range is now `from __future__` to the last line of `check_layer_graph` (`        written[origin(layer.output_name)] = i`), which parse_onnx_model calls; compare-with-cpp's sed uses that line. Our `check_chain` became `check_graph` (one input/output, last layer writes the output, every other layer's output read: "no layer reads its output"); the per-layer chain/grid check is now theirs and fills `sources`. Back end: DepthwiseConv and AveragePool (their depthwise record, taps 64) -> `QDepthwiseConv2D` (per-tensor rq repeated `[rq; C]`), MaxPool -> `QMaxPool2D` static unit struct, Add -> `QAdd` with `build_qadd_params` (= buildQAddParams on f32 scales, left shift 20, the parser's quantize_multiplier), QLinearSoftmax arrives as a Softmax record. Memory: vectors are `let v{i}`; maps go to buffers `b{k}` declared at the top of `forward`, reused per shape once the held map's last reader has run (liveness from `sources`); a LUT/Relu on a map rewrites its input's buffer when the input dies there, else `copy_from_slice` into a fresh buffer then in place. Not the TFLite translator's byte arena: its `as_chunks` views need Rust 1.88, these modules build on MSRV 1.85 (examples compile on it). Models `resnet` (QDQ per-channel) and `resnet_qop` (QOperator per-tensor, QLinearSoftmax): their ResNetish plus tanh(block input) as the Add's first operand (copy path) and sigmoid after the Add (in-place path); without the sigmoid ORT's tie-to-even float pooling gave QDQ up to 3 steps (their tests), with it 1 step 61/64. Seeds: `sorted(MODELS).index` so the new names sort after the old and the three old fixtures stayed byte-identical. C++ side: `write_cpp` wires by `sources` (as their `graph_harness_source`), `QDepthwiseConv2D`/`QMaxPool2D`/`QAdd` + buildQAddParams. Byte-identical on the first run; golden 85 lines. compare-with-cpp: 2 more regenerated modules (111). Plants, C++ compare and ORT test both fail: Add operands swapped, left shift 19, table in place on a live input, copy dropped, liveness = first read (borrow error in the build); C++ compare fails: depthwise taps transposed, QAdd a/b scales swapped, max pool stride ignored, per-tensor rq with the input zp. ORT test refusals: requant before Gemm (now the parser's "another grid"), second output, dead branch (inserted mid-graph; appended at the end it is the last layer and fails the output check instead).

2026-11-25, tinymind v19.0's code generator options (#295, #299, #300, #307, #308): `tools/import_onnx/tinymind_model_codegen.py` = the verbatim range `def _f32` .. end of `pack_int4` from tinymind's `apps/import_onnx/tinymind_model_codegen.py` (`requantize_int4`, `pack_int4`, `int16_grid`, `requantize_16x8`, `activation_lut16`, `softmax16_params`, `qadd_params`, ...; it does `import tinymind_import_onnx as ti`, which resolves to ours: lround/quantize_multiplier verbatim in both). compare-with-cpp cmps that range (awk). `emit_rust_module(..., int4_dense, int4_conv, activation_bits)` mirrors tinymind's `emit_model_header`: int4 -> `QDenseInt4`/`QConv2DInt4`/`QDepthwiseConv2DInt4` (packed weights, i32 biases and per-channel rqs from requantize_int4; full-range rqs as the C++ `_rq`), average pools stay int8; 16x8 -> `use tinymind::int16x8::*`, every grid int16_grid (zp 0), weight layers from requantize_16x8 (i64 biases, rqs zp 0 with the grid's qmin/qmax; per-channel for depthwise/avgpool, `QDensePerChannel` where the C++ uses a 1x1 QConv2DPerChannel; no pointwise type: a 1x1 QConv2D[PerChannel]), Add -> int16 QAdd left shift 15 with `Requantizer32`, Sigmoid/Tanh -> activation_lut16 clamped to the output grid + `apply_lut`, Relu -> `max(0)`, final Softmax -> int16x8::QSoftmax (output 2^-15, 0). Variants in example_onnx.py: cnn_int4, resnet_int4, cnn_16x8, resnet_qop_16x8; `--cpp` for a variant runs tinymind's own `import_onnx_model_with_code` in a fresh `python -I` (its importer module shares our module's name) -> whole C++ model.hpp with nested namespace int4/int16x8; `scripts/cpp/imported_onnx.cpp` `runGenerated` runs forward(input, output, arena) (int16 inputs from `fill16`: two LCG draws). Byte-identical on the first run (UBSan+ASan clean, -O1 = -O3); golden 153 lines. Plants that fail: int16 add left shift 16, LUT not clamped to the grid, rq64 without the grid's bounds, int4 input zp 0, 16x8 input scale left at int8. panic-never: all nine forwards. Not yet: the digits example (needs the .onnx models, handed off to Dan 2026-11-25 as ~/Documents/tinymind/tinymind-rs-findings-2026-11-25/), tinymind's greedy arena plan (we keep per-shape buffers), int4 QAT (tinymind_qat.py) not copied (training, torch only; the importer reads its output like any model).

2026-11-25, `onnx_digits_int8` + arena option (Dan's call 2026-11-25: opt-in arena on Rust 1.88, crate MSRV stays 1.85; the MSRV CI job lists every test/example target but `onnx_digits_int8`/`onnx_digits_golden`). Models from tinymind PR #313 (`416ec06`, commits the four `.onnx` files train.py writes; the handoff). `tinymind_model_codegen.py` verbatim range now starts at the `# Static memory planning.` banner (PlannedBuffer, MemoryPlan, `_align`, IN_PLACE_OPS, `plan_memory`, `check_plan`) through `pack_int4`. `emit_rust_module(..., arena=True)`: the main loop records `steps` (i, kind into/value/add/elementwise, call with {x0}/{x0flat}/{y}); `_arena_forward` runs `plan_memory` over element sizes x elem (2 for 16x8), alignment 4, in place, `check_plan`, then per non-last layer a block `split_at_mut(off)` / `split_at_mut(len)` with sources viewed from `lo`/`hi` (`view`/`view1` generic over T, `as_chunks` + `first_chunk`); in-place Add -> `QAdd::forward_in_place` (a dies) / `forward_in_place_b`; in-place elementwise loops over `y`; dense from a map reads `view1::<_, n_in>`; the last layer reads `&arena[..]` and returns. Exports ARENA_BYTES, ARENA_ALIGNMENT, UNSHARED_BYTES, PEAK_LIVE_BYTES, `Arena`, LAYER_NAMES (ti.sanitize), WEIGHT_BYTES (len(packed) for int4 layers, weight.size otherwise, as the C++), `ArenaBuffer`/BUFFERS sorted (offset, first), outputs joined " + ". Digits plan = model.hpp's (5 buffers, 1024/2048/1024; 16x8 2048; weights 3408 / 1704); forward offsets = the C++'s. `example_digits.py` writes the three modules (int8 from digits_int8.onnx, int4 from digits_qat_int8.onnx with int4_dense+int4_conv, 16x8 from digits_int8.onnx) + `onnx_digits_reference.rs` (regex over reference.hpp; float literals minus `f`; rustfmt). Example byte-identical on the first run (stdout + 4 CSVs, C++ at -O3 -ffp-contract=off, which compare-with-cpp builds with the test set at ../../optical_digits relative to its cwd). Golden `tests/golden/onnx_digits/` (stdout, plan, summary; results 290,870 B / logits 96,259 B pinned by FNV); skips without data/optdigits.tes and no .git (crate tarball). Plants failing the golden: in_place=False, in-place add operands swapped (`_b` with b), 16x8 offsets in bytes. `QAdd::forward_in_place`/`_b` (int8 via `add_elements`, element and table paths; int16x8 all three share `add_elements`): unit tests vs forward (both paths, fast/general rq; plants: table operands swapped, int16 x/y swapped), Kani `add_in_place_never_panics` (11 s; an equality proof ran > 25 min and was dropped; a planted assert fails it). panic-never: the three digits forwards (planted short slice fails the link). The 16x8 non-arena doc line said "int8 input"; now int16 (two committed 16x8 modules regenerated).

## `tools/import_tflite/tinymind_import_tflite.py`, `tflite_flatbuffer.py`, `test_import_tflite.py`, `example_digits.py`, `examples/tflite_digits_int8.rs`, `examples/common/tflite_digits_{driver,model,reference}.rs`, `tests/tflite_digits_golden.rs`

C++ source: `apps/import_tflite/` (tinymind #314, v20.0), `examples/tflite_digits_int8`

2026-11-28 at `dd53070`. The old MLPerf translator was renamed
`tflite_translator.py` so the port takes the C++ name; the bench's MLPerf
modules still come from the translator (its own tuned layer forms; the
importer gives the same hashes, `mlperf.py --importer`, compare script).
Verbatim: `tflite_flatbuffer.py` whole, and `tinymind_import_tflite.py` from
`from __future__` to the end of `model_io` (awk range up to `def
import_tflite_model(`; trailing blank lines count). The records go through
`tinymind_import_onnx.emit_rust_module(..., source="tflite")`, arena by
default as the C++ model.hpp. Back-end additions (all from the C++
codegen's handling): `act_min/act_max` into every int8/int4 requantizer
and QAdd's output requantizer; `AvgPool2D` -> `QAvgPool2D {qmin,qmax}` or
`QGlobalAvgPool2D` (kernel = input) as a value `[[..]]`; `Mean` -> module fn
`mean` (sums `x - zp` per channel in i32 wrapping, `Requantizer::apply`;
channel order differs from the C++ loop, sums wrap so equal) as a value
`[[..]]`; softmax `beta`; Sigmoid/Tanh `lut` from the record; 16x8 refuses
those records as the C++ does. Arena 'value' steps with no `{x0flat}` no
longer call `read_flat` (it took the count as None). No library change.
Example: all 17,970 outputs = TFLM (reference.hpp's kTflmOutput), every
output file byte-identical on the first run; plot from the C++ plot.py; site
page `docs/tflite-digits.md` (nav 15, later pages shifted). Golden: stdout,
plan, summary committed; per-digit CSV hashed (294,447 B, 1798 lines,
FNV 0x00ec9c0e6854733e).
`test_import_tflite.py`: four `tflite_build.py` models (builder gained
depthwise, dense (gain, no-bias, per-channel), add, pools, mean, softmax
beta, logistic, tanh, relu, reshape, strides, RELU6 / RELU_N1_TO_1, float
I/O); Rust arena + one local form vs the C++ importer's model.hpp (run from
../tinymind with -I -B, so no __pycache__ there) built with g++; TFLM when
`tflite_micro` imports. **Pin `tflite-micro==0.dev20261214014540`:** TFLM
rounds its rescaling once by default since 2026-12-16 (tflite-micro #3933;
tinymind #400), we and the C++ round twice. With 0.dev20261217182104, 19 of
the 33 models differ (all = C++), the front end test still passes; with the
pin both tests pass (2026-12-22). `--single-rounding` (2026-12-31) builds both
libraries for one rounding: every comparison with the newer package is identical.
tinymind #483 (`8ebfa38`): the LEAKY_RELU table (`lut_single`) and the softmax
parameters for input scales of 16 and up depend on it; `per_rounding` writes
`if SINGLE_ROUNDING { .. } else { .. }` where they differ (the PyTorch importer's
softmax too), and a module with a weight blob gets a `const` assertion instead, since
the blob holds one set. `rounding_checks` and the model `rounding` cover it.
`tflite_digits_int8` built with the flag compares with the 568 of 17,970 outputs that
change (`SINGLE_ROUNDING_OUTPUT`); CI's rust-test runs that. The wheel
is cp312 only; the scratch venv is 3.12, CI's is not (the C++ CI does not
run its TFLM tests either). LiteRT BUILTIN_REF is not a reference: its
per-channel FULLY_CONNECTED rounds 1 of 64 outputs differently from TFLM
(Rust = C++ = TFLM there). A per-tensor dense's bias must carry one scale,
or LiteRT/TFLM read it as per channel and fail the scale check. Plants that
fail it: per-channel clamp dropped, avg pool clamp dropped, add clamp dropped
(needed a signed pointwise branch: two ReLU'd inputs never sum below 0),
mean zp added, softmax beta ignored. Equivalent: the record's TFLM table vs
`build_lut` (equal on 444 grids, 400 random). Softmax/logistic outputs given
spread by `gain` on the dense before them (2 distinct values before).

## Streaming `step()`, hooks, `forward_layer` (tinymind #315), `examples/tflite_streaming_int8.rs`, `examples/common/tflite_streaming_*`, `tools/import_tflite/example_streaming.py`, `tests/tflite_streaming_golden.rs`

2026-11-28 at `dd53070`. `plan_stream` (+ StreamPlan, WINDOWED_OPS,
PER_FRAME_OPS, _out_shape) copied verbatim into tinymind_model_codegen.py as a
second checked range ("Streaming: one new input frame per call." banner to
`return out, plan`). `emit_rust_module(streaming=True)` (arena, int8 only):
records rewritten by plan_stream; history tensors live in `State` (plan_memory
`skip`), the input history too; a history layer's chunk starts with
`state.copy_within(off+f..off+k*f, off)` and writes the newest slot; readers
view the last `w` frames (`loc(j, reader)`), with the reader's own geometry as
the view dims (`_MAP_READERS`), so `reads()` skips history/input checks in
streaming. `Frame = [i8; FRAME_SIZE]` (flat; views coerce). `reset` fills each
history with its zero point. `_arena_forward` now returns per-layer chunks;
the last layer writes `output: &mut Output`; every arena module (ONNX too)
gets `Hook` (default no-op methods, `_layer`/`_output` names), `NoHook`,
`forward_with_hook`, `forward_layer` (match over chunks), INPUT_LAST_READER,
LAYER_OUTPUT_SIZES/SCALES/ZERO_POINTS (softmax 1/256 / 2^-15 grid, 16x8
int16 grids). The digits modules regenerated (+~100 lines each), outputs
unchanged. Example: every output file byte-identical first run; step 0 and
forward 0 of 1,536 differ from TFLM; arena 24 / state 560 / whole arena 896
= C++. Golden: stdout + summary committed, per-frame CSV hashed (54,076 B,
800 lines, FNV 0x059750dd0840d601). test_import_tflite.py: hook traces (FNV
over layer index + every output byte) vs a C++ hook; forward_layer loop ==
forward (assert in the Rust program, arena prefilled 0x5A); stream_h (time
along H, ADD of two branches, MEAN) and stream_w (along W, max/avg pools,
Dense over the whole history) vs C++ step (frame by frame, 30 frames) and vs
our forward per window. Builder gained kw (non-square kernels/pools). Plants
that fail it: history slid one value short, reset to 0, hook given the
previous layer's output, forward_layer skipping a layer; a no-op control
passes. Board timing of step(): bench `mlperf-sww` (bench.md, 2026-11-28).
Not done: #317's single-output depthwise path (depthwise is not the step's
cost: 76k of 285k cycles).


## v21.0 sync (2026-11-30, `63aa6bb`)

The verbatim ranges (ONNX parser to `check_layer_graph`'s end, codegen
helpers banner-to-`pack_int4`, `tflite_flatbuffer.py`, the TFLite front end)
were re-copied from v21.0; every regenerated model is byte-identical. The
codegen range now holds `_concat_slices`, which calls `_rq_tuple` and
`BlobField`, defined outside the range in the C++ generator (weight blobs):
dead code here (only the C++ generator calls it), so pyflakes flags two
undefined names; nothing runs pyflakes. The new parser accepts dilated and
grouped Conv (geometry gains DilationH/DilationW/Groups), ConvTranspose,
padded pools (ceil_mode, auto_pad SAME), Mul/Concat/HardSwish/HardSigmoid and
broadcast or constant Add/Mul. `_check_rust_back_end_covers` in the back end
refuses the ones that would otherwise be written as plain layers (Groups key,
padded MaxPool/AveragePool/AvgPool2D, Add with BroadcastSize or no b input);
unknown ops reach "no Rust back end". Back-end support is phase 3 of the
v21.0 plan (roadmap). compare-with-cpp: tinymind's `gen_tables` takes the
digits weight blob as a third argument (#320); the C++ `onnx_digits_int8`
reads `../models/*.bin`, and its palettized/blob output lines and csv column
are filtered (named sed rules, TEMPORARY) until phases 2 and 5.

## Palettized weights (phase 2 of the v21.0 plan, 2026-11-30)

`tinymind_model_codegen.py` gained the C++ generator's `Palette` dataclass,
`_cluster_1d`, `palettize_int8` and `pack_palette_indices` verbatim (inserted
after `pack_int4`; compare-with-cpp's `cg_range` now ends at
`^    return list\(stream`, checked identical to the pin). `emit_rust_module` /
`import_onnx_model` take `palette_bits` (1-7) and `palette_per_channel`
(default True), refused with int4, 16-bit activations or streaming (as the C++
generator). Each weight layer becomes `{tag}_INDICES` + `{tag}_VALUES` and a
`QDensePalettized` / `QConv2DPalettized` / `QDepthwiseConv2DPalettized`
static with the int8 model's biases and per-channel requantizers;
`WEIGHT_BYTES` counts indices + tables (= the C++ figure). The digits example
runs `onnx_digits_palette_model.rs` (`palette_bits=3`: 1,678 bytes, 0.9733,
same class as int8 on 1,770); the driver's CSV column `tinymind_palette`,
summary rows and stdout lines are the C++'s, so the palette filter rules in
compare-with-cpp are gone (the blob rules stay until phase 5). Golden CSV pin
`("onnx_digits_int8.csv", 294_481, 1798, 0x2133_37dc_f9d7_b4d1)`.

## Back end for the v21.0 records (phase 3, 2026-11-30, `63aa6bb`)

`_check_rust_back_end_covers` is gone; `emit_rust_module` writes every record
the v21.0 parser makes, as `emit_model_header` does: `_is_general_conv`
(DilationH/W or Groups != 1, the C++ definition) -> `QConv2DGeneral<'static,
C/G, KH, KW, F, SH, SW, pads, DH, DW, G>` (record weights already [F][KH][KW][C/G]);
`ConvTranspose` -> `QConvTranspose2D<C, KH, KW, F, SH, SW, PT, PL>` (output size
from the array); both take a requantizer array (per-tensor repeated, as the
C++ `rq_array`). `_pool_pads` (the C++ helper, ours) adds PT, PB, PL, PR to
`QMaxPool2D` / `QAvgPool2D` only when nonzero (unpadded models generate the old
code); a padded pool is never `QGlobalAvgPool2D`. Add: `QAddBroadcast` when
BroadcastSize != Size or the record has a constant (`ADD{i}_B: [i8; NB]`),
else `QAdd`; Mul: `QMulBroadcast` likewise, else `QMul` (the C++ emits
`QMulBroadcast<N, N>`; same arithmetic, and `QMul` has `forward_in_place_b`
for when the planner writes over b). Both requantize with the record's
`multipliers[0]`/`shifts[0]` and act range. The planner only puts a layer in
place over an input of its own size, so broadcast ops only ever write over a.
Concat: per input `QConcatSlice<OFFSET>` when its float32 scale and zp equal
the output's, else `QConcatSliceRequantized<OFFSET>` with
quantize_multiplier(scale / output scale), full-range rq (the C++
`_concat_slices`, reimplemented: ours cannot call it, it builds BlobFields);
step kind "concat". HardSwish/HardSigmoid: the parser's `lut` (the C++
`activation_lut` only knows sigmoid/tanh). Refusals as the C++ (general conv
excludes 16x8, int4_conv, palette, streaming; ConvTranspose 16x8 and
streaming; 16x8 refuses broadcast/constant Add, Mul, Concat). A padded 16x8
max pool, which the C++ generates, needed padding on `int16x8::QMaxPool2D`
(missed in phase 1; added, see int8.md) and a 16x8 fixture: `maxpools`
(Conv, padded 3x3/1 and ceil 3x3/2 max pools, pointwise, global pool,
Linear), example_layers.py variant `maxpools_16x8` (activation_bits=16, C++
nested namespace int16x8; inputs from imported_onnx's fill16; traces hash
each value's LE bytes, distinct via a set). Matched on the first run. The
TFLite front end's records go through the same code.

Check: `make_models.py` gained five models (tinymind's test models
`SqueezeExcite` (opset 14 for a HardSwish op), `DilatedGrouped`,
`Transposed`, `Pools` (CeilPools plus a padded 3x3/1 max pool),
`BroadcastAdds` (QOperator)); seeds are now explicit per model (the old
`sorted(MODELS).index` would have reseeded the old ones) and the five old
fixtures rebuild byte-identical (torch 2.15.0+cpu, onnxruntime 1.32.0, onnx
1.23.2, numpy 2.5.5 in a scratch venv). `example_layers.py` writes
`tests/onnx_layers/<m>.rs` and `<m>_arena.rs`, or (`--cpp`) the C++
generator's `onnx_<m>.hpp` in a fresh interpreter. `scripts/cpp/onnx_layers.cpp`
prints, per input, the output and per layer (generated hook) n, distinct
values and FNV-1a; `tests/onnx_layers_golden.rs` does the same through the
arena module's `Hook` and asserts stack == arena (golden 741 lines,
ASan+UBSan clean, -O1 = -O3). Final outputs alone were weak (tconv: 2
distinct output rows, saturated after the global pool); intermediate layers
have 40-250 distinct values. Matched on the first run. compare-with-cpp: C++
vs golden, Rust vs golden, 12 regenerated modules (+14; golden 854 lines). Plants that fail it:
dilation H/W swapped, transposed PT dropped, pool pad order, constant operand
reversed, Mul zps swapped, requantized slice zp 0, copied slice offset - 1.
Unreached: a padded pool with kernel = input taken as global (no fixture).
Not exercised there: `forward_in_place_b` for an element-wise Mul (the planner
picked a both times; `input_residual` of test_import_tflite.py does), QLinearMul/QLinearConcat (QOperator; parser-level).
panic-never: all ten forwards (planted reachable asserts in se.rs and
bcadd_arena.rs fail the link). MSRV job skips `onnx_layers_golden` (arena,
1.88). g++ 15 (CI's Ubuntu 26.04) false positives in tinymind headers
(`-Wmaybe-uninitialized` on `FastRequantizer64` in the 16x8 depthwise,
first hit by `test_import_tflite.py`'s s16_cnn; `-Wstringop-overflow` in
qpalette.hpp `decodeRun`) were worked around with `-Wno-*` flags, reported
(2026-12-02 handoff) and fixed upstream in tinymind #341 (`11e5b82`,
GCC-only pragmas), then #344 (`f581b97`, v23.1: the warning types
zero-initialized instead, no maybe-uninitialized pragma left; the palette
pragma stays); the flags were dropped at 11e5b82, and g++ 15 at f581b97
(tinymind-ci podman image as `g++` on PATH) builds test_import_tflite.py
clean, s16_cnn and both SSD detectors included. tinymind now gates g++ -O2/-O3 -Werror (`make check-gcc-opt`): a new
g++-only warning from its headers is a tinymind bug, report it back.

## MobileNetV3 example, TFLite palette options, weight bytes (phase 4 of the v21.0 plan, 2026-12-01, `63aa6bb`)

`examples/tflite_mobilenet_v3_int8.rs` + `examples/common/tflite_mobilenet_v3_{driver,model,reference}.rs`
(generated by `tools/import_tflite/example_mobilenet_v3.py`: model through
`import_tflite_model`, reference.hpp's kPixelToInput, kGateLayers,
kGateChannels, kKerasPrediction, kTflmOutput). 30 records (Conv x11,
DepthwiseConv x3, HardSwish x5, Mean x3, Mul x4, Add, Dense x2, Softmax); arena
2688 / unshared 15380 = the C++'s. The driver's `GateHook` sums `scale *
(q - zp)` in f64 per gate layer, label and channel (`f64::from(f32)` = the
C++'s float -> double), gates CSV `%.5f` = `fmt_fixed(.., 5)`. Every output
file byte-identical on the first run; 0 of 17,970 outputs differ from TFLM.
Golden `tests/golden/tflite_mobilenet_v3/` (stdout, summary, gates 15 KB
committed; per-digit CSV pinned (33,089 B, 1798 lines, FNV 0x07956a15f6742a51)).
compare-with-cpp: 4 files + 2 regenerated modules (189 checks). Plants that
fail the golden: MUL7 (gate) b zp -127, MUL6 constant 126, mean `sum + 1`,
hook zp + 1 (gates file only). Plot: `scripts/plot-examples.py`
`tflite_mobilenet_v3` = the C++ plot.py; site page `docs/tflite-mobilenet-v3.md`
(nav 16; later pages shifted).

Found while porting: our back end left a constant Add/Mul operand out of
`WEIGHT_BYTES` (the C++ adds `layer.weight.size` for every layer with a
weight): MobileNetV3 21,736 vs 21,738, onnx_layers se 1,916 vs 1,917, bcadd
894 vs 901. Fixed (phase 3 code, unreleased); `onnx_layers.cpp` and the Rust
test now print `arena=` / `weights=` per model (golden regenerated from the
C++; planting the old count fails at the bcadd header line).

TFLite importer gained `palette_bits` / `palette_per_channel` (CLI
`--palette-bits N`, `--palette-per-tensor`, the C++ help texts): phase 2 had
added them to the ONNX side only. `test_import_tflite.py` imports each of its
four non-streaming models with 2-bit palettes (mlp per tensor) and compares
outputs and every layer's hook trace with the C++ importer's model.hpp given
the same flags: all identical; ignoring `palette_per_channel` fails mlp_palette.

## Weight blobs (phase 5 of the v21.0 plan, 2026-12-01, `63aa6bb`)

The second verbatim range of `tinymind_model_codegen.py` now runs from the
"Streaming" banner to the end of `weights_blob_for`: plan_stream, the C++
emit helpers after it (`_is_general_conv` .. `_emit_layer_16x8`, dead code
here) and the blob section (`BlobField`, `_blob_layers`, `_blob_model_fields`,
`_blob_offsets`, `_blob_layout_hash`, `_pack_field`, `weights_blob`);
compare-with-cpp's `stream_range` ends there. `weights_blob()` on the parsed
digits models reproduced tinymind's committed `digits_int8.bin` /
`digits_qat_int8.bin` byte for byte (layout 0x85AF943D) before any Rust
was written. `emit_rust_module(weights_blob=True)` (arena only; int8 or
palette; wide/int4/streaming refused with the C++ message) is a transform
of the arena module (`_blob_parts`): the main loop records where each
layer's statics start (`decl_start`); per layer, `_blob_layers`' fields
(suffix after the sanitized name) become `#[repr(C)] Params<'a>` members in
the C++ `ModelParams` order (names lower-cased), each layer static that holds
trained values becomes a `Params` method (`params.conv0()`) built from them
by its Rust type (`_BLOB_LAYER_TYPES`: per-tensor types need the C++ `rq`
field, others `rqa`; mismatches raise), data statics go and their uses in
the chunk read `params.*` (MEAN's literal zp and RELU's via regex on the
chunk), unit statics (pools, plain slices) stay; every dropped static name
must be gone from the chunk. Palette blob tables use stride 2^bits (the C++
pads them). WEIGHT_BYTES = the blob layers' (constant operands not counted,
as the C++ blob header). No LAYER_OUTPUT_SCALES/ZERO_POINTS (the C++ blob
header has none). `bind_weights` / `bind_weights_with_header`: check, then a
struct literal of `field(decoder)?` (ParameterOutOfRange on any None; the
C++ decodes all then refuses: same status). Nested i8 views `blob_viewN`
(as_chunks, 1.88). `size_of::<Params>()` = C++ `sizeof(ModelParams)`: 928 on
x86-64, 892 on the boards. `import_onnx_model(weights_blob, blob_path,
model_version)`, `write_weights_blob(path, layers, .., layout_hash)`; TFLite
the same plus CLI `--weights-blob --blob --blob-for --model-version` (C++'s
flags; `--blob` defaults to the module path with .bin). Checks:
onnx_layers gains `<m>_blob` for the five int8 models and
`pools_palette_blob` (C++ `--cpp` writes `onnx_<m>_blob.hpp` + `.bin` via
`import_onnx_model_with_code(...).blob`; onnx_layers.cpp binds the .bin from
argv[1] and prints `layout=` / `payload=`; golden 1724 lines, first 854
unchanged), blobs C++ == ours == committed; test_import_tflite.py `<m>_blob`
for its four models and `cnn_palette_blob` vs the C++ importer with
`--weights-blob` (blob bytes and every layer's trace). onnx_digits_int8: the
blob module, `data/digits_int8.bin` / `digits_qat_int8.bin` (= tinymind's,
checked; excluded from the crate; NOTICE / data/README.md), the C++'s four
stdout and summary lines, so the TEMPORARY filter rules in compare-with-cpp
are gone; the driver takes a blob dir (compare passes tinymind's
models/). All matched on the first run. Plants that fail: Add a/b shift
swapped, an i32 array read 4 B late, palette stride - 1, nested dims
reversed (onnx_layers); MEAN zp + 1, RELU zp + 1 (TFLite test only: no ONNX
fixture has them).

## v22.0/v23.0 re-sync (phase A of the v23.0 plan, 2026-12-02, `aeb687c`)

The five verbatim ranges were re-copied from aeb687c (spliced by the same
range extractors as compare-with-cpp; pyflakes clean). They now hold the
parser's Gelu node and `gelu_lut`, the record's `activation_bits` (a native
16x8 TFLite record), the codegen range's detection helpers and
`_emit_detection` (C++ emitter, dead here), the streaming range's
`_bias_accumulator` / `_emit_layer_16x8_native` (dead here), the flatbuffer
reader's GELU options and flexbuffer maps, and the TFLite front end's 16x8
and `detection_record` parsing. `emit_rust_module` refuses a record with
`activation_bits == 16` (it would otherwise run as int8); Gelu and
DetectionPostProcess reach "no Rust back end". The training planner
(`train_format` .. `_train_literal`) is not copied yet: it comes with the
trainable back end. Every existing golden and regenerated module unchanged.
`gen_tables.cpp` (#333, #337) writes detection inputs and training hashes
into tables.h; compare-with-cpp drops the three `kDetSsd*` arrays (1.9 MB)
before the cmp, and the golden holds the rest (68.6 KB).

## GELU (phase C of the v23.0 plan, 2026-12-02, `aeb687c`, tinymind #330)

Back end only: a Gelu record carries the parser's `lut` (verbatim
`gelu_lut`, TensorFlow Lite's int8 GELU table), so `emit_rust_module` writes
it like HardSwish (`apply_lut`, doc line "the table TensorFlow Lite's int8
GELU kernel builds"); no table is the "needs the parser's table" error; 16x8
refuses it (any `lut` record), as the C++. `buildQGeluLUT` itself is not
ported (erf; the importers compute the table in Python, verbatim).
`make_models.py` gained `Gelu` (the C++ test's GeluNet: conv, GELU, conv,
GELU tanh, pointwise conv, Linear; opset 20) as `gelu` (QDQ, seed 12) and
`gelu_qop` (QOperator, seed 13); the eleven old fixtures rebuilt
byte-identical. example_layers.py: `gelu`, `gelu_qop`, `gelu_blob`, run
LAST in onnx_layers.cpp and the Rust test (a `run_model!` macro and a second
list in `models!` after the blob list) so the first 1724 golden lines are
unchanged (golden now 2063 lines); gelu_blob.bin = the C++ generator's.
GELU layers' outputs have 82 / 52 distinct values. TFLite: `tflite_build.py`
`gelu(x, approximate)` (GeluOptions; builtin code 150 written through
BuiltinCode, the deprecated field capped at 127), `test_import_tflite.py`
model `gelu` (conv, GELU, conv VALID, GELU tanh, reshape, dense) with its
blob and palette variants, against the C++ importer only (`NO_TFLM`: TFLM
has no GELU kernel); blob identical. Matched on the first run. Plant (the
table shifted one entry) fails onnx_layers at line 1839 and the TFLite test
(gelu, gelu_palette; the blob forms bind the table from the verbatim
writer's blob, so they are not affected by a back-end table bug).
panic-never: gelu and gelu_arena forwards.

## ELU (2026-12-23, `b75df3a`, tinymind #412)

Neither TFLiteConverter nor ONNX Runtime quantizes ELU: DQ -> Elu -> Q in the
file, one int8 table in the record's `lut`. Parser parts verbatim: `elu_lut`
(ORT: f32 `exp(x) - 1`, ties to even), `elu_lut_tflite` (TFLM: `expm1` in f64
rounded to f32, divided by the output scale, ties away; `buildQEluLUT`), the
TFLite front end's DEQUANTIZE/ELU/QUANTIZE folding. Back end: `Elu` joins the
lut records, 16x8 refused. The PyTorch importer (standalone, so its own
`build_elu_lut`) takes `ELU` on vectors AND maps, unlike Sigmoid/Tanh.
`buildQEluLUT` is not in `int8::calibration` (as `buildQGeluLUT`), and the
Q-format/float `EluActivationPolicy` is not ported.
Checks: onnx fixtures `elu`, `elu_qop` (opset 13, seeds 25/26), run after the
autoencoders so the first 5105 golden lines are unchanged; `cnn_elu` in
imported_cnn (ELU on a map twice, alpha 0.5, and on a vector);
`test_parity.py` `elu_tables_match` (tinymind's ten TFLM tables, 200 random
against its importer); `test_import_tflite.py` model `elu` and `elu_checks`
(161 grids against TFLM, three refusals; needs tflite-micro).
A depth multiplier in that model would make a QConv2DGeneral, which the
palette variant refuses. Regenerating the ONNX fixtures needs torch.

## Native 16x8 TFLite import (phase D of the v23.0 plan, 2026-12-02, `aeb687c`, tinymind #329)

`emit_rust_module` writes records with `activation_bits == 16` (a 16x8
TFLite model's own int16 grids, clamps, int64 or int32 biases and
requantizers) as the C++ `_emit_layer_16x8_native` does: the C++ checks
(no mixing, `activation_bits=16` required, its op list); Conv / Depthwise /
Dense through `cg._bias_accumulator` (verbatim): int32 -> `acc32::` types
with `Requantizer32` and `[i32; N]` biases, else the i64 layers;
per-channel or depthwise -> requantizer arrays (a single one repeated);
`input_zero_point: 0`; MaxPool / AvgPool2D unchanged (the int16x8 pools
now exist); Mean -> `MEAN16_FN` (i16, `Requantizer32`, zero point 0);
Add -> `qadd_params` on the record's scales (not `int16_grid`), clamp
from the record; Sigmoid / Tanh -> `sigmoid_int16` / `tanh_int16` with the
record's multiplier and shift; Relu -> `max(0)` without the grid check
(the C++ does not check); Softmax -> `softmax16_params(scale, beta)` and
`forward_micro`; module and layer grids: the record's scale, zero point 0
(softmax 2^-15). `import_tflite_model` passes `activation_bits=16` when the
first record is 16-bit (as the C++). Module header says "a 16x8
TensorFlow Lite model". `tflite_build.py` gained `sixteen` / `int32_bias`
(symmetric int16 activations, int64 or int32 biases, softmax / LOGISTIC /
TANH on 2^-15). `test_import_tflite.py`: four 16x8 models (s16_cnn: conv
RELU, depthwise, pointwise, ADD RELU, max and avg pools, per-channel dense,
softmax; s16_gap: VALID conv, depthwise RELU6, MEAN, dense, LOGISTIC;
s16_mlp: float I/O, dense, TANH, dense, dense; s16_bias32: int32 biases,
conv RELU, global avg pool, reshape, dense), the harness generalised to an
element type (traces hash each value's LE bytes; int8 hashes unchanged; C++
`Trace::after` a template); every output and layer identical to the C++
importer's model.hpp and to TFLite Micro, first run (s16_cnn's dense gain
0.001: at 0.05 the softmax gave 2 distinct values). No blob / palette
variants (both refuse 16x8). Plants that fail: sigmoid as tanh (s16_gap),
int32 bias through the i64 layers (s16_bias32), ADD clamp dropped (s16_cnn),
MEAN shift + 1 (s16_gap). Softmax with TFLite's tables passed (the rows
never reach reciprocal entries 160 / 294), so the test also requires
`forward_micro(` in the Rust module iff the C++ header has
`QSoftmaxInt16MicroTables` (that plant fails it). The depthwise int32-bias
refusal (parser, verbatim) is checked. Not on the boards; no generated 16x8
TFLite module is committed (the test writes them in a temp dir).

## Trainable models (phase G of the v23.0 plan, 2026-12-02, `11e5b82`, tinymind #335-#340)

`trainable=` / `train_value_type=` in `emit_rust_module` (both importers;
TFLite CLI `--train LAYER=WHAT`, `--train-value-type`). The C++ generator's
training section (C++ lines after `weights_blob_for` up to
`emit_model_header`: `plan_training`, `plan_deltas`, `parse_train_args`,
`train_format`, `_train_literal`, and the dead C++ emitters) is appended to
our `tinymind_model_codegen.py`; the stream range check now ends before
`def emit_model_header` (ours: EOF), so it covers the blob emitters and the
training planner too. Needed `import re` outside the range.

Rust emission (`_train_parts`, after `_arena_forward`, which takes
`keep=train.keep` for plan_memory): each trained layer static becomes
`fn <tag>_layer(params: &Trainable) -> Ty<'_, ..>` (weights/biases fields
replaced; `biases: None` becomes `Some(&params.x_biases)` over zeros, as the
C++); chunks' `TAG.forward(` -> `tag_layer(params).forward(`. Scales statics
`<TAG>_TRAIN_{WEIGHT_SCALES,INVERSE_WEIGHT_SCALES,SCALES}` for every weight
layer (and AveragePool, a depthwise) in first..=logits, as the C++, so the
refusals match; literals via `_train_value` (calls cg._train_literal for its
refusals; f32 `_f32_literal`, f64 positional shortest, Q `from_raw(round)`).
`backward` follows `_emit_backward` statement for statement (same `written`
order for accumulate); two scratch regions via one `split_at_mut` at the
higher offset (asserted disjoint); layer functions called as
`<Ty<'static, ..>>::input_deltas` with the static's own type; Mean and
AvgPool2D backward as `QAvgPool2D<kh,kw,sh,sw,pads>` from geometry (C++
QAvgPoolBackward); max pool no mask (C++ none). C++ runs Dense as a 1x1
QPointwiseConv2DPerChannel, ours QDense[PerChannel]: equal.

Check: `example_train.py` (7 cases: pools double / q12.20, onnx digits
(residual Add) float / q12.20, tflite digits (MEAN) double, mlp q16.16
softmax), `scripts/cpp/onnx_train.cpp` (4 steps; hashes output, whole delta
scratch, every trained array), `tests/onnx_train_golden.rs`. Matched on the
first run. Per-case lr/delta shifts chosen so every array moves (lr 1/16
saturated Q12.20 in a step or two, and lr 1/256 left pools' conv0 biases
frozen); still one step each where pools_q12_20's channel-list weights and
mlp's weights round to no change. Plants that fail it: accumulate always
false, weight-op mask dropped, channel list missing its first entry, softmax
probability x2, keep ignored in the plan, Mean accumulating onto stale
deltas. Equivalent on this data: Mean's mask dropped (its output never
clamps). `residual_q16_16` (2026-12-26, tinymind #436) is built from records,
not a model file: `residual_layers(ti, np)`, whose source `--cpp` runs against
tinymind's importer, first -> Relu -> Add(relu, first) -> last. It is the only
case with a Relu record of its own and the only one whose `backward` calls
`add_deltas`; the logit deltas (up to 128) are large enough that a wrapping add
there fails it (up to 32 was not: found by planting). 16-bit train types are refused for these
models' scales (< 128 steps), as the C++.

## int8_on_device_training example (phase H, 2026-12-02, `11e5b82`)

Port of tinymind's examples/int8_on_device_training (C++ v23.0). 12 modules
`examples/common/on_device_training_<method>[_q]_model.rs` from
`tools/import_onnx/example_training.py` (generate.py's METHODS verbatim; the
C++'s committed model_*.hpp come from tinymind's generator: arena and delta
sizes equal ours for all 12). Driver: MT19937 from `std_random.rs`, draws
`rng() % n` (the C++ avoids <random> distributions), floatToQValue for
Q12.20 = `(x * 2^20 +- 0.5f) as i32` in f32, std::exp(float) = glibc expf =
Rust f32::exp on Linux. Matched byte for byte on the first run (stdout and
3 CSVs); C++ -O3 125 s, Rust release 123 s. Compare script runs the whole
experiment both sides (+~4 min CI) with -ffp-contract=off. Golden test
(debug, ~28 s): memory CSV, shipped line + `none` rows, 6 results rows
recomputed (one per method, both scenarios, all shot counts, f32 and q):
`Experiment::results_row` (dead in the example, `allow(dead_code)`).
Plants that fail it: Q12.20 conversion truncating, the epoch shuffle
dropped, black level 0.16. The generated `backward` doc once split
"tinymind\n/// (C++)" across lines: cpp-name.py flags that in examples/.

## TFLite SSD import (phase I, 2026-12-02, `11e5b82`, tinymind #331/#333)

Back end for the DetectionPostProcess record (the front end came verbatim in
phase A): `emit_rust_module` writes `DET<i>` statics (anchors `[[f32; 4]; NB]`,
the four `[f64; 256]` decode tables deduplicated as `_emit_detection` does,
`QDetectionPostProcess<'static, NB, NCB, NC, MAX, REGULAR, DPC, STRIDE>`),
a `detect` step (heads viewed with a `view2` helper emitted only for
detection modules), `Output = QDetections<MAX>`, `DetectionScratch` passed to
forward / forward_with_hook / forward_layer (the C++ placement-news it into
the arena: unsafe here; so the plan has no last_scratch and ARENA_BYTES is
smaller than kModelArenaSize), no OUTPUT_SCALE/ZERO_POINT, hook `after(last,
&[])` like the C++'s nullptr/0. Arena form only. A Concat with Pixels 1 (axis
1 of [1, N, k] heads) reads each input flat as 1x1x(Nk) (`flat_reads`,
`dims()` in `_arena_forward`), arena only. `tflite_build.py`: custom opcodes
(("CUSTOM", name) in opcodes), custom options (flexbuffers), list outputs,
`concat_rows`, `detection()` (the C++ test's graft_detection). The
ssd() builder must `share` the conv outputs before RESHAPE (sharing the
reshape outputs makes RESHAPE requantize, which the parser refuses), and an
input scale of 0.0005 keeps every anchor decodable (0.02 failed the
empty-box refusal). Test: det_fast (1 map, background, fast, max 100,
score 0.8: 78-100 per input; max 40 filled every input) and det_regular (2
maps, regular, 12 per class: 18-24): Rust = C++ model.hpp = TFLM, first run.
Plants that fail: x table for y (only the regular model, whose y/x scales
differ), score zp + 1, heads swapped.


## v24.0 sync and TFLite sequence import (step 1 of the v24.0 plan, 2026-12-05, `ac3e306`, tinymind #349-#351, #361)

Verbatim ranges re-spliced from v24.0 (ONNX parser, both codegen ranges, the
TFLite front end incl. #361's depth-multiplier-over-one-channel as a plain
conv, `tflite_flatbuffer.py`); our codegen file needed a trailing blank line
for `stream_range` (C++ has `def emit_model_header` after it). Every
existing golden and regenerated module unchanged except as below.
**Overlap:** v24.0's C++ generator overlaps a layer's output with its input by default (#359/#360); ported in step 6 (section "Overlapped layers" below).

Back end: LSTMSequence -> `QLstmSequence` (`("map", 1, T, IN)` ->
`("map", 1, T, H)`; weights/recurrent `[[[i8; IN]; H]; 4]`, biases
`[[i32; H]; 4]`); SVDF -> `QSvdf` (`("vec", IN)` -> `("vec", UNITS)`),
time weights `[[S; M]; F]`; Slice -> `QSlice<Offset>` over
`(Outer, Axis, Inner)`, readers of another shape via `flat_reads`. Arena
only; wide refused. **Stateful modules:** a model with an SVDF gets `pub
struct State` (one pub field per SVDF, `new()`, Default, Clone/Debug/Eq),
`reset([params,] &mut State)` (state zp; TFLM's initial variable tensor),
and `state: &mut State` in forward / forward_with_hook / forward_layer (C++
`ModelState`, `forward(.., state, arena, hook)`). SVDF refuses streaming and
trainable (as the C++). Blob: `_BLOB_LAYER_TYPES` + QLstmSequence/QSvdf,
nested i32/i16 arrays bound via generated `blob_{et}_array2` (emitted only
when used), `read_i16s` for int16 time weights.
Check (`test_import_tflite.py`): `tflite_build.py` gained `lstm` (float
calibration, pow2 cell scale, variable h/c tensors, Keras options),
`svdf` (frames as a stream; int8 state scale = feature max / 190 so the
largest clamp; with a nonzero state zp the state covers them all, since QSvdf
holds an entry TFLite Micro wraps), `slice`,
`strided_slice` (masks); models `lstm_ops` (two LSTMs, STRIDED_SLICE,
SLICE, last-step STRIDED_SLICE with shrink, dense), `lstm_clip`, and
STATE_MODELS svdf16, svdf8 (zp -50), svdf8r1 (zp 40), svdf16r3,
svdfchain, each also `_blob`. Stateful runs: one stream from `reset`
(C++ ModelState memset 0x5A then `reset`; TFLM one interpreter across
frames); Rust also asserts forward == forward_with_hook == forward_layer
loop (output and state, from cloned states) and that `reset` restarts the
stream. Every model and blob byte identical to the C++ importer and TFLM.
Plants that fail it: LSTM clip ignored, hidden zp = input zp, no reset
(state zeros), blob SVDF state zp from the output zp, slice offset/axis,
int8 state saturating instead of wrapping (passed until the builder's
state scale made the clamp and wrap reachable: 1/2 of the feature max
never clamped).

## TFLite elementwise import (step 2 of the v24.0 plan, 2026-12-05, `ac3e306`, tinymind #346)

Back end for the Sub, Maximum, Minimum, PRelu (in the Add/Mul branch:
same broadcast and constant handling, step kind "add"), LeakyRelu and
Lookup (the record's `lut`, `apply_lut`), Pad (`forward_channels` when a
channel pad is present) and ReduceMax / ArgMax (the Slice branch: views
`(Outer, Axis, Inner)` -> `("map", 1, Outer, Inner)`, arena only) records.
Sub: `QSub` for equal sizes, else `QSubBroadcast<Reversed>`;
buildQAddParams (left shift 20) and the record's act range. PRelu: rqs
from `multipliers[0..2]`, full range (as the C++ `_rq`); alpha static
`PRELU{i}_ALPHA`. 16-bit refuses all of them (as the C++). Blob:
`_BLOB_LAYER_TYPES` + QSub, QSubBroadcast, QPRelu, QPad2D (pad value);
`_ALPHA` suffix. `tflite_build.py` gained `constant` (own grid or another
tensor's), `sub`, `maximum`/`minimum` (assert one grid), `leaky_relu`,
`prelu`, `reduce_max`, `arg_max` (int32 output), `pad` front/back/value
(PADV2), `share(*ts)`. Test models `elementwise` and `constants` (the C++
test's elementwise_ops and constant_operands without Keras), in MODELS, so
blob and palette forms too; `out_map` also for a ReduceMax/ArgMax output.
Identical to the C++ importer and TFLM on the first run, blobs too. The
planner wrote every op over a (no `forward_in_place_b` reached). Plants
that fail: Reversed ignored, PReLU rqs swapped, pad channel front/back
swapped, Maximum as Minimum, reduce Outer/Inner swapped, blob alpha zp from
input zp, Sub b zp = a zp. The non-arena (local) form of these ops is not
exercised (no ONNX fixture yet; ReduceMax/ArgMax refuse it).

## TFLite layout import (step 3 of the v24.0 plan, 2026-12-05, `ac3e306`, tinymind #347, #348)

Back end for ResizeNearest, ResizeBilinear, Transpose and BatchMatMul
records (SPLIT / SPLIT_V arrive as Slice records, already supported).
Arena only; wide refused. Resize: map -> map, nearest tables
`RESIZE{i}_ROWS/_COLUMNS: [u16; N]` from the record's RowIndices /
ColumnIndices (ONNX) or `cg.nearest_indices` (verbatim, TFLite's float32
mapping). Transpose: `("vec", N)` in and out, so its readers of other
shapes go through `flat_reads`. BatchMatMul: step kind "add" (its
`forward(a, b, y)`; not in IN_PLACE_OPS, so never in place), each operand
read with its own `[LB|RB][..][..]` dims via `flat_reads`, a constant right
operand `MATMUL{i}_RHS` (counted in WEIGHT_BYTES, as the C++). Blob:
`QBatchMatMul` built from lhs_zp/rhs_zp/requantizer; `_RHS` suffix, a nested
`&'a` view; resize tables and their static kept (`_BLOB_KEPT_TYPES`: no blob
fields, as the C++). `tflite_build.py` gained `resize`, `transpose`, `split`
(SPLIT or SPLIT_V) and `batch_matmul`. Test models `resizes` and `layout`
(the C++ test's resize_ops / layout_ops without Keras), in MODELS: matched
the C++ importer and TFLM on the first run, blobs too. One deviation: the
C++ model's 12x10 -> 24x20 half-pixel nearest resize gives the same indices
with the flag dropped (exact doubling), so ours resizes to 23x17 (a plant
dropping the nearest half-pixel flag passed until then; C++ test gap, for
Dan). Plants that fail: adj flags swapped (compile error), matmul zps
swapped, rhs broadcast ignored (size check), bilinear half-pixel dropped,
nearest half-pixel dropped, transpose perm, constant rhs transposed, blob
rhs zp from lhs.

## ONNX importer ops (step 4 of the v24.0 plan, 2026-12-06, `ac3e306`, tinymind #352-#354)

The parser was already v24.0's (step 1); the back end's records are the
TFLite ones of steps 2 and 3. `make_models.py` gained the C++ test's
`ElementwiseOps(part)`, `LayoutOps(bilinear)` (LazyLinear: one zero forward
before the gain, only when a parameter is uninitialized, so the old
fixtures cannot move) and `AttentionReduce`, as `elt0` (QDQ), `elt1`
(QOperator), `elt2` (QDQ), `layout` / `layout_qop`, `attention` /
`attention_qop` (seeds 14-20, opset 13, per-channel); the 13 old fixtures
rebuild byte-identical (scratch venv-torch: torch 2.15.0+cpu, onnx 1.23.2,
onnxruntime 1.32.0, numpy 2.5.5) and the new ones are reproducible.
`example_layers.py` ARENA_ONLY: those seven get only `<m>_arena.rs`;
blobs `elt1_blob`, `layout_blob`, `attention_blob`. The Rust test runs them
after the GELU models (`arena_models!`, `run_blobs_v24`; `blobs!` takes the
fn name), the C++ harness likewise, so the first 2063 golden lines are
unchanged (now 4281). Back-end changes the fixtures needed: (1) `reads()`
accepts, in arena mode, a source of the same element count but another
shape and records a `flat_reads` view (a conv reading a channel slice
`(H*W, len, 1)`: the C++ passes flat pointers); (2) an arena Concat views
each input of another shape on its pixel grid (first input with H*W =
Pixels, else 1 x Pixels); (3) the stack form's table branch reused
`buffer_of[x]` of an arena-only producer (KeyError): guarded. Every old
module regenerated byte-identical. Matched C++ on the first run (ASan+UBSan
clean, -O1 = -O3), blobs byte-identical. compare-with-cpp: +13 (251).
Plants: ONNX nearest table reversed fails at line 2532; the count-match
view with H/W swapped fails to compile; the concat view's H/W swapped is
equivalent (a channel concat copies pixel by pixel). Not covered by an
ONNX fixture: ArgMax (TFLite only), a standalone LeakyRelu in QOperator
form.
## Adaptive models (step 5b of the v24.0 plan, 2026-12-06, `ac3e306`, tinymind #356-#358)

`adapt=` / `adapt_pixel_step=` in `emit_rust_module` (both importers; TFLite
CLI `--adapt LAYER[,LAYER...]` repeatable, `--adapt-pixel-step N`, the C++
help texts). Checks in the C++ order: the exclusion message (16-bit, int4,
palette, streaming, blob, trainable, detection, SVDF) then
`cg.plan_adaptation` (verbatim, already in our codegen range), then the
pixel check (`OutputHeight * OutputWidth`, the C++'s `sizes[i] //
NumFilters`). Ours also needs `arena`. One order difference: the C++ runs
its 16x8 record checks before the adapt check, ours after, so a 16x8 model
with an AveragePool gets a different (still refusing) message.
Adapted layers are forced per-channel (`QConv2D` / `QPointwiseConv2D` ->
`...PerChannel`, a repeated requantizer array; depthwise already is).
Emission: `_arena_forward` is called twice more with the adapted layers'
step calls rewritten (`calib.f.observe(&TAG, x0); TAG.forward(..)` and
`if observe { adapt.f.observe(&TAG, x0); adapt.f.update(); } Ty {
requantizers: &adapt.f.requantizers, biases: Some(&adapt.f.biases), ..TAG
}.forward(..)`), so calibrate/forward_adapted share forward's arena plan.
`_adaptation_lines` writes ADAPT_PIXEL_STEP, ADAPTED_LAYERS (sanitized record
names), `AdaptationTargets` (Default), `Calibration` (`const fn new`),
`Adaptation<'a>` (borrows the targets), `reset_calibration`, `calibrate`,
`calibration_targets` (returns, C++ fills an out-param), `init_adaptation`
(returns), `reset_adaptation`, `forward_adapted(adapt, input, arena,
observe)` (C++ default `observe = true`; Rust has no defaults). Fields are
named after the layer statics lower-cased (`conv0`, `dw4`), as the blob
`Params` methods, not the C++ sanitized names (`c_Conv` would trip
non_snake_case). Plain arena branch only (the refusals exclude the others).

Check: `example_adapt.py` (pools step 2, gelu_qop per-tensor -> per-channel,
ONNX digits step 3, TFLite digits through tools/import_tflite) writes
`tests/onnx_adapt/*.rs` and (`--cpp`) the C++ `adapt_<case>.hpp` +
`adapt_fields.hpp`; `scripts/cpp/onnx_adapt.cpp` (ASan+UBSan clean, -O1 =
-O3) and `tests/onnx_adapt_golden.rs`: 4 clean frames (calibrate == forward),
targets, 8 drift frames (observe 3 in 4) hashing outputs + each adapter's
requantizers (multiplier, shift), biases, mean, var; reset then a
non-observing frame == forward (asserted in Rust). Golden 66 lines, matched
the first run. `--refusals`: 14 bad options through both generators, same
message (compare-with-cpp). Plants that fail: update dropped, observe
ignored (trips the reset assert), momentum + 1, requantizers not adapted,
biases not adapted, calibrator pixel step 1; per-channel not forced fails
to compile.

Digits example: `onnx_digits_adapt_model.rs` from example_digits.py
(`adapt=None` means every Conv/DepthwiseConv, as train.py; step 4). `run`
does #357's silent check (64-digit calibration, momentum 3, every digit
`forward_adapted(.., false) == forward`, error otherwise; a plant with
observe true fails onnx_digits_golden). `--drift` (#358) ported in
`drift()`: 256 training digits, 20 drifts x 10 LCG Fisher-Yates orders x
(every, quarter), growing drift; stdout and both CSVs byte-identical first
run (C++ 12 s, Rust release 14 s, debug 8 min). Golden: drift_stdout.txt and
the grid CSV committed, the stream CSV pinned (43,822 B, 1798 lines, FNV
0x28e46afa13bf722e); `onnx_digits_drift_matches_cpp_golden` is `#[ignore]`d,
CI runs it in release (`rust` job step). Plants that fail it: drift rounding
+499, shuffle `>> 7`, quarter phase. compare-with-cpp: +11 (264). Plot:
`onnx_digits_drift` in plot-examples.py = the C++ plot_drift. panic-never:
the digits adapt model's calibrate, calibration_targets, init_adaptation,
forward_adapted, reset_adaptation (planted assert in forward_adapted fails
the link). Not done: #357's board timings (bench `tta` workload).

## Overlapped layers (step 6 of the v24.0 plan, 2026-12-06, `ac3e306`, tinymind #359/#360)

`overlap=True | False | "all"`, `overlap_band_rows=1` in `emit_rust_module`
and both importers (TFLite CLI `--no-overlap`, `--overlap-all`,
`--overlap-band-rows N`, the C++ help texts); checks at the top with the C++
messages. The overlaps dict is computed as the C++ generator's
(`overlap_displacement`, verbatim in our codegen range; banded only for int8,
no int4/palette/train, not adapted; none when streaming) and passed to
`plan_memory`/`check_plan`; `overlapped` (gap in bytes, 0 <= gap < output
size) as the C++. **Rust shape (no library change):** a layer cannot hold a
`&` input and a `&mut` output in one arena, and the library cannot make
nested views from a flat slice on 1.85 (`as_chunks` is 1.88), so
`_banded_layer` emits the layer as bands of output rows, each band the same
kernel type over the input rows it reads (C++ QBanded's geometry: `start`,
`rows`, per-band top/bottom padding), on `split_at_mut` at the band's first
input row: the band's output lies below it (the gap >= the displacement for
that band height), so the two slices are disjoint. Band height = the largest
B < OH with `_overlap_rows` (C++ `overlapDisplacement`) <= gap; for the
row-ordered layers B = 1 always fits. Consecutive bands of one shape run in a
`for k` loop with **checked** forms (`split_at_mut_checked`, `try_view`,
`try_view_mut`, `BAND_VIEWS`, emitted only when used): with `split_at_mut` +
`view` + `lo[o + k*n..]` panic-never failed to link at opt z on both cores
(an out-of-line `index_mut<RangeFrom>` and a `view` `expect`); constant-offset
bands keep `view`. Band layers are `let bandN: Ty<'_, ..., PTb, PBb, ...> =
Ty { field: layer.field, ... }` (no type-changing struct update on stable);
`let layer = EXPR;` where the step call is `PREFIX EXPR.forward({x0}, {y})`
(the adapted call is now `...; let layer = Ty { .., ..TAG }; layer.forward(..)`
so it parses; calibrate/observe prefixes get the whole input view first). Blob
rewrite now `\bTAG(?=[.;])`, trainable also `= TAG;`. Kernel copies: one per
band shape (a padded 3x3 layer: 3). An avg pool's middle bands lose PL/PR
only if those are 0, then take the unpadded path, whose clamp differs from
the padded one only when qmin > qmax (never in an imported model).

**C++ one-row bug, fixed by tinymind #364 (`fea11b1`, ported 2026-12-06):**
at ac3e306 the C++ planner overlapped a one-output-row layer at gap 0 and
its model.hpp failed its own static_assert; ours raised ValueError ("...
generate the model with overlap=False"), and `test_import_tflite.py` ran
`pools` and `stream_w` (OVERLAP_REFUSED) with overlap off. #364 changes two
lines of `overlap_displacement` (verbatim range re-applied): such a layer
now needs a whole output row, which equals its output size, so it is not
"overlapped" at all and takes the ordinary split path; no emitter change.
OVERLAP_REFUSED and the refusal check are gone; both models run with
overlap on on both sides (arena = kModelArenaSize). The ValueError stays
for any other plan below the kernel's displacement. #364's resize-test
change (23 x 17 half-pixel nearest) is what our `resizes` model already
did (step 3 deviation, now none).

Checks: onnx_layers goldens regenerated from the C++ (only `arena=` changed:
pools 1512 -> 924, maxpools_16x8 3024 -> 1848, gelu_blob 280 -> 232, ...);
onnx_adapt gains case `gelu_mid` (b_Conv_quant adapted and overlapped: the
calibrate/adapt band path; 15 golden lines appended, ASan+UBSan clean, -O1 =
-O3). `test_import_tflite.py`: every arena module's `ARENA_BYTES` ==
`kModelArenaSize`; `overlap="all"` at band rows 1 and 2 for cnn, strided,
onechan and the new `overlap` model (strided padded conv in three band shapes,
max pool, pointwise in 1- and 2-row bands). Plants (each caught): band input
split one row late (all three; a view panics), band height ignoring the gap
(all three), loop input step without the stride (TFLite only: the committed
modules band no strided loop), planner without overlaps (all three; in the
TFLite test only the new arena check sees it: outputs stay identical).
panic-never 3/s/z both cores (gelu_arena, maxpools_16x8_arena, pools_arena
band). No board timings (overlapped conv layers repeat per-row set-up in
`conv2d_gather`: about 1/OW of a row's work).

## v25.0 sync and LUT-compressed TFLite models (step A of the v25.0 plan, 2026-12-10, `8b13400`, tinymind #366)

Verbatim ranges re-spliced from v25.0 (`scratchpad/tools/splice.py` pattern:
replace each range the compare script checks with tinymind's at the ref).
v25.0 also put in those ranges FOMO's pieces (`softmax_rows`, `fomo_decode`,
Softmax `geometry` {"Rows", "Height", "Width"} in both front ends; step C)
and #367's uncertainty hooks (step D). A softmax over a map (Rows > 1)
reaches our back end as a "map" shape and is refused there ("only a softmax
over a vector") until step C.

LUT: the TFLite front end decodes TFLM_DECODE on the host and sets
`weight_lut_bits` / `weight_lut_per_channel` on the weight layer's record.
Back end: `emit_rust_module` computes `palettes = cg.layer_palettes(layers,
palette_bits, palette_per_channel, lut_ok=...)` (C++'s, verbatim; lut_ok
false for wide, int4, streaming, weights_blob, trainable, adapt or
`lut_palettes=False`) and uses `i in palettes` / `palettes[i]` (bits,
per_channel) wherever it used `palette_bits` per layer: the palettized
emission, the overlap planning (a palettized conv never overlaps), the
detection refusal (detection + palettes still refused here; C++ allows it).
`import_tflite_model(lut_palettes=)`, CLI `--decode-luts` (C++ help text),
and the C++'s "LUT-compressed weight layers: N, M of them run palettized"
line.
Check (`test_import_tflite.py`, needs tflite-micro): LUT_MODELS overlap 4
bits + biases, strided 3, mlp 2 (per tensor), pools 3 + biases, compressed
by TFLM's tool (`lut_compress`/`cluster_codes`, from the C++ test); each
palettized, `_decoded` (`--decode-luts`) and `_blob`, against the C++
importer and TFLM on the compressed model; palettized WEIGHT_BYTES ==
TFLM's compressed index + table bytes; per-tensor / last-axis layouts must
be refused. Not cnn: tflite_build writes its per-tensor depthwise weights
with quantized_dimension 3, and TFLM's DECODE fails Prepare on that
("unsupported quantization axis 3"). Plants that fail it: LUT layers left
int8 (arena + WEIGHT_BYTES), `lut_palettes` ignored (decoded arena),
always per-channel tables (WEIGHT_BYTES; mlp_palette output).

## FOMO models and the FOMO digits example (step C of the v25.0 plan, 2026-12-10, `8b13400`, tinymind #372, #373)

The front ends (verbatim since step A) give a Softmax record `geometry`
{"Rows", "Height", "Width"}; `softmax_rows` and `fomo_decode` are in our
codegen range. Back end (`emit_rust_module`): a Softmax whose input is a map
with Rows == H * W runs once per cell: step `("into",
"softmax_cells(&TAG, {x0}, {y})")` in the arena form, `softmax_cells(&TAG,
ref, &mut bK)` in the stack form (`out = new_buffer(i, s)`), for int8 and
16-bit; the helper fn is emitted after MEAN_FN as `softmax_cells_fn` (in the
decls the blob transform choked on it: "cannot read the static"); the blob
rewrite lookahead became `(?=[.;,])` (`SOFTMAX3,` in the helper call). The
C++ rows check (softmax over more than one row excludes streaming,
trainable, adapt, uncertainty) runs before the adapt checks, as in the C++.
`fomo=N` (TFLite CLI `--fomo N`, C++ help text): the last layer must be a
cell softmax and N >= 1 (C++ messages); after `Output` the module gets
`pub type FomoDecoder = QFomoDecoder<GH, GW, C, N>` and `pub type
FomoWorkspace = QFomoWorkspace<GH, GW>` (C++ `ModelFomoDecoder` typedef).
Check: `test_import_tflite.py` model `fomo` (16x12x1 input scale 0.0003 so
the softmax spreads: at the default scale 4 distinct outputs; conv 8 3x3/2
relu, conv 16 3x3/2 relu, conv 4 1x1, softmax over 3x4 cells), its local,
blob and palette forms, args `--fomo 3`, FOMO_SETTINGS (the C++ test's five
decoder settings): a Rust program decodes the module's outputs and must give
`fomo_decode`'s (the C++ Python mirror) detections: 654, 444 of several
cells; identical to the C++ importer and TFLM (246 distinct values), blob
bytes identical; refusals checked. Plants that fail: cells reversed,
decoder dims swapped, rows check dropped, cells beta changed. ONNX:
make_models.py `FomoNet` as `fomo` (QDQ, seed 21) and `fomo_qop`
(QOperator, seed 22); old fixtures byte-identical; example_layers.py
modules `fomo`, `fomo_arena`, `fomo_qop`, `fomo_qop_arena` run last in
onnx_layers (`cell_models!`, `run_cells`), golden 4443 lines (first 4281
unchanged), ASan+UBSan clean, -O1 = -O3. The C++ ONNX test's ORT closeness
check is not ported (bit-exact with the C++ generator instead).

Example `tflite_fomo_digits_int8`: `tools/import_tflite/example_fomo.py`
writes the module (fomo=10, as train.py) and the reference (kPixelToInput,
seed, threshold, per-scene output hashes and detection counts, TP/FP);
arena 8,960 / weights 15,344 = model.hpp. The driver ports the scene
generator (LCG `(s * 1664525 + 1013904223) >> 8 % n`, noise, up to 4 digits
with 20 tries and the `> 8` both-axes overlap rule, max-combine), FNV-1a of
each scene's outputs, the matching rule (class equal, centroid inside the
box, each digit once, hypot error), the curve -120..=120 step 8, `--golden`.
All five files byte-identical on the first run; 600 of 600 scenes equal
TFLM; 1,453 TP / 56 FP. Golden: stdout, golden.txt, thresholds committed;
the per-scene CSV (102,561 B, 3032 lines, FNV 0x66dbf839bfc259bb) and the
scenes CSV (139,055 B, 65 lines, FNV 0xd90be3027a40df8b) pinned. Plants
that fail the golden: overlap check `>=`, noise count 15, score rounding,
curve start; box end inclusive is equivalent on this data. Plot =
the C++ plot.py (`tflite_fomo` in plot-examples.py); site page
`docs/tflite-fomo-digits.md` (nav 18; later pages shifted). MSRV job skips
the example and its golden (arena, 1.88).

Example `tflite_autoencoder_digits_int8` (2026-12-19, v28.0 #397):
`tools/import_tflite/example_autoencoder.py` writes the module
(reconstruction=True, as train.py) and the reference (kPixelToInput,
kSetSize, kDefectSeed, per-image output hashes, kScoreSum, kFloatAuroc);
arena 112 / weights 6,912 = model.hpp. The driver ports the damage generator
(the same LCG, one per kind, over a copy of the normal test digits), the
hold-out (`i % 5 == 4` of the normal training digits), the f64 Gaussian fit in
the C++'s operation order (needs feature `std`), the AUROC with ties half
(`partition_point` for lower/upper_bound), the conformal level and the 600-frame
stream; `--bench` (host timing) is not ported. All six files byte-identical
on the first run; 4,500 of 4,500 outputs equal TFLM. Golden: stdout,
golden.txt and the summary CSV committed; scores, images and stream pinned by
length, lines and FNV. Plants that fail the golden: ties not half, hold-out
phase, score shift, noise range 12, the diagonal's regularization, stream
start, patch row/column swapped, gate window; `>=` at the alarm level is
equivalent on this data. Plot = the C++ plot.py (`tflite_autoencoder` in
plot-examples.py); site page `docs/tflite-autoencoder-digits.md` (nav 26).
MSRV job skips the example and its golden (arena, 1.88).

Example `tflite_eegnet_int8` (2026-12-23, `d19555c`, tinymind #413):
`tools/import_tflite/example_eegnet.py` writes both modules (EEGNet with ELU
in the published layer order, arena 34,240, weights 1,720; electrodes first,
3,424 / 2,064: both = the C++ headers), the reference tables and
`data/eeg_trials.bin` (kInput, one int8 per byte: 350 KB as Rust source, and
ODC-By 1.0, so out of the crate). All files byte-identical on the first run;
160 of 160 outputs equal TFLM, and with `--test-set` on the C++ train.py's
`test_set.bin` (7 MB, gitignored in tinymind, needs the 1.7 GB recordings to
regenerate) 14,112 of 14,112, accuracy 60.77% / 60.88% as the C++. The
compare script and the golden test build a `--test-set` file from the 20
trials instead. Plants that fail the golden: electrode order, confusion
transposed, `--test-set` references swapped, zero point dropped, subject
column, either model's ELU table, 400 shifted sample values; argmax ties last
is equivalent on these trials. `--bench` (host timing) and the training scripts are not
ported; the plot is our own (the C++'s draws its cross-validation). Site page
`docs/tflite-eegnet.md` (nav 29). MSRV job skips the example and its golden
(arena, 1.88).

Example `tflite_ecg_int8` (2027-01-01, `0bbbb75`, tinymind #489):
`tools/import_tflite/example_ecg.py` writes the module (15 layers: two slices
of the input, a concatenation; arena 480, weights 720, = the C++ header), the
reference tables and `data/ecg_beats.bin` (kInput; ODC-By 1.0, so out of the
crate). Nothing under `src/` or in the importer changed. All files
byte-identical on the first run. `--test-set` on the C++ train.py's
`test_set.bin` (8.4 MB, needs the recordings and TensorFlow, so `tinymind-cpp`
made it; SHA-256 `d8fa5863...`): 0 of 148,950 outputs differ, N/S/V found 95.7
/ 18.0 / 88.7%. The compare script and the golden test build such a file from
the 60 beats. Plants that fail the golden: input reversed, slice offset, concatenation
order, signal and usual swapped, zero point dropped, confusion transposed, the
wrong whole for a percentage, `--test-set` references shifted, recording column;
argmax ties last is equivalent on these beats. The references are double rounding's. `--bench` and the training
scripts are not ported; the plot is our own, its right panel from the C++'s
`test_results.csv`. Always say that S fails on new people and that it is not a
medical device; do not quote the overall accuracy (always N scores 89%). Site
page `docs/tflite-ecg.md`. MSRV job skips the example and its golden (arena,
1.88). Board timings: bench.md.


## Audio front end importer and the micro_speech example (step B of the v25.0 plan, 2026-12-10, `8b13400`, tinymind #370/#371)

`tools/import_tflite/tinymind_import_frontend.py`: the C++ file from `from
__future__` to before `def _array(` verbatim (compare-with-cpp cmps it
against ours up to the `# The Rust back end` line), then the Rust back end
(`_rust_array`, `_rust_pairs`, `emit_frontend_module(spec, source)`,
`write_frontend_module` (rustfmt), `main`: `model output [--source-name]`).
Emits WINDOW_SIZE, FFT_LENGTH, CHANNELS, INT8_OUTPUT, `Frontend =
QMicroFrontend<'static, ...>`, the tables and `CONFIG`. Check
`test_import_frontend.py` (tinymind's model builders and C++ driver copied
unchanged; schema from ai_edge_litert, fallback tflite_micro; TFLM
optional, Python 3.12 only): micro_speech_like, fft256 (radix-2 tail, int16
output, clamping), fft64 / fft1024 (random gain tables, windows > 1.0),
zeroed_bins, and micro_speech's own preprocessor on its four recordings;
Rust module (one cargo project, CARGO_TARGET_DIR target/frontend-import-test)
vs the C++ importer's frontend.hpp + driver (g++ -O2 -Werror) vs TFLM over a
stream with resets; the three refusals; twiddles vs the calibration builder.
All identical first run. Plants that fail: emitted smoothing from the
alternate, output low + 1, clamping dropped, super twiddles from the
twiddles, auto scale -32768 saturating, reset doing nothing.

Example `tflite_micro_speech_int8`: `example_micro_speech.py` writes
`tflite_micro_speech_frontend.rs` (our frontend importer),
`tflite_micro_speech_model.rs` (TFLite importer; arena 4,004 = model.hpp)
and the reference (recording names, FNV-1a feature hashes, scores, 101
stream windows). `data/{yes,no,silence,noise}_1000ms.wav` = tinymind's
testdata (TFLM's, Apache-2.0: NOTICE, data/README.md,
data/LICENSE-APACHE-2.0; the wavs are excluded from the crate, the license
text ships with it (0.4.1 audit: the generated modules are Apache-2.0 and
ship, so their license must too); compare-with-cpp cmps them; `*.wav binary` in .gitattributes). Driver: `read_wav` walks RIFF chunks
as the C++, 49 frames / stride 320, the stream 249 frames, hop 2; stdout
`%7.3f` via `fmt_fixed`. All four outputs byte-identical first run. Golden:
stdout, golden.txt, stream CSV committed; features CSV pinned (34,297 B, 197
lines, FNV 0xf7dafa0132de97d0). Plants that fail: end seconds from `end`,
no reset per recording, probability +127; argmax ties to the last and the
RIFF odd-size padding dropped are equivalent on this data. The C++
`--bench` is not ported. Plot = the C++ plot.py (`tflite_micro_speech` in
plot-examples.py); site page `docs/tflite-micro-speech.md` (nav 19; later
pages shifted). MSRV job skips the example and its golden.
panic-never (added in the 0.4.1 audit, which found both examples' modules
missing): the FOMO model's forward + its `FomoDecoder::decode`, the
front end's `process`/`reset` feeding the keyword model's forward; a planted
assert in either model's forward fails the M0+ link at s.


## Reconstruction error: `reconstruction=`

C++ source: `reconstruction` in `apps/import_onnx/tinymind_model_codegen.py`
and `apps/import_tflite/tinymind_import_tflite.py` (`--reconstruction`)
(tinymind #396, v28.0)

2026-12-19 at `e341404`. `reconstruction_multiplier`, `reconstruction_scores`
and `_reconstruction_maps` are verbatim in our `tinymind_model_codegen.py`
(inside the cg_range compare check); `check_reconstruction_order` is
verbatim in `tinymind_import_onnx.py` (its own compare check), called by
`import_onnx_model` before parsing, as the C++. `_reconstruction_parameters`
makes emit_model_header's checks in its order and messages;
`_reconstruction_lines` writes `RECONSTRUCTION` and
`model_reconstruction_error(&Input, &Output) -> u16` after the `Output` type
(nothing else in the module changes: the TFLite test requires it).
`test_import_tflite.py` `reconstruction_checks`: recon_dense, recon_maps,
recon_s16, 48 inputs each, against the C++ model.hpp, the Python mirror, the
float definition (9.1 / 1.6 tolerance, upstream's) and TFLM's outputs; nine
refusals with the C++ message. ONNX: `ae` (map autoencoder, int8 and
`ae_16x8`) in `example_layers.py`, per-sample scores in the onnx_layers
golden; `--refusals` runs four through both generators (`ae_flat`: the order
check). Plants: zero points swapped (recon_dense differs), the map-shape
check dropped (recon_turned not refused). A first `ae` with a sigmoid output
saturated every int8 score, so it ends in a plain convolution.

## Uncertainty: `uncertainty=`, `tools/uncertainty`, the digits study

C++ source: `uncertainty` in `apps/import_onnx/tinymind_model_codegen.py`
and `apps/import_tflite/tinymind_import_tflite.py` (`--uncertainty`),
`apps/uncertainty/`, `examples/onnx_digits_int8` (`--uncertainty-train`,
`--uncertainty`, `fit_uncertainty.py`, `uncertainty_combiner.hpp`)
(tinymind #367-#369, v25.0)

2026-12-10 at `8b13400`, step D. `uncertainty=` in `emit_rust_module`
(`_uncertainty_lines`): the C++ refusals (detection, ArgMax, fewer than 2
outputs; a per-cell softmax hits the rows check, which now includes
uncertainty), then `pub fn model_uncertainty(output: &Output) ->
Prediction<u8|u16>` through `max_prob_uncertainty` when the last record is a Softmax,
else `margin_uncertainty` (C++ `modelUncertainty(output, predicted)`). ONNX
has no CLI flag (the C++ ONNX importer neither); TFLite `--uncertainty`.
`test_import_tflite.py` `uncertainty_checks`: cnn, mlp, s16_cnn, s16_mlp
imported with it; the function name must match the C++ importer's
model.hpp (run with `--uncertainty`) and the softmax-ness of the model;
model_uncertainty on every output the main check compares must equal the
scores' definitions (64 outputs, >= 20 distinct scores); refusals for fomo
and det_fast. Plant "always margin" fails it (32 differ).
`tools/uncertainty/tinymind_uncertainty.py`: the C++ file from `import
argparse` to before `def emit_cpp(` verbatim (compare-with-cpp awk check),
then `emit_rust` + `main` writing Rust. `test_uncertainty.py`: the C++ test
with a cargo driver (one binary, four instantiations selected by argv;
`build_driver` caches per combiner text) instead of g++; a planted lag
weight in the library fails all four mirror tests. `example_digits.py` =
the C++ `fit_uncertainty.py`, CSV path argument, writes
`examples/common/onnx_digits_uncertainty_combiner.rs`; compare-with-cpp
runs it on the Rust frames and requires the module unchanged and its
constants equal to the C++ header's. The study (`onnx_digits_driver.rs`
`uncertainty_train` / `uncertainty`): `ExpSoftmax` is the C++
`QSoftmax1D<int8_t, int8_t, 1, 10>` with `initSoftmax`'s table (not a
library type: the crate does not port QSoftmax1D), `PenultimateHook` keeps
layer 5 (pw_Conv, 256 values, zp -128). All five outputs byte-identical on
the first run (~3 s release). Golden test
`onnx_digits_uncertainty_matches_cpp_golden` (ignored; CI's release
`--ignored` step runs it): stdouts and the two small CSVs committed, the
28.7 MB train CSV pinned by length, lines and FNV. 7 plants fail it
(confidence x256, softmax without half, feature zp 0, AUROC ties whole,
noise 2N, episode gain index, gate >=). Plot `onnx_digits_uncertainty` in
plot-examples.py (the C++ plot.py's); section on docs/onnx-digits.md.


## `tools/features` (v27.0, 2026-12-19, `d122c96`, tinymind #392)

C++ source: `apps/features/tinymind_features.py`, `test_features.py`. The
file from `import math` to before `def write_tables_header(` is verbatim
(compare-with-cpp awk check); the Rust back end (`emit_rust`,
`write_tables_module`) writes the five tables and, unlike the C++ header, the
`QBandEnergies` static over them, and refuses a prefix, floor or window length
that would not compile. `test_features.py`: the C++ test's inputs (same seeds
and instantiations) with one cargo driver (argv picks the instantiation)
instead of three g++ ones; the emitted module is built under
`deny(warnings)` (in the driver, not RUSTFLAGS, so a new lint in the library
does not fail it) and run. Passed on the first run. 8 plants, all caught: in
the emitter the cosine table as the sine, last_bin off by one, log_floor or
log_frac_bits dropped, an unused static; in the mirror halves rounded down
and the centroid truncated; in the library the square root's tie.

## Row-streamed stage (v26.0, 2026-12-12, `58db2b9`, tinymind #376/#378)

`row_stream=False | True | N` in `emit_rust_module` and both importers
(TFLite CLI `--row-stream [N]`, C++ help text; main prints the stage and
window rows). Verbatim (spliced from 58db2b9, in the codegen range):
`ROW_STREAM_OPS`, `row_stream_window_rows`, `row_stream_prefix`,
`plan_row_stream`, `plan_memory(live_until=)` and the C++ `_row_stage`
emitter (dead here). Checks in the C++ order with its messages (value,
exclusion: wide/int4_conv/blob/trainable/adapt/streaming/SVDF, "only the
first L layers"); ours also "row_stream needs the arena option". True picks
the smallest arena over lengths 2..limit (none if no stage beats the plain
plan); overlaps are kept only for layers >= stage.

**No library type** (why): C++ `QRowBandRun<Layer, 1>` builds its band
types as `Band<Bands::rows(B), padTop(B), padBottom(B)>`: const params
computed from the layer's, which needs generic_const_exprs. Same answer as
the overlap port: the emitter writes per-band kernels (`_band_kernel`,
shared with `_banded_layer`; band shapes grouped, `let band{i}_{k}: Ty =
..`), and the window is a module-local `RowWindow<ROW, CAP, N>` (C++
`QRowWindow`: push drops the oldest row when full, rows(r) = data from row
r). `_row_stage` writes the stage as chunk 0 (chunks 1..stage empty): the
arena split into windows and the last layer's output, then the C++ pull
loop (`done[]`; deepest layer whose next band's input rows exist, else
layer 0; band b reads rows max(0, b*SH-PT) .. min(b*SH+KH-PT, H)). Hooks see
`&[]` for the inner layers (C++ nullptr/0); forward_layer(0) runs the stage;
`ROW_STREAM_LAYERS`. RowWindow's shift was `copy_within(ROW.., 0)`: at opt z
the out-of-line copy_within kept its range check and panic-never failed to
link on both cores; now a `get`/`get_mut` loop (as the C++ loop).

Checks: TFLite test imports every int8 non-stream model with
row_stream_prefix >= 2 (pools, strided, onechan, constants, overlap, fomo)
at every length and auto: outputs, every hook trace and ARENA_BYTES =
C++ importer with the same option, outputs = plain model, = TFLM; 9
refusals with the C++ message (run in a fresh interpreter), mlp with
True = no stage on both sides, plus no-arena (ours only);
identical on the first run. onnx_layers: `pools_rows` (auto: 3, 924 ->
672), `pools_rows6` (736), `maxpools_rows5` (696), `cnn_rows` (auto: 3,
400 -> 124), last in the golden (now 4975 lines; first 4443 unchanged);
Rust also asserts = plain model's forward and the forward_layer loop.
panic-never: pools_rows6 and cnn_rows (forward, forward_with_hook,
forward_layer 0 / usize::MAX), 3/s/z both cores; a planted assert in
push fails the link. Plants that fail the golden: window CAP - 1 (compile
error), band start without PT, window dropping a row early, a band run one
input row early; plan without live_until trips the emitter's own check.

## Sums past 32 bits (tinymind #401, #404, #405)

2026-12-22 at `f956a2b`. The C++ generator's `_mean_arith`,
`check_weighted_sums` (in the ranges the compare script checks) and the ONNX
parser's `avg_pool_weight` are verbatim. Rust side, `emit_rust_module` only:
`_mean_arith` picks `mean` (the old code, `i32`) or `mean_wide`, which takes the
ordinary requantizer type and builds an `int16x8::Requantizer` (the C++'s
`Requantizer<int64_t, ...>`) from its fields, so the weight-blob form needs
nothing special (the C++ converts there too). Its multiplier is doubled up to
2^30 first, since that requantizer keeps 16 bits of it. No crate code changed.
It also warns about an SVDF's `i8` history entries (`svdf_entry_can_leave`), and
its texts say the sum is held (both verbatim since tinymind #430).
`check_weighted_sums` runs at the top of `emit_rust_module`. Since #404
(2026-12-23) it also warns, once per model, about an SVDF whose time sum can
pass `i32` (`svdf_time_sum_bound`, verbatim).
`tools/import_pytorch` has its own back end, so its own `check_weighted_sums`
(2026-12-23, same bound; also an LSTM gate's input and recurrent sums, whose bias
is added after rescaling), called by its `emit_rust_module` and tested by
`weighted_sums_checked` in its `test_parity.py` (0.3 s). In tinymind's,
`import_pytorch_model` has had the same check since #410. Plants that fail the test: not called,
limit one input too high, bias ignored, zero point ignored, signed sum, no
convolutions, no LSTM, no recurrent sum. `quantize_bias_int32` raises where
tinymind's clamps: beside a row of zero weights the sum check cannot see a
clamped bias, and a bias of 1.0 came out as 0.067 (found 2026-12-23; the old
clamp fails the test). Reported as tinymind #409 and fixed there in #410
(`54d9ed8`), whose rest is ported: `bias_to_int32` (ONNX, with 2^9 of slack for
QDQ's float32 scales) and `requantize_int4`'s two refusals, verbatim, and the
bound on an LSTM gate's third sum (both rescaled products and the bias). Its
MoE checks and header-only paths have no counterpart here. Tested in
`weighted_sum_checks` and `weighted_sums_checked`; the old clamp, no slack, no
int4 bias or sum check and no LSTM total each fail.

Checks in `test_import_tflite.py`: `wide_mean_checks` (7 shapes at and past the
limits x 2 output scales, int8, int16 and blob: = C++ and = the exact average;
TFLM has no result there) and `weighted_sum_checks`. A blob model needs one
weight (`Params<'a>` would not use its lifetime), so those add a dense copy
layer. Plants that fail them: always `i32`, no doubling, a wrapping `i32` sum
inside `mean_wide`, the check not called, its limit one input too high, a pool
weight of 64 at any size.

## Rounding (tinymind #461, 2026-12-29)

`lround` in the importers added 0.5 and floored; the sum rounds, so
0.49999999999999994 gave 1 and odd values from 2^52 moved by one. Now adds
the largest double below 0.5, as tinymind's. `tools/test_rounding.py` checks all
five helpers against libm's `llround` (4,161 values; the four old ones fail 12
each); `tinymind_qat.py`'s torch form is not checked. No generated module
changed.
The tree importer followed in #462 (`a7fe419`, reported here): the Python
reference takes the fraction off and compares it with a half, as tinymind's; the
generated `quantize_features` keeps its form without a float compare and adds the
largest `f32` below 0.5 (equal to the C++'s for all 2^32 `f32`, NaN included; the
old one differed on 8,388,610). `test_parity.py` `rounding_matches` runs the edges
through both importers' references and both compiled quantizers; the old
rounding planted in either of ours fails it.

## `_ModuleWriter` in `tools/import_onnx/tinymind_import_onnx.py` (2026-12-30)

`emit_rust_module` was one function of 1,764 lines. It is now a call of the private class
`_ModuleWriter`: `write` runs the steps, `WRITERS` maps each layer kind to its method, and
the `..._lines` methods return the parts of the module. `emit_rust_module` keeps the
options' documentation. A new layer kind needs a method and an entry in `WRITERS`.

The split changed no output: 26 ONNX models times every single option, pair of options and
pair with `arena` (26,780 calls, 20,027 of them refused, with the same 98 messages), and the 236
modules that the example generators and the importer tests write. Before a change to the
class that should not change the output, record the same.

## The two commands (2026-12-31)

`tools/import_onnx/command_line.py` holds the options and the error handling of both importers'
`main()`; the C++ project's importers have their own, so nothing there is verbatim. In
`tinymind_import_tflite.py` the import of it stands after the verbatim part (`model_io`).
`tools/test_command_lines.py` runs both, in `compare-with-cpp.sh`'s `onnx` group. A generated weight-blob
binder reads `weight_blob::read_f32(p, off)`, an `Option` since the same day.

## The model's input read by any layer, `Input` and `Output` from the file (2027-01-01)

Found by an independent review on models of its own: `view_mut` of operand b while
it was also read (`AssertionError: ('add1', 0)`), and `Input` with a slice's view
dims (`[[[i8; 32]; 8]; 1]` for an 8x8x4 map), which then did not compile.

- `_ModuleWriter.input_dims`/`output_dims` are the file's (TFLite tensors;
  `onnx_boundary_dims`, NCHW -> NHWC). `start()` uses them when a reader of the
  input is not in `_SIZED_READERS`; `type_output()` when the last layer has only a
  view of its own (`_VIEW_WRITERS`). A model that only a Dense reads keeps a vector.
- C++ rule kept: some layer that reads the input must give its size
  (`input_size()`, verbatim), else a `ValueError`.
- `_banded_layer` got `shapes[j]` where it needed `dims(j, i)`: the same fault hit
  slices in the middle of a model that run in place.
- Same tensor as both operands, in place: value by value over copies.
- A softmax on a grid too fine for its table (multiplier below 1): both libraries
  give equal shares; tinymind's importer stops with "negative shift count", ours
  writes multiplier 0, as `build_softmax` does.
- `Params<'a>` without a borrowed field has a `PhantomData`.
- `command_line.py`: `FLAGS` turns Python argument names into options; any exception
  but a refusal ends with a request to report it. `tools/test_command_lines.py` tests it.
Check: models `input_residual`, `input_slice` of test_import_tflite.py; both fail on
the importer before this.

`test_random_models.py` (600 models, seed 0, in `compare/tflite.sh`): random
TFLite and ONNX graphs through both importers, options default / no_overlap /
overlap_all / row_stream / blob / palette, every layer hashed. After a change of an
importer run other ranges too (`--seed 10000 --models 600`, 30 s). It found the
`Output` dims, the blob without weights, the unused `arena`, a Concat that reads
the model's input and the softmax shift above.
Against the references (2027-01-01), since the C++ importer shares our parser and so its
mistakes (#492): LiteRT's `BUILTIN_REF` equals the default build exactly unless the model
has a Dense or LeakyRelu, which it rounds once; ONNX's `ReferenceEvaluator` equals the
single-rounding build exactly (389 of 389 at first), but for ties in `f32`. Hence the
strict rules, with the few explained seeds in `EXPLAINED`. Left out: palettes (other
weights), maps of zeros (`x - x`: LiteRT aborts in a softmax of one), LOGISTIC / TANH from
input scale 4 on (TFLite Micro's saturation rule), blobs in the single-rounding build.
Planted: dense columns in the wrong order after a Flatten, 32 models off the reference; the
5-D weight of a dilated depthwise with a multiplier over one channel does not compile
(seed 456, and `onechan_dilated` of test_import_tflite.py). A model may start with
any layer. Not covered: 16x8, int4, LSTM and SVDF, detection.

`test_random_forms.py` (2027-01-02; 300 models, seed 0, in `compare/tflite.sh`): streaming /
trainable / adaptive TFLite modules against tinymind's, step by step, `#![deny(warnings)]`.
It found at once: the adaptation calls that kept the old field names, a trainable MEAN without
kept dims, `state` unused in a streaming model without history, and `plan_deltas` giving two
live ranges one place (shared with tinymind, which then trains on overwritten deltas; our
`split` asserts; 3 of 2,339; fixed there on branch `fix/delta-plan`, port it and drop
`PLANNER_FAULT`). Fails on the old importer (names, `state`, `arena`, the input read as a map).
`test_random_torch.py` (needs torch, so not in `compare-with-cpp.sh`; nightly workflow
`random-models.yml`, also on pull requests that touch `tools/import_pytorch`): float parity of
`from_torch` with PyTorch, then the int8 module near the float output. It found the swallowed
ReLU: `_plan` took any ReLU into the step before it and only Dense and Conv2D used it, so
conv, pool, relu lost it without a word since #50. Planted: that fault (4 of 300 models fail)
and an ignored `divisor_override` (4 of 300). `test_parity.py` has both without torch.
PRELU's scale ratio: TensorFlow Lite's kernels divide in `float`, TFLite Micro in `double`
(1.5 against 1.49999996 at seed 5196); we equal Micro on all 4,320 values, so `rounded_once`
covers PRELU. Nightly seeds: run number times 10,000. Seeds 200000-202999: 4 of 2,119
differ from a reference (ties); 200647 and 201541 (LOGISTIC) equal TFLite Micro on all
values, hence `--unexplained 0.005` at night.

tinymind #493 and #496 ported 2027-01-02 at `40ebd46` (the verbatim ranges patched, nothing of
ours in them changed): flattened ONNX maps (`channels_last`, `same_order`), sizes that are not
fixed (`signature`, `FIXED_BATCH`), `row_stream_prefix` ending at a Reshape, rows of a dense
layer as a 1x1 Conv, TILE, RELU6, `relu_lut`, clamped max pools, ReduceMean,
`model_input_size`. Ours: with an arena, `Input` / `Output` keep the file's map where the layer
sees another (rows of a sequence); without one they are the layer's. All generated in
`test_random_models.py` (operators `sequence`, `repeated`, `relu_to`, `flat_constant`), refusals
in `size_checks`. `relu_lut` equals TFLite Micro on 76,800 entries; TensorFlow Lite's reference
divides the scales in float (ties), so `relu_to` counts as `rounded_once`. An ONNX Sub's constant
is scaled to its own peak, one step off unless the peak is 127.
