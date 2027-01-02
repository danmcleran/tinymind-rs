# The test suites

What each suite in this directory checks, and the checks that run beside them. The [README](https://github.com/danmcleran/tinymind-rs/blob/master/README.md#how-equivalence-is-proven) has the overview.

```bash
cargo test --all-features     # some suites need the `std` feature
```

- The files in `golden/` come from C++ runs, never from this crate's output. The exceptions are `anomaly_golden` and `float_to_int8_golden`.
- `TINYMIND_REF` records the tinymind (C++) commit they were last verified against.
- The suites that run the models of `onnx_digits_int8`, `int8_on_device_training`, the `tflite_*` examples and the ONNX importer's layer, training and adaptation modules need Rust 1.88. CI's job for the oldest supported Rust skips them.

## The examples

Each suite runs an example and compares what it writes, stdout included, with the files of the C++ example, byte for byte.

| Suite | Example | Goldens in `tests/golden/` | Notes |
|---|---|---|---|
| `xor_golden` | `xor` | `q16_16/`, `q8_8/` | Q16.16 as shipped; Q8.8 from the same C++ example with both bit counts in `xornet.h` set to 8. `nn_fixed_xor.txt` (1.7-2.6 MB) is checked by length, line count and a 64-bit FNV-1a hash |
| `iris_golden` | `iris` | `iris/` |  |
| `digits_golden` | `optical_digits` | `digits/` |  |
| `energy_golden` | `energy_efficiency` | `energy/` |  |
| `maze_golden` | `maze` | `maze/` |  |
| `dqn_maze_golden` | `dqn_maze` | `dqn_maze/` |  |
| `har_golden` | `har_activity` | `har/` |  |
| `airq_golden` | `air_quality` | `airq/` |  |
| `elman_golden` | `elman_temporal_xor` | `elman/` |  |
| `vowels_golden` | `elman_vowels` | `vowels/` |  |
| `gru_xor_golden` | `gru_xor` | `gru_xor/` |  |
| `sinusoid_golden` | `lstm_sinusoid`, `lstm_sinusoid_float` | `sinusoid/` |  |
| `gas_golden` | `gas_sensor_drift` | `gas/` | Training, the drift curve and every adaptation method |
| `logmel_golden` | `logmel_vibration` | `logmel/` |  |
| `vibration_golden` | `vibration_anomaly` | `vibration/` | The trainer's size in the last line of stdout differs by design: 1,248 bytes here, 1,264 in the C++, whose field order needs more padding. The C++ comparison runs two machine seeds |
| `vibration_faults_golden` | `vibration_faults` | `vibration_faults/` | One fleet; all five in release, with `--ignored` |
| `int8_xor_golden` | `int8_xor` | `int8_xor/` |  |
| `imported_mlp_golden`, `imported_cnn_golden`, `imported_lstm_golden` | the PyTorch importer's models | `imported_mlp/`, `imported_cnn/`, `imported_lstm/` |  |
| `imported_onnx_golden` | the ONNX importer's models | `imported_onnx/` |  |
| `onnx_layers_golden` | the ONNX importer's modules of the layers of tinymind (C++) | `onnx_layers/` | Seventeen models, every layer's output, the int8 ones also bound from their weight blobs; four modules with a row-streamed stage; an autoencoder with a reconstruction error, int8 and 16x8; two models with ELU |
| `onnx_train_golden` | the importer's trainable modules | `onnx_train/` | Seven cases, four training steps each |
| `onnx_adapt_golden` | the importer's adaptive modules | `onnx_adapt/` | Five cases, clean and drifting frames, every adapter's state |
| `onnx_digits_golden` | `onnx_digits_int8` | `onnx_digits/` | The drift and uncertainty studies in release, with `--ignored` |
| `tflite_digits_golden` | `tflite_digits_int8` | `tflite_digits/` |  |
| `tflite_mobilenet_v3_golden` | `tflite_mobilenet_v3_int8` | `tflite_mobilenet_v3/` |  |
| `tflite_streaming_golden` | `tflite_streaming_int8` | `tflite_streaming/` |  |
| `tflite_fomo_digits_golden` | `tflite_fomo_digits_int8` | `tflite_fomo_digits/` |  |
| `tflite_autoencoder_digits_golden` | `tflite_autoencoder_digits_int8` | `tflite_autoencoder_digits/` |  |
| `tflite_ecg_golden` | `tflite_ecg_int8` | `tflite_ecg/` |  |
| `tflite_eegnet_golden` | `tflite_eegnet_int8` | `tflite_eegnet/` |  |
| `tflite_micro_speech_golden` | `tflite_micro_speech_int8` | `tflite_micro_speech/` |  |
| `on_device_training_golden` | `int8_on_device_training` | `on_device_training/` | Its memory table, the shipped model and six adaptation runs. The whole experiment takes minutes, and `scripts/compare-with-cpp.sh` runs it |
| `state_space_golden` | `state_space_int8` | `state_space/` | Three outputs |
| `mixed_precision_golden` | `mixed_precision_mlp_int8_qformat` | `mixed_precision/` | Three outputs |
| `transformer_examples_golden` | the six transformer examples | `<example>/` | Three outputs each: report, CSV and golden dump |

- `tests/float_to_int8_golden.rs` runs the `float_to_int8` example and compares its
  report, its CSV file and the module it writes with the committed ones, then runs that
  module on all test images. The example has no tinymind (C++) counterpart, so this
  golden too is the crate's own output.

- `tests/anomaly_golden.rs` pins the anomaly example's output and hash. The
  demo has no tinymind (C++) counterpart, so this golden is the crate's own output, a
  regression check; its parts are each checked against tinymind (C++) above.

- `tests/kws_int8_golden.rs` checks every tensor of the `kws_cortex_m_int8`
  example (quantized input, weights, requantizers and each layer's output) and
  its logits report against `tests/golden/kws_int8/`, printed by tinymind (C++)'s
  example compiled unchanged (`scripts/cpp/kws_int8_dump.cpp`). The rest of its
  stdout, host timings and each build's sizes, is not compared.

- `tests/gbdt_golden.rs` checks the GBDT example's three outputs against
  `tests/golden/gbdt/`, and `tests/tree_sweep.rs` checks the trees against
  tinymind (C++)'s `QDecisionTree` and `QGBDT` over 72 random ensembles (int8, uint8
  and int16 thresholds, ties, inputs on the thresholds, with and without base
  scores).
  `tests/imported_trees_golden.rs` checks the imported-trees example against
  the tinymind (C++) runtime running the same models, imported with the
  tinymind (C++) importer. `scripts/compare-with-cpp.sh` and
  `tools/import_trees/test_parity.py` check that the packed trees in its
  modules, in 20 more models and in synthetic trees equal tinymind (C++)'s
  `QTreeCompactEval` tables, read from a C++ program built on each header.

## Fixed point

- `tests/qformat_oracle.rs`, ported from tinymind (C++)'s qformat oracle, checks every
  `QValue` operation against an exact reference: edge values and a fixed-seed
  sample for nine formats, and every operand pair for Q8.8 (about 34 billion
  checks for each of `QValue`, `QValueRoundUp` and both in `Saturating`, run
  in CI with overflow checks on). A nightly job reruns the sample with
  a fresh seed.

- `tests/saturating_sweep.rs` checks `Saturating` against tinymind (C++)'s
  `MinMaxSaturatePolicy` in seven formats (Q8.8, Q1.15, Q15.1, Q16.16, Q24.8,
  Q1.31, Q31.1), each with both rounding policies: every operation on edge
  values and random operands, thousands of them clamped at a rail, and tanh,
  sigmoid and their derivatives on every saturating Q8.8 input and 200,000
  saturating Q16.16 ones.

- `tests/glibc_rand.rs` checks the crate's glibc `rand()` re-implementation
  against the real `srand`/`rand` (through FFI, Linux only) for 212 seeds; the
  examples draw their weights and samples from it, as tinymind (C++)'s do.

## Networks and training

- `tests/deep_mlp.rs` checks networks with one, two and three hidden layers
  against tinymind (C++)'s `NeuralNetwork` (every weight after every training step,
  both formats), trained with SGD, Adam and RMSprop, with and without gradient
  clipping, and with L2 weight decay and a step-decay schedule (the learning
  rate and an early-stopping report printed too), and in saturating Q8.8 and
  Q16.16 (`Saturating`), including a regression whose targets overflow the
  wrapping network.

- `tests/optimizers_learn.rs` trains a small network on two tasks that no straight
  line solves, with every optimizer, in Q16.16 and in floating point, and asks for
  a stated accuracy on new points. The comparisons with tinymind (C++) cannot see a
  setting that is as poor in both libraries, as `RmsProp`'s default epsilon was until
  0.9.0.

- `tests/numeric_gradients.rs` (feature `std`) compares what a training step changes with the
  slope of the error, measured by moving each weight a little: a network of three layers,
  and the LSTM, GRU and Elman networks, in `f64`. It needs no other implementation, so it
  would show a mistake that tinymind (C++) shares.

- `tests/float_mlp.rs` (feature `std`) trains `f32` and `f64` networks beside
  tinymind (C++)'s `NeuralNetwork` instantiated with `float` and `double` (its
  floating-point activations and transfer-function bundle), in nine
  configurations (SGD, and its floating-point Adam and RMSprop), and compares
  every weight after every step: bit-identical on
  a glibc host. The committed golden holds the `f64` runs; the `f32` runs depend
  on the C library's `tanhf`/`expf` (correctly rounded since glibc 2.41), so
  `scripts/compare-with-cpp.sh` compares them live, C++ and Rust on one host.

- `tests/inference_mlp.rs` checks the inference-only perceptron against
  tinymind (C++)'s untrainable network (`IsTrainable = false`) with the same weights,
  in both formats and two shapes, and `tests/inference_deep.rs` checks
  `InferenceNetwork` against tinymind (C++)'s untrainable `NeuralNetwork` with one
  to three hidden layers, in five configurations (both formats; tanh and ReLU
  hidden layers; sigmoid and linear outputs).

- `tests/wide_arithmetic_sweep.rs` checks what the networks and optimizers compute with:
  exact sums of up to 40 products, products of two and of three values, the momentum step,
  and the products and blends that the steps of Adam, RMSprop, weight decay and Q-learning
  are made of. It runs them over the whole
  range of 13 formats, against the C++ and against exact `i128` arithmetic.
- `tests/output_error_sweep.rs` trains the MLP, a network with two hidden
  layers and the Elman, GRU and LSTM networks on targets anywhere in the
  format, in Q8.8 (truncating, round-up and saturating) and Q16.16, against
  tinymind (C++)'s networks: the output errors and mean squared errors often do
  not fit the format. The squared-error head loss too.

- `tests/scheduled_sampling.rs` checks `ScheduledSampling` against
  tinymind (C++)'s on eight decay lengths (how often it picks the true value in
  each quarter of the window, the ratio, and that it draws no random number
  after the window), on the first 3,000 steps of four schedules up to the
  longest that `usize` holds, and while
  training an LSTM network on its own predictions, every weight hashed after
  every step.

- `tests/head_sweep.rs` checks the fine-tuning heads against tinymind (C++)'s
  `DenseHead` and `PrototypeHead`: twenty-one dense heads (Q16.16, Q8.8, `f64` and
  `f32`; both losses; logits far beyond the exp table; weights, inputs and
  targets anywhere in the format, also in Q31.1, Q1.15 and formats that round
  up or saturate)
  and sixteen prototype heads (both distances; formats that round up or
  saturate; inputs anywhere in the format, whose differences and distances do
  not fit it; count caps, loaded and forgotten classes, ties), hashing every parameter and
  output after every step, plus the softmax on its own, also with logits
  further apart than half the format's range.

## Recurrent networks and Q-learning

- `tests/lstm_sweep.rs` checks the LSTM network against tinymind (C++)'s
  `LstmNeuralNetwork` in nine configurations (Q16.16 and Q8.8; tanh or ReLU
  cells; sigmoid or linear outputs; gradient clipping; Adam; weight decay and
  a step-decay schedule), hashing the
  outputs and every weight after every step of sequences with state resets;
  `tests/float_mlp.rs` does the same for four `f32` and `f64` LSTM networks,
  four Elman and four GRU networks.

- `tests/rnn_sweep.rs` does the same for the Elman and GRU networks against
  tinymind (C++)'s `ElmanNeuralNetwork` and `GruNeuralNetwork` in ten
  configurations each (Q16.16 and Q8.8, each with truncating and round-up
  multiplies; tanh or ReLU hidden layers for Elman; sigmoid or linear
  outputs; symmetric and asymmetric gradient clipping; Adam; weight decay
  and a step-decay schedule), and `InferenceElman` against the C++'s
  inference-only Elman network and against `ElmanNetwork` with the same
  weights, in four configurations, one with sums that wrap.

- `tests/qlearn_sweep.rs` checks the Q-learner against tinymind (C++)'s
  `QLearner`, hashing the whole Q table after every update: the maze as the
  C++ example runs it (in unsigned Q16.16; the port's signed Q16.16 gives the
  same bits there) and 60 random environments in Q16.16 and Q8.8 with negative
  rewards, states with zero, one, two or more valid actions, and learning
  rates, discount factors and exploration rates the setters must reject. Rates
  and discounts of exactly 1 occur, and updates of states other than the
  learner's own, one of them invalid.

## Int8 layers

- `tests/conv_sweep.rs` checks the int8 convolution and pooling layers against
  tinymind (C++)'s over random tensors: 13 convolution shapes (per tensor and per
  channel), 7 depthwise, 5 pointwise (both), 5 pooling windows (max and average)
  and 4 global pools, with padding on every side, strides above the kernel size
  and requantizers on both the fused and the two-step path. This sweep and
  those of the general, int4, palettized and 16x8 layers end with biases near
  the ends of their type (with dense layers here), whose sums must be held at
  the end of the range.

- `tests/conv_general_sweep.rs` checks the general and transposed
  convolutions and the padded pools against tinymind (C++)'s
  `QConv2DGeneral`, `QConvTranspose2D` and padded `QMaxPool2D` / `QAvgPool2D`
  over random tensors: 9 general convolutions (dilated, grouped, depth
  multiplier, windows mostly in the padding), 7 transposed (strides above,
  equal to and below the kernel, output padding, outputs no tap reaches) and
  5 padded pool shapes. `tests/broadcast_sweep.rs` checks `QAddBroadcast`,
  `QMulBroadcast` (and their in-place forms) over scalar, per-channel and
  per-row operands, and concatenations of two to four inputs through
  `QConcatSlice` and `QConcatSliceRequantized`, against tinymind (C++)'s
  layers of the same names.

- `tests/pool_wide_sweep.rs` checks the int8 and int16 average pools against
  tinymind (C++)'s over windows at and past the size whose sum always fits
  32 bits (65,535 int16 or 16,711,935 int8 values): global, windowed and
  padded, on inputs at the type's limits, near them, random, and with a mean
  halfway between two integers.

- `tests/add_sweep.rs` checks the int8 elementwise addition and its
  calibration (`calibration::build_add`) against tinymind (C++)'s `QAdd` and
  `buildQAddParams`: 48 calibrated layers on all 65,536 input pairs, and 80
  layers with random integer parameters, some saturating. `tests/compose_sweep.rs`
  checks multiplication, concatenation and padding (`QMul`, `QConcat`, `QPad2D`)
  and their calibration against tinymind (C++)'s `QMul`, `QConcat2_2D`,
  `QPad2D`, `buildQMulRequantizer` and `buildRescaler`.

- `tests/elementwise_sweep.rs` checks the elementwise layers against
  tinymind (C++)'s: `QSub` with `buildQAddParams`'s parameters on every
  pair of int8 inputs and with random parameters, `QSubBroadcast` with the
  broadcast operand on either side, `QMinMaxBroadcast`, `QReduceMax` and
  `QArgMax` (ties too), `QPRelu` with one slope per channel, per element and
  for the whole tensor, and channel padding; the in-place forms against
  `forward`.

- `tests/layout_sweep.rs` checks the layout layers against
  tinymind (C++)'s: `QTranspose` in all 24 permutations of two 4-D shapes,
  `QResizeNearest2D` with random index tables, `QResizeBilinear2D` with
  each option set, upsampling and downsampling by integer and fractional
  factors (an output whose lower tap passes the input too), and
  `QBatchMatMul` with each operand transposed or broadcast and random zero
  points, requantizer and output range.

- `tests/softmax_tflite.rs` checks the int8 softmax against the TFLite Micro
  reference kernel's outputs (tinymind (C++)'s unit-test goldens and sweep hashes), and
  `tests/softmax_sweep.rs` against the tinymind (C++) softmax and its calibration
  over 504 calibrations and row lengths 1 to 511.

- `tests/recurrent_int8_sweep.rs` checks the int8 LSTM and GRU cells and their
  calibration (`calibration::build_lstm_params`, `build_gru_params`,
  `quantize_gate_biases`) against tinymind (C++)'s `QLSTMCell` (int8 and int16
  cell state), `QGRUCell`, `buildQLSTMParams` and `buildQGRUParams`: seven
  LSTM and six GRU shapes, each with calibrated and random integer parameters,
  hashing the state after every step of 32-step sequences, and 44 trials whose
  sums pass the ends of the `i32` range.

- `tests/sequence_sweep.rs` checks TensorFlow Lite's sequence layers against
  tinymind (C++)'s `QLSTMSequence` and `QSVDF`: LSTMs from 1 input and 1 unit
  to 16 by 16, with and without a cell clip, over whole sequences and step by
  step from a random state; SVDFs with int16 and int8 state and
  ranks 1 to 3, from `reset` and from a random state, the output and state
  hashed after every frame; and LSTMs with biases near the ends of the `i32`
  range and SVDFs with full-scale weights, whose sums pass those ends or whose
  outputs reach them.

- `tests/ssm_sweep.rs` checks the state-space layers against
  tinymind (C++)'s `QStateSpace1D` and `QSelectiveStateSpace1D`: 84 random layers,
  both forms with and without the skip, over 1 to 16 channels and 1 to 40
  timesteps, `forward` and `step` (which must agree), outputs and final
  state hashed; and `buildQSSMParams` and `buildQSelectiveGateParams` on 40
  random sets of coefficients and scales; and 36 layers whose state, output or
  gate passes the ends of the `i32` range. `tests/state_space_golden.rs`
  checks the `state_space_int8` example's three outputs against
  `tests/golden/state_space/`.

- `tests/bridge_sweep.rs` checks batch normalization and the bridges
  against tinymind (C++)'s `QBatchNorm2D`, `QBatchNorm1D` and `qbridge.hpp`:
  28 batch norms (seven shapes, four trials each; calibrated, random, narrow or inverted
  ranges, saturating rescales), `buildQBatchNormChannelParams` on 60 random
  channels and `foldBatchNorm` on six filter banks; for six Q formats (Q8.8,
  Q16.16, Q1.15, Q24.8, Q8.8 rounding up, saturating Q16.16) both integer
  bridges with built and random parameters over every int8 value and 2,000
  raw words, the float bridges, and the affine quantize and dequantize; the
  floats where adding 0.5 rounds wrongly, in Q16.16, Q24.8 and int8; and
  batch norms and Q-to-int8 bridges whose sums pass the ends of the `i32` range.
  `tests/mixed_precision_golden.rs` checks the
  `mixed_precision_mlp_int8_qformat` example's three outputs against
  `tests/golden/mixed_precision/`.

- `tests/transformer_sweep.rs` checks the transformer building blocks
  against tinymind (C++)'s: the inverse square root on its edges and 4,000
  random inputs; 136 random `QLayerNorm1D` layers over ten shapes (constant
  rows, rows at the int8 rails, rows with one outlier that saturate the
  gamma product, epsilons that clamp the denominator, single-value and
  inverted output ranges) and 32 with offsets near the ends of the `i32` range,
  whose sums must be held there; 26 embeddings with and without a requantizer;
  18 positional encodings from `buildQAddParams`; and the five builders,
  the sinusoidal table at six shapes hashed bit for bit.

- `tests/attention_sweep.rs` checks the self-attention layers against
  tinymind (C++)'s: linear, softmax, causal linear, causal softmax and
  multi-head attention at four to six shapes each, calibrated, without
  biases and with random parameters (inverted output ranges included);
  the softmax layers also on an all-zero exp table and random ones that
  both ends of the table reach. The causal layers run `forward` from a
  stale state or cache, then step token by token past the sequence (and
  past a full cache), and must agree with `forward`. Every output and
  scratch buffer is hashed, and `buildQSoftmaxExpLUT` and
  `qAttentionInvSqrt` are compared on 40 scales and 300 lengths. The same
  sweep runs both cross-attention layers at five and seven shapes, with
  one more decoder token queried after `forward`, and the causal linear
  layer over 40,000 tokens, past the end of its `i32` sum; the softmax form
  prefills a cache holding stale rows and queries a cache holding only
  part of the memory, none included. All seven layers run again with biases
  near the ends of the `i32` range.

- **One rounding.** The 20 sweeps whose results depend on how an `i32` is rescaled run again
  in `scripts/compare-with-cpp.sh` (group `single_rounding`), with
  `--cfg tinymind_single_rounding` here and `TINYMIND_SINGLE_ROUNDING=1` in tinymind (C++).
  The group fails if that option changes nothing in a sweep. The unit test
  `both_roundings_match_their_definitions` compares both kinds with their definitions in
  one build: every right shift, ties, both signs and the ends of `i32`.
  `tests/tflite_digits_golden.rs`, compiled with the flag, compares all 17,970 outputs of a
  trained model with those of a TensorFlow Lite Micro that rounds once.

## Int4, palettized and 16x8 layers, weight files

- `tests/int4_sweep.rs` checks the packed int4 layers against the
  `QDenseInt4`, `QConv2DInt4` and `QDepthwiseConv2DInt4` (dense layers
  with odd and even row lengths, convolutions on both sides of the unpack
  threshold, every second filter starting mid-byte, padding and strides),
  `packInt4`, `unpackInt4` and `quantizeInt4PerChannel` of tinymind (C++),
  and every layer
  against the int8 layer on the unpacked weights.

- `tests/palette_sweep.rs` checks the palettized layers against
  tinymind (C++)'s `QDensePalettized`, `QConv2DPalettized`,
  `QDepthwiseConv2DPalettized` and `packPaletteIndices`: every index width
  from 1 to 7 bits, one table per channel or one for the tensor, tables
  shorter than 2^bits, rows that start mid-byte, and both of the C++'s paths
  (the whole tensor decoded, or read one weight at a time above its
  1,024-weight limit).

- `tests/int16x8_sweep.rs` checks the 16x8 layers against tinymind (C++)'s
  int16 paths: the 64-bit requantizer on 20,000 accumulators and parameters
  inside and outside TFLite's contract, dense, convolution, depthwise
  (windows above and below 256 taps) and max-pooling layers, the int16
  addition (calibrated as TFLite's and with random parameters), the int16
  activation table over all 65,536 inputs on random and built sigmoid and
  tanh tables, the int16 softmax on rows of 1, 2, 10 and 300 values, and
  the int16 average pools and the `i32`-bias layers (`int16x8::acc32`), also
  where their sums pass the ends of the `i32` range.

- `tests/int16_micro_sweep.rs` checks TFLite Micro's int16 sigmoid and tanh
  (`int16x8::sigmoid_int16`, `tanh_int16`) against tinymind (C++)'s
  `qSigmoidInt16` and `qTanhInt16` over all 65,536 inputs at 82 parameter
  pairs (60 of them with any multiplier and shift, or for scales up to infinity)
  and on tinymind (C++)'s TFLite Micro golden, their parameters for 78
  input scales, their table's builder, and `QSoftmax::forward_micro` on that
  golden's rows and 120 random ones.

- `tests/weight_blob_sweep.rs` checks the weight-blob runtime against
  tinymind (C++)'s `qweightblob.hpp`: CRC-32 of random data, `checkWeightBlob`
  on 300 valid and damaged blobs (flipped bits, cut short, another layout,
  payload size, format version or header size, a changed payload byte) and
  the field decoders on random bytes.

## Audio and sensor features, anomaly scores

- `tests/fft_sweep.rs` checks the FFTs and the twiddle-table builder against
  tinymind (C++)'s `QFFT1D`, `QRFFT1D` and `buildQFFTTwiddles` for every power-of-two
  length from 2 to 1024: the tables, then nine signals (impulses, DC, tones, random samples,
  full-scale values that saturate) through the forward and inverse transforms,
  the round trip and the bin magnitudes, and the real FFT of each signal's real
  part, on the built tables and on random ones. It also checks every bin of the
  real FFT against an exact DFT for lengths 4 to 256.

- `tests/mel_sweep.rs` checks the log-mel spectrogram, the MFCCs and their
  table builders against tinymind (C++)'s `QLogMelSpectrogram`, `QMfcc`,
  `buildQHannWindow`, `buildQMelFilterbank` and `buildQDctMatrix` for frame
  lengths 4, 16, 64, 128, 256, 512 and 1024 and output formats Q0, Q8 and Q14: ten integer test signals
  (silence, a one-LSB impulse, noise of a few LSB, full-scale noise and rails,
  a sawtooth, a quiet square wave, DC, a pre-emphasis step) with pre-emphasis
  off and on, through the built tables and through random ones; and Hann windows
  of one to three samples and the filter tables at the largest FFT they can hold.

- `tests/microfrontend_sweep.rs` checks the micro_speech audio front end
  against tinymind (C++)'s `qmicrofrontend.hpp`: every step on random input
  (window, auto scale with the -32768 sample, the real FFT at 4 to 1024
  points on built and random twiddles, energy, filter banks with negative
  weights, both square roots at their edges, noise reduction with and
  without clamping, PCAN, log, the int8 mapping over every int16 input),
  and whole front ends of four sizes run over streams with resets.

- `tests/qfeatures_sweep.rs` checks the sensor features against tinymind (C++)'s
  `QTimeStats`, `QBandEnergies` and their band-table builders: every statistic of
  windows of 2 to 16,384 samples in Q0 to Q14 (silence, quiet and full-scale
  noise, the rails, single outliers, sparse impulses), the band energies and
  spectral summary of frames of 4 to 1,024 samples through built and random
  tables, and the edges built from frequencies and log-spaced.

- `tests/qanomaly_sweep.rs` checks the anomaly scores against tinymind (C++)'s
  `QKMeansAnomaly`, `QKMeansAnomalyTrainer`, `QDiagGaussianAnomaly`,
  `QGaussianAnomaly`, `QReconstructionError`, `buildQDiagGaussianAnomaly`,
  `buildQGaussianAnomaly` and `buildQReconstructionError`:
  scores on random tables (the full Gaussian's cap and saturation included),
  the tables built from random fits (and the fits the builder refuses), and the trainer's
  centroids, counts, feature weights, radii and scores after clustered sample
  streams with different step caps, with feature weighting on and off, and in
  the edge cases (calibrating before learning, fewer samples than clusters, a
  stream where every distance ties, 600 features), and reconstruction errors
  of 1 to 784 int8 and int16 values, of sums and counts on both sides of
  saturation, and the scale pairs the builder takes and refuses.

- `tests/features_bench.rs` runs tinymind (C++)'s on-board features benchmark
  (log-mel frame, MFCCs, k-means and both Gaussian scores, k-means learning)
  and its faults benchmark (log-mel frames with 32 and 8 bands,
  `QBandEnergies`, `QTimeStats`, the fault classifiers over 9 and 32 features)
  on the host: every table this crate's calibration builds, including a k-means model
  learned and calibrated as a device would, and every workload hash must equal
  those tinymind (C++)'s `gen_tables.cpp` writes; `bench/` runs the same
  workloads on the boards.

## After the model

- `tests/detection_sweep.rs` checks the detection post-processing against
  tinymind (C++)'s `qdetection.hpp` on its TensorFlow Lite Micro golden (11
  cases, 44 input sets, 1,287 detections: fast and regular forms, with and
  without a background class, ties, duplicate boxes, scores at the
  threshold, asymmetric scales) and four random cases, every output slot as
  float bits; and `boxes_always_valid` on anchors and scales that are zero,
  negative, very large, very small, infinite or NaN.

- `tests/fomo_sweep.rs` checks the FOMO decoder against tinymind (C++)'s
  `QFomoDecoder` on grids from 1 x 1 to 64 x 48 with 2 to 6 classes, score
  maps drawn uniformly, as blobs on a background, from a few values (so
  classes and groups tie) and without any weight (the unweighted centroid),
  over thresholds, minimum group sizes and both connectivities, and
  `fomo_to_pixels`.

- `tests/uncertainty_sweep.rs` checks the uncertainty scores and gates
  against tinymind (C++)'s `quncertainty.hpp`: margin and probability scores
  of int8 and int16 outputs, score histograms of five sizes and count types
  (saturating counts), streaming quantiles and abstention gates on random
  streams, log2, sigmoid and entropy, both divergences over int8 and int16
  vectors, and temporal trackers of five shapes (with and without features,
  with and without a caller's confidence, with resets) with random
  combiners.

## On-device training and adaptation

- `tests/qtrain_sweep.rs` checks on-device training against tinymind (C++)'s
  `qtrain.hpp`: four masked steps of every backward pass and update (dense,
  pointwise, padded and strided convolutions and depthwise convolutions, max
  and average pools, sparse channel lists, saturating steps) in `f64`, `f32`,
  Q16.16 and Q12.20 with rounded products, every value as bits; the same in
  Q8.8 too on values of any size, where sums and steps reach the ends of the
  format, on pools whose windows overlap, and on sums that leave the format
  and come back; bias steps in `f32` and `f64` where adding 0.5 rounds wrongly,
  infinity and NaN included; and the
  rounded multiply and `mul_int` on edge and random words in six formats.

- `tests/tta_sweep.rs` checks test-time adaptation against tinymind (C++)'s
  `QTTACalibrator` and `QTTAAdapter`: the three layers it takes (padded,
  strided, pixel steps 1 to 3, without biases), calibration on clean frames
  and adaptation over frames with a gain and an offset (statistics, scales,
  adapted requantizers and biases, and the adapted layer's output every
  frame), and every branch of the channel update (dead channels, both scale
  clamps, renormalized multipliers, shifts past their range, saturated
  biases, statistics far from the running mean); all three layers with
  biases near the ends of the `i32` range; and frames with means, variances and
  targets of every size, up to sums of squares past 2^64. Without the C++: that
  an offset added to a channel does not change its variance.

- `tests/tta_bench.rs` runs tinymind (C++)'s on-board test-time adaptation
  benchmark on the host: calibrating the adaptive digits model on
  `gen_tables.cpp`'s 8 test digits gives its targets, and adapting to a
  drifted copy of them gives its output hash; `bench/` runs it on the boards.

## Extreme parameters

- `tests/parameter_limits.rs` runs the int8 and 16x8 layers on biases, offsets
  and zero points at the ends of their types, against exact sums in 64 bits:
  an output saturates on the right side, where a wrapped sum would flip it.

- `tests/host_values_sweep.rs` checks the host-side builders and the float
  bridges against tinymind (C++)'s on real values that the integer they are
  converted to cannot hold: large values, infinities, NaNs, scales of 0 and
  zero points anywhere in the `i32` range. Each result is the nearest value
  the integer holds. Both libraries refuse a scale that cannot be
  used, and the programs count such cases. The range functions here also refuse an infinite
  bound on the wrong side of zero, which tinymind (C++) takes as zero. It also checks which fits the two Gaussian anomaly builders
  refuse, with such values in every place of a fit.

- `tests/stated_limits_sweep.rs` checks the layers against tinymind (C++)'s on
  what they once asked their callers to avoid: token ids outside an
  embedding's vocabulary, int8 additions and subtractions
  with any shift and multiplier, int16 additions with any left shift and
  multiplier, the int8 softmax with any multiplier, shift, radius and input
  scale, the int16 softmax with any multiplier and shift, requantizers with
  any shift and multiplier, output zero points and bounds that `i8` cannot
  hold, in the requantizer builders, `quantize` and the bridges, frequency
  bands past a spectrum's last bin, band tables that do not exist, and MFCCs of
  the most bands.

## Importers and tools

`scripts/compare-with-cpp.sh` runs these.

- The PyTorch importer (`tools/import_pytorch`): `scripts/compare/pytorch.sh`
  sends the example models (two dense, three convolutional) through this importer
  and tinymind (C++)'s and compares the outputs byte for byte. `test_parity.py`
  compares the calibration and the quantized weights on more models, and checks that a
  ReLU after a pool or another layer without weights is kept. tinymind (C++)'s
  importer takes no LSTM, so for the two LSTM models the C++ program builds every
  integer parameter itself, with its own calibration functions.

- The ONNX importer (`tools/import_onnx`): `scripts/compare-with-cpp.sh` runs
  its five example models (two residual networks with max, average and global
  average pooling, a depthwise convolution and an addition) through
  tinymind (C++)'s own ONNX importer and C++ layers and compares the outputs
  byte for byte, and checks that the parser is tinymind (C++)'s unchanged;
  four of them also run with int4 weights or int16 activations and must give
  what tinymind (C++)'s own code generator gives with the same options; `test_onnx.py` checks the modules against ONNX
  Runtime (within one step; softmax probabilities within 2/256) and the
  importer's refusals.

- **Random models** (`tools/import_tflite/test_random_models.py`). It builds 600 random TFLite and ONNX graphs from a fixed seed and imports each with this crate's importer and with tinymind (C++)'s, with one of six sets of options. Both modules must give the same output of every layer and need the same arena, `forward_layer` and the form without an arena must agree with `forward`, and `Input` and `Output` must have the model file's dimensions. A model that only one of the two importers takes is an error, apart from two known kinds.

  Both importers read a model with much the same code, so about 435 of the models also run in the formats' own reference programs: TensorFlow Lite's reference kernels and ONNX's reference evaluator. The outputs must be equal, with two exceptions. TensorFlow Lite rounds a dense layer and a leaky ReLU once, and this crate twice by default, so a model with one of those may be up to 4 steps away. And some models have a value at a tie or one amplified by a later layer; the script lists them with the reason. The ONNX models are compared in a build that [rounds once](../docs/import.md#which-tflite-micro-build), as ONNX does.

- **Random streaming, trainable and adaptive modules** (`tools/import_tflite/test_random_forms.py`). It imports 300 random TFLite models with both importers in one of these three forms. A streaming module steps through three windows, a trainable one runs four training steps, and an adaptive one calibrates and then follows inputs that drift. Every output, and after each training step every delta and trained value, must equal the C++ module's.

- **Random PyTorch models** (`tools/import_pytorch/test_random_torch.py`, needs PyTorch). Each random module must be refused, or compute in `float` what PyTorch computes, and its int8 module must stay near that. It is not part of `compare-with-cpp.sh`, because PyTorch is a large download.

  The workflow `.github/workflows/random-models.yml` runs the three random tests each night, every time on other models. The PyTorch one also runs on a pull request that changes that importer.

- **TFLite importer** (`tools/import_tflite/test_import_tflite.py`). It builds small int8 models and imports each with this importer and with tinymind (C++)'s, whose `model.hpp` it builds.

  *The models use* every operator and fused activation the importer takes: stride 2, SAME and VALID padding, per-channel and per-tensor weights, MEAN with and without kept dimensions, a softmax with beta 0.5, float inputs and outputs. Also:

  - two models streaming over time, four 16x8 models, a GELU model, and an ELU model (with the ELU table at 161 grids against TFLite Micro's);
  - two SSD detectors ending in TFLite's detection post-processing, compared detection for detection;
  - later operators: two Keras LSTM models, five SVDF models run as one stream from `reset`, and elementwise, constant-operand, resize, layout and overlap models;
  - four models compressed by TFLite Micro's tool, whose palettized weights must take the bytes of TFLite Micro's compressed tensors;
  - a FOMO model, whose decoder must give the detections of tinymind (C++)'s Python mirror of it at five settings;
  - four models with `uncertainty=`, whose `model_uncertainty` must be the score tinymind (C++)'s importer writes and give each score's definition on every output;
  - three autoencoders with `reconstruction=`, whose `model_reconstruction_error` must equal the C++ module's, its Python mirror's and, to the rounding, the error computed in float.

  *These must hold:*

  - Every output byte is equal, and every layer's output too (through the hooks).
  - `forward_layer` gives `forward`'s output. `step` gives tinymind (C++)'s `step` outputs frame by frame and `forward`'s over each window.
  - With the `tflite-micro` package installed (Python 3.12, a build that rounds twice), the outputs equal TFLite Micro's. With `--single-rounding`, they equal those of a build that rounds once.
  - Every arena module's `ARENA_BYTES` equals tinymind (C++)'s `kModelArenaSize`. Four models are also imported with `--overlap-all` at band heights 1 and 2.
  - Seven models whose first layers can stream are imported with `--row-stream` at every stage length and at the planner's pick, and give tinymind (C++)'s outputs, hook traces and arena with the same option. Nine bad `row_stream=` options are refused with tinymind (C++)'s message.

  *Planted defects that fail it:* a clamp dropped from a per-channel requantizer, an average pool or an addition, MEAN's zero point added, the softmax's beta ignored, a history slid one value short, the state reset to 0, a hook given the wrong layer's output, `forward_layer` skipping a layer.

  *Whole models:* `mlperf.py --importer` runs the MLPerf Tiny DS-CNN and ResNet-8 through it against tinymind (C++)'s hashes. `mlperf.py sww` imports the MLPerf Tiny streaming wake word model both ways, `forward` over 8 windows and `step` frame by frame, and both must give tinymind (C++)'s hash (`0x9D79D229`). `mlperf.py person` imports TFLite Micro's person detection model under the default, `overlap="all"` and row-streamed arena plans, and each must give tinymind (C++)'s hash (`0x9602DBF1`).

  The script also checks that the flatbuffer reader and the parser are tinymind (C++)'s, unchanged.

- The TFLite translator (`tools/import_tflite/tflite_translator.py`, run by
  `scripts/compare-with-cpp.sh`): `mlperf.py kws` and `mlperf.py ic` translate
  the MLPerf Tiny DS-CNN and ResNet-8 and compare the output hash over 8 seeded
  inputs with tinymind (C++)'s (which TFLite's reference kernels also give);
  `test_translator.py` checks its softmax and ADD parameters against
  tinymind (C++)'s on 504 and 48 calibrations; `test_ops.py` checks PAD, MUL and
  CONCATENATION on generated models against TFLite's reference kernels (LiteRT).

- `tools/import_tflite/test_import_frontend.py` (run by
  `scripts/compare-with-cpp.sh`) builds five TFLite Micro audio
  preprocessor models (FFT sizes 64 to 1024, int8 and int16 outputs, the
  noise estimate clamped or not, channels reading the zeroed bins outside
  the energy range) and takes the micro_speech example's, imports each with this importer and with
  tinymind (C++)'s, runs both front ends over a stream with resets, and
  requires every feature to be equal and, with the `tflite-micro` package
  installed (Python 3.12), equal to TFLite Micro's; it also checks the
  importer's refusals and the FFT tables against
  `build_signal_rfft_twiddles`. The compare script checks that its parser
  is tinymind (C++)'s, unchanged.

- `tools/features/test_features.py` (run by `scripts/compare-with-cpp.sh`) is
  tinymind (C++)'s test of its feature mirror with `QTimeStats`,
  `QBandEnergies` and the table builders in place of the C++ header: every
  feature and table must be equal, bit for bit, over noise, tones, impulses,
  offsets, the int16 rails and constant windows, and the emitted module must
  compile and give the mirror's features. The script also checks that the
  mirror is tinymind (C++)'s, unchanged.

- `tools/uncertainty/test_uncertainty.py` (run by
  `scripts/compare-with-cpp.sh`) is tinymind (C++)'s test of its combiner
  fitter with `QTemporalUncertainty` in place of the C++ header: the
  fitter's integer mirror must give the Rust tracker's features, predicted
  class, logit and score on every frame of random int8 and int16 streams
  (with and without features, with resets), the emitted module must compile
  and give the same scores, and the fitted combiner must beat confidence
  alone. The script also checks that the mirror and the fit are
  tinymind (C++)'s, unchanged, and that `example_digits.py` refits the digits
  example's combiner from the Rust frames to tinymind (C++)'s weights.

- `tools/test_rounding.py` (run by `scripts/compare-with-cpp.sh`) holds the
  rounding helpers of the importers and the feature mirror to the C library's
  `lround`, at whole numbers and halves around every power of two up to 2^53 and
  the values next to them.

## Fuzzing corpora

- `tests/fuzz_replay.rs` replays tinymind (C++)'s libFuzzer corpora for the
  FFTs, the int8 LSTM cell, the GRU cell, layer normalization, softmax
  attention and multi-head attention (2,080 inputs that coverage-guided
  fuzzing kept for reaching new code) through the Rust layers. Each input
  must give the same digest of every output as tinymind (C++)'s own harness,
  replayed by `compare-with-cpp.sh`; the goldens in `tests/golden/fuzz/` hold
  the inputs and the C++ digests.

## Differential fuzzing

`scripts/fuzz-diff.sh` builds one libFuzzer binary from a C++ harness and the same Rust decoders. Coverage from both sides steers the search. An input fails the run if

- the two digests differ,
- the C++ trips AddressSanitizer or UndefinedBehaviorSanitizer,
- the Rust panics (overflow checks are on), or
- it runs longer than 25 seconds.

It found two planted defects within seconds that the corpus replay (`fuzz_replay`) passes.

**tinymind (C++)'s own harnesses:** the LSTM cell, the GRU cell, the FFT, layer normalization, softmax attention and multi-head attention.

**Harnesses written here** (`ci/fuzz-diff/harness/`). Their Rust half also runs each input alone, outside the C++ contract, where it must still return a value and never panic:

| Harness | What it covers |
|---|---|
| `weight_blob` | The weight-blob reader. Firmware reads a blob from flash or an over-the-air update, so it is the input an attacker controls most directly. In the Rust alone: past the end of the payload, at offsets up to `usize::MAX`, on blobs cut short |
| `layers` | The int8 convolution, depthwise, pointwise, grouped and dilated, transposed, pooling and dense layers in 86 shapes that reach every kernel path, with fuzzed requantizers, weights, inputs and biases (any `i32`, so sums past the range too). In the Rust alone: any multiplier and shift |
| `frontends` | The micro front end (windowing, FFT, filter bank, noise reduction, PCAN, log) and the log-mel spectrogram with its MFCCs |
| `postprocess` | SSD box decoding with non-maximum suppression, the FOMO decoder, the uncertainty scores, gates and temporal tracker |
| `train` | The int8 backward passes and SGD updates in `f32`, `f64` and fixed point, the delta masks, test-time adaptation, the anomaly scores and the k-means trainer |
| `ops` | Addition, subtraction and multiplication (broadcast and in place), PReLU, minimum and maximum, reductions, padding, concatenation, slicing, transposition, resizing, batched products, the int4 and palettized layers |
| `int16x8` | The 16x8 layers with the int8 softmax, the sequence LSTM and the SVDF |
| `heads` | The fine-tuning heads, the learning-rate schedule, early stopping, scheduled sampling, weight decay inside a training network, and the decision trees and boosted ensembles, on malformed node tables too |

The passes outside the contract use, for example, tables cut short, any shift, and zero points at the `i32` rails. Such a zero point made `QDetectionPostProcess::dequantize_score` panic (fixed).

Left to the sweeps: the sensor features, the state-space layers, batch normalization, the Q-format bridges, the embedding and positional encoding, causal and cross-attention, the recurrent networks and Q-learning.

A scheduled job runs all of them on every core of the runner for 30 minutes each night (three hours on Sundays). It then replays every input it has found through 32-bit builds of both sides, since firmware has a 32-bit `usize` and a length that overflows only there would pass on the 64-bit host; the second replay also takes the code shapes a Cortex-M0+ runs. On a pull request that changes the library or the fuzzer it runs for a minute, without blocking the merge.

The crate, `ci/fuzz-diff`, uses `unsafe` for the FFI only and is never published.

## Proofs with Kani

`src/kani_proofs/` holds properties that Kani checks for every input, not a sample. `scripts/kani.sh` runs them.

**These never panic:**

- the requantizer; the int8 dense layers, convolutions (general and transposed too), pooling (padded too), addition, subtraction and multiplication (broadcast and in place too), padding, concatenation (in slices too), PReLU, resizing and batched products
- the activation tables, the softmax, the int4, palettized and 16x8 layers (the 16x8 requantizer's 32-bit form included)
- the int8 LSTM and GRU cells, the sequence LSTM, the SVDF and the state-space layers
- layer normalization, the embedding and positional encoding, the attention layers, batch normalization, and the bridges to and from the Q formats
- both FFTs (for any samples and twiddle tables), the log-mel spectrogram, the band energies, the time-domain statistics of small samples, and the steps of the micro_speech front end
- the anomaly scores and the k-means trainer, the FOMO decoder, the uncertainty scores and gates, and the test-time adapter
- the training passes of every int8 layer and pool; small Q8.8 fine-tuning heads
- the trees, the Q-learner, the deep Q-network, and the LSTM, Elman and GRU networks
- the learning-rate schedule, early stopping and scheduled sampling
- the weight-blob checks and field decoders, on any bytes

**Arithmetic:**

- The `QValue` operations match their definitions (division: that it never panics). `QValueRoundUp`'s multiply rounds half up, and `mul_int` wraps the exact product.
- `Saturating` clamps the exact (or exactly rounded) result of addition, subtraction, every multiply and, on `i16` storage, division by a whole number (its other divisions: that they never panic).
- The int8 requantizer's fast path and the addition's one-rounding form of its inputs equal gemmlowp's two-step rounding.
- A training step rounds the exact product of its raw words half away from zero.
- In Q8.8 the mean squared error and `target - output` are exact or the nearest end of the format.
- The sums of the dense and convolution layers and of `acc32` are exact or the nearest end of the `i32` range.
- `bridge::float_to_qvalue` rounds every `f32` to the nearest integer, ties away from zero, and saturates (for Q31.1). The integer bridges' int8 output stays in range, and their Q-format clamp saturates.

**Layers and signals:**

- tanh and sigmoid stay within their tables' range. The softmax's exp stays in [0, 1] and is 0 at or below -6, and its probabilities of any two Q8.8 logits stay in [0, 1].
- Pooling's divide rounds half away from zero, and so does the 64-bit average of a large pool (on a small map).
- The FFT's Q1.15 multiply floors, and its magnitudes saturate only where they must. Its saturation skip, on cores without a saturating instruction, changes no output.
- A slice copies its window, a transpose moves every element to its place, the reductions and MAXIMUM / MINIMUM pick the right values, and bilinear resizing keeps a constant map constant.
- An SVDF's output saturates for every rescaled sum.

**Training, adaptation and scores:**

- The fine-tuning heads keep every class count within its cap.
- Scheduled sampling starts with the true value unless it has no steps. Weight decay with lambda 0 changes no weight.
- The test-time calibrator's division (32-bit dividends, 16-bit divisors) rounds half away from zero, and its variances never overflow and are never negative (for 3 pixels and for powers of two). The adapter's rounding shift is exact, its scales stay in range and its requantizers are normalized.
- The full-covariance Gaussian score caps each squared row and rounds as specified. An int8 reconstruction error's squares are exact, and its score saturates where specified. The k-means trainer's sums stay within their integers.
- The uncertainty scores follow their definitions. `fomo_to_pixels` is exact or `u32::MAX`.
- A packed tree that passes its validity check always ends at one of its leaves. The weight blobs' CRC-32 equals the bitwise one.

## On Cortex-M

**No reachable panics.** `ci/panic-never` is a Cortex-M firmware image whose panic handler is an undefined symbol, so CI fails to link it if any panic path survives optimisation (Cortex-M0+ and Cortex-M4F, three optimisation levels). It calls

- every public function that runs on a device, the training passes of `int8::train` included (`scripts/panic-never-coverage.py` lets the linker name the functions that the image reaches, and fails if one is missing);
- every generated inference example model's `forward`, the streaming model's `reset` and `step`, the hooks and `forward_layer`, a weight-blob module's `bind_weights`, and an adaptive model's `calibrate` and `forward_adapted`.

**In QEMU.** `scripts/qemu-bench.sh` runs the checks in `bench/` on a Cortex-M4 and a Cortex-M0 (the boards' instruction sets), at three optimisation levels, on every pull request. The boards themselves are still needed for timings.

- Every workload's output hash must match, as on the boards: the int8 MLP and CNNs, the MLPerf models, xor training, the anomaly demo, the FFT, the fine-tuning heads, the trees, the log-mel and anomaly-score features benchmark, the sensor-feature and fault-classifier benchmark, the digit autoencoder from TFLite with its reconstruction error, the heartbeat classifier from TFLite, the digits CNN from ONNX in int8, int4, palettized and 16x8, and bound from its weight blob, the MobileNetV3 and person detection (three arena plans, Cortex-M4) from TFLite, detection post-processing, the digits CNN's on-device training in `f32` and Q12.20 and its test-time adaptation (`tta`, with `tta-small` on the Cortex-M0).
- These sweeps must give tinymind (C++)'s goldens byte for byte: convolution and pooling, general and transposed convolution, padded pools, addition, composition, broadcasts, concatenation slices, softmax, FFT, 16x8, int4, palette, anomaly scores, sensor features, log-mel, the LSTM, Elman and GRU networks, decision trees, Q-learning, and the int8 LSTM/GRU sweep's direct-parameter trials. Calibration needs `std`, so the C++'s calibrated parameters and twiddle tables come from the goldens there, and built tables stay on the host.
- The qformat oracle's default sample runs too: 551,313 checks, saturating arithmetic included.
