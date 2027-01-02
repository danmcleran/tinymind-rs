# Changelog

All notable changes to the `tinymind` crate. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version bump may
break the API).

## [Unreleased]

### Added

- The `tflite_ecg_int8` example, a port of tinymind (C++)'s: a network with 720
  bytes of weights, imported from TFLite, sorts heartbeats into three classes.
  Every output equals TFLite Micro's. The heartbeats are extracts of the MIT-BIH
  Arrhythmia Database (ODC Attribution License; see `NOTICE`).

### Changed

- **Breaking for a module that you regenerate**: the fields of `Trainable`, `AdaptationTargets`,
  `Calibration` and `Adaptation` have the layer's name from the model file, as in
  tinymind (C++): `pw_conv_weights` for the layer `pw_Conv`, not `pw4_weights`. They used to
  have a name of this importer's own, which the options `trainable=` and `adapt=` did not take.
- The PyTorch importer takes `Dropout`, `Identity`, a `Sequential` inside a `Sequential` and a
  `ReLU` after any layer. It refuses a module with a `forward` of its own.
- A module from the TFLite or ONNX importer now gives `Input` and `Output` the dimensions
  that the model file has, also when the model starts or ends with a layer that sees its map
  in another shape (a slice, a transpose, a padding along the channels, a maximum over an
  axis). Those modules used to have that other shape. Nothing changes for a module that you
  have already.
- The importers' commands name their options as you type them (`--no-overlap`, not
  `overlap=False`). If an importer fails on a model instead of refusing it, the command says
  that this is a mistake in the importer and asks you to report it.
- The importers take a model that starts with any supported layer. They used to refuse one
  that starts with, for example, an activation or an addition.
- The TFLite importer takes more models: a dense layer on every step of a sequence, the mean
  over a sequence (Keras' `GlobalAveragePooling1D`), `TILE` along one axis (`UpSampling1D` and
  `UpSampling2D`), `RELU6`, a `RELU` with an output grid of its own, a maximum pool with an
  activation that clamps, and a constant as the first operand of `SUB`, `MAXIMUM` and
  `MINIMUM`. The ONNX importer takes `ReduceMean` over the height and width.

- **Different results**, as in tinymind (C++): in a Q format, the networks (perceptrons, LSTM,
  GRU and Elman, for inference too) and `DenseHead` add up each weighted sum exactly and round
  it once, to nearest. They used to round every product down before adding it, so that a sum of
  100 products was about 50 LSBs too low. `f32` and `f64` networks compute as before. What
  changes:
  - A sum, delta, gradient or weight that does not fit the format is held at its end. In
    `QValue` it used to wrap to the other sign. With plain SGD a network now gives the same
    results in `QValue` and in `Saturating`. `Adam` and `RmsProp` still add their step to the
    weight with `+`.
  - A network that you trained before computes slightly different outputs with the same weights,
    closer to those of the same network in `f64`.
  - The hidden trait `ExactSum` and the hidden type `WideSum` hold such a sum.
  - Training costs more cycles on a microcontroller. A step of the XOR network takes 13% more on a
    Cortex-M4F in Q16.16 and 53% more in Q8.8, one of the anomaly example 25% more.
  - In the examples: `har_activity` uses a learning rate of 0.15 and classifies all 200 test
    windows correctly (76.5% before), and `air_quality` stops after 26 epochs instead of 28.
- **Different results**, as in tinymind (C++): in a Q format, `Adam`, `RmsProp`, `WeightDecay`
  and `QLearner` form each step at full width, round it to nearest once and limit it to the
  format. They used to multiply with `*`, which rounds every product down. `f32` and `f64`
  networks train as before. What changes:
  - `Adam`: a first moment of a few negative LSBs never reached 0, so that one negative gradient
    kept pushing its weight down on every later step.
  - `RmsProp`: gradients that cancel each other moved a weight down. It now learns in Q8.8 too, at
    learning rates of about 0.03 and more. `Adam` does at about 0.25.
  - `WeightDecay`: `learning rate * lambda` was rounded first, to 0 at ordinary settings in Q16.16,
    and then no weight shrank.
  - `QLearner`: values settled below their targets, further below at a smaller learning rate. In
    the maze example the largest error falls from 0.0007 to 0.0002.

### Fixed

- **The PyTorch importer left a layer out or changed it without a message. If you imported a
  model with one of these, import it again:**
  - a `ReLU` after anything but a `Linear`, a `Conv2d` or the `BatchNorm2d` after one, for
    example after a `MaxPool2d` or a `Flatten`, was left out (versions 0.2.0 to 0.10.0);
  - the `divisor_override` of an `AvgPool2d` and the `return_indices` of a `MaxPool2d` were
    ignored. They are refused now;
  - an LSTM bias too large for an `i32` wrapped and changed its sign. It is refused now.
- **The ONNX and TFLite importers wrote modules with wrong results for some models. Both are
  fixed as in tinymind (C++). If you imported one of these up to version 0.10.0, import it
  again:**
  - ONNX, a flattened feature map with an addition, a subtraction, a multiplication, a maximum
    or a minimum by a constant that has one value for each of the map's, or with such a `PRelu`
    slope: the constant was in another order than the map. Three cases whose order no module can
    hold are refused: a flattened map as the model's output, an operation on a flattened map and
    a dense layer's output, and a `Reshape` to rows;
  - TFLite, a size that is known only when the model runs, as in a Keras model whose batch is
    left open and that reshapes a sequence: the file has a 1 in its place, and the module
    computed with it. Such a model is refused, with the way to fix it;
  - with `--row-stream`, a `RESHAPE` between two of the first convolutions or pools (0.4.2 to
    0.10.0).
- **The tree importer gave a wrong model or a wrong description of its output. If you
  exported a model with one of these, export it again or read the new note:**
  - after early stopping, a module from XGBoost's scikit-learn classes had the trees after
    the best round too, which `predict()` does not use;
  - for a regressor whose objective applies a function to the sum of the trees (XGBoost's
    `count:poisson`, `reg:gamma`, `reg:tweedie` and `reg:logistic`, LightGBM's `poisson` and
    `reg_sqrt`, and others) the module called the sum "the prediction". It now says how to get
    the prediction from the sum. An unknown function is refused.
- The tree importer takes XGBoost models with several trees per round and class
  (`num_parallel_tree`, `XGBRFClassifier`). It refuses categorical splits, `dart` and LightGBM's
  `zero_as_missing` with a message that says so, and XGBoost's `binary:logitraw`, whose `predict()` does not give a
  class.
- The tree importer failed on an XGBoost `Booster` trained on named columns.
- The importers refuse `fomo=True` and other numeric options given as `True`, and a 16x8 module
  no longer has an import that it does not use.
- The compiler's message for `Tanh` or `Sigmoid` on `f32` or `f64` without the `std` or `libm`
  feature names the features.
- A streaming module did not compile when a later layer adds the input again, and a model that
  starts with a squeeze-and-excitation block gave a module that did not compile.
- The module of a model that ends in a `MEAN` without kept dimensions gives `[i8; C]`, as the
  model file says, and not `[[[i8; C]; 1]; 1]`.
- The importers failed with an `AssertionError` on a model in which a later layer adds,
  multiplies or subtracts the model's input again (a residual connection around the first
  layers).
- A module did not compile, or the importer refused the model, when the first layer was a
  slice of a map and when a slice had to write over its own input.
- With `--weights-blob`, a model without any weights gave a module that did not compile.
- The module of a model of one layer gave warnings about an unused `arena`.
- A TFLite model with a dilated depthwise convolution that has a depth multiplier, over an
  input of one channel, gave a module that did not compile.
- The ONNX importer took an input size that the model leaves open as 1, and wrote a module for
  that size. It refuses such a model now and asks for fixed sizes. The batch may stay open.

## [0.10.0] - 2026-12-31

Entries marked **Breaking** need a change in code that uses the item. The fields
of the layers stay as they are, and so do their methods but for `QEmbedding::forward`. So a
module that an importer wrote works as before, with two exceptions. Import these models again: a 16x8 model with a `LOGISTIC` or a `TANH`, and any
model imported with `--uncertainty` (`uncertainty=True`).

### Added

- `int8::Quantization` holds a tensor's scale and its zero point, which used to be two
  arguments or a pair.
- `int8::Multiplier` and `int16x8::InputRescale` name the two numbers of a rescaling. They
  are two types because `sigmoid_int16` and `tanh_int16` multiply by an integer, and
  everything else by a fraction with 31 bits.
- `int8::uncertainty::Prediction` holds the class that an output names and its uncertainty.
- `int8::calibration::DiagGaussianParams` and `GaussianParams` have a method `model()`,
  which returns the detector.
- `SettingError`, which `qlearn` had, is at the crate root too, and names the setting that a
  network, an optimizer or a gate refuses.
- `int8::UnknownToken` names a token that is not in the vocabulary and its position.

### Changed

- **Breaking:** the functions of `int8::calibration`, `int16x8::calibration` and
  `int8::bridge` that took a scale and its zero point take a `Quantization`, so the two
  scales of a call, or a zero point and a limit, can no longer change places unnoticed.
  Those that took `qmin` and `qmax` take one range. Results are the same. The table builders
  of `int16x8::calibration` (`build_lut`, `build_sigmoid_lut` and `build_tanh_lut`) stay as
  they were, since their scales are `f64`. The `build_tanh_lut` below is that of `int8`.

  | In 0.9 | Now |
  |---|---|
  | `build_requantizer(a, w, scale, zp, -128, 127)` | `build_requantizer(a, w, Quantization::new(scale, zp), -128..=127)` |
  | `quantize(x, scale, zp, -128, 127)` | `quantize(x, grid, -128..=127)` |
  | `build_tanh_lut(in_scale, in_zp, out_scale, out_zp)` | `build_tanh_lut(input, output)` |
  | `build_dense(&w, &b, (scale, zp), hidden, hidden.1, 127)` | `build_dense(&w, &b, input, hidden, hidden.zero_point..=127)` |

- **Breaking:** `affine_params_asymmetric` and `affine_params_symmetric` return a
  `Quantization`: use its fields `scale` and `zero_point` where the code used `.0` and `.1`.
- **Breaking:** `build_requantizer` and `build_add` of `int16x8::calibration` take zero
  points and limits as `i32`, like those of `int8`. One that `i16` cannot hold becomes the
  nearest one it can.
- **Breaking:** `build_reconstruction_error` no longer learns from its arguments whether the
  tensors are `i8` or `i16`: write `build_reconstruction_error::<i8>(input, output)`. It
  refuses a zero point that the type cannot hold.
- **Breaking:** `quantize_multiplier` and `build_layer_norm_output_params` return a
  `Multiplier` instead of a pair: `let Multiplier { multiplier, shift } = ...`.
- **Breaking:** `multiply_by_quantized_multiplier(x, multiplier, shift)` is now
  `Multiplier { multiplier, shift }.apply(x)`.
- **Breaking:** `sigmoid_int16` and `tanh_int16` take an `InputRescale` instead of two
  numbers, and `build_sigmoid_int16_params` and `build_tanh_int16_params` return one.
- **Breaking:** the functions that returned two, three or four arrays without names return
  a struct with a field for each:

  | Function | Returns | Fields |
  |---|---|---|
  | `build_fft_twiddles` | `FftTwiddles` | `cos`, `sin` |
  | `build_signal_rfft_twiddles` | `SignalRfftTwiddles` | `twiddles`, `super_twiddles` |
  | `int8::bands_from_edges` | `int8::BandTable` | `start`, `length` |
  | `build_diag_gaussian_anomaly` | `DiagGaussianParams` | `means`, `precision`, `bias` |
  | `build_gaussian_anomaly` | `GaussianParams` | `whitening`, `offset`, `shift`, `bias` |
  | `quantize_int4_per_channel` | `Int4Weights` | `codes`, `scales` |
  | `build_selective_gate_params` | `SelectiveGateParams` | `gate`, `bias` |
  | `int16x8`'s `build_softmax_luts`, `build_softmax_micro_luts` | `SoftmaxLuts` | `exp`, `reciprocal` |

- **Breaking:** `margin_uncertainty`, `max_prob_uncertainty` and `QTemporalUncertainty`'s
  `observe` and `update` return a `Prediction` instead of a pair: use its fields
  `uncertainty` and `class` where the code used `.0` and `.1`. The importers' `model_uncertainty`
  returns one too.
- **Breaking:** settings that cannot work are refused instead of training to nonsense. What
  was accepted and made sense gives the same results. Each of these returns a `Result` with a
  `SettingError`, and a setter that refuses changes nothing:

  | Function | Refuses |
  |---|---|
  | `set_learning_rate` of a network | A rate that is negative, infinite or a NaN |
  | `set_momentum_rate`, `set_acceleration_rate` | A rate outside `0..=1` |
  | `set_gradient_clip` | A range that starts above its end, or has a NaN for an end |
  | `Adam::new`, `AdamFloat::new`, `RmsProp::new`, `RmsPropFloat::new` | A decay that is not at least 0 and below 1, an epsilon that is not finite and above 0. `AdamFloat` and `RmsPropFloat` also refuse one that `f32` rounds to 0 or to infinity, such as 1e-50 |
  | `WeightDecay::new`, `StepDecay::new` | A lambda or a factor outside `0..=1` |

  With constants, add `.unwrap()` or `?`. These constructors are no longer `const fn`.
- **Breaking:** the hyperparameters of the optimizers, `WeightDecay` and `StepDecay` are read
  with methods of the same names, for example `adam.beta1()`, so that none can be changed to
  one that `new` refuses.
- **Breaking:** `QStreamingQuantile::new` and `QAbstentionGate::new` return a `Result` with a
  `SettingError` instead of an `Option`.
- **Breaking:** `QEmbedding::forward` returns `Err(UnknownToken { position, token })` for the
  first token outside the vocabulary, where it returned `false`. The output is the same.
- **Breaking:** `fold_batch_norm` returns a `Result` with a `CalibrationError` instead of a
  `bool`. It also refuses a filter whose scale, mean or beta is not finite, which used to
  spread to the weights or the bias. A negative variance gives such a scale.
- **Breaking:** `bridge::affine_quantize` and `affine_quantize_buffer` are now
  `quantize_by_reciprocal` and `quantize_by_reciprocal_buffer`. The old name did not say how
  they differ from `calibration::quantize`: they multiply by `1 / scale` where that divides,
  which for some numbers gives the next step.
- **Breaking** for code that compares `CalibrationError::argument()` with a name: some names
  are new. The scale of a grid goes by the grid's name, for example `"output scale"` where it
  was `"output_scale"`, and limits in the wrong order are `"the range's start"`, not `"qmin"`.

## [0.9.1] - 2026-12-31

### Added

- A program compiled with `--cfg tinymind_single_rounding` rescales with one rounding, as
  TensorFlow Lite Micro does by default since 2026-12-16. Its int8 outputs then equal
  those of such a TensorFlow Lite Micro. Without the flag nothing changes: this crate
  rounds twice. `int8::SINGLE_ROUNDING` tells which way the program was compiled.
  [Which TFLite Micro build](https://danmcleran.github.io/tinymind-rs/import#which-tflite-micro-build)
  says when to use it.
  - The flag also applies to 16x8 additions, an imported 16x8 `MEAN`, 16x8 layers with
    32-bit biases, a 16x8 softmax with a very small input scale, the ties of `QResizeBilinear2D` and the
    multiplier that `calibration::build_softmax` makes for a large input scale.
  - The importers write modules that work either way, with one exception: a model that
    keeps its weights in a blob does not compile with the flag if it has a `LEAKY_RELU`,
    or an int8 softmax whose input scale, times its beta, is 16 or more.
  - Without a blob, a model with one of these two layers has to be imported again before
    the flag is set.

## [0.9.0] - 2026-12-31

### Added

- `int8::calibration::build_dense` turns a trained dense layer with real weights, as
  this crate's networks return them, into an int8 one (`DenseParams`): weights with a
  scale per output, biases and requantizers. `DenseParams::rust_source` writes that layer
  as Rust source.
- `Dense::pre_activations` gives a layer's sums before the activation, whose range the
  lookup table of an int8 tanh or sigmoid layer needs.
- The `float_to_int8` example trains a digit classifier in `f32`, turns it into int8,
  compares the two and writes the int8 network as a Rust module;
  [its page](https://danmcleran.github.io/tinymind-rs/float-to-int8) runs that module on
  a board, with a second program of the starter project.
- `QValue::from_f64` and `QValueRoundUp::from_f64` give the nearest value of the format.
  `from_f64_trunc`, which cuts the rest off as tinymind (C++) does, stays.

### Changed

Entries marked **Breaking** need a change in code that uses the item.

- **Breaking:** `QMaxPool2D` and `QAvgPool2D` (`int8` and `int16x8`, `forward` and the int8
  training passes) no longer compile for an input without rows or columns, as in
  tinymind (C++) since its #474. With padding such an input was accepted, although
  no window held an input value; a maximum was then the lowest value of the type
  and an average 0. `int16x8::QMaxPool2D` also no longer compiles for an input without
  channels, like the `int8` one.
- **Breaking:** the functions of `int8::calibration` and `int16x8::calibration` that
  build a layer's parameters from a scale (`build_requantizer`, `build_add`, `build_lstm_params` and the other
  `build_` functions) return a `Result`, and so do `affine_params_asymmetric` and
  `affine_params_symmetric`. The new `CalibrationError` names the argument that was refused
  and its value: a scale that is not finite and above zero, or a range with a NaN or an
  infinity. Before, such a value often gave a layer whose output never changes. The functions
  that returned an `Option` (`build_mel_filterbank`, `build_log_spaced_band_edges` and the
  anomaly detectors' builders) return the same `Result`. Add `?` or `.unwrap()` to a call. A value
  that is accepted gives the same results as before, except a range or weights too small for a
  scale above zero (see the entry on a NaN below). `quantize`, `dequantize`, `quantize_gate_biases`
  and `detection_score_threshold` still return plain values.
- **Breaking:** the calibration functions refuse a `qmin` above `qmax`, and
  `quantize_layer_norm_beta` and `quantize_layer_norm_epsilon` return a `Result` like the
  `build_` functions.
- **Breaking:** an integer layer whose output is an array writes it into one that the
  caller owns, and one that keeps a state from one call to the next has `step` instead of
  `forward`:

  | Before | Now |
  |---|---|
  | `let y = layer.forward(&x)` for `QDense`, `QDensePerChannel`, `QDenseInt4`, `QDensePalettized`, `QSoftmax`, `QGlobalAvgPool2D` (`int8` and `int16x8`) and the dense layers of `int16x8` | `layer.forward(&x, &mut y)` |
  | `forward` of `QLstmCell`, `QGruCell` and `QSvdf` | `step` |
  | `QGbdt::forward` | `scores` |
  | `forward` of `InferenceDense` and `DenseHead` (Q formats, `f32`, `f64`) | `feed_forward`, as the networks |

- **Breaking:** `QLstmCell` and `QGruCell` have one field, `params`, for their multipliers and
  shifts: the `LstmParams` or `GruParams` that `build_lstm_params` or `build_gru_params`
  returns. These two types moved from `int8::calibration` to `int8`, so they need no `std`.
  `QLstmCell::output_requantizer` is gone: its multiplier and shift are in `params`, its
  bounds are the cell's `output_qmin` and `output_qmax`, as in `QGruCell`, and its zero point
  was always that of the hidden state.
- **Breaking:** the modules that the importers write use these forms, so import a model again
  with the importer of this version.
- **Breaking:** `Scalar`, the trait of a network's value type, has two more functions, so
  code that is generic over it can convert: `from_f64` and `to_f64`. Only this crate can
  implement it now, for its own number types and `f32` and `f64`.
- **Breaking:** `MultilayerPerceptron` and `InferencePerceptron` are now names for a
  `NeuralNetwork` and an `InferenceNetwork` with one hidden layer, no types of their own. The
  module `neuralnet` is gone: use `tinymind::MultilayerPerceptron` and
  `tinymind::InferencePerceptron`. `QNetwork` states the bounds of its parameters
  (`V: Scalar`, `H` and `O: Activation<V>`), so generic code that names it needs them too.
  Results are the same, and a trainable one takes less memory: 344 bytes instead of 384 for
  2-4-1 in Q16.16. The weights are those of its two layers, `layers().0` (hidden) and
  `layers().1` (output):

  | Before | Now |
  |---|---|
  | `input_weights()`, `input_bias_weights()` | `layers().0.weights()`, `layers().0.bias_weights()` |
  | `hidden_weights()`, `hidden_bias_weights()` | `layers().1.weights()`, `layers().1.bias_weights()` |
  | the four setters, as `set_input_weights(..)` | `layers_mut().0.set_weights(..)` and `set_bias_weights(..)`, and the same for `.1` |
  | `hidden_values()` | `layers().0.outputs()` |
  | the fields `input_weights`, `input_bias_weights`, `hidden_weights`, `hidden_bias_weights` of `InferencePerceptron` | `layers.0.weights`, `layers.0.bias_weights`, `layers.1.weights`, `layers.1.bias_weights` |
  | `InferencePerceptron::new(a, b, c, d)` | `InferencePerceptron::new((InferenceDense::new(a, b), InferenceDense::new(c, d)))` |

- **Breaking:** the attention layers no longer have `q_zero_point`, `k_zero_point`,
  `v_zero_point` and `kv_zero_point`. Each repeated the `zero_point` of the requantizer
  beside it, which the layers now read. Remove the fields from a literal.
- **Breaking:** `QLearner::new`, `with_q_values` and the setters of the learning rate, the
  discount factor and the exploration percentage return a `Result`. A value out of range, or
  a NaN, is a `SettingError`. Before, the learner kept its old setting, or 0 in a new one,
  and said nothing.
- **Breaking:** `QStreamingQuantile::new` and `QAbstentionGate::new` take the settings that
  `init` took and return an `Option`, `None` for settings that `init` refused. `init` is gone.
- **Breaking:** `build_band_edges_from_hz` returns a `Result`. It refuses a sample rate that is
  not finite and above zero, and an edge that is a NaN or lower than the one before it.
  `build_mel_filterbank` refuses such a rate too, and frequencies other than
  `0 <= f_min < f_max`. Both gave tables with empty or wrong bands before.
- **Breaking:** `affine_params_asymmetric` refuses `fmin` above `fmax`, unless one of them is 0,
  and `affine_params_symmetric` a negative `qmax`; `per_channel_symmetric_scales` gives NaN
  for one. They gave parameters that fit nothing.
- **Breaking:** in `int8::weight_blob`, `read_f32` returns an `Option`, as `read_i32` and `read_i8` do,
  and the functions that fill a slice (`read_i32s`, `read_i16s`, `read_u8s`,
  `read_requantizers`) are gone: `i32_array` and the others return arrays.
  `WeightBlobError` may get more variants, and implements `core::error::Error`.
- **Different results:** a `QValue`, `QValueRoundUp` or `Saturating` prints as the number it
  holds, `1.5`, no longer as the stored integer, `384` in Q8.8. Print `raw()` for that. Every
  digit is printed; precision, width and sign work as for an `f64`. This uses integers
  alone and takes 2 to 3 KB of flash on a Cortex-M, where printing an `f64` takes 16 to 18 KB.
  `{:?}` gives `QValue(1.5)`.
- **Different results:** the default epsilon of `RmsProp` in fixed point is now the one of
  `Adam`'s defaults (0.039 in Q16.16, 0.625 in Q8.8) instead of one LSB, as in tinymind (C++)
  since its #475. With the old value `Q16_16` networks learned little or nothing in our tests;
  now they do as well as `f64` ones. To get the old results, pass it to `RmsProp::new`:
  `Q16_16::from_raw(1)` or `Q8_8::from_raw(1)`. In Q8.8, use `Sgd`: neither `Adam` nor
  `RmsProp` learned there with any epsilon we tried.
- **Different results:** `QKMeansAnomalyTrainer` counts every feature as varying by at least
  1/12 of a squared int8 step while it learns, the variance of rounding to int8, as in
  tinymind (C++) since its #481. A feature that had kept one value got the largest weight, and one
  step in it could raise an alarm. Features that vary by more keep their relative weights.
- `feed_forward` of `NeuralNetwork`, `LstmNetwork`, `GruNetwork` and `ElmanNetwork` returns
  the outputs. `learned_values()` still gives those of the latest pass.
- **Different results:** `QLearner::update_from_experience` with a `new_state` that is not a state of the
  environment learns from the reward alone and leaves the learner without a current state. It used to ask
  the environment about that state. An experience whose action is not below `ACTIONS` changes no
  Q value; a `QValues` of your own no longer sees such an action.
- The ONNX importer's command takes the options that shape the module, as the TFLite importer's
  does (not `--streaming` or `--decode-luts`), and has `--arena` and `--activation-bits`. Both
  commands report a refused, damaged or missing model in one line
  instead of a Python traceback.
- `QEmbedding::forward` is `#[must_use]`: it returns `false` for a token outside the table.
- More types implement `Debug`: the networks, the heads, `QLearner`, `QNetwork` and the
  activations.
- **Different results:** a NaN among the values of a `RangeObserver`, or among the weights that
  `per_channel_symmetric_scales` reads, is no longer left out: it makes the range or
  the channel's scale NaN, whatever the integer range, which the functions above refuse.
  `quantize_int4_per_channel`
  does the same, and `build_mel_filterbank` refuses a frequency that is not
  finite. Weights, and ranges, too small for a scale above zero now count as zeros. All of
  this is as in tinymind (C++) since its #476.
- The PyTorch importer refuses a model with a NaN or an infinity in its weights, or in what
  a layer computes from the calibration data, and names the layer. A NaN in the calibration
  data was left out before.
- The README and the crate docs are easier to scan: the front page says where to
  start and what each module holds, and `int8` has a list of its layers. What each
  test suite covers moved to `tests/README.md`. The docs say to check the sensor before trusting a model's
  output, that `DenseHead`'s softmax gets less exact with many classes, and what
  the separate Rattle proofs cover now: also that every layer's `forward` and every
  training step of a network or head returns without a panic, under stated
  conditions.
- `recurrent::LstmNetwork`, `GruNetwork` and `ElmanNetwork` are now names for one type,
  `RecurrentNetwork`, with the kind of cell as a parameter (`Lstm`, `Gru`, `Elman`), so
  that a function can take any of them (`CellKind`, `Cell` and `GatedCell` describe a kind of
  cell; its state, `LstmState` or `GruState`, is private). Their parameters, methods and results are the
  same as before.
- The weight layers of `int16x8` and `int16x8::acc32` are now one type each, with the
  requantizer as a parameter (`LayerRequantizer`) that also decides the type of the
  biases. The names in `acc32` stay, and results are the same. The
  `acc32` convolutions are faster and use about 1.2 KB more stack, as the others do. The digits model with 16x8
  layers takes 2.8 to 3.4 KB less flash on our boards, at about the same speed (2.4% fewer
  cycles on a Cortex-M4, 0.8% fewer on a Cortex-M0+, 0.4% more on a Cortex-M7).

## [0.8.0] - 2026-12-30

### Fixed

- `int8::detection::QDetectionPostProcess::boxes_always_valid` could return
  `true` although some int8 encoding gives an empty box or one that is not finite:
  for an anchor whose center is a NaN, and for a negative (or -0.0) `h_scale` or
  `w_scale`, since the table of half sizes then falls and its widest entry was
  taken for the narrowest. Both are checked now, as in tinymind (C++) since its
  #467. `forward` does not check the boxes itself, so such a model passed unseen.
  The TFLite importer has the same change, and refuses a scale of 0, or one so
  small that a box size overflows, with its own message instead of a Python
  arithmetic error. Earlier versions of the importer missed these cases: import a
  detector again, and it is refused if one of its boxes can be empty or not finite.
- `int8::calibration::build_gaussian_anomaly` returns `None` for a fit that has no
  usable tables, as in tinymind (C++) since its #467: a scale that is not a
  positive finite number, a weight that is negative, infinite or a NaN, a mean that
  is not finite on the grid or makes an offset overflow, or a covariance that makes
  the factorization infinite.
  It built tables from them; a NaN weight, for one, gave its component a bias of 0.

### Changed

- **Breaking:** `int8::calibration::build_diag_gaussian_anomaly` returns an
  `Option`, and `None` for the same kinds of fit: such a scale, weight or mean, a
  floored variance that is not a positive finite number, or a floor that is a NaN.
  The tables of every other fit are unchanged. Code that cannot get such a fit adds
  `.unwrap()`.
- The README, the crate docs and the site say what the separate Rattle proofs cover
  now, for this version: also the whole int8 training steps with `f32` and `f64`
  deltas, which weights a new network draws, what `boxes_always_valid` promises,
  and which fits the two Gaussian builders refuse.

## [0.7.0] - 2026-12-29

### Fixed

- `int8::bridge::float_to_qvalue`, `affine_quantize`, `qvalue_to_affine` and
  `affine_to_qvalue` (and their `_buffer` forms), and int8 training with `f32` or
  `f64` deltas: a value is rounded to the nearest integer, ties away from zero, as
  documented and as in tinymind (C++) since its #461. The code added 0.5 and
  dropped the fraction, and that sum is itself rounded: the largest value below
  0.5 gave 1, and an odd `f32` between 2^23 and 2^24 moved to the next even
  number. The importers and `tinymind_features.py` had the same fault in double
  precision, where the odd numbers are those between 2^52 and 2^53; no committed
  model's integers change.
- The `quantize_features` that the tree importer writes, and its Python reference:
  the same fault, in `f32`, fixed as in tinymind (C++) since its #462. A NaN
  counts as 0 in the reference too. Modules generated before keep the old
  rounding until they are generated again.
- `Scalar::pow2_neg(0)` in a format that cannot represent 1.0 (Q1.15, Q1.31)
  gives the largest value. It gave -1.0. `head::DenseHead::train_class` uses it
  for its target, so a head in such a format still trains.
- `int8::calibration::build_hann_window::<1>(true)`, the periodic window of one
  sample, gives 1.0 (32767), as `torch.hann_window` does and tinymind (C++) since
  its #464. It gave 0. The feature mirror `tinymind_features.py` has the same
  change.

### Changed

- **Can break a build:** `ONE` of a `QValue`, `QValueRoundUp` or `Saturating`
  format that cannot represent 1.0 (Q1.15, Q1.31) no longer compiles, and neither
  does what uses it in such a format: the networks (whose bias input is 1.0), the
  derivatives of `Linear` and `Relu`, fixed-point `Adam` and `RmsProp`, and
  `QLearner`. `ONE` was -1.0 there, so a network added its biases with the wrong
  sign and `QLearner` ignored every learning rate and discount. Use a format with
  an integer bit besides the sign, such as Q2.14. tinymind (C++) refuses the same
  formats since its #460.
- **Can break a build:** `int8::uncertainty::QTemporalUncertainty` with more than
  65,536 classes no longer compiles: it keeps classes in 16 bits, so it counted a
  class above 65,535 as a change on every frame. Nor does
  `int8::detection::QDetectionPostProcess` with more than 2^31 classes or, in its
  regular form, more than 2^32 class scores. As in tinymind (C++) since its #458.
- **Can break a build:** `int8::calibration::build_mel_filterbank` with an FFT of
  more than 65,535 bins (131,070 points or more) no longer compiles. It cut the
  bands' starts and lengths to 16 bits, so the tables could be wrong without a
  sign of it. `QLogMelSpectrogram` refused those sizes already. tinymind (C++)
  returns 0 for them since its #464.
- The crate docs have a section on how the library is checked: the comparison
  with tinymind (C++), the Kani proofs, the search for panics and the separate
  Rattle proofs.
- The README's section and the site's page on the Rattle proofs are about version
  0.7.0, but for its last change to two calibration builders: 99% of the functions
  have a contract, and the work found fifteen faults. They say what is not
  proved, and that the share of functions with a contract does not tell how much
  each contract says.

## [0.6.3] - 2026-12-28

### Fixed

- `int16x8::QAdd` with parameters whose two rescaled inputs add up to more than
  an `i32` holds: the sum stops at the end of the range, as in tinymind (C++) and
  in `int8::QAdd`. It wrapped, so two large positive inputs could give a negative
  result. `calibration::build_add` and the importers never make such parameters,
  and the results for all others are unchanged.
- The palettized layers with a `table_stride` so large that a table's position
  is past the end of `usize`: such a table reads 0, as documented. It read an
  earlier table.
- `training::ScheduledSampling` with more than `usize::MAX / 1000` steps
  (4,294,967 on a 32-bit target), as in tinymind (C++) since its #449: a product
  wrapped, so `select_input` returned the prediction far too often, even at step
  0. The threshold is exact for any number of steps now, and unchanged for
  shorter schedules.
- `rand::GlibcRand` on a 32-bit target after about 4.3 billion draws: its
  position overflowed, which is a panic with overflow checks on and a wrong
  sequence without them.
- `int8::QTtaCalibrator` and `int8::QTtaAdapter` with a frame whose mean is far
  from the value its deviations are measured from, as in tinymind (C++) since its
  commit `cc0262a`. That value is the channel's bias on a calibrator's first frame
  and the running mean after it. From a distance of 2^20 on, the frame's variance
  came out as 0. A layer with 40 inputs can reach that, and after one calibration
  frame the adapter took the channel for a dead one and never adapted it; after n
  similar frames the target was too low by about 1/n, and by more if the first
  frame varied more than the others. Closer, the variance had an error
  that grew with the distance, which matters for nearly constant channels. The
  variance is taken around the frame's own mean now and is right for any
  accumulators. One that does not fit is `i64::MAX`; it could be `i64::MIN`. The
  low bits of `var_q8` can differ from before. **Calibrate again** if a layer
  adds up 33 products or more per output, since a mean can then lie that far from
  the bias, or if a target variance is negative, or 0 for a channel that is not
  constant.
- `int8::QTtaAdapter` takes a target mean outside `i32` as the nearest end of
  it, and a negative target variance as 0. The calibrator makes neither now; up to
  0.6.2 it could make a variance of `i64::MIN`.
- **Can break a build:** `int8::QTtaCalibrator` and `int8::QTtaAdapter` that
  sample more than 2^31 output pixels no longer compile, since a sum over that
  many might not fit. The same limit as in tinymind (C++).

## [0.6.2] - 2026-12-28

### Fixed

- `int8::QSoftmax` and `int16x8::QSoftmax` with parameters outside their ranges,
  as in tinymind (C++) since its commit `8f4095f`. In `int8::QSoftmax` a
  `diff_min` above 0 counts as 0, so the row's maximum keeps its share; every
  output was -128. In both a negative `input_multiplier` counts as 0, which
  gives every value the same share (in `int8::QSoftmax` every value within
  `diff_min` of the maximum). The builders and the importers never make such
  parameters, and the results for all others are unchanged.
- `int16x8::sigmoid_int16` and `tanh_int16` with a multiplier above 32,767, which
  `calibration::build_sigmoid_int16_params` and `build_tanh_int16_params` give
  for an input scale above about 2.67. The multiplier was limited to 32,767, so
  the results were wrong: with a scale of 4 the sigmoid of the input 1 came out
  as 0.935, not 0.982. Any multiplier gives the exact result now, also above a
  scale of about 5.3, where TFLite Micro's own product overflows, as in
  tinymind (C++) since its commit `76e5c66`. Results with multipliers from 0 to
  32,767 are unchanged. Imported models were not affected: the TFLite importer
  refuses such a scale. `int8::QLstmSequence` with such a `cell_tanh_multiplier`,
  which the importer never writes, changes in the same way.
- `int16x8::calibration::build_sigmoid_int16_params` and
  `build_tanh_int16_params` with an infinite scale overflowed: a panic in a debug
  build.
- Output bounds and zero points that `i8` cannot hold, as in tinymind (C++)
  since its commit `3bec189`. `int8::bridge::qvalue_to_affine_int`,
  `qvalue_to_affine`, `affine_quantize`, their buffer forms and
  `int8::calibration::quantize` cut a result to 8 bits, so 200 with a `qmax` of
  255 came out as -56; it is 127 now. `build_requantizer`, `build_rescaler`,
  `build_mul_requantizer` and `build_add` cut the bounds and zero points the same
  way, so a `qmax` of 255 was stored as -1; each is now the nearest value that
  `i8` holds. Results for bounds and zero points within `i8` are unchanged.
- **Can break a build:** `int8::QMfcc` with 65,536 bands or more no longer
  compiles: the largest sum over that many does not fit the `i32` coefficient,
  which wrapped. The same limit as in tinymind (C++) since its commit `5fd3d75`.
- `log_spaced_band_edges` in `tools/features/tinymind_features.py` raises a
  `ValueError` for bands that do not exist (none, more than there are bins, a
  first bin of 0, an end bin above 65,535). It gave edges out of order for some of
  them. `calibration::build_log_spaced_band_edges` returned `None` already.

## [0.6.1] - 2026-12-26

### Changed

- Int8 convolutions over several input channels (`int8::QConv2D` and
  `QConv2DPerChannel`) and additions (`int8::QAdd`, `QAddBroadcast`, `QSub` and
  `QSubBroadcast`) take fewer cycles on Cortex-M4 and Cortex-M7, with the same
  results. On an STM32F411 the generated training `forward` of the digits CNN
  takes 23% fewer cycles (243,679), the digits CNN 16% fewer (12% with 4-bit or
  palettized weights, whose convolutions run the same code) and ResNet-8 21%
  fewer; on an STM32H753 the training `forward` takes 16%, the digits CNN 5%
  and ResNet-8 2% fewer. LLVM now turns most of a convolution's products into
  `SMLAD` instructions without extra options, and an addition rescales its
  inputs directly instead of building 2 KB of tables on the stack. On a
  Cortex-M0+ the generated code is about the same as before. One case is much
  slower: ResNet-8 built at `opt-level = "z"` takes 27% more cycles on the
  STM32H753 (at `"s"` it takes 14% fewer).
- A build with `-C llvm-args=-arm-parallel-dsp-load-limit=512` now also needs
  `--cfg tinymind_unrolled_rows` to keep the speed that LLVM option gave
  ResNet-8 before (38.6M cycles on an STM32F411; 46.2M without the `cfg`).

## [0.6.0] - 2026-12-26

### Added

- `int8::train::add_deltas` adds the deltas of one layer to another's, for a
  tensor that feeds several layers. In a Q format a sum that does not fit is the
  nearest value that does. The importers' `backward` uses it.

### Changed

- **Can break a build:** `int8::QEmbedding::forward` returns a `bool`: whether
  every token id was in the vocabulary. One that is not used to leave its output
  row unwritten, silently; the row is now filled with the code for 0 (the
  requantizer's zero point, or 0 without one), as tinymind (C++) does since its
  commit `d859e89`. A call used as a statement compiles as before; one whose
  `()` was used, such as the last expression of a function without a semicolon,
  does not.
- **Can break a build:** `int8::train`'s `update_biases` and `update_weights` in a
  Q format no longer compile for a layer with more than 2<sup>24</sup> output
  pixels, where the sum behind a step could overflow 64 bits.
  Nor does `input_deltas` for a layer in which more than 2<sup>55</sup> weights
  read one input, nor that of a pool, in any type, whose window holds
  2<sup>31</sup> values or more.

### Fixed

- `int8::calibration` on values far outside what a calibrated model has, each of
  which now gives the nearest value that fits. Reals that an integer cannot hold
  are rounded as in tinymind (C++) since its commit `9ec3eea`:
  - `quantize_multiplier` of an infinite ratio (an output scale of 0) returned
    the multiplier -1, so the builders that use it gave a layer whose rescaled
    values were all close to 0. It returns the largest multiplier now.
  - `quantize_layer_norm_epsilon` with a very small input scale kept only the low
    32 bits of the result, so the epsilon could be wrong, 0 or negative.
  - `dequantize`, the activation tables and the detection tables overflowed on a
    zero point near the ends of `i32`: a panic in a debug build, a wrong value in
    a release build. `bridge::affine_dequantize` returned a wrong value there, and
    `int16x8::calibration::build_lut` overflowed too.
  - `affine_params_asymmetric` returned a negative scale for an output range
    wider than `i32::MAX`, and `detection_score_threshold` overflowed on a zero
    point near the ends of `i32`.
  - `build_diag_gaussian_anomaly` turns a mean that is a NaN into 0, not into the
    zero point.
- `quantize` and `affine_params_asymmetric` with `qmin` above `qmax` clamp in the
  order tinymind (C++) does now.
- `int8::QSoftmax` limits its `input_left_shift` to `0..=30` (it was `0..=31`).
  Results change only for parameters that `calibration::build_softmax` never
  makes: a shift above 30 with a negative `diff_min`.
- `int8::calibration::build_softmax` with an input scale too small to matter
  (below about 2<sup>-27</sup>) returned a negative `input_left_shift`, outside
  the field's range. It returns a multiplier and a shift of 0 now; the softmax's
  outputs are the same.
- `int8::train` with deltas in a Q format: a sum of deltas, a product with a
  scale or a step that did not fit the format wrapped, so it had the wrong sign
  and moved the weights and biases away from the target. Each stops at the end
  of the format now. A sum is limited once, at its end, so one that leaves the
  format on the way and comes back is not changed by it, as in tinymind (C++) since its
  commit `49b64ea`. Where every delta, sum and step fits in the end, the results are
  unchanged, and so is training in `f32` and `f64`. Modules that
  the importers wrote with `trainable=` for a residual network in a Q format
  should be generated again.
- `int8::multiply_by_quantized_multiplier`, and so `int8::Requantizer` and
  `int16x8::Requantizer32`, with a right shift above 31: every value scales to 0,
  as in tinymind (C++) since its commit `7db97ff`. The shift counted as 31, so the
  largest values gave 1 or -1. `calibration::quantize_multiplier` never returns
  such a shift, and weight blobs with one are refused.

## [0.5.0] - 2026-12-25

### Added

- `int8::QReconstructionError::add_squared_error` and `score_total` score a clip
  of any number of windows by its mean squared error: a running total that stops
  at the end of 64 bits, and a score that takes a 64-bit count.

### Changed

- **Can break a build:** `int8::QFft1D` no longer compiles for more than 2<sup>31</sup> values, nor
  `int8::QRFft1D` for more than 2<sup>32</sup> samples. The last stages of such a
  transform were left out, silently. Only a comment stated the limit. No
  transform that fits a 32-bit address space is affected.
- **Can break a build:** the int8 layers no longer compile where the 32-bit sum
  behind an output could overflow: more than 65,793 products of an `i8` weight and an `i8` input per
  sum. That is the inputs of a dense, recurrent or `QSvdf` layer, the embedding
  size of an attention layer, and kernel height x width x channels of a
  convolution (without the channels if it is depthwise; the channels of one group
  if it is grouped; the kernel sizes divided by the strides, rounded up, if it is
  transposed). Such a layer could give
  a wrong output, silently. This also refuses one whose weights are small enough
  for its sums to fit, which the importers accept and which worked: divide its
  inputs over two layers and add their outputs. Smaller layers are not affected.
- **Can break a build:** `int8::uncertainty::cosine_drift_q16` no longer compiles
  for more than 2<sup>20</sup> values.

### Fixed

- Training a network in a Q format whose targets and outputs are far apart.
  - `calculate_error`, on every network, returns the exact mean squared error, or
    the format's largest value if it does not fit. The squares were added up in
    the format itself, where a large error wrapped: in Q8.8 one difference of 11.4
    was enough. It could come out negative, or as 0, which a training loop takes
    for a converged network.
  - `train` follows `target - output` limited to the format's range. When the two
    were too far apart for it (100 and -60 in Q8.8), the difference wrapped to the
    wrong sign, and the weights moved away from the target. `head::SquaredErrorLoss`
    had the same fault.

  Errors that fitted the format are unchanged, and so are `f32` and `f64`. A
  training step takes at most about 1% more cycles on the boards.
  tinymind (C++) has the same fixes since its #422 and #424.
- The int8 and 16x8 layers with a bias, an offset or a zero point near the ends
  of its type (batch and layer normalization, the recurrent and state-space
  layers, addition, subtraction, the Q-format bridges and the statistics of
  test-time adaptation included). Such a value
  could take a sum out of range, where it wrapped, and an output that should
  have been the largest was the smallest. The sum is now held at the end of the
  range. All other results are unchanged. In `int8::QLstmSequence` this is a new
  difference from TFLite Micro, whose sum wraps; it takes a bias close to
  2<sup>31</sup>. On the boards a small dense layer takes up to 5% more cycles, and
  whole models take from 3% fewer to 3% more; an image grows by up to 5 KB on a
  Cortex-M4F (person detection, 30 layers, by 13 to 16 KB) and up to 3 KB on a
  Cortex-M0+. tinymind (C++) does the same since
  its #432 (dense and convolution layers, int4, palettized and 16x8 included)
  and #433 (the others, except addition, subtraction and the zero point of the
  int8-to-Q bridge, where an overflow is undefined in the C++ at the commit this
  version is compared with, `b258f75`).
- Three values that wrapped because TFLite Micro's do are now held at the end of
  the range on their side. **Where one of them does not fit, the output now
  differs from TFLite Micro's**, whose output is wrong there. tinymind (C++) has
  the same since its #430.
  - A new history entry of `int8::QSvdf` with an `i8` state whose zero point is
    not 0: with a zero point of -50, a value of -128 was stored as 78 and is now
    stored as -128. Ordinary models can reach this. The TFLite importer now warns
    about a model that can.
  - `int8::QSvdf`'s sum over its history, where it does not fit an `i32`.
  - The sums of the `int16x8::acc32` layers, likewise. The importer warns about
    both sums, as before.
- `int8::QSvdf` ignores `state_zero_point` with an `i16` state, which has none in
  TFLite. `forward` used the field while `reset` wrote 0, so a value other than 0
  gave wrong outputs. The importers always write 0. tinymind (C++) ignores it too since
  its #430.
- Parameters and tables outside their documented range, where a value wrapped.
  Values in range give the same results as before.
  - `tree::QGbdt` holds a class score at the ends of the `i32` range.
  - `int8::QReconstructionError` takes a `multiplier` outside `1..=2^23` as the
    nearer end. An anomaly could get a low score. tinymind (C++) does the same since its
    #429.
  - `int8::QSoftmax` gives probability 0 to a logit that an `input_left_shift`
    above 23 takes out of range.
  - `int8::uncertainty`: `QTemporalUncertainty::logit_q12` takes a feature above
    65536 (1 in Q16) as 65536, and a zero point beyond 2<sup>20</sup> counts as
    2<sup>20</sup>.
  - `int16x8::sigmoid_int16` and `tanh_int16` take a multiplier outside the
    `i16` range as the nearer end.
  - `int8::detection::QDetectionPostProcess::dequantize_score` holds the
    difference between a score and a zero point near the ends of the `i32` range.
  - `int8::calibration`: `quantize_gate_biases`, `quantize_layer_norm_beta`,
    `build_selective_gate_params` and the batch normalization builders turn a
    bias beyond the `i32` range into the end of the range on its side.
- The int8 softmax attention layers (`QAttentionSoftmax1D`,
  `QCausalAttentionSoftmax1D`, `QCrossAttentionSoftmax1D`) with a projection
  wider than 33,025. The sum behind a score could wrap, and the best match then
  got the lowest score. It is now held at the ends of the 32-bit range, as the
  linear layers' sums are. Smaller layers give the same results as before.
- `head::DenseHead` works for inputs and parameters anywhere in a Q format's
  range.
  - `predict` finds the largest logit also when it does not fit the format. It
    used to wrap: in Q8.8 a logit of 200 became -56, and another class won.
  - `forward` and `backward` return the end of the format's range for a value
    beyond it, also when only a part of the sum is.
  - A training step limits each product and each new weight and bias to the
    range. One that wrapped moved the parameter away from the target.
  - `train_class` in a format without a 1.0, such as Q1.15, has the largest
    value as its target. It was -1.0.

  Results that fitted the format are unchanged, and so are `f32` and `f64`.
  In Q16.16 with 32 inputs and 6 classes, a training step takes 22% more cycles
  on a Cortex-M4F, 16% more on a Cortex-M0+ and 33% more on a Cortex-M7, and a
  prediction 28%, 13% and 41% more; the image is 1 to 2 KB smaller.
  tinymind (C++) has the same fix since its #428.
- `int8::QReconstructionError` for inputs whose squared error does not fit 64
  bits, which takes more than 2<sup>25</sup> `i16` or 2<sup>33</sup> `i8` values.
  The sum wrapped, so an anomaly could get a low score; it now stops at the end.
  `score` also counted no more than 2<sup>32</sup> values. tinymind (C++) has the
  same fix since its #425.
- Three values that wrapped at the end of their range. tinymind (C++) has the
  same fixes since its #429.
  - `int8::QFft1D::inverse` gave -32768 for an imaginary output that saturates at
    the positive end, and for an input of -32768. It is now 32767 on that side.
  - `int8::fomo_to_pixels` returns the exact pixel, or `u32::MAX` if it is larger.
    It wrapped for cells more than 65,536 pixels wide.
  - `int8::QKMeansAnomalyTrainer` stops measuring the feature weights and a
    cluster's radius after `u32::MAX / F` samples (134 million for 32 features),
    before their sums can wrap. The centroids keep learning.
- `head::PrototypeHead` works for inputs anywhere in a Q format's range.
  - `predict` finds the nearest class however large the distances are. They were
    summed in the format itself, where a large one wrapped, could come out
    negative and then won: in Q8.8 a single difference of 11.4 was enough for the
    squared distance. `SquaredEuclideanDistance` and `ManhattanDistance` are now
    compared in a 64-bit integer.
  - `learn` moves a prototype toward the input also when the two are too far
    apart for their difference to fit (128 in Q8.8, 32,768 in Q16.16). The
    prototype used to move away from the input.
  - `distance`, and the two distances themselves, return the format's largest
    value when the distance does not fit.

  Results that fitted the format are unchanged, and so are `f32` and `f64`. Your
  own `Distance` is compared by what it returns, as before. In Q16.16 with 32
  inputs and 6 classes, a prediction takes 4% fewer cycles on a Cortex-M4F, 15%
  more on a Cortex-M0+ and about twice as many on a Cortex-M7 (5 us at 400 MHz);
  learning takes 58% more, 2% fewer and 39% more. tinymind (C++) has the same fix
  since its #421.

## [0.4.12] - 2026-12-24

### Changed

- **Can break a build:** `head::SoftmaxCrossEntropyLoss` no longer compiles with
  more than 127 classes in Q8.8 or 32,767 in Q16.16. The sum in the softmax
  could wrap there, silently, and training then used wrong probabilities. That
  is why this is in a patch release, a deliberate exception. Only its
  `probabilities` and `output_deltas`, and training a `DenseHead` with it, are
  affected; a head that only predicts still builds at any size, and no result
  changes. For more classes use Q16.16, `f32` or `f64`, or `SquaredErrorLoss`.
  The limit is a new constant with a default, `head::SoftmaxExp::MAX_CLASSES`.

### Fixed

- `head::SoftmaxCrossEntropyLoss` gives the right probabilities in the Q formats
  however far apart the logits are. When two were more than half the format's
  range apart (128 in Q8.8, 32,768 in Q16.16), their difference wrapped, the
  probabilities were wrong (in Q8.8 even negative), and training a `DenseHead`
  moved its weights by wrong amounts. Every other result is unchanged, and so
  are predictions, `f32` and `f64`. tinymind (C++) has the same fix since its
  #416. Found by the tinymind-rattle proofs.

## [0.4.11] - 2026-12-24

### Added

- The PyTorch, ONNX and TFLite importers take ELU, which they refused: one
  256-entry int8 table, holding ONNX Runtime's results for an ONNX model and
  TFLite Micro's for a TFLite one and for a PyTorch one with alpha 1, the only
  alpha TFLite has. TFLiteConverter and ONNX Runtime
  keep ELU in float between a dequantize and a quantize; the importers fold the
  three into the table. A 16x8 ELU is refused. This is tinymind (C++) #412.
- The PyTorch importer's third convolutional example, `cnn_elu`, run by the
  `imported_cnn` example.
- The `tflite_eegnet_int8` example, a port of tinymind (C++)'s: EEGNet with
  ELU, imported from TFLite, tells which of four movements a person imagined
  from 2 seconds of EEG. It runs the network in its published layer order and
  with the electrodes combined first, which needs a tenth of the arena. Every
  output equals TFLite Micro's. The trials are extracts of the EEG Motor
  Movement/Imagery Dataset (ODC Attribution License; see `NOTICE`).

## [0.4.10] - 2026-12-23

### Added

- `starter/nucleo-f411re` (in the repository, not the crate): a firmware
  project to copy, which runs an imported int8 TFLite model on a NUCLEO-F411RE
  and prints its results over the USB serial port.
- `recurrent::InferenceElman`, an Elman network that holds nothing but its
  weights (tinymind (C++)'s `IsTrainable = false`), and
  `ElmanNetwork::to_inference`. `new` is a `const fn`, so a trained network can
  be a `static` in flash; the caller keeps the hidden state.
- The `elman_vowels` example, a port of tinymind (C++)'s: an Elman network
  trained in `f64` to recognise nine speakers, deployed in Q16.16 and Q8.8 with
  the same accuracy. Its Q4.4 network is not ported.

### Changed

- The PyTorch importer refuses a model with a layer whose `i32` sum some input
  could overflow, as the ONNX and TFLite importers do since 0.4.9: a dense
  layer or a convolution, with its bias, and an LSTM gate's input and recurrent
  sums. That takes about 66,000 inputs of full-scale weights; the bound comes
  from the layer's own weights.
- The PyTorch and ONNX importers refuse a bias that does not fit `i32` in its
  layer's grid, which they used to clamp: next to weights that are all almost
  zero, a bias could lose most of its value. A layer requantized to int4 is
  refused too when its larger bias, or the sum it starts, no longer fits. This
  is tinymind (C++) #410.
- The TFLite importer warns about an `SVDF` layer with an int16 state whose
  weights allow its 32-bit sum over the history to pass the `i32` range. The
  sum then wraps and the output is wrong, exactly as in TFLite Micro. This is
  tinymind (C++) #404.

### Fixed

- `int8::QSvdf` saturates its output for every parameter. Where the output's
  scale took a unit's sum to an end of the `i32` range, adding the zero point
  wrapped, and the output was -128 instead of 127 or the reverse. That needs a
  scale that enlarges the sum to about 2^31, which no ordinary model has; other
  results are unchanged. tinymind (C++) fixed the same in #404 (v28.1).

## [0.4.9] - 2026-12-23

### Changed

- A Kani proof that `Saturating::div_int` on `i16` storage returns the exact
  quotient, rounded toward zero and clamped, for every input. The README and
  the site had said that the proofs covered the result of every saturating
  operation; for division they only showed that it never panics, which is
  still so for `i32` storage and for `/`. No library code changed.
- A Kani proof that the division behind the test-time adaptation calibrator's
  running averages rounds half away from zero, for every 32-bit dividend and
  16-bit divisor. No library code changed.
- The README and the site's equivalence page mention tinymind-rattle, an
  experiment that proves what some functions return, with Rattle on a copy of
  this crate.
- The documentation says which TFLite Micro the results equal: one built with
  double rounding, its default until 2026-12-16. TFLite Micro now rounds once
  by default when it rescales, so some int8 outputs differ from its newer
  builds, and those of 16x8 additions and layers with `i32` biases can too. The TFLite importer's README names the last pip package that rounds
  twice and the build options. No result of the crate changes.
- The documentation of a private function, `rounded_divide` in the anomaly
  scores, says where its result is not exact. No result of the crate changes.

### Fixed

- `int8::QCausalAttention1D` can decode a stream of any length. Its running
  `K^T V` sum (`QLinearKvState`) wrapped around at the ends of `i32`, which
  projections at their extremes reach after 33,025 tokens, and the output then
  changed sign. The sum is now held at the end of the range, as in
  tinymind (C++) #403. `QAttention1D` and `QCrossAttention1D` hold it too over more than
  33,025 rows, a length tinymind (C++) refuses. Results below the limit are
  unchanged.
- The average pools (`QAvgPool2D` and `QGlobalAvgPool2D`, in `int8` and in
  `int16x8`) give the right average for a window or a map of any size. Past
  16,711,935 values for int8, or 65,535 for int16, the sum could overflow the
  `i32` it was added up in, with no warning: `int16x8::QGlobalAvgPool2D` over
  512 x 512 values of 10000 gave -6384. Such pools now add up and divide in an
  `i64`, as tinymind (C++) does since its #399. The size decides it at compile
  time, so smaller pools are unchanged, down to the generated Arm code. Found
  by the tinymind-rattle proofs.
- The ONNX and TFLite importers write a mean over a very large map (more than
  65,536 int16 or 8,421,504 int8 positions) that adds up in an `i64`, where the
  `i32` sum could overflow and give a wrong output. The ONNX importer's average
  pool, a depthwise layer, takes a smaller tap weight past 131,586 taps for the
  same reason. Both importers now refuse a weight layer whose `i32` sum some
  input could overflow, and warn about a 16x8 one with `i32` biases. These are
  tinymind (C++) #401 and #405. Smaller models generate the same code as
  before.

## [0.4.8] - 2026-12-20

### Added

- `int8::QReconstructionError`, tinymind (C++) v28.0's anomaly score for an
  autoencoder: the root mean squared error between a network's quantized
  input and output, which sit on different grids, as a `u16` in 1/256 of an
  output step for int8 models and in whole steps for 16x8 ones (the sealed
  trait `int8::ReconstructionValue` covers `i8` and `i16`). Integer only;
  `squared_error` and `score_sum` score a clip of several windows as one.
  `int8::calibration::build_reconstruction_error` (feature `std`) makes it
  from the two grids. Checked against the C++ by the anomaly sweep, which
  also runs on Cortex-M4 and Cortex-M0 under QEMU, and by differential
  fuzzing.
- `reconstruction=True` in the ONNX and TFLite importers (`--reconstruction`
  for the latter): for an autoencoder, the module also has
  `model_reconstruction_error(&input, &output)` and the `RECONSTRUCTION` it
  uses, as tinymind (C++)'s code generator writes `modelReconstructionError`.
  A model whose output does not have its input's shape, that ends in a
  softmax, an arg-max or detections, or that is streamed or bound from a
  weight blob is refused with the C++ generator's message.
- The `tflite_autoencoder_digits_int8` example, a port of tinymind (C++)'s: an
  int8 autoencoder trained on the digits 0 to 4 finds unseen and damaged digits
  by its reconstruction error, next to the full and the diagonal Gaussian
  scores. Every output equals TensorFlow Lite Micro's and the output files are
  byte-identical to the C++ example's. On the boards (workload `autoencoder`)
  the model and its score hash as tinymind (C++)'s.

### Changed

- `int8::QDense` and `int8::QDensePerChannel` with 16 or more inputs compute
  four outputs at a time on cores with 32-bit atomics (Cortex-M3 and up), so
  each input is read once for four weight rows, as tinymind (C++) does. The
  outputs are unchanged. The int8 digits MLP takes 14,257 cycles on the
  Cortex-M4F instead of 19,149 and 5,665 on the Cortex-M7 instead of
  7,837. The Cortex-M0+ keeps one row at a time.

## [0.4.7] - 2026-12-19

### Added

- Integer sensor features, tinymind (C++) v27.0's `cpp/qfeatures.hpp`, for
  vibration, IMU and other windows of `i16` samples. `int8::QBandEnergies`
  gives a frame's log energies in rectangular bands of FFT bins, with an
  `int8::QSpectralSummary` (broadband energy, centroid, peak bin);
  `int8::bands_from_edges`, a `const fn`, makes its band tables, from edges
  that `calibration::build_band_edges_from_hz` and
  `calibration::build_log_spaced_band_edges` (feature `std`) compute.
  `int8::QTimeStats` gives a window's mean, RMS, standard deviation, peak,
  peak-to-peak, crest factor, skewness, excess kurtosis and zero crossings
  (`int8::QTimeStatsResult`), each exact up to its final rounding (skewness
  and kurtosis to a relative error near 2^-29). Checked against the C++ by a
  sweep that also runs on Cortex-M4 and Cortex-M0 under QEMU.
- `tools/features`, a port of tinymind (C++)'s `apps/features`: a Python
  mirror of `int8::QTimeStats`, `int8::QBandEnergies` and their table
  builders, bit for bit, for training a model on the numbers the device will
  compute. `write_tables_module` writes a `QBandEnergies` and its tables as a
  Rust module.
- The `vibration_faults` example (feature `std`), a port of tinymind (C++)'s:
  which fault a machine has, on machines the classifier was not trained on.
  Log-mel bands, `int8::QBandEnergies` and `int8::QTimeStats` feed the same
  classifier, one `int8::QGaussianAnomaly` per condition, with and without the
  machine's own baseline subtracted. Byte-identical to the C++ over five
  fleets of synthetic machines.
- `int8::calibration::hz_to_mel` and `mel_to_hz` (feature `std`), the HTK mel
  scale the mel filterbank uses, for mel-spaced band edges.

### Changed

- `int8::QGaussianAnomaly` squares in 32-bit products on ARMv6-M: a score over
  32 features takes 9,826 cycles on a Cortex-M0+, 12,039 before. The scores are
  unchanged.
- Checked against tinymind (C++) v27.0 (`TINYMIND_REF` d122c96), whose only
  library change since v26.2 is the new header.

## [0.4.6] - 2026-12-18

### Added

- `recurrent::ElmanNetwork`, tinymind (C++)'s `ElmanNeuralNetwork`: the simple
  recurrent network, one hidden layer that also reads its own previous
  outputs (`h[t] = H(W x[t] + b + U h[t-1])`), trained one step back in time
  like `LstmNetwork`, with the same optimizers, gradient clipping, weight
  decay and learning-rate schedule, weight getters and setters, and
  `output_pre_activations`/`predicted_class`. Checked against the C++ by a
  sweep of ten fixed-point configurations (Q16.16 and Q8.8, truncating and
  round-up), four `f32`/`f64` networks in the float comparison, and the new
  `elman_temporal_xor` example (an Elman network against a feed-forward
  network on a task that needs one step of memory), byte-identical to
  tinymind (C++)'s.
- `recurrent::GruNetwork`, tinymind (C++)'s `GruNeuralNetwork`: gated
  recurrent units (update and reset gates, a tanh candidate whose recurrent
  term the reset gate scales), trained one step back in time like
  `LstmNetwork`, with the gate indices `GRU_GATES`, `GRU_GATE_UPDATE`,
  `GRU_GATE_RESET` and `GRU_GATE_CANDIDATE`. Checked against the C++ by the
  same ten-configuration sweep as the Elman network, four `f32`/`f64`
  networks, and the new `gru_xor` example, byte-identical to tinymind (C++)'s.
- The `lstm_sinusoid` and `lstm_sinusoid_float` examples, ports of
  tinymind (C++)'s: an LSTM network predicts the next sample of a sine wave, one step
  ahead and free-running, in round-up Q16.16 and (the float example, feature
  `std`) in `f64` beside it; byte-identical to the C++ examples' output.
- Transformer building blocks, tinymind (C++)'s `cpp/qlayernorm.hpp`,
  `cpp/qembedding.hpp` and `cpp/qpositional.hpp`: `int8::QLayerNorm1D`
  (layer normalization over each row, with its integer inverse square root
  `int8::inv_sqrt_q30`), `int8::QEmbedding` (a token embedding table,
  optionally requantized) and `int8::QPositionalEncoding1D` (a positional
  table added through a `QAdd`), with the host builders
  `calibration::quantize_layer_norm_gamma`, `quantize_layer_norm_beta`,
  `build_layer_norm_output_params`, `quantize_layer_norm_epsilon` and
  `sinusoidal_positional_table` (feature `std`). Checked against the C++ by a
  random sweep of all five and their builders, and by replaying and fuzzing
  tinymind (C++)'s layer-norm fuzz harness against the Rust layer.
- Self-attention, tinymind (C++)'s `cpp/qattention1d.hpp`,
  `cpp/qattention_softmax.hpp`, `cpp/qcausalattention1d.hpp`,
  `cpp/qcausalattention_softmax.hpp`, `cpp/qkvcache.hpp` and `cpp/qmha.hpp`:
  `int8::QAttention1D` (linear attention), `int8::QMultiHeadLinearAttention1D`,
  `int8::QAttentionSoftmax1D` (softmax attention through an exp table),
  `int8::QCausalAttention1D` with `int8::QLinearKvState` and
  `int8::QCausalAttentionSoftmax1D` with `int8::QSoftmaxKvCache` (token by
  token decoding), their scratch types `int8::QAttentionScratch`,
  `int8::QAttentionSoftmaxScratch` and `int8::QCausalSoftmaxScratch`,
  `int8::softmax_lut_index` and `int8::SOFTMAX_EXP_LUT_SIZE`, with the host
  builders `calibration::build_softmax_exp_lut` and `attention_inv_sqrt`
  (feature `std`). Checked against the C++ by a random sweep of every layer
  (the causal ones also step by step past the sequence and a full cache),
  and by replaying and fuzzing tinymind (C++)'s softmax-attention and
  multi-head fuzz harnesses against the Rust layers.
- Cross-attention, tinymind (C++)'s `cpp/qcrossattention.hpp`:
  `int8::QCrossAttention1D` (linear) and `int8::QCrossAttentionSoftmax1D`
  (softmax), encoder-decoder attention over a prefilled encoder memory,
  with their scratch types `int8::QCrossAttentionScratch` and
  `int8::QCrossSoftmaxScratch`. Checked against the C++ by the attention
  sweep (also with stale and partly filled caches).
- Six int8 transformer examples, ports of tinymind (C++)'s (feature `std`):
  `transformer_encoder_int8` (one encoder block), `transformer_encoder_stack_int8`
  and `transformer_encoder_stack_softmax_int8` (an embedding, positions and
  two blocks, linear or softmax attention), `seq2seq_int8` and
  `seq2seq_softmax_int8` (an encoder-decoder model, decoded token by token and
  checked against the full pass) and `tiny_generate_int8` (a decoder-only
  model generating tokens through `QCausalAttention1D::step`). Each builds
  its model in float, calibrates and runs it in int8; every output is
  byte-identical to the C++ example's.
- Standalone batch normalization, tinymind (C++)'s `cpp/qbatchnorm.hpp`:
  `int8::QBatchNorm2D` (NHWC) and `int8::QBatchNorm1D` (a sequence of channel
  rows), per channel a Q0.31 multiplier, shift and output offset
  (`int8::QBatchNormChannelParams`), with the host builders
  `calibration::build_batch_norm_params` and `calibration::fold_batch_norm`
  (folds a norm into the float layer before it; feature `std`).
- `int8::bridge`, tinymind (C++)'s `cpp/qbridge.hpp`: conversions between
  the int8 affine grid and the Q formats, integer only
  (`affine_to_qvalue_int`, `qvalue_to_affine_int`, with
  `AffineToQValueIntParams` and `QValueToAffineIntParams` from
  `calibration::build_affine_to_qvalue_int_params` and
  `build_qvalue_to_affine_int_params`) or through `f32` (`affine_quantize`,
  `affine_dequantize`, `qvalue_to_float`, `float_to_qvalue`,
  `qvalue_to_affine`, `affine_to_qvalue`), each with a buffer form
  (`affine_to_qvalue_int_buffer`, `qvalue_to_affine_int_buffer`,
  `affine_quantize_buffer`, `affine_dequantize_buffer`,
  `qvalue_to_float_buffer`, `float_to_qvalue_buffer`,
  `qvalue_to_affine_buffer`, `affine_to_qvalue_buffer`). The
  sealed trait `QFormat` names the formats they take: `QValue`,
  `QValueRoundUp` and `Saturating` of either. Checked against the C++ by a
  random sweep of batch norm, its builders and every bridge in six Q
  formats.
- The `mixed_precision_mlp_int8_qformat` example, a port of tinymind (C++)'s
  (feature `std`): int8 dense layers around a Q8.8 dense layer, joined by
  the integer bridges; byte-identical to the C++ example's output.
- `Tanh` and `Sigmoid` for `QValueRoundUp<i32, 16>` and `QValueRoundUp<i16, 8>`
  (tinymind (C++)'s round-up Q formats with their lookup tables), so the
  networks train in round-up Q16.16 and Q8.8 as the C++ recurrent examples do.

## [0.4.5] - 2026-12-17

### Added

- `Saturating<Q>`, tinymind (C++)'s `MinMaxSaturatePolicy`: a wrapper, like
  `std::num::Saturating`, over `QValue` or `QValueRoundUp` whose every
  operation clamps to the storage range instead of wrapping (sums, the
  three multiplies, division, `mul_int`, `div_int`; the square root and
  comparisons are the inner type's). It implements `Scalar`, so networks,
  optimizers (through `new`) and the heads (not the softmax loss) take it as
  their value type, and tanh and sigmoid
  exist for `Saturating<Q16_16>` and `Saturating<Q8_8>`. Checked against the
  C++ by a sweep over seven formats with both roundings and the saturating
  activations, by saturating networks in the deep-network comparison, by the
  Q-format oracle (now also every Q8.8 pair for all four policy pairs) and
  by Kani proofs for six formats.
- Int8 diagonal state-space layers, tinymind (C++)'s `cpp/qssm.hpp`:
  `int8::QStateSpace1D` (the linear time-invariant recurrence of S4-style
  models, `s = a s + b x`, `y = c s + d x` per channel, the skip `d`
  optional) and `int8::QSelectiveStateSpace1D` (its input drive scaled by a
  hard-sigmoid gate of the input, Mamba-style), with per-channel coefficients
  in `int8::SsmCoefficients`. `step` advances one timestep and `forward` runs
  a sequence from a cleared state; the state is one `i32` per channel. Host
  builders (feature `std`): `int8::calibration::build_ssm_params` (with
  `int8::calibration::SsmParams`) and `build_selective_gate_params`. Checked
  against the C++ by a sweep of 84 random layers and both builders, and by
  the new `state_space_int8` example, byte-identical to tinymind (C++)'s.
- Packed decision trees (`tree::QCompactTree`, `tree::QCompactTreeNode`,
  `tree::CompactRef`), tinymind (C++)'s `QTreeCompactEval` table: decision
  nodes only, in pre-order, and each distinct leaf value once, in the
  narrowest types that hold them (4 bytes a node for trees of up to 127 nodes
  with `i8` thresholds). `is_valid` is a `const fn`; a malformed table is
  total (a back edge, or a reference or feature out of range, ends the walk
  with 0). The tree importer packs every tree as the C++ does at compile time
  and writes `forward_compact` and `predict_compact` beside the pool walk and
  the nested `if`s. Its tables equal the C++ build's for the example's two
  models, `test_parity.py`'s 20 and synthetic trees that reach every type
  choice; a Kani proof shows a table `is_valid` accepts always ends at one of
  its leaves.
- In the repository: the board benchmark's `trees-compact` workload (the
  imported trees in their packed form alone, same hash as `trees`). The
  packed gradient-boosting walk takes 21% fewer cycles than the pool walk on
  the F411 (6,876 vs 8,708), 34% fewer on the L031 and 17% fewer on the H753,
  in 2,512 B of tables against a 7,560 B pool. The Q-format oracle's
  Cortex-M run (QEMU in CI) now also covers `QValueRoundUp` and both
  `Saturating` policies (551,317 checks).

## [0.4.4] - 2026-12-16

### Added

- In the repository: `tests/fuzz_replay.rs` replays tinymind (C++)'s
  libFuzzer corpora for the FFTs, the int8 LSTM cell and the GRU cell (1,426
  inputs) through the Rust layers. Each input must give the same digest of
  every output as tinymind (C++)'s own harness, which `compare-with-cpp.sh`
  replays at `TINYMIND_REF`; the inputs and the C++ digests are the goldens
  in `tests/golden/fuzz/`. Every input matched on the first run.
- In the repository: differential fuzzing against tinymind (C++).
  `scripts/fuzz-diff.sh` links tinymind (C++)'s LSTM, GRU or FFT fuzz
  harness and the Rust layers into one libFuzzer binary and fails on any
  input where their outputs differ, the C++ trips a sanitizer or the Rust
  panics. A scheduled workflow runs every harness (tinymind (C++)'s three
  and the eight below), in one process per runner core, for 30 minutes each night and three hours on Sundays, then
  replays every input found through 32-bit builds of both sides (firmware
  has a 32-bit `usize`), once with the code shapes a Cortex-M0+ takes; it is
  not a merge gate, and pull requests that touch the library or the fuzzer
  get a one-minute run of each harness. A test-only cfg,
  `--cfg tinymind_armv6m_paths`, makes any target take the ARMv6-M code
  shapes for that replay; it is not a feature. Harnesses written in this repository cover ported code
  tinymind (C++) has none for, starting with `int8::weight_blob`: the
  header check, the CRC-32 and every decoder against the C++, and in the
  Rust alone reads past the end of the payload and blobs cut short; and the
  int8 convolution, depthwise, pointwise, grouped and dilated, transposed,
  pooling and dense layers in 86 shapes, then in the Rust alone the same
  layers outside the C++ contract (any shift, overflowing biases), where
  they must not panic; and the audio front ends (`int8::microfrontend`, the
  log-mel spectrogram and MFCCs) and the post-processing (`int8::detection`,
  the FOMO decoder, `int8::uncertainty`), with the same pass outside the
  contract; and the rest of the library the same way: `int8::train`, the
  test-time adapter and the anomaly scores and trainer; the remaining int8
  operations (elementwise, layout, resizing, batched products, int4 and
  palettized layers); `int16x8` with the int8 softmax, `QLstmSequence` and
  `QSvdf`; and `head`, `training`, a training `NeuralNetwork` and `tree`. An
  input that runs longer than 25 seconds fails the run. Its
  crate, `ci/fuzz-diff`, needs `unsafe` for the FFI and is not published;
  the library stays `#![forbid(unsafe_code)]`.

### Fixed

- `int8::detection::QDetectionPostProcess::dequantize_score`, and so
  `forward`, no longer panics with overflow checks on (debug builds) when the
  score zero point is near the `i32` rails: the subtraction wraps, as the
  other int8 code does where tinymind (C++) is undefined. Results inside the
  C++ contract are unchanged. Found by the differential fuzzer.

### Changed

- Checked against tinymind (C++) v26.2 (`b082c67`), whose changes since
  v26.1 are speed only. Every tinymind (C++) figure in the README, the site
  and `bench/README.md` now comes from its results at that commit: its
  portable dense layers read each input once for four weight rows (#388),
  so its int8 MLP takes 30% fewer cycles than this crate's on the
  Cortex-M4F (and 5% fewer on the Cortex-M7); its faster pointwise and
  strided depthwise kernels (#388) and its one-channel stem convolutions,
  which compute four outputs at a time (#389), take fewer cycles than this
  crate's on the Cortex-M4F for the KWS-shaped CNN (5%), person detection
  (4%), the MobileNetV3 (5%) and the streaming wake word's `step` (14%).
  This crate's stem convolution still takes fewer cycles than the C++'s on
  every board, and it runs the KWS-shaped CNN in 9% fewer cycles than the
  C++'s portable build on the Cortex-M0+ and 19% fewer on the Cortex-M7.
- SECURITY.md: `master` and the latest crates.io release are supported, and
  it says which repository tooling uses `unsafe` and why none of it is
  compiled into the library.

## [0.4.3] - 2026-12-13

### Changed

- `int8::QKMeansAnomalyTrainer::learn` squares each distance term with
  less work (same results): one 32x32 -> 64 multiply on Armv7-M, as
  tinymind (C++) #383 now does, and on ARMv6-M, which has no such multiply,
  one 32-bit multiply of the term's magnitude (at most 65,535, so the square
  fits). On the boards a learning step over 32 features and 8 clusters
  takes 11,450 cycles on the Cortex-M0+ (was 30,241; the C++ 25,550), 2,509
  on the Cortex-M4F (2,729; 2,930) and 1,274 on the Cortex-M7 (1,616;
  2,058).
- The 16x8 convolutions (`int16x8::QConv2D`, `QConv2DPerChannel`) take
  fewer cycles on Armv7-M, with the same results: on every target but
  ARMv6-M, a window of at most 255 taps with zero point 0 (TFLite's int16
  grids) runs two output pixels and two filters per pass, so each tap and
  weight loaded serves two products. Except on ARMv6-M, every 16x8
  requantizer (`int16x8::Requantizer::apply`) rescales an accumulator that
  fits an `i32`, when its multiplier is non-negative and its shift is in
  1..=17, with one 32x32 -> 64 multiply whose high word, after a rounding
  nudge that also carries the zero point, is the result: no 64-bit shift or
  saturation (tinymind (C++)'s `FastRequantizer64`). The 64-bit path is
  kept out of line. On the boards the 16x8 digits model takes 309,392
  cycles on the Cortex-M4F (was 408,880; tinymind (C++) v26.1: 246,343) and
  155,414 on the Cortex-M7 (was 188,965; C++: 147,345); the Cortex-M0+ is
  unchanged (853,464; C++: 673,564).
- In the repository: the NUCLEO-H753ZI's (Cortex-M7) figures are in every
  on-board workload section of `bench/README.md` and the site, from a full
  re-run.
- Checked against tinymind (C++) v26.1 (`TINYMIND_REF` ee0b926), whose
  changes are speed only, in shapes this crate already uses. Every
  tinymind (C++) figure in the README, the site and `bench/README.md` now
  comes from v26.1's own results: its blocked portable kernels take fewer
  cycles than this crate's on the Cortex-M4F for ResNet-8, the digits CNN
  from ONNX and the streaming wake word's whole-window `forward`, are level
  on the MobileNetV3, and on the Cortex-M7 are level with this crate's to
  13% faster on the digits CNN.

## [0.4.2] - 2026-12-12

### Added

- `int8::QGaussianAnomaly`, tinymind (C++) v26.0's full-covariance Gaussian
  anomaly score: the negative log-likelihood of an int8 feature vector under
  its most likely component of a Gaussian mixture with full covariance
  matrices, in Q8 nats, with integer arithmetic only. Each component stores
  the lower triangle of its whitening matrix (the inverse Cholesky factor)
  as int16 under one power-of-two scale, so the const parameter `W` is
  `F * (F + 1) / 2`, and an int32 offset per row, which keeps the mean off
  the int8 grid. Unlike `QDiagGaussianAnomaly` it sees a sample whose
  features stay in range but no longer move together.
  `int8::calibration::build_gaussian_anomaly` builds the tables from a float
  fit (for example scikit-learn's `GaussianMixture` with
  `covariance_type="full"`), with a regularization added to every variance;
  it returns `None` for a covariance that is not positive definite. Checked
  against tinymind (C++) on random and built tables; on the boards the score
  over 32 features takes 5,332 cycles on the Cortex-M4F (the C++ 5,683),
  12,039 on the Cortex-M0+ (12,153) and 2,501 on the Cortex-M7 (2,417).

- Both importers take `row_stream=` (TFLite CLI `--row-stream [N]`),
  tinymind (C++) v26.0's row-streamed stage: the model's first `N`
  convolutions, depthwise and pointwise convolutions and pools (or, with
  `True`, the stage length whose arena is smallest) run one output row at a
  time, each of their outputs but the last kept only in a window of the rows
  the next layer's next band reads, so those activations never exist in
  full. The planner, window sizes and refusals are tinymind (C++)'s code
  generator's, unchanged, and `ARENA_BYTES` equals its `kModelArenaSize`
  (the ONNX test models `pools` 924 to 672 bytes, `cnn` 400 to 124); the
  outputs are bit for bit the model's without a stage. No library type is
  added: the module runs each layer as single-row bands, as `overlap=` does.
- In the repository: the board benchmark runs on a third board, the
  NUCLEO-H753ZI (Cortex-M7 at 400 MHz, `bench/run.sh h753`), where every
  workload's output hash matches; CI builds each of its images. Most
  workloads take about half the F411's cycles, and fewer than
  tinymind (C++)'s portable build on every inference model.
- In the repository: `tools/import_tflite/mlperf.py person` and the board
  benchmark's `person`, `person-all` and `person-rows` workloads, TFLite
  Micro's person detection model through the TFLite importer under the
  default, `overlap="all"` and row-streamed arena plans, as tinymind (C++)
  v26.0's person benchmark: every plan gives tinymind (C++)'s output hash on
  the host, the Cortex-M4F and the Cortex-M7. On the Cortex-M4F the default
  plan takes 32,066,794 cycles, 33% fewer than tinymind (C++)'s portable
  build, and the row-streamed one needs 21,776 bytes of RAM, a quarter of
  TFLite Micro's, for 8.3% more cycles.

### Changed

- The `vibration_anomaly` example adds the full-covariance Gaussian as a
  fourth detector (columns `fullcov_score` and `fullcov_threshold` in
  `vibration_anomaly.csv`, rows `fullcov` in the summary) and takes the
  machine's seed as an optional second argument, as tinymind (C++) v26.0's
  example does. On the default machine it keeps 83.9% of the imbalance
  fault's frames in alarm, against 69.1% for the diagonal Gaussian.

- The tree importer's generated `quantize_features` makes no float
  comparison: it takes the rounding's sign from the bits of the value and
  clamps the truncated integer, with the same result as before for every
  `f32` input. One sample of the example's 13 features takes 34% fewer
  cycles on a Cortex-M7 (716 to 472), 16% fewer on the Cortex-M4F and 17%
  fewer on the Cortex-M0+. Regenerate a module to take it.
- Checked against tinymind (C++) v26.0 (`TINYMIND_REF` dddd061).

## [0.4.1] - 2026-12-10

### Added

- The TensorFlow Lite importer reads models compressed by TFLite Micro's
  compression tool (LUT method, `TFLM_DECODE` operators), as tinymind (C++)
  v25.0's does: every compressed constant is decoded on the host, as TFLite
  Micro decodes it, and a convolution, depthwise or dense layer whose
  weights were compressed runs palettized at the tool's index width, so its
  weights take the bytes of TFLite Micro's compressed tensors and its outputs
  are TFLite Micro's on the compressed model. `--decode-luts`
  (`lut_palettes=False`) stores the decoded int8 weights instead (more flash,
  but those convolutions may then overlap their input in the arena).
  `test_import_tflite.py` checks four compressed models against
  tinymind (C++)'s importer and TensorFlow Lite Micro.
- FOMO centroid detection, from tinymind (C++) v25.0 (`int8::QFomoDecoder`,
  `QFomoWorkspace`, `QFomoDetection`, `fomo_to_pixels`): turns a per-cell
  class map into objects. Each cell takes its best foreground class when that
  score reaches a threshold; cells of one class that touch (4- or
  8-connected) form one object with its class, best score, cell count and
  score-weighted centroid, the strongest kept first. Integer arithmetic,
  a caller-owned work space, no recursion. `tests/fomo_sweep.rs` checks it
  against tinymind (C++)'s, bit for bit.
- Both importers take FOMO models, whose last softmax runs over each grid
  cell's classes, and `fomo=N` (the TFLite importer's `--fomo N`) also writes
  `FomoDecoder` and `FomoWorkspace` for the model's grid.
  `test_import_tflite.py` checks a FOMO model against tinymind (C++)'s
  importer, TensorFlow Lite Micro and tinymind (C++)'s Python mirror of the
  decoder; `tests/onnx_layers_golden.rs` checks two ONNX ones against
  tinymind (C++)'s code generator.
- Example `tflite_fomo_digits_int8`, the port of tinymind (C++)'s: a FOMO
  model from a `.tflite` file finds digits in 600 scenes of 32 x 32 pixels
  as centroids, every output equal to TensorFlow Lite Micro's (precision
  0.963, recall 0.955 at probability 1/2), byte for byte with the C++
  example (`tests/tflite_fomo_digits_golden.rs`). Needs Rust 1.88, as the
  other generated-model examples.
- TensorFlow Lite Micro's micro_speech audio front end, from tinymind (C++)
  v25.0 (`int8::microfrontend`): `QMicroFrontend` turns each frame of 16 kHz
  audio into int8 (or int16) log filterbank features, bit for bit as TFLite
  Micro's audio preprocessor, configured by a `QMicroFrontendConfig`:
  window, auto-scaled int16 real FFT, energy, mel filterbank, square root,
  spectral-subtraction noise reduction, PCAN gain control and log scaling,
  each step also public on its own (`signal_window`,
  `signal_fft_auto_scale`, `QSignalRfft16`, `signal_energy`,
  `QSignalFilterBank`, `signal_sqrt32`, `signal_sqrt64`,
  `signal_spectral_subtraction` with `QSignalNoiseReductionParams`,
  `signal_pcan_gain`, `signal_pcan_shrink`, `signal_pcan`, `signal_log32`,
  `signal_filter_bank_log`, and the int8 mapping `QSignalInt8Output`).
  `int8::calibration::build_signal_rfft_twiddles` builds the FFT's
  tables. `tests/microfrontend_sweep.rs` checks every step and the whole
  front end against tinymind (C++)'s, bit for bit.
- `tools/import_tflite/tinymind_import_frontend.py`, the port of
  tinymind (C++)'s audio front end importer (its parser unchanged): reads a TFLite
  Micro audio preprocessor model and writes a Rust module with the front
  end's tables and configuration. `test_import_frontend.py` checks five
  generated preprocessors and the micro_speech one against tinymind (C++)'s
  importer and `QMicroFrontend` and TensorFlow Lite Micro.
- Example `tflite_micro_speech_int8`, the port of tinymind (C++)'s: TFLite
  Micro's micro_speech keyword spotter, the front end and the keyword model
  imported from its two `.tflite` files, on TFLite Micro's four test
  recordings and a five-second stream; every feature and score equal to
  TensorFlow Lite Micro's, byte for byte with the C++ example
  (`tests/tflite_micro_speech_golden.rs`). The recordings are in `data/`
  (Apache-2.0, see `NOTICE`), left out of the published crate. Needs Rust
  1.88, as the other generated-model examples.
- Uncertainty gating for int8 and int16 classifiers, from tinymind (C++)
  v25.0 (`int8::uncertainty`): decide from a model's own output whether to
  act on a prediction or to abstain. Single-frame scores
  (`margin_uncertainty`, `max_prob_uncertainty`, for any
  `UncertaintyValue`), a score histogram with its split-conformal threshold
  (`QScoreHistogram`, counts of any `ScoreCount`), a streaming quantile
  (`QStreamingQuantile`), an abstention gate (`QAbstentionGate`), the
  integer helpers `log2_q16`, `entropy_q16`, `jensen_shannon_q16`,
  `cosine_drift_q16` and `sigmoid_q16`, and `QTemporalUncertainty`, which
  scores each frame of a stream from four features (`QTemporalScores`:
  divergence and feature drift against the frames 1, 2 and 4 back, class
  flips, confidence) through a logistic combiner with Q12 weights.
  `tests/uncertainty_sweep.rs` checks them against tinymind (C++)'s, bit
  for bit.
- `uncertainty=` in both importers (`--uncertainty` for the TFLite
  importer's command line): the module also gets `model_uncertainty`, the
  output's score (the largest probability after a softmax, the logit margin
  otherwise), as tinymind (C++)'s importers write `modelUncertainty`.
- `tools/uncertainty`, the port of tinymind (C++)'s combiner fitter (its
  integer mirror of the tracker and its fit unchanged), writing the weights
  as a Rust module; `test_uncertainty.py` checks the mirror against the Rust
  tracker.
- `onnx_digits_int8 --uncertainty-train` and `--uncertainty`, the C++
  example's uncertainty study: three scores flagging the int8 model's wrong
  predictions on a simulated camera stream of the test digits, with and
  without drift, byte for byte with the C++ example; the temporal score's
  combiner (`examples/common/onnx_digits_uncertainty_combiner.rs`) refitted
  by `tools/uncertainty/example_digits.py` from this port's frames to
  tinymind (C++)'s weights.

### Fixed

- The published package now includes `data/LICENSE-APACHE-2.0`, the license
  of the micro_speech example's generated modules (TensorFlow Lite Micro's
  models, Apache-2.0), which the package ships.

## [0.4.0] - 2026-12-06

### Added

- Test-time adaptation of int8 convolutions, from tinymind (C++) v24.0
  (`QTtaCalibrator`, `QTtaAdapter`, `QTtaTargets`, `TtaLayer`): forward-only
  and integer-only (FORGE). The calibrator measures each channel's
  accumulator statistics on clean frames; on the device the adapter keeps
  running ones and folds the correction into the requantizers and biases a
  copy of the layer runs on. `tests/tta_sweep.rs` checks it against
  tinymind (C++)'s, bit for bit.
- Both importers write adaptive models (tinymind (C++) v24.0's `adapt=` and
  `adapt_pixel_step=`; the TFLite importer's `--adapt LAYER[,LAYER...]` and
  `--adapt-pixel-step N`): the named convolution and depthwise layers adapt
  to a drifting input at test time through `QTtaAdapter`. The module gets
  `calibrate` (a `forward` that measures the adapted layers on clean
  frames), `calibration_targets`, `init_adaptation`, `reset_adaptation` and
  `forward_adapted`, which observes the frame or not, so a device can
  observe one frame in N. `tests/onnx_adapt_golden.rs` checks five such
  modules against tinymind (C++)'s generated `forwardAdapted()`, every
  adapter's state after every frame.
- The `onnx_digits_int8` example checks the int8 model with its
  convolutions and depthwise layer adapted, and with `--drift` measures it
  under 20 simulated sensor drifts and a growing one, as tinymind (C++)'s
  example does (byte for byte): 92.0% averaged over the drifts as shipped,
  96.6% adapted.
- TensorFlow Lite's sequence layers, from tinymind (C++) v24.0:
  `int8::QLstmSequence` (`QLSTMSequence`), the integer
  UNIDIRECTIONAL_SEQUENCE_LSTM a Keras LSTM converts to, computed as
  TensorFlow Lite Micro computes it (gate pre-activations in Q3.12, TFLite
  Micro's int16 sigmoid and tanh, an int16 cell state, an optional cell
  clip), over a whole sequence (`forward`) or one step (`step`); and
  `int8::QSvdf` (`QSVDF`), the SVDF layer of keyword-spotting models, whose
  history the caller keeps between frames in an `i8` or `i16` state
  (`int8::SvdfState`; an `i8` state wraps as TensorFlow Lite Micro's does).
  `tests/sequence_sweep.rs` checks both against the C++ on random layers.
- `int8::QSlice` (tinymind (C++)'s `QSlice`, `cpp/qlayout.hpp`): one slice
  along an axis, as TensorFlow Lite's SLICE, STRIDED_SLICE and SPLIT take
  one.
- `int8::weight_blob::read_i16s` and `i16_array` (C++ `readInt16s`), for an
  SVDF's int16 time weights in a weight blob.
- The TensorFlow Lite importer takes Keras LSTMs (UNIDIRECTIONAL_SEQUENCE_LSTM
  with the STRIDED_SLICE and SLICE ops around it) and SVDF layers, as
  tinymind (C++) v24.0's does. A model with an SVDF is stateful: its module
  has a `State` the caller owns, passed to `forward`, `forward_with_hook` and
  `forward_layer`, and a `reset` that writes TensorFlow Lite Micro's initial
  state. Weight blobs cover both layers. `test_import_tflite.py` checks two
  LSTM and five SVDF models, and their blob forms, against tinymind (C++)'s
  importer and TensorFlow Lite Micro.
- TensorFlow Lite's elementwise operators, from tinymind (C++) v24.0:
  `int8::QSub` and `int8::QSubBroadcast` (SUB, with `QAdd`'s fields and
  parameters; the broadcast operand on either side), `int8::QMinMaxBroadcast`
  (MAXIMUM, MINIMUM), `int8::QReduceMax` and `int8::QArgMax` (REDUCE_MAX,
  ARG_MAX along an axis, the first maximum winning a tie) and `int8::QPRelu`
  (PRELU, one slope per channel, per element or for the whole tensor);
  `QSub`, `QSubBroadcast`, `QMinMaxBroadcast` and `QPRelu` also run in
  place. `QPad2D` gained two defaulted parameters, the channels to pad at
  the front and back, and `forward_channels` (PAD and PADV2 along the
  channels); `forward` is unchanged. `tests/elementwise_sweep.rs` checks them
  against the C++.
- The TensorFlow Lite importer takes SUB, MAXIMUM, MINIMUM, LEAKY_RELU,
  PRELU, PAD and PADV2 (height, width and channels, PADV2's constant value),
  REDUCE_MAX and ARG_MAX, as tinymind (C++) v24.0's does; `test_import_tflite.py` checks two models of
  them, and their blob and palettized forms, against tinymind (C++)'s
  importer and TensorFlow Lite Micro.
- TensorFlow Lite's layout operators, from tinymind (C++) v24.0:
  `int8::QTranspose` (TRANSPOSE, any permutation of four dimensions),
  `int8::QResizeNearest2D` (RESIZE_NEAREST_NEIGHBOR, by row and column index
  tables), `int8::QResizeBilinear2D` (RESIZE_BILINEAR, TensorFlow Lite's
  integer kernel with `align_corners` or `half_pixel_centers`) and
  `int8::QBatchMatMul` (BATCH_MATMUL, either operand transposed or shared
  by every batch). `tests/layout_sweep.rs` checks them against the C++.
- The TensorFlow Lite importer takes RESIZE_NEAREST_NEIGHBOR,
  RESIZE_BILINEAR, SPLIT, SPLIT_V, TRANSPOSE and BATCH_MATMUL (of two
  activations or by a constant), as tinymind (C++) v24.0's does;
  `test_import_tflite.py` checks two models of them, and their blob and
  palettized forms, against tinymind (C++)'s importer and TensorFlow Lite
  Micro.
- The ONNX importer takes `Sub`, `Max`, `Min`, `PRelu`, `LeakyRelu`, `Pad`,
  `Resize` (nearest, with ONNX Runtime's own indices, and bilinear),
  `Split`, `Slice`, `Transpose`, `MatMul` of two activations, `ReduceMax`
  and `ArgMax`, as tinymind (C++) v24.0's does, in the arena form;
  `tests/onnx_layers_golden.rs` checks seven models of them (three in
  weight-blob form too) against tinymind (C++)'s code generator, layer by
  layer. An arena layer may now read a tensor of the same size but another
  shape (a channel slice read by a convolution or a concatenation), as the
  C++ does.
- Both importers take tinymind (C++) v24.0's `overlap=` and
  `overlap_band_rows=` (the TFLite importer's `--no-overlap`,
  `--overlap-all` and `--overlap-band-rows N`): with `overlap="all"`
  depthwise and pointwise layers may also write their output over an input
  that dies with them, run in bands of that many output rows, for a smaller
  arena at some cost in time.

- In the repository: the board benchmark's `tta` workload (tinymind (C++)'s
  on-board test-time adaptation benchmark: the adaptive digits model
  calibrated on the board, then adapted to drifted digits; `tta-small` on the
  L031), checked on the host by `tests/tta_bench.rs`, and the on-board cost
  of overlapped layers (`bench/README.md`, `docs/benchmarks.md`).

### Changed

- The importers' arena modules now let a convolution or pool write its
  output over an input that dies with it, as tinymind (C++) v24.0's
  generator does by default, so `ARENA_BYTES` may shrink (never grow) and
  equals the C++ model's `kModelArenaSize` again. Such a layer runs in bands
  of output rows, each the layer's own kernel over two separate slices of
  the arena, so the outputs are unchanged, bit for bit. `overlap=False`
  (`--no-overlap`) keeps the previous plan.
- `QPad2D`'s two new const parameters (above) have defaults, so existing
  code compiles unchanged, but a new type parameter is not a pure addition
  under semver, so this release is 0.4.0 rather than 0.3.14.

## [0.3.13] - 2026-12-03

### Changed

- `QDetectionPostProcess` takes about a fifth fewer cycles on a Cortex-M4F
  (fast form 134,601 -> 107,082, regular 137,530 -> 111,942, SSD MobileNet
  v1 shape 6,273,200 -> 4,873,167 on the board benchmark) and 0.6% more on a
  Cortex-M0+: the lookup of an already decoded box, which the non-maximum
  suppression makes for every candidate against every kept box, is always
  inlined now, with the decode itself kept out of line. Whether LLVM inlined
  it had depended on the calling code. Outputs are unchanged. The 0.3.12
  notes put the whole Cortex-M4F gap to tinymind (C++) down to Rust's
  software double routines; they were half of it. The rest is still
  theirs: the Rust now takes 42% (fast), 26% (regular) and 33% (SSD) more
  cycles than tinymind (C++), and with the GCC toolchain's double routines linked instead (libgcc's
  object files passed to the linker, `docs/benchmarks.md`) 6% more, 4.4%
  fewer and 4.2% more.

## [0.3.12] - 2026-12-02

### Added

- TFLite Micro's int16 LOGISTIC and TANH (tinymind (C++) v22.0's
  `qSigmoidInt16`, `qTanhInt16`): `int16x8::sigmoid_int16` and
  `int16x8::tanh_int16`, with `int16x8::calibration::build_sigmoid_int16_params`,
  `build_tanh_int16_params` and `build_sigmoid_int16_table`; and TFLite
  Micro's int16 softmax, `int16x8::QSoftmax::forward_micro` (its reciprocal
  table, built in float, differs from TFLite's in two entries), with
  `int16x8::calibration::build_softmax_micro_luts`. `tests/int16_micro_sweep.rs`
  checks them against the C++ over every int16 input and on tinymind (C++)'s
  TFLite Micro golden.
- 16x8 average pooling, `int16x8::QAvgPool2D` (optionally padded) and
  `int16x8::QGlobalAvgPool2D` (C++ `QAvgPool2D` / `QGlobalAvgPool2D` with
  int16 storage and an int32 sum), and `int16x8::acc32`: the 16x8 dense,
  convolution and depthwise layers with `i32` biases and accumulators and
  `Requantizer32`, as TFLite Micro runs a 16x8 model whose file holds int32
  biases. `tests/int16x8_sweep.rs` checks them against the C++.
- On-device training of a frozen int8 network, `int8::train` (tinymind (C++)
  v23.0's `cpp/qtrain.hpp`): backward passes (`input_deltas`) and SGD steps
  on the biases (`update_biases`) and on all or chosen output channels'
  weights (`update_weights`) as associated functions of `QDense`,
  `QDensePerChannel`, `QPointwiseConv2D`, `QPointwiseConv2DPerChannel`,
  `QConv2D`, `QConv2DPerChannel` and `QDepthwiseConv2D`; delta passes for
  `QMaxPool2D`, `QAvgPool2D` and `QGlobalAvgPool2D`; the masks
  `mask_saturated_deltas`, `mask_saturated_deltas_per_channel` and
  `mask_clamped_deltas`; `QTrainScales`; and `TrainValue`, the sealed trait
  over the delta types (`f32`, `f64`, `QValue`, `QValueRoundUp`).
  `tests/qtrain_sweep.rs` checks every pass against the C++ in four value
  types.
- `QValueRoundUp<S, FRAC>`: `QValue` with tinymind (C++)'s `RoundUpPolicy`,
  whose multiply rounds to nearest (ties up) instead of flooring; the
  training code tinymind (C++) generates uses Q12.20 in this form
  (`QValueRoundUp<i32, 20>`). Every other operation is `QValue`'s.
- `QValue::mul_int` (C++ `QValue * int`): multiply by a whole number,
  exact, then wrapped to the storage width.
- Detection post-processing, `int8::detection` (tinymind (C++) v22.0's
  `cpp/qdetection.hpp`): `QDetectionPostProcess` (TensorFlow Lite's
  `TFLite_Detection_PostProcess` with TensorFlow Lite Micro's results, fast
  and regular non-maximum suppression), `QDetectionParams`,
  `QDetectionScratch`, `QDetections`, `QDetectionBox`, and the host builders
  `int8::calibration::build_detection_center_table`,
  `build_detection_half_size_table` and `detection_score_threshold`.
  `tests/detection_sweep.rs` checks it against the C++ on tinymind (C++)'s
  TensorFlow Lite Micro golden and random cases.
- The TFLite importer imports 16x8 models (int16 activations, int8
  weights, int64 or int32 biases) as tinymind (C++) v22.0's does, bit-exact
  with TensorFlow Lite Micro: `int16x8` layers on the model's own grids,
  `int16x8::acc32` for int32 biases, `sigmoid_int16` / `tanh_int16` and
  `QSoftmax::forward_micro`. `tools/import_tflite/test_import_tflite.py`
  checks four 16x8 models against the C++ importer (every layer) and TFLite
  Micro.
- Both importers write GELU (tinymind (C++) v22.0's Gelu record: exact or
  the tanh approximation, a 256-entry int8 table as TensorFlow Lite's int8
  GELU kernel builds it; ONNX opset 20). Two ONNX test models (`gelu`,
  `gelu_qop`) run through `tests/onnx_layers_golden.rs` against the code
  generator of tinymind (C++), in weight-blob form too, and the TFLite
  importer's test adds a GELU model.
- The TFLite importer imports SSD detectors ending in
  `TFLite_Detection_PostProcess` (tinymind (C++) v22.0's): the module's last
  layer is an `int8::detection::QDetectionPostProcess` and `forward` returns
  its `QDetections`, with the detection scratch passed by the caller; heads
  joined along the anchors are supported. `test_import_tflite.py` checks two
  detectors (fast and regular NMS) against tinymind (C++)'s importer and
  TFLite Micro, detection for detection.
- `int8_on_device_training` example, a port of tinymind (C++) v23.0's: the
  int8 digits CNN adapted on the device to a new sensor (blur, black level
  and gain, then also a one-pixel move) from 1 to 10 labelled digits per
  class, six ways (head, biases, biases and head, a sparse update, the last
  two layers, every bias through the residual block), in `f32` and in
  Q12.20, through twelve trainable modules from the ONNX importer. Its
  stdout and CSVs equal the C++ example's byte for byte.
- Both importers write trainable models (tinymind (C++) v23.0's
  `trainable=`; the TFLite importer's `--train LAYER=WHAT` and
  `--train-value-type`): the named dense, convolution and depthwise layers'
  biases, weights or channels live in a `Trainable` that `forward` reads,
  and `backward` takes one SGD step through `int8::train` from the logits'
  deltas (`cross_entropy_deltas` for a softmax model), in `f32`, `f64` or a
  `QValueRoundUp`, with tinymind (C++)'s plan of the arena and the delta
  scratch. `Trainable::new` is a `const fn` (a `static` can hold the
  params) and `reset` restores the shipped values in place.
  `tests/onnx_train_golden.rs` checks six cases against the code generator
  of tinymind (C++), step by step.
- In the repository: the board benchmark's `detect` / `detect-ssd` and
  `train` / `train-q` workloads (tinymind (C++)'s tier1 detection and
  training groups), with tinymind (C++)'s hashes on both boards: detection
  in 134,601 cycles (192 anchors, fast NMS) on the Cortex-M4F and 649,525
  on the M0+, the SSD shape in 62.7 ms on the M4F; the digits CNN's
  training `forward` in 310,822 cycles on the M4F, 29% fewer than the
  C++'s, and its `backward` from 40,040 (biases, Q12.20) to 278,735
  cycles. Detection takes 1.5 to 1.8 times tinymind (C++)'s cycles on the
  M4F (software double arithmetic) and on the M0+ only the biases-only
  training method fits the 8 KB of RAM.

### Changed

- Checked against tinymind (C++) v23.1 (`TINYMIND_REF` f581b97), whose
  headers build without two g++ 15 false-positive warnings and whose
  training passes skip an out-of-range channel in a channel list, as
  `int8::train` already did. The ONNX
  and TFLite importers' copies of tinymind (C++)'s parsers, flatbuffer reader
  and code-generator helpers follow v23.0, so they parse its new records
  (GELU, 16x8 TFLite models, TFLite's SSD detection post-processing), and
  their Rust back end writes all three.

## [0.3.11] - 2026-12-01

### Added

- The general int8 convolution, `int8::QConv2DGeneral` (tinymind (C++)
  v21.0's `QConv2DGeneral`, TFLite Micro's CONV_2D with dilation and groups):
  dilated, grouped, and depthwise with a depth multiplier.
- The transposed int8 convolution, `int8::QConvTranspose2D` (C++
  `QConvTranspose2D`, TFLite's TRANSPOSE_CONV and ONNX's ConvTranspose), into
  an output of any size: it gathers what TFLite Micro scatters, so it needs
  no scratch buffer.
- Padding for `int8::QMaxPool2D` and `int8::QAvgPool2D`: four more const
  parameters, `PT`, `PB`, `PL` and `PR`, defaulting to 0, so existing code
  compiles and runs as before. A padded tap is no tap: TFLite's SAME pooling
  and ONNX's padded pools with `count_include_pad = 0`.
- `int8::QAddBroadcast` and `int8::QMulBroadcast` (C++ `QAddBroadcast`,
  `QMulBroadcast`): addition and multiplication with the second operand a
  scalar or one value per channel, repeated over the first (an Add or Mul of a
  constant, a squeeze-and-excite gate), with in-place forms.
- `int8::QMul::forward_in_place` and `forward_in_place_b`, as `QAdd` has.
- `int8::QConcatSlice` and `int8::QConcatSliceRequantized` (C++
  `QConcatSlice`, `QConcatSliceRequantized`): a channel concatenation of any
  number of inputs, one slice per input, each copied or rescaled.
- `int8::Tensor::LEN`, the element count of a tensor type (the trait is
  sealed, so this adds no requirement on users).
- Sweeps against the C++ for all of these (`tests/conv_general_sweep.rs`,
  `tests/broadcast_sweep.rs`, also run on Cortex-M by `bench/`), Kani proofs
  that they never panic, and their configurations in the no-panic image.
- Palettized int8 weights (tinymind (C++) v21.0's `cpp/qpalette.hpp`, TFLite
  Micro's LUT compression): `int8::QDensePalettized`,
  `int8::QConv2DPalettized` and `int8::QDepthwiseConv2DPalettized` hold each
  weight as a 1- to 7-bit index into a table of int8 values (`int8::Palette`:
  one table per output channel or one for the tensor), and compute exactly
  what the int8 layers compute on the decoded weights. With
  `int8::pack_palette_indices`, `int8::palette_index`,
  `int8::palette_packed_bytes` and `int8::PALETTE_DECODE_MAX_WEIGHTS`.
  Checked against the C++ by `tests/palette_sweep.rs` (also on Cortex-M),
  with Kani proofs and the no-panic image.
- The ONNX importer's `palette_bits` and `palette_per_channel` options write
  every weight layer palettized, clustered after training by
  tinymind (C++)'s exact 1-D k-means (copied unchanged). `onnx_digits_int8` runs a
  fourth model, the int8 model with 3-bit palettized weights (97.33% for
  1,678 weight bytes), byte-identical with the C++ example's output.
- Padding for `int16x8::QMaxPool2D`: four more const parameters, `PT`,
  `PB`, `PL` and `PR`, defaulting to 0 (as for the int8 pools in this
  release), checked against tinymind (C++)'s int16 `QMaxPool2D` by
  `tests/int16x8_sweep.rs`.
- The ONNX importer writes the layers of tinymind (C++) v21.0: dilated,
  grouped and depth-multiplier convolutions (`QConv2DGeneral`), transposed
  convolutions (`QConvTranspose2D`), padded and `ceil_mode` max and average
  pools, additions and multiplications of a broadcast or constant operand
  (`QAddBroadcast`, `QMulBroadcast`) and element-wise multiplications
  (`QMul`), channel concatenations of any number of maps (`QConcatSlice`,
  `QConcatSliceRequantized`), and hard-swish and hard-sigmoid tables, in the
  default and the arena form, as tinymind (C++)'s code generator writes them.
  With `activation_bits=16` it writes padded max pools too.
  `tests/onnx_layers_golden.rs` checks every layer's output of six such
  models (one with int16 activations), and their arena and weight bytes
  (`WEIGHT_BYTES` counts a constant operand, as `kModelWeightBytes` does),
  against the C++ generator's.
- The TFLite importer takes the operators of tinymind (C++) v21.0's:
  dilated, grouped and depth-multiplier `CONV_2D` and `DEPTHWISE_CONV_2D`
  (with the `SPACE_TO_BATCH_ND` / `BATCH_TO_SPACE_ND` pair Keras writes for a
  dilated one), `TRANSPOSE_CONV`, element-wise `MUL`, `ADD` and `MUL` with a
  constant or broadcast channel operand, `CONCATENATION` along the channels,
  `HARD_SWISH`, and SAME (padded) max and average pools.
- The `tflite_mobilenet_v3_int8` example, a port of tinymind (C++)'s: a
  scaled-down MobileNetV3 (30 layers: hard-swish, two squeeze-excite gates,
  stride-2 and 5x5 depthwise convolutions, a residual add) imported from that
  example's `.tflite` file, in a 2,688-byte arena. All 17,970 outputs equal
  TensorFlow Lite Micro's, and its output files, the squeeze-excite gates its
  hook records among them, are byte-identical to the C++ example's
  (`tests/tflite_mobilenet_v3_golden.rs`). Needs Rust 1.88, as the other
  arena examples.
- Weight blobs (tinymind (C++) v21.0's `cpp/qweightblob.hpp`), the module
  `int8::weight_blob`: the format (magic, version, a layout hash of the
  architecture, CRC-32s of header and payload, the fields at 4-byte offsets;
  `WEIGHT_BLOB_MAGIC`, `WEIGHT_BLOB_FORMAT_VERSION`,
  `WEIGHT_BLOB_HEADER_SIZE`), `check_weight_blob` returning a
  `WeightBlobHeader` or a `WeightBlobError`, `payload`, `crc32` and
  `crc32_update`, the field decoders a generated binder calls (`read_i32`,
  `read_i32s`, `read_i8`, `read_f32`, `read_u8s`, `read_requantizer`,
  `read_requantizers`, `i32_array`, `u8_array`, `requantizer_array`,
  `view_i8`), and `blob_from_bytes`, which turns an `include_bytes!` into the
  `&[i8]` a module binds. Checked against the C++ by
  `tests/weight_blob_sweep.rs`, with Kani proofs and the no-panic image.
- The importers' weight-blob option (`weights_blob`, `blob_path`,
  `model_version`, `write_weights_blob`; the TFLite importer's
  `--weights-blob`, `--blob`, `--blob-for`, `--model-version`): a module with
  no trained value in it, whose `bind_weights(&blob)` checks a blob and fills
  its `Params` (the int8 arrays borrowed from the blob in place) and whose
  `forward` takes them, and the blob. Field list, offsets and layout hash
  are tinymind (C++)'s code generator's (copied unchanged), so blobs are
  byte-compatible both ways: the digits example binds tinymind (C++)'s own
  committed blobs, and every blob the tests write is the C++ writer's, byte
  for byte. `onnx_digits_int8` prints the C++ example's weight-blob lines
  (same logits on all 1,797 digits; a corrupted update refused; the QAT
  update at 97.11%), and the board benchmark gains the blob workload:
  binding takes 78,732 cycles on the Cortex-M4F, the bound model 335,057
  (tinymind (C++)'s scalar build: 72,502 and 478,564).
- The TFLite importer's `--palette-bits N` and `--palette-per-tensor`
  options (`palette_bits`, `palette_per_channel`), as tinymind (C++)'s
  importer has them.
- On the boards (`bench/`): the palettized digits model on both, and the
  MobileNetV3 on the F411 (it needs more than the L031's 32 KB of flash),
  each giving tinymind (C++)'s output hash (for the MobileNetV3, TFLite
  Micro's): 335,273 and 792,859 cycles for the palettized model, 30% and 4%
  fewer than tinymind (C++)'s scalar build, and 1,275,193 for the
  MobileNetV3 on the F411, 10% fewer.

### Changed

- A depthwise layer with one output pixel per channel (its window covers
  the input, as every depthwise layer of a streaming `step` has) takes the
  input zero point off each input instead of folding it into the bias, which
  read every weight a second time (tinymind (C++) v21.0, #326). Same results;
  the MLPerf Tiny streaming wake word `step` went from 285,102 to 274,092
  cycles on the Cortex-M4F, and every other board image compiles to the same
  code.
- The palettized layers decode faster: eight indices at a time from the
  bytes that hold them, through a copy of the channel's table, and a dense
  row of up to `PALETTE_DECODE_MAX_WEIGHTS` inputs is decoded onto the stack
  and summed by the int8 kernel. On the F411 the digits model's 2,560-weight
  dense layer went from 68,181 to 33,588 cycles; the results are unchanged.

- Checked against tinymind (C++) v21.0 (`TINYMIND_REF` 63aa6bb): every
  comparison is unchanged. The ONNX and TFLite importers' copies of the
  parsers, flatbuffer reader and code-generator helpers of tinymind (C++)
  follow v21.0, and the Rust back end writes every record they produce.

## [0.3.10] - 2026-11-28

### Added

- A TFLite importer, `tools/import_tflite/tinymind_import_tflite.py` (in the
  repository, not the published crate), ported from tinymind (C++) v20.0's
  `apps/import_tflite`: an int8 `.tflite` model, as TFLiteConverter writes it
  with full-integer quantization, becomes a Rust module in one activation
  arena planned by tinymind (C++)'s planner, `forward(&input, &mut arena)`
  (`--no-arena`: local buffers). Every constant is derived as TensorFlow Lite
  for Microcontrollers' kernels derive it, so the module computes TFLite
  Micro's outputs bit for bit. It takes CONV_2D, DEPTHWISE_CONV_2D,
  FULLY_CONNECTED, ADD, MAX_POOL_2D, AVERAGE_POOL_2D, MEAN over height and
  width, SOFTMAX, LOGISTIC, TANH, RELU, reshapes, the fused activations RELU,
  RELU6 and RELU_N1_TO_1, and float inputs and outputs behind QUANTIZE /
  DEQUANTIZE. Its flatbuffer reader (numpy only, no TensorFlow) and parser are
  tinymind (C++)'s, unchanged; the ONNX importer's Rust back end writes the
  module, and now also runs those records' clamps, average pools, MEAN,
  softmax beta and tables.
- The `tflite_digits_int8` example, a port of tinymind (C++)'s: a residual
  int8 CNN trained in Keras, from the `.tflite` file that example commits,
  in a 1,536-byte arena. All 17,970 outputs on the UCI optical digits test set
  equal TFLite Micro's, and the output files are byte-identical to the C++
  example's. Needs Rust 1.88, as `onnx_digits_int8` does.
- Streaming, ported from tinymind (C++) v20.0's code generator: the TFLite
  importer's `--streaming` writes `step(&frame, &mut state, &mut arena)`,
  which runs a model over a window of frames one new frame per call, keeping
  in a caller-owned state the last frames each layer still needs; from
  `RECEPTIVE_FRAMES` frames after `reset` on, its output is the whole-window
  model's for the window ending at that frame, bit for bit.
- Every arena module (TFLite and ONNX importers) now has a `Hook` trait,
  called by `forward_with_hook` / `step_with_hook` around every layer with
  its output and grid (`LAYER_OUTPUT_SIZES`, `LAYER_OUTPUT_SCALES`,
  `LAYER_OUTPUT_ZERO_POINTS`), and, outside streaming modules,
  `forward_layer`, which runs one layer (`INPUT_LAST_READER`: the last layer
  that reads the input).
- In the repository: the board benchmark's `mlperf-sww` workload and
  `tools/import_tflite/mlperf.py sww`, the MLPerf Tiny streaming wake word
  model through the TFLite importer, with tinymind (C++)'s output hash both
  ways: on the Cortex-M4F 3,554,643 cycles over a window and 285,102 per
  `step`, 35% and 18% fewer than tinymind (C++)'s portable build. Verified
  against tinymind (C++) v20.0 (`TINYMIND_REF` dd53070).
- The `tflite_streaming_int8` example, a port of tinymind (C++)'s: a 1D CNN
  that detects a bearing fault in a machine's vibration, from the `.tflite`
  file that example commits, run with `forward` over whole windows and with
  `step` one 20 ms frame at a time (16-byte frame, 24-byte arena, 560 bytes of
  state). All 1,536 outputs of each equal TFLite Micro's, and the output files
  are byte-identical to the C++ example's. Needs Rust 1.88.

### Changed

- A faster `QPointwiseConv2D` / `QPointwiseConv2DPerChannel` on a single
  pixel with 32 or more input channels, same results: the input minus its
  zero point is widened once and four filters run per pass. A streaming
  model's `step` is mostly such layers: the MLPerf Tiny streaming wake word
  model's `step` went from 386,669 to 285,102 cycles on the Cortex-M4F, 18%
  fewer than tinymind (C++)'s portable build.
- The MLPerf benchmark translator is now
  `tools/import_tflite/tflite_translator.py` (it was
  `tinymind_import_tflite.py`, the name tinymind (C++)'s importer, ported
  above, uses).

## [0.3.9] - 2026-11-25

### Added

- `int8::QDenseInt4`, `int8::QConv2DInt4` and `int8::QDepthwiseConv2DInt4`,
  ported from tinymind (C++)'s `cpp/qint4.hpp`: dense, convolution and
  depthwise layers over int4 weights packed two per byte (TFLite and ONNX
  nibble order), one requantizer per output channel, with exactly the int8
  layers' results on the same weights for half the weight flash. The packed
  length is a const parameter checked at compile time. `int8::pack_int4`,
  `int8::unpack_int4`, `int8::int4_packed_bytes` and
  `int8::INT4_UNPACK_MAX_WEIGHTS`; with `std`,
  `calibration::quantize_int4_per_channel`. `tests/int4_sweep.rs` checks them
  against tinymind (C++).
- A new module, `int16x8`, ported from tinymind (C++) v19.0's int16 paths:
  TFLite's 16x8 scheme, int16 activations with int8 weights and int64
  accumulators. `int16x8::Requantizer` computes exactly what TFLite's 64-bit
  `MultiplyByQuantizedMultiplier` computes; `QDense`, `QDensePerChannel`,
  `QConv2D`, `QConv2DPerChannel`, `QDepthwiseConv2D` and `QMaxPool2D` have the
  int8 layers' shapes over `i16` tensors; `QAdd` (with `Requantizer32` and the
  sealed `int16x8::Tensor`) is TFLite's int16 ADD; `apply_lut` is TFLite's
  513-entry interpolated int16 table; `QSoftmax` is TFLite's int16 softmax,
  bit for bit, with TFLite's tables as constants (`int16x8::LUT_SIZE`
  entries). With `std`, `int16x8::calibration` builds them from float scales:
  `build_requantizer`, `build_add`, `build_lut`, `build_sigmoid_lut`,
  `build_tanh_lut`, `build_softmax`, and `build_softmax_luts` (TFLite's
  softmax tables, to check the constants). `tests/int16x8_sweep.rs` checks
  them against tinymind (C++).
- `int8::QLogMelSpectrogram` and `int8::QMfcc`, ported from tinymind (C++)'s
  `QLogMelSpectrogram` and `QMfcc` (`cpp/qmel.hpp`): a fixed-point log-mel
  spectrogram and MFCC front end for audio, vibration and IMU frames. A frame
  of `N` int16 samples goes through pre-emphasis, a window, a per-frame block
  scale that brings even a quiet frame to the FFT at full scale, `QRFft1D`,
  mel filters and a table-based natural log; the result is torchaudio's
  `MelSpectrogram` (power 2, HTK mel scale) followed by a log, in
  Q(`LOG_FRAC_BITS`). `int8::QMelWorkspace` is the frame's caller-owned
  scratch. With `std`, `calibration::build_hann_window`,
  `build_mel_filterbank` (returning a `MelFilterbank`), `mel_filter_weight`
  and `build_dct_matrix` build the tables.
- `int8::QKMeansAnomaly`, `int8::QKMeansAnomalyTrainer` and
  `int8::QDiagGaussianAnomaly`, ported from tinymind (C++)'s `cpp/qanomaly.hpp`:
  anomaly scores for int8 feature vectors. The k-means score is the distance
  to the nearest centroid in units of that cluster's radius; the trainer
  learns the centroids, the feature weights and the radii on the device, one
  normal sample at a time, with no float and no buffered data. The Gaussian
  mixture score is a negative log-likelihood in Q8 nats; with `std`,
  `calibration::build_diag_gaussian_anomaly` builds its tables from a float
  fit (for example scikit-learn's `GaussianMixture`).
- `int8::QAdd::forward_in_place` and `forward_in_place_b`, and the same on
  `int16x8::QAdd`: the addition with its result written over the first or
  second input, as generated models run a residual addition whose input dies
  there (equal to `forward`, element by element).
- Two examples ported from tinymind (C++): `logmel_vibration` (the log-mel
  spectrogram and MFCCs of a synthetic vibration recording whose level ramps
  from -50 dBFS to -6 dBFS, compared frame by frame with the float
  definition) and `vibration_anomaly` (a sensor-node pipeline that turns a
  machine's stream into int8 log-mel features, learns normal running on the
  device with `QKMeansAnomalyTrainer`, and flags three growing faults). Both
  need `std` and write byte-identical output to the C++ examples, except the
  trainer's size in `vibration_anomaly`'s last line (1,248 bytes here, 1,264
  in the C++).
- The `onnx_digits_int8` example, a port of tinymind (C++)'s: a residual
  int8 CNN on the UCI optical digits, from the ONNX models that example
  commits, as int8, int4 (quantization-aware trained) and 16x8 modules, each
  in its planned arena (1,024 bytes, 2,048 for 16x8). Its output is
  byte-identical to the C++ example's. On the boards, tinymind (C++)'s tier1
  digits workloads (bench `digits-int8`, `digits-int4`, `digits-16x8`) match
  its hashes: int8 287,802 cycles on the Cortex-M4F and 719,369 on the
  Cortex-M0+.
- The ONNX importer (`tools/import_onnx`, in the repository, not the
  published crate) takes tinymind (C++)'s code generator's options:
  `int4_dense` and `int4_conv` write the model with per-channel int4 weights
  (`QDenseInt4`, `QConv2DInt4`, `QDepthwiseConv2DInt4`), and
  `activation_bits=16` with int16 activations (the `int16x8` layers). Its int4
  and 16x8 helpers are tinymind (C++)'s, unchanged, and so is
  `tinymind_qat.py`, int4 quantization-aware training for PyTorch models. The
  `imported_onnx` example runs four such variants, byte-identical with
  tinymind (C++)'s own generator.
- The ONNX importer's `arena=True` option (in the repository): every intermediate activation in
  one arena the caller passes (`forward(&input, &mut arena)`), planned by
  tinymind (C++)'s planner (`plan_memory`, copied unchanged), so the module
  needs the activation memory tinymind (C++)'s generated model needs. The
  module exports `ARENA_BYTES`, the plan (`BUFFERS`), `LAYER_NAMES` and
  `WEIGHT_BYTES`; it needs Rust 1.88 (`as_chunks`), the crate stays on 1.85.
- The tree importer (`tools/import_trees`, in the repository, not the
  published crate) exports scikit-learn's `IsolationForest`, as the importer
  of tinymind (C++) does since v19.0: an ensemble whose sum is the forest's total path
  length, with `predict` 1 for an outlier against scikit-learn's threshold.
- `tests/mel_sweep.rs` and `tests/qanomaly_sweep.rs` check the log-mel front
  end and the anomaly scores against tinymind (C++), over frame lengths 4,
  16, 64, 128, 256, 512 and 1024, random tables and sample streams.
- The log-mel, anomaly, int4 and 16x8 sweeps also run on Cortex-M (bench
  workload `sweeps`, under QEMU in CI and on the F411), against the same
  goldens. Their parts that need `std` (the built mel tables, Gaussians, int4
  quantizer and 16x8 activation tables) stay on the host; the 16x8
  additions and softmaxes take the C++'s parameters from the golden. The
  sweeps image is now two halves, `sweeps-a` and `sweeps-b`, each of which
  fits the F411.
- `bench/` (in the repository) runs tinymind (C++)'s tier1 on-board
  benchmark: the log-mel frame, MFCCs, k-means and Gaussian anomaly scores
  and the k-means learning step, on its tables and inputs, every hash
  matching on both boards; `tests/features_bench.rs` checks that this
  crate's calibration rebuilds those tables and hashes.

### Changed

- Faster `int16x8` layers, same results: products summed in `i32` before
  the `i64` accumulator (exact up to 255 at a time), a one-multiply
  requantizer for an accumulator in `i32` (and, on ARMv6-M, all-32-bit
  arithmetic), convolution windows gathered once per pixel, depthwise taps
  looked up once per pixel, and tinymind (C++)'s fused input rescaling in
  the addition. The 16x8 digits model went from 517,458 to 408,880 cycles
  on the Cortex-M4F and from 1,122,048 to 854,511 on the Cortex-M0+.
- A faster `QLogMelSpectrogram`, same results: the pre-emphasized sample is
  formed in 32 bits, so windowing it is one 32x32 -> 64 multiply. A
  256-sample, 32-band frame takes 43,645 cycles on the Cortex-M4F (was
  49,183) and 156,410 on the Cortex-M0+ (was 197,936), 7% and 16% fewer
  than tinymind (C++).

## [0.3.8] - 2026-11-20

### Added

- An ONNX importer in the repository (`tools/import_onnx`, not part of the
  published crate), ported from tinymind (C++)'s `apps/import_onnx`: it reads
  an int8 model quantized by ONNX Runtime's `quantize_static` (QDQ or
  QOperator format, weights per tensor or per channel), so also TensorFlow/Keras
  and JAX models through ONNX, and writes a `no_std` Rust module with a
  `forward` function: convolutions (pointwise ones on `QPointwiseConv2D`,
  depthwise ones on `QDepthwiseConv2D`), max and average pooling, residual
  additions (`QAdd`), dense layers, ReLU folded into the layer before it,
  sigmoid and tanh tables and a softmax (`Softmax` or QOperator's
  `QLinearSoftmax`). Feature maps live in buffers declared in `forward`, one
  reused as soon as no later layer reads the map it holds. Its parser is
  tinymind (C++)'s, unchanged, including its check that every layer reads the
  model's input or an earlier layer's output in the grid that layer wrote it
  in; it refuses what it cannot translate exactly (padded pooling,
  broadcasting, a tensor requantized between two layers, a model with two
  outputs) with the node's name. The new `imported_onnx` example runs five
  models quantized by ONNX Runtime, two of them residual networks,
  byte-identical to the same models read by tinymind (C++)'s importer and run
  on its int8 layers, and within one step of ONNX Runtime's own output
  (softmax probabilities within 2/256).
- `output_pre_activations()` and `predicted_class()` on `MultilayerPerceptron`,
  `NeuralNetwork` and `recurrent::LstmNetwork`, ported from tinymind (C++)'s
  `getOutputPreActivations()` and `getPredictedClass()`: the output layer's
  logits for the latest `feed_forward` (until `train` changes the weights),
  recomputed from the layer before it
  with the same sum (so they match it bit for bit, with no extra memory), and
  their argmax, ties to the lower index. Rank these rather than
  `learned_values()` to pick a class: the fixed-point sigmoid table is flat
  beyond ±6, so confident outputs tie there and an argmax of them can only
  take the first.

### Changed

- The `iris`, `optical_digits`, `har_activity` and `gas_sensor_drift`
  examples pick their class with `predicted_class()`, as tinymind (C++)'s
  examples now do. `gas_sensor_drift`'s batch-10 accuracy goes from 0.7900 to
  0.7933, and its network and its backbone-plus-head split now agree on all
  9000 samples (4 differed). `optical_digits` still classifies 1729 of 1797
  test images correctly, but the predictions that had tied and all gone to
  digit 0 are spread to other classes. `iris` and `har_activity` are
  unchanged.
- The Q8.8 exp lookup table, used by the fine-tuning heads' softmax, is
  regenerated from tinymind (C++)'s fixed generator: its last nine entries
  (inputs 4.875 and above, which overflow Q8.8) are now the format's largest
  value instead of wrapped values. The softmax only passes it inputs at or
  below 0 (`SoftmaxExp`'s documented range), so no output changes.
- The crate is listed in the crates.io category `no-std::no-alloc` as well:
  the library never allocates.

## [0.3.7] - 2026-11-15

### Added

- `int8::QRFft1D`, ported from tinymind (C++)'s `QRFFT1D`: a real-input FFT
  that takes `N` real 16-bit samples and computes the `N / 2 + 1` bins that
  are not redundant, scaled by 1/N, from the same twiddle tables as
  `QFft1D<N>`. It runs an `N / 2`-point complex transform and a split step (at
  `N = 256`, 448 butterflies instead of 1,024) and takes its headroom in the
  first inner stage, so no input saturates an intermediate value. A 256-point
  transform takes 23,083 cycles on a Cortex-M4F and 55,823 on a Cortex-M0+,
  45% and 39% fewer than `QFft1D` on the same benchmark signal; its largest error
  against an exact DFT is about 1.3 to 1.7 times `QFft1D`'s (about 9 LSB at
  `N = 256`, where `QFft1D`'s is about 6).
- Example `optical_digits`, a port of tinymind (C++)'s handwritten-digit
  classifier: a 64-32-10 Q16.16 perceptron (ReLU hidden, sigmoid output)
  trained on the UCI Optical Recognition of Handwritten Digits dataset (8x8
  images). Its output is byte-identical to the C++ example's (96.2% test
  accuracy). The two data files (`data/optdigits.tra`, `data/optdigits.tes`,
  CC BY 4.0) are in the repository but not in the published crate; run the
  example from a clone.
- `training::ScheduledSampling`, ported from tinymind (C++)'s
  `cpp/teacherForcing.hpp`: for training a recurrent network on its own
  outputs, it picks whether each step's input is the true value or the
  network's previous prediction, moving linearly from always-true to
  always-prediction over a number of steps. The random draw is a closure, so
  any generator works; with `rand::GlibcRand` its choices are those of the
  C++ with glibc `rand()` (checked over eight decay windows, and step by
  step while training an LSTM network).
- The PyTorch importer (`tools/import_pytorch`) imports sequence models that
  start with one `nn.LSTM` layer: `from_torch(model, sequence_length=T)`
  (an `nn.Sequential(lstm, head...)`, of which only the parameters are read).
  The LSTM becomes an `int8::QLstmCell` (int16 cell state by default, int8
  with `cell_bits=8`), and the generated module's `forward` runs a whole
  sequence while `head` runs the rest of the network on one hidden state, for
  streaming. The cell's parameters follow tinymind (C++)'s `buildQLSTMParams`
  and `quantizeQLSTMBiases`, and the new `imported_lstm` example's two models
  are byte-identical to tinymind (C++)'s runtime given the same float scales.
  tinymind (C++)'s importer now imports the same models too, and on both the
  two importers compute identical scales, int8 weights and int32 biases (the
  float LSTM reference adds the gate bias in double precision after rounding
  the input product, as tinymind (C++)'s does). `nn.GRU` is rejected with the
  reason:
  PyTorch applies its reset gate after the recurrent product, `QGruCell`
  before it.
- Example `air_quality`, a port of tinymind (C++)'s hourly pollutant
  forecaster: a 1-16-1 Q16.16 LSTM network trained on a synthetic hourly
  series (or the UCI Air Quality dataset's CO(GT) column, when
  `AirQualityUCI.csv` is in the output directory) that forecasts the last 200
  hours one step ahead. Training stops at the first epoch in which no sample
  is outside the zero-tolerance band (after 28 epochs on the synthetic
  series), since any later epoch would repeat it. Its output is
  byte-identical to the C++ example's.

## [0.3.6] - 2026-11-14

### Added

- `training`: training controls ported from tinymind (C++)'s
  `cpp/weightDecay.hpp`, `cpp/learningRateSchedule.hpp` and
  `cpp/earlyStopping.hpp`. `WeightDecay` (L2, C++ `L2WeightDecay`) and
  `Scheduled` with a `StepDecay` schedule (C++ `StepDecaySchedule`) wrap any
  optimizer and are passed to `with_optimizer` on `MultilayerPerceptron`,
  `NeuralNetwork` and `LstmNetwork`. In fixed point, results are
  bit-identical to the C++ networks built with those policies (checked for
  `NeuralNetwork` under SGD, Adam and RMSprop, `MultilayerPerceptron` under
  SGD and `LstmNetwork` under SGD and Adam); tinymind (C++)'s policies are
  fixed-point only, so the `f32`/`f64` decay and schedule have no C++
  counterpart. Weight decay shrinks connection weights, not bias weights,
  before each update, outside the momentum terms (decoupled weight decay, as
  AdamW, under the adaptive optimizers). `EarlyStopping` (C++
  `EarlyStopping`) reports when an error has not improved for `patience`
  checks. A network built without the wrappers compiles to the same code as
  before: no benchmark workload's image changed size.
- `learning_rate()` on `MultilayerPerceptron`, `NeuralNetwork` and
  `LstmNetwork`, the rate the next step will use (C++ `getLearningRate`).

## [0.3.5] - 2026-11-14

### Changed

- `QValue::mul_round_nearest`, the rounding of the SGD step and of
  `DenseHead`'s update, takes fewer instructions: it adds half an LSB plus the
  product's sign word and floors, instead of rounding the magnitude and
  restoring the sign. Results are unchanged (a Kani proof covers every input
  of six Q formats, and every golden and board hash still matches).
  `DenseHead::update` updates each weight row in a function of its own, so
  LLVM does not unroll the loop over the rows at `opt-level = 3`. On the boards, a
  `DenseHead` training step takes 7.5% fewer cycles on the Cortex-M4F and 2.2%
  fewer on the Cortex-M0+, and the anomaly example's training step 3.7% and
  3.0% fewer; xor training is within 1%. At `opt-level = 3` the `DenseHead`
  bench images grow by 176-216 B, and the anomaly image on the Cortex-M0+ by
  about 340 B, where LLVM now keeps two copies of `NeuralNetwork`'s update
  loop, one per gradient-clipping setting.
- `MultilayerPerceptron` clips its gradients in a pass of its own before the
  update, instead of inside it, with the same results. The cheaper multiply
  above had made LLVM compile its whole update twice at `opt-level = 3`, once
  per clipping setting. With the separate pass the xor bench images are
  between 688 B smaller and 288 B larger than in 0.3.4, at the same speed
  without clipping and about 3% slower with it (Cortex-M4F, Q8.8).

## [0.3.4] - 2026-11-13

### Added

- `head`: head-only fine-tuning, a port of tinymind (C++)'s `DenseHead` and
  `PrototypeHead`. Both sit on top of a frozen model's embedding and learn on
  the device from a few labelled samples, without backpropagating through the
  model and without allocating. `head::DenseHead` is a trainable dense layer
  (SGD with the step rounded to nearest, no momentum, the update fused into
  the backward pass) with a softmax cross-entropy loss
  (`SoftmaxCrossEntropyLoss`, the default) or a squared-error loss
  (`SquaredErrorLoss`), or your own through the `HeadLoss` trait; `backward`
  gives the gradient with respect to the embedding. `head::PrototypeHead` is a nearest-class-mean classifier with a
  running mean per class, an optional count cap that turns it into a moving
  average, and squared Euclidean (`SquaredEuclideanDistance`, the default) or
  Manhattan (`ManhattanDistance`) distance, or your own through the
  `Distance` trait. Both run on `Q16_16`, `Q8_8`,
  `f32` and `f64`; the softmax's exponential (`head::SoftmaxExp`) is the
  96-entry exp lookup table for the Q formats, now extracted from
  tinymind (C++)'s tables (`EXP_Q16_16`, `EXP_Q8_8`, crate-private), and the math library's `exp` for the float types
  (feature `std` or `libm`). `tests/head_sweep.rs` checks both against the
  C++ after every step. They also run on Cortex-M under QEMU and on
  both boards (bench workload `head`) with tinymind (C++)'s results: a whole
  adaptation, 30 epochs over 30 samples, takes 89 ms on an STM32F411 and
  1.44 s on an STM32L031.
- `MultilayerPerceptron::hidden_values`: the hidden-layer activations from
  the latest `feed_forward`, the embedding when a trained network becomes a
  frozen model with a head on top.
- The `gas_sensor_drift` example ports tinymind (C++)'s: a 128-32-6 Q16.16
  network trained on the first of 10 batches of drifting synthetic gas-sensor
  data, its drift curve, and seven ways to adapt to each drifted batch from 1
  to 20 labelled samples per class. It matches the C++ byte for byte
  (`tests/gas_golden.rs`).

## [0.3.3] - 2026-11-12

### Added

- `qlearn::QNetwork`: Q values from a neural network, a deep Q-network
  (tinymind (C++)'s `QValueNeuralNetworkPolicy`), for `QLearner::with_q_values`.
  It holds a `MultilayerPerceptron` mapping a state (encoded by a function you
  supply) to one Q value per action, trains it once per update on the taken
  action's target, and reads the update's lookahead from a target network
  refreshed every given number of training steps. The `dqn_maze` example
  ports tinymind (C++)'s and matches it byte for byte
  (`tests/dqn_maze_golden.rs`).

### Changed

- Int8 dense layers (`QDense`, `QDensePerChannel`) check their requantizers
  once per call and, when every one takes the one-rounding path (a scale
  ratio below 0.25, as nearly every imported layer), run an output loop
  without the general path's code, as tinymind (C++) does on Thumb-1 since
  its #275. With that path inlined in the loop, LLVM spilled the dot product
  on the Cortex-M0+. The int8 MLP takes 16% fewer cycles on the STM32L031
  (42,514 to 35,710) and half the RAM (472 to 232 B), and 6% fewer on the
  STM32F411 (20,437 to 19,149), for 536 and 784 bytes more flash. Results are
  unchanged.
- `int8::QFft1D` runs each stage twiddle by twiddle, loading each twiddle
  pair once per stage instead of once per butterfly, and with the stage's
  size as a constant (one loop per stage), so that offsets, strides and trip
  counts are immediates and a Cortex-M0+'s eight low registers hold the
  butterfly. On cores without 32-bit atomic instructions (ARMv6-M, such as
  the Cortex-M0+, which also has no saturating instruction) it checks once per
  butterfly that both twiddle products fit in 16 bits and then skips the four
  saturations, which cannot change anything then. A 256-point forward
  transform takes 91,430 cycles on the STM32L031 at `opt-level = 3` (was
  172,683) and 96,784 at `"s"` (was 173,627); 41,991 and 44,255 on the
  STM32F411 (was 71,627 and 75,934).
  tinymind (C++)'s `QFFT1D`, now timed on both boards, takes about 101,600
  (gcc `-O3`) and 142,482 (`-Os`) on the L031 at best, and about 82,900 and
  85,200 on the F411; gcc's code for it depends on the calling function (the
  same source measured up to 193,277 at `-O3` on the L031). The transform's code grows to
  2,056 B at `"s"` and 3,808 B at 3 on the M0+ (was 380 and 1,040). Results are
  unchanged.

## [0.3.2] - 2026-11-12

### Added

- `int8::QFft1D`: a radix-2 decimation-in-time FFT on `i16` real and
  imaginary buffers, in place, with Q1.15 twiddle tables borrowed from flash
  (tinymind (C++)'s `QFFT1D`), for vibration, audio and IMU front ends on
  cores without an FPU. `forward` scales by 1/N, `inverse` does not, and
  `magnitude_squared` gives each bin's power in `i32`, saturating only where
  both parts are -32768, the one sum that overflows. The length `N` and the table length `HALF` (`N / 2`)
  are checked at compile time; the bit reversal needs no table.
  `int8::calibration::build_fft_twiddles` (feature `std`) builds the tables as
  tinymind (C++)'s `buildQFFTTwiddles` does. Checked against tinymind (C++) at
  every power-of-two length from 2 to 1024 (`tests/fft_sweep.rs`), on Cortex-M under QEMU,
  and timed on both boards (bench workload `fft`).
- CI runs the on-board checks under QEMU on a Cortex-M4 and a Cortex-M0 (the
  two boards' instruction sets) at three optimisation levels
  (`scripts/qemu-bench.sh`): every workload's output hash must match, as on
  the boards. No library change.
- The convolution and pooling, LSTM, decision-tree and Q-learning sweeps and
  the qformat oracle now also run on Cortex-M (bench workload `sweeps`, under
  QEMU in CI): each report must equal tinymind (C++)'s golden byte for byte,
  and every oracle check must pass. So do the addition, composition, softmax
  and int8 LSTM/GRU sweeps, whose calibrated layers take the C++'s parameters
  from the golden there (calibration needs `std`); the int8 recurrent cells'
  calibrated trials are compared on the host only. The sweeps moved into `tests/sweeps/`,
  shared by the host tests and the device. No library change.

### Changed

- Docs: layers built from values known only at run time (not `const` or
  `static` items) give the same results more slowly; the int8 page and the
  `int8` module docs now say so, with F411 figures (the keyword-spotting
  shaped network's one-channel convolution 2.1x, its pointwise layer +10%,
  the int8 MLP +1%). No library change.
- Int8 pointwise convolutions (`QPointwiseConv2D`, `QPointwiseConv2DPerChannel`)
  with 32 or more input channels run two filters at two pixels at a time, so
  each loaded input serves two filters and each weight two pixels: the MLPerf
  DS-CNN takes 9% fewer cycles on the F411 (10,790,589) when built with
  `-C target-cpu=cortex-m4`; built for the `thumbv7em` target's generic tuning
  it takes 8% more (14,277,919, was 13,225,965): the four-sum inner loop
  spills to the stack unless LLVM schedules before register allocation, which
  that tuning does not. Shorter rows, where pairs measured slower, run as
  before. Results are unchanged.
- On-board results: the benchmark images are now built with the same compiler
  settings as tinymind (C++)'s benchmark images, including tuning for the core
  (`-C target-cpu=cortex-m4` / `cortex-m0plus`, as its `-mcpu`), and every
  figure was re-measured. On the F411 the MLPerf DS-CNN and ResNet-8 now both
  take 31% fewer cycles than tinymind (C++)'s portable build (were 16% and
  25%; for the DS-CNN, 25% from `target-cpu` and the rest from the pointwise
  pairs above), and the int8 MLP is level with it; the anomaly demo's training step is
  37% slower (LLVM's instruction scheduler, which that setting enables,
  spills its small unrolled Q16.16 layers to the stack; see "Build settings"
  in `bench/README.md`). The L031 timings did not change. No library change.
- On-board results: a new section, "Settings for your own build", compares
  the F411 workloads with and without `target-cpu`, with LLVM's machine
  scheduler off and with top-down scheduling, explains when each pays, and
  says which part of the gap without `target-cpu` comes from the pointwise
  pairs.
  The anomaly slowdown with `target-cpu=cortex-m4` is reported upstream as
  llvm/llvm-project#241851. README.md and the anomaly page point to it. No
  library change.

## [0.3.1] - 2026-11-11

### Added

- Int8 recurrent cells, ported from tinymind (C++)'s `qlstm.hpp` and
  `qgru.hpp`: `int8::QLstmCell` (tinymind (C++)'s `QLSTMCell`; gates in
  TFLite's order, cell state `i8` or `i16` through the sealed
  `int8::CellStorage` trait) and `int8::QGruCell` (`QGRUCell`, the
  reset-before-multiply GRU). Each runs one time step, updating the caller's
  state in place; weights, biases and lookup tables are borrowed, so they can
  live in flash. Integer only, `no_std` and allocation-free. Where the C++
  sums would overflow (outside its contract) they wrap.
- Their calibration, in `int8::calibration` (feature `std`):
  `build_lstm_params` with `LstmScales` and `LstmParams`
  (`buildQLSTMParams`), `build_gru_params` with `GruScales` and `GruParams`
  (`buildQGRUParams`), `quantize_gate_biases` (`quantizeQLSTMBiases`,
  `quantizeQGRUBiases`), and the tables' fixed output scales
  `SIGMOID_LUT_OUTPUT_SCALE` and `TANH_LUT_OUTPUT_SCALE`.
  `tests/recurrent_int8_sweep.rs` checks the cells and their calibration
  against tinymind (C++) over seven LSTM and six GRU shapes; Kani proofs show
  the cells never panic.

## [0.3.0] - 2026-11-10

### Added

- `QValue::mul_round_toward_zero` and `Scalar::mul_round_toward_zero` (a
  provided method: `*` unless overridden, so existing `Scalar` implementations
  keep compiling): a product rounded toward zero, tinymind (C++)'s
  `multiplyRoundTowardZero`.
- `QValue::mul_round_nearest` and `Scalar::mul_round_nearest` (also a
  provided method): a product rounded to nearest, ties away from zero,
  tinymind (C++)'s `multiplyRoundNearest`.
- `Default` for `Adam<Q16_16>`, `Adam<Q8_8>`, `RmsProp<Q16_16>` and
  `RmsProp<Q8_8>`: tinymind (C++)'s defaults for each format (Adam: beta1 0.9,
  beta2 0.99, epsilon `sqrt(LSB / (1 - beta2))`; RMSprop: decay 0.9, epsilon
  one LSB), computed as tinymind (C++) computes them.
- Tabular Q-learning, ported from tinymind (C++)'s `qlearn.hpp`: the
  `qlearn` module's `QLearner` (tinymind (C++)'s `QLearner` with its default
  learning and arg-max policies), `QTable` (`QValueTablePolicy`), the
  `Environment` trait through which a program describes its world (valid
  actions and a random-number source), `Experience` (one step's state, action,
  reward and new state) and the `QValues` trait for other Q-value stores. The
  update bootstraps from the best action in the next state, so the table
  converges to the optimal Q values whatever the learner explores, as in
  tinymind (C++). It is generic over the value type (`Q16_16`, `Q8_8`, `f32`, `f64`),
  `no_std` and allocation-free. `tests/qlearn_sweep.rs` checks the Q table
  after every update against tinymind (C++)'s `QLearner` on the maze and on 60
  random environments in Q16.16 and Q8.8; a Kani proof shows it never panics.
  tinymind (C++)'s deep Q-network policy is not ported.
- The `maze` example, a port of tinymind (C++)'s `examples/maze`: a Q-learner
  finds the way out of a six-room maze and its Q table is compared with the
  optimal one from value iteration; its output is byte-identical to the C++
  example's.
- LSTM networks, ported from tinymind (C++)'s `neuralnet.hpp`: the
  `recurrent` module's `LstmNetwork` (tinymind (C++)'s `LstmNeuralNetwork`
  with one hidden layer), trained one step back in time with SGD and momentum,
  Adam or RMSprop and optional gradient clipping, with `reset_state` between
  sequences and whole-matrix weight getters and setters (gates indexed by
  `GATE_CANDIDATE`, `GATE_INPUT`, `GATE_FORGET` and `GATE_OUTPUT`; `LSTM_GATES`
  is their number). It runs on `Q16_16`, `Q8_8`, `f32` and `f64`, `no_std`
  and allocation-free. `tests/lstm_sweep.rs` checks every weight after every
  step against tinymind (C++)'s `LstmNeuralNetwork` in seven fixed-point
  configurations and `tests/float_mlp.rs` in four floating-point ones; a Kani
  proof shows it never panics. tinymind (C++)'s GRU and Elman networks are not
  ported.
- The `har_activity` example, a port of tinymind (C++)'s
  `examples/har_activity`: a 3-16-4 LSTM network classifies windows of
  accelerometer samples into four activities (walking, upstairs, downstairs,
  sitting; upstairs and downstairs differ only in sample order), and its
  output is byte-identical to the C++ example's. It also prints a
  nearest-centroid baseline, and `--readout-only` trains only the output
  weights. It trains at learning rate 0.1 without momentum, as
  tinymind (C++)'s example does.

### Changed

- The optimizers follow the current tinymind (C++), so training results
  change wherever these apply:
  - `Adam` and `RmsProp` (and `AdamFloat` and `RmsPropFloat`) update the bias
    weights too; they used to keep their initial values.
  - Adam's step count `t` advances once per training step, before any weight
    moves, instead of once per layer.
  - `Adam` keeps `beta1^t` and `beta2^t` as running products and corrects
    whenever `1 - beta^t > 0`, so its bias correction no longer stops at step
    100 or depends on `epsilon`; `AdamFloat` keeps them as `f64` products
    instead of calling `pow`.
  - Gradient clipping (`set_gradient_clip`) applies to the bias weights' gradients
    as well as the weights', with every optimizer.
- SGD rounds its products in fixed point as tinymind (C++) now does: the
  step `learning rate * gradient` to nearest (it was floored, so a step below
  one LSB was 0 when positive but a whole LSB down when negative, and weights
  with small gradients drifted down), and the momentum and acceleration
  products toward zero, so a delta weight that no gradient refreshes decays to
  0 instead of moving its weight by an LSB on every step. Training results
  change for every fixed-point network trained with SGD: the `xor` example
  learns XOR in both Q16.16 and Q8.8, and the anomaly demo flags 46 of 64
  stalled-sensor windows (was 30).
- The `energy_efficiency` example trains on every sample, as tinymind (C++)'s
  now does (it used to skip samples whose error was within the
  fixed-point zero tolerance): test MAE 1.74 (heating) and 1.84 (cooling), R²
  0.954 and 0.926, up from 0.903 and 0.883. Its output is still byte-identical
  to the C++ example's.

## [0.2.0] - 2026-11-09

### Added

- Floating-point networks: `Scalar` is implemented for `f32` and `f64`, so
  `NeuralNetwork`, `MultilayerPerceptron` and the inference-only networks run
  in floating point, as tinymind (C++)'s do with `float` and `double`. `Tanh`
  and `Sigmoid` for them need the `std` feature (the platform's math library)
  or the new optional `libm` feature (`no_std`, from the `libm` crate). With
  `std` on a glibc host, training is bit-identical to tinymind (C++)'s
  floating-point networks, checked over every step in nine configurations
  (five with SGD, four with the floating-point Adam and RMSprop below).
- `AdamFloat` and `RmsPropFloat`: tinymind (C++)'s floating-point Adam and
  RMSprop (`AdamOptimizerFloat`, `RmsPropOptimizerFloat`) for `f32` and `f64`
  networks, with its `f64` hyperparameters (0.9, 0.999, 1e-8; 0.9, 1e-8) as
  defaults and its bias correction (`pow` in `f64` on every step). Feature
  `std` or `libm`. Bit-identical to tinymind (C++) with `std` on a glibc host.
- Int8 `QMul` (elementwise multiplication, TFLite MUL), `QPad2D` (explicit
  padding, PAD) and `QConcat` (channel concatenation, CONCATENATION), from
  tinymind (C++)'s `cpp/qmul.hpp`, `cpp/qpad.hpp` and `cpp/qconcat.hpp`, with
  `int8::calibration::build_mul_requantizer` (`buildQMulRequantizer`) and
  `build_rescaler` (`buildRescaler`). Padded and concatenated sizes are
  checked at compile time. Bit-identical to tinymind (C++).
- `InferenceNetwork` over `InferenceDense` layers: the inference-only form of
  `NeuralNetwork` for any number of hidden layers (tinymind (C++)'s
  `NeuralNetwork` with `IsTrainable = false`), the weights only, with `const fn`
  constructors so trained weights can be a `static`. `NeuralNetwork::to_inference`
  and `NeuralNetwork::set_weights` convert both ways (`Dense::to_inference` and
  `Dense::set_from` per layer); the stack is a tuple of 1 to 8 layers
  (`InferenceLayers`). Bit-identical to tinymind (C++) in five configurations.
- Int8 convolution and pooling (tinymind (C++)'s `cpp/qconv2d.hpp`,
  `cpp/qdepthwiseconv2d.hpp`, `cpp/qpointwiseconv2d.hpp` and `cpp/qpool2d.hpp`),
  in `tinymind::int8`: `QConv2D` and `QConv2DPerChannel`, `QDepthwiseConv2D`,
  `QPointwiseConv2D` and `QPointwiseConv2DPerChannel`, `QMaxPool2D`,
  `QAvgPool2D` and `QGlobalAvgPool2D`. NHWC tensors are nested arrays; strides
  and zero-point padding (SAME or any asymmetric amount) are const parameters,
  and an output size that does not match the input, kernel, strides and padding
  is a compile error. Bit-identical to tinymind (C++), checked over 57 random
  layer configurations. Tuned on Cortex-M4 and M0+ boards: one-channel
  convolutions gather each window once and run filters in pairs, pointwise
  layers run two pixels per pass, and convolutions over two or more input
  channels add 16-bit products in pairs; on Cortex-M4, M7 and M33, building with `-C
  llvm-args=-arm-parallel-dsp-load-limit=512` lets LLVM turn them into `SMLAD`
  instructions (see the int8 page).
- Int8 elementwise addition, `int8::QAdd` (tinymind (C++)'s `cpp/qadd.hpp`,
  TFLite ADD), for residual connections, with `int8::calibration::build_add`
  (`buildQAddParams`). It takes 1-, 2- and 3-dimensional int8 arrays through
  the sealed `int8::Tensor` trait; both inputs and the output must have the same shape, or
  the call does not compile. Bit-identical to tinymind (C++), checked on every
  input pair for 48 calibrated layers.
- `int8::calibration::per_channel_symmetric_scales` (tinymind (C++)'s
  `computePerChannelSymmetricScales`), `affine_params_symmetric`
  (`computeAffineParamsSymmetric`) and `RangeObserver`, for fitting activation
  scales from calibration inputs.
- The PyTorch importer (`tools/import_pytorch`, not part of the crate) writes
  convolutional networks: `Conv2D` (stride, padding, depthwise), max, average
  and global average pooling, and flatten, from hand-written descriptors or from
  `nn.Conv2d`, `nn.MaxPool2d`, `nn.AvgPool2d`, `nn.AdaptiveAvgPool2d(1)` and
  `nn.Flatten` through `from_torch(model, input_shape=...)`, and folds a
  `BatchNorm2D` (`nn.BatchNorm2d`) into the convolution before it. Example
  `imported_cnn` (feature `std`) runs two such models, byte-identical to
  tinymind (C++)'s importer and runtime on the same models.
- A TFLite translator in the repository (`tools/import_tflite`, not part of the
  crate), ported from tinymind (C++)'s MLPerf translation script: int8 `.tflite`
  models with convolutions (per-channel), depthwise and pointwise convolutions,
  global average pooling, fully connected layers, softmax, residual
  additions, multiplications, padding and channel concatenation become a
  `no_std` Rust module. The MLPerf Tiny keyword-spotting
  (DS-CNN) and image-classification (ResNet-8) models translate to the same
  output hashes as tinymind (C++) and TFLite's reference kernels, on the host
  and on an STM32F411. Feature maps share one planned byte arena, as in
  tinymind (C++); the generated module needs Rust 1.88 or later.
- Example `kws_cortex_m_int8` (feature `std`), a keyword-spotting shaped int8
  network calibrated from a float reference pass: every tensor and its logits
  report byte-identical to tinymind (C++)'s example.

### Changed

- The network value-type trait `Fixed` is renamed `Scalar`: it now covers
  `f32` and `f64` as well as the Q formats. `Fixed` remains as a deprecated
  subtrait implemented for every `Scalar`, so bounds such as `V: Fixed` still
  compile, with a deprecation warning. Code that implemented `Fixed` for its
  own type must implement `Scalar` instead, and paths that name items through
  `Fixed` (`<V as Fixed>::ONE`, `Fixed::div_int(x, 2)`) must name `Scalar`,
  since `Fixed` is now an empty subtrait: this makes the release 0.2.0.

## [0.1.5] - 2026-11-08

### Added

- Decision trees (`tinymind::tree`, tinymind (C++)'s `cpp/qtree.hpp`): `QTreeNode`,
  `walk_tree`, a single tree `QDecisionTree` and the gradient-boosted ensemble
  `QGbdt` (tinymind (C++)'s `QGBDT`), over a borrowed node pool that can live in
  flash, with `i8`, `u8` or `i16` thresholds and inputs. Bit-identical to
  tinymind (C++) for well-formed models; a malformed one (an index outside the model)
  gives a defined result instead of an out-of-bounds read, and `is_valid` is a
  `const fn` for checking a model at compile time.
- Example `gbdt_tabular_int8` (feature `std`), byte-identical to tinymind (C++)'s.
- `int8::calibration::affine_params_asymmetric` (tinymind (C++)'s
  `computeAffineParamsAsymmetric`).
- A tree importer in the repository (`tools/import_trees`, not part of the
  crate): scikit-learn, XGBoost and LightGBM tree models to a `no_std` Rust
  module with a pool-walk form and a nested-`if` form. It produces the same
  integer trees as tinymind (C++)'s importer. Example `imported_trees` runs two
  scikit-learn classifiers for the UCI Wine data, byte-identical to the tinymind (C++)
  runtime running the same models.

## [0.1.4] - 2026-11-07

### Added

- Optimizers for both trainable networks (`tinymind::optimizer`): `Adam` and
  `RmsProp` (tinymind (C++)'s `AdamOptimizer` and `RmsPropOptimizer`), alongside the
  default `Sgd`. The optimizer is a type parameter that defaults to `Sgd`, so
  existing code and network sizes are unchanged; pick another with
  `with_optimizer`. As in tinymind (C++), the step count for Adam's bias correction
  advances once per layer update, and the adaptive optimizers leave the bias
  weights unchanged. The sealed `Optimizer` trait names them; `optimizer()`
  returns a network's optimizer, and `Adam::timestep()` its step count. Neither
  `Adam` nor `RmsProp` implements `Default`: tinymind (C++)'s default rates are raw
  values tuned for Q8.8, so pass rates suited to your format to `new`.
- Example `anomaly`: an 8-4-8 autoencoder trained on the device on synthetic
  normal vibration windows flags faults by reconstruction error (0 of 256 false
  alarms; frequency, harmonic and impulse faults all caught; a stalled sensor
  half the time). The same code runs on an STM32F411 and an STM32L031, where it
  trains and decides bit for bit as on the host.
- `Sqrt`: fixed-point square root (tinymind (C++)'s `SquareRootApproximation`), the
  floor of the exact root.

### Fixed

- `MultilayerPerceptron`'s forward pass could keep an unreachable panic path (a
  bounds check) when the compiler did not inline enough to see it was
  unreachable, as at opt-level `s` and `z` for some network shapes. It is now
  total; results are unchanged.
- `int8::calibration::quantize_multiplier` keeps the shift in `-31..=31`, the
  requantizer's range, as tinymind (C++) now does: a ratio below 2^-32 gives
  `(0, 0)` and a ratio of 2^31 or more gets shift -31. Before, such a tiny ratio
  could requantize an accumulator near `i32::MIN` to one below the zero point
  instead of to the zero point. Ratios from real models are unaffected. The
  PyTorch importer's copy does the same.

## [0.1.3] - 2026-11-07

### Added

- `NeuralNetwork` and `Dense`: trainable networks with any number of hidden
  layers (tinymind (C++)'s `NeuralNetwork<..., HiddenLayers<...>, ...>`), written as a
  tuple of 1 to 8 `Dense` layers whose sizes the compiler checks. Each layer
  has its own activation. Training is SGD with momentum, bit-identical to
  tinymind (C++)'s network with the same initial weights, and to
  `MultilayerPerceptron` for one hidden layer.
- `Linear`: the identity activation, for a regression output layer.
- Gradient clipping by value (`set_gradient_clip` on `MultilayerPerceptron` and
  `NeuralNetwork`, tinymind (C++)'s `GradientClipByValue`). As in tinymind (C++), bias
  weights are never clipped. It adds 12 bytes to a trainable Q16.16 network
  (6 in Q8.8) whether or not it is used.
- `set_acceleration_rate` on both trainable networks.
- Example `energy_efficiency`: a regression on the UCI Energy Efficiency
  dataset (ReLU hidden layer, linear output, clipped gradients), byte-identical
  to tinymind (C++)'s example. The dataset is in `data/` under CC BY 4.0.

## [0.1.2] - 2026-11-07

### Added

- `InferencePerceptron`: an inference-only multilayer perceptron (tinymind (C++)'s
  `IsTrainable = false`) that holds only its weights, so a trained network can be
  a `static` in flash. Its outputs are bit-identical to `MultilayerPerceptron`'s
  with the same weights and to tinymind (C++)'s untrainable network. A Q16.16 2-4-1
  network is 68 bytes instead of 372.
- `MultilayerPerceptron::to_inference`, `set_weights` and per-matrix weight
  setters (`set_input_weights`, `set_input_bias_weights`, `set_hidden_weights`,
  `set_hidden_bias_weights`), to ship trained weights and load them back.

## [0.1.1] - 2026-11-07

### Added

- `int8::QSoftmax`: int8 softmax over a row of logits, bit-exact with TFLite's
  int8 softmax (the TFLite Micro reference kernel, which CMSIS-NN's
  `arm_softmax_s8` also reproduces), in gemmlowp fixed point; integer only, no
  table. `int8::calibration::build_softmax` (feature `std`) computes its
  parameters from the input scale and beta as TFLite Micro does.
- PyTorch importer (`tools/import_pytorch` in the repository, not part of the
  crate): turns a trained `torch.nn.Sequential` of Linear / ReLU / Sigmoid / Tanh /
  Softmax into a `no_std` Rust module with int8 weights, integer requantizers, baked
  activation tables and a `forward` function. Its quantization is identical to
  tinymind (C++)'s importer, and an imported model runs bit-exact with the same model
  on the tinymind (C++) runtime.
- Example `imported_mlp` (feature `std`): two models written by the importer,
  an MLP and a softmax classifier.

## [0.1.0] - 2026-11-07

First release, a port of the parts of [tinymind (C++)](https://github.com/danmcleran/tinymind)
its XOR, iris and int8 XOR examples use, bit-exact with the C++ build.

### Added

- `QValue<S, FRAC>`: signed fixed-point values with `i16` or `i32` storage, with
  tinymind (C++)'s default Truncate and Wrap policies; aliases `Q16_16` and `Q8_8`.
- Activations: `Relu` (every value type), and `Tanh` and `Sigmoid` via
  tinymind (C++)'s lookup tables with linear interpolation (`Q16_16`, `Q8_8`).
- `MultilayerPerceptron`: a trainable network with one hidden layer, trained by
  SGD with momentum, stored in fixed-size arrays.
- `int8`: int8 affine-quantized inference in the TFLite / CMSIS-NN model, pure
  integer at run time: `Requantizer` (gemmlowp rounding), the dense layer
  `QDense`, `QDensePerChannel` (one requantizer per output, TFLite's default),
  `qrelu`, `qrelu6` and 256-entry activation tables.
- `int8::calibration` (feature `std`): host-side helpers that turn float scales
  into requantizers and sigmoid/tanh tables, and quantize/dequantize values.
- `rand::GlibcRand`: glibc's `srand`/`rand`, bit for bit, for reproducing the
  C++ examples.
- Examples `xor` (Q16.16 and Q8.8), `iris` and `int8_xor` (a PyTorch-trained
  int8 network), whose output is byte-identical to the tinymind (C++) examples.

The library is `no_std`, allocation-free, `#![forbid(unsafe_code)]`, and has no
reachable panics; the minimum supported Rust version is 1.85. It has been run on
an STM32F411 (Cortex-M4F) and an STM32L031 (Cortex-M0+), where int8 inference and
on-device training match tinymind (C++) bit for bit (see `bench/README.md` in the
repository).

[Unreleased]: https://github.com/danmcleran/tinymind-rs/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/danmcleran/tinymind-rs/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/danmcleran/tinymind-rs/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/danmcleran/tinymind-rs/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/danmcleran/tinymind-rs/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.12...v0.5.0
[0.4.12]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.11...v0.4.12
[0.4.11]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.10...v0.4.11
[0.4.10]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.9...v0.4.10
[0.4.9]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.8...v0.4.9
[0.4.8]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.7...v0.4.8
[0.4.7]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.6...v0.4.7
[0.4.6]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.5...v0.4.6
[0.4.5]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/danmcleran/tinymind-rs/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.13...v0.4.0
[0.3.13]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.12...v0.3.13
[0.3.12]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.11...v0.3.12
[0.3.11]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.10...v0.3.11
[0.3.10]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.9...v0.3.10
[0.3.9]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.8...v0.3.9
[0.3.8]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.7...v0.3.8
[0.3.7]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.6...v0.3.7
[0.3.6]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/danmcleran/tinymind-rs/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/danmcleran/tinymind-rs/compare/v0.1.5...v0.2.0
[0.1.5]: https://github.com/danmcleran/tinymind-rs/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/danmcleran/tinymind-rs/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/danmcleran/tinymind-rs/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/danmcleran/tinymind-rs/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/danmcleran/tinymind-rs/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/danmcleran/tinymind-rs/releases/tag/v0.1.0
