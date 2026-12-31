//! Int8 layers, quantized as TensorFlow Lite and CMSIS-NN do it, with what goes
//! around them: audio and sensor features, detection, anomaly scores and training
//! on the device.
//!
//! An int8 value `q` stands for the real value `scale * (q - zero_point)`:
//!
//! - activations are int8 with any zero point,
//! - weights are int8 with zero point 0,
//! - biases and sums are int32.
//!
//! A layer computes `acc[o] = bias[o] + sum_i weight[o][i] * (input[i] - input_zero_point)`
//! in `i32`. A [`Requantizer`] then rescales `acc` to the output's int8 grid with a
//! fixed-point multiplier, adds the output's zero point and saturates.
//!
//! All of this is integer arithmetic. Turning real scales into the integer
//! parameters is work for the host, in `calibration` (feature `std`), or for the
//! [importers](https://danmcleran.github.io/tinymind-rs/int8), which write a whole
//! model as Rust code. This scheme is separate from the Q formats
//! ([`QValue`](crate::QValue)); [`bridge`] converts between the two.
//!
//! # Find a layer
//!
//! | For | Use |
//! |---|---|
//! | Dense layers | [`QDense`], [`QDensePerChannel`] |
//! | [Convolution](#convolution-and-pooling) | [`QConv2D`], [`QConv2DPerChannel`], [`QDepthwiseConv2D`], [`QPointwiseConv2D`], [`QPointwiseConv2DPerChannel`]; dilated or grouped: [`QConv2DGeneral`]; transposed: [`QConvTranspose2D`] |
//! | [Pooling](#convolution-and-pooling) | [`QMaxPool2D`], [`QAvgPool2D`], [`QGlobalAvgPool2D`] |
//! | Activations | [`qrelu`], [`qrelu6`], [`QPRelu`], [`QSoftmax`], and any other through a table with [`apply_lut`] |
//! | [Smaller weights](#int4-weights) | Int4: [`QDenseInt4`], [`QConv2DInt4`], [`QDepthwiseConv2DInt4`]; [palettized](#palettized-weights): [`QDensePalettized`], [`QConv2DPalettized`], [`QDepthwiseConv2DPalettized`] |
//! | [Elementwise operations](#elementwise-operators-of-tensorflow-lite) | [`QAdd`], [`QSub`], [`QMul`] and their `Broadcast` forms, [`QMinMaxBroadcast`], [`QReduceMax`], [`QArgMax`] |
//! | [Shape and layout](#layout-operators-of-tensorflow-lite) | [`QPad2D`], [`QConcat`], [`QConcatSlice`], [`QConcatSliceRequantized`], [`QSlice`], [`QTranspose`], [`QResizeNearest2D`], [`QResizeBilinear2D`], [`QBatchMatMul`] |
//! | Normalization | [`QBatchNorm1D`], [`QBatchNorm2D`], [`QLayerNorm1D`] |
//! | [Sequences](#recurrent-cells) | [`QLstmCell`], [`QGruCell`]; TensorFlow Lite's [`QLstmSequence`] and [`QSvdf`]; state space: [`QStateSpace1D`], [`QSelectiveStateSpace1D`] |
//! | [Attention](#self-attention) | [`QAttention1D`], [`QAttentionSoftmax1D`], [`QMultiHeadLinearAttention1D`], [`QCausalAttention1D`], [`QCausalAttentionSoftmax1D`], [`QCrossAttention1D`], [`QCrossAttentionSoftmax1D`]; [`QEmbedding`], [`QPositionalEncoding1D`] |
//! | [Audio and sensor features](#log-mel-and-sensor-features-and-anomaly-scores) | [`QFft1D`], [`QRFft1D`], [`QLogMelSpectrogram`], [`QMfcc`], [`QBandEnergies`], [`QTimeStats`], [`microfrontend`] |
//! | [Anomaly scores](#log-mel-and-sensor-features-and-anomaly-scores) | [`QKMeansAnomaly`], [`QDiagGaussianAnomaly`], [`QGaussianAnomaly`], [`QReconstructionError`] |
//! | Finding objects | [`detection`] (SSD boxes), [`QFomoDecoder`] (centroids) |
//! | Knowing when to abstain | [`uncertainty`] |
//! | Learning on the device | [`train`], [`QTtaAdapter`], [`QKMeansAnomalyTrainer`] |
//! | [Mixing with the Q formats](#batch-normalization-and-the-q-format-bridges) | [`bridge`] |
//! | Replacing a model's weights | [`weight_blob`] |
//!
//! The README's [table](https://github.com/danmcleran/tinymind-rs#what-is-ported)
//! names the tinymind (C++) header that each part is ported from.
//!
//! # Speed
//!
//! Layers run fastest as `const` or `static` items, as the importers generate
//! them: the compiler then folds their weights and requantizers into the code.
//! A layer built from values known only at run time gives the same results
//! more slowly; on a Cortex-M4 a convolution over one input channel took about
//! twice as long.
//!
//! # Convolution and pooling
//!
//! Tensors are nested arrays in TensorFlow Lite's NHWC order, without the batch
//! axis: an input is `[[[i8; C]; W]; H]`, indexed `[row][column][channel]`.
//!
//! - **Sizes.** Kernel, strides and padding are const parameters of the layer. The
//!   input and output sizes come from the arrays passed to `forward`. The output
//!   needs `(H + PT + PB - KH) / SH + 1` rows, and likewise columns, or the call
//!   does not compile. Neither does an invalid layer, such as one with a stride of
//!   0 or a kernel larger than the padded input.
//! - **Buffers.** `forward` writes into an output that the caller owns, so tensors
//!   can share memory.
//! - **Padding.** A convolution pads with the input's zero point, as TensorFlow Lite
//!   does, so a padded value adds nothing. In a pool, padded places do not count at
//!   all (TensorFlow Lite's SAME pooling).
//! - **Scale.** Pools keep the input's scale and zero point, so they have no
//!   requantizer.
//!
//! [`QConv2DGeneral`] adds dilation, groups and depthwise convolutions with a depth
//! multiplier. [`QConvTranspose2D`] is the transposed (upsampling) convolution. Both
//! run one plain dot product per tap, so prefer the other layers where they fit. With
//! dilation, the kernel's extent `DH * (KH - 1) + 1` takes the place of `KH` in the size
//! above. A transposed convolution's output size is yours to choose.
//!
//! On cores with the DSP extension (Cortex-M4, M7 and M33), LLVM can turn pairs of
//! products into one `SMLAD` instruction, from this plain Rust. A convolution over
//! two or more input channels is written for that: it widens its rows to 16 bits
//! and adds the products in blocks of eight, since LLVM gives up on longer sums.
//!
//! These flags, in the target's `rustflags`, let LLVM pair whole rows instead:
//!
//! ```text
//! -C llvm-args=-arm-parallel-dsp-load-limit=512 --cfg tinymind_unrolled_rows
//! ```
//!
//! On an STM32F411 the MLPerf Tiny ResNet-8 then takes 17% fewer cycles, but a
//! smaller model takes 17% more, so measure yours. The results are the same either
//! way. The first flag is an internal option of LLVM, not a stable one of Rust.
//!
//! ```
//! use tinymind::int8::{QConv2D, QMaxPool2D, Requantizer};
//!
//! // Eight 3x3 filters over a 20x20 single-channel input, then 2x2 max pooling.
//! static WEIGHTS: [[[[i8; 1]; 3]; 3]; 8] = [[[[1]; 3]; 3]; 8];
//! const RQ: Requantizer = Requantizer { multiplier: 1 << 30, shift: 3, zero_point: 0, qmin: -128, qmax: 127 };
//! let conv: QConv2D<'_, 1, 3, 3, 8> =
//!     QConv2D { weights: &WEIGHTS, biases: None, input_zero_point: 0, requantizer: RQ };
//!
//! let input = [[[2i8; 1]; 20]; 20];
//! let mut features = [[[0i8; 8]; 18]; 18]; // 3x3, stride 1, no padding: 18 x 18
//! conv.forward(&input, &mut features);
//! let mut pooled = [[[0i8; 8]; 9]; 9]; // 2x2 windows: 9 x 9
//! QMaxPool2D::<2, 2>.forward(&features, &mut pooled);
//! // Each window sums nine 2s; the requantizer scales by 1/16: 18/16 rounds to 1.
//! assert_eq!(pooled[0][0], [1; 8]);
//! ```
//!
//! An output of the wrong size does not compile:
//!
//! ```compile_fail
//! # use tinymind::int8::{QConv2D, Requantizer};
//! # static WEIGHTS: [[[[i8; 1]; 3]; 3]; 8] = [[[[1]; 3]; 3]; 8];
//! # const RQ: Requantizer = Requantizer { multiplier: 1 << 30, shift: 3, zero_point: 0, qmin: -128, qmax: 127 };
//! # let conv: QConv2D<'_, 1, 3, 3, 8> =
//! #     QConv2D { weights: &WEIGHTS, biases: None, input_zero_point: 0, requantizer: RQ };
//! let input = [[[2i8; 1]; 20]; 20];
//! let mut features = [[[0i8; 8]; 17]; 18]; // 17 columns: the layer makes 18
//! conv.forward(&input, &mut features);
//! ```
//!
//! [`QAdd`] adds two tensors of the same shape with their own scales and zero
//! points (TFLite ADD), for residual connections, and [`QMul`] multiplies them
//! (TFLite MUL, squeeze-and-excite gating). [`QAddBroadcast`] and
//! [`QMulBroadcast`] take a smaller second operand, a scalar or one value per
//! channel, repeated over the first. [`QPad2D`] pads a tensor with a constant,
//! [`QConcat`] joins two along the channel axis, and [`QConcatSlice`] and
//! [`QConcatSliceRequantized`] join any number, one input at a time.
//!
//! # Int4 weights
//!
//! [`QDenseInt4`], [`QConv2DInt4`] and [`QDepthwiseConv2DInt4`] hold their
//! weights as int4, two per byte, in the nibble order TFLite and ONNX use,
//! with one requantizer per output channel. Each computes exactly what
//! [`QDensePerChannel`], [`QConv2DPerChannel`] or [`QDepthwiseConv2D`]
//! computes on the same weights stored as `i8`, for half the weight flash.
//! The packed length is one more const parameter, checked at compile time;
//! [`pack_int4`] packs a tensor and `calibration` quantizes float weights to
//! int4 per channel.
//!
//! # Palettized weights
//!
//! [`QDensePalettized`], [`QConv2DPalettized`] and
//! [`QDepthwiseConv2DPalettized`] hold each weight as a 1- to 7-bit index
//! into a table of int8 values ([`Palette`]): one table per output channel or
//! one for the whole tensor, the layout of TFLite Micro's LUT compression.
//! Each layer computes exactly what [`QDensePerChannel`], [`QConv2DPerChannel`] or
//! [`QDepthwiseConv2D`] computes on the decoded weights.
//!
//! - **Size.** 3-bit indices take 3/8 of the flash of int8 weights, plus the tables.
//! - **Values.** They need not lie on a grid, as int4's do. The ONNX importers'
//!   `palette_bits` option clusters each channel's weights to pick them.
//! - **Packing.** The indices are one big-endian bit stream, so a row may start
//!   mid-byte. The index width and the packed length are const parameters, checked
//!   at compile time. [`pack_palette_indices`] packs a tensor and [`palette_index`]
//!   reads one index back.
//! - **Stack.** Up to [`PALETTE_DECODE_MAX_WEIGHTS`] weights, the convolutions decode
//!   the whole tensor onto the stack and the dense layer one row at a time, then run
//!   the int8 kernels. Above that they read each weight where it is used.
//!
//! # Detection post-processing
//!
//! [`detection`] is tinymind (C++)'s post-processing for an SSD-style int8
//! detector ([`detection::QDetectionPostProcess`]): box decoding against
//! anchors and fast or regular non-maximum suppression, as TensorFlow Lite's
//! `TFLite_Detection_PostProcess` operator computes it in TensorFlow Lite
//! Micro, bit for bit, from the int8 heads; its tables are built on the host
//! (`calibration::build_detection_center_table` and
//! `build_detection_half_size_table`).
//!
//! # FOMO centroid detection
//!
//! [`QFomoDecoder`] is tinymind (C++)'s decoder for a FOMO-style detector:
//! from a per-cell class map (a softmax over each cell's classes, background
//! first), it groups the cells whose best foreground score reaches a
//! threshold into objects of one class (4- or 8-connected) and reports each
//! one's class, best score, size and score-weighted centroid, strongest
//! first, in integer arithmetic with a caller-owned [`QFomoWorkspace`].
//!
//! # The micro_speech audio front end
//!
//! [`microfrontend`] is tinymind (C++)'s port of TensorFlow Lite Micro's
//! audio preprocessor (the micro_speech example's front end):
//! [`microfrontend::QMicroFrontend`] turns each frame of 16-bit audio into
//! int8 or int16 log filterbank features (window, auto-scaled int16 real FFT,
//! energy, mel filterbank, square root, spectral-subtraction noise reduction,
//! PCAN gain control, log scaling), bit for bit as TFLite Micro computes them.
//! Its tables come from the preprocessor model, through
//! `tools/import_tflite/tinymind_import_frontend.py`.
//!
//! # Uncertainty gating
//!
//! [`uncertainty`] decides from an int8 or int16 classifier's own output whether to act on a
//! prediction or to abstain:
//!
//! - **scores** of a single frame ([`uncertainty::margin_uncertainty`],
//!   [`uncertainty::max_prob_uncertainty`]), or of a stream, by how much a frame
//!   disagrees with the ones before it ([`uncertainty::QTemporalUncertainty`], whose
//!   integer weights `tools/uncertainty` fits);
//! - **thresholds** from clean data ([`uncertainty::QScoreHistogram`]) or from the
//!   stream itself ([`uncertainty::QStreamingQuantile`]);
//! - a **gate** that compares the two ([`uncertainty::QAbstentionGate`]).
//!
//! The importers' `uncertainty=` option writes a model's `model_uncertainty`.
//!
//! # On-device training
//!
//! [`train`] is tinymind (C++)'s on-device training of a frozen int8
//! network: the backward passes of the dense, pointwise, convolution and
//! depthwise layers and the pools, and SGD steps written back into the int8
//! weights and `i32` biases in their own units (Quantization-Aware Scaling),
//! for the biases alone, every weight or the weights of chosen output
//! channels. Deltas are `f32`, `f64`, [`QValue`](crate::QValue) or
//! [`QValueRoundUp`](crate::QValueRoundUp) values; the passes are associated
//! functions of the layer types (`QConv2DPerChannel::<..>::update_weights`).
//!
//! # Weight blobs
//!
//! [`weight_blob`] is tinymind (C++)'s weight-blob format and runtime: a
//! generated model's trained values in one byte image (header with a layout
//! hash, CRC-32s, then the fields), so the code can be flashed once and the
//! weights replaced later. A module the importers write with their
//! `weights_blob` option binds a blob with `bind_weights(&blob)`, which
//! checks it ([`weight_blob::check_weight_blob`]) and fills the module's
//! `Params`: the int8 arrays borrowed from the blob, the rest decoded and
//! range-checked; `forward` then takes the params. Blobs are byte-compatible
//! with tinymind (C++)'s: either project's importer writes a blob that binds
//! into either's code.
//!
//! # Recurrent cells
//!
//! [`QLstmCell`] and [`QGruCell`] run one time step of an int8 LSTM or GRU cell.
//! They update the caller's hidden state (and the LSTM's cell state, `i8` or `i16`)
//! in place, and the caller runs the loop over a sequence. The gates' sigmoid and
//! tanh come from 256-entry tables; `calibration` builds them, and the rescaling
//! parameters from real scales.
//!
//! Weights are ordered `[gate][unit][input]`. To take them from another framework:
//!
//! | From | What to do |
//! |---|---|
//! | PyTorch `nn.LSTM` | The gates have the same order (i, f, g, o). Add the two bias vectors, `bias_ih` and `bias_hh`, before quantizing them |
//! | Keras GRU with `reset_after=False` | The same function. Reorder the gates, which Keras stores as update, reset, new, into reset, update, new |
//! | PyTorch `nn.GRU`, or Keras' default GRU | Not possible: they apply the reset gate after the recurrent multiply, which is a different function |
//!
//! # TensorFlow Lite sequence layers
//!
//! - [`QLstmSequence`] is TFLite's integer UNIDIRECTIONAL_SEQUENCE_LSTM, the operator
//!   that a Keras LSTM converts to, computed as TFLite Micro computes it: gates in
//!   Q3.12, TFLite Micro's int16 sigmoid and tanh, and an int16 cell state on a
//!   power-of-two scale, optionally clipped. It runs a whole sequence from a zero
//!   state (`forward`) or one step from the caller's state (`step`). The importers
//!   write its parameters from the model's scales.
//! - [`QSvdf`] is TFLite's SVDF, the layer of Google's keyword-spotting models. Each
//!   frame, every filter's feature is pushed onto a history of its last `MEMORY`
//!   values, and each unit sums its filters' histories against their time weights.
//!   The caller keeps the history (`i8` or `i16`) between frames.
//! - [`QSlice`] copies one slice along an axis (SLICE, STRIDED_SLICE, a SPLIT output),
//!   as a Keras LSTM's graph reads its last time step.
//!
//! # State-space layers
//!
//! [`QStateSpace1D`] is a diagonal state space, the linear recurrence of
//! S4-style sequence models: one first-order recurrence per channel (`s = a s
//! + b x`, `y = c s + d x`), so its state is one `i32` per channel whatever
//! the sequence length, and a stream of any length runs in fixed memory.
//! [`QSelectiveStateSpace1D`] scales each channel's input drive by a
//! hard-sigmoid gate of the input (the selectivity of Mamba-style models, here
//! with no lookup table). Both run `step` by step or `forward` over a
//! sequence; their per-channel coefficients ([`SsmCoefficients`]) come from
//! `calibration::build_ssm_params` and `build_selective_gate_params`.
//!
//! # Batch normalization and the Q-format bridges
//!
//! [`QBatchNorm2D`] (NHWC) and [`QBatchNorm1D`] (a sequence of channel rows)
//! apply a batch normalization that was not folded into the layer before it:
//! per channel, `x - input_zero_point` rescaled by a Q0.31 multiplier and
//! shift, plus an offset on the output grid ([`QBatchNormChannelParams`],
//! from `calibration::build_batch_norm_params`). Where a convolution or
//! dense layer precedes the norm, `calibration::fold_batch_norm` folds it
//! into that layer's float weights and biases before quantization instead.
//!
//! [`bridge`] converts between the int8 affine grid and the Q formats
//! ([`QValue`](crate::QValue), [`QValueRoundUp`](crate::QValueRoundUp) and
//! their [`Saturating`](crate::Saturating) forms), so a model can run part in
//! int8 and part in fixed point: integer only through a multiplier and shift
//! built on the host (`calibration::build_affine_to_qvalue_int_params`,
//! `build_qvalue_to_affine_int_params`), or through `f32`.
//!
//! # Transformer building blocks
//!
//! - [`QLayerNorm1D`] normalizes each row of a `[[i8; F]; R]` sequence to zero mean and
//!   unit variance, then scales it by `gamma` (Q1.14) and adds `beta`, all in integer
//!   arithmetic ([`inv_sqrt_q30`] gives `1 / sqrt(var + epsilon)`). Its parameters come
//!   from `calibration::quantize_layer_norm_gamma`, `quantize_layer_norm_beta`,
//!   `build_layer_norm_output_params` and `quantize_layer_norm_epsilon`.
//! - [`QEmbedding`] looks token ids up in an int8 table, and moves them to another
//!   grid if it has a [`Requantizer`].
//! - [`QPositionalEncoding1D`] adds a table of positions through a [`QAdd`].
//!   `calibration::sinusoidal_positional_table` gives the usual fixed table.
//!
//! # Self-attention
//!
//! Each row of a `[[i8; E]; S]` sequence is projected to a query, a key and a value
//! of `P` features.
//!
//! | Layer | What it computes |
//! |---|---|
//! | [`QAttention1D`] | Linear attention, `Q (K^T V)`: no softmax, so its cost grows with `S` and not `S^2` |
//! | [`QMultiHeadLinearAttention1D`] | Several of them side by side, each head filling its own columns of the output |
//! | [`QAttentionSoftmax1D`] | Softmax attention, `softmax(Q K^T) V`, with the attention weights on a 1/256 grid |
//! | [`QCausalAttention1D`] | Linear, one token at a time: each key and value is folded into a running `K^T V` sum ([`QLinearKvState`]) |
//! | [`QCausalAttentionSoftmax1D`] | Softmax, one token at a time, over a [`QSoftmaxKvCache`] of at most `MAX` rows. Once it is full, further tokens attend over it without being added |
//! | [`QCrossAttention1D`], [`QCrossAttentionSoftmax1D`] | Queries from the decoder's rows, keys and values from a fixed encoder memory, with no mask |
//!
//! - **Causal layers:** `forward` over a sequence equals `step` token by token from a
//!   reset state.
//! - **Cross-attention:** `prefill` projects the memory once, into a `K^T V` matrix or a
//!   [`QSoftmaxKvCache`] of `ENC` rows, then `query` attends one
//!   decoder token at a time; `forward` does both. The memory has its own input zero
//!   point.
//! - **Softmax:** it reads a 256-entry table from `calibration::build_softmax_exp_lut`,
//!   indexed by [`softmax_lut_index`]. `calibration::attention_inv_sqrt` gives the usual
//!   `1 / sqrt(P)` score scale.
//! - **Scratch buffers** belong to the caller: [`QAttentionScratch`],
//!   [`QAttentionSoftmaxScratch`], [`QCausalSoftmaxScratch`], [`QCrossAttentionScratch`]
//!   and [`QCrossSoftmaxScratch`].
//!
//! # Elementwise operators of TensorFlow Lite
//!
//! [`QSub`] and [`QSubBroadcast`] are TFLite's SUB, with [`QAdd`]'s fields
//! and parameters (TFLite prepares SUB as ADD); the broadcast form takes the
//! smaller operand on either side (`REVERSED`). [`QMinMaxBroadcast`] is
//! MAXIMUM or MINIMUM of tensors on one grid, [`QReduceMax`] and [`QArgMax`]
//! the maximum and the index of the first maximum along an axis, and
//! [`QPRelu`] PRELU with an int8 slope tensor. [`QPad2D::forward_channels`]
//! pads along the channels too (PAD, PADV2).
//!
//! # Layout operators of TensorFlow Lite
//!
//! [`QTranspose`] permutes the dimensions of a 4-D tensor (TRANSPOSE).
//! [`QResizeNearest2D`] resizes a map by two index tables (the importers
//! write TFLite's own, computed in `f32` as TFLite computes them) and
//! [`QResizeBilinear2D`] by TFLite's integer bilinear kernel, with
//! `align_corners` or `half_pixel_centers` (RESIZE_NEAREST_NEIGHBOR,
//! RESIZE_BILINEAR). [`QBatchMatMul`] multiplies batches of int8 matrices,
//! either operand transposed or shared by every batch (BATCH_MATMUL, the
//! `Q K^T` and `weights V` products of an attention layer).
//!
//! # Test-time adaptation
//!
//! [`QTtaAdapter`] adapts a convolution ([`TtaLayer`]: [`QConv2DPerChannel`],
//! [`QDepthwiseConv2D`], [`QPointwiseConv2DPerChannel`]) to a drifting input
//! on the device, with no gradients and no float: it keeps running
//! per-channel statistics of the layer's accumulator and folds the map back
//! onto the clean statistics [`QTtaCalibrator`] measured into the layer's
//! requantizers and biases (FORGE); [`QTtaAdapter`] describes the method.
//!
//! # FFT
//!
//! [`QFft1D`] is a radix-2 FFT for vibration, audio or IMU front ends: 16-bit
//! samples, Q1.15 twiddle tables borrowed from flash, in place on the caller's
//! real and imaginary buffers. Its bin magnitudes come out in `i32`, ready for a
//! [`Requantizer`] onto an int8 grid; `calibration` builds the twiddle tables.
//! [`QRFft1D`] takes real samples, the usual case for sensors: from the same
//! tables it computes the `N / 2 + 1` bins that are not redundant with about
//! half the work.
//!
//! # Log-mel and sensor features, and anomaly scores
//!
//! Features of a frame of 16-bit samples:
//!
//! - [`QLogMelSpectrogram`]: natural-log mel energies (torchaudio's `MelSpectrogram`
//!   followed by a log), after pre-emphasis and a window. It scales each frame so that even a quiet one reaches the
//!   FFT at full scale. `calibration` builds the window, the filters and the DCT.
//! - [`QMfcc`]: turns those bands into MFCCs.
//! - [`QBandEnergies`]: log energies in any bands of FFT bins ([`bands_from_edges`]),
//!   with the broadband energy, the spectral centroid and the peak bin.
//! - [`QTimeStats`]: mean, RMS, standard deviation, peak, peak-to-peak, crest factor,
//!   skewness, excess kurtosis and zero crossings, with no FFT. Each is exact up to its
//!   final rounding (skewness and kurtosis to a relative error near 2^-29).
//!
//! Scores of how unusual an int8 feature vector is, such as log-mel bands, a network's
//! embedding or sensor readings:
//!
//! - [`QKMeansAnomaly`]: the squared distance to the nearest of `K` centroids, in units of
//!   that cluster's mean squared radius. [`QKMeansAnomalyTrainer`] learns the centroids, the feature
//!   weights and the radii on the device, one normal sample at a time, with no float
//!   and no stored data.
//! - [`QDiagGaussianAnomaly`]: the negative log-likelihood under a diagonal Gaussian
//!   mixture fitted on the host.
//! - [`QGaussianAnomaly`]: the same with full covariance matrices, which also sees a
//!   sample that breaks the correlations between features.
//! - [`QReconstructionError`]: how badly an int8 or 16x8 autoencoder copies its input,
//!   as a root mean squared error. The importers write it into the module they generate
//!   for an autoencoder (`reconstruction=True`).
//!
//! # Equivalence with tinymind (C++)
//!
//! Results match tinymind (C++) bit for bit, and through it TFLite's reference kernels
//! for the layers that TFLite has.
//!
//! - **Recurrent cells.** The table-based gates of [`QLstmCell`] and [`QGruCell`] are
//!   tinymind (C++)'s own, not TFLite's integer LSTM kernel.
//! - **Rounding.** This module rounds twice when it rescales by a multiplier and a
//!   shift, as TFLite Micro did until 2026-12-16. TFLite Micro now rounds once by
//!   default, so some outputs differ from it unless it is built with
//!   `TFLITE_SINGLE_ROUNDING=0`.
//! - **Overflow.** Where a bias, an offset or a rescaled value takes a layer's `i32` sum
//!   past its range, the sum is held at the end of the range, as in tinymind (C++). It
//!   does not wrap.
//! - **Panics.** Every function is total, whatever its arguments, and none panics.
//! - **Sizes.** A layer whose sums could overflow by their length alone does not compile.
//!   A sum takes at most 65,793 products of an `i8` weight and an input, fewer than 2^20
//!   in a [`QDenseInt4`], and at most 33,025 products of two `i8` inputs in a
//!   [`QBatchMatMul`]. Test-time adaptation samples from 2 to 2^31 output pixels.

pub(crate) mod add;
pub(crate) mod anomaly;
pub(crate) mod attention;
pub(crate) mod batchnorm;
pub mod bridge;
#[cfg(feature = "std")]
pub mod calibration;
pub(crate) mod compose;
pub(crate) mod conv;
pub(crate) mod conv_general;
pub(crate) mod cross_attention;
pub mod detection;
pub(crate) mod embedding;
pub(crate) mod features;
pub(crate) mod fft;
pub(crate) mod fomo;
pub(crate) mod int4;
pub(crate) mod layernorm;
pub(crate) mod layout;
pub(crate) mod matmul;
pub(crate) mod mel;
pub mod microfrontend;
pub(crate) mod minmax;
pub(crate) mod palette;
pub(crate) mod pool;
pub(crate) mod prelu;
pub(crate) mod recurrent;
pub(crate) mod resize;
pub(crate) mod sequence;
pub(crate) mod ssm;
#[cfg(doctest)]
mod sum_limits;
pub mod train;
pub(crate) mod tta;
pub mod uncertainty;
pub mod weight_blob;

pub use add::{QAdd, QAddBroadcast, QSub, QSubBroadcast, Tensor};
pub use anomaly::{
    QDiagGaussianAnomaly, QGaussianAnomaly, QKMeansAnomaly, QKMeansAnomalyTrainer,
    QReconstructionError, ReconstructionValue,
};
pub use attention::{
    QAttention1D, QAttentionScratch, QAttentionSoftmax1D, QAttentionSoftmaxScratch,
    QCausalAttention1D, QCausalAttentionSoftmax1D, QCausalSoftmaxScratch, QLinearKvState,
    QMultiHeadLinearAttention1D, QSoftmaxKvCache, SOFTMAX_EXP_LUT_SIZE, softmax_lut_index,
};
pub use batchnorm::{QBatchNorm1D, QBatchNorm2D, QBatchNormChannelParams};
pub use compose::{QConcat, QConcatSlice, QConcatSliceRequantized, QMul, QMulBroadcast, QPad2D};
pub use conv::{
    QConv2D, QConv2DPerChannel, QDepthwiseConv2D, QPointwiseConv2D, QPointwiseConv2DPerChannel,
};
pub use conv_general::{QConv2DGeneral, QConvTranspose2D};
pub use cross_attention::{
    QCrossAttention1D, QCrossAttentionScratch, QCrossAttentionSoftmax1D, QCrossSoftmaxScratch,
};
pub use embedding::{QEmbedding, QPositionalEncoding1D};
pub use features::{
    QBandEnergies, QSpectralSummary, QTimeStats, QTimeStatsResult, bands_from_edges,
};
pub use fft::{QFft1D, QRFft1D};
pub use fomo::{QFomoDecoder, QFomoDetection, QFomoWorkspace, fomo_to_pixels};
pub use int4::{
    INT4_UNPACK_MAX_WEIGHTS, QConv2DInt4, QDenseInt4, QDepthwiseConv2DInt4, int4_packed_bytes,
    pack_int4, unpack_int4,
};
pub use layernorm::{QLayerNorm1D, inv_sqrt_q30};
pub use layout::{QSlice, QTranspose};
pub use matmul::QBatchMatMul;
pub use mel::{QLogMelSpectrogram, QMelWorkspace, QMfcc};
pub use minmax::{QArgMax, QMinMaxBroadcast, QReduceMax};
pub use palette::{
    PALETTE_DECODE_MAX_WEIGHTS, Palette, QConv2DPalettized, QDensePalettized,
    QDepthwiseConv2DPalettized, pack_palette_indices, palette_index, palette_packed_bytes,
};
pub use pool::{QAvgPool2D, QGlobalAvgPool2D, QMaxPool2D};
pub use prelu::QPRelu;
pub use recurrent::{CellStorage, QGruCell, QLstmCell};
pub use resize::{QResizeBilinear2D, QResizeNearest2D};
pub use sequence::{QLstmSequence, QSvdf, SvdfState};
pub use ssm::{QSelectiveStateSpace1D, QStateSpace1D, SsmCoefficients};
pub use tta::{QTtaAdapter, QTtaCalibrator, QTtaTargets, TtaLayer};

/// Saturating rounding doubling high multiply: `(a * b + 2^30) >> 31`, the
/// Q0.31 multiply of gemmlowp and TFLite, with `i32::MIN * i32::MIN` saturated
/// to `i32::MAX` (C++ `saturatingRoundingDoublingHighMul`).
pub fn saturating_rounding_doubling_high_mul(a: i32, b: i32) -> i32 {
    let overflow = a == i32::MIN && b == i32::MIN;
    // |a * b| <= 2^62, so adding 2^30 cannot overflow i64.
    let ab = i64::from(a) * i64::from(b);
    let high = ((ab + (1i64 << 30)) >> 31) as i32;
    if overflow { i32::MAX } else { high }
}

/// `x / 2^exponent`, rounded to nearest with gemmlowp's tie rule (C++
/// `roundingDivideByPOT`). An `exponent` of zero or less returns `x`; the
/// documented range ends at 31, and larger exponents are treated as 31.
pub fn rounding_divide_by_pot(x: i32, exponent: i32) -> i32 {
    if exponent <= 0 {
        return x;
    }
    let exponent = exponent.min(31) as u32;
    let mask = ((1u32 << exponent) - 1) as i32;
    let remainder = x & mask;
    let threshold = (mask >> 1) + i32::from(x < 0);
    (x >> exponent) + i32::from(remainder > threshold)
}

/// `rounding_divide_by_pot(saturating_rounding_doubling_high_mul(x, multiplier),
/// exponent)` in one 64-bit rounding (C++ `roundingHighMulDivideByPOT`). Only
/// valid for `multiplier >= 0` and `2 <= exponent <= 31`, which
/// [`Requantizer::apply`] checks before calling it; the two forms then agree bit
/// for bit (a Kani proof checks that).
pub(crate) fn rounding_high_mul_divide_by_pot(x: i32, multiplier: i32, exponent: i32) -> i32 {
    // nudge = 2^(30+e) + 2^30 - [x < 0] * 2^31, assembled from 32-bit halves.
    let negative = (x as u32) >> 31;
    let nudge_high = (1u32 << (exponent - 2)).wrapping_sub(negative);
    let nudge_low = (negative << 31) | 0x4000_0000;
    let nudge = (u64::from(nudge_high) << 32) | u64::from(nudge_low);
    // The sum is formed modulo 2^64; its true value fits i64.
    let v = nudge.wrapping_add((i64::from(x) * i64::from(multiplier)) as u64);
    ((v >> 32) as u32 as i32) >> (exponent - 1)
}

/// Rescale an `i32` by a Q0.31 `multiplier` and a power-of-two `shift`, without
/// zero point or saturation to storage (gemmlowp's "MultiplyByQuantizedMultiplier",
/// C++ `multiplyByQuantizedMultiplier`). A negative `shift` left-shifts `x` first,
/// saturating to the `i32` range; a positive one divides the product with
/// rounding. Any shift is allowed: one above 31 rounds every `x` to 0, and one
/// below -31 gives what -31 gives.
pub fn multiply_by_quantized_multiplier(x: i32, multiplier: i32, shift: i32) -> i32 {
    let left_shift = if shift < 0 { shift.unsigned_abs() } else { 0 };
    let right_shift = shift.max(0);

    let shifted = if left_shift > 30 {
        // Any non-zero x saturates; 2^31 itself is not representable.
        if x > 0 {
            i32::MAX
        } else if x < 0 {
            i32::MIN
        } else {
            0
        }
    } else if left_shift > 0 {
        // x * 2^left_shift fits i32 exactly when x lies in
        // [-2^(31 - left_shift), 2^(31 - left_shift) - 1].
        let limit = i32::MAX >> left_shift;
        if x > limit {
            i32::MAX
        } else if x < -limit - 1 {
            i32::MIN
        } else {
            x * (1 << left_shift)
        }
    } else {
        x
    };

    let scaled = saturating_rounding_doubling_high_mul(shifted, multiplier);
    if right_shift > 31 {
        0
    } else {
        rounding_divide_by_pot(scaled, right_shift)
    }
}

/// `x * 2^n`, saturated to the `i32` range, for [`QAdd`]: the left shift in
/// [`multiply_by_quantized_multiplier`].
pub(crate) fn saturating_shl(x: i32, n: u32) -> i32 {
    if n > 30 {
        // Any non-zero x saturates; 2^31 itself is not representable.
        if x > 0 {
            i32::MAX
        } else if x < 0 {
            i32::MIN
        } else {
            0
        }
    } else if n > 0 {
        // x * 2^n fits i32 exactly when x lies in [-2^(31 - n), 2^(31 - n) - 1].
        let limit = i32::MAX >> n;
        if x > limit {
            i32::MAX
        } else if x < -limit - 1 {
            i32::MIN
        } else {
            x * (1 << n)
        }
    } else {
        x
    }
}

/// Rescales an `i32` accumulator to int8 storage (C++ `Requantizer<int32_t,
/// int8_t>`).
///
/// `multiplier` (Q0.31) and `shift` encode the ratio
/// `input_scale * weight_scale / output_scale`, and a negative `shift` means the
/// ratio is above one. `zero_point` is the output tensor's, and the result
/// saturates to `[qmin, qmax]` (usually `[-128, 127]`; raise `qmin` to the zero
/// point to fuse a ReLU). Build one from float scales with
/// `calibration::build_requantizer` on the host (`std` feature), or write the
/// five integers out as constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requantizer {
    /// Q0.31 fixed-point multiplier, normally in `[2^30, 2^31)`.
    pub multiplier: i32,
    /// Power-of-two exponent: positive divides, negative multiplies.
    /// `calibration::quantize_multiplier` returns one in `-31..=31`; above that
    /// every accumulator scales to 0, and below it the result is that of -31.
    pub shift: i32,
    /// Output tensor zero point.
    pub zero_point: i8,
    /// Lowest output value.
    pub qmin: i8,
    /// Highest output value.
    pub qmax: i8,
}

impl Requantizer {
    /// Rescale `acc`, add the zero point and saturate to `[qmin, qmax]`.
    pub fn apply(&self, acc: i32) -> i8 {
        let scaled = if self.one_rounding() {
            // The common case (a scale ratio below 0.25): one rounding, equal to
            // the two-step form below bit for bit.
            rounding_high_mul_divide_by_pot(acc, self.multiplier, self.shift)
        } else {
            // This path can reach the i32 rails, where adding the zero point
            // would overflow; clamping to +-2^30 first gives the same final
            // result for int8 storage.
            let rail = 1 << 30;
            multiply_by_quantized_multiplier(acc, self.multiplier, self.shift).clamp(-rail, rail)
        };
        self.add_zero_point_and_clamp(scaled)
    }

    /// True when [`apply`](Self::apply) takes its one-rounding path: a
    /// non-negative multiplier and a shift in `2..=31` (a scale ratio below
    /// 0.25), as in nearly every imported layer (C++ `oneRounding`).
    #[inline]
    pub(crate) fn one_rounding(&self) -> bool {
        self.multiplier >= 0 && (2..=31).contains(&self.shift)
    }

    /// [`apply`](Self::apply) for a requantizer with [`one_rounding`] true:
    /// the same result without the general path's code (C++
    /// `applyOneRounding`). Dense layers check every requantizer once and then
    /// run a loop that calls only this, so the general path does not hold
    /// registers in their output loop (on the Cortex-M0+, whose instructions
    /// mostly reach eight registers, it made the dot product spill). The shift
    /// is masked so that a call outside that contract stays total.
    ///
    /// [`one_rounding`]: Self::one_rounding
    #[inline]
    pub(crate) fn apply_one_rounding(&self, acc: i32) -> i8 {
        let shift = 2 + (self.shift.wrapping_sub(2) & 31).min(29);
        self.add_zero_point_and_clamp(rounding_high_mul_divide_by_pot(acc, self.multiplier, shift))
    }

    /// Add the zero point to a rescaled accumulator and saturate.
    #[inline]
    fn add_zero_point_and_clamp(&self, scaled: i32) -> i8 {
        let mut with_zp = scaled + i32::from(self.zero_point);
        // Two separate tests, as in the C++: with qmin > qmax the result is
        // qmax (and `clamp` would panic).
        if with_zp < i32::from(self.qmin) {
            with_zp = i32::from(self.qmin);
        }
        if with_zp > i32::from(self.qmax) {
            with_zp = i32::from(self.qmax);
        }
        with_zp as i8
    }
}

/// [`Requantizer::apply`] with the work that does not depend on the
/// accumulator done once (C++ `detail::FastRequantizer`): on the fused path
/// the output zero point folds into the rounding nudge. The C++ form takes
/// only the full int8 range; this one also takes the narrower ranges of a fused
/// ReLU, saturating in `apply`'s order. Layers prepare one per filter
/// and run their pixel loop once per form. A Kani proof checks it equals
/// `apply` for every accumulator wherever [`FastRequantizer::new`] accepts the
/// requantizer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastRequantizer {
    multiplier: i32,
    nudge_high: u32,
    high_shift: u32,
    qmin: i32,
    qmax: i32,
}

impl FastRequantizer {
    /// The fast form, or `None` where `apply` must take its general path: a
    /// negative multiplier, a shift outside `2..=31`, or a zero-point term
    /// above 2^29 (which could carry out of the nudge's high word).
    pub(crate) fn new(rq: &Requantizer) -> Option<Self> {
        if rq.multiplier < 0 || !(2..=31).contains(&rq.shift) {
            return None;
        }
        let zp_term = i64::from(rq.zero_point) * (1i64 << (rq.shift - 1));
        if zp_term.abs() > 1 << 29 {
            return None;
        }
        Some(FastRequantizer {
            multiplier: rq.multiplier,
            nudge_high: ((1i64 << (rq.shift - 2)) + zp_term) as u32,
            high_shift: (rq.shift - 1) as u32,
            qmin: rq.qmin.into(),
            qmax: rq.qmax.into(),
        })
    }

    /// `rq.apply(acc)` for the requantizer this was prepared from.
    #[inline]
    pub(crate) fn apply(&self, acc: i32) -> i8 {
        let negative = (acc as u32) >> 31;
        let high = self.nudge_high.wrapping_sub(negative);
        let low = (negative << 31) | 0x4000_0000;
        let nudge = (u64::from(high) << 32) | u64::from(low);
        let v = nudge.wrapping_add((i64::from(acc) * i64::from(self.multiplier)) as u64);
        let mut r = ((v >> 32) as u32 as i32) >> (self.high_shift & 31);
        // Two tests in `apply`'s order: with qmin > qmax the result is qmax.
        if r < self.qmin {
            r = self.qmin;
        }
        if r > self.qmax {
            r = self.qmax;
        }
        r as i8
    }
}

/// Whether an `i32` holds any sum of `sizes[0] * sizes[1] * ..` products of an
/// `i8` weight and an `i8` input less its zero point: 65,793 of them, each at
/// most 128 * 255 in size. Every layer that adds up such products in an `i32`
/// asserts it at compile time.
pub(crate) const fn weight_sum_fits(sizes: &[usize]) -> bool {
    let mut products = 1usize;
    let mut i = 0;
    while i < sizes.len() {
        products = match products.checked_mul(sizes[i]) {
            Some(n) => n,
            None => return false,
        };
        i += 1;
    }
    products <= (i32::MAX / (128 * 255)) as usize
}

/// A layer's output sum, `bias` plus the weight sum, held at the ends of
/// `i32`: `total` is the same sum, but wrapped. The weight sum on its own
/// always fits (see [`weight_sum_fits`]), so it is what `total` differs from
/// `bias` by, and only adding a very large bias can leave the range.
#[inline]
pub(crate) fn held_total(total: i32, bias: i32) -> i32 {
    bias.saturating_add(total.wrapping_sub(bias))
}

/// Whether `bias` plus any sum of `products` weight products fits an `i32`, so
/// that the total needs no [`held_total`]. True of every bias a converted
/// model has in practice; one test per filter instead of one per output.
#[inline]
pub(crate) fn bias_never_overflows(bias: i32, products: usize) -> bool {
    let largest = products.saturating_mul(128 * 255).min(i32::MAX as usize) as u32;
    bias.unsigned_abs() <= i32::MAX as u32 - largest
}

/// `sum_i w[i] * (x[i] - zero_point)` in `i32` (C++
/// `dotProductWithZeroPoint`, scalar path), for no more products than always
/// fit.
pub(crate) fn dot_with_zero_point<const N: usize>(x: &[i8; N], w: &[i8; N], zero_point: i8) -> i32 {
    const {
        assert!(
            weight_sum_fits(&[N]),
            "too many inputs: the i32 sum could overflow (at most 65,793)"
        )
    };
    x.iter().zip(w).fold(0i32, |acc, (&x, &w)| {
        acc.wrapping_add(i32::from(w) * (i32::from(x) - i32::from(zero_point)))
    })
}

/// Whether the dense layers work through their weights four rows at a time
/// ([`dense_outputs`]). Both forms give the same outputs. On a Cortex-M4F and
/// a Cortex-M7 the four rows pay: the digits MLP went from 19,149 to 14,257
/// and from 7,837 to 5,665 cycles. ARMv6-M, whose eight low registers cannot
/// hold four sums and five pointers, keeps one row at a time. It is told
/// apart by its lack of 32-bit atomic instructions, the closest sign stable
/// Rust's `cfg` offers. `--cfg tinymind_armv6m_paths` selects the ARMv6-M
/// form on any target, so the differential fuzzer can check it on the host
/// (see `lib.rs`).
const FOUR_ROWS: bool = cfg!(all(target_has_atomic = "32", not(tinymind_armv6m_paths)));

/// Fewest inputs for which four rows at a time are used (as the C++'s
/// `DotRows4`): with 8 inputs they made an autoencoder's 8 x 48 layer slower
/// on both cores.
const FOUR_ROWS_MIN_INPUTS: usize = 16;

/// Every output of a dense layer: `requantize(o, sum)` of output `o`'s bias
/// and dot product. With `FOUR`, the outputs are computed four at a time, so
/// each input is read, and has the zero point subtracted, once for four rows.
#[inline(always)]
pub(crate) fn dense_outputs<const FOUR: bool, const IN: usize, const OUT: usize>(
    input: &[i8; IN],
    weights: &[[i8; IN]; OUT],
    biases: Option<&[i32; OUT]>,
    zero_point: i8,
    requantize: impl Fn(usize, i32) -> i8,
) -> [i8; OUT] {
    const {
        assert!(
            weight_sum_fits(&[IN]),
            "too many inputs: the i32 sum could overflow (at most 65,793)"
        )
    };
    let bias = |o: usize| biases.map_or(0, |b| b.get(o).copied().unwrap_or(0));
    let mut output = [0i8; OUT];
    let (mut outs, mut rows) = (&mut output[..], &weights[..]);
    let mut o = 0;
    if FOUR && IN >= FOUR_ROWS_MIN_INPUTS {
        let mut outs4 = outs.chunks_exact_mut(4);
        let mut rows4 = rows.chunks_exact(4);
        for (out4, w) in (&mut outs4).zip(&mut rows4) {
            if let [w0, w1, w2, w3] = w {
                let sums = dot_rows4(input, [w0, w1, w2, w3], zero_point);
                for (out, sum) in out4.iter_mut().zip(sums) {
                    *out = requantize(o, bias(o).saturating_add(sum));
                    o += 1;
                }
            }
        }
        rows = rows4.remainder();
        outs = outs4.into_remainder();
    }
    for (out, row) in outs.iter_mut().zip(rows) {
        let sum = dot_with_zero_point(input, row, zero_point);
        *out = requantize(o, bias(o).saturating_add(sum));
        o += 1;
    }
    output
}

/// The [`dot_with_zero_point`] of `x` with each of four weight rows (C++ `DotRows4`).
#[inline(always)]
pub(crate) fn dot_rows4<const N: usize>(x: &[i8; N], w: [&[i8; N]; 4], zero_point: i8) -> [i32; 4] {
    let [w0, w1, w2, w3] = w;
    let [mut a0, mut a1, mut a2, mut a3] = [0i32; 4];
    for ((((&x, &w0), &w1), &w2), &w3) in x.iter().zip(w0).zip(w1).zip(w2).zip(w3) {
        let x = i32::from(x) - i32::from(zero_point);
        a0 = a0.wrapping_add(i32::from(w0) * x);
        a1 = a1.wrapping_add(i32::from(w1) * x);
        a2 = a2.wrapping_add(i32::from(w2) * x);
        a3 = a3.wrapping_add(i32::from(w3) * x);
    }
    [a0, a1, a2, a3]
}

/// A quantized fully connected layer with `IN` int8 inputs and `OUT` int8
/// outputs (C++ `QDense<int8_t, int8_t, int32_t, int8_t, IN, OUT>`).
///
/// The layer borrows its weights and biases, so they can live in flash as
/// `static` or `const` data. Weights are `weights[output][input]` (row-major,
/// as PyTorch and TFLite store them), symmetric int8. Biases are in the
/// accumulator's scale (`input_scale * weight_scale`); `None` means no bias.
#[derive(Clone, Copy, Debug)]
pub struct QDense<'a, const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One `i32` bias per output, or `None`.
    pub biases: Option<&'a [i32; OUT]>,
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// Rescales each accumulator to the output tensor's grid.
    pub requantizer: Requantizer,
}

impl<const IN: usize, const OUT: usize> QDense<'_, IN, OUT> {
    /// One forward pass.
    pub fn forward(&self, input: &[i8; IN]) -> [i8; OUT] {
        let rq = &self.requantizer;
        if rq.one_rounding() {
            self.forward_with(input, |acc| rq.apply_one_rounding(acc))
        } else {
            self.forward_with(input, |acc| rq.apply(acc))
        }
    }

    /// The output loop, with the requantizer's form chosen once by `forward`.
    #[inline(always)]
    fn forward_with(&self, input: &[i8; IN], requantize: impl Fn(i32) -> i8) -> [i8; OUT] {
        dense_outputs::<FOUR_ROWS, IN, OUT>(
            input,
            self.weights,
            self.biases,
            self.input_zero_point,
            |_, acc| requantize(acc),
        )
    }
}

/// A quantized fully connected layer with one [`Requantizer`] per output: the
/// per-channel weight quantization TFLite applies to dense layers by default
/// (C++ `QPointwiseConv2DPerChannel` over a 1x1 input, which is a dense layer).
/// Otherwise the same as [`QDense`].
#[derive(Clone, Copy, Debug)]
pub struct QDensePerChannel<'a, const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: &'a [[i8; IN]; OUT],
    /// One `i32` bias per output, or `None`.
    pub biases: Option<&'a [i32; OUT]>,
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// `requantizers[o]` rescales output `o`.
    pub requantizers: &'a [Requantizer; OUT],
}

impl<const IN: usize, const OUT: usize> QDensePerChannel<'_, IN, OUT> {
    /// One forward pass.
    pub fn forward(&self, input: &[i8; IN]) -> [i8; OUT] {
        if self.requantizers.iter().all(Requantizer::one_rounding) {
            self.forward_with(input, Requantizer::apply_one_rounding)
        } else {
            self.forward_with(input, Requantizer::apply)
        }
    }

    /// The output loop, with the requantizers' form chosen once by `forward`.
    #[inline(always)]
    fn forward_with(
        &self,
        input: &[i8; IN],
        requantize: impl Fn(&Requantizer, i32) -> i8,
    ) -> [i8; OUT] {
        dense_outputs::<FOUR_ROWS, IN, OUT>(
            input,
            self.weights,
            self.biases,
            self.input_zero_point,
            |o, acc| self.requantizers.get(o).map_or(0, |rq| requantize(rq, acc)),
        )
    }
}

/// Quantized ReLU: clamp at the tensor's zero point, which represents 0.0
/// (C++ `qrelu`).
pub fn qrelu(x: i8, zero_point: i8) -> i8 {
    if x < zero_point { zero_point } else { x }
}

/// Quantized ReLU6: clamp to `[zero_point, q_six]`, where `q_six` is 6.0 in the
/// tensor's grid (C++ `qrelu6`).
pub fn qrelu6(x: i8, zero_point: i8, q_six: i8) -> i8 {
    if x < zero_point {
        zero_point
    } else if x > q_six {
        q_six
    } else {
        x
    }
}

/// Entries in an int8 activation lookup table: one per int8 input.
pub const LUT_SIZE: usize = 256;

/// Index of `x` in an activation lookup table: -128 maps to 0, 0 to 128 and 127
/// to 255 (C++ `qActivationLUTIndex`).
pub fn lut_index(x: i8) -> usize {
    usize::from((x as u8).wrapping_add(128))
}

/// Apply a 256-entry int8 lookup table, such as a sigmoid or tanh table built by
/// `calibration::build_sigmoid_lut` (C++ `qApplyLUT`).
pub fn apply_lut(x: i8, lut: &[i8; LUT_SIZE]) -> i8 {
    lut[lut_index(x)]
}

/// `x * 2^exponent`, saturating to the `i32` range, for `1 <= exponent <= 30`
/// (gemmlowp `SaturatingRoundingMultiplyByPOT`, C++
/// `fixedPointMulByPOTSaturating`).
fn mul_by_pot_saturating(x: i32, exponent: u32) -> i32 {
    let threshold = ((1u32 << (31 - exponent)) - 1) as i32;
    if x > threshold {
        i32::MAX
    } else if x < -threshold {
        i32::MIN
    } else {
        x * (1 << exponent)
    }
}

/// `exp(a)` for `a <= 0`: `a` in Q5.26, the result in Q0.31 (gemmlowp
/// `exp_on_negative_values`, C++ `fixedPointExpOnNegativeValues`). A Taylor
/// series around -1/8 covers the fraction within a quarter; each whole quarter
/// multiplies in a constant `exp(-2^k)`.
pub(crate) fn exp_on_negative_values(a: i32) -> i32 {
    const ONE_QUARTER: i32 = 1 << 24;
    // exp(-1/8) in Q0.31.
    const EXP_OF_MINUS_ONE_EIGHTH: i32 = 1_895_147_668;
    // exp(-1/4), exp(-1/2), exp(-1), exp(-2), exp(-4), exp(-8), exp(-16) in Q0.31.
    const EXP_OF_MINUS_POWER_OF_TWO: [i32; 7] = [
        1_672_461_947,
        1_302_514_674,
        790_015_084,
        290_630_308,
        39_332_535,
        720_401,
        242,
    ];

    let a_mod_quarter_minus_one_quarter = (a & (ONE_QUARTER - 1)) - ONE_QUARTER;

    // exp on [-1/4, 0): Taylor series around -1/8, in Q0.31. These values are
    // bounded whatever `a` is (an exhaustive test covers every fraction).
    let x = a_mod_quarter_minus_one_quarter * 32 + (1 << 28);
    let x2 = saturating_rounding_doubling_high_mul(x, x);
    let x3 = saturating_rounding_doubling_high_mul(x2, x);
    let x4 = saturating_rounding_doubling_high_mul(x2, x2);
    let x4_over_4 = rounding_divide_by_pot(x4, 2);
    let series = rounding_divide_by_pot(
        saturating_rounding_doubling_high_mul(x4_over_4 + x3, 715_827_883) + x2,
        1,
    );
    let mut result = EXP_OF_MINUS_ONE_EIGHTH
        + saturating_rounding_doubling_high_mul(EXP_OF_MINUS_ONE_EIGHTH, x + series);

    // The whole quarters. Wraps only for a > 0, outside the domain.
    let remainder = a_mod_quarter_minus_one_quarter.wrapping_sub(a);
    for (k, &factor) in EXP_OF_MINUS_POWER_OF_TWO.iter().enumerate() {
        if remainder & (1 << (24 + k)) != 0 {
            result = saturating_rounding_doubling_high_mul(result, factor);
        }
    }

    if a == 0 { i32::MAX } else { result }
}

/// `1 / (1 + a)` for `a` in `[0, 1)`, both in Q0.31, by three Newton-Raphson
/// steps (gemmlowp `one_over_one_plus_x_for_x_in_0_1`, C++
/// `fixedPointOneOverOnePlusX`).
pub(crate) fn one_over_one_plus_x(a: i32) -> i32 {
    // (1 + a) / 2, rounded half away from zero; fits i32 for every a.
    let sum = i64::from(a) + i64::from(i32::MAX);
    let half_denominator = ((sum + if sum >= 0 { 1 } else { -1 }) / 2) as i32;

    // Newton-Raphson in Q2.29 from the initial guess 48/17 - 32/17 * d. The
    // sums stay in range for `a` in the domain; outside it they wrap.
    let mut x =
        1_515_870_810 + saturating_rounding_doubling_high_mul(half_denominator, -1_010_580_540);
    let one: i32 = 1 << 29;
    for _ in 0..3 {
        let one_minus_half_denominator_times_x =
            one.wrapping_sub(saturating_rounding_doubling_high_mul(half_denominator, x));
        x = x.wrapping_add(mul_by_pot_saturating(
            saturating_rounding_doubling_high_mul(x, one_minus_half_denominator_times_x),
            2,
        ));
    }
    mul_by_pot_saturating(x, 1)
}

/// Int8 softmax over a row of logits, bit-exact with TFLite's int8 softmax
/// (the TFLite Micro reference kernel, which CMSIS-NN's `arm_softmax_s8` also
/// reproduces), in gemmlowp fixed point (C++ `QSoftmaxFixedPoint1D`).
///
/// The output is on TFLite's probability grid, scale 1/256 and zero point
/// -128: -128 is 0 and 127 is 255/256. The three parameters depend only on the
/// input tensor's scale and the softmax's beta; compute them on the host with
/// `calibration::build_softmax` (`std` feature), as TFLite Micro does, or write
/// them out as constants.
///
/// For each row: subtract the maximum, take `exp((x - max) * input_scale *
/// beta)` in Q5.26 -> Q0.31 for every `x - max >= diff_min` (the rest
/// contribute 0), sum the terms in Q12.19, invert the sum by Newton-Raphson and
/// scale each term by it. Pure integer arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QSoftmax {
    /// Q0.31 multiplier of `input_scale * beta`, at least 0; a negative one
    /// counts as 0, which gives every logit within `diff_min` the same share.
    pub input_multiplier: i32,
    /// Left shift applied with the multiplier, `0..=30`; one outside that range
    /// counts as the nearest end of it.
    pub input_left_shift: i32,
    /// At most 0: a logit further than this below the row's maximum gets
    /// probability 0. One above 0 counts as 0, which keeps the maximum only.
    pub diff_min: i32,
}

impl QSoftmax {
    /// Softmax over one row of `N` int8 logits in the input tensor's grid. `N`
    /// must be in `1..512` (a compile error otherwise), as in TFLite: the sum
    /// of the exponentials must fit its Q12.19 accumulator.
    pub fn forward<const N: usize>(&self, input: &[i8; N]) -> [i8; N] {
        const { assert!(N > 0 && N < 512, "QSoftmax needs 1 to 511 logits per row") };
        const ACCUMULATION_INTEGER_BITS: i32 = 12;

        // A negative multiplier would make the exponent's argument positive.
        let multiplier = self.input_multiplier.max(0);
        // The shift is limited to the range in which `1 << shift` is positive.
        // A difference that the shift takes out of `i32` counts as below
        // `diff_min`, which from `calibration::build_softmax` is never lower
        // than this limit. Above 0, not even the maximum would count.
        let left_shift = self.input_left_shift.clamp(0, 30) as u32;
        let diff_min = self.diff_min.clamp(-(i32::MAX >> left_shift), 0);
        let exp_of = |diff: i32| {
            let scaled = saturating_rounding_doubling_high_mul(
                diff.wrapping_mul(1 << left_shift),
                multiplier,
            );
            exp_on_negative_values(scaled)
        };

        let max = i32::from(input.iter().copied().fold(i8::MIN, i8::max));

        // Each term is at most 1.0 = 2^19 in Q12.19, so with fewer than 512
        // terms the sum stays below 2^28.
        let mut sum_of_exps: i32 = 0;
        for &x in input {
            let diff = i32::from(x) - max;
            if diff >= diff_min {
                sum_of_exps = sum_of_exps.wrapping_add(rounding_divide_by_pot(
                    exp_of(diff),
                    ACCUMULATION_INTEGER_BITS,
                ));
            }
        }

        // The maximum contributes exactly 1.0, so the sum is at least 2^19:
        // normalise it to [1, 2) and invert.
        let headroom_plus_one = (sum_of_exps as u32).leading_zeros();
        let shifted_sum_minus_one = (sum_of_exps as u32)
            .checked_shl(headroom_plus_one)
            .unwrap_or(0)
            .wrapping_sub(1 << 31) as i32;
        let shifted_scale = one_over_one_plus_x(shifted_sum_minus_one);
        let exponent = (ACCUMULATION_INTEGER_BITS - headroom_plus_one as i32) + 31 - 8;

        let mut output = [-128i8; N];
        for (out, &x) in output.iter_mut().zip(input) {
            let diff = i32::from(x) - max;
            if diff >= diff_min {
                // exponent >= 3, so the rounded value is within +-2^28.
                let q = rounding_divide_by_pot(
                    saturating_rounding_doubling_high_mul(shifted_scale, exp_of(diff)),
                    exponent,
                ) - 128;
                *out = q.clamp(-128, 127) as i8;
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four rows at a time give each output the sum one row at a time does,
    /// on both sides of the input count from which they are used and for every
    /// remainder of the output count.
    #[test]
    fn dense_four_rows_match_one_row() {
        fn check<const IN: usize, const OUT: usize>(state: &mut u32) {
            let mut byte = || {
                *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (*state >> 24) as i8
            };
            for _ in 0..8 {
                let input: [i8; IN] = core::array::from_fn(|_| byte());
                let weights: [[i8; IN]; OUT] =
                    core::array::from_fn(|_| core::array::from_fn(|_| byte()));
                let biases: [i32; OUT] = core::array::from_fn(|_| i32::from(byte()) << 20);
                let zero_point = byte();
                for biases in [None, Some(&biases)] {
                    // Every bit of the sum, through the output and its index.
                    for shift in [0, 8, 16, 24] {
                        let take = |o: usize, acc: i32| (acc >> shift) as i8 ^ o as i8;
                        let expect: [i8; OUT] = core::array::from_fn(|o| {
                            let dot = dot_with_zero_point(&input, &weights[o], zero_point);
                            take(o, biases.map_or(0, |b| b[o]).wrapping_add(dot))
                        });
                        let four = dense_outputs::<true, IN, OUT>(
                            &input, &weights, biases, zero_point, take,
                        );
                        let one = dense_outputs::<false, IN, OUT>(
                            &input, &weights, biases, zero_point, take,
                        );
                        assert_eq!(four, expect, "{IN} x {OUT}, four rows");
                        assert_eq!(one, expect, "{IN} x {OUT}, one row");
                    }
                }
            }
        }
        let mut state = 7;
        check::<15, 8>(&mut state);
        check::<16, 3>(&mut state);
        check::<16, 4>(&mut state);
        check::<17, 5>(&mut state);
        check::<33, 10>(&mut state);
        check::<64, 7>(&mut state);
    }

    /// The dense layers take the one-rounding loop only when every
    /// requantizer allows it; a layer with one general-path requantizer must
    /// still give `apply`'s results on every output.
    #[test]
    fn dense_requantizer_forms() {
        const IN: usize = 5;
        const OUT: usize = 4;
        let weights: [[i8; IN]; OUT] =
            core::array::from_fn(|o| core::array::from_fn(|i| (o as i8 * 37 - i as i8 * 29) | 1));
        let biases: [i32; OUT] = [1000, -2000, 300, -40];
        let input: [i8; IN] = [-128, -3, 0, 77, 127];
        let fast = Requantizer {
            multiplier: 1_518_500_250,
            shift: 9,
            zero_point: -5,
            qmin: -128,
            qmax: 127,
        };
        // A ratio of 2 (shift -1): the general, saturating path.
        let general = Requantizer {
            multiplier: 1 << 30,
            shift: -1,
            zero_point: 3,
            qmin: -100,
            qmax: 90,
        };
        let expect = |rqs: &[Requantizer; OUT]| -> [i8; OUT] {
            core::array::from_fn(|o| {
                rqs[o].apply(biases[o].wrapping_add(dot_with_zero_point(&input, &weights[o], -7)))
            })
        };
        for rqs in [[fast; OUT], [fast, fast, general, fast], [general; OUT]] {
            let layer = QDensePerChannel {
                weights: &weights,
                biases: Some(&biases),
                input_zero_point: -7,
                requantizers: &rqs,
            };
            assert_eq!(layer.forward(&input), expect(&rqs), "{rqs:?}");
        }
        for rq in [fast, general] {
            let layer = QDense {
                weights: &weights,
                biases: Some(&biases),
                input_zero_point: -7,
                requantizer: rq,
            };
            assert_eq!(layer.forward(&input), expect(&[rq; OUT]), "{rq:?}");
        }
        assert!(fast.one_rounding() && !general.one_rounding());
    }

    /// About 1.0 in Q0.31.
    const Q31_ONE: i32 = i32::MAX;

    fn i8_requant(multiplier: i32, shift: i32, zero_point: i8) -> Requantizer {
        Requantizer {
            multiplier,
            shift,
            zero_point,
            qmin: -128,
            qmax: 127,
        }
    }

    // Known answers from tinymind unit_test/quantization.
    #[test]
    fn high_mul_saturates_min_squared() {
        assert_eq!(
            saturating_rounding_doubling_high_mul(i32::MIN, i32::MIN),
            i32::MAX
        );
    }

    #[test]
    fn rounding_divide_by_pot_cases() {
        assert_eq!(rounding_divide_by_pot(1234, 0), 1234);
        assert_eq!(rounding_divide_by_pot(-1234, 0), -1234);
        assert_eq!(rounding_divide_by_pot(1234, -3), 1234);
        for (x, expected) in [
            (8, 1),
            (11, 1),
            (12, 2),
            (15, 2),
            (-8, -1),
            (-12, -2),
            (-11, -1),
            (-13, -2),
        ] {
            assert_eq!(rounding_divide_by_pot(x, 3), expected, "{x} / 8");
        }
    }

    #[test]
    fn requantizer_known_answers() {
        let identity = i8_requant(Q31_ONE, 0, 0);
        assert_eq!(
            [identity.apply(0), identity.apply(50), identity.apply(-50)],
            [0, 50, -50]
        );
        assert_eq!([identity.apply(1000), identity.apply(-1000)], [127, -128]);
        let halve = i8_requant(Q31_ONE, 1, 0);
        assert_eq!(
            [halve.apply(100), halve.apply(-100), halve.apply(0)],
            [50, -50, 0]
        );
        let double = i8_requant(Q31_ONE, -1, 0);
        assert_eq!([double.apply(30), double.apply(-30)], [60, -60]);
        let zp = i8_requant(Q31_ONE, 0, 10);
        assert_eq!(
            [
                zp.apply(0),
                zp.apply(50),
                zp.apply(-50),
                zp.apply(200),
                zp.apply(-200)
            ],
            [10, 60, -40, 127, -128]
        );
    }

    /// tinymind (C++)'s `requantizer_saturating_path_at_int32_rails`, int8 part: the
    /// saturating path's +-2^30 clamp gives the exact result, the rescaled value
    /// plus the zero point clamped in i64.
    #[test]
    fn requantizer_saturating_path_at_rails() {
        let accs = [
            i32::MIN,
            i32::MIN + 1,
            -(1 << 30) - 1,
            -(1 << 30),
            -(1 << 30) + 1,
            -70000,
            -1,
            0,
            1,
            70000,
            (1 << 30) - 1,
            1 << 30,
            (1 << 30) + 1,
            i32::MAX - 1,
            i32::MAX,
        ];
        let multipliers = [0, 1, 1 << 30, Q31_ONE, -1, i32::MIN];
        let zero_points: [i8; 5] = [-128, -127, 0, 126, 127];
        let bounds: [[i8; 2]; 4] = [[-128, 127], [0, 127], [-128, 0], [0, 0]];
        let mut cases = 0;
        for shift in -31..=1 {
            for multiplier in multipliers {
                for zero_point in zero_points {
                    for [qmin, qmax] in bounds {
                        let rq = Requantizer {
                            multiplier,
                            shift,
                            zero_point,
                            qmin,
                            qmax,
                        };
                        for acc in accs {
                            let sum =
                                i64::from(multiply_by_quantized_multiplier(acc, multiplier, shift))
                                    + i64::from(zero_point);
                            let expected = sum.clamp(i64::from(qmin), i64::from(qmax));
                            assert_eq!(i64::from(rq.apply(acc)), expected);
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert!(cases > 10_000);
    }

    #[test]
    fn dense_known_answers() {
        let unit = i8_requant(Q31_ONE, 0, 0);
        let w1 = [[1, 1]];
        let layer = QDense {
            weights: &w1,
            biases: Some(&[0]),
            input_zero_point: 0,
            requantizer: unit,
        };
        assert_eq!(layer.forward(&[3, 5]), [8]);
        let w2 = [[2, 1], [-1, 3]];
        let layer = QDense {
            weights: &w2,
            biases: Some(&[0, 0]),
            input_zero_point: 0,
            requantizer: unit,
        };
        assert_eq!(layer.forward(&[1, 2]), [4, 5]);
        let layer = QDense {
            weights: &w1,
            biases: Some(&[10]),
            input_zero_point: 0,
            requantizer: unit,
        };
        assert_eq!(layer.forward(&[3, 5]), [18]);
        let w3 = [[2]];
        let layer = QDense {
            weights: &w3,
            biases: None,
            input_zero_point: 0,
            requantizer: unit,
        };
        assert_eq!(layer.forward(&[4]), [8]);
    }

    #[test]
    fn per_channel_dense_matches_dense_with_shared_requantizer() {
        let rq = Requantizer {
            multiplier: 1_200_000_000,
            shift: 6,
            zero_point: -3,
            qmin: -128,
            qmax: 127,
        };
        let weights = [[12, -7, 100], [-128, 5, 9]];
        let biases = [1000, -2000];
        let input = [-128, 0, 77];
        let shared = QDense {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: -5,
            requantizer: rq,
        };
        let per_channel = QDensePerChannel {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: -5,
            requantizers: &[rq, rq],
        };
        assert_eq!(per_channel.forward(&input), shared.forward(&input));
        // A different requantizer on output 1 changes only output 1.
        let other = Requantizer { shift: 4, ..rq };
        let mixed = QDensePerChannel {
            requantizers: &[rq, other],
            ..per_channel
        };
        let (a, b) = (mixed.forward(&input), shared.forward(&input));
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
    }

    #[test]
    fn activations() {
        assert_eq!([qrelu(-5, 0), qrelu(5, 0), qrelu(-128, -10)], [0, 5, -10]);
        assert_eq!(
            [qrelu6(-5, 0, 60), qrelu6(30, 0, 60), qrelu6(100, 0, 60)],
            [0, 30, 60]
        );
        assert_eq!(
            [lut_index(-128), lut_index(0), lut_index(127)],
            [0, 128, 255]
        );
        let mut lut = [0i8; LUT_SIZE];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = (i as i32 - 128) as i8;
        }
        assert_eq!(apply_lut(-7, &lut), -7);
    }

    /// Every fraction the Taylor step of `exp_on_negative_values` can see (its
    /// result depends on `a` only through `a mod 2^24`), with overflow checks on
    /// in this debug build: none of its plain additions overflows. Also exp(0)
    /// is 1 and the result never increases as `a` falls.
    #[test]
    fn softmax_exp_every_fraction() {
        let mut previous = exp_on_negative_values(0);
        assert_eq!(previous, i32::MAX);
        for a in (-(1 << 24)..0).rev() {
            let e = exp_on_negative_values(a);
            assert!(
                e > 0 && e <= previous,
                "exp({a}) = {e}, previous {previous}"
            );
            previous = e;
        }
        // Accuracy against f64 at whole and fractional points in Q5.26.
        for a in [-(1 << 26), -(3 << 24), -(5 << 26) - 12_345, -(31 << 26)] {
            let got = f64::from(exp_on_negative_values(a)) / 2f64.powi(31);
            let want = (f64::from(a) / 2f64.powi(26)).exp();
            // gemmlowp (and so TFLite) is accurate to about 1e-7 here.
            assert!((got - want).abs() < 1e-6, "exp({a}): {got} vs {want}");
        }
    }

    /// `one_over_one_plus_x` across its domain [0, 1) in Q0.31, against f64.
    #[test]
    fn softmax_reciprocal() {
        for a in (0..i32::MAX).step_by(4093).chain([i32::MAX]) {
            let got = f64::from(one_over_one_plus_x(a)) / 2f64.powi(31);
            let want = 1.0 / (1.0 + f64::from(a) / 2f64.powi(31));
            assert!((got - want).abs() < 1e-8, "1/(1+{a}): {got} vs {want}");
        }
    }

    #[test]
    fn softmax_basics() {
        // Params for input scale 0.1, beta 1 (TFLite Micro computes these).
        let softmax = QSoftmax {
            input_multiplier: 1_717_986_918,
            input_left_shift: 23,
            diff_min: -248,
        };
        // One logit: probability 1, which saturates to 127.
        assert_eq!(softmax.forward(&[5]), [127]);
        // Order is kept, and the probabilities sum to about 1 (256 steps).
        let y = softmax.forward(&[10, 20, 30]);
        assert!(y[0] < y[1] && y[1] < y[2]);
        let total: i32 = y.iter().map(|&v| i32::from(v) + 128).sum();
        assert!((254..=258).contains(&total), "{y:?}");
        // A logit at or below diff_min from the maximum gets exactly 0.
        assert_eq!(softmax.forward(&[127, -128])[1], -128);
    }
}
