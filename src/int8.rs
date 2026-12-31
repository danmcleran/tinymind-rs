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
//! [What is ported](https://danmcleran.github.io/tinymind-rs/ported)
//! names the tinymind (C++) header that each part is ported from.
//!
//! # How a layer is called
//!
//! | Method | Of | What it does |
//! |---|---|---|
//! | `forward(&input, &mut output)` | Every layer | Computes the output into an array of yours, which it never reads |
//! | `step(&input, &mut state, ..)` | Layers that work through a sequence | One time step. The state is yours and carries over to the next call |
//!
//! Some take more: attention needs an array to work in. The FFTs of [`QFft1D`] work in place,
//! and features and anomaly scores, which are a few numbers, are returned.
//!
//! A layer is a plain struct with public fields and changes nothing in itself. Those that
//! learn have methods of their own ([`train`], [`QTtaAdapter`]). The networks of the Q formats,
//! `f32` and `f64` return their output instead, from `feed_forward`.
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

mod activation;
pub(crate) mod dense;
mod requantize;
pub(crate) mod softmax;
#[cfg(test)]
mod tests;

pub use activation::{LUT_SIZE, apply_lut, lut_index, qrelu, qrelu6};
pub(crate) use dense::dot_with_zero_point;
pub use dense::{QDense, QDensePerChannel};
pub(crate) use requantize::{
    FastRequantizer, bias_never_overflows, held_total, rounding_high_mul_divide_by_pot,
    saturating_shl, weight_sum_fits,
};
pub use requantize::{
    Requantizer, multiply_by_quantized_multiplier, rounding_divide_by_pot,
    saturating_rounding_doubling_high_mul,
};
pub use softmax::QSoftmax;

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
pub use recurrent::{CellStorage, GruParams, LstmParams, QGruCell, QLstmCell};
pub use resize::{QResizeBilinear2D, QResizeNearest2D};
pub use sequence::{QLstmSequence, QSvdf, SvdfState};
pub use ssm::{QSelectiveStateSpace1D, QStateSpace1D, SsmCoefficients};
pub use tta::{QTtaAdapter, QTtaCalibrator, QTtaTargets, TtaLayer};
