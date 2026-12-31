//! Rust port of the tinymind (C++) neural network library. Both libraries run
//! networks in fixed point (Q formats) and in floating point (`f32` and `f64`).
//!
//! Scope: Q16.16 and Q8.8 arithmetic, wrapping or saturating
//! ([`Saturating`], tinymind (C++)'s `MinMaxSaturatePolicy`), the round-half-up multiply of
//! [`QValueRoundUp`] (the training passes' fixed-point deltas, and with tanh and
//! sigmoid the format of the recurrent networks in tinymind (C++)'s examples), and a
//! fixed-point square root ([`Sqrt`]); ReLU, [`Linear`] and the tanh and sigmoid
//! lookup-table activations; `f32` and `f64` as network value types (their
//! [`Tanh`] and [`Sigmoid`] need the `std` or `libm` feature, as do the
//! floating-point `AdamFloat` and `RmsPropFloat` and the `f32`/`f64` softmax
//! of `head::DenseHead`); trainable networks with up
//! to seven hidden layers
//! ([`NeuralNetwork`] over [`Dense`] layers, trained with SGD and momentum,
//! [`Adam`] or [`RmsProp`], with optional gradient clipping, L2 weight decay
//! and a step-decay learning-rate schedule ([`training`], which also has
//! early stopping and scheduled sampling; the decay and the schedule also apply to
//! [`MultilayerPerceptron`] and the recurrent networks)) and their
//! inference-only form ([`InferenceNetwork`] over [`InferenceDense`] layers:
//! the weights only, tinymind (C++)'s `IsTrainable = false`); a one-hidden-layer
//! perceptron that
//! trains on the device ([`MultilayerPerceptron`]) or only runs trained weights
//! ([`InferencePerceptron`], tinymind (C++)'s `IsTrainable = false`); the
//! trainable networks give a classifier's class from the output logits
//! (`predicted_class`), which the saturating sigmoid table cannot tie; int8
//! affine-quantized inference ([`int8`]: dense layers, 2D convolutions (standard,
//! depthwise and pointwise; dilated, grouped or with a depth multiplier;
//! transposed), pooling (also padded), elementwise addition, subtraction,
//! multiplication, maximum and minimum (also with a broadcast operand), PReLU,
//! padding (along the channels too), concatenation, the maximum and arg-max
//! along an axis, quantized activations,
//! a TFLite-exact softmax, LSTM and GRU cells, TFLite's integer LSTM over a
//! whole sequence and SVDF, diagonal state-space layers (S4-style, also
//! input-gated), standalone batch normalization, bridges between the int8
//! grid and the Q formats ([`int8::bridge`], for models run part in int8 and
//! part in fixed point), layer normalization, token embeddings and positional
//! encodings, self-attention (linear, softmax, causal with a KV cache,
//! multi-head) and cross-attention, slices, transposes, nearest and bilinear resizing,
//! batched matrix products, int4 weights packed two per
//! byte, palettized weights (TFLite Micro's LUT compression), weight blobs that
//! bind a generated model's trained values at run time (tinymind (C++)'s
//! format), SSD detection post-processing, FOMO centroid detection,
//! on-device training of a frozen
//! int8 network (backward passes and sparse SGD updates of its int8 weights
//! and biases), test-time adaptation of int8 convolutions to a drifting input
//! (FORGE, integer only), radix-2 FFTs on 16-bit
//! samples, complex or real-input, a log-mel spectrogram and MFCC front end,
//! integer sensor features (log energies in any bands of FFT bins, and a
//! window's time-domain statistics up to kurtosis),
//! TensorFlow Lite Micro's micro_speech audio front end (bit for bit),
//! uncertainty gating (margin and probability scores, conformal and
//! streaming thresholds, an abstention gate, and a temporal score over a
//! stream with fitted integer weights), and anomaly scores (k-means with an on-device
//! trainer, a Gaussian mixture with diagonal or full covariance matrices, or an
//! autoencoder's reconstruction error)), TFLite's 16x8 scheme with int16 activations and int8
//! weights ([`int16x8`]: dense, convolution, depthwise and pooling layers,
//! addition, activation tables and softmax, TFLite Micro's int16 sigmoid, tanh
//! and softmax), quantized decision trees and gradient-boosted
//! ensembles ([`tree`], over a node pool or packed as tinymind (C++)'s compact
//! policy packs them), Q-learning, tabular or with a deep Q-network
//! ([`qlearn`]), recurrent networks
//! ([`recurrent::LstmNetwork`], [`recurrent::GruNetwork`],
//! [`recurrent::ElmanNetwork`], and an Elman network's weights alone,
//! [`recurrent::InferenceElman`]), and head-only fine-tuning ([`head`]:
//! a trainable dense head and a nearest-class-mean head that adapt a frozen
//! model on the device from a few labelled samples). Every part produces the same bits as
//! tinymind (C++) (floating point: with `std` on a glibc host). [`rand`] re-implements glibc's `rand()`, which tinymind (C++)'s
//! examples use for weight initialisation and sampling, so they can be
//! reproduced bit for bit. The library is `no_std` and allocation-free, like tinymind (C++)'s
//! freestanding build.
//!
//! # How it is checked
//!
//! CI checks this code on every change:
//!
//! - **Against the C++.** Every ported path is compared bit for bit with
//!   tinymind (C++)'s own build, calibration included.
//! - **By proof.** [Kani](https://github.com/model-checking/kani) harnesses prove,
//!   for every input at the sizes they use, that the fixed-point operations match
//!   their definitions (division: that it never panics) and that the layers and
//!   networks never panic.
//! - **For panics.** A Cortex-M firmware image that calls every public function of
//!   the `no_std` library links only if no path to a panic is left in it.
//!
//! Every night, CI also fuzzes the two libraries against each other: fourteen
//! libFuzzer harnesses fail if the results differ, the Rust panics or an input
//! hangs.
//!
//! Separately, [tinymind-rattle](https://github.com/danmcleran/tinymind-rattle)
//! proves things about an adapted copy, on x86-64 Linux, with the research-preview
//! language Rattle: what 99% of its functions return or change, and that every
//! layer's `forward` and every training step of a network or head returns without a
//! panic, under stated conditions. The copy is of version 0.9.0, with more than 90%
//! of its lines of code unchanged. That work found seventeen faults, all fixed. Some
//! contracts say only part of it: for training in `f32` and `f64` they give the
//! operations and their order, not how near a result is to the exact one:
//! [what is proved, and what is not](https://danmcleran.github.io/tinymind-rs/rattle).
//!
//! # Features
//!
//! - `std`: host-side calibration (`int8::calibration`,
//!   `int16x8::calibration`), and the math
//!   (`tanh`, `exp`, `pow`, `sqrt`) of the `f32`/`f64` [`Tanh`], [`Sigmoid`],
//!   `AdamFloat`, `RmsPropFloat` and `head::SoftmaxExp`, from the platform (bit-identical to
//!   tinymind (C++) on a glibc host).
//! - `libm`: the same float math without `std`, from the `libm` crate (for a
//!   Cortex-M4F, say); within a few ulps of glibc, not bit-identical.
//!
//! # Example
//!
//! Train a 2-4-1 network on XOR in Q16.16, as tinymind (C++)'s `examples/xor` does
//! (the `xor` example in this repository is the full port, bit-exact with the C++):
//!
//! ```
//! use tinymind::rand::GlibcRand;
//! use tinymind::{MultilayerPerceptron, Q16_16, Sigmoid, Tanh};
//!
//! // 2 inputs, 4 tanh hidden neurons, 1 sigmoid output.
//! type Net = MultilayerPerceptron<Q16_16, Tanh, Sigmoid, 2, 4, 1>;
//!
//! // Initial weights in [-0.5, 0.5] (raw Q16.16 units), from glibc-compatible rand().
//! let mut init = GlibcRand::new(1);
//! let mut nn = Net::new(|| Q16_16::from_raw(init.next_i32() % 65537 - 32768));
//!
//! let mut rng = GlibcRand::new(7);
//! for _ in 0..20_000 {
//!     let (a, b) = (rng.next_i32() & 1, rng.next_i32() & 1);
//!     let target = [Q16_16::from_int(a ^ b)];
//!     nn.feed_forward(&[Q16_16::from_int(a), Q16_16::from_int(b)]);
//!     if !nn.calculate_error(&target).is_within_zero_tolerance() {
//!         nn.train(&target);
//!     }
//! }
//!
//! for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
//!     nn.feed_forward(&[Q16_16::from_int(a), Q16_16::from_int(b)]);
//!     let p = nn.learned_values()[0].to_f64();
//!     assert_eq!(p >= 0.5, a ^ b == 1, "{a} ^ {b}: p = {p}");
//! }
//! ```
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

// A few kernels take a different code shape on ARMv6-M (Cortex-M0/M0+),
// chosen with `cfg!(target_has_atomic = "32")`: the two shapes give the same
// results. Building with `--cfg tinymind_armv6m_paths` selects the ARMv6-M
// shapes on any target, so the host checks that run with it (the
// differential fuzzer's replay, scripts/fuzz-diff.sh) cover the code a
// Cortex-M0+ runs. It is a test switch, not a feature: no user should need it.

// Host-side calibration (`int8::calibration`) needs f32::exp and f32::tanh.
#[cfg(feature = "std")]
extern crate std;

pub mod activation;
#[cfg(doctest)]
mod format_limits;
pub mod head;
pub mod int16x8;
pub mod int8;
mod lut;
pub mod network;
pub mod neuralnet;
pub mod optimizer;
pub mod qformat;
pub mod qlearn;
pub mod rand;
pub mod recurrent;
pub mod training;
pub mod tree;

#[cfg(kani)]
mod kani_proofs;

pub use activation::{Activation, Linear, Relu, Sigmoid, Tanh};
pub use network::{
    Dense, InferenceDense, InferenceLayers, InferenceNetwork, Layers, NeuralNetwork,
};
pub use neuralnet::{InferencePerceptron, MultilayerPerceptron};
pub use optimizer::{Adam, Optimizer, RmsProp, Sgd};
#[cfg(any(feature = "std", feature = "libm"))]
pub use optimizer::{AdamFloat, RmsPropFloat};
#[allow(deprecated)]
pub use qformat::Fixed;
pub use qformat::{Q8_8, Q16_16, QFormat, QValue, QValueRoundUp, Saturating, Scalar, Sqrt};
