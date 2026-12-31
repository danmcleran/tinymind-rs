//! Neural networks for microcontrollers, and for almost anything else that Rust
//! compiles for: training and inference with no operating system, no heap and no
//! required dependency.
//!
//! This is the Rust port of [tinymind (C++)](https://github.com/danmcleran/tinymind),
//! and every part gives the same bits as the C++ (floating point: with `std` on a
//! glibc host). Networks are plain fixed-size arrays, sized by const generics, so a
//! size that does not fit is a compile error.
//!
//! # Where to start
//!
//! | To do this | Use |
//! |---|---|
//! | Train a small network on the device | [`MultilayerPerceptron`], as in the [example](#example) below |
//! | Train a deeper one, with up to seven hidden layers | [`NeuralNetwork`] |
//! | Learn from sequences | [`recurrent::LstmNetwork`], [`recurrent::GruNetwork`] or [`recurrent::ElmanNetwork`] |
//! | Only run a trained network | [`InferencePerceptron`], [`InferenceNetwork`] or [`recurrent::InferenceElman`]: the weights alone |
//! | Run a model from PyTorch, ONNX or TensorFlow Lite | [`int8`], or [`int16x8`] from ONNX and TensorFlow Lite, with the [importers](https://danmcleran.github.io/tinymind-rs/import), which write the Rust code |
//! | Turn a network trained with this crate into int8 | `int8::calibration::build_dense` (feature `std`), in [four steps](https://danmcleran.github.io/tinymind-rs/float-to-int8) |
//! | Run a scikit-learn, XGBoost or LightGBM tree model | [`tree`], with its [importer](https://danmcleran.github.io/tinymind-rs/trees) |
//! | Adapt a shipped model on the device | [`head`], [`int8::train`] or [`int8::QTtaAdapter`] |
//! | Learn by trial and error | [`qlearn`] |
//! | Watch a sensor for unusual data | [`int8`]'s [features and anomaly scores](int8#log-mel-and-sensor-features-and-anomaly-scores) |
//!
//! # Modules
//!
//! | Module | What is in it |
//! |---|---|
//! | [`qformat`] | Fixed-point numbers: [`Q16_16`] and [`Q8_8`], rounding up ([`QValueRoundUp`]) or saturating ([`Saturating`]), a square root ([`Sqrt`]), and [`Scalar`], the trait of every network's value type |
//! | [`activation`] | [`Relu`], [`Linear`], [`Tanh`] and [`Sigmoid`]; lookup tables in fixed point |
//! | [`neuralnet`] | A perceptron with one hidden layer |
//! | [`network`] | Networks of one to eight [`Dense`] layers |
//! | [`recurrent`] | LSTM, GRU and Elman networks |
//! | [`optimizer`] | [`Sgd`] with momentum, [`Adam`] and [`RmsProp`] |
//! | [`training`] | Weight decay, a learning-rate schedule, early stopping and scheduled sampling |
//! | [`head`] | A trainable last layer, or a nearest-class-mean classifier, on top of a frozen model |
//! | [`qlearn`] | Q-learning, with a table or a deep Q-network |
//! | [`tree`] | Decision trees and gradient-boosted ensembles |
//! | [`int8`] | Int8 layers as TensorFlow Lite quantizes them, from dense and convolution to attention, with audio and sensor features, anomaly scores, on-device training and more; its page has a [list](int8#find-a-layer) |
//! | [`int16x8`] | The same scheme with int16 activations, for more precision |
//! | [`rand`] | glibc's `rand()`, so that the examples repeat the C++ runs bit for bit |
//!
//! # Value types
//!
//! Networks run in fixed point (Q formats) or in floating point (`f32` and `f64`).
//! Fixed point needs no feature and no floating-point unit. In floating point,
//! [`Tanh`], [`Sigmoid`], the optimizers `AdamFloat` and `RmsPropFloat`, and the
//! softmax of [`head::DenseHead`] need the `std` or `libm` [feature](#features).
//!
//! To pick a class, use the trainable networks' `predicted_class`. It compares the
//! values before the last activation, because the fixed-point sigmoid is flat for large inputs, so
//! that confident outputs tie.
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
//! proves things about an adapted copy of version 0.8.0 and the few changes since, on x86-64 Linux, with the
//! research-preview language Rattle. More than 90% of the lines of code are
//! unchanged in it.
//!
//! - 99% of its functions have a proved contract on what they return or change.
//! - Every layer's `forward` and every training step of a network or head is proved
//!   to return without a panic, under stated conditions.
//! - The work found seventeen faults, all fixed.
//!
//! Some contracts say only part of a result. For training in `f32` and `f64` they
//! give the operations and their order, not how near a result is to the exact one.
//! See [what is proved, and what is not](https://danmcleran.github.io/tinymind-rs/rattle).
//!
//! # Features
//!
//! Both are off by default. The library is `no_std` and allocation-free without them.
//!
//! | Feature | What it adds | Compared with the C++ |
//! |---|---|---|
//! | `std` | Calibration on the host (`int8::calibration`, `int16x8::calibration`), and `tanh`, `exp`, `pow` and `sqrt` for `f32` and `f64` from the platform | Bit-identical on a glibc host |
//! | `libm` | The same `f32` and `f64` math without `std`, from the `libm` crate, for example on a Cortex-M4F | Within a few units in the last place |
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

/// The README's code, so that it compiles and runs with the documentation tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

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
