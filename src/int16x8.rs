//! TensorFlow Lite's 16x8 scheme: int16 activations with int8 weights.
//!
//! Compared with [`int8`](crate::int8), activations have more resolution and take twice
//! the RAM. Weights stay `i8` with zero point 0. Biases and sums are `i64`, as in TFLite
//! and TFLite Micro.
//!
//! A layer computes `acc[o] = bias[o] + sum_i weight[o][i] * (input[i] - input_zero_point)`
//! in `i64`. A 64-bit [`Requantizer`] then rescales it to the output's `i16` grid, exactly
//! as TFLite's 64-bit `MultiplyByQuantizedMultiplier` does. TFLite requires int16 tensors
//! to have zero point 0; these layers accept any.
//!
//! # What is here
//!
//! | For | Use |
//! |---|---|
//! | Dense layers | [`QDense`], [`QDensePerChannel`] |
//! | Convolution | [`QConv2D`], [`QConv2DPerChannel`], [`QDepthwiseConv2D`]; a pointwise one is a 1x1 [`QConv2D`] or [`QConv2DPerChannel`] |
//! | Pooling | [`QMaxPool2D`], [`QAvgPool2D`], [`QGlobalAvgPool2D`] |
//! | Addition | [`QAdd`] (TFLite's int16 ADD), with [`Requantizer32`] |
//! | Sigmoid and tanh | [`sigmoid_int16`] and [`tanh_int16`], whose input scale is an [`InputRescale`] (TFLite Micro's), or a 513-entry interpolated table with [`apply_lut`] (TFLite's) |
//! | Softmax | [`QSoftmax::forward`] (TFLite's) or [`QSoftmax::forward_micro`] (TFLite Micro's), bit for bit |
//! | A model file with int32 biases | [`acc32`]: the same weight layers with `i32` biases and sums |
//! | Parameters from real scales, on the host | `calibration` (feature `std`) |
//!
//! # From an int8 model to a 16x8 one
//!
//! The layers have the [`int8`](crate::int8) layers' names, shapes and conventions. To
//! convert a model made of them, change the activation type, the bias type and the
//! requantizers. The weights need no new calibration.
//!
//! # Rounding
//!
//! [`QAdd`], [`QSoftmax`] and the layers of [`acc32`] rescale in 32 bits and round twice,
//! as TFLite Micro did by default until 2026-12-16, or once if the program is compiled for
//! that ([`SINGLE_ROUNDING`](crate::int8::SINGLE_ROUNDING)). For the softmax this changes
//! results only if its input scale times its beta is below about 7.6e-5. The other layers
//! give the same results either way.

mod activation;
mod add;
mod conv;
pub(crate) mod dense;
mod pool;
pub(crate) mod requantize;

pub mod acc32;
#[cfg(feature = "std")]
pub mod calibration;
mod sigmoid_table;
mod softmax_tables;

pub use activation::{InputRescale, LUT_SIZE, QSoftmax, apply_lut, sigmoid_int16, tanh_int16};
pub use add::{QAdd, Tensor};
pub use conv::{QConv2D, QConv2DPerChannel, QDepthwiseConv2D};
pub use dense::{QDense, QDensePerChannel};
pub use pool::{QAvgPool2D, QGlobalAvgPool2D, QMaxPool2D};
pub use requantize::{LayerRequantizer, Requantizer, Requantizer32};
