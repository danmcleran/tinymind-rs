//! On-device training of a frozen int8 network: backward passes and sparse
//! SGD updates for the int8 layers (C++ `cpp/qtrain.hpp`).
//!
//! The layers keep their deployed form: int8 weights with one scale per
//! output channel (`s_w[c]`), `i32` biases in units of `s_x * s_w[c]`, and
//! int8 activations. A training step runs the network forward as usual,
//! keeping the int8 activations of the layers it will backpropagate through,
//! then walks back from the loss with deltas held in a [`TrainValue`]: `f32`,
//! `f64`, a [`QValue`], or a
//! [`QValueRoundUp`] (tinymind (C++) generates its
//! fixed-point training code in Q12.20 with rounded products,
//! `QValueRoundUp<i32, 20>`). As everywhere in the crate a delta is `-dL/dz`
//! for a real value `z`, and a parameter moves by `+learning_rate * delta *
//! input`.
//!
//! Every quantity is the real-valued one: the layer is treated as its
//! dequantized self, `W = s_w * W_q` and `b = s_x * s_w * b_q`, so a delta
//! here is the delta float training would see. A step is taken in real units
//! and written back in the parameter's own integer units:
//!
//! ```text
//! b_q[c]    += round(learning_rate * sum delta[c] / (s_x * s_w[c]))
//! W_q[c][i] += round(learning_rate * sum delta[c] * x[i] / s_w[c])
//! ```
//!
//! with `x[i] = s_x * (x_q[i] - x_zero_point)`. In the integer parameter's
//! units this is the step of Quantization-Aware Scaling (Lin et al.,
//! "On-Device Training Under 256KB Memory", 2022): SGD on the integer graph
//! behaves like SGD in float. A step is rounded to nearest, ties away from
//! zero, so a weight step under half an LSB leaves the weight unchanged;
//! weights saturate to `[-127, 127]` and biases to the `i32` range.
//!
//! Which parameters train is the caller's choice (the paper's "sparse
//! update"): the biases alone (no stored input activation is needed for
//! them), the weights of selected layers, or the weights of selected output
//! channels (`channels`).
//!
//! A requantized output is a clamp of the accumulator, and a fused ReLU or
//! ReLU6 is the same clamp. The backward pass treats the clamp as the
//! identity except where it bit: a delta whose output sits on its
//! requantizer's `qmin` or `qmax` is zeroed ([`mask_saturated_deltas`] and
//! its siblings), which is ReLU's derivative for a fused ReLU and the
//! straight-through estimator with a saturation mask otherwise.
//!
//! Within a layer, compute the input deltas before updating the weights
//! (they use the old weights), then update the biases and weights. Each
//! `input_deltas` overwrites its input's deltas, or with `accumulate` adds to
//! them: a tensor that feeds several layers (a residual block's input) takes
//! the sum of their deltas. [`add_deltas`] adds the deltas of a layer that only
//! passes them on.
//!
//! # Limits in fixed point
//!
//! No delta, sum or step wraps, because a wrapped one has the wrong sign and moves the
//! weights away from the target. A value that does not fit the format becomes the nearest
//! one that does. A sum is limited once, at its end, so one that leaves the format on the
//! way and comes back is not changed.
//!
//! So that every sum fits 64 bits, a delta times a weight scale is held at 2^55 units of
//! the format's last bit, divided by the number of weights that read one input. That is
//! far past what a real model has.
//!
//! These do not compile, since a sum could still pass 64 bits:
//!
//! - more than 2^24 output pixels in `update_biases` and `update_weights`,
//! - more than 2^55 weights that read one input in `input_deltas`,
//! - a pool, with any type of delta, whose window has 2^31 taps or more.
//!
//! Where the deltas are small enough that nothing can leave the format, a layer adds them
//! up in the format itself. That gives the same results in less time.
//!
//! # Which layers
//!
//! The passes are associated functions of the forward layer types, which carry the
//! geometry (C++ `QBackward<Layer, ValueType>`):
//!
//! | Layer | What its passes do |
//! |---|---|
//! | [`QDense`], [`QDensePerChannel`] | Input deltas, weights and biases |
//! | [`QPointwiseConv2D`], [`QPointwiseConv2DPerChannel`] | The same |
//! | [`QConv2D`], [`QConv2DPerChannel`] | The same. A 1x1 kernel gives the pointwise layer's results |
//! | [`QDepthwiseConv2D`] | The same |
//! | [`QMaxPool2D`] | Passes a delta to the window's first input equal to the maximum |
//! | [`QAvgPool2D`], [`QGlobalAvgPool2D`] | Share a delta equally among the window's inputs |
//!
//! The weights, biases and inputs are the caller's arrays, `&mut` where a pass updates
//! them. Tensors are NHWC, as in the forward layers.
//!
//! ```
//! use tinymind::int8::QDense;
//! use tinymind::int8::train::QTrainScales;
//!
//! // A 2 -> 1 dense layer with s_x = 0.5 and s_w = 0.25.
//! let mut weights = [[8i8, -4]];
//! let mut biases = [0i32];
//! let input = [3i8, 1]; // zero point 1: x = 0.5 * (2, 0) = (1, 0)
//! let scales = QTrainScales {
//!     input_scale: 0.5f32,
//!     inverse_input_scale: 2.0,
//!     weight_scales: &[0.25],
//!     inverse_weight_scales: &[4.0],
//! };
//! let deltas = [1.0f32];
//!
//! let mut input_deltas = [0.0f32; 2];
//! QDense::<2, 1>::input_deltas(&weights, &scales, &deltas, &mut input_deltas, false);
//! assert_eq!(input_deltas, [2.0, -1.0]); // delta * s_w * W_q
//!
//! QDense::<2, 1>::update_biases(&mut biases, &scales, &deltas, 0.25);
//! assert_eq!(biases, [2]); // 0.25 / (0.5 * 0.25)
//! QDense::<2, 1>::update_weights(&mut weights, &input, 1, &scales, &deltas, 0.25, None);
//! assert_eq!(weights, [[9, -4]]); // 0.25 * 1 * 1 / 0.25 = one LSB on w[0]
//! ```

#[cfg(doc)]
use crate::int8::{
    QAvgPool2D, QConv2D, QConv2DPerChannel, QDense, QDensePerChannel, QDepthwiseConv2D,
    QGlobalAvgPool2D, QMaxPool2D, QPointwiseConv2D, QPointwiseConv2DPerChannel,
};
#[cfg(doc)]
use crate::{QValue, QValueRoundUp};

mod conv;
mod dense;
mod depthwise;
mod pool;
mod steps;
pub(crate) mod sums;
#[cfg(test)]
mod tests;
pub(crate) mod values;

pub use steps::{
    QTrainScales, add_deltas, mask_clamped_deltas, mask_saturated_deltas,
    mask_saturated_deltas_per_channel,
};
pub use values::TrainValue;

/// Doctests of the compile-time limits on what an exact input delta sums: at
/// its limit (`N`) each pass compiles, one past it it does not in fixed point
/// and does in `f32`, except for a pool, whose window is limited for every
/// type. Compiled for `cargo test --doc` only.
#[cfg(doctest)]
mod sum_limits {
    macro_rules! sum_limits {
        ($($name:ident: $limit:literal, $past:literal, $float:literal, $pass:literal),* $(,)?) => {$(
            #[doc = concat!(
                "```\nuse tinymind::{Q16_16, int8::*};\n",
                "const N: usize = ", $limit, ";\ntype V = Q16_16;\nlet _ = ", $pass, " as *const ();\n```\n",
                "```", $float, "\nuse tinymind::int8::*;\n",
                "const N: usize = ", $past, ";\ntype V = f32;\nlet _ = ", $pass, " as *const ();\n```\n",
                "```compile_fail\nuse tinymind::{Q16_16, int8::*};\n",
                "const N: usize = ", $past, ";\ntype V = Q16_16;\nlet _ = ", $pass, " as *const ();\n```",
            )]
            struct $name;
        )*};
    }

    sum_limits!(
        Dense: "1 << 55", "(1 << 55) + 1", "", "QDense::<1, N>::input_deltas::<V>",
        Pointwise: "1 << 55", "(1 << 55) + 1", "",
            "QPointwiseConv2D::<1, N>::input_deltas::<V, 1, 1>",
        Conv: "1 << 55", "(1 << 55) + 1", "",
            "QConv2D::<1, 1, 1, N, 1, 1, 0, 0, 0, 0>::input_deltas::<V, 1, 1, 1, 1>",
        ConvRows: "1 << 55", "(1 << 55) + 1", "",
            "QConv2D::<1, N, 1, 1, 1, 1, 0, 0, 0, 0>::input_deltas::<V, N, 1, 1, 1>",
        ConvColumns: "1 << 55", "(1 << 55) + 1", "",
            "QConv2D::<1, 1, N, 1, 1, 1, 0, 0, 0, 0>::input_deltas::<V, 1, N, 1, 1>",
        DepthwiseColumns: "1 << 55", "(1 << 55) + 1", "",
            "QDepthwiseConv2D::<1, 1, N, 1, 1, 0, 0, 0, 0>::input_deltas::<V, 1, N, 1, 1>",
        Depthwise: "1 << 55", "(1 << 55) + 1", "",
            "QDepthwiseConv2D::<1, N, 1, 1, 1, 0, 0, 0, 0>::input_deltas::<V, N, 1, 1, 1>",
        MaxPool: "(1 << 31) - 1", "1 << 31", "compile_fail",
            "QMaxPool2D::<N, 1, 1, 1>::input_deltas::<V, { 2 * N }, 1, 1, { N + 1 }, 1>",
        AvgPool: "(1 << 31) - 1", "1 << 31", "compile_fail",
            "QAvgPool2D::<N, 1, 1, 1>::input_deltas::<V, { 2 * N }, 1, 1, { N + 1 }, 1>",
        GlobalAvgPool: "(1 << 31) - 1", "1 << 31", "compile_fail",
            "QGlobalAvgPool2D::input_deltas::<V, N, 1, 1>",
    );
}

/// Doctests of the compile-time limit on the outputs a step sums over
/// (`step_limit`): 4096 x 4096 of them compile, 4096 x 4097 do not in fixed
/// point and do in `f32`. Taking a pass's address is enough to check it, so no
/// tensor of that size is made. Compiled for `cargo test --doc` only.
#[cfg(doctest)]
mod step_limits {
    macro_rules! step_limits {
        ($($name:ident: $pass:literal),* $(,)?) => {$(
            #[doc = concat!(
                "```\nuse tinymind::{Q16_16, int8::*};\n",
                "const OW: usize = 4096;\ntype V = Q16_16;\nlet _ = ", $pass, " as *const ();\n```\n",
                "```\nuse tinymind::int8::*;\n",
                "const OW: usize = 4097;\ntype V = f32;\nlet _ = ", $pass, " as *const ();\n```\n",
                "```compile_fail\nuse tinymind::{Q16_16, int8::*};\n",
                "const OW: usize = 4097;\ntype V = Q16_16;\nlet _ = ", $pass, " as *const ();\n```",
            )]
            struct $name;
        )*};
    }

    step_limits!(
        PointwiseBiases: "QPointwiseConv2D::<1, 1>::update_biases::<V, 4096, OW>",
        PointwiseWeights: "QPointwiseConv2D::<1, 1>::update_weights::<V, 4096, OW>",
        ConvBiases: "QConv2D::<1, 1, 1, 1, 1, 1, 0, 0, 0, 0>::update_biases::<V, 4096, OW>",
        ConvWeights:
            "QConv2D::<1, 1, 1, 1, 1, 1, 0, 0, 0, 0>::update_weights::<V, 4096, OW, 4096, OW>",
        DepthwiseBiases: "QDepthwiseConv2D::<1, 1, 1, 1, 1, 0, 0, 0, 0>::update_biases::<V, 4096, OW>",
        DepthwiseWeights:
            "QDepthwiseConv2D::<1, 1, 1, 1, 1, 0, 0, 0, 0>::update_weights::<V, 4096, OW, 4096, OW>",
    );
}
