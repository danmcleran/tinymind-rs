//! Host-side calibration: turning real scales into the integer parameters and tables
//! that the int8 layers use. Needs the `std` feature.
//!
//! Run these functions on the host and embed the results as constants. The
//! [importers](https://danmcleran.github.io/tinymind-rs/import) do that for a whole model.
//!
//! | For | Start with |
//! |---|---|
//! | A tensor's range and scale | [`RangeObserver`], [`affine_params_asymmetric`], [`affine_params_symmetric`] |
//! | A dense layer of a trained network | [`build_dense`] |
//! | Another layer's output scale | [`build_requantizer`] |
//! | Weights | [`per_channel_symmetric_scales`], [`quantize`], [`quantize_int4_per_channel`] |
//! | Biases | `round(bias / (input_scale * weight_scale))`, as an `i32`; for the LSTM and GRU cells [`quantize_gate_biases`] |
//! | A layer with parameters or tables of its own | Mostly a `build_` function, such as [`build_add`] or [`build_lstm_params`]; the layer's documentation says what it needs |
//!
//! **Unusable values are refused.** Every `build_` function that takes a scale returns a
//! [`CalibrationError`] for one that is not finite and above zero, and so do the range
//! functions for a NaN or an infinity. The `quantize` functions, which run once per value, do not: a
//! value past the ends of the integer becomes the nearest end, and a NaN 0. A scale is a
//! constant of your model, so `unwrap` is often good enough: it stops on the host, not on the
//! device, and prints which argument was wrong.
//!
//! Each function names its tinymind (C++) counterpart. The float arithmetic follows the
//! C++ step for step, and `exp`, `tanh` and the like come from the system's math library
//! in both, so the results are the same on the same platform.

mod activation;
mod anomaly;
mod bridge;
mod dense;
mod detection;
mod error;
mod recurrent;
mod scales;
mod signal;
#[cfg(test)]
mod tests;
mod transformer;

pub use activation::{
    SIGMOID_LUT_OUTPUT_SCALE, TANH_LUT_OUTPUT_SCALE, build_sigmoid_lut, build_softmax,
    build_tanh_lut,
};
pub use anomaly::{
    DiagGaussianParams, GaussianParams, build_diag_gaussian_anomaly, build_gaussian_anomaly,
    build_reconstruction_error,
};
pub use bridge::{
    build_affine_to_qvalue_int_params, build_batch_norm_params, build_qvalue_to_affine_int_params,
    fold_batch_norm,
};
pub use dense::{DenseParams, build_dense};
pub use detection::{
    build_detection_center_table, build_detection_half_size_table, detection_score_threshold,
};
pub use error::CalibrationError;
pub(crate) use error::{check_scale, range_ends};
pub use recurrent::{
    GruScales, LstmScales, SelectiveGateParams, SsmParams, build_gru_params, build_lstm_params,
    build_selective_gate_params, build_ssm_params, quantize_gate_biases,
};
pub use scales::{
    Int4Weights, RangeObserver, affine_params_asymmetric, affine_params_symmetric, build_add,
    build_mul_requantizer, build_requantizer, build_rescaler, dequantize,
    per_channel_symmetric_scales, quantize, quantize_int4_per_channel, quantize_multiplier,
};
pub use signal::{
    FftTwiddles, MelFilterbank, SignalRfftTwiddles, build_band_edges_from_hz, build_dct_matrix,
    build_fft_twiddles, build_hann_window, build_log_spaced_band_edges, build_mel_filterbank,
    build_signal_rfft_twiddles, hz_to_mel, mel_filter_weight, mel_to_hz,
};
pub use transformer::{
    attention_inv_sqrt, build_layer_norm_output_params, build_softmax_exp_lut,
    quantize_layer_norm_beta, quantize_layer_norm_epsilon, quantize_layer_norm_gamma,
    sinusoidal_positional_table,
};
