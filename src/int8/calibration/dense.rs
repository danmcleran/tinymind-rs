//! A dense layer from trained weights.

#[cfg(doc)]
use super::activation::{build_sigmoid_lut, build_tanh_lut};
use super::error::{CalibrationError, check_finite, check_scale, usable};
#[cfg(doc)]
use super::scales::affine_params_asymmetric;
use super::scales::{build_requantizer, quantize, round_to_i32};
use crate::int8::{QDensePerChannel, Requantizer};
use std::format;
use std::string::String;

/// An int8 dense layer built from a trained one by [`build_dense`]: the arrays that a
/// [`QDensePerChannel`] borrows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseParams<const IN: usize, const OUT: usize> {
    /// `weights[o][i]`: weight from input `i` to output `o`.
    pub weights: [[i8; IN]; OUT],
    /// One bias per output.
    pub biases: [i32; OUT],
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// `requantizers[o]` rescales output `o`.
    pub requantizers: [Requantizer; OUT],
}

impl<const IN: usize, const OUT: usize> DenseParams<IN, OUT> {
    /// The layer, borrowing these arrays.
    pub fn layer(&self) -> QDensePerChannel<'_, IN, OUT> {
        QDensePerChannel {
            weights: &self.weights,
            biases: Some(&self.biases),
            input_zero_point: self.input_zero_point,
            requantizers: &self.requantizers,
        }
    }

    /// The layer as Rust source: a `static` with this name, for a `no_std` project.
    ///
    /// The source names `QDensePerChannel` and `Requantizer`, so the module it goes into
    /// needs `use tinymind::int8::{QDensePerChannel, Requantizer};`.
    ///
    /// ```
    /// use tinymind::int8::calibration::build_dense;
    ///
    /// let grid = (1.0 / 64.0, 0);
    /// let params = build_dense(&[[0.5]], &[0.25], grid, grid, -128, 127).unwrap();
    /// let source = params.rust_source("LAYER");
    /// assert!(source.contains("static LAYER: QDensePerChannel<'static, 1, 1> = QDensePerChannel {"));
    /// ```
    pub fn rust_source(&self, name: &str) -> String {
        let row = |row: &[i8; IN]| format!("        {row:?},\n");
        let requantizer = |r: &Requantizer| format!("        {r:?},\n");
        format!(
            "#[rustfmt::skip]
static {name}: QDensePerChannel<'static, {IN}, {OUT}> = QDensePerChannel {{
    weights: &[
{}    ],
    biases: Some(&{:?}),
    input_zero_point: {},
    requantizers: &[
{}    ],
}};
",
            self.weights.iter().map(row).collect::<String>(),
            self.biases,
            self.input_zero_point,
            self.requantizers
                .iter()
                .map(requantizer)
                .collect::<String>(),
        )
    }
}

/// Turn a dense layer with real weights into an int8 one with a weight scale per output.
///
/// The weights are laid out as this crate's networks return them, for example
/// [`Dense::weights`](crate::Dense::weights): `weights[input][output]`. `input` and
/// `output` are the `(scale, zero_point)` of the two tensors, from
/// [`affine_params_asymmetric`]. For a network of another value type, convert the
/// weights to `f32` first, for example `weights.map(|row| row.map(|w| w.to_f64() as f32))`.
///
/// The activation decides the rest:
///
/// - Linear: `qmin` -128 and `qmax` 127.
/// - ReLU: the output's zero point as `qmin`, so that nothing below zero gets through.
/// - Tanh and sigmoid: build the layer as a linear one whose `output` is the grid of the
///   sums before the activation (their range comes from
///   [`Dense::pre_activations`](crate::Dense::pre_activations)), then look its outputs up
///   in the table of [`build_tanh_lut`] or [`build_sigmoid_lut`] with
///   [`apply_lut`](crate::int8::apply_lut).
///
/// Each output's weights use the whole range `-127..=127`, unless its bias would then
/// not fit in 31 bits; the scale is larger in that case.
///
/// An error for a scale that is not finite and above zero, a zero point that `i8` cannot
/// hold, `qmin` above `qmax`, a weight or bias that is not finite, or a bias so large for
/// the input's scale that no weight scale fits it. There is no tinymind (C++)
/// counterpart: its importers do this in Python.
///
/// ```
/// use tinymind::int8::calibration::{build_dense, dequantize};
///
/// // y0 = 0.5 a + 0.25 b + 0.1, y1 = b - a
/// let weights = [[0.5f32, -1.0], [0.25, 1.0]];
/// let (input, output) = ((1.0 / 127.0, 0), (1.0 / 64.0, 0));
/// let params = build_dense(&weights, &[0.1, 0.0], input, output, -128, 127).unwrap();
/// let mut y = [0; 2];
/// params.layer().forward(&[127, 64], &mut y); // a = 1, b = 0.504
/// assert!((dequantize(y[0], output.0, output.1) - 0.726).abs() < 0.01);
/// assert!((dequantize(y[1], output.0, output.1) + 0.496).abs() < 0.01);
/// ```
pub fn build_dense<const IN: usize, const OUT: usize>(
    weights: &[[f32; OUT]; IN],
    biases: &[f32; OUT],
    input: (f32, i32),
    output: (f32, i32),
    qmin: i32,
    qmax: i32,
) -> Result<DenseParams<IN, OUT>, CalibrationError> {
    check_scale("input scale", input.0)?;
    check_scale("output scale", output.0)?;
    let input_zero_point = zero_point("input zero point", input.1)?;
    zero_point("output zero point", output.1)?;
    if qmin > qmax {
        let must_be = "at most qmax";
        return Err(CalibrationError::new("qmin", f64::from(qmin), must_be));
    }
    let mut params = DenseParams {
        weights: [[0; IN]; OUT],
        biases: [0; OUT],
        input_zero_point,
        requantizers: [build_requantizer(input.0, 1.0, output.0, output.1, qmin, qmax)?; OUT],
    };
    check_finite("biases", biases)?;
    check_finite("weights", weights.as_flattened())?;
    let rows = params.weights.iter_mut().zip(&mut params.biases);
    for (o, ((row, bias), requantizer)) in rows.zip(&mut params.requantizers).enumerate() {
        let column = || weights.iter().map(|from| from[o]);
        let largest = column().fold(0.0f32, |m, w| m.max(w.abs()));
        let for_bias = f64::from(biases[o]).abs() / (f64::from(input.0) * f64::from(1 << 30));
        let mut scale = (largest / 127.0).max(for_bias as f32);
        if scale == 0.0 {
            scale = 1.0;
        }
        if !usable(scale) {
            let must_be = "small enough for the input's scale";
            return Err(CalibrationError::new("biases", biases[o].into(), must_be));
        }
        *requantizer = build_requantizer(input.0, scale, output.0, output.1, qmin, qmax)?;
        for (q, w) in row.iter_mut().zip(column()) {
            *q = quantize(w, scale, 0, -127, 127);
        }
        *bias = round_to_i32(f64::from(biases[o]) / (f64::from(input.0) * f64::from(scale)));
    }
    Ok(params)
}

/// `value` as the zero point of an `i8` grid.
fn zero_point(argument: &'static str, value: i32) -> Result<i8, CalibrationError> {
    i8::try_from(value)
        .map_err(|_| CalibrationError::new(argument, f64::from(value), "from -128 to 127"))
}
