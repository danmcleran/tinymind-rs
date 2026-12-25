//! Int8 layer normalization, ported from tinymind (C++) `cpp/qlayernorm.hpp`.
//! Re-exported from [`int8`](super).

use super::multiply_by_quantized_multiplier;
use super::tta::sqrt_u64;

/// `1 / sqrt(x)` in Q1.30 (C++ `qInvSqrtQ30`): `2^44 / floor(sqrt(x * 2^28))`,
/// truncated, saturating to `0x7FFF_FFFF`; 0 gives `0x7FFF_FFFF` too.
pub fn inv_sqrt_q30(x: u32) -> u32 {
    if x == 0 {
        return 0x7FFF_FFFF;
    }
    // floor(sqrt) exactly, as the C++ Newton iteration gives for every input
    // below 2^64 - 1 (this one is below 2^60).
    let s = sqrt_u64(u64::from(x) << 28);
    match (1u64 << 44).checked_div(s) {
        Some(inv) if inv <= 0x7FFF_FFFF => inv as u32,
        _ => 0x7FFF_FFFF,
    }
}

/// Layer normalization over the last axis (C++ `QLayerNorm1D<int8_t, int8_t,
/// ROWS, FEATURES>`): each row of `FEATURES` values is centred on its mean,
/// divided by its standard deviation, scaled by `gamma` and offset by `beta`
/// per feature,
///
/// ```text
/// y[i] = gamma[i] * (x[i] - mean) / sqrt(var + epsilon) + beta[i]
/// ```
///
/// in integers only: the row's mean and variance in the input's code domain
/// (both rounded half away from zero), `1 / sqrt(var + epsilon_q)` in Q1.30
/// ([`inv_sqrt_q30`]), the normalized value in Q?.14 (truncated), times the
/// Q1.14 `gamma` (saturated to `i32`), rescaled by the output multiplier and
/// shift, plus `beta` and the output zero point, clamped to `[qmin, qmax]`.
/// The input's scale and zero point cancel out, so the layer needs neither.
/// Built host-side by `calibration::quantize_layer_norm_gamma`,
/// `quantize_layer_norm_beta`, `quantize_layer_norm_epsilon` and
/// `build_layer_norm_output_params` (feature `std`).
///
/// Where the C++ sum `rescaled + beta + zero_point` would overflow `i32`
/// (undefined behaviour), this one is held at the end of the range, so the
/// output is `qmin` or `qmax`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QLayerNorm1D<'a, const ROWS: usize, const FEATURES: usize> {
    /// Per-feature scale in Q1.14 (`round(gamma * 2^14)`).
    pub gamma: &'a [i16; FEATURES],
    /// Per-feature offset in output codes (`round(beta / output_scale)`).
    pub beta: &'a [i32; FEATURES],
    /// `epsilon / input_scale^2`, rounded, at least 1 from the builder (a
    /// constant row then divides by `sqrt(1)`, not by 0).
    pub epsilon_q: i32,
    /// Q0.31 multiplier for `1 / (2^28 * output_scale)`.
    pub output_multiplier: i32,
    /// The shift paired with `output_multiplier`.
    pub output_shift: i32,
    /// The output tensor's zero point.
    pub output_zero_point: i8,
    /// Lowest output value.
    pub qmin: i8,
    /// Highest output value.
    pub qmax: i8,
}

impl<const ROWS: usize, const FEATURES: usize> QLayerNorm1D<'_, ROWS, FEATURES> {
    /// Normalize every row of `input` into `output`.
    pub fn forward(&self, input: &[[i8; FEATURES]; ROWS], output: &mut [[i8; FEATURES]; ROWS]) {
        for (row_in, row_out) in input.iter().zip(output.iter_mut()) {
            self.row(row_in, row_out);
        }
    }

    fn row(&self, row_in: &[i8; FEATURES], row_out: &mut [i8; FEATURES]) {
        // FEATURES is a const > 0 in every useful shape; 0 gives an empty row.
        let n = FEATURES as i64;
        let Some(half) = n.checked_div(2) else {
            return;
        };
        let sum: i64 = row_in.iter().map(|&x| i64::from(x)).sum();
        let bias = if sum >= 0 { half } else { -half };
        // |sum| < 2^7 * FEATURES, so the mean is an int8-range value.
        let mean = (sum + bias).checked_div(n).unwrap_or(0) as i32;

        let ssum: i64 = row_in
            .iter()
            .map(|&x| {
                let dev = i64::from(i32::from(x) - mean);
                dev * dev
            })
            .sum();
        let var = (ssum + half).checked_div(n).unwrap_or(0).min(0x7FFF_FFFF);
        let denom = (var + i64::from(self.epsilon_q)).clamp(0, i64::from(u32::MAX)) as u32;
        let inv_stddev = i64::from(inv_sqrt_q30(denom));

        let (lo, hi) = (i32::from(self.qmin), i32::from(self.qmax));
        let zp = i32::from(self.output_zero_point);
        for (((&x, out), &gamma), &beta) in row_in
            .iter()
            .zip(row_out.iter_mut())
            .zip(self.gamma)
            .zip(self.beta)
        {
            let dev = i64::from(i32::from(x) - mean);
            // |dev| < 2^9 and inv_stddev < 2^31: the shifted product fits i32.
            let normalized = ((dev * inv_stddev) >> 16) as i32;
            let weighted = (i64::from(normalized) * i64::from(gamma))
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            let rescaled = multiply_by_quantized_multiplier(
                weighted,
                self.output_multiplier,
                self.output_shift,
            );
            let mut y = rescaled.saturating_add(beta).saturating_add(zp);
            if y < lo {
                y = lo;
            }
            if y > hi {
                y = hi;
            }
            *out = y as i8;
        }
    }
}
