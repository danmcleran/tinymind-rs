//! What every layer shares: the scales, the steps of a weight and a bias, and the masks.

use super::values::{TrainValue, sealed};
use crate::int8::Requantizer;

/// `sum[k] += deltas[k]`: the deltas of a tensor that feeds several layers. In fixed point
/// a sum that does not fit is the nearest value that does. Deltas past the shorter of the
/// two are left alone.
///
/// ```
/// use tinymind::Q16_16;
/// use tinymind::int8::train::add_deltas;
///
/// let mut sum = [Q16_16::from_int(1), Q16_16::from_int(30_000)];
/// add_deltas(&[Q16_16::from_int(2), Q16_16::from_int(30_000)], &mut sum);
/// assert_eq!(sum, [Q16_16::from_int(3), Q16_16::from_raw(i32::MAX)]);
/// ```
#[doc(alias = "qAddDeltas")]
pub fn add_deltas<V: TrainValue>(deltas: &[V], sum: &mut [V]) {
    for (s, &d) in sum.iter_mut().zip(deltas) {
        *s = s.limited_add(d);
    }
}

/// The real scales one layer's backward pass needs, built on the host from the model's
/// float scales. For a per-tensor layer every weight scale is the same. The reciprocals are
/// stored so the target never divides.
#[derive(Clone, Copy, Debug)]
pub struct QTrainScales<'a, V, const C: usize> {
    /// `s_x`, the input tensor's scale.
    pub input_scale: V,
    /// `1 / s_x`.
    pub inverse_input_scale: V,
    /// `s_w[c]`, one per output channel.
    pub weight_scales: &'a [V; C],
    /// `1 / s_w[c]`.
    pub inverse_weight_scales: &'a [V; C],
}

/// `bias += round(step / (s_x * s_w))`, the step in real units, saturated to
/// the `i32` range.
fn step_bias<V: TrainValue>(bias: &mut i32, step: V, inverse_input_scale: V, inverse_weight: V) {
    let per_input = step.limited_product(inverse_input_scale);
    let value = i64::from(*bias).saturating_add(per_input.round_product(inverse_weight));
    *bias = value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
}

/// `weight += round(step * s_x / s_w)`, saturated to `[-127, 127]`.
pub(super) fn step_weight<V: TrainValue>(weight: &mut i8, step: V, input_over_weight_scale: V) {
    let value = i64::from(*weight).saturating_add(step.round_product(input_over_weight_scale));
    *weight = value.clamp(-127, 127) as i8;
}

/// Calls `f` with each listed channel below `count`, or with every channel
/// when `channels` is `None`. A listed channel at or past `count` is
/// skipped, as in the C++ since tinymind (C++) #341.
pub(super) fn for_each_channel(channels: Option<&[u16]>, count: usize, mut f: impl FnMut(usize)) {
    match channels {
        Some(list) => list
            .iter()
            .map(|&c| usize::from(c))
            .filter(|&c| c < count)
            .for_each(f),
        None => (0..count).for_each(&mut f),
    }
}

/// Sets every delta to zero unless `accumulate`.
pub(super) fn clear<V: TrainValue>(deltas: &mut [V], accumulate: bool) {
    if !accumulate {
        deltas.iter_mut().for_each(|d| *d = V::ZERO);
    }
}

/// Zeroes each delta whose int8 output sits on its channel's clamp: the
/// output and deltas are `[pixels][C]`, one requantizer per channel (C++
/// `qMaskSaturatedDeltas`, per channel). Pixels past the shorter of the two
/// are left alone.
pub fn mask_saturated_deltas_per_channel<V: TrainValue, const C: usize>(
    output: &[[i8; C]],
    requantizers: &[Requantizer; C],
    deltas: &mut [[V; C]],
) {
    for (pixel, d) in output.iter().zip(deltas) {
        for ((&y, rq), d) in pixel.iter().zip(requantizers).zip(d) {
            if y == rq.qmin || y == rq.qmax {
                *d = V::ZERO;
            }
        }
    }
}

/// The same for a per-tensor layer: one requantizer for every output. Outputs past the
/// shorter slice are left alone.
#[doc(alias = "qMaskSaturatedDeltas")]
pub fn mask_saturated_deltas<V: TrainValue>(
    output: &[i8],
    requantizer: &Requantizer,
    deltas: &mut [V],
) {
    mask_clamped_deltas(output, requantizer.qmin, requantizer.qmax, deltas);
}

/// The same with the clamp given as bounds: an output equal to `qmin` or `qmax` takes no
/// delta. A fused activation's clamp is the same for every channel of a layer, and a
/// standalone ReLU's is `(zero point, 127)`.
#[doc(alias = "qMaskClampedDeltas")]
pub fn mask_clamped_deltas<V: TrainValue>(output: &[i8], qmin: i8, qmax: i8, deltas: &mut [V]) {
    for (&y, d) in output.iter().zip(deltas) {
        if y == qmin || y == qmax {
            *d = V::ZERO;
        }
    }
}

/// One SGD step on every bias, the gradient of `b[o]` being the sum of its
/// deltas over `pixels` (C++ `updateBiases`, every layer). `delta(p, o)` is
/// output `o`'s delta at pixel `p`.
pub(super) fn update_biases_with<V: TrainValue, const N: usize>(
    biases: &mut [i32; N],
    scales: &QTrainScales<'_, V, N>,
    pixels: usize,
    learning_rate: V,
    delta: impl Fn(usize, usize) -> V,
) {
    for (o, (b, &inverse)) in biases
        .iter_mut()
        .zip(scales.inverse_weight_scales)
        .enumerate()
    {
        let mut sum = <V as sealed::TrainArith>::EMPTY;
        for p in 0..pixels {
            sum = delta(p, o).add_to(1, sum);
        }
        let step = V::ZERO.limited_step(learning_rate, V::limited(sum));
        step_bias(b, step, scales.inverse_input_scale, inverse);
    }
}
