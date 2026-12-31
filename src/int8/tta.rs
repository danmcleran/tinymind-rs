//! Forward-only test-time adaptation of int8 convolutions, ported from
//! tinymind (C++) `cpp/qtta.hpp`; the method is described on [`QTtaAdapter`].

use crate::int8::Requantizer;
#[cfg(doc)]
use crate::int8::conv::{QConv2DPerChannel, QDepthwiseConv2D, QPointwiseConv2DPerChannel};
use core::num::NonZeroU64;
use statistics::{limit_mean, saturate_i32};

pub(crate) mod kernel;
pub(crate) mod statistics;
#[cfg(test)]
mod tests;

pub use kernel::TtaLayer;
pub(crate) use statistics::{div_round, shift_round, sqrt_u64};

/// Per-channel clean-data statistics of a layer's int32 accumulator, as
/// [`QTtaCalibrator`] measures them: `mean_q16` is the mean of per-frame
/// means with 16 fractional bits, `var_q8` the mean of per-frame variances
/// with 8 fractional bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QTtaTargets<const CH: usize> {
    /// Mean of the per-frame means, Q16.
    pub mean_q16: [i64; CH],
    /// Mean of the per-frame variances, Q8.
    pub var_q8: [i64; CH],
}

impl<const CH: usize> QTtaTargets<CH> {
    /// All zero.
    pub const fn new() -> Self {
        Self {
            mean_q16: [0; CH],
            var_q8: [0; CH],
        }
    }
}

impl<const CH: usize> Default for QTtaTargets<CH> {
    fn default() -> Self {
        Self::new()
    }
}

/// Smallest adapted scale, Q16: 1/16.
const MIN_SCALE_Q16: u64 = 1 << 12;
/// Largest adapted scale, Q16: 8.
const MAX_SCALE_Q16: u64 = 8 << 16;

/// `a = sqrt(target_var / running_var)` in Q16, clamped to
/// [`MIN_SCALE_Q16`, `MAX_SCALE_Q16`]; 0 when the target variance is not
/// positive.
pub(crate) fn scale_q16(target_var: i64, running_var: i64) -> u64 {
    if target_var <= 0 {
        return 0;
    }
    let mut num = target_var as u64;
    let mut den = if running_var > 0 {
        running_var as u64
    } else {
        0
    };
    // Keep num << 32 inside u64.
    while num >= 1 << 30 {
        num >>= 1;
        den >>= 1;
    }
    // a >= 8: the clamp decides. This also rules out den == 0.
    let Some(d) = NonZeroU64::new(den).filter(|_| den > num >> 6) else {
        return MAX_SCALE_Q16;
    };
    let a = sqrt_u64(((num << 32) + den / 2) / d);
    a.clamp(MIN_SCALE_Q16, MAX_SCALE_Q16)
}

/// One channel's adapted requantizer and bias: the source multiplier times
/// `a` (Q16), renormalized, and `bias + target_mean / a - running_mean`.
/// Out of line, so a model with several adapted layers holds one copy.
#[inline(never)]
pub(crate) fn adapt_channel(
    source: &Requantizer,
    source_bias: i32,
    a: u64,
    target_mean_q16: i64,
    running_mean_q16: i64,
) -> (Requantizer, i32) {
    let mut adapted = *source;
    let Some(a) = NonZeroU64::new(a) else {
        return (adapted, source_bias);
    };
    if source.multiplier <= 0 {
        return (adapted, source_bias);
    }
    // multiplier * a, renormalized into [2^30, 2^31) with the shift adjusted
    // to match: a Q16 product kept at 47 bits until the final rounding.
    let mut product = (source.multiplier as u64).wrapping_mul(a.get());
    if product == 0 {
        return (adapted, source_bias);
    }
    let mut shift = source.shift;
    while product >= 1 << 47 {
        product = (product >> 1) + (product & 1);
        shift = shift.saturating_sub(1);
    }
    while product < 1 << 46 {
        product <<= 1;
        shift = shift.saturating_add(1);
    }
    let mut multiplier = (product + (1 << 15)) >> 16;
    if multiplier == 1 << 31 {
        multiplier >>= 1;
        shift = shift.saturating_sub(1);
    }
    if shift > 31 {
        adapted.multiplier = 0;
        adapted.shift = 0;
    } else {
        adapted.multiplier = multiplier as i32;
        adapted.shift = shift.max(-31);
    }

    // bias' = bias + target_mean / a - running_mean, Q16 until the end.
    let target_mean_q16 = limit_mean(target_mean_q16);
    let tm = target_mean_q16.unsigned_abs();
    let scaled_mag = (tm / a)
        .wrapping_mul(65536)
        .wrapping_add(((tm % a).wrapping_mul(65536).wrapping_add(a.get() / 2)) / a);
    let scaled_q16 = if target_mean_q16 < 0 {
        (scaled_mag as i64).wrapping_neg()
    } else {
        scaled_mag as i64
    };
    let delta = shift_round(scaled_q16.wrapping_sub(running_mean_q16), 16);
    (
        adapted,
        saturate_i32(i64::from(source_bias).saturating_add(delta)),
    )
}

/// Measures a layer's clean-data targets (tinymind (C++) `QTTACalibrator`):
/// [`observe`](Self::observe) once per clean frame with the layer on its
/// source requantizers and biases; [`targets`](Self::targets) then holds the
/// averages over every frame seen. `CH` is the layer's output channel count,
/// `OH` x `OW` its output grid and `STEP` the pixel step, the adapter's.
/// Unless `STEP` samples from 2 to 2^31 of the output pixels, it does not
/// compile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QTtaCalibrator<const CH: usize, const OH: usize, const OW: usize, const STEP: usize = 1>
{
    /// The averages so far.
    pub targets: QTtaTargets<CH>,
    /// Frames observed (saturates at `u32::MAX`).
    pub frames: u32,
}

/// Adapts one layer at test time (tinymind (C++) `QTTAAdapter`): per-channel
/// statistic recalibration in the manner of FORGE (Rehan et al., "FORGE:
/// Forward-Only Test-Time Adaptation for Integer-Only Vision Models on
/// Microcontrollers", TMLR 2026), entirely in integer arithmetic. `CH` is the
/// layer's output channel count, `OH` x `OW` its output grid and `STEP` the
/// pixel step. Unless `STEP` samples from 2 to 2^31 of the output pixels, it
/// does not compile.
///
/// A convolution whose batch normalization was folded into it no longer
/// renormalizes its output when the input distribution moves (a sensor's
/// gain or offset drifts, the lighting changes). Adaptation keeps a running
/// per-channel mean and variance of the layer's int32 accumulator (bias
/// included, before the requantizer clamps it, so a fused ReLU does not bias
/// them) and maps it back onto the statistics the channel had on clean data:
/// `acc' = a (acc - running_mean) + target_mean` with `a = sqrt(target_var /
/// running_var)`, clamped to `[1/16, 8]`. That map folds exactly into each
/// channel's requantizer and bias, so the layer then runs its usual kernel on
/// the adapted parameters; nothing in its forward pass changes.
///
/// The statistics come from a separate scalar pass over every `STEP`-th
/// output pixel, roughly `1/STEP` of the layer's multiply-accumulates while
/// adapting. The targets are measured on clean frames by [`QTtaCalibrator`]
/// (on the host or on the device) with the same estimator, so a clean stream
/// leaves the layer where it was.
///
/// Supported layers ([`TtaLayer`]): [`QConv2DPerChannel`],
/// [`QDepthwiseConv2D`] and [`QPointwiseConv2DPerChannel`] (one requantizer
/// per channel, what the importers emit for TFLite and ONNX models).
///
/// ```
/// use tinymind::int8::{QPointwiseConv2DPerChannel, QTtaAdapter, QTtaCalibrator, Requantizer};
///
/// static WEIGHTS: [[i8; 2]; 2] = [[3, -1], [2, 5]];
/// static BIASES: [i32; 2] = [10, -4];
/// const RQ: Requantizer =
///     Requantizer { multiplier: 1 << 30, shift: 3, zero_point: 0, qmin: -128, qmax: 127 };
/// static REQUANTIZERS: [Requantizer; 2] = [RQ; 2];
/// static LAYER: QPointwiseConv2DPerChannel<2, 2> = QPointwiseConv2DPerChannel {
///     weights: &WEIGHTS,
///     biases: Some(&BIASES),
///     input_zero_point: 0,
///     requantizers: &REQUANTIZERS,
/// };
///
/// // Once, on clean frames (the output grid, 2 x 2, is a parameter).
/// let mut calibrator = QTtaCalibrator::<2, 2, 2>::new();
/// calibrator.observe(&LAYER, &[[[4, -3], [1, 2]], [[-5, 6], [0, 3]]]);
/// let targets = calibrator.targets;
///
/// // On the device: momentum 2^-7.
/// let mut tta = QTtaAdapter::<2, 2, 2>::new(LAYER.requantizers, LAYER.biases, &targets, 7);
/// let frame = [[[8, -6], [2, 4]], [[-10, 12], [0, 6]]]; // the same scene, twice the gain
/// tta.observe(&LAYER, &frame);
/// tta.update();
/// let adapted = QPointwiseConv2DPerChannel {
///     requantizers: &tta.requantizers,
///     biases: Some(&tta.biases),
///     ..LAYER
/// };
/// let mut output = [[[0i8; 2]; 2]; 2];
/// adapted.forward(&frame, &mut output);
/// ```
///
/// Observe the layers in forward order, each on the input it is about to
/// receive: a layer's statistics are those of its source parameters, so
/// adapting it changes only what the following layers see. Adaptation can
/// hurt a stream that has not shifted; FORGE gates it on whether it raises
/// the classifier's mean confidence over a first window of frames.
///
/// Do not observe frames from a faulty sensor. The adapter cannot tell a stuck
/// or saturated sensor from one that has drifted: it folds the bad frames into
/// its running statistics and adapts to them, and the first good frames
/// afterwards run on those parameters, until enough of them have been observed.
/// Check the frame first ([`QTimeStats`](super::QTimeStats) shows how for a
/// window of samples) and skip [`observe`](Self::observe) and
/// [`update`](Self::update) when it fails; the statistics and parameters then
/// stay as they are. [`reset`](Self::reset) returns to the source parameters.
///
/// Numeric range: the accumulators may take any `i32` value, whatever the
/// channel's running mean. A variance of 2^55 or more, a standard deviation
/// of about 1.9 * 10^8, does not fit `var_q8` and is held at `i64::MAX`. A
/// channel whose target variance is not positive (a dead channel), or whose
/// source multiplier is not, keeps its source parameters. An accumulator, or
/// an adapted bias, past the range of `i32` is held at the end of it.
///
/// The adapter holds the adapted [`requantizers`](Self::requantizers) and
/// [`biases`](Self::biases); run a copy of the layer that points at them
/// (`QConv2DPerChannel { requantizers: &tta.requantizers, biases:
/// Some(&tta.biases), ..LAYER }`), so the layer itself can stay in flash.
#[derive(Clone, Copy, Debug)]
pub struct QTtaAdapter<'a, const CH: usize, const OH: usize, const OW: usize, const STEP: usize = 1>
{
    /// The adapted requantizers the layer's copy runs on.
    pub requantizers: [Requantizer; CH],
    /// The adapted biases the layer's copy runs on.
    pub biases: [i32; CH],
    /// Running means of the accumulators, Q16.
    pub mean_q16: [i64; CH],
    /// Running variances of the accumulators, Q8.
    pub var_q8: [i64; CH],
    source_requantizers: &'a [Requantizer; CH],
    source_biases: Option<&'a [i32; CH]>,
    targets: &'a QTtaTargets<CH>,
    momentum_shift: u32,
}
