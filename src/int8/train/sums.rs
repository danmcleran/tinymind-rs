//! Sums that stay in their format: which way of adding is exact, and which one is needed.

#[cfg(doc)]
use super::conv::input_tap;
use super::values::{TrainValue, sealed};

/// How a weight's step adds up deltas times inputs (C++ `QTrainDirect` and
/// `QTrainWide`). Both give the same results where [`steps_fit`] holds.
pub(crate) trait Sums<V: TrainValue> {
    /// A sum of deltas times inputs.
    type Sum: Copy;
    /// An empty sum.
    const EMPTY: Self::Sum;
    /// `sum + delta * x`.
    fn add(sum: Self::Sum, delta: V, x: i32) -> Self::Sum;
    /// `learning_rate * sum`, rounded to nearest.
    fn step(learning_rate: V, sum: Self::Sum) -> V;
}

/// Sums in the value type itself: always for a float, and for a Q format
/// where nothing can leave the format.
pub(crate) struct Direct;

impl<V: TrainValue> Sums<V> for Direct {
    type Sum = V;
    const EMPTY: V = V::ZERO;
    fn add(sum: V, delta: V, x: i32) -> V {
        sum + sealed::TrainArith::mul_int(delta, x)
    }
    fn step(learning_rate: V, sum: V) -> V {
        learning_rate.mul_round_nearest(sum)
    }
}

/// Sums in `i64`, limited to the format.
pub(crate) struct Limited;

impl<V: TrainValue> Sums<V> for Limited {
    type Sum = V::Wide;
    const EMPTY: V::Wide = <V as sealed::TrainArith>::EMPTY;
    fn add(sum: V::Wide, delta: V, x: i32) -> V::Wide {
        delta.add_to(x, sum)
    }
    fn step(learning_rate: V, sum: V::Wide) -> V {
        V::ZERO.limited_step(learning_rate, V::limited(sum))
    }
}

/// The largest magnitude among `values`, in LSBs.
fn largest<'a, V: TrainValue + 'a>(values: impl IntoIterator<Item = &'a V>) -> u64 {
    let of = |most: u32, v: &V| most.max(v.magnitude());
    u64::from(values.into_iter().fold(0, of))
}

/// The largest value, in LSBs, of which `terms` products with an integer of at
/// most `factor` stay within `1 / share` of the format.
pub(super) const fn most<V: TrainValue>(factor: u64, terms: usize, share: u64) -> u64 {
    let terms = if terms == 0 { 1 } else { terms as u64 };
    V::LARGEST / share / factor / terms
}

/// The limits [`deltas_fit`] checks, for a layer in which `taps` weights read
/// an input: for deltas that are written, and for deltas that are added to
/// others, which may take one half of the format.
pub(crate) const fn delta_limits<V: TrainValue>(taps: usize) -> (u64, u64, u64) {
    (
        most::<V>(128, taps, 1),
        most::<V>(128, taps, 2),
        most::<V>(1, 1, 2),
    )
}

/// How far a scaled delta may go in an exact input delta, in LSBs, so that
/// `taps` of them times a weight take at most 2^62 of an `i64` (C++
/// `QTrainWide::tap`'s `most`). A layer in which more weights than an `i64` has
/// room for read an input does not compile in fixed point.
pub(crate) const fn tap_limit<V: TrainValue>(taps: usize) -> i64 {
    let taps = if taps == 0 { 1 } else { taps as u64 };
    let most = (1u64 << 62) / 128 / taps;
    assert!(
        V::FLOAT || most > 0,
        "training: an input feeds too many weights"
    );
    most as i64
}

/// Whether no input delta can leave the format on the way: each is a sum of at
/// most `taps` terms `delta * weight_scale * weight`.
pub(crate) fn deltas_fit<V: TrainValue>(
    output_deltas: &[V],
    weight_scales: &[V],
    input_deltas: &[V],
    accumulate: bool,
    limits: (u64, u64, u64),
) -> bool {
    if V::FLOAT {
        return true;
    }
    // One more than the product, for either way of rounding it.
    let scaled = ((largest(output_deltas) * largest(weight_scales)) >> V::FRAC) + 1;
    let (written, added, others) = limits;
    if accumulate {
        scaled <= added && largest(input_deltas) <= others
    } else {
        scaled <= written
    }
}

/// The most windows that read one input of a pool: at most every
/// `stride`-th tap of a window on each axis, and at most every output. A window
/// of more than `i32::MAX` taps does not compile (C++
/// `detail::PoolBackwardGeometry`): an average pool divides by their count, and
/// an `i64` has room for a raw delta (at most 2^31) from that many windows and
/// one more value.
pub(super) const fn windows_per_input(
    window: (usize, usize),
    stride: (usize, usize),
    outputs: (usize, usize),
) -> usize {
    const fn axis(window: usize, stride: usize, outputs: usize) -> usize {
        let windows = window.div_ceil(stride);
        if windows < outputs { windows } else { outputs }
    }
    assert!(
        window.0 as u64 * window.1 as u64 <= i32::MAX as u64,
        "training: a pool's window holds more than 2^31 - 1 taps"
    );
    axis(window.0, stride.0, outputs.0) * axis(window.1, stride.1, outputs.1)
}

/// Whether no input delta of a pool can leave the format on the way: each is a
/// sum of at most `windows` output deltas. One addition is limited as it is
/// made, so with one window per input there is nothing to check.
pub(super) fn pool_deltas_fit<V: TrainValue>(
    output_deltas: &[V],
    input_deltas: &[V],
    accumulate: bool,
    windows: usize,
) -> bool {
    if V::FLOAT || windows <= 1 {
        return true;
    }
    let delta = largest(output_deltas);
    let most = |share: u64| V::LARGEST.checked_div(share * windows as u64).unwrap_or(0);
    if accumulate {
        delta <= most(2) && largest(input_deltas) <= V::LARGEST / 2
    } else {
        delta <= most(1)
    }
}

/// The largest delta [`steps_fit`] allows, for sums over `pixels` outputs.
/// More than 2^24 of them do not compile in fixed point: up to there a sum of
/// raw deltas (at most 2^31) times inputs (at most 255) fits an `i64`.
pub(crate) const fn step_limit<V: TrainValue>(pixels: usize) -> u64 {
    assert!(
        V::FLOAT || pixels <= 1 << 24,
        "training: an output plane may hold at most 2^24 pixels"
    );
    most::<V>(255, pixels, 1)
}

/// Whether no weight step of one output channel can leave the format on the
/// way: each is `learning_rate` times a sum of `delta * (x - zero_point)` over
/// the channel's `deltas`. A learning rate of at most 1 makes no step larger
/// than its sum.
pub(crate) fn steps_fit<'a, V: TrainValue + 'a>(
    deltas: impl IntoIterator<Item = &'a V>,
    learning_rate: V,
    limit: u64,
) -> bool {
    V::FLOAT || (learning_rate.magnitude() <= 1 << V::FRAC && largest(deltas) <= limit)
}

/// An input delta from its exact sum, which `sum` adds to what it is given: the
/// delta itself with `accumulate`, else nothing. Limited to the format once
/// (C++ `QTrainArithmetic::wideInputDeltas`).
pub(super) fn exact_delta<V: TrainValue>(
    delta: &mut V,
    accumulate: bool,
    sum: impl FnOnce(V::Wide) -> V::Wide,
) {
    let empty = <V as sealed::TrainArith>::EMPTY;
    let start = if accumulate {
        delta.add_to(1, empty)
    } else {
        empty
    };
    *delta = V::limited(sum(start));
}

/// [`exact_delta`] for every input of a plane; `sum(row, column, channel,
/// start)` adds the input's terms.
pub(super) fn exact_deltas<V: TrainValue, const C: usize, const W: usize>(
    input_deltas: &mut [[[V; C]; W]],
    accumulate: bool,
    sum: impl Fn(usize, usize, usize, V::Wide) -> V::Wide,
) {
    for (ih, row) in input_deltas.iter_mut().enumerate() {
        for (iw, pixel) in row.iter_mut().enumerate() {
            for (c, x) in pixel.iter_mut().enumerate() {
                exact_delta(x, accumulate, |start| sum(ih, iw, c, start));
            }
        }
    }
}

/// The output, on one axis, whose window reads the input at `position` (its
/// index plus the leading padding) with tap `tap`, or `None`: the way back from
/// [`input_tap`] (C++ `detail::qTrainOutputOf`). It may be past the last output.
#[inline(always)]
pub(super) fn output_of(position: usize, tap: usize, stride: usize) -> Option<usize> {
    let start = position.checked_sub(tap)?;
    if start.checked_rem(stride)? != 0 {
        return None;
    }
    start.checked_div(stride)
}
