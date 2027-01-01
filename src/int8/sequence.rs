//! TensorFlow Lite's int8 sequence layers, ported from tinymind (C++)
//! `cpp/qlstmsequence.hpp` and `cpp/qsvdf.hpp`: the integer LSTM a Keras LSTM
//! layer converts to (UNIDIRECTIONAL_SEQUENCE_LSTM) and the SVDF of TFLite
//! Micro's keyword-spotting models. Both are TFLite Micro's integer kernels
//! bit for bit. Re-exported from [`int8`](super).

use super::{dot_with_zero_point, multiply_by_quantized_multiplier};
use crate::int16x8::{InputRescale, sigmoid_int16, tanh_int16};

/// From the gates' Q3.12 sums to the grid of the sigmoid and tanh tables: exact.
const GATE: InputRescale = InputRescale {
    multiplier: 3,
    shift: 0,
};

// Sums past the range of `i32` are held at its ends, as in the C++.

mod sealed {
    pub trait Sealed {}
}

/// The storage of a [`QSvdf`]'s state and time weights: `i8` or `i16`, as in
/// TFLite (the time weights and the state share one type).
pub trait SvdfState: sealed::Sealed + Copy + Into<i32> {
    /// The smallest value of the type.
    #[doc(hidden)]
    const MIN: i32;
    /// The largest value of the type.
    #[doc(hidden)]
    const MAX: i32;
    /// The value of this type nearest to `v`.
    #[doc(hidden)]
    fn saturate(v: i32) -> Self;
    /// The zero point a state of this type has: the layer's for an `i8` state
    /// (the nearest `i8`), always 0 for an `i16` one, as in TFLite.
    /// [`QSvdf::reset`] writes it: TFLite Micro's initial state.
    #[doc(hidden)]
    fn zero_point(v: i32) -> Self;
}

impl sealed::Sealed for i8 {}
impl SvdfState for i8 {
    const MIN: i32 = i8::MIN as i32;
    const MAX: i32 = i8::MAX as i32;
    fn saturate(v: i32) -> Self {
        v.clamp(<Self as SvdfState>::MIN, <Self as SvdfState>::MAX) as i8
    }
    fn zero_point(v: i32) -> Self {
        Self::saturate(v)
    }
}

impl sealed::Sealed for i16 {}
impl SvdfState for i16 {
    const MIN: i32 = i16::MIN as i32;
    const MAX: i32 = i16::MAX as i32;
    fn saturate(v: i32) -> Self {
        v.clamp(<Self as SvdfState>::MIN, <Self as SvdfState>::MAX) as i16
    }
    fn zero_point(_v: i32) -> Self {
        0
    }
}

/// Saturate to the `i16` range (the C++ `clamp16`).
fn clamp16(v: i32) -> i32 {
    v.clamp(-32768, 32767)
}

/// An int8 LSTM over a whole sequence, TensorFlow Lite's integer
/// UNIDIRECTIONAL_SEQUENCE_LSTM: what TFLiteConverter writes for a Keras LSTM layer. Int8
/// input, hidden state and output, int8 weights, `i32` biases, `i16` gates and cell state.
/// It is TFLite Micro's integer kernel bit for bit (TFLite Micro built to round
/// the same way, see the [`int8`](crate::int8#equivalence-with-tinymind-c) module), not the
/// table arithmetic of [`QLstmCell`](super::QLstmCell). One case differs: a gate's sum of
/// products and bias that passes the `i32` range, which takes a bias close to 2^31, is held
/// at the end of the range, where TFLite Micro's wraps.
///
/// One time step, for each gate G in (i, f, g, o) and hidden unit h:
///
/// ```text
/// in_G[h]  = clamp16(MBQM(bias_G[h] + sum_j Wx_G[h][j] * (x[j] - x_zp), input_*[G]))
/// rec_G[h] = clamp16(MBQM(sum_k Wh_G[h][k] * (h_prev[k] - h_zp), recurrent_*[G]))
/// pre_G[h] = clamp16(in_G[h] + rec_G[h])                       (Q3.12)
/// i, f, o  = sigmoid_int16(pre, 3, 0);  g = tanh_int16(pre, 3, 0)   (Q0.15)
/// c[h] = clamp16(clamp16(MBQM(f * c[h], forget_cell_*)) + clamp16(MBQM(i * g, input_cell_*)))
///        clipped to [-cell_clip, cell_clip] when cell_clip > 0
/// h[h] = clamp8(h_zp + MBQM(o * tanh_int16(c[h], cell_tanh_*), output_*))
/// ```
///
/// MBQM is [`Multiplier::apply`](super::Multiplier::apply) (a positive shift shifts
/// right). The cell state's scale is a power of two, 2^p; TFLite Micro
/// rescales it into tanh's Q3.12 input with `cell_tanh_multiplier` =
/// `3 << (12 + p)` and shift 0 when `12 + p >= 0`, else multiplier 3 and shift
/// `-(12 + p)`. The importers compute every parameter from the model.
///
/// ```
/// use tinymind::int8::QLstmSequence;
///
/// // One input, one hidden unit, every weight 0: the gates see only their
/// // biases (1.0 in Q3.12 for i, g and o, 0 for f). Cell state on the 2^-11
/// // grid, hidden state on 2^-7: the cell grows by sigmoid(1) * tanh(1) each
/// // step while the forget gate halves it, so the output rises.
/// let lstm = QLstmSequence::<1, 1> {
///     input_weights: &[[[0]]; 4],
///     recurrent_weights: &[[[0]]; 4],
///     biases: &[[4096], [0], [4096], [4096]],
///     input_zero_point: 0,
///     hidden_zero_point: 0,
///     input_multipliers: [1 << 30; 4],
///     input_shifts: [-1; 4],
///     recurrent_multipliers: [1 << 30; 4],
///     recurrent_shifts: [-1; 4],
///     forget_cell_multiplier: 1 << 30,
///     forget_cell_shift: 14,
///     input_cell_multiplier: 1 << 30,
///     input_cell_shift: 18,
///     cell_tanh_multiplier: 3 << 1,
///     cell_tanh_shift: 0,
///     output_multiplier: 1 << 30,
///     output_shift: 22,
///     cell_clip: 0,
/// };
/// let mut out = [[0i8; 1]; 3];
/// lstm.forward(&[[5], [-3], [7]], &mut out);
/// assert!(out[2][0] > out[0][0]); // the cell builds up over the steps
/// ```
#[doc(alias = "QLSTMSequence")]
#[derive(Clone, Copy, Debug)]
pub struct QLstmSequence<'a, const IN: usize, const HID: usize> {
    /// `input_weights[gate][unit][input]`, gates in the order i, f, g, o.
    pub input_weights: &'a [[[i8; IN]; HID]; 4],
    /// `recurrent_weights[gate][unit][previous unit]`.
    pub recurrent_weights: &'a [[[i8; HID]; HID]; 4],
    /// `biases[gate][unit]`, in the input product's scale.
    pub biases: &'a [[i32; HID]; 4],
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// The hidden state's (and output's) zero point.
    pub hidden_zero_point: i8,
    /// Per gate: rescales `W x + b` into the gates' Q3.12.
    pub input_multipliers: [i32; 4],
    /// Per gate: the shift paired with `input_multipliers`.
    pub input_shifts: [i32; 4],
    /// Per gate: rescales `R h` into the gates' Q3.12.
    pub recurrent_multipliers: [i32; 4],
    /// Per gate: the shift paired with `recurrent_multipliers`.
    pub recurrent_shifts: [i32; 4],
    /// Rescales `f * c` into the cell state's grid.
    pub forget_cell_multiplier: i32,
    /// The shift paired with `forget_cell_multiplier`.
    pub forget_cell_shift: i32,
    /// Rescales `i * g` into the cell state's grid.
    pub input_cell_multiplier: i32,
    /// The shift paired with `input_cell_multiplier`.
    pub input_cell_shift: i32,
    /// Rescales the cell state into tanh's input (see the type's docs).
    pub cell_tanh_multiplier: i32,
    /// The shift paired with `cell_tanh_multiplier`.
    pub cell_tanh_shift: i32,
    /// Rescales `o * tanh(c)` into the hidden state's grid.
    pub output_multiplier: i32,
    /// The shift paired with `output_multiplier`.
    pub output_shift: i32,
    /// Clip the cell state to `[-cell_clip, cell_clip]`; 0 does not clip.
    pub cell_clip: i32,
}

impl<const IN: usize, const HID: usize> QLstmSequence<'_, IN, HID> {
    /// The state TFLite Micro starts a sequence from: the hidden state at its
    /// zero point (real 0), the cell state 0.
    pub fn reset(&self, hidden: &mut [i8; HID], cell: &mut [i16; HID]) {
        hidden.fill(self.hidden_zero_point);
        cell.fill(0);
    }

    /// One time step: advance the caller-owned `hidden` and `cell` state by
    /// input `x` (for a model that streams; `hidden` is also the step's
    /// output).
    pub fn step(&self, x: &[i8; IN], hidden: &mut [i8; HID], cell: &mut [i16; HID]) {
        // Every index below comes from a zip, so no bounds check is left to
        // panic (panic-never builds this at opt-level z, where little inlines).
        let mut gates = [[0i16; HID]; 4];
        let weights = self.input_weights.iter().zip(self.recurrent_weights);
        let rescales = (self.input_multipliers.iter().zip(&self.input_shifts)).zip(
            self.recurrent_multipliers
                .iter()
                .zip(&self.recurrent_shifts),
        );
        for (g, (((gate, (wx, wh)), biases), ((&im, &is), (&rm, &rs)))) in gates
            .iter_mut()
            .zip(weights)
            .zip(self.biases)
            .zip(rescales)
            .enumerate()
        {
            for (out, ((wx, wh), &bias)) in gate.iter_mut().zip(wx.iter().zip(wh).zip(biases)) {
                let acc_x = bias.saturating_add(dot_with_zero_point(x, wx, self.input_zero_point));
                let acc_h = dot_with_zero_point(hidden, wh, self.hidden_zero_point);
                let pre = clamp16(
                    clamp16(multiply_by_quantized_multiplier(acc_x, im, is))
                        + clamp16(multiply_by_quantized_multiplier(acc_h, rm, rs)),
                ) as i16;
                *out = if g == 2 {
                    tanh_int16(pre, GATE)
                } else {
                    sigmoid_int16(pre, GATE)
                };
            }
        }

        let hidden_zero_point = i32::from(self.hidden_zero_point);
        let [i_gates, f_gates, g_gates, o_gates] = &gates;
        for (((((h, c), &i_gate), &f_gate), &g_gate), &o_gate) in hidden
            .iter_mut()
            .zip(cell.iter_mut())
            .zip(i_gates)
            .zip(f_gates)
            .zip(g_gates)
            .zip(o_gates)
        {
            let (i_gate, f_gate, g_gate, o_gate) = (
                i32::from(i_gate),
                i32::from(f_gate),
                i32::from(g_gate),
                i32::from(o_gate),
            );
            let kept = clamp16(multiply_by_quantized_multiplier(
                f_gate.wrapping_mul(i32::from(*c)),
                self.forget_cell_multiplier,
                self.forget_cell_shift,
            ));
            let added = clamp16(multiply_by_quantized_multiplier(
                i_gate.wrapping_mul(g_gate),
                self.input_cell_multiplier,
                self.input_cell_shift,
            ));
            let mut cell_value = clamp16(kept + added);
            if self.cell_clip > 0 {
                // Not `clamp`: that panics if a caller's clip were negative.
                if cell_value > self.cell_clip {
                    cell_value = self.cell_clip;
                } else if cell_value < -self.cell_clip {
                    cell_value = -self.cell_clip;
                }
            }
            *c = cell_value as i16;

            let t = i32::from(tanh_int16(
                cell_value as i16,
                InputRescale {
                    multiplier: self.cell_tanh_multiplier,
                    shift: self.cell_tanh_shift,
                },
            ));
            let out = hidden_zero_point.saturating_add(multiply_by_quantized_multiplier(
                o_gate.wrapping_mul(t),
                self.output_multiplier,
                self.output_shift,
            ));
            *h = out.clamp(-128, 127) as i8;
        }
    }

    /// Run the whole sequence from the state [`reset`](Self::reset) writes
    /// and write every step's hidden state, `output[t]`, as the TFLite op does
    /// (a Keras LSTM without `return_sequences` reads the last row).
    pub fn forward<const T: usize>(&self, x: &[[i8; IN]; T], output: &mut [[i8; HID]; T]) {
        let mut hidden = [0i8; HID];
        let mut cell = [0i16; HID];
        self.reset(&mut hidden, &mut cell);
        for (x, out) in x.iter().zip(output) {
            self.step(x, &mut hidden, &mut cell);
            *out = hidden;
        }
    }
}

/// `scaled + zero_point`, saturated to `i8`. Clamped before the addition, as a
/// rescaled sum can lie at the ends of the `i32` range.
pub(crate) fn add_zero_point(scaled: i32, zero_point: i8) -> i8 {
    let zero_point = i32::from(zero_point);
    (scaled.max(-128 - zero_point).min(127 - zero_point) + zero_point) as i8
}

/// TensorFlow Lite's int8 SVDF (singular value decomposition filter; C++
/// `QSVDF`): a rank-`RANK` factorization of a fully connected layer over the
/// last `MEMORY` input frames, as in the keyword-spotting models TFLite Micro
/// benchmarks. Each call consumes one input frame and keeps a history of
/// `MEMORY` values per filter in a caller-owned state, as TFLite Micro keeps
/// its variable activation-state tensor between `Invoke()` calls. It is TFLite
/// Micro's integer reference kernel bit for bit (TFLite Micro built to round
/// the same way, see the [`int8`](crate::int8#equivalence-with-tinymind-c) module),
/// except where a value wraps there (below).
///
/// `FILTERS` must be `UNITS * RANK` (a compile error otherwise). One call:
///
/// 1. shifts every filter's history one place towards the oldest end;
/// 2. for each filter f, writes the newest history entry
///    `state_zp + clampS(MBQM(sum_j Wf[f][j] * (x[j] - x_zp), feature_*))`,
///    where clampS clamps to the state type's range. An entry that leaves the
///    range with the zero point added is held at its end (an `i16` state's zero
///    point is 0, so only an `i8` state's can);
/// 3. for each filter f, `t[f] = sum_m Wt[f][m] * (state[f][m] - state_zp)`;
/// 4. for each unit u, `y[u] = clamp8(MBQM(bias[u] + sum_r t[u * RANK + r],
///    output_*) + y_zp)`.
///
/// The sum of steps 3 and 4 is exact, and held at the ends of the `i32` range
/// before it is rescaled.
///
/// **Two differences from TFLite Micro**, both where its kernel wraps and its
/// output is then wrong:
///
/// - the new history entry of an `i8` state whose zero point is not 0: with a
///   zero point of -50, a value of -128 is stored as -128 here and as 78 there,
///   and counts for the next `MEMORY` frames. Ordinary models can reach this;
/// - the sum over the history, which TFLite Micro adds up in 32 bits: with an
///   `i16` state, three full-scale entries can pass that.
///
/// tinymind (C++) does the same as this layer. The TFLite importer warns about a
/// model whose weights allow either. A larger scale for the state (or for the time
/// weights) at conversion avoids both.
///
/// TFLite Micro applies no fused activation in its int8 kernel, so neither
/// does this one. MBQM is [`Multiplier::apply`](super::Multiplier::apply).
///
/// ```
/// use tinymind::int8::QSvdf;
///
/// // One input, one unit of rank 1 remembering 3 frames: the output is the
/// // sum of the last three inputs, each weighted 1.
/// let svdf = QSvdf::<i16, 1, 1, 1, 3, 1> {
///     feature_weights: &[[1]],
///     time_weights: &[[1, 1, 1]],
///     biases: &[0],
///     input_zero_point: 0,
///     state_zero_point: 0,
///     output_zero_point: 0,
///     feature_multiplier: 1 << 30,
///     feature_shift: -1,
///     output_multiplier: 1 << 30,
///     output_shift: -1,
/// };
/// let mut state = [[0i16; 3]; 1];
/// svdf.reset(&mut state);
/// let mut y = [0i8; 1];
/// for (x, want) in [(5, 5), (2, 7), (-1, 6), (4, 5)] {
///     svdf.step(&[x], &mut state, &mut y);
///     assert_eq!(y, [want]);
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QSvdf<
    'a,
    S: SvdfState,
    const IN: usize,
    const UNITS: usize,
    const RANK: usize,
    const MEMORY: usize,
    const FILTERS: usize,
> {
    /// `feature_weights[filter][input]`.
    pub feature_weights: &'a [[i8; IN]; FILTERS],
    /// `time_weights[filter][m]`, oldest entry first.
    pub time_weights: &'a [[S; MEMORY]; FILTERS],
    /// One `i32` bias per unit.
    pub biases: &'a [i32; UNITS],
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// The zero point of an `i8` state. An `i16` state has none, as in TFLite:
    /// the field is ignored.
    pub state_zero_point: i32,
    /// The output tensor's zero point.
    pub output_zero_point: i8,
    /// Rescales a filter's input product into the state's grid.
    pub feature_multiplier: i32,
    /// The shift paired with `feature_multiplier`.
    pub feature_shift: i32,
    /// Rescales a unit's sum into the output's grid.
    pub output_multiplier: i32,
    /// The shift paired with `output_multiplier`.
    pub output_shift: i32,
}

impl<
    S: SvdfState,
    const IN: usize,
    const UNITS: usize,
    const RANK: usize,
    const MEMORY: usize,
    const FILTERS: usize,
> QSvdf<'_, S, IN, UNITS, RANK, MEMORY, FILTERS>
{
    /// Write TFLite Micro's initial state: the zero point for an `i8` state,
    /// 0 for an `i16` one.
    pub fn reset(&self, state: &mut [[S; MEMORY]; FILTERS]) {
        state
            .as_flattened_mut()
            .fill(S::zero_point(self.state_zero_point));
    }

    /// Consume one input frame, update `state` (`[filter][m]`, oldest first)
    /// and write the layer's output.
    pub fn step(
        &self,
        input: &[i8; IN],
        state: &mut [[S; MEMORY]; FILTERS],
        output: &mut [i8; UNITS],
    ) {
        const {
            assert!(
                IN > 0 && UNITS > 0 && RANK > 0 && MEMORY > 0 && FILTERS == UNITS * RANK,
                "QSvdf: FILTERS must be UNITS * RANK, every dimension positive"
            )
        };
        // In the state's range, so that a product of the time step fits `i32`.
        let state_zero_point: i32 = S::zero_point(self.state_zero_point).into();
        for (history, weights) in state.iter_mut().zip(self.feature_weights) {
            // Slide the history one place towards the oldest end (a loop, not
            // `copy_within`, whose range check survives where it is not inlined).
            for m in 1..MEMORY {
                history[m - 1] = history[m];
            }
            let acc = dot_with_zero_point(input, weights, self.input_zero_point);
            let v =
                multiply_by_quantized_multiplier(acc, self.feature_multiplier, self.feature_shift)
                    .clamp(S::MIN, S::MAX);
            history[MEMORY - 1] = S::saturate(state_zero_point.wrapping_add(v));
        }

        let mut filters = state.iter().zip(self.time_weights);
        for (out, &bias) in output.iter_mut().zip(self.biases) {
            let mut acc = i64::from(bias);
            for (history, weights) in filters.by_ref().take(RANK) {
                for (&s, &w) in history.iter().zip(weights) {
                    let value = s.into().wrapping_sub(state_zero_point);
                    acc = acc.wrapping_add(i64::from(w.into().wrapping_mul(value)));
                }
            }
            let acc = acc.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            let scaled =
                multiply_by_quantized_multiplier(acc, self.output_multiplier, self.output_shift);
            *out = add_zero_point(scaled, self.output_zero_point);
        }
    }
}
