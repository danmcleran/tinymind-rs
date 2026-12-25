//! Int8 diagonal state-space layers, ported from tinymind (C++)
//! `cpp/qssm.hpp`. Re-exported from [`int8`](super).

use super::multiply_by_quantized_multiplier;

/// One per-channel coefficient of a state-space layer: a Q0.31 multiplier
/// and a power-of-two shift per channel, applied with
/// [`multiply_by_quantized_multiplier`] (a negative shift scales up). The
/// multiplier carries the coefficient's sign. Built host-side by
/// `calibration::build_ssm_params` and `build_selective_gate_params` (feature
/// `std`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SsmCoefficients<const C: usize> {
    /// One multiplier per channel.
    pub multiplier: [i32; C],
    /// One shift per channel.
    pub shift: [i32; C],
}

impl<const C: usize> SsmCoefficients<C> {
    /// `x` times channel `c`'s coefficient; 0 past the last channel.
    fn apply(&self, c: usize, x: i32) -> i32 {
        match (self.multiplier.get(c), self.shift.get(c)) {
            (Some(&m), Some(&s)) => multiply_by_quantized_multiplier(x, m, s),
            _ => 0,
        }
    }
}

/// A linear time-invariant diagonal state space (C++ `QStateSpace1D`, an
/// S4-style layer with a diagonal transition): `C` independent first-order
/// recurrences, one per channel, with no mixing between channels. With
/// `x = input - input_zero_point`, channel `c` computes
///
/// ```text
/// s[c] = a[c] * s[c] + b[c] * x[c]
/// y[c] = c[c] * s[c] + d[c] * x[c]       (d optional: the skip path)
/// ```
///
/// and stores `y` plus the output zero point, clamped to `[qmin, qmax]`.
/// The state is one `i32` per channel at the calibrated state scale,
/// whatever the sequence length, so a stream of any length runs in `O(C)`
/// memory. `a` is dimensionless; `b`, `c` and `d` fold the scale ratios in.
///
/// Sums are held at the ends of `i32`, where the C++ would overflow `int32`
/// (undefined behaviour there). The recurrence is stable for `a` below 1 in
/// magnitude; at 1 or above, the state grows to the end of the range and stays
/// there, with its sign.
///
/// ```
/// use tinymind::int8::{QStateSpace1D, SsmCoefficients};
///
/// // One channel: a = 0.5, b = 1, c = 1, no skip.
/// let half = SsmCoefficients { multiplier: [1 << 30], shift: [0] };
/// let one = SsmCoefficients { multiplier: [1 << 30], shift: [-1] };
/// let ssm = QStateSpace1D {
///     input_zero_point: 0,
///     output_zero_point: 0,
///     qmin: -128,
///     qmax: 127,
///     a: &half,
///     b: &one,
///     c: &one,
///     d: None,
/// };
/// // An impulse decays by half each step.
/// let mut y = [[0i8; 1]; 4];
/// ssm.forward(&[[64], [0], [0], [0]], &mut [0], &mut y);
/// assert_eq!(y, [[64], [32], [16], [8]]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QStateSpace1D<'a, const C: usize> {
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// The output tensor's zero point.
    pub output_zero_point: i8,
    /// The smallest output value.
    pub qmin: i8,
    /// The largest output value.
    pub qmax: i8,
    /// The decay (state to state).
    pub a: &'a SsmCoefficients<C>,
    /// The input drive (input to state).
    pub b: &'a SsmCoefficients<C>,
    /// The readout (state to output).
    pub c: &'a SsmCoefficients<C>,
    /// The skip (input to output); `None` leaves it out.
    pub d: Option<&'a SsmCoefficients<C>>,
}

/// An input-gated ("selective") diagonal state space (C++
/// `QSelectiveStateSpace1D`): [`QStateSpace1D`] with the input drive scaled
/// per channel by a hard-sigmoid gate of the input,
///
/// ```text
/// g[c] = clamp(wg[c] * x[c] + bg[c], 0, 1)
/// s[c] = a[c] * s[c] + g[c] * b[c] * x[c]
/// y[c] = c[c] * s[c] + d[c] * x[c]
/// ```
///
/// so the input decides how much of itself enters the state: the selectivity
/// a Mamba-style model adds to a fixed recurrence, here a clamped affine
/// with no lookup table. The gate is computed in Q15 (1.0 is 2^15) and
/// clamped to [0, 32767], so a fully open gate passes 32767/32768 of the
/// drive: `gate` holds `wg` times the input scale times 2^15, `gate_bias` holds
/// `bg` times 2^15, and the gated drive is `(b_term * g + 2^14) >> 15`.
///
/// ```
/// use tinymind::int8::{QSelectiveStateSpace1D, SsmCoefficients};
///
/// let half = SsmCoefficients { multiplier: [1 << 30], shift: [0] };
/// let one = SsmCoefficients { multiplier: [1 << 30], shift: [-1] };
/// // The gate ignores the input (wg = 0) and sits at 0.5.
/// let zero = SsmCoefficients { multiplier: [0], shift: [0] };
/// let ssm = QSelectiveStateSpace1D {
///     input_zero_point: 0,
///     output_zero_point: 0,
///     qmin: -128,
///     qmax: 127,
///     a: &half,
///     b: &one,
///     c: &one,
///     d: None,
///     gate: &zero,
///     gate_bias: &[16384],
/// };
/// let mut y = [[0i8; 1]; 3];
/// ssm.forward(&[[64], [0], [0]], &mut [0], &mut y);
/// assert_eq!(y, [[32], [16], [8]]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QSelectiveStateSpace1D<'a, const C: usize> {
    /// The input tensor's zero point.
    pub input_zero_point: i8,
    /// The output tensor's zero point.
    pub output_zero_point: i8,
    /// The smallest output value.
    pub qmin: i8,
    /// The largest output value.
    pub qmax: i8,
    /// The decay (state to state).
    pub a: &'a SsmCoefficients<C>,
    /// The input drive (input to state), before the gate.
    pub b: &'a SsmCoefficients<C>,
    /// The readout (state to output).
    pub c: &'a SsmCoefficients<C>,
    /// The skip (input to output); `None` leaves it out.
    pub d: Option<&'a SsmCoefficients<C>>,
    /// The gate's input weight, giving the gate in Q15.
    pub gate: &'a SsmCoefficients<C>,
    /// The gate's bias in Q15.
    pub gate_bias: &'a [i32; C],
}

/// 1 in the gate's Q15.
const GATE_ONE: i32 = 32767;
/// The gate's fraction bits.
const GATE_FRAC_BITS: u32 = 15;

/// The parts the two layers share.
struct Core<'a, const C: usize> {
    input_zero_point: i8,
    output_zero_point: i8,
    qmin: i8,
    qmax: i8,
    a: &'a SsmCoefficients<C>,
    b: &'a SsmCoefficients<C>,
    c: &'a SsmCoefficients<C>,
    d: Option<&'a SsmCoefficients<C>>,
}

impl<const C: usize> Core<'_, C> {
    /// One timestep (the C++ `step` of both layers). `gate` scales channel
    /// `c`'s input drive `b_term`, given `x`: the identity for the
    /// time-invariant layer.
    fn step(
        &self,
        x: &[i8; C],
        state: &mut [i32; C],
        y: &mut [i8; C],
        gate: impl Fn(usize, i32, i32) -> i32,
    ) {
        const { assert!(C > 0, "a state-space layer needs at least one channel") }
        let in_zp = i32::from(self.input_zero_point);
        let out_zp = i32::from(self.output_zero_point);
        let lo = i32::from(self.qmin);
        let hi = i32::from(self.qmax);
        for (c, ((&xq, s), out)) in x.iter().zip(state.iter_mut()).zip(y.iter_mut()).enumerate() {
            let xv = i32::from(xq) - in_zp;
            let a_term = self.a.apply(c, *s);
            let b_term = self.b.apply(c, xv);
            *s = a_term.saturating_add(gate(c, xv, b_term));
            let mut acc = self.c.apply(c, *s);
            if let Some(d) = self.d {
                acc = acc.saturating_add(d.apply(c, xv));
            }
            // Two ifs, as the C++: `clamp` panics when qmin > qmax.
            let mut v = acc.saturating_add(out_zp);
            if v < lo {
                v = lo;
            }
            if v > hi {
                v = hi;
            }
            *out = v as i8;
        }
    }
}

impl<const C: usize> QStateSpace1D<'_, C> {
    fn core(&self) -> Core<'_, C> {
        Core {
            input_zero_point: self.input_zero_point,
            output_zero_point: self.output_zero_point,
            qmin: self.qmin,
            qmax: self.qmax,
            a: self.a,
            b: self.b,
            c: self.c,
            d: self.d,
        }
    }

    /// Advance one timestep: read `x`, update `state` and write `y`. Start a
    /// sequence from a zeroed state.
    pub fn step(&self, x: &[i8; C], state: &mut [i32; C], y: &mut [i8; C]) {
        self.core().step(x, state, y, |_, _, b_term| b_term);
    }

    /// Clear `state`, then step through `seq` (`T` timesteps of `C`
    /// channels): the same outputs as `T` calls to [`step`](Self::step).
    pub fn forward<const T: usize>(
        &self,
        seq: &[[i8; C]; T],
        state: &mut [i32; C],
        out: &mut [[i8; C]; T],
    ) {
        const { assert!(T > 0, "a sequence needs at least one step") }
        state.fill(0);
        for (x, y) in seq.iter().zip(out.iter_mut()) {
            self.step(x, state, y);
        }
    }
}

impl<const C: usize> QSelectiveStateSpace1D<'_, C> {
    fn core(&self) -> Core<'_, C> {
        Core {
            input_zero_point: self.input_zero_point,
            output_zero_point: self.output_zero_point,
            qmin: self.qmin,
            qmax: self.qmax,
            a: self.a,
            b: self.b,
            c: self.c,
            d: self.d,
        }
    }

    /// Advance one timestep: read `x`, update `state` and write `y`. Start a
    /// sequence from a zeroed state.
    pub fn step(&self, x: &[i8; C], state: &mut [i32; C], y: &mut [i8; C]) {
        self.core().step(x, state, y, |c, xv, b_term| {
            let bias = self.gate_bias.get(c).copied().unwrap_or(0);
            // Constant bounds, 0 <= GATE_ONE: `clamp` cannot panic here.
            let g = self
                .gate
                .apply(c, xv)
                .saturating_add(bias)
                .clamp(0, GATE_ONE);
            // |gated| <= |b_term|: the narrowing cannot lose bits.
            ((i64::from(b_term) * i64::from(g) + (1 << (GATE_FRAC_BITS - 1))) >> GATE_FRAC_BITS)
                as i32
        });
    }

    /// Clear `state`, then step through `seq` (`T` timesteps of `C`
    /// channels): the same outputs as `T` calls to [`step`](Self::step).
    pub fn forward<const T: usize>(
        &self,
        seq: &[[i8; C]; T],
        state: &mut [i32; C],
        out: &mut [[i8; C]; T],
    ) {
        const { assert!(T > 0, "a sequence needs at least one step") }
        state.fill(0);
        for (x, y) in seq.iter().zip(out.iter_mut()) {
            self.step(x, state, y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn k<const C: usize>(multiplier: [i32; C], shift: [i32; C]) -> SsmCoefficients<C> {
        SsmCoefficients { multiplier, shift }
    }

    #[test]
    fn step_matches_forward_and_the_formula() {
        // a = -0.75, b = 2, c = 0.5, d = 0.25 on channel 0; channel 1 has no
        // decay and saturates.
        let a = k([-(3 << 29), 0], [0, 0]);
        let b = k([1 << 30, 1 << 30], [-2, -6]);
        let c = k([1 << 30, 1 << 30], [0, -1]);
        let d = k([1 << 30, 0], [1, 0]);
        let ssm = QStateSpace1D {
            input_zero_point: 3,
            output_zero_point: -2,
            qmin: -100,
            qmax: 100,
            a: &a,
            b: &b,
            c: &c,
            d: Some(&d),
        };
        let seq = [[13, 13], [3, -7], [-37, 3], [3, 103]];
        let mut full = [[0i8; 2]; 4];
        let mut state = [999, -999];
        ssm.forward(&seq, &mut state, &mut full);
        let mut stepped = [[0i8; 2]; 4];
        let mut s2 = [0; 2];
        for (x, y) in seq.iter().zip(stepped.iter_mut()) {
            ssm.step(x, &mut s2, y);
        }
        assert_eq!(full, stepped);
        assert_eq!(state, s2);
        // Channel 0 by hand: x = 10, 0, -40, 0. gemmlowp's doubling high
        // multiply rounds a positive half up and a negative half toward zero.
        // s = 20 -> y = 10 + 3 (2.5) - 2 = 11; s = -15 -> y = -7 (-7.5) - 2 =
        // -9; s = 11 (11.25) - 80 = -69 -> y = -34 (-34.5) - 10 - 2 = -46;
        // s = 52 (51.75) -> y = 26 - 2 = 24.
        assert_eq!(full.map(|r| r[0]), [11, -9, -46, 24]);
        // Channel 1: x = 10 -> s = 320, y = 320 - 2 clamps to 100.
        assert_eq!(full[0][1], 100);
        assert_eq!(full[1][1], -100);
    }

    #[test]
    fn the_gate_clamps_both_ways() {
        let a = k([0; 3], [0; 3]);
        let b = k([1 << 30; 3], [-1; 3]);
        let c = k([1 << 30; 3], [-1; 3]);
        let wg = k([0; 3], [0; 3]);
        // Below 0, a quarter (rounded), past 1.
        let bias = [-5, 8192, 40000];
        let ssm = QSelectiveStateSpace1D {
            input_zero_point: 0,
            output_zero_point: 0,
            qmin: -128,
            qmax: 127,
            a: &a,
            b: &b,
            c: &c,
            d: None,
            gate: &wg,
            gate_bias: &bias,
        };
        let mut y = [0i8; 3];
        let mut s = [0; 3];
        ssm.step(&[100, 100, 100], &mut s, &mut y);
        // 1 is 32767/32768: 100 * 32767 / 32768 rounds to 100.
        assert_eq!(s, [0, 25, 100]);
        assert_eq!(y, [0, 25, 100]);
    }

    #[test]
    fn an_inverted_range_does_not_panic() {
        let one = k([1 << 30], [-1]);
        let ssm = QStateSpace1D {
            input_zero_point: 0,
            output_zero_point: 0,
            qmin: 10,
            qmax: -10,
            a: &one,
            b: &one,
            c: &one,
            d: None,
        };
        let mut y = [0i8; 1];
        // Two ifs, as the C++: below qmin goes to qmin, then past qmax to qmax.
        ssm.step(&[0], &mut [0], &mut y);
        assert_eq!(y, [-10]);
    }
}
