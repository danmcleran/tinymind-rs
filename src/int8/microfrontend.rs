//! The audio front end of TensorFlow Lite Micro's micro_speech example, in
//! integer arithmetic that gives the same bits as TFLite Micro's signal
//! library, ported from tinymind (C++) `cpp/qmicrofrontend.hpp`.
//!
//! One frame of `i16` samples becomes one row of features:
//!
//! 1. window: `w[n] = (x[n] * window[n]) >> shift`, saturated to `i16`
//!    ([`signal_window`])
//! 2. auto scale: the frame shifted left by `s` bits so its largest
//!    `|sample|` reaches bit 14 ([`signal_fft_auto_scale`], TFLite Micro's
//!    `FftAutoScale`)
//! 3. real FFT: a 16-bit fixed-point FFT with kissfft's rounding, every
//!    radix-4 and radix-2 stage scaling by 1/4 or 1/2 and rounding, as
//!    TFLite Micro's RFFT kernel does ([`QSignalRfft16`])
//! 4. energy: `|X[k]|^2` for `start <= k < end`, 0 elsewhere
//!    ([`signal_energy`])
//! 5. filter bank: triangular mel channels with Q12 weights and unweights,
//!    summed in 64 bits ([`QSignalFilterBank`])
//! 6. square root: the rounded integer square root, shifted right by `s`
//!    ([`signal_sqrt64`])
//! 7. noise estimate: a per-channel smoothed noise floor (even and odd
//!    channels smoothed differently) is subtracted, keeping at least a
//!    fraction of the signal; it persists from frame to frame until
//!    [`QMicroFrontend::reset`] ([`signal_spectral_subtraction`])
//! 8. PCAN: per-channel automatic gain control from the noise estimate
//!    through a piecewise-quadratic gain table ([`signal_pcan`])
//! 9. log: the natural log from a 129-entry log2 table, scaled
//!    ([`signal_filter_bank_log`])
//! 10. int8 output: `y = (v * mul + add) / div + offset`, clamped: the
//!     quantization micro_speech's model expects ([`QSignalInt8Output`])
//!
//! Every table (window, filter bank, PCAN gain table, FFT twiddles) comes
//! from TFLite Micro's audio preprocessor model:
//! `tools/import_tflite/tinymind_import_frontend.py` reads them out of it and
//! writes a Rust module with a [`QMicroFrontendConfig`] and the
//! [`QMicroFrontend`] type for its sizes. The output equals TFLite Micro's for
//! every frame, the noise estimate's state included.
//!
//! Integer only, no allocation. [`QMicroFrontend`] holds its work buffers and
//! its state: for a 512-point FFT and 40 channels, about 5 KB. Every step is
//! also a function of its own. Where the C++ would read past a table or
//! shift by more than the width (undefined behaviour), these functions read 0
//! and shift everything out; a table the importer wrote never takes those
//! paths.

/// `round(65536 * (log2(1 + i / 128) - i / 128))` for `i` in `0..=128`, and a
/// trailing 0: TFLite Micro's `kLogLut`.
const LOG_TABLE: [u16; 130] = [
    0, 224, 442, 654, 861, 1063, 1259, 1450, 1636, 1817, 1992, 2163, 2329, 2490, 2646, 2797, 2944,
    3087, 3224, 3358, 3487, 3611, 3732, 3848, 3960, 4068, 4172, 4272, 4368, 4460, 4549, 4633, 4714,
    4791, 4864, 4934, 5001, 5063, 5123, 5178, 5231, 5280, 5326, 5368, 5408, 5444, 5477, 5507, 5533,
    5557, 5578, 5595, 5610, 5622, 5631, 5637, 5640, 5641, 5638, 5633, 5626, 5615, 5602, 5586, 5568,
    5547, 5524, 5498, 5470, 5439, 5406, 5370, 5332, 5291, 5249, 5203, 5156, 5106, 5054, 5000, 4944,
    4885, 4825, 4762, 4697, 4630, 4561, 4490, 4416, 4341, 4264, 4184, 4103, 4020, 3935, 3848, 3759,
    3668, 3575, 3481, 3384, 3286, 3186, 3084, 2981, 2875, 2768, 2659, 2549, 2437, 2323, 2207, 2090,
    1971, 1851, 1729, 1605, 1480, 1353, 1224, 1094, 963, 830, 695, 559, 421, 282, 142, 0, 0,
];

/// The position of the most significant set bit, counting from 1, and 32 for
/// 0: TFLite Micro's `MostSignificantBit32` as GCC builds it.
const fn msb32(x: u32) -> u32 {
    if x == 0 { 32 } else { 32 - x.leading_zeros() }
}

/// [`msb32`] for 64 bits (64 for 0).
const fn msb64(x: u64) -> u32 {
    if x == 0 { 64 } else { 64 - x.leading_zeros() }
}

/// `x << s`, 0 once every bit is shifted out (the C++ is undefined there).
const fn shl32(x: u32, s: u32) -> u32 {
    if s >= 32 { 0 } else { x << s }
}

/// `x >> s`, 0 once every bit is shifted out.
const fn shr32(x: u32, s: u32) -> u32 {
    if s >= 32 { 0 } else { x >> s }
}

/// `x >> s` for 64 bits, 0 once every bit is shifted out.
const fn shr64(x: u64, s: u32) -> u64 {
    if s >= 64 { 0 } else { x >> s }
}

/// kissfft's `sround` for 16-bit samples (FRACBITS 15): add half, shift, and
/// keep the low 16 bits.
const fn sround(x: i32) -> i16 {
    (((x as u32).wrapping_add(16384) as i32) >> 15) as i16
}

/// kissfft's `DIVSCALAR`: `x / radix` in Q15, rounded.
const fn fixdiv(x: i16, radix: i32) -> i16 {
    sround(x as i32 * (32767 / radix))
}

/// kissfft's complex multiply, rounded per part.
const fn cmul(a: [i16; 2], b: [i16; 2]) -> [i16; 2] {
    let (ar, ai, br, bi) = (a[0] as i32, a[1] as i32, b[0] as i32, b[1] as i32);
    [
        sround((ar * br).wrapping_sub(ai * bi)),
        sround((ar * bi).wrapping_add(ai * br)),
    ]
}

/// Complex addition, wrapping at 16 bits.
const fn cadd(a: [i16; 2], b: [i16; 2]) -> [i16; 2] {
    [a[0].wrapping_add(b[0]), a[1].wrapping_add(b[1])]
}

/// Complex subtraction, wrapping at 16 bits.
const fn csub(a: [i16; 2], b: [i16; 2]) -> [i16; 2] {
    [a[0].wrapping_sub(b[0]), a[1].wrapping_sub(b[1])]
}

/// Both parts divided by `radix`, as kissfft's `C_FIXDIV`.
const fn cfixdiv(a: [i16; 2], radix: i32) -> [i16; 2] {
    [fixdiv(a[0], radix), fixdiv(a[1], radix)]
}

/// TFLite Micro's `ApplyWindow`: `(x * window) >> shift`, saturated to `i16`,
/// for as many samples as the three slices share.
pub fn signal_window(input: &[i16], window: &[i16], shift: u32, output: &mut [i16]) {
    for ((y, &x), &w) in output.iter_mut().zip(input).zip(window) {
        let raw = (i32::from(x) * i32::from(w)) >> shift.min(31);
        *y = if raw < -32768 {
            -32768
        } else if raw > 32767 {
            32767
        } else {
            raw as i16
        };
    }
}

/// The shift `FftAutoScale` applies: how far the largest magnitude can move
/// left before it passes bit 14. The search is TFLite Micro's, including its
/// handling of -32768 (negated and stored back into an `i16`, it stays
/// -32768, and every later sample then compares greater).
fn auto_scale_bits(input: &[i16]) -> u32 {
    let mut largest: i16 = 0;
    for &value in input {
        if value > largest {
            largest = value;
        } else if -i32::from(value) > i32::from(largest) {
            largest = value.wrapping_neg();
        }
    }
    let bits = msb32(i32::from(largest) as u32);
    16u32.saturating_sub(bits + 1)
}

/// TFLite Micro's `FftAutoScale`: shifts the frame left so its largest
/// magnitude reaches bit 14, keeping the low 16 bits of each sample, and
/// returns the shift (0 to 15).
pub fn signal_fft_auto_scale(input: &[i16], output: &mut [i16]) -> u32 {
    let scale_bits = auto_scale_bits(input);
    for (y, &x) in output.iter_mut().zip(input) {
        *y = (i32::from(x) << scale_bits) as i16;
    }
    scale_bits
}

/// The real FFT of TFLite Micro's `i16` RFFT kernel: kissfft's `kiss_fftr`
/// built with `FIXED_POINT=16`, a `HALF`-point complex FFT of radix-4 stages
/// (and one radix-2 stage when `log2(HALF)` is odd) followed by the
/// real-split step. Every butterfly scales its inputs by `1 / radix` and
/// rounds, so the output is the DFT divided by `FFT`.
///
/// `twiddles` holds `HALF` complex values,
/// `floor(0.5 + 32767 * cos / sin(-2 pi i / HALF))`; `super_twiddles`
/// `HALF / 2` values at phase `-pi ((i + 1) / HALF + 0.5)`.
/// [`calibration::build_signal_rfft_twiddles`](super::calibration::build_signal_rfft_twiddles)
/// computes both on a host. A table shorter than that reads 0 past its end.
///
/// `HALF` is `FFT / 2` (stable Rust cannot compute it from `FFT`); a wrong
/// value is a compile error.
#[derive(Clone, Copy, Debug)]
pub struct QSignalRfft16<'a, const FFT: usize, const HALF: usize> {
    /// The complex FFT's twiddles, `HALF` (real, imaginary) pairs.
    pub twiddles: &'a [[i16; 2]],
    /// The real-split step's twiddles, `HALF / 2` (real, imaginary) pairs.
    pub super_twiddles: &'a [[i16; 2]],
}

impl<const FFT: usize, const HALF: usize> QSignalRfft16<'_, FFT, HALF> {
    const CHECK: () = {
        assert!(
            FFT >= 4 && FFT.is_power_of_two(),
            "QSignalRfft16: FFT must be a power of two, at least 4"
        );
        assert!(HALF * 2 == FFT, "QSignalRfft16: HALF must be FFT / 2");
    };

    /// The FFT of `FFT` samples: `BINS = HALF + 1` complex values (a wrong
    /// `BINS` is a compile error). `scratch` holds the complex FFT's work.
    pub fn apply<const BINS: usize>(
        &self,
        input: &[i16; FFT],
        output: &mut [[i16; 2]; BINS],
        scratch: &mut [[i16; 2]; HALF],
    ) {
        const { Self::CHECK };
        const { assert!(BINS == HALF + 1, "QSignalRfft16: BINS must be HALF + 1") };
        let twiddle = |i: usize| self.twiddles.get(i).copied().unwrap_or([0, 0]);

        // Stage radices, outermost first: kissfft's kf_factor takes out
        // fours, then a two. Every size is a power of two, so the stages are
        // kept as bit counts and the arithmetic is shifts (total, with no
        // division a compiler must prove nonzero).
        let log2_half = HALF.trailing_zeros();
        let fours = log2_half / 2;
        let stages = log2_half - fours;
        let stage_bits = |s: u32| if s < fours { 2 } else { 1 };

        // kissfft's recursion reads the input at a mixed-radix digit
        // reversal of each output position; the butterflies of a stage only
        // combine values within a block, so the stages can run innermost
        // first over the whole buffer.
        for (pos, slot) in scratch.iter_mut().enumerate() {
            let (mut rem, mut span_bits, mut stride_bits, mut source) = (pos, log2_half, 0, 0);
            for s in 0..stages {
                let bits = stage_bits(s);
                span_bits = span_bits.saturating_sub(bits);
                let digit = rem.checked_shr(span_bits).unwrap_or(0);
                source += digit.checked_shl(stride_bits).unwrap_or(0);
                rem &= (1usize.checked_shl(span_bits).unwrap_or(0)).wrapping_sub(1);
                stride_bits += bits;
            }
            let pair = |k: usize| input.get(k).copied().unwrap_or(0);
            *slot = [pair(2 * source), pair(2 * source + 1)];
        }

        for s in (0..stages).rev() {
            // Radix-4 stages come first, so the stride is 4^s.
            let fstride_bits = 2 * s;
            let fstride = 1usize.checked_shl(fstride_bits).unwrap_or(0);
            let bits = stage_bits(s);
            let p = 1usize << bits;
            let block_size = HALF.checked_shr(fstride_bits).unwrap_or(0);
            let m = block_size >> bits;
            for block in scratch.chunks_exact_mut(block_size.max(1)) {
                if p == 4 {
                    for k in 0..m {
                        let f = [k, k + m, k + 2 * m, k + 3 * m]
                            .map(|i| cfixdiv(block.get(i).copied().unwrap_or([0, 0]), 4));
                        let s0 = cmul(f[1], twiddle(k * fstride));
                        let s1 = cmul(f[2], twiddle(k * fstride * 2));
                        let s2 = cmul(f[3], twiddle(k * fstride * 3));
                        let s5 = csub(f[0], s1);
                        let f0 = cadd(f[0], s1);
                        let s3 = cadd(s0, s2);
                        let s4 = csub(s0, s2);
                        let out = [
                            cadd(f0, s3),
                            [s5[0].wrapping_add(s4[1]), s5[1].wrapping_sub(s4[0])],
                            csub(f0, s3),
                            [s5[0].wrapping_sub(s4[1]), s5[1].wrapping_add(s4[0])],
                        ];
                        for (j, v) in out.into_iter().enumerate() {
                            if let Some(slot) = block.get_mut(k + j * m) {
                                *slot = v;
                            }
                        }
                    }
                } else {
                    for k in 0..m {
                        let a = cfixdiv(block.get(k).copied().unwrap_or([0, 0]), 2);
                        let b = cfixdiv(block.get(k + m).copied().unwrap_or([0, 0]), 2);
                        let t = cmul(b, twiddle(k * fstride));
                        if let Some(slot) = block.get_mut(k + m) {
                            *slot = csub(a, t);
                        }
                        if let Some(slot) = block.get_mut(k) {
                            *slot = cadd(a, t);
                        }
                    }
                }
            }
        }

        // Real split (kiss_fftr).
        let tdc = cfixdiv(scratch[0], 2);
        output[0] = [tdc[0].wrapping_add(tdc[1]), 0];
        if let Some(last) = output.last_mut() {
            *last = [tdc[0].wrapping_sub(tdc[1]), 0];
        }
        for k in 1..=HALF / 2 {
            let fpk = cfixdiv(scratch.get(k).copied().unwrap_or([0, 0]), 2);
            let mirror = scratch.get(HALF - k).copied().unwrap_or([0, 0]);
            let fpnk = cfixdiv([mirror[0], mirror[1].wrapping_neg()], 2);
            let f1k = cadd(fpk, fpnk);
            let f2k = csub(fpk, fpnk);
            let tw = cmul(
                f2k,
                self.super_twiddles.get(k - 1).copied().unwrap_or([0, 0]),
            );
            let (f1r, f1i, twr, twi) = (
                i32::from(f1k[0]),
                i32::from(f1k[1]),
                i32::from(tw[0]),
                i32::from(tw[1]),
            );
            if let Some(slot) = output.get_mut(k) {
                *slot = [((f1r + twr) >> 1) as i16, ((f1i + twi) >> 1) as i16];
            }
            if let Some(slot) = output.get_mut(HALF - k) {
                *slot = [((f1r - twr) >> 1) as i16, ((twi - f1i) >> 1) as i16];
            }
        }
    }
}

/// TFLite Micro's `SpectrumToEnergy`: `real^2 + imaginary^2` for
/// `start <= k < end`. Entries outside the range are left untouched, as in
/// TFLite Micro; [`QMicroFrontend`] sets them to 0.
pub fn signal_energy(spectrum: &[[i16; 2]], start: usize, end: usize, output: &mut [u32]) {
    let bins = spectrum.iter().zip(output.iter_mut()).take(end).skip(start);
    for (&[re, im], y) in bins {
        let (re, im) = (i32::from(re), i32::from(im));
        *y = ((re * re) as u32).wrapping_add((im * im) as u32);
    }
}

/// The mel filter bank of TFLite Micro's `FilterbankAccumulateChannels`.
/// Each of the `num_channels + 1` entries of `frequency_starts`,
/// `weight_starts` and `widths` describes one run of spectrum bins; a bin's
/// energy times its weight goes to that channel and times its unweight to
/// the next. Entry 0 only collects the unweights of channel 0.
#[derive(Clone, Copy, Debug)]
pub struct QSignalFilterBank<'a> {
    /// Channels out.
    pub num_channels: usize,
    /// Q12 weights, read from each entry's weight start.
    pub weights: &'a [i16],
    /// Q12 unweights, likewise.
    pub unweights: &'a [i16],
    /// The first spectrum bin of each entry.
    pub frequency_starts: &'a [i16],
    /// The first weight of each entry.
    pub weight_starts: &'a [i16],
    /// How many bins each entry covers.
    pub widths: &'a [i16],
}

impl QSignalFilterBank<'_> {
    /// `output`: the first `num_channels` values (TFLite Micro's work area
    /// without entry 0). Sums wrap at 64 bits, as the C++'s unsigned ones.
    pub fn apply(&self, energy: &[u32], output: &mut [u64]) {
        let at = |table: &[i16], i: usize| table.get(i).copied().map_or(0, i32::from);
        let mut weighted: u64 = 0;
        let mut unweighted: u64 = 0;
        for c in 0..=self.num_channels {
            let start = at(self.frequency_starts, c);
            let weight_start = at(self.weight_starts, c);
            for j in 0..at(self.widths, c) {
                let e = usize::try_from(start + j)
                    .ok()
                    .and_then(|k| energy.get(k))
                    .map_or(0, |&e| u64::from(e));
                let w = usize::try_from(weight_start + j).ok();
                let weight = w.and_then(|k| self.weights.get(k)).map_or(0, |&v| v);
                let unweight = w.and_then(|k| self.unweights.get(k)).map_or(0, |&v| v);
                weighted = weighted.wrapping_add((i64::from(weight) as u64).wrapping_mul(e));
                unweighted = unweighted.wrapping_add((i64::from(unweight) as u64).wrapping_mul(e));
            }
            if let Some(y) = c.checked_sub(1).and_then(|k| output.get_mut(k)) {
                *y = weighted;
            }
            weighted = unweighted;
            unweighted = 0;
        }
    }
}

/// TFLite Micro's `Sqrt32`: the integer square root, rounded (saturating at
/// `0xFFFF`).
pub fn signal_sqrt32(mut num: u32) -> u16 {
    if num == 0 {
        return 0;
    }
    let mut res: u32 = 0;
    let max_bit = (32 - msb32(num)) | 1;
    let mut bit: u32 = 1 << (31 - max_bit);
    for _ in 0..(31 - max_bit) / 2 + 1 {
        if num >= res + bit {
            num -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    if num > res && res != 0xFFFF {
        res += 1;
    }
    res as u16
}

/// TFLite Micro's `Sqrt64`. Below 2^32 it takes [`signal_sqrt32`], which is
/// off by one near 2^32 (its result saturates at `0xFFFF`); TFLite Micro
/// accepts that, and so does this.
pub fn signal_sqrt64(mut num: u64) -> u32 {
    if num >> 32 == 0 {
        return u32::from(signal_sqrt32(num as u32));
    }
    let mut res: u64 = 0;
    let max_bit = (64 - msb64(num)) | 1;
    let mut bit: u64 = 1 << (63 - max_bit);
    for _ in 0..(63 - max_bit) / 2 + 1 {
        if num >= res + bit {
            num -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    if num > res && res != 0xFFFF_FFFF {
        res += 1;
    }
    res as u32
}

/// TFLite Micro's `FilterbankSpectralSubtraction` parameters. `smoothing`
/// and its complement are fractions in Q(`spectral_subtraction_bits`); the
/// alternate pair applies to odd channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QSignalNoiseReductionParams {
    /// The new frame's share of an even channel's estimate.
    pub smoothing: u32,
    /// The old estimate's share for an even channel.
    pub one_minus_smoothing: u32,
    /// The new frame's share of an odd channel's estimate.
    pub alternate_smoothing: u32,
    /// The old estimate's share for an odd channel.
    pub alternate_one_minus_smoothing: u32,
    /// The fraction of the signal always kept.
    pub min_signal_remaining: u32,
    /// Extra precision bits of the noise estimate.
    pub smoothing_bits: u32,
    /// The fractions' bits.
    pub spectral_subtraction_bits: u32,
    /// Whether an estimate above the signal is cut back to it in the state.
    pub clamping: bool,
}

/// One frame of spectral subtraction: updates `noise_estimate` (the state
/// carried from frame to frame) and writes the noise-reduced channels, for
/// as many channels as the three slices share.
pub fn signal_spectral_subtraction(
    p: &QSignalNoiseReductionParams,
    input: &[u32],
    output: &mut [u32],
    noise_estimate: &mut [u32],
) {
    for (i, ((y, &x), noise)) in output
        .iter_mut()
        .zip(input)
        .zip(noise_estimate.iter_mut())
        .enumerate()
    {
        let (smoothing, one_minus) = if i & 1 != 0 {
            (p.alternate_smoothing, p.alternate_one_minus_smoothing)
        } else {
            (p.smoothing, p.one_minus_smoothing)
        };
        let scaled = shl32(x, p.smoothing_bits);
        let mixed = u64::from(scaled)
            .wrapping_mul(u64::from(smoothing))
            .wrapping_add(u64::from(*noise).wrapping_mul(u64::from(one_minus)));
        *noise = shr64(mixed, p.spectral_subtraction_bits) as u32;
        let mut estimate = *noise;
        if estimate > scaled {
            estimate = scaled;
            if p.clamping {
                *noise = estimate;
            }
        }
        let floor = shr64(
            u64::from(x).wrapping_mul(u64::from(p.min_signal_remaining)),
            p.spectral_subtraction_bits,
        ) as u32;
        let subtracted = shr32(scaled - estimate, p.smoothing_bits);
        *y = subtracted.max(floor);
    }
}

/// TFLite Micro's `WideDynamicFunction`: the PCAN gain for a noise level,
/// from a table of three coefficients per octave (`3 + 4 * 30 + 2` entries
/// for 32-bit levels; the importer copies it out of the model).
pub fn signal_pcan_gain(x: u32, gain_table: &[i16]) -> i16 {
    let at = |i: usize| gain_table.get(i).copied().unwrap_or(0);
    if x <= 2 {
        return at(x as usize);
    }
    let interval = msb32(x);
    let lut = (4 * interval - 6) as usize;
    let shifted = if interval < 11 {
        x << (11 - interval)
    } else {
        x >> (interval - 11)
    };
    let frac = (shifted & 0x3FF) as i32;
    let mut result = ((i32::from(at(lut + 2)) * frac) >> 5) as u32;
    result = result.wrapping_add((i32::from(at(lut + 1)) as u32) << 5);
    result = result.wrapping_mul(frac as u32);
    let value = (result.wrapping_add(1 << 14) as i32) >> 15;
    value.wrapping_add(i32::from(at(lut))) as i16
}

/// TFLite Micro's `PcanShrink` (12 SNR bits, 6 output bits).
pub const fn signal_pcan_shrink(x: u32) -> u32 {
    if x < 2 << 12 {
        (x * x) >> (2 + 2 * 12 - 6)
    } else {
        (x >> (12 - 6)) - (1 << 6)
    }
}

/// One frame of PCAN, in place on `channels`, for as many channels as the
/// two slices share.
pub fn signal_pcan(
    gain_table: &[i16],
    snr_shift: u32,
    noise_estimate: &[u32],
    channels: &mut [u32],
) {
    for (channel, &noise) in channels.iter_mut().zip(noise_estimate) {
        let gain = i32::from(signal_pcan_gain(noise, gain_table)) as u32;
        let snr = shr64(u64::from(*channel) * u64::from(gain), snr_shift) as u32;
        *channel = signal_pcan_shrink(snr);
    }
}

/// TFLite Micro's `Log32`: `ln(x) * out_scale / 65536`, rounded, for
/// `x > 0` (0 gives what TFLite Micro's arithmetic gives, without reading
/// past its table).
pub fn signal_log32(x: u32, out_scale: u32) -> u32 {
    let integer = msb32(x) - 1;
    let mut frac = (i64::from(x) - (1i64 << integer)) as i32;
    if integer < 16 {
        frac = ((frac as u32) << (16 - integer)) as i32;
    } else {
        frac >>= integer - 16;
    }
    let base_seg = (frac as u32 >> 9) as usize;
    let c0 = LOG_TABLE.get(base_seg).map_or(0, |&v| i32::from(v));
    let c1 = LOG_TABLE.get(base_seg + 1).map_or(0, |&v| i32::from(v));
    let seg_base = (512 * base_seg) as i32;
    let rel_pos = (c1 - c0).wrapping_mul(frac.wrapping_sub(seg_base)) >> 16;
    let fraction = frac.wrapping_add(c0).wrapping_add(rel_pos) as u32;
    let log2 = (integer << 16).wrapping_add(fraction);
    let loge = ((45426u64 * u64::from(log2) + 32768) >> 16) as u32;
    out_scale.wrapping_mul(loge).wrapping_add(32768) >> 16
}

/// TFLite Micro's `FilterbankLog`: `i16` log features, for as many channels
/// as the two slices share.
pub fn signal_filter_bank_log(
    input: &[u32],
    output_scale: u32,
    correction_bits: u32,
    output: &mut [i16],
) {
    for (y, &x) in output.iter_mut().zip(input) {
        let scaled = shl32(x, correction_bits);
        *y = if scaled > 1 {
            signal_log32(scaled, output_scale).min(32767) as i16
        } else {
            0
        };
    }
}

/// The integer mapping from log features to the model's `i8` input:
/// `(v * mul + add) / div` truncated toward zero, plus `offset`, clamped to
/// `[low, high]`. micro_speech's preprocessor uses 256, 333, 666, -128, -128
/// and 127. Sums wrap at 32 bits; a zero divisor gives 0 before the offset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QSignalInt8Output {
    /// Multiplier.
    pub mul: i32,
    /// Added before the division.
    pub add: i32,
    /// Divisor.
    pub div: i32,
    /// Added after the division.
    pub offset: i32,
    /// Lower clamp.
    pub low: i32,
    /// Upper clamp.
    pub high: i32,
}

impl QSignalInt8Output {
    /// One feature.
    pub const fn apply(&self, v: i16) -> i8 {
        let num = (v as i32).wrapping_mul(self.mul).wrapping_add(self.add);
        let quotient = if self.div == 0 {
            0
        } else {
            num.wrapping_div(self.div)
        };
        let mut y = quotient.wrapping_add(self.offset);
        if y < self.low {
            y = self.low;
        }
        if y > self.high {
            y = self.high;
        }
        y as i8
    }
}

/// Everything [`QMicroFrontend`] needs, as
/// `tools/import_tflite/tinymind_import_frontend.py` writes it from a TFLite
/// Micro audio preprocessor model.
#[derive(Clone, Copy, Debug)]
pub struct QMicroFrontendConfig<'a> {
    /// `WINDOW` weights in Q(`window_shift`).
    pub window: &'a [i16],
    /// The window's fraction bits.
    pub window_shift: u32,
    /// [`QSignalRfft16::twiddles`].
    pub twiddles: &'a [[i16; 2]],
    /// [`QSignalRfft16::super_twiddles`].
    pub super_twiddles: &'a [[i16; 2]],
    /// The first spectrum bin kept.
    pub energy_start: usize,
    /// One past the last spectrum bin kept.
    pub energy_end: usize,
    /// The mel filter bank.
    pub filter_bank: QSignalFilterBank<'a>,
    /// The noise estimate's parameters.
    pub noise_reduction: QSignalNoiseReductionParams,
    /// PCAN's gain table.
    pub pcan_gain_table: &'a [i16],
    /// PCAN's SNR shift.
    pub pcan_snr_shift: u32,
    /// Bits the log step shifts its input left by.
    pub log_correction_bits: u32,
    /// The log step's output scale.
    pub log_output_scale: u32,
    /// The int8 mapping [`QMicroFrontend::process`] applies.
    pub output: QSignalInt8Output,
}

/// The whole front end, one frame per call: `WINDOW` samples into an
/// `FFT`-point FFT, `CHANNELS` features out. Holds the noise estimate
/// ([`reset`](Self::reset) clears it, as TFLite Micro's interpreter reset
/// does) and its work buffers. `HALF = FFT / 2` and `BINS = HALF + 1` are
/// parameters because stable Rust cannot compute them; wrong values, or a
/// window longer than the FFT, are compile errors. The generated module
/// names the type for its sizes.
#[derive(Clone, Debug)]
pub struct QMicroFrontend<
    'a,
    const WINDOW: usize,
    const FFT: usize,
    const HALF: usize,
    const BINS: usize,
    const CHANNELS: usize,
> {
    config: &'a QMicroFrontendConfig<'a>,
    samples: [i16; FFT],
    spectrum: [[i16; 2]; BINS],
    scratch: [[i16; 2]; HALF],
    energy: [u32; BINS],
    accumulated: [u64; CHANNELS],
    magnitude: [u32; CHANNELS],
    reduced: [u32; CHANNELS],
    noise_estimate: [u32; CHANNELS],
}

impl<
    'a,
    const WINDOW: usize,
    const FFT: usize,
    const HALF: usize,
    const BINS: usize,
    const CHANNELS: usize,
> QMicroFrontend<'a, WINDOW, FFT, HALF, BINS, CHANNELS>
{
    const CHECK: () = {
        assert!(
            WINDOW <= FFT,
            "QMicroFrontend: the window must fit in the FFT"
        );
        assert!(
            FFT >= 4 && FFT.is_power_of_two(),
            "QMicroFrontend: FFT must be a power of two, at least 4"
        );
        assert!(HALF * 2 == FFT, "QMicroFrontend: HALF must be FFT / 2");
        assert!(BINS == HALF + 1, "QMicroFrontend: BINS must be HALF + 1");
    };

    /// A front end on `config`, its noise estimate cleared.
    pub const fn new(config: &'a QMicroFrontendConfig<'a>) -> Self {
        const { Self::CHECK };
        Self {
            config,
            samples: [0; FFT],
            spectrum: [[0; 2]; BINS],
            scratch: [[0; 2]; HALF],
            energy: [0; BINS],
            accumulated: [0; CHANNELS],
            magnitude: [0; CHANNELS],
            reduced: [0; CHANNELS],
            noise_estimate: [0; CHANNELS],
        }
    }

    /// Clears the noise estimate, as TFLite Micro's interpreter reset does.
    pub fn reset(&mut self) {
        self.noise_estimate = [0; CHANNELS];
    }

    /// The noise estimate carried to the next frame.
    pub const fn noise(&self) -> &[u32; CHANNELS] {
        &self.noise_estimate
    }

    /// One frame of `WINDOW` samples to `CHANNELS` `i16` log features.
    pub fn process_log(&mut self, frame: &[i16; WINDOW], log_features: &mut [i16; CHANNELS]) {
        let c = self.config;
        // Zeroed first: past the window the FFT reads zeros, and a window
        // table shorter than WINDOW (which the importer never writes) leaves
        // zeros rather than the last frame's samples.
        self.samples = [0; FFT];
        let head = self.samples.get_mut(..WINDOW).unwrap_or(&mut []);
        signal_window(frame, c.window, c.window_shift, head);
        let scale_bits = auto_scale_bits(head);
        for x in head.iter_mut() {
            *x = (i32::from(*x) << scale_bits) as i16;
        }
        let fft = QSignalRfft16::<FFT, HALF> {
            twiddles: c.twiddles,
            super_twiddles: c.super_twiddles,
        };
        fft.apply(&self.samples, &mut self.spectrum, &mut self.scratch);
        self.energy = [0; BINS];
        signal_energy(
            &self.spectrum,
            c.energy_start,
            c.energy_end,
            &mut self.energy,
        );
        c.filter_bank.apply(&self.energy, &mut self.accumulated);
        for (m, &a) in self.magnitude.iter_mut().zip(&self.accumulated) {
            *m = signal_sqrt64(a) >> scale_bits;
        }
        signal_spectral_subtraction(
            &c.noise_reduction,
            &self.magnitude,
            &mut self.reduced,
            &mut self.noise_estimate,
        );
        signal_pcan(
            c.pcan_gain_table,
            c.pcan_snr_shift,
            &self.noise_estimate,
            &mut self.reduced,
        );
        signal_filter_bank_log(
            &self.reduced,
            c.log_output_scale,
            c.log_correction_bits,
            log_features,
        );
    }

    /// One frame to `CHANNELS` `i8` features, the model's input row.
    pub fn process(&mut self, frame: &[i16; WINDOW], features: &mut [i8; CHANNELS]) {
        let mut log_features = [0i16; CHANNELS];
        self.process_log(frame, &mut log_features);
        for (y, &v) in features.iter_mut().zip(&log_features) {
            *y = self.config.output.apply(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_roots_round() {
        for x in 0..200_000u32 {
            let r = u32::from(signal_sqrt32(x));
            // Rounded: |r^2 - x| <= r.
            assert!(r * r <= x + r && x <= r * r + r, "{x} -> {r}");
        }
        // Both edges of every root: r^2 - r and r^2 + r round to r (or, at
        // r^2 - r, to r - 1, which is as close), r^2 + r + 1 to r + 1, except
        // where the result saturates at 0xFFFF.
        for r in 1..=0xFFFFu64 {
            for x in [r * r - r, r * r - r + 1, r * r, r * r + r, r * r + r + 1] {
                let Ok(x32) = u32::try_from(x) else { continue };
                let q = u64::from(signal_sqrt32(x32));
                assert!(q * q <= x + q, "{x} -> {q}");
                if q < 0xFFFF {
                    assert!(x <= q * q + q, "{x} -> {q}");
                }
            }
        }
        assert_eq!(signal_sqrt32(u32::MAX), 0xFFFF);
        assert_eq!(signal_sqrt64(1 << 40), 1 << 20);
        let r: u64 = (1 << 20) + 1;
        assert_eq!(signal_sqrt64(r * r), r as u32);
        assert_eq!(signal_sqrt64(r * r + r), r as u32);
        assert_eq!(signal_sqrt64(r * r + r + 1), r as u32 + 1);
    }

    #[test]
    fn log_table_follows_its_formula() {
        for (i, &v) in LOG_TABLE.iter().take(129).enumerate() {
            let x = i as f64 / 128.0;
            let want = (65536.0 * ((1.0 + x).log2() - x)).round();
            assert_eq!(f64::from(v), want, "entry {i}");
        }
    }
}
