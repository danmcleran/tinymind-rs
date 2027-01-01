//! Integer features of vibration, IMU and other sensor windows, the summaries
//! a classifier or an anomaly model is usually fed instead of raw samples,
//! ported from tinymind (C++) `cpp/qfeatures.hpp`. Integer arithmetic only.
//!
//! [`QTimeStats`] summarizes one window of `i16` samples, each feature exact
//! up to its final rounding (skewness and kurtosis also carry a relative
//! error near 2^-29 from a 31-bit ratio):
//!
//! | Feature | Definition |
//! |---|---|
//! | `mean`, `rms`, `stddev` | the mean, the root mean square, the RMS of the signal less its mean |
//! | `peak` | the largest `\|x - mean\|` |
//! | `peak_to_peak` | `max(x) - min(x)` |
//! | `crest` | `peak / stddev` |
//! | `skewness` | the third standardized moment (`scipy.stats.skew` with its defaults) |
//! | `kurtosis` | excess kurtosis (`scipy.stats.kurtosis` with its defaults) |
//! | `zero_crossings` | how often `x - mean` changes sign between neighbours |
//!
//! [`QBandEnergies`] takes one frame through a window and [`QRFft1D`], then
//! reports the natural log of the energy in each of a set of rectangular
//! bands, with a [`QSpectralSummary`] of the spectrum (broadband log energy,
//! centroid, peak bin). With samples and window read as `i16 / 32768`, the
//! power of bin `k` is the one numpy computes as
//! `abs(rfft(x / 32768 * w / 32768))[k] ** 2`. A band is a run of FFT bins, so
//! bands may be linear, log-spaced, or placed around a machine's running
//! speed; mel bands are [`QLogMelSpectrogram`](super::QLogMelSpectrogram)'s.
//! The frame is block-scaled to full range before the FFT as there, so a
//! quiet frame keeps its resolution.

use core::num::NonZeroU64;

use super::mel::{log2_q30, natural_log_from_log2_q30};
use super::{QMelWorkspace, QRFft1D};

/// [`QTimeStats`]'s outputs. Every field but `zero_crossings` is in the Q(`FRAC_BITS`) of
/// the `QTimeStats` that computed it: `mean` to `peak_to_peak` in sample units, `crest`,
/// `skewness` and `kurtosis` plain numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QTimeStatsResult {
    /// The mean.
    pub mean: i32,
    /// The root mean square.
    pub rms: i32,
    /// The standard deviation: the RMS of the signal less its mean.
    pub stddev: i32,
    /// The largest distance from the mean.
    pub peak: i32,
    /// The largest sample less the smallest.
    pub peak_to_peak: i32,
    /// `peak / stddev`, 0 if every sample is equal.
    pub crest: i32,
    /// The third standardized moment, 0 if every sample is equal.
    pub skewness: i32,
    /// The fourth standardized moment less 3, 0 if every sample is equal.
    pub kurtosis: i32,
    /// How often the signal less its mean changes sign between neighbouring
    /// samples; a sample equal to the mean counts as positive. A plain count.
    pub zero_crossings: u32,
}

/// Whether the sums of cubes and fourth powers come from 32-bit products
/// only (C++ `TINYMIND_FEATURES_NARROW_PRODUCTS`). Both forms give the same
/// sums. ARMv6-M has no 32x32 -> 64 multiply (a 64-bit product is a library
/// call), so there each square is split into two 15-bit halves. ARMv6-M is
/// told apart by its lack of 32-bit atomics.
/// `--cfg tinymind_armv6m_paths` selects the ARMv6-M form on any target, so
/// host checks can cover it (see `lib.rs`).
const NARROW_PRODUCTS: bool = cfg!(any(not(target_has_atomic = "32"), tinymind_armv6m_paths));

/// `floor(sqrt(x))`, digit by digit, and `x - floor(sqrt(x))^2` (C++
/// `detail::isqrt32`, `cpp/include/tinymind_isqrt.hpp`).
pub(crate) fn isqrt32(mut x: u32) -> (u32, u32) {
    let mut result = 0u32;
    let mut bit = 1u32 << 30;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        let trial = result.wrapping_add(bit);
        if x >= trial {
            x -= trial;
            result = (result >> 1).wrapping_add(bit);
        } else {
            result >>= 1;
        }
        bit >>= 2;
    }
    (result, x)
}

/// `floor(sqrt(x))`: the root of the high word, then the low word's bits two
/// at a time. The root stays below 2^32 and the remainder at most twice the
/// root, so only the remainder and the trial value need 64 bits.
#[inline(never)]
pub(crate) fn isqrt64(x: u64) -> u32 {
    let high = (x >> 32) as u32;
    let mut low = x as u32;
    if high == 0 {
        return isqrt32(low).0;
    }
    let (mut root, remainder) = isqrt32(high);
    let mut rest = u64::from(remainder);
    for _ in 0..16 {
        rest = (rest << 2) | u64::from(low >> 30);
        low <<= 2;
        let trial = (u64::from(root) << 2) | 1;
        root <<= 1;
        if rest >= trial {
            rest = rest.wrapping_sub(trial);
            root |= 1;
        }
    }
    root
}

/// `sqrt(v)` rounded to nearest (halves up) from `quarter = floor(4 v)`,
/// below 2^62: with `r = floor(sqrt(v)) = isqrt(floor(v))`, `sqrt(v) >= r + 1/2`
/// exactly when `4 v >= 4 r^2 + 4 r + 1`, which, the right side being an
/// integer, holds exactly when `floor(4 v)` does.
pub(crate) fn round_sqrt_from_quarter(quarter: u64) -> u32 {
    let r = isqrt64(quarter >> 2);
    let wide = u64::from(r);
    let half_way = wide
        .wrapping_mul(wide.wrapping_add(1))
        .wrapping_mul(4)
        .wrapping_add(1);
    if quarter >= half_way {
        r.wrapping_add(1)
    } else {
        r
    }
}

/// `floor(num * 2^frac / den)` for `den` below 2^63, by long division; a
/// result past 64 bits (never asked for) loses its top bits. A `den` of 0
/// (never passed) gives 0.
#[inline(never)]
pub(crate) fn div_frac(num: u64, den: u64, frac: u32) -> u64 {
    let Some(divisor) = NonZeroU64::new(den) else {
        return 0;
    };
    let mut q = num / divisor;
    let mut r = num.wrapping_sub(q.wrapping_mul(den));
    for _ in 0..frac {
        r <<= 1;
        q <<= 1;
        if r >= den {
            r = r.wrapping_sub(den);
            q |= 1;
        }
    }
    q
}

/// `round(num / den)` for `den > 0`, halves rounded up (toward positive
/// infinity): `floor((2 num + den) / (2 den))`. A `den` of 0 (never passed)
/// gives 0.
pub(crate) fn round_div_signed(num: i64, den: u32) -> i64 {
    let a = num.wrapping_mul(2).wrapping_add(i64::from(den));
    let Some(b) = NonZeroU64::new(u64::from(den) * 2) else {
        return 0;
    };
    let quotient = a.unsigned_abs() / b;
    if a >= 0 {
        quotient as i64
    } else {
        // Floor of a negative quotient: away from zero unless exact.
        let exact = quotient.wrapping_mul(b.get()) == a.unsigned_abs();
        (quotient as i64).wrapping_neg() - i64::from(!exact)
    }
}

/// A non-negative value `m * 2^e` with `m` below 2^31: the moment ratios'
/// numerators and denominators outgrow 64 bits.
#[derive(Clone, Copy)]
struct Scaled31 {
    m: u32,
    e: i32,
}

impl Scaled31 {
    /// `x` truncated to its top 31 bits.
    fn new(x: u64) -> Self {
        let shift = 33u32.saturating_sub(x.leading_zeros());
        Scaled31 {
            m: (x >> shift) as u32,
            e: shift as i32,
        }
    }

    /// `x` truncated to its top 31 bits.
    fn from_u128(x: u128) -> Self {
        let (high, low) = ((x >> 64) as u64, x as u64);
        if high == 0 {
            return Self::new(low);
        }
        // Bring the top 64 significant bits together: `zeros` is below 64.
        let zeros = high.leading_zeros();
        let top = (high << zeros) | ((low >> 1) >> (63 - zeros));
        Scaled31 {
            m: (top >> 33) as u32,
            e: (64 + 33) - zeros as i32,
        }
    }

    #[inline(never)]
    fn times(self, other: Self) -> Self {
        let product = Self::new(u64::from(self.m) * u64::from(other.m));
        Scaled31 {
            m: product.m,
            e: product.e + self.e + other.e,
        }
    }

    /// `floor(self / den * 2^frac)`, for `den` nonzero (0 gives 0).
    #[inline(never)]
    fn ratio(self, den: Self, frac: u32) -> u64 {
        let k = self.e - den.e + frac as i32;
        if k >= 0 {
            div_frac(u64::from(self.m), u64::from(den.m), k as u32)
        } else {
            u64::from(self.m.checked_div(den.m).unwrap_or(0))
                .checked_shr(k.unsigned_abs())
                .unwrap_or(0)
        }
    }
}

/// The first pass over a window.
struct Levels {
    sum: i32,
    sum_squares: u64,
    lowest: i16,
    highest: i16,
}

/// The outputs the first pass decides: everything but skewness, kurtosis and
/// the zero crossings (0 here). The flag says whether the samples differ; if
/// they do not, those three stay 0. Shared by every `QTimeStats`: it runs
/// once per window.
#[inline(never)]
fn time_stats_levels(count: u32, frac: u32, pass: &Levels) -> (QTimeStatsResult, bool) {
    // N (x - mean) = N x - sum is exact and at most 2^30 in magnitude;
    // max_deviation is its largest magnitude. N^2 times the variance is
    // N sum_squares - sum^2, exactly.
    let n = count as i32;
    let max_deviation = (n * i32::from(pass.highest) - pass.sum)
        .max(pass.sum - n * i32::from(pass.lowest))
        .unsigned_abs();
    let sum_magnitude = u64::from(pass.sum.unsigned_abs());
    let count64 = u64::from(count);
    let centred_squares = (count64 * pass.sum_squares).wrapping_sub(sum_magnitude * sum_magnitude);
    let quarter_frac = 2 * frac + 2;

    let mut out = QTimeStatsResult {
        mean: round_div_signed(i64::from(pass.sum) << frac, count) as i32,
        rms: round_sqrt_from_quarter(div_frac(pass.sum_squares, count64, quarter_frac)) as i32,
        stddev: round_sqrt_from_quarter(div_frac(centred_squares, count64 * count64, quarter_frac))
            as i32,
        peak: round_div_signed(i64::from(max_deviation) << frac, count) as i32,
        peak_to_peak: (i32::from(pass.highest) - i32::from(pass.lowest)) << frac,
        ..QTimeStatsResult::default()
    };
    let differ = pass.highest != pass.lowest;
    if differ {
        // crest^2 = max_deviation^2 / (N^2 variance).
        let max_squared = u64::from(max_deviation) * u64::from(max_deviation);
        out.crest =
            round_sqrt_from_quarter(div_frac(max_squared, centred_squares, quarter_frac)) as i32;
    }
    (out, differ)
}

/// The power sums `t1..t4` of `c = x - p`, `p` the mean rounded to an integer.
struct CentredSums {
    t1: i32,
    t2: u64,
    t3: i64,
    t4: i128,
}

/// The product of two 64-bit values, in 128 bits.
fn wide(a: i64, b: i64) -> i128 {
    i128::from(a) * i128::from(b)
}

/// [`CentredSums`] from the power sums of the samples themselves, by the
/// binomial theorem:
///
/// ```text
/// t1 = S1 - N p
/// t2 = S2 - 2 p S1 + N p^2
/// t3 = S3 - 3 p S2 + 3 p^2 S1 - N p^3
/// t4 = S4 - 4 p S3 + 6 p^2 S2 - 4 p^3 S1 + N p^4
/// ```
///
/// With `|x| <= 2^15` and `N <= 2^14` the terms of `t3` and their partial sums
/// stay below 2^63, and those of `t4` below 2^78.
#[inline(never)]
fn time_stats_centre(count: u32, pass: &Levels, sum_cubes: i64, sum_fourths: u128) -> CentredSums {
    let n = i64::from(count);
    let s1 = i64::from(pass.sum);
    let s2 = pass.sum_squares as i64;
    let p = round_div_signed(s1, count);
    let p2 = p * p;
    CentredSums {
        t1: (s1 - n * p) as i32,
        t2: (s2 - 2 * p * s1 + n * p2) as u64,
        t3: sum_cubes - 3 * p * s2 + 3 * p2 * s1 - n * p2 * p,
        t4: sum_fourths as i128
            + wide(-4 * p, sum_cubes)
            + wide(6 * p2, s2)
            + wide(-4 * p2 * p, s1)
            + wide(n, p2 * p2),
    }
}

/// Skewness and excess kurtosis from the centred power sums.
///
/// The central moments of `c`, exactly (`|t1| <= N / 2`, as `c`'s mean is
/// within half a unit of 0):
///
/// ```text
/// a2 = N^2 m2 = N t2 - t1^2
/// a3 = N^3 m3 = N^2 t3 - 3 N t2 t1 + 2 t1^3
/// a4 = N^4 m4 = N^3 t4 - 4 N^2 t3 t1 + 6 N t2 t1^2 - 3 t1^4
/// ```
///
/// so that `kurtosis + 3 = a4 / a2^2` and `skewness^2 = a3^2 / a2^3`. With
/// `|c| < 2^16` and `N <= 2^14` every term is below 2^121.
#[inline(never)]
fn time_stats_shape(count: u32, frac: u32, sums: &CentredSums) -> (i32, i32) {
    let n = i64::from(count);
    let t1 = i64::from(sums.t1);
    let t2 = sums.t2 as i64;
    let t1_squared = t1 * t1;
    let a2 = (n * t2 - t1_squared) as u64;
    let a3 = wide(n * n, sums.t3) - wide(3 * n * t1, t2) + wide(2 * t1_squared, t1);
    let a4 = sums.t4 * i128::from(n * n * n) - wide(4 * n * n * t1, sums.t3)
        + wide(6 * n * t1_squared, t2)
        - wide(3 * t1_squared, t1_squared);

    let s2 = Scaled31::new(a2);
    let s2_squared = s2.times(s2);

    // Kurtosis, rounded half up from frac + 1 fractional bits.
    let pearson = Scaled31::from_u128(a4.unsigned_abs()).ratio(s2_squared, frac + 1);
    let kurtosis = (pearson.wrapping_add(1) >> 1) as i32 - (3 << frac);

    // Skewness: the square root of a3^2 / a2^3, with a3's sign.
    let s3 = Scaled31::from_u128(a3.unsigned_abs());
    let skew_quarter = s3.times(s3).ratio(s2_squared.times(s2), 2 * frac + 2);
    let skew = round_sqrt_from_quarter(skew_quarter) as i32;
    (if a3 < 0 { -skew } else { skew }, kurtosis)
}

/// How often `x - mean` changes sign: `N x - sum >= 0` exactly when
/// `x >= ceil(sum / N)`.
fn zero_crossings<const N: usize>(x: &[i16; N], sum: i32) -> u32 {
    let n = N as i32;
    // `/` truncates toward zero, which is the ceiling for a negative sum.
    let threshold = if sum >= 0 {
        (sum + n - 1) / n
    } else {
        -((-sum) / n)
    };
    let mut crossings = 0;
    let mut previous = x.first().is_some_and(|&v| i32::from(v) >= threshold);
    for &v in x {
        let current = i32::from(v) >= threshold;
        crossings += u32::from(current != previous);
        previous = current;
    }
    crossings
}

/// `x^2` as `(x^2 >> 15, x^2 & 0x7FFF)`: at most 2^15 and 2^15 - 1.
#[inline(always)]
fn split_square(x: i16) -> (u32, u32) {
    let v = i32::from(x);
    let q = (v * v) as u32;
    (q >> 15, q & 0x7FFF)
}

/// The sum of `x^3`. Narrow: with `x^2 = h 2^15 + l` as [`split_square`]
/// gives it, `x^3 = (x h) 2^15 + x l`, where `|x h|` and `|x l|` are at most
/// 2^30, so two of either fit an `i32`.
pub(crate) fn sum_cubes<const N: usize, const NARROW: bool>(x: &[i16; N]) -> i64 {
    if !NARROW {
        return x.iter().fold(0i64, |sum, &v| {
            let v = i32::from(v);
            sum + i64::from(v) * i64::from(v * v)
        });
    }
    let term = |x: i16| {
        let (h, l) = split_square(x);
        (i32::from(x) * h as i32, i32::from(x) * l as i32)
    };
    let (mut high, mut low) = (0i64, 0i64);
    let mut pairs = x.chunks_exact(2);
    for pair in &mut pairs {
        if let &[a, b] = pair {
            let ((ha, la), (hb, lb)) = (term(a), term(b));
            high += i64::from(ha + hb);
            low += i64::from(la + lb);
        }
    }
    for &v in pairs.remainder() {
        let (h, l) = term(v);
        high += i64::from(h);
        low += i64::from(l);
    }
    (high << 15) + low
}

/// The sum of `term(h, l)` over the window, `x^2 = h 2^15 + l` as
/// [`split_square`] gives it. A term is at most 2^30, so two fit a `u32`. A
/// loop per sum keeps one 64-bit sum in registers on ARMv6-M.
#[inline(always)]
fn sum_split<const N: usize>(x: &[i16; N], term: impl Fn(u32, u32) -> u32) -> u64 {
    let of = |x: i16| {
        let (h, l) = split_square(x);
        term(h, l)
    };
    let mut sum = 0u64;
    let mut pairs = x.chunks_exact(2);
    for pair in &mut pairs {
        if let &[a, b] = pair {
            sum += u64::from(of(a) + of(b));
        }
    }
    for &v in pairs.remainder() {
        sum += u64::from(of(v));
    }
    sum
}

/// The sum of `x^4`, at most 2^74. Wide: `x^4 <= 2^60`, so eight fit a `u64`
/// before each block is added to the 128-bit total. Narrow:
/// `h^2 2^30 + h l 2^16 + l^2`, each sum from [`sum_split`].
pub(crate) fn sum_fourths<const N: usize, const NARROW: bool>(x: &[i16; N]) -> u128 {
    if !NARROW {
        let mut total = 0u128;
        for block in x.chunks(8) {
            let mut sum = 0u64;
            for &v in block {
                let v = i32::from(v);
                let q = (v * v) as u32;
                sum += u64::from(q) * u64::from(q);
            }
            total += u128::from(sum);
        }
        return total;
    }
    let hh = sum_split(x, |h, _| h * h);
    let hl = sum_split(x, |h, l| h * l);
    let ll = sum_split(x, |_, l| l * l);
    (u128::from(hh) << 30) + (u128::from(hl) << 16) + u128::from(ll)
}

/// Time-domain statistics of one window of `N` `i16` samples, as [`QTimeStatsResult`]
/// describes them. Skewness and kurtosis are `scipy.stats.skew` and `scipy.stats.kurtosis`
/// with their defaults.
///
/// - `N`: window length, 2 to 16,384, not only powers of two
/// - `FRAC_BITS`: fractional bits of the outputs, 0 to 14 (default 8)
///
/// Each feature is exact up to its final rounding (to nearest, halves up);
/// skewness and kurtosis come from exact central moments (in 128 bits)
/// through a 31-bit ratio, a relative error near 2^-29. A window whose samples are all equal has
/// `stddev`, `crest`, `skewness` and `kurtosis` 0 (scipy returns NaN for the
/// last two).
///
/// ```
/// use tinymind::int8::QTimeStats;
///
/// // Mean 0, rms 1000, crest 1; a two-valued signal has kurtosis 1 - 3.
/// let stats = QTimeStats::<4>::forward(&[1000, -1000, 1000, -1000]);
/// assert_eq!((stats.mean, stats.rms, stats.stddev), (0, 1000 << 8, 1000 << 8));
/// assert_eq!((stats.peak, stats.peak_to_peak), (1000 << 8, 2000 << 8));
/// assert_eq!((stats.crest, stats.skewness), (1 << 8, 0));
/// assert_eq!((stats.kurtosis, stats.zero_crossings), (-2 << 8, 3));
///
/// // One impact in a quiet window: peaky and skewed.
/// let mut window = [0i16; 100];
/// window[40] = 12000;
/// let stats = QTimeStats::<100>::forward(&window);
/// assert_eq!(stats.mean, 120 << 8);
/// assert!(stats.crest > 9 << 8 && stats.kurtosis > 90 << 8);
/// ```
///
/// Check the sensor before trusting what is computed from it. A stuck sensor
/// has a standard deviation near 0, but seldom exactly 0: its converter still
/// adds a little noise. So compare with a minimum, not with 0. Measure the
/// standard deviation of a healthy sensor at rest, and set the minimum below
/// it and above the noise of the converter alone. If the two are about the same, this
/// check cannot tell a stuck sensor from one at rest. A saturated one may not show in these
/// statistics while only a few samples are clipped, so count the samples at
/// the limits of the sensor, which are often not the limits of `i16`:
///
/// ```
/// use tinymind::int8::QTimeStats;
///
/// /// One step of standard deviation, in Q8. Measure this for your own sensor.
/// const MIN_STDDEV: i32 = 1 << 8;
///
/// /// For a 12-bit converter that reads 0 to 4095.
/// fn sensor_is_healthy(window: &[i16; 8]) -> bool {
///     let clipped = window.iter().filter(|&&x| x <= 0 || x >= 4095).count();
///     clipped == 0 && QTimeStats::<8>::forward(window).stddev >= MIN_STDDEV
/// }
///
/// assert!(sensor_is_healthy(&[2048, 3000, 3400, 3000, 2048, 1100, 700, 1100]));
/// // Stuck, with one step of noise.
/// assert!(!sensor_is_healthy(&[1234, 1235, 1234, 1234, 1235, 1234, 1235, 1234]));
/// // Clipped at the top.
/// assert!(!sensor_is_healthy(&[2048, 3700, 4095, 3700, 2048, 400, 100, 400]));
/// ```
///
/// A window length outside the range does not compile:
///
/// ```compile_fail
/// tinymind::int8::QTimeStats::<1>::forward(&[0]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QTimeStats<const N: usize, const FRAC_BITS: u32 = 8>;

impl<const N: usize, const FRAC_BITS: u32> QTimeStats<N, FRAC_BITS> {
    /// The statistics of `window`.
    pub fn forward(window: &[i16; N]) -> QTimeStatsResult {
        const {
            assert!(N >= 2 && N <= 16384, "window length must be 2 to 16384");
            assert!(FRAC_BITS <= 14, "FRAC_BITS must be in 0..=14");
        }
        Self::forward_impl::<NARROW_PRODUCTS>(window)
    }

    /// [`forward`](Self::forward) with the power sums in either form (see
    /// [`NARROW_PRODUCTS`]), so the host tests can compare them.
    #[inline(always)]
    pub(crate) fn forward_impl<const NARROW: bool>(window: &[i16; N]) -> QTimeStatsResult {
        // |sum| <= 2^14 * 2^15, so it stays in 32 bits.
        let mut pass = Levels {
            sum: 0,
            sum_squares: 0,
            lowest: i16::MAX,
            highest: i16::MIN,
        };
        for &x in window {
            let v = i32::from(x);
            pass.sum += v;
            pass.sum_squares += u64::from((v * v) as u32);
            pass.lowest = pass.lowest.min(x);
            pass.highest = pass.highest.max(x);
        }
        let (mut out, differ) = time_stats_levels(N as u32, FRAC_BITS, &pass);
        if differ {
            out.zero_crossings = zero_crossings(window, pass.sum);
            let sums = time_stats_centre(
                N as u32,
                &pass,
                sum_cubes::<N, NARROW>(window),
                sum_fourths::<N, NARROW>(window),
            );
            (out.skewness, out.kurtosis) = time_stats_shape(N as u32, FRAC_BITS, &sums);
        }
        out
    }
}

/// [`QBandEnergies`]'s summary of the power spectrum over its bins `first_bin..=last_bin`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QSpectralSummary {
    /// The natural log of the energy over the whole range, in
    /// Q(`LOG_FRAC_BITS`).
    pub broadband: i16,
    /// The bin with the most power, the lowest such bin on a tie;
    /// `first_bin` for a silent frame.
    pub peak_bin: u16,
    /// The power-weighted mean bin, with 8 fractional bits (in Hz:
    /// `centroid / 256 * sample_rate / N`); 0 for a silent frame.
    pub centroid: u32,
}

/// Log energies in rectangular bands of one frame's power spectrum, and a summary of the
/// spectrum.
///
/// The frame goes through a window and [`QRFft1D`], block-scaled to full
/// range first as in [`QLogMelSpectrogram`](super::QLogMelSpectrogram), so a
/// quiet frame keeps its resolution. Band `m`'s output is
///
/// ```text
/// ln( sum over the band's bins k of |DFT(x * w)[k]|^2 )
/// ```
///
/// with samples `x` and window `w` read as `i16 / 32768`.
///
/// - `N`: frame and FFT length, a power of two, 4 to 16,384
/// - `HALF`: `N / 2`, the twiddle tables' length (stable Rust cannot compute
///   it from `N`)
/// - `BANDS`: bands
/// - `LOG_FRAC_BITS`: fractional bits of the `i16` log outputs, `0..=14`
///   (default 8)
///
/// A band with no power, and any band below `log_floor`, reads `log_floor`.
/// The window and twiddles are host-built (`calibration::build_hann_window`,
/// `build_fft_twiddles`), and the band tables come from bin edges
/// ([`bands_from_edges`]), themselves from frequencies
/// (`calibration::build_band_edges_from_hz`) or log-spaced
/// (`build_log_spaced_band_edges`); all can live in flash. A band or a
/// summary range that reaches past the last bin sums only the bins that
/// exist.
///
/// ```
/// use tinymind::int8::{BandTable, QBandEnergies, QMelWorkspace, bands_from_edges};
///
/// // Four-point frames; band 0 is bin 1 and band 1 is bin 2.
/// const BANDS: BandTable<2> = bands_from_edges(&[1, 2, 3]);
/// let bands: QBandEnergies<'_, 4, 2, 2> = QBandEnergies {
///     window: &[32767; 4],
///     twiddle_cos: &[32767, 0],
///     twiddle_sin: &[0, -32768],
///     band_start: &BANDS.start,
///     band_length: &BANDS.length,
///     first_bin: 0,
///     last_bin: 2,
///     log_floor: -2560, // -10 nat
/// };
/// let mut workspace = QMelWorkspace::<4, 3>::new();
/// let mut log_energy = [0i16; 2];
/// let summary = bands.forward(&[16384, 0, -16384, 0], &mut log_energy, &mut workspace);
/// // |DFT(x / 32768)[1]| = 1, so ln(1) = 0 (within the window's 1/32768),
/// // and bin 2 holds nothing.
/// assert!(log_energy[0].abs() <= 1);
/// assert_eq!(log_energy[1], -2560);
/// assert_eq!((summary.peak_bin, summary.centroid), (1, 1 << 8));
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QBandEnergies<
    'a,
    const N: usize,
    const HALF: usize,
    const BANDS: usize,
    const LOG_FRAC_BITS: u32 = 8,
> {
    /// `N` window values in Q1.15 (`build_hann_window`, or all 32767 for
    /// none).
    pub window: &'a [i16; N],
    /// `cos(-2πk/N)` in Q1.15 (`build_fft_twiddles`).
    pub twiddle_cos: &'a [i16; HALF],
    /// `sin(-2πk/N)` in Q1.15 (`build_fft_twiddles`).
    pub twiddle_sin: &'a [i16; HALF],
    /// The first FFT bin of each band.
    pub band_start: &'a [u16; BANDS],
    /// How many bins each band covers.
    pub band_length: &'a [u16; BANDS],
    /// The first bin of the summary range.
    pub first_bin: u16,
    /// The last bin of the summary range, inclusive. Bins past the last one,
    /// `N / 2`, count as 0.
    pub last_bin: u16,
    /// The smallest log output, in Q(`LOG_FRAC_BITS`).
    pub log_floor: i16,
}

/// `re^2 + im^2`, at most 2^31.
#[inline(always)]
fn bin_power(re: i16, im: i16) -> u32 {
    let (re, im) = (i32::from(re), i32::from(im));
    (re * re) as u32 + (im * im) as u32
}

/// The summed power, first moment and strongest bin of a run of FFT bins.
struct Moments {
    total: u64,
    /// `sum_k k P_k`.
    moment: u64,
    /// The lowest of the strongest bins; the first bin if there is no power.
    peak_bin: u16,
}

/// The [`Moments`] of the bins from `first_bin` on (`real` and `imag` are of
/// equal length, at most 8,193 bins, so no sum overflows).
///
/// The loop goes down from the last bin and adds up the running total, which
/// counts bin `k` `k - first_bin + 1` times, so the moment needs no 64-bit
/// product per bin. A [`QBandEnergies`] frame of 256 samples and 8 bands
/// takes 35,603 cycles this way on a Cortex-M4F (37,527 with the products),
/// 18,589 (19,164) on a Cortex-M7 and 79,417 (92,439) on a Cortex-M0+.
#[inline(always)]
fn spectral_moments(first_bin: u16, real: &[i16], imag: &[i16]) -> Moments {
    let powers = real.iter().zip(imag).map(|(&re, &im)| bin_power(re, im));
    let (mut total, mut moment) = (0u64, 0u64);
    let (mut peak_power, mut peak_bin) = (0u32, first_bin);
    for (i, power) in powers.enumerate().rev() {
        total += u64::from(power);
        moment = moment.wrapping_add(total);
        if power >= peak_power {
            (peak_power, peak_bin) = (power, first_bin.wrapping_add(i as u16));
        }
    }
    Moments {
        total,
        moment: moment
            .wrapping_add(total.wrapping_mul(u64::from(first_bin)))
            .wrapping_sub(total),
        peak_bin,
    }
}

impl<const N: usize, const HALF: usize, const BANDS: usize, const LOG_FRAC_BITS: u32>
    QBandEnergies<'_, N, HALF, BANDS, LOG_FRAC_BITS>
{
    /// Checks the C++ `static_assert`s and `HALF`, `BINS`.
    const fn check<const BINS: usize>() {
        assert!(
            N >= 4 && N <= 16384 && N.is_power_of_two(),
            "frame length must be a power of two, 4 to 16384"
        );
        assert!(HALF == N / 2, "HALF must be N / 2");
        assert!(BINS == HALF + 1, "the workspace must hold N / 2 + 1 bins");
        assert!(BANDS > 0, "at least one band");
        assert!(LOG_FRAC_BITS <= 14, "LOG_FRAC_BITS must be in 0..=14");
    }

    /// `ln(energy)` in Q(`LOG_FRAC_BITS`) with `offset_q30` added to its
    /// base-2 log, within `log_floor..=32767`; `log_floor` for no energy.
    #[inline(never)]
    fn log_energy(&self, energy: u64, offset_q30: i64) -> i16 {
        let floor = i32::from(self.log_floor);
        if energy == 0 {
            return self.log_floor;
        }
        natural_log_from_log2_q30::<LOG_FRAC_BITS>(log2_q30(energy) + offset_q30)
            .max(floor)
            .min(32767) as i16
    }

    /// The `BANDS` log energies of `frame` into `log_energy`; returns the
    /// summary of the spectrum. `workspace` is
    /// [`QLogMelSpectrogram`](super::QLogMelSpectrogram)'s, and one can serve
    /// both.
    pub fn forward<const BINS: usize>(
        &self,
        frame: &[i16; N],
        log_energy: &mut [i16; BANDS],
        workspace: &mut QMelWorkspace<N, BINS>,
    ) -> QSpectralSummary {
        const { Self::check::<BINS>() };

        // Pass 1: the largest |x w|, which sets the block scale. The product
        // is at most 2^30 in magnitude, exact in 32 bits.
        let mut max_abs = 0u32;
        for (&x, &w) in frame.iter().zip(self.window) {
            max_abs = max_abs.max((i32::from(x) * i32::from(w)).unsigned_abs());
        }
        if max_abs == 0 {
            log_energy.fill(self.log_floor);
            return QSpectralSummary {
                broadband: self.log_floor,
                peak_bin: self.first_bin,
                centroid: 0,
            };
        }

        // Pass 2: u = x w 2^-shift, the largest |u| in [2^14, 2^15). The
        // shift is in -14..=16.
        let shift = (31 - max_abs.leading_zeros() as i32) - 14;
        for ((u, &x), &w) in workspace.frame.iter_mut().zip(frame).zip(self.window) {
            let z = i32::from(x) * i32::from(w);
            *u = if shift >= 0 {
                (z >> shift) as i16
            } else {
                (z << -shift) as i16
            };
        }

        let fft: QRFft1D<'_, N, HALF> = QRFft1D {
            twiddle_cos: self.twiddle_cos,
            twiddle_sin: self.twiddle_sin,
        };
        fft.forward(&workspace.frame, &mut workspace.real, &mut workspace.imag);

        // In float terms u = (x / 32768) (w / 32768) 2^(30 - shift) and the
        // FFT divides by N, so a bin's integer power P is
        // |X|^2 2^(60 - 2 shift) / N^2 and
        // log2 |X|^2 = log2(P) - 60 + 2 shift + 2 log2(N).
        let offset_q30 = i64::from(2 * N.trailing_zeros() as i32 - 60 + 2 * shift) << 30;
        let from = |start: u16| {
            let start = usize::from(start);
            let real = workspace.real.get(start..).unwrap_or(&[]);
            let imag = workspace.imag.get(start..).unwrap_or(&[]);
            real.iter().zip(imag).map(|(&re, &im)| bin_power(re, im))
        };

        for ((out, &start), &length) in log_energy
            .iter_mut()
            .zip(self.band_start)
            .zip(self.band_length)
        {
            // At most 8,193 bins of at most 2^31.
            let mut energy = 0u64;
            for power in from(start).take(usize::from(length)) {
                energy += u64::from(power);
            }
            *out = self.log_energy(energy, offset_q30);
        }

        let end = usize::from(self.last_bin).saturating_add(1).min(BINS);
        let summary = usize::from(self.first_bin)..end;
        let real = workspace.real.get(summary.clone()).unwrap_or(&[]);
        let imag = workspace.imag.get(summary).unwrap_or(&[]);
        let Moments {
            total,
            moment,
            peak_bin,
        } = spectral_moments(self.first_bin, real, imag);
        QSpectralSummary {
            broadband: self.log_energy(total, offset_q30),
            peak_bin,
            // 0 if there is no power.
            centroid: (div_frac(moment, total, 9).wrapping_add(1) >> 1) as u32,
        }
    }
}

/// The bands of a [`QBandEnergies`], from [`bands_from_edges`]. The layer borrows the two
/// arrays as `band_start` and `band_length`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandTable<const BANDS: usize> {
    /// The first FFT bin of each band.
    pub start: [u16; BANDS],
    /// How many bins each band covers.
    pub length: [u16; BANDS],
}

/// The bands of a [`QBandEnergies`] from `EDGES = BANDS + 1` increasing bin edges: band `m` covers the bins `edges[m]` to `edges[m + 1] - 1`. An edge that does not
/// increase gives an empty band. A `const fn`, so the tables can be built at compile time.
///
/// ```
/// use tinymind::int8::{BandTable, bands_from_edges};
///
/// static BANDS: BandTable<3> = bands_from_edges(&[1, 4, 4, 10]);
/// assert_eq!(BANDS.start, [1, 4, 4]);
/// assert_eq!(BANDS.length, [3, 0, 6]);
/// ```
#[doc(alias = "buildQBandsFromEdges")]
pub const fn bands_from_edges<const EDGES: usize, const BANDS: usize>(
    edges: &[u16; EDGES],
) -> BandTable<BANDS> {
    const { assert!(EDGES == BANDS + 1, "one more edge than bands") };
    let mut start = [0; BANDS];
    let mut length = [0; BANDS];
    let mut m = 0;
    while m < BANDS {
        start[m] = edges[m];
        length[m] = edges[m + 1].saturating_sub(edges[m]);
        m += 1;
    }
    BandTable { start, length }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_moments_match_the_definition() {
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as i16
        };
        for trial in 0..400usize {
            let first = (trial * 7 % 40) as u16;
            // Every fourth run is all rails, the largest sums; some have
            // small values, for ties and bins without power.
            let mut bin = || match trial % 4 {
                0 => i16::MIN,
                1 => next() % 2,
                _ => next(),
            };
            let len = if trial == 0 { 8193 } else { trial % 130 };
            let real: std::vec::Vec<i16> = (0..len).map(|_| bin()).collect();
            let imag: std::vec::Vec<i16> = (0..len).map(|_| bin()).collect();
            let (mut total, mut moment, mut peak, mut peak_bin) = (0u64, 0u64, 0u32, first);
            for (k, (&re, &im)) in (first..).zip(real.iter().zip(&imag)) {
                let power = bin_power(re, im);
                total += u64::from(power);
                moment += u64::from(power) * u64::from(k);
                if power > peak {
                    (peak, peak_bin) = (power, k);
                }
            }
            let m = spectral_moments(first, &real, &imag);
            assert_eq!(
                (m.total, m.moment, m.peak_bin),
                (total, moment, peak_bin),
                "trial {trial}"
            );
        }
    }

    fn next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    /// Full-scale noise, the rails, one value, quiet noise.
    fn window<const N: usize>(kind: u32, state: &mut u32) -> [i16; N] {
        core::array::from_fn(|i| {
            let r = next(state);
            match kind % 5 {
                0 => (r >> 16) as i16,
                1 => [i16::MIN, i16::MAX][(r >> 31) as usize],
                2 => i16::MIN + i16::from(i == N / 2),
                3 => i16::MIN,
                _ => (r >> 28) as i16 - 8,
            }
        })
    }

    #[test]
    fn square_root_is_exact_at_every_bit_length() {
        let mut state = 3;
        for bits in 0..64 {
            for _ in 0..200 {
                let r = (u64::from(next(&mut state)) << 32) | u64::from(next(&mut state));
                let x = r >> bits;
                let root = x.isqrt();
                for v in [x, root * root, (root * root).wrapping_sub(1)] {
                    assert_eq!(u64::from(isqrt64(v)), v.isqrt(), "{v}");
                }
            }
        }
        assert_eq!(isqrt64(0), 0);
        assert_eq!(isqrt64(u64::MAX), u32::MAX);
    }

    #[test]
    fn rounding_divides_round_halves_up() {
        assert_eq!(round_div_signed(5, 2), 3);
        assert_eq!(round_div_signed(-5, 2), -2);
        assert_eq!(round_div_signed(-7, 4), -2);
        assert_eq!(round_div_signed(-6, 4), -1);
        for num in -50i64..50 {
            for den in 1..12u32 {
                let d = i64::from(den);
                let want = (2 * num + d).div_euclid(2 * d);
                assert_eq!(round_div_signed(num, den), want, "{num} / {den}");
            }
        }
        assert_eq!(div_frac(1, 3, 8), 85);
        assert_eq!(div_frac(1, 0, 8), 0);
    }

    fn both_forms<const N: usize>(state: &mut u32) {
        for kind in 0..20 {
            let x = window::<N>(kind, state);
            let cubes: i64 = x.iter().map(|&v| i64::from(v).pow(3)).sum();
            let fourths: u128 = x.iter().map(|&v| i128::from(v).pow(4) as u128).sum();
            assert_eq!(sum_cubes::<N, true>(&x), cubes);
            assert_eq!(sum_cubes::<N, false>(&x), cubes);
            assert_eq!(sum_fourths::<N, true>(&x), fourths);
            assert_eq!(sum_fourths::<N, false>(&x), fourths);
            assert_eq!(
                QTimeStats::<N, 14>::forward_impl::<true>(&x),
                QTimeStats::<N, 14>::forward_impl::<false>(&x)
            );
        }
    }

    /// The sums a Cortex-M0+ computes from 32-bit products equal the wide
    /// ones and the definition, at full scale and the longest window too.
    #[test]
    fn narrow_and_wide_sums_agree() {
        let mut state = 11;
        both_forms::<2>(&mut state);
        both_forms::<3>(&mut state);
        both_forms::<255>(&mut state);
        both_forms::<256>(&mut state);
        both_forms::<16384>(&mut state);
    }

    /// Every sample value, beside itself, either rail and its complement: a
    /// pair of terms never overflows its 32 bits.
    #[test]
    fn narrow_sums_are_exact_for_every_sample() {
        for v in i16::MIN..=i16::MAX {
            for other in [v, i16::MIN, i16::MAX, !v] {
                let x = [v, other, v];
                assert_eq!(sum_cubes::<3, true>(&x), sum_cubes::<3, false>(&x));
                assert_eq!(sum_fourths::<3, true>(&x), sum_fourths::<3, false>(&x));
            }
        }
    }

    /// Against the definitions in `f64`.
    #[test]
    fn statistics_match_their_definitions() {
        let mut state = 5;
        for kind in [0, 1, 4] {
            let x = window::<200>(kind, &mut state);
            let n = 200.0;
            let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let m = |p: i32| {
                let mut sum = 0.0;
                for &v in &x {
                    let d = f64::from(v) - mean;
                    sum += (0..p).fold(1.0, |a, _| a * d);
                }
                sum / n
            };
            let got = QTimeStats::<200, 14>::forward(&x);
            let q = |v: i32| f64::from(v) / 16384.0;
            // q(stddev)^2 against m2, so no square root is needed (no_std).
            let sd = q(got.stddev);
            assert!((sd * sd - m(2)).abs() < 2e-4 * (1.0 + sd));
            assert!((q(got.mean) - mean).abs() < 1e-4);
            assert!((q(got.kurtosis) - (m(4) / (m(2) * m(2)) - 3.0)).abs() < 1e-4);
            assert!((q(got.skewness) - m(3) / (m(2) * sd)).abs() < 1e-3);
        }
    }

    /// Band tables and a summary range past the last bin read what exists.
    #[test]
    fn tables_past_the_bins_are_clipped() {
        let bands = |start: &'static [u16; 1], length: &'static [u16; 1], last_bin| {
            let layer: QBandEnergies<'_, 4, 2, 1> = QBandEnergies {
                window: &[32767; 4],
                twiddle_cos: &[32767, 0],
                twiddle_sin: &[0, -32768],
                band_start: start,
                band_length: length,
                first_bin: 1,
                last_bin,
                log_floor: -32768,
            };
            let mut out = [0];
            let mut ws = QMelWorkspace::<4, 3>::new();
            let summary = layer.forward(&[9000, 1, -3, 700], &mut out, &mut ws);
            (out, summary)
        };
        assert_eq!(bands(&[1], &[2], 2), bands(&[1], &[u16::MAX], u16::MAX));
        assert_eq!(bands(&[3], &[1], 2).0, [-32768]);
        // An empty summary range.
        let (_, summary) = bands(&[1], &[1], 0);
        assert_eq!(
            (summary.broadband, summary.peak_bin, summary.centroid),
            (-32768, 1, 0)
        );
    }
}
