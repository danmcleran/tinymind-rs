//! Tables of the FFTs, the mel filters and the frequency bands.

use super::error::{CalibrationError, check_finite, check_scale};
#[cfg(doc)]
use crate::int8::{QBandEnergies, QFft1D, QLogMelSpectrogram, QMfcc, bands_from_edges};

/// The twiddle tables of an FFT, from [`build_fft_twiddles`]. [`QFft1D`],
/// [`QRFft1D`](crate::int8::QRFft1D), [`QLogMelSpectrogram`] and [`QBandEnergies`] borrow
/// them as `twiddle_cos` and `twiddle_sin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FftTwiddles<const HALF: usize> {
    /// `cos(-2πk/N)` in Q1.15.
    pub cos: [i16; HALF],
    /// `sin(-2πk/N)` in Q1.15.
    pub sin: [i16; HALF],
}

/// The Q1.15 twiddle tables of a [`QFft1D`]`<N, HALF>`: `cos(-2πk/N)` and `sin(-2πk/N)` for
/// `k` in `0..N/2`, times 32768, rounded to nearest (ties away from zero) and clamped to
/// `i16`.
///
/// `1.0` (`k = 0`) clamps to 32767, the convention of TFLite and CMSIS-DSP;
/// `-1.0` (the sine at `k = N/4`) is exactly -32768. `cos` and `sin` come from
/// the system math library, as in the C++, so the tables match the C++ ones on
/// the same platform. The same checks on `N` and `HALF` as the layer's apply.
///
/// ```
/// use tinymind::int8::QFft1D;
/// use tinymind::int8::calibration::build_fft_twiddles;
///
/// let twiddles = build_fft_twiddles::<8, 4>();
/// assert_eq!(twiddles.cos, [32767, 23170, 0, -23170]);
/// assert_eq!(twiddles.sin, [0, -23170, -32768, -23170]);
/// let fft: QFft1D<'_, 8, 4> = QFft1D { twiddle_cos: &twiddles.cos, twiddle_sin: &twiddles.sin };
/// # let _ = fft;
/// ```
#[doc(alias = "buildQFFTTwiddles")]
pub fn build_fft_twiddles<const N: usize, const HALF: usize>() -> FftTwiddles<HALF> {
    const {
        assert!(N >= 2, "FFT length must be at least 2");
        assert!(N.is_power_of_two(), "FFT length must be a power of two");
        assert!(HALF == N / 2, "HALF must be N / 2");
    }
    // C `lround`, then the C++ clamp to the i16 range.
    let q15 = |x: f64| (x * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
    let mut cos = [0i16; HALF];
    let mut sin = [0i16; HALF];
    for (k, (c, s)) in cos.iter_mut().zip(sin.iter_mut()).enumerate() {
        // The C++ literal 6.283185307179586476925286766559 is TAU as an f64.
        let phase = -core::f64::consts::TAU * k as f64 / N as f64;
        *c = q15(phase.cos());
        *s = q15(phase.sin());
    }
    FftTwiddles { cos, sin }
}

/// The twiddle tables of a
/// [`microfrontend::QSignalRfft16`](crate::int8::microfrontend::QSignalRfft16), from
/// [`build_signal_rfft_twiddles`]. Each entry is a (real, imaginary) pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignalRfftTwiddles<const HALF: usize, const QUARTER: usize> {
    /// The complex FFT's twiddles.
    pub twiddles: [[i16; 2]; HALF],
    /// The real-split step's twiddles.
    pub super_twiddles: [[i16; 2]; QUARTER],
}

/// The two twiddle tables of
/// [`microfrontend::QSignalRfft16`](crate::int8::microfrontend::QSignalRfft16)
/// for an FFT of `2 * HALF` points (C++ `buildQSignalRfftTwiddles`,
/// kissfft's `kf_cexp` with `FIXED_POINT=16`): `HALF` values
/// `floor(0.5 + 32767 * cos / sin(-2 pi i / HALF))` for the complex FFT and
/// `QUARTER = HALF / 2` values at phase `-pi ((i + 1) / HALF + 0.5)` for the
/// real-split step, each a (real, imaginary) pair. `HALF` must be a power of
/// two, at least 2; a wrong `QUARTER` is a compile error.
///
/// ```
/// use tinymind::int8::calibration::build_signal_rfft_twiddles;
/// use tinymind::int8::microfrontend::QSignalRfft16;
///
/// let tables = build_signal_rfft_twiddles::<4, 2>();
/// assert_eq!(tables.twiddles, [[32767, 0], [0, -32767], [-32767, 0], [0, 32767]]);
/// let fft: QSignalRfft16<'_, 8, 4> = QSignalRfft16 {
///     twiddles: &tables.twiddles,
///     super_twiddles: &tables.super_twiddles,
/// };
/// let mut spectrum = [[0i16; 2]; 5];
/// fft.apply(&[1000, 0, 0, 0, 0, 0, 0, 0], &mut spectrum, &mut [[0; 2]; 4]);
/// // An impulse: a flat spectrum of 1000 / 8.
/// assert!(spectrum.iter().all(|&[re, im]| re == 125 && im == 0));
/// ```
pub fn build_signal_rfft_twiddles<const HALF: usize, const QUARTER: usize>()
-> SignalRfftTwiddles<HALF, QUARTER> {
    const {
        assert!(
            HALF >= 2 && HALF.is_power_of_two(),
            "HALF must be a power of two, at least 2"
        );
        assert!(QUARTER * 2 == HALF, "QUARTER must be HALF / 2");
    }
    // kissfft's pi, the same double as PI.
    let pi = core::f64::consts::PI;
    let cexp = |phase: f64| {
        [
            (0.5 + 32767.0 * phase.cos()).floor() as i16,
            (0.5 + 32767.0 * phase.sin()).floor() as i16,
        ]
    };
    let half = HALF as f64;
    SignalRfftTwiddles {
        twiddles: core::array::from_fn(|i| cexp(-2.0 * pi * i as f64 / half)),
        super_twiddles: core::array::from_fn(|i| cexp(-pi * ((i + 1) as f64 / half + 0.5))),
    }
}

/// Hann window of `N` values in Q1.15, 1.0 stored as 32767, for [`QLogMelSpectrogram`].
/// `periodic` (as `torch.hann_window`'s default) divides by `N`; symmetric by `N - 1`. A
/// window of one sample is 1.0 either way, as in torch.
///
/// ```
/// use tinymind::int8::calibration::build_hann_window;
///
/// assert_eq!(build_hann_window::<4>(true), [0, 16384, 32767, 16384]);
/// ```
#[doc(alias = "buildQHannWindow")]
pub fn build_hann_window<const N: usize>(periodic: bool) -> [i16; N] {
    if N == 1 {
        return [32767; N];
    }
    let denominator = if periodic { N } else { N.wrapping_sub(1) } as f64;
    core::array::from_fn(|i| {
        let w = 0.5 - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / denominator).cos();
        // C `lround`, then the C++ clamp at 32767.
        (w * 32768.0).round().min(32767.0) as i16
    })
}

/// A frequency in Hz on the HTK mel scale, the scale [`build_mel_filterbank`] spaces its
/// filters on.
#[doc(alias = "qmelHzToMel")]
pub fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// The frequency in Hz of an HTK mel value, the inverse of [`hz_to_mel`]. With
/// [`build_band_edges_from_hz`], mel-spaced band edges for a [`QBandEnergies`]:
///
/// ```
/// use tinymind::int8::calibration::{build_band_edges_from_hz, hz_to_mel, mel_to_hz};
///
/// // 8 bands of a 256-point FFT at 3.2 kHz, from 5 to 1,600 Hz.
/// let (low, high) = (hz_to_mel(5.0), hz_to_mel(1600.0));
/// let hz: [f64; 9] = std::array::from_fn(|j| mel_to_hz(low + (high - low) * j as f64 / 8.0));
/// let edges = build_band_edges_from_hz::<256, 9>(3200.0, &hz).unwrap();
/// assert_eq!(edges, [1, 10, 20, 32, 46, 63, 81, 103, 128]);
/// ```
#[doc(alias = "qmelMelToHz")]
pub fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// The float weight of FFT bin `bin` in mel band `band`: torchaudio's triangular filters on
/// the HTK mel scale, unnormalized (`melscale_fbanks` with `norm=None`, `mel_scale="htk"`).
/// Band `m` rises from mel point `m` to `m + 1` and falls to `m + 2`, the `bands + 2`
/// points evenly spaced in mel from `f_min` to `f_max`.
#[doc(alias = "qmelFilterWeight")]
pub fn mel_filter_weight(
    n_fft: usize,
    sample_rate: f64,
    bands: usize,
    f_min: f64,
    f_max: f64,
    band: usize,
    bin: usize,
) -> f64 {
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let step = (mel_max - mel_min) / (bands + 1) as f64;
    let lower = mel_to_hz(mel_min + step * band as f64);
    let center = mel_to_hz(mel_min + step * (band + 1) as f64);
    let upper = mel_to_hz(mel_min + step * (band + 2) as f64);
    let f = bin as f64 * sample_rate / n_fft as f64;
    let rising = (f - lower) / (center - lower);
    let falling = (upper - f) / (upper - center);
    let w = if rising < falling { rising } else { falling };
    if w > 0.0 { w } else { 0.0 }
}

/// The filter tables of a [`QLogMelSpectrogram`] with `BANDS` bands, from
/// [`build_mel_filterbank`]: borrow `band_start`, `band_length` and
/// [`weights`](Self::weights) into the layer.
#[derive(Clone, Debug)]
pub struct MelFilterbank<const BANDS: usize, const CAP: usize> {
    /// The first FFT bin of each band.
    pub band_start: [u16; BANDS],
    /// How many bins each band covers (0 for a band too narrow to reach a
    /// bin, which always reads the layer's `log_floor`).
    pub band_length: [u16; BANDS],
    /// The Q0.16 weights, band after band; only the first
    /// [`len`](Self::len) are used.
    pub weight_storage: [u16; CAP],
    /// How many entries of `weight_storage` the bands use.
    pub len: usize,
}

impl<const BANDS: usize, const CAP: usize> MelFilterbank<BANDS, CAP> {
    /// The weights the bands use, for [`QLogMelSpectrogram::weights`].
    pub fn weights(&self) -> &[u16] {
        self.weight_storage
            .get(..self.len)
            .unwrap_or(&self.weight_storage)
    }
}

/// Build a [`QLogMelSpectrogram`]'s filter tables for an `N`-point FFT at `sample_rate`:
/// `BANDS` triangular filters from `f_min` to `f_max` Hz ([`mel_filter_weight`]), each
/// covering the bins whose rounded Q0.16 weight is nonzero.
///
/// An error unless the sample rate is finite and above zero and `0 <= f_min < f_max`, or if
/// the weights need more than `CAP` entries (`2 * (N / 2 + 1)` always suffices: each bin
/// lies in at most two bands).
///
/// The starts and lengths are 16-bit, so an FFT of more than 65,535 bins
/// (`N / 2 + 1`) does not compile, as with [`QLogMelSpectrogram`] (the C++
/// returns 0).
///
/// ```
/// use tinymind::int8::calibration::build_mel_filterbank;
///
/// // 256-point frames at 16 kHz, 32 bands from 20 Hz to 8 kHz.
/// let fb = build_mel_filterbank::<256, 32, 258>(16000.0, 20.0, 8000.0).unwrap();
/// assert_eq!(fb.weights().len(), fb.band_length.iter().map(|&l| usize::from(l)).sum::<usize>());
/// ```
///
/// One bin more than the tables hold:
///
/// ```compile_fail,E0080
/// use tinymind::int8::calibration::build_mel_filterbank;
///
/// let fb = build_mel_filterbank::<131070, 1, 1>(16000.0, 0.0, 16000.0);
/// ```
#[doc(alias = "buildQMelFilterbank")]
pub fn build_mel_filterbank<const N: usize, const BANDS: usize, const CAP: usize>(
    sample_rate: f64,
    f_min: f64,
    f_max: f64,
) -> Result<MelFilterbank<BANDS, CAP>, CalibrationError> {
    const {
        assert!(
            N / 2 < 65535,
            "at most 65535 bins (N / 2 + 1): the band tables are 16-bit"
        )
    };
    check_scale("sample_rate", sample_rate)?;
    check_finite("f_min", &[f_min])?;
    check_finite("f_max", &[f_max])?;
    if f_min < 0.0 {
        return Err(CalibrationError::new("f_min", f_min, "0 or more"));
    }
    if f_min >= f_max {
        return Err(CalibrationError::new("f_min", f_min, "below f_max"));
    }
    let bins = N / 2 + 1;
    let weight = |m: usize, k: usize| {
        (mel_filter_weight(N, sample_rate, BANDS, f_min, f_max, m, k) * 65536.0).round() as i64
    };
    let mut fb = MelFilterbank {
        band_start: [0; BANDS],
        band_length: [0; BANDS],
        weight_storage: [0; CAP],
        len: 0,
    };
    for m in 0..BANDS {
        let mut first = bins;
        let mut last = 0;
        for k in 0..bins {
            if weight(m, k) > 0 {
                first = first.min(k);
                last = k;
            }
        }
        if first == bins {
            continue;
        }
        let length = last - first + 1;
        let Some(slots) = fb.weight_storage.get_mut(fb.len..fb.len + length) else {
            let must_be = "large enough for every weight";
            return Err(CalibrationError::new("CAP", CAP as f64, must_be));
        };
        for (slot, k) in slots.iter_mut().zip(first..=last) {
            *slot = weight(m, k).min(65535) as u16;
        }
        fb.band_start[m] = first as u16;
        fb.band_length[m] = length as u16;
        fb.len += length;
    }
    Ok(fb)
}

/// Orthonormal DCT-II matrix in Q1.15 for [`QMfcc`]: row `c` is
/// `cos(π / M * (m + 1/2) * c)` times `sqrt(1 / M)` for `c = 0` and `sqrt(2 / M)`
/// otherwise, `M = BANDS` (torchaudio's `create_dct` with `norm="ortho"`).
///
/// ```
/// use tinymind::int8::calibration::build_dct_matrix;
///
/// assert_eq!(build_dct_matrix::<2, 2>(), [[23170, 23170], [23170, -23170]]);
/// ```
#[doc(alias = "buildQDctMatrix")]
pub fn build_dct_matrix<const BANDS: usize, const COEFFS: usize>() -> [[i16; BANDS]; COEFFS] {
    let m = BANDS as f64;
    core::array::from_fn(|c| {
        let scale = (if c == 0 { 1.0 } else { 2.0 } / m).sqrt();
        core::array::from_fn(|b| {
            let v = scale * (core::f64::consts::PI / m * (b as f64 + 0.5) * c as f64).cos();
            (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
        })
    })
}

/// Bin edges for [`QBandEnergies`] bands whose edges are the frequencies `edges_hz`, for an
/// `N`-point FFT at `sample_rate`. A band from `f_lo` to `f_hi` covers the bins whose
/// frequency `k * sample_rate / N` lies in `[f_lo, f_hi)`, so an edge `e` becomes
/// `ceil(e * N / sample_rate)`, limited to `0..=N / 2 + 1`. Two equal edges make an empty
/// band. Pass the result to [`bands_from_edges`].
///
/// An error unless the sample rate is finite and above zero, for an edge that is a NaN, and
/// for one below the edge before it.
///
/// ```
/// use tinymind::int8::{BandTable, bands_from_edges};
/// use tinymind::int8::calibration::build_band_edges_from_hz;
///
/// // 256-point frames at 3,200 Hz: bins of 12.5 Hz.
/// let edges = build_band_edges_from_hz::<256, 3>(3200.0, &[10.0, 100.0, 1600.1]).unwrap();
/// assert_eq!(edges, [1, 8, 129]);
/// let bands: BandTable<2> = bands_from_edges(&edges);
/// assert_eq!(bands, BandTable { start: [1, 8], length: [7, 121] });
/// ```
#[doc(alias = "buildQBandEdgesFromHz")]
pub fn build_band_edges_from_hz<const N: usize, const EDGES: usize>(
    sample_rate: f64,
    edges_hz: &[f64; EDGES],
) -> Result<[u16; EDGES], CalibrationError> {
    check_scale("sample_rate", sample_rate)?;
    let refused = |hz, must_be| Err(CalibrationError::new("edges_hz", hz, must_be));
    if let Some(&hz) = edges_hz.iter().find(|hz| hz.is_nan()) {
        return refused(hz, "a number");
    }
    if let Some(pair) = edges_hz.windows(2).find(|pair| pair[1] < pair[0]) {
        return refused(pair[1], "at least the edge before it");
    }
    let limit = (N / 2 + 1) as f64;
    Ok(edges_hz.map(|hz| {
        let bin = (hz * N as f64 / sample_rate).ceil();
        let bin = if bin < 0.0 { 0.0 } else { bin };
        (if bin > limit { limit } else { bin }) as u16
    }))
}

/// `EDGES` bin edges (one more than there are bands) spaced geometrically from `first_bin`
/// to `end_bin`, one past the last bin, each band at least one bin wide, for
/// [`bands_from_edges`]. With `B = EDGES - 1` bands, edge `j` is
/// `round(first_bin * (end_bin / first_bin)^(j / B))`, pushed up past the edge before it
/// and then, from the top down, pulled below the edge after it.
///
/// An error if `first_bin` is 0 or there are fewer bins than bands (the C++ returns
/// `false`).
///
/// ```
/// use tinymind::int8::calibration::build_log_spaced_band_edges;
///
/// assert_eq!(build_log_spaced_band_edges(1, 129), Ok([1, 5, 26, 129]));
/// // Too few bins for three bands.
/// assert!(build_log_spaced_band_edges::<4>(1, 3).is_err());
/// ```
#[doc(alias = "buildQLogSpacedBandEdges")]
pub fn build_log_spaced_band_edges<const EDGES: usize>(
    first_bin: u16,
    end_bin: u16,
) -> Result<[u16; EDGES], CalibrationError> {
    const { assert!(EDGES >= 2, "at least one band") };
    let bands = EDGES - 1;
    if first_bin == 0 {
        return Err(CalibrationError::new("first_bin", 0.0, "above zero"));
    }
    if usize::from(end_bin.saturating_sub(first_bin)) < bands {
        let must_be = "at least one bin per band past first_bin";
        return Err(CalibrationError::new(
            "end_bin",
            f64::from(end_bin),
            must_be,
        ));
    }
    let low = f64::from(first_bin);
    let ratio = f64::from(end_bin) / low;
    // usize: pushed-up edges may pass end_bin before the second loop.
    let mut edges = [usize::from(first_bin); EDGES];
    for j in 1..bands {
        let edge = (low * ratio.powf(j as f64 / bands as f64) + 0.5).floor() as usize;
        edges[j] = edge.max(edges[j - 1] + 1);
    }
    edges[bands] = usize::from(end_bin);
    for j in (1..bands).rev() {
        edges[j] = edges[j].min(edges[j + 1] - 1);
    }
    Ok(edges.map(|e| e as u16))
}
