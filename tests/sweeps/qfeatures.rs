// The sensor-feature sweep, shared by tests/qfeatures_sweep.rs (on the host,
// against tinymind (C++)'s output, with the calibration builders) and
// bench/src/sweeps.rs (on Cortex-M, against the same golden). The device runs
// every time-statistics line and the random-table band energies (twiddles
// read from the FFT golden); the built tables need libm, so it stops before
// them. no_std and allocation-free. The C++ is scripts/cpp/qfeatures_sweep.cpp.

use core::fmt::Write;

use tinymind::int8::{BandTable, QBandEnergies, QMelWorkspace, QTimeStats, bands_from_edges};

/// What the sweep needs from `int8::calibration` (std only).
pub trait Calibrate {
    /// `build_fft_twiddles::<N, HALF>()`.
    fn twiddles<const N: usize, const HALF: usize>(&mut self) -> ([i16; HALF], [i16; HALF]);
}

/// The draws, seeded as the C++'s.
pub struct Rng(u32);

impl Rng {
    pub fn new() -> Self {
        Rng(27)
    }
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn i16(&mut self) -> i16 {
        (self.next() >> 16) as u16 as i16
    }
    fn below(&mut self, n: u32) -> u16 {
        ((self.next() >> 16) % n) as u16
    }
}

/// FNV-1a over the values' little-endian bytes.
pub fn hash<const W: usize>(values: impl IntoIterator<Item = [u8; W]>) -> u32 {
    values.into_iter().flatten().fold(0x811C_9DC5, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    })
}

/// Up to `limit` values, comma-separated.
pub struct List<'a, T>(pub &'a [T], pub usize);

impl<T: core::fmt::Display> core::fmt::Display for List<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for (i, v) in self.0.iter().take(self.1).enumerate() {
            if i > 0 {
                f.write_str(",")?;
            }
            write!(f, "{v}")?;
        }
        Ok(())
    }
}

const SIGNALS: usize = 15;

fn make_signal<const N: usize>(s: usize, rng: &mut Rng, x: &mut [i16; N]) {
    for (n, v) in x.iter_mut().enumerate() {
        *v = match s {
            0 => 0,
            1 => i16::from(n == N / 2),
            2 => (rng.next() >> 30) as i16 - 2,
            3 => rng.i16(),
            4 => [i16::MIN, i16::MAX][(rng.next() >> 31) as usize],
            5 => {
                let p = if N >= 8 { N / 8 } else { 2 };
                ((n % p) * 6000 / p) as i16 - 3000
            }
            6 => [3, -3][(n / 4) % 2],
            7 => 1000,
            8 => i16::MIN,
            9 => [i16::MIN, i16::MAX][usize::from(n == N - 1)],
            10 => [i16::MAX, i16::MIN][usize::from(n == 0)],
            11 => [i16::MAX, i16::MIN][n % 2],
            12 => (rng.next() >> 22) as i16 - 31000,
            13 => ((n % 9) as i16 - 4) * 300,
            _ => {
                let r = (rng.next() >> 24) as i32;
                -((r * r) >> 2) as i16
            }
        };
    }
}

#[inline(never)]
fn time_stats<const N: usize, const FRAC: u32>(out: &mut impl Write, rng: &mut Rng) {
    let mut x = [0i16; N];
    for s in 0..SIGNALS {
        make_signal(s, rng, &mut x);
        let r = QTimeStats::<N, FRAC>::forward(&x);
        writeln!(
            out,
            "stats n={N} q={FRAC} signal={s} mean={} rms={} stddev={} peak={} p2p={} crest={} \
             skew={} kurt={} crossings={}",
            r.mean,
            r.rms,
            r.stddev,
            r.peak,
            r.peak_to_peak,
            r.crest,
            r.skewness,
            r.kurtosis,
            r.zero_crossings
        )
        .unwrap();
    }
}

#[inline(never)]
fn sparse_stats<const N: usize, const FRAC: u32>(out: &mut impl Write, rng: &mut Rng) {
    for s in 0..40 {
        let mut x = [0i16; N];
        for _ in 0..=s % 4 {
            let at = usize::from(rng.below(N as u32));
            x[at] = rng.i16();
        }
        let r = QTimeStats::<N, FRAC>::forward(&x);
        writeln!(
            out,
            "stats sparse={s} crest={} skew={} kurt={}",
            r.crest, r.skewness, r.kurtosis
        )
        .unwrap();
    }
}

pub fn run_frames<
    const N: usize,
    const HALF: usize,
    const BINS: usize,
    const BANDS: usize,
    const FRAC: u32,
>(
    out: &mut impl Write,
    rng: &mut Rng,
    name: &str,
    layer: &QBandEnergies<'_, N, HALF, BANDS, FRAC>,
) {
    let mut workspace = QMelWorkspace::<N, BINS>::new();
    let mut frame = [0i16; N];
    for s in 0..SIGNALS {
        make_signal(s, rng, &mut frame);
        let mut energy = [0i16; BANDS];
        let summary = layer.forward(&frame, &mut energy, &mut workspace);
        writeln!(
            out,
            "bands {name} signal={s} out={} hash={:08x} broadband={} peak={} centroid={}",
            List(&energy, 4),
            hash(energy.map(i16::to_le_bytes)),
            summary.broadband,
            summary.peak_bin,
            summary.centroid
        )
        .unwrap();
    }
}

#[inline(never)]
fn random_tables<
    const N: usize,
    const HALF: usize,
    const BINS: usize,
    const BANDS: usize,
    const FRAC: u32,
>(
    out: &mut impl Write,
    rng: &mut Rng,
    cal: &mut impl Calibrate,
    name: &str,
    empty_range: bool,
) {
    let (cos, sin) = cal.twiddles::<N, HALF>();
    let mut window: [i16; N] = core::array::from_fn(|_| rng.i16());
    window[0] = i16::MIN;
    let bins = BINS as u32;
    let (mut start, mut length) = ([0u16; BANDS], [0u16; BANDS]);
    for (s, l) in start.iter_mut().zip(&mut length) {
        *s = rng.below(bins);
        *l = rng.below(bins - u32::from(*s) + 1);
    }
    let mut first = rng.below(bins);
    let mut last = first + rng.below(bins - u32::from(first));
    if empty_range {
        (first, last) = (HALF as u16, 0);
    }
    writeln!(
        out,
        "tables {name} random start={:08x} length={:08x} first={first} last={last}",
        hash(start.map(u16::to_le_bytes)),
        hash(length.map(u16::to_le_bytes))
    )
    .unwrap();
    let layer: QBandEnergies<'_, N, HALF, BANDS, FRAC> = QBandEnergies {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &start,
        band_length: &length,
        first_bin: first,
        last_bin: last,
        log_floor: i16::MIN,
    };
    run_frames::<N, HALF, BINS, BANDS, FRAC>(out, rng, name, &layer);
}

/// The part of the report the device can reproduce: the golden's lines up to
/// the first built table.
pub fn run(out: &mut impl Write, rng: &mut Rng, cal: &mut impl Calibrate) {
    time_stats::<2, 0>(out, rng);
    time_stats::<2, 14>(out, rng);
    time_stats::<3, 8>(out, rng);
    time_stats::<7, 14>(out, rng);
    time_stats::<64, 8>(out, rng);
    time_stats::<255, 8>(out, rng);
    time_stats::<256, 8>(out, rng);
    time_stats::<1000, 11>(out, rng);
    time_stats::<16383, 0>(out, rng);
    time_stats::<16384, 14>(out, rng);
    sparse_stats::<16384, 14>(out, rng);

    random_tables::<16, 8, 9, 5, 8>(out, rng, cal, "rand16", false);
    random_tables::<16, 8, 9, 3, 0>(out, rng, cal, "rand16-empty", true);
    random_tables::<64, 32, 33, 7, 14>(out, rng, cal, "rand64", false);
}

/// The golden's last two lines: bands from edges that do not increase.
pub fn uneven_edges(out: &mut impl Write) {
    let BandTable { start, length }: BandTable<4> = bands_from_edges(&[1, 4, 4, 2, 65535]);
    writeln!(out, "start {}", List(&start, 4)).unwrap();
    writeln!(out, "length {}", List(&length, 4)).unwrap();
}
