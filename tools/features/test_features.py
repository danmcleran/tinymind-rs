"""
Copyright (c) 2026 Dan McLeran

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Tests for tinymind_features: the Python mirror against
`tinymind::int8::QTimeStats`, `QBandEnergies` and their table builders, bit
for bit. A port of tinymind (C++)'s apps/features/test_features.py, the same
inputs with the Rust layers (built by cargo) in place of the C++ header. Run
with `python3 -I test_features.py -v` (numpy and cargo)."""

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tinymind_features as tf  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))

# (samples, fractional bits, windows) and (frame, bands, fractional bits,
# first bin, last bin, edges): the C++ test's instantiations.
TIME_CONFIGS = [(2, 8, 70), (5, 0, 140), (64, 14, 210), (200, 8, 280), (256, 8, 280), (4096, 10, 35),
                (16384, 14, 14)]
BAND_CONFIGS = [(256, 16, 8, 1, 127, tf.log_spaced_band_edges(1, 128, 16)),
                (64, 4, 10, 0, 32, [0, 3, 9, 20, 33]),
                (1024, 8, 6, 2, 500, tf.log_spaced_band_edges(2, 501, 8)),
                (4, 1, 8, 0, 2, [0, 3])]
TABLE_CONFIGS = [(256, 16, 1, 128), (1024, 24, 2, 400), (64, 3, 1, 33)]
HZ_EDGES = [0.0, 12.5, 30.0, 333.3, 1000.0, 1e6]

# One binary; the first argument picks the instantiation. `time N F` and
# `band N F` read the C++ drivers' input, `tables N` takes none, `module`
# runs the emitted module's layer.
DRIVER = r"""
// A warning in the emitted module fails the build.
#![deny(warnings)]

use std::io::Read;
use tinymind::int8::calibration::*;
use tinymind::int8::{BandTable, QBandEnergies, QMelWorkspace, QTimeStats, bands_from_edges};

#[path = "tables.rs"]
mod tables;

struct Input(std::vec::IntoIter<i64>);

impl Input {
    fn next(&mut self) -> i64 {
        self.0.next().unwrap()
    }
    fn samples<const N: usize>(&mut self) -> Box<[i16; N]> {
        let v: Vec<i16> = (0..N).map(|_| i16::try_from(self.next()).unwrap()).collect();
        v.into_boxed_slice().try_into().unwrap()
    }
}

fn line(values: impl IntoIterator<Item = i64>) {
    let words: Vec<String> = values.into_iter().map(|v| v.to_string()).collect();
    println!("{}", words.join(" "));
}

fn time<const N: usize, const F: u32>(input: &mut Input) {
    for _ in 0..input.next() {
        let r = QTimeStats::<N, F>::forward(&input.samples::<N>());
        let levels = [r.mean, r.rms, r.stddev, r.peak, r.peak_to_peak, r.crest, r.skewness, r.kurtosis];
        line(levels.map(i64::from).into_iter().chain([i64::from(r.zero_crossings)]));
    }
}

fn frames<const N: usize, const H: usize, const B: usize, const F: u32, const BINS: usize>(
    count: i64,
    input: &mut Input,
    layer: &QBandEnergies<'_, N, H, B, F>,
) {
    let mut ws = QMelWorkspace::<N, BINS>::new();
    for _ in 0..count {
        let mut out = [0i16; B];
        let s = layer.forward(&input.samples::<N>(), &mut out, &mut ws);
        let summary = [i64::from(s.broadband), i64::from(s.peak_bin), i64::from(s.centroid)];
        line(out.map(i64::from).into_iter().chain(summary));
    }
}

fn band<const N: usize, const H: usize, const B: usize, const E: usize, const F: u32, const BINS: usize>(
    input: &mut Input,
) {
    let (count, first, last, floor) = (input.next(), input.next(), input.next(), input.next());
    let edges: [u16; E] = core::array::from_fn(|_| input.next() as u16);
    let BandTable { start, length }: BandTable<B> = bands_from_edges(&edges);
    let window = build_hann_window::<N>(true);
    let FftTwiddles { cos, sin } = build_fft_twiddles::<N, H>();
    let layer: QBandEnergies<'_, N, H, B, F> = QBandEnergies {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &start,
        band_length: &length,
        first_bin: first as u16,
        last_bin: last as u16,
        log_floor: floor as i16,
    };
    frames::<N, H, B, F, BINS>(count, input, &layer);
}

fn print_tables<const N: usize, const H: usize, const E: usize>(first: u16, end: u16) {
    line(build_hann_window::<N>(true).map(i64::from));
    let FftTwiddles { cos, sin } = build_fft_twiddles::<N, H>();
    line(cos.iter().zip(&sin).flat_map(|(&c, &s)| [i64::from(c), i64::from(s)]));
    line(build_log_spaced_band_edges::<E>(first, end).unwrap().map(i64::from));
    let hz = [0.0, 12.5, 30.0, 333.3, 1000.0, 1e6];
    line(build_band_edges_from_hz::<N, 6>(3200.0, &hz).unwrap().map(i64::from));
}

fn main() {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    let values: Vec<i64> = text.split_whitespace().map(|v| v.parse().unwrap()).collect();
    let mut input = Input(values.into_iter());
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.join(" ").as_str() {
        "time 2 8" => time::<2, 8>(&mut input),
        "time 5 0" => time::<5, 0>(&mut input),
        "time 64 14" => time::<64, 14>(&mut input),
        "time 200 8" => time::<200, 8>(&mut input),
        "time 256 8" => time::<256, 8>(&mut input),
        "time 4096 10" => time::<4096, 10>(&mut input),
        "time 16384 14" => time::<16384, 14>(&mut input),
        "band 256 8" => band::<256, 128, 16, 17, 8, 129>(&mut input),
        "band 64 10" => band::<64, 32, 4, 5, 10, 33>(&mut input),
        "band 1024 6" => band::<1024, 512, 8, 9, 6, 513>(&mut input),
        "band 4 8" => band::<4, 2, 1, 2, 8, 3>(&mut input),
        "tables 256" => print_tables::<256, 128, 17>(1, 128),
        "tables 1024" => print_tables::<1024, 512, 25>(2, 400),
        "tables 64" => print_tables::<64, 32, 4>(1, 33),
        "hann" => {
            macro_rules! windows {
                ($($n:literal)*) => {$(
                    line(build_hann_window::<$n>(false).map(i64::from));
                    line(build_hann_window::<$n>(true).map(i64::from));
                )*};
            }
            windows!(1 2 3 4 5 6 7 8 9);
        }
        "module" => {
            let count = input.next();
            frames::<128, 64, 6, 9, 65>(count, &mut input, &tables::VIBE_BANDS);
        }
        other => panic!("no such driver: {other}"),
    }
}
"""


def module_bands() -> tf.BandEnergies:
    """The layer the emitted-module test writes and runs."""
    start, length = tf.bands_from_edges(tf.log_spaced_band_edges(1, 64, 6))
    return tf.BandEnergies(128, start, length, 1, 63, log_floor=-4000, log_frac_bits=9)


def run(exe: str, args: str, text: str) -> list[list[int]]:
    out = subprocess.run([exe, *args.split()], input=text, capture_output=True, text=True, check=True).stdout
    return [[int(v) for v in line.split()] for line in out.strip().splitlines()]


def random_windows(rng: np.random.Generator, count: int, n: int) -> np.ndarray:
    """Noise, tones, impulses and offsets at levels from full scale down to
    a few LSB, plus the int16 rails and constant windows."""
    rows = []
    for i in range(count):
        kind = i % 7
        level = 32767.0 * 10.0 ** (-rng.uniform(0.0, 4.0))
        offset = rng.uniform(-1.0, 1.0) * (32767.0 - level)
        t = np.arange(n)
        if kind == 0:
            s = rng.standard_normal(n)
        elif kind == 1:
            s = np.sin(2 * np.pi * rng.uniform(0.5, n / 3) * t / n + rng.uniform(0, 6.3))
        elif kind == 2:
            s = 0.1 * rng.standard_normal(n) + (rng.random(n) < 0.02) * 3 * rng.standard_normal(n)
        elif kind == 3:
            s = rng.random(n) - 0.5
        elif kind == 4:
            rows.append(np.where(t % 2 == 0, -32768, 32767))
            continue
        elif kind == 5:
            rows.append(np.full(n, int(rng.integers(-32768, 32768))))
            continue
        else:
            s = np.abs(rng.standard_normal(n)) ** 3
        s = s / max(np.max(np.abs(s)), 1e-12)
        rows.append(np.clip(np.round(offset + s * level), -32768, 32767))
    return np.array(rows, dtype=np.int64)


def frames_text(frames: np.ndarray) -> str:
    return "\n".join(" ".join(str(int(v)) for v in row) for row in frames)


class MirrorTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="tinymind-features-")
        os.makedirs(os.path.join(cls.tmp, "src"))
        with open(os.path.join(cls.tmp, "Cargo.toml"), "w", encoding="utf-8") as f:
            f.write('[package]\nname = "verify_features"\nversion = "0.0.0"\nedition = "2024"\n\n'
                    '[dependencies]\ntinymind = { path = "%s", features = ["std"] }\n\n[workspace]\n'
                    % ROOT.replace("\\", "\\\\").replace('"', '\\"'))
        with open(os.path.join(cls.tmp, "src", "main.rs"), "w", encoding="utf-8") as f:
            f.write(DRIVER)
        tf.write_tables_module(os.path.join(cls.tmp, "src", "tables.rs"), module_bands(), prefix="VIBE")
        target = os.path.join(ROOT, "target", "features-tool-test")
        env = dict(os.environ, CARGO_TARGET_DIR=target)
        subprocess.run(["cargo", "build", "--release", "--quiet", "--offline"], cwd=cls.tmp, env=env, check=True)
        cls.exe = os.path.join(target, "release", "verify_features")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_time_stats_bit_exact(self):
        rng = np.random.default_rng(1)
        for n, frac, count in TIME_CONFIGS:
            with self.subTest(n=n, frac=frac):
                windows = random_windows(rng, count, n)
                got = run(self.exe, f"time {n} {frac}", f"{count}\n" + frames_text(windows))
                self.assertEqual(got, tf.time_stats_batch(windows, frac).tolist())

    def check_bands(self, args, header, be, frames):
        got = run(self.exe, args, header + "\n" + frames_text(frames))
        log_energy, broadband, peak_bin, centroid = be(frames)
        self.assertEqual(got, np.column_stack([log_energy, broadband, peak_bin, centroid]).tolist())

    def test_band_energies_bit_exact(self):
        rng = np.random.default_rng(2)
        for n, bands, frac, first, last, edges in BAND_CONFIGS:
            with self.subTest(n=n, bands=bands, frac=frac):
                frames = random_windows(rng, 140, n)
                frames[0] = 0
                start, length = tf.bands_from_edges(edges)
                self.assertEqual(len(start), bands)
                be = tf.BandEnergies(n, start, length, first, last, log_floor=-3000, log_frac_bits=frac)
                header = f"{len(frames)} {first} {last} -3000\n" + " ".join(str(int(e)) for e in edges)
                self.check_bands(f"band {n} {frac}", header, be, frames)

    def test_tables_bit_exact(self):
        for n, bands, first, end in TABLE_CONFIGS:
            with self.subTest(n=n, bands=bands):
                window, twiddles, edges, hz_edges = run(self.exe, f"tables {n}", "")
                self.assertEqual(window, tf.hann_window(n).tolist())
                c, s = tf.fft_twiddles(n)
                self.assertEqual(twiddles, np.column_stack([c, s]).ravel().tolist())
                self.assertEqual(edges, tf.log_spaced_band_edges(first, end, bands).tolist())
                self.assertEqual(hz_edges, tf.band_edges_from_hz(n, 3200.0, HZ_EDGES).tolist())

    def test_short_hann_windows_bit_exact(self):
        want = [tf.hann_window(n, periodic).tolist() for n in range(1, 10) for periodic in (False, True)]
        self.assertEqual(run(self.exe, "hann", ""), want)
        self.assertEqual(want[:2], [[32767], [32767]])  # as torch.hann_window(1)

    def test_emitted_module_gives_the_mirrors_features(self):
        frames = random_windows(np.random.default_rng(4), 70, 128)
        self.check_bands("module", f"{len(frames)}", module_bands(), frames)

    def test_emit_rust_refuses_what_would_not_compile(self):
        be = module_bands()
        with self.assertRaises(ValueError):
            tf.emit_rust(be, prefix="2 bad")
        be.log_floor = -40000
        with self.assertRaises(ValueError):
            tf.emit_rust(be)
        start, length = tf.bands_from_edges([1, 5])
        with self.assertRaises(ValueError):
            tf.emit_rust(tf.BandEnergies(16, start, length, 1, 4, window=[0] * 15))

    def test_unusable_band_edges_are_refused(self):
        for rate in (0.0, -3200.0, math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, "sample rate"):
                tf.band_edges_from_hz(64, rate, [0.0, 100.0])
        for hz in ([100.0, 99.0], [math.nan, 100.0], [0.0, math.nan]):
            with self.assertRaisesRegex(ValueError, "band edge"):
                tf.band_edges_from_hz(64, 3200.0, hz)
        self.assertEqual(tf.band_edges_from_hz(64, 6400.0, [-math.inf, -1.0, 100.0, 100.0, math.inf]).tolist(),
                         [0, 0, 1, 1, 33])
        self.assertEqual(tf.band_edges_from_hz(262144, 1.0, [100.0]).tolist(), [65535])

    def test_impossible_band_tables_are_refused(self):
        for first, end, bands in ((1, 33, 0), (0, 33, 4), (3, 5, 4), (5, 3, 1), (1, 65536, 4)):
            with self.assertRaises(ValueError):
                tf.log_spaced_band_edges(first, end, bands)
        self.assertEqual(tf.log_spaced_band_edges(3, 7, 4).tolist(), [3, 4, 5, 6, 7])

    def test_time_stats_match_scipy_definitions(self):
        # The fields' float definitions (scipy.stats.skew and kurtosis with
        # their defaults), within the output's rounding.
        rng = np.random.default_rng(3)
        for window in random_windows(rng, 70, 300):
            with self.subTest():
                if window.min() == window.max():
                    continue
                r = tf.time_stats(window, 10)
                x = window.astype(np.float64)
                d = x - x.mean()
                m2 = np.mean(d ** 2)
                expect = {
                    "mean": x.mean(), "rms": np.sqrt(np.mean(x ** 2)), "stddev": np.sqrt(m2),
                    "peak": np.max(np.abs(d)), "peak_to_peak": x.max() - x.min(),
                    "crest": np.max(np.abs(d)) / np.sqrt(m2),
                    "skewness": np.mean(d ** 3) / m2 ** 1.5, "kurtosis": np.mean(d ** 4) / m2 ** 2 - 3.0,
                }
                for field, value in expect.items():
                    self.assertLessEqual(abs(getattr(r, field) / 1024.0 - value), 0.51 / 1024 + 1e-6 * abs(value),
                                         field)


if __name__ == "__main__":
    unittest.main()
