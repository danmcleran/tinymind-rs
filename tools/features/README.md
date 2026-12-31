# tools/features

A bit-exact Python mirror of `tinymind::int8::QTimeStats` and
`QBandEnergies`, for computing on the host the same features a device
computes, so that a model is trained on exactly the numbers it will see. A
port of tinymind (C++)'s `apps/features` with a Rust back end.

| Python | Rust |
|---|---|
| `time_stats(window, frac_bits=8)` | `QTimeStats::<N, FRAC_BITS>::forward` |
| `time_stats_batch(windows, frac_bits=8)` | the same, one row per window |
| `BandEnergies(n, band_start, band_length, first_bin, last_bin, window=None, log_floor=-32768, log_frac_bits=8)(frames)` | `QBandEnergies::<N, HALF, BANDS, LOG_FRAC_BITS>::forward` |
| `hann_window(n)` | `calibration::build_hann_window::<N>(true)` |
| `fft_twiddles(n)` | `calibration::build_fft_twiddles` |
| `bands_from_edges(edges)` | `bands_from_edges` |
| `band_edges_from_hz(n_fft, sample_rate, edges_hz)` | `calibration::build_band_edges_from_hz` |
| `log_spaced_band_edges(first_bin, end_bin, num_bands)` | `calibration::build_log_spaced_band_edges` (raises `ValueError` where that returns an error) |

`time_stats` returns a `TimeStats` named tuple (`mean`, `rms`, `stddev`,
`peak`, `peak_to_peak`, `crest`, `skewness`, `kurtosis`, `zero_crossings`, all
but the last in Q(`frac_bits`)); `time_stats_batch` returns the same as columns
of an int64 array. A `BandEnergies` called on a `(frames, n)` int16 array
returns the band log energies `(frames, bands)` and the broadband log energy,
peak bin and centroid, each `(frames,)`.

```python
import numpy as np
import tinymind_features as tf

edges = tf.log_spaced_band_edges(1, 128, 8)           # 8 bands over bins 1..127
start, length = tf.bands_from_edges(edges)
bands = tf.BandEnergies(256, start, length, first_bin=1, last_bin=127)

log_energy, broadband, peak_bin, centroid = bands(frames)   # frames: (count, 256) int16
stats = tf.time_stats_batch(frames)                          # (count, 9)

tf.write_tables_module("vibe_tables.rs", bands, prefix="VIBE")
```

`write_tables_module` writes the window, twiddle and band tables a
`BandEnergies` uses as Rust statics (`VIBE_WINDOW`, `VIBE_TWIDDLE_COS`,
`VIBE_TWIDDLE_SIN`, `VIBE_BAND_START`, `VIBE_BAND_LENGTH`) and the
`QBandEnergies` over them (`VIBE_BANDS`), so the device runs with the tables
the training features came from, with nothing to build at run time and no
`std`:

```rust
mod vibe_tables;
use tinymind::int8::{QMelWorkspace, QTimeStats};
use vibe_tables::VIBE_BANDS;

let mut workspace = QMelWorkspace::<256, 129>::new(); // the frame length, and half of it plus 1
let mut log_energy = [0i16; 8];
let summary = VIBE_BANDS.forward(&frame, &mut log_energy, &mut workspace);
let stats = QTimeStats::<256>::forward(&frame);
```

Everything from `import math` to the end of `BandEnergies` is
tinymind (C++)'s code, unchanged; `scripts/compare-with-cpp.sh` checks it.

## Tests

`python3 -I test_features.py -v` (numpy and cargo; run by
`scripts/compare-with-cpp.sh`), tinymind (C++)'s tests with the Rust layers in
place of the C++ header:

* `time_stats`, `BandEnergies` and every table builder against the Rust, bit
  for bit, over noise, tones, impulses, offsets, the int16 rails and constant
  windows, and Hann windows of 1 to 9 samples;
* the emitted module compiles without warnings, and its `QBandEnergies` gives
  the mirror's features;
* `time_stats` against the float definitions (`scipy.stats.skew` and
  `kurtosis` with their defaults), within the output's rounding.
