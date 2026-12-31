---
title: Vibration fault classification
layout: default
parent: Watch a sensor, adapt on the device
nav_order: 20.03
---

# Vibration fault classification example

The `vibration_faults` example is a port of tinymind (C++)'s [vibration fault example](https://github.com/danmcleran/tinymind/tree/master/examples/vibration_faults). The [vibration anomaly example]({{ site.baseurl }}/vibration) tells whether a machine has changed; this one tells which fault it has, on machines the classifier was not trained on, and compares the integer sensor features `int8::QBandEnergies` and `int8::QTimeStats` with log-mel front ends. Everything a device would run is integer arithmetic.

## How it works

- The synthetic machine of the anomaly example (3,200 samples per second, int16) runs normally or with one of three faults: an outer-race bearing defect, imbalance, or mechanical looseness. Here each machine draws its own running speed (20 to 40 Hz), harmonic mix, bearing geometry, structural resonance (600 to 1,200 Hz), noise floor and load.
- A **fleet** is four machines to train on and four others to test on. A training run has normal running and each fault from 20% to full severity; in a test run each fault grows from nothing to full severity over 60 s, with normal running between them.
- Each 256-sample frame (hop 128) is classified from one of five feature sets:

| Set | Front end | Features |
|---|---|---|
| `logmel32` | `QLogMelSpectrogram`, 32 bands from 5 to 1,600 Hz | 32 bands less their mean, as in the anomaly example |
| `logmel8` | the same with 8 bands | 8 bands less their mean |
| `bands` | `QBandEnergies`, 8 rectangular bands with mel-spaced edges | 8 band energies less the broadband energy, and the spectral centroid |
| `stats` | `QTimeStats` | crest factor, skewness, excess kurtosis, zero crossings |
| `bands+stats` | both | 13 |

- Each set is used **as computed** and **less the machine's baseline**: the mean of each feature over 30 s of normal running at commissioning, which a device keeps as a running sum. Those 30 s are not scored.
- The classifier is the same for every set: an affine map to int8, fitted to the training frames, then one full-covariance Gaussian per condition (`int8::QGaussianAnomaly`, fitted on the host by `calibration::build_gaussian_anomaly`). A frame goes to the condition with the lowest score, a quadratic discriminant in integer arithmetic.

## Run it

```bash
cargo run --release --features std --example vibration_faults -- output       # five fleets, about 15 s
cargo run --release --features std --example vibration_faults -- output 11    # one fleet
```

The second argument is a fleet's seed (training machines from the seed on, test machines from the seed plus 100); without it the example runs the C++ example's five fleets (11, 211, 411, 611 and 811). tinymind (C++) chose the band counts on five other fleets. It writes the same files the C++ example writes, byte for byte, and the same report:

| File | Contents |
|---|---|
| `vibration_faults.csv` | The first fleet's test frames: the true condition, the severity, and every classifier's prediction |
| `vibration_faults_summary.csv` | Recall per fleet, feature set, condition and severity, with the mean and the worst fleet |
| `vibration_faults_confusion.csv` | The confusion matrices, over normal running and faults at half severity or more |

## Output

![Each feature set's predictions over one test machine's run, recall by fault severity, and balanced accuracy with and without the machine's baseline]({{ site.baseurl }}/assets/plots/vibration_faults.png)

Balanced accuracy is the mean recall over normal running and the three faults at 25% of full severity or more, here over the five fleets, with the worst fleet in brackets:

| Features | As computed | Less the machine's baseline |
|---|---:|---:|
| `logmel32` | 74.0% (65.4%) | 86.9% (75.5%) |
| `logmel8` | 89.7% (86.2%) | 99.1% (96.7%) |
| `bands` | 92.7% (86.2%) | **99.7% (99.2%)** |
| `stats` | 71.7% (67.0%) | 70.3% (52.4%) |
| `bands+stats` | 90.5% (83.9%) | 97.7% (94.6%) |

- **Fewer bands carry over better.** With 32 bands the classifier learns the training machines' own spectra; 8 bands, of either kind, leave less to overfit.
- **The baseline helps every spectral set.** Each gains 7 to 13 points from subtracting what the machine looked like at commissioning.
- **The time statistics see the bearing defect only.** Its impacts raise the kurtosis and the crest factor (94% to 100% recall above 25% severity), but imbalance and looseness change them little, and adding the statistics to the bands lowers the accuracy.
- **Faults below a quarter of full severity are often missed** by every set: 32% to 50% of those frames are classified correctly with the baseline.

On a Cortex-M0+ at 32 MHz the 8 rectangular bands and their classifier take 87,000 cycles per frame, 2.7 ms of the 40 ms between frames; the figures for three boards are on the [benchmarks page]({{ site.baseurl }}/benchmarks#sensor-features-and-fault-classifiers). To train a model of your own on these features, [`tools/features`](https://github.com/danmcleran/tinymind-rs/tree/master/tools/features) computes them in Python, bit for bit.

The machines are synthetic, so the accuracies compare feature sets with each other; they are not a prediction for a real machine.

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/vibration_faults.rs)
