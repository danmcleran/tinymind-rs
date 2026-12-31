---
title: Vibration anomaly detection
layout: default
parent: Watch a sensor, adapt on the device
nav_order: 20.02
---

# Vibration anomaly detection example

The `vibration_anomaly` example is a port of tinymind (C++)'s [vibration anomaly example](https://danmcleran.github.io/tinymind/examples/vibration_anomaly.html): a sensor-node pipeline that learns what normal vibration looks like on the device, frame by frame with no buffered data, and then flags faults it has never seen.

## How it works

- A synthetic machine (3,200 samples per second, int16) runs at a speed that wanders between 28 and 32 Hz and a load that moves its level by +-6 dB.
- Each 256-sample frame (hop 128) becomes 32 log-mel bands ([`QLogMelSpectrogram`]({{ site.baseurl }}/logmel)). The frame's mean band is subtracted, which keeps the spectrum's shape and drops its level, and the bands become int8 features at 1/8 nat per step.
- **Learn** (120 s of normal running): an `int8::QKMeansAnomalyTrainer` with 8 clusters learns its centroids one frame at a time, by online k-means, and measures how much each feature varies within its cluster, which sets a weight per feature.
- **Calibrate** (60 s): the trainer freezes the centroids and measures each cluster's radius.
- **Threshold** (60 s): the largest score seen on normal running, times 1.25, becomes the alarm threshold.
- **Test**: normal running, then three faults whose severity grows from nothing to full over 60 s each, with normal running between them.

The faults:

- **outer-race bearing defect**: impacts that ring a 900 Hz resonance;
- **imbalance**: the shaft-speed component grows to three times its normal size;
- **mechanical looseness**: half-order and high-order harmonics.

Three other detectors learn from the same frames, for comparison:

| Detector | Where it learns |
|---|---|
| The same k-means with feature weighting off, a plain Euclidean distance | on the device |
| Diagonal Gaussian: `int8::QDiagGaussianAnomaly` (`calibration::build_diag_gaussian_anomaly`) | on the host |
| Full-covariance Gaussian: `int8::QGaussianAnomaly` (`calibration::build_gaussian_anomaly`) | on the host |

Each Gaussian has one component. The features sum to about zero, since the frame's mean band is subtracted, so the covariance is nearly singular; a regularization of 0.01 LSB² on every variance keeps it invertible. All four detectors are thresholded the same way, and every score is integer arithmetic.

## Run it

```bash
cargo run --release --features std --example vibration_anomaly -- output
cargo run --release --features std --example vibration_anomaly -- output 13   # another machine
```

The second argument is the machine's seed (default 11, as the C++ example's, which takes it as its only argument). For each seed it writes the same files the C++ example writes, byte for byte, and the same report. One line of the report differs by design: the trainer takes 1,248 bytes of RAM here and 1,264 in the C++, where the field order needs more padding.

| File | Contents |
|---|---|
| `vibration_anomaly.csv` | Every test frame's four scores and thresholds |
| `vibration_anomaly_summary.csv` | Per detector and condition: frames, AUC, alarm rate and the severity at the first sustained alarm |

## Output

![Anomaly score over threshold through the test run, alarm rates per fault, and the severity at the first sustained alarm]({{ site.baseurl }}/assets/plots/vibration_anomaly.png)

All four detectors learned from 2,998 frames. False alarms are over 3,000 normal frames. Each fault's columns give the share of its frames in alarm, the AUC, and the severity from which the alarm holds:

| Detector | False alarms | Bearing defect | Imbalance | Looseness |
|---|---:|---|---|---|
| Weighted k-means | 0.17% | 92.9%, AUC 0.985, from 8% | 69.0%, AUC 0.943, from 36% | 84.5%, AUC 0.961, from 16% |
| Euclidean k-means | 0.07% | 91.9%, AUC 0.985, from 10% | never, AUC 0.761 | 82.3%, AUC 0.958, from 21% |
| Diagonal Gaussian | 0.13% | 92.7%, AUC 0.984, from 8% | 69.1%, AUC 0.946, from 36% | 85.5%, AUC 0.964, from 16% |
| Full-covariance Gaussian | 0.10% | 91.5%, AUC 0.984, from 10% | 83.9%, AUC 0.965, from 17% | 80.3%, AUC 0.957, from 22% |

- **Weights matter for imbalance.** That fault changes a few low-frequency bands, and an unweighted distance over 32 features loses the change among bands that vary a lot in normal running. With the weights, a band that is normally steady counts for more when it moves.
- **Covariance helps more.** Imbalance moves bands apart that normally move together. Only the full covariance sees that, at a small cost on looseness.

The on-device state is the 1,248-byte trainer and the 1,028-byte log-mel workspace.

The [vibration fault example]({{ site.baseurl }}/vibration-faults) goes one step further: it tells which of the three faults a machine has, on machines it was not trained on.

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/vibration_anomaly.rs)
