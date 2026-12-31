---
title: Watch a sensor, adapt on the device
layout: default
nav_order: 20
has_children: true
has_toc: false
---

# Watch a sensor, adapt on the device

These examples learn what is normal, or adjust a trained model, on the device that has the sensor.

| Example | What it does | Needs |
|---|---|---|
| [`anomaly`]({{ site.baseurl }}/anomaly) | An autoencoder, trained on the device, flags vibration faults |  |
| [`vibration_anomaly`]({{ site.baseurl }}/vibration) | Learn normal vibration on the device, then flag three growing faults | `std` |
| [`vibration_faults`]({{ site.baseurl }}/vibration-faults) | Tell which fault it is, on machines the classifier has not seen | `std` |
| [`logmel_vibration`]({{ site.baseurl }}/logmel) | Fixed-point log-mel bands and MFCCs against the float ones | `std` |
| [`gas_sensor_drift`]({{ site.baseurl }}/fine-tuning) | Gas sensors drift; seven ways to adapt from 1 to 20 samples per class |  |
| [`int8_on_device_training`]({{ site.baseurl }}/int8-on-device-training) | Adapt an int8 digit classifier to a new sensor, six ways (about two minutes) | 1.88 |

In the last column, `std` means that the example needs `--features std`, and 1.88 that it needs Rust 1.88 or later.

## Run them

From a clone of the [repository](https://github.com/danmcleran/tinymind-rs), because some of the data files are not in the published crate. Most examples write CSV files into the directory you name:

```bash
cargo run --release --example anomaly -- output              # autoencoder trained on the device flags faults
cargo run --release --features std --example vibration_anomaly -- output  # learn normal vibration on the device, then flag faults
cargo run --release --features std --example vibration_faults -- output   # tell which fault, on machines the classifier was not trained on
cargo run --release --features std --example logmel_vibration -- output   # fixed-point log-mel and MFCCs of a vibration recording vs float
cargo run --release --example gas_sensor_drift -- output     # sensor drift, then on-device fine-tuning from a few samples
cargo run --release --example int8_on_device_training -- output # the int8 digit classifier adapted on the device to a new sensor, six ways (minutes)
```
