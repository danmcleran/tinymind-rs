---
title: Autoencoder from TensorFlow Lite
layout: default
parent: Run a trained model
nav_order: 30.06
---

# Autoencoder from TensorFlow Lite: what it cannot copy is an anomaly

The `tflite_autoencoder_digits_int8` example is a port of tinymind (C++)'s [autoencoder example](https://github.com/danmcleran/tinymind/tree/master/examples/tflite_autoencoder_digits_int8): anomaly detection with an int8 neural network. The network learns to copy normal images, here the handwritten digits 0 to 4, through a layer of eight values. It has never learned to copy anything else, so the distance between an image and its copy is an anomaly score. Training needs no example of an anomaly.

The model was trained offline in Keras, converted to an int8 TensorFlow Lite model by TFLiteConverter, and runs from a Rust module that the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model) generated from that `.tflite` file with `reconstruction=True` (`tools/import_tflite/example_autoencoder.py`). The [anomaly detection example]({{ site.baseurl }}/anomaly) is the other way round: its small fixed-point autoencoder is trained on the microcontroller itself.

## How it works

- The model is `Dense 48, ReLU` → `Dense 8, ReLU` → `Dense 48, ReLU` → `Dense 64, sigmoid` on 8 x 8 images. It has 6,912 bytes of weights and runs in one 112-byte arena.
- The module's `model_reconstruction_error(&input, &output)` ([`int8::QReconstructionError`]({{ site.baseurl }}/api/tinymind/int8/struct.QReconstructionError.html)) returns the root mean squared error between the image and its copy, in 1/256 of an output step, in integer arithmetic.
- The alarm threshold comes from 384 held-out normal training digits: [`QScoreHistogram`]({{ site.baseurl }}/api/tinymind/int8/uncertainty/struct.QScoreHistogram.html)`::conformal_threshold` picks it for a false alarm level of 5%, from a histogram a device can keep.
- The test images are the 1,797 UCI optical test digits, which other people wrote, and copies of the normal ones with three kinds of damage. A small random generator makes the damage, so it is the same in Rust, in C++ and in the training script.

| Set | Images | What it is |
|---|---:|---|
| normal digit | 901 | digits 0 to 4 |
| unseen digit | 896 | digits 5 to 9 |
| lost columns | 901 | a normal digit with two neighbouring columns reading 0 |
| inverted patch | 901 | a normal digit with a 3 x 3 patch inverted |
| pixel noise | 901 | a normal digit with every pixel moved by up to 6 of 16 |

Two simpler detectors are the baselines, fitted to the same 1,537 digits and run on the same int8 inputs: one Gaussian with a full covariance (`QGaussianAnomaly`) and one with a variance per pixel (`QDiagGaussianAnomaly`).

## Run it

```bash
cargo run --release --features std --example tflite_autoencoder_digits_int8 -- output
```

It writes the same files the C++ example writes, byte for byte, and exits with status 1 if any image's output differs from TensorFlow Lite for Microcontrollers' (TFLite Micro's). With `--golden` it prints the scores of the first 16 images of each set instead.

| File | Contents |
|---|---|
| `tflite_autoencoder_digits_int8.csv` | Per detector and set: the AUROC and the share of images flagged |
| `tflite_autoencoder_digits_int8_scores.csv` | The autoencoder's score of every test image |
| `tflite_autoencoder_digits_int8_images.csv` | Five images of each set with the model's copies |
| `tflite_autoencoder_digits_int8_stream.csv` | Scores, alarms and the alarm rate over a stream of 600 images whose middle third is unseen digits |

## Output

![Three images of each set beside the model's copies, the score distributions with the alarm threshold, the AUROC of the three detectors, and the alarm rate over a stream]({{ site.baseurl }}/assets/plots/tflite_autoencoder_digits_int8.png)

The outputs of all 4,500 images equal TFLite Micro's (TFLite Micro [built with double rounding]({{ site.baseurl }}/import#which-tflite-micro-build)). AUROC is the chance that an anomaly scores above a normal image:

| AUROC | unseen digit | lost columns | inverted patch | pixel noise |
|---|---:|---:|---:|---:|
| autoencoder, float (Keras) | 0.962 | 0.948 | 0.992 | 0.945 |
| **autoencoder, int8** | **0.962** | **0.948** | **0.992** | 0.946 |
| full Gaussian | 0.898 | 0.847 | 0.987 | **0.999** |
| diagonal Gaussian | 0.553 | 0.792 | 0.827 | 0.992 |

Share of images above each detector's own 5% threshold:

| Flagged | normal digit | unseen digit | lost columns | inverted patch | pixel noise |
|---|---:|---:|---:|---:|---:|
| autoencoder | 8.0% | 86.6% | 85.5% | 98.8% | 79.2% |
| full Gaussian | 4.3% | 33.8% | 24.2% | 91.6% | 100.0% |
| diagonal Gaussian | 3.6% | 7.4% | 8.0% | 43.7% | 95.4% |

- **The autoencoder is not always the better detector.** It is better when the structure of an image is wrong: an unseen digit, or lost columns. The Gaussians are better at noise, which moves many pixels that are always 0 in normal digits. If noise is the fault you expect, use the cheaper detector.
- **The autoencoder flags 8.0% of the normal test digits, above the 5% level.** The threshold holds when later images are like the held-out ones. Here they are not: the held-out digits share their writers with the training digits, and the test digits do not. Hold out whole writers (or machines, or sites), not random samples, when the device will meet new ones.

On the boards the model takes 37,842 cycles on the Cortex-M4F (0.38 ms at 100 MHz), 92,505 on the Cortex-M0+ (2.9 ms at 32 MHz) and 15,705 on the Cortex-M7 (39 µs at 400 MHz), and scoring its copy 1,015, 2,244 and 530 more, with the same hashes as tinymind (C++)'s build; see [On-board results]({{ site.baseurl }}/benchmarks#autoencoder-and-its-reconstruction-error).

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/tflite_autoencoder_digits_int8.rs)
