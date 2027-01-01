---
title: Heartbeats from TensorFlow Lite
layout: default
parent: Run a trained model
nav_order: 30.065
---

# Heartbeats from TensorFlow Lite: three classes from an ECG

The `tflite_ecg_int8` example is a port of tinymind (C++)'s [heartbeat example](https://github.com/danmcleran/tinymind/tree/master/examples/tflite_ecg_int8). A network with 720 bytes of weights looks at every heartbeat of an ECG and sorts it into one of three classes:

| Class | What it is |
|---|---|
| N | normal, and also bundle branch block |
| S | early, started above the ventricles |
| V | started in the ventricles, and also a mix of such a beat and a normal one |

**It finds V beats in people it has not seen. It does not find S beats in them, so its S output should not be used.** This is an example of running a small model on a microcontroller. It is not a medical device.

The network was trained offline in Keras, converted to an int8 TensorFlow Lite model by TFLiteConverter, and runs from a Rust module that the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model) generated from that `.tflite` file (`tools/import_tflite/example_ecg.py`).

## What the network sees

The signal is filtered and reduced to 120 samples per second. Every heartbeat becomes 165 int8 values, which use only this beat and earlier ones:

- **80 samples, a third of a second before and after the beat, twice:** how much the beat differs from the person's usual one, and the beat itself. The usual beat is a running average of the beats before this one.
- **Five values about timing:** how the last intervals between beats compare with their averages, and how irregular they were.

The model slices the two kinds apart. The samples go through a convolution and three pairs of a depthwise and a 1 x 1 convolution, all with 8 channels, then a last depthwise layer. The timing goes through two small dense layers. A last dense layer joins them.

The network needs 480 bytes of activation memory beside the 165 bytes of its input.

## Run it

```bash
cargo run --release --example tflite_ecg_int8 -- output
```

It runs the model on 60 heartbeats, 20 of each class, and exits with status 1 if any output differs from that of TensorFlow Lite for Microcontrollers (TFLite Micro). It writes the same files the C++ example writes, byte for byte. With `--golden` it prints the int8 outputs instead.

| File | Contents |
|---|---|
| `tflite_ecg_int8.csv` | Per beat: the recording, the true class, the class the model names, and the three scores in 1/256 |
| `tflite_ecg_int8_summary.csv` | The agreement with TFLite Micro and the memory |
| `tflite_ecg_int8_signals.csv` | The samples of every beat |
| `tflite_ecg_int8_test_set.csv` | With `--test-set`: how the beats of each class were named |

## Output

![A ventricular beat beside the person's usual one, the scores of the 60 beats, and how the model names all test beats]({{ site.baseurl }}/assets/plots/tflite_ecg_int8.png)

All 180 outputs equal TFLite Micro's ([built with double rounding]({{ site.baseurl }}/import#which-tflite-micro-build)).

The 60 beats do not show how good the network is. `--test-set FILE` runs a larger set from a file that tinymind (C++)'s `train.py` writes, which is not in either repository. On its 49,650 beats, from 22 people the network was not trained on, all 148,950 outputs equal TFLite Micro's, and the port names the same beats as the C++:

| Class | Beats | Found | Right when named |
|---|---:|---:|---:|
| N | 44,207 | 95.7% | 96.8% |
| S | 1,836 | 18.0% | 22.2% |
| V | 3,607 | 88.7% | 72.3% |

"Found" is the share of the class's beats that the model names. "Right when named" is the share of the beats it gives that name which belong there. Overall accuracy is left out on purpose: calling every beat normal would score 89%.

- **S looked better before the test.** In cross-validation over the 21 training people, the network in float found 67.6% of the S beats. It tells them by their timing alone, and a few people have most of them: in the test set, one recording has 1,381 of the 1,836.
- **The positions of the beats are the database's.** A device has to find the beats first, and would miss some. That is not part of these results.

tinymind (C++)'s [README](https://github.com/danmcleran/tinymind/blob/master/examples/tflite_ecg_int8/README.md) has the cross-validation, and explains how the people were split.

## On the boards

One beat takes 1.22 ms on a Cortex-M4F at 100 MHz, 9.40 ms on a Cortex-M0+ at 32 MHz and 0.16 ms on a Cortex-M7 at 400 MHz, with TFLite Micro's outputs on all three. This leaves out filtering the signal, finding the beats and averaging them. [On-board results]({{ site.baseurl }}/benchmarks#heartbeat-classifier) compares these times with tinymind (C++)'s and TFLite Micro's.

## Data

Contains information from the [MIT-BIH Arrhythmia Database](https://doi.org/10.13026/C2F305) v1.0.0 (G. B. Moody and R. G. Mark, PhysioNet), which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). The 60 heartbeats in `data/ecg_beats.bin` are extracts under the same license; [`NOTICE`](https://github.com/danmcleran/tinymind-rs/blob/master/NOTICE) says how they were processed and names the paper to cite.

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/tflite_ecg_int8.rs)
