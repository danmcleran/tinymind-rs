---
title: EEGNet from TensorFlow Lite
layout: default
parent: Run a trained model
nav_order: 30.07
---

# EEGNet from TensorFlow Lite: which movement was imagined

The `tflite_eegnet_int8` example is a port of tinymind (C++)'s [EEGNet example](https://github.com/danmcleran/tinymind/tree/master/examples/tflite_eegnet_int8). EEGNet is a small convolutional network for EEG, the electrical activity of the brain measured on the scalp. This one reads 2 seconds of it from 38 electrodes and says which of four things the person was doing: imagining moving the left fist, the right fist or both feet, or resting. That is a standard benchmark for brain-computer interfaces (BCI).

The network was trained offline in Keras on recordings of 84 of the dataset's people (21 others were kept for testing), converted to int8 TensorFlow Lite models by TFLiteConverter, and runs from Rust modules that the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model) generated from those `.tflite` files (`tools/import_tflite/example_eegnet.py`).

This is a benchmark task from the research literature. It is not a usable brain-computer interface, and it is not a medical device: it is wrong on about two trials in five from people it was not trained on.

## How it works

- **ELU as a table.** EEGNet uses the ELU activation, which TFLiteConverter leaves in float: TensorFlow Lite for Microcontrollers (TFLite Micro) runs a dequantize, a float ELU and a quantize step for each one. The importer replaces the three with one 256-entry int8 table that gives the same values, so the module needs no floating point.
- **Two layer orders.** The published network filters each electrode in time (8 filters of 43 samples) and then combines the 38 electrodes. Nothing between the two steps is nonlinear, so they can trade places after training. tinymind (C++)'s training script rewrites the network to combine the electrodes into 16 signals first and filter those. In float the two orders give the same probabilities; in int8 they round differently, so they are two models, each with its own reference outputs.

| | published order | electrodes first |
|---|---:|---:|
| one trial (107 samples of 38 electrodes) | 4,066 bytes | 4,066 bytes |
| activation arena | 34,240 bytes | 3,424 bytes |
| weights | 1,720 bytes | 2,064 bytes |

The published order's first layer writes 107 x 38 x 8 values; with the electrodes first, no layer writes more than 107 x 16.

## Run it

```bash
cargo run --release --example tflite_eegnet_int8 -- output
```

It runs both models on 20 trials, the first of each class for five people, and exits with status 1 if any output differs from TFLite Micro's. It writes the same files the C++ example writes, byte for byte. With `--golden` it prints the int8 outputs instead.

| File | Contents |
|---|---|
| `tflite_eegnet_int8.csv` | Per trial: the person, the true class, each model's class, and the four scores with the electrodes first, in 1/256 |
| `tflite_eegnet_int8_summary.csv` | The agreement with TFLite Micro and the memory of both models |
| `tflite_eegnet_int8_test_set.csv` | With `--test-set`: the confusion matrix |

## Output

![The EEG of one trial, the scores of the 20 trials, and the memory of the two layer orders]({{ site.baseurl }}/assets/plots/tflite_eegnet_int8.png)

All 160 outputs equal TFLite Micro's ([built with double rounding]({{ site.baseurl }}/import#which-tflite-micro-build)). The two orders name the same class for 18 of the 20 trials.

20 trials say little about accuracy. `--test-set FILE` runs a larger set from a file that tinymind (C++)'s `train.py` writes, which is not in either repository. On the 1,764 test trials of the committed models, from 21 people the network was not trained on, all 14,112 outputs equal TFLite Micro's, and the port gets the same accuracy as the C++:

| Accuracy (guessing gives 25%) | published order | electrodes first |
|---|---:|---:|
| int8, 1,764 test trials | 60.77% | 60.88% |

tinymind (C++)'s README reports the accuracy over five such splits of the 105 people: 64.4% in float, 63.9% and 64.4% in int8, with single splits between 59% and 68%. It also says why to read these numbers with care: "rest" was recorded separately from the movements, and differences between recordings may help the network recognise it.

## Data

Contains information from the [EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P) v1.0.0 (G. Schalk et al., PhysioNet), which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). The 20 trials in `data/eeg_trials.bin` are extracts under the same license, filtered and rounded to int8; [`NOTICE`](https://github.com/danmcleran/tinymind-rs/blob/master/NOTICE) lists the papers to cite.

The network is EEGNet (V. J. Lawhern et al., 2018), in the size X. Wang et al. use for microcontrollers ([2020](https://arxiv.org/abs/2004.00077)).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/tflite_eegnet_int8.rs)
