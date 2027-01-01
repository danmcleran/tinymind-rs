---
title: Run a trained model
layout: default
nav_order: 30
has_children: true
has_toc: false
---

# Run a trained model

These examples run models trained elsewhere, or with this crate, in integer arithmetic. The importers write each one as a Rust module; [Int8 inference]({{ site.baseurl }}/int8) explains them.

| Example | What it does | Needs |
|---|---|---|
| [`float_to_int8`]({{ site.baseurl }}/float-to-int8) | A digit classifier trained in `f32` with this crate, turned into int8 and written as a Rust module | `std` |
| [`int8_xor`]({{ site.baseurl }}/int8#example-a-pytorch-trained-xor-network) | A small int8 network trained in PyTorch | `std` |
| [`imported_mlp`]({{ site.baseurl }}/import#importing-a-pytorch-model) | Two dense models from the PyTorch importer | `std` |
| [`imported_cnn`]({{ site.baseurl }}/import#importing-a-pytorch-model) | Three convolutional models from the PyTorch importer | `std` |
| [`imported_lstm`]({{ site.baseurl }}/import#importing-a-pytorch-model) | Two LSTM models from the PyTorch importer | `std` |
| [`imported_onnx`]({{ site.baseurl }}/import#importing-an-onnx-model) | Five int8 models quantized by ONNX Runtime, and four int4 or 16x8 variants |  |
| [`onnx_digits_int8`]({{ site.baseurl }}/onnx-digits) | A residual digit classifier in int8, int4, 3-bit palettized and 16x8 | 1.88 |
| [`tflite_digits_int8`]({{ site.baseurl }}/tflite-digits) | A Keras digit classifier in a 1,536-byte arena | 1.88 |
| [`tflite_mobilenet_v3_int8`]({{ site.baseurl }}/tflite-mobilenet-v3) | A scaled-down MobileNetV3 with 30 layers | 1.88 |
| [`tflite_streaming_int8`]({{ site.baseurl }}/tflite-streaming) | A fault detector that takes one 20 ms frame at a time | 1.88 |
| [`tflite_fomo_digits_int8`]({{ site.baseurl }}/tflite-fomo-digits) | FOMO: find the digits in a 32x32 scene | 1.88 |
| [`tflite_autoencoder_digits_int8`]({{ site.baseurl }}/tflite-autoencoder-digits) | Anomalies as what an autoencoder cannot copy | `std`, 1.88 |
| [`tflite_ecg_int8`]({{ site.baseurl }}/tflite-ecg) | Sort heartbeats into three classes, with 720 bytes of weights. Ventricular beats are found in new people, early ones are not. Not a medical device | 1.88 |
| [`tflite_eegnet_int8`]({{ site.baseurl }}/tflite-eegnet) | EEGNet: which movement a person imagined, from 2 seconds of EEG. A research benchmark, not a medical device | 1.88 |
| [`tflite_micro_speech_int8`]({{ site.baseurl }}/tflite-micro-speech) | Hear "yes" and "no" in 16 kHz audio | 1.88 |
| [`imported_trees`]({{ site.baseurl }}/trees) | Two scikit-learn tree models from the tree importer |  |

In the last column, `std` means that the example needs `--features std`, and 1.88 that it needs Rust 1.88 or later.

The eight `tflite_*` examples give TFLite Micro's outputs bit for bit, those of a
build with double rounding, its default until 2026-12-16 (see
[Rounding]({{ site.baseurl }}/import#which-tflite-micro-build)).

`onnx_digits_int8` also has two studies: `--drift` measures test-time adaptation to a
drifting sensor, and `--uncertainty` how well three scores flag wrong predictions.

## Run them

From a clone of the [repository](https://github.com/danmcleran/tinymind-rs), because some of the data files are not in the published crate. Most examples write CSV files into the directory you name:

```bash
cargo run --release --features std --example float_to_int8 -- output   # train a digit classifier in f32, turn it into int8, write it as a Rust module
cargo run --release --features std --example int8_xor -- output   # PyTorch-trained int8 network
cargo run --release --features std --example imported_mlp    # models written by the PyTorch importer
cargo run --release --features std --example imported_cnn    # convolutional models written by the PyTorch importer
cargo run --release --features std --example imported_lstm   # int8 LSTM sequence models written by the PyTorch importer
cargo run --release --example imported_onnx                  # int8 models quantized by ONNX Runtime, and int4/16x8 variants, via the ONNX importer
cargo run --release --example onnx_digits_int8 -- output     # a residual digit classifier from tinymind (C++)'s ONNX models, int8/int4/palettized/16x8, in planned arenas
cargo run --release --example onnx_digits_int8 -- --drift output  # the same int8 model under sensor drift, with and without test-time adaptation
cargo run --release --example onnx_digits_int8 -- --uncertainty output  # three uncertainty scores flagging its wrong predictions on a noisy camera stream
cargo run --release --example tflite_digits_int8 -- output   # a Keras digit classifier from tinymind (C++)'s .tflite file: TFLite Micro's outputs, bit for bit
cargo run --release --example tflite_mobilenet_v3_int8 -- output # a 30-layer MobileNetV3 (hard-swish, squeeze-excite) from a .tflite file: TFLite Micro's outputs
cargo run --release --example tflite_streaming_int8 -- output # a fault detector run one 20 ms frame per step(), and over whole windows: TFLite Micro's outputs
cargo run --release --example tflite_fomo_digits_int8 -- output # FOMO: find the digits in 32x32 scenes as centroids, from a .tflite file: TFLite Micro's outputs
cargo run --release --features std --example tflite_autoencoder_digits_int8 -- output # anomalies as what an int8 autoencoder cannot copy, from a .tflite file: TFLite Micro's outputs
cargo run --release --example tflite_ecg_int8 -- output # heartbeats in three classes from a .tflite file with 720 bytes of weights: TFLite Micro's outputs
cargo run --release --example tflite_eegnet_int8 -- output # EEGNet with ELU: which movement a person imagined, from 2 s of EEG, in two layer orders from .tflite files: TFLite Micro's outputs
cargo run --release --example tflite_micro_speech_int8 -- output # micro_speech: "yes"/"no" from 16 kHz audio, front end and model from .tflite files: TFLite Micro's features and scores
cargo run --release --example imported_trees                 # scikit-learn trees via the tree importer
```
