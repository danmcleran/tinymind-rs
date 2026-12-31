---
title: micro_speech from TensorFlow Lite
layout: default
parent: Run a trained model
nav_order: 30.08
---

# micro_speech from TensorFlow Lite: keyword spotting from raw audio, bit for bit

The `tflite_micro_speech_int8` example is a port of tinymind (C++)'s [TFLite micro_speech example](https://danmcleran.github.io/tinymind/examples/tflite_micro_speech_int8.html). It runs the micro_speech keyword spotter of TensorFlow Lite for Microcontrollers (TFLite Micro), from 16 kHz audio to "yes" or "no".

Both halves come from TFLite Micro's own `.tflite` files:

- **The audio front end** comes from its audio preprocessor model, through the audio front end importer (`tools/import_tflite/tinymind_import_frontend.py`).
- **The keyword model** comes from `micro_speech_quantized.tflite`, through the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model).

`tools/import_tflite/example_micro_speech.py` writes both Rust modules.

## How it works

- The front end ([`int8::microfrontend::QMicroFrontend`]({{ site.baseurl }}/api/tinymind/int8/microfrontend/struct.QMicroFrontend.html)) takes a 30 ms window of audio every 20 ms and turns it into 40 int8 features. Every step, listed below, is integer arithmetic and gives the same bits as TFLite Micro's signal library.
- The keyword model, a depthwise convolution over 49 frames (one second) of 40 features, a dense layer and a softmax, scores the second as silence, unknown, "yes" or "no". The module runs it in one 4,004-byte arena.
- The input is TFLite Micro's four test recordings, each one second through a fresh front end, and a five-second stream of silence, "yes", noise, "no" and silence through one front end, scored on its last second every 40 ms.

The front end's steps:

1. a window and an auto-scaled 512-point int16 real FFT;
2. the energy of each bin, a 40-channel mel filterbank and a square root;
3. noise reduction by spectral subtraction, its noise estimate carried from frame to frame;
4. PCAN automatic gain control and a log, scaled to the model's input grid.

## Run it

```bash
cargo run --release --example tflite_micro_speech_int8 -- output
```

It reads the recordings from this repository's `data/` (they are not in the published crate), writes the same files the C++ example writes, byte for byte, and exits with status 1 if any feature or score differs from TFLite Micro's. With `--golden` it prints the stream's int8 scores instead.

| File | Contents |
|---|---|
| `tflite_micro_speech_int8_features.csv` | The 49 rows of 40 int8 features of each recording |
| `tflite_micro_speech_int8_stream.csv` | The four scores of each of the stream's 101 scored windows |

## Output

![The int8 features of the four recordings, and the four scores along the five-second stream]({{ site.baseurl }}/assets/plots/tflite_micro_speech_int8.png)

Every feature and every score equals TFLite Micro's (TFLite Micro [built with double rounding]({{ site.baseurl }}/import#which-tflite-micro-build)): the four recordings (the features hashed, the scores compared) and all 101 windows of the stream. "yes" scores 0.996 for yes, "no" 0.945 for no, and the noise recording 0.969 for silence; the silent recording is the closest call, 0.336 for silence. Along the stream, "yes" takes over once the word is inside the scored second and "no" likewise, with "unknown" between them while the noise passes.

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

The recordings and the two models are TensorFlow Lite Micro's (Copyright The TensorFlow Authors, Apache License 2.0; see the repository's `NOTICE`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/tflite_micro_speech_int8.rs)
