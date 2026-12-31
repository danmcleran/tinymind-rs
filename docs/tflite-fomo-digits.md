---
title: FOMO from TensorFlow Lite
layout: default
parent: Run a trained model
nav_order: 30.05
---

# FOMO from TensorFlow Lite: digits found as centroids, bit for bit

The `tflite_fomo_digits_int8` example is a port of tinymind (C++)'s [TFLite FOMO example](https://danmcleran.github.io/tinymind/examples/tflite_fomo_digits_int8.html): an object detector in the FOMO style (Faster Objects, More Objects), which finds each object as a centroid instead of a box. It was trained in Keras, converted to an int8 TensorFlow Lite model by TFLiteConverter, and runs from a Rust module that the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model) generated from that `.tflite` file with `fomo=10` (`tools/import_tflite/example_fomo.py`).

## How it works

- A scene is 32 x 32 pixels of sparse noise holding one to four 8 x 8 UCI optical digits that do not touch, drawn from the 1,797 test digits by the scene generator the C++ example's training script used (same seed, same 600 scenes).
- Strided convolutions reduce the scene to an 8 x 8 grid, one cell per 4 x 4 pixels, with 11 class scores per cell: background first, then the ten digits. The model's last layer is a softmax over each cell's 11 scores, so every cell holds a probability per class. The module runs it in one 8,960-byte arena, with 15,344 bytes of weights.
- The module's `FomoDecoder` ([`int8::QFomoDecoder`]({{ site.baseurl }}/api/tinymind/int8/struct.QFomoDecoder.html)) turns the grid into detections in integer arithmetic. Each cell takes its best digit class when that score reaches the threshold (probability 1/2 here); cells of one class that touch form one object, reported with its class, best score, number of cells and score-weighted centroid in 1/256 of a cell. It needs a caller-owned work space (`FomoWorkspace`) and keeps the ten strongest objects.
- A detection is right when its class is a digit's and its centroid falls inside that digit's 8 x 8 box, each digit matched once.

## Run it

```bash
cargo run --release --example tflite_fomo_digits_int8 -- output
```

It writes the same files the C++ example writes, byte for byte, and exits with status 1 if any scene's outputs differ from TensorFlow Lite for Microcontrollers' (TFLite Micro's), or if the detections on them count differently. With `--golden` it prints the detections of the first 16 scenes instead.

| File | Contents |
|---|---|
| `tflite_fomo_digits_int8.csv` | Per scene: every digit's class and centre, and every detection's class, centroid in pixels, cells, score and whether it matched a digit |
| `tflite_fomo_digits_int8_thresholds.csv` | Precision and recall over all test scenes at score thresholds from 0.03 to 0.97 |
| `tflite_fomo_digits_int8_scenes.csv` | The pixels of the first 64 scenes |

## Output

![Twelve test scenes with each digit's box and the detected centroids, and precision and recall over the score threshold]({{ site.baseurl }}/assets/plots/tflite_fomo_digits_int8.png)

The outputs of all 600 scenes equal TFLite Micro's (TFLite Micro [built with double rounding]({{ site.baseurl }}/import#which-tflite-micro-build)). At probability 1/2 the decoder finds 1,453 of the 1,522 digits with 56 false detections: precision 0.963, recall 0.955, F1 0.959. A found digit's centroid lies 1.66 pixels from its centre on average.

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/tflite_fomo_digits_int8.rs)
