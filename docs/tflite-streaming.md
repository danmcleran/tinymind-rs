---
title: Streaming from TensorFlow Lite
layout: default
parent: Run a trained model
nav_order: 30.04
---

# Streaming from TensorFlow Lite: one frame per call, bit for bit

The `tflite_streaming_int8` example is a port of tinymind (C++)'s [TFLite streaming example](https://danmcleran.github.io/tinymind/examples/tflite_streaming_int8.html): a 1D CNN that detects a bearing fault in a machine's vibration, trained in Keras, converted to an int8 TensorFlow Lite model by TFLiteConverter, and run from two Rust modules that the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model) generated from that one `.tflite` file (`tools/import_tflite/example_streaming.py` writes both).

## How it works

- The model reads a window of 32 frames (0.64 s) of 16 int8 log band energies, one frame every 20 ms, and gives the probability of a fault. Its convolutions slide along time with stride 1 and no padding: a convolution over 3 frames, then depthwise convolutions over 5, 9 and the 18 frames left, each followed by a pointwise one (ReLU after every layer but the last depthwise one), a dense layer and a softmax.
- `forward(&window, &mut arena)` runs it over a whole window. A device that reruns it every 20 ms recomputes 31 frames it already computed.
- `step(&frame, &mut state, &mut arena)` takes one new frame instead. Each layer computes one frame, from the last frames of its input, which the module keeps in a caller-owned state between calls (560 bytes: the last 3 input frames, 5 frames of the first convolution's output, and so on). From the 32nd frame after `reset` on, its output is the whole-window model's output for the window that ends with that frame, bit for bit. The planning is tinymind (C++)'s code generator's, unchanged.
- The program feeds a 16-second test recording to `step` frame by frame, with garbage written into the scratch arena before every call (only the state may carry anything between calls), runs `forward` over the window ending at each frame as well, and compares both with the two outputs TensorFlow Lite for Microcontrollers (TFLite Micro) computed for every window. A fault probability above 1/2 is an alarm.

## Run it

```bash
cargo run --release --example tflite_streaming_int8 -- output
```

It writes the same files the C++ example writes, byte for byte, and exits with status 1 if any output of `step` or `forward` differs from TFLite Micro's:

| File | Contents |
|---|---|
| `tflite_streaming_int8.csv` | Per frame: the time, the fault's severity, the streamed fault probability (per 256), whether a full window has arrived, and the frame's 16 bands |
| `tflite_streaming_int8_summary.csv` | Outputs differing from TFLite Micro's, false alarms and detections, the first alarm, and the memory each form needs |

## Output

![Band energies of the test recording, the fault probability from step() against the fault's severity, and the RAM of forward() and step()]({{ site.baseurl }}/assets/plots/tflite_streaming_int8.png)

All 1,536 outputs of `step` and of `forward` (768 windows, two outputs each) equal TFLite Micro's (TFLite Micro [built with double rounding]({{ site.baseurl }}/import#which-tflite-micro-build)).

The model raises no alarm on the 269 healthy windows and flags 415 of the 499 faulty ones. The first alarm comes at 6.04 s (severity 1%), and the first alarm that holds for half a second at 8.16 s (severity 27%).

| Memory | Input | Arena | State between calls |
|---|---:|---:|---:|
| `forward` | 512 bytes (a window) | 896 bytes | none |
| `step` | 16 bytes (a frame) | 24 bytes | 560 bytes |

Both read the same 1,936 bytes of weights.

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/tflite_streaming_int8.rs)
