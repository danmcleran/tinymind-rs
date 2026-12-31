---
title: Train a network
layout: default
nav_order: 10
has_children: true
has_toc: false
---

# Train a network

These examples train a network from nothing, in fixed point unless the text says otherwise. The same code runs on a microcontroller: there is no heap, and nothing but the training data has to be stored beside the network.

| Example | What it does | Needs |
|---|---|---|
| [`xor`]({{ site.baseurl }}/xor) | XOR in Q16.16, or in Q8.8 with `--format q8.8` |  |
| [`iris`]({{ site.baseurl }}/iris) | Iris species, with a ReLU hidden layer |  |
| [`optical_digits`]({{ site.baseurl }}/digits) | Handwritten digits, 8x8 images in ten classes |  |
| [`energy_efficiency`]({{ site.baseurl }}/energy) | Regression of a building's energy load, with clipped gradients |  |
| [`har_activity`]({{ site.baseurl }}/har) | LSTM: four activities from accelerometer windows |  |
| [`air_quality`]({{ site.baseurl }}/air-quality) | LSTM: the next hour of a pollutant series |  |
| [`lstm_sinusoid`]({{ site.baseurl }}/sinusoid) | LSTM: predict a sine wave, then run on its own outputs |  |
| [`lstm_sinusoid_float`]({{ site.baseurl }}/sinusoid) | The same LSTM in Q16.16 and `f64` | `std` |
| [`gru_xor`]({{ site.baseurl }}/gru-xor) | GRU: XOR, with the state cleared for each sample |  |
| [`elman_temporal_xor`]({{ site.baseurl }}/elman) | Elman against feed-forward on a task that needs memory: 100% against 51% |  |
| [`elman_vowels`]({{ site.baseurl }}/vowels) | Which of nine speakers said a vowel: trained in `f64`, run in Q8.8 at the same 92.97% | `std` |
| [`maze`]({{ site.baseurl }}/maze) | Q-learning: the way out of a six-room maze |  |
| [`dqn_maze`]({{ site.baseurl }}/maze) | The same maze with a deep Q-network |  |

In the last column, `std` means that the example needs `--features std`, and 1.88 that it needs Rust 1.88 or later.

## Run them

From a clone of the [repository](https://github.com/danmcleran/tinymind-rs), because some of the data files are not in the published crate. Most examples write CSV files into the directory you name:

```bash
cargo run --release --example xor -- output                  # Q16.16; output files in ./output
cargo run --release --example xor -- --format q8.8 output    # the same network in Q8.8
cargo run --release --example iris -- output                 # iris species classifier
cargo run --release --example optical_digits -- output       # handwritten digit classifier
cargo run --release --example energy_efficiency -- output    # building energy-load regression
cargo run --release --example har_activity -- output         # LSTM: classify accelerometer windows into four activities
cargo run --release --example air_quality -- output          # LSTM: forecast the next hour of a pollutant series
cargo run --release --example lstm_sinusoid -- output        # an LSTM network predicts a sine wave, then free-runs
cargo run --release --features std --example lstm_sinusoid_float -- output   # the same LSTM in Q16.16 and f64
cargo run --release --example gru_xor -- output              # a GRU network learns XOR, its state cleared per sample
cargo run --release --example elman_temporal_xor -- output   # Elman vs feed-forward on a task that needs memory
cargo run --release --features std --example elman_vowels -- output   # which of nine speakers said a vowel: trained in f64, deployed in Q8.8
cargo run --release --example maze -- output                 # Q-learning: find the way out of a six-room maze
cargo run --release --example dqn_maze -- output             # the same maze, learned by a deep Q-network
```
