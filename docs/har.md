---
title: Activity recognition (LSTM)
layout: default
parent: Train a network
nav_order: 10.05
---

# Activity recognition (LSTM)

The `har_activity` example is a port of tinymind (C++)'s [human activity recognition example](https://danmcleran.github.io/tinymind/examples/har_activity.html). An LSTM network reads a window of 32 accelerometer samples, one at a time, and at the last one says which of four activities the window shows: walking, walking upstairs, walking downstairs or sitting.

Upstairs and downstairs are exact time reversals of each other, so no single sample, and no per-axis average or spread, tells them apart. Only the order of the samples does, and the network sees the order only by remembering earlier samples.

The network has 3 inputs (the x, y and z accelerations), 16 LSTM cells and 4 sigmoid outputs, in Q16.16 fixed point.

## How it works

- `tinymind::recurrent::LstmNetwork` is tinymind (C++)'s `LstmNeuralNetwork` with one hidden layer. Each cell has four gates (cell candidate, input, forget, output), each with its own weights from the inputs, a bias and the previous step's 16 cell outputs: 1,348 trainable weights in all, 1,024 of them recurrent.
- Each `feed_forward` takes one sample and updates every cell from it and from the previous step's outputs. `reset_state` clears the cells before each window, so windows do not leak into each other.
- The prediction is read at the window's last sample: the output with the largest logit (its sum before the sigmoid), from `predicted_class()`.
- The example trains toward the window's activity at every sample, not only the last. Training goes one step back in time, as in the C++, with plain SGD (learning rate 0.15, no momentum) and gradients clipped to [-1, 1].
- The 800 training and 200 test windows are synthesized. A `har.csv` file in the C++ example's format (`window,t,ax,ay,az,label`) can be given instead.

In the synthesized windows the three gait classes share a step rate, a sideways sway and gravity on the x axis. They differ only in the vertical waveform, scaled to the same mean and spread:

| Activity | Signal |
|---|---|
| Walking | a sine |
| Upstairs | a sawtooth: a sharp rise, then a slow decline |
| Downstairs | the same sawtooth reversed |
| Sitting | constant gravity on the y axis |

Every window has noise from the crate's re-implementation of glibc's `rand()`, seeded with 7 as in the C++, so the windows are the C++ example's, bit for bit.

## Run it

```bash
cargo run --release --example har_activity -- output
cargo run --release --example har_activity -- --readout-only output
```

`--readout-only`, as in the C++, keeps the LSTM's input, gate and recurrent weights at their random initial values and trains only the 16-to-4 readout: the comparison that shows what the recurrent weights learn.

The program writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| stdout | The mean error per training epoch, the test accuracy, and two baselines: chance and the nearest centroid (below) |
| `har_samples.csv` | One synthesized window per activity |
| `har_loss.csv` | The mean error at each window's last sample, per epoch |
| `har_confusion.csv` | The test confusion matrix |

## Output

![Training loss, test confusion matrix and one window per activity]({{ site.baseurl }}/assets/plots/har_activity.png)

**Training.** The mean error at a window's last sample stays near 0.09 for 38 epochs, then falls within about three epochs and stays at 0.003 or below.

**Accuracy.** The network classifies all 200 test windows correctly.

**It depends on the data seed.** Recurrent training is noisy on this task, in `double` as well as in Q16.16. The network's accuracy over data seeds 1 to 10, with the same initial weights, as tinymind (C++) measured it, and the baselines:

| Classifier | Test accuracy |
|---|---|
| The LSTM network | 87.0% on average: eight seeds reach 84.5% to 100%, two stay at 50% |
| `--readout-only` | 50.0% on every seed |
| Nearest centroid on each axis's mean and standard deviation, which ignores the order (seed 7) | 52.5% |
| Chance | 25% |

What separates the stairs classes is learned by the recurrent weights.

The figure is drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

## How it is checked

The example's output and its three CSV files are byte-identical to the C++ example's, and so are those of a `--readout-only` run. Nine LSTM networks, in Q16.16 and Q8.8, also train on short sequences beside tinymind (C++)'s `LstmNeuralNetwork` and give the same outputs and weights after every step; four in `f32` and `f64` do the same. Kani proves that a small Q8.8 LSTM network never panics while it trains, whatever its weights, rates, inputs and targets. More: [Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence).

The LSTM also predicts a sine wave in [Sinusoid prediction]({{ site.baseurl }}/sinusoid). The other recurrent networks have their own examples: [XOR with a GRU]({{ site.baseurl }}/gru-xor) and [Temporal XOR]({{ site.baseurl }}/elman), an Elman network. For inference in int8, see the [int8 LSTM and GRU cells]({{ site.baseurl }}/int8-network-layers#recurrent-layers).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/har_activity.rs)
