---
title: XOR with a GRU
layout: default
parent: Train a network
nav_order: 10.08
---

# XOR with a GRU

The `gru_xor` example is a port of tinymind (C++)'s [GRU XOR example](https://danmcleran.github.io/tinymind/examples/gru_xor.html): a GRU network, the gated recurrent unit, trained on XOR in fixed point. The recurrent state is cleared before every sample, so the task needs no memory: it shows the GRU's gates and training on the smallest classic problem, with a decision surface to compare against the [XOR example]({{ site.baseurl }}/xor)'s feed-forward network.

## How it works

- A GRU network (`recurrent::GruNetwork`) with 2 inputs, 8 GRU cells and 1 sigmoid output. Each cell has an update gate z and a reset gate r (sigmoid) and a candidate n (tanh); the reset gate scales the candidate's recurrent term, and the new output is `h[t-1] + z * (n - h[t-1])`.
- Q16.16 with round-up multiplies (`QValueRoundUp`, tinymind (C++)'s `RoundUpPolicy`), learning rate 0.5, momentum 0.9, gradients clipped to [-1, 1], initial weights in [-0.5, 0.5].
- 60,000 random XOR samples, each from a cleared state. A sample whose mean-squared error is within the zero tolerance (under 1/128) is not trained on.
- Every 500 samples the example records the mean absolute error over the four cases. By the first report every case is already inside the zero-tolerance band, so no later sample trains and the curve is flat at 0.0658.

## Run it

```bash
cargo run --release --example gru_xor -- output
```

Two optional arguments after the output directory set the learning rate and the momentum, as in the C++. The program writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| stdout | The final four-case error and each case's prediction |
| `gru_xor_results.csv` | The four-case mean absolute error every 500 samples |
| `gru_xor_decision_surface.csv` | The output over a 41 x 41 grid on [0, 1]², the state cleared per point |

![GRU XOR learning curve and decision surface]({{ site.baseurl }}/assets/plots/gru_xor.png)

All four cases are classified correctly: 0.047 for 0 XOR 0, 0.933 and 0.934 for the mixed cases, and 0.084 for 1 XOR 1.

## How it is checked

- The example's stdout and both CSVs are byte-identical to the C++ example's.
- A C++ program on tinymind (C++)'s `GruNeuralNetwork` (`scripts/cpp/rnn_sweep.cpp`, shared with the [Elman network]({{ site.baseurl }}/elman)) trains ten networks on short sequences with resets: Q16.16 and Q8.8, each with truncating and round-up multiplies, sigmoid or linear outputs, symmetric and asymmetric gradient clipping, Adam, and L2 weight decay with a step-decay learning-rate schedule. It hashes the outputs and every weight after every step; the Rust networks give the same hashes, on the host and on Cortex-M under QEMU. Four more GRU networks in `f32` and `f64` (SGD, Adam and RMSprop) are compared the same way.
- Kani proves that two steps of a GRU network, with training and a reset, never panic for any weights, rates, clipping range, inputs and targets (Q8.8, plain and round-up). The Cortex-M panic gate builds five GRU configurations.

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/gru_xor.rs)
