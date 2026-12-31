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

The example's output and both CSV files are byte-identical to the C++ example's. Ten GRU networks, in Q16.16 and Q8.8, also train on short sequences beside tinymind (C++)'s `GruNeuralNetwork` and give the same outputs and weights after every step, on the host and on an emulated Cortex-M; four in `f32` and `f64` do the same on the host. Kani proves that a small Q8.8 GRU network never panics while it trains, whatever its weights, rates, inputs and targets. More: [Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/gru_xor.rs)
