---
title: Temporal XOR (Elman)
layout: default
parent: Train a network
nav_order: 10.09
---

# Temporal XOR example (Elman network)

The `elman_temporal_xor` example is a port of tinymind (C++)'s [temporal XOR example](https://danmcleran.github.io/tinymind/examples/elman_temporal_xor.html): an Elman network, the simplest recurrent network, against a feed-forward network of the same size on a task that needs one step of memory.

## How it works

- The input is a stream of random bits, one per step. The target at each step is the current bit XOR the previous one, so the answer depends on a bit the network no longer sees.
- An Elman network (`recurrent::ElmanNetwork`) feeds its hidden layer the previous step's hidden outputs as well as the input: `h[t] = tanh(W x[t] + b + U h[t-1])`. That context is the network's memory.
- A feed-forward network (`MultilayerPerceptron`) with the same 1 input, 8 tanh hidden neurons and 1 sigmoid output sees only the current bit, so it cannot do better than chance.
- Both train in Q16.16 with round-up multiplies (`QValueRoundUp`, tinymind (C++)'s `RoundUpPolicy`), learning rate 0.1, gradients clipped to [-1, 1], with initial weights from the same random draws: 60 epochs over 2,000 training bits, skipping samples whose error is within zero tolerance. The recurrent context runs on across epochs; each training step back-propagates one step back in time.
- Both are scored on 599 held-out bits, after one warm-up step on the first held-out bit, thresholding the output at 0.5.

## Run it

```bash
cargo run --release --example elman_temporal_xor -- output
```

It writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| stdout | Each network's held-out accuracy |
| `elman_temporal_xor.csv` | The first 48 held-out steps: input bit, target, and each network's output |

![Elman against the feed-forward network on the first 48 held-out steps]({{ site.baseurl }}/assets/plots/elman_temporal_xor.png)

The Elman network gets all 599 held-out bits right (100%); the feed-forward network gets 51.1%, chance.

## How it is checked

- The example's stdout and CSV are byte-identical to the C++ example's.
- A C++ program on tinymind (C++)'s `ElmanNeuralNetwork` (`scripts/cpp/rnn_sweep.cpp`) trains ten networks on short sequences with resets: Q16.16 and Q8.8, each with truncating and round-up multiplies, tanh or ReLU hidden layers, sigmoid or linear outputs, symmetric and asymmetric gradient clipping, Adam, and L2 weight decay with a step-decay learning-rate schedule. It hashes the outputs and every weight after every step; the Rust networks give the same hashes, on the host and on Cortex-M under QEMU.
- Kani proves that two steps of an Elman network, with training and a reset, never panic for any weights, rates, clipping range, inputs and targets (Q8.8, plain and round-up). The Cortex-M panic gate builds five Elman configurations.

The [speaker recognition example]({{ site.baseurl }}/vowels) trains an Elman network in `f64` and deploys its weights in Q8.8.

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/elman_temporal_xor.rs)
