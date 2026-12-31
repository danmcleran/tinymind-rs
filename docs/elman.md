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

The example's output and CSV file are byte-identical to the C++ example's. Ten Elman networks, in Q16.16 and Q8.8, also train on short sequences beside tinymind (C++)'s `ElmanNeuralNetwork` and give the same outputs and weights after every step, on the host and on an emulated Cortex-M. Kani proves that a small Q8.8 Elman network never panics while it trains, whatever its weights, rates, inputs and targets. More: [Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence).

The [speaker recognition example]({{ site.baseurl }}/vowels) trains an Elman network in `f64` and deploys its weights in Q8.8.

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/elman_temporal_xor.rs)
