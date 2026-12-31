---
title: Sinusoid prediction (LSTM)
layout: default
parent: Train a network
nav_order: 10.07
---

# Sinusoid prediction (LSTM)

Two examples port tinymind (C++)'s [LSTM sinusoid examples](https://danmcleran.github.io/tinymind/examples/lstm_sinusoid.html): an LSTM network learns to predict the next sample of a sine wave, then predicts on its own. One input value cannot tell the rising half of the wave from the falling half, so the network has to keep the phase in its recurrent state. `lstm_sinusoid` trains in fixed point; `lstm_sinusoid_float` trains the same network in Q16.16 and in `f64` side by side.

## How it works

- An LSTM network (`recurrent::LstmNetwork`) with 1 input, 16 cells and 1 sigmoid output, in Q16.16 with round-up multiplies (`QValueRoundUp`), initial weights in [-0.5, 0.5].
- The training signal is one period of 20 samples, scaled to [0, 1], fed as a continuous stream for 20,000 epochs: each step's input is sample t and its target sample t + 1, and the recurrent state runs on across the wrap from the last sample to the first. Every step trains.
- After a teacher-forced warm-up of one period from a cleared state, the network predicts two periods in two modes: **one-step-ahead**, always fed the true signal, and **free-run**, fed its own previous prediction, where small errors compound.
- `lstm_sinusoid` uses learning rate 0.1, no momentum, gradients clipped to [-1, 1], and evaluates on a held-out copy of the wave shifted by half a sample, so no input it sees was in the training stream. It compares against persistence, which predicts that the next sample equals the current one.
- `lstm_sinusoid_float` uses learning rate 0.2 and plain SGD on both networks, each with initial weights from the same seed, and evaluates both on the training wave.

## Run it

```bash
cargo run --release --example lstm_sinusoid -- output
cargo run --release --features std --example lstm_sinusoid_float -- output
```

Each takes an optional output directory and writes the same files as the C++ example, byte for byte:

| Example | File | Contents |
|---|---|---|
| `lstm_sinusoid` | stdout | The training error, then the held-out one-step, persistence and free-run RMS errors |
| `lstm_sinusoid` | `lstm_sinusoid.csv` | The true signal and both predictions over two periods |
| `lstm_sinusoid_float` | stdout | The RMS error of each network in each mode |
| `lstm_sinusoid_float` | `lstm_sinusoid_float.csv` | The true signal and the four predictions |

On the held-out wave, the Q16.16 network's one-step RMS error is 0.0076, against 0.111 for persistence, and its free-run error is 0.0111 over two periods.

![LSTM sinusoid prediction in Q16.16]({{ site.baseurl }}/assets/plots/lstm_sinusoid.png)

Side by side, the fixed-point network is no worse than `f64` here: one-step RMS error 0.0044 in Q16.16 against 0.0058 in `f64`, free-run 0.0116 against 0.0142.

![LSTM sinusoid, f64 against Q16.16]({{ site.baseurl }}/assets/plots/lstm_sinusoid_float.png)

## How it is checked

- Both examples' stdout and CSVs are byte-identical to the C++ examples', the `f64` network included (`-ffp-contract=off` on the C++, as for the [activity recognition example]({{ site.baseurl }}/har)).
- The LSTM network itself is checked by the LSTM sweep (nine fixed-point configurations, every weight hashed after every step) and four `f32`/`f64` networks, on the host and on Cortex-M under QEMU; see [Activity recognition]({{ site.baseurl }}/har).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/lstm_sinusoid.rs) · [float example](https://github.com/danmcleran/tinymind-rs/blob/master/examples/lstm_sinusoid_float.rs)
