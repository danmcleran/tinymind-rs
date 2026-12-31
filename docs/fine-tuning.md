---
title: Fine-tuning on the device
layout: default
parent: Watch a sensor, adapt on the device
nav_order: 20.05
---

# Fine-tuning on the device

A model trained on the host meets data on the device that it never saw: a sensor ages, a user moves differently, a new class appears. Retraining the whole network on a microcontroller needs the training state of every layer and backpropagation through all of them.

**Head-only fine-tuning** keeps the shipped model frozen. It adapts only a small classifier on top of the model's embedding, on the device, from a few labelled samples.

`tinymind::head` has two such heads, ported from [tinymind (C++)'s](https://danmcleran.github.io/tinymind/training/on-device-fine-tuning.html). The `gas_sensor_drift` example, a port of [the C++ drift example](https://danmcleran.github.io/tinymind/examples/gas_sensor_drift.html), uses both.

## The heads

| Head | How it learns | RAM (32-value embedding, 6 classes, Q16.16) |
|---|---|---|
| `DenseHead` | SGD on a dense layer, with a softmax cross-entropy loss (the default) or a squared-error loss | 792 bytes |
| `PrototypeHead` | One running-mean embedding per class; the nearest mean wins | 784 bytes |

Both sit after anything that produces an embedding: an inference-only network, an int8 pipeline whose output `int8::bridge` converts to a Q format, or the layers in front of the last one of a trained network. Nothing is backpropagated through the frozen model, so it needs no stored activations and no gradients. Neither head allocates.

Both run on Q16.16, Q8.8, `f32` and `f64` (the `f32`/`f64` softmax needs the `std` or `libm` feature).

### DenseHead

- **The step.** Each parameter moves by learning rate &times; (delta &times; input), rounded to nearest. There is no momentum.
- **Its RAM is its parameters**, (inputs&nbsp;+&nbsp;1)&nbsp;&times;&nbsp;outputs values: the update is part of the backward pass, so there is no gradient buffer.
- **The softmax cannot overflow.** It subtracts the largest logit before the exponential, so every exponential is at most 1. In fixed point the exponential is a 96-entry lookup table.
- **A well separated head stops moving.** In fixed point, a class 6 or more behind the largest logit gets probability 0, so the logits do not keep growing.
- **Class limit.** Training with the softmax loss takes at most 127 classes in Q8.8 and 32,767 in Q16.16; more does not compile, because the sum of the exponentials could wrap. The squared-error loss, which needs no table, has no such limit. Nor has a head that only predicts.
- **No wrapping in a Q format.** Logits, gradients, steps and new parameters are limited to the format's range, whatever the inputs. `predict` compares the logits before they are limited.
- **Training what is in front.** `backward` returns the gradient with respect to the embedding. The example uses it to train the frozen layer's biases.

To undo an adaptation, reload the shipped weights from flash.

### PrototypeHead

- **One pass is the whole training.** There is no learning rate and there are no epochs.
- **Classes can come later.** A class can be added at any time, and a class never learned is never predicted.
- **Slow drift.** A cap on each class's count turns its prototype into an exponential moving average, which keeps tracking the input.
- **Two distances.** Squared Euclidean is the default. Manhattan has no multiplies and far more headroom before it reaches the end of the format.

The [API reference]({{ site.baseurl }}/api/tinymind/head/) has an example of each.

## The gas sensor drift example

Metal-oxide gas sensors age: their baseline and gain shift over weeks and months, and a classifier trained on fresh data loses accuracy on later measurements of the same gases.

- **Data.** The example synthesizes the response of 16 sensors with 8 features each (128 values) to six gases, inspired by the UCI Gas Sensor Array Drift Dataset. There are 10 batches (months), each with a larger gain and offset per feature than the one before.
- **Network.** A 128-32-6 Q16.16 network (ReLU hidden layer, sigmoid outputs) is trained on batch 1 only, then scored on every batch.
- **Prediction.** The class is the largest logit (`predicted_class()`), not the largest sigmoid output. The fixed-point sigmoid table is flat beyond ±6, so its outputs can tie.

![Training loss, the drift curve and the batch-1 confusion matrix]({{ site.baseurl }}/assets/plots/gas_drift.png)

The network classifies all 180 batch-1 validation samples correctly, and its accuracy falls from batch 4 on, to 79.3% on batch 10.

The example then splits the trained network into a frozen backbone (the 128-to-32 layer) and a head (the 32-to-6 layer); the split reproduces the network's hidden values exactly on all 9,000 samples, and picks the same class for each. On each drifted batch it draws 1, 2, 5, 10 or 20 labelled samples per class and tests on the rest of the batch, averaging over 10 draws, with seven methods, each starting from the shipped model:

| Method | What adapts | Batch 10, 1 sample per class | 5 per class | 20 per class |
|---|---|---|---|---|
| None | nothing | 0.794 | 0.794 | 0.791 |
| Re-normalize | the input statistics, from the samples (labels unused) | 0.889 | 0.923 | 0.938 |
| Re-normalize, whole batch | the input statistics, from the whole batch | 0.937 | 0.936 | 0.937 |
| `PrototypeHead` | one mean embedding per class | 0.987 | 0.999 | 1.000 |
| `DenseHead` | the head, 30 epochs of SGD | 0.953 | 0.995 | 0.997 |
| Backbone biases | the frozen layer's 32 biases, through `backward` | 0.848 | 0.967 | 0.990 |
| Biases and `DenseHead` | both | 0.961 | 0.995 | 0.998 |

![Accuracy per batch, batch 10 against the number of samples, and batch 1 after adapting]({{ site.baseurl }}/assets/plots/gas_adapt.png)

The `PrototypeHead` is the most accurate here from a single sample per class. The `DenseHead` keeps what it knew: after adapting to batch 10 it still classifies batch 1 perfectly, while the `PrototypeHead`, which moves its class means, gets 76.8% of batch 1 right after one sample per class and 97.5% after twenty. Re-normalizing to batch 10's statistics leaves batch 1 at chance. The data is synthetic; tinymind (C++)'s page reports the same comparison averaged over 10 data seeds.

The heads' RAM against training the whole network, for this example's network in Q16.16 (Rust sizes):

| Configuration | Bytes |
|---|---|
| Trainable `MultilayerPerceptron`, 128-32-6 | 70,680 |
| Inference-only `InferencePerceptron`, 128-32-6 | 17,304 |
| `DenseHead`, 32 inputs, 6 classes | 792 |
| `PrototypeHead`, 32 inputs, 6 classes | 784 |

An inference-only network plus a head adapts in about a quarter of the RAM that training the whole network takes.

## On the boards

Both heads run on an STM32F411 (Cortex-M4F, 100 MHz) and an STM32L031 (Cortex-M0+, 32 MHz), with the same results as tinymind (C++) on the same data:

| In Q16.16, 32 inputs, 6 classes | Cortex-M4F | Cortex-M0+ |
|---|---:|---:|
| `DenseHead`, one training step | 114 µs | 1.87 ms |
| `DenseHead`, a whole adaptation (30 epochs over 30 labelled samples) | 100 ms | 1.66 s |
| `PrototypeHead`, learning one sample | 8 µs | 237 µs |

[On-board results]({{ site.baseurl }}/benchmarks#fine-tuning-heads) has the cycles, a Cortex-M7 and the C++ figures.

## Run it

```bash
cargo run --release --example gas_sensor_drift -- output
```

The program writes the same files the C++ example writes, byte for byte:

| File | Contents |
|---|---|
| stdout | The training log, the drift curve, the check of the split network against the whole one, and the batch 10 table above |
| `gas_loss.csv` | Mean \|error\| every 2,000 training steps |
| `gas_confusion.csv` | The batch-1 validation confusion matrix |
| `gas_drift.csv` | Accuracy on each batch |
| `gas_adapt.csv` | Accuracy per method, batch and number of samples (mean and spread over 10 draws), and on batch 1 after adapting |

The figures are drawn from this port's output with tinymind (C++)'s plotting style (`scripts/plot-examples.py`).

## How it is checked

The example's output and its four CSV files are byte-identical to the C++ example's. Both heads are also compared with tinymind (C++)'s after every training step, with values anywhere in the format and with classes loaded, forgotten and tied. Kani proves that small Q8.8 heads never panic, whatever their parameters, inputs and classes. More: [Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence).

## What the application still owns

- **Saving the adapted head** to flash, and how often.
- **Forgetting.** Keep a few samples of the original classes and train on them alongside the new ones, or reload the shipped head.
- **The quality of the labels**, which every method here trusts.

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/common/gas_driver.rs)
