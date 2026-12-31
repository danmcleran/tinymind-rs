---
title: Speaker recognition (Elman)
layout: default
parent: Train a network
nav_order: 10.10
---

# Speaker recognition example (Elman network)

The `elman_vowels` example is a port of tinymind (C++)'s [Japanese Vowels example](https://github.com/danmcleran/tinymind/tree/master/examples/elman_vowels): a recurrent network is trained on the host in `f64`, and its weights are then converted to the fixed-point formats a microcontroller without a floating-point unit can run.

## How it works

- The data is the UCI [Japanese Vowels](https://archive.ics.uci.edu/dataset/128/japanese+vowels) dataset: nine speakers say the vowel /ae/. Each utterance is 7 to 29 frames of 12 LPC cepstrum coefficients; 270 utterances train the network and 370 test it.
- An Elman network (`recurrent::ElmanNetwork`) with 12 inputs, 16 tanh hidden neurons and 9 sigmoid outputs reads one frame per step. It trains in `f64` for 60 epochs, one step per frame towards the utterance's speaker, with its state cleared before every utterance.
- `to_inference` takes the trained weights out as a `recurrent::InferenceElman`, which holds the 617 weights and nothing else. The example converts each weight to Q16.16 and to Q8.8, rounded to nearest and saturated; no weight is out of range.
- Each network then reads the test utterances frame by frame. The predicted speaker has the largest sum of outputs over the frames.

`InferenceElman::new` is a `const fn` and the network never changes, so it can be a `static` in flash. The hidden state is the caller's: 16 values, 32 bytes in Q8.8.

## Run it

```bash
cargo run --release --features std --example elman_vowels -- output
```

The recordings are in the repository as `data/ae.train` and `data/ae.test` (licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see `NOTICE`). They are left out of the published crate, so run the example from a clone, or pass a data directory as a second argument. It writes:

| File | Contents |
|---|---|
| stdout | The training error every five epochs, then each format's accuracy and weight bytes |
| `vowels_loss.csv` | The training error of every epoch |
| `vowels_accuracy.csv` | One row per format: accuracy, weight bytes, clipped weights |
| `vowels_confusion.csv` | The Q8.8 network's confusion matrix |

| Format | Weights | Test accuracy |
|---|---:|---:|
| `f64` | 4,936 bytes | 92.97% |
| Q16.16 | 2,468 bytes | 92.97% |
| Q8.8 | 1,234 bytes | 92.97% |

![Training loss and the Q8.8 network's confusion matrix]({{ site.baseurl }}/assets/plots/elman_vowels.png)

## How it is checked

- All four outputs are byte-identical to the C++ example's, except that the C++ also runs a fourth network in Q4.4, which this crate cannot store; its lines are left out of the comparison.
- `InferenceElman` is compared with tinymind (C++)'s inference-only Elman network (`IsTrainable = false`) on random weights and sequences in four configurations, this example's Q8.8 and Q16.16 networks among them, and with the trainable `ElmanNetwork` on the same weights, on the host and on Cortex-M under QEMU.
- The Cortex-M panic gate links it with no reachable panic, and checks at compile time that the Q8.8 network is 1,234 bytes.

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/elman_vowels.rs)
