---
title: Proved with Rattle
layout: default
nav_order: 2.5
---

# Proved with Rattle

Tests check the inputs that someone thought of. A proof covers all of them. [tinymind-rattle](https://github.com/danmcleran/tinymind-rattle) builds a copy of this library with [Rattle](https://github.com/anthropics/rattle), a research-preview verified language from Anthropic whose compiler proves programs memory safe, and proves on top of that what the functions return or change. For version 0.8.0:

- **The whole copy is proved memory safe**, the parts of the standard library that it calls included: no input can make it read or write memory that it should not.
- **99% of the functions, and every public one, have a proved contract on what they return or change**, for every input that the contract allows, and many layers for any size: the fixed-point arithmetic, the int8 and 16x8 layers and the builders of their settings, attention, the FFTs and audio front ends, decision trees, and the training step of every network. That is 1,332 of the copy's 1,340 functions. The number does not say how much each contract says: some state everything about a result, a few only one property.
- **The work on the proofs found sixteen faults** that no test, fuzzer or comparison here had found. All are fixed, the last one in 0.8.0.

> Rattle accepted almost all of the crate unchanged: the copy keeps more than 90% of its lines of code as they are. The proofs cover that adapted copy, compiled for x86-64 Linux, and not this crate as rustc compiles it for your target. [What the proofs do not say](#what-the-proofs-do-not-say) has the details, and [what is proved](https://danmcleran.github.io/tinymind-rattle/what-is-proved) on the experiment's own site states every contract.

1. TOC
{:toc}

## What is proved

| Area | What the proofs cover |
|---|---|
| Fixed point | The Q-format arithmetic and the square root, for any number of fractional bits; `Tanh`, `Sigmoid` and the softmax's exponential, which interpolate between table entries, and that every entry of their six tables is the function's true value, cut to the format's fractional bits, or in Q8.8 its greatest number where `exp` is too large for it (not how close the interpolation comes to the function between two entries); the conversions between int8, the Q formats and floating point (`int8::bridge`), in integers and through `f32`, with rounding to nearest for every `f32`; to `f64` and back |
| Requantizers | The int8 and int16 ones, for any shift |
| Settings (`int8::calibration`, `int16x8::calibration`) | Every function that turns real numbers into a layer's multipliers, shifts, codes and tables: which operations give each value, in which order and with which rounding (not how close a setting is to the exact real number), and which fits the two Gaussian builders refuse. Where one uses a function such as `exp`, `ln` or `cos`, the contract speaks of Rattle's own math library, whose last bit may differ from your platform's |
| Int8 layers | Dense, convolution (also with dilation, groups or transposed), pooling, normalization, addition and others, for any size (the average pools up to 2<sup>48</sup> values, far more than any model has); the 4-bit and palettized layers; the token embedding, with what it does for a token outside the vocabulary; the positional encoding; the softmax, with each rounding and limit, for any parameters (not how close it is to the true softmax) |
| 16x8 layers | With 64-bit or 32-bit biases, for any size; the int16 softmax, sigmoid and tanh, for any multiplier and shift, and the interpolated int16 table (not that the tables hold the right values) |
| Attention | The five int8 self-attention layers (linear, with several heads, softmax, and the causal forms of linear and softmax) and the two cross-attention ones (linear and softmax) |
| Int8 recurrent and streaming layers | One step of the LSTM (with an int8 or int16 cell state) and GRU cells, for any size, weights and settings (not that the tables hold a sigmoid or tanh); the sequence LSTM, over any number of steps and for any parameters; the SVDF, with its histories; both state-space layers, for any number of channels and steps |
| Signals and audio | The int8 FFTs, complex and real, to the last bit of their definition, for every length they accept; the log-mel spectrogram, for the same lengths; the MFCCs, for every number of bands that compiles; the band energies with their summary of the spectrum (not how close the logarithm table is to the true logarithm); the micro_speech front end, every step of it, for any settings and samples and every FFT length that is a power of two from 4 on; the statistics of a window of samples in `QTimeStats`, each to nearest, but for the skewness and kurtosis, whose errors before that rounding have proved bounds |
| After the network | The SSD detection decoder, which reports exactly the detections that a short definition of decoding, ranking and non-maximum suppression gives, floating-point rounding included (not that it never panics, or that its results are TFLite Micro's); that no int8 encoding gives an empty or non-finite box if `boxes_always_valid` says so, for tables that each rise or fall; the FOMO decoder, which finds exactly the groups of touching cells of one class and reports the strongest; the anomaly scores and the k-means trainer (not that a score finds what is unusual); the uncertainty scores, for one answer and over a stream, with their thresholds (not that a score tells a wrong answer from a right one) |
| Weight blobs | The check of a blob, which accepts exactly the ones whose header, layout, size and checksums are right and otherwise reports the first error; the integer readers, which succeed exactly if all the numbers lie inside the payload and, where a reader checks a range, are in it (but for `read_u8s` and `u8_array`, which refuse to read no bytes at a place past the end) |
| Trees and Q-learning | Decision trees and their ensembles, with the check that every input, node, root and class they refer to exists, for the packed tree too, whose child nodes must also come after their parents; the Q-learner's best action, its update of a Q value, which learning rates and discounts it keeps, and that it only takes actions that the environment lists; when a `QNetwork` copies its network to the target, that an action out of range never trains it, and that its Q values are outputs of its networks (not that they are the ones for the given state) |
| Fine-tuning heads | `DenseHead`'s prediction and training step and `PrototypeHead`, for any size (`DenseHead`'s sums for up to 131,071 inputs in Q16.16); the softmax in Q8.8 and Q16.16, up to its class limit, and the output deltas of both losses |
| Networks | The forward pass and one training step of every network (`MultilayerPerceptron`, `NeuralNetwork` with up to eight layers, `ElmanNetwork`, `LstmNetwork` and `GruNetwork`), with SGD, Adam or RMSprop, in fixed and floating point, gradient clipping and weight decay (for `f32` and `f64`: which operations, in which order, each rounded as IEEE 754 says, but for the `tanh` and `exp` in `Tanh`, `Sigmoid` and the softmax, which are those of Rattle's own math library; not that no step gives an infinity or a NaN); which weights a new network or `DenseHead` draws from the caller's function, and in which order (not that this is tinymind (C++)'s order, which the comparisons here check, or that drawing never panics); setting and reading the weights; the predicted class; in the Q formats, the mean squared error that `calculate_error` returns; and that `InferencePerceptron` and `InferenceElman` give the outputs of the networks they were made from (for `InferenceElman`, at every step of a sequence that starts from zeros) |
| On-device training (`int8::train`) | For any size and every Q format: the deltas handed back, the bias steps and the weight steps of the dense, pointwise, standard and depthwise convolution layers are the exact sums, limited and rounded where the definition says, and so are the deltas of the pools, as long as the deltas that come in lie in the range of their format. With `f32` and `f64` deltas, for the same layers and pools: which operations give each delta, bias and weight, in which order, each float operation rounded as IEEE 754 says, and the step of a bias or weight then limited and rounded to the nearest integer (whether a delta is a NaN, but not which one; not that a sum is near the exact one); and the masks |
| Test-time adaptation | The running statistics and the adapted parameters, to the last bit of their definitions, for the three layers that it takes and any size; the measured variance is within 2/256 of the exact one, unless it is too large for an `i64` and held at `i64::MAX`; observing a frame and adapting never panic, for every size that compiles and fits the address space (not that adapting makes a network's answers better) |
| Random numbers | glibc's `rand`, for any number of draws; the choice that `ScheduledSampling` makes, for a schedule of any length |

Two notes on the table:

- **Sums at the end of their range.** Where a sum stops there, as most do since 0.5.0, that is part of what is proved: a dense, convolution, 4-bit or palettized int8 layer, and a 16x8 layer with 32-bit biases (`int16x8::acc32`, up to 2<sup>40</sup> products in a sum), gives the exact sum plus the bias, held within 32 bits, then rescaled.
- **Floating point.** That the inference-only networks give the outputs of the networks they were made from is proved without an assumption in the Q formats, with `Linear`, `Relu`, `Tanh` or `Sigmoid`. For `f32` and `f64` it assumes that the same operands always give the same result.

## What the proofs found

| Fixed in | Fault |
|---|---|
| 0.4.9 | The sum of an average pool over a very large window or map could overflow its `i32` and give a wrong average. |
| 0.4.12 | The fine-tuning head's softmax gave wrong probabilities in a Q format when two logits were further apart than half its range (128 in Q8.8), and training on them moved the weights by wrong amounts. |
| 0.4.12 | With more than 127 classes in Q8.8, or 32,767 in Q16.16, the sum inside that softmax could wrap. Such a softmax no longer compiles. |
| 0.5.0 | `PrototypeHead` could pick a far class, since a large squared distance wrapped (in Q8.8 a single difference of 11.4 was enough), and moved a prototype away from an input more than half the format's range apart. |
| 0.5.0 | In the int8 softmax attention layers a score's sum could wrap with a projection wider than 33,025, and the best match then got the lowest score. |
| 0.6.2 | `int16x8::sigmoid_int16` and `tanh_int16` gave wrong results for an input scale above about 2.67, because they limited the multiplier to 32,767. |
| 0.6.2 | The integer conversion from a Q format to int8 cut a result to 8 bits, so with an upper limit above 127, 200 came out as -56. |
| 0.6.3 | The sum of an int16 addition (`int16x8::QAdd`) could wrap, though only for parameters written by hand. |
| 0.6.3 | `ScheduledSampling` gave the prediction too often in a schedule of more than `usize::MAX / 1000` steps, which is 4,294,967 on a 32-bit processor. |
| 0.6.3 | In test-time adaptation the variance of a channel over a frame was 0 if its mean lay 2<sup>20</sup> or more from the value that the code measured from, and could be `i64::MIN` for very large deviations. |
| 0.6.3 | A palettized layer with a `table_stride` so large that a table's position is past the end of `usize` read an earlier table. |
| 0.6.3 | `GlibcRand` overflowed its position after about 4.3 billion draws on a 32-bit processor. |
| 0.7.0 | `QLearner` ignored every learning rate and discount in a format that has no 1, such as Q1.15, where its 1 was -1. It no longer compiles there. |
| 0.7.0 | The conversions through `f32` rounded a few values wrongly, and so did the steps of int8 training with floating-point deltas: the largest number below one half went to 1, and large odd numbers (in `f32`, from 2<sup>23</sup> to 2<sup>24</sup>) moved by one. |
| 0.7.0 | `build_mel_filterbank` cut the bands' starts and lengths to 16 bits for an FFT of more than 65,535 bins. Such a size no longer compiles. |
| 0.8.0 | `QDetectionPostProcess::boxes_always_valid` said that every box is valid for an anchor whose center is a NaN, though every box of that anchor has a NaN in its corners. |

Most of these need unusual sizes, settings or values. Two do not: the far class of `PrototypeHead`, and the variance of 0 in test-time adaptation, which a layer with 40 inputs can reach.

The proofs also showed that an FFT of more than 2<sup>31</sup> values would leave out its last stages (since 0.5.0 it does not compile), and that a requantizer with a right shift above 31, which only one written by hand can have, gave 1 or -1 where tinymind (C++) gives 0 (0.6.0 gives 0 too).

Most of the sixteen came from writing or reading a contract, not from a proof that failed: a contract that holds only for some settings raises the question of what happens for the others. The proofs of 0.6.1 passed with the two faults that 0.6.2 fixes, because one contract left those settings out and the other described the wrong result as it was. Three more faults that 0.7.0 fixes were not found by the proofs, though all were in proved code: networks in Q1.15 or Q1.31 added their biases with the wrong sign, `QTemporalUncertainty` counted a change on every frame for a class above 65,535, and the periodic Hann window of one sample was 0 instead of 1. Their contracts, too, described the wrong result as it was. A fourth turned up while the last fault in the table was being fixed: `boxes_always_valid` could also say yes for a negative box size scale, though some boxes were then empty. Its proof held, because the contract asked for tables that rise, and with such a scale they fall. A proof shows that the code does what its contract says, not that the contract asks for enough.

## What the proofs do not say

- **They are of version 0.8.0.** They do not cover what changes after it, until the copy moves to a later version.
- **Returning at all is often not covered.** Most contracts say what a function returns if it returns; about a quarter of them also say that it never panics, or when it does, or that it ends. In that build an overflow in ordinary arithmetic or a bad index stops the program; code that asks for wrapping still wraps. That no panic is reachable in a release build of this crate, where overflow checks are off, is [checked in its CI]({{ site.baseurl }}/equivalence#how-it-is-checked) for the public functions, at the sizes that its test image builds.
- **Some contracts state only part of a result.**
- **They cover a copy.** It is compiled by Rattle for x86-64 Linux, not by rustc for your target. More than 90% of this crate's lines of code are in it unchanged. For 0.8.0, without comments and tests, 93% of them lose nothing, and 92% neither lose nor gain anything but a contract. A script changes about 2%, mostly constants that Rattle wants as functions. The rest was changed by hand, such as loops written another way for a proof, and some helper functions were added. [What Rattle needed](https://danmcleran.github.io/tinymind-rattle/what-rattle-needed) lists the changes. Nothing proves that they keep the behaviour; the same unit tests pass on both.
- **The sizes** that this crate checks when it compiles are checked there when the code runs.
- **Memory safe is not the same as right.** The whole copy is proved memory safe, but this crate forbids `unsafe` code, so rustc already checks most of that. What a function computes is proved only as far as its contract says.
- **Some results have no proof yet:** that some box can be empty if `QDetectionPostProcess::boxes_always_valid` says no, that a packed tree gives what the tree it was made from gives, how often Q-learning picks each action at random, that a `QNetwork`'s value is the one for the given state, and how near a sum of `f32` or `f64` deltas in `int8::train` is to the exact one.
- **Training follows the written formulas.** It is not proved that these are the derivatives of a loss, that training makes a model any better, or that nothing wraps while a head trains.
- **They rest on Rattle.** Its proofs assume that a [trusted base](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md) is correct. It is a research preview, unmaintained and not security audited, and lists known holes of its own. The proofs are not part of this crate's CI, and nothing here depends on them.

This crate has its own proofs too, which do run in its CI on the code as it is: the [Kani harnesses]({{ site.baseurl }}/equivalence#how-it-is-checked). And every ported path is [compared bit for bit with tinymind (C++)]({{ site.baseurl }}/equivalence).
