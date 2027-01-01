---
title: Proved with Rattle
layout: default
nav_order: 5
---

# Proved with Rattle

Tests check the inputs that someone thought of. A proof covers all of them. [tinymind-rattle](https://github.com/danmcleran/tinymind-rattle) builds a copy of this library with [Rattle](https://github.com/anthropics/rattle), a research-preview verified language from Anthropic. Rattle's compiler proves programs memory safe. On top of that, the project proves what the functions return or change. For version 0.10.0:

- **The whole copy is proved memory safe**, the parts of the standard library that it calls included. No input can make it read or write memory that it should not.
- **99% of the functions have a proved contract on what they return or change**, for every input that the contract allows. That is 1,342 of the copy's 1,361 functions, and every public one but `DenseParams::rust_source`, which writes text. The number does not say how much each contract says: some state everything about a result, a few only one property.
- **Every layer's `forward` and every training step of a network or head is proved to return without a panic**, under [stated conditions](#what-the-proofs-do-not-say), such as sizes that fit a machine word. An overflow counts as a panic there.
- **Both ways of rounding are covered.** The copy is built and proved twice, once rounding twice, as by default, and once rounding once, as with [`--cfg tinymind_single_rounding`]({{ site.baseurl }}/import#which-tflite-micro-build).
- **The work on the proofs found seventeen faults** that no test, fuzzer or comparison here had found. All are fixed, the last one in 0.9.0.

> Rattle accepted almost all of the crate unchanged: the copy keeps more than 90% of its lines of code as they are. The proofs cover that adapted copy, compiled for x86-64 Linux, and not this crate as rustc compiles it for your target. [What the proofs do not say](#what-the-proofs-do-not-say) has the details.

1. TOC
{:toc}

## What is proved

This table says what kind of thing is proved in each area. [What is proved](https://danmcleran.github.io/tinymind-rattle/what-is-proved) on the experiment's own site states every contract in full, with its conditions.

| Area | What the proofs cover |
|---|---|
| Fixed point | Q-format arithmetic and the square root, for any number of fractional bits. The results of `Tanh`, `Sigmoid` and the softmax's exponential |
| Conversions (`int8::bridge`) | Between int8, Q formats and floating point, with the rounding |
| Rescaling | The int8 and int16 requantizers, for any shift, in a crate built either way |
| Settings (the two `calibration` modules) | Which operations give each setting, in which order and with which rounding, up to the whole int8 layer that `build_dense` makes. Which values the builders refuse |
| Int8 layers | The outputs of dense, convolution, pooling, normalization, addition, embedding, softmax and other layers |
| Int4 and palettized layers | Their outputs |
| 16x8 layers | Their outputs, with 64-bit or 32-bit biases. The int16 softmax, sigmoid and tanh |
| Attention | The five int8 self-attention layers and the two cross-attention layers |
| Int8 recurrent layers | One step of the LSTM and GRU cells, the LSTM over a sequence, the SVDF and both state-space layers |
| Signals and audio | The int8 FFTs, log-mel spectrogram, MFCCs, band energies, window statistics and the micro_speech front end |
| Object detection | SSD: exactly the detections that a short definition gives. FOMO: exactly the groups of touching cells of one class |
| Scores | The anomaly scores and the k-means trainer. The uncertainty scores, for one answer and over a stream, with their thresholds |
| Weight blobs | The check accepts exactly the blobs whose header, layout, size and checksums are right, and otherwise gives the first error |
| Decision trees | Their results, and the check that every input, node, root and class they refer to exists |
| Q-learning | The best action, the update of a Q value, and that the learner only takes actions that the environment lists |
| Fine-tuning heads | The prediction and training step of `DenseHead`, and `PrototypeHead`, for any size |
| Networks | The forward pass and one training step of every network, with SGD, Adam or RMSprop, clipping and weight decay |
| On-device training (`int8::train`) | The deltas handed back by its layers and pools, and the steps of biases and weights, for any size |
| Test-time adaptation | The running statistics and the adapted parameters, for the three layers that it takes and any size |
| Refused settings | Which values the setters of a network, `new` of an optimizer or an uncertainty gate, and `fold_batch_norm` refuse. That a `SettingError` names the first wrong setting, and that a setter or `fold_batch_norm` then changes nothing |
| Random numbers | glibc's `rand`, for any number of draws, and the choice that `ScheduledSampling` makes |

### How close the results are to the real functions

These bounds hold for every input of the function, and for a logarithm for every input above 0. `n` is the number of inputs or classes, and `y` is the true share, from 0 to 1.

| Function | Format | Off by at most |
|---|---|---|
| `Tanh` | Q8.8 | 0.01 |
| | Q16.16 | 0.002 |
| `Sigmoid` | Q8.8 | 0.01 |
| | Q16.16 | 0.003 |
| The softmax's exponential, for inputs up to 0 | Q8.8 | 0.01 |
| | Q16.16 | 0.0025 |
| Softmax of `DenseHead`, each probability | Q8.8 | 0.01 (1 + `n` `y`) + 1/256 |
| | Q16.16 | 0.0025 (1 + `n` `y`) + 1/65536 |
| `int8::QSoftmax`, each share | int8 | 1/256, one step of its output |
| `int16x8::QSoftmax`, each share | int16 | (10 + 5 `n` `y`)/32768 |
| `int16x8::sigmoid_int16` | int16 | 2/32768 |
| `int16x8::tanh_int16` | int16 | 3.5/32768 |
| Base-2 logarithm of the log-mel spectrogram and the band energies | | 0.00018 |
| Base-2 logarithm of the micro_speech front end | | 0.0036 |
| Base-2 logarithm of the uncertainty scores | | 4/65536 |
| Sigmoid of the uncertainty scores | | 0.001 |

How to read it:

- **Two bounds grow with `n`:** those of `DenseHead`'s softmax and of the int16 softmax. For the int16 one, the reason is that TFLite's table stops at e⁻¹⁰.
- **The int8 and int16 functions are measured after rescaling.** The bounds take the rescaled input as it is. They do not say that the multiplier and shift fit your model, and that of the int16 softmax holds for multipliers that are not negative.
- **The int8 softmax** is covered for rows of 1 to 511 inputs, and the int16 one for 1 to 65,535. In the true softmax that the int8 one is compared with, inputs below `diff_min` count for nothing.

These are bounds for the functions in the table, not for the features, scores or layers that use them.

### Tables that are built on the host

Every entry of the tables of these four functions is within 0.501 of one step of the scaled real value, or held at 32,767 where that value is larger:

- `build_fft_twiddles`
- `build_signal_rfft_twiddles`
- `build_hann_window`, for more than one sample
- `build_dct_matrix`, for up to 65,536 bands and no more rows than bands

This holds for sizes up to 2<sup>32</sup> and for a math library as accurate as Rattle's contract asks.

### Sizes

Many layers are proved for any size that compiles, and not only for the sizes that a test uses. Some contracts have a limit of their own:

- **Average pools:** up to 2<sup>48</sup> values, far more than any model has.
- **16x8 layers with 32-bit biases** (`int16x8::acc32`): up to 2<sup>40</sup> products in a sum.
- **`NeuralNetwork`:** up to eight layers.
- **`DenseHead`'s sums:** up to 131,071 inputs in Q16.16.
- **FFTs:** every length that they accept. In the micro_speech front end, every power of two from 4 on.

### Sums at the end of their range

Where a sum stops at the end of its range, as most do, that is part of what is proved. An int8 dense, convolution, 4-bit or palettized layer, or a 16x8 layer with 32-bit biases, gives the exact sum plus the bias, held within 32 bits, then rescaled.

### Floating point

For `f32` and `f64`, the contracts of the networks and of `int8::train` say which operations are done, in which order, each rounded as IEEE 754 says. They leave this open:

- `tanh`, `exp` and similar functions are those of Rattle's own math library. The last bit may differ from your platform's.
- No contract says that a training step of a network never gives an infinity or a NaN.
- No contract says how near a sum of deltas in `int8::train` is to the exact one.
- For a setting of an `f32` or `f64` network, the contracts say which comparisons and which subtraction decide. That this refuses exactly what is out of range, infinite or a NaN is proved for the epsilon of `AdamFloat` and `RmsPropFloat`, not for the others.

`InferencePerceptron` and `InferenceElman` give the outputs of the networks they were made from, for `InferenceElman` at every step of a sequence that starts from zeros. In the Q formats, with `Linear`, `Relu`, `Tanh` or `Sigmoid`, this needs no assumption. For `f32` and `f64` it assumes that the same operands always give the same result.

### What is not claimed

- **Settings:** how close a setting is to the exact real number, but for the four tables above, or how close an int8 layer from `build_dense` comes to the one with real weights. Which argument a `CalibrationError` names, or which setting the error of `QLearner::new`.
- **Tables that you pass in:** that an interpolated int16 table, or a table of the LSTM and GRU cells, holds the function you mean.
- **The int8 softmax:** that its shares add up to 1. Each is rounded by itself.
- **Window statistics (`QTimeStats`):** that skewness and kurtosis are the nearest numbers. Their errors before the last rounding have proved bounds. The other statistics are rounded to nearest.
- **Detection:** that the results are TFLite Micro's. That a yes of `boxes_always_valid` rules out empty and non-finite boxes is proved only for tables that each rise or fall. Those of the two builders do, for scales far beyond the usual ones.
- **Scores:** that an anomaly score finds what is unusual, or that an uncertainty score tells a wrong answer from a right one.
- **Packed trees:** that the importer writes a packed tree that matches the plain one. The results are proved equal only for a valid packed tree and a plain tree that has the same splits and leaves and at least as many nodes.
- **First weights:** that they are drawn in tinymind (C++)'s order. The [comparisons here]({{ site.baseurl }}/equivalence) check that.
- **On-device training in Q formats:** anything about deltas that come in outside the range of their format.
- **Test-time adaptation:** that adapting makes a network's answers better. The measured variance is within 2/256 of the exact one, unless it is too large for an `i64` and held at `i64::MAX`.

## What the proofs found

| Fixed in | Fault |
|---|---|
| 0.4.9 | The sum of an average pool over a very large window or map could overflow its `i32` and give a wrong average. |
| 0.4.12 | The fine-tuning head's softmax gave wrong probabilities in a Q format when two logits were further apart than half its range (128 in Q8.8). Training on them moved the weights by wrong amounts. |
| 0.4.12 | With more than 127 classes in Q8.8, or 32,767 in Q16.16, the sum inside that softmax could wrap. Such a softmax no longer compiles. |
| 0.5.0 | `PrototypeHead` could pick a far class, since a large squared distance wrapped (in Q8.8 one difference of 11.4 was enough). It also moved a prototype away from an input more than half the range apart. |
| 0.5.0 | In the int8 softmax attention layers a score's sum could wrap with a projection wider than 33,025. The best match then got the lowest score. |
| 0.6.2 | `int16x8::sigmoid_int16` and `tanh_int16` gave wrong results for an input scale above about 2.67. |
| 0.6.2 | The integer conversion from a Q format to int8 cut a result to 8 bits. With an upper limit above 127, 200 came out as -56. |
| 0.6.3 | The sum of an int16 addition (`int16x8::QAdd`) could wrap, though only for parameters written by hand. |
| 0.6.3 | `ScheduledSampling` gave the prediction too often in a schedule of more than `usize::MAX / 1000` steps, which is 4,294,967 on a 32-bit processor. |
| 0.6.3 | In test-time adaptation the variance of a channel over a frame was 0 if its mean lay 2<sup>20</sup> or more from the value that the code measured from. For very large deviations it could be `i64::MIN`. |
| 0.6.3 | A palettized layer with a `table_stride` so large that a table's position is past the end of `usize` read an earlier table. |
| 0.6.3 | `GlibcRand` overflowed its position after about 4.3 billion draws on a 32-bit processor. |
| 0.7.0 | `QLearner` ignored every learning rate and discount in a format that has no 1, such as Q1.15. It no longer compiles there. |
| 0.7.0 | The conversions through `f32`, and the steps of int8 training with floating-point deltas, rounded a few values wrongly: the largest number below one half, and large odd numbers (in `f32`, from 2<sup>23</sup> to 2<sup>24</sup>). |
| 0.7.0 | `build_mel_filterbank` cut the bands' starts and lengths to 16 bits for an FFT of more than 65,535 bins. Such a size no longer compiles. |
| 0.8.0 | `QDetectionPostProcess::boxes_always_valid` said that every box is valid for an anchor whose center is a NaN. Every box of that anchor has a NaN in its corners. |
| 0.9.0 | With padding, the windowed pools accepted an input without rows or columns. They gave the lowest value for a maximum and 0 for an average. Such a pool no longer compiles. |

Most of these need unusual sizes, settings or values. Two do not: the far class of `PrototypeHead`, and the variance of 0 in test-time adaptation, which a layer with 40 inputs can reach.

The proofs also showed two more things:

- An FFT of more than 2<sup>31</sup> values would leave out its last stages. Since 0.5.0 it does not compile.
- A requantizer with a right shift above 31, which only one written by hand can have, gave 1 or -1 where tinymind (C++) gives 0. Since 0.6.0 it gives 0 too.

### How they were found, and what was missed

Most of the seventeen came from writing or reading a contract, not from a proof that failed. A contract that holds only for some settings raises the question of what happens for the others.

A proof can also pass over a fault. The proofs of 0.6.1 passed with the two faults that 0.6.2 fixes. One contract left those settings out, and the other described the wrong result as it was.

Four more faults were in proved code and were not found by the proofs. For the first three, fixed in 0.7.0, the contract described the wrong result as it was:

- Networks in Q1.15 or Q1.31 added their biases with the wrong sign.
- `QTemporalUncertainty` counted a change on every frame for a class above 65,535.
- The periodic Hann window of one sample was 0 instead of 1.
- `boxes_always_valid` could also say yes for a negative box size scale, though some boxes were then empty. Its proof held, because the contract asked for tables that rise, and with such a scale they fall. This turned up while the fault of 0.8.0 in the table was being fixed.

Moving the copy to 0.9.0 showed another gap. Since 0.9.0 this crate refuses a NaN as a learning rate or a discount. One line of the copy still had the old check, and its contract described that, so the proof passed. A unit test of this crate failed on the copy. After that, every line that is new in 0.9.0 and written another way in the copy was compared by hand.

A proof shows that the code does what its contract says. It does not show that the contract asks for enough.

## What the proofs do not say

- **They are of version 0.10.0**, whose code is that of the commit [`c8ac9d9f`](https://github.com/danmcleran/tinymind-rs/commit/c8ac9d9f). tinymind-rattle keeps them under the tag [`tinymind-rs-v0.10.0`](https://github.com/danmcleran/tinymind-rattle/tree/tinymind-rs-v0.10.0). They do not cover what changes after that, until the copy moves to a later version.
- **They cover a copy**, compiled by Rattle for x86-64 Linux and not by rustc for your target. [How the copy differs](#how-the-copy-differs) has the numbers.
- **A panic is ruled out only as far as a contract says so.** A contract on what a function returns does not by itself say that the function never panics. [When a panic is ruled out](#when-a-panic-is-ruled-out) has the numbers.
- **Some contracts state only part of a result.**
- **Sizes are checked at another time.** Those that this crate checks when it compiles are checked in the copy when the code runs.
- **Memory safe is not the same as right.** The whole copy is proved memory safe, but this crate forbids `unsafe` code, so rustc already checks most of that. What a function computes is proved only as far as its contract says.
- **Training follows the written formulas.** It is not proved that these are the derivatives of a loss, that training makes a model any better, or that nothing wraps while a head trains.
- **They rest on Rattle.** Its proofs assume that a [trusted base](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md) is correct. It is a research preview, unmaintained and not security audited, and lists known holes of its own.
- **They are not part of this crate's CI**, and nothing here depends on them.

Some results have no proof yet:

- that some box can be empty if `QDetectionPostProcess::boxes_always_valid` says no
- how often Q-learning picks each action at random
- that a `QNetwork`'s value is the one for the given state
- how near a sum of `f32` or `f64` deltas in `int8::train` is to the exact one
- that `from_f64` gives the nearest value of a Q format
- that a Q value prints the right digits; it is proved only that printing never panics

### When a panic is ruled out

The files with contracts hold 1,458 functions:

| What is proved about panics | Functions |
|---|---:|
| Never panics, whatever the arguments | 663 |
| Never panics if the operations of the types it is given don't, which is proved of those of the Q formats, `f32` and `f64` | 316 |
| A condition is stated, or only that it doesn't panic | 377 |
| Nothing | 102 |

The 102 are 97 declarations in traits, without code, three functions of `QNetwork` that call a function you pass to it, `DenseParams::rust_source`, and the conversion of a `CalibrationError` into an `io::Error`.

The main conditions:

- **A layer's `forward`:** mostly the sizes that this crate checks when it compiles. For some layers also that a row, a map or a filter is small enough for a `usize` to count it.
- **The int8 training steps with deltas in a Q format:** also a limit on how much one sum adds up, 2<sup>55</sup> products for a delta and 2<sup>24</sup> pixels for a weight.

[Which functions never panic](https://danmcleran.github.io/tinymind-rattle/what-is-proved#which-functions-never-panic) lists the conditions.

In that build an overflow in ordinary arithmetic or a bad index is a panic too. Code that asks for wrapping still wraps. For this crate itself, [a check in its CI]({{ site.baseurl }}/equivalence#no-reachable-panics) shows that no panic is reachable in a release build, where overflow checks are off. It covers the public functions that run on a device, at the sizes that its test image builds.

### How the copy differs

More than 90% of this crate's lines of code are in the copy unchanged. For that commit, without comments and tests:

- 92% of the lines lose nothing, and 91% neither lose nor gain anything but a contract.
- A script changes about 2.5%, mostly constants that Rattle wants as functions.
- The rest was changed by hand, such as loops written another way for a proof. Some helper functions were added.

Nothing proves that these changes keep the behaviour. The same unit tests pass on both. [What Rattle needed](https://danmcleran.github.io/tinymind-rattle/what-rattle-needed) lists the changes.

## The checks on the crate itself

This crate has its own proofs too, which run in its CI on the code as it is: the [Kani harnesses]({{ site.baseurl }}/equivalence#proofs-with-kani). And every ported path is [compared bit for bit with tinymind (C++)]({{ site.baseurl }}/equivalence).
