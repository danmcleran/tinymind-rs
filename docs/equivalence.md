---
title: Equivalence with tinymind (C++)
layout: default
parent: Reference
nav_order: 60.02
---

# Equivalence with tinymind (C++)

Every part of this crate that is ported from tinymind (C++) has to give the same bits as the C++. Results that are only close are not accepted. This page says what is compared, how, and what the comparisons and the other checks can and cannot tell you.

1. TOC
{:toc}

## What is compared

| What | How it is compared |
|---|---|
| **Examples** | 38 examples of tinymind (C++) are ported. The Rust example must write the same report and the same data files as the C++ one, byte for byte. |
| **Layers and networks** | Small programs run the C++ classes over many sizes, parameters and inputs, extreme ones included. The Rust types run the same cases, called *sweeps* here, and must give the same results. |
| **Training** | For networks and fine-tuning heads, every weight is compared after every training step, usually as a hash. |
| **Calibration** | The builders that turn real numbers into a layer's integer settings must give the same settings. |
| **Importers** | The same model goes through the importer here and through tinymind (C++)'s. The two generated programs must give the same outputs. 600 random models do this too, which join the operators in ways that nobody wrote down. About 435 of them are also compared with TensorFlow Lite's reference kernels or ONNX's reference evaluator, which share no code with either importer. Another 300 random models run in their streaming, trainable and adaptive forms. Each night all of this runs on new random models, and random PyTorch modules are compared with PyTorch itself. |
| **Fuzzing inputs** | The inputs that tinymind (C++)'s fuzzers have collected are replayed through both libraries. |

[`tests/README.md`](https://github.com/danmcleran/tinymind-rs/blob/master/tests/README.md) lists every test suite and the cases it covers. [What is ported]({{ site.baseurl }}/ported) lists the source files.

### Exceptions in the examples

Three of the 38 examples have output that is not compared as it stands:

- `vibration_anomaly` prints the size of a data structure, which differs between the two languages. That number is masked.
- `elman_vowels` leaves out the C++ example's Q4.4 network, because this crate has no 8-bit storage.
- `kws_cortex_m_int8` prints timings. Every tensor of the network is compared instead, with the report on its outputs.

Two examples, `anomaly` and `float_to_int8`, have no C++ counterpart. Their tests compare them with their own earlier output, which only shows that nothing has changed.

### What may differ

Integer and fixed-point code gives the same bits on every platform. These cases have limits:

- **`f64` networks** give the same bits as the C++ on a Linux machine with glibc, with the `std` feature. Both sides then call the same `tanh` and `exp`.
- **`f32` networks** do so as well, but the numbers depend on the glibc version, because glibc has changed its `tanhf` and `expf`. So the C++ and the Rust are run on the same machine and compared there.
- **The `f32` softmax of `DenseHead`** is not compared with the C++, for the same reason.
- **With the `libm` feature**, `tanh` and `exp` come from the `libm` crate. They can differ from glibc's in the last few bits.
- **Calibration** also uses the math library of the computer it runs on. Another platform can give a table entry that differs in its last bit.
- **An infinite range** is always refused by the calibration functions here. The C++ accepts an infinite bound on the wrong side of zero and takes it as zero.

The C++ is built without its SIMD code. Where floating point matters, it is also built with `-ffp-contract=off`, so that the compiler does not merge a multiplication and an addition into one rounding. Rust never does that.

### TensorFlow Lite Micro

The `tflite_*` examples also compare every output with one recorded from TensorFlow Lite Micro. This runs on every pull request.

The tests of the TFLite importer can run TensorFlow Lite Micro itself, if the `tflite-micro` Python package is installed. CI does not install it, so that part runs only on a developer's machine. It was run with a version that [rounds twice]({{ site.baseurl }}/import#which-tflite-micro-build) when it rescales, and with one that rounds once, for which this crate and the C++ are compiled that way.

One difference remains. Where a 32-bit sum in TensorFlow Lite Micro wraps, this crate and tinymind (C++) hold it at the end of the range, and the outputs then differ. The importer warns about 16x8 and SVDF layers where that can happen.

### One rounding or two

This crate and tinymind (C++) round twice when they rescale, and can be compiled to round once. The sweeps whose results depend on it, 20 of them, run a second time with one rounding on both sides. The output of the C++ is not stored for these: it is computed on every run.

## How a comparison works

**Live comparison.** `scripts/compare-with-cpp.sh` builds the C++ examples and the small C++ programs in `scripts/cpp/`, runs both sides and compares the results: 479 checks today. They include the data files and the Python code that this repository copies from tinymind (C++), which must still be the same.

**Golden tests.** The output of the C++ runs is stored in `tests/golden/`, and `cargo test --all-features` compares the Rust output with it. This needs no C++ compiler. Large files are stored as a hash.

Three rules keep the comparison honest:

- **Golden files come from the C++ build.** If they came from the Rust output, a test would only show that the crate agrees with itself.
- **The C++ version is pinned.** The file `TINYMIND_REF` names the commit of tinymind (C++) that the port was last checked against. CI uses exactly that commit.
- **The live comparison also checks the golden files.** They must still be what the C++ prints.

**Why the details matter.** A fixed-point multiplication cuts off the last bits, so `(a * b) * c` and `a * (b * c)` can differ in the last bit. One such bit early in training leads to different weights at the end. The port therefore keeps the order of operations of the C++. It even makes a random draw for a connection that is never used, because the C++ does.

## How it is checked

The comparison is one of several checks. Each finds something that the others can miss:

| Check | What it can find | What it cannot find |
|---|---|---|
| [Comparison](#how-a-comparison-works) | A difference from the C++ on the inputs of the examples and sweeps | A fault that both libraries have, or a difference on an input that no case uses |
| [Oracle](#arithmetic-oracle) | A wrong result of a single fixed-point operation | A mistake in how a layer combines operations |
| [Kani proofs](#proofs-with-kani) | Any input that breaks a stated property, such as "never panics" | A fault at a size that no proof uses, or in a property that nobody stated |
| [Fuzzing](#differential-fuzzing) | A difference, a panic or a hang on inputs that nobody thought of | Anything it did not happen to try |
| [Panic check](#no-reachable-panics) | Code that could panic in an optimized firmware build | Panics in debug builds, in host-only functions, or at sizes that it does not build |
| [Cortex-M runs](#on-cortex-m) | Arm code that computes something else than the desktop build | In the emulator, how long anything takes |

All of them but the fuzzing and the runs on real boards must pass before a pull request can be merged.

A fault that both libraries have needs a test of its own. For example, a poor default setting of an optimizer passes every comparison if both libraries use it. `tests/optimizers_learn.rs` therefore checks that the optimizers learn two small tasks, apart from the exceptions that their documentation names.

### Arithmetic oracle

The oracle compares every operation on Q-format numbers with an exact result computed in wider integers. It covers nine formats, with wrapping and saturating arithmetic and both roundings.

- **Q8.8:** every pair of operands, on every pull request.
- **The other formats:** edge values and a fixed random sample. A nightly job repeats the sample with new random numbers.

The full Q8.8 run keeps Rust's overflow checks on. An overflow that happens to give the right answer still fails.

### Proofs with Kani

[Kani](https://model-checking.github.io/kani/) checks a property for every possible input instead of a sample. The proofs in `src/kani_proofs/` run on every pull request. They show three kinds of things:

- **No panics.** The int8 and 16x8 layers, the recurrent networks, the trees, the signal processing and most of the other device code never panic, whatever their parameters and inputs are.
- **Exact arithmetic.** Addition, subtraction, multiplication and rescaling round, wrap or saturate exactly as specified. The sums inside dense and convolution layers are exact, or held at the end of the `i32` range.
- **Single properties.** For example, a slice copies the right window, and `tanh` never reads outside its table.

The proofs have limits:

- They use layers and networks of small, fixed sizes. For those sizes they cover every input.
- For the division of two Q-format numbers, Kani proves only that it never panics. That the result is right is left to the oracle.
- Most proofs about whole layers say that nothing panics, and not that the result is the intended one.

### Differential fuzzing

A fuzzer generates inputs and keeps those that reach new code. Here it runs the C++ and the Rust on the same input, in one program. A run fails if

- the results differ,
- a sanitizer reports undefined behaviour or a bad memory access in the C++,
- the Rust panics, with overflow checks on, or
- an input takes longer than 25 seconds.

There are fourteen harnesses. Six are tinymind (C++)'s own: the LSTM and GRU cells, the FFT, layer normalization, and two kinds of attention. Eight are written here. They cover most of the other int8 and 16x8 layers, weight files, the audio front ends, detection, training on the device, the fine-tuning heads and the trees.

The harnesses written here also run the Rust alone on inputs that the C++ does not allow. There it must still return a value and never panic.

These parts are not fuzzed: the sensor features, the state-space layers, batch normalization, the bridges between int8 and Q formats, the embedding and positional encoding, causal and cross-attention, the recurrent networks and Q-learning. The sweeps cover them.

The fuzzer runs every night, 30 minutes for each harness and three hours on Sundays. The inputs it has found then run again in 32-bit builds, because a length can overflow on a 32-bit processor and not on the desktop. On a pull request that changes the library it runs for one minute per harness. It does not block a merge, because a random search should not hold up unrelated work.

### No reachable panics

On a microcontroller a panic is a crash. `ci/panic-never` is a firmware program that calls the public functions that run on a device, and the generated example models. Its panic handler calls a function that does not exist. If the compiler leaves any path to a panic, the program does not link and CI fails.

It is built for Cortex-M0+ and Cortex-M4F, at three optimization levels. The functions of the `std` feature that prepare a model on the host are not part of it. A debug build still panics on an arithmetic overflow, as all Rust code does.

### On Cortex-M

CI runs the board programs in the QEMU emulator, on a Cortex-M4 and a Cortex-M0, at three optimization levels. The hash of every output must be the expected one. Most sweeps run there too and must reproduce the C++ results. So does the oracle's sample.

An emulator does not show how long code takes. Timings come from three real boards, where the same programs run and the same hashes must match. Those runs are started by hand and are not part of CI. [On-board results]({{ site.baseurl }}/benchmarks) has the figures.

### Lookup tables

The tables for `tanh`, `sigmoid` and `exp` are generated from tinymind (C++)'s source. CI generates them again and fails if they differ from the committed ones.

## What a planted defect shows

A check that always passes is worthless, and it looks the same as a good one. So a new check is trusted only after it has failed on a defect that was put into the code on purpose. Examples are a multiplication that rounds where it should cut off, or a table lookup without its limit.

This shows that the check runs, looks at the right code and can fail. It does not show that the check finds every defect of that kind. For example, two planted defects passed the replay of the stored fuzzing inputs. The fuzzer found them within seconds once it searched for new ones.

## Compare with the C++ yourself

```bash
PYTHON=<your python> scripts/compare-with-cpp.sh                  # everything
PYTHON=<your python> scripts/compare-with-cpp.sh networks trees   # only these groups
```

The groups are `examples`, `networks`, `int8_blocks`, `int8_layers`, `int8_signal`, `single_rounding`, `pytorch`, `onnx`, `onnx_examples`, `tflite` and `trees`. Each comparison prints a line that says `IDENTICAL` or `DIFFERENT`.

The script needs:

- `g++`, on Linux with glibc
- a checkout of tinymind (C++) in `../tinymind`, or where `TINYMIND_DIR` says, at the commit in `TINYMIND_REF`
- a Python with numpy and `scikit-learn==1.9.1`, for example in a virtual environment. Another version of scikit-learn may train other trees, which then differ.

A full run needs these packages too:

| Package | What it is for | Without it |
|---|---|---|
| `onnx` | The ONNX importer | The run fails |
| `tflite==2.18.0`, `flatbuffers==25.12.19`, `ai-edge-litert==2.3.0` | The TFLite importer and translator, which download the MLPerf Tiny models once | The run fails |
| `xgboost-cpu==3.4.1`, `lightgbm==4.7.0` | More models for the tree importer | Those models are skipped |
| `tflite-micro==0.dev20261214014540` (Python 3.12) | The TFLite importer against TensorFlow Lite Micro itself. For a later build, which rounds once, run `test_import_tflite.py --single-rounding` by itself | That comparison is skipped |

The other checks have commands of their own:

| Check | Command | It needs |
|---|---|---|
| Golden tests and sweeps | `cargo test --all-features` | Rust 1.88 or later for all suites |
| Kani proofs | `scripts/kani.sh` | Kani, and a machine with 16 GB of memory |
| Fuzzing | `scripts/fuzz-diff.sh layers 60` (harness, seconds) | clang, tinymind (C++) |
| Cortex-M in QEMU | `scripts/qemu-bench.sh` | `qemu-system-arm`, the two Arm targets of Rust, tinymind (C++) |

## An experiment with Rattle

Separately from these checks, [tinymind-rattle](https://github.com/danmcleran/tinymind-rattle) builds an adapted copy of this crate with [Rattle](https://github.com/anthropics/rattle), a research-preview verified language from Anthropic. The copy is of version 0.10.0, compiled for x86-64 Linux. More than 90% of its lines of code are unchanged.

- The whole copy is proved memory safe.
- 99% of its functions have a proved contract on what they return or change, for every input that the contract allows.
- Every layer's `forward` and every training step of a network or head is proved to return without a panic, under stated conditions.

The work on the proofs found seventeen faults that none of the checks above had found. All are fixed. The proofs are not part of this crate's CI. [Proved with Rattle]({{ site.baseurl }}/rattle) says what they cover, what they found and what they do not say.
