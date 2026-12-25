---
title: On-board results
layout: default
nav_order: 34
---

# On-board results

The crate has been run on three microcontroller boards, with the same boards, clocks, timing method, model weights and test samples as tinymind (C++)'s own [framework comparison](https://danmcleran.github.io/tinymind/benchmarks.html), and with compiler settings matched to its build (see [Build settings](#build-settings)), so the numbers sit next to the tinymind (C++) ones.

| Board | Core | Clock |
|---|---|---|
| NUCLEO-F411RE | Cortex-M4F | 100 MHz |
| NUCLEO-L031K6 | Cortex-M0+ (no DSP extension, no hardware divide; 32 KB flash, 8 KB RAM) | 32 MHz |
| NUCLEO-H753ZI | Cortex-M7 (double-precision FPU, caches on, data in 128 KB tightly coupled RAM) | 400 MHz |

Each workload section below gives the figures of all three boards, with tinymind (C++)'s on the same board beside them wherever its benchmark measures the workload. [Cortex-M7 (NUCLEO-H753ZI)](#cortex-m7-nucleo-h753zi), right after the exactness table, summarizes the H753's.

The Rust figures on this page were measured with Rust 1.100.0 (LLVM 23.1.5) on 2026-11-14, the real-input FFT's on 2026-11-15, the log-mel and anomaly-score figures on 2026-11-25, the streaming wake word figures on 2026-11-28, and the digits and MobileNetV3 figures on 2026-12-01, with the same compiler. On 2026-12-12 every default workload ran again on the F411 and the L031, and the MLPerf models on the F411, with the same compiler: all but a few figures were unchanged to the cycle, and those few (on the F411 the features, the blob-bound digits, the MobileNetV3 and the training `forward`; the FFT on both boards) moved by under 2% and carry that day's figure. Every H753 figure was measured on 2026-12-13, in one run with the same compiler, every hash matching, except the sensor-feature and fault-classifier figures: those were measured on all three boards on 2026-12-19, as was the M0+'s full-covariance Gaussian score. The autoencoder was measured on all three boards on 2026-12-19, and the figures that the dense layers' four-row loop changes were measured again that day on the F411 and the H753: the MLP, the int8 and the blob-bound digits CNN, the MobileNetV3, test-time adaptation, the training `forward` and, on the H753, the wake word's `step`.

## Exactness

| Check | F411 | L031 | H753 |
|---|---|---|---|
| int8 digits MLP: output hash over every test sample equals tinymind (C++)'s | match | match | match |
| xor training, Q16.16: all 20,000 steps equal the golden trajectory | match | match | match |
| xor training, Q8.8: all 20,000 steps equal the golden trajectory | match | match | match |
| anomaly detection: training and every decision equal the host run | match | match | match |
| imported decision trees: every score and class on the 54 Wine samples equals the host run | match | match | match |
| int8 KWS-shaped CNN (convolutions): output hash equals tinymind (C++)'s | match | match | match |
| 256-point FFT, forward transform: spectrum hash equals tinymind (C++)'s | match | match | match |
| 256-point real-input FFT: spectrum hash equals tinymind (C++)'s | match | match | match |
| fine-tuning heads: a dense training step and prediction, a prototype update and prediction, and a whole adaptation: hashes equal tinymind (C++)'s | match | match | match |
| log-mel frame, MFCCs, k-means, Gaussian and full-covariance Gaussian anomaly scores, k-means learning: hashes equal tinymind (C++)'s | match | match | match |
| sensor features and fault classifiers: hashes equal tinymind (C++)'s | match | match | match |
| autoencoder generated from TFLite, its output and its reconstruction error: hashes equal tinymind (C++)'s | match | match | match |
| digits CNN generated from ONNX, int8, int4, palettized and 16x8, and int8 bound from its weight blob: hashes equal tinymind (C++)'s | match | match | match |
| MobileNetV3 generated from TFLite: output hash equals TFLite Micro's | match | does not fit | match |
| test-time adaptation of the digits CNN: targets calibrated on the board and adapted outputs equal tinymind (C++)'s | match | match (targets from the host) | match |
| detection post-processing, 192 anchors, fast and regular NMS: hashes equal tinymind (C++)'s | match | match | match |
| detection post-processing, SSD MobileNet v1 shape (1,917 anchors x 90 classes): hash equals tinymind (C++)'s | match | does not fit | match |
| on-device training of the digits CNN, six methods with `f32` and Q12.20 deltas: the trained model's hashes equal tinymind (C++)'s | match | biases only (the others do not fit its RAM) | match |
| MLPerf Tiny keyword spotting (DS-CNN), translated from TFLite: output hash equals tinymind (C++)'s and TFLite's | match | does not fit | match |
| MLPerf Tiny image classification (ResNet-8), translated from TFLite: output hash equals tinymind (C++)'s and TFLite's | match | does not fit | match |
| MLPerf Tiny streaming wake word, imported from TFLite, whole window and one frame per `step`: output hash equals tinymind (C++)'s | match | does not fit | match |
| TFLite Micro person detection, imported from TFLite, default, `overlap="all"` and row-streamed arena plans: output hash equals tinymind (C++)'s | match | does not fit | match |

The int8 MLP is tinymind (C++)'s 64-32-16-10 digits classifier with per-channel requantizers (`QDensePerChannel`). tinymind (C++) and TensorFlow Lite for Microcontrollers produce the same output hash on these boards, so the Rust port matches both. For training, the board hashes the exact bytes of the weight trajectory the xor example writes, every weight after every step.

## Cortex-M7 (NUCLEO-H753ZI)

The same images on a NUCLEO-H753ZI (Cortex-M7 with a double-precision FPU, 400 MHz, instruction and data caches on, data and stack in its 128 KB tightly coupled RAM), built for the Cortex-M7 (`-C target-cpu=cortex-m7`) at `opt-level = 3`, with every loop aligned to 16 bytes as on the F411. Every output hash in the [Exactness](#exactness) table matches there too, the MLPerf models included, and so does every test sweep, in two images (1.45 and 0.85 MB of flash; run again on 2026-12-19). tinymind (C++)'s figures are its own `-O3` builds for the same board (gcc 13.2.1 for the Cortex-M7 with its double-precision FPU, the same clock, caches and memory); the F411 column is this crate's, from the sections below. The H753's timings do not depend on where the code lands in flash: moving all of it by 4, 8 and 12 bytes changed no figure by more than 0.03%.

| Median cycles | H753 | H753, tinymind (C++) | H753, tinymind (C++) +SMLAD | F411 |
|---|---:|---:|---:|---:|
| int8 digits MLP | **5,665** (14.2 µs) | 7,483 | 4,850 | 14,257 |
| int8 KWS-shaped CNN | **92,690** | 114,267 | 104,839 | 189,015 |
| digits CNN from ONNX, int8 | **140,823** (352 µs) | 130,357 | 99,395 | 283,006 |
| autoencoder from TFLite | **15,585** (39 µs) | 20,117 | 12,923 | 38,171 |
| MobileNetV3 from TFLite | **652,839** (1.63 ms) | 786,761 | 563,631 | 1,249,498 |
| MLPerf DS-CNN | **5,190,669** (13.0 ms) | 6,454,845 | 4,567,546 | 10,806,923 |
| MLPerf ResNet-8 | **26,256,992** (65.6 ms) | 26,941,550 | 17,140,872 | 58,755,508 |
| MLPerf streaming wake word, one frame per `step` | **142,060** | 147,976 | 105,810 | 274,092 |
| person detection from TFLite, default plan | **15,788,218** (39.5 ms) | 16,678,296 | 13,710,880 | 32,066,794 |
| detection, SSD shape | **2,392,415** | 2,399,863 | - | 4,873,167 |
| log-mel frame | **21,354** | 22,968 | - | 43,635 |
| 256-point FFT / real-input FFT | **25,301** / **12,465** | 27,117 / 12,969 | - | 41,989 / 23,083 |

Most workloads take about half the F411's cycles. Against tinymind (C++)'s portable build the Rust takes fewer cycles on the MLP (24% fewer), the autoencoder (23%), the KWS-shaped network (19%), the DS-CNN (20%), ResNet-8 (3%), the MobileNetV3 (17%), person detection (5%) and the streaming wake word's step (4%); the C++ takes fewer on the digits CNN from ONNX (7% fewer than the Rust in int8, 5% to 20% in the 16x8, int4 and palettized forms), and detection is level: on this core both sides run `double` arithmetic in hardware. The C++'s SMLAD build is faster on every model but the KWS-shaped network. One kind of workload gains less from the M7, in both languages: most `f32`-delta training backward passes take about as many cycles as on the F411. For the dense head the Rust's backward takes 11% (`f32`) and 13% (Q12.20) more cycles than the C++'s. Each workload's H753 figures are in its section below, and every one, with the build settings compared, is in `bench/README.md`.

On this core `target-cpu=cortex-m7` beats every other setting measured, the scheduler included (see [Settings for your own build](#settings-for-your-own-build)), and `opt-level = "s"` costs from 2% (the FFT) to 3.4 times the cycles (the KWS-shaped CNN); the table for every workload at 3, `"s"` and `"z"` is in `bench/README.md`.

## int8 MLP

Cycles are the median of 33 warm inferences; code + weights excludes the harness and the test data; RAM is static data plus peak stack above the harness's own. Every tinymind (C++) and TFLM figure on this page is from tinymind (C++)'s `-O3` builds, from its results at commit `b082c67` (v26.2; the sensor-feature and fault-classifier figures at `d122c96`, v27.0, the autoencoder's at `e341404`, v28.0). Its TFLM is from 2026-10-12, when TFLM still [rounded twice by default]({{ site.baseurl }}/int8#which-tflite-micro-build). v26.2 re-measured every board after faster one-channel stem convolutions; since v26.1 its #388 had also sped up the portable dense, pointwise and strided depthwise kernels. The L031's `f32` training is at `-O2`, as tinymind (C++) measures it. Its summary reports list RAM as the larger of its `-O2` and `-O3` builds, so the RAM figures here are recomputed from the `-O3` raw results.

**Cortex-M4F (F411, 360 test samples, 96.11% accuracy)**

| | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **14,257** | **143 µs** | **7,932 B** | **76 B** |
| tinymind (C++), scalar | 13,464 | 135 µs | 9,352 B | 124 B |
| tinymind (C++), +SMLAD | 9,664 | 97 µs | 7,676 B | 180 B |
| TFLM int8 (CMSIS-NN) | 14,030 | 140 µs | 40,624 B | 2,600 B |
| TFLM int8 (reference kernels) | 31,411 | 314 µs | 29,552 B | 2,132 B |

**Cortex-M0+ (L031, first 32 test samples, 96.88% accuracy)**

| | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **35,577** | **1.11 ms** | **5,940 B** | **232 B** |
| tinymind (C++) | 32,644 | 1.02 ms | 6,136 B | 224 B |
| TFLM (any build) | does not fit in 32 KB | – | 38.3–50.0 KB | – |
| emlearn float32 (software float) | 707,113 | 22.1 ms | 18,988 B | 972 B |

**Cortex-M7 (H753, 360 test samples, 96.11% accuracy)**

| | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **5,665** | **14.2 µs** | **7,868 B** | **8 B** |
| tinymind (C++), scalar | 7,483 | 18.7 µs | 9,884 B | 124 B |
| tinymind (C++), +SMLAD | 4,850 | 12.1 µs | 8,040 B | 176 B |
| TFLM int8 (CMSIS-NN) | 7,677 | 19.2 µs | 38,196 B | 2,600 B |
| TFLM int8 (reference kernels) | 16,114 | 40.3 µs | 27,092 B | 2,124 B |

The same Rust code measured 36,620 cycles in a second image whose extra code moves it in flash; with one flash wait state the M0+ is sensitive to code placement, which tinymind (C++) also observed.

## int8 convolutions: a KWS-shaped CNN

tinymind (C++)'s keyword-spotting shaped benchmark network: a 20x20x1 input, a 3x3 convolution with 8 filters, 2x2 max pooling, a 3x3 depthwise and an 8-to-16 pointwise convolution, global average pooling and a 16-to-10 dense head, with per-channel requantizers and random weights. Same weights and inputs as the C++ benchmark; the output hash over its 8 test inputs equals tinymind (C++)'s and TFLM's on both boards.

| | F411 (100 MHz) | L031 (32 MHz) | H753 (400 MHz) |
|---|---:|---:|---:|
| **tinymind-rs**, cycles | **189,015** (1.89 ms) | **649,090** (20.3 ms) | **92,690** (232 µs) |
| tinymind (C++) scalar, `-O3` | 178,691 | 711,057 | 114,267 |
| tinymind (C++) +SMLAD, `-O3` | 166,194 | – (no SMLAD on the M0+) | 104,839 |
| TFLM int8 (CMSIS-NN), `-O3` | 576,368 | does not fit in 32 KB | 363,757 |
| **tinymind-rs**, code + weights / RAM | **8,072 B / 4,420 B** | **8,096 B / 4,592 B** | **7,964 B / 4,368 B** |
| tinymind (C++) scalar `-O3`, flash / RAM | 10,808 B / 5,120 B | 8,148 B / 5,588 B | 11,048 B / 5,124 B |
| tinymind-rs at `opt-level = "s"`, cycles / code + weights | 537,193 / 4,372 B | 1,181,849 / 4,128 B | 311,376 / 4,388 B |

Per layer (cycles, each layer timed separately; C++ scalar `-O3` in brackets):

| Layer | F411 | L031 | H753 |
|---|---:|---:|---:|
| conv 3x3, 8 filters | 98,406 (109,339) | 400,956 (480,397) | 52,116 (67,333) |
| max pool 2x2 | 9,446 (10,157) | 19,210 (24,921) | 5,740 (6,518) |
| depthwise 3x3 | 22,061 (20,668) | 69,218 (72,544) | 10,290 (14,294) |
| pointwise 8 -> 16 | 43,652 (35,710) | 138,649 (127,511) | 23,467 (24,422) |
| global average pool | 2,583 (2,281) | 4,704 (5,756) | 1,018 (1,187) |
| dense 16 -> 10 | 1,601 (1,057) | 3,347 (2,696) | 807 (1,099) |

The Rust port takes 6% more cycles than tinymind (C++)'s portable build on the M4F, 9% fewer on the M0+ and 19% fewer on the M7; it is 14% behind its SMLAD build on the M4F without SIMD, and 12% ahead of it on the M7, where every layer takes fewer cycles than the C++'s portable build. Since v26.2 tinymind (C++)'s stem convolution computes four outputs at a time straight from the input rows (not on the M0+), yet the Rust stem still takes fewer cycles on every board (10% fewer on the M4F, 17% on the M0+, 23% on the M7); on the M4F the Rust's depthwise, pointwise and dense layers take more cycles than the C++'s. It uses less RAM and, since tinymind (C++)'s faster stem, pointwise and dense kernels grew its code, less flash than the C++'s at `-O3`: 25% less on the M4F, 28% less on the M7 and 0.6% less on the M0+; at `opt-level = "s"` the network fits in 4.1-4.4 KB but runs 1.8-3.4x slower (3.4x on the M7). The stem convolution gathers each window once and runs its filters in pairs; pointwise runs filter by filter, two pixels at a time, and depthwise channel by channel, with the weights, folded bias and prepared requantizer held across the pixels.

## MLPerf Tiny keyword spotting (DS-CNN)

The MLPerf Tiny keyword-spotting reference model (49x10 MFCC input, a 10x4 convolution, four depthwise-separable blocks, global average pooling, a 12-way softmax), translated from its int8 `.tflite` by the TFLite translator (`tools/import_tflite/tflite_translator.py`). The output hash over 8 seeded random inputs equals tinymind (C++)'s, which TFLite's reference kernels also produce. C++ and TFLM figures are tinymind (C++)'s, measured on the same board. These are not MLPerf results: there is no accuracy run or energy measurement, and MLCommons has not verified them.

| F411, 100 MHz | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **10,806,923** | **108.1 ms** | **46,952 B** | **16,812 B** |
| tinymind (C++), scalar | 11,640,086 | 116.4 ms | 53,352 B | 17,256 B |
| tinymind (C++), +SMLAD | 7,970,167 | 79.7 ms | 53,416 B | 17,268 B |
| TFLM int8 (CMSIS-NN) | 9,583,099 | 95.8 ms | 148,864 B | 24,288 B |
| TFLM int8 (reference kernels) | 67,484,238 | 674.8 ms | 101,944 B | 23,764 B |

| H753, 400 MHz | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **5,190,669** | **13.0 ms** | **47,324 B** | **16,768 B** |
| tinymind (C++), scalar | 6,454,845 | 16.1 ms | 53,748 B | 17,252 B |
| tinymind (C++), +SMLAD | 4,567,546 | 11.4 ms | 54,356 B | 17,300 B |
| TFLM int8 (CMSIS-NN) | 5,506,628 | 13.8 ms | 143,956 B | 24,280 B |
| TFLM int8 (reference kernels) | 37,921,766 | 94.8 ms | 99,372 B | 23,748 B |

The Rust model takes 7% fewer cycles than tinymind (C++)'s portable build on the M4F and 20% fewer on the M7, in less flash and RAM; tinymind (C++)'s SMLAD build and TFLM with CMSIS-NN are faster on the M4F, and on the M7 the Rust takes 6% fewer cycles than TFLM with CMSIS-NN and 14% more than the SMLAD build. Most of its time is the four 64-channel pointwise layers, which run two filters at two pixels at a time, so each loaded value serves two products; they run in 8-bit and do not reach `SMLAD`, so the parallel-DSP option below does not change this model.

## MLPerf Tiny image classification (ResNet-8)

The MLPerf Tiny image-classification reference model (32x32x3 CIFAR-10 input, a 3x3 convolution, three residual blocks of 3x3 convolutions with 16, 32 and 64 channels, the last two with a strided 1x1 shortcut, global average pooling, a 10-way softmax), translated the same way; its three residual additions run on `QAdd`. Same method and caveats as above.

| F411, 100 MHz | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **58,755,508** | **587.6 ms** | **128,160 B** | **57,428 B** |
| tinymind-rs, `-C llvm-args=-arm-parallel-dsp-load-limit=512` | 38,519,503 | 385.2 ms | 123,216 B | 57,428 B |
| tinymind (C++), scalar | 49,285,640 | 492.9 ms | 111,388 B | 54,356 B |
| tinymind (C++), +SMLAD | 26,373,751 | 263.7 ms | 112,884 B | 54,440 B |
| TFLM int8 (CMSIS-NN) | 37,372,049 | 373.7 ms | 191,212 B | 56,464 B |
| TFLM int8 (reference kernels) | 191,555,451 | 1,915.6 ms | 155,412 B | 55,372 B |

| H753, 400 MHz | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **26,256,992** | **65.6 ms** | **126,500 B** | **57,376 B** |
| tinymind-rs, `-C llvm-args=-arm-parallel-dsp-load-limit=512` | 24,364,332 | 60.9 ms | 121,636 B | 57,368 B |
| tinymind (C++), scalar | 26,941,550 | 67.4 ms | 112,052 B | 54,376 B |
| tinymind (C++), +SMLAD | 17,140,872 | 42.9 ms | 117,160 B | 54,424 B |
| TFLM int8 (CMSIS-NN) | 21,285,012 | 53.2 ms | 186,692 B | 56,456 B |
| TFLM int8 (reference kernels) | 109,333,156 | 273.3 ms | 152,780 B | 55,380 B |

The Rust model takes 19% more cycles than tinymind (C++)'s portable build on the M4F and 3% fewer on the M7, in 15% more flash and 6% more RAM on the M4F. Its convolutions over several input channels widen the input rows and each filter's weights to 16 bits and add products in pairs, and its residual additions look each input's rescaling up in a 256-entry table. The translator plans one byte arena for the feature maps, as tinymind (C++) does (49,152 B), and views it as typed tensors without `unsafe`.

On cores with the DSP extension (Cortex-M4, M7, M33), LLVM can turn those pairs of 16-bit products into `SMLAD`, the instruction behind tinymind (C++)'s +SMLAD build, from plain Rust: no intrinsics, no nightly, no `unsafe`. By default it gives up on long unrolled sums; building with `-C llvm-args=-arm-parallel-dsp-load-limit=512` (in `.cargo/config.toml`) lets it pair them, and the model then takes 38.5M cycles, 22% fewer than the portable C++ but still 1.46 times tinymind (C++)'s +SMLAD build, which also reads four int8 values per load. On the M7 the same option takes 7% off (24.4M cycles, 1.42 times the +SMLAD build's 17.1M). That option is an LLVM internal setting, not a stable Rust one, and only this model's convolutions use it so far: it leaves the KWS-shaped network, the DS-CNN and person detection unchanged on both cores.


## On-device training

The xor network (2-4-1, tanh hidden, sigmoid output, SGD with momentum), trained on the board:

| | F411 Q16.16 | F411 Q8.8 | L031 Q16.16 | L031 Q8.8 | H753 Q16.16 | H753 Q8.8 |
|---|---:|---:|---:|---:|---:|---:|
| Cycles per training step | 1,241 | 483 | 5,956 | 3,057 | 689 | 310 |
| Time per step | 12.4 µs | 4.8 µs | 186 µs | 96 µs | 1.7 µs | 0.8 µs |
| Inference cycles | 1,104 | 368 | 4,134 | 1,572 | 618 | 260 |

Cycles per step are averages over all 20,000 steps. The example skips training while its error is within the fixed-point zero tolerance, and both networks solve XOR within about 2,000 steps (see the [XOR example]({{ site.baseurl }}/xor)). Inference time depends on where the activations fall in the tanh and sigmoid tables, so it moves with the trained weights.

## Anomaly detection, trained on the device

The [anomaly-detection example]({{ site.baseurl }}/anomaly) on the boards: an 8-4-8 Q16.16 autoencoder trains for 3,000 steps on the device, then screens 512 windows. Its report and hash (every trained weight and every score) match the host run on both boards.

| | F411 | L031 | H753 |
|---|---:|---:|---:|
| Training, 3,000 steps (signal generation included) | 0.27 s | 4.5 s | 29 ms |
| One training step | 8,430 cycles | 38,712 cycles | 3,627 cycles |
| One detection | 1,556 cycles | 8,182 cycles | 765 cycles |

## Log-mel front end and anomaly scores

tinymind (C++)'s on-board features benchmark: one 256-sample log-mel frame (32 bands) and its 13 MFCCs, k-means, Gaussian and full-covariance Gaussian anomaly scores over 32 int8 features, and one step of the k-means trainer that learns on the device, on tinymind (C++)'s synthetic inputs and tables; every hash matches tinymind (C++)'s. tinymind (C++)'s figures come from its own benchmark (gcc `-O3`). Measured 2026-12-13, the M0+'s full-covariance Gaussian 2026-12-19 (Rust 1.100.0).

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| Log-mel frame, 256 samples to 32 bands | 43,635 (436 µs) | **39,086** | 156,410 (4.89 ms) | **131,239** | **21,354** (53 µs) | 22,968 |
| 13 MFCCs from 32 bands | **2,449** | 2,742 | 34,650 | **33,567** | **1,009** | 1,184 |
| k-means score, 32 features, 8 clusters | 3,718 | **3,559** | 24,672 | **23,570** | **1,736** | 2,026 |
| Gaussian score, 32 features, 4 components | **1,786** | 1,964 | **12,170** | 12,435 | **783** | 1,022 |
| Full-covariance Gaussian score, 32 features, 1 component | **5,334** | 5,686 | **9,826** | 12,153 | 2,501 | **2,463** |
| k-means learning step | **2,509** | 2,930 | **11,450** | 25,550 | **1,274** | 2,058 |

A frame every 128 samples at 3.2 kHz leaves 40 ms: the front end takes about 0.5 ms of it on the M4F and 4.9 ms on the M0+, and scoring or learning a frame under 1 ms on either. The log-mel frame takes 12% (M4F) and 19% (M0+) more cycles than the C++, which since v26.1 forms the pre-emphasized sample in 32 bits as the Rust does, the MFCCs 11% fewer on the M4F and 3% more on the M0+, the k-means score 4 to 5% more, and the full-covariance Gaussian 6% (M4F) and 19% (M0+) fewer. The learning step takes 14% fewer cycles than the C++ on the M4F and 55% fewer on the M0+: each distance term is at most 65,535, so the M0+ squares it in one 32-bit multiply, where a 64-bit product is a library call. On the M7 the Rust takes fewer cycles than the C++ on every row but the full-covariance Gaussian (2% more): the log-mel frame 7% fewer, the MFCCs 15%, the k-means score 14%, and the learning step 38%. At opt-level 3 LLVM unrolls the MFCCs' and the learning step's loops completely, which costs flash: the whole workload adds 21 KB to the F411 image, and on the L031 it is run as two images of 12 KB and 11 KB over the baseline. The details are in [`bench/README.md`](https://github.com/danmcleran/tinymind-rs/tree/master/bench).

## Sensor features and fault classifiers

tinymind (C++)'s on-board faults benchmark: the front ends and classifiers of the [vibration fault example]({{ site.baseurl }}/vibration-faults), on tinymind (C++)'s synthetic frames and tables; every hash matches tinymind (C++)'s. A classifier maps its features to int8 and scores one full-covariance Gaussian per condition. tinymind (C++)'s figures come from its own benchmark at v27.0 (gcc `-O3`). Measured 2026-12-19 (Rust 1.100.0).

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| Log-mel frame, 256 samples to 32 bands, no pre-emphasis | 43,637 | **39,322** | 156,328 | **130,800** | **21,346** | 22,568 |
| Log-mel frame, 256 samples to 8 bands | 40,012 | **36,947** | 143,801 | **122,102** | **19,856** | 21,269 |
| `QBandEnergies`, 256 samples to 8 bands and the spectral summary | 35,603 | **35,077** | 79,417 | **75,866** | **18,589** | 20,702 |
| `QTimeStats`, 256 samples | **13,465** | 16,341 | **40,343** | 45,542 | **8,141** | 10,418 |
| Fault classifier, 9 features, 4 conditions | 3,071 | **2,451** | 7,591 | **6,641** | 1,716 | **1,438** |
| Fault classifier, 32 features, 4 conditions | **22,230** | 29,312 | **43,463** | 49,807 | **10,408** | 12,888 |

The 8 rectangular bands with their classifier take 87,008 cycles on the M0+, 2.7 ms of the 40 ms between frames and 44% less than the 32 log-mel bands alone: the bands only add, where the mel filters' weighted sums need 64-bit products. `QTimeStats` takes 18% (M4F), 11% (M0+) and 22% (M7) fewer cycles than the C++, and the 32-feature classifier 24%, 13% and 19% fewer. The 9-feature classifier takes 14% to 25% more, and on the M4F and the M0+ the log-mel frames take 8% to 20% more and the bands 2% to 5% more; on the M7 all three front ends take fewer. Two changes came out of these measurements: the bands' spectral centroid is now formed from running totals instead of a 64-bit product per bin (92,439 to 79,417 cycles on the M0+, and faster on the other two cores), and the full-covariance Gaussian squares in 32-bit products on ARMv6-M (the 9-feature classifier 9,843 to 7,591). The whole image overflows the L031's 32 KB at opt-level 3, where it is run as two images.

## Autoencoder and its reconstruction error

tinymind (C++)'s on-board autoencoder benchmark: the model of the [autoencoder example]({{ site.baseurl }}/tflite-autoencoder-digits) (four dense layers and a sigmoid, 6,912 weights, a 112-byte arena) and the anomaly score of its output; every hash matches tinymind (C++)'s. tinymind (C++)'s figures come from its own benchmark at v28.0 (gcc `-O3`). Measured 2026-12-19 (Rust 1.100.0).

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| Autoencoder, 64-48-8-48-64 | 38,171 | **37,309** | 95,502 | **94,010** | **15,585** | 20,117 |
| Reconstruction error, 64 values | **1,014** | 1,203 | 2,244 | **2,209** | **530** | 1,026 |

Scoring an image costs 2% to 4% of running the model. tinymind (C++)'s Arm DSP build runs the model in 25,271 cycles on the M4F and 12,923 on the M7. This model is nearly all dense layers, and its first run here took 54,144 cycles on the M4F and 22,968 on the M7. The dense layers now compute four outputs at a time on those cores, as tinymind (C++)'s do, so each input is read once for four weight rows; the models whose dense layers are a real share of the work gain most: the MLP, the digits CNN and the MobileNetV3.

## Digits model from ONNX, MobileNetV3 from TFLite

tinymind (C++)'s on-board model benchmark: the residual CNN of its ONNX digits example ([Digits from ONNX]({{ site.baseurl }}/onnx-digits)), in int8, with int4 weights, with 3-bit palettized weights and with int16 activations (16x8), and the 30-layer MobileNetV3 of its TFLite example ([MobileNetV3 from TensorFlow Lite]({{ site.baseurl }}/tflite-mobilenet-v3)), each running in the arena tinymind (C++)'s planner gives it, on 8 test digits; every hash matches tinymind (C++)'s (for the MobileNetV3, TFLite Micro's outputs). tinymind (C++)'s figures come from its own benchmark at `b082c67` (v26.2; gcc `-O3`, scalar kernels). Measured 2026-12-01, the 16x8 model 2026-12-13, the int8 model and the MobileNetV3 on the F411 and the H753 2026-12-19 (Rust 1.100.0).

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| int8 | 283,006 (2.83 ms) | **233,161** | **719,369** (22.5 ms) | 745,360 | 140,823 (352 µs) | **130,357** |
| int4 weights | 304,366 | **241,842** | **742,524** | 778,395 | 161,514 | **142,328** |
| palettized weights, 3-bit | 335,273 | **247,949** | **792,859** | 817,039 | 183,818 | **147,226** |
| 16x8 (int16 activations) | 309,392 | **246,343** | 853,464 | **673,564** | 155,414 | **147,345** |
| MobileNetV3, 30 layers | 1,249,498 (12.5 ms) | **1,213,197** | does not fit | does not fit | **652,839** (1.63 ms) | 786,761 |

Since v26.1 tinymind (C++)'s portable kernels run a convolution's output pixels and filters in two-by-two blocks, as the Rust does, since its #388 its dense layers read each input once for four weight rows and its strided depthwise layers read their windows in place, and since v26.2 its one-channel stem convolutions compute four outputs at a time from the input rows (not on the M0+); on the M4F they take fewer cycles than the Rust: the Rust takes 21% more in int8, 26% more with int4 weights, 35% more palettized, 26% more in 16x8 and 3% more on the MobileNetV3. On the M0+, where the C++ keeps one dot product per output, the Rust takes 3% fewer cycles in int8, 5% fewer with int4 weights and 3% fewer palettized; in 16x8 the C++ runs its convolutions in two-by-two blocks there too, where the Rust's ARMv6-M path takes one pixel and one filter at a time, and the Rust takes 27% more. On the M7 the int8, int4, palettized and 16x8 models take 8%, 13%, 25% and 5% more, and the MobileNetV3 17% fewer. tinymind (C++)'s Arm DSP build (SMLAD intrinsics) runs int8 in 162,063 cycles, the palettized model in 179,224 and the MobileNetV3 in 896,682 on the M4F (99,395, 114,026 and 563,631 on the M7); this crate uses no `unsafe`, so no intrinsics.

The int8 model's code bound at run time from its weight blob in flash (tinymind (C++)'s blob, 4,316 bytes; `Params` takes 892 bytes of RAM, as tinymind (C++)'s `ModelParams`):

| Median cycles | F411 Rust, opt 3 | F411 C++ `-O3` | L031 Rust, opt 2 | L031 C++ `-O2` | H753 Rust, opt 3 | H753 C++ `-O3` |
|---|---:|---:|---:|---:|---:|---:|
| bind: both CRCs, every field decoded and checked | 78,732 | **72,533** | 123,884 | **118,001** | 60,379 | **57,428** |
| the model bound from the blob | 336,399 | **245,498** | 887,720 | **846,601** | 168,184 | **136,212** |
| int8 model, same build | 283,006 | **233,367** | 823,478 | **782,672** | 140,823 | **130,379** |

Bound from the blob the model takes 19% more cycles than its int8 module on the M4F, 8% more on the M0+ and 19% more on the M7 (the C++: 5%, 8% and 4% more): its weights and requantizers are run-time data, which the compiler can no longer fold into the code. That also grows the code: the L031 image is 42.6 KB at `opt-level = 3`, more than its 32 KB, so it is built at 2 (28.5 KB), against tinymind (C++)'s `-O2` figures, and the int8 row beside it is built the same way.

Test-time adaptation (`int8::QTtaAdapter`, the importers' `adapt=`): the int8 model with its four convolutions adapted to a drifting sensor, as tinymind (C++)'s on-board benchmark runs it. The F411 calibrates on 8 clean digits and gets the host's targets; both boards then adapt to a drifted copy of the digits and give tinymind (C++)'s outputs. The L031 holds `forward_adapted` alone, as the C++'s, and only at `opt-level = 2` (32,736 bytes), so it is compared with tinymind (C++)'s `-O2` figures. Measured 2026-12-06, the F411 and H753 figures again 2026-12-19.

| Median cycles | F411 Rust, opt 3 | F411 C++ `-O3` | L031 Rust, opt 2 | L031 C++ `-O2` | H753 Rust, opt 3 | H753 C++ `-O3` |
|---|---:|---:|---:|---:|---:|---:|
| `forward` | 282,679 | **232,269** | | | 144,826 | **128,503** |
| `calibrate`, a clean frame | 490,894 | **332,358** | | | 268,908 | **191,371** |
| `forward_adapted`, observing the frame | 549,405 | **354,570** | 1,374,516 | **1,157,707** | 309,018 | **202,076** |
| `forward_adapted`, not observing | 295,719 | **232,912** | 836,189 | **784,522** | 151,182 | **131,204** |

The adapted parameters and statistics take 1,344 bytes, the targets 640, the calibration 672, as tinymind (C++)'s. Observing a frame (each adapted layer's statistics at every fourth output pixel, then new requantizers and biases) costs 254k cycles on the M4F against the C++'s 122k, so with every frame observed the Rust takes 55% more cycles there (53% more on the M7); observe one frame in N to spread it. tinymind (C++)'s DSP build runs `forward_adapted` in 282,668 cycles observing and 160,073 not.

The palettized model's weights take 1,678 bytes against 3,408 in int8. Each convolution decodes its weights onto the stack and runs the int8 kernel, and the dense layer decodes one row at a time; with weights that are run-time data rather than constants the compiler can fold in, the convolutions take a little longer than the int8 model's. The MobileNetV3 image is 96,164 bytes on the F411 (tinymind (C++)'s, 70,768), 21,738 of them weights; at more than 32 KB neither fits the L031.

## Detection post-processing and on-device training

tinymind (C++)'s on-board detection and training workloads, every hash matching tinymind (C++)'s (gcc `-O3`; detection measured 2026-12-03, training 2026-12-02, the training `forward` re-measured 2026-12-19):

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| detection, 192 anchors, fast NMS | 107,082 | **75,411** | 653,218 | **616,184** | **48,098** | 48,447 |
| detection, 192 anchors, regular NMS | 111,942 | **88,855** | 726,710 | **700,163** | **51,398** | 52,723 |
| detection, SSD MobileNet v1 shape (1,917 x 90) | 4,873,167 | **3,663,992** | - | - | **2,392,415** | 2,399,863 |
| training the dense head: `forward` | 308,755 | **239,191** | | | 159,274 | **128,940** |
| training the dense head: `backward` (f32 / Q12.20) | 136,700 / 134,283 | **125,706 / 99,072** | | | 160,508 / 85,576 | **144,164 / 75,685** |
| training the biases: `backward` (f32 / Q12.20) | **54,626 / 40,040** | 69,857 / 53,437 | | | **31,865 / 18,109** | 60,863 / 30,814 |

On the M4F, detection decodes each box in double arithmetic (the result must equal TensorFlow Lite Micro's), and the chip's FPU is single-precision, so each double operation is a library call. Rust's routines are generic Rust and take about twice the cycles of the hand-written assembly in the C++ toolchain's libgcc (1,000 multiply-adds: 320,796 against 164,040), which is the gap: linked with libgcc's routines instead (see [Settings for your own build](#settings-for-your-own-build)), the Rust takes 79,937, 84,923 and 3,817,734 cycles, 6% more, 4.4% fewer and 4.2% more than the C++. On the M0+, where every float operation is a library call on both sides, the Rust takes 4 to 6% more. The generated training `forward` takes 29% more cycles than the C++'s; `backward` takes from 9% more (head) to 22% fewer (biases) with `f32` deltas, and from 36% more (head) to 25% fewer (biases) with Q12.20 ones. The M7 has `double` arithmetic in hardware, and there detection takes 0.3 to 2.5% fewer cycles than the C++; the training `forward` takes 24% more, the dense head's `backward` 11% (`f32`) and 13% (Q12.20) more, and the biases' `backward` 48% and 41% fewer. On the L031 only the biases-only training fits the 8 KB of RAM (its Q12.20 `backward` takes 80,662 cycles, the C++'s 372,237); the other methods' generated code needs more stack than the C++'s. Every method and the per-image details: `bench/README.md`.

## Overlapped layers

The importers' arena plan lets a convolution or pool write its output over an input that dies with it (`overlap=True`, the default, as tinymind (C++) v24.0), run in bands of output rows. Measured on the F411 with importer modules of two MLPerf Tiny models (2026-12-06; every hash matched):

| Model | Arena | Median cycles |
|---|---:|---:|
| ResNet-8, `overlap=False` | 49,152 B | **57,801,819** |
| ResNet-8, default (10 layers in bands) | **33,792 B** | 60,022,390 |
| streaming wake word `forward`, default (no layer overlaps) | 6,656 B | **3,551,210** |
| same, `overlap="all"` (depthwise and pointwise layers in bands too) | **4,008 B** | 4,628,997 |

ResNet-8 needs 24% less RAM in all (arena and stack) for 3.8% more cycles and 18 KB more code (a kernel copy per band shape). Banding depthwise and pointwise layers (`overlap="all"`, opt-in) cost the wake word model 30%: choose it when RAM, not time, is short.

## Person detection, three arena plans

TFLite Micro's person detection model (MobileNet v1, 96x96x1 input, 2 classes), imported from its int8 `.tflite` by the [TFLite importer]({{ site.baseurl }}/int8#importing-a-tensorflow-lite-model) under the three arena plans of tinymind (C++) v26.0's person benchmark, one image each: the default plan, `overlap="all"`, and `row_stream=True`, which runs the first 12 layers as one row-streamed stage whose inner activations only ever exist as windows of rows. Every plan gives tinymind (C++)'s output hash on 4 seeded random inputs, on the F411 and the H753. RAM is static plus stack over the baseline image's, as tinymind (C++) counts it. Measured 2026-12-12, the H753 again 2026-12-13 (Rust 1.100.0); C++ and TFLM figures are tinymind (C++)'s results at `b082c67` (v26.2).

| F411, 100 MHz | Median cycles | RAM |
|---|---:|---:|
| **tinymind-rs**, default plan | **32,066,794** (321 ms) | 58,752 B |
| **tinymind-rs**, row-streamed | 34,742,936 | **21,776 B** |
| tinymind (C++), default plan, scalar / +SMLAD | 30,691,215 / 22,175,144 | 65,312 B |
| tinymind (C++), row-streamed, scalar / +SMLAD | 33,370,255 / 24,969,016 | 27,616 B |
| TFLM int8 (CMSIS-NN) | 29,257,710 | 83,908 B |

| H753, 400 MHz | Median cycles | RAM |
|---|---:|---:|
| **tinymind-rs**, default plan | **15,788,218** (39.5 ms) | 58,700 B |
| **tinymind-rs**, row-streamed | 17,841,085 | **21,732 B** |
| tinymind (C++), default plan, scalar / +SMLAD | 16,678,296 / 13,710,880 | 65,320 B |
| tinymind (C++), row-streamed, scalar / +SMLAD | 17,598,152 / 14,841,214 | 27,624 B |
| TFLM int8 (CMSIS-NN) | 16,486,785 | 83,916 B |

The Rust takes 4% more cycles than tinymind (C++)'s portable build on the F411 and 5% fewer on the H753; row-streamed, it needs a quarter of TFLM's RAM for 8.3% more cycles than its default plan on the F411 (19.7 KB more code) and 13.0% more on the H753. On the H753 the default plan takes 4% fewer cycles than TFLM with CMSIS-NN. `overlap="all"` (46,080-byte arena against 55,296) costs 0.4% on the F411 and 0.6% on the H753. The full tables are in `bench/README.md`.

## MLPerf Tiny streaming wake word

The MLPerf Tiny v1.3 streaming wake word reference model (a 1D DS-CNN over 30 frames of 40 log-mel values, 3 classes), imported from its int8 `.tflite` by the [TFLite importer]({{ site.baseurl }}/int8#importing-a-tensorflow-lite-model) twice, as tinymind (C++)'s benchmark does: `forward` over the whole window, which the reference firmware reruns every 32 ms, and `step`, which takes one new frame per call and keeps the frames each layer still needs in its state. Timed as tinymind (C++)'s benchmark times it: `forward` on 8 windows of seeded quiet frames, `step` on each window's newest frame after an untimed replay of the frames before it. Both give tinymind (C++)'s output hash. Same caveats as above. Measured 2026-12-01 (Rust 1.100.0); C++ and TFLM figures are tinymind (C++)'s results at `d5311e3`.

| F411, 100 MHz, cycles | `forward`, one window | `step`, one frame |
|---|---:|---:|
| **tinymind-rs** | **3,551,210** (35.5 ms) | **274,092** (2.74 ms) |
| tinymind (C++), scalar | 3,266,795 | 235,568 |
| tinymind (C++), +SMLAD | 2,110,104 | 164,422 |
| TFLM int8 (CMSIS-NN), whole window | 2,917,973 | – |
| TFLM int8 (reference kernels), whole window | 14,480,446 | – |

| H753, 400 MHz, cycles | `forward`, one window | `step`, one frame |
|---|---:|---:|
| **tinymind-rs** | **1,566,288** (3.92 ms) | **143,914** (360 µs) |
| tinymind (C++), scalar | 1,613,956 | 147,976 |
| tinymind (C++), +SMLAD | 1,280,122 | 105,810 |
| TFLM int8 (CMSIS-NN), whole window | 1,631,439 | – |
| TFLM int8 (reference kernels), whole window | 8,342,160 | – |

`forward` takes 9% more cycles than tinymind (C++)'s portable build, and `step` 16% more, since tinymind (C++)'s #388 reads each input once for four weight rows in its single-frame pointwise layers (on the H753 both take 3% fewer); `step` needs 10 times fewer cycles than TFLM with CMSIS-NN rerunning the window. `forward` runs in a 6,656-byte arena; `step` in a 160-byte arena and 3,960 bytes of state, as tinymind (C++)'s. Most of a step is pointwise layers on a single frame, which are dense layers: from 32 input channels on, those widen the input minus its zero point once and run four filters per pass (128 x 128: 120,769 cycles, 7.4 per product, before; 77,059, 4.7 per product, after). Its depthwise layers have one output frame per channel; as in tinymind (C++) v21.0, they take the zero point off each input instead of folding it into the bias, which read every weight a second time: the four took 76,226 cycles of a step, now 65,216.

## Fine-tuning heads

The [fine-tuning heads]({{ site.baseurl }}/fine-tuning) of the gas sensor example, `DenseHead<Q16_16, 32, 6>` and `PrototypeHead<Q16_16, 32, 6>`, on 30 labelled 32-value embeddings (6 classes, 5 each). tinymind (C++)'s figures come from its own benchmark harness and board code running its heads on the same data, gcc `-O3`; every hash matches. tinymind (C++) measured 2026-11-13, the Rust figures 2026-11-14, the H753's 2026-12-13 (Rust 1.100.0). The `PrototypeHead` rows are from 2026-12-25, after both libraries changed its arithmetic to find the nearest class for inputs anywhere in the format; tinymind (C++)'s has not been measured since. There is no C++ figure for the H753: tinymind (C++)'s benchmark does not run the heads, and the harness that measured them on the F411 and the L031 has not been built for it.

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust |
|---|---:|---:|---:|---:|---:|
| `DenseHead` training step | **9,374** (94 µs) | 7,391 | **51,222** (1.60 ms) | 52,223 | **4,462** (11 µs) |
| the same, with the embedding's gradient | **12,520** | 9,190 | **67,464** | 68,591 | **5,636** |
| `DenseHead` prediction | **2,866** | 2,247 | **15,580** | 15,864 | **906** |
| `PrototypeHead` update | **792** | - | **7,568** | - | **609** |
| `PrototypeHead` prediction | **3,128** | - | **17,909** | - | **1,987** |
| Whole adaptation, 30 epochs × 30 samples | **82 ms** | 65 ms | **1.41 s** | 1.45 s | **9.6 ms** |

A whole adaptation, 900 training steps, takes 82 ms on the M4F and 1.41 s on the M0+; a `PrototypeHead` learns a sample in 8 µs and 237 µs. On the M0+ the Rust's dense head is level with the C++ or up to 3% ahead. On the M4F the Rust dense step takes 27% more cycles than the C++; most of that gap, and of the prediction gap, is LLVM's machine scheduler for the Cortex-M4 (the same issue as the anomaly demo's): with it turned off, the step takes 8% more cycles than the C++. The details are in [`bench/README.md`](https://github.com/danmcleran/tinymind-rs/tree/master/bench).

## Quantized FFT

One 256-point forward transform of `int8::QFft1D` on random 16-bit samples, with tinymind (C++)'s twiddle tables; the spectrum's hash equals the one tinymind (C++) computes. tinymind (C++)'s figures are from its own on-board FFT benchmark at `-O3`: each transform timed alone on full-scale pseudo-random samples of its own (the complex one with a zero imaginary part), so the two sides do not run the same samples. Rust figures 2026-11-14 (Rust 1.100.0), re-run 2026-12-12; prefetch on.

| Forward transform, cycles | F411 | L031 | H753 |
|---|---:|---:|---:|
| **tinymind-rs**, `opt-level = 3` | **41,989 (420 µs)** | **91,426 (2.86 ms)** | **25,301 (63 µs)** |
| **tinymind-rs**, `opt-level = "s"` | **44,255** | **96,784** | **25,729** |
| tinymind (C++) `QFFT1D`, gcc `-O3` | 50,165 | 92,668 | 27,117 |
| **tinymind-rs** real-input FFT (`QRFft1D`, 256 real samples), `opt-level = 3` | **23,083** | **55,823** | **12,465** |
| **tinymind-rs** real-input FFT, `opt-level = "s"` | **27,124** | **60,428** | **12,980** |
| tinymind (C++) `QRFFT1D`, gcc `-O3` | 24,103 | 48,943 | 12,969 |

The Rust transform takes 16% fewer cycles than tinymind (C++)'s on the Cortex-M4F, 1% fewer on the Cortex-M0+ and 7% fewer on the Cortex-M7. Its code is 2,056 B at `opt-level = "s"` and 3,808 B at 3 on the M0+, where the C++'s is 416 B at `-Os` and 696 B at `-O3` plus a 256 B bit-reversal table that the Rust transform does without. The squared magnitudes of the 256 bins take 2,701, 4,895 and 1,743 cycles. The transform works in the caller's buffers with no memory of its own.

For real samples, `QRFft1D` computes the 129 bins that are not redundant from the same twiddle tables (Rust figures 2026-11-15) in 45% fewer cycles than the complex transform on the M4F and 39% fewer on the M0+; its spectrum's hash equals the one tinymind (C++)'s `QRFFT1D` computes, and it takes 4% fewer cycles than tinymind (C++)'s on the M4F and the M7, and 14% more on the M0+. Its code on the M0+ is 2,208 B at `opt-level = "s"` and 3,524 B at 3.

It runs each stage twiddle by twiddle, loading each twiddle pair once per stage where the C++ loads it for every butterfly, and with the stage's size as a constant, so that the M0+'s eight low registers hold the whole butterfly. On cores without a saturating instruction (the M0+) it also checks once per butterfly that both twiddle products fit in 16 bits, which they do except near full scale, and then skips the four saturations, which could not change anything (tinymind (C++) does the same since v26.1); a Kani proof shows the two forms agree for every input. The butterflies of a stage are independent, so the results are the same. A layer built at run time rather than as a `static` takes 97,221 cycles on the M0+ at `opt-level = 3`, as the table addresses then need registers too.

## Decision trees, imported from scikit-learn

The [`imported_trees` example]({{ site.baseurl }}/trees) on the boards: a 90-tree gradient-boosted model (int8 inputs) and a 15-tree voting forest (int16), both 53 of 54 correct on the held-out Wine samples, as on the host. Cycles for one prediction (the L031 images built at `opt-level = "s"`, where the whole trees image fits its 32 KB):

| | F411 | L031 | H753 |
|---|---:|---:|---:|
| Gradient boosting, walking the node pool | 8,708 (87 µs) | 17,780 (556 µs) | 5,522 (14 µs) |
| Gradient boosting, nested `if`s | 1,679 (17 µs) | 2,627 (82 µs) | 814 (2 µs) |
| Random forest, pool / nested `if`s | 2,050 / 461 | 3,936 / 820 | 1,265 / 252 |
| Gradient boosting / random forest, packed trees | 6,876 / 1,949 | 11,810 / 3,092 | 4,590 / 1,410 |
| 36 trees (3 KB of nodes) read from flash / from an SRAM copy | 3,955 / 3,363 | 6,586 / 6,170 | 2,359 / 2,396 |

The model is read-only data, so the linker places it in flash, and the CPU reads it from there as it reads its instructions; nothing is copied to SRAM. Reading it from flash costs 13-18% on the F411 and 7% on the L031 compared with an SRAM copy, and on the H753, with its data cache on, the flash copy is 2% faster than one in its tightly coupled RAM, while the nested-`if` form is 4 to 7 times faster than the pool walk. The packed form (tinymind (C++)'s compact policy, in an image of its own) keeps 3.2 KB of tables against the pools' 10.1 KB and walks them faster than the pool: 21% on the F411, 34% on the L031, 17% on the H753 for the gradient-boosting model, though the H753's forest is 11% slower packed. LLVM inlines each tree's walk, as the C++ inlines its policy per tree, so the code grows with the tree count; details in the bench README. The 7.5 KB gradient-boosting pool would not fit beside the stack in the L031's 8 KB of SRAM.

## Build settings

The Rust images are built with the same settings as tinymind (C++)'s benchmark images, so a difference in cycles comes from the code, not from the compiler options:

| | tinymind (C++), gcc | tinymind-rs, rustc |
|---|---|---|
| Optimisation | `-O3` | `opt-level = 3` |
| Core | `-mcpu=cortex-m4` / `-mcpu=cortex-m0plus` | `-C target-cpu=cortex-m4` / `cortex-m0plus` |
| Floating point | `-mfloat-abi=hard -mfpu=fpv4-sp-d16` / soft | the target (`thumbv7em-none-eabihf` / `thumbv6m-none-eabi`) |
| Whole program | header-only templates: the model is one translation unit | LTO, one codegen unit |
| Unused code | `-ffunction-sections -fdata-sections -Wl,--gc-sections` | the linker's default |
| Loop alignment (F411) | none | 16 bytes, see below |

The SMLAD rows are the exception, on both sides: tinymind (C++)'s +SMLAD build adds `-DTINYMIND_ENABLE_SIMD_ARM_DSP=1`, and the Rust parallel-DSP row adds `-C llvm-args=-arm-parallel-dsp-load-limit=512`.

## Settings for your own build

The crate cannot choose compiler settings for you: `-C target-cpu` and `-C llvm-args` come from your application's build (its `.cargo/config.toml` or `RUSTFLAGS`), and they apply to the whole program. On a Cortex-M4 they move these workloads both ways. F411 cycles, Rust 1.100.0 (2026-11-14, the MLP 2026-12-19, the anomaly demo 2026-12-25), every output hash matching, each column against the first:

| | `target-cpu=cortex-m4` (the figures above) | no `target-cpu` (the `thumbv7em` target's generic tuning) | `cortex-m4`, scheduler off | `cortex-m4`, top-down scheduling |
|---|---:|---:|---:|---:|
| int8 MLP | 14,257 | +14.1% | −4.9% | +2.1% |
| KWS-shaped CNN | 189,015 | −1.5% | +4.0% | −7.2% |
| MLPerf DS-CNN | 10,806,923 | +32.2% | +1.0% | +9.9% |
| MLPerf ResNet-8 | 58,755,508 | +10.0% | +4.6% | +0.7% |
| Anomaly demo: training step | 8,430 | −24.9% | −22.9% | −2.4% |
| Anomaly demo: detection | 1,556 | −11.3% | −11.8% | −11.8% |

"Scheduler off" adds `-C llvm-args=-enable-misched=false`, "top-down" adds `-C llvm-args=-misched-prera-direction=topdown`.

- **Set `target-cpu` for your core.** No other column beats it on every int8 network, and leaving it out costs the DS-CNN a third. The KWS-shaped CNN is the exception: it runs faster without it or with top-down scheduling. The int8 MLP is 5% faster with the scheduler off.
- **Part of that third is this crate's own code shape.** Pointwise layers with 32 or more input channels run two filters at two pixels at a time. Their inner loop keeps four running sums, and it fits in the registers only when LLVM schedules instructions before allocating registers, which `target-cpu=cortex-m4` turns on and the generic tuning does not. So that kernel makes the DS-CNN 9% faster with `target-cpu` and 8% slower without it (14,277,919 cycles, against 13,225,965 for the one-filter loop it replaced; with the generic tuning and `-C llvm-args=-enable-misched=true`, 13,379,028). Smaller layers, such as the KWS-shaped CNN's 8-channel pointwise layer, keep the one-filter loop.
- **The exception is small fixed-point (Q16.16) networks.** With `cortex-m4` (and `cortex-m3`, `cortex-m33`, `cortex-m35p`, which share its scheduling model) LLVM's instruction scheduler starts all of a small, fully unrolled layer's 64-bit products before narrowing any of them, and the products spill to the stack; this is [llvm/llvm-project#241851](https://github.com/llvm/llvm-project/issues/241851). If a network like the anomaly demo dominates your program, measure the scheduler-off setting: it recovers most of the anomaly demo's loss and costs the convolutional networks above 1-5%. Top-down scheduling recovers the demo's detection but takes only 3.6% off its training step.
- **`-C llvm-args` options are LLVM internals**, with no stability promise: the top-down option was named `-misched-topdown` in older LLVM versions, and rustc rejects an option its LLVM does not know, so a Rust update can break a build that uses one. Measure on your own model before relying on one, and recheck when you update Rust.
- **On the Cortex-M7, set `target-cpu=cortex-m7` and leave the scheduler alone.** H753 cycles, measured 2026-12-13 (the MLP 2026-12-19), every output hash matching, each column against the first:

  | | `target-cpu=cortex-m7` (the figures above) | no `target-cpu` | `cortex-m7`, scheduler off | `cortex-m7`, top-down scheduling |
  |---|---:|---:|---:|---:|
  | int8 MLP | 5,665 | +39.9% | +9.0% | +10.4% |
  | KWS-shaped CNN | 92,690 | +16.8% | +26.2% | +3.1% |
  | MLPerf DS-CNN | 5,190,669 | +49.6% | +8.9% | +21.5% |
  | MLPerf ResNet-8 | 26,256,992 | +11.2% | +3.5% | +1.8% |
  | person detection, default plan | 15,788,218 | +42.7% | +16.4% | +19.6% |
  | Anomaly demo: training step | 3,583 | +18.2% | +19.7% | +23.7% |
  | Anomaly demo: detection | 736 | +13.6% | +8.6% | −2.9% |

  Every alternative is slower on every workload but one (top-down scheduling takes 2.9% off the anomaly demo's detection). The Cortex-M7's scheduling model is not the Cortex-M4's, and the anomaly demo's 64-bit products do not spill with it: its training step is fastest with the scheduler on. Without `target-cpu` the build is also for a single-precision FPU, so every `f64` operation becomes a library call.
- On the Cortex-M0+ none of this applies: `cortex-m0plus` does not run that scheduler, and the L031 images were identical with and without the top-down option.
- **Double arithmetic on a Cortex-M4F: consider libgcc's routines.** The M4F's FPU is single-precision, so every `f64` operation is a call into a software routine, and Rust's (from `compiler_builtins`, generic Rust) take about twice the cycles of GCC's (libgcc's, hand-written Thumb-2 assembly). Of this crate's code, only detection post-processing uses `f64` whatever types you choose; networks, optimizers and training deltas use it only if you pick `f64`. Your application can link libgcc's routines in place of Rust's by passing libgcc's object files to the linker, extracted with `arm-none-eabi-ar x` from the `libgcc.a` that `arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 -print-libgcc-file-name` names: `-C link-arg=<dir>/_arm_muldivdf3.o -C link-arg=<dir>/_arm_addsubdf3.o -C link-arg=<dir>/_arm_truncdfsf2.o`. Rust's routines are weak symbols, so libgcc's strong definitions take their place; passing `libgcc.a` itself changes nothing, because the linker searches an archive only for symbols still undefined. It works with LTO and needs no `unsafe`; on the F411 it takes detection from 107,082 to 79,937 cycles (fast form) and from 4,873,167 to 3,817,734 (SSD shape), with every output unchanged. libgcc is licensed under the GPL with the GCC Runtime Library Exception, the terms under which every GCC-built firmware links it. On the Cortex-M0+ libgcc's double routines are compiled C, not assembly, and larger: with them the L031 detection image no longer fits its 32 KB of flash.

## What these show

- Exactness holds on all three cores: int8 inference and every training step match the C++ (and, for the anomaly demo, the host run) bit for bit on the chips themselves, not only on a desktop.
- Against tinymind (C++)'s portable C++ (at `b082c67`, v26.2) the Rust KWS-shaped network takes 9% fewer cycles on the Cortex-M0+, the MLPerf DS-CNN 7% fewer on the Cortex-M4F, and the digits CNN from ONNX 3 to 5% fewer on the Cortex-M0+ in int8, with int4 weights and palettized. On the Cortex-M7 it takes fewer cycles than the portable C++ on the int8 MLP, the autoencoder, the KWS-shaped network, all three MLPerf models, the MobileNetV3 and person detection, from 3% fewer (ResNet-8, the streaming wake word) to 24% (the MLP). It has no SMLAD backend of its own: the Arm DSP intrinsics are not available in stable Rust, and inline assembly would give up the crate's no-`unsafe` guarantee; only the 16-bit pairs of multi-channel convolutions reach `SMLAD`, through LLVM, with the opt-in option above.
- Where the Rust is slower: the Rust MLP takes 6% more cycles on the M4F and 9–12% more on the M0+, and the autoencoder 2% more on both; tinymind (C++)'s blocked portable kernels (v26.1, #386) and its four-output stem convolutions (v26.2) take fewer cycles than the Rust on the digits CNN from ONNX on the M4F (the Rust takes 21 to 35% more) and the M7 (5 to 25% more), on ResNet-8 on the M4F (19% more), and in 16x8 on the M0+ (27% more); on the M4F the KWS-shaped network takes 6% more, the MobileNetV3 3% more, person detection 4% more and the streaming wake word 9% more per window and 16% more per `step`; the log-mel frame takes 12% (M4F) and 19% (M0+) more (with 8 bands 8% and 18%), `QBandEnergies` 2% and 5% more, the 9-feature fault classifier 25% (M4F), 14% (M0+) and 19% (M7) more, and the real-input FFT 14% more on the M0+; test-time adaptation takes 22% (`forward`) to 55% (adapting while observing every frame) more on the M4F and 13% to 53% more on the M7; the model bound from its weight blob takes 37% (M4F) and 23% (M7) more; detection post-processing takes 26 to 42% more cycles than the C++ on the M4F, because its double arithmetic runs in Rust's software routines, about half as fast as the C++ toolchain's (with libgcc's, from 4.4% fewer to 6% more), and 4 to 6% more on the M0+; the generated training `forward` takes 19 to 29% (M4F) and 14 to 24% (M7) more, depending on the method, and its `backward` up to 9% (`f32`) and 36% (Q12.20) more for the dense head; and the generated models keep more on the stack than the C++'s, so only the biases-only training method fits the L031's 8 KB of RAM. On the M7 also five of the twelve generated training `backward` passes (up to 13% more, the dense head's), binding the weight blob (5%), and the full-covariance Gaussian score (2%).
- These are three boards, one model per task and one compiler version. Tuning for the core moves workloads both ways: on the F411, `target-cpu=cortex-m4` makes the int8 networks faster and the anomaly demo's training step 35% slower; see [Settings for your own build](#settings-for-your-own-build).
- F411 timings are taken with every loop aligned to 16 bytes, so they do not move when unrelated code changes shift the hot loops in flash (without it, a 10-byte shift once made the MLPerf DS-CNN 11% slower). The alignment padding costs 0-2% on most workloads, up to 7.8% on the tree walks and 12% at `opt-level = "s"`. The L031 figures, without it, stay sensitive to placement; the H753's, with it, do not move.

The harness, method and raw details are in [`bench/`](https://github.com/danmcleran/tinymind-rs/tree/master/bench) in the repository.
