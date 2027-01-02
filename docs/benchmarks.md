---
title: On-board results
layout: default
nav_order: 55
---

# On-board results

How fast and how large the crate's networks are on three microcontroller boards, next to tinymind (C++) and TensorFlow Lite for Microcontrollers (TFLM below).

| Board | Core | Clock |
|---|---|---|
| NUCLEO-F411RE | Cortex-M4F | 100 MHz |
| NUCLEO-L031K6 | Cortex-M0+ (no DSP extension, no hardware divide; 32 KB flash, 8 KB RAM) | 32 MHz |
| NUCLEO-H753ZI | Cortex-M7 (double-precision FPU, caches on, data in 128 KB tightly coupled RAM) | 400 MHz |

## Summary

Time for one run. In brackets: the difference in cycles from tinymind (C++)'s portable build, where a minus means that the Rust is faster.

| Workload | F411 | L031 | H753 |
|---|---:|---:|---:|
| [int8 digits classifier (dense)](#int8-mlp) | 142 µs (+5%) | 1.14 ms (+12%) | 14.7 µs (−21%) |
| [Keyword-spotting shaped CNN](#int8-convolutions-a-kws-shaped-cnn) | 1.91 ms (+7%) | 20.4 ms (−8%) | 234 µs (−18%) |
| [Digits CNN from ONNX](#digits-model-from-onnx-mobilenetv3-from-tflite) | 2.38 ms (+2%) | 22.7 ms (−2%) | 335 µs (+3%) |
| [Heartbeat classifier from TFLite](#heartbeat-classifier) | 1.22 ms (+10%) | 9.40 ms (+3%) | 158 µs (−1%) |
| [MobileNetV3 from TFLite](#digits-model-from-onnx-mobilenetv3-from-tflite) | 12.4 ms (+2%) | does not fit | 1.61 ms (−18%) |
| [MLPerf Tiny keyword spotting](#mlperf-tiny-keyword-spotting-ds-cnn) | 108 ms (−7%) | does not fit | 12.9 ms (−20%) |
| [MLPerf Tiny image classification](#mlperf-tiny-image-classification-resnet-8) | 465 ms (−6%) | does not fit | 64.5 ms (−4%) |
| [Person detection from TFLite](#person-detection-three-arena-plans) | 326 ms (+6%) | does not fit | 40.6 ms (−3%) |
| [256-point FFT](#quantized-fft) | 420 µs (−16%) | 2.86 ms (−1%) | 63.3 µs (−7%) |
| [SSD box decoding, 192 anchors](#detection-post-processing-and-on-device-training) | 1.07 ms (+42%) | 20.4 ms (+6%) | 120 µs (−1%) |

- **The results are the same.** On every board, every output hash equals tinymind (C++)'s, or the desktop's where tinymind (C++) has no such program. Training on the chip gives the desktop's weights, byte for byte. The [list of checks](https://github.com/danmcleran/tinymind-rs/blob/master/bench/README.md#exactness) is in the repository.
- **Against tinymind (C++) with DSP instructions**, the Rust is slower. That build uses `SMLAD` intrinsics, which stable Rust does not have. It wins on every model on the F411, and on all but the keyword-spotting shaped CNN on the H753.
- **Against TFLM with CMSIS-NN**, the Rust takes 1% to 24% more cycles on the F411 and fewer on the H753. There are three exceptions: the keyword-spotting shaped CNN takes a third of TFLM's cycles or less on both boards, the heartbeat classifier takes 27% fewer on the F411, and ResNet-8 takes 21% more on the H753.
- **Size.** The int8 digits classifier, the DS-CNN and ResNet-8 take 33% to 80% less flash than with TFLM and CMSIS-NN. They also take less RAM, except ResNet-8, which takes 1% more.

## How it was measured

These conditions hold for every table, unless its section says otherwise.

- **Cycles** are the median of 33 runs after a warm-up. **Code + weights** leaves out the measuring program and the test data. **RAM** is static data plus the deepest stack, above what the measuring program needs by itself.
- **The Rust figures** are from 2026-12-31, with Rust 1.101.0 (LLVM 23.1.8) and the code of version 0.9.0. The heartbeat classifier is from 2027-01-01, with version 0.10.0. A few were not measured again. ResNet-8 with whole rows, the packed trees on the L031 and the comparisons of build settings are from 2026-12-26, with version 0.6.0 or 0.6.1. Overlapped layers are from 2026-12-06, and detection with libgcc's routines from 2026-12-03.
- **The tinymind (C++) and TFLM figures** come from tinymind (C++)'s own [benchmarks](https://danmcleran.github.io/tinymind/benchmarks.html) on the same boards, clocks, models and inputs, built with gcc at `-O3`. They are for version 26.2 (commit `b082c67`), except where a section names another. TFLM is from 2026-10-12, when it still [rounded twice by default]({{ site.baseurl }}/import#which-tflite-micro-build).
- **"Scalar"** is tinymind (C++)'s portable build, and **"+SMLAD"** the one with DSP instructions. Where a table has a Rust and a C++ column for each board, the C++ is the portable build and bold marks the fewer cycles.

The L031 holds 32 KB of flash and 8 KB of RAM. The MobileNetV3, the MLPerf models, person detection and the largest detection case do not fit it.

### Build settings

Both sides use the same settings, so a difference in cycles comes from the code:

| | tinymind (C++), gcc | tinymind-rs, rustc |
|---|---|---|
| Optimisation | `-O3` | `opt-level = 3` |
| Core | `-mcpu=cortex-m4` / `-mcpu=cortex-m0plus` | `-C target-cpu=cortex-m4` / `cortex-m0plus` |
| Floating point | `-mfloat-abi=hard -mfpu=fpv4-sp-d16` / soft | the target (`thumbv7em-none-eabihf` / `thumbv6m-none-eabi`) |
| Whole program | header-only templates: the model is one translation unit | LTO, one codegen unit |
| Unused code | `-ffunction-sections -fdata-sections -Wl,--gc-sections` | the linker's default |
| Loop alignment (F411) | none | 16 bytes, see below |

The H753 images are built for `cortex-m7`, and their loops are aligned too. Alignment keeps a timing from changing when unrelated code moves a loop in flash, and costs 0 to 2% on most workloads. The L031 images do without it, so their figures depend a little on placement.

### One rounding or two

All figures on this page are for the default, two roundings per rescale. A program compiled with [`--cfg tinymind_single_rounding`]({{ site.baseurl }}/import#which-tflite-micro-build) takes between 14% fewer and 1% more cycles:

| Cycles, two roundings / one | F411 | H753 | L031 |
|---|---:|---:|---:|
| int8 MLP | 14,167 / 14,273 | 5,891 / 5,631 | 36,521 / 35,332 |
| KWS-shaped CNN | 190,600 / 163,814 | 93,548 / 81,072 | 653,018 / 604,291 |
| digits CNN, int8 | 237,779 / 230,057 | 134,033 / 130,782 | 726,933 / 697,749 |
| digits CNN, 16x8 | 313,098 / 309,516 | 156,118 / 157,060 | – |
| MobileNetV3 | 1,235,755 / 1,178,355 | 645,883 / 601,110 | – |

Runs on the H753 vary a little, so its figures here can differ slightly from those below.

## Cortex-M7 (NUCLEO-H753ZI)

The main workloads on the H753, with the F411's figures for this crate in the last column:

| Median cycles | H753 | H753, tinymind (C++) | H753, tinymind (C++) +SMLAD | F411 |
|---|---:|---:|---:|---:|
| int8 digits MLP | **5,891** (14.7 µs) | 7,483 | 4,850 | 14,167 |
| int8 KWS-shaped CNN | **93,548** | 114,267 | 104,839 | 190,600 |
| digits CNN from ONNX, int8 | 134,033 (335 µs) | **130,357** | 99,395 | 237,779 |
| heartbeat classifier from TFLite | **63,217** (158 µs) | 63,997 | 53,962 | 121,620 |
| autoencoder from TFLite | **15,705** (39 µs) | 20,117 | 12,923 | 37,842 |
| MobileNetV3 from TFLite | **645,883** (1.61 ms) | 786,761 | 563,631 | 1,235,755 |
| MLPerf DS-CNN | **5,172,272** (12.9 ms) | 6,454,845 | 4,567,546 | 10,794,152 |
| MLPerf ResNet-8 | **25,806,902** (64.5 ms) | 26,941,550 | 17,140,872 | 46,468,290 |
| MLPerf streaming wake word, one frame per `step` | **140,962** | 147,976 | 105,810 | 275,666 |
| person detection from TFLite, default plan | **16,226,883** (40.6 ms) | 16,678,296 | 13,710,880 | 32,631,295 |
| detection, SSD shape | **2,389,985** | 2,399,863 | - | 4,909,729 |
| log-mel frame | **21,357** | 22,968 | - | 43,634 |
| 256-point FFT / real-input FFT | **25,301** / **12,465** | 27,117 / 12,969 | - | 41,989 / 23,083 |

Most workloads take about half the F411's cycles, at four times the clock. The digits CNN from ONNX is the one row where the portable C++ is faster than the Rust.

## int8 MLP

tinymind (C++)'s digits classifier: dense layers of 64, 32, 16 and 10 values, with one requantizer per output.

**Cortex-M4F (F411, 360 test samples, 96.11% accuracy)**

| | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **14,167** | **142 µs** | **8,044 B** | **76 B** |
| tinymind (C++), scalar | 13,464 | 135 µs | 9,352 B | 124 B |
| tinymind (C++), +SMLAD | 9,664 | 97 µs | 7,676 B | 180 B |
| TFLM int8 (CMSIS-NN) | 14,030 | 140 µs | 40,624 B | 2,600 B |
| TFLM int8 (reference kernels) | 31,411 | 314 µs | 29,552 B | 2,132 B |

**Cortex-M0+ (L031, first 32 test samples, 96.88% accuracy)**

| | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **36,521** | **1.14 ms** | **5,848 B** | **224 B** |
| tinymind (C++) | 32,644 | 1.02 ms | 6,136 B | 224 B |
| TFLM (any build) | does not fit in 32 KB | – | 38.3–50.0 KB | – |
| emlearn float32 (software float) | 707,113 | 22.1 ms | 18,988 B | 972 B |

**Cortex-M7 (H753, 360 test samples, 96.11% accuracy)**

| | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **5,891** | **14.7 µs** | **7,964 B** | **8 B** |
| tinymind (C++), scalar | 7,483 | 18.7 µs | 9,884 B | 124 B |
| tinymind (C++), +SMLAD | 4,850 | 12.1 µs | 8,040 B | 176 B |
| TFLM int8 (CMSIS-NN) | 7,677 | 19.2 µs | 38,196 B | 2,600 B |
| TFLM int8 (reference kernels) | 16,114 | 40.3 µs | 27,092 B | 2,124 B |

## int8 convolutions: a KWS-shaped CNN

A small network with the shape of a keyword spotter and random weights: a 20x20x1 input, a 3x3 convolution with 8 filters, max pooling, a depthwise and a pointwise convolution, global average pooling and a dense layer with 10 outputs.

| | F411 (100 MHz) | L031 (32 MHz) | H753 (400 MHz) |
|---|---:|---:|---:|
| **tinymind-rs**, cycles | **190,600** (1.91 ms) | **653,018** (20.4 ms) | **93,548** (234 µs) |
| tinymind (C++) scalar, `-O3` | 178,691 | 711,057 | 114,267 |
| tinymind (C++) +SMLAD, `-O3` | 166,194 | – (no SMLAD on the M0+) | 104,839 |
| TFLM int8 (CMSIS-NN), `-O3` | 576,368 | does not fit in 32 KB | 363,757 |
| **tinymind-rs**, code + weights / RAM | **6,440 B / 4,428 B** | **6,732 B / 4,584 B** | **6,252 B / 4,368 B** |
| tinymind (C++) scalar `-O3`, flash / RAM | 10,808 B / 5,120 B | 8,148 B / 5,588 B | 11,048 B / 5,124 B |
| tinymind-rs at `opt-level = "s"`, cycles / code + weights | 537,490 / 4,112 B | 1,258,065 / 3,988 B | 304,306 / 4,128 B |

Cycles per layer, each timed separately (tinymind (C++), scalar, in brackets):

| Layer | F411 | L031 | H753 |
|---|---:|---:|---:|
| conv 3x3, 8 filters | 98,410 (109,339) | 403,494 (480,397) | 52,118 (67,333) |
| max pool 2x2 | 9,448 (10,157) | 19,210 (24,921) | 5,740 (6,518) |
| depthwise 3x3 | 21,737 (20,668) | 69,874 (72,544) | 10,444 (14,294) |
| pointwise 8 -> 16 | 44,863 (35,710) | 139,635 (127,511) | 23,195 (24,422) |
| global average pool | 2,564 (2,281) | 4,596 (5,756) | 1,003 (1,187) |
| dense 16 -> 10 | 1,581 (1,057) | 3,378 (2,696) | 843 (1,099) |

## MLPerf Tiny keyword spotting (DS-CNN)

The MLPerf Tiny reference model: a 49x10 input of audio features, a 10x4 convolution, four depthwise-separable blocks, average pooling and 12 classes. The [TFLite translator](https://github.com/danmcleran/tinymind-rs/tree/master/tools/import_tflite#the-tflite-translator) wrote the Rust.

None of the MLPerf figures on this page are MLPerf results. There was no accuracy run or energy measurement, and MLCommons has not verified them.

| F411, 100 MHz | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **10,794,152** | **107.9 ms** | **50,216 B** | **16,844 B** |
| tinymind (C++), scalar | 11,640,086 | 116.4 ms | 53,352 B | 17,256 B |
| tinymind (C++), +SMLAD | 7,970,167 | 79.7 ms | 53,416 B | 17,268 B |
| TFLM int8 (CMSIS-NN) | 9,583,099 | 95.8 ms | 148,864 B | 24,288 B |
| TFLM int8 (reference kernels) | 67,484,238 | 674.8 ms | 101,944 B | 23,764 B |

| H753, 400 MHz | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **5,172,272** | **12.9 ms** | **50,444 B** | **16,792 B** |
| tinymind (C++), scalar | 6,454,845 | 16.1 ms | 53,748 B | 17,252 B |
| tinymind (C++), +SMLAD | 4,567,546 | 11.4 ms | 54,356 B | 17,300 B |
| TFLM int8 (CMSIS-NN) | 5,506,628 | 13.8 ms | 143,956 B | 24,280 B |
| TFLM int8 (reference kernels) | 37,921,766 | 94.8 ms | 99,372 B | 23,748 B |

## MLPerf Tiny image classification (ResNet-8)

The MLPerf Tiny reference model for 32x32 colour images: a 3x3 convolution, three residual blocks and 10 classes, from the same translator.

| F411, 100 MHz | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **46,468,290** | **464.7 ms** | **125,372 B** | **57,300 B** |
| tinymind-rs, whole rows (two options, below) | 38,562,411 | 385.6 ms | 123,592 B | 57,428 B |
| tinymind (C++), scalar | 49,285,640 | 492.9 ms | 111,388 B | 54,356 B |
| tinymind (C++), +SMLAD | 26,373,751 | 263.7 ms | 112,884 B | 54,440 B |
| TFLM int8 (CMSIS-NN) | 37,372,049 | 373.7 ms | 191,212 B | 56,464 B |
| TFLM int8 (reference kernels) | 191,555,451 | 1,915.6 ms | 155,412 B | 55,372 B |

| H753, 400 MHz | Cycles | Time | Code + weights | RAM |
|---|---:|---:|---:|---:|
| **tinymind-rs** | **25,806,902** | **64.5 ms** | **124,220 B** | **57,240 B** |
| tinymind-rs, whole rows (two options, below) | 24,622,015 | 61.6 ms | 122,076 B | 57,376 B |
| tinymind (C++), scalar | 26,941,550 | 67.4 ms | 112,052 B | 54,376 B |
| tinymind (C++), +SMLAD | 17,140,872 | 42.9 ms | 117,160 B | 54,424 B |
| TFLM int8 (CMSIS-NN) | 21,285,012 | 53.2 ms | 186,692 B | 56,456 B |
| TFLM int8 (reference kernels) | 109,333,156 | 273.3 ms | 152,780 B | 55,380 B |

"Whole rows" needs [two build options](#more-smlad-on-convolutions) that slow some other models down.

## MLPerf Tiny streaming wake word

The MLPerf Tiny v1.3 reference model: 30 frames of 40 audio features and 3 classes, through the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model). `forward` runs the whole window. `step`, from the importer's `--streaming` option, takes one new frame and keeps what each layer still needs. The C++ and TFLM figures are for tinymind (C++) commit `d5311e3`.

| F411, 100 MHz, cycles | `forward`, one window | `step`, one frame |
|---|---:|---:|
| **tinymind-rs** | **3,429,524** (34.3 ms) | **275,666** (2.76 ms) |
| tinymind (C++), scalar | 3,266,795 | 235,568 |
| tinymind (C++), +SMLAD | 2,110,104 | 164,422 |
| TFLM int8 (CMSIS-NN), whole window | 2,917,973 | – |
| TFLM int8 (reference kernels), whole window | 14,480,446 | – |

| H753, 400 MHz, cycles | `forward`, one window | `step`, one frame |
|---|---:|---:|
| **tinymind-rs** | **1,548,083** (3.87 ms) | **140,962** (352 µs) |
| tinymind (C++), scalar | 1,613,956 | 147,976 |
| tinymind (C++), +SMLAD | 1,280,122 | 105,810 |
| TFLM int8 (CMSIS-NN), whole window | 1,631,439 | – |
| TFLM int8 (reference kernels), whole window | 8,342,160 | – |

On the F411, `step` needs a tenth of the cycles that TFLM with CMSIS-NN needs to run the window again. `forward` runs in a 6,656-byte arena, and `step` in a 160-byte arena with 3,960 bytes of state.

## Person detection, three arena plans

TFLM's person detection model (MobileNet v1, 96x96x1 input, 2 classes) through the [TFLite importer]({{ site.baseurl }}/import#importing-a-tensorflow-lite-model). "Row-streamed" is its `--row-stream` option: the first 12 layers run together and keep only a few rows of each result.

| F411, 100 MHz | Median cycles | RAM |
|---|---:|---:|
| **tinymind-rs**, default plan | **32,631,295** (326 ms) | 58,256 B |
| **tinymind-rs**, row-streamed | 35,904,702 | **21,272 B** |
| tinymind (C++), default plan, scalar / +SMLAD | 30,691,215 / 22,175,144 | 65,312 B |
| tinymind (C++), row-streamed, scalar / +SMLAD | 33,370,255 / 24,969,016 | 27,616 B |
| TFLM int8 (CMSIS-NN) | 29,257,710 | 83,908 B |

| H753, 400 MHz | Median cycles | RAM |
|---|---:|---:|
| **tinymind-rs**, default plan | **16,226,883** (40.6 ms) | 58,204 B |
| **tinymind-rs**, row-streamed | 18,308,513 | **21,220 B** |
| tinymind (C++), default plan, scalar / +SMLAD | 16,678,296 / 13,710,880 | 65,320 B |
| tinymind (C++), row-streamed, scalar / +SMLAD | 17,598,152 / 14,841,214 | 27,624 B |
| TFLM int8 (CMSIS-NN) | 16,486,785 | 83,916 B |

Row streaming brings the RAM down to a quarter of TFLM's. Against the default plan it costs 10% more cycles on the F411 and 13% more on the H753, and about 22 KB more code. The third plan, `--overlap-all`, shrinks the arena from 55,296 to 46,080 bytes for less than 0.4% more cycles.

### Overlapped layers

In an arena module, a convolution or pool may by default write its output over an input that no later layer needs. On ResNet-8 this cut the arena from 49,152 to 33,792 bytes and all RAM by 24%, for 3.8% more cycles and 18 KB more code. `--overlap-all` extends it to depthwise and pointwise layers: the streaming wake word's `forward` then had a 4,008-byte arena instead of 6,656, for 30% more cycles. Both were measured on the F411 on 2026-12-06, before the convolutions became faster.

## Digits model from ONNX, MobileNetV3 from TFLite

The residual CNN of the [Digits from ONNX]({{ site.baseurl }}/onnx-digits) example in four forms, and the 30-layer [MobileNetV3]({{ site.baseurl }}/tflite-mobilenet-v3), each on 8 test digits:

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| int8 | 237,779 (2.38 ms) | **233,161** | **726,933** (22.7 ms) | 745,360 | 134,033 (335 µs) | **130,357** |
| int4 weights | 263,665 | **241,842** | **749,235** | 778,395 | 156,003 | **142,328** |
| palettized weights, 3-bit | 294,702 | **247,949** | **795,002** | 817,039 | 178,549 | **147,226** |
| 16x8 (int16 activations) | 313,098 | **246,343** | 850,539 | **673,564** | 156,080 | **147,345** |
| MobileNetV3, 30 layers | 1,235,755 (12.4 ms) | **1,213,197** | does not fit | does not fit | **645,883** (1.61 ms) | 786,761 |

With its DSP instructions, tinymind (C++) runs the int8 model in 162,063 cycles on the F411, the palettized one in 179,224 and the MobileNetV3 in 896,682 (99,395, 114,026 and 563,631 on the H753).

The palettized weights take 1,678 bytes instead of 3,408. The MobileNetV3's image is 99,992 bytes on the F411, against 70,768 for tinymind (C++); 21,738 of them are weights.

**Weights loaded at run time.** The int8 model with its weights in a separate [weight blob]({{ site.baseurl }}/import#options) of 4,316 bytes in flash. The bound parameters take 892 bytes of RAM. The L031's code only fits at `opt-level = 2`, so its columns compare that with the C++ at `-O2`.

| Median cycles | F411 Rust, opt 3 | F411 C++ `-O3` | L031 Rust, opt 2 | L031 C++ `-O2` | H753 Rust, opt 3 | H753 C++ `-O3` |
|---|---:|---:|---:|---:|---:|---:|
| bind: both CRCs, every field decoded and checked | 78,734 | **72,533** | 123,813 | **118,001** | 60,429 | **57,428** |
| the model bound from the blob | 283,370 | **245,498** | 895,128 | **846,601** | 157,209 | **136,212** |
| int8 model, same build | 237,779 | **233,367** | 835,573 | **782,672** | 134,033 | **130,379** |

The blob costs 19% more cycles than the plain int8 model on the F411, 7% on the L031 and 17% on the H753, because the compiler can no longer build the weights into the code. The L031's 835,573 cycles are from 2026-12-26.

**Test-time adaptation.** The int8 model with its four convolutions [adapting to a drifting sensor]({{ site.baseurl }}/onnx-digits#test-time-adaptation-under-sensor-drift). "Observing" a frame also updates the statistics. The L031 holds only `forward_adapted`, at `opt-level = 2`.

| Median cycles | F411 Rust, opt 3 | F411 C++ `-O3` | L031 Rust, opt 2 | L031 C++ `-O2` | H753 Rust, opt 3 | H753 C++ `-O3` |
|---|---:|---:|---:|---:|---:|---:|
| `forward` | 241,293 | **235,234** | | | 134,356 | **130,547** |
| `calibrate`, a clean frame | 454,563 | **333,218** | | | 252,012 | **185,958** |
| `forward_adapted`, observing the frame | 513,569 | **366,294** | 1,399,232 | **1,185,569** | 289,440 | **208,257** |
| `forward_adapted`, not observing | 254,657 | **234,249** | 838,462 | **784,853** | 141,282 | **131,460** |

The adapted parameters and statistics take 1,344 bytes, the targets 640 and the calibration 672. Observing every frame doubles the cycles of a run on the F411. A device can observe one frame in several to spread that cost.

## Heartbeat classifier

The model of the [heartbeat example]({{ site.baseurl }}/tflite-ecg): convolutions along 80 samples and three small dense layers, with 720 bytes of weights and a 480-byte arena. The C++ and TFLM figures are for commit `0bbbb75`.

| Median cycles | F411 | L031 | H753 |
|---|---:|---:|---:|
| **tinymind-rs** | 121,620 (1.22 ms) | 300,711 (9.40 ms) | 63,217 (158 µs) |
| tinymind (C++), scalar | 110,107 | 292,703 | 63,997 |
| tinymind (C++), +SMLAD | 86,588 | no such instructions | 53,962 |
| TFLM, CMSIS-NN | 165,777 | does not fit | 106,867 |

Timed layer by layer on the F411, the first convolution and the first depthwise layer take 95,790 cycles against the C++'s 82,340. The dense layers and the softmax are faster than the C++'s.

## Autoencoder and its reconstruction error

The model of the [autoencoder example]({{ site.baseurl }}/tflite-autoencoder-digits), four dense layers with 6,912 weights and a 112-byte arena, and the anomaly score of its output. The C++ is version 28.0.

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| Autoencoder, 64-48-8-48-64 | 37,842 | **37,309** | **92,505** | 94,010 | **15,705** | 20,117 |
| Reconstruction error, 64 values | **1,015** | 1,203 | 2,244 | **2,209** | **530** | 1,026 |

With DSP instructions, tinymind (C++) runs the model in 25,271 cycles on the F411 and 12,923 on the H753.

## Detection post-processing and on-device training

The box decoding at the end of an SSD detector, and training steps for the digits CNN above. For training, `forward` keeps what `backward` needs, and `backward` includes the weight update, with its deltas in `f32` or in Q12.20. The C++ training figures are for version 29.0.

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| detection, 192 anchors, fast NMS | 106,822 | **75,411** | 653,836 | **616,184** | **48,106** | 48,447 |
| detection, 192 anchors, regular NMS | 111,703 | **88,855** | 727,101 | **700,163** | **51,403** | 52,723 |
| detection, SSD MobileNet v1 shape (1,917 x 90) | 4,909,729 | **3,663,992** | - | - | **2,389,985** | 2,399,863 |
| training the dense head: `forward` | 243,731 | **233,661** | | | 136,474 | **130,496** |
| training the dense head: `backward` (f32 / Q12.20) | 136,740 / 123,539 | **125,708 / 104,758** | | | 160,472 / 86,750 | **144,285 / 76,951** |
| training the biases: `backward` (f32 / Q12.20) | **56,694 / 42,591** | 67,818 / 58,250 | | | **32,196 / 20,592** | 58,067 / 32,596 |

**Detection** is slower than the C++ on the F411 because it computes in `double`, as TFLM does, and this chip's floating-point unit is single-precision. Rust's software routines for `double` take about twice the cycles of the C++ toolchain's. You can [link the faster ones](#double-arithmetic-on-a-cortex-m4f): the three detection rows then take 79,937, 84,923 and 3,817,734 cycles.

**Training on the L031** works for the biases only: the other methods need more than its 8 KB of RAM. At `opt-level = 2` its Q12.20 `backward` takes 87,032 cycles, against 410,526 for the C++ at `-O2`. The other training methods are in [`bench/README.md`](https://github.com/danmcleran/tinymind-rs/blob/master/bench/README.md#on-device-training-of-the-digits-model).

## On-device training

The [XOR network]({{ site.baseurl }}/xor) (2-4-1, tanh and sigmoid, gradient descent with momentum), trained on the board:

| | F411 Q16.16 | F411 Q8.8 | L031 Q16.16 | L031 Q8.8 | H753 Q16.16 | H753 Q8.8 |
|---|---:|---:|---:|---:|---:|---:|
| Cycles per training step | 1,428 | 673 | 5,257 | 3,406 | 865 | 465 |
| Time per step | 14.3 µs | 6.7 µs | 164 µs | 106 µs | 2.2 µs | 1.2 µs |
| Inference cycles | 1,270 | 481 | 4,208 | 2,533 | 766 | 344 |

Every weighted sum is exact and rounded once (see [Arithmetic]({{ site.baseurl }}/q-format#arithmetic)). That costs cycles: with the arithmetic of version 0.10.0 a step on the F411 took 1,260 and 439.

Cycles per step are averages over all 20,000 steps. The example skips training while its error is within tolerance, and both networks solve XOR within about 2,000 steps.

## Anomaly detection, trained on the device

The [anomaly-detection example]({{ site.baseurl }}/anomaly): an 8-4-8 autoencoder in Q16.16 trains for 3,000 steps on the board, then checks 512 windows of a signal.

| | F411 | L031 | H753 |
|---|---:|---:|---:|
| Training, 3,000 steps (signal generation included) | 0.34 s | 4.9 s | 43 ms |
| One training step | 10,531 cycles | 46,365 cycles | 5,481 cycles |
| One detection | 2,114 cycles | 9,582 cycles | 1,359 cycles |

## Fine-tuning heads

The two [heads]({{ site.baseurl }}/fine-tuning) of the gas sensor example, `DenseHead<Q16_16, 32, 6>` and `PrototypeHead<Q16_16, 32, 6>`, on 30 labelled samples of 6 classes:

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust |
|---|---:|---:|---:|---:|---:|
| `DenseHead` training step | 12,065 (121 µs) | **7,391** | 63,156 (1.97 ms) | **52,223** | **6,683** (17 µs) |
| the same, with the embedding's gradient | 15,427 | **9,190** | 82,071 | **68,591** | **8,592** |
| `DenseHead` prediction | 4,030 | **2,247** | 18,678 | **15,864** | **1,500** |
| `PrototypeHead` update | **792** | - | **7,568** | - | **601** |
| `PrototypeHead` prediction | **3,128** | - | **18,127** | - | **1,981** |
| Whole adaptation, 30 epochs × 30 samples | 106 ms | **65 ms** | 1.75 s | **1.45 s** | **14.7 ms** |

The C++ figures are from 2026-11-13. Both libraries have since changed the arithmetic so that it works over the whole range of the format, which costs cycles, and the C++ has not been measured again. With the earlier arithmetic the Rust's `DenseHead` step took 9,350 cycles on the F411 and 51,224 on the L031.

## Log-mel front end and anomaly scores

One 256-sample audio or vibration frame turned into 32 log-mel bands and 13 MFCCs, and anomaly scores over 32 int8 features:

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| Log-mel frame, 256 samples to 32 bands | 43,634 (436 µs) | **39,086** | 157,666 (4.93 ms) | **131,239** | **21,357** (53 µs) | 22,968 |
| 13 MFCCs from 32 bands | **2,449** | 2,742 | 34,872 | **33,567** | **996** | 1,184 |
| k-means score, 32 features, 8 clusters | 3,698 | **3,559** | 24,672 | **23,570** | **1,726** | 2,026 |
| Gaussian score, 32 features, 4 components | **1,786** | 1,964 | **12,170** | 12,435 | **783** | 1,022 |
| Full-covariance Gaussian score, 32 features, 1 component | **5,334** | 5,686 | **9,826** | 12,153 | 2,527 | **2,463** |
| k-means learning step | **2,471** | 2,930 | **11,529** | 25,550 | **1,276** | 2,058 |

At a frame every 40 ms (128 samples at 3.2 kHz), the log-mel frame takes 0.4 ms on the F411 and 4.9 ms on the L031. Scoring it or learning from it takes less than 1 ms on either.

## Sensor features and fault classifiers

The front ends and classifiers of the [vibration fault example]({{ site.baseurl }}/vibration-faults). A classifier scores one full-covariance Gaussian per condition. The C++ is version 27.0.

| Median cycles | F411 Rust | F411 C++ | L031 Rust | L031 C++ | H753 Rust | H753 C++ |
|---|---:|---:|---:|---:|---:|---:|
| Log-mel frame, 256 samples to 32 bands, no pre-emphasis | 43,630 | **39,322** | 157,564 | **130,800** | **21,350** | 22,568 |
| Log-mel frame, 256 samples to 8 bands | 40,021 | **36,947** | 144,815 | **122,102** | **19,875** | 21,269 |
| `QBandEnergies`, 256 samples to 8 bands and the spectral summary | 35,602 | **35,077** | 79,358 | **75,866** | **18,514** | 20,702 |
| `QTimeStats`, 256 samples | **13,465** | 16,341 | **40,258** | 45,542 | **8,124** | 10,418 |
| Fault classifier, 9 features, 4 conditions | 3,071 | **2,451** | 7,586 | **6,641** | 1,717 | **1,438** |
| Fault classifier, 32 features, 4 conditions | **22,257** | 29,312 | **43,491** | 49,807 | **10,444** | 12,888 |

On the L031, 8 rectangular bands (`QBandEnergies`) with their classifier take 86,944 cycles, 2.7 ms of the 40 ms between frames. That is 45% less than the 32 log-mel bands alone.

## Quantized FFT

One 256-point forward transform on 16-bit samples. The C++ figures are from its own FFT benchmark, whose samples are different ones.

| Forward transform, cycles | F411 | L031 | H753 |
|---|---:|---:|---:|
| **tinymind-rs**, `opt-level = 3` | **41,989 (420 µs)** | **91,428 (2.86 ms)** | **25,301 (63 µs)** |
| **tinymind-rs**, `opt-level = "s"` | **44,252** | **95,758** | **25,730** |
| tinymind (C++) `QFFT1D`, gcc `-O3` | 50,165 | 92,668 | 27,117 |
| **tinymind-rs** real-input FFT (`QRFft1D`, 256 real samples), `opt-level = 3` | **23,083** | **55,956** | **12,465** |
| **tinymind-rs** real-input FFT, `opt-level = "s"` | **27,132** | **60,619** | **12,979** |
| tinymind (C++) `QRFFT1D`, gcc `-O3` | 24,103 | 48,943 | 12,969 |

On the L031 the complex transform's code takes 2,048 bytes at `opt-level = "s"` and 3,808 at 3. The C++'s takes 416 bytes at `-Os`, and 696 at `-O3` with a 256-byte table. The transform works in the caller's buffers and needs no memory of its own.

## Decision trees, imported from scikit-learn

A model of 90 gradient-boosted trees on int8 inputs and a forest of 15 voting trees on int16 inputs, from the [`imported_trees` example]({{ site.baseurl }}/trees). Cycles for one prediction, with the L031 images built at `opt-level = "s"`:

| | F411 | L031 | H753 |
|---|---:|---:|---:|
| Gradient boosting, walking the node pool | 8,943 (89 µs) | 18,050 (564 µs) | 5,432 (14 µs) |
| Gradient boosting, nested `if`s | 1,679 (17 µs) | 2,627 (82 µs) | 814 (2 µs) |
| Random forest, pool / nested `if`s | 2,050 / 461 | 3,936 / 820 | 1,265 / 252 |
| Gradient boosting / random forest, packed trees | 6,861 / 1,938 | 11,810 / 3,093 | 4,587 / 1,405 |
| 36 trees (3 KB of nodes) read from flash / from an SRAM copy | 3,958 / 3,363 | 6,586 / 6,170 | 2,359 / 2,396 |

The importer writes each model in all three forms. Nested `if`s are the fastest, and their code grows with the number of nodes. The packed form has the smallest tables: 3.2 KB for both models, against 10.1 KB for the node pools. The models are read from flash and need no RAM.

## Settings for your own build

The crate cannot choose compiler settings for you: they belong to your application and apply to the whole program. These are the ones used here, for a Cortex-M4F:

```toml
# .cargo/config.toml
[target.thumbv7em-none-eabihf]
rustflags = ["-C", "target-cpu=cortex-m4"]
```

```toml
# Cargo.toml
[profile.release]
opt-level = 3
lto = true
codegen-units = 1
panic = "abort"
```

| Setting | When | Effect |
|---|---|---|
| `target-cpu` | Always | Up to a third of the cycles: see the two tables below |
| `opt-level = "s"` | Flash is short | The KWS-shaped CNN shrinks from 6,440 to 4,112 bytes on the F411 and takes 2.8 times the cycles |
| Scheduler off | Small Q16.16 networks on a Cortex-M4 | The anomaly demo's training step takes 23% fewer cycles, most int8 networks more |
| Two options for [whole rows](#more-smlad-on-convolutions) | Large multi-channel convolutions on a Cortex-M4 or M7 | ResNet-8 takes 17% fewer cycles on the F411 |
| [libgcc's `double` routines](#double-arithmetic-on-a-cortex-m4f) | Detection, or networks in `f64`, on a Cortex-M4F | Detection takes 22% to 25% fewer cycles |

At `opt-level = "s"` most workloads on the H753 take 1.2 to 3.3 times the cycles. The FFT, detection and the trees hardly change. `"z"` is slower again and saves little more flash. The [table for every level](https://github.com/danmcleran/tinymind-rs/blob/master/bench/README.md#nucleo-h753zi-cortex-m7) is in the repository.

### `target-cpu` and the scheduler

Set `target-cpu` to your core. It decides how LLVM, the Rust compiler's back end, orders instructions. "Scheduler off" adds `-C llvm-args=-enable-misched=false`, and "top-down" adds `-C llvm-args=-misched-prera-direction=topdown`. Each column is compared with the first. These tables are from 2026-12-26, with the code of version 0.6.0 (ResNet-8: 0.6.1), so their first column differs a little from the figures above.

F411 cycles:

| | `target-cpu=cortex-m4` | no `target-cpu` (the `thumbv7em` target's generic tuning) | `cortex-m4`, scheduler off | `cortex-m4`, top-down scheduling |
|---|---:|---:|---:|---:|
| int8 MLP | 14,616 | +12.1% | −7.5% | −4.1% |
| KWS-shaped CNN | 190,939 | −3.4% | +3.1% | −8.7% |
| MLPerf DS-CNN | 10,793,119 | +32.9% | +9.3% | +1.0% |
| MLPerf ResNet-8 | 46,454,727 | +6.0% | +3.8% | +1.7% |
| Anomaly demo: training step | 8,430 | −24.9% | −22.9% | −2.4% |
| Anomaly demo: detection | 1,556 | −11.3% | −11.8% | −11.8% |

H753 cycles:

| | `target-cpu=cortex-m7` | no `target-cpu` | `cortex-m7`, scheduler off | `cortex-m7`, top-down scheduling |
|---|---:|---:|---:|---:|
| int8 MLP | 5,719 | +48.7% | +14.0% | +9.3% |
| KWS-shaped CNN | 93,585 | +16.9% | +24.6% | +1.1% |
| MLPerf DS-CNN | 5,159,910 | +48.4% | +15.2% | +25.8% |
| MLPerf ResNet-8 | 25,773,163 | −6.1% | +6.8% | −5.8% |
| person detection, default plan | 16,217,143 | +38.6% | +14.4% | +17.4% |
| Anomaly demo: training step | 3,621 | +17.7% | +18.9% | +24.4% |
| Anomaly demo: detection | 768 | +12.5% | +6.1% | −0.4% |

- **On a Cortex-M4**, use `target-cpu=cortex-m4` for int8 networks. No other column is better on all of them, and without the setting the DS-CNN takes a third more cycles.
- **Small Q16.16 networks on a Cortex-M4** are the exception. With `cortex-m4`, LLVM orders their 64-bit products so that they no longer fit in the registers ([llvm/llvm-project#241851](https://github.com/llvm/llvm-project/issues/241851)). The settings for `cortex-m3`, `cortex-m33` and `cortex-m35p` share the problem. If such a network dominates your program, measure it with the scheduler off.
- **On a Cortex-M7**, set `target-cpu=cortex-m7` and leave the scheduler alone. Without the setting, the build is also for a single-precision floating-point unit, so every `f64` operation becomes a library call.
- **On a Cortex-M0+**, `target-cpu=cortex-m0plus` changed no timing when it was compared, and neither did the top-down option.

`-C llvm-args` options are LLVM internals without any promise of stability. A Rust update can rename or drop one, and the build then fails. Measure on your own model before you rely on one.

### More SMLAD on convolutions

`SMLAD` multiplies two pairs of 16-bit numbers in one instruction, on cores with the DSP extension (Cortex-M4, M7, M33). LLVM uses it for most of a convolution over several input channels without any setting, but not for 1x1 ones. With these two options it uses it for whole rows:

```
-C llvm-args=-arm-parallel-dsp-load-limit=512 --cfg tinymind_unrolled_rows
```

ResNet-8 then takes 17% fewer cycles on the F411 and 4% fewer on the H753, but the int8 digits CNN takes 17% and 5% more (measured on 2026-12-26).

### Double arithmetic on a Cortex-M4F

Detection post-processing uses `f64` whatever types you choose, and so do `AdamFloat` and `RmsPropFloat`, which take a square root in `f64` for each weight, also in an `f32` network. Networks, the other optimizers and training deltas use it only if you pick `f64`. To replace Rust's software routines with those of GCC's library, libgcc, take three object files out of it and pass them to the linker:

```bash
LIBGCC=$(arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 -print-libgcc-file-name)
arm-none-eabi-ar x "$LIBGCC" _arm_muldivdf3.o _arm_addsubdf3.o _arm_truncdfsf2.o
```

Then add `-C link-arg=<dir>/<file>.o` to `rustflags` for each of the three. Passing `libgcc.a` itself changes nothing. The outputs stay the same, and it works with link-time optimization.

libgcc's licence is the GPL with the GCC Runtime Library Exception, the terms under which every firmware built with GCC links it. On a Cortex-M0+ its routines are larger than Rust's: the L031 detection image then no longer fits.

## Reproduce it

The programs are in [`bench/`](https://github.com/danmcleran/tinymind-rs/tree/master/bench). You need one of the boards on USB, its Rust target (`thumbv7em-none-eabihf`, or `thumbv6m-none-eabi` for the L031), `openocd`, `arm-none-eabi-size`, and a clone of tinymind (C++) next to this repository, for its models and inputs.

```bash
F411_STLINK=<serial> bench/run.sh f411                     # or L031_STLINK and l031, H753_STLINK and h753
F411_STLINK=<serial> WORKLOADS="kws fft" bench/run.sh f411 # only some workloads
```

`<serial>` is the serial number of the board's ST-LINK. The script builds each program, flashes it, and prints its cycles and whether its hash matches. The MLPerf and person detection models need a download first. [`bench/README.md`](https://github.com/danmcleran/tinymind-rs/blob/master/bench/README.md) has that step, the measuring method and the measurements behind each optimization.

Without a board, `scripts/qemu-bench.sh` runs the same programs in the QEMU emulator. It checks the results but cannot measure time.

These are three boards, one model per task and one compiler version. Measure your own network before you choose a chip by these numbers.
