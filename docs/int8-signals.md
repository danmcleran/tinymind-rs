---
title: Before and after the model
layout: default
parent: Int8 inference
nav_order: 50.03
---

# Before and after the model

A network rarely works alone. This page lists what the crate has for the steps around it: from a raw signal to the network's input, from its output to a decision, and changing the model on the device. Everything here can run in integers only on the device, except [SSD detection](#finding-objects).

- [Check the sensor first](#check-the-sensor-first)
- [Features from a signal](#features-from-a-signal)
- [Finding objects](#finding-objects)
- [Finding what is unusual](#finding-what-is-unusual)
- [Knowing when not to trust an answer](#knowing-when-not-to-trust-an-answer)
- [Learning on the device](#learning-on-the-device)

## Check the sensor first

A stuck or saturated sensor gives samples that every layer computes on correctly, and an answer that means nothing. Check each window before the model sees it:

- **Stuck.** The standard deviation from [`QTimeStats`]({{ site.baseurl }}/api/tinymind/int8/struct.QTimeStats.html) is near 0, but seldom exactly 0, because the converter still adds a little noise. Measure a healthy sensor at rest, and set a minimum below its standard deviation and above the converter's noise alone. If the two are about the same, this check cannot tell a stuck sensor from one at rest.
- **Saturated.** Count the samples at the sensor's limits, such as 0 and 4095 for a 12-bit converter. The library does not know these limits. Light clipping may change the statistics and an anomaly score too little to notice.

The documentation of [`QTimeStats`]({{ site.baseurl }}/api/tinymind/int8/struct.QTimeStats.html) has such a check in code.

If the model learns on the device, keep such windows out of it. One that [adapts to its input](#test-time-adaptation) adapts to the fault. [`QKMeansAnomalyTrainer`]({{ site.baseurl }}/api/tinymind/int8/struct.QKMeansAnomalyTrainer.html) gives an input that barely moved while learning a weight of up to 256, so once the sensor works again, normal values look like an anomaly.

## Features from a signal

All of these take `i16` samples.

| You need | Use |
|---|---|
| Mean, RMS, peak, crest factor, skewness, kurtosis, zero crossings | [`QTimeStats`]({{ site.baseurl }}/api/tinymind/int8/struct.QTimeStats.html), on 2 to 16,384 samples |
| Energy in frequency bands that you choose | [`QBandEnergies`]({{ site.baseurl }}/api/tinymind/int8/struct.QBandEnergies.html), with [`bands_from_edges`]({{ site.baseurl }}/api/tinymind/int8/fn.bands_from_edges.html) |
| A log-mel spectrogram, for audio or vibration | [`QLogMelSpectrogram`]({{ site.baseurl }}/api/tinymind/int8/struct.QLogMelSpectrogram.html) |
| MFCCs | [`QMfcc`]({{ site.baseurl }}/api/tinymind/int8/struct.QMfcc.html), on the log-mel bands |
| The spectrum of a real signal | [`QRFft1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QRFft1D.html) |
| The spectrum of a complex signal, or the inverse | [`QFft1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QFft1D.html) |
| The input of TensorFlow Lite's micro_speech models | [`microfrontend`]({{ site.baseurl }}/api/tinymind/int8/microfrontend/) |

- **Frame length.** The FFTs, and the features that use them, need a power of two.
- **Tables from the host.** The window, FFT, filter and DCT tables come from [`build_hann_window`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_hann_window.html), [`build_fft_twiddles`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_fft_twiddles.html), [`build_mel_filterbank`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_mel_filterbank.html) and [`build_dct_matrix`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_dct_matrix.html).
- **Band edges.** [`build_band_edges_from_hz`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_band_edges_from_hz.html) and [`build_log_spaced_band_edges`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_log_spaced_band_edges.html) compute them. The first refuses edges that decrease.
- **Which FFT.** For real input, [`QRFft1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QRFft1D.html) does about half the work of [`QFft1D`]({{ site.baseurl }}/api/tinymind/int8/struct.QFft1D.html). Its largest error is somewhat larger: about 9 steps of the output against 6 at 256 points.
- **Quiet signals.** [`QLogMelSpectrogram`]({{ site.baseurl }}/api/tinymind/int8/struct.QLogMelSpectrogram.html) and [`QBandEnergies`]({{ site.baseurl }}/api/tinymind/int8/struct.QBandEnergies.html) scale each frame up first, so quiet frames keep their precision.

To train a model on the same features, use [`tools/features`](https://github.com/danmcleran/tinymind-rs/tree/master/tools/features). It computes [`QTimeStats`]({{ site.baseurl }}/api/tinymind/int8/struct.QTimeStats.html) and [`QBandEnergies`]({{ site.baseurl }}/api/tinymind/int8/struct.QBandEnergies.html) in Python, bit for bit, and writes the tables for the device.

The micro_speech front end holds about 5 KB of buffers and state. It keeps a noise estimate from frame to frame, until `reset`. Its tables come from TensorFlow Lite Micro's preprocessor model, through [an importer]({{ site.baseurl }}/import#audio-front-ends).

Examples: [log-mel front end]({{ site.baseurl }}/logmel), [vibration fault classification]({{ site.baseurl }}/vibration-faults), [micro_speech]({{ site.baseurl }}/tflite-micro-speech).

## Finding objects

| Your model | Use | Result |
|---|---|---|
| SSD detector | [`QDetectionPostProcess`]({{ site.baseurl }}/api/tinymind/int8/detection/struct.QDetectionPostProcess.html) | Boxes, classes and scores |
| FOMO model | [`QFomoDecoder`]({{ site.baseurl }}/api/tinymind/int8/struct.QFomoDecoder.html) | Centre, class, score and size in cells |

**SSD.** [`QDetectionPostProcess`]({{ site.baseurl }}/api/tinymind/int8/detection/struct.QDetectionPostProcess.html) decodes the boxes and removes overlapping ones, with the results of TensorFlow Lite Micro's `TFLite_Detection_PostProcess`.

- Its fast form looks at the best class of each box, its regular form at every class.
- It decodes boxes in `f64`, in software on a core without a double-precision unit.
- Its work space takes about 29 bytes per anchor plus 512: 56 KB for the 1,917 anchors of SSD MobileNet. You provide it.
- On the host, build its tables with [`build_detection_center_table`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_detection_center_table.html) and [`build_detection_half_size_table`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_detection_half_size_table.html), and its threshold with [`detection_score_threshold`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.detection_score_threshold.html). Also call `boxes_always_valid` there, because the device does not check for empty boxes.

**FOMO.** [`QFomoDecoder`]({{ site.baseurl }}/api/tinymind/int8/struct.QFomoDecoder.html) joins neighbouring cells of the same class into one object. You set the score threshold, the smallest group and whether diagonal neighbours count. The grid can have up to 255 cells on each side, and the work space takes 3 bytes per cell. [FOMO digits]({{ site.baseurl }}/tflite-fomo-digits) is an example.

## Finding what is unusual

These score how unusual an input is. You compare the score with a threshold.

| Scorer | What it measures | Where it is fitted |
|---|---|---|
| [`QKMeansAnomaly`]({{ site.baseurl }}/api/tinymind/int8/struct.QKMeansAnomaly.html) | Distance to the nearest of `K` centres | On the device, with [`QKMeansAnomalyTrainer`]({{ site.baseurl }}/api/tinymind/int8/struct.QKMeansAnomalyTrainer.html) |
| [`QDiagGaussianAnomaly`]({{ site.baseurl }}/api/tinymind/int8/struct.QDiagGaussianAnomaly.html) | How unlikely the features are, each on its own | On the host, with [`build_diag_gaussian_anomaly`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_diag_gaussian_anomaly.html) |
| [`QGaussianAnomaly`]({{ site.baseurl }}/api/tinymind/int8/struct.QGaussianAnomaly.html) | The same, and whether they fit together | On the host, with [`build_gaussian_anomaly`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_gaussian_anomaly.html) |
| [`QReconstructionError`]({{ site.baseurl }}/api/tinymind/int8/struct.QReconstructionError.html) | How badly an autoencoder copies its input | From the model's scales, with [`build_reconstruction_error`]({{ site.baseurl }}/api/tinymind/int8/calibration/fn.build_reconstruction_error.html) |

- **Inputs.** The first three take `F` int8 features, such as log-mel bands or a network's embedding.
- **Cost of the full Gaussian.** [`QGaussianAnomaly`]({{ site.baseurl }}/api/tinymind/int8/struct.QGaussianAnomaly.html) also notices when a known relation between two features breaks. For each component it needs `F * (F + 1) / 2` multiplications and as many `i16` table entries.
- **Learning normal on the device.** [`QKMeansAnomalyTrainer`]({{ site.baseurl }}/api/tinymind/int8/struct.QKMeansAnomalyTrainer.html) sees one sample at a time and stores none. It takes 3 &times; `K` &times; `F` bytes of RAM, plus 18 per centre and 10 per feature. With a limit on how many samples a centre remembers, it follows a slow drift.
- **K-means scale.** A typical normal sample scores about 256.
- **Refused fits.** The two Gaussian builders return an error for a fit that gives no usable tables.

Examples: [vibration anomaly detection]({{ site.baseurl }}/vibration) and [an autoencoder on digits]({{ site.baseurl }}/tflite-autoencoder-digits). The ONNX and TensorFlow Lite importers write the reconstruction error into the model's module with the option `reconstruction`.

## Knowing when not to trust an answer

The module [`uncertainty`]({{ site.baseurl }}/api/tinymind/int8/uncertainty/) scores how sure a classifier is, for int8 and int16 outputs. A larger score means less sure.

| Score | Computed from |
|---|---|
| [`margin_uncertainty`]({{ site.baseurl }}/api/tinymind/int8/uncertainty/fn.margin_uncertainty.html) | The gap between the two largest logits |
| [`max_prob_uncertainty`]({{ site.baseurl }}/api/tinymind/int8/uncertainty/fn.max_prob_uncertainty.html) | The largest probability of a softmax |
| [`QTemporalUncertainty`]({{ site.baseurl }}/api/tinymind/int8/uncertainty/struct.QTemporalUncertainty.html) | How the output changes over the last frames of a stream |

The third needs weights that [`tools/uncertainty`](https://github.com/danmcleran/tinymind-rs/tree/master/tools/uncertainty) fits on the host.

An [`QAbstentionGate`]({{ site.baseurl }}/api/tinymind/int8/uncertainty/struct.QAbstentionGate.html) then rejects answers whose score is above a threshold. There are two ways to set it:

- **Fixed.** Collect scores on clean data in a [`QScoreHistogram`]({{ site.baseurl }}/api/tinymind/int8/uncertainty/struct.QScoreHistogram.html) and choose the share of answers to reject. If the gate later rejects many more, the input has probably drifted.
- **Tracked.** A [`QStreamingQuantile`]({{ site.baseurl }}/api/tinymind/int8/uncertainty/struct.QStreamingQuantile.html) follows the scores that the device sees, so the share of rejected answers stays near your choice.

The [digits example]({{ site.baseurl }}/onnx-digits#flagging-wrong-predictions-on-a-camera-stream) compares the three scores on a simulated camera stream.

## Learning on the device

| You have on the device | Use | What changes |
|---|---|---|
| Labelled samples | [Training](#training) | Weights and biases |
| Labelled samples, and little RAM | [A trainable last layer]({{ site.baseurl }}/fine-tuning) | A small classifier after the frozen model |
| Unlabelled input that drifts | [Test-time adaptation](#test-time-adaptation) | Requantizers and biases of convolutions |
| Normal samples only | [`QKMeansAnomalyTrainer`]({{ site.baseurl }}/api/tinymind/int8/struct.QKMeansAnomalyTrainer.html) | An anomaly score |

### Training

The module [`train`]({{ site.baseurl }}/api/tinymind/int8/train/) takes gradient steps on an int8 network. It covers dense layers, pointwise, standard and depthwise convolutions, and the pools. The ONNX and TensorFlow Lite importers write the whole training step with the option `trainable`.

- **Choose what to train**: the biases alone, all weights, or the weights of some output channels. Biases need the least memory, because their update does not need the layer's input.
- **Choose the type of the deltas**: `f32`, `f64`, or a Q format on a core without a floating-point unit. The importers can write `f32`, `f64` or a rounding Q format such as `QValueRoundUp<i32, 20>`.
- **Nothing wraps.** In a Q format, a delta or a step that does not fit becomes the nearest value that does. Weights stay within -127 to 127.
- **Very small steps are lost.** A step of less than half a unit of an int8 weight leaves the weight as it is.

[Training the int8 digits model]({{ site.baseurl }}/int8-on-device-training) compares six choices of what to train, with their memory.

### Test-time adaptation

When a sensor drifts, the sums inside a convolution shift away from what the model was trained on. [`QTtaAdapter`]({{ site.baseurl }}/api/tinymind/int8/struct.QTtaAdapter.html) measures the mean and variance of each channel as frames arrive, and corrects the layer's requantizers and biases. It needs no labels, no gradients and no floating point.

- **Layers.** It adapts [`QConv2DPerChannel`]({{ site.baseurl }}/api/tinymind/int8/struct.QConv2DPerChannel.html), [`QDepthwiseConv2D`]({{ site.baseurl }}/api/tinymind/int8/struct.QDepthwiseConv2D.html) and [`QPointwiseConv2DPerChannel`]({{ site.baseurl }}/api/tinymind/int8/struct.QPointwiseConv2DPerChannel.html).
- **Before use**, a [`QTtaCalibrator`]({{ site.baseurl }}/api/tinymind/int8/struct.QTtaCalibrator.html) measures the same statistics on clean frames, on the host or on the device.
- **Cost.** With every frame observed and every fourth output pixel sampled, the digits network took 513,569 cycles on a Cortex-M4F instead of 241,293. Observe one frame in several to spread this.
- **Bad frames.** In an imported model, call `forward_adapted` with `observe = false` for a frame that fails the [sensor check](#check-the-sensor-first).

The ONNX and TensorFlow Lite importers add it with the option `adapt`. The [digits example]({{ site.baseurl }}/onnx-digits#test-time-adaptation-under-sensor-drift) measures it under a simulated drift.
