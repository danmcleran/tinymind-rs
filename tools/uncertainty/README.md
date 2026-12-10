# tools/uncertainty

Fits the combiner of `QTemporalUncertainty`
(`tinymind::int8::uncertainty`), a port of tinymind (C++)'s
`apps/uncertainty` with a Rust back end.

The tracker turns each frame of a classifier stream into four integer
features (Q16): how much the probabilities disagree with those 1, 2 and 4
frames back (Jensen-Shannon divergence), how far a feature vector has
drifted at the same lags (cosine), how often the predicted class flipped,
and 1 - the largest probability (or a single-frame confidence the caller
passes, such as the logit margin). A logistic map with Q12 integer weights
turns them into a score in [0, 255]. This tool chooses those weights.

`tinymind_uncertainty.py` mirrors the tracker's integer arithmetic exactly,
so the features it computes from recorded frames are the ones the device
computes. It fits the logistic map by Newton's method (with a small L2
penalty on the standardized features, so a feature with a small spread is
not shrunk toward 0) on frames labelled 1 (the prediction was wrong, or the
frame is out of distribution) or 0, rounds the weights to Q12, and writes
them as a Rust module. Everything from `import argparse` to the end of
`auroc` is tinymind (C++)'s code, unchanged; `scripts/compare-with-cpp.sh`
checks it.

```
python3 tinymind_uncertainty.py frames.npz -o uncertainty_combiner.rs
```

`frames.npz` holds:

| Array | Shape | Meaning |
|---|---|---|
| `probabilities` | N x C | the stored softmax output of each frame |
| `labels` | N | 1 for a frame to abstain on, 0 otherwise |
| `features` | N x F, optional | a hidden layer's output, for the drift feature |
| `stream_start` | N, optional | true where a new stream begins (where the device calls `reset()`) |
| `probability_zero_point` | scalar, optional | default -128 (TFLite's int8 softmax) |
| `feature_zero_point` | scalar, optional | default 0 |
| `confidence` | N, optional | a Q16 single-frame score that replaces 1 - p_max, as passed to `observe()` (the logit margin times 257, say) |

It prints the AUROC of the fitted score and of the confidence alone on the
same frames, then writes `UNCERTAINTY_WEIGHTS` and `UNCERTAINTY_BIAS`
(`--name` changes the prefix) for `QTemporalUncertainty::set_combiner`. A
feature with no spread (drift, when there are no feature vectors) keeps
weight 0.

`example_digits.py` fits the combiner of the `onnx_digits_int8` example's
`--uncertainty` study from the frames `--uncertainty-train` writes, after
checking that the mirror gives the Rust tracker's features on every frame:

```
cargo run --release --example onnx_digits_int8 -- --uncertainty-train output
python3 -I tools/uncertainty/example_digits.py output/onnx_digits_int8_uncertainty_train.csv
```

It writes `examples/common/onnx_digits_uncertainty_combiner.rs`, with the
same weights tinymind (C++)'s fitter writes for its example.

## Tests

`python3 -I test_uncertainty.py -v` (numpy and cargo; run by
`scripts/compare-with-cpp.sh`), tinymind (C++)'s tests with the Rust tracker
in place of the C++ header:

* the Python mirror against `QTemporalUncertainty`, bit for bit, on random
  streams (int8 with and without features, int16, with resets and a
  caller's confidence on some frames): features, predicted class, logit and
  score;
* the emitted module compiles and gives the same scores;
* the log2 and sigmoid tables against double, and the AUROC helper;
* on synthetic streams whose errors come with unstable outputs, the fitted
  score beats confidence alone by more than 0.1 AUROC, on held-out frames
  too, and rounding the weights to Q12 moves the AUROC by under 0.01.
