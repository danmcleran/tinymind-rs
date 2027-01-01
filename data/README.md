# data

- `iris.data`: the [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris)
  (R. A. Fisher, 1936; UCI Machine Learning Repository,
  [doi:10.24432/C56C76](https://doi.org/10.24432/C56C76)), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is a byte-for-byte
  copy of tinymind (C++)'s `examples/iris/iris.data`, which the `iris` example reads;
  `scripts/compare-with-cpp.sh` checks that the two copies still match.
- `optdigits.tra`, `optdigits.tes`: the [Optical Recognition of Handwritten Digits dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
  (E. Alpaydin and C. Kaynak, 1998; UCI Machine Learning Repository,
  [doi:10.24432/C50P49](https://doi.org/10.24432/C50P49)), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Byte-for-byte
  copies of tinymind (C++)'s `examples/optical_digits/optdigits.tra` and `.tes`,
  which the `optical_digits` example reads; `scripts/compare-with-cpp.sh`
  checks that the copies still match. They are left out of the published
  crate (`exclude` in `Cargo.toml`): 828 KB, too large to ship to every user.
- `ae.train`, `ae.test`: the [Japanese Vowels dataset](https://archive.ics.uci.edu/dataset/128/japanese+vowels)
  (M. Kudo, J. Toyama and M. Shimbo, 1999; UCI Machine Learning Repository,
  [doi:10.24432/C5NS47](https://doi.org/10.24432/C5NS47)), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Byte-for-byte
  copies of tinymind (C++)'s `examples/elman_vowels/ae.train` and `.test`,
  which the `elman_vowels` example reads; `scripts/compare-with-cpp.sh` checks
  that the copies still match. Left out of the published crate: 1.1 MB.
- `ENB2012_data.csv`: the [Energy Efficiency dataset](https://archive.ics.uci.edu/dataset/242/energy+efficiency)
  (A. Tsanas and A. Xifara, 2012; UCI Machine Learning Repository,
  [doi:10.24432/C51307](https://doi.org/10.24432/C51307)), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is a byte-for-byte
  copy of tinymind (C++)'s `examples/energy_efficiency/ENB2012_data.csv` (CRLF line
  endings, kept by `.gitattributes`), which the `energy_efficiency` example
  reads; `scripts/compare-with-cpp.sh` checks that the two copies still match.
- `digits_int8.tflite`: a small model to try the TensorFlow Lite importer on, the one of
  the `tflite_digits_int8` example. It is a byte-for-byte copy of tinymind (C++)'s
  `examples/tflite_digits_int8/models/digits_int8.tflite` (MIT; see `NOTICE`), trained
  on the digits dataset above; `scripts/compare-with-cpp.sh` checks that the two copies
  still match. Left out of the published crate.
- `digits_int8.bin`, `digits_qat_int8.bin`: the weight blobs of tinymind (C++)'s
  `examples/onnx_digits_int8` (its `models/*.bin`): the trained weights of that
  example's int8 and QAT models in tinymind (C++)'s weight-blob format, which the
  `onnx_digits_int8` example binds at run time. They are tinymind (C++)'s (MIT;
  see `NOTICE`), from models trained on the digits dataset above.
  `tools/import_onnx/example_digits.py` writes them again from the ONNX models,
  and `scripts/compare-with-cpp.sh` checks that both copies are tinymind (C++)'s
  byte for byte. Left out of the published crate, as the test set they are
  run on.

- `yes_1000ms.wav`, `no_1000ms.wav`, `silence_1000ms.wav`, `noise_1000ms.wav`:
  TensorFlow Lite for Microcontrollers' micro_speech test recordings (one
  second of 16 kHz, 16-bit mono audio each; Copyright The TensorFlow Authors,
  Apache License 2.0, whose text is `LICENSE-APACHE-2.0`; see `NOTICE`).
  Byte-for-byte copies of tinymind (C++)'s
  `examples/tflite_micro_speech_int8/testdata`, which the
  `tflite_micro_speech_int8` example reads; `scripts/compare-with-cpp.sh`
  checks that the copies still match. Left out of the published crate.
- `ecg_beats.bin`: 60 heartbeats (80 samples of two values and five values about
  timing, one int8 per byte) of the [MIT-BIH Arrhythmia Database](https://doi.org/10.13026/C2F305)
  v1.0.0 (G. B. Moody and R. G. Mark; PhysioNet), made available, as the
  database is, under the
  [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/)
  (see `NOTICE`, also for the paper to cite). They are the heartbeats of tinymind
  (C++)'s `examples/tflite_ecg_int8/reference.hpp`, which the `tflite_ecg_int8`
  example reads: filtered, compared with the person's usual heartbeat and rounded
  there. `tools/import_tflite/example_ecg.py` writes the file, and
  `scripts/compare-with-cpp.sh` checks that it is current. Left out of the
  published crate.
- `eeg_trials.bin`: 20 two-second trials (107 samples of 38 electrodes, one
  int8 per byte) of the [EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P)
  v1.0.0 (G. Schalk, 2009; PhysioNet), made available, as the dataset is, under
  the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/)
  (see `NOTICE`, also for the papers to cite). They are the trials of tinymind
  (C++)'s `examples/tflite_eegnet_int8/reference.hpp`, which the
  `tflite_eegnet_int8` example reads: filtered, reduced to 38 of 64 electrodes
  and rounded there. `tools/import_tflite/example_eegnet.py` writes the file,
  and `scripts/compare-with-cpp.sh` checks that it is current. Left out of the
  published crate.
- `LICENSE-APACHE-2.0`: the Apache License 2.0, under which the four
  recordings above are distributed.
