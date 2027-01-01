//! The onnx_digits_int8 example's program, shared by
//! `examples/onnx_digits_int8.rs` (which parses the command line) and
//! `tests/onnx_digits_golden.rs` (which runs it in-process against the C++
//! goldens). Port of tinymind (C++) `examples/onnx_digits_int8/onnx_digits_int8.cpp`;
//! see `examples/onnx_digits_int8.rs`.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_fixed;

#[path = "onnx_digits_uncertainty_combiner.rs"]
mod combiner;
#[path = "onnx_digits_model.rs"]
mod model;
#[path = "onnx_digits_16x8_model.rs"]
mod model16;
#[path = "onnx_digits_int4_model.rs"]
mod model4;
#[path = "onnx_digits_adapt_model.rs"]
mod model_adapt;
#[path = "onnx_digits_blob_model.rs"]
mod model_blob;
#[path = "onnx_digits_palette_model.rs"]
mod model_palette;
#[path = "onnx_digits_reference.rs"]
mod reference;

use tinymind::int8::uncertainty::{
    Prediction, QScoreHistogram, QTemporalUncertainty, margin_uncertainty, max_prob_uncertainty,
};

const RESULTS_CSV: &str = "onnx_digits_int8.csv";
const PLAN_CSV: &str = "onnx_digits_int8_plan.csv";
const SUMMARY_CSV: &str = "onnx_digits_int8_summary.csv";
const LOGITS_CSV: &str = "onnx_digits_int8_logits.csv";
const INT8_BLOB: &str = "digits_int8.bin";
const QAT_BLOB: &str = "digits_qat_int8.bin";
const DRIFT_CSV: &str = "onnx_digits_int8_drift.csv";
const DRIFT_STREAM_CSV: &str = "onnx_digits_int8_drift_stream.csv";
const UNCERTAINTY_TRAIN_CSV: &str = "onnx_digits_int8_uncertainty_train.csv";
const UNCERTAINTY_CSV: &str = "onnx_digits_int8_uncertainty.csv";
const UNCERTAINTY_CURVE_CSV: &str = "onnx_digits_int8_uncertainty_curve.csv";

const PIXELS: usize = 64;
const CLASSES: usize = 10;

/// One test digit: its pixels (0..16) and label.
struct Digit {
    pixels: [u8; PIXELS],
    label: usize,
}

/// `optdigits.tes`: 64 pixel values and the label per line.
fn load(path: &Path) -> io::Result<Vec<Digit>> {
    load_rows(path, reference::TEST_COUNT)
}

/// The first `count` digits of an optdigits file.
fn load_rows(path: &Path, count: usize) -> io::Result<Vec<Digit>> {
    let bad = |what: String| io::Error::new(io::ErrorKind::InvalidData, what);
    let text = fs::read_to_string(path)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot open {}", path.display())))?;
    let mut digits = Vec::new();
    for (n, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let values: Vec<u8> = line
            .split(',')
            .map(|v| v.trim().parse::<u8>())
            .collect::<Result<_, _>>()
            .map_err(|_| bad(format!("{}: bad value in row {n}", path.display())))?;
        let (label, pixels) = values
            .split_last()
            .ok_or_else(|| bad(format!("{}: empty row {n}", path.display())))?;
        let pixels: [u8; PIXELS] = pixels.try_into().map_err(|_| {
            bad(format!(
                "{}: row {n} has {} pixels",
                path.display(),
                pixels.len()
            ))
        })?;
        if pixels.iter().any(|&p| p > 16) {
            return Err(bad(format!("{}: bad pixel in row {n}", path.display())));
        }
        digits.push(Digit {
            pixels,
            label: usize::from(*label),
        });
    }
    if digits.len() < count {
        return Err(bad(format!(
            "{}: {} rows, expected {count}",
            path.display(),
            digits.len()
        )));
    }
    digits.truncate(count);
    Ok(digits)
}

/// The first index of the largest logit, as the C++ `argmax`.
fn argmax<T: PartialOrd + Copy>(logits: &[T; CLASSES]) -> usize {
    let mut best = 0;
    for c in 1..CLASSES {
        if logits[c] > logits[best] {
            best = c;
        }
    }
    best
}

/// A weight blob from `dir`, as the `&[i8]` the generated module binds.
fn load_blob(dir: &Path, name: &str) -> io::Result<Vec<i8>> {
    let path = dir.join(name);
    let bytes = fs::read(&path)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot open {}", path.display())))?;
    Ok(bytes.into_iter().map(|b| b as i8).collect())
}

/// Run the generated models on every test digit in `test_set` (the int8
/// model also bound from the weight blobs in `blob_dir`); write the four CSV
/// files into `out_dir` and the summary to `stdout`.
pub fn run(
    out_dir: &Path,
    test_set: &Path,
    blob_dir: &Path,
    stdout: &mut dyn Write,
) -> io::Result<()> {
    let bad = |what: String| io::Error::new(io::ErrorKind::InvalidData, what);
    let digits = load(test_set)?;
    let mut images: Vec<model::Input> = Vec::with_capacity(digits.len());
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let mut arena4: model4::Arena = [0; model4::ARENA_BYTES];
    let mut arena16: model16::Arena = [0; model16::ARENA_BYTES / 2];
    let mut arena_palette: model_palette::Arena = [0; model_palette::ARENA_BYTES];

    let mut results = BufWriter::new(File::create(out_dir.join(RESULTS_CSV))?);
    write!(
        results,
        "index,label,tinymind,tinymind_int4,tinymind_16x8,onnxruntime,float,tinymind_palette"
    )?;
    for p in 0..PIXELS {
        write!(results, ",p{p}")?;
    }
    writeln!(results)?;
    let mut logits_csv = BufWriter::new(File::create(out_dir.join(LOGITS_CSV))?);
    writeln!(logits_csv, "index,class,reference,int8,int16x8")?;

    let (mut correct, mut correct4, mut agree4, mut agree_ort) = (0usize, 0usize, 0usize, 0usize);
    let (mut correct_ort, mut correct_float, mut correct16) = (0usize, 0usize, 0usize);
    let (mut agree_float, mut agree_float16) = (0usize, 0usize);
    let (mut correct_palette, mut agree_palette) = (0usize, 0usize);
    let (mut error8, mut error16, mut worst8, mut worst16) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (n, digit) in digits.iter().enumerate() {
        // One input channel, so the row-major 8x8 image is already NHWC.
        let image: model::Input = core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                [reference::PIXEL_TO_INPUT[usize::from(digit.pixels[r * 8 + c])]]
            })
        });
        let image16: model16::Input = core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                [reference::PIXEL_TO_INPUT16[usize::from(digit.pixels[r * 8 + c])]]
            })
        });
        images.push(image);
        let label = digit.label;
        let logits = model::forward(&image, &mut arena);
        let predicted = argmax(&logits);
        let logits16 = model16::forward(&image16, &mut arena16);
        let predicted16 = argmax(&logits16);
        let float_class = usize::from(reference::FLOAT_PREDICTION[n]);
        correct16 += usize::from(predicted16 == label);
        agree_float += usize::from(predicted == float_class);
        agree_float16 += usize::from(predicted16 == float_class);
        if n < reference::REFERENCE_LOGIT_COUNT {
            // Logits in real units, against the int8-weight model run in float.
            for c in 0..CLASSES {
                let r = f64::from(reference::REFERENCE_LOGITS[n * CLASSES + c]);
                let v8 = f64::from(i32::from(logits[c]) - i32::from(model::OUTPUT_ZERO_POINT))
                    * f64::from(model::OUTPUT_SCALE);
                let v16 = f64::from(logits16[c]) * f64::from(model16::OUTPUT_SCALE);
                let e8 = if v8 > r { v8 - r } else { r - v8 };
                let e16 = if v16 > r { v16 - r } else { r - v16 };
                error8 += e8;
                error16 += e16;
                worst8 = if e8 > worst8 { e8 } else { worst8 };
                worst16 = if e16 > worst16 { e16 } else { worst16 };
                writeln!(
                    logits_csv,
                    "{n},{c},{},{},{}",
                    fmt_fixed(r, 6),
                    fmt_fixed(v8, 6),
                    fmt_fixed(v16, 6)
                )?;
            }
        }
        let predicted4 = argmax(&model4::forward(&image, &mut arena4));
        correct4 += usize::from(predicted4 == label);
        agree4 += usize::from(predicted4 == predicted);
        let predicted_palette = argmax(&model_palette::forward(&image, &mut arena_palette));
        correct_palette += usize::from(predicted_palette == label);
        agree_palette += usize::from(predicted_palette == predicted);
        let ort = usize::from(reference::ORT_PREDICTION[n]);
        correct += usize::from(predicted == label);
        agree_ort += usize::from(predicted == ort);
        correct_ort += usize::from(ort == label);
        correct_float += usize::from(float_class == label);
        write!(
            results,
            "{n},{label},{predicted},{predicted4},{predicted16},{ort},{float_class},{predicted_palette}"
        )?;
        for p in digit.pixels {
            write!(results, ",{p}")?;
        }
        writeln!(results)?;
    }
    results.flush()?;
    logits_csv.flush()?;
    let reference_count = (reference::REFERENCE_LOGIT_COUNT * CLASSES) as f64;

    // The test-time adaptive model, calibrated on the first 64 digits. Until
    // it observes a frame it runs on the shipped parameters, so its logits
    // are forward()'s.
    let mut calibration = model_adapt::Calibration::new();
    for image in images.iter().take(64) {
        model_adapt::calibrate(&mut calibration, image, &mut arena);
    }
    let targets = model_adapt::calibration_targets(&calibration);
    let mut adaptation = model_adapt::init_adaptation(&targets, 3);
    for (n, image) in images.iter().enumerate() {
        let logits = model::forward(image, &mut arena);
        if model_adapt::forward_adapted(&mut adaptation, image, &mut arena, false) != logits {
            return Err(bad(format!(
                "onnx_digits_adapt_model.rs: digit {n} differs from forward() before any frame is observed"
            )));
        }
    }

    // The weight-blob model: bind the int8 model's blob, then take an update
    // to the QAT model's weights. A corrupted update is refused and the bound
    // weights stay in service; the intact one binds.
    let int8_blob = load_blob(blob_dir, INT8_BLOB)?;
    let bound =
        model_blob::bind_weights(&int8_blob).map_err(|e| bad(format!("{INT8_BLOB}: {e}")))?;
    let blob_agree = images
        .iter()
        .filter(|image| {
            model::forward(image, &mut arena) == model_blob::forward(&bound, image, &mut arena)
        })
        .count();
    let mut qat_blob = load_blob(blob_dir, QAT_BLOB)?;
    let middle = qat_blob.len() / 2;
    qat_blob[middle] ^= 0x10;
    let corrupted = model_blob::bind_weights(&qat_blob).err();
    qat_blob[middle] ^= 0x10;
    let updated = model_blob::bind_weights_with_header(&qat_blob);
    let (corrupted, (update, update_header)) = match (corrupted, updated) {
        (Some(e), Ok(u)) => (e, u),
        (c, u) => {
            return Err(bad(format!(
                "{QAT_BLOB}: corrupted copy {}, intact copy {}",
                c.map_or("ok", |e| e.name()),
                u.err().map_or("ok", |e| e.name())
            )));
        }
    };
    let correct_update = images
        .iter()
        .zip(&digits)
        .filter(|(image, digit)| {
            argmax(&model_blob::forward(&update, image, &mut arena)) == digit.label
        })
        .count();

    let mut plan = BufWriter::new(File::create(out_dir.join(PLAN_CSV))?);
    writeln!(plan, "offset,size,first_layer,last_layer,outputs")?;
    for b in model::BUFFERS {
        writeln!(
            plan,
            "{},{},{},{},{}",
            b.offset, b.size, b.first_layer, b.last_layer, b.outputs
        )?;
    }
    plan.flush()?;

    let count = reference::TEST_COUNT;
    let total = count as f64;
    let accuracy = |k: usize| fmt_fixed(k as f64 / total, 4);
    let mut summary = BufWriter::new(File::create(out_dir.join(SUMMARY_CSV))?);
    writeln!(summary, "metric,value")?;
    writeln!(summary, "layers,{}", model::LAYER_NAMES.len())?;
    writeln!(summary, "arena_bytes,{}", model::ARENA_BYTES)?;
    writeln!(summary, "unshared_bytes,{}", model::UNSHARED_BYTES)?;
    writeln!(summary, "busiest_layer_bytes,{}", model::PEAK_LIVE_BYTES)?;
    writeln!(summary, "weight_bytes_int8,{}", model::WEIGHT_BYTES)?;
    writeln!(summary, "weight_bytes_int4,{}", model4::WEIGHT_BYTES)?;
    writeln!(
        summary,
        "weight_bytes_palette,{}",
        model_palette::WEIGHT_BYTES
    )?;
    writeln!(summary, "blob_bytes,{}", model_blob::BLOB_SIZE)?;
    writeln!(
        summary,
        "blob_params_ram_bytes,{}",
        size_of::<model_blob::Params>()
    )?;
    writeln!(summary, "blob_same_logits,{blob_agree}")?;
    writeln!(summary, "accuracy_blob_update,{}", accuracy(correct_update))?;
    writeln!(summary, "accuracy_int8,{}", accuracy(correct))?;
    writeln!(summary, "accuracy_int4,{}", accuracy(correct4))?;
    writeln!(summary, "accuracy_palette,{}", accuracy(correct_palette))?;
    writeln!(summary, "accuracy_16x8,{}", accuracy(correct16))?;
    writeln!(summary, "arena_bytes_16x8,{}", model16::ARENA_BYTES)?;
    writeln!(summary, "same_class_as_float_int8,{agree_float}")?;
    writeln!(summary, "same_class_as_float_16x8,{agree_float16}")?;
    writeln!(
        summary,
        "mean_logit_error_int8,{}",
        fmt_fixed(error8 / reference_count, 6)
    )?;
    writeln!(
        summary,
        "mean_logit_error_16x8,{}",
        fmt_fixed(error16 / reference_count, 6)
    )?;
    writeln!(summary, "max_logit_error_int8,{}", fmt_fixed(worst8, 6))?;
    writeln!(summary, "max_logit_error_16x8,{}", fmt_fixed(worst16, 6))?;
    summary.flush()?;

    writeln!(stdout, "test digits:                    {count}")?;
    writeln!(
        stdout,
        "tinymind int8 accuracy:         {}",
        accuracy(correct)
    )?;
    writeln!(
        stdout,
        "ONNX Runtime int8 accuracy:     {}",
        accuracy(correct_ort)
    )?;
    writeln!(
        stdout,
        "float (PyTorch) accuracy:       {}",
        accuracy(correct_float)
    )?;
    writeln!(
        stdout,
        "same class as ONNX Runtime:     {agree_ort} of {count}"
    )?;
    writeln!(
        stdout,
        "activation arena:               {} bytes (unshared {}, busiest layer {})",
        model::ARENA_BYTES,
        model::UNSHARED_BYTES,
        model::PEAK_LIVE_BYTES
    )?;
    writeln!(
        stdout,
        "int4 weights accuracy:          {} (same class as int8 on {agree4} of {count})",
        accuracy(correct4)
    )?;
    writeln!(
        stdout,
        "palettized accuracy:            {} (same class as int8 on {agree_palette} of {count})",
        accuracy(correct_palette)
    )?;
    writeln!(
        stdout,
        "weights:                        {} bytes int8, {} bytes in int4, {} bytes palettized",
        model::WEIGHT_BYTES,
        model4::WEIGHT_BYTES,
        model_palette::WEIGHT_BYTES
    )?;
    writeln!(
        stdout,
        "weight blob:                    {} bytes, ModelParams {} bytes of RAM",
        model_blob::BLOB_SIZE,
        size_of::<model_blob::Params>()
    )?;
    writeln!(
        stdout,
        "blob-bound int8 model:          same logits as model.hpp on {blob_agree} of {count}"
    )?;
    writeln!(
        stdout,
        "corrupted update:               refused ({}); the bound weights stay",
        corrupted.name()
    )?;
    writeln!(
        stdout,
        "update to the QAT weights:      model version {}, accuracy {}",
        update_header.model_version,
        accuracy(correct_update)
    )?;
    writeln!(
        stdout,
        "16x8 accuracy:                  {} (arena {} bytes, same weights)",
        accuracy(correct16),
        model16::ARENA_BYTES
    )?;
    writeln!(
        stdout,
        "same class as the float model:  int8 {agree_float}, 16x8 {agree_float16} of {count}"
    )?;
    writeln!(
        stdout,
        "logit error vs float activations (first {} digits): mean {} int8, {} 16x8; max {} int8, {} 16x8",
        reference::REFERENCE_LOGIT_COUNT,
        fmt_fixed(error8 / reference_count, 4),
        fmt_fixed(error16 / reference_count, 5),
        fmt_fixed(worst8, 4),
        fmt_fixed(worst16, 5)
    )?;
    writeln!(
        stdout,
        "wrote {RESULTS_CSV}, {PLAN_CSV}, {SUMMARY_CSV} and {LOGITS_CSV}"
    )?;
    Ok(())
}

/// The drift study (`--drift`). A sensor whose gain and offset have drifted
/// reads a pixel intensity x in [0, 1] as gain * x + offset, clipped to
/// [0, 1]; on the model's input grid (scale 1/255, zero point -128) that is
/// q' = clamp(round(gain * (q + 128)) + offset * 255) - 128. The gain is in
/// thousandths and the offset in input steps (1/255).
const CALIBRATION_DIGITS: usize = 256; // the first training digits
const DRIFT_MOMENTUM_SHIFT: u32 = 5; // EMA momentum 2^-5
const DRIFT_ORDERS: usize = 10; // stream orders per drift
const QUARTER: usize = 4; // observe one frame in four
const DRIFT_GAINS: [i32; 4] = [1000, 800, 600, 400];
const DRIFT_OFFSETS: [i32; 5] = [-26, 0, 26, 51, 77];

fn drift_image(image: &model::Input, gain_milli: i32, offset: i32) -> model::Input {
    image.map(|row| {
        row.map(|[q]| {
            let x = i32::from(q) + 128;
            let y = ((x * gain_milli + 500) / 1000 + offset).clamp(0, 255);
            [(y - 128) as i8]
        })
    })
}

/// A shuffle of the test digits (Fisher-Yates over a 32-bit LCG).
fn shuffle_stream(order: &mut [usize], seed: u32) {
    for (n, o) in order.iter_mut().enumerate() {
        *o = n;
    }
    let mut state = seed;
    for n in (1..order.len()).rev() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let k = (state >> 8) as usize % (n + 1);
        order.swap(n, k);
    }
}

/// Accuracy of `forward_adapted` over the test digits in `order`, all
/// drifted alike, observing every frame (`every` 1) or one in `every`.
#[allow(clippy::too_many_arguments)]
fn adapted_accuracy(
    targets: &model_adapt::AdaptationTargets,
    images: &[model::Input],
    labels: &[usize],
    order: &[usize],
    gain_milli: i32,
    offset: i32,
    every: usize,
    arena: &mut model_adapt::Arena,
) -> f64 {
    let mut adaptation = model_adapt::init_adaptation(targets, DRIFT_MOMENTUM_SHIFT);
    let mut correct = 0usize;
    for (i, &n) in order.iter().enumerate() {
        let drifted = drift_image(&images[n], gain_milli, offset);
        let logits = model_adapt::forward_adapted(&mut adaptation, &drifted, arena, i % every == 0);
        correct += usize::from(argmax(&logits) == labels[n]);
    }
    correct as f64 / images.len() as f64
}

/// Mean and sample standard deviation, as the C++ `meanAndDeviation`.
fn mean_and_deviation(v: &[f64]) -> (f64, f64) {
    let mut mean = 0.0;
    for x in v {
        mean += x;
    }
    mean /= v.len() as f64;
    let mut squares = 0.0;
    for x in v {
        squares += (x - mean) * (x - mean);
    }
    (mean, (squares / (v.len() - 1) as f64).sqrt())
}

/// The drift study: accuracy of the shipped and the adaptive model on the test
/// digits read through 20 drifted sensors and through one whose drift grows
/// over the stream; writes the two drift CSV files into `out_dir` and the
/// table to `stdout`. The clean targets come from the first 256 digits of
/// `train_set`.
pub fn drift(
    out_dir: &Path,
    train_set: &Path,
    test_set: &Path,
    stdout: &mut dyn Write,
) -> io::Result<()> {
    let digits = load(test_set)?;
    let to_input = |digit: &Digit| -> model::Input {
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                [reference::PIXEL_TO_INPUT[usize::from(digit.pixels[r * 8 + c])]]
            })
        })
    };
    let images: Vec<model::Input> = digits.iter().map(to_input).collect();
    let labels: Vec<usize> = digits.iter().map(|d| d.label).collect();
    let train: Vec<model::Input> = load_rows(train_set, CALIBRATION_DIGITS)?
        .iter()
        .map(to_input)
        .collect();
    let mut arena: model_adapt::Arena = [0; model_adapt::ARENA_BYTES];
    let count = images.len() as f64;

    // The clean targets, from training digits the test stream never sees.
    let mut calibration = model_adapt::Calibration::new();
    for image in &train {
        model_adapt::calibrate(&mut calibration, image, &mut arena);
    }
    let targets = model_adapt::calibration_targets(&calibration);

    let mut grid = BufWriter::new(File::create(out_dir.join(DRIFT_CSV))?);
    writeln!(
        grid,
        "gain,offset,shipped,adapted_mean,adapted_std,adapted_min,quarter_mean,quarter_std"
    )?;
    writeln!(
        stdout,
        "drift (gain, offset)   shipped   adapted (10 orders)   observing 1 in 4"
    )?;
    let mut order = vec![0usize; images.len()];
    for gain in DRIFT_GAINS {
        for offset in DRIFT_OFFSETS {
            let mut shipped_correct = 0usize;
            for (image, &label) in images.iter().zip(&labels) {
                let logits = model_adapt::forward(&drift_image(image, gain, offset), &mut arena);
                shipped_correct += usize::from(argmax(&logits) == label);
            }
            let shipped = shipped_correct as f64 / count;
            let mut every = [0.0f64; DRIFT_ORDERS];
            let mut quarter = [0.0f64; DRIFT_ORDERS];
            let mut worst = 1.0f64;
            for k in 0..DRIFT_ORDERS {
                shuffle_stream(&mut order, (k + 1) as u32);
                every[k] = adapted_accuracy(
                    &targets, &images, &labels, &order, gain, offset, 1, &mut arena,
                );
                quarter[k] = adapted_accuracy(
                    &targets, &images, &labels, &order, gain, offset, QUARTER, &mut arena,
                );
                worst = if every[k] < worst { every[k] } else { worst };
            }
            let (every_mean, every_deviation) = mean_and_deviation(&every);
            let (quarter_mean, quarter_deviation) = mean_and_deviation(&quarter);
            let g = f64::from(gain) / 1000.0;
            let o = f64::from(offset) / 255.0;
            writeln!(
                grid,
                "{},{},{},{},{},{},{},{}",
                fmt_fixed(g, 3),
                fmt_fixed(o, 4),
                fmt_fixed(shipped, 4),
                fmt_fixed(every_mean, 4),
                fmt_fixed(every_deviation, 4),
                fmt_fixed(worst, 4),
                fmt_fixed(quarter_mean, 4),
                fmt_fixed(quarter_deviation, 4)
            )?;
            writeln!(
                stdout,
                "({}, {o:+.2})           {}    {} +- {}       {} +- {}",
                fmt_fixed(g, 1),
                fmt_fixed(shipped, 4),
                fmt_fixed(every_mean, 4),
                fmt_fixed(every_deviation, 4),
                fmt_fixed(quarter_mean, 4),
                fmt_fixed(quarter_deviation, 4)
            )?;
        }
    }
    grid.flush()?;

    // A drift that grows over the stream: the gain falls from 1 to 0.4 and the
    // offset from 0 to -26/255 across the test digits, in file order.
    let mut stream = BufWriter::new(File::create(out_dir.join(DRIFT_STREAM_CSV))?);
    writeln!(stream, "index,gain,offset,shipped,adapted,quarter")?;
    let mut adaptation = model_adapt::init_adaptation(&targets, DRIFT_MOMENTUM_SHIFT);
    let mut quarter_adaptation = model_adapt::init_adaptation(&targets, DRIFT_MOMENTUM_SHIFT);
    let last = images.len() as i32 - 1;
    let (mut shipped_correct, mut adapted_correct) = (0usize, 0usize);
    for (n, (image, &label)) in images.iter().zip(&labels).enumerate() {
        let i = n as i32;
        let gain = 1000 - (600 * i + last / 2) / last;
        let offset = -((26 * i + last / 2) / last);
        let drifted = drift_image(image, gain, offset);
        let shipped = usize::from(argmax(&model_adapt::forward(&drifted, &mut arena)) == label);
        let adapted = usize::from(
            argmax(&model_adapt::forward_adapted(
                &mut adaptation,
                &drifted,
                &mut arena,
                true,
            )) == label,
        );
        let quarter = usize::from(
            argmax(&model_adapt::forward_adapted(
                &mut quarter_adaptation,
                &drifted,
                &mut arena,
                n % QUARTER == 0,
            )) == label,
        );
        shipped_correct += shipped;
        adapted_correct += adapted;
        writeln!(
            stream,
            "{n},{},{},{shipped},{adapted},{quarter}",
            fmt_fixed(f64::from(gain) / 1000.0, 3),
            fmt_fixed(f64::from(offset) / 255.0, 4)
        )?;
    }
    stream.flush()?;
    writeln!(
        stdout,
        "growing drift (gain 1 -> 0.4, offset 0 -> -0.10): shipped {}, adapted {}",
        fmt_fixed(shipped_correct as f64 / count, 4),
        fmt_fixed(adapted_correct as f64 / count, 4)
    )?;
    writeln!(stdout, "wrote {DRIFT_CSV} and {DRIFT_STREAM_CSV}")?;
    Ok(())
}

/// The uncertainty study (`--uncertainty-train`, `--uncertainty`). A camera
/// watches each digit for `FRAMES_PER_DIGIT` frames; every frame adds its own
/// pixel noise (each 0-16 count moves by up to `NOISE`, clipped), and in a
/// drift episode the sensor's gain and offset have drifted as in the drift
/// study. The model's logits go through an integer softmax and, with the 256
/// values of the layer before the classifier, into `QTemporalUncertainty`;
/// its confidence input is the logit margin. A frame is labelled 1 when its
/// prediction is wrong.
const TRAINING_COUNT: usize = 3823; // optdigits.tra
const FRAMES_PER_DIGIT: usize = 6;
const NOISE: i32 = 3;
const EPISODE_DIGITS: usize = 50; // digits per drift episode
const NOISE_SEEDS: usize = 5;
const ABSTAIN_ALPHA_Q16: u32 = 6554; // 0.1
const FEATURES: usize = 256; // the layer before the classifier
const FEATURE_LAYER: usize = 5;

type Tracker = QTemporalUncertainty<CLASSES, FEATURES>;

/// The layer before the classifier's output, kept by the hook.
struct PenultimateHook {
    features: [i8; FEATURES],
}

impl model::Hook for PenultimateHook {
    fn after(&mut self, layer: usize, output: &[i8]) {
        if let (FEATURE_LAYER, Ok(v)) = (layer, <&[i8; FEATURES]>::try_from(output)) {
            self.features = *v;
        }
    }
}

/// tinymind (C++)'s `QSoftmax1D<int8_t, int8_t, 1, 10>`, the softmax the
/// study runs: a 256-entry exp table (2^30 scale) indexed by the distance
/// below the row's maximum, an int64 divide, output zero point -128.
struct ExpSoftmax {
    lut: [i32; 256],
}

impl ExpSoftmax {
    /// The table as the C++ `initSoftmax` builds it for the logits' scale.
    fn new() -> Self {
        let scale = f64::from(model::OUTPUT_SCALE);
        ExpSoftmax {
            lut: core::array::from_fn(|i| {
                let e = ((i as f64 - 255.0) * scale).exp();
                (e * 1_073_741_824.0).round() as i32
            }),
        }
    }

    /// C++ `qSoftmaxLUTIndex`: the distance below the maximum, clamped.
    fn exp(&self, q: i8, max: i32) -> i64 {
        i64::from(self.lut[((i32::from(q) - max).clamp(-255, 0) + 255) as usize])
    }

    fn forward(&self, input: &[i8; CLASSES]) -> [i8; CLASSES] {
        let max = input.iter().map(|&v| i32::from(v)).max().unwrap_or(0);
        let sum: i64 = input.iter().map(|&q| self.exp(q, max)).sum();
        if sum <= 0 {
            return [-128; CLASSES];
        }
        let half = sum >> 1;
        input.map(|q| {
            let scaled = (((self.exp(q, max) << 8) + half) / sum) as i32;
            (scaled - 128).clamp(-128, 127) as i8
        })
    }
}

/// The C++ `nextRandom`: a 32-bit LCG, the top 24 bits.
fn next_random(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state >> 8
}

/// One camera frame of a digit: noise on the 0-16 counts, then the drift.
fn camera_frame(
    pixels: &[u8; PIXELS],
    gain_milli: i32,
    offset: i32,
    state: &mut u32,
) -> model::Input {
    let mut clean: model::Input = [[[0; 1]; 8]; 8];
    for (p, &pixel) in pixels.iter().enumerate() {
        let noise = (next_random(state) % (2 * NOISE as u32 + 1)) as i32 - NOISE;
        let v = (i32::from(pixel) + noise).clamp(0, 16);
        clean[p / 8][p % 8] = [reference::PIXEL_TO_INPUT[v as usize]];
    }
    drift_image(&clean, gain_milli, offset)
}

/// The three scores and whether the prediction was wrong, for one frame.
#[derive(Clone, Copy, Default)]
struct FrameRecord {
    max_prob: u8,
    margin: u8,
    temporal: u8,
    wrong: bool,
}

impl FrameRecord {
    /// Score 0 (max-softmax), 1 (margin) or 2 (temporal).
    fn score(&self, s: usize) -> u8 {
        match s {
            0 => self.max_prob,
            1 => self.margin,
            _ => self.temporal,
        }
    }
}

/// A stream of digits (a fixed shuffle), `FRAMES_PER_DIGIT` frames each.
/// drift 0: none; 1: one fixed drift (gain 0.6, offset +0.10); 2: drift
/// episodes of `EPISODE_DIGITS` digits, alternately none and one drawn from
/// the drift study's grid. Returns one record per frame; with `csv`, also
/// writes each frame's softmax, features, margin and the tracker's
/// features, for the host fitter.
#[allow(clippy::too_many_arguments)]
fn run_stream(
    digits: &[Digit],
    drift: u32,
    seed: u32,
    tracker: &mut Tracker,
    softmax: &ExpSoftmax,
    arena: &mut model::Arena,
    mut csv: Option<&mut dyn Write>,
) -> io::Result<Vec<FrameRecord>> {
    let count = digits.len();
    let mut state = seed;
    let mut episode_state = seed ^ 0x9E37_79B9;
    let (mut gain, mut offset) = (1000, 0);
    tracker.reset();
    let mut records = Vec::with_capacity(count * FRAMES_PER_DIGIT);
    for i in 0..count {
        let digit = &digits[(i * 7919) % count]; // 7919 is prime: a fixed shuffle
        if drift == 1 {
            gain = 600;
            offset = 26;
        } else if drift == 2 && i % EPISODE_DIGITS == 0 {
            let drifted = (i / EPISODE_DIGITS) % 2 == 1;
            gain = if drifted {
                DRIFT_GAINS[1 + (next_random(&mut episode_state) % 3) as usize]
            } else {
                1000
            };
            offset = if drifted {
                DRIFT_OFFSETS[(next_random(&mut episode_state) % 5) as usize]
            } else {
                0
            };
        }
        for k in 0..FRAMES_PER_DIGIT {
            let input = camera_frame(&digit.pixels, gain, offset, &mut state);
            let mut hook = PenultimateHook {
                features: [0; FEATURES],
            };
            let logits = model::forward_with_hook(&input, arena, &mut hook);
            let probabilities = softmax.forward(&logits);
            let margin = u32::from(margin_uncertainty(&logits).uncertainty);
            let Prediction {
                class,
                uncertainty: s,
            } = tracker.observe(&probabilities, Some(&hook.features), Some(margin * 257));
            let record = FrameRecord {
                max_prob: max_prob_uncertainty(&probabilities).uncertainty,
                margin: margin as u8,
                temporal: tracker.score(&s),
                wrong: class != digit.label,
            };
            records.push(record);
            if let Some(csv) = csv.as_mut() {
                write!(
                    csv,
                    "{},{},{}",
                    u8::from(i == 0 && k == 0),
                    u8::from(record.wrong),
                    margin * 257
                )?;
                for p in probabilities {
                    write!(csv, ",{p}")?;
                }
                for f in hook.features {
                    write!(csv, ",{f}")?;
                }
                writeln!(
                    csv,
                    ",{},{},{},{}",
                    s.disagreement, s.drift, s.flips, s.confidence
                )?;
            }
        }
    }
    Ok(records)
}

/// Area under the ROC curve of a score for the wrong frames, ties half.
fn auroc(records: &[FrameRecord], score: usize) -> f64 {
    let mut wrong = [0.0f64; 256];
    let mut right = [0.0f64; 256];
    let (mut wrong_total, mut right_total) = (0.0, 0.0);
    for r in records {
        let v = usize::from(r.score(score));
        if r.wrong {
            wrong[v] += 1.0;
            wrong_total += 1.0;
        } else {
            right[v] += 1.0;
            right_total += 1.0;
        }
    }
    let mut area = 0.0;
    let mut right_below = 0.0;
    for v in 0..256 {
        area += wrong[v] * (right_below + 0.5 * right[v]);
        right_below += right[v];
    }
    area / (wrong_total * right_total)
}

/// Accuracy on the frames kept when the gate abstains on the least certain
/// fraction `abstain` of them (ties broken by frame order).
fn selective_accuracy(records: &[FrameRecord], score: usize, abstain: f64) -> f64 {
    let n = records.len();
    let keep = n - (abstain * n as f64 + 0.5) as usize;
    let (mut kept, mut correct) = (0usize, 0usize);
    'values: for v in 0..256 {
        for r in records {
            if kept >= keep {
                break 'values;
            }
            if usize::from(r.score(score)) == v {
                kept += 1;
                correct += usize::from(!r.wrong);
            }
        }
    }
    correct as f64 / kept as f64
}

fn new_tracker() -> Tracker {
    QTemporalUncertainty::new(-128, model::LAYER_OUTPUT_ZERO_POINTS[FEATURE_LAYER])
}

/// `--uncertainty-train`: the training digits' frames (drift episodes,
/// seed 1), for the host fitter, into `onnx_digits_int8_uncertainty_train.csv`.
pub fn uncertainty_train(
    out_dir: &Path,
    train_set: &Path,
    stdout: &mut dyn Write,
) -> io::Result<()> {
    let train = load_rows(train_set, TRAINING_COUNT)?;
    let softmax = ExpSoftmax::new();
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let mut csv = BufWriter::new(File::create(out_dir.join(UNCERTAINTY_TRAIN_CSV))?);
    let mut tracker = new_tracker();
    let records = run_stream(
        &train,
        2,
        1,
        &mut tracker,
        &softmax,
        &mut arena,
        Some(&mut csv),
    )?;
    csv.flush()?;
    let wrong = records.iter().filter(|r| r.wrong).count();
    writeln!(
        stdout,
        "wrote {UNCERTAINTY_TRAIN_CSV}: {} frames, {wrong} wrong",
        records.len()
    )
}

/// `--uncertainty`: the test digits, scored with the fitted combiner, with
/// no drift, a fixed drift and drift episodes over five noise seeds: per
/// score the AUROC for wrong frames, the accuracy kept when abstaining on
/// the least certain 10% and 20%, and how often a threshold set on clean
/// training frames (alpha 0.1) abstains. Writes the summary and the
/// abstention curve (drift episodes, first seed) into `out_dir`.
pub fn uncertainty(
    out_dir: &Path,
    train_set: &Path,
    test_set: &Path,
    stdout: &mut dyn Write,
) -> io::Result<()> {
    let test = load(test_set)?;
    let train = load_rows(train_set, TRAINING_COUNT)?;
    let softmax = ExpSoftmax::new();
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let mut tracker = new_tracker();
    tracker.set_combiner(combiner::UNCERTAINTY_WEIGHTS, combiner::UNCERTAINTY_BIAS);

    // Thresholds for abstaining on at most a tenth of clean frames, from the
    // training digits without drift.
    let train_records = run_stream(&train, 0, 1, &mut tracker, &softmax, &mut arena, None)?;
    let mut histograms: [QScoreHistogram; 3] = [QScoreHistogram::new(); 3];
    for r in &train_records {
        for (s, h) in histograms.iter_mut().enumerate() {
            h.add(u32::from(r.score(s)));
        }
    }

    let score_names = ["max_softmax", "margin", "temporal"];
    let drift_names = ["none", "fixed", "episodes"];
    let mut summary = BufWriter::new(File::create(out_dir.join(UNCERTAINTY_CSV))?);
    let mut curve = BufWriter::new(File::create(out_dir.join(UNCERTAINTY_CURVE_CSV))?);
    writeln!(
        summary,
        "drift,score,accuracy,auroc_mean,auroc_std,selective_10_mean,selective_20_mean,\
         gate_abstain_mean,gate_accepted_accuracy_mean"
    )?;
    writeln!(curve, "abstain,max_softmax,margin,temporal")?;
    writeln!(
        stdout,
        "drift      score         accuracy  AUROC (5 seeds)    acc @10% abstain  @20%   gate abstains  accepted acc"
    )?;
    let seeds = NOISE_SEEDS as f64;
    for drift in 0..3 {
        let mut area = [[0.0f64; 3]; NOISE_SEEDS]; // per seed, per score
        let mut sel10 = [0.0f64; 3];
        let mut sel20 = [0.0f64; 3];
        let mut gate_rate = [0.0f64; 3];
        let mut gate_accuracy = [0.0f64; 3];
        let mut accuracy = 0.0;
        for (seed, seed_area) in area.iter_mut().enumerate() {
            let records = run_stream(
                &test,
                drift,
                101 + seed as u32,
                &mut tracker,
                &softmax,
                &mut arena,
                None,
            )?;
            let frames = records.len() as f64;
            let right = records.iter().filter(|r| !r.wrong).count();
            accuracy += right as f64 / frames / seeds;
            for s in 0..3 {
                seed_area[s] = auroc(&records, s);
                sel10[s] += selective_accuracy(&records, s, 0.1) / seeds;
                sel20[s] += selective_accuracy(&records, s, 0.2) / seeds;
                let threshold = histograms[s].conformal_threshold(ABSTAIN_ALPHA_Q16);
                let (mut abstained, mut accepted_right) = (0usize, 0usize);
                for r in &records {
                    if u32::from(r.score(s)) > threshold {
                        abstained += 1;
                    } else {
                        accepted_right += usize::from(!r.wrong);
                    }
                }
                gate_rate[s] += abstained as f64 / frames / seeds;
                gate_accuracy[s] +=
                    accepted_right as f64 / (records.len() - abstained) as f64 / seeds;
            }
            if drift == 2 && seed == 0 {
                for a in 0..=50 {
                    let fraction = f64::from(a) / 100.0;
                    writeln!(
                        curve,
                        "{},{},{},{}",
                        fmt_fixed(fraction, 2),
                        fmt_fixed(selective_accuracy(&records, 0, fraction), 4),
                        fmt_fixed(selective_accuracy(&records, 1, fraction), 4),
                        fmt_fixed(selective_accuracy(&records, 2, fraction), 4)
                    )?;
                }
            }
        }
        for s in 0..3 {
            let column: [f64; NOISE_SEEDS] = core::array::from_fn(|k| area[k][s]);
            let (mean, deviation) = mean_and_deviation(&column);
            let drift_name = drift_names[drift as usize];
            writeln!(
                summary,
                "{drift_name},{},{},{},{},{},{},{},{}",
                score_names[s],
                fmt_fixed(accuracy, 4),
                fmt_fixed(mean, 4),
                fmt_fixed(deviation, 4),
                fmt_fixed(sel10[s], 4),
                fmt_fixed(sel20[s], 4),
                fmt_fixed(gate_rate[s], 4),
                fmt_fixed(gate_accuracy[s], 4)
            )?;
            writeln!(
                stdout,
                "{drift_name:<10} {:<12}  {}    {} +- {}    {}           {}  {}         {}",
                score_names[s],
                fmt_fixed(accuracy, 4),
                fmt_fixed(mean, 4),
                fmt_fixed(deviation, 4),
                fmt_fixed(sel10[s], 4),
                fmt_fixed(sel20[s], 4),
                fmt_fixed(gate_rate[s], 4),
                fmt_fixed(gate_accuracy[s], 4)
            )?;
        }
    }
    summary.flush()?;
    curve.flush()?;
    writeln!(
        stdout,
        "wrote {UNCERTAINTY_CSV} and {UNCERTAINTY_CURVE_CSV}"
    )
}
