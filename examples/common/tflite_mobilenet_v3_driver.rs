//! The tflite_mobilenet_v3_int8 example's program, shared by
//! `examples/tflite_mobilenet_v3_int8.rs` (which parses the command line) and
//! `tests/tflite_mobilenet_v3_golden.rs` (which runs it in-process against the
//! C++ goldens). Port of tinymind (C++)
//! `examples/tflite_mobilenet_v3_int8/tflite_mobilenet_v3_int8.cpp`; see
//! `examples/tflite_mobilenet_v3_int8.rs`.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_fixed;

#[path = "tflite_mobilenet_v3_model.rs"]
mod model;
#[path = "tflite_mobilenet_v3_reference.rs"]
mod reference;

const RESULTS_CSV: &str = "tflite_mobilenet_v3_int8.csv";
const GATES_CSV: &str = "tflite_mobilenet_v3_int8_gates.csv";
const SUMMARY_CSV: &str = "tflite_mobilenet_v3_int8_summary.csv";

const PIXELS: usize = 64;
const CLASSES: usize = 10;
const GATES: usize = reference::GATE_LAYERS.len();

/// One test digit: its pixels (0..16) and label.
struct Digit {
    pixels: [u8; PIXELS],
    label: usize,
}

/// `optdigits.tes`: 64 pixel values and the label per line.
fn load(path: &Path) -> io::Result<Vec<Digit>> {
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
        if pixels.iter().any(|&p| p > 16) || *label > 9 {
            return Err(bad(format!("{}: bad value in row {n}", path.display())));
        }
        digits.push(Digit {
            pixels,
            label: usize::from(*label),
        });
    }
    if digits.len() < reference::TEST_COUNT {
        return Err(bad(format!(
            "{}: {} rows, expected {}",
            path.display(),
            digits.len(),
            reference::TEST_COUNT
        )));
    }
    digits.truncate(reference::TEST_COUNT);
    Ok(digits)
}

/// The first index of the largest output, as the C++ `argmax`.
fn argmax(outputs: &[i8]) -> usize {
    let mut best = 0;
    for c in 1..outputs.len() {
        if outputs[c] > outputs[best] {
            best = c;
        }
    }
    best
}

/// `forward_with_hook`'s hook (C++ `GateHook`): after each gate layer, add
/// its output, dequantized, to the current digit's sums.
struct GateHook {
    label: usize,
    /// Sum of each gate's value (in [0, 1]) per actual digit and channel.
    sums: [[Vec<f64>; 10]; GATES],
}

impl model::Hook for GateHook {
    fn after(&mut self, layer: usize, output: &[i8]) {
        for (g, &gate_layer) in reference::GATE_LAYERS.iter().enumerate() {
            if layer != gate_layer {
                continue;
            }
            let scale = f64::from(model::LAYER_OUTPUT_SCALES[layer]);
            let zp = model::LAYER_OUTPUT_ZERO_POINTS[layer];
            for (sum, &q) in self.sums[g][self.label].iter_mut().zip(output) {
                *sum += scale * f64::from(i32::from(q) - zp);
            }
        }
    }
}

/// A test digit on the model's input grid. One input channel, so the
/// row-major 8x8 image is already NHWC.
fn image(digit: &Digit) -> model::Input {
    core::array::from_fn(|r| {
        core::array::from_fn(|c| [reference::PIXEL_TO_INPUT[usize::from(digit.pixels[r * 8 + c])]])
    })
}

/// Run the generated model on every test digit in `test_set`; write the three
/// CSV files into `out_dir` and the summary to `stdout`. Returns how many
/// outputs differ from TensorFlow Lite for Microcontrollers' (the C++ example
/// exits with 1 unless that is 0).
pub fn run(out_dir: &Path, test_set: &Path, stdout: &mut dyn Write) -> io::Result<usize> {
    let digits = load(test_set)?;
    let mut arena: model::Arena = [0; model::ARENA_BYTES];

    let mut results = BufWriter::new(File::create(out_dir.join(RESULTS_CSV))?);
    writeln!(
        results,
        "index,label,tinymind,tflm,keras,matches_tflm,confidence"
    )?;

    let (mut correct, mut correct_tflm, mut correct_keras) = (0usize, 0usize, 0usize);
    let (mut same_as_tflm, mut outputs_differing, mut same_class_as_keras) =
        (0usize, 0usize, 0usize);
    let mut hook = GateHook {
        label: 0,
        sums: core::array::from_fn(|g| {
            core::array::from_fn(|_| vec![0.0; reference::GATE_CHANNELS[g]])
        }),
    };
    let mut digit_count = [0usize; 10];
    for (n, digit) in digits.iter().enumerate() {
        let label = digit.label;
        hook.label = label;
        digit_count[label] += 1;
        let outputs = model::forward_with_hook(&image(digit), &mut arena, &mut hook);
        let tflm = &reference::TFLM_OUTPUT[n * CLASSES..(n + 1) * CLASSES];
        let differing = outputs.iter().zip(tflm).filter(|(a, b)| a != b).count();
        outputs_differing += differing;
        same_as_tflm += usize::from(differing == 0);
        let predicted = argmax(&outputs);
        let predicted_tflm = argmax(tflm);
        let keras = usize::from(reference::KERAS_PREDICTION[n]);
        correct += usize::from(predicted == label);
        correct_tflm += usize::from(predicted_tflm == label);
        correct_keras += usize::from(keras == label);
        same_class_as_keras += usize::from(predicted == keras);
        // The softmax output grid is 1/256 with zero point -128.
        let confidence = i32::from(outputs[predicted]) - i32::from(model::OUTPUT_ZERO_POINT);
        writeln!(
            results,
            "{n},{label},{predicted},{predicted_tflm},{keras},{},{confidence}",
            usize::from(differing == 0)
        )?;
    }
    results.flush()?;

    let mut gates = BufWriter::new(File::create(out_dir.join(GATES_CSV))?);
    writeln!(gates, "gate,layer,digit,channel,mean")?;
    for (g, digit_sums) in hook.sums.iter().enumerate() {
        for (d, sums) in digit_sums.iter().enumerate() {
            for (c, &sum) in sums.iter().enumerate() {
                let mean = if digit_count[d] == 0 {
                    0.0
                } else {
                    sum / digit_count[d] as f64
                };
                writeln!(
                    gates,
                    "{g},{},{d},{c},{}",
                    reference::GATE_LAYERS[g],
                    fmt_fixed(mean, 5)
                )?;
            }
        }
    }
    gates.flush()?;

    let count = reference::TEST_COUNT;
    let total = count as f64;
    let accuracy = |k: usize| fmt_fixed(k as f64 / total, 4);
    let mut summary = BufWriter::new(File::create(out_dir.join(SUMMARY_CSV))?);
    writeln!(summary, "metric,value")?;
    writeln!(summary, "layers,{}", model::LAYER_NAMES.len())?;
    writeln!(summary, "arena_bytes,{}", model::ARENA_BYTES)?;
    writeln!(summary, "unshared_bytes,{}", model::UNSHARED_BYTES)?;
    writeln!(summary, "busiest_layer_bytes,{}", model::PEAK_LIVE_BYTES)?;
    writeln!(summary, "weight_bytes,{}", model::WEIGHT_BYTES)?;
    writeln!(summary, "accuracy,{}", accuracy(correct))?;
    writeln!(summary, "accuracy_tflm,{}", accuracy(correct_tflm))?;
    writeln!(summary, "accuracy_keras,{}", accuracy(correct_keras))?;
    writeln!(summary, "digits_matching_tflm,{same_as_tflm}")?;
    writeln!(summary, "outputs_differing_from_tflm,{outputs_differing}")?;
    writeln!(summary, "same_class_as_keras,{same_class_as_keras}")?;
    summary.flush()?;

    writeln!(stdout, "test digits:                    {count}")?;
    writeln!(
        stdout,
        "tinymind int8 accuracy:         {}",
        accuracy(correct)
    )?;
    writeln!(
        stdout,
        "TFLM int8 accuracy:             {}",
        accuracy(correct_tflm)
    )?;
    writeln!(
        stdout,
        "float (Keras) accuracy:         {}",
        accuracy(correct_keras)
    )?;
    writeln!(
        stdout,
        "same 10 outputs as TFLM:        {same_as_tflm} of {count} digits ({outputs_differing} of {} outputs differ)",
        count * CLASSES
    )?;
    writeln!(
        stdout,
        "same class as Keras:            {same_class_as_keras} of {count}"
    )?;
    writeln!(
        stdout,
        "layers:                         {}",
        model::LAYER_NAMES.len()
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
        "weights:                        {} bytes",
        model::WEIGHT_BYTES
    )?;
    writeln!(stdout, "wrote {RESULTS_CSV}, {GATES_CSV} and {SUMMARY_CSV}")?;
    Ok(outputs_differing)
}
