//! The tflite_eegnet_int8 example's program, shared by
//! `examples/tflite_eegnet_int8.rs` (which parses the command line) and
//! `tests/tflite_eegnet_golden.rs` (which runs it in-process against the C++
//! goldens). Port of tinymind (C++)
//! `examples/tflite_eegnet_int8/tflite_eegnet_int8.cpp`, without its host
//! timing mode; see `examples/tflite_eegnet_int8.rs`.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_fixed;

#[path = "tflite_eegnet_published_model.rs"]
mod published_model;
#[path = "tflite_eegnet_reference.rs"]
pub mod reference;
#[path = "tflite_eegnet_swapped_model.rs"]
mod swapped_model;

use reference::{CLASSES, ELECTRODES, SAMPLES, TRIALS};

const RESULTS_CSV: &str = "tflite_eegnet_int8.csv";
const SUMMARY_CSV: &str = "tflite_eegnet_int8_summary.csv";
const TEST_SET_CSV: &str = "tflite_eegnet_int8_test_set.csv";
const CLASS_NAMES: [&str; CLASSES] = ["left fist", "right fist", "rest", "feet"];

/// Int8 values in one trial: `SAMPLES` samples of `ELECTRODES` electrodes.
pub const INPUT_SIZE: usize = SAMPLES * ELECTRODES;

fn bad(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// The trials of `data/eeg_trials.bin`, one int8 per byte.
fn load(path: &Path) -> io::Result<Vec<u8>> {
    let trials = fs::read(path)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot read {}: {e}", path.display())))?;
    if trials.len() != TRIALS * INPUT_SIZE {
        return Err(bad(format!(
            "{}: {} bytes, expected {}",
            path.display(),
            trials.len(),
            TRIALS * INPUT_SIZE
        )));
    }
    Ok(trials)
}

/// Both models and their arenas.
struct Models {
    published_arena: published_model::Arena,
    swapped_arena: swapped_model::Arena,
}

impl Models {
    fn new() -> Self {
        Self {
            published_arena: [0; published_model::ARENA_BYTES],
            swapped_arena: [0; swapped_model::ARENA_BYTES],
        }
    }

    /// Both models' outputs for one trial. They take the same values:
    /// `[time][electrode][1]` for one and `[time][1][electrode]` for the other.
    fn run(&mut self, trial: &[u8]) -> ([i8; CLASSES], [i8; CLASSES]) {
        let value = |t: usize, e: usize| trial[t * ELECTRODES + e] as i8;
        let input: published_model::Input =
            core::array::from_fn(|t| core::array::from_fn(|e| [value(t, e)]));
        let published = published_model::forward(&input, &mut self.published_arena);
        let input: swapped_model::Input =
            core::array::from_fn(|t| [core::array::from_fn(|e| value(t, e))]);
        let swapped = swapped_model::forward(&input, &mut self.swapped_arena);
        (published, swapped)
    }
}

/// The first index of the largest output, as the C++ `argmax`.
fn argmax(outputs: &[i8; CLASSES]) -> usize {
    let mut best = 0;
    for c in 1..CLASSES {
        if outputs[c] > outputs[best] {
            best = c;
        }
    }
    best
}

fn differing(a: &[i8], b: &[i8]) -> usize {
    a.iter().zip(b).filter(|(a, b)| a != b).count()
}

/// Print both models' int8 outputs for every trial in `trials` (the C++
/// `--golden` mode).
pub fn golden(trials: &Path, stdout: &mut dyn Write) -> io::Result<()> {
    let trials = load(trials)?;
    let mut models = Models::new();
    writeln!(
        stdout,
        "# tflite_eegnet_int8 golden output: int8 outputs of the published order, then of the swapped one"
    )?;
    for trial in trials.chunks_exact(INPUT_SIZE) {
        let (p, s) = models.run(trial);
        writeln!(
            stdout,
            "{} {} {} {}  {} {} {} {}",
            p[0], p[1], p[2], p[3], s[0], s[1], s[2], s[3]
        )?;
    }
    Ok(())
}

/// Run both models on every record of `records`, a file tinymind (C++)'s
/// `train.py` writes (`test_set.bin`): a trial's int8 input, its class, and
/// TFLite Micro's outputs for the published order and for the swapped one.
/// Writes the swapped model's confusion matrix into `out_dir` and returns how
/// many outputs differ from TFLite Micro's.
pub fn test_set(records: &Path, out_dir: &Path, stdout: &mut dyn Write) -> io::Result<usize> {
    let file = File::open(records)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot read {}: {e}", records.display())))?;
    let mut file = BufReader::new(file);
    let mut models = Models::new();
    let (mut trials, mut wrong, mut published_correct) = (0usize, 0usize, 0usize);
    let mut confusion = [[0usize; CLASSES]; CLASSES];
    let mut record = vec![0u8; INPUT_SIZE + 1 + 2 * CLASSES];
    loop {
        match file.read_exact(&mut record) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let (trial, rest) = record.split_at(INPUT_SIZE);
        let label = usize::from(rest[0]);
        if label >= CLASSES {
            return Err(bad(format!(
                "{}: trial {trials} has class {label}",
                records.display()
            )));
        }
        let tflm: Vec<i8> = rest[1..].iter().map(|&b| b as i8).collect();
        let (published, swapped) = models.run(trial);
        wrong += differing(&published, &tflm[..CLASSES]) + differing(&swapped, &tflm[CLASSES..]);
        published_correct += usize::from(argmax(&published) == label);
        confusion[label][argmax(&swapped)] += 1;
        trials += 1;
    }
    if trials == 0 {
        return Err(bad(format!("{} holds no trials", records.display())));
    }

    let mut csv = BufWriter::new(File::create(out_dir.join(TEST_SET_CSV))?);
    writeln!(csv, "true_class,left_fist,right_fist,rest,feet")?;
    for (name, row) in CLASS_NAMES.iter().zip(&confusion) {
        writeln!(csv, "{name},{},{},{},{}", row[0], row[1], row[2], row[3])?;
    }
    csv.flush()?;

    let correct: usize = (0..CLASSES).map(|c| confusion[c][c]).sum();
    // The C++'s operation order: the factor first, then the product.
    let percent = 100.0 / trials as f64;
    writeln!(stdout, "test trials:                    {trials}")?;
    writeln!(
        stdout,
        "outputs differing from TFLM:    {wrong} of {}",
        2 * CLASSES * trials
    )?;
    writeln!(
        stdout,
        "accuracy, published order:      {}%",
        fmt_fixed(percent * published_correct as f64, 2)
    )?;
    writeln!(
        stdout,
        "accuracy, electrodes first:     {}%",
        fmt_fixed(percent * correct as f64, 2)
    )?;
    writeln!(stdout, "wrote {TEST_SET_CSV}")?;
    Ok(wrong)
}

/// Run both models on the trials in `trials`; write the two CSV files into
/// `out_dir` and the summary to `stdout`. Returns how many outputs differ from
/// TensorFlow Lite for Microcontrollers' (the C++ example exits with 1 unless
/// that is 0).
pub fn run(out_dir: &Path, trials: &Path, stdout: &mut dyn Write) -> io::Result<usize> {
    let trials = load(trials)?;
    let mut models = Models::new();
    let mut results = BufWriter::new(File::create(out_dir.join(RESULTS_CSV))?);
    writeln!(
        results,
        "trial,subject,true_class,published_class,swapped_class,left_per256,right_per256,rest_per256,feet_per256"
    )?;
    let (mut published_differing, mut swapped_differing) = (0usize, 0usize);
    let (mut same_class, mut correct) = (0usize, 0usize);
    for (t, trial) in trials.chunks_exact(INPUT_SIZE).enumerate() {
        // Garbage in the arenas: a trial must not depend on the one before.
        models.published_arena.fill(0x5A);
        models.swapped_arena.fill(0x5A);
        let (published, swapped) = models.run(trial);
        let tflm = t * CLASSES..(t + 1) * CLASSES;
        published_differing += differing(&published, &reference::TFLM_PUBLISHED[tflm.clone()]);
        swapped_differing += differing(&swapped, &reference::TFLM_SWAPPED[tflm]);
        let label = usize::from(reference::LABEL[t]);
        same_class += usize::from(argmax(&published) == argmax(&swapped));
        correct += usize::from(argmax(&swapped) == label);
        write!(
            results,
            "{t},{},{},{},{}",
            reference::SUBJECT[t],
            CLASS_NAMES[label],
            CLASS_NAMES[argmax(&published)],
            CLASS_NAMES[argmax(&swapped)]
        )?;
        for q in swapped {
            // The softmax output grid is 1/256 with zero point -128.
            write!(
                results,
                ",{}",
                i32::from(q) - i32::from(swapped_model::OUTPUT_ZERO_POINT)
            )?;
        }
        writeln!(results)?;
    }
    results.flush()?;

    let outputs = TRIALS * CLASSES;
    let (published_arena, swapped_arena) =
        (published_model::ARENA_BYTES, swapped_model::ARENA_BYTES);
    let (published_weights, swapped_weights) =
        (published_model::WEIGHT_BYTES, swapped_model::WEIGHT_BYTES);
    writeln!(stdout, "trials:                                  {TRIALS}")?;
    writeln!(
        stdout,
        "published order, differing from TFLM:    {published_differing} of {outputs} outputs"
    )?;
    writeln!(
        stdout,
        "electrodes first, differing from TFLM:   {swapped_differing} of {outputs} outputs"
    )?;
    writeln!(
        stdout,
        "both orders name the same class:         {same_class} of {TRIALS}"
    )?;
    writeln!(
        stdout,
        "electrodes first, correct class:         {correct} of {TRIALS} (see --test-set for the accuracy)"
    )?;
    writeln!(
        stdout,
        "memory, published order:                 {INPUT_SIZE} B input + {published_arena} B arena"
    )?;
    writeln!(
        stdout,
        "memory, electrodes first:                {INPUT_SIZE} B input + {swapped_arena} B arena"
    )?;
    writeln!(
        stdout,
        "weights:                                 {published_weights} B and {swapped_weights} B"
    )?;

    let mut summary = BufWriter::new(File::create(out_dir.join(SUMMARY_CSV))?);
    writeln!(summary, "metric,value")?;
    writeln!(summary, "trials,{TRIALS}")?;
    writeln!(summary, "published_differing,{published_differing}")?;
    writeln!(summary, "swapped_differing,{swapped_differing}")?;
    writeln!(summary, "same_class,{same_class}")?;
    writeln!(summary, "swapped_correct,{correct}")?;
    writeln!(summary, "input_bytes,{INPUT_SIZE}")?;
    writeln!(summary, "published_arena_bytes,{published_arena}")?;
    writeln!(summary, "swapped_arena_bytes,{swapped_arena}")?;
    writeln!(summary, "published_weight_bytes,{published_weights}")?;
    writeln!(summary, "swapped_weight_bytes,{swapped_weights}")?;
    summary.flush()?;
    writeln!(stdout, "wrote {RESULTS_CSV} and {SUMMARY_CSV}")?;
    Ok(published_differing + swapped_differing)
}
