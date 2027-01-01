//! The tflite_ecg_int8 example's program, shared by
//! `examples/tflite_ecg_int8.rs` (which parses the command line) and
//! `tests/tflite_ecg_golden.rs` (which runs it in-process against the C++
//! goldens). Port of tinymind (C++)
//! `examples/tflite_ecg_int8/tflite_ecg_int8.cpp`, without its host timing
//! mode; see `examples/tflite_ecg_int8.rs`.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_fixed;

#[path = "tflite_ecg_model.rs"]
mod model;
#[path = "tflite_ecg_reference.rs"]
pub mod reference;

use reference::{BEATS, CLASSES, INPUTS, SAMPLES, SPACINGS};

const RESULTS_CSV: &str = "tflite_ecg_int8.csv";
const SUMMARY_CSV: &str = "tflite_ecg_int8_summary.csv";
const SIGNALS_CSV: &str = "tflite_ecg_int8_signals.csv";
const TEST_SET_CSV: &str = "tflite_ecg_int8_test_set.csv";
const CLASS_NAMES: [&str; CLASSES] = ["N", "S", "V"];

// Two values per sample, then the timing.
const _: () = assert!(INPUTS == 2 * SAMPLES + SPACINGS);

fn bad(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// The heartbeats of `data/ecg_beats.bin`, one int8 per byte.
fn load(path: &Path) -> io::Result<Vec<u8>> {
    let beats = fs::read(path)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot read {}: {e}", path.display())))?;
    if beats.len() != BEATS * INPUTS {
        return Err(bad(format!(
            "{}: {} bytes, expected {}",
            path.display(),
            beats.len(),
            BEATS * INPUTS
        )));
    }
    Ok(beats)
}

/// The model's outputs for one heartbeat.
fn classify(beat: &[u8], arena: &mut model::Arena) -> model::Output {
    let input: model::Input = [core::array::from_fn(|i| [beat[i] as i8])];
    model::forward(&input, arena)
}

/// The first index of the largest output, as the C++ `argmax`.
fn argmax(outputs: &model::Output) -> usize {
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

/// Print the int8 outputs for every heartbeat in `beats` (the C++ `--golden`
/// mode).
pub fn golden(beats: &Path, stdout: &mut dyn Write) -> io::Result<()> {
    let beats = load(beats)?;
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    writeln!(
        stdout,
        "# tflite_ecg_int8 golden output: int8 outputs for N, S and V"
    )?;
    for beat in beats.chunks_exact(INPUTS) {
        let [n, s, v] = classify(beat, &mut arena);
        writeln!(stdout, "{n} {s} {v}")?;
    }
    Ok(())
}

/// `part` of `whole` in percent, in the C++'s operation order.
fn percent(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        100.0 * part as f64 / whole as f64
    }
}

/// Run the model on every record of `records`, a file tinymind (C++)'s
/// `train.py` writes (`test_set.bin`): a heartbeat's int8 input, its class,
/// and TFLite Micro's outputs. Prints how many heartbeats of each class it
/// finds and how many of those it names are right, writes the confusion matrix
/// into `out_dir`, and returns how many outputs differ from TFLite Micro's.
pub fn test_set(records: &Path, out_dir: &Path, stdout: &mut dyn Write) -> io::Result<usize> {
    let file = File::open(records)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot read {}: {e}", records.display())))?;
    let mut file = BufReader::new(file);
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let (mut beats, mut wrong) = (0usize, 0usize);
    let mut confusion = [[0usize; CLASSES]; CLASSES];
    let mut record = [0u8; INPUTS + 1 + CLASSES];
    loop {
        match file.read_exact(&mut record) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let (beat, rest) = record.split_at(INPUTS);
        let label = usize::from(rest[0]);
        if label >= CLASSES {
            return Err(bad(format!(
                "{}: beat {beats} has class {label}",
                records.display()
            )));
        }
        let tflm: [i8; CLASSES] = core::array::from_fn(|c| rest[1 + c] as i8);
        let outputs = classify(beat, &mut arena);
        wrong += differing(&outputs, &tflm);
        confusion[label][argmax(&outputs)] += 1;
        beats += 1;
    }
    if beats == 0 {
        return Err(bad(format!("{} holds no beats", records.display())));
    }

    let mut csv = BufWriter::new(File::create(out_dir.join(TEST_SET_CSV))?);
    writeln!(stdout, "test beats:                     {beats}")?;
    writeln!(
        stdout,
        "outputs differing from TFLM:    {wrong} of {}",
        CLASSES * beats
    )?;
    writeln!(csv, "true_class,as_N,as_S,as_V")?;
    for (c, (name, row)) in CLASS_NAMES.iter().zip(&confusion).enumerate() {
        let of_class: usize = row.iter().sum();
        let named: usize = confusion.iter().map(|r| r[c]).sum();
        writeln!(
            stdout,
            "{name}: {of_class:>6} beats, {:>5}% found; {:>5}% of those named {name} are right",
            fmt_fixed(percent(row[c], of_class), 1),
            fmt_fixed(percent(row[c], named), 1)
        )?;
        writeln!(csv, "{name},{},{},{}", row[0], row[1], row[2])?;
    }
    csv.flush()?;
    writeln!(stdout, "wrote {TEST_SET_CSV}")?;
    Ok(wrong)
}

/// The samples of every heartbeat, for the plot: the heartbeat, and how much
/// it differs from the person's usual one.
fn write_signals(out_dir: &Path, beats: &[u8]) -> io::Result<()> {
    let mut csv = BufWriter::new(File::create(out_dir.join(SIGNALS_CSV))?);
    writeln!(csv, "beat,sample,signal_q,less_usual_q")?;
    let value = |q: u8| i32::from(q as i8) - i32::from(model::INPUT_ZERO_POINT);
    for (b, beat) in beats.chunks_exact(INPUTS).enumerate() {
        for (n, pair) in beat[..2 * SAMPLES].chunks_exact(2).enumerate() {
            writeln!(csv, "{b},{n},{},{}", value(pair[1]), value(pair[0]))?;
        }
    }
    csv.flush()
}

/// Run the model on the heartbeats in `beats`; write the three CSV files into
/// `out_dir` and the summary to `stdout`. Returns how many outputs differ from
/// TensorFlow Lite for Microcontrollers' (the C++ example exits with 1 unless
/// that is 0).
pub fn run(out_dir: &Path, beats: &Path, stdout: &mut dyn Write) -> io::Result<usize> {
    let beats = load(beats)?;
    write_signals(out_dir, &beats)?;
    let mut results = BufWriter::new(File::create(out_dir.join(RESULTS_CSV))?);
    writeln!(
        results,
        "beat,recording,true_class,named_class,N_per256,S_per256,V_per256"
    )?;
    let mut wrong = 0usize;
    let (mut correct, mut of_class) = ([0usize; CLASSES], [0usize; CLASSES]);
    for (b, beat) in beats.chunks_exact(INPUTS).enumerate() {
        // Garbage in the arena: a beat must not depend on the one before.
        let mut arena: model::Arena = [0x5A; model::ARENA_BYTES];
        let outputs = classify(beat, &mut arena);
        wrong += differing(&outputs, &reference::TFLM[b * CLASSES..(b + 1) * CLASSES]);
        let label = usize::from(reference::LABEL[b]);
        let named = argmax(&outputs);
        of_class[label] += 1;
        correct[label] += usize::from(named == label);
        write!(
            results,
            "{b},{},{},{}",
            reference::RECORD[b],
            CLASS_NAMES[label],
            CLASS_NAMES[named]
        )?;
        for q in outputs {
            // The softmax output grid is 1/256 with zero point -128.
            write!(
                results,
                ",{}",
                i32::from(q) - i32::from(model::OUTPUT_ZERO_POINT)
            )?;
        }
        writeln!(results)?;
    }
    results.flush()?;

    let (arena, weights) = (model::ARENA_BYTES, model::WEIGHT_BYTES);
    writeln!(stdout, "beats:                     {BEATS}")?;
    writeln!(
        stdout,
        "differing from TFLM:       {wrong} of {} outputs",
        BEATS * CLASSES
    )?;
    for (c, name) in CLASS_NAMES.iter().enumerate() {
        writeln!(
            stdout,
            "class {name} named correctly:   {} of {}",
            correct[c], of_class[c]
        )?;
    }
    writeln!(
        stdout,
        "memory:                    {INPUTS} B input + {arena} B arena"
    )?;
    writeln!(stdout, "weights:                   {weights} B")?;

    let mut summary = BufWriter::new(File::create(out_dir.join(SUMMARY_CSV))?);
    writeln!(summary, "metric,value")?;
    writeln!(summary, "beats,{BEATS}")?;
    writeln!(summary, "differing,{wrong}")?;
    writeln!(summary, "input_bytes,{INPUTS}")?;
    writeln!(summary, "arena_bytes,{arena}")?;
    writeln!(summary, "weight_bytes,{weights}")?;
    summary.flush()?;
    writeln!(
        stdout,
        "wrote {RESULTS_CSV}, {SUMMARY_CSV} and {SIGNALS_CSV}"
    )?;
    Ok(wrong)
}
