//! The tflite_autoencoder_digits_int8 example's program, shared by
//! `examples/tflite_autoencoder_digits_int8.rs` (which parses the command
//! line) and `tests/tflite_autoencoder_digits_golden.rs` (which runs it
//! in-process against the C++ goldens). Port of tinymind (C++)
//! `examples/tflite_autoencoder_digits_int8/tflite_autoencoder_digits_int8.cpp`
//! without its host timing mode (`--bench`); see
//! `examples/tflite_autoencoder_digits_int8.rs`.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::int8::calibration::{build_diag_gaussian_anomaly, build_gaussian_anomaly};
use tinymind::int8::uncertainty::{QAbstentionGate, QScoreHistogram};
use tinymind::int8::{QDiagGaussianAnomaly, QGaussianAnomaly};

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_fixed;

#[path = "tflite_autoencoder_digits_model.rs"]
mod model;
#[path = "tflite_autoencoder_digits_reference.rs"]
mod reference;

const SUMMARY_CSV: &str = "tflite_autoencoder_digits_int8.csv";
const SCORES_CSV: &str = "tflite_autoencoder_digits_int8_scores.csv";
const IMAGES_CSV: &str = "tflite_autoencoder_digits_int8_images.csv";
const STREAM_CSV: &str = "tflite_autoencoder_digits_int8_stream.csv";

const SIDE: usize = 8;
const PIXELS: usize = SIDE * SIDE;
/// Entries in the full Gaussian's whitening triangle.
const WHITENING: usize = PIXELS * (PIXELS + 1) / 2;
const SETS: usize = 5;
/// Digits 0 to 4.
const NORMAL_CLASSES: u8 = 5;
/// Every fifth normal training digit sets the threshold.
const HOLD_OUT: usize = 5;
/// The largest move of a pixel, of 16.
const NOISE: i32 = 6;
/// At most 5% false alarms.
const ALPHA_Q16: u32 = 3277;
/// 1,024 histogram bins of 1/16 output step.
const SCORE_SHIFT: u32 = 4;
/// Images per set in the images CSV.
const SHOWN: usize = 5;
const SET_NAME: [&str; SETS] = [
    "normal digit",
    "unseen digit",
    "lost columns",
    "inverted patch",
    "pixel noise",
];
const DETECTOR_NAME: [&str; 3] = ["autoencoder", "full Gaussian", "diagonal Gaussian"];

/// Pixel values 0..16.
type Image = [u8; PIXELS];

/// The example's train.py's `Lcg`: the same damage from the same seed.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % n
    }
}

/// A digits file (64 pixel values and the label per line), split into the
/// normal images and the others.
fn load(path: &Path) -> io::Result<(Vec<Image>, Vec<Image>)> {
    let bad = |what: String| {
        let what = format!("{}: {what}", path.display());
        io::Error::new(io::ErrorKind::InvalidData, what)
    };
    let text = fs::read_to_string(path)
        .map_err(|e| io::Error::new(e.kind(), format!("cannot open {}", path.display())))?;
    let (mut normal, mut other) = (Vec::new(), Vec::new());
    for (n, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let values: Vec<u8> = line
            .split(',')
            .map(|v| v.trim().parse::<u8>())
            .collect::<Result<_, _>>()
            .map_err(|_| bad(format!("bad value in row {n}")))?;
        let (label, pixels) = values
            .split_last()
            .ok_or_else(|| bad(format!("empty row {n}")))?;
        let image: Image = pixels
            .try_into()
            .map_err(|_| bad(format!("row {n} has {} values", values.len())))?;
        if image.iter().any(|&v| v > 16) {
            return Err(bad(format!("pixel above 16 in row {n}")));
        }
        if *label < NORMAL_CLASSES {
            normal.push(image);
        } else {
            other.push(image);
        }
    }
    if normal.is_empty() || other.is_empty() {
        return Err(bad("not enough digits".into()));
    }
    Ok((normal, other))
}

/// train.py's three kinds of damage: two neighbouring columns reading 0, a
/// 3 x 3 patch inverted, and noise on every pixel.
fn damage(kind: usize, rng: &mut Lcg, image: &mut Image) {
    match kind {
        0 => {
            let c = 1 + rng.next(5) as usize;
            for row in image.chunks_exact_mut(SIDE) {
                row[c] = 0;
                row[c + 1] = 0;
            }
        }
        1 => {
            let top = rng.next(6) as usize;
            let left = rng.next(6) as usize;
            for row in image.chunks_exact_mut(SIDE).skip(top).take(3) {
                for v in &mut row[left..left + 3] {
                    *v = 16 - *v;
                }
            }
        }
        _ => {
            for v in image.iter_mut() {
                let moved = i32::from(*v) + rng.next(2 * NOISE as u32 + 1) as i32 - NOISE;
                *v = moved.clamp(0, 16) as u8;
            }
        }
    }
}

/// The five test sets: the normal digits, the unseen ones, and the normal
/// digits with each kind of damage.
fn test_sets(path: &Path) -> io::Result<[Vec<Image>; SETS]> {
    let (normal, unseen) = load(path)?;
    let damaged = |kind: usize| {
        let mut rng = Lcg(reference::DEFECT_SEED[kind]);
        let mut images = normal.clone();
        for image in &mut images {
            damage(kind, &mut rng, image);
        }
        images
    };
    let (columns, patch, noise) = (damaged(0), damaged(1), damaged(2));
    Ok([normal, unseen, columns, patch, noise])
}

/// The model's input for an image: each pixel through the input grid.
fn quantize(image: &Image) -> model::Input {
    image.map(|v| reference::PIXEL_TO_INPUT[usize::from(v)])
}

fn fnv1a(data: &[i8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in data {
        h = (h ^ u32::from(b as u8)).wrapping_mul(16_777_619);
    }
    h
}

/// The model's copy of an image and its reconstruction error, in 1/256 of an
/// output step.
fn copy(image: &Image, arena: &mut model::Arena) -> (model::Output, u16) {
    let x = quantize(image);
    let y = model::forward(&x, arena);
    let error = model::model_reconstruction_error(&x, &y);
    (y, error)
}

/// The baselines: one Gaussian each over the model's int8 input.
struct Baselines {
    whitening: [[i16; WHITENING]; 1],
    offset: [[i32; PIXELS]; 1],
    shift: [u8; 1],
    full_bias: [i32; 1],
    means: [[i8; PIXELS]; 1],
    precision: [[u32; PIXELS]; 1],
    diagonal_bias: [i32; 1],
}

impl Baselines {
    /// Fitted to `images`; `None` when the covariance is not positive
    /// definite.
    fn fit(images: &[Image]) -> Option<Box<Self>> {
        // Of a variance of pixels in 0..1, as in train.py.
        let regularization = 0.0025;
        let n = images.len() as f64;
        let mut mu = [[0.0f64; PIXELS]; 1];
        let mut sigma = Box::new([[[0.0f64; PIXELS]; PIXELS]; 1]);
        for image in images {
            for (m, &v) in mu[0].iter_mut().zip(image) {
                *m += f64::from(v) / 16.0 / n;
            }
        }
        for image in images {
            for i in 0..PIXELS {
                for j in 0..PIXELS {
                    sigma[0][i][j] += (f64::from(image[i]) / 16.0 - mu[0][i])
                        * (f64::from(image[j]) / 16.0 - mu[0][j])
                        / n;
                }
            }
        }
        let variance = [core::array::from_fn(|i| sigma[0][i][i] + regularization)];
        let lsb2 = f64::from(model::INPUT_SCALE) * f64::from(model::INPUT_SCALE);
        let zero_point = i32::from(model::INPUT_ZERO_POINT);
        let (means, precision, diagonal_bias) = build_diag_gaussian_anomaly(
            &mu,
            &variance,
            &[1.0],
            model::INPUT_SCALE,
            zero_point,
            0.25,
        )?;
        let (whitening, offset, shift, full_bias) = build_gaussian_anomaly(
            &mu,
            &sigma,
            &[1.0],
            model::INPUT_SCALE,
            zero_point,
            regularization / lsb2,
        )?;
        Some(Box::new(Baselines {
            whitening,
            offset,
            shift,
            full_bias,
            means,
            precision,
            diagonal_bias,
        }))
    }

    fn full(&self) -> QGaussianAnomaly<'_, PIXELS, 1, WHITENING> {
        QGaussianAnomaly {
            whitening: &self.whitening,
            offset: &self.offset,
            shift: &self.shift,
            bias: &self.full_bias,
        }
    }

    fn diagonal(&self) -> QDiagGaussianAnomaly<'_, PIXELS, 1> {
        QDiagGaussianAnomaly {
            means: &self.means,
            precision: &self.precision,
            bias: &self.diagonal_bias,
        }
    }

    /// The score of detector `d` (an index into `DETECTOR_NAME`).
    fn score(&self, d: usize, image: &Image, arena: &mut model::Arena) -> i64 {
        match d {
            0 => i64::from(copy(image, arena).1),
            1 => i64::from(self.full().score(&quantize(image))),
            _ => i64::from(self.diagonal().score(&quantize(image))),
        }
    }
}

/// The chance that an anomaly scores above a normal image, ties half.
fn auroc(normal: &[i64], anomalous: &[i64]) -> f64 {
    let mut normal = normal.to_vec();
    normal.sort_unstable();
    let mut sum = 0.0;
    for &s in anomalous {
        let below = normal.partition_point(|&n| n < s) as f64;
        let up_to = normal.partition_point(|&n| n <= s) as f64;
        sum += 0.5 * (below + up_to);
    }
    sum / (normal.len() as f64 * anomalous.len() as f64)
}

fn fraction_above(scores: &[i64], threshold: i64) -> f64 {
    scores.iter().filter(|&&s| s > threshold).count() as f64 / scores.len() as f64
}

/// The C++ example's `--golden`: the reconstruction errors of the first 16
/// images per set.
pub fn golden(test_set: &Path, stdout: &mut dyn Write) -> io::Result<()> {
    let sets = test_sets(test_set)?;
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    writeln!(
        stdout,
        "# tflite_autoencoder_digits_int8 golden output: reconstruction errors of the first 16 images per set"
    )?;
    for set in &sets {
        let scores: Vec<String> = set
            .iter()
            .take(16)
            .map(|image| copy(image, &mut arena).1.to_string())
            .collect();
        writeln!(stdout, "{}", scores.join(" "))?;
    }
    Ok(())
}

/// A stream of normal digits with a run of unseen ones in the middle: the
/// gate's moving average of its alarm rate rises and falls with them.
fn write_stream(
    path: &Path,
    sets: &[Vec<Image>; SETS],
    threshold: u32,
    arena: &mut model::Arena,
) -> io::Result<()> {
    let mut csv = BufWriter::new(File::create(path)?);
    writeln!(csv, "frame,unseen,score_steps,threshold_steps,alarm,rate")?;
    let mut gate = QAbstentionGate::new();
    gate.init(threshold, 5, 0);
    let frames = sets[0].iter().zip(&sets[1]).take(600);
    for (i, (normal, other)) in frames.enumerate() {
        let unseen = (200..400).contains(&i);
        let score = u32::from(copy(if unseen { other } else { normal }, arena).1);
        let alarm = gate.abstain(score >> SCORE_SHIFT);
        writeln!(
            csv,
            "{i},{},{},{},{},{}",
            u8::from(unseen),
            fmt_fixed(f64::from(score) / 256.0, 4),
            fmt_fixed(f64::from(threshold + 1) / 16.0, 4),
            u8::from(alarm),
            fmt_fixed(f64::from(gate.rate_q16()) / 65536.0, 4)
        )?;
    }
    csv.flush()
}

/// The first images of each set, with what the model makes of them.
fn write_images(
    path: &Path,
    sets: &[Vec<Image>; SETS],
    arena: &mut model::Arena,
) -> io::Result<()> {
    let mut csv = BufWriter::new(File::create(path)?);
    write!(csv, "set,image,score_steps,kind")?;
    for p in 0..PIXELS {
        write!(csv, ",p{p}")?;
    }
    writeln!(csv)?;
    for (name, set) in SET_NAME.iter().zip(sets) {
        for (i, image) in set.iter().take(SHOWN).enumerate() {
            let (y, error) = copy(image, arena);
            let steps = fmt_fixed(f64::from(error) / 256.0, 4);
            write!(csv, "{name},{i},{steps},input")?;
            for &v in image {
                write!(csv, ",{}", fmt_fixed(f64::from(v) / 16.0, 4))?;
            }
            write!(csv, "\n{name},{i},{steps},output")?;
            for v in y {
                let centered = i32::from(v) - i32::from(model::OUTPUT_ZERO_POINT);
                let real = f64::from(model::OUTPUT_SCALE) * f64::from(centered);
                write!(csv, ",{}", fmt_fixed(real, 4))?;
            }
            writeln!(csv)?;
        }
    }
    csv.flush()
}

/// Run the generated model on every image of the five test sets; set the
/// alarm threshold on held-out training digits; compare the model with the
/// two Gaussians; write the four CSV files into `out_dir` and the summary to
/// `stdout`. Returns whether every output equals TensorFlow Lite for
/// Microcontrollers' and the scores add up to the reference sums (the C++
/// example exits with 1 otherwise, after writing to stderr what differs).
pub fn run(
    out_dir: &Path,
    train_set: &Path,
    test_set: &Path,
    stdout: &mut dyn Write,
) -> io::Result<bool> {
    let invalid = |what: String| io::Error::new(io::ErrorKind::InvalidData, what);
    let (train_normal, _) = load(train_set)?;
    let sets = test_sets(test_set)?;
    let (held, fitted): (Vec<_>, Vec<_>) = train_normal
        .iter()
        .enumerate()
        .partition(|(i, _)| i % HOLD_OUT == HOLD_OUT - 1);
    let held: Vec<Image> = held.into_iter().map(|(_, image)| *image).collect();
    let fitted: Vec<Image> = fitted.into_iter().map(|(_, image)| *image).collect();
    let baselines = Baselines::fit(&fitted)
        .ok_or_else(|| invalid("the full Gaussian's covariance is not positive definite".into()))?;
    let mut arena: model::Arena = [0; model::ARENA_BYTES];

    // Every output and every score against TFLM's.
    let mut images = 0;
    let mut hash_mismatches = 0;
    let mut score_mismatches = 0;
    for (s, set) in sets.iter().enumerate() {
        if set.len() != reference::SET_SIZE[s] {
            return Err(invalid(format!(
                "{}: {} images, not {}",
                SET_NAME[s],
                set.len(),
                reference::SET_SIZE[s]
            )));
        }
        let mut sum = 0u64;
        for image in set {
            let (y, error) = copy(image, &mut arena);
            hash_mismatches += usize::from(fnv1a(&y) != reference::TFLM_OUTPUT_HASH[images]);
            sum += u64::from(error);
            images += 1;
        }
        score_mismatches += usize::from(sum != reference::SCORE_SUM[s]);
    }

    // The threshold: what a device does, a histogram of the scores of normal
    // images the model was not trained on.
    let mut histogram = QScoreHistogram::<1024>::new();
    let mut held_scores: [Vec<i64>; 3] = Default::default();
    for image in &held {
        histogram.add(u32::from(copy(image, &mut arena).1) >> SCORE_SHIFT);
        for (d, scores) in held_scores.iter_mut().enumerate() {
            scores.push(baselines.score(d, image, &mut arena));
        }
    }
    let threshold = histogram.conformal_threshold(ALPHA_Q16);

    write_images(&out_dir.join(IMAGES_CSV), &sets, &mut arena)?;
    write_stream(&out_dir.join(STREAM_CSV), &sets, threshold, &mut arena)?;
    let mut summary = BufWriter::new(File::create(out_dir.join(SUMMARY_CSV))?);
    let mut scores_csv = BufWriter::new(File::create(out_dir.join(SCORES_CSV))?);

    writeln!(
        stdout,
        "test images:                {images} ({} normal)",
        sets[0].len()
    )?;
    writeln!(
        stdout,
        "outputs equal to TFLM's:    {} of {images} images",
        images - hash_mismatches
    )?;
    writeln!(
        stdout,
        "threshold:                  {} output steps, from {} held-out normal digits (5% level)",
        fmt_fixed(f64::from(threshold + 1) / 16.0, 2),
        held.len()
    )?;
    writeln!(
        stdout,
        "arena / weights:            {} / {} bytes\n",
        model::ARENA_BYTES,
        model::WEIGHT_BYTES
    )?;
    write!(stdout, "AUROC               ")?;
    for name in &SET_NAME[1..] {
        write!(stdout, "{name:<15}")?;
    }
    write!(stdout, "\n{:<20}", "autoencoder, float")?;
    for area in reference::FLOAT_AUROC {
        write!(stdout, "{:<15}", fmt_fixed(area, 3))?;
    }
    writeln!(stdout)?;
    writeln!(summary, "detector,set,auroc,flagged")?;
    writeln!(scores_csv, "set,score_steps")?;
    let mut flagged = [[0.0f64; SETS]; 3];
    for (d, held) in held_scores.iter_mut().enumerate() {
        // Each detector's own 5% level: the same conformal rank, exact here.
        held.sort_unstable();
        let k = ((held.len() + 1) * (65536 - ALPHA_Q16 as usize) + 65535) >> 16;
        let level = if d == 0 {
            i64::from(((threshold + 1) << SCORE_SHIFT) - 1)
        } else {
            held[k - 1]
        };
        let name = DETECTOR_NAME[d];
        let label = if d == 0 { "autoencoder, int8" } else { name };
        write!(stdout, "{label:<20}")?;
        let mut normal = Vec::new();
        for (s, set) in sets.iter().enumerate() {
            let scores: Vec<i64> = set
                .iter()
                .map(|image| baselines.score(d, image, &mut arena))
                .collect();
            if s == 0 {
                normal.clone_from(&scores);
            }
            flagged[d][s] = fraction_above(&scores, level);
            let area = auroc(&normal, &scores);
            writeln!(
                summary,
                "{name},{},{},{}",
                SET_NAME[s],
                fmt_fixed(area, 4),
                fmt_fixed(flagged[d][s], 4)
            )?;
            if s > 0 {
                write!(stdout, "{:<15}", fmt_fixed(area, 3))?;
            }
            if d == 0 {
                for score in scores {
                    let steps = fmt_fixed(score as f64 / 256.0, 4);
                    writeln!(scores_csv, "{},{steps}", SET_NAME[s])?;
                }
            }
        }
        writeln!(stdout)?;
    }
    summary.flush()?;
    scores_csv.flush()?;
    write!(stdout, "\nflagged             ")?;
    for name in SET_NAME {
        write!(stdout, "{name:<15}")?;
    }
    writeln!(stdout)?;
    for (name, shares) in DETECTOR_NAME.iter().zip(&flagged) {
        write!(stdout, "{name:<20}")?;
        for share in shares {
            write!(stdout, "{:<14} ", fmt_fixed(100.0 * share, 1))?;
        }
        writeln!(stdout, "%")?;
    }

    let same = hash_mismatches == 0 && score_mismatches == 0;
    if !same {
        eprintln!(
            "differs from TFLM: {hash_mismatches} output hashes, {score_mismatches} score sums"
        );
    }
    Ok(same)
}
