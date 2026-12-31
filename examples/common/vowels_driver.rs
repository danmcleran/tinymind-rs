//! The `elman_vowels` example's program, shared with its golden test
//! (`tests/vowels_golden.rs`). Port of tinymind (C++)'s
//! `examples/elman_vowels/elman_vowels.cpp`, without its Q4.4 network (this
//! crate has no 8-bit Q storage).

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::rand::GlibcRand;
use tinymind::recurrent::{ElmanNetwork, InferenceElman};
use tinymind::{Activation, QValueRoundUp, Scalar, Sigmoid, Tanh};

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_g;

/// LPC cepstrum coefficients per frame.
const NUM_FEATURES: usize = 12;
/// Speakers.
const NUM_CLASSES: usize = 9;
const HIDDEN_NEURONS: usize = 16;
const TRAIN_EPOCHS: usize = 60;
const RANDOM_SEED: u32 = 2;
/// Each feature is z-scored, then divided by this, so that nearly every input
/// lies in [-1, 1].
const Z_SCALE: f64 = 3.0;

/// Utterances per speaker, in file order.
const TRAIN_COUNTS: [usize; NUM_CLASSES] = [30; NUM_CLASSES];
const TEST_COUNTS: [usize; NUM_CLASSES] = [31, 35, 88, 44, 29, 24, 40, 50, 29];

/// C++ `QValue<16, 16, true, RoundUpPolicy>` and `QValue<8, 8, ...>`.
type Q16 = QValueRoundUp<i32, 16>;
type Q8 = QValueRoundUp<i16, 8>;

type Trained = ElmanNetwork<f64, Tanh, Sigmoid, NUM_FEATURES, HIDDEN_NEURONS, NUM_CLASSES>;
type Deployed<V> = InferenceElman<V, Tanh, Sigmoid, NUM_FEATURES, HIDDEN_NEURONS, NUM_CLASSES>;
type Confusion = [[u32; NUM_CLASSES]; NUM_CLASSES];

/// The C++ `ValueIO`: `f64` to a network's value type and back.
trait Value: Scalar {
    /// `v`, rounded to nearest (ties away from zero) and saturated, and
    /// whether it was out of range.
    fn from_real(v: f64) -> (Self, bool);
    fn to_f64(self) -> f64;
}

impl Value for f64 {
    fn from_real(v: f64) -> (Self, bool) {
        (v, false)
    }
    fn to_f64(self) -> f64 {
        self
    }
}

macro_rules! impl_value {
    ($q:ty, $storage:ty, $one:expr) => {
        impl Value for $q {
            fn from_real(v: f64) -> (Self, bool) {
                let raw = (v * $one).round();
                let clipped = raw > f64::from(<$storage>::MAX) || raw < f64::from(<$storage>::MIN);
                (Self::from_raw(raw as $storage), clipped) // `as` saturates
            }
            fn to_f64(self) -> f64 {
                f64::from(self.raw()) / $one
            }
        }
    };
}

impl_value!(Q16, i32, 65536.0);
impl_value!(Q8, i16, 256.0);

struct Utterance {
    frames: Vec<[f64; NUM_FEATURES]>,
    speaker: usize,
}

fn invalid(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// Blocks of frames separated by blank lines, one frame of 12 coefficients per
/// line; `counts` gives each speaker's number of consecutive blocks.
fn load(path: &Path, counts: &[usize; NUM_CLASSES]) -> io::Result<Vec<Utterance>> {
    let text = fs::read_to_string(path)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    let mut speakers = counts
        .iter()
        .enumerate()
        .flat_map(|(speaker, &n)| std::iter::repeat_n(speaker, n));
    let mut utterances = Vec::new();
    let mut frames = Vec::new();
    for line in text.lines().chain([""]) {
        if !line.trim().is_empty() {
            let mut frame = [0.0; NUM_FEATURES];
            let mut fields = line.split_whitespace();
            for x in &mut frame {
                *x = fields
                    .next()
                    .and_then(|f| f.parse().ok())
                    .ok_or_else(|| invalid(format!("malformed frame in {}", path.display())))?;
            }
            frames.push(frame);
        } else if !frames.is_empty() {
            let speaker = speakers
                .next()
                .ok_or_else(|| invalid(format!("too many utterances in {}", path.display())))?;
            utterances.push(Utterance {
                frames: std::mem::take(&mut frames),
                speaker,
            });
        }
    }
    if speakers.next().is_some() {
        return Err(invalid(format!("too few utterances in {}", path.display())));
    }
    Ok(utterances)
}

/// Z-score every feature with the training set's mean and deviation, then
/// divide by [`Z_SCALE`].
fn normalize(train: &mut [Utterance], test: &mut [Utterance]) {
    let mut mean = [0.0; NUM_FEATURES];
    let mut deviation = [0.0; NUM_FEATURES];
    let mut count = 0usize;
    for frame in train.iter().flat_map(|u| &u.frames) {
        for (m, x) in mean.iter_mut().zip(frame) {
            *m += x;
        }
        count += 1;
    }
    for m in &mut mean {
        *m /= count as f64;
    }
    for frame in train.iter().flat_map(|u| &u.frames) {
        for ((d, x), m) in deviation.iter_mut().zip(frame).zip(&mean) {
            let delta = x - m;
            *d += delta * delta;
        }
    }
    for d in &mut deviation {
        *d = (*d / count as f64).sqrt();
    }
    for frame in train
        .iter_mut()
        .chain(test)
        .flat_map(|utterance| &mut utterance.frames)
    {
        for ((x, m), d) in frame.iter_mut().zip(&mean).zip(&deviation) {
            *x = (*x - m) / (Z_SCALE * d);
        }
    }
}

/// Offline training in `f64`: one step per frame towards the utterance's
/// speaker, the utterances shuffled every epoch, each from a cleared state.
fn train(
    net: &mut Trained,
    rng: &mut GlibcRand,
    utterances: &[Utterance],
    csv: &mut impl Write,
    out: &mut impl Write,
) -> io::Result<()> {
    let mut order: Vec<usize> = (0..utterances.len()).collect();
    for epoch in 0..TRAIN_EPOCHS {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.next_i32() as usize % (i + 1));
        }
        let mut epoch_error = 0.0;
        let mut frames_seen = 0usize;
        for utterance in order.iter().map(|&i| &utterances[i]) {
            net.reset_state();
            let target = core::array::from_fn(|c| if c == utterance.speaker { 1.0 } else { 0.0 });
            for frame in &utterance.frames {
                net.feed_forward(frame);
                let error = net.calculate_error(&target);
                epoch_error += error;
                frames_seen += 1;
                // The C++ example's zero tolerance.
                if error.abs() >= 0.0001 {
                    net.train(&target);
                }
            }
        }
        let mse = fmt_g(epoch_error / frames_seen as f64);
        writeln!(csv, "{epoch},{mse}")?;
        if epoch % 5 == 0 || epoch == TRAIN_EPOCHS - 1 {
            writeln!(out, "  epoch {epoch:2}  train MSE {mse}")?;
        }
    }
    Ok(())
}

/// The trained weights in another value type, each rounded and saturated, and
/// how many were out of range.
fn convert<V: Value>(net: &Deployed<f64>) -> (Deployed<V>, usize) {
    let mut clipped = 0;
    let mut value = |w: f64| {
        let (v, out_of_range) = V::from_real(w);
        clipped += usize::from(out_of_range);
        v
    };
    let converted = Deployed::new(
        net.input_weights.map(|row| row.map(&mut value)),
        net.input_bias_weights.map(&mut value),
        net.recurrent_weights.map(|row| row.map(&mut value)),
        net.hidden_weights.map(|row| row.map(&mut value)),
        net.hidden_bias_weights.map(&mut value),
    );
    (converted, clipped)
}

/// Run every utterance frame by frame from a cleared state; the predicted
/// speaker has the largest sum of outputs over the frames. Returns the
/// confusion matrix, `[true speaker][predicted speaker]`.
fn evaluate<V: Value>(net: &Deployed<V>, utterances: &[Utterance]) -> Confusion
where
    Tanh: Activation<V>,
    Sigmoid: Activation<V>,
{
    let mut confusion = Confusion::default();
    for utterance in utterances {
        let mut state = [V::ZERO; HIDDEN_NEURONS];
        let mut scores = [0.0; NUM_CLASSES];
        for frame in &utterance.frames {
            let output = net.feed_forward(&frame.map(|x| V::from_real(x).0), &mut state);
            for (score, y) in scores.iter_mut().zip(output) {
                *score += y.to_f64();
            }
        }
        let mut predicted = 0;
        for class in 1..NUM_CLASSES {
            if scores[class] > scores[predicted] {
                predicted = class;
            }
        }
        confusion[utterance.speaker][predicted] += 1;
    }
    confusion
}

fn accuracy_percent(confusion: &Confusion) -> f64 {
    let correct: u32 = (0..NUM_CLASSES).map(|c| confusion[c][c]).sum();
    let total: u32 = confusion.iter().flatten().sum();
    f64::from(correct) / f64::from(total) * 100.0
}

/// Deploy the trained network in `V`: convert its weights, classify the test
/// set and report. `V`'s network is its weights and nothing else, so its size
/// is what they take in flash.
fn deploy<V: Value>(
    name: &str,
    trained: &Deployed<f64>,
    test: &[Utterance],
    csv: &mut impl Write,
    out: &mut impl Write,
) -> io::Result<Confusion>
where
    Tanh: Activation<V>,
    Sigmoid: Activation<V>,
{
    let (net, clipped) = convert::<V>(trained);
    let confusion = evaluate(&net, test);
    let accuracy = accuracy_percent(&confusion);
    let bytes = size_of_val(&net);
    let weights = bytes / size_of::<V>();
    write!(
        out,
        "  {name:<8} accuracy {accuracy:.2}%  weights {bytes} bytes"
    )?;
    // As the C++ prints it: the format trained in has nothing to clip.
    if name != "float64" {
        write!(out, "  clipped {clipped}/{weights}")?;
    }
    writeln!(out)?;
    let bits = 8 * size_of::<V>();
    writeln!(csv, "{name},{bits},{},{bytes},{clipped}", fmt_g(accuracy))?;
    Ok(confusion)
}

/// Run the example: `ae.train` and `ae.test` from `data_dir`, stdout to `out`,
/// the CSVs into `out_dir`.
pub fn run(out_dir: &Path, data_dir: &Path, out: &mut impl Write) -> io::Result<()> {
    let mut train_set = load(&data_dir.join("ae.train"), &TRAIN_COUNTS)?;
    let mut test_set = load(&data_dir.join("ae.test"), &TEST_COUNTS)?;
    writeln!(
        out,
        "Loaded {} train / {} test utterances.",
        train_set.len(),
        test_set.len()
    )?;
    normalize(&mut train_set, &mut test_set);

    writeln!(
        out,
        "Training Elman network offline (double, {TRAIN_EPOCHS} epochs)..."
    )?;
    // One generator: the initial weights, rand() / RAND_MAX - 0.5, then the
    // shuffles.
    let mut rng = GlibcRand::new(RANDOM_SEED);
    let mut net = Trained::new(|| f64::from(rng.next_i32()) / f64::from(i32::MAX) - 0.5);
    net.set_learning_rate(0.01);
    net.set_momentum_rate(0.5);
    net.set_acceleration_rate(0.1);
    let mut csv = BufWriter::new(File::create(out_dir.join("vowels_loss.csv"))?);
    writeln!(csv, "epoch,mse")?;
    train(&mut net, &mut rng, &train_set, &mut csv, out)?;
    csv.flush()?;

    writeln!(
        out,
        "Test accuracy ({} utterances, {NUM_CLASSES} speakers):",
        test_set.len()
    )?;
    let mut csv = BufWriter::new(File::create(out_dir.join("vowels_accuracy.csv"))?);
    writeln!(csv, "format,bits,accuracy,weight_bytes,clipped_weights")?;
    let trained = net.to_inference();
    deploy::<f64>("float64", &trained, &test_set, &mut csv, out)?;
    deploy::<Q16>("Q16.16", &trained, &test_set, &mut csv, out)?;
    let confusion = deploy::<Q8>("Q8.8", &trained, &test_set, &mut csv, out)?;
    csv.flush()?;

    let mut csv = BufWriter::new(File::create(out_dir.join("vowels_confusion.csv"))?);
    writeln!(csv, "true_speaker,predicted_speaker,count")?;
    for (actual, row) in confusion.iter().enumerate() {
        for (predicted, count) in row.iter().enumerate() {
            writeln!(csv, "{actual},{predicted},{count}")?;
        }
    }
    csv.flush()?;

    writeln!(
        out,
        "Results written to vowels_loss.csv, vowels_accuracy.csv, vowels_confusion.csv"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The conversions round to nearest, ties away from zero, and saturate, as
    /// the C++ `ValueIO` does (`std::round`, then its range test). The
    /// accuracies do not show it: they are the same with truncated weights.
    #[test]
    fn conversions_round_and_saturate() {
        let q8 = |raw: f64| {
            let (q, clipped) = Q8::from_real(raw / 256.0);
            (q.raw(), clipped)
        };
        assert_eq!(q8(1.25), (1, false));
        assert_eq!(q8(1.5), (2, false));
        assert_eq!(q8(-1.25), (-1, false));
        assert_eq!(q8(-1.5), (-2, false));
        assert_eq!(q8(32767.25), (32767, false));
        assert_eq!(q8(32767.5), (32767, true));
        assert_eq!(q8(-32768.25), (-32768, false));
        assert_eq!(q8(-32768.5), (-32768, true));
        assert_eq!(Q8::from_real(-0.75).0.to_f64(), -0.75);
        assert_eq!(Q16::from_real(2.5 / 65536.0).0.raw(), 3);
        assert_eq!(Q16::from_real(40000.0), (Q16::from_raw(i32::MAX), true));
    }
}
