//! The tflite_fomo_digits_int8 example's program, shared by
//! `examples/tflite_fomo_digits_int8.rs` (which parses the command line) and
//! `tests/tflite_fomo_digits_golden.rs` (which runs it in-process against the
//! C++ goldens). Port of tinymind (C++)
//! `examples/tflite_fomo_digits_int8/tflite_fomo_digits_int8.cpp`; see
//! `examples/tflite_fomo_digits_int8.rs`.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tinymind::int8::QFomoDetection;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_fixed;

#[path = "tflite_fomo_digits_model.rs"]
mod model;
#[path = "tflite_fomo_digits_reference.rs"]
mod reference;

const OUTPUT_CSV: &str = "tflite_fomo_digits_int8.csv";
const CURVE_CSV: &str = "tflite_fomo_digits_int8_thresholds.csv";
const SCENES_CSV: &str = "tflite_fomo_digits_int8_scenes.csv";

/// Scene side, in pixels.
const SIDE: usize = 32;
/// Pixels per grid cell, along each side.
const CELL: usize = 4;
/// Digit side, in pixels.
const DIGIT: usize = 8;
const TEST_DIGITS: usize = 1797;
const MAX_DIGITS: usize = 4;
/// Detections the decoder keeps (`FomoDecoder`'s last parameter).
const MAX_DETECTIONS: usize = 10;

/// One digit placed in a scene: its class (the digit + 1; 0 is the
/// background) and its top-left corner.
#[derive(Clone, Copy, Default)]
struct Truth {
    class: u8,
    top: u8,
    left: u8,
}

struct Scene {
    pixels: [u8; SIDE * SIDE],
    truth: [Truth; MAX_DIGITS],
    count: usize,
}

/// The example's train.py's `Lcg`: the same scenes from the same seed.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % n
    }
}

/// The first 1,797 digits of `optdigits.tes`: 64 pixel values and the label
/// per line.
fn load(path: &Path) -> io::Result<Vec<([u8; DIGIT * DIGIT], u8)>> {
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
        let pixels = pixels
            .try_into()
            .map_err(|_| bad(format!("{}: short at digit {n}", path.display())))?;
        digits.push((pixels, *label));
    }
    if digits.len() < TEST_DIGITS {
        return Err(bad(format!(
            "{}: short at digit {}",
            path.display(),
            digits.len()
        )));
    }
    digits.truncate(TEST_DIGITS);
    Ok(digits)
}

/// train.py's `compose()`, scene by scene: sparse noise, then one to four
/// digits, each placed where it does not touch an earlier one (20 tries),
/// drawn over the scene by maximum.
fn compose_scenes(digits: &[([u8; DIGIT * DIGIT], u8)]) -> Vec<Scene> {
    let mut rng = Lcg(reference::TEST_LCG_SEED);
    let mut scenes = Vec::with_capacity(reference::TEST_SCENES);
    for _ in 0..reference::TEST_SCENES {
        let mut scene = Scene {
            pixels: [0; SIDE * SIDE],
            truth: [Truth::default(); MAX_DIGITS],
            count: 0,
        };
        for _ in 0..SIDE * SIDE / 64 {
            let y = rng.next(SIDE as u32) as usize;
            let x = rng.next(SIDE as u32) as usize;
            scene.pixels[y * SIDE + x] = (1 + rng.next(4)) as u8;
        }
        let count = 1 + rng.next(MAX_DIGITS as u32);
        for _ in 0..count {
            let (digit, label) = &digits[rng.next(TEST_DIGITS as u32) as usize];
            for _ in 0..20 {
                let y = rng.next((SIDE - DIGIT + 1) as u32) as usize;
                let x = rng.next((SIDE - DIGIT + 1) as u32) as usize;
                let clear = scene.truth[..scene.count].iter().all(|t| {
                    y.abs_diff(usize::from(t.top)) > DIGIT
                        || x.abs_diff(usize::from(t.left)) > DIGIT
                });
                if !clear {
                    continue;
                }
                for r in 0..DIGIT {
                    for c in 0..DIGIT {
                        let p = &mut scene.pixels[(y + r) * SIDE + x + c];
                        *p = (*p).max(digit[r * DIGIT + c]);
                    }
                }
                scene.truth[scene.count] = Truth {
                    class: label + 1,
                    top: y as u8,
                    left: x as u8,
                };
                scene.count += 1;
                break;
            }
        }
        scenes.push(scene);
    }
    scenes
}

fn fnv1a(data: &[i8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in data {
        h = (h ^ u32::from(b as u8)).wrapping_mul(16_777_619);
    }
    h
}

#[derive(Default)]
struct Score {
    true_positives: usize,
    false_positives: usize,
    error_sum: f64,
}

/// A centroid coordinate (1/256 cell) in scene pixels.
fn pixels(coordinate: u16) -> f64 {
    f64::from(coordinate) * CELL as f64 / 256.0
}

/// train.py's `match()`: a detection is right when its class is a digit's and
/// its centroid falls in that digit's box, each digit matched once.
fn score_scene(found: &[QFomoDetection], scene: &Scene, score: &mut Score, matched: &mut [bool]) {
    let mut used = [false; MAX_DIGITS];
    for (k, d) in found.iter().enumerate() {
        let (cy, cx) = (pixels(d.y), pixels(d.x));
        let mut hit = false;
        for (j, t) in scene.truth[..scene.count].iter().enumerate() {
            let (top, left) = (f64::from(t.top), f64::from(t.left));
            if !used[j]
                && t.class == d.class_index
                && cy >= top
                && cy < top + DIGIT as f64
                && cx >= left
                && cx < left + DIGIT as f64
            {
                used[j] = true;
                hit = true;
                let half = DIGIT as f64 / 2.0;
                score.error_sum += (cy - (top + half)).hypot(cx - (left + half));
                break;
            }
        }
        score.true_positives += usize::from(hit);
        score.false_positives += usize::from(!hit);
        if let Some(m) = matched.get_mut(k) {
            *m = hit;
        }
    }
}

/// The model's input for a scene: each pixel through the input grid.
fn input(scene: &Scene) -> model::Input {
    core::array::from_fn(|r| {
        core::array::from_fn(|c| {
            [reference::PIXEL_TO_INPUT[usize::from(scene.pixels[r * SIDE + c])]]
        })
    })
}

/// Every test scene through the model: the scenes, their outputs, and how
/// many outputs hash differently from TensorFlow Lite for Microcontrollers'.
fn infer(test_set: &Path) -> io::Result<(Vec<Scene>, Vec<model::Output>, usize)> {
    let digits = load(test_set)?;
    let scenes = compose_scenes(&digits);
    let mut arena: model::Arena = [0; model::ARENA_BYTES];
    let mut outputs = Vec::with_capacity(scenes.len());
    let mut hash_mismatches = 0;
    for (s, scene) in scenes.iter().enumerate() {
        let output = model::forward(&input(scene), &mut arena);
        let flat = output.as_flattened().as_flattened();
        hash_mismatches += usize::from(fnv1a(flat) != reference::TFLM_OUTPUT_HASH[s]);
        outputs.push(output);
    }
    Ok((scenes, outputs, hash_mismatches))
}

/// The C++ example's `--golden`: the detections (y x cells class score) of
/// the first 16 scenes.
pub fn golden(test_set: &Path, stdout: &mut dyn Write) -> io::Result<()> {
    let (_, outputs, _) = infer(test_set)?;
    writeln!(
        stdout,
        "# tflite_fomo_digits_int8 golden output: detections (y x cells class score) of the first 16 scenes"
    )?;
    let mut workspace = model::FomoWorkspace::new();
    let mut found = [QFomoDetection::default(); MAX_DETECTIONS];
    let decoder = model::FomoDecoder {
        threshold: reference::THRESHOLD,
        min_cells: 1,
        connect_diagonals: false,
    };
    for output in &outputs[..16] {
        let n = decoder.decode(output, &mut found, &mut workspace);
        let line: Vec<String> = found[..n]
            .iter()
            .map(|d| format!("{} {} {} {} {}", d.y, d.x, d.cells, d.class_index, d.score))
            .collect();
        writeln!(stdout, "{}", line.join("  "))?;
    }
    Ok(())
}

/// Run the generated model on every test scene built from `test_set`; decode
/// its outputs; write the three CSV files into `out_dir` and the summary to
/// `stdout`. Returns whether every output and every detection count equal
/// TensorFlow Lite for Microcontrollers' (the C++ example exits with 1
/// otherwise, after writing to stderr what differs).
pub fn run(out_dir: &Path, test_set: &Path, stdout: &mut dyn Write) -> io::Result<bool> {
    let (scenes, outputs, hash_mismatches) = infer(test_set)?;
    let mut workspace = model::FomoWorkspace::new();
    let mut found = [QFomoDetection::default(); MAX_DETECTIONS];
    let mut matched = [false; MAX_DETECTIONS];

    // Detections at the default threshold, scene by scene.
    let mut csv = BufWriter::new(File::create(out_dir.join(OUTPUT_CSV))?);
    let mut scenes_csv = BufWriter::new(File::create(out_dir.join(SCENES_CSV))?);
    writeln!(csv, "scene,kind,class,y_px,x_px,cells,score,matched")?;
    write!(scenes_csv, "scene")?;
    for p in 0..SIDE * SIDE {
        write!(scenes_csv, ",p{p}")?;
    }
    writeln!(scenes_csv)?;
    let decoder = model::FomoDecoder {
        threshold: reference::THRESHOLD,
        min_cells: 1,
        connect_diagonals: false,
    };
    let mut score = Score::default();
    let mut total = 0;
    let mut count_mismatches = 0;
    for (s, (scene, output)) in scenes.iter().zip(&outputs).enumerate() {
        let n = decoder.decode(output, &mut found, &mut workspace);
        count_mismatches += usize::from(n != usize::from(reference::TFLM_DETECTIONS[s]));
        score_scene(&found[..n], scene, &mut score, &mut matched);
        total += scene.count;
        let half = DIGIT as f64 / 2.0;
        for t in &scene.truth[..scene.count] {
            writeln!(
                csv,
                "{s},truth,{},{},{},0,0,1",
                i32::from(t.class) - 1,
                fmt_fixed(f64::from(t.top) + half, 2),
                fmt_fixed(f64::from(t.left) + half, 2)
            )?;
        }
        for (d, &hit) in found[..n].iter().zip(&matched) {
            writeln!(
                csv,
                "{s},detection,{},{},{},{},{},{}",
                i32::from(d.class_index) - 1,
                fmt_fixed(pixels(d.y), 2),
                fmt_fixed(pixels(d.x), 2),
                d.cells,
                fmt_fixed(f64::from(i32::from(d.score) + 128) / 256.0, 4),
                u8::from(hit)
            )?;
        }
        if s < 64 {
            write!(scenes_csv, "{s}")?;
            for p in scene.pixels {
                write!(scenes_csv, ",{p}")?;
            }
            writeln!(scenes_csv)?;
        }
    }
    csv.flush()?;
    scenes_csv.flush()?;

    // Precision and recall over thresholds, for the plot.
    let mut curve = BufWriter::new(File::create(out_dir.join(CURVE_CSV))?);
    writeln!(curve, "threshold,precision,recall")?;
    for t in (-120i32..=120).step_by(8) {
        let d = model::FomoDecoder {
            threshold: t as i8,
            min_cells: 1,
            connect_diagonals: false,
        };
        let mut sc = Score::default();
        for (scene, output) in scenes.iter().zip(&outputs) {
            let n = d.decode(output, &mut found, &mut workspace);
            score_scene(&found[..n], scene, &mut sc, &mut []);
        }
        let predicted = sc.true_positives + sc.false_positives;
        let precision = if predicted != 0 {
            sc.true_positives as f64 / predicted as f64
        } else {
            1.0
        };
        writeln!(
            curve,
            "{},{},{}",
            fmt_fixed(f64::from(t + 128) / 256.0, 4),
            fmt_fixed(precision, 4),
            fmt_fixed(sc.true_positives as f64 / total as f64, 4)
        )?;
    }
    curve.flush()?;

    let tp = score.true_positives as f64;
    let precision = tp / (score.true_positives + score.false_positives) as f64;
    let recall = tp / total as f64;
    let scenes_n = reference::TEST_SCENES;
    writeln!(
        stdout,
        "test scenes:                 {scenes_n} ({total} digits)"
    )?;
    writeln!(
        stdout,
        "outputs equal to TFLM's:     {} of {scenes_n} scenes",
        scenes_n - hash_mismatches
    )?;
    writeln!(
        stdout,
        "threshold 0.5:               {} digits found, {} false detections",
        score.true_positives, score.false_positives
    )?;
    writeln!(
        stdout,
        "precision / recall / F1:     {} / {} / {}",
        fmt_fixed(precision, 3),
        fmt_fixed(recall, 3),
        fmt_fixed(2.0 * precision * recall / (precision + recall), 3)
    )?;
    writeln!(
        stdout,
        "mean centroid error:         {} pixels",
        fmt_fixed(score.error_sum / tp, 2)
    )?;
    writeln!(
        stdout,
        "arena / weights:             {} / {} bytes",
        model::ARENA_BYTES,
        model::WEIGHT_BYTES
    )?;

    let same = hash_mismatches == 0
        && count_mismatches == 0
        && score.true_positives == reference::TFLM_TRUE_POSITIVES
        && score.false_positives == reference::TFLM_FALSE_POSITIVES;
    if !same {
        eprintln!(
            "differs from TFLM: {hash_mismatches} output hashes, {count_mismatches} detection counts"
        );
    }
    Ok(same)
}
