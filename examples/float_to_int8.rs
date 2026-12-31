//! From a trained network to an int8 one, in four steps, with this crate alone:
//!
//! 1. Train a 64-32-10 network in `f32` to read handwritten digits.
//! 2. Measure the range of every tensor on the training images, and turn the
//!    weights into `i8` with `int8::calibration`.
//! 3. Compare the int8 network with the float one on images that neither has seen.
//! 4. Write the int8 network as a Rust module, `model.rs`, ready for a `no_std`
//!    project: constants in flash, no heap, integer arithmetic only.
//!
//! The page <https://danmcleran.github.io/tinymind-rs/float-to-int8> explains the
//! steps and runs the module on a board. This example has no tinymind (C++)
//! counterpart. The digits are those of the `optical_digits` example.
//!
//! Output:
//!
//! - stdout: the accuracy of both networks, and the size of their weights
//! - `model.rs`: the int8 network
//! - `float_to_int8.csv`: for every test image the digit, what each network read,
//!   and both networks' output for the digit
//!
//! Run: `cargo run --release --features std --example float_to_int8 -- [output_dir]
//! [data_dir]`. The default output dir is `output`; the default data dir is this
//! repository's `data/`.

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use tinymind::int8::calibration::{
    DenseParams, RangeObserver, affine_params_asymmetric, build_dense, dequantize, quantize,
};
use tinymind::rand::GlibcRand;
use tinymind::{Dense, Linear, NeuralNetwork, Relu};

const PIXELS: usize = 64;
const HIDDEN: usize = 32;
const DIGITS: usize = 10;
const TRAINING_STEPS: usize = 80_000;

type Network = NeuralNetwork<(
    Dense<f32, Relu, PIXELS, HIDDEN>,
    Dense<f32, Linear, HIDDEN, DIGITS>,
)>;

struct Image {
    /// The brightness of each pixel, from 0 to 1.
    pixels: [f32; PIXELS],
    digit: usize,
}

/// The scale and zero point of a tensor.
type Grid = (f32, i32);

/// The int8 network and the grids of its input and output.
struct Int8Network {
    hidden: DenseParams<PIXELS, HIDDEN>,
    output: DenseParams<HIDDEN, DIGITS>,
    input_grid: Grid,
    output_grid: Grid,
}

impl Int8Network {
    fn forward(&self, pixels: &[f32; PIXELS]) -> [i8; DIGITS] {
        let (scale, zero_point) = self.input_grid;
        let input = pixels.map(|x| quantize(x, scale, zero_point, -128, 127));
        self.output
            .layer()
            .forward(&self.hidden.layer().forward(&input))
    }
}

/// Step 1: train in `f32`.
fn train(images: &[Image]) -> Network {
    let mut weights = GlibcRand::new(1);
    let mut network = Network::new(|| weights.next_i32() as f32 / i32::MAX as f32 * 0.4 - 0.2);
    network.set_learning_rate(0.01);
    network.set_momentum_rate(0.5);
    network.set_acceleration_rate(0.0);

    let mut order = GlibcRand::new(7);
    for _ in 0..TRAINING_STEPS {
        let image = &images[order.next_i32() as usize % images.len()];
        let mut target = [0.0; DIGITS];
        target[image.digit] = 1.0;
        network.feed_forward(&image.pixels);
        network.train(&target);
    }
    network
}

/// Step 2: `None` if the training left a weight or an output that is not finite.
fn to_int8(network: &mut Network, images: &[Image]) -> Option<Int8Network> {
    // The range of each tensor. The training images are enough: only the ranges
    // are taken from them, no labels.
    let (mut input, mut hidden, mut output) = (
        RangeObserver::new(),
        RangeObserver::new(),
        RangeObserver::new(),
    );
    for image in images {
        network.feed_forward(&image.pixels);
        input.observe_all(&image.pixels);
        hidden.observe_all(&network.layers().0.outputs());
        output.observe_all(&network.layers().1.outputs());
    }
    let grid = |r: &RangeObserver| affine_params_asymmetric(r.min_value, r.max_value, -128, 127);
    let (input, hidden, output) = (grid(&input)?, grid(&hidden)?, grid(&output)?);

    let (first, second) = network.layers();
    Some(Int8Network {
        // The hidden layer's ReLU: no output below the grid's zero.
        hidden: build_dense(
            &first.weights(),
            &first.bias_weights(),
            input,
            hidden,
            hidden.1,
            127,
        )?,
        output: build_dense(
            &second.weights(),
            &second.bias_weights(),
            hidden,
            output,
            -128,
            127,
        )?,
        input_grid: input,
        output_grid: output,
    })
}

/// The index of the largest value, the first one of equals.
fn largest<T: PartialOrd>(values: &[T; DIGITS]) -> usize {
    (1..DIGITS).fold(0, |best, i| if values[i] > values[best] { i } else { best })
}

/// One layer as Rust source.
fn layer_source<const IN: usize, const OUT: usize>(
    name: &str,
    layer: &DenseParams<IN, OUT>,
) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "\n#[rustfmt::skip]");
    let _ = writeln!(
        s,
        "static {name}: QDensePerChannel<'static, {IN}, {OUT}> = QDensePerChannel {{"
    );
    let _ = writeln!(s, "    weights: &[");
    for row in &layer.weights {
        let _ = writeln!(s, "        {row:?},");
    }
    let _ = writeln!(s, "    ],\n    biases: Some(&{:?}),", layer.biases);
    let _ = writeln!(s, "    input_zero_point: {},", layer.input_zero_point);
    let _ = writeln!(s, "    requantizers: &[");
    for requantizer in &layer.requantizers {
        let _ = writeln!(s, "        {requantizer:?},");
    }
    let _ = writeln!(s, "    ],\n}};");
    s
}

/// Step 4: the network as a module.
fn module_source(network: &Int8Network) -> String {
    let mut s = format!(
        "//! An int8 network that reads 8x8 images of handwritten digits.
//! Written by tinymind-rs's `float_to_int8` example; do not edit.

use tinymind::int8::{{QDensePerChannel, Requantizer}};

/// The image, row by row: a brightness `x` from 0 to 1 is
/// `x / INPUT_SCALE + INPUT_ZERO_POINT`, rounded.
pub type Input = [i8; {PIXELS}];
/// One value per digit; the largest is the network's answer. A value `q` stands
/// for `(q - OUTPUT_ZERO_POINT) * OUTPUT_SCALE`.
pub type Output = [i8; {DIGITS}];

pub const INPUT_SCALE: f32 = {:?};
pub const INPUT_ZERO_POINT: i8 = {};
pub const OUTPUT_SCALE: f32 = {:?};
pub const OUTPUT_ZERO_POINT: i8 = {};
",
        network.input_grid.0, network.input_grid.1, network.output_grid.0, network.output_grid.1
    );
    s += &layer_source("HIDDEN", &network.hidden);
    s += &layer_source("OUTPUT", &network.output);
    s += "
/// Run the network.
pub fn forward(input: &Input) -> Output {
    OUTPUT.forward(&HIDDEN.forward(input))
}
";
    s
}

fn load(path: &Path) -> io::Result<Vec<Image>> {
    let text = fs::read_to_string(path)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    let bad = || io::Error::new(io::ErrorKind::InvalidData, format!("{}", path.display()));
    let image = |line: &str| -> Option<Image> {
        let mut values = line.split(',').map(|v| v.trim().parse::<u8>().ok());
        let mut pixels = [0.0; PIXELS];
        for pixel in &mut pixels {
            *pixel = f32::from(values.next()??) / 16.0;
        }
        let digit = usize::from(values.next()??);
        (digit < DIGITS).then_some(Image { pixels, digit })
    };
    text.lines()
        .filter(|line| !line.is_empty())
        .map(|line| image(line).ok_or_else(bad))
        .collect()
}

/// The whole example: files go into `out_dir`, the report to `stdout`.
pub fn run(out_dir: &Path, data_dir: &Path, stdout: &mut dyn Write) -> io::Result<()> {
    let training = load(&data_dir.join("optdigits.tra"))?;
    let test = load(&data_dir.join("optdigits.tes"))?;
    writeln!(
        stdout,
        "{} training images, {} test images",
        training.len(),
        test.len()
    )?;

    let mut float = train(&training);
    let int8 = to_int8(&mut float, &training)
        .ok_or_else(|| io::Error::other("the trained network has a value that is not finite"))?;

    // Step 3: both networks on images that were used for nothing so far.
    let mut csv = String::from("digit,float_read,int8_read,float_output,int8_output\n");
    let (mut float_correct, mut int8_correct, mut agree) = (0, 0, 0);
    let mut furthest = 0.0f32;
    for image in &test {
        float.feed_forward(&image.pixels);
        let y = float.learned_values();
        let q = int8.forward(&image.pixels);
        let real = q.map(|q| dequantize(q, int8.output_grid.0, int8.output_grid.1));
        let (float_read, int8_read) = (largest(&y), largest(&q));
        float_correct += usize::from(float_read == image.digit);
        int8_correct += usize::from(int8_read == image.digit);
        agree += usize::from(float_read == int8_read);
        furthest = furthest.max((y[image.digit] - real[image.digit]).abs());
        let _ = writeln!(
            csv,
            "{},{float_read},{int8_read},{:.4},{:.4}",
            image.digit, y[image.digit], real[image.digit]
        );
    }
    fs::write(out_dir.join("float_to_int8.csv"), csv)?;
    fs::write(out_dir.join("model.rs"), module_source(&int8))?;

    let percent = |n: usize| 100.0 * n as f64 / test.len() as f64;
    let weights = PIXELS * HIDDEN + HIDDEN * DIGITS;
    writeln!(stdout, "\nnetwork  correct  weights")?;
    let (float_percent, int8_percent) = (percent(float_correct), percent(int8_correct));
    writeln!(
        stdout,
        "f32      {float_percent:.2}%   {} bytes",
        4 * weights
    )?;
    writeln!(stdout, "int8     {int8_percent:.2}%   {weights} bytes")?;
    writeln!(
        stdout,
        "\nboth read the same digit in {:.2}% of the test images",
        percent(agree)
    )?;
    writeln!(
        stdout,
        "largest difference of an output for the right digit: {furthest:.3} (one int8 step is {:.3})",
        int8.output_grid.0
    )
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1).map(PathBuf::from);
    let out_dir = args.next().unwrap_or_else(|| "output".into());
    let data_dir = args
        .next()
        .unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/data").into());
    fs::create_dir_all(&out_dir)?;
    run(&out_dir, &data_dir, &mut io::stdout())
}
