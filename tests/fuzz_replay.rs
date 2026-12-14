// tinymind (C++)'s fuzz corpora replayed through the Rust layers.
//
// tinymind (C++) fuzzes its int8 kernels with libFuzzer (its `fuzz/`
// directory) and commits each harness's corpus: the inputs libFuzzer kept
// because they reached new code. Its `fuzz/replay_main.cpp` replays a corpus
// without libFuzzer and prints, per input, an FNV-1a digest of every output
// the harness passed to `tinymind_fuzz::emit` (`fuzz/fuzz_check.hpp`).
//
// Each golden here, `tests/golden/fuzz/<harness>.txt`, holds one line per
// corpus input: the digest the C++ replay printed, the input's file name and
// its bytes in hex (`-` when empty). scripts/compare-with-cpp.sh builds the
// C++ replay for each harness, runs it over tinymind (C++)'s corpus at
// `TINYMIND_REF` and checks the golden is current. This test decodes each
// input the way the C++ harness does, runs the Rust layer and folds the same
// outputs, in the same order and byte layout, into the same digest.
//
// Ported harnesses (the others test layers this crate does not port):
// - `fuzz_qfft1d.cpp`: QFft1D forward, inverse and magnitude_squared, then
//   QRFft1D forward and magnitude_squared, at N = 8, 16, 32, 64.
// - `fuzz_qlstm.cpp`: a QLstmCell (i8 cell state at 3x4, 1x8, 4x2; i16 at
//   3x4), calibrated from fuzzed scales, run for 1 to 4 steps.
// - `fuzz_qgru.cpp`: a QGruCell at 3x4, 1x8, 4x2, 2x6, the same way.
//
// Only the bytes each harness reads before its last `emit` are decoded here.
// The C++ harnesses go on to check properties of their own (accuracy against
// a double-precision DFT, invariance under relabelled units); those reads come
// after the last emit, so they do not affect the digest.

// The calibration functions need the `std` feature.
#![cfg(feature = "std")]

use tinymind::int8::calibration::{
    GruScales, LstmScales, SIGMOID_LUT_OUTPUT_SCALE, TANH_LUT_OUTPUT_SCALE, build_fft_twiddles,
    build_gru_params, build_lstm_params, build_sigmoid_lut, build_tanh_lut, quantize_gate_biases,
};
use tinymind::int8::{CellStorage, QFft1D, QGruCell, QLstmCell, QRFft1D, Requantizer};

/// `tinymind_fuzz::emit`: FNV-1a over the raw bytes of each output, reset
/// for every input.
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Digest(0xCBF2_9CE4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    // The C++ emits the arrays' object representation: little-endian on
    // every host the replay runs on.
    fn i8s(&mut self, values: &[i8]) {
        for &v in values {
            self.bytes(&v.to_le_bytes());
        }
    }

    fn i16s(&mut self, values: &[i16]) {
        for &v in values {
            self.bytes(&v.to_le_bytes());
        }
    }

    fn i32s(&mut self, values: &[i32]) {
        for &v in values {
            self.bytes(&v.to_le_bytes());
        }
    }
}

/// The harnesses' `ByteReader`: reads past the end return 0.
struct Reader<'a> {
    data: &'a [u8],
    next: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Reader { data, next: 0 }
    }

    fn u8(&mut self) -> u8 {
        let b = self.data.get(self.next).copied().unwrap_or(0);
        if self.next < self.data.len() {
            self.next += 1;
        }
        b
    }

    fn i8(&mut self) -> i8 {
        self.u8() as i8
    }

    /// Big-endian, high byte read first (fuzz_qfft1d.cpp's `i16`).
    fn i16(&mut self) -> i16 {
        let hi = u16::from(self.u8());
        let lo = u16::from(self.u8());
        ((hi << 8) | lo) as i16
    }

    /// A byte mapped to `[lo, hi]` in f32, as the C++
    /// `lo + (float(u8) / 255.0f) * (hi - lo)`.
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (f32::from(self.u8()) / 255.0) * (hi - lo)
    }

    fn i8_array<const N: usize>(&mut self) -> [i8; N] {
        core::array::from_fn(|_| self.i8())
    }
}

// fuzz_qfft1d.cpp

fn fft<const N: usize, const HALF: usize, const BINS: usize>(r: &mut Reader, d: &mut Digest) {
    let mut real = [0i16; N];
    let mut imag = [0i16; N];
    for k in 0..N {
        real[k] = r.i16();
        imag[k] = r.i16();
    }
    let samples = real;

    let (cos, sin) = build_fft_twiddles::<N, HALF>();
    let fft: QFft1D<'_, N, HALF> = QFft1D {
        twiddle_cos: &cos,
        twiddle_sin: &sin,
    };

    fft.forward(&mut real, &mut imag);
    d.i16s(&real);
    d.i16s(&imag);

    fft.inverse(&mut real, &mut imag);
    d.i16s(&real);
    d.i16s(&imag);

    let mut mag_sq = [0i32; N];
    fft.magnitude_squared(&real, &imag, &mut mag_sq);
    d.i32s(&mag_sq);

    let rfft: QRFft1D<'_, N, HALF> = QRFft1D {
        twiddle_cos: &cos,
        twiddle_sin: &sin,
    };
    let mut bins_r = [0i16; BINS];
    let mut bins_i = [0i16; BINS];
    rfft.forward(&samples, &mut bins_r, &mut bins_i);
    d.i16s(&bins_r);
    d.i16s(&bins_i);

    let mut bins_mag = [0i32; BINS];
    rfft.magnitude_squared(&bins_r, &bins_i, &mut bins_mag);
    d.i32s(&bins_mag);
}

fn fft_input(data: &[u8]) -> u64 {
    let mut r = Reader::new(data);
    let mut d = Digest::new();
    match r.u8() & 0x03 {
        0 => fft::<8, 4, 5>(&mut r, &mut d),
        1 => fft::<16, 8, 9>(&mut r, &mut d),
        2 => fft::<32, 16, 17>(&mut r, &mut d),
        _ => fft::<64, 32, 33>(&mut r, &mut d),
    }
    d.0
}

// fuzz_qlstm.cpp

/// The cell-state storage types the LSTM harness instantiates.
trait FuzzCell: CellStorage {
    /// The storage type's range (C++ `CellRails`).
    const LO: i32;
    const HI: i32;
    /// `static_cast<CellT>(v)` for a value in range.
    fn from_i32(v: i32) -> Self;
    fn emit(d: &mut Digest, values: &[Self]);
}

impl FuzzCell for i8 {
    const LO: i32 = -128;
    const HI: i32 = 127;
    fn from_i32(v: i32) -> Self {
        v as i8
    }
    fn emit(d: &mut Digest, values: &[Self]) {
        d.i8s(values);
    }
}

impl FuzzCell for i16 {
    const LO: i32 = -32768;
    const HI: i32 = 32767;
    fn from_i32(v: i32) -> Self {
        v as i16
    }
    fn emit(d: &mut Digest, values: &[Self]) {
        d.i16s(values);
    }
}

fn lstm<const IN: usize, const HID: usize, C: FuzzCell>(r: &mut Reader, d: &mut Digest) {
    let input_scale = r.f(1.0 / 4096.0, 1.0);
    let hidden_scale = r.f(1.0 / 4096.0, 1.0);
    let cell_scale = r.f(1.0 / 4096.0, 1.0);
    let lut_input_scale = r.f(1.0 / 1024.0, 1.0 / 16.0);
    let mut input_weight_scales = [0f32; 4];
    let mut recurrent_weight_scales = [0f32; 4];
    for g in 0..4 {
        input_weight_scales[g] = r.f(1.0 / 256.0, 1.0);
        recurrent_weight_scales[g] = r.f(1.0 / 256.0, 1.0);
    }
    let p = build_lstm_params(&LstmScales {
        input_scale,
        hidden_scale,
        cell_scale,
        lut_input_scale,
        input_weight_scales,
        recurrent_weight_scales,
    });

    let sigmoid_lut = build_sigmoid_lut(lut_input_scale, 0, SIGMOID_LUT_OUTPUT_SCALE, -128);
    let tanh_lut = build_tanh_lut(lut_input_scale, 0, TANH_LUT_OUTPUT_SCALE, 0);

    let bias_real: [[f32; HID]; 4] =
        core::array::from_fn(|_| core::array::from_fn(|_| r.f(-4.0, 4.0)));
    let biases = quantize_gate_biases(&bias_real, lut_input_scale);

    let input_weights: [[[i8; IN]; HID]; 4] =
        core::array::from_fn(|_| core::array::from_fn(|_| r.i8_array()));
    let recurrent_weights: [[[i8; HID]; HID]; 4] =
        core::array::from_fn(|_| core::array::from_fn(|_| r.i8_array()));

    let input_zero_point = r.i8();
    let hidden_zero_point = r.i8();
    let cell_zero_point = C::from_i32(i32::from(r.i8()));

    let cell = QLstmCell::<'_, IN, HID, C> {
        input_weights: &input_weights,
        recurrent_weights: &recurrent_weights,
        biases: &biases,
        input_zero_point,
        hidden_zero_point,
        cell_zero_point,
        input_to_lut_multiplier: p.input_to_lut_multiplier,
        input_to_lut_shift: p.input_to_lut_shift,
        recurrent_to_lut_multiplier: p.recurrent_to_lut_multiplier,
        recurrent_to_lut_shift: p.recurrent_to_lut_shift,
        sigmoid_lut: &sigmoid_lut,
        tanh_lut: &tanh_lut,
        f_times_c_multiplier: p.f_times_c_multiplier,
        f_times_c_shift: p.f_times_c_shift,
        i_times_g_multiplier: p.i_times_g_multiplier,
        i_times_g_shift: p.i_times_g_shift,
        cell_qmin: C::from_i32(C::LO),
        cell_qmax: C::from_i32(C::HI),
        cell_to_tanh_multiplier: p.cell_to_tanh_multiplier,
        cell_to_tanh_shift: p.cell_to_tanh_shift,
        tanh_cell_lut: &tanh_lut,
        output_requantizer: Requantizer {
            multiplier: p.output_multiplier,
            shift: p.output_shift,
            zero_point: hidden_zero_point,
            qmin: -128,
            qmax: 127,
        },
    };

    let mut hidden: [i8; HID] = r.i8_array();
    // The C++ seeds the cell state over its whole storage range with
    // `int32_t(br.u8()) << 8 | br.u8()`. The two reads' order is unspecified
    // in C++; g++ and clang++ both read the high byte first, which the
    // golden confirms.
    let mut cell_state: [C; HID] = core::array::from_fn(|_| {
        let hi = i32::from(r.u8());
        let lo = i32::from(r.u8());
        let raw = (hi << 8) | lo;
        C::from_i32(C::LO + raw % (C::HI - C::LO + 1))
    });

    let steps = 1 + usize::from(r.u8() & 0x03);
    for _ in 0..steps {
        let x: [i8; IN] = r.i8_array();
        cell.forward(&x, &mut hidden, &mut cell_state);
    }
    d.i8s(&hidden);
    C::emit(d, &cell_state);
}

fn lstm_input(data: &[u8]) -> u64 {
    let mut r = Reader::new(data);
    let mut d = Digest::new();
    match r.u8() & 0x03 {
        0 => lstm::<3, 4, i8>(&mut r, &mut d),
        1 => lstm::<1, 8, i8>(&mut r, &mut d),
        2 => lstm::<4, 2, i8>(&mut r, &mut d),
        _ => lstm::<3, 4, i16>(&mut r, &mut d),
    }
    d.0
}

// fuzz_qgru.cpp

fn gru<const IN: usize, const HID: usize>(r: &mut Reader, d: &mut Digest) {
    let input_scale = r.f(1.0 / 4096.0, 1.0);
    let hidden_scale = r.f(1.0 / 4096.0, 1.0);
    let lut_input_scale = r.f(1.0 / 1024.0, 1.0 / 16.0);
    let mut input_weight_scales = [0f32; 3];
    let mut recurrent_weight_scales = [0f32; 3];
    for g in 0..3 {
        input_weight_scales[g] = r.f(1.0 / 256.0, 1.0);
        recurrent_weight_scales[g] = r.f(1.0 / 256.0, 1.0);
    }
    let p = build_gru_params(&GruScales {
        input_scale,
        hidden_scale,
        lut_input_scale,
        input_weight_scales,
        recurrent_weight_scales,
    });

    let sigmoid_lut = build_sigmoid_lut(lut_input_scale, 0, SIGMOID_LUT_OUTPUT_SCALE, -128);
    let tanh_lut = build_tanh_lut(lut_input_scale, 0, TANH_LUT_OUTPUT_SCALE, 0);

    let bias_real: [[f32; HID]; 3] =
        core::array::from_fn(|_| core::array::from_fn(|_| r.f(-4.0, 4.0)));
    let biases = quantize_gate_biases(&bias_real, lut_input_scale);

    let input_weights: [[[i8; IN]; HID]; 3] =
        core::array::from_fn(|_| core::array::from_fn(|_| r.i8_array()));
    let recurrent_weights: [[[i8; HID]; HID]; 3] =
        core::array::from_fn(|_| core::array::from_fn(|_| r.i8_array()));

    let input_zero_point = r.i8();
    let hidden_zero_point = r.i8();

    let cell = QGruCell::<'_, IN, HID> {
        input_weights: &input_weights,
        recurrent_weights: &recurrent_weights,
        biases: &biases,
        input_zero_point,
        hidden_zero_point,
        input_to_lut_multiplier: p.input_to_lut_multiplier,
        input_to_lut_shift: p.input_to_lut_shift,
        recurrent_to_lut_multiplier: p.recurrent_to_lut_multiplier,
        recurrent_to_lut_shift: p.recurrent_to_lut_shift,
        sigmoid_lut: &sigmoid_lut,
        tanh_lut: &tanh_lut,
        r_times_h_multiplier: p.r_times_h_multiplier,
        r_times_h_shift: p.r_times_h_shift,
        one_minus_z_times_n_multiplier: p.one_minus_z_times_n_multiplier,
        one_minus_z_times_n_shift: p.one_minus_z_times_n_shift,
        z_times_h_multiplier: p.z_times_h_multiplier,
        z_times_h_shift: p.z_times_h_shift,
        output_qmin: -128,
        output_qmax: 127,
    };

    let mut hidden: [i8; HID] = r.i8_array();
    let steps = 1 + usize::from(r.u8() & 0x03);
    for _ in 0..steps {
        let x: [i8; IN] = r.i8_array();
        cell.forward(&x, &mut hidden);
    }
    d.i8s(&hidden);
}

fn gru_input(data: &[u8]) -> u64 {
    let mut r = Reader::new(data);
    let mut d = Digest::new();
    match r.u8() & 0x03 {
        0 => gru::<3, 4>(&mut r, &mut d),
        1 => gru::<1, 8>(&mut r, &mut d),
        2 => gru::<4, 2>(&mut r, &mut d),
        _ => gru::<2, 6>(&mut r, &mut d),
    }
    d.0
}

// The goldens

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    assert!(text.len() % 2 == 0, "odd hex length");
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex byte"))
        .collect()
}

/// Replays every input of a golden through `run` and checks each digest.
/// Returns the number of inputs and of distinct digests.
fn replay(golden: &str, run: fn(&[u8]) -> u64) -> (usize, usize) {
    let mut inputs = 0;
    let mut digests = std::collections::BTreeSet::new();
    let mut failures = Vec::new();
    for line in golden.lines() {
        let mut fields = line.split(' ');
        let (Some(want), Some(name), Some(bytes), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            panic!("malformed golden line: {line}");
        };
        let want = u64::from_str_radix(want, 16).expect("digest");
        let got = run(&hex(bytes));
        if got != want {
            failures.push(format!("{name}: C++ {want:016x}, Rust {got:016x}"));
        }
        inputs += 1;
        digests.insert(want);
    }
    assert!(
        failures.is_empty(),
        "{} of {inputs} inputs differ from tinymind (C++):\n{}",
        failures.len(),
        failures.join("\n")
    );
    (inputs, digests.len())
}

// Each test also checks the corpus is not trivially small or uniform, so a
// truncated golden cannot pass unnoticed.

#[test]
fn qfft1d_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(include_str!("golden/fuzz/qfft1d.txt"), fft_input);
    assert!(
        inputs >= 500 && distinct >= 450,
        "{inputs} inputs, {distinct} digests"
    );
}

#[test]
fn qlstm_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(include_str!("golden/fuzz/qlstm.txt"), lstm_input);
    assert!(
        inputs >= 450 && distinct >= 300,
        "{inputs} inputs, {distinct} digests"
    );
}

#[test]
fn qgru_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(include_str!("golden/fuzz/qgru.txt"), gru_input);
    assert!(
        inputs >= 350 && distinct >= 150,
        "{inputs} inputs, {distinct} digests"
    );
}
