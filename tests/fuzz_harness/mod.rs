// Decoders for tinymind (C++)'s fuzz harnesses, shared by two checks:
//
// - tests/fuzz_replay.rs replays tinymind (C++)'s committed corpora against
//   digests the C++ replay printed (tests/golden/fuzz/).
// - ci/fuzz-diff links these functions into a libFuzzer binary next to the
//   C++ harnesses and compares the two digests on every input it generates.
//
// Each `*_input` function decodes an input the way the matching C++ harness
// (`fuzz/fuzz_<name>.cpp`) does, runs the Rust layer and returns the FNV-1a
// digest of the outputs the harness passes to `tinymind_fuzz::emit`, in the
// same order and byte layout. Only the bytes each harness reads before its
// last `emit` are decoded: the C++ harnesses go on to check properties of
// their own (accuracy against a double-precision DFT, invariance under
// relabelled units), and those reads do not affect the digest.
//
// Ported harnesses (the others test layers this crate does not port):
// - `fuzz_qfft1d.cpp`: QFft1D forward, inverse and magnitude_squared, then
//   QRFft1D forward and magnitude_squared, at N = 8, 16, 32, 64.
// - `fuzz_qlstm.cpp`: a QLstmCell (i8 cell state at 3x4, 1x8, 4x2; i16 at
//   3x4), calibrated from fuzzed scales, run for 1 to 4 steps.
// - `fuzz_qgru.cpp`: a QGruCell at 3x4, 1x8, 4x2, 2x6, the same way.
// - `fuzz_qlayernorm.cpp`: a QLayerNorm1D at 1x4, 2x8, 1x16, 4x8 with gamma,
//   beta and the output parameters built from fuzzed floats, constant rows
//   by flag.
// - `fuzz_qattention_softmax.cpp`: a QAttentionSoftmax1D at 1x8x4, 4x4x4,
//   3x2x8, 8x3x2 (S x E x P), calibrated from fuzzed scales.
// - `fuzz_qmha.cpp`: a QMultiHeadLinearAttention1D at 2x4x2x2, 3x3x4x2,
//   1x6x2x3, 4x2x3x2 (S x E x D x heads), the same way.

use tinymind::int8::calibration::{
    GruScales, LstmScales, SIGMOID_LUT_OUTPUT_SCALE, TANH_LUT_OUTPUT_SCALE, attention_inv_sqrt,
    build_fft_twiddles, build_gru_params, build_layer_norm_output_params, build_lstm_params,
    build_requantizer, build_sigmoid_lut, build_softmax_exp_lut, build_tanh_lut,
    quantize_gate_biases, quantize_layer_norm_beta, quantize_layer_norm_gamma, quantize_multiplier,
};
use tinymind::int8::{
    CellStorage, QAttention1D, QAttentionScratch, QAttentionSoftmax1D, QAttentionSoftmaxScratch,
    QFft1D, QGruCell, QLayerNorm1D, QLstmCell, QMultiHeadLinearAttention1D, QRFft1D, Requantizer,
};

/// `tinymind_fuzz::emit`: FNV-1a over the raw bytes of each output, reset
/// for every input. Crate-visible: ci/fuzz-diff's own harnesses use it too.
pub(crate) struct Digest(pub(crate) u64);

impl Digest {
    pub(crate) fn new() -> Self {
        Digest(0xCBF2_9CE4_8422_2325)
    }

    pub(crate) fn bytes(&mut self, bytes: &[u8]) {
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

pub fn fft_input(data: &[u8]) -> u64 {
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
    })
    .unwrap();

    let sigmoid_lut =
        build_sigmoid_lut(lut_input_scale, 0, SIGMOID_LUT_OUTPUT_SCALE, -128).unwrap();
    let tanh_lut = build_tanh_lut(lut_input_scale, 0, TANH_LUT_OUTPUT_SCALE, 0).unwrap();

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

pub fn lstm_input(data: &[u8]) -> u64 {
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
    })
    .unwrap();

    let sigmoid_lut =
        build_sigmoid_lut(lut_input_scale, 0, SIGMOID_LUT_OUTPUT_SCALE, -128).unwrap();
    let tanh_lut = build_tanh_lut(lut_input_scale, 0, TANH_LUT_OUTPUT_SCALE, 0).unwrap();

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

pub fn gru_input(data: &[u8]) -> u64 {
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

// fuzz_qlayernorm.cpp

fn layer_norm<const R: usize, const F: usize>(r: &mut Reader, d: &mut Digest) {
    let mut input: [[i8; F]; R] = core::array::from_fn(|_| r.i8_array());
    let gamma_real: [f32; F] = core::array::from_fn(|_| r.f(-4.0, 4.0));
    let beta_real: [f32; F] = core::array::from_fn(|_| r.f(-2.0, 2.0));
    let output_scale = r.f(1.0 / 4096.0, 1.0);
    let mut gamma = [0i16; F];
    let mut beta = [0i32; F];
    quantize_layer_norm_gamma(&gamma_real, &mut gamma);
    quantize_layer_norm_beta(&beta_real, output_scale, &mut beta);
    let (output_multiplier, output_shift) = build_layer_norm_output_params(output_scale).unwrap();
    let ln = QLayerNorm1D::<'_, R, F> {
        gamma: &gamma,
        beta: &beta,
        epsilon_q: i32::from(r.u8()) + 1,
        output_multiplier,
        output_shift,
        output_zero_point: 0,
        qmin: -128,
        qmax: 127,
    };
    if r.u8() & 0x01 != 0 {
        for row in &mut input {
            let first = row[0];
            row.fill(first);
        }
    }
    let mut output = [[0i8; F]; R];
    ln.forward(&input, &mut output);
    d.i8s(output.as_flattened());
}

pub fn layer_norm_input(data: &[u8]) -> u64 {
    let mut r = Reader::new(data);
    let mut d = Digest::new();
    match r.u8() & 0x03 {
        0 => layer_norm::<1, 4>(&mut r, &mut d),
        1 => layer_norm::<2, 8>(&mut r, &mut d),
        2 => layer_norm::<1, 16>(&mut r, &mut d),
        _ => layer_norm::<4, 8>(&mut r, &mut d),
    }
    d.0
}

// Shared by the attention harnesses: `[W_q, W_k, W_v]` in the C++ flat
// order, and a projection's biases from fuzzed reals (`int32_t(b / (s_in
// s_w))`, truncating).
fn attention_weights<const E: usize, const P: usize>(r: &mut Reader) -> [[[i8; P]; E]; 3] {
    core::array::from_fn(|_| core::array::from_fn(|_| r.i8_array()))
}

fn attention_biases<const P: usize>(
    r: &mut Reader,
    in_scale: f32,
    w_scale: &[f32; 3],
) -> [[i32; P]; 3] {
    core::array::from_fn(|g| {
        core::array::from_fn(|_| {
            let b_real = r.f(-8.0, 8.0);
            (b_real / (in_scale * w_scale[g])) as i32
        })
    })
}

// fuzz_qattention_softmax.cpp

fn attention_softmax<const S: usize, const E: usize, const P: usize>(
    r: &mut Reader,
    d: &mut Digest,
) {
    let input: [[i8; E]; S] = core::array::from_fn(|_| r.i8_array());
    let weights = attention_weights::<E, P>(r);
    let in_scale = r.f(1.0 / 256.0, 2.0);
    let w_scale: [f32; 3] = core::array::from_fn(|_| r.f(1.0 / 256.0, 1.0));
    let q_scale = in_scale * w_scale[0] * r.f(0.5, 128.0);
    let k_scale = in_scale * w_scale[1] * r.f(0.5, 128.0);
    let v_scale = in_scale * w_scale[2] * r.f(0.5, 128.0);
    let with_bias = r.u8() & 0x01 != 0;
    let biases = attention_biases::<P>(r, in_scale, &w_scale);
    let input_zero_point = r.i8();
    let q_zero_point = r.i8();
    let k_zero_point = r.i8();
    let v_zero_point = r.i8();
    let proj = |s_w: f32, s_out: f32, zp: i8| {
        build_requantizer(in_scale, s_w, s_out, i32::from(zp), -128, 127).unwrap()
    };
    let q_requantizer = proj(w_scale[0], q_scale, q_zero_point);
    let k_requantizer = proj(w_scale[1], k_scale, k_zero_point);
    let v_requantizer = proj(w_scale[2], v_scale, v_zero_point);
    let inv_sqrt_p = attention_inv_sqrt(P);
    let score_scale =
        (f64::from(q_scale) * f64::from(k_scale) * inv_sqrt_p * f64::from(r.f(0.5, 128.0))) as f32;
    let (multiplier, shift) = quantize_multiplier(
        f64::from(q_scale) * f64::from(k_scale) * inv_sqrt_p / f64::from(score_scale),
    );
    let score_requantizer = Requantizer {
        multiplier,
        shift,
        zero_point: r.i8(),
        qmin: -128,
        qmax: 127,
    };
    let lut = build_softmax_exp_lut(score_scale).unwrap();
    let out_scale = (1.0f32 / 256.0) * v_scale * r.f(0.5, 128.0);
    let out_zp = r.i8();
    let output_requantizer = build_requantizer(
        1.0 / 256.0,
        v_scale,
        out_scale,
        i32::from(out_zp),
        -128,
        127,
    )
    .unwrap();
    let att = QAttentionSoftmax1D::<'_, S, E, P> {
        weights: &weights,
        biases: with_bias.then_some(&biases),
        input_zero_point,
        q_zero_point,
        k_zero_point,
        v_zero_point,
        attn_zero_point: -128,
        q_requantizer,
        k_requantizer,
        v_requantizer,
        score_requantizer,
        softmax_exp_lut: &lut,
        attn_qmin: -128,
        attn_qmax: 127,
        output_requantizer,
    };
    let mut scratch = QAttentionSoftmaxScratch::<S, P>::new();
    let mut output = [[0i8; P]; S];
    att.forward(&input, &mut scratch, &mut output);
    d.i8s(output.as_flattened());
}

pub fn attention_softmax_input(data: &[u8]) -> u64 {
    let mut r = Reader::new(data);
    let mut d = Digest::new();
    match r.u8() & 0x03 {
        0 => attention_softmax::<1, 8, 4>(&mut r, &mut d),
        1 => attention_softmax::<4, 4, 4>(&mut r, &mut d),
        2 => attention_softmax::<3, 2, 8>(&mut r, &mut d),
        _ => attention_softmax::<8, 3, 2>(&mut r, &mut d),
    }
    d.0
}

// fuzz_qmha.cpp

/// One head's decoded parameters (everything but the borrowed arrays).
struct MhaHead {
    with: [i8; 5],
    rq: [Requantizer; 5],
}

fn mha<const S: usize, const E: usize, const D: usize, const NH: usize, const TOTAL: usize>(
    r: &mut Reader,
    d: &mut Digest,
) {
    let input: [[i8; E]; S] = core::array::from_fn(|_| r.i8_array());
    let in_scale = r.f(1.0 / 256.0, 2.0);
    let with_bias = r.u8() & 0x01 != 0;
    let mut weights = [[[[0i8; D]; E]; 3]; NH];
    let mut biases = [[[0i32; D]; 3]; NH];
    let mut heads: [Option<MhaHead>; NH] = [const { None }; NH];
    for h in 0..NH {
        weights[h] = attention_weights::<E, D>(r);
        let w_scale: [f32; 3] = core::array::from_fn(|_| r.f(1.0 / 256.0, 1.0));
        let q_scale = in_scale * w_scale[0] * r.f(0.5, 128.0);
        let k_scale = in_scale * w_scale[1] * r.f(0.5, 128.0);
        let v_scale = in_scale * w_scale[2] * r.f(0.5, 128.0);
        let kv_scale = k_scale * v_scale * r.f(0.5, 128.0);
        let out_scale = q_scale * kv_scale * r.f(0.5, 128.0);
        biases[h] = attention_biases::<D>(r, in_scale, &w_scale);
        // input, q, k, v and kv zero points
        let zp: [i8; 5] = core::array::from_fn(|_| r.i8());
        let (q_zp, k_zp, v_zp, kv_zp) = (
            i32::from(zp[1]),
            i32::from(zp[2]),
            i32::from(zp[3]),
            i32::from(zp[4]),
        );
        let q = build_requantizer(in_scale, w_scale[0], q_scale, q_zp, q_zp, 127).unwrap();
        let k = build_requantizer(in_scale, w_scale[1], k_scale, k_zp, k_zp, 127).unwrap();
        let v = build_requantizer(in_scale, w_scale[2], v_scale, v_zp, -128, 127).unwrap();
        let kv = build_requantizer(k_scale, v_scale, kv_scale, kv_zp, -128, 127).unwrap();
        let out_zp = i32::from(r.i8());
        let out = build_requantizer(q_scale, kv_scale, out_scale, out_zp, -128, 127).unwrap();
        heads[h] = Some(MhaHead {
            with: zp,
            rq: [q, k, v, kv, out],
        });
    }
    let mha = QMultiHeadLinearAttention1D::<'_, S, E, D, NH, TOTAL> {
        heads: core::array::from_fn(|h| {
            let (zp, rq) = heads[h]
                .as_ref()
                .map_or(([0; 5], [rq0(); 5]), |p| (p.with, p.rq));
            QAttention1D {
                weights: &weights[h],
                biases: with_bias.then_some(&biases[h]),
                input_zero_point: zp[0],
                q_zero_point: zp[1],
                k_zero_point: zp[2],
                v_zero_point: zp[3],
                kv_zero_point: zp[4],
                q_requantizer: rq[0],
                k_requantizer: rq[1],
                v_requantizer: rq[2],
                kv_requantizer: rq[3],
                output_requantizer: rq[4],
            }
        }),
    };
    let mut scratch = QAttentionScratch::<S, D>::new();
    let mut head_output = [[0i8; D]; S];
    let mut output = [[0i8; TOTAL]; S];
    mha.forward(&input, &mut scratch, &mut head_output, &mut output);
    d.i8s(output.as_flattened());
}

fn rq0() -> Requantizer {
    Requantizer {
        multiplier: 0,
        shift: 0,
        zero_point: 0,
        qmin: -128,
        qmax: 127,
    }
}

pub fn mha_input(data: &[u8]) -> u64 {
    let mut r = Reader::new(data);
    let mut d = Digest::new();
    match r.u8() & 0x03 {
        0 => mha::<2, 4, 2, 2, 4>(&mut r, &mut d),
        1 => mha::<3, 3, 4, 2, 8>(&mut r, &mut d),
        2 => mha::<1, 6, 2, 3, 6>(&mut r, &mut d),
        _ => mha::<4, 2, 3, 2, 6>(&mut r, &mut d),
    }
    d.0
}
