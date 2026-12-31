//! Doctests of the compile-time limit on an `i32` sum of `i8` weights times
//! `i8` inputs (`weight_sum_fits`). Each layer runs with 65,793 products per
//! sum, every one at its largest (`-128 * (-128 - 127)`), and must give the
//! output's largest value, which a wrapped sum would not; one input more must
//! not compile. The convolutions split the products over `K` kernel rows, so
//! that no single row is over the limit. The int4 layers follow with `i4` weights,
//! the limit on the pixels test-time adaptation samples, and those on the
//! classes of the detection decoder and the temporal uncertainty, and the pools'
//! need of an input with rows and columns. Compiled for `cargo test --doc` only.

macro_rules! sum_limit {
    ($name:ident, $code:expr) => {
        #[doc = concat!("```\nconst N: usize = 65_793;\nconst K: usize = 3;\n", $code, "\n```")]
        #[doc = concat!("```compile_fail\nconst N: usize = 65_794;\nconst K: usize = 2;\n", $code, "\n```")]
        #[allow(dead_code)]
        struct $name;
    };
}

/// The weights, the input and an output scale that keeps the sum's sign.
macro_rules! with_rq {
    ($code:expr) => {
        concat!(
            "use tinymind::int8::*;\n",
            "const RQ: Requantizer = Requantizer {\n",
            "    multiplier: 1 << 30, shift: 0, zero_point: 0, qmin: -128, qmax: 127,\n",
            "};\n",
            "static W: [i8; N] = [-128; N];\n",
            "static X: [i8; N] = [-128; N];\n",
            $code
        )
    };
}

sum_limit!(
    Dense,
    with_rq!(
        "let d: QDense<'_, N, 1> = QDense {
    weights: core::array::from_ref(&W), biases: None, input_zero_point: 127, requantizer: RQ,
};
let mut y = [0; 1];
d.forward(&X, &mut y);
assert_eq!(y, [127]);"
    )
);
sum_limit!(
    DensePerChannel,
    with_rq!(
        "let d: QDensePerChannel<'_, N, 1> = QDensePerChannel {
    weights: core::array::from_ref(&W), biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [0; 1];
d.forward(&X, &mut y);
assert_eq!(y, [127]);"
    )
);
// Four outputs take the four-rows-at-a-time path.
sum_limit!(
    DenseFourRows,
    with_rq!(
        "static W4: [[i8; N]; 4] = [[-128; N]; 4];
let d: QDense<'_, N, 4> = QDense {
    weights: &W4, biases: None, input_zero_point: 127, requantizer: RQ,
};
let mut y = [0; 4];
d.forward(&X, &mut y);
assert_eq!(y, [127; 4]);"
    )
);
sum_limit!(
    Conv2D,
    with_rq!(
        "const C: usize = N / K;
static F: [[[[i8; C]; 1]; K]; 1] = [[[[-128; C]; 1]; K]; 1];
static I: [[[i8; C]; 1]; K] = [[[-128; C]; 1]; K];
let c: QConv2D<'_, C, K, 1, 1> = QConv2D {
    weights: &F, biases: None, input_zero_point: 127, requantizer: RQ,
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    Conv2DPerChannel,
    with_rq!(
        "const C: usize = N / K;
static F: [[[[i8; C]; 1]; K]; 1] = [[[[-128; C]; 1]; K]; 1];
static I: [[[i8; C]; 1]; K] = [[[-128; C]; 1]; K];
let c: QConv2DPerChannel<'_, C, K, 1, 1> = QConv2DPerChannel {
    weights: &F, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    Depthwise,
    with_rq!(
        "const C: usize = N / K;
static F: [[[i8; C]; K]; 1] = [[[-128; C]; K]; 1];
static I: [[[i8; 1]; C]; K] = [[[-128; 1]; C]; K];
let c: QDepthwiseConv2D<'_, 1, K, C> = QDepthwiseConv2D {
    weights: &F, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    Pointwise,
    with_rq!(
        "let c: QPointwiseConv2D<'_, N, 1> = QPointwiseConv2D {
    weights: core::array::from_ref(&W), biases: None, input_zero_point: 127, requantizer: RQ,
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&[[X]], &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    PointwisePerChannel,
    with_rq!(
        "let c: QPointwiseConv2DPerChannel<'_, N, 1> = QPointwiseConv2DPerChannel {
    weights: core::array::from_ref(&W), biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&[[X]], &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    Conv2DGeneral,
    with_rq!(
        "const C: usize = N / K;
static F: [[[[i8; C]; 1]; K]; 1] = [[[[-128; C]; 1]; K]; 1];
static I: [[[i8; C]; 1]; K] = [[[-128; C]; 1]; K];
let c: QConv2DGeneral<'_, C, K, 1, 1> = QConv2DGeneral {
    weights: &F, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    ConvTranspose2D,
    with_rq!(
        "const C: usize = N / K;
static F: [[[[i8; C]; 1]; K]; 1] = [[[[-128; C]; 1]; K]; 1];
static I: [[[i8; C]; 1]; K] = [[[-128; C]; 1]; K];
let c: QConvTranspose2D<'_, C, K, 1, 1, 1, 1, { K - 1 }> = QConvTranspose2D {
    weights: &F, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
// With a stride, an output sums only the kernel taps that land on it: twice
// the kernel at stride 2 is the same sum.
sum_limit!(
    ConvTranspose2DStride2,
    with_rq!(
        "const C: usize = N / K;
const KH: usize = 2 * K;
static F: [[[[i8; C]; 1]; KH]; 1] = [[[[-128; C]; 1]; KH]; 1];
static I: [[[i8; C]; 1]; K] = [[[-128; C]; 1]; K];
let c: QConvTranspose2D<'_, C, KH, 1, 1, 2, 1, { KH - 2 }> = QConvTranspose2D {
    weights: &F, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
/// One palette entry, -128, that every index of 0 names.
macro_rules! with_palette {
    ($code:expr) => {
        with_rq!(concat!(
            "const PACKED: usize = palette_packed_bytes(N, 1);
static INDICES: [u8; PACKED] = [0; PACKED];
let weights = Palette::<'_, 1, PACKED> {
    indices: &INDICES, values: &[-128, 0], table_stride: 2, per_channel: false,
};
",
            $code
        ))
    };
}
sum_limit!(
    DensePalettized,
    with_palette!(
        "let d: QDensePalettized<'_, N, 1, 1, PACKED> = QDensePalettized {
    weights, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [0; 1];
d.forward(&X, &mut y);
assert_eq!(y, [127]);"
    )
);
sum_limit!(
    Conv2DPalettized,
    with_palette!(
        "const C: usize = N / K;
static I: [[[i8; C]; 1]; K] = [[[-128; C]; 1]; K];
let c: QConv2DPalettized<'_, C, K, 1, 1, 1, PACKED> = QConv2DPalettized {
    weights, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    DepthwisePalettized,
    with_palette!(
        "const C: usize = N / K;
static I: [[[i8; 1]; C]; K] = [[[-128; 1]; C]; K];
let c: QDepthwiseConv2DPalettized<'_, 1, K, C, 1, PACKED> = QDepthwiseConv2DPalettized {
    weights, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    LstmCell,
    with_rq!(
        "static WI: [[[i8; N]; 1]; 4] = [[[-128; N]; 1]; 4];
// The table keeps its index's sign: 127 for a positive sum, -128 otherwise.
let mut lut = [-128i8; LUT_SIZE];
lut[128..].fill(127);
let cell: QLstmCell<'_, N, 1> = QLstmCell {
    input_weights: &WI, recurrent_weights: &[[[0]]; 4], biases: &[[0]; 4],
    input_zero_point: 127, hidden_zero_point: 0, cell_zero_point: 0,
params: LstmParams {
    input_to_lut_multiplier: [1 << 30; 4], input_to_lut_shift: [0; 4],
    recurrent_to_lut_multiplier: [0; 4], recurrent_to_lut_shift: [0; 4],
    f_times_c_multiplier: 1 << 30, f_times_c_shift: 0,
    i_times_g_multiplier: 1 << 30, i_times_g_shift: 0,
    cell_to_tanh_multiplier: 1 << 30, cell_to_tanh_shift: 0,
    output_multiplier: RQ.multiplier, output_shift: RQ.shift,},
    sigmoid_lut: &lut, tanh_lut: &lut, cell_qmin: -128, cell_qmax: 127, tanh_cell_lut: &lut,
    output_qmin: -128, output_qmax: 127,
};
let (mut h, mut c) = ([0i8; 1], [0i8; 1]);
cell.step(&X, &mut h, &mut c);
assert_eq!((h, c), ([127], [127]));"
    )
);
sum_limit!(
    GruCell,
    with_rq!(
        "static WI: [[[i8; N]; 1]; 3] = [[[-128; N]; 1]; 3];
let mut lut = [-128i8; LUT_SIZE];
lut[128..].fill(127);
let cell: QGruCell<'_, N, 1> = QGruCell {
    input_weights: &WI, recurrent_weights: &[[[0]]; 3], biases: &[[0]; 3],
    input_zero_point: 127, hidden_zero_point: 0,
params: GruParams {
    input_to_lut_multiplier: [1 << 30; 3], input_to_lut_shift: [0; 3],
    recurrent_to_lut_multiplier: [0; 3], recurrent_to_lut_shift: [0; 3], r_times_h_multiplier: 1 << 30, r_times_h_shift: 0,
    one_minus_z_times_n_multiplier: 1 << 30, one_minus_z_times_n_shift: 0,
    z_times_h_multiplier: 1 << 30, z_times_h_shift: 0,},
    sigmoid_lut: &lut, tanh_lut: &lut, output_qmin: -128, output_qmax: 127,
};
let mut h = [100i8; 1];
cell.step(&X, &mut h);
assert_eq!(h, [127]); // the update gate is open: the old state stays"
    )
);
sum_limit!(
    LstmSequence,
    with_rq!(
        "static WI: [[[i8; N]; 1]; 4] = [[[-128; N]; 1]; 4];
let lstm: QLstmSequence<'_, N, 1> = QLstmSequence {
    input_weights: &WI, recurrent_weights: &[[[0]]; 4], biases: &[[0]; 4],
    input_zero_point: 127, hidden_zero_point: 0,
    input_multipliers: [1 << 30; 4], input_shifts: [0; 4],
    recurrent_multipliers: [0; 4], recurrent_shifts: [0; 4],
    forget_cell_multiplier: 1 << 30, forget_cell_shift: 14,
    input_cell_multiplier: 1 << 30, input_cell_shift: 14,
    cell_tanh_multiplier: 1, cell_tanh_shift: 0,
    output_multiplier: 1 << 30, output_shift: 0, cell_clip: 0,
};
let (mut h, mut c) = ([0i8; 1], [0i16; 1]);
lstm.step(&X, &mut h, &mut c);
assert_eq!(h, [127]);"
    )
);
sum_limit!(
    Svdf,
    with_rq!(
        "let svdf = QSvdf::<i16, N, 1, 1, 1, 1> {
    feature_weights: core::array::from_ref(&W), time_weights: &[[1]], biases: &[0],
    input_zero_point: 127, state_zero_point: 0, output_zero_point: 0,
    feature_multiplier: 1 << 30, feature_shift: 0, output_multiplier: 1 << 30, output_shift: 0,
};
let (mut state, mut y) = ([[0i16; 1]; 1], [0i8; 1]);
svdf.step(&X, &mut state, &mut y);
assert_eq!((state, y), ([[32767]], [127]));"
    )
);
// Every attention layer projects its rows through the same function.
sum_limit!(
    Attention,
    with_rq!(
        "static WQKV: [[[i8; 1]; N]; 3] = [[[-128; 1]; N]; 3];
let a: QAttention1D<'_, 1, N, 1> = QAttention1D {
    weights: &WQKV, biases: None, input_zero_point: 127,
    q_zero_point: 0, k_zero_point: 0, v_zero_point: 0, kv_zero_point: 0,
    q_requantizer: RQ, k_requantizer: RQ, v_requantizer: RQ, kv_requantizer: RQ,
    output_requantizer: RQ,
};
let (mut y, mut scratch) = ([[0i8; 1]; 1], QAttentionScratch::new());
a.forward(&[X], &mut scratch, &mut y);
assert_eq!((scratch.q, y), ([[127]], [[127]]));"
    )
);
sum_limit!(
    Conv2DInt4,
    with_rq!(
        "const C: usize = N / K;
const PACKED: usize = (K * C).div_ceil(2);
static F: [u8; PACKED] = [0x88; PACKED]; // every weight is -8
static I: [[[i8; C]; 1]; K] = [[[-128; C]; 1]; K];
let c: QConv2DInt4<'_, C, K, 1, 1, PACKED> = QConv2DInt4 {
    weights: &F, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);
sum_limit!(
    DepthwiseInt4,
    with_rq!(
        "const C: usize = N / K;
const PACKED: usize = (K * C).div_ceil(2);
static F: [u8; PACKED] = [0x88; PACKED];
static I: [[[i8; 1]; C]; K] = [[[-128; 1]; C]; K];
let c: QDepthwiseConv2DInt4<'_, 1, K, C, PACKED> = QDepthwiseConv2DInt4 {
    weights: &F, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [[[0i8; 1]; 1]; 1];
c.forward(&I, &mut y);
assert_eq!(y, [[[127]]]);"
    )
);

macro_rules! dense_int4_limit {
    ($n:literal, $fence:literal) => {
        concat!(
            "```",
            $fence,
            "\nconst N: usize = ",
            $n,
            ";\n",
            "use tinymind::int8::*;
const PACKED: usize = N.div_ceil(2);
const RQ: Requantizer = Requantizer {
    multiplier: 1 << 30, shift: 0, zero_point: 0, qmin: -128, qmax: 127,
};
static W: [u8; PACKED] = [0x88; PACKED];
static X: [i8; N] = [-128; N];
let d: QDenseInt4<'_, N, 1, PACKED> = QDenseInt4 {
    weights: &W, biases: None, input_zero_point: 127, requantizers: &[RQ],
};
let mut y = [0; 1];
d.forward(&X, &mut y);
assert_eq!(y, [127]);\n```"
        )
    };
}
/// A dense layer never unpacks its weights, so its limit is the int4 one:
/// fewer than 2^20 inputs.
#[doc = dense_int4_limit!("(1 << 20) - 1", "")]
#[doc = dense_int4_limit!("1 << 20", "compile_fail")]
#[allow(dead_code)]
struct DenseInt4;

macro_rules! sampled_pixels_limit {
    ($type:literal, $rows:literal, $step:literal, $new:literal, $fence:literal) => {
        concat!(
            "```",
            $fence,
            "\nuse tinymind::int8::*;
const RQ: Requantizer = Requantizer {
    multiplier: 1 << 30, shift: 0, zero_point: 0, qmin: -128, qmax: 127,
};
static TARGETS: QTtaTargets<1> = QTtaTargets::new();
let _ = ",
            $type,
            "::<1, 65536, ",
            $rows,
            ", ",
            $step,
            ">::",
            $new,
            ";\n```"
        )
    };
}
/// Test-time adaptation samples at most 2^31 output pixels, so that the sum of
/// their deviations fits an `i64`.
#[cfg(target_pointer_width = "64")]
#[doc = sampled_pixels_limit!("QTtaCalibrator", "32768", "1", "new()", "")]
#[doc = sampled_pixels_limit!("QTtaCalibrator", "32769", "2", "new()", "")]
#[doc = sampled_pixels_limit!("QTtaCalibrator", "32769", "1", "new()", "compile_fail")]
#[doc = sampled_pixels_limit!("QTtaAdapter", "32768", "1", "new(&[RQ], None, &TARGETS, 7)", "")]
#[doc = sampled_pixels_limit!("QTtaAdapter", "32769", "1", "new(&[RQ], None, &TARGETS, 7)", "compile_fail")]
#[allow(dead_code)]
struct TtaSamples;

macro_rules! class_limit {
    ($name:ident, $code:expr, $most:literal, $past:literal) => {
        #[doc = concat!("```\nconst C: usize = ", $most, ";\n", $code, "\n```")]
        #[doc = concat!("```compile_fail,E0080\nconst C: usize = ", $past, ";\n", $code, "\n```")]
        #[allow(dead_code)]
        struct $name;
    };
}
// Taking a function's address is enough to check it, so no tensor of that size
// is made. Class indices are 16-bit here, and 32-bit in the detection decoder.
class_limit!(
    TemporalClasses,
    "let _ = tinymind::int8::uncertainty::QTemporalUncertainty::<C, 1>::new as *const ();",
    "65536",
    "65537"
);
class_limit!(
    DetectionClasses,
    "let _ = tinymind::int8::detection::QDetectionPostProcess::<'_, 1, C, C, 1, false>::forward as *const ();",
    "1 << 31",
    "(1 << 31) + 1"
);
// The regular form numbers every class score of every box.
class_limit!(
    RegularDetectionScores,
    "let _ = tinymind::int8::detection::QDetectionPostProcess::<'_, 4, C, C, 1, true>::forward as *const ();",
    "1 << 30",
    "(1 << 30) + 1"
);

/// A padded pool over a map without rows or columns would have windows that hold
/// no input tap. The smallest input, one row or one column, still compiles.
macro_rules! pool_needs_pixels {
    ($name:ident, $pool:literal, $pass:literal) => {
        #[doc = concat!("```\nlet _ = tinymind::", $pool, "::<2, 2, 1, 1, 1, 1, 0, 0>::", $pass, "1, 2, 1, 2, 1> as *const ();\n```")]
        #[doc = concat!("```compile_fail,E0080\nlet _ = tinymind::", $pool, "::<2, 2, 1, 1, 1, 1, 0, 0>::", $pass, "0, 2, 1, 1, 1> as *const ();\n```")]
        #[doc = concat!("```\nlet _ = tinymind::", $pool, "::<2, 2, 1, 1, 0, 0, 1, 1>::", $pass, "2, 1, 1, 1, 2> as *const ();\n```")]
        #[doc = concat!("```compile_fail,E0080\nlet _ = tinymind::", $pool, "::<2, 2, 1, 1, 0, 0, 1, 1>::", $pass, "2, 0, 1, 1, 1> as *const ();\n```")]
        #[allow(dead_code)]
        struct $name;
    };
}
pool_needs_pixels!(MaxPool, "int8::QMaxPool2D", "forward::<");
pool_needs_pixels!(AvgPool, "int8::QAvgPool2D", "forward::<");
pool_needs_pixels!(MaxPool16, "int16x8::QMaxPool2D", "forward::<");
pool_needs_pixels!(AvgPool16, "int16x8::QAvgPool2D", "forward::<");
pool_needs_pixels!(MaxPoolTraining, "int8::QMaxPool2D", "input_deltas::<f32, ");
pool_needs_pixels!(AvgPoolTraining, "int8::QAvgPool2D", "input_deltas::<f32, ");
