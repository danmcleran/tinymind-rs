// The TFLite sequence layers, QLstmSequence and QSvdf (int8 and int16
// state), against tinymind (C++)'s QLSTMSequence and QSVDF.
// tests/golden/sequence/stdout.txt is the output of
// scripts/cpp/sequence_sweep.cpp, which draws the same parameters, states and
// inputs from the same generator, in the same order;
// scripts/compare-with-cpp.sh rebuilds it and checks the golden is current.
// See that program for what the cases cover.

use std::collections::HashSet;
use std::fmt::Write as _;

use tinymind::int8::{QLstmSequence, QSvdf, SvdfState};

struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn draw(&mut self, n: u32) -> u32 {
        (self.next_u32() >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
    fn multiplier(&mut self) -> i32 {
        ((1u32 << 30) + (self.draw(1 << 24) << 6)) as i32
    }
}

const FNV: u32 = 0x811C_9DC5;

fn fnv_bytes(mut h: u32, bytes: impl IntoIterator<Item = u8>) -> u32 {
    for b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn fnv8(h: u32, v: &[i8]) -> u32 {
    fnv_bytes(h, v.iter().map(|&x| x as u8))
}

fn fnv16(h: u32, v: &[i16]) -> u32 {
    fnv_bytes(h, v.iter().flat_map(|&x| x.to_le_bytes()))
}

/// Distinct output values seen, to show the cases are not saturated.
#[derive(Default)]
struct Seen(HashSet<i8>);

fn lstm_case<const I: usize, const H: usize, const T: usize>(
    rng: &mut Rng,
    out: &mut String,
    seen: &mut Seen,
    label: &str,
    trial: i32,
) {
    let mut wx = [[[0i8; I]; H]; 4];
    let mut wh = [[[0i8; H]; H]; 4];
    let mut b = [[0i32; H]; 4];
    for w in wx.as_flattened_mut().as_flattened_mut() {
        *w = rng.range(-127, 127) as i8;
    }
    for w in wh.as_flattened_mut().as_flattened_mut() {
        *w = rng.range(-127, 127) as i8;
    }
    for v in b.as_flattened_mut() {
        *v = rng.range(-20000, 20000);
    }
    let input_zero_point = rng.range(-128, 127) as i8;
    let hidden_zero_point = rng.range(-128, 127) as i8;
    let mut input_multipliers = [0; 4];
    let mut input_shifts = [0; 4];
    let mut recurrent_multipliers = [0; 4];
    let mut recurrent_shifts = [0; 4];
    for g in 0..4 {
        input_multipliers[g] = rng.multiplier();
        input_shifts[g] = rng.range(-1, 5);
        recurrent_multipliers[g] = rng.multiplier();
        recurrent_shifts[g] = rng.range(-1, 5);
    }
    let p = rng.range(-15, -9);
    let forget_cell_multiplier = rng.multiplier();
    let forget_cell_shift = 14 + rng.range(0, 1);
    let input_cell_multiplier = rng.multiplier();
    let input_cell_shift = 29 + p + rng.range(0, 1);
    let left = 12 + p;
    let (cell_tanh_multiplier, cell_tanh_shift) = if left >= 0 {
        (3 << left, 0)
    } else {
        (3, -left)
    };
    let output_multiplier = rng.multiplier();
    let output_shift = rng.range(21, 24);
    let cell_clip = if trial == 1 {
        rng.range(1000, 20000)
    } else {
        0
    };
    let layer = QLstmSequence::<I, H> {
        input_weights: &wx,
        recurrent_weights: &wh,
        biases: &b,
        input_zero_point,
        hidden_zero_point,
        input_multipliers,
        input_shifts,
        recurrent_multipliers,
        recurrent_shifts,
        forget_cell_multiplier,
        forget_cell_shift,
        input_cell_multiplier,
        input_cell_shift,
        cell_tanh_multiplier,
        cell_tanh_shift,
        output_multiplier,
        output_shift,
        cell_clip,
    };

    let mut x = [[0i8; I]; T];
    for v in x.as_flattened_mut() {
        *v = rng.range(-128, 127) as i8;
    }
    let mut y = [[0i8; H]; T];
    layer.forward(&x, &mut y);
    seen.0.extend(y.as_flattened());

    write!(
        out,
        "lstm {label} trial={trial} in={I} hid={H} t={T} xzp={input_zero_point} hzp={hidden_zero_point}"
    )
    .unwrap();
    for g in 0..4 {
        write!(
            out,
            " g{g}={}/{},{}/{}",
            input_multipliers[g], input_shifts[g], recurrent_multipliers[g], recurrent_shifts[g]
        )
        .unwrap();
    }
    write!(
        out,
        " fc={forget_cell_multiplier}/{forget_cell_shift} ic={input_cell_multiplier}/{input_cell_shift} \
         tanh={cell_tanh_multiplier}/{cell_tanh_shift} out={output_multiplier}/{output_shift} \
         clip={cell_clip} forward={:08x}",
        fnv8(FNV, y.as_flattened())
    )
    .unwrap();

    let mut hidden = [0i8; H];
    let mut cell = [0i16; H];
    for h in 0..H {
        hidden[h] = rng.range(-128, 127) as i8;
        cell[h] = rng.range(-32768, 32767) as i16;
    }
    for x in &x {
        layer.step(x, &mut hidden, &mut cell);
        seen.0.extend(hidden);
        write!(out, " {:08x}", fnv16(fnv8(FNV, &hidden), &cell)).unwrap();
    }
    out.push('\n');
}

/// An SVDF state type's draws and hash.
trait State: SvdfState + Default {
    const WIDE: bool;
    fn from_i32(v: i32) -> Self;
    fn hash(h: u32, v: &[Self]) -> u32;
}

impl State for i8 {
    const WIDE: bool = false;
    fn from_i32(v: i32) -> Self {
        v as i8
    }
    fn hash(h: u32, v: &[Self]) -> u32 {
        fnv8(h, v)
    }
}

impl State for i16 {
    const WIDE: bool = true;
    fn from_i32(v: i32) -> Self {
        v as i16
    }
    fn hash(h: u32, v: &[Self]) -> u32 {
        fnv16(h, v)
    }
}

fn svdf_case<
    S: State,
    const I: usize,
    const U: usize,
    const R: usize,
    const M: usize,
    const F: usize,
>(
    rng: &mut Rng,
    out: &mut String,
    seen: &mut Seen,
    label: &str,
    trial: i32,
) {
    let wide = S::WIDE;
    let mut wf = [[0i8; I]; F];
    let mut wt = [[S::default(); M]; F];
    let mut b = [0i32; U];
    for w in wf.as_flattened_mut() {
        *w = rng.range(-127, 127) as i8;
    }
    for w in wt.as_flattened_mut() {
        *w = S::from_i32(if wide {
            rng.range(-2047, 2047)
        } else {
            rng.range(-127, 127)
        });
    }
    for v in &mut b {
        *v = rng.range(-50000, 50000);
    }
    let input_zero_point = rng.range(-128, 127) as i8;
    let state_zero_point = if wide { 0 } else { rng.range(-40, 40) };
    let output_zero_point = rng.range(-128, 127) as i8;
    let feature_multiplier = rng.multiplier();
    let feature_shift = if wide {
        rng.range(-1, 4)
    } else {
        rng.range(5, 10)
    };
    let output_multiplier = rng.multiplier();
    let output_shift = if wide {
        rng.range(16, 21)
    } else {
        rng.range(4, 9)
    };
    let layer = QSvdf::<S, I, U, R, M, F> {
        feature_weights: &wf,
        time_weights: &wt,
        biases: &b,
        input_zero_point,
        state_zero_point,
        output_zero_point,
        feature_multiplier,
        feature_shift,
        output_multiplier,
        output_shift,
    };

    let mut state = [[S::default(); M]; F];
    if trial == 0 {
        layer.reset(&mut state);
    } else {
        for v in state.as_flattened_mut() {
            *v = S::from_i32(if wide {
                rng.range(-32768, 32767)
            } else {
                rng.range(-128, 127)
            });
        }
    }
    write!(
        out,
        "svdf {label} trial={trial} state={} in={I} units={U} rank={R} memory={M} xzp={input_zero_point} \
         szp={state_zero_point} yzp={output_zero_point} feature={feature_multiplier}/{feature_shift} \
         out={output_multiplier}/{output_shift}",
        if wide { 16 } else { 8 }
    )
    .unwrap();
    let mut x = [0i8; I];
    let mut y = [0i8; U];
    for _ in 0..20 {
        for v in &mut x {
            *v = rng.range(-128, 127) as i8;
        }
        layer.forward(&x, &mut state, &mut y);
        seen.0.extend(y);
        write!(out, " {:08x}", S::hash(fnv8(FNV, &y), state.as_flattened())).unwrap();
    }
    out.push('\n');
}

#[test]
fn sequence_layers_match_the_cpp_sweep() {
    let mut rng = Rng(0x5EED_0024);
    let mut out = String::new();
    let mut lstm = Seen::default();
    let mut svdf = Seen::default();
    for trial in 0..3 {
        lstm_case::<1, 1, 8>(&mut rng, &mut out, &mut lstm, "1x1", trial);
        lstm_case::<3, 4, 16>(&mut rng, &mut out, &mut lstm, "3x4", trial);
        lstm_case::<6, 10, 12>(&mut rng, &mut out, &mut lstm, "6x10", trial);
        lstm_case::<10, 8, 10>(&mut rng, &mut out, &mut lstm, "10x8", trial);
        lstm_case::<16, 16, 6>(&mut rng, &mut out, &mut lstm, "16x16", trial);
    }
    for trial in 0..2 {
        svdf_case::<i16, 1, 1, 1, 1, 1>(&mut rng, &mut out, &mut svdf, "1x1x1x1", trial);
        svdf_case::<i16, 12, 5, 2, 6, 10>(&mut rng, &mut out, &mut svdf, "12x5x2x6", trial);
        svdf_case::<i16, 40, 8, 1, 8, 8>(&mut rng, &mut out, &mut svdf, "40x8x1x8", trial);
        svdf_case::<i8, 1, 1, 1, 1, 1>(&mut rng, &mut out, &mut svdf, "1x1x1x1", trial);
        svdf_case::<i8, 12, 5, 2, 6, 10>(&mut rng, &mut out, &mut svdf, "12x5x2x6", trial);
        svdf_case::<i8, 40, 8, 1, 8, 8>(&mut rng, &mut out, &mut svdf, "40x8x1x8", trial);
        svdf_case::<i8, 7, 3, 3, 4, 9>(&mut rng, &mut out, &mut svdf, "7x3x3x4", trial);
    }
    // Outputs that barely move would prove little.
    assert!(
        lstm.0.len() > 150,
        "LSTM outputs take {} values",
        lstm.0.len()
    );
    assert!(
        svdf.0.len() > 150,
        "SVDF outputs take {} values",
        svdf.0.len()
    );

    let golden = include_str!("golden/sequence/stdout.txt");
    for (k, (got, want)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "line {}", k + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count());
}
