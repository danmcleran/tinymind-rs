//! Run-time parameters far outside what a converted model holds: biases,
//! offsets and zero points at the ends of their types. Every layer must give
//! the output of the exact sum, held at the ends of the accumulator, never a
//! wrapped one. The references here add up in `i64` or `i128`.

use tinymind::Q8_8;
use tinymind::int8::Multiplier;
use tinymind::int8::bridge::{
    AffineToQValueIntParams, QValueToAffineIntParams, affine_to_qvalue_int, quantize_by_reciprocal,
    qvalue_to_affine_int,
};
use tinymind::int8::uncertainty::{
    QTemporalScores, QTemporalUncertainty, cosine_drift_q16, jensen_shannon_q16,
};
use tinymind::int8::*;
use tinymind::int16x8;
use tinymind::int16x8::InputRescale;

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }

    fn int8(&mut self) -> i8 {
        self.next() as i8
    }

    /// Mostly the ends of the `i8` range, so that sums get large.
    fn large_int8(&mut self) -> i8 {
        match self.next() % 4 {
            0 => 127,
            1 | 2 => -128,
            _ => self.int8(),
        }
    }

    /// A bias near one end of `i32`, near the headroom that a sum of `n`
    /// products needs, or anywhere.
    fn bias(&mut self, n: usize) -> i32 {
        let near = (self.next() % 5) as i32 - 2;
        let headroom = i32::MAX - (n * 128 * 255) as i32;
        match self.next() % 5 {
            0 => i32::MAX - near.abs(),
            1 => i32::MIN + near.abs(),
            2 => headroom + near,
            3 => -(headroom + near),
            _ => (self.next() << 8) as i32,
        }
    }

    /// A scale that keeps an accumulator's top byte, so a wrapped sum has the
    /// wrong sign. A zero point of 100 at shift 24 has no prepared form, so
    /// the layers' general paths run too.
    fn requantizer(&mut self) -> Requantizer {
        let (shift, zero_point) = match self.next() % 4 {
            0 => (24, 100),
            1 => (0, 3),
            2 => (22, 0),
            _ => (23, -1),
        };
        Requantizer {
            multiplier: 1 << 30,
            shift,
            zero_point,
            qmin: -128,
            qmax: 127,
        }
    }
}

/// What `run` writes, into an array that is not zero: a layer must not read its output.
fn output<T: Copy + From<i8>, const N: usize>(run: impl FnOnce(&mut [T; N])) -> [T; N] {
    let mut output = [T::from(0x55); N];
    run(&mut output);
    output
}

/// `sum` held at the ends of `i32`, and whether it had to be.
fn held(sum: i64) -> (i32, bool) {
    let v = sum.clamp(i32::MIN.into(), i32::MAX.into());
    (v as i32, v != sum)
}

/// The exact convolution; also counts the sums that left the `i32` range.
fn conv_reference<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const H: usize,
    const W: usize,
    const OH: usize,
    const OW: usize,
>(
    input: &[[[i8; C]; W]; H],
    weights: &[[[[i8; C]; KW]; KH]; F],
    biases: &[i32; F],
    zp: i8,
    rqs: &[Requantizer; F],
    pad: usize,
    left_range: &mut u32,
) -> [[[i8; F]; OW]; OH] {
    let mut out = [[[0x55i8; F]; OW]; OH];
    for (oh, row) in out.iter_mut().enumerate() {
        for (ow, pixel) in row.iter_mut().enumerate() {
            for (f, y) in pixel.iter_mut().enumerate() {
                let mut sum = i64::from(biases[f]);
                for (kh, taps) in weights[f].iter().enumerate() {
                    for (kw, w) in taps.iter().enumerate() {
                        let (Some(r), Some(c)) =
                            ((oh + kh).checked_sub(pad), (ow + kw).checked_sub(pad))
                        else {
                            continue;
                        };
                        if let Some(x) = input.get(r).and_then(|r| r.get(c)) {
                            for (&x, &w) in x.iter().zip(w) {
                                sum += (i64::from(x) - i64::from(zp)) * i64::from(w);
                            }
                        }
                    }
                }
                let (sum, held) = held(sum);
                *left_range += u32::from(held);
                *y = rqs[f].apply(sum);
            }
        }
    }
    out
}

/// OHWI weights.
type Weights<const C: usize, const KH: usize, const KW: usize, const F: usize> =
    [[[[i8; C]; KW]; KH]; F];

/// Random weights, with biases for sums of that length, requantizers and an
/// input zero point.
fn filters<const C: usize, const KH: usize, const KW: usize, const F: usize>(
    rng: &mut Lcg,
) -> (Weights<C, KH, KW, F>, [i32; F], [Requantizer; F], i8) {
    // A filter of one sign, often: its sums then reach their largest.
    let weights = core::array::from_fn(|_| {
        let same = rng.next() % 2 == 0;
        let w = rng.large_int8();
        core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                core::array::from_fn(|_| if same { w } else { rng.large_int8() })
            })
        })
    });
    let zp = rng.large_int8();
    (
        weights,
        core::array::from_fn(|_| rng.bias(KH * KW * C)),
        core::array::from_fn(|_| rng.requantizer()),
        zp,
    )
}

fn map<const C: usize, const W: usize, const H: usize>(rng: &mut Lcg) -> [[[i8; C]; W]; H] {
    let same = rng.next() % 2 == 0;
    let v = rng.large_int8();
    core::array::from_fn(|_| {
        core::array::from_fn(|_| core::array::from_fn(|_| if same { v } else { rng.large_int8() }))
    })
}

/// One convolution shape over a 4 x 4 input: the per-tensor and per-channel
/// layers, the general one and the palettized and int4 ones it equals.
fn check_conv<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const F: usize,
    const PAD: usize,
    const OH: usize,
    const OW: usize,
>(
    rng: &mut Lcg,
) {
    let mut left_range = 0;
    for _ in 0..200 {
        let (weights, biases, rqs, zp) = filters::<C, KH, KW, F>(rng);
        let input = map::<C, 4, 4>(rng);
        let want: [[[i8; F]; OW]; OH] =
            conv_reference(&input, &weights, &biases, zp, &rqs, PAD, &mut left_range);
        let mut got = [[[0i8; F]; OW]; OH];
        QConv2DPerChannel::<C, KH, KW, F, 1, 1, PAD, PAD, PAD, PAD> {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: zp,
            requantizers: &rqs,
        }
        .forward(&input, &mut got);
        assert_eq!(got, want, "QConv2DPerChannel");
        QConv2DGeneral::<C, KH, KW, F, 1, 1, PAD, PAD, PAD, PAD> {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: zp,
            requantizers: &rqs,
        }
        .forward(&input, &mut got);
        assert_eq!(got, want, "QConv2DGeneral");

        let rqs = [rqs[0]; F];
        let want = conv_reference(&input, &weights, &biases, zp, &rqs, PAD, &mut left_range);
        QConv2D::<C, KH, KW, F, 1, 1, PAD, PAD, PAD, PAD> {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: zp,
            requantizer: rqs[0],
        }
        .forward(&input, &mut got);
        assert_eq!(got, want, "QConv2D");
    }
    assert!(left_range > 100, "{left_range} sums left the range");
}

#[test]
fn convolutions() {
    let mut rng = Lcg(1);
    check_conv::<1, 3, 3, 3, 0, 2, 2>(&mut rng); // gathered windows, odd filters
    check_conv::<1, 3, 3, 2, 1, 4, 4>(&mut rng);
    check_conv::<3, 3, 3, 2, 0, 2, 2>(&mut rng); // 16-bit band
    check_conv::<3, 3, 3, 2, 1, 4, 4>(&mut rng);
    check_conv::<5, 1, 1, 3, 0, 4, 4>(&mut rng);
}

fn check_pointwise<const C: usize, const F: usize, const H: usize, const W: usize>(rng: &mut Lcg) {
    let mut left_range = 0;
    for _ in 0..200 {
        let (weights, biases, rqs, zp) = filters::<C, 1, 1, F>(rng);
        let input = map::<C, W, H>(rng);
        let rows: [[i8; C]; F] = core::array::from_fn(|f| weights[f][0][0]);
        let want: [[[i8; F]; W]; H] =
            conv_reference(&input, &weights, &biases, zp, &rqs, 0, &mut left_range);
        let mut got = [[[0i8; F]; W]; H];
        QPointwiseConv2DPerChannel {
            weights: &rows,
            biases: Some(&biases),
            input_zero_point: zp,
            requantizers: &rqs,
        }
        .forward(&input, &mut got);
        assert_eq!(got, want, "QPointwiseConv2DPerChannel");
        if H * W == 1 {
            let got = output(|y| {
                QDensePerChannel {
                    weights: &rows,
                    biases: Some(&biases),
                    input_zero_point: zp,
                    requantizers: &rqs,
                }
                .forward(&input[0][0], y)
            });
            assert_eq!(got, want[0][0], "QDensePerChannel");
        }
        let rqs = [rqs[0]; F];
        let want = conv_reference(&input, &weights, &biases, zp, &rqs, 0, &mut left_range);
        QPointwiseConv2D {
            weights: &rows,
            biases: Some(&biases),
            input_zero_point: zp,
            requantizer: rqs[0],
        }
        .forward(&input, &mut got);
        assert_eq!(got, want, "QPointwiseConv2D");
        if H * W == 1 {
            let got = output(|y| {
                QDense {
                    weights: &rows,
                    biases: Some(&biases),
                    input_zero_point: zp,
                    requantizer: rqs[0],
                }
                .forward(&input[0][0], y)
            });
            assert_eq!(got, want[0][0], "QDense");
        }
    }
    assert!(left_range > 100, "{left_range} sums left the range");
}

#[test]
fn dense_and_pointwise() {
    let mut rng = Lcg(2);
    check_pointwise::<4, 6, 1, 1>(&mut rng); // one row at a time
    check_pointwise::<20, 6, 1, 1>(&mut rng); // dense: four rows at a time
    check_pointwise::<40, 6, 1, 1>(&mut rng); // pointwise too
    check_pointwise::<4, 3, 3, 3>(&mut rng); // one filter at a time, odd pixels
    check_pointwise::<40, 5, 3, 3>(&mut rng); // filters in pairs
}

fn check_depthwise<
    const C: usize,
    const KH: usize,
    const KW: usize,
    const PAD: usize,
    const OH: usize,
    const OW: usize,
>(
    rng: &mut Lcg,
) {
    let mut left_range = 0;
    for _ in 0..200 {
        let (weights, biases, rqs, zp) = filters::<1, KH, KW, C>(rng);
        let input = map::<C, 4, 4>(rng);
        let taps: [[[i8; KW]; KH]; C] = weights.map(|k| k.map(|r| r.map(|t| t[0])));
        let mut got = [[[0i8; C]; OW]; OH];
        QDepthwiseConv2D::<C, KH, KW, 1, 1, PAD, PAD, PAD, PAD> {
            weights: &taps,
            biases: Some(&biases),
            input_zero_point: zp,
            requantizers: &rqs,
        }
        .forward(&input, &mut got);
        for c in 0..C {
            let plane: [[[i8; 1]; 4]; 4] = input.map(|r| r.map(|p| [p[c]]));
            let want: [[[i8; 1]; OW]; OH] = conv_reference(
                &plane,
                &[weights[c]],
                &[biases[c]],
                zp,
                &[rqs[c]],
                PAD,
                &mut left_range,
            );
            assert_eq!(got.map(|r| r.map(|p| [p[c]])), want, "channel {c}");
        }
    }
    assert!(left_range > 100, "{left_range} sums left the range");
}

#[test]
fn depthwise() {
    let mut rng = Lcg(3);
    check_depthwise::<3, 3, 3, 0, 2, 2>(&mut rng);
    check_depthwise::<3, 3, 3, 1, 4, 4>(&mut rng);
    check_depthwise::<3, 4, 4, 0, 1, 1>(&mut rng); // one output pixel
}

#[test]
fn transposed() {
    let mut rng = Lcg(4);
    let mut left_range = 0;
    for _ in 0..200 {
        let (weights, biases, rqs, zp) = filters::<2, 3, 3, 2>(&mut rng);
        let input = map::<2, 3, 3>(&mut rng);
        let mut sums = [[biases.map(i64::from); 7]; 7];
        for (iy, row) in input.iter().enumerate() {
            for (ix, x) in row.iter().enumerate() {
                for (f, filter) in weights.iter().enumerate() {
                    for (ky, taps) in filter.iter().enumerate() {
                        for (kx, w) in taps.iter().enumerate() {
                            for (&x, &w) in x.iter().zip(w) {
                                sums[2 * iy + ky][2 * ix + kx][f] +=
                                    (i64::from(x) - i64::from(zp)) * i64::from(w);
                            }
                        }
                    }
                }
            }
        }
        let mut got = [[[0i8; 2]; 7]; 7];
        QConvTranspose2D::<2, 3, 3, 2, 2, 2> {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: zp,
            requantizers: &rqs,
        }
        .forward(&input, &mut got);
        for (got, sums) in got.iter().flatten().zip(sums.iter().flatten()) {
            for f in 0..2 {
                let (sum, held) = held(sums[f]);
                left_range += u32::from(held);
                assert_eq!(got[f], rqs[f].apply(sum));
            }
        }
    }
    assert!(left_range > 100, "{left_range} sums left the range");
}

/// The packed layers equal the `i8` ones, checked above, for any bias: the
/// small ones, which unpack their weights, and the large ones, which do not.
#[test]
fn palettized_and_int4() {
    fn check<
        const C: usize,
        const F: usize,
        const N: usize,
        const N3: usize,
        const P: usize,
        const P3: usize,
        const I: usize,
        const I3: usize,
    >(
        rng: &mut Lcg,
    ) {
        for _ in 0..60 {
            let (_, biases, rqs, zp) = filters::<C, 1, 1, F>(rng);
            // int4 values, two of them, so that one palette of one bit holds them.
            let values = [-8i8, 7];
            let same = (rng.next() % 3) as u8;
            let indices: [u8; N3] = core::array::from_fn(|_| match same {
                2 => (rng.next() % 2) as u8,
                s => s,
            });
            let flat = indices.map(|i| values[usize::from(i)]);
            let row = map::<C, 1, 1>(rng)[0][0];
            let palette: [u8; P] =
                pack_palette_indices::<1, N, P>(&core::array::from_fn(|k| indices[k]));
            let palette3: [u8; P3] = pack_palette_indices::<1, N3, P3>(&indices);
            let int4: [u8; I] = pack_int4::<N, I>(&core::array::from_fn(|k| flat[k]));
            let int4_3: [u8; I3] = pack_int4::<N3, I3>(&flat);
            fn table<'a, const P: usize>(
                indices: &'a [u8; P],
                values: &'a [i8],
            ) -> Palette<'a, 1, P> {
                Palette {
                    indices,
                    values,
                    table_stride: 2,
                    per_channel: false,
                }
            }
            let dense: [[i8; C]; F] =
                core::array::from_fn(|f| core::array::from_fn(|c| flat[f * C + c]));
            let want = output(|y| {
                QDensePerChannel {
                    weights: &dense,
                    biases: Some(&biases),
                    input_zero_point: zp,
                    requantizers: &rqs,
                }
                .forward(&row, y)
            });
            let got = output(|y| {
                QDensePalettized {
                    weights: table(&palette, &values),
                    biases: Some(&biases),
                    input_zero_point: zp,
                    requantizers: &rqs,
                }
                .forward(&row, y)
            });
            assert_eq!(got, want, "QDensePalettized");
            let got = output(|y| {
                QDenseInt4 {
                    weights: &int4,
                    biases: Some(&biases),
                    input_zero_point: zp,
                    requantizers: &rqs,
                }
                .forward(&row, y)
            });
            assert_eq!(got, want, "QDenseInt4");

            // A 3 x 1 kernel, padded.
            let input = map::<C, 2, 3>(rng);
            let conv: [[[[i8; C]; 1]; 3]; F] = core::array::from_fn(|f| {
                core::array::from_fn(|h| [core::array::from_fn(|c| flat[(f * 3 + h) * C + c])])
            });
            let (mut want, mut got) = ([[[0i8; F]; 2]; 3], [[[0i8; F]; 2]; 3]);
            QConv2DPerChannel::<C, 3, 1, F, 1, 1, 1, 1> {
                weights: &conv,
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            }
            .forward(&input, &mut want);
            QConv2DPalettized::<C, 3, 1, F, 1, P3, 1, 1, 1, 1> {
                weights: table(&palette3, &values),
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            }
            .forward(&input, &mut got);
            assert_eq!(got, want, "QConv2DPalettized");
            QConv2DInt4::<C, 3, 1, F, I3, 1, 1, 1, 1> {
                weights: &int4_3,
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            }
            .forward(&input, &mut got);
            assert_eq!(got, want, "QConv2DInt4");
        }
    }
    let mut rng = Lcg(5);
    check::<8, 2, 16, 48, 2, 6, 8, 24>(&mut rng);
    check::<1040, 2, 2080, 6240, 260, 780, 1040, 3120>(&mut rng);

    // Depthwise, 4 channels of 3 x 3 and 128 of 3 x 3 (1,152 weights).
    fn depthwise<const C: usize, const N: usize, const P: usize, const I: usize>(rng: &mut Lcg) {
        for _ in 0..60 {
            let (_, biases, rqs, zp) = filters::<1, 3, 3, C>(rng);
            let values = [-8i8, 7];
            let indices: [u8; N] = core::array::from_fn(|k| (k / 9 % 2) as u8);
            let flat = indices.map(|i| values[usize::from(i)]);
            let taps: [[[i8; 3]; 3]; C] = core::array::from_fn(|c| {
                core::array::from_fn(|h| core::array::from_fn(|w| flat[(c * 3 + h) * 3 + w]))
            });
            let input = map::<C, 3, 3>(rng);
            let (mut want, mut got) = ([[[0i8; C]; 3]; 3], [[[0i8; C]; 3]; 3]);
            QDepthwiseConv2D::<C, 3, 3, 1, 1, 1, 1, 1, 1> {
                weights: &taps,
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            }
            .forward(&input, &mut want);
            QDepthwiseConv2DPalettized::<C, 3, 3, 1, P, 1, 1, 1, 1, 1, 1> {
                weights: Palette {
                    indices: &pack_palette_indices::<1, N, P>(&indices),
                    values: &values,
                    table_stride: 2,
                    per_channel: false,
                },
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            }
            .forward(&input, &mut got);
            assert_eq!(got, want, "QDepthwiseConv2DPalettized");
            QDepthwiseConv2DInt4::<C, 3, 3, I, 1, 1, 1, 1, 1, 1> {
                weights: &pack_int4::<N, I>(&flat),
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            }
            .forward(&input, &mut got);
            assert_eq!(got, want, "QDepthwiseConv2DInt4");
        }
    }
    depthwise::<4, 36, 5, 18>(&mut rng);
    depthwise::<128, 1152, 144, 576>(&mut rng);
}

/// The attention layers' projections, through the key row that
/// [`QAttention1D`] leaves in its scratch.
#[test]
fn attention_projection() {
    let mut rng = Lcg(6);
    for _ in 0..500 {
        let (weights, biases, rqs, zp) = filters::<5, 1, 1, 9>(&mut rng);
        let x = map::<5, 1, 1>(&mut rng)[0][0];
        let w: [[[i8; 3]; 5]; 3] = core::array::from_fn(|m| {
            core::array::from_fn(|e| core::array::from_fn(|p| weights[m * 3 + p][0][0][e]))
        });
        let b: [[i32; 3]; 3] =
            core::array::from_fn(|m| core::array::from_fn(|p| biases[m * 3 + p]));
        let mut scratch = QAttentionScratch::<1, 3>::new();
        QAttention1D {
            weights: &w,
            biases: Some(&b),
            input_zero_point: zp,
            q_requantizer: rqs[0],
            k_requantizer: rqs[1],
            v_requantizer: rqs[2],
            kv_requantizer: rqs[3],
            output_requantizer: rqs[4],
        }
        .forward(&[x], &mut scratch, &mut [[0; 3]; 1]);
        let mut n = 0;
        for (m, row) in [scratch.q, scratch.k, scratch.v].iter().enumerate() {
            let rq = [rqs[m]; 3];
            let taps: [[[[i8; 5]; 1]; 1]; 3] = core::array::from_fn(|p| weights[m * 3 + p]);
            let want: [[[i8; 3]; 1]; 1] = conv_reference(&[[x]], &taps, &b[m], zp, &rq, 0, &mut n);
            assert_eq!(row, &want[0]);
        }
    }
}

/// Test-time adaptation samples the layers' own accumulators: a constant frame
/// gives each channel that accumulator as its mean.
#[test]
fn adaptation_statistics() {
    let mut rng = Lcg(8);
    let mut left_range = 0;
    for _ in 0..300 {
        let (weights, biases, rqs, zp) = filters::<3, 1, 1, 3>(&mut rng);
        let pixel = map::<3, 1, 1>(&mut rng)[0][0];
        let input = [[pixel; 2]; 2];
        let rows: [[i8; 3]; 3] = core::array::from_fn(|f| weights[f][0][0]);
        let column: [[[i8; 1]; 1]; 3] = core::array::from_fn(|c| [[rows[c][c]]]);
        let mean = |f: usize, taps: core::ops::Range<usize>, left_range: &mut u32| {
            let products =
                taps.map(|c| (i64::from(pixel[c]) - i64::from(zp)) * i64::from(rows[f][c]));
            let (sum, held) = held(i64::from(biases[f]) + products.sum::<i64>());
            *left_range += u32::from(held);
            i64::from(sum) << 16
        };
        let whole: [i64; 3] = core::array::from_fn(|f| mean(f, 0..3, &mut left_range));
        let single: [i64; 3] = core::array::from_fn(|f| mean(f, f..f + 1, &mut left_range));

        let mut conv = QTtaCalibrator::<3, 2, 2, 1>::new();
        conv.observe(
            &QConv2DPerChannel::<3, 1, 1, 3> {
                weights: &weights,
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            },
            &input,
        );
        assert_eq!(conv.targets.mean_q16, whole);
        let mut pointwise = QTtaCalibrator::<3, 2, 2, 1>::new();
        pointwise.observe(
            &QPointwiseConv2DPerChannel {
                weights: &rows,
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            },
            &input,
        );
        assert_eq!(pointwise.targets.mean_q16, whole);
        let mut depthwise = QTtaCalibrator::<3, 2, 2, 1>::new();
        depthwise.observe(
            &QDepthwiseConv2D::<3, 1, 1> {
                weights: &column,
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &rqs,
            },
            &input,
        );
        assert_eq!(depthwise.targets.mean_q16, single);
    }
    assert!(left_range > 100, "{left_range} sums left the range");
}

/// `x * 2^30 / 2^31 * 2^-shift`: the multiplier the tests below use.
const HALF: i32 = 1 << 30;

#[test]
fn elementwise_offsets() {
    let ends = [i32::MIN, i32::MIN + 1, -5, 0, 5, i32::MAX - 1, i32::MAX];
    for addend in ends {
        for x in i8::MIN..=i8::MAX {
            // Batch norm: a rescaled value of either sign near the i32 rails.
            for shift in [0, -24] {
                let params = [QBatchNormChannelParams {
                    multiplier: HALF,
                    shift,
                    bias_addend: addend,
                }];
                let mut y = [0x55i8; 1];
                QBatchNorm1D {
                    params: &params,
                    input_zero_point: 0,
                    output_zero_point: 7,
                    qmin: -128,
                    qmax: 127,
                }
                .forward(&[[x]], core::array::from_mut(&mut y));
                let scaled = Multiplier {
                    multiplier: HALF,
                    shift,
                }
                .apply(x.into());
                let want = i64::from(scaled) + i64::from(addend) + 7;
                assert_eq!(
                    i64::from(y[0]),
                    want.clamp(-128, 127),
                    "{x} {shift} {addend}"
                );
            }
            // The bridges' zero points.
            let to_q = AffineToQValueIntParams {
                multiplier: HALF,
                shift: 16,
                zero_point: addend,
            };
            let got: Q8_8 = affine_to_qvalue_int(x, &to_q);
            let (difference, _) = held(i64::from(x) - i64::from(addend));
            let want = Multiplier {
                multiplier: HALF,
                shift: 16,
            }
            .apply(difference);
            assert_eq!(i32::from(got.raw()), want.clamp(-32768, 32767));
            let from_q = QValueToAffineIntParams {
                multiplier: HALF,
                shift: -16,
                zero_point: addend,
                qmin: -128,
                qmax: 127,
            };
            let raw = i16::from(x) * 256;
            let scaled = Multiplier {
                multiplier: HALF,
                shift: -16,
            }
            .apply(raw.into());
            let want = (i64::from(scaled) + i64::from(addend)).clamp(-128, 127);
            assert_eq!(
                i64::from(qvalue_to_affine_int(Q8_8::from_raw(raw), &from_q)),
                want
            );
            // In f32 a zero point next to a rail is the rail; the sign is what counts.
            let got = quantize_by_reciprocal(
                f32::from(x) * 1e9,
                Quantization::new(1.0, addend),
                -128..=127,
            );
            let real = f64::from(x) * 1e9;
            let sum = real.clamp(i32::MIN.into(), i32::MAX.into()) + f64::from(addend);
            if sum.abs() > 1e6 {
                assert_eq!(got, if sum > 0.0 { 127 } else { -128 }, "{x} {addend}");
            }
        }
    }
}

#[test]
fn layer_norm_beta() {
    for (beta, zp) in [
        (i32::MIN, 0),
        (i32::MIN + 9, -100),
        (0, 0),
        (i32::MAX - 9, 100),
        (i32::MAX, 0),
    ] {
        let mut y = [[0x55i8; 4]; 1];
        QLayerNorm1D {
            gamma: &[i16::MAX; 4],
            beta: &[beta; 4],
            epsilon_q: 1,
            output_multiplier: HALF,
            output_shift: if zp == 0 { 0 } else { 31 },
            output_zero_point: zp,
            qmin: -128,
            qmax: 127,
        }
        .forward(&[[-100, -1, 1, 100]], &mut y);
        // With a zero point the rescaled values are 0 or 1 in size, without one
        // large, but smaller than a beta at a rail.
        let want = match beta {
            0 => [-128, -128, 127, 127],
            b if b > 0 => [127; 4],
            _ => [-128; 4],
        };
        assert_eq!(y[0], want, "{beta}");
    }
}

#[test]
fn add_and_subtract() {
    // Multipliers that take each rescaled input to the ends of i32.
    let rq = Requantizer {
        multiplier: HALF,
        shift: 23,
        zero_point: 0,
        qmin: -128,
        qmax: 127,
    };
    let scaled = |x: i8| {
        Multiplier {
            multiplier: i32::MAX,
            shift: 0,
        }
        .apply(i32::from(x) << 23)
    };
    fn check<const N: usize>(rq: Requantizer, scaled: impl Fn(i8) -> i32) {
        let mut rng = Lcg(7);
        let a: [i8; N] = core::array::from_fn(|_| rng.large_int8());
        let b: [i8; N] = core::array::from_fn(|_| rng.large_int8());
        let (mut sum, mut difference) = ([0i8; N], [0i8; N]);
        QAdd {
            input_a_zero_point: 0,
            input_b_zero_point: 0,
            left_shift: 23,
            input_a_multiplier: i32::MAX,
            input_a_shift: 0,
            input_b_multiplier: i32::MAX,
            input_b_shift: 0,
            output_requantizer: rq,
        }
        .forward(&a, &b, &mut sum);
        QSub {
            input_a_zero_point: 0,
            input_b_zero_point: 0,
            left_shift: 23,
            input_a_multiplier: i32::MAX,
            input_a_shift: 0,
            input_b_multiplier: i32::MAX,
            input_b_shift: 0,
            output_requantizer: rq,
        }
        .forward(&a, &b, &mut difference);
        let mut left_range = 0;
        for i in 0..N {
            let (x, y) = (i64::from(scaled(a[i])), i64::from(scaled(b[i])));
            for (got, sum) in [(sum[i], x + y), (difference[i], x - y)] {
                let (sum, held) = held(sum);
                left_range += u32::from(held);
                assert_eq!(got, rq.apply(sum), "{} {}", a[i], b[i]);
            }
        }
        // 2 * 127 * 2^23 is just inside, 2 * -128 * 2^23 the end itself.
        assert_eq!(left_range, 0);
    }
    check::<40>(rq, scaled);
    check::<300>(rq, scaled); // tabulated

    // A left shift of 24, one more than TFLite's largest, leaves the range.
    let add = QAdd {
        input_a_zero_point: 0,
        input_b_zero_point: 0,
        left_shift: 24,
        input_a_multiplier: i32::MAX,
        input_a_shift: 0,
        input_b_multiplier: i32::MAX,
        input_b_shift: 0,
        output_requantizer: rq,
    };
    let (mut few, mut many) = ([0i8; 2], [0i8; 300]);
    add.forward(&[127, -128], &[127, -128], &mut few);
    assert_eq!(few, [127, -128]);
    add.forward(&[127; 300], &[127; 300], &mut many);
    assert_eq!(many, [127; 300]);
    let mut a = [127i8, -128];
    add.forward_in_place(&mut a, &[127, -128]);
    assert_eq!(a, [127, -128]);

    let sub = QSub {
        input_a_zero_point: 0,
        input_b_zero_point: 0,
        left_shift: 24,
        input_a_multiplier: i32::MAX,
        input_a_shift: 0,
        input_b_multiplier: i32::MAX,
        input_b_shift: 0,
        output_requantizer: rq,
    };
    let (a, b) = ([127i8, -128], [-128i8, 127]);
    let mut y = [0x55i8; 2];
    sub.forward(&a, &b, &mut y);
    assert_eq!(y, [127, -128]);
    y = a;
    sub.forward_in_place(&mut y, &b);
    assert_eq!(y, [127, -128]);
    y = b;
    sub.forward_in_place_b(&a, &mut y);
    assert_eq!(y, [127, -128]);
    fn broadcast<const REVERSED: bool>(rq: Requantizer) -> QSubBroadcast<REVERSED> {
        QSubBroadcast {
            input_a_zero_point: 0,
            input_b_zero_point: 0,
            left_shift: 24,
            input_a_multiplier: i32::MAX,
            input_a_shift: 0,
            input_b_multiplier: i32::MAX,
            input_b_shift: 0,
            output_requantizer: rq,
        }
    }
    broadcast::<false>(rq).forward(&a, &b, &mut y);
    assert_eq!(y, [127, -128]);
    broadcast::<true>(rq).forward(&a, &b, &mut y);
    assert_eq!(y, [-128, 127]);
}

#[test]
fn state_space() {
    // a = 2: the state grows to an end of i32 and stays, with its sign.
    let a = SsmCoefficients {
        multiplier: [i32::MAX; 1],
        shift: [-1; 1],
    };
    let one = SsmCoefficients {
        multiplier: [HALF; 1],
        shift: [-1; 1],
    };
    let ssm = QStateSpace1D {
        input_zero_point: 0,
        output_zero_point: 5,
        qmin: -128,
        qmax: 127,
        a: &a,
        b: &one,
        c: &one,
        d: Some(&one),
    };
    for (x, end, out) in [(100, i32::MAX, 127), (-100, i32::MIN, -128)] {
        let (mut state, mut y) = ([0i32; 1], [0i8; 1]);
        for _ in 0..200 {
            ssm.step(&[x], &mut state, &mut y);
            assert_eq!(y, [out]);
        }
        assert_eq!(state, [end]);
    }
    // The output: the skip term on a state at the rail, and the zero point.
    let zero = SsmCoefficients {
        multiplier: [0; 1],
        shift: [0; 1],
    };
    let large = SsmCoefficients {
        multiplier: [i32::MAX; 1],
        shift: [-30; 1],
    };
    for d in [&large, &zero] {
        let ssm = QStateSpace1D {
            a: &zero,
            b: &large,
            c: &large,
            d: Some(d),
            output_zero_point: 100,
            ..ssm
        };
        let (mut state, mut y) = ([0i32; 1], [0i8; 1]);
        ssm.step(&[100], &mut state, &mut y);
        assert_eq!(y, [127]);
        let ssm = QStateSpace1D {
            output_zero_point: -100,
            ..ssm
        };
        ssm.step(&[-100], &mut state, &mut y);
        assert_eq!(y, [-128]);
    }
    // The selective gate's bias at the rails: fully open or shut.
    for (bias, want) in [(i32::MAX, 100), (i32::MIN, 0)] {
        let (mut state, mut y) = ([0i32; 1], [0i8; 1]);
        QSelectiveStateSpace1D {
            input_zero_point: 0,
            output_zero_point: 0,
            qmin: -128,
            qmax: 127,
            a: &zero,
            b: &one,
            c: &one,
            d: None,
            gate: &one,
            gate_bias: &[bias],
        }
        .step(&[100], &mut state, &mut y);
        assert_eq!(y, [want], "{bias}");
        QSelectiveStateSpace1D {
            input_zero_point: 0,
            output_zero_point: 0,
            qmin: -128,
            qmax: 127,
            a: &zero,
            b: &one,
            c: &one,
            d: None,
            gate: &one,
            gate_bias: &[bias],
        }
        .step(&[-100], &mut state, &mut y);
        assert_eq!(y, [-want], "{bias}");
    }
}

/// The recurrent cells' gate biases, with the input and recurrent terms at the
/// rails too, on either side.
#[test]
fn recurrent_gates() {
    let identity: [i8; LUT_SIZE] = core::array::from_fn(|i| (i as i32 - 128) as i8);
    for x in [-128i8, 127] {
        for h0 in [-128i8, 127] {
            for bias in [i32::MIN, -300, 0, 300, i32::MAX] {
                let term = |v: i8| {
                    i64::from(
                        Multiplier {
                            multiplier: HALF,
                            shift: -30,
                        }
                        .apply(i32::from(v) * 127),
                    )
                };
                let gate = (term(x) + term(h0) + i64::from(bias)).clamp(-128, 127);
                // GRU with r and z forced: h' = n when z is shut (sigmoid -128).
                let weights = [[[0i8]], [[0]], [[127]]];
                let mut h = [h0];
                QGruCell {
                    input_weights: &weights,
                    recurrent_weights: &weights,
                    biases: &[[127], [-128], [bias]],
                    input_zero_point: 0,
                    hidden_zero_point: 0,
                    params: GruParams {
                        input_to_lut_multiplier: [HALF; 3],
                        input_to_lut_shift: [-30; 3],
                        recurrent_to_lut_multiplier: [HALF; 3],
                        recurrent_to_lut_shift: [-30; 3],
                        r_times_h_multiplier: HALF,
                        r_times_h_shift: 7, // r = 255/256: about h / 1
                        one_minus_z_times_n_multiplier: HALF,
                        one_minus_z_times_n_shift: 7,
                        z_times_h_multiplier: 0,
                        z_times_h_shift: 0,
                    },
                    sigmoid_lut: &identity,
                    tanh_lut: &identity,
                    output_qmin: -128,
                    output_qmax: 127,
                }
                .step(&[x], &mut h);
                // 1 - z = 256/256 here, and 256 * n / 256 = n.
                assert_eq!(i64::from(h[0]), gate, "GRU {x} {h0} {bias}");

                // LSTM: the forget gate shut, the input gate open, the cell
                // takes g.
                let weights = [[[0i8]], [[0]], [[127]], [[0]]];
                let (mut h, mut c) = ([h0], [0i16]);
                QLstmCell {
                    input_weights: &weights,
                    recurrent_weights: &weights,
                    biases: &[[127], [-128], [bias], [127]],
                    input_zero_point: 0,
                    hidden_zero_point: 0,
                    cell_zero_point: 0,
                    params: LstmParams {
                        input_to_lut_multiplier: [HALF; 4],
                        input_to_lut_shift: [-30; 4],
                        recurrent_to_lut_multiplier: [HALF; 4],
                        recurrent_to_lut_shift: [-30; 4],
                        f_times_c_multiplier: HALF,
                        f_times_c_shift: 0,
                        i_times_g_multiplier: HALF,
                        i_times_g_shift: -1, // i * g, times 255
                        cell_to_tanh_multiplier: HALF,
                        cell_to_tanh_shift: 0,
                        output_multiplier: HALF,
                        output_shift: 7,
                    },
                    sigmoid_lut: &identity,
                    tanh_lut: &identity,
                    cell_qmin: i16::MIN,
                    cell_qmax: i16::MAX,
                    tanh_cell_lut: &identity,
                    output_qmin: -128,
                    output_qmax: 127,
                }
                .step(&[x], &mut h, &mut c);
                assert_eq!(i64::from(c[0]), gate * 255, "LSTM {x} {h0} {bias}");
            }
        }
    }
    // The sequence LSTM adds its bias before rescaling.
    for (bias, sign) in [(i32::MAX, 1), (i32::MIN, -1)] {
        let weights = [[[0i8]], [[0]], [[127]], [[0]]];
        let (mut h, mut c) = ([0i8], [0i16]);
        QLstmSequence {
            input_weights: &weights,
            recurrent_weights: &[[[0]]; 4],
            biases: &[[i32::MAX], [i32::MIN], [bias], [i32::MAX]],
            input_zero_point: 0,
            hidden_zero_point: 0,
            input_multipliers: [HALF; 4],
            input_shifts: [14; 4],
            recurrent_multipliers: [0; 4],
            recurrent_shifts: [0; 4],
            forget_cell_multiplier: HALF,
            forget_cell_shift: 14,
            input_cell_multiplier: HALF,
            input_cell_shift: 14,
            cell_tanh_multiplier: 1,
            cell_tanh_shift: 0,
            output_multiplier: HALF,
            output_shift: 22,
            cell_clip: 0,
        }
        .step(&[if bias > 0 { 127 } else { -127 }], &mut h, &mut c);
        assert!(i32::from(c[0]) * sign > 30_000, "{bias}: {}", c[0]);
    }
}

/// The recurrent cells' state updates: both terms, and the zero point, at the
/// rails.
#[test]
fn recurrent_states() {
    const RAIL: (i32, i32) = (i32::MAX, -30);
    let open = [127i8; LUT_SIZE];
    for sign in [1i8, -1] {
        let end = if sign > 0 { 127 } else { -128 };
        let tanh = [100 * sign; LUT_SIZE];
        for keeps in [RAIL.0, 0] {
            let mut h = [0i8];
            let mut c = [100 * sign];
            QLstmCell::<1, 1> {
                input_weights: &[[[0]]; 4],
                recurrent_weights: &[[[0]]; 4],
                biases: &[[0]; 4],
                input_zero_point: 0,
                hidden_zero_point: 0,
                cell_zero_point: 50 * sign,
                params: LstmParams {
                    input_to_lut_multiplier: [0; 4],
                    input_to_lut_shift: [0; 4],
                    recurrent_to_lut_multiplier: [0; 4],
                    recurrent_to_lut_shift: [0; 4],
                    f_times_c_multiplier: keeps,
                    f_times_c_shift: RAIL.1,
                    i_times_g_multiplier: RAIL.0,
                    i_times_g_shift: RAIL.1,
                    cell_to_tanh_multiplier: 0,
                    cell_to_tanh_shift: 0,
                    output_multiplier: 0,
                    output_shift: 0,
                },
                sigmoid_lut: &open,
                tanh_lut: &tanh,
                cell_qmin: -128,
                cell_qmax: 127,
                tanh_cell_lut: &open,
                output_qmin: -128,
                output_qmax: 127,
            }
            .step(&[0], &mut h, &mut c);
            assert_eq!(c, [end], "LSTM cell state");

            // The GRU's z half open (0: 1 - z = 128, z = 128), so both terms
            // count; r * h at the rail comes back through R_n.
            let half = [0i8; LUT_SIZE];
            let identity: [i8; LUT_SIZE] = core::array::from_fn(|i| (i as i32 - 128) as i8);
            let mut h = [100 * sign];
            QGruCell {
                input_weights: &[[[0]]; 3],
                recurrent_weights: &[[[0]], [[0]], [[127]]],
                biases: &[[0]; 3],
                input_zero_point: 0,
                hidden_zero_point: 50 * sign,
                params: GruParams {
                    input_to_lut_multiplier: [0; 3],
                    input_to_lut_shift: [0; 3],
                    recurrent_to_lut_multiplier: [HALF; 3],
                    recurrent_to_lut_shift: [0; 3],
                    r_times_h_multiplier: RAIL.0,
                    r_times_h_shift: RAIL.1,
                    one_minus_z_times_n_multiplier: RAIL.0,
                    one_minus_z_times_n_shift: RAIL.1,
                    z_times_h_multiplier: keeps,
                    z_times_h_shift: RAIL.1,
                },
                sigmoid_lut: &half,
                tanh_lut: &identity,
                output_qmin: -128,
                output_qmax: 127,
            }
            .step(&[0], &mut h);
            assert_eq!(h, [end], "GRU hidden state");
        }

        // The sequence LSTM's output beside its zero point.
        let bias = if sign > 0 { i32::MAX } else { i32::MIN };
        let (mut h, mut c) = ([0i8], [0i16]);
        QLstmSequence {
            input_weights: &[[[0]]; 4],
            recurrent_weights: &[[[0]]; 4],
            biases: &[[i32::MAX], [i32::MIN], [bias], [i32::MAX]],
            input_zero_point: 0,
            hidden_zero_point: 50 * sign,
            input_multipliers: [HALF; 4],
            input_shifts: [14; 4],
            recurrent_multipliers: [0; 4],
            recurrent_shifts: [0; 4],
            forget_cell_multiplier: 0,
            forget_cell_shift: 0,
            input_cell_multiplier: HALF,
            input_cell_shift: 14,
            cell_tanh_multiplier: 1,
            cell_tanh_shift: 0,
            output_multiplier: RAIL.0,
            output_shift: RAIL.1,
            cell_clip: 0,
        }
        .step(&[0], &mut h, &mut c);
        assert_eq!(h, [end], "sequence LSTM output");
    }
}

#[test]
fn int16_layers() {
    const RQ: int16x8::Requantizer = int16x8::Requantizer {
        multiplier: 1 << 30,
        shift: 31,
        zero_point: 0,
        qmin: -32768,
        qmax: 32767,
    };
    for (bias, x, want) in [(i64::MAX, 32767, 32767), (i64::MIN, -32768, -32768)] {
        let biases = [bias];
        let dense = int16x8::QDense {
            weights: &[[127i8; 4]; 1],
            biases: Some(&biases),
            input_zero_point: 0,
            requantizer: RQ,
        };
        assert_eq!(output(|y| dense.forward(&[x; 4], y)), [want]);
        let biases = [bias];
        let dense = int16x8::QDensePerChannel {
            weights: &[[127i8; 4]; 1],
            biases: Some(&biases),
            input_zero_point: 0,
            requantizers: &[RQ],
        };
        assert_eq!(output(|y| dense.forward(&[x; 4], y)), [want]);
        // Two filters over two pixels, an odd third, with and without a zero
        // point (the two kernels), and a window too large for an i32.
        for zp in [0i16, 5] {
            let biases = [bias; 3];
            let conv = int16x8::QConv2DPerChannel::<2, 1, 1, 3> {
                weights: &[[[[127i8; 2]; 1]; 1]; 3],
                biases: Some(&biases),
                input_zero_point: zp,
                requantizers: &[RQ; 3],
            };
            let mut y = [[[0x55i16; 3]; 3]; 1];
            conv.forward(&[[[x; 2]; 3]; 1], &mut y);
            assert_eq!(y, [[[want; 3]; 3]; 1]);
        }
        let biases = [bias];
        let conv = int16x8::QConv2D::<300, 1, 1, 1> {
            weights: &[[[[127i8; 300]; 1]; 1]; 1],
            biases: Some(&biases),
            input_zero_point: 0,
            requantizer: RQ,
        };
        let mut y = [[[0x55i16; 1]; 1]; 1];
        conv.forward(&[[[x; 300]; 1]; 1], &mut y);
        assert_eq!(y, [[[want]]]);
        let biases = [bias; 2];
        let depthwise = int16x8::QDepthwiseConv2D::<2, 2, 2> {
            weights: &[[[127i8; 2]; 2]; 2],
            biases: Some(&biases),
            input_zero_point: 0,
            requantizers: &[RQ; 2],
        };
        let mut y = [[[0x55i16; 2]; 1]; 1];
        depthwise.forward(&[[[x; 2]; 2]; 2], &mut y);
        assert_eq!(y, [[[want; 2]]]);
        let biases = [bias; 1];
        let depthwise = int16x8::QDepthwiseConv2D::<1, 17, 17> {
            weights: &[[[127i8; 17]; 17]; 1],
            biases: Some(&biases),
            input_zero_point: 0,
            requantizers: &[RQ; 1],
        };
        let mut y = [[[0x55i16; 1]; 1]; 1];
        depthwise.forward(&[[[x; 1]; 17]; 17], &mut y);
        assert_eq!(y, [[[want]]]);
    }
    // Only the second output's bias is too large: it takes its own requantizer
    // (or the one there is), and the first output keeps its value.
    let biases = [1i64 << 32, i64::MAX];
    let low = int16x8::Requantizer { qmax: 99, ..RQ };
    let dense = int16x8::QDense {
        weights: &[[127i8; 4]; 2],
        biases: Some(&biases),
        input_zero_point: 0,
        requantizer: RQ,
    };
    assert_eq!(output(|y| dense.forward(&[32767; 4], y)), [1, 32767]);
    let dense = int16x8::QDensePerChannel {
        weights: &[[127i8; 4]; 2],
        biases: Some(&biases),
        input_zero_point: 0,
        requantizers: &[RQ, low],
    };
    assert_eq!(output(|y| dense.forward(&[32767; 4], y)), [1, 99]);
    let conv = int16x8::QConv2D::<2, 1, 1, 2> {
        weights: &[[[[127i8; 2]; 1]; 1]; 2],
        biases: Some(&biases),
        input_zero_point: 0,
        requantizer: RQ,
    };
    let mut y = [[[0x55i16; 2]; 3]; 2];
    conv.forward(&[[[32767; 2]; 3]; 2], &mut y);
    assert_eq!(y, [[[1, 32767]; 3]; 2]);
}

/// The int16 sigmoid and tanh are those of `x * multiplier >> shift`, where 1 is
/// 2^9 * 24 steps, for any multiplier, and any shift taken into `0..=31`.
#[test]
fn sigmoid_and_tanh_multipliers() {
    let multipliers = [
        i32::MIN,
        -i32::MAX,
        -32768,
        -1,
        0,
        1,
        32767,
        32768,
        49152,
        65535,
        65536,
        1 << 30,
        i32::MAX,
    ];
    for multiplier in multipliers {
        for shift in [i32::MIN, -1, 0, 1, 30, 31, 32, i32::MAX] {
            let down = 0.5f64.powi(shift.clamp(0, 31));
            for x in [-32768i16, -32767, -100, -1, 0, 1, 100, 32766, 32767] {
                let real = f64::from(x) * f64::from(multiplier) * down / 12288.0;
                // 6 steps: the table's error and the input's rounding.
                let near = |y: i16, want: f64| (f64::from(y) - want * 32768.0).abs() <= 6.0;
                let sigmoid = int16x8::sigmoid_int16(x, InputRescale { multiplier, shift });
                let tanh = int16x8::tanh_int16(x, InputRescale { multiplier, shift });
                assert!(
                    near(sigmoid, 1.0 / (1.0 + (-real).exp())) && near(tanh, real.tanh()),
                    "{x} {multiplier} {shift}: {sigmoid} {tanh}"
                );
            }
        }
    }
}

/// A reconstruction multiplier outside its range counts as the nearer end.
#[test]
fn reconstruction_multipliers() {
    let score = |multiplier, x: i8| {
        QReconstructionError {
            multiplier,
            input_zero_point: 0i8,
            output_zero_point: 0,
        }
        .squared_error(&[x], &[0])
    };
    let score16 = |multiplier, x: i16| {
        QReconstructionError {
            multiplier,
            input_zero_point: 0i16,
            output_zero_point: 0,
        }
        .squared_error(&[x], &[0])
    };
    for (multiplier, held) in [
        (i32::MAX, 1 << 23),
        ((1 << 23) + 1, 1 << 23),
        (0, 1),
        (-5, 1),
        (i32::MIN, 1),
    ] {
        for x in [-128i8, -3, 0, 2, 127] {
            assert_eq!(score(multiplier, x), score(held, x), "{multiplier} {x}");
            let wide = i16::from(x) * 256;
            assert_eq!(
                score16(multiplier, wide),
                score16(held, wide),
                "{multiplier} {wide}"
            );
        }
    }
    // Eight output steps for one input step, squared, in 1/16 of a step.
    assert_eq!(score(i32::MAX, 127), (127 * 8 * 16u64).pow(2));
    assert_eq!(score16(i32::MAX, 32512), (32512 * 8u64).pow(2));
}

/// A softmax shift past its range: the largest logit takes all.
#[test]
fn softmax_shifts() {
    for shift in 24..=40 {
        let softmax = QSoftmax {
            input_multiplier: 1 << 30,
            input_left_shift: shift,
            diff_min: -255,
        };
        // 64 and 128 below the largest: shifted, both would wrap to 0.
        let y = output(|y| softmax.forward(&[100i8, 36, -28, -128], y));
        assert_eq!(y[0], 127, "{shift}");
        if shift > 26 {
            assert_eq!(y, [127, -128, -128, -128], "{shift}");
        }
    }
}

/// A softmax radius above 0 keeps the row's maximum only, as 0 does.
#[test]
fn softmax_radius_above_zero() {
    for diff_min in [0, 1, 255, i32::MAX] {
        let softmax = QSoftmax {
            input_multiplier: 1 << 30,
            input_left_shift: 20,
            diff_min,
        };
        let y = output(|y| softmax.forward(&[-128i8, 126, 127, 127], y));
        assert_eq!(y, [-128, -128, 0, 0], "{diff_min}");
    }
}

/// A negative softmax multiplier gives every class the same share, as 0 does.
#[test]
fn softmax_negative_multipliers() {
    for input_multiplier in [0, -1, -(1 << 30), -i32::MAX, i32::MIN] {
        for input_left_shift in [0, 22, 30] {
            let softmax = QSoftmax {
                input_multiplier,
                input_left_shift,
                diff_min: -1,
            };
            let y = output(|y| softmax.forward(&[126i8, 126, 127, 127], y));
            assert_eq!(y, [-64; 4], "{input_multiplier} {input_left_shift}");
        }
        for input_shift in [i32::MIN, -31, -16, 0, 8, 31, i32::MAX] {
            let softmax = int16x8::QSoftmax {
                input_multiplier,
                input_shift,
            };
            let x = [32767, -32768, 0, 100];
            let (mut y, mut micro) = ([1i16; 4], [1i16; 4]);
            softmax.forward(&x, &mut y);
            softmax.forward_micro(&x, &mut micro);
            assert_eq!(y, [8192; 4], "{input_multiplier} {input_shift}");
            assert_eq!(micro, [8192; 4], "{input_multiplier} {input_shift}");
        }
    }
}

/// The temporal score's features and zero points past their ranges.
#[test]
fn temporal_uncertainty_parameters() {
    let mut tracker = QTemporalUncertainty::<2, 2, i8>::new(i32::MIN, i32::MAX);
    tracker.set_combiner([i32::MAX; 4], 0);
    let one = QTemporalScores {
        disagreement: 65536,
        drift: 65536,
        flips: 65536,
        confidence: 65536,
    };
    let far = QTemporalScores {
        disagreement: u32::MAX,
        drift: u32::MAX,
        flips: u32::MAX,
        confidence: u32::MAX,
    };
    assert_eq!(tracker.logit_q12(&far), tracker.logit_q12(&one));
    assert_eq!(tracker.score(&far), 255);
    tracker.set_combiner([i32::MIN; 4], 0);
    assert_eq!(tracker.score(&far), 0);
    // Every value is far above the zero point: equal masses.
    let scores = tracker
        .observe(&[-128, 127], Some(&[1, 2]), None)
        .uncertainty;
    assert!(
        (32768 - 200..=32768).contains(&scores.confidence),
        "{scores:?}"
    );

    let (a, b) = ([-32768i16, 32767, 5], [32767i16, 5, -9]);
    let end = 1 << 20;
    for (zero_point, held) in [
        (i32::MIN, -end),
        (-end - 1, -end),
        (end + 1, end),
        (i32::MAX, end),
    ] {
        assert_eq!(
            cosine_drift_q16(&a, &b, zero_point),
            cosine_drift_q16(&a, &b, held)
        );
        let mut scratch = [[0; 3]; 3];
        assert_eq!(
            jensen_shannon_q16(&a, &b, zero_point, &mut scratch),
            jensen_shannon_q16(&a, &b, held, &mut scratch)
        );
    }
}

/// Real biases beyond the `i32` range, as their builders quantize them.
#[cfg(feature = "std")]
#[test]
fn quantized_biases() {
    use tinymind::int8::calibration::{quantize_gate_biases, quantize_layer_norm_beta};
    let far = [3e9f32, -3e9, 1e30, f32::NEG_INFINITY, f32::NAN, 2.5];
    let want = [i32::MAX, i32::MIN, i32::MAX, i32::MIN, 0, 3];
    assert_eq!(quantize_gate_biases(&[far], 1.0), [want]);
    let mut beta = [0i32; 6];
    assert!(quantize_layer_norm_beta(&far, 1.0, &mut beta).is_err());
    assert_eq!(beta, [0; 6]);
    quantize_layer_norm_beta(&far[..3], 1.0, &mut beta).unwrap();
    assert_eq!(beta[..3], want[..3]);
}

/// The `i32`-accumulator layers against the exact sum, held once at the ends of
/// `i32`: windows of a few products and of more than an `i32` always holds, on
/// full-scale values, which leave the range and often come back.
#[test]
fn int16_layers_with_i32_sums() {
    use int16x8::Requantizer32;
    use int16x8::acc32::{QConv2D, QConv2DPerChannel, QDense, QDensePerChannel, QDepthwiseConv2D};
    const RQS: [Requantizer32; 2] = [
        Requantizer32 {
            multiplier: 1 << 30,
            shift: 15,
            zero_point: 3,
            qmin: -32768,
            qmax: 32767,
        },
        Requantizer32 {
            multiplier: 0x5000_0000,
            shift: 16,
            zero_point: -7,
            qmin: -32768,
            qmax: 32767,
        },
    ];
    let mut rng = Lcg(0x5EED_0032);
    let (mut held, mut came_back) = (0, 0);
    let mut hold = |bias: i32, terms: &mut dyn Iterator<Item = i64>| {
        let (low, high) = (i64::from(i32::MIN), i64::from(i32::MAX));
        let mut sum = i64::from(bias);
        let mut left = false;
        for term in terms {
            sum += term;
            left |= sum < low || sum > high;
        }
        let total = sum.clamp(low, high);
        held += u32::from(total != sum);
        came_back += u32::from(total == sum && left);
        total as i32
    };

    /// One trial with `KH` x `KW` windows over `N = KH * KW` values.
    fn trial<const KH: usize, const KW: usize, const N: usize>(
        rng: &mut Lcg,
        hold: &mut dyn FnMut(i32, &mut dyn Iterator<Item = i64>) -> i32,
    ) {
        let zp = [0, -32768, 32767, 5][rng.next() as usize % 4];
        let biases: [i32; 2] = core::array::from_fn(|_| rng.bias(N));
        // Inputs of one sign over half the window, then the other, so that the
        // sum leaves the range and comes back.
        let turn = rng.next() as usize % (2 * N);
        let flat: [i16; N] = core::array::from_fn(|i| if i < turn { 32767 } else { -32768 });
        let sign = rng.next() % 2 == 0;
        let w: [[i8; N]; 2] = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                let v = 127 - (rng.next() % 8) as i8;
                if sign { v } else { -v }
            })
        });
        let want: [i32; 2] = core::array::from_fn(|f| {
            let products = flat.iter().zip(&w[f]);
            hold(
                biases[f],
                &mut products.map(|(&x, &w)| (i64::from(x) - i64::from(zp)) * i64::from(w)),
            )
        });
        let one = want.map(|sum| RQS[0].apply(sum));
        let each = [RQS[0].apply(want[0]), RQS[1].apply(want[1])];

        let biases = Some(&biases);
        let dense = QDense {
            weights: &w,
            biases,
            input_zero_point: zp,
            requantizer: RQS[0],
        };
        assert_eq!(output(|y| dense.forward(&flat, y)), one, "dense {N}");
        let dense = QDensePerChannel {
            weights: &w,
            biases,
            input_zero_point: zp,
            requantizers: &RQS,
        };
        assert_eq!(
            output(|y| dense.forward(&flat, y)),
            each,
            "dense per channel {N}"
        );
        let grid: [[[i8; KW]; KH]; 2] =
            w.map(|w| core::array::from_fn(|r| core::array::from_fn(|c| w[r * KW + c])));
        let input: [[[i16; 1]; KW]; KH] =
            core::array::from_fn(|r| core::array::from_fn(|c| [flat[r * KW + c]]));
        let taps = grid.map(|k| k.map(|r| r.map(|w| [w])));
        let mut y = [[[0x55i16; 2]; 1]; 1];
        let conv = QConv2D::<1, KH, KW, 2> {
            weights: &taps,
            biases,
            input_zero_point: zp,
            requantizer: RQS[0],
        };
        conv.forward(&input, &mut y);
        assert_eq!(y, [[one]], "conv {KH}x{KW}");
        let conv = QConv2DPerChannel::<1, KH, KW, 2> {
            weights: &taps,
            biases,
            input_zero_point: zp,
            requantizers: &RQS,
        };
        conv.forward(&input, &mut y);
        assert_eq!(y, [[each]], "conv per channel {KH}x{KW}");
        let depthwise = QDepthwiseConv2D::<2, KH, KW> {
            weights: &grid,
            biases,
            input_zero_point: zp,
            requantizers: &RQS,
        };
        depthwise.forward(&input.map(|r| r.map(|[x]| [x; 2])), &mut y);
        assert_eq!(y, [[each]], "depthwise {KH}x{KW}");
    }
    for _ in 0..200 {
        trial::<2, 3, 6>(&mut rng, &mut hold);
        trial::<15, 17, 255>(&mut rng, &mut hold);
        trial::<16, 16, 256>(&mut rng, &mut hold);
        trial::<20, 40, 800>(&mut rng, &mut hold);
    }
    assert!(
        held > 100 && came_back > 50,
        "{held} sums held, {came_back} left i32 and came back"
    );
}

/// An SVDF's sum over its history is held once, when it is complete: with
/// weights of both signs a partial sum passes `i32` and comes back.
#[test]
fn svdf_history_sum() {
    let run = |time: [i16; 6], bias: i32| {
        let svdf = QSvdf::<i16, 1, 1, 1, 6, 1> {
            feature_weights: &[[0]],
            time_weights: &[time],
            biases: &[bias],
            input_zero_point: 0,
            state_zero_point: 0,
            output_zero_point: 0,
            feature_multiplier: 1 << 30,
            feature_shift: 0,
            output_multiplier: 1 << 30,
            output_shift: 23,
        };
        // The oldest entry leaves and a 0 joins: five entries count.
        let mut state = [[32767i16; 6]];
        let mut y = [0x55i8; 1];
        svdf.step(&[0], &mut state, &mut y);
        y[0]
    };
    let (m, n) = (32767, -32767);
    assert_eq!(run([m; 6], 0), 127);
    assert_eq!(run([n; 6], 0), -128);
    assert_eq!(run([m, m, m, 0, 0, 0], i32::MAX), 127);
    assert_eq!(run([n, n, n, 0, 0, 0], i32::MIN), -128);
    // Up three, down two: one product of 2^30, rescaled to 64.
    assert_eq!(run([m, m, m, n, n, 0], 0), run([m, 0, 0, 0, 0, 0], 0));
    assert_eq!(run([m, m, m, n, n, 0], 0), 64);
    assert_eq!(run([n, n, n, m, m, 0], 0), -64);
}

/// A new entry of an SVDF's `i8` history that leaves the range with the zero
/// point added is held at its end, and a zero point outside the range counts as
/// the nearest one inside.
#[test]
fn svdf_history_entries() {
    let run = |state_zero_point: i32, x: i8| {
        let svdf = QSvdf::<i8, 1, 1, 1, 2, 1> {
            feature_weights: &[[1]],
            time_weights: &[[0, 1]],
            biases: &[0],
            input_zero_point: 0,
            state_zero_point,
            output_zero_point: 0,
            feature_multiplier: 1 << 30,
            feature_shift: -1,
            output_multiplier: 1 << 30,
            output_shift: 0,
        };
        let mut state = [[0i8; 2]; 1];
        svdf.reset(&mut state);
        let initial = state[0][0];
        let mut y = [0x55i8; 1];
        svdf.step(&[x], &mut state, &mut y);
        assert_eq!(state[0][0], initial);
        (initial, state[0][1], y[0])
    };
    assert_eq!(run(-50, -78), (-50, -128, -39));
    assert_eq!(run(-50, -79), (-50, -128, -39));
    assert_eq!(run(-50, -128), (-50, -128, -39));
    assert_eq!(run(50, 77), (50, 127, 39));
    assert_eq!(run(50, 127), (50, 127, 39));
    for x in [-128, -1, 0, 1, 127] {
        assert_eq!(run(i32::MAX, x), run(127, x));
        assert_eq!(run(i32::MIN, x), run(-128, x));
    }
    assert_eq!(run(127, -128), (127, -1, -64));
}

/// An SVDF's `i16` state has no zero point, as in TFLite: the field is ignored.
#[test]
fn svdf_i16_state_has_no_zero_point() {
    let run = |state_zero_point: i32| {
        let svdf = QSvdf::<i16, 1, 1, 1, 2, 1> {
            feature_weights: &[[3]],
            time_weights: &[[1, 1]],
            biases: &[0],
            input_zero_point: 0,
            state_zero_point,
            output_zero_point: 0,
            feature_multiplier: 1 << 30,
            feature_shift: -1,
            output_multiplier: 1 << 30,
            output_shift: 0,
        };
        let mut state = [[0i16; 2]; 1];
        svdf.reset(&mut state);
        let mut y = [0x55i8; 1];
        svdf.step(&[10], &mut state, &mut y);
        svdf.step(&[20], &mut state, &mut y);
        (state, y)
    };
    assert_eq!(run(0), ([[30, 60]], [45]));
    for zero_point in [-1, 1, 7, 1000, i32::MIN, i32::MAX] {
        assert_eq!(run(zero_point), run(0), "zero point {zero_point}");
    }
}

/// Zero points and bounds of a [`QAdd`] that `i8` cannot hold become the
/// nearest ones it can.
#[test]
#[cfg(feature = "std")]
fn add_builder_bounds() {
    let build = |v: i32| {
        calibration::build_add(
            Quantization::new(0.5, v),
            Quantization::new(0.25, v),
            Quantization::new(0.75, v),
            v..=v,
        )
        .unwrap()
    };
    for v in [i32::MIN, -129, -128, 0, 127, 128, 200, 255, i32::MAX] {
        let add = build(v);
        let held = v.clamp(-128, 127) as i8;
        assert_eq!(
            (add.input_a_zero_point, add.input_b_zero_point),
            (held, held)
        );
        let r = add.output_requantizer;
        assert_eq!((r.zero_point, r.qmin, r.qmax), (held, held, held));
        assert_eq!(add, build(i32::from(held)));
    }
}
