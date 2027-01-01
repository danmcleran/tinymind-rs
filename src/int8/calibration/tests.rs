use super::scales::frexp;
use super::*;
use crate::int8::Multiplier;
use crate::int8::Quantization;
use crate::int8::Requantizer;
use crate::int16x8::calibration as wide;
use std::vec::Vec;

/// Scales that no grid can have.
const UNUSABLE: [f32; 5] = [0.0, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

/// What `run` writes, into an array that is not zero: a layer must not read its output.
fn written<T: Copy + From<i8>, const N: usize>(run: impl FnOnce(&mut [T; N])) -> [T; N] {
    let mut output = [T::from(0x55); N];
    run(&mut output);
    output
}

/// Every builder, with 0.5 for each scale but the one numbered `bad`: its
/// error if it refused. The order is that of the names in `unusable_scales_are_refused`.
fn refusal(builder: usize, bad: usize, value: f32) -> Result<(), CalibrationError> {
    let s = |k: usize| if k == bad { value } else { 0.5 };
    let four = |k: usize| core::array::from_fn(|g| s(k + g));
    let three = |k: usize| core::array::from_fn(|g| s(k + g));
    let one = [0.5f32];
    match builder {
        0 => build_requantizer(s(0), s(1), Quantization::new(s(2), 0), -128..=127).map(|_| ()),
        1 => build_rescaler(s(0), Quantization::new(s(1), 0), -128..=127).map(|_| ()),
        2 => build_mul_requantizer(s(0), s(1), Quantization::new(s(2), 0), -128..=127).map(|_| ()),
        3 => build_add(
            Quantization::new(s(0), 0),
            Quantization::new(s(1), 0),
            Quantization::new(s(2), 0),
            -128..=127,
        )
        .map(|_| ()),
        4 => build_sigmoid_lut(Quantization::new(s(0), 0), Quantization::new(s(1), 0)).map(|_| ()),
        5 => build_tanh_lut(Quantization::new(s(0), 0), Quantization::new(s(1), 0)).map(|_| ()),
        6 => build_softmax(f64::from(s(0)), f64::from(s(1))).map(|_| ()),
        7 => build_lstm_params(&LstmScales {
            input_scale: s(0),
            hidden_scale: s(1),
            cell_scale: s(2),
            lut_input_scale: s(3),
            input_weight_scales: four(4),
            recurrent_weight_scales: four(8),
        })
        .map(|_| ()),
        8 => build_gru_params(&GruScales {
            input_scale: s(0),
            hidden_scale: s(1),
            lut_input_scale: s(2),
            input_weight_scales: three(3),
            recurrent_weight_scales: three(6),
        })
        .map(|_| ()),
        9 => build_detection_half_size_table(Quantization::new(s(0), 0), s(1)).map(|_| ()),
        10 => build_detection_center_table(Quantization::new(s(0), 0), s(1)).map(|_| ()),
        11 => build_ssm_params(&one, &one, &one, Some(&one), s(0), s(1), s(2)).map(|_| ()),
        12 => build_selective_gate_params(&one, &one, s(0)).map(|_| ()),
        13 => build_layer_norm_output_params(s(0)).map(|_| ()),
        14 => build_softmax_exp_lut(s(0)).map(|_| ()),
        15 => build_batch_norm_params(&one, &one, &one, &one, 0.001, s(0), s(1)).map(|_| ()),
        16 => {
            build_affine_to_qvalue_int_params::<crate::Q8_8>(Quantization::new(s(0), 0)).map(|_| ())
        }
        17 => {
            build_qvalue_to_affine_int_params::<crate::Q8_8>(Quantization::new(s(0), 0), -128..=127)
                .map(|_| ())
        }
        18 => build_dense(
            &[[0.5]],
            &one,
            Quantization::new(s(0), 0),
            Quantization::new(s(1), 0),
            -128..=127,
        )
        .map(|_| ()),
        19 => {
            build_reconstruction_error::<i8>(Quantization::new(s(0), 0), Quantization::new(s(1), 0))
                .map(|_| ())
        }
        20 => {
            wide::build_requantizer(s(0), s(1), Quantization::new(s(2), 0), -128..=127).map(|_| ())
        }
        21 => wide::build_add(
            Quantization::new(s(0), 0),
            Quantization::new(s(1), 0),
            Quantization::new(s(2), 0),
            -128..=127,
        )
        .map(|_| ()),
        22 => wide::build_sigmoid_lut(s(0).into(), 0, s(1).into()).map(|_| ()),
        23 => wide::build_tanh_lut(s(0).into(), 0, s(1).into()).map(|_| ()),
        _ => wide::build_softmax(s(0).into(), s(1).into()).map(|_| ()),
    }
}

#[test]
fn unusable_scales_are_refused() {
    let gated = |scales: &[&'static str], gates| {
        let weights = ["input_weight_scales", "recurrent_weight_scales"];
        let each = weights.into_iter().flat_map(|name| [name].repeat(gates));
        scales.iter().copied().chain(each).collect::<Vec<_>>()
    };
    let io = ["input_scale", "output_scale"];
    let layer = ["input_scale", "weight_scale", "output scale"];
    let add = ["input_a scale", "input_b scale", "output scale"];
    let grids = ["input scale", "output scale"];
    let softmax = ["input_scale", "beta"];
    // What the error has to call each scale, builder by builder.
    let names: [&[&str]; 25] = [
        &layer,
        &["input_scale", "output scale"],
        &["input_a_scale", "input_b_scale", "output scale"],
        &add,
        &grids,
        &grids,
        &softmax,
        &gated(
            &[
                "input_scale",
                "hidden_scale",
                "cell_scale",
                "lut_input_scale",
            ],
            4,
        ),
        &gated(&["input_scale", "hidden_scale", "lut_input_scale"], 3),
        &["boxes scale", "size_scale"],
        &["boxes scale", "center_scale"],
        &["x_scale", "s_scale", "y_scale"],
        &["x_scale"],
        &["output_scale"],
        &["input_scale"],
        &io,
        &["grid scale"],
        &["grid scale"],
        &grids,
        &grids,
        &layer,
        &add,
        &io,
        &io,
        &softmax,
    ];
    for (builder, names) in names.into_iter().enumerate() {
        assert_eq!(
            refusal(builder, usize::MAX, 0.0),
            Ok(()),
            "builder {builder}"
        );
        for (bad, &name) in names.iter().enumerate() {
            for value in UNUSABLE {
                let error = refusal(builder, bad, value).unwrap_err();
                assert_eq!(error.argument(), name, "builder {builder}, scale {bad}");
                let same = error.value() == f64::from(value) || value.is_nan();
                assert!(same, "builder {builder}, scale {bad} = {value}: {error}");
            }
        }
    }
}

/// The other things that are refused, by the name the error gives them.
#[test]
fn errors_name_the_argument() {
    let good = Quantization::new(0.5, 3);
    let dense = |weights, biases, input, output, qmin| {
        let error = build_dense(&[[weights]], &[biases], input, output, qmin..=4).unwrap_err();
        error.argument()
    };
    assert_eq!(dense(f32::NAN, 0.0, good, good, 0), "weights");
    assert_eq!(dense(0.5, f32::NAN, good, good, 0), "biases");
    assert_eq!(
        dense(
            0.5,
            f32::MAX,
            Quantization::new(1e-30, 0),
            Quantization::new(1e36, 0),
            0
        ),
        "biases"
    );
    assert_eq!(
        dense(0.5, 0.0, Quantization::new(0.5, 128), good, 0),
        "input zero point"
    );
    assert_eq!(
        dense(0.5, 0.0, good, Quantization::new(0.5, -129), 0),
        "output zero point"
    );
    assert_eq!(dense(0.5, 0.0, good, good, 5), "the range's start");

    let range = |fmin, fmax, qmax| {
        let error = affine_params_asymmetric(fmin, fmax, -128..=qmax).unwrap_err();
        error.argument()
    };
    assert_eq!(range(f32::NAN, 1.0, 127), "fmin");
    assert_eq!(range(0.0, f32::INFINITY, 127), "fmax");
    assert_eq!(range(0.0, 1.0, -129), "the range's start");
    assert_eq!(range(-f32::MAX, f32::MAX, 127), "the range's scale");

    // Every builder that takes an output range refuses one that starts above its end, and takes one of a single value.
    let swapped = |low, high| {
        [
            build_requantizer(0.5, 0.5, Quantization::new(0.5, 0), low..=high).err(),
            build_rescaler(0.5, Quantization::new(0.5, 0), low..=high).err(),
            build_mul_requantizer(0.5, 0.5, Quantization::new(0.5, 0), low..=high).err(),
            build_add(good, good, good, low..=high).err(),
            build_qvalue_to_affine_int_params::<crate::Q8_8>(Quantization::new(0.5, 0), low..=high)
                .err(),
            wide::build_requantizer(0.5, 0.5, Quantization::new(0.5, 0), low..=high).err(),
            wide::build_add(
                Quantization::new(0.5, 0),
                Quantization::new(0.5, 0),
                Quantization::new(0.5, 0),
                low..=high,
            )
            .err(),
        ]
    };
    assert_eq!(swapped(5, 5), [None; 7]);
    for (builder, error) in swapped(6, 5).into_iter().enumerate() {
        let expected = CalibrationError::new("the range's start", 6.0, "at most its end");
        assert_eq!(error, Some(expected), "builder {builder}");
    }

    let mut out = [7; 1];
    let mut beta = |beta, scale| quantize_layer_norm_beta(&[beta], scale, &mut out);
    assert_eq!(beta(f32::NAN, 0.5).unwrap_err().argument(), "beta");
    assert_eq!(beta(1.0, 0.0).unwrap_err().argument(), "output_scale");
    assert_eq!(out, [7]);
    let epsilon = |epsilon, scale| quantize_layer_norm_epsilon(epsilon, scale).unwrap_err();
    assert_eq!(epsilon(f32::INFINITY, 0.5).argument(), "epsilon");
    assert_eq!(epsilon(1e-5, -0.5).argument(), "input_scale");
}

/// The int8 layer against the real one, over inputs of the whole range: the largest
/// error in output steps, less what rounding each weight to 1/127 of its output's
/// largest explains.
fn largest_dense_error<const IN: usize, const OUT: usize>(
    weights: &[[f32; OUT]; IN],
    biases: &[f32; OUT],
    input: Quantization,
    output: Quantization,
) -> f64 {
    let params = build_dense(weights, biases, input, output, -128..=127).unwrap();
    let mut worst = 0.0f64;
    for step in 0..=255usize {
        let x: [i8; IN] = core::array::from_fn(|i| ((step * (i + 1)) % 256) as u8 as i8);
        let y = written(|y| params.layer().forward(&x, y));
        for o in 0..OUT {
            let real: f64 = (0..IN)
                .map(|i| f64::from(weights[i][o]) * f64::from(dequantize(x[i], input)))
                .sum::<f64>()
                + f64::from(biases[o]);
            let (low, high) = (dequantize(-128, output), dequantize(127, output));
            let held = real.clamp(f64::from(low), f64::from(high));
            let got = f64::from(dequantize(y[o], output));
            let largest = (0..IN).fold(0.0f32, |m, i| m.max(weights[i][o].abs()));
            let rounding: f64 = (0..IN)
                .map(|i| f64::from(dequantize(x[i], input)).abs())
                .sum::<f64>()
                * f64::from(largest)
                / 254.0;
            worst = worst.max(((got - held).abs() - rounding) / f64::from(output.scale));
        }
    }
    worst
}

#[test]
fn dense_layers_from_real_weights() {
    let input = Quantization::new(1.0 / 128.0, 5);
    let output = Quantization::new(1.0 / 40.0, -20);
    // An ordinary output, one with small weights, one of zeros with a bias, one
    // whose bias is far larger than its weights, and one that saturates.
    let weights = [
        [0.7f32, 0.001, 0.0, 1e-9, 9.0],
        [-0.2, -0.0004, 0.0, -1e-9, 5.0],
        [0.4, 0.0007, 0.0, 0.0, -3.0],
    ];
    let error = largest_dense_error(&weights, &[0.3, 0.5, 1.234, -1.5, 0.25], input, output);
    assert!(error < 0.51, "{error} steps");
    // Small weights beside an ordinary bias still use the whole range.
    let params = build_dense(&weights, &[0.5; 5], input, output, -128..=127).unwrap();
    assert_eq!(params.weights[1], [127, -51, 89]);
    // A bias past the output's range, on every side.
    let error = largest_dense_error(&[[0.5f32, -0.5]], &[1e30, -1e30], input, output);
    assert!(error < 0.51, "{error} steps");
}

/// The int8 layer of the sums, followed by the table, against the float layer.
#[test]
fn a_tanh_layer_becomes_a_dense_layer_and_a_table() {
    let mut layer = crate::Dense::<f32, crate::Linear, 2, 3>::default();
    layer.set_weights(&[[1.5, -0.75, 0.25], [-0.5, 2.0, 1.0]]);
    layer.set_bias_weights(&[0.125, -0.5, 0.75]);
    let inputs =
        || (-10..=10).flat_map(|a| (-10..=10).map(move |b| [a, b].map(|v| v as f32 / 10.0)));

    let (mut input, mut sums) = (RangeObserver::new(), RangeObserver::new());
    for x in inputs() {
        input.observe_all(&x);
        sums.observe_all(&layer.pre_activations(&x));
    }
    let grid = |r: &RangeObserver| affine_params_asymmetric(r.min_value, r.max_value, -128..=127);
    let (input, sums) = (grid(&input).unwrap(), grid(&sums).unwrap());
    let output = Quantization::new(1.0 / 128.0, 0);
    let (weights, biases) = (layer.weights(), layer.bias_weights());
    let int8 = build_dense(&weights, &biases, input, sums, -128..=127).unwrap();
    let table = build_tanh_lut(sums, output).unwrap();

    for x in inputs() {
        let q = written(|y| {
            int8.layer()
                .forward(&x.map(|v| quantize(v, input, -128..=127)), y)
        });
        for (q, sum) in q.into_iter().zip(layer.pre_activations(&x)) {
            let y = dequantize(crate::int8::apply_lut(q, &table), output);
            assert!((y - sum.tanh()).abs() < 0.03, "{x:?}: {y} for tanh {sum}");
        }
    }
}

#[test]
fn dense_layers_refuse_unusable_values() {
    let build = |w: f32, b: f32, input: Quantization, output: Quantization| {
        build_dense(
            &[[0.5, w], [0.5, 0.5]],
            &[0.5, b],
            input,
            output,
            -128..=127,
        )
        .is_ok()
    };
    let good = Quantization::new(0.5, 3);
    assert!(build(0.5, 0.5, good, good));
    assert!(build(0.0, 0.0, good, good) && build(f32::MAX, f32::MAX, good, good));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!build(bad, 0.5, good, good) && !build(0.5, bad, good, good));
    }
    for bad in UNUSABLE {
        assert!(
            !build(0.5, 0.5, Quantization::new(bad, 3), good)
                && !build(0.5, 0.5, good, Quantization::new(bad, 3))
        );
    }
    for bad in [-129, 128] {
        assert!(
            !build(0.5, 0.5, Quantization::new(0.5, bad), good)
                && !build(0.5, 0.5, good, Quantization::new(0.5, bad))
        );
    }
    // The weight scale that this bias asks for is past the largest f32.
    assert!(!build(
        0.5,
        f32::MAX,
        Quantization::new(1e-30, 0),
        Quantization::new(1e36, 0)
    ));
    let (low, high) = (5, 4);
    assert!(build_dense(&[[0.5]], &[0.0], good, good, low..=high).is_err());
}

/// Constants of a layer that are no numbers, in every place.
#[test]
fn constants_that_are_not_finite_are_refused() {
    for value in [f32::NAN, f32::INFINITY] {
        for place in 0..5 {
            let v = |k: usize| [0.5, if k == place { value } else { 0.5 }];
            let ssm = build_ssm_params(&v(0), &v(1), &v(2), Some(&v(3)), 0.5, 0.5, 0.5);
            assert_eq!(ssm.is_ok(), place == 4, "state space {place}");
            let gate = build_selective_gate_params(&v(0), &v(1), 0.5);
            assert_eq!(gate.is_ok(), place > 1, "gate {place}");
            let norm = build_batch_norm_params(&v(0), &v(1), &v(2), &v(3), 0.001, 0.5, 0.5);
            // An infinite variance only makes the channel's scale 0.
            let harmless = place == 4 || (place == 3 && value.is_infinite());
            assert_eq!(norm.is_ok(), harmless, "batch norm {place}");
        }
    }
    // A variance below zero has no root.
    let one = [1.0f32];
    assert!(build_batch_norm_params(&one, &one, &one, &[-1.0], 0.001, 0.5, 0.5).is_err());
}

/// A NaN anywhere in the calibration data or the weights reaches the
/// functions that refuse it.
#[test]
fn a_nan_is_not_lost() {
    for at in 0..3 {
        let mut values = [-1.0f32, 2.0, 0.5];
        values[at] = f32::NAN;
        let mut range = RangeObserver::new();
        range.observe_all(&values);
        let (lo, hi) = (range.min_value, range.max_value);
        assert!(affine_params_asymmetric(lo, hi, -128..=127).is_err());
        assert!(affine_params_symmetric(lo, hi, 127).is_err());

        let [first, second] = per_channel_symmetric_scales(&[values, [1.27; 3]], 127);
        assert!(build_requantizer(0.5, first, Quantization::new(0.5, 0), -128..=127).is_err());
        assert!(build_requantizer(0.5, second, Quantization::new(0.5, 0), -128..=127).is_ok());

        let Int4Weights {
            codes,
            scales: [first, second],
        } = quantize_int4_per_channel(&[values, [1.4; 3]]);
        assert!(first.is_nan());
        assert_eq!((codes[1], second), ([7; 3], 1.4 / 7.0));
    }
}

#[test]
fn impossible_ranges_are_refused() {
    let argument = |range: Result<Quantization, CalibrationError>| range.map_err(|e| e.argument());
    let asymmetric =
        |fmin, fmax, qmin, qmax| argument(affine_params_asymmetric(fmin, fmax, qmin..=qmax));
    assert_eq!(asymmetric(5.0, -5.0, -128, 127), Err("fmin"));
    assert_eq!(asymmetric(-1.0, -5.0, -128, 127), Err("fmin"));
    assert_eq!(asymmetric(5.0, 1.0, -128, 127), Err("fmin"));
    assert_eq!(asymmetric(0.0, 0.0, 127, -128), Err("the range's start"));
    // An end of 0: the range is widened to 0 anyway.
    assert_eq!(
        asymmetric(0.0, -3.0, -128, 127),
        Ok(Quantization::new(1.0, -128))
    );
    assert_eq!(
        asymmetric(3.0, 0.0, -128, 127),
        Ok(Quantization::new(1.0, -128))
    );
    assert_eq!(asymmetric(-3.0, -3.0, 0, 3), Ok(Quantization::new(1.0, 3)));

    assert_eq!(
        argument(affine_params_symmetric(-1.0, 1.0, -1)),
        Err("qmax")
    );
    assert_eq!(
        affine_params_symmetric(-1.0, 1.0, 0),
        Ok(Quantization::new(1.0, 0))
    );
    assert!(per_channel_symmetric_scales(&[[1.0]], -1)[0].is_nan());
    assert_eq!(per_channel_symmetric_scales(&[[1.0]], 0), [1.0]);
    // A NaN is refused, or kept, also where the scale would be 1 for any other value.
    assert_eq!(asymmetric(f32::NAN, 1.0, 3, 3), Err("fmin"));
    assert_eq!(
        argument(affine_params_symmetric(0.0, f32::NAN, 0)),
        Err("fmax")
    );
    assert!(per_channel_symmetric_scales(&[[f32::NAN]], 0)[0].is_nan());
}

#[test]
fn impossible_frequencies_are_refused() {
    let filters = |rate, low, high| {
        build_mel_filterbank::<16, 2, 18>(rate, low, high)
            .map(|_| ())
            .map_err(|e| e.argument())
    };
    let edges =
        |rate, hz: &[f64; 3]| build_band_edges_from_hz::<16, 3>(rate, hz).map_err(|e| e.argument());
    for rate in [0.0, -16000.0, f64::NAN, f64::INFINITY] {
        assert_eq!(filters(rate, 20.0, 8000.0), Err("sample_rate"));
        assert_eq!(edges(rate, &[0.0, 1.0, 2.0]), Err("sample_rate"));
    }
    assert_eq!(filters(16000.0, 20.0, 8000.0), Ok(()));
    assert_eq!(filters(16000.0, 0.0, 8000.0), Ok(()));
    for low in [-700.0, -0.1, f64::NAN, 8000.0, 9000.0] {
        assert_eq!(filters(16000.0, low, 8000.0), Err("f_min"));
    }
    assert_eq!(filters(16000.0, 20.0, f64::INFINITY), Err("f_max"));

    // Bins of 1,000 Hz. Infinite edges are the first and the last bin limit.
    assert_eq!(edges(16000.0, &[-5.0, 1000.0, 1000.0]), Ok([0, 1, 1]));
    let all = [f64::NEG_INFINITY, 0.0, f64::INFINITY];
    assert_eq!(edges(16000.0, &all), Ok([0, 0, 9]));
    assert_eq!(edges(16000.0, &[0.0, f64::NAN, 1.0]), Err("edges_hz"));
    assert_eq!(edges(16000.0, &[0.0, 2.0, 1.0]), Err("edges_hz"));
}

/// Weights so small that their scale is 0 in an `f32` make a channel of zeros, not
/// a refused model.
#[test]
fn a_channel_of_tiny_weights_is_a_channel_of_zeros() {
    let tiny = [f32::from_bits(1), 0.0];
    let scales = per_channel_symmetric_scales(&[tiny, [1.27, 0.0]], 127);
    assert_eq!(scales, [1.0, 1.27 / 127.0]);
    assert_eq!(
        quantize(tiny[0], Quantization::new(scales[0], 0), -127..=127),
        0
    );
    let weights = quantize_int4_per_channel(&[tiny, [0.7, 0.0]]);
    assert_eq!(weights.codes, [[0, 0], [7, 0]]);
    assert_eq!(weights.scales, [1.0, 0.7 / 7.0]);
}

#[test]
fn ranges_without_a_scale_are_refused() {
    let params = |fmin, fmax, qmin, qmax| affine_params_asymmetric(fmin, fmax, qmin..=qmax);
    assert!(params(0.0, f32::INFINITY, -128, 127).is_err());
    assert!(params(f32::NEG_INFINITY, 0.0, -128, 127).is_err());
    assert!(params(-f32::MAX, f32::MAX, -128, 127).is_err()); // too wide
    // Too narrow for a scale above zero.
    assert_eq!(
        params(0.0, f32::from_bits(1), -128, 127),
        Ok(Quantization::new(1.0, -128))
    );
    assert_eq!(
        params(-f32::from_bits(1), 0.0, -128, 127),
        Ok(Quantization::new(1.0, -128))
    );
    assert!(params(0.0, 1.0, 127, -128).is_err());
    assert_eq!(
        params(0.0, 0.0, -128, 127),
        Ok(Quantization::new(1.0, -128))
    );
    assert!(affine_params_symmetric(0.0, f32::INFINITY, 127).is_err());
    assert_eq!(
        affine_params_symmetric(0.0, f32::from_bits(1), 127),
        Ok(Quantization::new(1.0, 0))
    );
    assert_eq!(
        affine_params_symmetric(0.0, 0.0, 127),
        Ok(Quantization::new(1.0, 0))
    );
}

/// Zero points for which `q - zero_point` leaves the `i32` range.
#[test]
fn zero_points_at_the_ends_of_i32() {
    assert_eq!(
        dequantize(127, Quantization::new(1.0, i32::MIN)),
        2_147_483_648.0
    );
    // tanh and sigmoid of about -2^31 and 2^31 for every input.
    for (zero_point, tanh, sigmoid) in [(i32::MAX, -100, 0), (i32::MIN, 100, 100)] {
        assert_eq!(
            build_tanh_lut(
                Quantization::new(1.0, zero_point),
                Quantization::new(0.01, 0)
            )
            .unwrap(),
            [tanh; 256]
        );
        assert_eq!(
            build_sigmoid_lut(
                Quantization::new(1.0, zero_point),
                Quantization::new(0.01, 0)
            )
            .unwrap(),
            [sigmoid; 256]
        );
    }
    let two_31 = 2_147_483_648.0;
    assert_eq!(
        build_detection_center_table(Quantization::new(1.0, i32::MIN), 2.0).unwrap()[255],
        two_31 / 2.0
    );
    assert_eq!(
        build_detection_center_table(Quantization::new(1.0, i32::MAX), 2.0).unwrap()[0],
        -two_31 / 2.0
    );
    assert_eq!(
        build_detection_half_size_table(Quantization::new(1.0, i32::MIN), two_31 as f32).unwrap()
            [255],
        0.5 * 1f64.exp()
    );
    assert_eq!(
        detection_score_threshold(Quantization::new(1.0, i32::MIN), 0.0),
        -128
    );
    assert_eq!(
        detection_score_threshold(Quantization::new(1.0, i32::MAX), 0.0),
        128
    );
    // The widest output range.
    assert_eq!(
        affine_params_asymmetric(0.0, 4_294_967_296.0, i32::MIN..=i32::MAX).unwrap(),
        Quantization::new(1.0, i32::MIN)
    );
}

// Known answers from tinymind unit_test/quantization.
#[test]
fn quantize_multiplier_cases() {
    let quantized = |ratio| {
        let Multiplier { multiplier, shift } = quantize_multiplier(ratio);
        (multiplier, shift)
    };
    assert_eq!(quantized(0.0), (0, 0));
    // frexp(1.0) = 0.5 * 2^1.
    assert_eq!(quantized(1.0), (1 << 30, -1));
    assert_eq!(quantized(0.5), (1 << 30, 0));
    // A mantissa that rounds up to 2^31 is renormalised.
    assert_eq!(quantized(1.0 - 1e-10), (1 << 30, -1));
    // The shift stays in -31..=31; values from the C++.
    assert_eq!(quantized(2f64.powi(-31)), (1 << 30, 30));
    assert_eq!(quantized(2f64.powi(-32)), (1 << 30, 31));
    assert_eq!(quantized(0.75 * 2f64.powi(-32)), (0, 0));
    assert_eq!(quantized(2f64.powi(-40)), (0, 0));
    assert_eq!(quantized(1e-12), (0, 0));
    assert_eq!(quantized(2f64.powi(30)), (1 << 30, -31));
    assert_eq!(quantized(2f64.powi(31)), (1 << 30, -31));
    assert_eq!(quantized(0.75 * 2f64.powi(32)), (1_610_612_736, -31));
    assert_eq!(quantized(2f64.powi(40)), (1 << 30, -31));
    assert_eq!(quantized(1e15), (1_907_348_633, -31));
    // A ratio below 2^-32 rounds every accumulator to 0, so the output is
    // the zero point; a left shift past 31 saturates exactly as 31 does.
    let rq = |(multiplier, shift)| Requantizer {
        multiplier,
        shift,
        zero_point: 3,
        qmin: -128,
        qmax: 127,
    };
    for acc in [i32::MIN, -1 << 20, -2, -1, 0, 1, 2, 1 << 20, i32::MAX] {
        assert_eq!(rq(quantized(2f64.powi(-40))).apply(acc), 3);
        assert_eq!(rq((1 << 30, -41)).apply(acc), rq((1 << 30, -31)).apply(acc));
    }
    let unity = build_requantizer(1.0, 1.0, Quantization::new(1.0, 0), -128..=127).unwrap();
    assert_eq!(unity.apply(42), 42);
    let half = build_requantizer(1.0, 0.5, Quantization::new(1.0, 0), -128..=127).unwrap();
    assert_eq!(half.apply(100), 50);
}

#[test]
fn frexp_matches_c() {
    for (x, m, e) in [
        (1.0, 0.5, 1),
        (0.75, 0.75, 0),
        (3.0, 0.75, 2),
        (-3.0, -0.75, 2),
        (f64::MIN_POSITIVE, 0.5, -1021),
        (f64::MIN_POSITIVE / 4.0, 0.5, -1023),
    ] {
        assert_eq!(frexp(x), (m, e), "frexp({x})");
    }
}

#[test]
fn quantize_rounds_half_away_and_saturates() {
    assert_eq!(quantize(0.5, Quantization::new(1.0, 0), -128..=127), 1);
    assert_eq!(quantize(-0.5, Quantization::new(1.0, 0), -128..=127), -1);
    assert_eq!(quantize(1000.0, Quantization::new(1.0, 0), -128..=127), 127);
    assert_eq!(
        quantize(-1000.0, Quantization::new(1.0, 0), -128..=127),
        -128
    );
    assert_eq!(dequantize(-128, Quantization::new(0.5, -128)), 0.0);
}

#[test]
fn range_observer_starts_from_its_first_value() {
    let mut obs = RangeObserver::new();
    assert!(!obs.has_data);
    obs.observe(5.0);
    assert_eq!((obs.min_value, obs.max_value), (5.0, 5.0));
    obs.observe_all(&[7.0, 6.0, 2.5]);
    assert_eq!((obs.min_value, obs.max_value), (2.5, 7.0));
    assert!(obs.has_data);
}

#[test]
fn symmetric_params_cover_the_larger_magnitude() {
    assert_eq!(
        affine_params_symmetric(-4.0, 2.0, 127).unwrap(),
        Quantization::new(4.0 / 127.0, 0)
    );
    assert_eq!(
        affine_params_symmetric(-1.0, 3.0, 127).unwrap(),
        Quantization::new(3.0 / 127.0, 0)
    );
    assert_eq!(
        affine_params_symmetric(0.0, 0.0, 127).unwrap(),
        Quantization::new(1.0, 0)
    );
    assert_eq!(
        affine_params_symmetric(-1.0, 1.0, 0).unwrap(),
        Quantization::new(1.0, 0)
    );
}

/// Zero points and ends of a range past the integer type: the nearest value it holds.
#[test]
fn zero_points_and_ranges_past_the_type_are_limited() {
    let (low, high) = (
        Quantization::new(0.5, -40_000),
        Quantization::new(0.5, 40_000),
    );
    let past = -40_000..=40_000;
    let fields = |r: Requantizer| (r.zero_point, r.qmin, r.qmax);
    let r = build_requantizer(0.5, 0.5, low, past.clone()).unwrap();
    assert_eq!(fields(r), (-128, -128, 127));
    let add = build_add(low, high, high, past.clone()).unwrap();
    assert_eq!(
        (add.input_a_zero_point, add.input_b_zero_point),
        (-128, 127)
    );
    assert_eq!(fields(add.output_requantizer), (127, -128, 127));

    let fields = |r: crate::int16x8::Requantizer| (r.zero_point, r.qmin, r.qmax);
    let r = wide::build_requantizer(0.5, 0.5, low, past.clone()).unwrap();
    assert_eq!(fields(r), (-32768, -32768, 32767));
    let add = wide::build_add(low, high, high, past).unwrap();
    assert_eq!(
        (add.input_a_zero_point, add.input_b_zero_point),
        (-32768, 32767)
    );
    let r = add.output_requantizer;
    assert_eq!((r.zero_point, r.qmin, r.qmax), (32767, -32768, 32767));
}

/// A detector has no nearest zero point to fall back on: its score would be wrong.
#[test]
fn reconstruction_errors_need_zero_points_that_the_type_holds() {
    let grid = |zero_point| Quantization::new(0.5, zero_point);
    let narrow =
        |a, b| build_reconstruction_error::<i8>(grid(a), grid(b)).map_err(|e| e.argument());
    let wide = |a, b| build_reconstruction_error::<i16>(grid(a), grid(b)).map_err(|e| e.argument());
    assert!(narrow(-128, 127).is_ok() && wide(-32768, 32767).is_ok());
    for past in [-129, 128] {
        assert_eq!(narrow(past, 0).unwrap_err(), "input zero point");
        assert_eq!(narrow(0, past).unwrap_err(), "output zero point");
    }
    for past in [-32769, 32768] {
        assert_eq!(wide(past, 0).unwrap_err(), "input zero point");
        assert_eq!(wide(0, past).unwrap_err(), "output zero point");
    }
}

#[test]
fn a_batch_norm_that_cannot_be_folded_changes_nothing() {
    let fold = |weights: &mut [f32], mean: f32, beta: f32, variance: f32| {
        let mut biases = [5.0, 6.0];
        let result = fold_batch_norm(
            weights,
            &mut biases,
            &[1.0, 2.0],
            &[0.5, beta],
            &[1.0, mean],
            &[1.0, variance],
            0.0,
        );
        (result.is_ok(), biases)
    };
    let mut weights = [1.0, 2.0, 3.0, 4.0];
    let nan = f32::NAN;
    // The second filter is the bad one, so a check inside the loop would come too late.
    for (mean, beta, variance) in [(nan, 0.0, 1.0), (0.0, nan, 1.0), (0.0, 0.0, -1.0)] {
        assert_eq!(
            fold(&mut weights, mean, beta, variance),
            (false, [5.0, 6.0])
        );
    }
    assert_eq!(fold(&mut weights[..3], 0.0, 0.0, 1.0), (false, [5.0, 6.0]));
    assert_eq!(weights, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(fold(&mut weights, 0.0, 0.0, 4.0), (true, [4.5, 6.0]));
    assert_eq!(weights, [1.0, 2.0, 3.0, 4.0]);
}
