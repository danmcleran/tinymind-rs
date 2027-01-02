//! Calls every public function of `tinymind` that runs on a device (not the
//! host-side builders, which need `std`) with inputs the optimiser cannot
//! see (`black_box`), so no check can be folded away by knowing the values.
//! Linking succeeds only if no panic is reachable from any of it.

#![no_std]
#![no_main]

use core::hint::black_box;

use core::mem::size_of;
use tinymind::head::{
    DenseHead, ManhattanDistance, PrototypeHead, SoftmaxCrossEntropyLoss, SoftmaxExp,
    SquaredErrorLoss,
};
use tinymind::int8::bridge::{self as qbridge, AffineToQValueIntParams, QValueToAffineIntParams};
use tinymind::int8::{
    self, BandTable, GruParams, LstmParams, Palette, QAdd, QAddBroadcast, QArgMax, QAvgPool2D,
    QBandEnergies, QBatchMatMul, QConcat, QConcatSlice, QConcatSliceRequantized, QConv2D,
    QConv2DGeneral, QConv2DInt4, QConv2DPalettized, QConv2DPerChannel, QConvTranspose2D, QDense,
    QDenseInt4, QDensePalettized, QDensePerChannel, QDepthwiseConv2D, QDepthwiseConv2DInt4,
    QDepthwiseConv2DPalettized, QDiagGaussianAnomaly, QEmbedding, QFft1D, QFomoDecoder,
    QFomoDetection, QFomoWorkspace, QGaussianAnomaly, QGlobalAvgPool2D, QGruCell, QKMeansAnomaly,
    QKMeansAnomalyTrainer, QLayerNorm1D, QLogMelSpectrogram, QLstmCell, QLstmSequence, QMaxPool2D,
    QMelWorkspace, QMfcc, QMinMaxBroadcast, QMul, QMulBroadcast, QPRelu, QPad2D, QPointwiseConv2D,
    QPointwiseConv2DPerChannel, QPositionalEncoding1D, QRFft1D, QReconstructionError, QReduceMax,
    QResizeBilinear2D, QResizeNearest2D, QSelectiveStateSpace1D, QSlice, QSoftmax, QStateSpace1D,
    QSub, QSubBroadcast, QSvdf, QTimeStats, QTranspose, QTtaAdapter, QTtaCalibrator, QTtaTargets,
    Requantizer, SsmCoefficients, bands_from_edges, fomo_to_pixels, inv_sqrt_q30,
    pack_palette_indices, palette_index,
};
use tinymind::int8::{
    QAttention1D, QAttentionScratch, QAttentionSoftmax1D, QAttentionSoftmaxScratch,
    QCausalAttention1D, QCausalAttentionSoftmax1D, QCausalSoftmaxScratch, QCrossAttention1D,
    QCrossAttentionScratch, QCrossAttentionSoftmax1D, QCrossSoftmaxScratch, QLinearKvState,
    QMultiHeadLinearAttention1D, QSoftmaxKvCache, softmax_lut_index,
};
use tinymind::int8::{QBatchNorm1D, QBatchNorm2D, QBatchNormChannelParams, Quantization};
use tinymind::int16x8;
use tinymind::qlearn;
use tinymind::rand::GlibcRand;
use tinymind::recurrent::{ElmanNetwork, GruNetwork, InferenceElman, LstmNetwork};
use tinymind::training::{EarlyStopping, Scheduled, ScheduledSampling, StepDecay, WeightDecay};
use tinymind::tree::{self, QCompactTree, QCompactTreeNode, QDecisionTree, QGbdt, QTreeNode};

use tinymind::{
    Activation, Adam, AdamFloat, Dense, InferenceDense, InferenceNetwork, InferencePerceptron,
    Linear, MultilayerPerceptron, NeuralNetwork, Q8_8, Q16_16, QValueRoundUp, Relu, RmsProp,
    RmsPropFloat, Saturating, Scalar, Sgd, Sigmoid, Sqrt, Tanh,
};

/// What `run` writes into an array of zeros.
fn output<T: Copy + Default, const N: usize>(run: impl FnOnce(&mut [T; N])) -> [T; N] {
    let mut output = [T::default(); N];
    run(&mut output);
    output
}

/// Every `QValue` operation on run-time operands.
fn arithmetic() {
    let (a, b) = (
        Q16_16::from_raw(black_box(1)),
        Q16_16::from_raw(black_box(2)),
    );
    let n = black_box(3);
    black_box((a + b, a - b, a * b, a / b, a.div_int(n), a < b, a == b));
    black_box((a.mul_round_toward_zero(b), a.mul_round_nearest(b)));
    black_box((
        Q16_16::from_int(n),
        Q16_16::pow2_neg(black_box(40)),
        a.raw(),
    ));
    black_box((
        a.is_within_zero_tolerance(),
        a.to_f64(),
        Q16_16::from_f64_trunc(black_box(0.5)),
        Q16_16::from_f64(black_box(0.5)),
    ));
    let mut c = a;
    c += b;
    black_box((
        c,
        <Q16_16 as Scalar>::pow2_neg(black_box(2)),
        Scalar::div_int(a, n),
    ));

    black_box((a.mul_int(n), Q8_8::from_raw(black_box(3)).mul_int(n)));
    let (r, t) = (
        tinymind::QValueRoundUp::<i32, 20>::from_raw(black_box(1)),
        tinymind::QValueRoundUp::<i16, 8>::from_raw(black_box(2)),
    );
    black_box((
        r * r,
        r / r,
        r.mul_int(n),
        r.div_int(n),
        r.mul_round_nearest(r),
    ));
    black_box((t * t, t / t, t.mul_int(n), t.div_int(n), t.sqrt()));
    let (a, b) = (Q8_8::from_raw(black_box(1)), Q8_8::from_raw(black_box(2)));
    black_box((a + b, a - b, a * b, a / b, a.div_int(n), a < b, a == b));
    black_box((a.mul_round_toward_zero(b), a.mul_round_nearest(b)));
    black_box((Q8_8::from_int(n), Q8_8::pow2_neg(black_box(40)), a.raw()));
    black_box((
        a.is_within_zero_tolerance(),
        a.to_f64(),
        Q8_8::from_f64_trunc(black_box(0.5)),
        Q8_8::from_f64(black_box(0.5)),
    ));
}

/// Every `Saturating` operation, in both rounding types and storage widths.
#[inline(never)]
fn saturating() {
    let n = black_box(3);
    let (a, b) = (
        Saturating(Q16_16::from_raw(black_box(1))),
        Saturating(Q16_16::from_raw(black_box(2))),
    );
    let mut c = a;
    c += b;
    black_box((c, a - b, a * b, a / b, a.mul_int(n), a.div_int(n), a.sqrt()));
    black_box((a.mul_round_toward_zero(b), a.mul_round_nearest(b), a < b));
    black_box((
        <Saturating<Q16_16> as Scalar>::pow2_neg(black_box(40)),
        Scalar::div_int(a, n),
        Saturating::<Q16_16>::ONE,
    ));
    let (a, b) = (
        Saturating(Q8_8::from_raw(black_box(1))),
        Saturating(Q8_8::from_raw(black_box(2))),
    );
    black_box((
        a + b,
        a - b,
        a * b,
        a / b,
        a.mul_int(n),
        a.div_int(n),
        a.sqrt(),
    ));
    black_box((a.mul_round_toward_zero(b), a.mul_round_nearest(b)));
    black_box((
        <Tanh as Activation<Saturating<Q8_8>>>::activate(a),
        <Sigmoid as Activation<Saturating<Q8_8>>>::derivative(b),
        <Tanh as Activation<Saturating<Q16_16>>>::derivative(Saturating(Q16_16::from_raw(
            black_box(7),
        ))),
        <Sigmoid as Activation<Saturating<Q16_16>>>::activate(Saturating(Q16_16::from_raw(
            black_box(7),
        ))),
    ));
    let (r, t) = (
        Saturating(tinymind::QValueRoundUp::<i32, 20>::from_raw(black_box(1))),
        Saturating(tinymind::QValueRoundUp::<i16, 8>::from_raw(black_box(2))),
    );
    black_box((r + r, r - r, r * r, r / r, r.mul_int(n), r.div_int(n)));
    black_box((
        t * t,
        t / t,
        t.mul_round_nearest(t),
        t.mul_round_toward_zero(t),
    ));
}

fn activations() {
    let x = Q16_16::from_raw(black_box(5));
    black_box((Relu::activate(x), Relu::derivative(x)));
    black_box((Tanh::activate(x), Tanh::derivative(x)));
    black_box((Sigmoid::activate(x), Sigmoid::derivative(x)));
    let y = Q8_8::from_raw(black_box(5));
    black_box((
        <Relu as Activation<Q8_8>>::activate(y),
        <Relu as Activation<Q8_8>>::derivative(y),
    ));
    black_box((
        <Tanh as Activation<Q8_8>>::activate(y),
        <Tanh as Activation<Q8_8>>::derivative(y),
    ));
    black_box((
        <Sigmoid as Activation<Q8_8>>::activate(y),
        <Sigmoid as Activation<Q8_8>>::derivative(y),
    ));
}

/// Build, train and read a network, the way the examples do.
fn network<V, H, O, const IN: usize, const HID: usize, const OUT: usize>(raw: fn(i32) -> V)
where
    V: Scalar,
    H: Activation<V>,
    O: Activation<V>,
{
    let mut rng = GlibcRand::new(black_box(1));
    let mut nn = MultilayerPerceptron::<V, H, O, IN, HID, OUT>::new(|| raw(rng.next_i32()));
    black_box(nn.set_learning_rate(raw(black_box(8192))).is_ok());
    black_box(nn.set_momentum_rate(raw(black_box(4096))).is_ok());
    black_box(nn.set_acceleration_rate(raw(black_box(2048))).is_ok());
    black_box(
        nn.set_gradient_clip(black_box(Some((raw(-4096), raw(4096)))))
            .is_ok(),
    );
    let mut stopper = EarlyStopping::new(black_box(2));
    for _ in 0..black_box(10) {
        let input = [raw(black_box(1)); IN];
        let target = [raw(black_box(2)); OUT];
        nn.feed_forward(&input);
        let error = nn.calculate_error(&target);
        if stopper.should_stop(error) {
            stopper.reset();
        }
        if black_box(error) != V::ZERO {
            nn.train(&target);
        }
    }
    black_box((stopper.best_error(), stopper.patience_counter()));
    let mut sampler = ScheduledSampling::new(black_box(5));
    let mut picked = raw(0);
    for _ in 0..black_box(8) {
        picked = sampler.select_input(raw(black_box(1)), picked, || rng.next_i32() as u32);
        sampler.step();
    }
    black_box((
        picked,
        sampler.teacher_forcing_ratio(),
        sampler.current_step(),
    ));
    black_box(sampler.total_decay_steps());
    sampler.reset();
    black_box(sampler);
    black_box((
        nn.learned_values(),
        nn.layers().0.outputs(),
        nn.learning_rate(),
    ));
    black_box((nn.output_pre_activations(), nn.predicted_class()));
    black_box((nn.layers().0.weights(), nn.layers().0.bias_weights()));
    black_box((nn.layers().1.weights(), nn.layers().1.bias_weights()));

    // The inference-only network, and loading weights back.
    let frozen = black_box(nn.to_inference());
    black_box(frozen.feed_forward(&black_box([raw(1); IN])));
    nn.set_weights(&frozen);
    nn.layers_mut()
        .0
        .set_weights(&black_box([[raw(3); HID]; IN]));
    nn.layers_mut()
        .0
        .set_bias_weights(&black_box([raw(3); HID]));
    nn.layers_mut()
        .1
        .set_weights(&black_box([[raw(3); OUT]; HID]));
    nn.layers_mut()
        .1
        .set_bias_weights(&black_box([raw(3); OUT]));
    black_box(nn.to_inference());
}

/// A network with three hidden layers, trained and read the same way.
fn deep_network<V: Scalar, H: Activation<V>, O: Activation<V>>(raw: fn(i32) -> V) {
    let mut rng = GlibcRand::new(black_box(1));
    let mut nn = NeuralNetwork::<(
        Dense<V, H, 4, 8>,
        Dense<V, H, 8, 6>,
        Dense<V, H, 6, 5>,
        Dense<V, O, 5, 3>,
    )>::new(|| raw(rng.next_i32()));
    black_box(nn.set_learning_rate(raw(black_box(8192))).is_ok());
    black_box(nn.set_momentum_rate(raw(black_box(4096))).is_ok());
    black_box(nn.set_acceleration_rate(raw(black_box(2048))).is_ok());
    black_box(
        nn.set_gradient_clip(black_box(Some((raw(-4096), raw(4096)))))
            .is_ok(),
    );
    for _ in 0..black_box(10) {
        nn.feed_forward(&black_box([raw(1); 4]));
        let target = black_box([raw(2); 3]);
        if black_box(nn.calculate_error(&target)) != V::ZERO {
            nn.train(&target);
        }
    }
    black_box((nn.learned_values(), nn.learning_rate()));
    black_box((nn.output_pre_activations(), nn.predicted_class()));
    let layers = nn.layers_mut();
    black_box((
        layers.0.weights(),
        layers.0.bias_weights(),
        layers.3.outputs(),
    ));
    layers.1.set_weights(&black_box([[raw(3); 6]; 8]));
    layers.2.set_bias_weights(&black_box([raw(3); 5]));
    black_box(layers.1.weights());
    // The inference-only form, both ways.
    let inference = black_box(nn.to_inference());
    black_box(inference.feed_forward(&black_box([raw(1); 4])));
    nn.set_weights(&inference);
    let one = black_box(InferenceDense::<V, H, 8, 6>::new(
        [[raw(5); 6]; 8],
        [raw(-5); 6],
    ));
    nn.layers_mut().1.set_from(&one);
    let single = InferenceNetwork::new((InferenceDense::<V, O, 2, 3>::new(
        black_box([[raw(5); 3]; 2]),
        black_box([raw(-5); 3]),
    ),));
    black_box(single.feed_forward(&black_box([raw(7); 2])));
}

/// tinymind (C++)'s floating-point Adam and RMSprop on f32 and f64 networks
/// (libm's pow and sqrt).
fn adaptive_float() {
    let (Ok(float_adam), Ok(float_rms)) = (
        AdamFloat::new(black_box(0.9), black_box(0.999), black_box(1e-8)),
        RmsPropFloat::new(black_box(0.9), black_box(1e-8)),
    ) else {
        return;
    };
    black_box((float_adam.beta1(), float_adam.beta2(), float_adam.epsilon()));
    black_box((float_rms.decay(), float_rms.epsilon()));
    let mut rng = GlibcRand::new(black_box(3));
    let mut adam =
        NeuralNetwork::<(Dense<f32, Tanh, 2, 4>, Dense<f32, Sigmoid, 4, 1>), _>::with_optimizer(
            || rng.next_i32() as f32 / 2.0e9,
            float_adam,
        );
    let mut rms =
        NeuralNetwork::<(Dense<f64, Relu, 3, 5>, Dense<f64, Linear, 5, 2>), _>::with_optimizer(
            || f64::from(rng.next_i32()) / 2.0e9,
            float_rms,
        );
    black_box(adam.set_gradient_clip(black_box(Some((-1.0, 1.0)))).is_ok());
    for _ in 0..black_box(10) {
        adam.feed_forward(&black_box([1.0, 0.0]));
        adam.train(&black_box([1.0]));
        rms.feed_forward(&black_box([0.5, -0.5, 0.25]));
        rms.train(&black_box([0.1, -0.2]));
    }
    black_box((
        adam.learned_values(),
        adam.optimizer().timestep(),
        rms.learned_values(),
    ));
}

/// Adam and RMSprop on both network types, in both formats, with clipping on.
fn adaptive<V: Scalar + Sqrt>(raw: fn(i32) -> V)
where
    Sigmoid: Activation<V>,
{
    let (Ok(adam), Ok(rmsprop)) = (
        Adam::new(raw(black_box(230)), raw(black_box(255)), raw(black_box(1))),
        RmsProp::new(raw(black_box(230)), raw(black_box(1))),
    ) else {
        return;
    };
    let (Ok(deep_decay), Ok(decay), Ok(schedule)) = (
        WeightDecay::new(rmsprop, raw(black_box(1))),
        WeightDecay::new(Sgd, raw(black_box(66))),
        StepDecay::new(black_box(3), raw(black_box(200))),
    ) else {
        return;
    };
    black_box((adam.beta1(), adam.beta2(), adam.epsilon()));
    black_box((rmsprop.decay(), rmsprop.epsilon(), decay.lambda()));
    black_box((
        schedule.interval(),
        schedule.factor(),
        schedule.steps_since_decay(),
    ));
    let mut rng = GlibcRand::new(black_box(1));
    black_box(Dense::<V, Relu, 4, 8>::default().pre_activations(&black_box([raw(1); 4])));
    let mut mlp = MultilayerPerceptron::<V, Relu, Linear, 4, 8, 3, _>::with_optimizer(
        || raw(rng.next_i32()),
        adam,
    );
    let mut deep = NeuralNetwork::<
        (
            Dense<V, Relu, 4, 8>,
            Dense<V, Relu, 8, 6>,
            Dense<V, Sigmoid, 6, 3>,
        ),
        _,
    >::with_optimizer(|| raw(rng.next_i32()), deep_decay);
    // SGD with weight decay and a schedule.
    let mut decayed = MultilayerPerceptron::<V, Relu, Linear, 4, 8, 3, _>::with_optimizer(
        || raw(rng.next_i32()),
        Scheduled::new(decay, schedule),
    );
    black_box(
        mlp.set_gradient_clip(black_box(Some((raw(-4096), raw(4096)))))
            .is_ok(),
    );
    black_box(
        deep.set_gradient_clip(black_box(Some((raw(-4096), raw(4096)))))
            .is_ok(),
    );
    for _ in 0..black_box(10) {
        let x = black_box([raw(1); 4]);
        let t = black_box([raw(2); 3]);
        mlp.feed_forward(&x);
        mlp.train(&t);
        deep.feed_forward(&x);
        deep.train(&t);
        decayed.feed_forward(&x);
        decayed.train(&t);
    }
    black_box((decayed.learned_values(), decayed.learning_rate()));
    black_box((
        mlp.learned_values(),
        deep.learned_values(),
        mlp.optimizer().timestep(),
    ));
    black_box(raw(black_box(5)).sqrt());
}

/// An LSTM network: sequences with resets, training with clipping, an
/// optimizer, and every getter and setter.
fn lstm<V, H, O, const IN: usize, const HID: usize, const OUT: usize, Opt>(
    raw: fn(i32) -> V,
    opt: Opt,
) where
    V: Scalar,
    H: Activation<V>,
    O: Activation<V>,
    Sigmoid: Activation<V>,
    Tanh: Activation<V>,
    Opt: tinymind::Optimizer<V>,
{
    let mut rng = GlibcRand::new(black_box(1));
    let mut nn =
        LstmNetwork::<V, H, O, IN, HID, OUT, Opt>::with_optimizer(|| raw(rng.next_i32()), opt);
    black_box(nn.set_learning_rate(raw(black_box(8192))).is_ok());
    black_box(nn.set_momentum_rate(raw(black_box(4096))).is_ok());
    black_box(nn.set_acceleration_rate(raw(black_box(2048))).is_ok());
    black_box(
        nn.set_gradient_clip(black_box(Some((raw(-4096), raw(4096)))))
            .is_ok(),
    );
    for step in 0..black_box(10) {
        if black_box(step) == 4 {
            nn.reset_state();
        }
        nn.feed_forward(&black_box([raw(1); IN]));
        let target = black_box([raw(2); OUT]);
        if black_box(nn.calculate_error(&target)) != V::ZERO {
            nn.train(&target);
        }
    }
    black_box((nn.learned_values(), nn.hidden_outputs(), nn.cell_states()));
    black_box((nn.output_pre_activations(), nn.predicted_class()));
    black_box((
        nn.input_weights(),
        nn.input_bias_weights(),
        nn.recurrent_weights(),
    ));
    black_box((
        nn.hidden_weights(),
        nn.hidden_bias_weights(),
        nn.optimizer(),
    ));
    nn.set_input_weights(&black_box([[[raw(3); 4]; HID]; IN]));
    nn.set_input_bias_weights(&black_box([[raw(3); 4]; HID]));
    nn.set_recurrent_weights(&black_box([[[raw(3); 4]; HID]; HID]));
    nn.set_hidden_weights(&black_box([[raw(3); OUT]; HID]));
    nn.set_hidden_bias_weights(&black_box([raw(3); OUT]));
    nn.feed_forward(&black_box([raw(1); IN]));
    black_box(nn.learned_values());
}

/// An Elman network: sequences with resets, training with clipping, an
/// optimizer, and every getter and setter.
fn elman<V, H, O, const IN: usize, const HID: usize, const OUT: usize, Opt>(
    raw: fn(i32) -> V,
    opt: Opt,
) where
    V: Scalar,
    H: Activation<V>,
    O: Activation<V>,
    Opt: tinymind::Optimizer<V>,
{
    let mut rng = GlibcRand::new(black_box(1));
    let mut nn =
        ElmanNetwork::<V, H, O, IN, HID, OUT, Opt>::with_optimizer(|| raw(rng.next_i32()), opt);
    black_box(nn.set_learning_rate(raw(black_box(8192))).is_ok());
    black_box(nn.set_momentum_rate(raw(black_box(4096))).is_ok());
    black_box(nn.set_acceleration_rate(raw(black_box(2048))).is_ok());
    black_box(
        nn.set_gradient_clip(black_box(Some((raw(-4096), raw(4096)))))
            .is_ok(),
    );
    for step in 0..black_box(10) {
        if black_box(step) == 4 {
            nn.reset_state();
        }
        nn.feed_forward(&black_box([raw(1); IN]));
        let target = black_box([raw(2); OUT]);
        if black_box(nn.calculate_error(&target)) != V::ZERO {
            nn.train(&target);
        }
    }
    black_box((nn.learned_values(), nn.hidden_outputs(), nn.learning_rate()));
    black_box((nn.output_pre_activations(), nn.predicted_class()));
    black_box((
        nn.input_weights(),
        nn.input_bias_weights(),
        nn.recurrent_weights(),
    ));
    black_box((
        nn.hidden_weights(),
        nn.hidden_bias_weights(),
        nn.optimizer(),
    ));
    nn.set_input_weights(&black_box([[raw(3); HID]; IN]));
    nn.set_input_bias_weights(&black_box([raw(3); HID]));
    nn.set_recurrent_weights(&black_box([[raw(3); HID]; HID]));
    nn.set_hidden_weights(&black_box([[raw(3); OUT]; HID]));
    nn.set_hidden_bias_weights(&black_box([raw(3); OUT]));
    nn.feed_forward(&black_box([raw(1); IN]));
    black_box(nn.learned_values());
}

/// An inference-only Elman network: two sequences.
fn inference_elman<V, H, O, const IN: usize, const HID: usize, const OUT: usize>(raw: fn(i32) -> V)
where
    V: Scalar,
    H: Activation<V>,
    O: Activation<V>,
{
    let mut rng = GlibcRand::new(black_box(1));
    let nn = black_box(
        ElmanNetwork::<V, H, O, IN, HID, OUT>::new(|| raw(rng.next_i32())).to_inference(),
    );
    for _ in 0..2 {
        let mut state = [V::ZERO; HID];
        for _ in 0..black_box(5) {
            black_box(nn.feed_forward(&black_box([raw(1); IN]), &mut state));
        }
    }
}

fn gru<V, O, const IN: usize, const HID: usize, const OUT: usize, Opt>(raw: fn(i32) -> V, opt: Opt)
where
    V: Scalar,
    O: Activation<V>,
    Sigmoid: Activation<V>,
    Tanh: Activation<V>,
    Opt: tinymind::Optimizer<V>,
{
    let mut rng = GlibcRand::new(black_box(1));
    let mut nn = GruNetwork::<V, O, IN, HID, OUT, Opt>::with_optimizer(|| raw(rng.next_i32()), opt);
    black_box(nn.set_learning_rate(raw(black_box(8192))).is_ok());
    black_box(nn.set_momentum_rate(raw(black_box(4096))).is_ok());
    black_box(nn.set_acceleration_rate(raw(black_box(2048))).is_ok());
    black_box(
        nn.set_gradient_clip(black_box(Some((raw(-4096), raw(4096)))))
            .is_ok(),
    );
    for step in 0..black_box(10) {
        if black_box(step) == 4 {
            nn.reset_state();
        }
        nn.feed_forward(&black_box([raw(1); IN]));
        let target = black_box([raw(2); OUT]);
        if black_box(nn.calculate_error(&target)) != V::ZERO {
            nn.train(&target);
        }
    }
    black_box((nn.learned_values(), nn.hidden_outputs(), nn.learning_rate()));
    black_box((nn.output_pre_activations(), nn.predicted_class()));
    black_box((
        nn.input_weights(),
        nn.input_bias_weights(),
        nn.recurrent_weights(),
    ));
    black_box((
        nn.hidden_weights(),
        nn.hidden_bias_weights(),
        nn.optimizer(),
    ));
    nn.set_input_weights(&black_box([[[raw(3); 3]; HID]; IN]));
    nn.set_input_bias_weights(&black_box([[raw(3); 3]; HID]));
    nn.set_recurrent_weights(&black_box([[[raw(3); 3]; HID]; HID]));
    nn.set_hidden_weights(&black_box([[raw(3); OUT]; HID]));
    nn.set_hidden_bias_weights(&black_box([raw(3); OUT]));
    nn.feed_forward(&black_box([raw(1); IN]));
    black_box(nn.learned_values());
}

// An inference network holds one value per connection and nothing else, on the
// target as on the host (the sizes in docs/xor.md).
const _: () = assert!(size_of::<InferencePerceptron<Q16_16, Tanh, Sigmoid, 2, 4, 1>>() == 68);
const _: () = assert!(size_of::<InferencePerceptron<Q8_8, Tanh, Sigmoid, 2, 3, 1>>() == 26);
const _: () = assert!(size_of::<InferenceElman<Q8_8, Tanh, Sigmoid, 12, 16, 9>>() == 1234);
const _: () = assert!(size_of::<MultilayerPerceptron<Q16_16, Tanh, Sigmoid, 2, 4, 1>>() == 344);
const _: () = assert!(size_of::<MultilayerPerceptron<Q8_8, Tanh, Sigmoid, 2, 3, 1>>() == 136);

/// A model written by the PyTorch importer (generated code must be panic-free too).
#[path = "../../../examples/common/imported_mlp_model.rs"]
mod imported;
/// The importer's classifier (a softmax head).
#[path = "../../../examples/common/imported_classifier_model.rs"]
mod imported_classifier;

/// Convolutional models written by the PyTorch importer: padded, depthwise and
/// pointwise convolutions, max, average and global pooling, flatten, ELU.
#[path = "../../../examples/common/imported_cnn_model.rs"]
mod imported_cnn;
#[path = "../../../examples/common/imported_cnn_elu_model.rs"]
mod imported_cnn_elu;
#[path = "../../../examples/common/imported_cnn_flat_model.rs"]
mod imported_cnn_flat;
/// The voting form (one `QDecisionTree` per tree), on `i16` inputs.
#[path = "../../../examples/common/imported_trees_forest_model.rs"]
mod imported_forest;
#[path = "../../../examples/common/imported_lstm_model.rs"]
mod imported_lstm;
#[path = "../../../examples/common/imported_lstm_i8_model.rs"]
mod imported_lstm_i8;
/// Models written by the ONNX importer: strided, padded and pointwise
/// convolutions (per channel and per tensor), the flatten view, dense layers,
/// tanh/sigmoid tables and the softmax.
#[path = "../../../examples/common/imported_onnx_cnn_model.rs"]
mod imported_onnx_cnn;
/// The same with int4 weights and with int16 activations (16x8).
#[path = "../../../examples/common/imported_onnx_cnn_16x8_model.rs"]
mod imported_onnx_cnn_16x8;
#[path = "../../../examples/common/imported_onnx_cnn_int4_model.rs"]
mod imported_onnx_cnn_int4;
#[path = "../../../examples/common/imported_onnx_cnn_qop_model.rs"]
mod imported_onnx_cnn_qop;
#[path = "../../../examples/common/imported_onnx_mlp_model.rs"]
mod imported_onnx_mlp;
#[path = "../../../examples/common/imported_onnx_resnet_model.rs"]
mod imported_onnx_resnet;
#[path = "../../../examples/common/imported_onnx_resnet_int4_model.rs"]
mod imported_onnx_resnet_int4;
#[path = "../../../examples/common/imported_onnx_resnet_qop_model.rs"]
mod imported_onnx_resnet_qop;
#[path = "../../../examples/common/imported_onnx_resnet_qop_16x8_model.rs"]
mod imported_onnx_resnet_qop_16x8;
/// A model written by the tree importer (generated code must be panic-free too).
#[path = "../../../examples/common/imported_trees_gbdt_model.rs"]
mod imported_trees;
#[path = "../../../examples/common/onnx_digits_model.rs"]
mod onnx_digits;
/// tinymind (C++)'s onnx_digits_int8 models, generated with the arena
/// option: every activation in one arena, viewed with `as_chunks`.
#[path = "../../../examples/common/onnx_digits_16x8_model.rs"]
mod onnx_digits_16x8;
/// The int8 digits model with its convolutions and depthwise layer adapted
/// at test time (the importer's adapt=).
#[path = "../../../examples/common/onnx_digits_adapt_model.rs"]
mod onnx_digits_adapt;
/// The int8 digits model in weight-blob form, and the blob tinymind (C++)'s
/// example binds.
#[path = "../../../examples/common/onnx_digits_blob_model.rs"]
mod onnx_digits_blob;
#[path = "../../../examples/common/onnx_digits_int4_model.rs"]
mod onnx_digits_int4;
#[path = "../../../examples/common/onnx_digits_palette_model.rs"]
mod onnx_digits_palette;
static DIGITS_BLOB: [i8; onnx_digits_blob::BLOB_SIZE] =
    tinymind::int8::weight_blob::blob_from_bytes(include_bytes!("../../../data/digits_int8.bin"));
#[path = "../../../tests/onnx_layers/bcadd.rs"]
mod onnx_layers_bcadd;
#[path = "../../../tests/onnx_layers/bcadd_arena.rs"]
mod onnx_layers_bcadd_arena;
#[path = "../../../tests/onnx_layers/cnn_rows_arena.rs"]
mod onnx_layers_cnn_rows_arena;
#[path = "../../../tests/onnx_layers/dilgroup.rs"]
mod onnx_layers_dilgroup;
#[path = "../../../tests/onnx_layers/dilgroup_arena.rs"]
mod onnx_layers_dilgroup_arena;
#[path = "../../../tests/onnx_layers/fomo.rs"]
mod onnx_layers_fomo;
#[path = "../../../tests/onnx_layers/fomo_arena.rs"]
mod onnx_layers_fomo_arena;
#[path = "../../../tests/onnx_layers/gelu.rs"]
mod onnx_layers_gelu;
#[path = "../../../tests/onnx_layers/gelu_arena.rs"]
mod onnx_layers_gelu_arena;
#[path = "../../../tests/onnx_layers/maxpools_16x8.rs"]
mod onnx_layers_maxpools_16x8;
#[path = "../../../tests/onnx_layers/maxpools_16x8_arena.rs"]
mod onnx_layers_maxpools_16x8_arena;
#[path = "../../../tests/onnx_layers/pools.rs"]
mod onnx_layers_pools;
#[path = "../../../tests/onnx_layers/pools_arena.rs"]
mod onnx_layers_pools_arena;
#[path = "../../../tests/onnx_layers/pools_rows6_arena.rs"]
mod onnx_layers_pools_rows6_arena;
/// The ONNX importer's models of tinymind (C++) v21.0's records
/// (tests/onnx_layers): the default (stack) and arena forms.
#[path = "../../../tests/onnx_layers/se.rs"]
mod onnx_layers_se;
#[path = "../../../tests/onnx_layers/se_arena.rs"]
mod onnx_layers_se_arena;
#[path = "../../../tests/onnx_layers/tconv.rs"]
mod onnx_layers_tconv;
#[path = "../../../tests/onnx_layers/tconv_arena.rs"]
mod onnx_layers_tconv_arena;
/// tinymind (C++)'s TFLite examples' models, from the TFLite importer: the
/// digits CNN, the MobileNetV3, the streaming fault detector
/// whole-window and one frame per `step`, the FOMO digit detector with its
/// decoder, the digit autoencoder with its reconstruction error, the heartbeat
/// classifier, EEGNet in both layer orders, and
/// micro_speech's keyword model and audio front end (from the
/// front end importer).
#[path = "../../../examples/common/tflite_autoencoder_digits_model.rs"]
mod tflite_autoencoder;
#[path = "../../../examples/common/tflite_digits_model.rs"]
mod tflite_digits;
#[path = "../../../examples/common/tflite_ecg_model.rs"]
mod tflite_ecg;
#[path = "../../../examples/common/tflite_eegnet_published_model.rs"]
mod tflite_eegnet_published;
#[path = "../../../examples/common/tflite_eegnet_swapped_model.rs"]
mod tflite_eegnet_swapped;
#[path = "../../../examples/common/tflite_fomo_digits_model.rs"]
mod tflite_fomo;
#[path = "../../../examples/common/tflite_mobilenet_v3_model.rs"]
mod tflite_mnv3;
#[path = "../../../examples/common/tflite_micro_speech_model.rs"]
mod tflite_speech;
#[path = "../../../examples/common/tflite_micro_speech_frontend.rs"]
mod tflite_speech_frontend;
#[path = "../../../examples/common/tflite_streaming_step_model.rs"]
mod tflite_stream;
#[path = "../../../examples/common/tflite_streaming_model.rs"]
mod tflite_window;

/// The int8 path: primitives, requantizer, a dense layer, activations, tables.
fn int8_inference() {
    let (x, m, s) = (black_box(5), black_box(1 << 30), black_box(3));
    black_box(int8::saturating_rounding_doubling_high_mul(x, m));
    black_box(int8::rounding_divide_by_pot(x, s));
    black_box(
        int8::Multiplier {
            multiplier: m,
            shift: s,
        }
        .apply(x),
    );
    let rq = Requantizer {
        multiplier: black_box(m),
        shift: black_box(s),
        zero_point: black_box(-1),
        qmin: black_box(-128),
        qmax: black_box(127),
    };
    black_box(rq.apply(black_box(1000)));
    let weights: [[i8; 4]; 3] = black_box([[1; 4]; 3]);
    let biases: [i32; 3] = black_box([0; 3]);
    let layer = QDense {
        weights: &weights,
        biases: if black_box(true) { Some(&biases) } else { None },
        input_zero_point: black_box(-128),
        requantizer: rq,
    };
    let out = output(|y| layer.forward(&black_box([1i8; 4]), y));
    let rqs: [Requantizer; 3] = black_box([rq; 3]);
    let per_channel = QDensePerChannel {
        weights: &weights,
        biases: if black_box(true) { Some(&biases) } else { None },
        input_zero_point: black_box(-128),
        requantizers: &rqs,
    };
    black_box(output(|y| per_channel.forward(&black_box([1i8; 4]), y)));
    let lut: [i8; int8::LUT_SIZE] = black_box([0; int8::LUT_SIZE]);
    for y in out {
        black_box((int8::qrelu(y, -128), int8::qrelu6(y, -128, 100)));
        black_box((int8::lut_index(y), int8::apply_lut(y, &lut)));
    }
    let softmax = QSoftmax {
        input_multiplier: black_box(1 << 30),
        input_left_shift: black_box(23),
        diff_min: black_box(-248),
    };
    black_box(output(|y| softmax.forward(&black_box([0i8; 1]), y)));
    black_box(output(|y| softmax.forward(&black_box([0i8; 10]), y)));
}

/// The quantized FFT: forward, inverse and magnitudes, on tables the compiler
/// cannot see.
fn int8_fft<const N: usize, const HALF: usize>() {
    let cos = black_box([black_box(32767i16); HALF]);
    let sin = black_box([black_box(-32768i16); HALF]);
    let fft: QFft1D<'_, N, HALF> = black_box(QFft1D {
        twiddle_cos: &cos,
        twiddle_sin: &sin,
    });
    let mut real = black_box([black_box(1i16); N]);
    let mut imag = black_box([black_box(-1i16); N]);
    fft.forward(&mut real, &mut imag);
    black_box((&real, &imag));
    fft.inverse(&mut real, &mut imag);
    let mut mag = black_box([0i32; N]);
    fft.magnitude_squared(&real, &imag, &mut mag);
    black_box(&mag);
}

/// The quantized real FFT: forward and magnitudes, on tables the compiler
/// cannot see.
fn int8_rfft<const N: usize, const HALF: usize, const BINS: usize>() {
    let cos = black_box([black_box(32767i16); HALF]);
    let sin = black_box([black_box(-32768i16); HALF]);
    let fft: QRFft1D<'_, N, HALF> = black_box(QRFft1D {
        twiddle_cos: &cos,
        twiddle_sin: &sin,
    });
    let input = black_box([black_box(1i16); N]);
    let mut real = black_box([0i16; BINS]);
    let mut imag = black_box([0i16; BINS]);
    fft.forward(&input, &mut real, &mut imag);
    let mut mag = black_box([0i32; BINS]);
    fft.magnitude_squared(&real, &imag, &mut mag);
    black_box(&mag);
}

/// The sensor features, with every table, field and sample opaque (a band
/// table and a summary range that reach past the bins included).
fn int8_band_energies<const N: usize, const HALF: usize, const BINS: usize>() {
    let window = black_box([black_box(32767i16); N]);
    let cos = black_box([black_box(32767i16); HALF]);
    let sin = black_box([black_box(-32768i16); HALF]);
    let edges = black_box([black_box(1u16), black_box(9), black_box(3)]);
    let BandTable { start, length }: BandTable<2> = black_box(bands_from_edges(&edges));
    let bands: QBandEnergies<'_, N, HALF, 2> = black_box(QBandEnergies {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &start,
        band_length: &length,
        first_bin: black_box(1),
        last_bin: black_box(60000),
        log_floor: black_box(-2048),
    });
    let frame = black_box([black_box(5i16); N]);
    let mut workspace = black_box(QMelWorkspace::<N, BINS>::new());
    let mut out = black_box([0i16; 2]);
    black_box(bands.forward(&frame, &mut out, &mut workspace));
    black_box(&out);
}

fn int8_time_stats<const N: usize, const FRAC: u32>() {
    let window = black_box([black_box(5i16); N]);
    black_box(QTimeStats::<N, FRAC>::forward(&window));
}

/// The log-mel front end and MFCCs, with every table, field and sample opaque
/// (band tables that reach past the bins and the weights included).
fn int8_mel<const N: usize, const HALF: usize, const BINS: usize, const BANDS: usize>() {
    let window = black_box([black_box(32767i16); N]);
    let cos = black_box([black_box(32767i16); HALF]);
    let sin = black_box([black_box(-32768i16); HALF]);
    let start = black_box([black_box(1u16); BANDS]);
    let length = black_box([black_box(3u16); BANDS]);
    let weights = black_box([black_box(65535u16); 4]);
    let mel: QLogMelSpectrogram<'_, N, HALF, BANDS> = black_box(QLogMelSpectrogram {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &start,
        band_length: &length,
        weights: black_box(weights.get(..black_box(3)).unwrap_or(&weights)),
        preemphasis: black_box(31785),
        log_floor: black_box(-2048),
    });
    let frame = black_box([black_box(5i16); N]);
    let mut workspace = black_box(QMelWorkspace::<N, BINS>::new());
    let mut out = black_box([0i16; BANDS]);
    mel.forward(&frame, black_box(-7), &mut out, &mut workspace);
    let dct = black_box([[black_box(23170i16); BANDS]; 2]);
    let mfcc: QMfcc<'_, BANDS, 2> = black_box(QMfcc { dct: &dct });
    let mut coeffs = black_box([0i32; 2]);
    mfcc.forward(&out, &mut coeffs);
    black_box(&coeffs);
}

/// The anomaly scores and the k-means trainer, with every table and sample
/// opaque.
fn int8_anomaly<const F: usize, const K: usize>() {
    let centroids = black_box([[black_box(3i8); F]; K]);
    let inv = black_box([black_box(1u32 << 20); K]);
    let weights = black_box([black_box(256u16); F]);
    let model: QKMeansAnomaly<'_, F, K> = black_box(QKMeansAnomaly {
        centroids: &centroids,
        inv_radius_sq: &inv,
        feature_weight: if black_box(true) {
            Some(&weights)
        } else {
            None
        },
    });
    let x = black_box([black_box(-9i8); F]);
    black_box(model.score(&x));

    let mut trainer = black_box(QKMeansAnomalyTrainer::<F, K>::new());
    trainer.set_maximum_count(black_box(40));
    trainer.set_feature_weighting(black_box(true));
    for _ in 0..black_box(20) {
        trainer.learn(&black_box(x));
    }
    trainer.calibrate(&black_box(x));
    black_box((
        trainer.model().score(&x),
        trainer.seeded_clusters(),
        trainer.learn_counts(),
        trainer.calibration_counts(),
        trainer.centroids(),
        trainer.feature_weights(),
    ));
    trainer.reset();

    let means = black_box([[black_box(1i8); F]; K]);
    let precision = black_box([[black_box(u32::MAX); F]; K]);
    let bias = black_box([black_box(i32::MIN); K]);
    let gaussian: QDiagGaussianAnomaly<'_, F, K> = black_box(QDiagGaussianAnomaly {
        means: &means,
        precision: &precision,
        bias: &bias,
    });
    black_box(gaussian.score(&x));
}

/// The full-covariance Gaussian score, with every table and sample opaque
/// (any shift, so past 64 bits too).
fn int8_full_gaussian<const F: usize, const K: usize, const W: usize>() {
    let whitening = black_box([[black_box(-32767i16); W]; K]);
    let offset = black_box([[black_box(i32::MIN); F]; K]);
    let shift = black_box([black_box(200u8); K]);
    let bias = black_box([black_box(i32::MAX); K]);
    let model: QGaussianAnomaly<'_, F, K, W> = black_box(QGaussianAnomaly {
        whitening: &whitening,
        offset: &offset,
        shift: &shift,
        bias: &bias,
    });
    black_box(model.score(&black_box([black_box(-128i8); F])));
}

/// The reconstruction error of an autoencoder, int8 and int16, with every
/// parameter, value and length opaque.
fn int8_reconstruction() {
    let model = black_box(QReconstructionError {
        multiplier: black_box(i32::MIN),
        input_zero_point: black_box(-128i8),
        output_zero_point: black_box(127),
    });
    let (x, y) = (black_box([3i8; 65]), black_box([-4i8; 64]));
    black_box(model.score(black_box(&x[..]), black_box(&y[..])));
    let wide = black_box(QReconstructionError {
        multiplier: black_box(i32::MAX),
        input_zero_point: black_box(i16::MIN),
        output_zero_point: black_box(i16::MAX),
    });
    let (x, y) = (black_box([3i16; 64]), black_box([-4i16; 65]));
    black_box(wide.score(black_box(&x[..]), black_box(&y[..])));
    let sum = black_box(u64::MAX);
    black_box(QReconstructionError::<i8>::score_sum(sum, black_box(0)));
    black_box(QReconstructionError::<i16>::score_sum(sum, black_box(0)));
    black_box(wide.squared_error(black_box(&x[..]), black_box(&y[..])));
    let total = wide.add_squared_error(sum, black_box(&x[..]), black_box(&y[..]));
    black_box(QReconstructionError::<i16>::score_total(
        total,
        black_box(0),
    ));
}

/// The packed int4 layers, on both sides of the unpack threshold, with every
/// weight, bias, requantizer and input opaque.
fn int8_int4() {
    let rq = Requantizer {
        multiplier: black_box(1 << 30),
        shift: black_box(7),
        zero_point: black_box(-3),
        qmin: black_box(-128),
        qmax: black_box(127),
    };
    let rqs16 = black_box([rq; 16]);
    let rqs9 = black_box([rq; 9]);
    let biases16 = black_box([1i32; 16]);
    let biases9 = black_box([2i32; 9]);
    let bias16 = || {
        if black_box(true) {
            Some(&biases16)
        } else {
            None
        }
    };

    let w512 = black_box([black_box(0x9Fu8); 512]);
    let dense: QDenseInt4<'_, 64, 16, 512> = black_box(QDenseInt4 {
        weights: &w512,
        biases: bias16(),
        input_zero_point: black_box(-1),
        requantizers: &rqs16,
    });
    black_box(output(|y| {
        dense.forward(&black_box([black_box(5i8); 64]), y)
    }));
    let w5 = black_box([black_box(0x7Fu8); 5]);
    let rqs3 = black_box([rq; 3]);
    let odd: QDenseInt4<'_, 3, 3, 5> = black_box(QDenseInt4 {
        weights: &w5,
        biases: None,
        input_zero_point: black_box(4),
        requantizers: &rqs3,
    });
    black_box(output(|y| odd.forward(&black_box([black_box(-7i8); 3]), y)));

    let map = black_box([[[black_box(9i8); 16]; 6]; 6]);
    let w288 = black_box([black_box(0x81u8); 288]);
    let rqs4 = black_box([rq; 4]);
    let small: QConv2DInt4<'_, 16, 3, 3, 4, 288, 1, 1, 1, 1, 1, 1> = black_box(QConv2DInt4 {
        weights: &w288,
        biases: None,
        input_zero_point: black_box(-2),
        requantizers: &rqs4,
    });
    let mut out_small = black_box([[[0i8; 4]; 6]; 6]);
    small.forward(&map, &mut out_small);
    black_box(&out_small);
    let w648 = black_box([black_box(0x18u8); 648]);
    let large: QConv2DInt4<'_, 16, 3, 3, 9, 648, 2, 2, 1, 0, 1, 0> = black_box(QConv2DInt4 {
        weights: &w648,
        biases: if black_box(true) {
            Some(&biases9)
        } else {
            None
        },
        input_zero_point: black_box(-2),
        requantizers: &rqs9,
    });
    let mut out_large = black_box([[[0i8; 9]; 3]; 3]);
    large.forward(&map, &mut out_large);
    black_box(&out_large);

    let w72 = black_box([black_box(0xF0u8); 72]);
    let dw_small: QDepthwiseConv2DInt4<'_, 16, 3, 3, 72, 1, 1, 1, 1, 1, 1> =
        black_box(QDepthwiseConv2DInt4 {
            weights: &w72,
            biases: bias16(),
            input_zero_point: black_box(1),
            requantizers: &rqs16,
        });
    let mut dw_out = black_box([[[0i8; 16]; 6]; 6]);
    dw_small.forward(&map, &mut dw_out);
    black_box(&dw_out);
    let dw_large: QDepthwiseConv2DInt4<'_, 16, 9, 9, 648, 1, 1, 4, 4, 4, 4> =
        black_box(QDepthwiseConv2DInt4 {
            weights: &w648,
            biases: bias16(),
            input_zero_point: black_box(1),
            requantizers: &rqs16,
        });
    dw_large.forward(&map, &mut dw_out);
    black_box(&dw_out);
    let packed = black_box([0x12u8; 3]);
    black_box((
        int8::unpack_int4(&packed, black_box(5)),
        int8::pack_int4::<5, 3>(&black_box([black_box(-8i8); 5])),
        int8::int4_packed_bytes(black_box(17)),
    ));
}

/// The 16x8 layers, with every weight, bias, parameter and input opaque.
fn int16x8_layers() {
    let rq = int16x8::Requantizer {
        multiplier: black_box(1 << 30),
        shift: black_box(9),
        zero_point: black_box(-3),
        qmin: black_box(-32768),
        qmax: black_box(32767),
    };
    black_box(rq.apply(black_box(i64::MIN)));
    let w = black_box([[black_box(3i8); 16]; 4]);
    let b = black_box([black_box(1i64 << 40); 4]);
    let rqs = black_box([rq; 4]);
    let x = black_box([black_box(-7i16); 16]);
    let dense: int16x8::QDense<'_, 16, 4> = black_box(int16x8::QDense {
        weights: &w,
        biases: if black_box(true) { Some(&b) } else { None },
        input_zero_point: black_box(2),
        requantizer: rq,
    });
    black_box(output(|y| dense.forward(&x, y)));
    let per: int16x8::QDensePerChannel<'_, 16, 4> = black_box(int16x8::QDensePerChannel {
        weights: &w,
        biases: None,
        input_zero_point: black_box(2),
        requantizers: &rqs,
    });
    black_box(output(|y| per.forward(&x, y)));

    let map = black_box([[[black_box(100i16); 2]; 6]; 5]);
    let cw = black_box([[[[black_box(-5i8); 2]; 3]; 3]; 4]);
    let conv: int16x8::QConv2D<'_, 2, 3, 3, 4, 2, 1, 1, 1, 1, 1> = black_box(int16x8::QConv2D {
        weights: &cw,
        biases: if black_box(true) { Some(&b) } else { None },
        input_zero_point: black_box(-1),
        requantizer: rq,
    });
    let mut out = black_box([[[0i16; 4]; 6]; 3]);
    conv.forward(&map, &mut out);
    black_box(&out);
    let conv_pc: int16x8::QConv2DPerChannel<'_, 2, 3, 3, 4, 2, 1, 1, 1, 1, 1> =
        black_box(int16x8::QConv2DPerChannel {
            weights: &cw,
            biases: None,
            input_zero_point: black_box(-1),
            requantizers: &rqs,
        });
    conv_pc.forward(&map, &mut out);
    black_box(&out);
    let dw = black_box([[[black_box(7i8); 3]; 3]; 2]);
    let rqs2 = black_box([rq; 2]);
    let depthwise: int16x8::QDepthwiseConv2D<'_, 2, 3, 3, 1, 1, 1, 1, 1, 1> =
        black_box(int16x8::QDepthwiseConv2D {
            weights: &dw,
            biases: None,
            input_zero_point: black_box(4),
            requantizers: &rqs2,
        });
    let mut dw_out = black_box([[[0i16; 2]; 6]; 5]);
    depthwise.forward(&map, &mut dw_out);
    black_box(&dw_out);
    let mut pooled = black_box([[[0i16; 2]; 3]; 2]);
    int16x8::QMaxPool2D::<2, 2>.forward(&map, &mut pooled);
    black_box(&pooled);
    let mut pooled_padded = black_box([[[0i16; 2]; 3]; 3]);
    int16x8::QMaxPool2D::<3, 3, 2, 2, 1, 1, 1, 1>.forward(&map, &mut pooled_padded);
    black_box(&pooled_padded);

    let add = black_box(int16x8::QAdd {
        input_a_zero_point: black_box(0),
        input_b_zero_point: black_box(0),
        left_shift: black_box(15),
        input_a_multiplier: black_box(1 << 30),
        input_a_shift: black_box(1),
        input_b_multiplier: black_box(1 << 30),
        input_b_shift: black_box(1),
        output_requantizer: int16x8::Requantizer32 {
            multiplier: black_box(1 << 30),
            shift: black_box(14),
            zero_point: black_box(0),
            qmin: black_box(-32768),
            qmax: black_box(32767),
        },
    });
    let mut sum = black_box([[[0i16; 2]; 6]; 5]);
    add.forward(&map, &map, &mut sum);
    black_box(&sum);
    // The in-place forms (generated arena models), over either input.
    let mut in_a = black_box(map);
    add.forward_in_place(&mut in_a, &black_box(map));
    let mut in_b = black_box(map);
    add.forward_in_place_b(&black_box(map), &mut in_b);
    black_box((&in_a, &in_b));

    let lut = black_box([black_box(1234i16); int16x8::LUT_SIZE]);
    black_box(int16x8::apply_lut(black_box(i16::MAX), &lut));
    let softmax = black_box(int16x8::QSoftmax {
        input_multiplier: black_box(1 << 30),
        input_shift: black_box(-1),
    });
    let mut probs = black_box([0i16; 16]);
    softmax.forward(&x, &mut probs);
    black_box(&probs);
    softmax.forward_micro(&x, &mut probs);
    black_box(&probs);
    // TFLite Micro's int16 LOGISTIC / TANH, any parameters.
    let rescale = |multiplier, shift| black_box(int16x8::InputRescale { multiplier, shift });
    black_box(int16x8::sigmoid_int16(
        black_box(-32768),
        rescale(i32::MAX, i32::MIN),
    ));
    black_box(int16x8::tanh_int16(black_box(32767), rescale(24576, 12)));
    // The int16 average pools and the i32-accumulator layers (v22.0).
    let (lo, hi) = (black_box(-32768i16), black_box(32767i16));
    let mut pooled = black_box([[[0i16; 2]; 3]; 2]);
    int16x8::QAvgPool2D::<2, 2, 2, 2> { qmin: lo, qmax: hi }.forward(&map, &mut pooled);
    let mut padded = black_box([[[0i16; 2]; 3]; 3]);
    int16x8::QAvgPool2D::<3, 3, 2, 2, 1, 1, 1, 1> { qmin: lo, qmax: hi }.forward(&map, &mut padded);
    black_box((&pooled, &padded));
    black_box(output(|y| {
        int16x8::QGlobalAvgPool2D { qmin: lo, qmax: hi }.forward(&map, y)
    }));
    // Maps too large to average in 32 bits.
    static WIDE16: [[[i16; 1]; 256]; 256] = [[[0; 1]; 256]; 256];
    static WIDE8: [[[i8; 1]; 4096]; 4097] = [[[0; 1]; 4096]; 4097];
    let (wide16, wide8) = (black_box(&WIDE16), black_box(&WIDE8));
    let (lo8, hi8) = (black_box(-128i8), black_box(127i8));
    let mut one16 = black_box([[[0i16; 1]; 1]; 2]);
    int16x8::QAvgPool2D::<256, 256, 1, 1, 1> { qmin: lo, qmax: hi }.forward(wide16, &mut one16);
    let mut one8 = black_box([[[0i8; 1]; 1]; 2]);
    QAvgPool2D::<4097, 4096, 1, 1, 1> {
        qmin: lo8,
        qmax: hi8,
    }
    .forward(wide8, &mut one8);
    black_box((&one16, &one8));
    black_box(output(|y| {
        int16x8::QGlobalAvgPool2D { qmin: lo, qmax: hi }.forward(wide16, y)
    }));
    black_box(output(|y| {
        QGlobalAvgPool2D {
            qmin: lo8,
            qmax: hi8,
        }
        .forward(wide8, y)
    }));
    let rq32 = black_box(int16x8::Requantizer32 {
        multiplier: black_box(1 << 30),
        shift: black_box(4),
        zero_point: black_box(0),
        qmin: lo,
        qmax: hi,
    });
    let b32 = black_box([black_box(1i32 << 20); 4]);
    let rqs32 = black_box([rq32; 4]);
    let dense32: int16x8::acc32::QDense<'_, 16, 4> = black_box(int16x8::acc32::QDense {
        weights: &w,
        biases: if black_box(true) { Some(&b32) } else { None },
        input_zero_point: black_box(0),
        requantizer: rq32,
    });
    black_box(output(|y| dense32.forward(&x, y)));
    let per32: int16x8::acc32::QDensePerChannel<'_, 16, 4> =
        black_box(int16x8::acc32::QDensePerChannel {
            weights: &w,
            biases: None,
            input_zero_point: black_box(0),
            requantizers: &rqs32,
        });
    black_box(output(|y| per32.forward(&x, y)));
    let conv32: int16x8::acc32::QConv2DPerChannel<'_, 2, 3, 3, 4, 2, 1, 1, 1, 1, 1> =
        black_box(int16x8::acc32::QConv2DPerChannel {
            weights: &cw,
            biases: Some(&b32),
            input_zero_point: black_box(1),
            requantizers: &rqs32,
        });
    let mut y32 = black_box([[[0i16; 4]; 6]; 3]);
    conv32.forward(&map, &mut y32);
    black_box(&y32);
    let dww = black_box([[[black_box(2i8); 3]; 3]; 2]);
    let rqs32_2 = black_box([rq32; 2]);
    let dw32: int16x8::acc32::QDepthwiseConv2D<'_, 2, 3, 3, 1, 1, 1, 1, 1, 1> =
        black_box(int16x8::acc32::QDepthwiseConv2D {
            weights: &dww,
            biases: None,
            input_zero_point: black_box(0),
            requantizers: &rqs32_2,
        });
    let mut ydw = black_box([[[0i16; 2]; 6]; 5]);
    dw32.forward(&map, &mut ydw);
    black_box(&ydw);
    // More products than an `i32` always holds: the sums in `i64`.
    let (x300, w300) = (
        black_box([black_box(3i16); 300]),
        black_box([[black_box(2i8); 300]; 1]),
    );
    let b300 = black_box([black_box(1i32 << 20); 1]);
    let dense300: int16x8::acc32::QDense<'_, 300, 1> = black_box(int16x8::acc32::QDense {
        weights: &w300,
        biases: Some(&b300),
        input_zero_point: black_box(1),
        requantizer: rq32,
    });
    black_box(output(|y| dense300.forward(&x300, y)));
    let (map16, w16) = (
        black_box([[[black_box(5i16); 1]; 16]; 17]),
        black_box([[[black_box(2i8); 16]; 16]; 1]),
    );
    let rqs32_1 = black_box([rq32; 1]);
    let mut y16 = black_box([[[0i16; 1]; 1]; 2]);
    let dw300: int16x8::acc32::QDepthwiseConv2D<'_, 1, 16, 16> =
        black_box(int16x8::acc32::QDepthwiseConv2D {
            weights: &w16,
            biases: Some(&b300),
            input_zero_point: black_box(0),
            requantizers: &rqs32_1,
        });
    dw300.forward(&map16, &mut y16);
    black_box(&y16);
    let cw16 = black_box([w16[0].map(|row| row.map(|w| [w]))]);
    let conv300: int16x8::acc32::QConv2DPerChannel<'_, 1, 16, 16, 1> =
        black_box(int16x8::acc32::QConv2DPerChannel {
            weights: &cw16,
            biases: Some(&b300),
            input_zero_point: black_box(0),
            requantizers: &rqs32_1,
        });
    conv300.forward(&map16, &mut y16);
    black_box(&y16);
}

/// Convolutions and pooling: padded and unpadded, strided, per tensor and per
/// channel, with every parameter and tensor opaque.
fn int8_conv() {
    let rq = Requantizer {
        multiplier: black_box(1 << 30),
        shift: black_box(7),
        zero_point: black_box(-3),
        qmin: black_box(-128),
        qmax: black_box(127),
    };
    let rqs: [Requantizer; 4] = black_box([rq; 4]);
    let biases: [i32; 4] = black_box([1; 4]);
    let bias = || if black_box(true) { Some(&biases) } else { None };
    let zp = black_box(-5);
    let input: [[[i8; 2]; 7]; 6] = black_box([[[1; 2]; 7]; 6]);

    let weights: [[[[i8; 2]; 2]; 3]; 4] = black_box([[[[1; 2]; 2]; 3]; 4]);
    // SAME-style padding, stride 2 down, 1 across: 4 x 8 x 4.
    let conv: QConv2D<'_, 2, 3, 2, 4, 2, 1, 1, 2, 1, 1> = QConv2D {
        weights: &weights,
        biases: bias(),
        input_zero_point: zp,
        requantizer: rq,
    };
    let mut out = [[[0i8; 4]; 8]; 4];
    conv.forward(&input, &mut out);
    black_box(&out);
    // VALID: 4 x 6 x 4.
    let conv: QConv2DPerChannel<'_, 2, 3, 2, 4> = QConv2DPerChannel {
        weights: &weights,
        biases: bias(),
        input_zero_point: zp,
        requantizers: &rqs,
    };
    let mut out = [[[0i8; 4]; 6]; 4];
    conv.forward(&input, &mut out);
    black_box(&out);

    // Rows of 15 values: a block of eight products and a rest, in windows inside
    // the input and in windows clipped at each side.
    let wide: [[[i8; 5]; 7]; 6] = black_box([[[1; 5]; 7]; 6]);
    let wide_weights: [[[[i8; 5]; 3]; 3]; 4] = black_box([[[[1; 5]; 3]; 3]; 4]);
    let conv: QConv2DPerChannel<'_, 5, 3, 3, 4, 1, 1, 1, 1, 1, 1> = QConv2DPerChannel {
        weights: &wide_weights,
        biases: bias(),
        input_zero_point: zp,
        requantizers: &rqs,
    };
    let mut out = [[[0i8; 4]; 7]; 6];
    conv.forward(&wide, &mut out);
    black_box(&out);

    // One input channel: the gathered-window path, padded on every side,
    // stride 2, an odd number of filters.
    let mono: [[[i8; 1]; 7]; 6] = black_box([[[1; 1]; 7]; 6]);
    let mono_weights: [[[[i8; 1]; 3]; 3]; 3] = black_box([[[[1; 1]; 3]; 3]; 3]);
    let mono_rqs: [Requantizer; 3] = black_box([rq; 3]);
    let mono_biases: [i32; 3] = black_box([1; 3]);
    let conv: QConv2DPerChannel<'_, 1, 3, 3, 3, 2, 2, 1, 1, 1, 1> = QConv2DPerChannel {
        weights: &mono_weights,
        biases: if black_box(true) {
            Some(&mono_biases)
        } else {
            None
        },
        input_zero_point: zp,
        requantizers: &mono_rqs,
    };
    let mut out = [[[0i8; 3]; 4]; 3];
    conv.forward(&mono, &mut out);
    black_box(&out);

    let dw_weights: [[[i8; 3]; 3]; 2] = black_box([[[1; 3]; 3]; 2]);
    let dw_biases: [i32; 2] = black_box([1; 2]);
    let dw_rqs: [Requantizer; 2] = black_box([rq; 2]);
    let depthwise: QDepthwiseConv2D<'_, 2, 3, 3, 2, 2, 1, 1, 1, 1> = QDepthwiseConv2D {
        weights: &dw_weights,
        biases: if black_box(true) {
            Some(&dw_biases)
        } else {
            None
        },
        input_zero_point: zp,
        requantizers: &dw_rqs,
    };
    let mut out = [[[0i8; 2]; 4]; 3];
    depthwise.forward(&input, &mut out);
    black_box(&out);

    let pw_weights: [[i8; 2]; 4] = black_box([[1; 2]; 4]);
    let pointwise = QPointwiseConv2D {
        weights: &pw_weights,
        biases: bias(),
        input_zero_point: zp,
        requantizer: rq,
    };
    let mut out = [[[0i8; 4]; 7]; 6];
    pointwise.forward(&input, &mut out);
    black_box(&out);
    let pointwise = QPointwiseConv2DPerChannel {
        weights: &pw_weights,
        biases: bias(),
        input_zero_point: zp,
        requantizers: &rqs,
    };
    pointwise.forward(&input, &mut out);
    black_box(&out);

    // 32 channels reach the filter-pair path (PAIR_MIN_CHANNELS); 5 filters
    // and 3 pixels leave an odd last filter and an odd last pixel.
    let wide_input: [[[i8; 32]; 1]; 3] = black_box([[[1; 32]; 1]; 3]);
    let wide_weights: [[i8; 32]; 5] = black_box([[1; 32]; 5]);
    let wide_biases: [i32; 5] = black_box([1; 5]);
    let wide_rqs: [Requantizer; 5] = black_box([rq; 5]);
    let wide_bias = || {
        if black_box(true) {
            Some(&wide_biases)
        } else {
            None
        }
    };
    let mut wide_out = [[[0i8; 5]; 1]; 3];
    QPointwiseConv2D {
        weights: &wide_weights,
        biases: wide_bias(),
        input_zero_point: zp,
        requantizer: rq,
    }
    .forward(&wide_input, &mut wide_out);
    black_box(&wide_out);
    QPointwiseConv2DPerChannel {
        weights: &wide_weights,
        biases: wide_bias(),
        input_zero_point: zp,
        requantizers: &wide_rqs,
    }
    .forward(&wide_input, &mut wide_out);
    black_box(&wide_out);
    // One pixel with 32 channels: the widened four-filter path (5 filters
    // leave one for the per-output loop).
    let mut pixel_out = [[[0i8; 5]; 1]; 1];
    let pixel_input: [[[i8; 32]; 1]; 1] = black_box([[[1; 32]; 1]; 1]);
    QPointwiseConv2D {
        weights: &wide_weights,
        biases: wide_bias(),
        input_zero_point: zp,
        requantizer: rq,
    }
    .forward(&pixel_input, &mut pixel_out);
    black_box(&pixel_out);
    QPointwiseConv2DPerChannel {
        weights: &wide_weights,
        biases: wide_bias(),
        input_zero_point: zp,
        requantizers: &wide_rqs,
    }
    .forward(&pixel_input, &mut pixel_out);
    black_box(&pixel_out);

    let mut out = [[[0i8; 2]; 3]; 3];
    QMaxPool2D::<2, 2>.forward(&input, &mut out);
    black_box(&out);
    let mut out = [[[0i8; 2]; 5]; 2];
    let avg = QAvgPool2D::<3, 3, 2, 1> {
        qmin: black_box(-128),
        qmax: black_box(127),
    };
    avg.forward(&input, &mut out);
    black_box(&out);
    let global = QGlobalAvgPool2D {
        qmin: black_box(-128),
        qmax: black_box(127),
    };
    black_box(output(|y| global.forward(&input, y)));

    // Elementwise addition over each tensor shape, every parameter opaque.
    let add = QAdd {
        input_a_zero_point: black_box(-3),
        input_b_zero_point: black_box(7),
        left_shift: black_box(20),
        input_a_multiplier: black_box(1 << 30),
        input_a_shift: black_box(1),
        input_b_multiplier: black_box(1 << 30),
        input_b_shift: black_box(0),
        output_requantizer: rq,
    };
    let mut sum = [[[0i8; 2]; 7]; 6];
    add.forward(&input, &black_box(input), &mut sum);
    black_box(&sum);
    let mut row = [[0i8; 2]; 7];
    add.forward(&input[0], &black_box(input[1]), &mut row);
    black_box(&row);
    let mut flat = [0i8; 2];
    add.forward(&input[0][0], &black_box(input[1][1]), &mut flat);
    black_box(&flat);
    // Multiplication, padding and concatenation, every parameter opaque.
    let mul = QMul {
        input_a_zero_point: black_box(-3),
        input_b_zero_point: black_box(7),
        requantizer: rq,
    };
    let mut product = [[[0i8; 2]; 7]; 6];
    mul.forward(&input, &black_box(input), &mut product);
    black_box(&product);
    let mut padded = [[[0i8; 2]; 10]; 8];
    QPad2D::<1, 1, 2, 1> {
        pad_value: black_box(-5),
    }
    .forward(&input, &mut padded);
    black_box(&padded);
    let concat = QConcat {
        input_a_zero_point: black_box(1),
        input_b_zero_point: black_box(-1),
        requantizer_a: rq,
        requantizer_b: black_box(rq),
    };
    let mut joined = [[[0i8; 3]; 7]; 6];
    let narrow: [[[i8; 1]; 7]; 6] = black_box([[[2; 1]; 7]; 6]);
    concat.forward(&input, &narrow, &mut joined);
    black_box(&joined);

    // 256 elements or more: the tabulated path.
    let big: [[[i8; 8]; 8]; 8] = black_box([[[3; 8]; 8]; 8]);
    let mut big_sum = [[[0i8; 8]; 8]; 8];
    add.forward(&big, &black_box(big), &mut big_sum);
    black_box(&big_sum);
    // The in-place forms, element by element and tabulated.
    let mut in_a = black_box(input);
    add.forward_in_place(&mut in_a, &black_box(input));
    let mut in_b = black_box(big);
    add.forward_in_place_b(&black_box(big), &mut in_b);
    black_box((&in_a, &in_b));

    // tinymind (C++) v21.0's layers. Broadcast operands (per channel and a
    // scalar), element by element and tabulated, and their in-place forms.
    let add_b = QAddBroadcast {
        input_a_zero_point: black_box(-3),
        input_b_zero_point: black_box(7),
        left_shift: black_box(20),
        input_a_multiplier: black_box(1 << 30),
        input_a_shift: black_box(1),
        input_b_multiplier: black_box(1 << 30),
        input_b_shift: black_box(0),
        output_requantizer: rq,
    };
    let channel: [i8; 2] = black_box([4, -4]);
    add_b.forward(&input, &channel, &mut sum);
    black_box(&sum);
    let channel8: [i8; 8] = black_box([4; 8]);
    add_b.forward(&big, &channel8, &mut big_sum);
    black_box(&big_sum);
    let mut in_a = black_box(input);
    add_b.forward_in_place(&mut in_a, &black_box([9i8]));
    black_box(&in_a);
    // tinymind (C++) v24.0's elementwise layers: subtraction (element by
    // element and tabulated, in place, broadcast both ways), min/max,
    // PReLU, the reductions and channel padding.
    let sub = QSub {
        input_a_zero_point: black_box(-3),
        input_b_zero_point: black_box(7),
        left_shift: black_box(20),
        input_a_multiplier: black_box(1 << 30),
        input_a_shift: black_box(1),
        input_b_multiplier: black_box(1 << 30),
        input_b_shift: black_box(0),
        output_requantizer: rq,
    };
    sub.forward(&input, &black_box(input), &mut sum);
    sub.forward(&big, &black_box(big), &mut big_sum);
    let mut in_a = black_box(input);
    sub.forward_in_place(&mut in_a, &black_box(input));
    let mut in_b = black_box(big);
    sub.forward_in_place_b(&black_box(big), &mut in_b);
    black_box((&sum, &big_sum, &in_a, &in_b));
    let sub_b = QSubBroadcast::<true> {
        input_a_zero_point: black_box(-3),
        input_b_zero_point: black_box(7),
        left_shift: black_box(20),
        input_a_multiplier: black_box(1 << 30),
        input_a_shift: black_box(1),
        input_b_multiplier: black_box(1 << 30),
        input_b_shift: black_box(0),
        output_requantizer: rq,
    };
    sub_b.forward(&input, &channel, &mut sum);
    sub_b.forward(&big, &channel8, &mut big_sum);
    let mut in_a = black_box(input);
    sub_b.forward_in_place(&mut in_a, &black_box([9i8]));
    black_box((&sum, &big_sum, &in_a));
    QMinMaxBroadcast::<true>.forward(&input, &channel, &mut sum);
    let mut in_a = black_box(input);
    QMinMaxBroadcast::<false>.forward_in_place(&mut in_a, &black_box([9i8]));
    let mut in_b = black_box(input);
    QMinMaxBroadcast::<true>.forward_in_place_b(&black_box(input), &mut in_b);
    black_box((&sum, &in_a, &in_b));
    let prelu = QPRelu {
        input_zero_point: black_box(-3),
        alpha_zero_point: black_box(7),
        positive: rq,
        negative: black_box(rq),
    };
    prelu.forward(&input, &channel, &mut sum);
    let mut in_a = black_box(input);
    prelu.forward_in_place(&mut in_a, &black_box([9i8]));
    black_box((&sum, &in_a));
    let mut maxima = [[0i8; 2]; 1];
    let mut classes = [[0i8; 1]; 42];
    let pixels: [[[i8; 2]; 42]; 1] = black_box([[[1, 2]; 42]]);
    QReduceMax.forward(&pixels, &mut maxima);
    let logits: [[[i8; 1]; 2]; 42] = black_box([[[1], [2]]; 42]);
    QArgMax.forward(&logits, &mut classes);
    black_box((&maxima, &classes));
    let mut widened = [[[0i8; 5]; 10]; 8];
    QPad2D::<1, 1, 2, 1, 1, 2> {
        pad_value: black_box(-5),
    }
    .forward_channels(&input, &mut widened);
    black_box(&widened);

    let mul_b = QMulBroadcast {
        input_a_zero_point: black_box(-3),
        input_b_zero_point: black_box(7),
        requantizer: rq,
    };
    mul_b.forward(&input, &channel, &mut product);
    black_box(&product);
    let mut in_a = black_box(input);
    mul_b.forward_in_place(&mut in_a, &black_box([9i8]));
    black_box(&in_a);
    let mut in_a = black_box(input);
    mul.forward_in_place(&mut in_a, &black_box(input));
    let mut in_b = black_box(input);
    mul.forward_in_place_b(&black_box(input), &mut in_b);
    black_box((&in_a, &in_b));
    // A concatenation of three inputs, copied and rescaled.
    let mut joined = [[[0i8; 5]; 7]; 6];
    QConcatSlice::<0>.forward(&input, &mut joined);
    QConcatSlice::<2>.forward(&narrow, &mut joined);
    QConcatSliceRequantized::<3> {
        input_zero_point: black_box(1),
        requantizer: rq,
    }
    .forward(&input, &mut joined);
    black_box(&joined);
    // Padded pools, the general convolution (dilated and grouped) and the
    // transposed convolution.
    let mut out = [[[0i8; 2]; 4]; 3];
    QMaxPool2D::<3, 3, 2, 2, 1, 1, 1, 1>.forward(&input, &mut out);
    black_box(&out);
    QAvgPool2D::<3, 3, 2, 2, 1, 1, 1, 1> {
        qmin: black_box(-128),
        qmax: black_box(127),
    }
    .forward(&input, &mut out);
    black_box(&out);
    let general_weights: [[[[i8; 1]; 3]; 3]; 4] = black_box([[[[1; 1]; 3]; 3]; 4]);
    let four_rqs = black_box([rq; 4]);
    let four_biases = black_box([5i32; 4]);
    let general: QConv2DGeneral<'_, 1, 3, 3, 4, 1, 1, 2, 2, 2, 2, 2, 2, 2> = QConv2DGeneral {
        weights: &general_weights,
        biases: black_box(Some(&four_biases)),
        input_zero_point: zp,
        requantizers: &four_rqs,
    };
    let mut general_out = [[[0i8; 4]; 7]; 6];
    general.forward(&input, &mut general_out);
    black_box(&general_out);
    let up_weights: [[[[i8; 2]; 3]; 3]; 4] = black_box([[[[1; 2]; 3]; 3]; 4]);
    let up: QConvTranspose2D<'_, 2, 3, 3, 4, 2, 2, 1, 1> = QConvTranspose2D {
        weights: &up_weights,
        biases: black_box(Some(&four_biases)),
        input_zero_point: zp,
        requantizers: &four_rqs,
    };
    let mut up_out = [[[0i8; 4]; 14]; 12];
    up.forward(&input, &mut up_out);
    black_box(&up_out);

    // Palettized weights: tables shorter than the indices reach, both table
    // modes, the decoded and the indexed (over 1,024 weights) paths.
    let values: &[i8] = black_box(&[3i8; 12]);
    let palette_rqs = black_box([rq; 10]);
    let palette_biases = black_box([5i32; 10]);
    let dense_indices = black_box([0x5Au8; 21]); // 7 x 8 3-bit indices
    let seven_biases = black_box([5i32; 7]);
    let dense = QDensePalettized::<'_, 8, 7, 3, 21> {
        weights: Palette {
            indices: &dense_indices,
            values,
            table_stride: black_box(8),
            per_channel: black_box(true),
        },
        biases: black_box(Some(&seven_biases)),
        input_zero_point: zp,
        requantizers: &[rq; 7],
    };
    black_box(output(|y| dense.forward(&black_box([1i8; 8]), y)));
    // A row wider than PALETTE_DECODE_MAX_WEIGHTS: read where it is used.
    let wide_indices = black_box([0x5Au8; 2 * 1100 * 3 / 8]);
    let wide = QDensePalettized::<'_, 1100, 2, 3, 825> {
        weights: Palette {
            indices: &wide_indices,
            values,
            table_stride: black_box(8),
            per_channel: black_box(true),
        },
        biases: black_box(Some(&[3, -3])),
        input_zero_point: zp,
        requantizers: &[rq; 2],
    };
    black_box(output(|y| wide.forward(&black_box([1i8; 1100]), y)));
    let conv_indices = black_box([0xA5u8; 18]); // 4 x 3 x 3 x 2 2-bit indices
    let conv = QConv2DPalettized::<'_, 2, 3, 3, 4, 2, 18, 1, 1, 1, 1, 1, 1> {
        weights: Palette {
            indices: &conv_indices,
            values,
            table_stride: black_box(4),
            per_channel: black_box(false),
        },
        biases: black_box(Some(&four_biases)),
        input_zero_point: zp,
        requantizers: &four_rqs,
    };
    let mut conv_out = [[[0i8; 4]; 7]; 6];
    conv.forward(&input, &mut conv_out);
    black_box(&conv_out);
    // 10 x 3 x 3 x 12 = 1,080 weights: the indexed path.
    let big_indices = black_box([0x33u8; 945]); // 7-bit
    let big = QConv2DPalettized::<'_, 12, 3, 3, 10, 7, 945, 1, 1, 1, 1, 1, 1> {
        weights: Palette {
            indices: &big_indices,
            values,
            table_stride: black_box(100),
            per_channel: black_box(false),
        },
        biases: black_box(Some(&palette_biases)),
        input_zero_point: zp,
        requantizers: &palette_rqs,
    };
    let big_input: [[[i8; 12]; 4]; 4] = black_box([[[1; 12]; 4]; 4]);
    let mut big_out = [[[0i8; 10]; 4]; 4];
    big.forward(&big_input, &mut big_out);
    black_box(&big_out);
    let dw_indices = black_box([0x96u8; 3]); // 2 x 3 x 3 1-bit
    let dw = QDepthwiseConv2DPalettized::<'_, 2, 3, 3, 1, 3, 2, 2, 1, 1, 1, 1> {
        weights: Palette {
            indices: &dw_indices,
            values,
            table_stride: black_box(2),
            per_channel: black_box(true),
        },
        biases: None,
        input_zero_point: zp,
        requantizers: &black_box([rq; 2]),
    };
    let mut dw_out = [[[0i8; 2]; 4]; 3];
    dw.forward(&input, &mut dw_out);
    black_box(&dw_out);
    // 130 x 3 x 3 = 1,170 depthwise weights: the indexed path.
    let dw_big_indices = black_box([0x0Fu8; 439]); // 3-bit
    let dw_big_rqs = black_box([rq; 130]);
    let dw_big = QDepthwiseConv2DPalettized::<'_, 130, 3, 3, 3, 439, 1, 1, 1, 1, 1, 1> {
        weights: Palette {
            indices: &dw_big_indices,
            values,
            table_stride: black_box(5),
            per_channel: black_box(true),
        },
        biases: None,
        input_zero_point: zp,
        requantizers: &dw_big_rqs,
    };
    let dw_big_input: [[[i8; 130]; 2]; 2] = black_box([[[1; 130]; 2]; 2]);
    let mut dw_big_out = [[[0i8; 130]; 2]; 2];
    dw_big.forward(&dw_big_input, &mut dw_big_out);
    black_box(&dw_big_out);
    black_box(palette_index(
        black_box(&dense_indices),
        black_box(3),
        black_box(5),
    ));
    black_box(pack_palette_indices::<3, 8, 3>(&black_box([1u8; 8])));
}

/// The trainable recurrent networks and the inference Elman, under every kind of optimizer.
fn recurrent_networks() {
    let Ok(adam) = Adam::new(
        Q16_16::from_raw(black_box(58982)),
        Q16_16::from_raw(black_box(65470)),
        Q16_16::from_raw(black_box(16)),
    ) else {
        return;
    };
    let (Ok(decay), Ok(adam_decay), Ok(schedule)) = (
        WeightDecay::new(Sgd, Q16_16::from_raw(black_box(66))),
        WeightDecay::new(adam, Q16_16::from_raw(black_box(66))),
        StepDecay::new(black_box(400), Q16_16::from_raw(black_box(58982))),
    ) else {
        return;
    };
    let (Ok(float_decay), Ok(float_schedule)) = (
        WeightDecay::new(AdamFloat::default(), black_box(0.001f32)),
        StepDecay::new(black_box(100), black_box(0.9f32)),
    ) else {
        return;
    };
    lstm::<Q16_16, Tanh, Sigmoid, 3, 16, 4, _>(Q16_16::from_raw, Sgd);
    lstm::<Q8_8, Relu, Linear, 2, 4, 2, _>(|r| Q8_8::from_raw(r as i16), Sgd);
    lstm::<Q16_16, Tanh, Sigmoid, 2, 4, 2, _>(Q16_16::from_raw, adam);
    lstm::<Q16_16, Tanh, Sigmoid, 2, 4, 2, _>(Q16_16::from_raw, Scheduled::new(decay, schedule));
    lstm::<f32, Tanh, Sigmoid, 2, 3, 1, _>(|r| r as f32 / 65536.0, Sgd);
    lstm::<f64, Relu, Linear, 2, 3, 2, _>(|r| f64::from(r) / 65536.0, AdamFloat::default());
    // Floating point with weight decay under AdamFloat and a schedule.
    lstm::<f32, Tanh, Sigmoid, 2, 3, 1, _>(
        |r| r as f32 / 65536.0,
        Scheduled::new(float_decay, float_schedule),
    );
    // Elman networks: both formats, round-up (elman_temporal_xor's), Adam,
    // a schedule, floating point; a round-up feed-forward network beside it.
    elman::<QValueRoundUp<i32, 16>, Tanh, Sigmoid, 1, 8, 1, _>(
        QValueRoundUp::<i32, 16>::from_raw,
        Sgd,
    );
    elman::<Q8_8, Relu, Linear, 2, 4, 2, _>(|r| Q8_8::from_raw(r as i16), Sgd);
    elman::<QValueRoundUp<i16, 8>, Tanh, Sigmoid, 2, 3, 2, _>(
        |r| QValueRoundUp::<i16, 8>::from_raw(r as i16),
        Sgd,
    );
    elman::<Q16_16, Tanh, Sigmoid, 2, 4, 2, _>(
        Q16_16::from_raw,
        Scheduled::new(adam_decay, schedule),
    );
    elman::<f32, Tanh, Sigmoid, 2, 3, 1, _>(|r| r as f32 / 65536.0, Sgd);
    inference_elman::<QValueRoundUp<i16, 8>, Tanh, Sigmoid, 12, 16, 9>(|r| {
        QValueRoundUp::<i16, 8>::from_raw(r as i16)
    });
    inference_elman::<Q16_16, Relu, Linear, 2, 4, 3>(Q16_16::from_raw);
    inference_elman::<f32, Tanh, Sigmoid, 2, 3, 1>(|r| r as f32 / 65536.0);
    // GRU networks: gru_xor's, Q8.8 with a linear output, round-up Q8.8,
    // Adam under a schedule, floating point.
    gru::<QValueRoundUp<i32, 16>, Sigmoid, 2, 8, 1, _>(QValueRoundUp::<i32, 16>::from_raw, Sgd);
    gru::<Q8_8, Linear, 2, 4, 2, _>(|r| Q8_8::from_raw(r as i16), Sgd);
    gru::<QValueRoundUp<i16, 8>, Sigmoid, 2, 3, 2, _>(
        |r| QValueRoundUp::<i16, 8>::from_raw(r as i16),
        Sgd,
    );
    gru::<Q16_16, Sigmoid, 2, 4, 2, _>(Q16_16::from_raw, Scheduled::new(adam_decay, schedule));
    gru::<f32, Sigmoid, 2, 3, 1, _>(|r| r as f32 / 65536.0, Sgd);
}

/// The int8 recurrent cells with every field, input and state opaque.
fn int8_recurrent<C: int8::CellStorage, const IN: usize, const HID: usize>(cell_value: C) {
    let lut = black_box([1i8; 256]);
    let w_in = black_box([[[1i8; IN]; HID]; 4]);
    let w_rec = black_box([[[1i8; HID]; HID]; 4]);
    let biases = black_box([[1i32; HID]; 4]);
    let lstm: QLstmCell<'_, IN, HID, C> = QLstmCell {
        input_weights: &w_in,
        recurrent_weights: &w_rec,
        biases: &biases,
        input_zero_point: black_box(1),
        hidden_zero_point: black_box(-1),
        cell_zero_point: black_box(cell_value),
        params: LstmParams {
            input_to_lut_multiplier: black_box([1 << 30; 4]),
            input_to_lut_shift: black_box([8; 4]),
            recurrent_to_lut_multiplier: black_box([1 << 30; 4]),
            recurrent_to_lut_shift: black_box([8; 4]),
            f_times_c_multiplier: black_box(1 << 30),
            f_times_c_shift: black_box(7),
            i_times_g_multiplier: black_box(1 << 30),
            i_times_g_shift: black_box(7),
            cell_to_tanh_multiplier: black_box(1 << 30),
            cell_to_tanh_shift: black_box(0),
            output_multiplier: black_box(1 << 30),
            output_shift: black_box(8),
        },
        sigmoid_lut: &lut,
        tanh_lut: &lut,
        cell_qmin: black_box(cell_value),
        cell_qmax: black_box(cell_value),
        tanh_cell_lut: &lut,
        output_qmin: black_box(-128),
        output_qmax: black_box(127),
    };
    let x = black_box([2i8; IN]);
    let mut h = black_box([3i8; HID]);
    let mut c = black_box([cell_value; HID]);
    lstm.step(&x, &mut h, &mut c);
    black_box((&h, &c));

    let g_in = black_box([[[1i8; IN]; HID]; 3]);
    let g_rec = black_box([[[1i8; HID]; HID]; 3]);
    let g_biases = black_box([[1i32; HID]; 3]);
    let gru: QGruCell<'_, IN, HID> = QGruCell {
        input_weights: &g_in,
        recurrent_weights: &g_rec,
        biases: &g_biases,
        input_zero_point: black_box(1),
        hidden_zero_point: black_box(-1),
        params: GruParams {
            input_to_lut_multiplier: black_box([1 << 30; 3]),
            input_to_lut_shift: black_box([8; 3]),
            recurrent_to_lut_multiplier: black_box([1 << 30; 3]),
            recurrent_to_lut_shift: black_box([8; 3]),
            r_times_h_multiplier: black_box(1 << 30),
            r_times_h_shift: black_box(7),
            one_minus_z_times_n_multiplier: black_box(1 << 30),
            one_minus_z_times_n_shift: black_box(7),
            z_times_h_multiplier: black_box(1 << 30),
            z_times_h_shift: black_box(7),
        },
        sigmoid_lut: &lut,
        tanh_lut: &lut,
        output_qmin: black_box(-128),
        output_qmax: black_box(127),
    };
    gru.step(&x, &mut h);
    black_box(&h);
}

/// TFLite's int8 sequence layers with every field, input and state opaque.
fn int8_sequence<const IN: usize, const HID: usize, const T: usize>() {
    let wx = black_box([[[1i8; IN]; HID]; 4]);
    let wh = black_box([[[1i8; HID]; HID]; 4]);
    let b = black_box([[1i32; HID]; 4]);
    let lstm: QLstmSequence<'_, IN, HID> = QLstmSequence {
        input_weights: &wx,
        recurrent_weights: &wh,
        biases: &b,
        input_zero_point: black_box(1),
        hidden_zero_point: black_box(-1),
        input_multipliers: black_box([1 << 30; 4]),
        input_shifts: black_box([2; 4]),
        recurrent_multipliers: black_box([1 << 30; 4]),
        recurrent_shifts: black_box([2; 4]),
        forget_cell_multiplier: black_box(1 << 30),
        forget_cell_shift: black_box(14),
        input_cell_multiplier: black_box(1 << 30),
        input_cell_shift: black_box(18),
        cell_tanh_multiplier: black_box(6),
        cell_tanh_shift: black_box(0),
        output_multiplier: black_box(1 << 30),
        output_shift: black_box(22),
        cell_clip: black_box(-5),
    };
    let x = black_box([[2i8; IN]; T]);
    let mut y = [[0i8; HID]; T];
    lstm.forward(&x, &mut y);
    black_box(&y);
    let mut h = black_box([3i8; HID]);
    let mut c = black_box([4i16; HID]);
    lstm.step(&x[0], &mut h, &mut c);
    lstm.reset(&mut h, &mut c);
    black_box((&h, &c));

    let wf = black_box([[1i8; IN]; 6]);
    let wt8 = black_box([[1i8; 5]; 6]);
    let wt16 = black_box([[1i16; 5]; 6]);
    let sb = black_box([1i32; 3]);
    let s8: QSvdf<'_, i8, IN, 3, 2, 5, 6> = QSvdf {
        feature_weights: &wf,
        time_weights: &wt8,
        biases: &sb,
        input_zero_point: black_box(1),
        state_zero_point: black_box(-3),
        output_zero_point: black_box(2),
        feature_multiplier: black_box(1 << 30),
        feature_shift: black_box(3),
        output_multiplier: black_box(1 << 30),
        output_shift: black_box(5),
    };
    let s16: QSvdf<'_, i16, IN, 3, 2, 5, 6> = QSvdf {
        feature_weights: &wf,
        time_weights: &wt16,
        biases: &sb,
        input_zero_point: black_box(1),
        state_zero_point: black_box(0),
        output_zero_point: black_box(2),
        feature_multiplier: black_box(1 << 30),
        feature_shift: black_box(3),
        output_multiplier: black_box(1 << 30),
        output_shift: black_box(5),
    };
    let mut st8 = black_box([[0i8; 5]; 6]);
    let mut st16 = black_box([[0i16; 5]; 6]);
    let mut out = [0i8; 3];
    s8.reset(&mut st8);
    s8.step(&x[0], &mut st8, &mut out);
    s16.reset(&mut st16);
    s16.step(&x[0], &mut st16, &mut out);
    black_box((&st8, &st16, &out));

    // Slices as the importer writes them: a time step, a channel, a middle run.
    let mut step = [[[0i8; HID]; 1]; 1];
    QSlice::<0>.forward(&[y], &mut step);
    let chans: [[[i8; 1]; HID]; T] = black_box(y.map(|r| r.map(|v| [v])));
    let mut first = [[[0i8; 1]; 1]; T];
    QSlice::<0>.forward(&chans, &mut first);
    let mut mid = [[[0i8; 3]; 3]; 2];
    QSlice::<2>.forward(&black_box([[[1i8; 3]; 5]; 2]), &mut mid);
    black_box((&step, &first, &mid));
}

/// The diagonal state-space layers with every parameter opaque, extreme
/// shifts and an inverted output range included.
#[inline(never)]
fn int8_ssm<const C: usize, const T: usize>() {
    let k = |m: i32, sh: i32| SsmCoefficients {
        multiplier: black_box([m; C]),
        shift: black_box([sh; C]),
    };
    let (a, b, c, d, g) = (
        k(-(1 << 30), 1),
        k(i32::MAX, -31),
        k(i32::MIN, 31),
        k(1 << 30, -2),
        k(1 << 30, -12),
    );
    let bias = black_box([40000i32; C]);
    let lti = QStateSpace1D {
        input_zero_point: black_box(-3),
        output_zero_point: black_box(5),
        qmin: black_box(10),
        qmax: black_box(-10),
        a: &a,
        b: &b,
        c: &c,
        d: black_box(Some(&d)),
    };
    let sel = QSelectiveStateSpace1D {
        input_zero_point: black_box(-3),
        output_zero_point: black_box(5),
        qmin: black_box(-128),
        qmax: black_box(127),
        a: &a,
        b: &b,
        c: &c,
        d: black_box(None),
        gate: &g,
        gate_bias: &bias,
    };
    let x = black_box([[7i8; C]; T]);
    let mut y = [[0i8; C]; T];
    let mut s = black_box([i32::MAX; C]);
    lti.forward(&x, &mut s, &mut y);
    lti.step(&x[0], &mut s, &mut y[0]);
    sel.forward(&x, &mut s, &mut y);
    sel.step(&x[0], &mut s, &mut y[0]);
    black_box((&y, &s));
}

/// Batch norm with every parameter opaque: extreme multipliers, shifts and
/// offsets, and an inverted output range.
#[inline(never)]
fn int8_batch_norm<const H: usize, const W: usize, const C: usize>() {
    let params = black_box(
        [QBatchNormChannelParams {
            multiplier: i32::MIN,
            shift: -31,
            bias_addend: i32::MAX,
        }; C],
    );
    let mut y = [[[0i8; C]; W]; H];
    QBatchNorm2D {
        params: &params,
        input_zero_point: black_box(-128),
        output_zero_point: black_box(127),
        qmin: black_box(10),
        qmax: black_box(-10),
    }
    .forward(&black_box([[[-128i8; C]; W]; H]), &mut y);
    let mut z = [[0i8; C]; W];
    QBatchNorm1D {
        params: &params,
        input_zero_point: black_box(5),
        output_zero_point: black_box(-5),
        qmin: black_box(-128),
        qmax: black_box(127),
    }
    .forward(&black_box([[127i8; C]; W]), &mut z);
    black_box((&y, &z));
}

/// The int8 <-> Q-format bridges with every parameter opaque, in each Q
/// format: shifts of +-31, extreme zero points, an inverted range, and
/// floats that are NaN, infinite or far outside the formats.
#[inline(never)]
fn int8_bridge<Q: tinymind::QFormat>(n: usize) {
    let to_q = black_box(AffineToQValueIntParams {
        multiplier: i32::MIN,
        shift: -31,
        zero_point: i32::MAX,
    });
    let to_i8 = black_box(QValueToAffineIntParams {
        multiplier: i32::MAX,
        shift: 31,
        zero_point: i32::MIN,
        qmin: 10,
        qmax: -10,
    });
    let src = black_box([-128i8, 0, 127, 5]);
    let mut qs = [qbridge::affine_to_qvalue_int::<Q>(src[0], &to_q); 4];
    qbridge::affine_to_qvalue_int_buffer(&src[..n.min(4)], &mut qs, &to_q);
    let mut back = [0i8; 3];
    qbridge::qvalue_to_affine_int_buffer(&qs, &mut back, &to_i8);
    black_box(qbridge::qvalue_to_affine_int(qs[0], &to_i8));
    let xs = black_box([f32::NAN, f32::INFINITY, -1e30, 0.5]);
    let grid = Quantization::new(black_box(0.0), black_box(i32::MIN));
    let (low, high) = (black_box(10), black_box(-10));
    let mut fs = [0.0f32; 4];
    qbridge::float_to_qvalue_buffer(&xs, &mut qs);
    qbridge::qvalue_to_float_buffer(&qs, &mut fs);
    qbridge::affine_dequantize_buffer(&src, &mut fs, grid);
    qbridge::quantize_by_reciprocal_buffer(&xs, &mut back, grid, low..=high);
    qbridge::qvalue_to_affine_buffer(&qs, &mut back, grid, -128..=127);
    qbridge::affine_to_qvalue_buffer(&src, &mut qs, grid);
    black_box(qbridge::affine_to_qvalue::<Q>(src[1], grid));
    black_box(qbridge::qvalue_to_affine(qs[1], grid, -128..=127));
    black_box(qbridge::quantize_by_reciprocal(xs[0], grid, -128..=127));
    black_box(qbridge::affine_dequantize(src[2], grid));
    black_box(qbridge::float_to_qvalue::<Q>(xs[1]));
    black_box(qbridge::qvalue_to_float(qs[2]));
    black_box((&qs, &back, &fs));
}

/// The transformer building blocks with every parameter opaque: extreme
/// gammas, betas, epsilons and output shifts, an inverted output range, and
/// tokens past either end of the embedding table.
#[inline(never)]
fn int8_transformer<const R: usize, const F: usize>() {
    black_box(inv_sqrt_q30(black_box(0)));
    black_box(inv_sqrt_q30(black_box(u32::MAX)));
    let gamma = black_box([i16::MIN; F]);
    let beta = black_box([i32::MAX; F]);
    let mut y = [[0i8; F]; R];
    for (epsilon_q, shift, qmin, qmax) in [(i32::MIN, -31, 10, -10), (i32::MAX, 31, -128, 127)] {
        QLayerNorm1D {
            gamma: &gamma,
            beta: &beta,
            epsilon_q: black_box(epsilon_q),
            output_multiplier: black_box(i32::MIN),
            output_shift: black_box(shift),
            output_zero_point: black_box(-128),
            qmin: black_box(qmin),
            qmax: black_box(qmax),
        }
        .forward(&black_box([[-128i8; F]; R]), &mut y);
    }
    let table = black_box([[3i8; F]; R]);
    let rq = Requantizer {
        multiplier: black_box(i32::MIN),
        shift: black_box(-40),
        zero_point: black_box(-128),
        qmin: black_box(1),
        qmax: black_box(-1),
    };
    let embedding = QEmbedding {
        table: &table,
        requantizer: black_box(Some(rq)),
    };
    black_box(embedding.forward(&black_box([-1, 0, i32::MAX, R as i32]), &mut y)).ok();
    QPositionalEncoding1D {
        table: &table,
        adder: black_box(QAdd {
            input_a_zero_point: -128,
            input_b_zero_point: 127,
            left_shift: 40,
            input_a_multiplier: i32::MIN,
            input_a_shift: -40,
            input_b_multiplier: i32::MAX,
            input_b_shift: 40,
            output_requantizer: rq,
        }),
    }
    .forward(&black_box([[-128i8; F]; R]), &mut y);
    black_box(&y);
}

/// The self-attention layers with opaque weights, zero points, requantizers
/// (an inverted range, shifts of +-40), exp tables and states: the causal
/// softmax steps past a full cache and MAX > S.
fn int8_attention<
    const S: usize,
    const E: usize,
    const P: usize,
    const MAX: usize,
    const TOTAL: usize,
>() {
    black_box(softmax_lut_index(black_box(i32::MIN), black_box(i32::MAX)));
    let rq = black_box(Requantizer {
        multiplier: i32::MIN,
        shift: 40,
        zero_point: -128,
        qmin: 1,
        qmax: -1,
    });
    let rq2 = black_box(Requantizer {
        multiplier: i32::MAX,
        shift: -40,
        zero_point: 127,
        qmin: -128,
        qmax: 127,
    });
    let weights = black_box([[[-128i8; P]; E]; 3]);
    let biases = black_box([[i32::MAX; P]; 3]);
    let lut = black_box([i32::MAX; 256]);
    let input = black_box([[127i8; E]; S]);
    let mut y = [[0i8; P]; S];
    let linear = QAttention1D::<'_, S, E, P> {
        weights: &weights,
        biases: black_box(Some(&biases)),
        input_zero_point: black_box(-128),
        q_requantizer: rq,
        k_requantizer: rq2,
        v_requantizer: rq,
        kv_requantizer: rq2,
        output_requantizer: rq,
    };
    let mut scratch = QAttentionScratch::<S, P>::new();
    linear.forward(&input, &mut scratch, &mut y);
    let causal = QCausalAttention1D::<'_, S, E, P> {
        weights: &weights,
        biases: black_box(None),
        input_zero_point: linear.input_zero_point,
        q_requantizer: rq2,
        k_requantizer: rq,
        v_requantizer: rq2,
        kv_requantizer: rq,
        output_requantizer: rq2,
    };
    let mut state = QLinearKvState::<P> {
        kv: black_box([[i32::MIN; P]; P]),
    };
    causal.forward(&input, &mut state, &mut scratch, &mut y);
    let mut one = QAttentionScratch::<1, P>::new();
    let mut o = [0i8; P];
    causal.step(&input[0], &mut state, &mut one, &mut o);
    let soft = QAttentionSoftmax1D::<'_, S, E, P> {
        weights: &weights,
        biases: black_box(Some(&biases)),
        input_zero_point: black_box(-128),
        attn_zero_point: black_box(127),
        q_requantizer: rq,
        k_requantizer: rq2,
        v_requantizer: rq,
        score_requantizer: rq2,
        softmax_exp_lut: &lut,
        attn_qmin: black_box(10),
        attn_qmax: black_box(-10),
        output_requantizer: rq,
    };
    let mut ss = QAttentionSoftmaxScratch::<S, P>::new();
    soft.forward(&input, &mut ss, &mut y);
    let csoft = QCausalAttentionSoftmax1D::<'_, S, E, P, MAX> {
        weights: &weights,
        biases: black_box(None),
        input_zero_point: soft.input_zero_point,
        attn_zero_point: soft.attn_zero_point,
        q_requantizer: rq2,
        k_requantizer: rq,
        v_requantizer: rq2,
        score_requantizer: rq,
        softmax_exp_lut: black_box(&[0; 256]),
        attn_qmin: black_box(-128),
        attn_qmax: black_box(127),
        output_requantizer: rq2,
    };
    let mut cache = QSoftmaxKvCache::<MAX, P>::new();
    let mut cs = QCausalSoftmaxScratch::<S, P, MAX>::new();
    csoft.forward(&input, &mut cache, &mut cs, &mut y);
    let mut c1 = QCausalSoftmaxScratch::<1, P, MAX>::new();
    for _ in 0..black_box(MAX + 2) {
        csoft.step(&input[0], &mut cache, &mut c1, &mut o);
    }
    black_box(cache.append(&black_box([0; P]), &black_box([0; P])));
    black_box((cache.len(), cache.is_empty(), cache.is_full()));
    let heads = QMultiHeadLinearAttention1D::<'_, S, E, P, 2, TOTAL> {
        heads: [linear, linear],
    };
    let mut ho = [[0i8; P]; S];
    let mut ym = [[0i8; TOTAL]; S];
    heads.forward(&input, &mut scratch, &mut ho, &mut ym);
    let memory = black_box([[-128i8; E]; MAX]);
    let cross = QCrossAttention1D::<'_, S, MAX, E, P> {
        weights: &weights,
        biases: black_box(Some(&biases)),
        q_input_zero_point: black_box(127),
        kv_input_zero_point: black_box(-128),
        q_requantizer: rq,
        k_requantizer: rq2,
        v_requantizer: rq,
        kv_requantizer: rq2,
        output_requantizer: rq,
    };
    let mut cs1 = QCrossAttentionScratch::<S, MAX, P>::new();
    cross.forward(&input, &memory, &mut cs1, &mut y);
    cross.query(&input[0], &cs1.kv, &mut o.clone(), &mut o);
    let csx = QCrossAttentionSoftmax1D::<'_, S, MAX, E, P> {
        weights: &weights,
        biases: black_box(None),
        q_input_zero_point: black_box(-128),
        kv_input_zero_point: black_box(127),
        attn_zero_point: soft.attn_zero_point,
        q_requantizer: rq2,
        k_requantizer: rq,
        v_requantizer: rq2,
        score_requantizer: rq,
        softmax_exp_lut: &lut,
        attn_qmin: black_box(10),
        attn_qmax: black_box(-10),
        output_requantizer: rq2,
    };
    // A partly filled cache first (black-boxed length), then a prefill.
    cache.reset();
    for _ in 0..black_box(MAX / 2) {
        black_box(cache.append(&black_box([1; P]), &black_box([2; P])));
    }
    let (mut q1, mut sc, mut at) = ([0i8; P], [0i8; MAX], [0i8; MAX]);
    csx.query(&input[0], &cache, &mut q1, &mut sc, &mut at, &mut o);
    let mut cs2 = QCrossSoftmaxScratch::<S, MAX, P>::new();
    csx.forward(&input, &memory, &mut cache, &mut cs2, &mut y);
    black_box((&y, &o, &ym));
}

/// TFLite's layout layers with opaque tables, zero points and requantizer:
/// any nearest-neighbour index may be out of range, the bilinear sizes
/// include one whose lower tap passes the input, and the products cover
/// both transposes and either operand broadcast.
fn int8_layout() {
    let x: [[[i8; 3]; 4]; 2] = black_box([[[1; 3]; 4]; 2]);
    let mut t = [0i8; 24];
    QTranspose::<1, 2, 4, 3, 3, 1, 0, 2>.forward(&black_box([1i8; 24]), &mut t);
    let rows: [u16; 5] = black_box([0; 5]);
    let columns: [u16; 3] = black_box([0; 3]);
    let mut near = [[[0i8; 3]; 3]; 5];
    QResizeNearest2D {
        rows: &rows,
        columns: &columns,
    }
    .forward(&x, &mut near);
    let mut up = [[[0i8; 3]; 65]; 3];
    QResizeBilinear2D::<false, false>.forward(&x, &mut up);
    let mut aligned = [[[0i8; 3]; 7]; 5];
    QResizeBilinear2D::<true, false>.forward(&x, &mut aligned);
    let mut half = [[[0i8; 3]; 1]; 1];
    QResizeBilinear2D::<false, true>.forward(&x, &mut half);
    let rq = Requantizer {
        multiplier: black_box(1 << 30),
        shift: black_box(4),
        zero_point: black_box(0),
        qmin: black_box(-128),
        qmax: black_box(127),
    };
    let mm = QBatchMatMul::<false, false> {
        lhs_zero_point: black_box(1),
        rhs_zero_point: black_box(-1),
        output_requantizer: rq,
    };
    let mut p = [[[0i8; 3]; 4]; 2];
    mm.forward(&black_box([[[1i8; 4]; 4]; 1]), &x, &mut p);
    let mt = QBatchMatMul::<true, true> {
        lhs_zero_point: black_box(1),
        rhs_zero_point: black_box(-1),
        output_requantizer: rq,
    };
    let mut q = [[[0i8; 2]; 3]; 2];
    mt.forward(&x, &black_box([[[1i8; 4]; 2]; 1]), &mut q);
    black_box((&t, &near, &up, &aligned, &half, &p, &q));
}

/// The FOMO decoder: every score, the threshold, the minimum group size and
/// the connectivity opaque, on a one-cell grid and a larger one.
fn int8_fomo<const GH: usize, const GW: usize, const C: usize, const MAX: usize>() {
    let decoder = QFomoDecoder::<GH, GW, C, MAX> {
        threshold: black_box(0),
        min_cells: black_box(1),
        connect_diagonals: black_box(true),
    };
    let scores = black_box([[[0i8; C]; GW]; GH]);
    let mut found = [QFomoDetection::default(); MAX];
    let mut work = QFomoWorkspace::<GH, GW>::new();
    let n = decoder.decode(&scores, &mut found, &mut work);
    black_box((
        n,
        &found,
        fomo_to_pixels(black_box(found[0].x), black_box(8)),
    ));
}

/// The uncertainty scores, gates and the temporal tracker, every input,
/// argument and zero point opaque (a slice of opaque length for the
/// single-frame scores and the entropy).
fn int8_uncertainty<
    const C: usize,
    const F: usize,
    T: tinymind::int8::uncertainty::UncertaintyValue,
>(
    value: T,
) {
    use tinymind::int8::uncertainty::{
        Prediction, QAbstentionGate, QScoreHistogram, QStreamingQuantile, QTemporalUncertainty,
        cosine_drift_q16, entropy_q16, jensen_shannon_q16, log2_q16, margin_uncertainty,
        max_prob_uncertainty, sigmoid_q16,
    };
    let values = black_box([value; C]);
    let n = black_box(C);
    let short = values.get(..n).unwrap_or(&[]);
    let Prediction {
        class: pm,
        uncertainty: m,
    } = margin_uncertainty(short);
    let Prediction {
        class: pp,
        uncertainty: p,
    } = max_prob_uncertainty(short);
    let mut hist: QScoreHistogram<256, u16> = QScoreHistogram::new();
    hist.add(black_box(300));
    let mut small: QScoreHistogram<2, u8> = QScoreHistogram::new();
    small.add(black_box(1));
    let built = QStreamingQuantile::new(
        black_box(10),
        black_box(6554),
        black_box(256),
        black_box(255),
    );
    let ok = built.is_ok();
    let mut q = built.unwrap_or_default();
    q.update(black_box(u32::MAX));
    let built = QAbstentionGate::new(black_box(5), black_box(16), black_box(65536));
    let gate_ok = built.is_ok();
    let mut gate = built.unwrap_or_default();
    let abstained = gate.abstain(black_box(7));
    gate.set_threshold(black_box(u32::MAX));
    black_box((hist.counts(), small.counts(), q.estimate_q8()));
    black_box((hist.total(), gate.threshold()));
    hist.reset();
    black_box(hist.counts());
    let masses = black_box([1u32; C]);
    let mut scratch = [[0u32; C]; 3];
    let zp = black_box(-128);
    let js = jensen_shannon_q16(&values, &black_box([value; C]), zp, &mut scratch);
    let features = black_box([value; F]);
    let drift = cosine_drift_q16(&features, &black_box([value; F]), black_box(3));
    let mut tracker: QTemporalUncertainty<C, F, T> = QTemporalUncertainty::new(zp, black_box(0));
    tracker.set_combiner(black_box([1, -2, 3, i32::MIN]), black_box(i32::MAX));
    let Prediction {
        class: predicted,
        uncertainty: score,
    } = tracker.update(&values, Some(&features), None);
    let Prediction {
        uncertainty: scores,
        ..
    } = tracker.observe(&values, black_box(None), black_box(Some(70000)));
    black_box(tracker.held());
    tracker.reset();
    tracker.init(black_box(i32::MIN), black_box(i32::MAX));
    black_box((
        m.into(),
        pm,
        p.into(),
        pp,
        hist.conformal_threshold(black_box(6554)),
        small.conformal_threshold(black_box(1)),
        ok,
        q.threshold(),
        gate_ok,
        abstained,
        gate.rate_q16(),
        entropy_q16(masses.get(..n).unwrap_or(&[]), black_box(C as u32)),
        js,
        drift,
        log2_q16(black_box(12345)),
        sigmoid_q16(black_box(-5)),
        score,
        predicted,
        tracker.logit_q12(&scores),
    ));
}

/// The micro_speech front end and each of its steps, every table, parameter
/// and sample opaque; the tables slices of opaque length, so a short one
/// takes the read-past-the-end paths.
fn int8_microfrontend<
    const WINDOW: usize,
    const FFT: usize,
    const HALF: usize,
    const BINS: usize,
    const CHANNELS: usize,
>() {
    use tinymind::int8::microfrontend::{
        QMicroFrontend, QMicroFrontendConfig, QSignalFilterBank, QSignalInt8Output,
        QSignalNoiseReductionParams, QSignalRfft16, signal_energy, signal_fft_auto_scale,
        signal_filter_bank_log, signal_log32, signal_pcan, signal_pcan_gain, signal_pcan_shrink,
        signal_spectral_subtraction, signal_sqrt32, signal_sqrt64, signal_window,
    };
    let cut = |n: usize| black_box(n);
    let window = black_box([1i16; WINDOW]);
    let twiddles = black_box([[1i16; 2]; HALF]);
    let super_twiddles = black_box([[1i16; 2]; HALF]);
    let weights = black_box([1i16; 64]);
    let starts = black_box([1i16; 64]);
    let pcan = black_box([1i16; 125]);
    let config = QMicroFrontendConfig {
        window: &window[..cut(WINDOW).min(WINDOW)],
        window_shift: black_box(12),
        twiddles: &twiddles[..cut(HALF).min(HALF)],
        super_twiddles: &super_twiddles[..cut(HALF / 2).min(HALF)],
        energy_start: black_box(1),
        energy_end: black_box(BINS),
        filter_bank: QSignalFilterBank {
            num_channels: black_box(CHANNELS),
            weights: &weights[..cut(64).min(64)],
            unweights: &weights[..cut(64).min(64)],
            frequency_starts: &starts[..cut(64).min(64)],
            weight_starts: &starts[..cut(64).min(64)],
            widths: &starts[..cut(64).min(64)],
        },
        noise_reduction: QSignalNoiseReductionParams {
            smoothing: black_box(409),
            one_minus_smoothing: black_box(15975),
            alternate_smoothing: black_box(983),
            alternate_one_minus_smoothing: black_box(15401),
            min_signal_remaining: black_box(819),
            smoothing_bits: black_box(10),
            spectral_subtraction_bits: black_box(14),
            clamping: black_box(false),
        },
        pcan_gain_table: &pcan[..cut(125).min(125)],
        pcan_snr_shift: black_box(6),
        log_correction_bits: black_box(3),
        log_output_scale: black_box(64),
        output: QSignalInt8Output {
            mul: black_box(256),
            add: black_box(333),
            div: black_box(666),
            offset: black_box(-128),
            low: black_box(-128),
            high: black_box(127),
        },
    };
    let mut frontend = QMicroFrontend::<WINDOW, FFT, HALF, BINS, CHANNELS>::new(&config);
    let frame = black_box([3i16; WINDOW]);
    let mut features = [0i8; CHANNELS];
    let mut log_features = [0i16; CHANNELS];
    frontend.process(&frame, &mut features);
    frontend.process_log(&frame, &mut log_features);
    frontend.reset();
    black_box((&features, &log_features, frontend.noise()));

    let fft = QSignalRfft16::<FFT, HALF> {
        twiddles: config.twiddles,
        super_twiddles: config.super_twiddles,
    };
    let mut samples = black_box([5i16; FFT]);
    let mut spectrum = [[0i16; 2]; BINS];
    let mut scratch = [[0i16; 2]; HALF];
    let shift = signal_fft_auto_scale(&black_box([7i16; FFT]), &mut samples);
    fft.apply(&samples, &mut spectrum, &mut scratch);
    let mut energy = [0u32; BINS];
    signal_energy(&spectrum, black_box(0), black_box(BINS + 3), &mut energy);
    let mut windowed = [0i16; FFT];
    signal_window(&samples, config.window, black_box(40), &mut windowed);
    let mut accumulated = [0u64; CHANNELS];
    config.filter_bank.apply(&energy, &mut accumulated);
    let mut magnitude = [0u32; CHANNELS];
    for (m, &a) in magnitude.iter_mut().zip(&accumulated) {
        *m = signal_sqrt64(a) >> black_box(40u32).min(31);
    }
    let mut reduced = [0u32; CHANNELS];
    let mut noise = [0u32; CHANNELS];
    signal_spectral_subtraction(
        &config.noise_reduction,
        &magnitude,
        &mut reduced,
        &mut noise,
    );
    signal_pcan(config.pcan_gain_table, black_box(70), &noise, &mut reduced);
    signal_filter_bank_log(&reduced, black_box(64), black_box(40), &mut log_features);
    black_box((
        shift,
        &windowed,
        &log_features,
        signal_sqrt32(black_box(9)),
        signal_pcan_gain(black_box(1 << 20), config.pcan_gain_table),
        signal_pcan_shrink(black_box(1 << 20)),
        signal_log32(black_box(0), black_box(64)),
        config.output.apply(black_box(-5)),
    ));
}

/// Test-time adaptation on the three layers it takes, every parameter,
/// statistic and input opaque.
fn int8_tta() {
    let rq = Requantizer {
        multiplier: black_box(1 << 30),
        shift: black_box(4),
        zero_point: black_box(0),
        qmin: black_box(-128),
        qmax: black_box(127),
    };
    let rqs = black_box([rq; 4]);
    let biases: [i32; 4] = black_box([1, -2, 3, -4]);
    let targets = QTtaTargets {
        mean_q16: black_box([5; 4]),
        var_q8: black_box([7; 4]),
    };
    let x: [[[i8; 3]; 6]; 5] = black_box([[[1; 3]; 6]; 5]);

    let conv_weights: [[[[i8; 3]; 2]; 3]; 4] = black_box([[[[1; 3]; 2]; 3]; 4]);
    let conv = QConv2DPerChannel::<3, 3, 2, 4, 2, 1, 1, 0, 1, 1> {
        weights: &conv_weights,
        biases: Some(&biases),
        input_zero_point: black_box(2),
        requantizers: &rqs,
    };
    let mut calibrator = QTtaCalibrator::<4, 2, 7>::new();
    calibrator.observe(&conv, &x);
    calibrator.reset();
    calibrator.observe(&conv, &x);
    let mut tta = QTtaAdapter::<4, 2, 7>::new(&rqs, Some(&biases), &targets, black_box(7));
    tta.mean_q16 = black_box(tta.mean_q16);
    tta.observe(&conv, &x);
    tta.update();
    let adapted = QConv2DPerChannel {
        requantizers: &tta.requantizers,
        biases: Some(&tta.biases),
        ..conv
    };
    let mut y = [[[0i8; 4]; 7]; 2];
    adapted.forward(&x, &mut y);
    let scale = tta.scale_q16(black_box(5));
    black_box(tta.momentum_shift());
    tta.reset();

    let dw_weights: [[[i8; 3]; 3]; 3] = black_box([[[1; 3]; 3]; 3]);
    let dw_rqs = black_box([rq; 3]);
    let dw_targets = QTtaTargets {
        mean_q16: black_box([5; 3]),
        var_q8: black_box([7; 3]),
    };
    let dw = QDepthwiseConv2D::<3, 3, 3, 1, 1, 1, 1, 1, 1> {
        weights: &dw_weights,
        biases: None,
        input_zero_point: black_box(2),
        requantizers: &dw_rqs,
    };
    let mut dw_tta = QTtaAdapter::<3, 5, 6, 2>::new(&dw_rqs, None, &dw_targets, black_box(40));
    dw_tta.observe(&dw, &x);
    dw_tta.update();

    let pw_weights: [[i8; 3]; 4] = black_box([[1; 3]; 4]);
    let pw = QPointwiseConv2DPerChannel::<3, 4> {
        weights: &pw_weights,
        biases: Some(&biases),
        input_zero_point: black_box(2),
        requantizers: &rqs,
    };
    let mut pw_tta = QTtaAdapter::<4, 5, 6>::new(&rqs, Some(&biases), &targets, black_box(0));
    pw_tta.observe(&pw, &x);
    pw_tta.update();
    black_box((&calibrator, &tta, &y, scale, &dw_tta, &pw_tta));
}

/// Trees and ensembles with every field opaque, so any index may be out of
/// range: the walk, the ensemble and the validity checks must stay total.
fn trees<T: Copy + Into<i32>>(threshold: T, input: T) {
    let node = QTreeNode {
        feature: black_box(0),
        threshold: black_box(threshold),
        left: black_box(1),
        right: black_box(2),
        leaf_value: black_box(3),
    };
    let nodes: [QTreeNode<T>; 5] = black_box([node; 5]);
    let x: [T; 3] = black_box([input; 3]);
    black_box(tree::walk_tree(&nodes, black_box(0), &x, black_box(5)));
    let t = QDecisionTree::<'_, T, 5, 3>::new(&nodes);
    black_box((t.predict(&x), t.is_valid()));
    let roots: [i16; 4] = black_box([0; 4]);
    let classes: [i16; 4] = black_box([1; 4]);
    let base: [i32; 2] = black_box([0; 2]);
    let g = QGbdt::<'_, T, 4, 2, 5, 3> {
        nodes: &nodes,
        tree_root: &roots,
        tree_class: &classes,
        base_score: if black_box(true) { Some(&base) } else { None },
    };
    black_box((g.scores(&x), g.predict(&x), g.is_valid()));
    // Packed trees in both reference widths, every field and the root opaque
    // (references and features out of range, back edges).
    let small = QCompactTreeNode {
        feature: black_box(0u8),
        threshold: black_box(threshold),
        left: black_box(1u8),
        right: black_box(0x80u8),
    };
    let small_nodes: [QCompactTreeNode<u8, T, u8>; 4] = black_box([small; 4]);
    let small_leaves: [i8; 3] = black_box([0; 3]);
    let c = QCompactTree::<'_, u8, T, u8, i8, 4, 3, 3> {
        nodes: &small_nodes,
        leaves: &small_leaves,
        root: black_box(0),
    };
    black_box((c.predict(&x), c.is_valid()));
    let wide = QCompactTreeNode {
        feature: black_box(0u16),
        threshold: black_box(threshold),
        left: black_box(1u16),
        right: black_box(0x8000u16),
    };
    let wide_nodes: [QCompactTreeNode<u16, T, u16>; 4] = black_box([wide; 4]);
    let wide_leaves: [i32; 3] = black_box([0; 3]);
    let w = QCompactTree::<'_, u16, T, u16, i32, 4, 3, 3> {
        nodes: &wide_nodes,
        leaves: &wide_leaves,
        root: black_box(0),
    };
    black_box((w.predict(&x), w.is_valid()));
}

/// An environment whose answers the optimiser cannot see: any number of valid
/// actions (more than `ACTIONS` included) and any random integer.
struct OpaqueEnvironment;

impl qlearn::Environment<4> for OpaqueEnvironment {
    fn valid_actions(&self, _state: usize, actions: &mut [usize; 4]) -> usize {
        *actions = black_box([0; 4]);
        black_box(4)
    }

    fn random_int(&mut self, min: usize, _max: usize) -> usize {
        black_box(min)
    }
}

fn q_learning<V: Scalar>(raw: fn(i32) -> V) {
    let Ok(mut q) = qlearn::QLearner::<V, _, 6, 4>::new(
        OpaqueEnvironment,
        raw(black_box(13_107)),
        raw(black_box(52_428)),
        black_box(50),
    ) else {
        return;
    };
    q.start_new_episode();
    let action = q.take_action(black_box(0)).unwrap_or(black_box(9));
    q.update_from_experience(&qlearn::Experience {
        state: black_box(0),
        action,
        reward: raw(black_box(65_536)),
        new_state: black_box(3),
    });
    q.set_q_value(black_box(7), black_box(1), raw(black_box(1)));
    black_box(q.set_learning_rate(raw(black_box(1))).is_ok());
    black_box(q.set_discount_factor(raw(black_box(1))).is_ok());
    black_box(q.set_random_action_decision_point(black_box(101)).is_ok());
    q.set_state(black_box(8));
    black_box((
        q.environment(),
        q.learning_rate(),
        q.q_value(black_box(2), black_box(5)),
        q.state(),
        q.q_values(),
        q.discount_factor(),
        q.random_action_decision_point(),
    ));
    let table = qlearn::QTable::<V, 6, 4>::from_values(black_box([[raw(3); 4]; 6]));
    black_box(qlearn::QValues::q_value(&table, black_box(7), black_box(5)));
    let _: &mut OpaqueEnvironment = black_box(q.environment_mut());
}

/// The deep Q-network: a learner over a 6-8-4 tanh/linear perceptron, its
/// reads and training steps, with states and actions the compiler cannot see.
fn dqn<V: Scalar>(raw: fn(i32) -> V, encode: fn(usize) -> [V; 6])
where
    Tanh: Activation<V>,
{
    let mut rng = GlibcRand::new(black_box(1));
    let net = MultilayerPerceptron::<V, Tanh, Linear, 6, 8, 4>::new(|| {
        raw(rng.next_i32() % 65_537 - 32_768)
    });
    let q_values = qlearn::QNetwork::new(net, encode, black_box(10));
    let Ok(mut q) = qlearn::QLearner::<V, _, 6, 4, _>::with_q_values(
        OpaqueEnvironment,
        q_values,
        raw(black_box(13_107)),
        raw(black_box(52_428)),
        black_box(50),
    ) else {
        return;
    };
    for _ in 0..black_box(3) {
        let action = q.take_action(black_box(0)).unwrap_or(black_box(9));
        q.update_from_experience(&qlearn::Experience {
            state: black_box(0),
            action,
            reward: raw(black_box(65_536)),
            new_state: black_box(3),
        });
    }
    q.set_q_value(black_box(7), black_box(9), raw(black_box(1)));
    let values = q.q_values_mut();
    black_box(
        values
            .network_mut()
            .set_learning_rate(raw(black_box(1)))
            .is_ok(),
    );
    black_box((
        qlearn::QValues::q_value(values, black_box(2), black_box(5)),
        qlearn::QValues::future_q_value(values, black_box(1), black_box(3)),
        values.target(),
        values.network().learned_values(),
    ));
}

/// The fine-tuning heads: a dense head with each loss (train, the pieces,
/// load and clear) and a prototype head with each distance, with classes and
/// caps the compiler cannot see.
fn heads<V: SoftmaxExp>(raw: fn(i32) -> V) {
    let input: [V; 8] = core::array::from_fn(|i| raw(black_box(i as i32 * 9_000 - 30_000)));
    let rate = raw(black_box(3_277));

    let mut dense = DenseHead::<V, 8, 6>::new();
    let mut rng = GlibcRand::new(black_box(1));
    dense.initialize_weights(|| raw(rng.next_i32() % 65_537 - 32_768));
    let mut deltas = [raw(0); 8];
    black_box(dense.train_class(&input, black_box(2), rate, Some(&mut deltas)));
    black_box(dense.train_class(&input, black_box(9), rate, None));
    let logits = dense.feed_forward(&input);
    let targets = black_box([raw(65_536); 6]);
    let out = dense.output_deltas(&logits, &targets);
    black_box(dense.backward(&out));
    dense.update(&out, &input, rate);
    black_box(SoftmaxCrossEntropyLoss::probabilities(&logits));
    let shipped = dense;
    dense.clear();
    dense.load_weights(&shipped.weights, &shipped.biases);
    black_box((dense.predict(&input), deltas));

    let mut regression = DenseHead::<V, 8, 2, SquaredErrorLoss>::from_weights(
        black_box([[raw(1); 8]; 2]),
        black_box([raw(0); 2]),
    );
    black_box(regression.train(&input, &black_box([raw(1); 2]), rate, None));

    let mut prototypes = PrototypeHead::<V, 8, 6>::new();
    prototypes.learn(&input, black_box(3));
    prototypes.learn(&input, black_box(17));
    prototypes.set_maximum_count(black_box(0));
    prototypes.set_prototype(black_box(1), &input, black_box(9));
    prototypes.forget(black_box(4));
    black_box((
        prototypes.predict(&input),
        prototypes.distance(&input, black_box(5)),
        prototypes.count(black_box(7)),
        prototypes.prototype(black_box(1)).is_some(),
        prototypes.maximum_count(),
    ));
    prototypes.clear();
    let mut manhattan = PrototypeHead::<V, 8, 6, ManhattanDistance>::default();
    manhattan.learn(&input, black_box(0));
    black_box(manhattan.predict(&input));
}

/// Weight blobs: the checks and decoders on any bytes at any offset, and a
/// generated module bound from a blob (or refusing it) and run.
/// Detection post-processing (v22.0), both forms, every parameter opaque.
fn detection() {
    use tinymind::int8::detection::{
        QDetectionParams, QDetectionPostProcess, QDetectionScratch, QDetections,
    };
    static CENTER: [f64; 256] = [0.0; 256];
    static HALF: [f64; 256] = [0.5; 256];
    static ANCHORS: [[f32; 4]; 8] = [[0.5, 0.5, 0.2, 0.2]; 8];
    let params = QDetectionParams {
        y_center_table: black_box(&CENTER),
        x_center_table: black_box(&CENTER),
        h_half_size_table: black_box(&HALF),
        w_half_size_table: black_box(&HALF),
        anchors: black_box(&ANCHORS),
        score_scale: black_box(1.0 / 256.0),
        score_zero_point: black_box(-128),
        score_threshold: black_box(-51),
        iou_threshold: black_box(0.5),
    };
    let enc = black_box([[black_box(3i8); 4]; 8]);
    let scores = black_box([[black_box(20i8); 3]; 8]);
    let mut out = QDetections::<5>::new();
    let mut scratch = QDetectionScratch::<8, 5>::new();
    let fast: QDetectionPostProcess<'_, 8, 3, 2, 5, false> = QDetectionPostProcess { params };
    fast.forward(&enc, &scores, &mut out, &mut scratch);
    black_box(&out);
    black_box(fast.decode(&enc, black_box(9)));
    black_box(fast.boxes_always_valid());
    black_box(fast.dequantize_score(black_box(-7)));
    let regular: QDetectionPostProcess<'_, 8, 3, 2, 5, true, 3> = QDetectionPostProcess { params };
    regular.forward(&enc, &scores, &mut out, &mut scratch);
    black_box(&out);
}

/// On-device training (`int8::train`): every pass on a dense, pointwise,
/// padded convolution and depthwise layer and the pools, with a black-boxed
/// channel list (in and out of range), plus the masks.
fn training<V: tinymind::int8::train::TrainValue>(raw: fn(i32) -> V) {
    use tinymind::int8::train::{
        QTrainScales, add_deltas, mask_clamped_deltas, mask_saturated_deltas,
        mask_saturated_deltas_per_channel,
    };
    let v = |n: i32| raw(black_box(n));
    let ws = [v(3), v(5), v(7), v(9)];
    let iws = [v(11), v(13), v(15), v(17)];
    let scales = QTrainScales {
        input_scale: v(2),
        inverse_input_scale: v(19),
        weight_scales: &ws,
        inverse_weight_scales: &iws,
    };
    let rate = v(1);
    let list = black_box([3u16, 9, 0]);
    let channels: Option<&[u16]> = black_box(Some(&list[..]));
    let acc = black_box(false);
    let mut biases = black_box([1i32; 4]);
    let rq = Requantizer {
        multiplier: 0,
        shift: 0,
        zero_point: 0,
        qmin: black_box(-128),
        qmax: black_box(127),
    };

    let mut dense_w = black_box([[2i8; 6]; 4]);
    let mut d = [v(1); 4];
    let mut id = [v(0); 6];
    mask_saturated_deltas(black_box(&[1i8; 4]), &rq, &mut d);
    QDense::<6, 4>::input_deltas(&dense_w, &scales, &d, &mut id, acc);
    QDensePerChannel::<6, 4>::update_biases(&mut biases, &scales, &d, rate);
    QDense::<6, 4>::update_weights(
        &mut dense_w,
        black_box(&[3i8; 6]),
        1,
        &scales,
        &d,
        rate,
        channels,
    );

    let input = black_box([[[4i8; 6]; 3]; 3]);
    let mut pd = [[[v(1); 4]; 3]; 3];
    let mut pid = [[[v(0); 6]; 3]; 3];
    mask_saturated_deltas_per_channel(black_box(&[[1i8; 4]; 9]), &[rq; 4], pd.as_flattened_mut());
    QPointwiseConv2DPerChannel::<6, 4>::input_deltas(&dense_w, &scales, &pd, &mut pid, acc);
    QPointwiseConv2D::<6, 4>::update_biases(&mut biases, &scales, &pd, rate);
    QPointwiseConv2D::<6, 4>::update_weights(&mut dense_w, &input, 1, &scales, &pd, rate, channels);

    type Conv = QConv2DPerChannel<'static, 6, 3, 3, 4, 1, 1, 1, 1, 1, 1>;
    let mut conv_w = black_box([[[[1i8; 6]; 3]; 3]; 4]);
    Conv::input_deltas(&conv_w, &scales, &pd, &mut pid, acc);
    QConv2D::<6, 3, 3, 4, 1, 1, 1, 1, 1, 1>::update_biases(&mut biases, &scales, &pd, rate);
    Conv::update_weights(&mut conv_w, &input, 1, &scales, &pd, rate, channels);

    type Dw = QDepthwiseConv2D<'static, 4, 3, 3, 2, 2, 1, 1, 1, 1>;
    let dw_in = black_box([[[4i8; 4]; 5]; 5]);
    let mut dw_w = black_box([[[1i8; 3]; 3]; 4]);
    let mut did = [[[v(0); 4]; 5]; 5];
    Dw::input_deltas(&dw_w, &scales, &pd, &mut did, acc);
    Dw::update_biases(&mut biases, &scales, &pd, rate);
    Dw::update_weights(&mut dw_w, &dw_in, 1, &scales, &pd, rate, channels);

    let pooled = black_box([[[4i8; 4]; 3]; 3]);
    QMaxPool2D::<3, 3, 2, 2, 1, 1, 1, 1>::input_deltas(&dw_in, &pooled, &pd, &mut did, acc);
    let mut flat = [v(1); 36];
    mask_clamped_deltas(
        black_box(&[0i8; 36]),
        black_box(0),
        black_box(127),
        &mut flat,
    );
    add_deltas(&flat, black_box(pd.as_flattened_mut().as_flattened_mut()));
    QAvgPool2D::<3, 3, 2, 2, 1, 1, 1, 1>::input_deltas(&pd, &mut did, acc);
    QGlobalAvgPool2D::input_deltas(&d, &mut did, black_box(true));
    black_box((&dense_w, &conv_w, &dw_w, &biases, &id, &pid, &did, &flat));
}

fn weight_blobs() {
    use tinymind::int8::weight_blob::{
        WeightBlobError, check_weight_blob, crc32, crc32_update, i16_array, i32_array, payload,
        read_f32, read_i8, read_i32, read_requantizer, requantizer_array, u8_array, view_i8,
    };
    let bytes: &[i8] = black_box(&DIGITS_BLOB[..]);
    let at = black_box(7usize);
    let _ = black_box(check_weight_blob(
        bytes,
        black_box(0x85AF_943D),
        black_box(4284),
    ));
    black_box(crc32(black_box(&[1u8, 2, 3])));
    black_box(crc32_update(black_box(7), black_box(&[1u8, 2, 3])));
    black_box(black_box(WeightBlobError::BadPayloadCrc).name());
    let p = payload(bytes);
    black_box(read_i32(p, at, -5, 5));
    black_box(read_i8(p, at));
    black_box(read_f32(p, at));
    black_box(read_requantizer(p, at));
    black_box(i32_array::<3>(p, at));
    black_box(i16_array::<3>(p, at));
    black_box(u8_array::<5>(p, at));
    black_box(requantizer_array::<2>(p, at));
    black_box(view_i8::<9>(p, at));
    black_box(int8::palette_packed_bytes(black_box(9), black_box(3)));
    if let Ok(params) = onnx_digits_blob::bind_weights(bytes) {
        let mut arena: onnx_digits_blob::Arena = [0; onnx_digits_blob::ARENA_BYTES];
        let x = black_box(onnx_digits_blob::Input::default());
        black_box(onnx_digits_blob::forward(
            &params,
            &x,
            black_box(&mut arena),
        ));
        let mut out = [0i8; 10];
        onnx_digits_blob::forward_layer(black_box(4), &params, &x, black_box(&mut arena), &mut out);
        black_box(&out);
    }
}

fn one_hot_q16(state: usize) -> [Q16_16; 6] {
    core::array::from_fn(|i| Q16_16::from_int(i32::from(i == state)))
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    arithmetic();
    activations();
    int8_inference();
    weight_blobs();
    detection();
    training(|n| n as f32);
    training(f64::from);
    training(Q16_16::from_raw);
    training(tinymind::QValueRoundUp::<i32, 20>::from_raw);
    int8_conv();
    int8_fft::<2, 1>();
    int8_fft::<256, 128>();
    int8_rfft::<2, 1, 2>();
    int8_rfft::<8, 4, 5>();
    int8_rfft::<256, 128, 129>();
    int8_mel::<4, 2, 3, 2>();
    int8_mel::<256, 128, 129, 32>();
    int8_band_energies::<4, 2, 3>();
    int8_band_energies::<256, 128, 129>();
    int8_time_stats::<2, 0>();
    int8_time_stats::<255, 8>();
    int8_time_stats::<256, 14>();
    int8_anomaly::<1, 1>();
    int8_anomaly::<32, 8>();
    int8_full_gaussian::<1, 1, 1>();
    int8_full_gaussian::<32, 2, 528>();
    int8_reconstruction();
    int8_int4();
    int16x8_layers();
    // The int8 recurrent cells: both cell-state types, an odd shape and a
    // larger one.
    int8_recurrent::<i8, 3, 16>(black_box(0));
    int8_recurrent::<i16, 3, 16>(black_box(0));
    int8_recurrent::<i8, 5, 7>(black_box(0));
    int8_sequence::<6, 10, 12>();
    int8_sequence::<1, 1, 1>();
    int8_ssm::<1, 1>();
    int8_ssm::<16, 24>();
    int8_batch_norm::<1, 1, 1>();
    int8_batch_norm::<3, 5, 17>();
    int8_bridge::<Q8_8>(black_box(4));
    int8_bridge::<Q16_16>(black_box(2));
    int8_bridge::<Saturating<Q16_16>>(black_box(9));
    int8_bridge::<QValueRoundUp<i16, 8>>(black_box(0));
    int8_transformer::<1, 1>();
    int8_transformer::<4, 33>();
    int8_attention::<1, 1, 1, 1, 2>();
    int8_attention::<4, 8, 5, 6, 10>();
    int8_layout();
    int8_tta();
    int8_fomo::<1, 1, 2, 1>();
    int8_fomo::<12, 16, 4, 5>();
    int8_microfrontend::<4, 4, 2, 3, 1>();
    int8_microfrontend::<480, 512, 256, 257, 40>();
    int8_uncertainty::<2, 0, i8>(black_box(0));
    int8_uncertainty::<10, 256, i8>(black_box(0));
    int8_uncertainty::<3, 4, i16>(black_box(0));
    trees::<i8>(black_box(1), black_box(2));
    trees::<u8>(black_box(1), black_box(2));
    trees::<i16>(black_box(1), black_box(2));
    black_box(imported::forward(&black_box([0i8; imported::NUM_INPUTS])));
    black_box(imported_classifier::forward(&black_box(
        [0i8; imported_classifier::NUM_INPUTS],
    )));
    let q = black_box([0i8; imported_trees::NUM_FEATURES]);
    black_box((
        imported_trees::predict(&q),
        imported_trees::predict_inline(&q),
        imported_trees::predict_compact(&q),
    ));
    black_box(imported_cnn::forward(&black_box([[[0i8; 1]; 12]; 12])));
    black_box(imported_cnn_elu::forward(&black_box([[[0i8; 2]; 10]; 8])));
    black_box(imported_cnn_flat::forward(&black_box([[[0i8; 2]; 11]; 9])));
    black_box(imported_lstm::forward(&black_box(
        [[0i8; imported_lstm::NUM_FEATURES]; imported_lstm::SEQUENCE_LENGTH],
    )));
    black_box(imported_lstm_i8::forward(&black_box(
        [[0i8; imported_lstm_i8::NUM_FEATURES]; imported_lstm_i8::SEQUENCE_LENGTH],
    )));
    black_box(imported_lstm::head(&black_box(
        [0i8; imported_lstm::LSTM1_HIDDEN],
    )));
    black_box(imported_onnx_cnn::forward(&black_box(
        imported_onnx_cnn::Input::default(),
    )));
    black_box(imported_onnx_cnn_qop::forward(&black_box(
        imported_onnx_cnn_qop::Input::default(),
    )));
    black_box(imported_onnx_mlp::forward(&black_box(
        imported_onnx_mlp::Input::default(),
    )));
    black_box(imported_onnx_resnet::forward(&black_box(
        imported_onnx_resnet::Input::default(),
    )));
    black_box(imported_onnx_resnet_qop::forward(&black_box(
        imported_onnx_resnet_qop::Input::default(),
    )));
    black_box(imported_onnx_cnn_int4::forward(&black_box(
        imported_onnx_cnn_int4::Input::default(),
    )));
    black_box(imported_onnx_resnet_int4::forward(&black_box(
        imported_onnx_resnet_int4::Input::default(),
    )));
    black_box(imported_onnx_cnn_16x8::forward(&black_box(
        imported_onnx_cnn_16x8::Input::default(),
    )));
    black_box(imported_onnx_resnet_qop_16x8::forward(&black_box(
        imported_onnx_resnet_qop_16x8::Input::default(),
    )));
    let mut arena: onnx_digits::Arena = [0; onnx_digits::ARENA_BYTES];
    black_box(onnx_digits::forward(
        &black_box(onnx_digits::Input::default()),
        black_box(&mut arena),
    ));
    let mut arena_a: onnx_digits_adapt::Arena = [0; onnx_digits_adapt::ARENA_BYTES];
    let mut calibration = onnx_digits_adapt::Calibration::new();
    black_box(onnx_digits_adapt::calibrate(
        black_box(&mut calibration),
        &black_box(onnx_digits_adapt::Input::default()),
        black_box(&mut arena_a),
    ));
    let targets = black_box(onnx_digits_adapt::calibration_targets(&calibration));
    let mut adaptation = onnx_digits_adapt::init_adaptation(&targets, black_box(5));
    black_box(onnx_digits_adapt::forward_adapted(
        black_box(&mut adaptation),
        &black_box(onnx_digits_adapt::Input::default()),
        black_box(&mut arena_a),
        black_box(true),
    ));
    onnx_digits_adapt::reset_adaptation(black_box(&mut adaptation));
    let mut arena4: onnx_digits_int4::Arena = [0; onnx_digits_int4::ARENA_BYTES];
    black_box(onnx_digits_int4::forward(
        &black_box(onnx_digits_int4::Input::default()),
        black_box(&mut arena4),
    ));
    let mut arena_p: onnx_digits_palette::Arena = [0; onnx_digits_palette::ARENA_BYTES];
    black_box(onnx_digits_palette::forward(
        &black_box(onnx_digits_palette::Input::default()),
        black_box(&mut arena_p),
    ));
    let mut arena16: onnx_digits_16x8::Arena = [0; onnx_digits_16x8::ARENA_BYTES / 2];
    black_box(onnx_digits_16x8::forward(
        &black_box(onnx_digits_16x8::Input::default()),
        black_box(&mut arena16),
    ));
    black_box(onnx_layers_se::forward(&black_box(
        onnx_layers_se::Input::default(),
    )));
    let mut arena_se: onnx_layers_se_arena::Arena = [0; onnx_layers_se_arena::ARENA_BYTES];
    black_box(onnx_layers_se_arena::forward(
        &black_box(onnx_layers_se_arena::Input::default()),
        black_box(&mut arena_se),
    ));
    black_box(onnx_layers_dilgroup::forward(&black_box(
        onnx_layers_dilgroup::Input::default(),
    )));
    let mut arena_dilgroup: onnx_layers_dilgroup_arena::Arena =
        [0; onnx_layers_dilgroup_arena::ARENA_BYTES];
    black_box(onnx_layers_dilgroup_arena::forward(
        &black_box(onnx_layers_dilgroup_arena::Input::default()),
        black_box(&mut arena_dilgroup),
    ));
    black_box(onnx_layers_tconv::forward(&black_box(
        onnx_layers_tconv::Input::default(),
    )));
    let mut arena_tconv: onnx_layers_tconv_arena::Arena = [0; onnx_layers_tconv_arena::ARENA_BYTES];
    black_box(onnx_layers_tconv_arena::forward(
        &black_box(onnx_layers_tconv_arena::Input::default()),
        black_box(&mut arena_tconv),
    ));
    black_box(onnx_layers_pools::forward(&black_box(
        onnx_layers_pools::Input::default(),
    )));
    let mut arena_pools: onnx_layers_pools_arena::Arena = [0; onnx_layers_pools_arena::ARENA_BYTES];
    black_box(onnx_layers_pools_arena::forward(
        &black_box(onnx_layers_pools_arena::Input::default()),
        black_box(&mut arena_pools),
    ));
    black_box(onnx_layers_bcadd::forward(&black_box(
        onnx_layers_bcadd::Input::default(),
    )));
    let mut arena_bcadd: onnx_layers_bcadd_arena::Arena = [0; onnx_layers_bcadd_arena::ARENA_BYTES];
    black_box(onnx_layers_bcadd_arena::forward(
        &black_box(onnx_layers_bcadd_arena::Input::default()),
        black_box(&mut arena_bcadd),
    ));
    black_box(onnx_layers_gelu::forward(&black_box(
        onnx_layers_gelu::Input::default(),
    )));
    let mut arena_gelu: onnx_layers_gelu_arena::Arena = [0; onnx_layers_gelu_arena::ARENA_BYTES];
    black_box(onnx_layers_gelu_arena::forward(
        &black_box(onnx_layers_gelu_arena::Input::default()),
        black_box(&mut arena_gelu),
    ));
    black_box(onnx_layers_fomo::forward(&black_box(
        onnx_layers_fomo::Input::default(),
    )));
    let mut arena_fomo: onnx_layers_fomo_arena::Arena = [0; onnx_layers_fomo_arena::ARENA_BYTES];
    black_box(onnx_layers_fomo_arena::forward(
        &black_box(onnx_layers_fomo_arena::Input::default()),
        black_box(&mut arena_fomo),
    ));
    black_box(onnx_layers_maxpools_16x8::forward(&black_box(
        onnx_layers_maxpools_16x8::Input::default(),
    )));
    let mut arena_maxpools_16x8: onnx_layers_maxpools_16x8_arena::Arena =
        [0; onnx_layers_maxpools_16x8_arena::ARENA_BYTES / 2];
    black_box(onnx_layers_maxpools_16x8_arena::forward(
        &black_box(onnx_layers_maxpools_16x8_arena::Input::default()),
        black_box(&mut arena_maxpools_16x8),
    ));
    // Row-streamed stages (tinymind v26.0's row_stream): forward, and
    // forward_layer at any layer index (the stage runs at index 0).
    let mut arena_rows6: onnx_layers_pools_rows6_arena::Arena =
        [0; onnx_layers_pools_rows6_arena::ARENA_BYTES];
    let rows6_input = black_box(onnx_layers_pools_rows6_arena::Input::default());
    black_box(onnx_layers_pools_rows6_arena::forward(
        &rows6_input,
        black_box(&mut arena_rows6),
    ));
    let mut rows6_out = onnx_layers_pools_rows6_arena::Output::default();
    onnx_layers_pools_rows6_arena::forward_layer(
        black_box(0),
        &rows6_input,
        black_box(&mut arena_rows6),
        &mut rows6_out,
    );
    black_box(&rows6_out);
    let mut arena_cnn_rows: onnx_layers_cnn_rows_arena::Arena =
        [0; onnx_layers_cnn_rows_arena::ARENA_BYTES];
    let cnn_rows_input = black_box(onnx_layers_cnn_rows_arena::Input::default());
    black_box(onnx_layers_cnn_rows_arena::forward_with_hook(
        &cnn_rows_input,
        black_box(&mut arena_cnn_rows),
        &mut onnx_layers_cnn_rows_arena::NoHook,
    ));
    let mut cnn_rows_out = onnx_layers_cnn_rows_arena::Output::default();
    onnx_layers_cnn_rows_arena::forward_layer(
        black_box(usize::MAX),
        &cnn_rows_input,
        black_box(&mut arena_cnn_rows),
        &mut cnn_rows_out,
    );
    black_box(&cnn_rows_out);
    // The hooks, forward_layer (any layer index, valid or not) and step.
    let mut tf_arena: tflite_digits::Arena = [0; tflite_digits::ARENA_BYTES];
    let tf_input = black_box(tflite_digits::Input::default());
    black_box(tflite_digits::forward(&tf_input, black_box(&mut tf_arena)));
    black_box(tflite_digits::forward_with_hook(
        &tf_input,
        black_box(&mut tf_arena),
        &mut tflite_digits::NoHook,
    ));
    let mut tf_out = [0i8; 10];
    tflite_digits::forward_layer(
        black_box(3),
        &tf_input,
        black_box(&mut tf_arena),
        &mut tf_out,
    );
    black_box(&tf_out);
    let mut mnv3_arena: tflite_mnv3::Arena = [0; tflite_mnv3::ARENA_BYTES];
    let mnv3_input = black_box(tflite_mnv3::Input::default());
    black_box(tflite_mnv3::forward(
        &mnv3_input,
        black_box(&mut mnv3_arena),
    ));
    let mut window_arena: tflite_window::Arena = [0; tflite_window::ARENA_BYTES];
    let window = black_box(tflite_window::Input::default());
    black_box(tflite_window::forward(
        &window,
        black_box(&mut window_arena),
    ));
    let mut window_out = [0i8; 2];
    tflite_window::forward_layer(
        black_box(5),
        &window,
        black_box(&mut window_arena),
        &mut window_out,
    );
    black_box(&window_out);
    let mut state: tflite_stream::State = [0; tflite_stream::STATE_BYTES];
    let mut stream_arena: tflite_stream::Arena = [0; tflite_stream::ARENA_BYTES];
    tflite_stream::reset(black_box(&mut state));
    let frame = black_box(tflite_stream::Frame::default());
    black_box(tflite_stream::step(
        &frame,
        black_box(&mut state),
        black_box(&mut stream_arena),
    ));
    black_box(tflite_stream::step_with_hook(
        &frame,
        black_box(&mut state),
        black_box(&mut stream_arena),
        &mut tflite_stream::NoHook,
    ));
    let mut fomo_arena: tflite_fomo::Arena = [0; tflite_fomo::ARENA_BYTES];
    let fomo_scores = tflite_fomo::forward(
        &black_box(tflite_fomo::Input::default()),
        black_box(&mut fomo_arena),
    );
    let fomo_decoder = tflite_fomo::FomoDecoder {
        threshold: black_box(0),
        min_cells: black_box(1),
        connect_diagonals: black_box(false),
    };
    let mut fomo_workspace = tflite_fomo::FomoWorkspace::new();
    let mut fomo_found = [tinymind::int8::QFomoDetection::default(); 10];
    black_box(fomo_decoder.decode(
        &black_box(fomo_scores),
        &mut fomo_found,
        &mut fomo_workspace,
    ));
    black_box(&fomo_found);
    let ae_input: tflite_autoencoder::Input = black_box([0; 64]);
    let mut ae_arena: tflite_autoencoder::Arena = [0; tflite_autoencoder::ARENA_BYTES];
    let ae_output = tflite_autoencoder::forward(&ae_input, black_box(&mut ae_arena));
    black_box(tflite_autoencoder::model_reconstruction_error(
        &ae_input,
        &black_box(ae_output),
    ));
    let mut ecg_arena: tflite_ecg::Arena = [0; tflite_ecg::ARENA_BYTES];
    black_box(tflite_ecg::forward(
        &black_box([0; 165]),
        black_box(&mut ecg_arena),
    ));
    let mut published_arena: tflite_eegnet_published::Arena =
        [0; tflite_eegnet_published::ARENA_BYTES];
    black_box(tflite_eegnet_published::forward(
        &black_box([[[0; 1]; 38]; 107]),
        black_box(&mut published_arena),
    ));
    let mut swapped_arena: tflite_eegnet_swapped::Arena = [0; tflite_eegnet_swapped::ARENA_BYTES];
    black_box(tflite_eegnet_swapped::forward(
        &black_box([[[0; 38]; 1]; 107]),
        black_box(&mut swapped_arena),
    ));
    let mut speech_frontend =
        tflite_speech_frontend::Frontend::new(&tflite_speech_frontend::CONFIG);
    let mut speech_input = [[[0i8; 1]; tflite_speech_frontend::CHANNELS]; 49];
    for row in &mut speech_input {
        let mut features = [0i8; tflite_speech_frontend::CHANNELS];
        black_box(speech_frontend.process(
            &black_box([0i16; tflite_speech_frontend::WINDOW_SIZE]),
            &mut features,
        ));
        for (cell, feature) in row.iter_mut().zip(features) {
            cell[0] = feature;
        }
    }
    speech_frontend.reset();
    let mut speech_arena: tflite_speech::Arena = [0; tflite_speech::ARENA_BYTES];
    black_box(tflite_speech::forward(
        &black_box(speech_input),
        black_box(&mut speech_arena),
    ));
    let f = black_box([0i16; imported_forest::NUM_FEATURES]);
    black_box((
        imported_forest::predict(&f),
        imported_forest::predict_inline(&f),
        imported_forest::predict_compact(&f),
    ));
    black_box(imported_trees::quantize_features(&black_box(
        [0.0; imported_trees::NUM_FEATURES],
    )));
    // The examples' configurations: xor 2-4-1 (both formats) and iris 4-8-3.
    network::<Q16_16, Tanh, Sigmoid, 2, 4, 1>(Q16_16::from_raw);
    network::<Q8_8, Tanh, Sigmoid, 2, 4, 1>(|r| Q8_8::from_raw(r as i16));
    network::<Q16_16, Relu, Sigmoid, 4, 8, 3>(Q16_16::from_raw);
    // Multiple hidden layers, both formats.
    deep_network::<Q16_16, Relu, Sigmoid>(Q16_16::from_raw);
    // A regression head (linear output), as in the energy_efficiency example.
    network::<Q16_16, Relu, Linear, 8, 16, 2>(Q16_16::from_raw);
    deep_network::<Q16_16, Relu, Linear>(Q16_16::from_raw);
    // The adaptive optimizers.
    adaptive::<Q16_16>(Q16_16::from_raw);
    adaptive::<Q8_8>(|r| Q8_8::from_raw(r as i16));
    deep_network::<Q8_8, Tanh, Sigmoid>(|r| Q8_8::from_raw(r as i16));
    // Saturating formats: arithmetic and networks.
    saturating();
    network::<Saturating<Q8_8>, Tanh, Sigmoid, 2, 4, 1>(|r| Saturating(Q8_8::from_raw(r as i16)));
    deep_network::<Saturating<Q16_16>, Relu, Linear>(|r| Saturating(Q16_16::from_raw(r)));
    adaptive::<Saturating<Q16_16>>(|r| Saturating(Q16_16::from_raw(r)));
    // Floating point (Tanh and Sigmoid from the libm crate without std).
    network::<f32, Tanh, Sigmoid, 2, 4, 1>(|r| r as f32 / 65536.0);
    network::<f64, Relu, Linear, 8, 16, 2>(|r| f64::from(r) / 65536.0);
    deep_network::<f64, Relu, Sigmoid>(|r| f64::from(r) / 65536.0);
    deep_network::<f32, Tanh, Sigmoid>(|r| r as f32 / 65536.0);
    adaptive_float();
    recurrent_networks();
    network::<QValueRoundUp<i32, 16>, Tanh, Sigmoid, 1, 8, 1>(QValueRoundUp::<i32, 16>::from_raw);
    // Q-learning, both formats and floating point.
    q_learning::<Q16_16>(Q16_16::from_raw);
    q_learning::<Q8_8>(|r| Q8_8::from_raw(r as i16));
    q_learning::<f32>(|r| r as f32 / 65536.0);
    dqn::<Q16_16>(Q16_16::from_raw, one_hot_q16);
    // The fine-tuning heads (the float softmax from the libm crate without std).
    heads::<Q16_16>(Q16_16::from_raw);
    heads::<Q8_8>(|r| Q8_8::from_raw(r as i16));
    heads::<f32>(|r| r as f32 / 65536.0);
    heads::<f64>(|r| f64::from(r) / 65536.0);
    #[allow(clippy::empty_loop)]
    loop {}
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe extern "Rust" {
        // Deliberately undefined: a reachable panic makes the link fail here.
        fn tinymind_panic_is_reachable() -> !;
    }
    // SAFETY: never called in a successful build; that is the check.
    unsafe { tinymind_panic_is_reachable() }
}
