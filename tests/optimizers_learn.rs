//! Every optimizer learns, with the settings its documentation gives, and the known
//! exceptions stay as documented.
//!
//! The other suites compare training with tinymind (C++) bit for bit, which says
//! nothing about a setting that is as poor in both libraries. Here a 2-12-2 network
//! learns two tasks that no straight line solves, from three sets of initial
//! weights, and must reach a stated accuracy on points that it has not seen.

use tinymind::rand::GlibcRand;
use tinymind::{
    Activation, Adam, MultilayerPerceptron, Optimizer, Q8_8, Q16_16, RmsProp, Scalar, Sgd, Sigmoid,
    Tanh,
};
#[cfg(any(feature = "std", feature = "libm"))]
use tinymind::{AdamFloat, RmsPropFloat};

/// A number in `0.0..1.0`.
fn unit(rng: &mut GlibcRand) -> f64 {
    f64::from(rng.next_i32()) / 2_147_483_648.0
}

/// Whether a point lies in a circle around the center of the square.
fn circle([x, y]: [f64; 2]) -> bool {
    x * x + y * y < 0.48
}

/// Whether a point lies in the upper right or the lower left quadrant.
fn quadrants([x, y]: [f64; 2]) -> bool {
    x * y > 0.0
}

/// The accuracy, in percent, after 40,000 training steps on random points.
fn accuracy<V: Scalar, Opt: Optimizer<V>>(
    task: fn([f64; 2]) -> bool,
    from: fn(f64) -> V,
    optimizer: Opt,
    learning_rate: f64,
    seed: u32,
) -> f64
where
    Tanh: Activation<V>,
    Sigmoid: Activation<V>,
{
    let mut weights = GlibcRand::new(seed);
    let mut network = MultilayerPerceptron::<V, Tanh, Sigmoid, 2, 12, 2, Opt>::with_optimizer(
        || from(unit(&mut weights) - 0.5),
        optimizer,
    );
    network.set_learning_rate(from(learning_rate));
    let mut points = GlibcRand::new(seed + 100);
    let mut point = || [(); 2].map(|()| 2.0 * unit(&mut points) - 1.0);
    for _ in 0..40_000 {
        let p = point();
        network.feed_forward(&p.map(from));
        let inside = f64::from(u8::from(task(p)));
        network.train(&[from(1.0 - inside), from(inside)]);
    }
    let correct = (0..4000)
        .filter(|_| {
            let p = point();
            network.feed_forward(&p.map(from));
            network.predicted_class() == usize::from(task(p))
        })
        .count();
    correct as f64 / 40.0
}

/// The lowest accuracy over both tasks and three seeds.
fn lowest<V: Scalar, Opt: Optimizer<V>>(
    from: fn(f64) -> V,
    optimizer: impl Fn() -> Opt,
    learning_rate: f64,
) -> f64
where
    Tanh: Activation<V>,
    Sigmoid: Activation<V>,
{
    let tasks: [fn([f64; 2]) -> bool; 2] = [circle, quadrants];
    tasks
        .into_iter()
        .flat_map(|task| (1..=3).map(move |seed| (task, seed)))
        .map(|(task, seed)| accuracy(task, from, optimizer(), learning_rate, seed))
        .fold(100.0, f64::min)
}

fn q16(x: f64) -> Q16_16 {
    Q16_16::from_raw((x * 65536.0).round() as i32)
}

#[test]
fn sgd_learns() {
    let fixed = lowest(q16, || Sgd, 0.03);
    let float = lowest(|x| x, || Sgd, 0.03);
    println!("SGD: Q16.16 {fixed}%, f64 {float}%");
    assert!(fixed > 90.0 && float > 90.0);
}

#[test]
fn adam_learns() {
    let fixed = lowest(q16, Adam::<Q16_16>::default, 0.01);
    println!("Adam: Q16.16 {fixed}%");
    assert!(fixed > 90.0);
}

/// With the epsilon that the documentation of [`RmsProp`] gives. The default, tinymind
/// (C++)'s, is one LSB, and does not learn: see `rmsprop_default_in_fixed_point`.
#[test]
fn rmsprop_learns_with_the_documented_epsilon() {
    let optimizer = || RmsProp::new(Q16_16::from_raw(58_982), Q16_16::from_raw(2_560));
    let fixed = lowest(q16, optimizer, 0.01);
    println!("RMSprop: Q16.16 {fixed}%");
    assert!(fixed > 90.0);
}

/// A known limit, not a wish: when tinymind (C++)'s default epsilon changes, this
/// fails, and the warning in the documentation of [`RmsProp`] has to go.
#[test]
fn rmsprop_default_in_fixed_point() {
    let fixed = lowest(q16, RmsProp::<Q16_16>::default, 0.01);
    println!("RMSprop's default: Q16.16 {fixed}%");
    assert!(fixed < 70.0);
}

/// In Q8.8 plain SGD learns, and the optimizers that square a gradient do not: another
/// known limit that the documentation states.
#[test]
fn q8_8_is_for_sgd() {
    let q8 = |x: f64| Q8_8::from_raw((x * 256.0).round() as i16);
    let sgd = lowest(q8, || Sgd, 0.1);
    let adam = lowest(q8, Adam::<Q8_8>::default, 0.1);
    let rmsprop = lowest(q8, RmsProp::<Q8_8>::default, 0.1);
    println!("Q8.8: SGD {sgd}%, Adam {adam}%, RMSprop {rmsprop}%");
    assert!(sgd > 88.0 && adam < 70.0 && rmsprop < 70.0);
}

#[cfg(any(feature = "std", feature = "libm"))]
#[test]
fn float_optimizers_learn() {
    let adam = lowest(|x| x, AdamFloat::default, 0.01);
    let adam32 = lowest(|x| x as f32, AdamFloat::default, 0.01);
    let rmsprop = lowest(|x| x, RmsPropFloat::default, 0.01);
    let rmsprop32 = lowest(|x| x as f32, RmsPropFloat::default, 0.01);
    println!("f64, f32: Adam {adam}%, {adam32}%; RMSprop {rmsprop}%, {rmsprop32}%");
    assert!(adam > 90.0 && adam32 > 90.0 && rmsprop > 90.0 && rmsprop32 > 90.0);
}
