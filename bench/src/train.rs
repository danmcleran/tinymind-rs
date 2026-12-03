//! The training workload of tinymind (C++)'s `benchmarks/tier1_onboard`
//! (WORK_TRAIN): on-device training of the digits model, the generated
//! trainable modules of examples/int8_on_device_training
//! (examples/common/on_device_training_*_model.rs, which
//! tests/on_device_training_golden.rs checks against the C++ example), one
//! per method: `forward` and the generated `backward` timed apart. Feature
//! `train` runs the methods with f32 deltas, `train-q` with Q12.20 ones (no
//! floating point), each in one image as the C++'s VALUE=float / VALUE=q;
//! with a `train-only-<method>` feature the image holds that method alone,
//! as the C++'s TRAIN=<method> image for the L031's 8 KB of RAM.
//!
//! As the C++: the deltas are fixed (target class s % 10 at 0.9, the rest at
//! -0.1) and the learning rate 0.01, so host and board need no softmax; the
//! match is the hash of the logits on the 8 test digits after one step on
//! each (gen_tables.cpp's HASH_TRAIN_*); then 33 steps cycling through the
//! digits, forward and backward timed apart.

use core::fmt::Write;
use core::hint::black_box;

use crate::REPS;
use crate::board::{self, Uart};

/// Median (with minimum and maximum) of `REPS` timings by insertion sort, as
/// digits.rs: `crate::median`'s `sort_unstable` brings 4 KB of code onto the
/// M0+, which this image cannot spare. The timings are taken before it runs.
#[inline(never)]
fn median(mut t: [u32; REPS]) -> (u32, u32, u32) {
    for i in 1..t.len() {
        let mut j = i;
        while j > 0 && t[j - 1] > t[j] {
            t.swap(j - 1, j);
            j -= 1;
        }
    }
    (t[0], t[REPS / 2], t[REPS - 1])
}

#[allow(dead_code)]
mod tables {
    include!(concat!(env!("OUT_DIR"), "/features_tables.rs"));
}

#[allow(dead_code)]
#[path = "../../examples/common/onnx_digits_reference.rs"]
mod reference;

/// The arena every included method fits: training through the residual Add
/// (all_bias_head) keeps more activations live and needs 2,048 bytes, the
/// others 1,024 (C++ `kTrainArenaSize`). Each method's delta scratch is its
/// own `DELTA_SIZE`.
#[cfg(not(train_all_bias_head))]
mod capacity {
    pub const ARENA: usize = 1024;
}
#[cfg(train_all_bias_head)]
mod capacity {
    pub const ARENA: usize = 2048;
}
use capacity::ARENA;

type Input = [[[i8; 1]; 8]; 8];
type Logits = [i8; 10];

/// One method's generated module behind one interface (C++ `Train_<method>`).
trait Method {
    type Params: 'static;
    type Deltas: 'static;
    const NAME: &'static str;
    const HASH: u32;
    const DELTA_BYTES: usize;
    const TRAINABLE_BYTES: usize;
    /// The trained values (the shipped ones) and the delta scratch, in
    /// static RAM as the C++ keeps them: the L031's 8 KB do not hold them on
    /// the stack beside `forward`'s frame. Taken once per image.
    fn storage() -> (&'static mut Self::Params, &'static mut Self::Deltas);
    fn reset(p: &mut Self::Params);
    fn forward(p: &Self::Params, x: &Input, arena: &mut [i8; ARENA]) -> Logits;
    fn backward(
        p: &mut Self::Params,
        x: &Input,
        y: &Logits,
        arena: &[i8; ARENA],
        d: &mut Self::Deltas,
    );
    /// C++ `t1::trainDeltas`: target class s % 10 at 0.9, the rest at -0.1.
    fn set_deltas(d: &mut Self::Deltas, s: usize);
}

macro_rules! method {
    ($ty:ident, $path:literal, $m:ident, $name:literal, $hash:ident, $value:ident) => {
        #[path = $path]
        #[allow(dead_code)]
        mod $m;
        struct $ty;
        impl Method for $ty {
            type Params = $m::Trainable;
            type Deltas = [$m::TrainValue; $m::DELTA_SIZE];
            const NAME: &'static str = $name;
            const HASH: u32 = tables::$hash;
            const DELTA_BYTES: usize = $m::DELTA_SIZE * core::mem::size_of::<$m::TrainValue>();
            const TRAINABLE_BYTES: usize = $m::TRAINABLE_BYTES;
            fn storage() -> (&'static mut Self::Params, &'static mut Self::Deltas) {
                let p = cortex_m::singleton!(: $m::Trainable = $m::Trainable::new());
                let d = cortex_m::singleton!(: [$m::TrainValue; $m::DELTA_SIZE] = [$value::other(); $m::DELTA_SIZE]);
                (p.expect("the params, once"), d.expect("the deltas, once"))
            }
            fn reset(p: &mut Self::Params) {
                p.reset();
            }
            #[inline(never)]
            fn forward(p: &Self::Params, x: &Input, arena: &mut [i8; ARENA]) -> Logits {
                $m::forward(p, x, arena.first_chunk_mut().expect("the arena holds the method's"))
            }
            #[inline(never)]
            fn backward(p: &mut Self::Params, x: &Input, y: &Logits, arena: &[i8; ARENA], d: &mut Self::Deltas) {
                $m::backward(
                    p,
                    x,
                    y,
                    arena.first_chunk().expect("the arena holds the method's"),
                    d,
                    $value::rate(),
                );
            }
            fn set_deltas(d: &mut Self::Deltas, s: usize) {
                for (c, v) in d.iter_mut().take(10).enumerate() {
                    *v = if c == s % 10 { $value::target() } else { $value::other() };
                }
            }
        }
    };
}

/// The f32 values: 0.01, 0.9 and -0.1.
#[allow(dead_code)]
struct F32;
#[allow(dead_code)]
impl F32 {
    fn rate() -> f32 {
        0.01
    }
    fn target() -> f32 {
        0.9
    }
    fn other() -> f32 {
        -0.1
    }
}

/// The Q12.20 words of 0.01, 0.9 and -0.1, rounded to nearest (C++
/// `TrainValue<QValue<12, 20, ...>>`).
#[allow(dead_code)]
struct Q12_20;
#[allow(dead_code)]
impl Q12_20 {
    fn rate() -> tinymind::QValueRoundUp<i32, 20> {
        tinymind::QValueRoundUp::<i32, 20>::from_raw(10_486)
    }
    fn target() -> tinymind::QValueRoundUp<i32, 20> {
        tinymind::QValueRoundUp::<i32, 20>::from_raw(943_718)
    }
    fn other() -> tinymind::QValueRoundUp<i32, 20> {
        tinymind::QValueRoundUp::<i32, 20>::from_raw(-104_858)
    }
}

#[cfg(all(feature = "train", train_head))]
method!(
    Head,
    "../../examples/common/on_device_training_head_model.rs",
    head,
    "train_head",
    HASH_TRAIN_HEAD,
    F32
);
#[cfg(all(feature = "train", train_bias))]
method!(
    Bias,
    "../../examples/common/on_device_training_bias_model.rs",
    bias,
    "train_bias",
    HASH_TRAIN_BIAS,
    F32
);
#[cfg(all(feature = "train", train_bias_head))]
method!(
    BiasHead,
    "../../examples/common/on_device_training_bias_head_model.rs",
    bias_head,
    "train_bias_head",
    HASH_TRAIN_BIAS_HEAD,
    F32
);
#[cfg(all(feature = "train", train_sparse))]
method!(
    Sparse,
    "../../examples/common/on_device_training_sparse_model.rs",
    sparse,
    "train_sparse",
    HASH_TRAIN_SPARSE,
    F32
);
#[cfg(all(feature = "train", train_last_two))]
method!(
    LastTwo,
    "../../examples/common/on_device_training_last_two_model.rs",
    last_two,
    "train_last_two",
    HASH_TRAIN_LAST_TWO,
    F32
);
#[cfg(all(feature = "train", train_all_bias_head))]
method!(
    AllBiasHead,
    "../../examples/common/on_device_training_all_bias_head_model.rs",
    all_bias_head,
    "train_all_bias_head",
    HASH_TRAIN_ALL_BIAS_HEAD,
    F32
);

#[cfg(all(feature = "train-q", train_head))]
method!(
    Head,
    "../../examples/common/on_device_training_head_q_model.rs",
    head_q,
    "train_head_q",
    HASH_TRAIN_HEAD_Q,
    Q12_20
);
#[cfg(all(feature = "train-q", train_bias))]
method!(
    Bias,
    "../../examples/common/on_device_training_bias_q_model.rs",
    bias_q,
    "train_bias_q",
    HASH_TRAIN_BIAS_Q,
    Q12_20
);
#[cfg(all(feature = "train-q", train_bias_head))]
method!(
    BiasHead,
    "../../examples/common/on_device_training_bias_head_q_model.rs",
    bias_head_q,
    "train_bias_head_q",
    HASH_TRAIN_BIAS_HEAD_Q,
    Q12_20
);
#[cfg(all(feature = "train-q", train_sparse))]
method!(
    Sparse,
    "../../examples/common/on_device_training_sparse_q_model.rs",
    sparse_q,
    "train_sparse_q",
    HASH_TRAIN_SPARSE_Q,
    Q12_20
);
#[cfg(all(feature = "train-q", train_last_two))]
method!(
    LastTwo,
    "../../examples/common/on_device_training_last_two_q_model.rs",
    last_two_q,
    "train_last_two_q",
    HASH_TRAIN_LAST_TWO_Q,
    Q12_20
);
#[cfg(all(feature = "train-q", train_all_bias_head))]
method!(
    AllBiasHead,
    "../../examples/common/on_device_training_all_bias_head_q_model.rs",
    all_bias_head_q,
    "train_all_bias_head_q",
    HASH_TRAIN_ALL_BIAS_HEAD_Q,
    Q12_20
);

/// A test digit on the model's input grid (C++ `t1::digitsInput8`).
fn input(pixels: &[u8; 64]) -> Input {
    core::array::from_fn(|r| {
        core::array::from_fn(|c| [reference::PIXEL_TO_INPUT[usize::from(pixels[r * 8 + c])]])
    })
}

/// FNV-1a over the logits' bytes (C++ `t1::fnv`).
fn fnv(mut h: u32, y: &Logits) -> u32 {
    for &v in y {
        h = (h ^ (v as u8 as u32)).wrapping_mul(16_777_619);
    }
    h
}

/// C++ `t1::hashTraining`: one step on each digit, then the hash of the
/// trained model's logits on all of them. `p` starts at the shipped values
/// and is left trained.
fn hash<M: Method>(p: &mut M::Params, arena: &mut [i8; ARENA], d: &mut M::Deltas) -> u32 {
    for (s, pixels) in tables::DIGIT_PIXELS.iter().enumerate() {
        let x = input(pixels);
        let y = M::forward(p, &x, arena);
        M::set_deltas(d, s);
        M::backward(p, &x, &y, arena, d);
    }
    let mut h = 0x811C_9DC5u32;
    for pixels in &tables::DIGIT_PIXELS {
        h = fnv(h, &M::forward(p, &input(pixels), arena));
    }
    h
}

/// The hash against the host's, then `REPS` steps cycling through the
/// digits, forward and backward timed apart (C++ `timeTrain`).
#[inline(never)]
fn time<M: Method>(out: &mut Uart, arena: &mut [i8; ARENA]) {
    let (p, d) = M::storage();
    let matched = hash::<M>(p, arena, d) == M::HASH;
    M::reset(p);
    let (mut tf, mut tb) = ([0u32; REPS], [0u32; REPS]);
    for r in 0..REPS {
        let s = r % tables::DIGIT_PIXELS.len();
        let x = black_box(input(&tables::DIGIT_PIXELS[s]));
        let a = board::cycles();
        let y = M::forward(p, &x, arena);
        tf[r] = board::cycles().wrapping_sub(a);
        M::set_deltas(d, s);
        let a = board::cycles();
        M::backward(p, &x, &y, arena, d);
        tb[r] = board::cycles().wrapping_sub(a);
    }
    black_box(&p);
    let name = M::NAME;
    let (fmin, fmed, fmax) = median(tf);
    let (bmin, bmed, bmax) = median(tb);
    let _ = writeln!(
        out,
        "{name}_forward_min={fmin}\n{name}_forward_med={fmed}\n{name}_forward_max={fmax}\n\
         {name}_backward_min={bmin}\n{name}_backward_med={bmed}\n{name}_backward_max={bmax}\n\
         {name}_match={}\n{name}_trainable={}\n{name}_deltas={}\n{name}_arena={ARENA}",
        u32::from(matched),
        M::TRAINABLE_BYTES,
        M::DELTA_BYTES
    );
}

pub fn run(out: &mut Uart) {
    let arena = cortex_m::singleton!(: [i8; ARENA] = [0; ARENA]).expect("the arena, once");
    #[cfg(train_head)]
    time::<Head>(out, arena);
    #[cfg(train_bias)]
    time::<Bias>(out, arena);
    #[cfg(train_bias_head)]
    time::<BiasHead>(out, arena);
    #[cfg(train_sparse)]
    time::<Sparse>(out, arena);
    #[cfg(train_last_two)]
    time::<LastTwo>(out, arena);
    #[cfg(train_all_bias_head)]
    time::<AllBiasHead>(out, arena);
}
