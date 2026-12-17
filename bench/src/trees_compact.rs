//! The imported tree models in their packed form alone
//! (`forward_compact`/`predict_compact`, tinymind (C++)'s QTreeCompactEval):
//! a separate image, so its size is the packed tables' and the walk's without
//! the node pools or the nested `if`s. The hash is the `trees` workload's: the
//! three forms give the same outputs.

use core::fmt::Write;
use core::hint::black_box;

use crate::board::{self, Uart};
use crate::{REPS, median};

#[path = "../../examples/common/imported_trees_data.rs"]
mod data;
#[path = "../../examples/common/imported_trees_forest_model.rs"]
mod forest;
#[path = "../../examples/common/imported_trees_gbdt_model.rs"]
mod gbdt;

/// `trees.rs`'s `EXPECT_HASH`: the host run of the same loop.
const EXPECT_HASH: u32 = 0x4719_E9A0;

fn fnv(hash: &mut u32, v: i32) {
    for b in v.to_le_bytes() {
        *hash ^= u32::from(b);
        *hash = hash.wrapping_mul(0x0100_0193);
    }
}

/// Median cycles of `f` over `REPS` runs.
fn time(mut f: impl FnMut()) -> (u32, u32, u32) {
    let mut t = [0u32; REPS];
    for slot in t.iter_mut() {
        let a = board::cycles();
        f();
        *slot = board::cycles().wrapping_sub(a);
    }
    median(t)
}

fn report(out: &mut Uart, name: &str, (min, med, max): (u32, u32, u32)) {
    let _ = writeln!(out, "{name}_min={min}\n{name}_med={med}\n{name}_max={max}");
}

pub fn run(out: &mut Uart) {
    let _ = writeln!(out, "name=trees-compact");

    let mut hash = 0x811C_9DC5u32;
    let (mut gbdt_ok, mut forest_ok) = (0, 0);
    for (x, &label) in data::TEST_X.iter().zip(&data::TEST_Y) {
        let q = gbdt::quantize_features(x);
        gbdt::forward_compact(&q)
            .iter()
            .for_each(|&v| fnv(&mut hash, v));
        let class = gbdt::predict_compact(&q);
        fnv(&mut hash, class as i32);
        gbdt_ok += u32::from(class == label);

        let q = forest::quantize_features(x);
        forest::forward_compact(&q)
            .iter()
            .for_each(|&v| fnv(&mut hash, v));
        let class = forest::predict_compact(&q);
        fnv(&mut hash, class as i32);
        forest_ok += u32::from(class == label);
    }
    let n = data::NUM_SAMPLES;
    let _ = writeln!(
        out,
        "gbdt_correct={gbdt_ok}/{n}\nforest_correct={forest_ok}/{n}"
    );
    let _ = writeln!(
        out,
        "hash=0x{hash:08X}\nexpect_hash=0x{EXPECT_HASH:08X}\nhash_match={}",
        u32::from(hash == EXPECT_HASH)
    );

    // One prediction, on the first held-out sample.
    let gq = black_box(gbdt::quantize_features(&data::TEST_X[0]));
    let fq = black_box(forest::quantize_features(&data::TEST_X[0]));
    report(
        out,
        "gbdt_compact",
        time(|| {
            black_box(gbdt::predict_compact(black_box(&gq)));
        }),
    );
    report(
        out,
        "forest_compact",
        time(|| {
            black_box(forest::predict_compact(black_box(&fq)));
        }),
    );
}
