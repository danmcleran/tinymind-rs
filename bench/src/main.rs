//! On-board checks for the tinymind crate. Each image runs one workload and
//! prints a key=value report over the ST-LINK virtual COM port, in the format of
//! tinymind's benchmark harness (`# begin bench` ... `# end bench`).

#![no_std]
#![no_main]

#[cfg(any(
    all(feature = "mlperf-kws", feature = "mlperf-ic"),
    all(feature = "mlperf-kws", feature = "mlperf-sww"),
    all(feature = "mlperf-ic", feature = "mlperf-sww")
))]
compile_error!("one MLPerf model per image: enable one of mlperf-kws, mlperf-ic, mlperf-sww");
#[cfg(all(feature = "person-all", feature = "person-rows"))]
compile_error!("one person arena plan per image: enable person, person-all or person-rows");

#[cfg(feature = "anomaly")]
mod anomaly;
#[cfg(feature = "autoencoder")]
mod autoencoder;
mod board;
#[cfg(feature = "detect")]
mod detect;
// build.rs sets cfg(digits) for exactly one tier1 model feature.
#[cfg(digits)]
mod digits;
#[cfg(feature = "ecg")]
mod ecg;
#[cfg(any(feature = "faults-mel", feature = "faults-bands"))]
mod faults;
#[cfg(any(feature = "features-mel", feature = "features-anomaly"))]
mod features;
#[cfg(feature = "fft")]
mod fft;
#[cfg(feature = "head")]
mod head;
#[cfg(feature = "kws")]
mod kws;
#[cfg(not(any(
    feature = "xor-q16",
    feature = "xor-q8",
    feature = "anomaly",
    feature = "fft",
    feature = "features-mel",
    feature = "faults-mel",
    feature = "faults-bands",
    feature = "autoencoder",
    feature = "ecg",
    feature = "features-anomaly",
    feature = "head",
    feature = "trees",
    feature = "trees-compact",
    feature = "kws",
    feature = "mlperf-kws",
    feature = "mlperf-ic",
    feature = "mlperf-sww",
    feature = "person",
    feature = "sweeps-a",
    feature = "sweeps-b",
    feature = "detect",
    feature = "train",
    feature = "train-q",
    feature = "tta",
    digits
)))]
mod mlp;
#[cfg(any(feature = "mlperf-kws", feature = "mlperf-ic"))]
mod mlperf;
#[cfg(feature = "person")]
mod person;
#[cfg(any(feature = "sweeps-a", feature = "sweeps-b"))]
mod sweeps;
#[cfg(feature = "mlperf-sww")]
mod sww;
#[cfg(any(feature = "train", feature = "train-q"))]
mod train;
#[cfg(feature = "trees")]
mod trees;
#[cfg(feature = "trees-compact")]
mod trees_compact;
#[cfg(feature = "tta")]
mod tta;
#[cfg(any(feature = "xor-q16", feature = "xor-q8"))]
mod xor;

use core::fmt::Write;

use board::Uart;
use cortex_m_rt::entry;
// The baseline image runs no workload; without this, cargo warns that the crate
// is unused there.
use tinymind as _;

/// Writes `s` as it is, out of line: `write_str` is long once inlined.
#[inline(never)]
pub fn put(out: &mut Uart, s: &str) {
    let _ = out.write_str(s);
}

/// Timed repetitions per measurement; the median is reported (as tinymind does).
pub const REPS: usize = 33;

/// Median of `REPS` timings.
pub fn median(mut t: [u32; REPS]) -> (u32, u32, u32) {
    t.sort_unstable();
    (t[0], t[REPS / 2], t[REPS - 1])
}

#[entry]
fn main() -> ! {
    board::init();
    board::stack_paint();
    let mut out = Uart;
    let _ = writeln!(out, "\n# begin bench");
    // Strings go out through `write_str`: a `{}` of one brings in 1.3 KB of
    // padding code, which the fullest images for the L031 cannot spare.
    for s in ["board=", board::NAME, "\n"] {
        put(&mut out, s);
    }
    let _ = writeln!(out, "mhz={}", board::MHZ);
    #[cfg(not(any(
        feature = "xor-q16",
        feature = "xor-q8",
        feature = "anomaly",
        feature = "fft",
        feature = "features-mel",
        feature = "faults-mel",
        feature = "faults-bands",
        feature = "autoencoder",
        feature = "ecg",
        feature = "features-anomaly",
        feature = "head",
        feature = "trees",
        feature = "trees-compact",
        feature = "kws",
        feature = "mlperf-kws",
        feature = "mlperf-ic",
        feature = "mlperf-sww",
        feature = "person",
        feature = "person",
        feature = "sweeps-a",
        feature = "sweeps-b",
        feature = "detect",
        feature = "train",
        feature = "train-q",
        feature = "tta",
        digits
    )))]
    mlp::run(&mut out);
    #[cfg(digits)]
    digits::run(&mut out);
    #[cfg(feature = "detect")]
    detect::run(&mut out);
    #[cfg(any(feature = "train", feature = "train-q"))]
    train::run(&mut out);
    #[cfg(feature = "tta")]
    tta::run(&mut out);
    #[cfg(feature = "kws")]
    kws::run(&mut out);
    #[cfg(any(feature = "mlperf-kws", feature = "mlperf-ic"))]
    mlperf::run(&mut out);
    #[cfg(feature = "mlperf-sww")]
    sww::run(&mut out);
    #[cfg(feature = "person")]
    person::run(&mut out);
    #[cfg(feature = "trees")]
    trees::run(&mut out);
    #[cfg(feature = "trees-compact")]
    trees_compact::run(&mut out);
    #[cfg(any(feature = "sweeps-a", feature = "sweeps-b"))]
    sweeps::run(&mut out);
    #[cfg(feature = "anomaly")]
    anomaly::run(&mut out);
    #[cfg(feature = "fft")]
    fft::run(&mut out);
    #[cfg(feature = "head")]
    head::run(&mut out);
    #[cfg(any(feature = "features-mel", feature = "features-anomaly"))]
    features::run(&mut out);
    #[cfg(any(feature = "faults-mel", feature = "faults-bands"))]
    faults::run(&mut out);
    #[cfg(feature = "autoencoder")]
    autoencoder::run(&mut out);
    #[cfg(feature = "ecg")]
    ecg::run(&mut out);
    #[cfg(feature = "xor-q16")]
    xor::run::<tinymind::Q16_16>(&mut out, "xor-q16.16", xor::Q16_EXPECT);
    #[cfg(feature = "xor-q8")]
    xor::run::<tinymind::Q8_8>(&mut out, "xor-q8.8", xor::Q8_EXPECT);
    let _ = writeln!(out, "stack_bytes={}", board::stack_used());
    let _ = writeln!(out, "static_ram={}", board::static_ram());
    let _ = writeln!(out, "# end bench");
    board::flush();
    board::finish(true)
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    let _ = writeln!(Uart, "\n# PANIC");
    board::finish(false)
}
