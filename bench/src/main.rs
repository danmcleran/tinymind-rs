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

#[cfg(any(
    all(feature = "digits-int8", feature = "digits-int4"),
    all(feature = "digits-int8", feature = "digits-16x8"),
    all(feature = "digits-int4", feature = "digits-16x8")
))]
compile_error!("one digits model per image: enable one of digits-int8, digits-int4, digits-16x8");

#[cfg(feature = "anomaly")]
mod anomaly;
mod board;
#[cfg(any(
    feature = "digits-int8",
    feature = "digits-int4",
    feature = "digits-16x8"
))]
mod digits;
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
    feature = "features-anomaly",
    feature = "head",
    feature = "trees",
    feature = "kws",
    feature = "mlperf-kws",
    feature = "mlperf-ic",
    feature = "mlperf-sww",
    feature = "sweeps-a",
    feature = "sweeps-b",
    feature = "digits-int8",
    feature = "digits-int4",
    feature = "digits-16x8"
)))]
mod mlp;
#[cfg(any(feature = "mlperf-kws", feature = "mlperf-ic"))]
mod mlperf;
#[cfg(any(feature = "sweeps-a", feature = "sweeps-b"))]
mod sweeps;
#[cfg(feature = "mlperf-sww")]
mod sww;
#[cfg(feature = "trees")]
mod trees;
#[cfg(any(feature = "xor-q16", feature = "xor-q8"))]
mod xor;

use core::fmt::Write;

use board::Uart;
use cortex_m_rt::entry;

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
    let _ = writeln!(out, "board={}", board::NAME);
    let _ = writeln!(out, "mhz={}", board::MHZ);
    #[cfg(not(any(
        feature = "xor-q16",
        feature = "xor-q8",
        feature = "anomaly",
        feature = "fft",
        feature = "features-mel",
        feature = "features-anomaly",
        feature = "head",
        feature = "trees",
        feature = "kws",
        feature = "mlperf-kws",
        feature = "mlperf-ic",
        feature = "mlperf-sww",
        feature = "sweeps-a",
        feature = "sweeps-b",
        feature = "digits-int8",
        feature = "digits-int4",
        feature = "digits-16x8"
    )))]
    mlp::run(&mut out);
    #[cfg(any(
        feature = "digits-int8",
        feature = "digits-int4",
        feature = "digits-16x8"
    ))]
    digits::run(&mut out);
    #[cfg(feature = "kws")]
    kws::run(&mut out);
    #[cfg(any(feature = "mlperf-kws", feature = "mlperf-ic"))]
    mlperf::run(&mut out);
    #[cfg(feature = "mlperf-sww")]
    sww::run(&mut out);
    #[cfg(feature = "trees")]
    trees::run(&mut out);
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
