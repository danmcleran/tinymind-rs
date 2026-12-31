//! The log-mel front end (`int8::mel`).

use crate::int8::mel::{log2_q30, natural_log_from_log2_q30};
use crate::int8::{QLogMelSpectrogram, QMelWorkspace, QMfcc};

/// `log2_q30(x)` has integer part `floor(log2 x)` and a fraction in
/// `[0, 2^30]`, for every nonzero `x`.
#[kani::proof]
fn log2_q30_brackets() {
    let x: u64 = kani::any();
    kani::assume(x != 0);
    let msb = i64::from(63 - x.leading_zeros());
    let l = log2_q30(x);
    assert!(l >= msb << 30 && l <= (msb + 1) << 30);
}

/// The natural log never overflows over the arguments `forward` can pass
/// (a 64-bit energy's log2 plus offsets between -134 and 0, in Q30).
#[kani::proof]
fn natural_log_never_overflows() {
    let l: i64 = kani::any();
    kani::assume(l > -(200i64 << 30) && l < (200i64 << 30));
    natural_log_from_log2_q30::<0>(l);
    natural_log_from_log2_q30::<8>(l);
    natural_log_from_log2_q30::<14>(l);
}

/// One frame of four samples through any tables, band layout (bands that
/// reach past the bins and past the weights included), pre-emphasis,
/// floor and samples, then the MFCCs: never a panic or an overflow.
#[kani::proof]
#[kani::unwind(6)]
fn log_mel_never_panics() {
    let window: [i16; 4] = kani::any();
    let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
    let start: [u16; 2] = kani::any();
    let length: [u16; 2] = kani::any();
    let weights: [u16; 3] = kani::any();
    let used: usize = kani::any();
    kani::assume(used <= 3);
    let mel: QLogMelSpectrogram<'_, 4, 2, 2> = QLogMelSpectrogram {
        window: &window,
        twiddle_cos: &c,
        twiddle_sin: &s,
        band_start: &start,
        band_length: &length,
        weights: &weights[..used],
        preemphasis: kani::any(),
        log_floor: kani::any(),
    };
    let frame: [i16; 4] = kani::any();
    let mut ws = QMelWorkspace::<4, 3>::new();
    let mut out = [0i16; 2];
    mel.forward(&frame, kani::any(), &mut out, &mut ws);
    let dct: [[i16; 2]; 2] = kani::any();
    let mut coeffs = [0i32; 2];
    QMfcc { dct: &dct }.forward(&out, &mut coeffs);
}
