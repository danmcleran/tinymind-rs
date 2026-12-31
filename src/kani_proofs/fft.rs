//! The quantized FFT: the Q1.15 multiply floors, the saturation clamps, and the
//! transforms (complex and real-input) never panic or overflow for any samples and any twiddle tables
//! (`-32768` included), which the built-in overflow checks cover; magnitudes
//! saturate only at the both-rails bin.

use crate::int8::fft::{q15_mul, saturate_i16};
use crate::int8::{QFft1D, QRFft1D};

/// `q15_mul(a, b)` is `floor(a * b / 2^15)`: the only `q` with
/// `q * 2^15 <= a * b < (q + 1) * 2^15`.
#[kani::proof]
fn q15_mul_floors() {
    let (a, b): (i16, i16) = (kani::any(), kani::any());
    let p = i64::from(a) * i64::from(b);
    let q = i64::from(q15_mul(i32::from(a), i32::from(b)));
    assert!(q * 32768 <= p && p < (q + 1) * 32768);
}

#[kani::proof]
fn saturate_i16_clamps() {
    let v: i32 = kani::any();
    let s = i32::from(saturate_i16(v));
    assert!(s == v.max(-32768).min(32767));
}

fn any_fft_4<'a>(c: &'a [i16; 2], s: &'a [i16; 2]) -> QFft1D<'a, 4, 2> {
    QFft1D {
        twiddle_cos: c,
        twiddle_sin: s,
    }
}

#[kani::proof]
#[kani::unwind(5)]
fn fft_forward_never_panics() {
    let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
    let (mut re, mut im): ([i16; 4], [i16; 4]) = (kani::any(), kani::any());
    any_fft_4(&c, &s).forward(&mut re, &mut im);
}

#[kani::proof]
#[kani::unwind(5)]
fn fft_inverse_never_panics() {
    let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
    let (mut re, mut im): ([i16; 4], [i16; 4]) = (kani::any(), kani::any());
    any_fft_4(&c, &s).inverse(&mut re, &mut im);
}

/// Skipping the saturation when both products fit in `i16` (the
/// Cortex-M0+ form) gives exactly the saturating form's results, for any
/// samples and any twiddle: one butterfly (N = 2), which every butterfly
/// of every length runs.
#[kani::proof]
#[kani::unwind(3)]
fn fft_saturation_skip_is_exact() {
    let (c, s): ([i16; 1], [i16; 1]) = (kani::any(), kani::any());
    let fft: QFft1D<'_, 2, 1> = QFft1D {
        twiddle_cos: &c,
        twiddle_sin: &s,
    };
    let (re, im): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
    let (mut r0, mut i0) = (re, im);
    fft.transform::<true, false>(&mut r0, &mut i0);
    let (mut r1, mut i1) = (re, im);
    fft.transform::<true, true>(&mut r1, &mut i1);
    // Element by element: `==` on arrays is a memcmp loop.
    assert!(r0[0] == r1[0] && r0[1] == r1[1] && i0[0] == i1[0] && i0[1] == i1[1]);
}

/// The real FFT never panics or overflows for any samples and any
/// twiddles: N = 4 (one fused first stage, a split bin that is its own
/// mirror) and N = 8 (an inner stage after the fused one, a split pair).
#[kani::proof]
#[kani::unwind(5)]
fn rfft_forward_never_panics_4() {
    let (c, s): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
    let input: [i16; 4] = kani::any();
    let fft: QRFft1D<'_, 4, 2> = QRFft1D {
        twiddle_cos: &c,
        twiddle_sin: &s,
    };
    let (mut re, mut im) = ([0i16; 3], [0i16; 3]);
    fft.forward(&input, &mut re, &mut im);
    assert!(im[0] == 0 && im[2] == 0);
}

#[kani::proof]
#[kani::unwind(9)]
fn rfft_forward_never_panics_8() {
    let (c, s): ([i16; 4], [i16; 4]) = (kani::any(), kani::any());
    let input: [i16; 8] = kani::any();
    let fft: QRFft1D<'_, 8, 4> = QRFft1D {
        twiddle_cos: &c,
        twiddle_sin: &s,
    };
    let (mut re, mut im) = ([0i16; 5], [0i16; 5]);
    fft.forward(&input, &mut re, &mut im);
}

/// The fused first stage's `(a ± b) >> 2` fits in `i16` for any two
/// samples, so its plain casts lose nothing.
#[kani::proof]
fn rfft_first_stage_fits() {
    let (a, b): (i16, i16) = (kani::any(), kani::any());
    let (a, b) = (i32::from(a), i32::from(b));
    for v in [(a + b) >> 2, (a - b) >> 2] {
        assert!(v >= -32768 && v <= 32767);
    }
}

/// `magnitude_squared` is `min(r^2 + i^2, i32::MAX)`, spec in i128.
#[kani::proof]
#[kani::unwind(3)]
fn fft_magnitude_saturates() {
    let t = [32767i16];
    let fft: QFft1D<'_, 2, 1> = QFft1D {
        twiddle_cos: &t,
        twiddle_sin: &t,
    };
    let (re, im): ([i16; 2], [i16; 2]) = (kani::any(), kani::any());
    let mut m = [0i32; 2];
    fft.magnitude_squared(&re, &im, &mut m);
    for i in 0..2 {
        let exact = i128::from(re[i]) * i128::from(re[i]) + i128::from(im[i]) * i128::from(im[i]);
        assert!(i128::from(m[i]) == exact.min(i128::from(i32::MAX)));
    }
}
