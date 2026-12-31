use crate::int8::microfrontend::{
    QSignalInt8Output, QSignalNoiseReductionParams, QSignalRfft16, signal_filter_bank_log,
    signal_pcan, signal_spectral_subtraction, signal_sqrt32, signal_sqrt64, signal_window,
};

/// Both square roots never panic for any input. That they round is a
/// unit test (every input below 200,000 and both edges of every root):
/// the multiplying spec is too slow here.
#[kani::proof]
#[kani::unwind(33)]
fn square_roots_never_panic() {
    let _ = signal_sqrt32(kani::any());
    let _ = signal_sqrt64(kani::any());
}

/// The other per-frame steps never panic for any input, parameters and
/// table (the PCAN and log steps read their tables through `get`).
#[kani::proof]
#[kani::unwind(4)]
fn signal_steps_never_panic() {
    let frame: [i16; 3] = kani::any();
    let window: [i16; 2] = kani::any();
    let mut windowed = [0i16; 3];
    signal_window(&frame, &window, kani::any(), &mut windowed);
    let p = QSignalNoiseReductionParams {
        smoothing: kani::any(),
        one_minus_smoothing: kani::any(),
        alternate_smoothing: kani::any(),
        alternate_one_minus_smoothing: kani::any(),
        min_signal_remaining: kani::any(),
        smoothing_bits: kani::any(),
        spectral_subtraction_bits: kani::any(),
        clamping: kani::any(),
    };
    let input: [u32; 2] = kani::any();
    let mut noise: [u32; 2] = kani::any();
    let mut reduced = [0u32; 2];
    signal_spectral_subtraction(&p, &input, &mut reduced, &mut noise);
    let table: [i16; 6] = kani::any();
    let length: usize = kani::any_where(|&n: &usize| n <= 6);
    signal_pcan(&table[..length], kani::any(), &noise, &mut reduced);
    let mut log = [0i16; 2];
    signal_filter_bank_log(&reduced, kani::any(), kani::any(), &mut log);
    let output = QSignalInt8Output {
        mul: kani::any(),
        add: kani::any(),
        div: kani::any(),
        offset: kani::any(),
        low: kani::any(),
        high: kani::any(),
    };
    let _ = output.apply(kani::any());
}

/// The 8-point real FFT (one radix-4 stage and the real split) never
/// panics for any samples and any twiddles, tables of any length.
#[kani::proof]
#[kani::unwind(6)]
fn rfft16_never_panics() {
    let twiddles: [[i16; 2]; 4] = kani::any();
    let super_twiddles: [[i16; 2]; 2] = kani::any();
    let t: usize = kani::any_where(|&n: &usize| n <= 4);
    let s: usize = kani::any_where(|&n: &usize| n <= 2);
    let fft = QSignalRfft16::<8, 4> {
        twiddles: &twiddles[..t],
        super_twiddles: &super_twiddles[..s],
    };
    let input: [i16; 8] = kani::any();
    let mut spectrum = [[0i16; 2]; 5];
    let mut scratch = [[0i16; 2]; 4];
    fft.apply(&input, &mut spectrum, &mut scratch);
}
