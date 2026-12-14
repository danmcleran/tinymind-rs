//! Rust entry points for the differential fuzzer (scripts/fuzz-diff.sh).
//!
//! `diff_main.cpp` includes one of tinymind (C++)'s fuzz harnesses and, for
//! every input libFuzzer generates, compares the C++ harness's output digest
//! with the digest these functions return for the same bytes. The decoders
//! are tests/fuzz_harness/, the module tests/fuzz_replay.rs uses to replay
//! the committed corpora, so the two checks cannot drift apart.
//!
//! Its one `unsafe` operation turns the pointer and length libFuzzer passes
//! into a slice. The `tinymind` crate itself stays `#![forbid(unsafe_code)]`.

#[path = "../../../tests/fuzz_harness/mod.rs"]
mod fuzz_harness;

/// The input bytes. libFuzzer may pass a null or dangling pointer with a
/// length of 0.
///
/// # Safety
///
/// When `len` is not 0, `data` must point to `len` readable bytes that stay
/// valid and unchanged for the returned lifetime.
unsafe fn input<'a>(data: *const u8, len: usize) -> &'a [u8] {
    if len == 0 || data.is_null() {
        &[]
    } else {
        // SAFETY: the caller's contract above.
        unsafe { core::slice::from_raw_parts(data, len) }
    }
}

/// `fuzz_qfft1d.cpp`'s digest of `data[..len]`, computed by the Rust layers.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_qfft1d(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    fuzz_harness::fft_input(unsafe { input(data, len) })
}

/// `fuzz_qlstm.cpp`'s digest of `data[..len]`, computed by the Rust layers.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_qlstm(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    fuzz_harness::lstm_input(unsafe { input(data, len) })
}

/// `fuzz_qgru.cpp`'s digest of `data[..len]`, computed by the Rust layers.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_qgru(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    fuzz_harness::gru_input(unsafe { input(data, len) })
}
