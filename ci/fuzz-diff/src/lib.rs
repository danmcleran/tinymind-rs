//! Rust entry points for the differential fuzzer (scripts/fuzz-diff.sh).
//!
//! `diff_main.cpp` includes one C++ fuzz harness and, for every input
//! libFuzzer generates, compares the C++ harness's output digest with the
//! digest these functions return for the same bytes. Two kinds of harness:
//!
//! - tinymind (C++)'s own (`fuzz/fuzz_<name>.cpp`): the decoders are
//!   tests/fuzz_harness/, the module tests/fuzz_replay.rs uses to replay
//!   tinymind (C++)'s committed corpora, so the two checks cannot drift
//!   apart.
//! - This repository's (`ci/fuzz-diff/harness/fuzz_<name>.cpp`), for
//!   ported code tinymind (C++) has no fuzz harness for, with their Rust
//!   halves in this crate (`weight_blob`, `layers`, `frontends`,
//!   `postprocess`, `train`, `ops`, `int16x8`, `heads`) and their seeds in `ci/fuzz-diff/corpus/`.
//!
//! Its one `unsafe` operation turns the pointer and length libFuzzer passes
//! into a slice. The `tinymind` crate itself stays `#![forbid(unsafe_code)]`.

mod frontends;
#[path = "../../../tests/fuzz_harness/mod.rs"]
mod fuzz_harness;
mod heads;
mod int16x8;
mod layers;
mod ops;
mod postprocess;
mod reader;
mod train;
mod weight_blob;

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

/// `fuzz_qlayernorm.cpp`'s digest of `data[..len]`, computed by the Rust layers.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_qlayernorm(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    fuzz_harness::layer_norm_input(unsafe { input(data, len) })
}

/// `fuzz_qattention_softmax.cpp`'s digest of `data[..len]`, computed by the
/// Rust layers.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_qattention_softmax(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    fuzz_harness::attention_softmax_input(unsafe { input(data, len) })
}

/// `fuzz_qmha.cpp`'s digest of `data[..len]`, computed by the Rust layers.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_qmha(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    fuzz_harness::mha_input(unsafe { input(data, len) })
}

/// `harness/fuzz_weight_blob.cpp`'s digest of `data[..len]`, computed by
/// `tinymind::int8::weight_blob`.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_weight_blob(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    weight_blob::input(unsafe { input(data, len) })
}

/// `harness/fuzz_layers.cpp`'s digest of `data[..len]`, computed by the
/// `tinymind::int8` convolution, pooling and dense layers.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_layers(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    layers::input(unsafe { input(data, len) })
}

/// `harness/fuzz_frontends.cpp`'s digest of `data[..len]`, computed by
/// `tinymind::int8::microfrontend` and the log-mel front end.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_frontends(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    frontends::input(unsafe { input(data, len) })
}

/// `harness/fuzz_postprocess.cpp`'s digest of `data[..len]`, computed by
/// `tinymind::int8::detection`, the FOMO decoder and
/// `tinymind::int8::uncertainty`.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_postprocess(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    postprocess::input(unsafe { input(data, len) })
}

/// `harness/fuzz_train.cpp`'s digest of `data[..len]`, computed by
/// `tinymind::int8::train`, `tinymind::int8::tta` and the anomaly scores.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_train(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    train::input(unsafe { input(data, len) })
}

/// `harness/fuzz_ops.cpp`'s digest of `data[..len]`, computed by the
/// `tinymind::int8` elementwise, layout, int4 and palette operations.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_ops(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    ops::input(unsafe { input(data, len) })
}

/// `harness/fuzz_int16x8.cpp`'s digest of `data[..len]`, computed by
/// `tinymind::int16x8`, `tinymind::int8::QSoftmax` and the int8 sequence
/// layers.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_int16x8(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    int16x8::input(unsafe { input(data, len) })
}

/// `harness/fuzz_heads.cpp`'s digest of `data[..len]`, computed by
/// `tinymind::head`, `tinymind::training`, `tinymind::NeuralNetwork` and
/// `tinymind::tree`.
///
/// # Safety
///
/// As [`input`]: `data` points to `len` readable bytes, or `len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinymind_rs_fuzz_heads(data: *const u8, len: usize) -> u64 {
    // SAFETY: forwarded from this function's contract.
    heads::input(unsafe { input(data, len) })
}
