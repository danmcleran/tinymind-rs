// tinymind (C++)'s fuzz corpora replayed through the Rust layers.
//
// tinymind (C++) fuzzes its int8 kernels with libFuzzer (its `fuzz/`
// directory) and commits each harness's corpus: the inputs libFuzzer kept
// because they reached new code. Its `fuzz/replay_main.cpp` replays a corpus
// without libFuzzer and prints, per input, an FNV-1a digest of every output
// the harness passed to `tinymind_fuzz::emit` (`fuzz/fuzz_check.hpp`).
//
// Each golden here, `tests/golden/fuzz/<harness>.txt`, holds one line per
// corpus input: the digest the C++ replay printed, the input's file name and
// its bytes in hex (`-` when empty). scripts/compare-with-cpp.sh builds the
// C++ replay for each harness, runs it over tinymind (C++)'s corpus at
// `TINYMIND_REF` and checks the golden is current. This test runs each input
// through the decoders in tests/fuzz_harness/ (which ci/fuzz-diff also links
// into its differential fuzzer) and compares the digests.

// The calibration functions need the `std` feature.
#![cfg(feature = "std")]

mod fuzz_harness;

use fuzz_harness::{
    attention_softmax_input, fft_input, gru_input, layer_norm_input, lstm_input, mha_input,
};

// The goldens

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    assert!(text.len() % 2 == 0, "odd hex length");
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex byte"))
        .collect()
}

/// Replays every input of a golden through `run` and checks each digest.
/// Returns the number of inputs and of distinct digests.
fn replay(golden: &str, run: fn(&[u8]) -> u64) -> (usize, usize) {
    let mut inputs = 0;
    let mut digests = std::collections::BTreeSet::new();
    let mut failures = Vec::new();
    for line in golden.lines() {
        let mut fields = line.split(' ');
        let (Some(want), Some(name), Some(bytes), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            panic!("malformed golden line: {line}");
        };
        let want = u64::from_str_radix(want, 16).expect("digest");
        let got = run(&hex(bytes));
        if got != want {
            failures.push(format!("{name}: C++ {want:016x}, Rust {got:016x}"));
        }
        inputs += 1;
        digests.insert(want);
    }
    assert!(
        failures.is_empty(),
        "{} of {inputs} inputs differ from tinymind (C++):\n{}",
        failures.len(),
        failures.join("\n")
    );
    (inputs, digests.len())
}

// Each test also checks the corpus is not trivially small or uniform, so a
// truncated golden cannot pass unnoticed.

#[test]
fn qfft1d_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(include_str!("golden/fuzz/qfft1d.txt"), fft_input);
    assert!(
        inputs >= 500 && distinct >= 450,
        "{inputs} inputs, {distinct} digests"
    );
}

#[test]
fn qlstm_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(include_str!("golden/fuzz/qlstm.txt"), lstm_input);
    assert!(
        inputs >= 450 && distinct >= 300,
        "{inputs} inputs, {distinct} digests"
    );
}

#[test]
fn qgru_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(include_str!("golden/fuzz/qgru.txt"), gru_input);
    assert!(
        inputs >= 350 && distinct >= 150,
        "{inputs} inputs, {distinct} digests"
    );
}

#[test]
fn qlayernorm_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(include_str!("golden/fuzz/qlayernorm.txt"), layer_norm_input);
    assert!(
        inputs >= 150 && distinct >= 100,
        "{inputs} inputs, {distinct} digests"
    );
}

#[test]
fn qattention_softmax_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(
        include_str!("golden/fuzz/qattention_softmax.txt"),
        attention_softmax_input,
    );
    assert!(
        inputs >= 200 && distinct >= 55,
        "{inputs} inputs, {distinct} digests"
    );
}

#[test]
fn qmha_corpus_matches_tinymind_cpp() {
    let (inputs, distinct) = replay(include_str!("golden/fuzz/qmha.txt"), mha_input);
    assert!(
        inputs >= 240 && distinct >= 85,
        "{inputs} inputs, {distinct} digests"
    );
}
