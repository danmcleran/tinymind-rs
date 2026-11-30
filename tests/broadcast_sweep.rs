// The broadcasting and N-input concatenation layers against tinymind (C++)'s
// QAddBroadcast, QMulBroadcast, QConcatSlice and QConcatSliceRequantized.
// tests/golden/broadcast/stdout.txt is the output of
// scripts/cpp/broadcast_sweep.cpp, which draws the same parameters and
// tensors from the same generator, in the same order;
// scripts/compare-with-cpp.sh rebuilds it and checks the golden is current.
// See that program for what the cases cover. The sweep itself is in
// tests/sweeps/broadcast.rs, which bench/ also runs on Cortex-M.

#[path = "sweeps/broadcast.rs"]
mod broadcast;

#[test]
fn broadcast_and_concat_slices_match_tinymind_cpp() {
    let mut out = String::new();
    broadcast::report(&mut out);
    assert_eq!(out, include_str!("golden/broadcast/stdout.txt"));
}
