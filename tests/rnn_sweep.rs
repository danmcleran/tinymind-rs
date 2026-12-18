// The Elman network against tinymind's ElmanNeuralNetwork.
// tests/golden/rnn/stdout.txt is the output of scripts/cpp/rnn_sweep.cpp,
// which trains the same networks on the same sequences from the same initial
// weights; scripts/compare-with-cpp.sh rebuilds it and checks the golden is
// current. See that program for what is covered.
// The sweep itself is in tests/sweeps/rnn.rs, which bench/ also runs on
// Cortex-M.

#[path = "sweeps/rnn.rs"]
mod rnn;

#[test]
fn rnn_matches_cpp_golden() {
    let mut out = String::new();
    rnn::report(&mut out);
    let golden = include_str!("golden/rnn/stdout.txt");
    for (i, (a, g)) in out.lines().zip(golden.lines()).enumerate() {
        assert_eq!(a, g, "line {}", i + 1);
    }
    assert_eq!(out.lines().count(), golden.lines().count(), "line count");
}
