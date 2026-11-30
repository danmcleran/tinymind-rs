// The general and transposed int8 convolutions and the padded pools against
// tinymind (C++)'s QConv2DGeneral, QConvTranspose2D and padded QMaxPool2D /
// QAvgPool2D over random tensors. tests/golden/conv_general/stdout.txt is the
// output of scripts/cpp/conv_general_sweep.cpp, which draws the same tensors,
// biases and requantizers from the same generator, in the same order, and
// runs the C++ layers; scripts/compare-with-cpp.sh rebuilds it and checks the
// golden is current. See that program for what the cases cover. The sweep
// itself is in tests/sweeps/conv_general.rs, which bench/ also runs on
// Cortex-M.

#[path = "sweeps/conv_general.rs"]
mod conv_general;

#[test]
fn general_convolutions_and_padded_pools_match_tinymind_cpp() {
    let mut text = String::new();
    conv_general::run(&mut text);
    assert_eq!(text, include_str!("golden/conv_general/stdout.txt"));
}
