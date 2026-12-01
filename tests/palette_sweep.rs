// The palettized int8 layers against tinymind (C++)'s packPaletteIndices,
// QDensePalettized, QConv2DPalettized and QDepthwiseConv2DPalettized over
// random tensors. tests/golden/palette/stdout.txt is the output of
// scripts/cpp/palette_sweep.cpp, which draws the same indices, tables,
// biases and requantizers from the same generator, in the same order;
// scripts/compare-with-cpp.sh rebuilds it and checks the golden is current.
// See that program for what the cases cover. The sweep itself is in
// tests/sweeps/palette.rs, which bench/ also runs on Cortex-M.

#[path = "sweeps/palette.rs"]
mod palette;

#[test]
fn palettized_layers_match_tinymind_cpp() {
    let mut text = String::new();
    palette::run(&mut text);
    assert_eq!(text, include_str!("golden/palette/stdout.txt"));
}
