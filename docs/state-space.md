---
title: State space (S4-style)
layout: default
parent: Build with the int8 layers
nav_order: 40.01
---

# Int8 state-space layers

The `state_space_int8` example is a port of tinymind (C++)'s [state-space example](https://danmcleran.github.io/tinymind/examples/state_space_int8.html): a diagonal state-space layer, the linear recurrence at the heart of S4-style sequence models, running in int8 as a streaming filter.

## How it works

- **A recurrence per channel.** `int8::QStateSpace1D` runs one first-order recurrence per channel, with no mixing between channels: the state is `s = a s + b x` and the output `y = c s + d x`, where `d` is an optional skip from input to output. The pole `a` sets how long each channel remembers; it must stay below 1 in magnitude.
- **Constant state.** The state is one `i32` per channel, whatever the length of the sequence, so a stream of any length runs in fixed memory. `step` advances one timestep; `forward` clears the state and steps through a whole sequence, with the same results.
- **Selective.** `int8::QSelectiveStateSpace1D` scales each channel's input drive by a gate computed from the input itself, `g = clamp(wg x + bg, 0, 1)`: the input decides how much of itself enters the state. This is the selectivity a Mamba-style model adds to a fixed recurrence, here as a clamped affine in Q15 with no lookup table.
- **Integer coefficients.** Each coefficient is a multiplier and shift per channel (`int8::SsmCoefficients`). On the host, `calibration::build_ssm_params` and `calibration::build_selective_gate_params` (feature `std`) turn the real coefficients and the input, state and output scales into them.

## The example

Four channels of a synthetic signal (decaying sines plus a faster tone) run for 32 timesteps through both layers, with poles 0.88, -0.55, 0.70 and 0.30. Each layer runs once with `forward` and once `step` by `step`, and the program checks that the two agree byte for byte, then compares the int8 outputs with float layers.

```bash
cargo run --release --features std --example state_space_int8 -- output   # also writes output/state_space_int8.csv
```

![Channel 0 of the time-invariant layer, float against int8, and the error per step]({{ site.baseurl }}/assets/plots/state_space_int8.png)

`step` and `forward` agree in both layers. The largest error against the float layers is 0.01289 for the time-invariant layer (0.8% of its output range) and 0.01090 for the selective one (0.7%). The state takes 16 bytes.

## How it is checked

- The example's three outputs (the report, the CSV of channel 0 and the golden dump of every output) are byte-identical to the C++ example's.
- A C++ program on tinymind (C++)'s layers and builders (`scripts/cpp/ssm_sweep.cpp`) runs 84 random layers, both forms with and without the skip, over 1 to 16 channels and 1 to 40 timesteps, with random zero points, output ranges and coefficients, and gates whose bias reaches past both ends of [0, 1]; then 40 random sets of real coefficients and scales through both builders. The Rust layers and builders give the same outputs, states and coefficients.
- Kani proves that one step of either layer never panics for any coefficients, zero points, input and state, and that the output stays in its range. The Cortex-M panic gate links both layers at 1 and 16 channels.

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/blob/master/examples/state_space_int8.rs)
