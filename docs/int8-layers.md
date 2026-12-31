---
title: Build with the int8 layers
layout: default
nav_order: 40
has_children: true
has_toc: false
---

# Build with the int8 layers

These examples put int8 layers together by hand and compare the result with the same computation in floating point.

| Example | What it does | Needs |
|---|---|---|
| [`kws_cortex_m_int8`]({{ site.baseurl }}/int8#example-a-keyword-spotting-shaped-cnn) | A convolutional network shaped like a keyword spotter, reported layer by layer | `std` |
| [`gbdt_tabular_int8`]({{ site.baseurl }}/trees) | Gradient-boosted trees on int8 features | `std` |
| [`state_space_int8`]({{ site.baseurl }}/state-space) | State-space (S4-style) layers as a streaming filter | `std` |
| [`mixed_precision_mlp_int8_qformat`]({{ site.baseurl }}/mixed-precision) | Int8 layers around a Q8.8 layer | `std` |
| [`transformer_encoder_int8`]({{ site.baseurl }}/transformers) | One transformer encoder block | `std` |
| [`transformer_encoder_stack_int8`]({{ site.baseurl }}/transformers) | An embedding, positions and two encoder blocks | `std` |
| [`transformer_encoder_stack_softmax_int8`]({{ site.baseurl }}/transformers) | The same with softmax attention | `std` |
| [`seq2seq_int8`]({{ site.baseurl }}/transformers) | An encoder-decoder transformer | `std` |
| [`seq2seq_softmax_int8`]({{ site.baseurl }}/transformers) | The same with softmax attention in the decoder | `std` |
| [`tiny_generate_int8`]({{ site.baseurl }}/transformers) | A tiny language model that generates one token per step | `std` |

In the last column, `std` means that the example needs `--features std`, and 1.88 that it needs Rust 1.88 or later.

## Run them

From a clone of the [repository](https://github.com/danmcleran/tinymind-rs), because some of the data files are not in the published crate. Most examples write CSV files into the directory you name:

```bash
cargo run --release --features std --example kws_cortex_m_int8   # keyword-spotting shaped int8 CNN
cargo run --release --features std --example gbdt_tabular_int8 -- output   # int8 gradient-boosted trees
cargo run --release --features std --example state_space_int8 -- output    # int8 state-space (S4-style) layers as a streaming filter
cargo run --release --features std --example mixed_precision_mlp_int8_qformat -- output   # int8 layers around a Q8.8 layer, through the integer bridges
cargo run --release --features std --example transformer_encoder_int8 -- output   # an int8 transformer encoder block
cargo run --release --features std --example transformer_encoder_stack_int8 -- output   # embedding, positions and two encoder blocks
cargo run --release --features std --example transformer_encoder_stack_softmax_int8 -- output   # the same stack with softmax attention
cargo run --release --features std --example seq2seq_int8 -- output   # an int8 encoder-decoder transformer
cargo run --release --features std --example seq2seq_softmax_int8 -- output   # the same with softmax decoder attention
cargo run --release --features std --example tiny_generate_int8 -- output   # a nano language model generating one token per step
```
