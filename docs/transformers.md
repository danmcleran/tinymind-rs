---
title: Transformers (int8)
layout: default
parent: Build with the int8 layers
nav_order: 40.03
---

# Int8 transformers

Six examples port tinymind (C++)'s int8 transformer examples: an encoder block, two stacks of encoder blocks, two encoder-decoder (seq2seq) models and a decoder-only model that generates text one token at a time. Every one builds the same model in float, calibrates each activation tensor on its outputs, runs the model in int8 and compares; every output is byte-identical to the C++ example's.

## The layers

- **Layer norm, embedding, positions.** `int8::QLayerNorm1D` normalizes each row in integers (an integer inverse square root, a Q1.14 `gamma`); `int8::QEmbedding` looks token ids up in an int8 table; a sinusoidal positional table (`calibration::sinusoidal_positional_table`) is added through a `QAdd`.
- **Linear attention.** `int8::QAttention1D` computes `Q (K^T V)` with ReLU-kernel queries and keys and no softmax, so its cost grows linearly with the sequence. Its causal form, `int8::QCausalAttention1D`, folds each token into a running `K^T V` state (`QLinearKvState`) with `step`: the state is the same size after a hundred tokens as after one, and its sums saturate, so a stream can run for any number of tokens.
- **Softmax attention.** `int8::QAttentionSoftmax1D` computes `softmax(Q K^T / sqrt(E)) V` through a 256-entry exp table; its causal form, `int8::QCausalAttentionSoftmax1D`, appends each token's key and value to a cache (`QSoftmaxKvCache`).
- **Cross-attention.** `int8::QCrossAttention1D` (linear) and `int8::QCrossAttentionSoftmax1D` attend a decoder row to an encoder memory whose keys and values are computed once by `prefill`.

The blocks wire them with `QAdd` residual connections and a two-layer `QDense` feed-forward network with a ReLU between.

## The examples

```bash
cargo run --release --features std --example transformer_encoder_int8 -- output                # one encoder block, linear attention
cargo run --release --features std --example transformer_encoder_stack_int8 -- output          # embedding, positions, two blocks
cargo run --release --features std --example transformer_encoder_stack_softmax_int8 -- output  # the same stack, softmax attention
cargo run --release --features std --example seq2seq_int8 -- output                            # encoder-decoder, linear attention
cargo run --release --features std --example seq2seq_softmax_int8 -- output                    # encoder-decoder, softmax decoder attention
cargo run --release --features std --example tiny_generate_int8 -- output                      # a nano language model, one token per step
```

Each writes a CSV of its first sample, float against int8 (`tiny_generate_int8`: every generated token of its four prompts); `--golden` before the directory prints tinymind (C++)'s golden dump of the int8 outputs instead of the report. Each exits with status 1 if its check fails.

| Example | Model | Worst error (of the output range) |
|---|---|---|
| `transformer_encoder_int8` | one block over 4 tokens of 8 features, feed-forward width 16 | 0.06175 (1.9%) |
| `transformer_encoder_stack_int8` | 16-token vocabulary, 8 positions, 2 blocks, linear attention | 0.03399 (1.1%) |
| `transformer_encoder_stack_softmax_int8` | the same, softmax attention | 0.02991 (1.0%) |
| `seq2seq_int8` | an encoder block, then a decoder block (causal self-attention, cross-attention), 6 source and 6 target tokens, linear attention | 0.02127 (0.7%) |
| `seq2seq_softmax_int8` | the same, softmax attention in the decoder | 0.03021 (0.9%) |

The seq2seq examples also decode the target one token at a time, the causal self-attention stepping from an empty state or cache, and check that it reproduces the full-sequence pass byte for byte (it does, in both).

![The seq2seq model's first target sequence, float against int8, and the error per element]({{ site.baseurl }}/assets/plots/seq2seq_int8.png)

The other parity plots: [encoder]({{ site.baseurl }}/assets/plots/transformer_encoder_int8.png), [stack]({{ site.baseurl }}/assets/plots/transformer_encoder_stack_int8.png), [softmax stack]({{ site.baseurl }}/assets/plots/transformer_encoder_stack_softmax_int8.png), [softmax seq2seq]({{ site.baseurl }}/assets/plots/seq2seq_softmax_int8.png).

## Generating tokens

`tiny_generate_int8` is a decoder-only model over an 8-token vocabulary (width 8, feed-forward width 16). Its weights make it count: the embeddings are one-hot, and the head reads token `c - 1` into logit `c`. From a two-token prompt it generates 12 tokens, feeding the arg-max back each time.

One step runs:

1. an embedding and a positional add;
2. a layer norm, `QCausalAttention1D::step` and a residual add;
3. a layer norm, the feed-forward network and a residual add;
4. the head.

The whole history lives in one 8 x 8 state. The int8 model picks the same token as the float model at all 48 steps of the four prompts.

![Each prompt's generated tokens, float against int8]({{ site.baseurl }}/assets/plots/tiny_generate_int8.png)

## How it is checked

- Each example's three outputs (the report, the CSV and the golden dump) are byte-identical to the C++ example's, in `scripts/compare-with-cpp.sh` and in `tests/transformer_examples_golden.rs`.
- The layers have their own sweeps against tinymind (C++): see [Equivalence with tinymind (C++)]({{ site.baseurl }}/equivalence).

[Source on GitHub](https://github.com/danmcleran/tinymind-rs/tree/master/examples)
