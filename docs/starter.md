---
title: Start on a board
layout: default
nav_order: 2
---

# Start on a board

[`starter/nucleo-f411re`](https://github.com/danmcleran/tinymind-rs/tree/master/starter/nucleo-f411re) is a complete firmware project for ST's NUCLEO-F411RE board (Cortex-M4F). It runs a small int8 convolutional network, imported from a TensorFlow Lite file, on ten handwritten digits and prints the results over the board's USB serial port. It needs only the board and a USB cable. Copy the directory and build on it: it depends on the published crates alone.

## Run it

With Rust 1.88 or later and [OpenOCD](https://openocd.org) installed:

```bash
git clone --branch v0.10.0 https://github.com/danmcleran/tinymind-rs
cd tinymind-rs/starter/nucleo-f411re
rustup target add thumbv7em-none-eabihf
cargo run --release
```

The board prints this every two seconds, at 115200 baud:

```text
digit  predicted  confidence  time
    0          0         99%  1980 us
    1          1         99%  1989 us
    2          8         84%  2000 us
    3          3         99%  1989 us
    4          4         99%  1973 us
    5          9         92%  1994 us
    6          6         99%  1989 us
    7          7         99%  1989 us
    8          8         99%  2002 us
    9          9         99%  1992 us
10 of 10 outputs equal TensorFlow Lite Micro's
```

The digits are the first of each class in the test set. The network misreads two of them, as the float model it was converted from does; over the 1,797 test digits it is right on 96.1%. Each output equals TensorFlow Lite Micro's for the same model. The firmware takes about 30 KB of flash, and the network's activations 1,536 bytes of RAM.

## Run your own network

The project's [README](https://github.com/danmcleran/tinymind-rs/blob/master/starter/nucleo-f411re/README.md) says how to replace the network with one of your own from TensorFlow Lite, ONNX or PyTorch, and what to change for another board. For a network trained with this crate, the project has a second program, `cargo run --release --example float_to_int8`, explained in [From a trained network to int8]({{ site.baseurl }}/float-to-int8). The model is the one of the [digits from TensorFlow Lite]({{ site.baseurl }}/tflite-digits) example.

## How it is checked

CI builds the project on every pull request with the crate as it is in the repository, and also with the published `tinymind` crate unless a breaking change lies between the two. It checks that its model and samples are the ones the importer and the test set give. The output above is from the board.
