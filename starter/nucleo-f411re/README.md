# Starter firmware for the NUCLEO-F411RE

A complete project that runs a neural network on a microcontroller. It is a
small int8 convolutional network that reads 8x8 images of handwritten digits,
imported from a TensorFlow Lite file, and it needs nothing but the board and a
USB cable. Copy this directory anywhere and build on it: it uses the published
`tinymind` crate and refers to nothing outside itself.

## Run it

You need Rust 1.88 or later, the target for the board's Cortex-M4F, and
[OpenOCD](https://openocd.org) (`apt install openocd` on Debian and Ubuntu). Take the
project from the release whose number `Cargo.toml` gives for `tinymind`:

```bash
git clone --branch v0.9.0 https://github.com/danmcleran/tinymind-rs
cd tinymind-rs/starter/nucleo-f411re
rustup target add thumbv7em-none-eabihf
cargo run --release
```

`cargo run` builds the firmware, flashes it and starts it. The board then
classifies ten digits every two seconds, blinks its green LED, and prints over
its USB serial port, at 115200 baud (on Linux, for example
`screen /dev/ttyACM0 115200`):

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

The digits are the first of each class in the test set, not picked for their
results. The network misreads two of them, the 2 and the 5, and so does the
float model it was converted from; over the 1,797 test digits it is right on
96.1%. The last line checks the arithmetic: every output equals what TensorFlow
Lite Micro computes from the same file.

The firmware takes about 30 KB of flash, and the network's activations 1,536
bytes of RAM.

If several ST-LINK boards are plugged in, name this one's:
`STLINK=<serial number> cargo run --release`.

## Run your own network

1. Convert it with one of the importers in
   [tinymind-rs](https://github.com/danmcleran/tinymind-rs), from that clone:
   what an importer writes fits the crate of the same version. They need Python 3.10 or later with numpy, and the ONNX one
   also the `onnx` package. For an int8 TensorFlow Lite file:

   ```bash
   python3 tools/import_tflite/tinymind_import_tflite.py model.tflite path/to/starter/src/model.rs my_model
   ```

   For an int8 ONNX file, from Python, with `tools/import_onnx` on its path:

   ```python
   from tinymind_import_onnx import import_onnx_model
   import_onnx_model("model_int8.onnx", "path/to/starter/src/model.rs", "my_model", arena=True)
   ```

   `tools/import_pytorch` converts PyTorch models (its README shows how). The
   `forward` it writes takes the input alone, so drop the arena from `main.rs`.
2. In `src/main.rs`, fill `model::Input` from your data. It is int8: a real
   value `x` becomes `x / INPUT_SCALE + INPUT_ZERO_POINT`, rounded, with both
   constants in `model.rs`. A PyTorch model that starts with a dense layer has no
   `Input` type: its input is a `[i8; model::NUM_INPUTS]`.
   A network trained with the `tinymind` crate itself needs no importer:
   [From a trained network to int8](https://danmcleran.github.io/tinymind-rs/float-to-int8)
   shows the steps, and `cargo run --release --example float_to_int8` runs the result
   on the board.
3. Replace `samples.rs`, or read a sensor through
   [`stm32f4xx-hal`](https://docs.rs/stm32f4xx-hal), which already sets up the
   clock and the serial port here.

## Use another board

Change `memory.x` (flash and RAM sizes), the target and `target-cpu` in
`.cargo/config.toml`, the hardware abstraction crate in `Cargo.toml` and its
calls at the top of `main`, `MHZ` to the new core clock, and the OpenOCD target
in `flash.sh`. A Cortex-M0 or M0+ has no cycle counter, so remove the `DWT`
lines there. The network itself does not change.

## Files

| File | What it is |
|---|---|
| `src/main.rs` | Sets up the board, runs the network, prints the results |
| `src/model.rs` | The network, written by the TensorFlow Lite importer |
| `src/samples.rs` | Ten test digits and TensorFlow Lite Micro's outputs for them |
| `examples/float_to_int8/` | A second program and network: one trained with the `tinymind` crate |
| `memory.x`, `build.rs` | The chip's memory, for the linker |
| `flash.sh` | Flashes the board; `cargo run` calls it |

The code is under the [MIT license](https://github.com/danmcleran/tinymind-rs/blob/master/LICENSE).
The digits are from the UCI
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
dataset by E. Alpaydin and C. Kaynak (1998), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
