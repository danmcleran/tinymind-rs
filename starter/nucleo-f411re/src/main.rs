//! Classify ten handwritten digits with an int8 convolutional network and
//! print the results over the board's USB serial port, every two seconds.
//!
//! `model.rs` was written by tinymind-rs's TensorFlow Lite importer from a
//! `.tflite` file. To run your own network, replace it and `samples.rs`; see
//! README.md.
#![no_std]
#![no_main]

use core::fmt::Write;

use cortex_m::peripheral::DWT;
use cortex_m_rt::entry;
use panic_halt as _;
use stm32f4xx_hal::{pac, prelude::*, rcc::Config};

mod model;
mod samples;

/// The core clock, in MHz.
const MHZ: u32 = 100;

/// An 8x8 image on the network's input grid.
fn input(pixels: &[u8; 64]) -> model::Input {
    core::array::from_fn(|row| {
        core::array::from_fn(|col| {
            let pixel = usize::from(pixels[row * 8 + col]);
            [samples::PIXEL_TO_INPUT.get(pixel).copied().unwrap_or(127)]
        })
    })
}

/// The index and value of the largest output.
fn largest(outputs: &[i8]) -> (usize, i8) {
    let mut best = (0, i8::MIN);
    for (i, &v) in outputs.iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best
}

#[entry]
fn main() -> ! {
    let device = pac::Peripherals::take().unwrap();
    let mut core = cortex_m::Peripherals::take().unwrap();

    // The internal oscillator through the PLL, so no crystal is needed.
    let mut rcc = device.RCC.freeze(Config::hsi().sysclk(MHZ.MHz()));
    let gpioa = device.GPIOA.split(&mut rcc);
    let mut led = gpioa.pa5.into_push_pull_output();
    // USART2 is wired to the ST-LINK, which is a serial port over USB.
    let mut serial = device
        .USART2
        .tx(gpioa.pa2, 115_200.bps(), &mut rcc)
        .unwrap();
    let mut delay = core.SYST.delay(&rcc.clocks);
    // Count cycles, to time the network.
    core.DCB.enable_trace();
    core.DWT.enable_cycle_counter();

    // All the memory the network's activations need. Its weights stay in flash.
    let mut arena: model::Arena = [0; model::ARENA_BYTES];

    loop {
        led.toggle();
        writeln!(serial, "digit  predicted  confidence  time\r").ok();
        let mut exact = 0;
        for sample in &samples::SAMPLES {
            let image = input(&sample.pixels);
            let start = DWT::cycle_count();
            let outputs = model::forward(&image, &mut arena);
            let cycles = DWT::cycle_count().wrapping_sub(start);

            let (class, value) = largest(&outputs);
            // The outputs are probabilities: value 1/256, zero point -128.
            let percent = (i32::from(value) - i32::from(model::OUTPUT_ZERO_POINT)) * 100 / 256;
            writeln!(
                serial,
                "{:>5}  {class:>9}  {percent:>9}%  {} us\r",
                sample.label,
                cycles / MHZ,
            )
            .ok();
            exact += usize::from(outputs == sample.expected);
        }
        writeln!(
            serial,
            "{exact} of {} outputs equal TensorFlow Lite Micro's\r\n\r",
            samples::SAMPLES.len()
        )
        .ok();
        delay.delay_ms(2000);
    }
}
