//! The network of tinymind-rs's `float_to_int8` example on the board: ten handwritten
//! digits, every two seconds, over the USB serial port.
//!
//! `cargo run --release --example float_to_int8` builds, flashes and starts it.
//! `model.rs` was written by that example. To run your own, replace it; see
//! <https://danmcleran.github.io/tinymind-rs/float-to-int8>.
#![no_std]
#![no_main]

use core::fmt::Write;

use cortex_m::peripheral::DWT;
use cortex_m_rt::entry;
use panic_halt as _;
use stm32f4xx_hal::{pac, prelude::*, rcc::Config};

mod model;
#[allow(dead_code)] // the outputs of the other network
#[path = "../../src/samples.rs"]
mod samples;

/// The core clock, in MHz.
const MHZ: u32 = 100;

/// An 8x8 image, with pixels from 0 to 16, on the network's input grid.
fn input(pixels: &[u8; 64]) -> model::Input {
    pixels.map(|pixel| {
        let brightness = f32::from(pixel) / 16.0;
        let x = brightness / model::INPUT_SCALE + f32::from(model::INPUT_ZERO_POINT);
        // Rounded to nearest; `as` cuts the fraction off and stays within i8.
        (x + if x < 0.0 { -0.5 } else { 0.5 }) as i8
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

    loop {
        led.toggle();
        writeln!(serial, "digit  predicted  output  time\r").ok();
        let mut correct = 0;
        for sample in &samples::SAMPLES {
            let image = input(&sample.pixels);
            let start = DWT::cycle_count();
            let outputs = model::forward(&image);
            let cycles = DWT::cycle_count().wrapping_sub(start);

            let (class, value) = largest(&outputs);
            // The network was trained to give 100% for the digit, 0% for the others.
            let steps = i16::from(value) - i16::from(model::OUTPUT_ZERO_POINT);
            let percent = (f32::from(steps) * model::OUTPUT_SCALE * 100.0) as i32;
            writeln!(
                serial,
                "{:>5}  {class:>9}  {percent:>5}%  {} us\r",
                sample.label,
                cycles / MHZ,
            )
            .ok();
            correct += usize::from(class == usize::from(sample.label));
        }
        writeln!(
            serial,
            "{correct} of {} read correctly\r\n\r",
            samples::SAMPLES.len()
        )
        .ok();
        delay.delay_ms(2000);
    }
}
