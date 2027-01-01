// tinymind (C++) v25.0's micro_speech audio front end, QMicroFrontend and
// its steps. tests/golden/microfrontend/stdout.txt is the output of
// scripts/cpp/microfrontend_sweep.cpp, which draws the same inputs and
// settings from the same generator, in the same order;
// scripts/compare-with-cpp.sh rebuilds it and checks the golden is current.
// See that program for what the cases cover.

mod common;

use std::fmt::Write as _;

use tinymind::int8::calibration::{SignalRfftTwiddles, build_signal_rfft_twiddles};
use tinymind::int8::microfrontend::{
    QMicroFrontend, QMicroFrontendConfig, QSignalFilterBank, QSignalInt8Output,
    QSignalNoiseReductionParams, QSignalRfft16, signal_energy, signal_fft_auto_scale,
    signal_filter_bank_log, signal_log32, signal_pcan, signal_pcan_gain, signal_pcan_shrink,
    signal_spectral_subtraction, signal_sqrt32, signal_sqrt64, signal_window,
};

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn draw(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
    fn wide32(&mut self) -> u32 {
        let hi = self.next() >> 16;
        let lo = self.next() >> 16;
        (hi << 16) | lo
    }
    fn wide64(&mut self) -> u64 {
        let hi = u64::from(self.wide32());
        (hi << 32) | u64::from(self.wide32())
    }
    fn wide_shifted(&mut self, max_shift: u32) -> u32 {
        let v = self.wide32();
        v >> self.draw(max_shift)
    }
    fn wide_shifted64(&mut self) -> u64 {
        let v = self.wide64();
        v >> self.draw(64)
    }
    fn sample(&mut self) -> i16 {
        let v = self.range(-32768, 32767);
        (v >> self.draw(16)) as i16
    }
}

/// FNV-1a over the little-endian bytes, as the C++ `Hash`.
struct Hash(u32);

impl Hash {
    fn new() -> Self {
        Self(2_166_136_261)
    }
    fn byte(&mut self, b: u8) {
        self.0 = (self.0 ^ u32::from(b)).wrapping_mul(16_777_619);
    }
    fn u16(&mut self, v: u16) {
        self.byte(v as u8);
        self.byte((v >> 8) as u8);
    }
    fn u32(&mut self, v: u32) {
        self.u16(v as u16);
        self.u16((v >> 16) as u16);
    }
    fn u64(&mut self, v: u64) {
        self.u32(v as u32);
        self.u32((v >> 32) as u32);
    }
}

fn sweep_window(rng: &mut Rng, out: &mut String) {
    for _ in 0..8 {
        let n = 1 + rng.draw(600) as usize;
        let shift = rng.draw(21);
        let mut x = vec![0i16; n];
        let mut w = vec![0i16; n];
        let mut y = vec![0x55i16; n];
        for i in 0..n {
            x[i] = rng.sample();
            w[i] = rng.range(-32768, 32767) as i16;
        }
        signal_window(&x, &w, shift, &mut y);
        let mut h = Hash::new();
        y.iter().for_each(|&v| h.u16(v as u16));
        writeln!(
            out,
            "window n={n} shift={shift} hash=0x{:08X} first={}",
            h.0, y[0]
        )
        .unwrap();
    }
}

fn sweep_auto_scale(rng: &mut Rng, out: &mut String) {
    for k in 0..24 {
        let n = 1 + rng.draw(64) as usize;
        let mut x = vec![0i16; n];
        let mut y = vec![0x55i16; n];
        for (i, v) in x.iter_mut().enumerate() {
            *v = match k {
                0 => 0,
                1 => i16::from(i == 0),
                2 => -i16::from(i == 0),
                3 => 32767,
                4 => -32768,
                5 if i == 0 => -32768,
                5 => rng.range(-100, 100) as i16,
                6 if i + 1 == n => -32768,
                6 => rng.range(-100, 100) as i16,
                _ => rng.sample(),
            };
        }
        let shift = signal_fft_auto_scale(&x, &mut y);
        let mut h = Hash::new();
        y.iter().for_each(|&v| h.u16(v as u16));
        writeln!(
            out,
            "autoscale case={k} n={n} shift={shift} hash=0x{:08X}",
            h.0
        )
        .unwrap();
    }
}

fn sweep_fft<const N: usize, const HALF: usize, const QUARTER: usize, const BINS: usize>(
    rng: &mut Rng,
    out: &mut String,
) {
    let SignalRfftTwiddles {
        twiddles: built,
        super_twiddles: built_super,
    } = build_signal_rfft_twiddles::<HALF, QUARTER>();
    let mut tw = Hash::new();
    for &[re, im] in built.iter().chain(&built_super) {
        tw.u16(re as u16);
        tw.u16(im as u16);
    }
    writeln!(out, "fft n={N} twiddles=0x{:08X}", tw.0).unwrap();
    let mut random_tw = [[0i16; 2]; HALF];
    let mut random_super = [[0i16; 2]; QUARTER];
    let mut input = [0i16; N];
    let mut output = [[0x55i16; 2]; BINS];
    let mut scratch = [[0i16; 2]; HALF];
    for trial in 0..10 {
        let random = trial >= 8;
        if random {
            for v in random_tw.as_flattened_mut() {
                *v = rng.range(-32768, 32767) as i16;
            }
            for v in random_super.as_flattened_mut() {
                *v = rng.range(-32768, 32767) as i16;
            }
        }
        for (i, v) in input.iter_mut().enumerate() {
            *v = match trial {
                0 => {
                    if i == 0 {
                        16384
                    } else {
                        0
                    }
                }
                1 => 32767,
                2 => -32768,
                3 => {
                    if i & 1 != 0 {
                        -32768
                    } else {
                        32767
                    }
                }
                _ => rng.sample(),
            };
        }
        let fft = QSignalRfft16::<N, HALF> {
            twiddles: if random { &random_tw } else { &built },
            super_twiddles: if random { &random_super } else { &built_super },
        };
        fft.apply(&input, &mut output, &mut scratch);
        let mut h = Hash::new();
        for &[re, im] in &output {
            h.u16(re as u16);
            h.u16(im as u16);
        }
        writeln!(
            out,
            "fft n={N} trial={trial} hash=0x{:08X} dc={} nyquist={}",
            h.0, output[0][0], output[HALF][0]
        )
        .unwrap();
    }
}

fn sweep_energy_and_filter_bank(rng: &mut Rng, out: &mut String) {
    for k in 0..8 {
        let bins = 2 + rng.draw(300) as usize;
        let mut spectrum = vec![[0i16; 2]; bins];
        for v in spectrum.as_flattened_mut() {
            *v = if k == 0 {
                -32768
            } else {
                rng.range(-32768, 32767) as i16
            };
        }
        let start = rng.draw(bins as u32) as usize;
        let end = start + rng.draw((bins - start + 1) as u32) as usize;
        let mut energy = vec![7u32; bins];
        signal_energy(&spectrum, start, end, &mut energy);
        let mut h = Hash::new();
        energy.iter().for_each(|&v| h.u32(v));
        writeln!(
            out,
            "energy bins={bins} range={start}..{end} hash=0x{:08X}",
            h.0
        )
        .unwrap();
    }
    for k in 0..10 {
        let channels = 1 + rng.draw(48) as usize;
        let bins = 8 + rng.draw(400) as usize;
        let negative = k % 2 == 1;
        let (mut freq, mut wstart, mut widths) = (vec![], vec![], vec![]);
        let (mut weights, mut unweights) = (vec![], vec![]);
        for _ in 0..=channels {
            let f = rng.draw(bins as u32) as usize;
            let room = bins - f;
            let width = rng.draw(if room < 24 { room as u32 + 1 } else { 25 });
            freq.push(f as i16);
            wstart.push(weights.len() as i16);
            widths.push(width as i16);
            for _ in 0..width {
                let pick = |rng: &mut Rng| {
                    if negative {
                        rng.range(-32768, 32767) as i16
                    } else {
                        rng.range(0, 4096) as i16
                    }
                };
                weights.push(pick(rng));
                unweights.push(pick(rng));
            }
        }
        let energy: Vec<u32> = (0..bins)
            .map(|_| if k == 0 { u32::MAX } else { rng.wide32() })
            .collect();
        let bank = QSignalFilterBank {
            num_channels: channels,
            weights: &weights,
            unweights: &unweights,
            frequency_starts: &freq,
            weight_starts: &wstart,
            widths: &widths,
        };
        let mut result = vec![0u64; channels];
        bank.apply(&energy, &mut result);
        let mut h = Hash::new();
        result.iter().for_each(|&v| h.u64(v));
        writeln!(
            out,
            "filterbank channels={channels} bins={bins} weights={} hash=0x{:08X} first={}",
            weights.len(),
            h.0,
            result[0]
        )
        .unwrap();
    }
}

fn sweep_sqrt(rng: &mut Rng, out: &mut String) {
    let mut h32 = Hash::new();
    let mut count32 = 0u32;
    let edges32 = [
        0u32,
        1,
        2,
        3,
        4,
        5,
        0xFFFF_FFFF,
        0xFFFE_0001,
        0xFFFE_0000,
        0xFFFF_0000,
        0xFFFF_8000,
        0x7FFF_FFFF,
        0x8000_0000,
        0x3FFF_FFFF,
        0x4000_0000,
    ];
    for x in edges32 {
        let r = signal_sqrt32(x);
        writeln!(out, "sqrt32 {x} = {r}").unwrap();
        h32.u16(r);
        count32 += 1;
    }
    let mut r = 1u32;
    while r < 66000 {
        let sq = r.wrapping_mul(r);
        for d in [u32::MAX, 0, 1] {
            h32.u16(signal_sqrt32(sq.wrapping_add(d)));
            h32.u16(signal_sqrt32(sq.wrapping_add(r).wrapping_add(d)));
            count32 += 2;
        }
        r += 1 + rng.draw(64);
    }
    for _ in 0..20000 {
        h32.u16(signal_sqrt32(rng.wide_shifted(32)));
        count32 += 1;
    }
    writeln!(out, "sqrt32 values={count32} hash=0x{:08X}", h32.0).unwrap();

    let mut h64 = Hash::new();
    let mut count64 = 0u32;
    let edges64 = [
        0u64,
        1,
        0xFFFF_FFFF,
        0x1_0000_0000,
        0x1_0000_0001,
        u64::MAX,
        0xFFFF_FFFE_0000_0001,
        0xFFFF_FFFE_0000_0000,
        0xFFFF_FFFF_0000_0000,
        0x8000_0000_0000_0000,
        0x7FFF_FFFF_FFFF_FFFF,
    ];
    for x in edges64 {
        let r = signal_sqrt64(x);
        writeln!(out, "sqrt64 {x} = {r}").unwrap();
        h64.u32(r);
        count64 += 1;
    }
    for _ in 0..20000 {
        h64.u32(signal_sqrt64(rng.wide_shifted64()));
        count64 += 1;
    }
    writeln!(out, "sqrt64 values={count64} hash=0x{:08X}", h64.0).unwrap();
}

fn sweep_spectral_subtraction(rng: &mut Rng, out: &mut String) {
    for k in 0..8 {
        let spectral_subtraction_bits = 10 + rng.draw(7);
        let one = 1u32 << spectral_subtraction_bits;
        let smoothing = rng.draw(one + 1);
        let alternate_smoothing = rng.draw(one + 1);
        let min_signal_remaining = rng.draw(one + 1);
        let smoothing_bits = rng.draw(13);
        let p = QSignalNoiseReductionParams {
            smoothing,
            one_minus_smoothing: one - smoothing,
            alternate_smoothing,
            alternate_one_minus_smoothing: one - alternate_smoothing,
            min_signal_remaining,
            smoothing_bits,
            spectral_subtraction_bits,
            clamping: k % 2 == 1,
        };
        let channels = 1 + rng.draw(40) as usize;
        let mut noise = vec![0u32; channels];
        let mut input = vec![0u32; channels];
        let mut output = vec![0u32; channels];
        let mut h = Hash::new();
        for frame in 0..30 {
            for v in input.iter_mut() {
                *v = if frame % 10 == 9 {
                    0
                } else {
                    let w = rng.wide32();
                    w >> (smoothing_bits + rng.draw(20))
                };
            }
            signal_spectral_subtraction(&p, &input, &mut output, &mut noise);
            for c in 0..channels {
                h.u32(output[c]);
                h.u32(noise[c]);
            }
        }
        writeln!(
            out,
            "subtraction channels={channels} bits={smoothing_bits}/{spectral_subtraction_bits} clamping={} hash=0x{:08X} noise0={}",
            u8::from(p.clamping),
            h.0,
            noise[0]
        )
        .unwrap();
    }
}

fn sweep_pcan_and_log(rng: &mut Rng, out: &mut String) {
    for k in 0..4 {
        let mut table = [0i16; 125];
        for v in table.iter_mut() {
            *v = if k == 0 {
                rng.range(0, 32767)
            } else {
                rng.range(-32768, 32767)
            } as i16;
        }
        let mut h = Hash::new();
        let mut count = 0u32;
        for x in 0..70u32 {
            h.u16(signal_pcan_gain(x, &table) as u16);
            count += 1;
        }
        for b in 2..32 {
            let p = 1u32 << b;
            for x in [p - 1, p, p + 1, p + (p >> 1)] {
                h.u16(signal_pcan_gain(x, &table) as u16);
                count += 1;
            }
        }
        h.u16(signal_pcan_gain(u32::MAX, &table) as u16);
        count += 1;
        for _ in 0..5000 {
            h.u16(signal_pcan_gain(rng.wide_shifted(32), &table) as u16);
            count += 1;
        }
        let channels = 1 + rng.draw(40) as usize;
        let snr_shift = rng.draw(13);
        let mut noise = vec![0u32; channels];
        let mut ch = vec![0u32; channels];
        for c in 0..channels {
            noise[c] = rng.wide_shifted(32);
            ch[c] = rng.wide_shifted(32);
        }
        signal_pcan(&table, snr_shift, &noise, &mut ch);
        ch.iter().for_each(|&v| h.u32(v));
        writeln!(
            out,
            "pcan table={k} gains={count} snr_shift={snr_shift} hash=0x{:08X}",
            h.0
        )
        .unwrap();
    }
    let mut shrink = Hash::new();
    for x in 0..9000u32 {
        shrink.u32(signal_pcan_shrink(x));
    }
    for _ in 0..5000 {
        shrink.u32(signal_pcan_shrink(rng.wide_shifted(32)));
    }
    writeln!(out, "pcan shrink hash=0x{:08X}", shrink.0).unwrap();

    for k in 0..4 {
        let scale = match k {
            0 => 64,
            1 => 1,
            _ => rng.wide_shifted(32),
        };
        let mut h = Hash::new();
        for x in 1..3000u32 {
            h.u32(signal_log32(x, scale));
        }
        for b in 1..32 {
            let p = 1u32 << b;
            h.u32(signal_log32(p - 1, scale));
            h.u32(signal_log32(p, scale));
            h.u32(signal_log32(p + 1, scale));
        }
        h.u32(signal_log32(u32::MAX, scale));
        for _ in 0..5000 {
            let x = rng.wide_shifted(32);
            h.u32(signal_log32(x.max(1), scale));
        }
        let channels = 1 + rng.draw(40) as usize;
        let correction = rng.draw(6);
        let input: Vec<u32> = (0..channels)
            .map(|c| {
                if c < 2 {
                    c as u32
                } else {
                    rng.wide_shifted(32)
                }
            })
            .collect();
        let mut result = vec![0i16; channels];
        signal_filter_bank_log(&input, scale, correction, &mut result);
        result.iter().for_each(|&v| h.u16(v as u16));
        writeln!(
            out,
            "log scale={scale} correction={correction} hash=0x{:08X} ln2={}",
            h.0,
            signal_log32(2, scale)
        )
        .unwrap();
    }
}

fn sweep_int8_output(rng: &mut Rng, out: &mut String) {
    for k in 0..6 {
        let o = if k == 0 {
            MICRO_SPEECH_OUTPUT
        } else {
            let mul = rng.range(-300, 300);
            let add = rng.range(-1000, 1000);
            let div = rng.range(1, 2000) * if k == 5 { -1 } else { 1 };
            let offset = rng.range(-128, 127);
            let low = rng.range(-128, 0);
            let high = rng.range(0, 127);
            QSignalInt8Output {
                mul,
                add,
                div,
                offset,
                low,
                high,
            }
        };
        let mut h = Hash::new();
        for v in -32768..=32767i32 {
            h.byte(o.apply(v as i16) as u8);
        }
        writeln!(
            out,
            "int8 mul={} add={} div={} offset={} range={}..{} hash=0x{:08X}",
            o.mul, o.add, o.div, o.offset, o.low, o.high, h.0
        )
        .unwrap();
    }
}

const MICRO_SPEECH_OUTPUT: QSignalInt8Output = QSignalInt8Output {
    mul: 256,
    add: 333,
    div: 666,
    offset: -128,
    low: -128,
    high: 127,
};

/// The distinct feature values the front-end runs produced: a stream
/// stuck at one value would hash the same on both sides.
#[derive(Default)]
struct Spread {
    features: std::collections::BTreeSet<i8>,
    log_features: std::collections::BTreeSet<i16>,
}

#[allow(clippy::too_many_arguments)]
fn sweep_frontend<
    const WINDOW: usize,
    const FFT: usize,
    const HALF: usize,
    const QUARTER: usize,
    const BINS: usize,
    const CHANNELS: usize,
>(
    rng: &mut Rng,
    out: &mut String,
    name: &str,
    clamping: bool,
    wide_bank: bool,
    spread: &mut Spread,
) {
    let shift = 10 + rng.draw(5);
    let window: Vec<i16> = (0..WINDOW)
        .map(|_| rng.range(0, (1 << shift) + (1 << (shift - 2))) as i16)
        .collect();
    let SignalRfftTwiddles {
        twiddles,
        super_twiddles,
    } = build_signal_rfft_twiddles::<HALF, QUARTER>();
    let start = 1 + rng.draw(4) as usize;
    let end = BINS - rng.draw(4) as usize;
    let (mut freq, mut wstart, mut widths) = (vec![], vec![], vec![]);
    let (mut weights, mut unweights) = (vec![], vec![]);
    let (bank_start, bank_end) = if wide_bank { (0, BINS) } else { (start, end) };
    for c in 0..=CHANNELS {
        let f0 = bank_start + (bank_end - bank_start) * c / (CHANNELS + 1);
        let f1 = bank_start + (bank_end - bank_start) * (c + 1) / (CHANNELS + 1);
        freq.push(f0 as i16);
        wstart.push(weights.len() as i16);
        widths.push((f1 - f0) as i16);
        for _ in f0..f1 {
            let w = rng.range(0, 4096) as i16;
            weights.push(w);
            unweights.push(4096 - w);
        }
    }
    let pcan: Vec<i16> = (0..125).map(|_| rng.range(0, 32767) as i16).collect();
    let config = QMicroFrontendConfig {
        window: &window,
        window_shift: shift,
        twiddles: &twiddles,
        super_twiddles: &super_twiddles,
        energy_start: start,
        energy_end: end,
        filter_bank: QSignalFilterBank {
            num_channels: CHANNELS,
            weights: &weights,
            unweights: &unweights,
            frequency_starts: &freq,
            weight_starts: &wstart,
            widths: &widths,
        },
        noise_reduction: QSignalNoiseReductionParams {
            smoothing: 409,
            one_minus_smoothing: 15975,
            alternate_smoothing: 983,
            alternate_one_minus_smoothing: 15401,
            min_signal_remaining: 819,
            smoothing_bits: 10,
            spectral_subtraction_bits: 14,
            clamping,
        },
        pcan_gain_table: &pcan,
        pcan_snr_shift: 6,
        log_correction_bits: 3,
        log_output_scale: 64,
        output: MICRO_SPEECH_OUTPUT,
    };
    let mut fe = Box::new(QMicroFrontend::<WINDOW, FFT, HALF, BINS, CHANNELS>::new(
        &config,
    ));
    let mut frame = [0i16; WINDOW];
    let mut features = [0i8; CHANNELS];
    let mut log_features = [0i16; CHANNELS];
    let mut h = Hash::new();
    for f in 0..60 {
        if f == 40 {
            fe.reset();
        }
        let level = rng.draw(16);
        for v in frame.iter_mut() {
            *v = match f % 20 {
                7 => -32768,
                8 => 0,
                _ => (rng.range(-32768, 32767) >> level) as i16,
            };
        }
        if f % 2 == 0 {
            fe.process(&frame, &mut features);
            features.iter().for_each(|&v| h.byte(v as u8));
            spread.features.extend(features);
        } else {
            fe.process_log(&frame, &mut log_features);
            log_features.iter().for_each(|&v| h.u16(v as u16));
            spread.log_features.extend(log_features);
        }
        fe.noise().iter().for_each(|&v| h.u32(v));
        if f % 10 == 9 {
            writeln!(out, "frontend {name} frame={f} hash=0x{:08X}", h.0).unwrap();
        }
    }
}

#[test]
fn microfrontend_matches_cpp_golden() {
    let mut rng = Rng(0x5EED_0029);
    let mut out = String::new();
    sweep_window(&mut rng, &mut out);
    sweep_auto_scale(&mut rng, &mut out);
    sweep_fft::<4, 2, 1, 3>(&mut rng, &mut out);
    sweep_fft::<8, 4, 2, 5>(&mut rng, &mut out);
    sweep_fft::<16, 8, 4, 9>(&mut rng, &mut out);
    sweep_fft::<32, 16, 8, 17>(&mut rng, &mut out);
    sweep_fft::<64, 32, 16, 33>(&mut rng, &mut out);
    sweep_fft::<128, 64, 32, 65>(&mut rng, &mut out);
    sweep_fft::<256, 128, 64, 129>(&mut rng, &mut out);
    sweep_fft::<512, 256, 128, 257>(&mut rng, &mut out);
    sweep_fft::<1024, 512, 256, 513>(&mut rng, &mut out);
    sweep_energy_and_filter_bank(&mut rng, &mut out);
    sweep_sqrt(&mut rng, &mut out);
    sweep_spectral_subtraction(&mut rng, &mut out);
    sweep_pcan_and_log(&mut rng, &mut out);
    sweep_int8_output(&mut rng, &mut out);
    let mut spread = Spread::default();
    sweep_frontend::<480, 512, 256, 128, 257, 40>(
        &mut rng,
        &mut out,
        "480/512/40",
        false,
        false,
        &mut spread,
    );
    sweep_frontend::<200, 256, 128, 64, 129, 16>(
        &mut rng,
        &mut out,
        "200/256/16",
        true,
        false,
        &mut spread,
    );
    sweep_frontend::<64, 64, 32, 16, 33, 8>(
        &mut rng,
        &mut out,
        "64/64/8",
        false,
        true,
        &mut spread,
    );
    sweep_frontend::<1000, 1024, 512, 256, 513, 32>(
        &mut rng,
        &mut out,
        "1000/1024/32",
        true,
        false,
        &mut spread,
    );
    let golden = std::fs::read("tests/golden/microfrontend/stdout.txt").unwrap();
    common::assert_same("microfrontend stdout.txt", out.as_bytes(), &golden);
    // The front-end streams reach many values, so their hashes say
    // something.
    assert!(
        spread.features.len() > 50,
        "{} int8 features",
        spread.features.len()
    );
    assert!(
        spread.log_features.len() > 200,
        "{} log features",
        spread.log_features.len()
    );
}
