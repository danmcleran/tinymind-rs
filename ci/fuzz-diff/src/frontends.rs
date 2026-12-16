//! The Rust half of `harness/fuzz_frontends.cpp`: the same input decoded the
//! same way, through `tinymind::int8::microfrontend` and the log-mel front
//! end. The input layout, the contract and the configuration table are
//! described in the C++ file's header; `CONFIGS` below lists the same
//! configurations in the same order.
//!
//! After the part both halves share (whose outputs go into the digest), the
//! Rust half decodes the same bytes again without the C++ contract (a layout
//! of its own, read in `Mode::Wide`): every table truncated to any length,
//! shifts of any size, filter-bank runs and mel bands anywhere, a channel
//! count above the front end's, -32768 twiddles, an int8 mapping with any
//! values (division by 0 and `i32::MIN / -1` included), `signal_log32(0)`.
//! The C++ is undefined there; the Rust must never panic.

use crate::fuzz_harness::Digest;
use crate::reader::{Mode, Reader};
use tinymind::int8::microfrontend::{
    QMicroFrontend, QMicroFrontendConfig, QSignalFilterBank, QSignalInt8Output,
    QSignalNoiseReductionParams, signal_log32, signal_pcan_gain, signal_pcan_shrink, signal_sqrt32,
    signal_sqrt64,
};
use tinymind::int8::{QLogMelSpectrogram, QMelWorkspace, QMfcc};

/// The PCAN gain table's length: 3 + 4 * 30 + 2 entries.
const PCAN_TABLE: usize = 125;

fn emit_u32(d: &mut Digest, v: u32) {
    d.bytes(&v.to_le_bytes());
}

fn emit_i16s(d: &mut Digest, v: &[i16]) {
    emit_u32(d, v.len() as u32);
    for &x in v {
        d.bytes(&x.to_le_bytes());
    }
}

fn emit_u32s(d: &mut Digest, v: &[u32]) {
    emit_u32(d, v.len() as u32);
    for &x in v {
        emit_u32(d, x);
    }
}

/// Twiddles: -32768 becomes -32767 inside the contract.
fn twiddles(r: &mut Reader, out: &mut [[i16; 2]], mode: Mode) {
    for t in out.iter_mut().flatten() {
        let v = r.i16();
        *t = if mode == Mode::Contract && v == i16::MIN {
            -32767
        } else {
            v
        };
    }
}

/// A shift read from one byte: inside the contract `b % limit`; wide, the
/// byte itself, and 0xFF and 0xFE stand for `u32::MAX` and 2^31.
fn shift(b: u8, limit: u8, mode: Mode) -> u32 {
    match (mode, b) {
        (Mode::Contract, _) => u32::from(b % limit),
        (Mode::Wide, 0xFF) => u32::MAX,
        (Mode::Wide, 0xFE) => 1 << 31,
        (Mode::Wide, _) => u32::from(b),
    }
}

/// A prefix of `table`, as long as one byte of the wide layout says (the
/// whole table inside the contract).
fn prefix<T>(table: &[T], length: u8, mode: Mode) -> &[T] {
    match mode {
        Mode::Contract => table,
        Mode::Wide => &table[..usize::from(length).min(table.len())],
    }
}

type Config = fn(&mut Reader, Mode, &mut Digest);

fn micro_frontend<
    const WINDOW: usize,
    const FFT: usize,
    const HALF: usize,
    const BINS: usize,
    const CHANNELS: usize,
>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    // The wide layout starts with the tables' lengths and a channel count.
    let mut lengths = [0xFFu8; 9];
    let mut num_channels = CHANNELS;
    if mode == Mode::Wide {
        for l in &mut lengths {
            *l = r.u8();
        }
        num_channels = usize::from(r.u8());
    }

    let mut window = [0i16; WINDOW];
    r.fill_i16(&mut window);
    let window_shift = shift(r.u8(), 32, mode);
    let mut tw = [[0i16; 2]; HALF];
    let mut super_tw = vec![[0i16; 2]; FFT / 4];
    twiddles(r, &mut tw, mode);
    twiddles(r, &mut super_tw, mode);
    let (mut energy_start, mut energy_end) = (usize::from(r.u16()), usize::from(r.u16()));
    if mode == Mode::Contract {
        energy_start %= BINS + 1;
        energy_end %= BINS + 1;
    }
    let mut frequency_starts = vec![0i16; CHANNELS + 1];
    let mut weight_starts = vec![0i16; CHANNELS + 1];
    let mut widths = vec![0i16; CHANNELS + 1];
    for k in 0..=CHANNELS {
        let start = r.u16();
        let weight_start = r.u16();
        let width = r.i16();
        if mode == Mode::Wide || width < 0 {
            frequency_starts[k] = start as i16;
            weight_starts[k] = weight_start as i16;
            widths[k] = width;
            continue;
        }
        let s = usize::from(start) % BINS;
        let w = width as usize % (BINS - s + 1);
        frequency_starts[k] = s as i16;
        widths[k] = w as i16;
        weight_starts[k] = (usize::from(weight_start) % (BINS - w + 1)) as i16;
    }
    let mut weights = [0i16; BINS];
    let mut unweights = [0i16; BINS];
    r.fill_i16(&mut weights);
    r.fill_i16(&mut unweights);
    let noise_reduction = QSignalNoiseReductionParams {
        smoothing: r.u32(),
        one_minus_smoothing: r.u32(),
        alternate_smoothing: r.u32(),
        alternate_one_minus_smoothing: r.u32(),
        min_signal_remaining: r.u32(),
        smoothing_bits: shift(r.u8(), 32, mode),
        spectral_subtraction_bits: shift(r.u8(), 64, mode),
        clamping: r.u8() & 1 != 0,
    };
    let mut gain_table = [0i16; PCAN_TABLE];
    r.fill_i16(&mut gain_table);
    let pcan_snr_shift = shift(r.u8(), 64, mode);
    let log_correction_bits = shift(r.u8(), 32, mode);
    let log_output_scale = r.u32();
    let output = match mode {
        Mode::Contract => {
            let mul = i32::from(r.i16());
            let div = i32::from(r.i16());
            QSignalInt8Output {
                mul,
                div: if div == 0 { 1 } else { div },
                add: (r.u32() as i32) >> 3,
                offset: (r.u32() as i32) >> 3,
                low: i32::from(r.i16()),
                high: i32::from(r.i16()),
            }
        }
        Mode::Wide => QSignalInt8Output {
            mul: r.u32() as i32,
            div: r.u32() as i32,
            add: r.u32() as i32,
            offset: r.u32() as i32,
            low: r.u32() as i32,
            high: r.u32() as i32,
        },
    };

    let config = QMicroFrontendConfig {
        window: prefix(&window, lengths[0], mode),
        window_shift,
        twiddles: prefix(&tw, lengths[1], mode),
        super_twiddles: prefix(&super_tw, lengths[2], mode),
        energy_start,
        energy_end,
        filter_bank: QSignalFilterBank {
            num_channels,
            weights: prefix(&weights, lengths[3], mode),
            unweights: prefix(&unweights, lengths[4], mode),
            frequency_starts: prefix(&frequency_starts, lengths[5], mode),
            weight_starts: prefix(&weight_starts, lengths[6], mode),
            widths: prefix(&widths, lengths[7], mode),
        },
        noise_reduction,
        pcan_gain_table: prefix(&gain_table, lengths[8], mode),
        pcan_snr_shift,
        log_correction_bits,
        log_output_scale,
        output,
    };

    // On the heap: the 512-point front end's buffers are large for a
    // fuzzer's stack.
    let mut frontend = Box::new(QMicroFrontend::<WINDOW, FFT, HALF, BINS, CHANNELS>::new(
        &config,
    ));
    let frames = r.u8() % 4 + 1;
    for _ in 0..frames {
        let flags = r.u8();
        let mut frame = [0i16; WINDOW];
        r.fill_i16(&mut frame);
        if flags & 1 != 0 {
            frontend.reset();
        }
        if flags & 2 != 0 {
            let mut features = [0i8; CHANNELS];
            frontend.process(&frame, &mut features);
            emit_u32(d, CHANNELS as u32);
            for &v in &features {
                d.bytes(&[v as u8]);
            }
        } else {
            let mut log_features = [0i16; CHANNELS];
            frontend.process_log(&frame, &mut log_features);
            emit_i16s(d, &log_features);
        }
        emit_u32s(d, frontend.noise());
    }
}

fn mel<
    const N: usize,
    const HALF: usize,
    const BINS: usize,
    const BANDS: usize,
    const FRAC: u32,
    const COEFFS: usize,
>(
    r: &mut Reader,
    mode: Mode,
    d: &mut Digest,
) {
    let mut window = [0i16; N];
    let mut cos = [0i16; HALF];
    let mut sin = [0i16; HALF];
    r.fill_i16(&mut window);
    r.fill_i16(&mut cos);
    r.fill_i16(&mut sin);
    let mut band_start = [0u16; BANDS];
    let mut band_length = [0u16; BANDS];
    let mut total = 0usize;
    for (start, length) in band_start.iter_mut().zip(&mut band_length) {
        *start = r.u16();
        *length = r.u16();
        if mode == Mode::Contract {
            *start %= BINS as u16;
            *length %= (BINS - usize::from(*start) + 1) as u16;
        }
        total += usize::from(*length);
    }
    let preemphasis = r.i16();
    let log_floor = r.i16();
    // Wide: as many weights as one more byte allows, whatever the bands add
    // up to.
    if mode == Mode::Wide {
        total = total.min(usize::from(r.u16()));
    }
    let weights: Vec<u16> = (0..total).map(|_| r.u16()).collect();
    let mut dct = [[0i16; BANDS]; COEFFS];
    for row in &mut dct {
        r.fill_i16(row);
    }
    let spectrogram = QLogMelSpectrogram::<N, HALF, BANDS, FRAC> {
        window: &window,
        twiddle_cos: &cos,
        twiddle_sin: &sin,
        band_start: &band_start,
        band_length: &band_length,
        weights: &weights,
        preemphasis,
        log_floor,
    };
    let mfcc = QMfcc { dct: &dct };

    let mut workspace = Box::new(QMelWorkspace::<N, BINS>::new());
    let frames = r.u8() % 4 + 1;
    for _ in 0..frames {
        let previous = r.i16();
        let mut frame = [0i16; N];
        r.fill_i16(&mut frame);
        let mut log_mel = [0i16; BANDS];
        spectrogram.forward(&frame, previous, &mut log_mel, &mut workspace);
        emit_i16s(d, &log_mel);
        let mut coeffs = [0i32; COEFFS];
        mfcc.forward(&log_mel, &mut coeffs);
        emit_u32(d, COEFFS as u32);
        for &c in &coeffs {
            emit_u32(d, c as u32);
        }
    }
}

fn scalars(r: &mut Reader, mode: Mode, d: &mut Digest) {
    let mut gain_table = [0i16; PCAN_TABLE];
    r.fill_i16(&mut gain_table);
    // Wide: one more byte truncates the table.
    let length = if mode == Mode::Wide { r.u8() } else { 0 };
    let table = prefix(&gain_table, length, mode);
    let count = r.u8() % 64;
    for _ in 0..count {
        let kind = r.u8();
        let x = r.u64();
        let lo = x as u32;
        let out = match kind % 5 {
            0 => u32::from(signal_sqrt32(lo)),
            1 => signal_sqrt64(x),
            2 => {
                let lo = if mode == Mode::Contract {
                    lo.max(1)
                } else {
                    lo
                };
                signal_log32(lo, (x >> 32) as u32)
            }
            3 => i32::from(signal_pcan_gain(lo, table)) as u32,
            _ => signal_pcan_shrink(lo),
        };
        emit_u32(d, out);
    }
}

#[rustfmt::skip]
const CONFIGS: &[Config] = &[
    //              WINDOW  FFT HALF BINS CHANNELS
    micro_frontend::<    4,   4,   2,   3,  1>,
    micro_frontend::<    6,   8,   4,   5,  3>,
    micro_frontend::<   16,  16,   8,   9,  4>,
    micro_frontend::<   25,  32,  16,  17,  6>,
    micro_frontend::<   48,  64,  32,  33, 10>,
    micro_frontend::<  100, 128,  64,  65, 16>,
    micro_frontend::<  480, 512, 256, 257, 40>,
    //    N HALF BINS BANDS FRAC COEFFS
    mel::<  4,   2,   3,  1,  0,  1>,
    mel::<  8,   4,   5,  3,  8,  2>,
    mel::< 16,   8,   9,  5, 14,  5>,
    mel::< 32,  16,  17,  8,  8,  4>,
    mel::< 64,  32,  33, 10,  8, 10>,
    mel::<128,  64,  65, 16,  0, 13>,
    mel::<256, 128, 129, 20,  8, 13>,
    mel::<512, 256, 257, 40,  8, 13>,
    scalars,
];

/// `fuzz_frontends.cpp`'s digest of `data`.
pub fn input(data: &[u8]) -> u64 {
    let mut d = Digest::new();
    let [selector, rest @ ..] = data else {
        return d.0;
    };
    let config = usize::from(*selector) % CONFIGS.len();
    d.bytes(&(CONFIGS.len() as u32).to_le_bytes());
    d.bytes(&(config as u32).to_le_bytes());
    CONFIGS[config](&mut Reader::new(rest), Mode::Contract, &mut d);

    // Outside the digest: the same bytes without the C++ contract. Only a
    // panic can fail it.
    CONFIGS[config](&mut Reader::new(rest), Mode::Wide, &mut Digest::new());
    d.0
}
