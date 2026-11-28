//! The tflite_streaming_int8 example's program, shared by
//! `examples/tflite_streaming_int8.rs` (which parses the command line) and
//! `tests/tflite_streaming_golden.rs` (which runs it in-process against the C++
//! goldens). Port of tinymind (C++)
//! `examples/tflite_streaming_int8/tflite_streaming_int8.cpp`; see
//! `examples/tflite_streaming_int8.rs`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[path = "cppfmt.rs"]
mod cppfmt;
use cppfmt::fmt_fixed;

#[path = "tflite_streaming_reference.rs"]
mod reference;
#[path = "tflite_streaming_step_model.rs"]
mod stream;
#[path = "tflite_streaming_model.rs"]
mod whole;

const RESULTS_CSV: &str = "tflite_streaming_int8.csv";
const SUMMARY_CSV: &str = "tflite_streaming_int8_summary.csv";

const FRAME: usize = stream::FRAME_SIZE;
const WINDOW_FRAMES: usize = stream::WINDOW_FRAMES;
const WINDOWS: usize = reference::FRAME_COUNT - WINDOW_FRAMES + 1;
const OUTPUTS: usize = 2;
/// An alarm that holds for 25 frames (0.5 s) counts as a detection.
const SUSTAIN_FRAMES: usize = 25;

const _: () = assert!(FRAME * WINDOW_FRAMES == size_of::<whole::Input>());

fn frame(t: usize) -> &'static stream::Frame {
    reference::FRAMES[t * FRAME..(t + 1) * FRAME]
        .try_into()
        .expect("FRAME_SIZE values")
}

/// The whole-window model's input for the window starting at frame `n`: the
/// frames are contiguous, so it is the 32 frames from frame `n` on.
fn window(n: usize) -> whole::Input {
    let mut input: whole::Input = [[[0; FRAME]; 1]; WINDOW_FRAMES];
    input
        .as_flattened_mut()
        .as_flattened_mut()
        .copy_from_slice(&reference::FRAMES[n * FRAME..(n + WINDOW_FRAMES) * FRAME]);
    input
}

/// The softmax output grid is 1/256 with zero point -128.
fn fault_per256(outputs: &[i8; OUTPUTS]) -> i32 {
    i32::from(outputs[1]) - i32::from(whole::OUTPUT_ZERO_POINT)
}

fn seconds(t: Option<usize>) -> f64 {
    t.map_or(-1.0, |t| {
        (t * reference::HOP_SAMPLES + reference::WINDOW_SAMPLES) as f64
            / reference::SAMPLE_RATE as f64
    })
}

fn severity(t: Option<usize>) -> i32 {
    t.map_or(-1, |t| i32::from(reference::SEVERITY_PERCENT[t]))
}

/// Feed the test recording frame by frame to `step`, run `forward` over the
/// window ending at each frame as well, compare both with TensorFlow Lite for
/// Microcontrollers' outputs; write the two CSV files into `out_dir` and the
/// summary to `stdout`. Returns how many outputs (of `step` and `forward`
/// together) differ from TFLite Micro's (the C++ example exits with 1 unless
/// that is 0).
pub fn run(out_dir: &Path, stdout: &mut dyn Write) -> io::Result<usize> {
    let mut state: stream::State = [0; stream::STATE_BYTES];
    let mut stream_arena: stream::Arena = [0; stream::ARENA_BYTES];
    let mut whole_arena: whole::Arena = [0; whole::ARENA_BYTES];

    let mut results = BufWriter::new(File::create(out_dir.join(RESULTS_CSV))?);
    write!(results, "frame,seconds,severity_percent,fault_per256,valid")?;
    for b in 0..FRAME {
        write!(results, ",band{b}")?;
    }
    writeln!(results)?;

    stream::reset(&mut state);
    let (mut step_differing, mut whole_differing) = (0usize, 0usize);
    let (mut false_alarms, mut healthy_windows) = (0usize, 0usize);
    let (mut detected, mut faulty_windows) = (0usize, 0usize);
    let (mut first_alarm, mut first_sustained) = (None, None);
    let mut run = 0usize;
    for t in 0..reference::FRAME_COUNT {
        // Garbage in the scratch arena before every step: a step must not
        // depend on the arena's contents from the step before. Only the state
        // carries anything between steps.
        stream_arena.fill(0x5A);
        let streamed = stream::step(frame(t), &mut state, &mut stream_arena);
        let valid = t + 1 >= stream::RECEPTIVE_FRAMES;
        if valid {
            let n = t + 1 - WINDOW_FRAMES;
            let full = whole::forward(&window(n), &mut whole_arena);
            let tflm = &reference::TFLM_OUTPUT[n * OUTPUTS..(n + 1) * OUTPUTS];
            for c in 0..OUTPUTS {
                step_differing += usize::from(streamed[c] != tflm[c]);
                whole_differing += usize::from(full[c] != tflm[c]);
            }
            let alarm = fault_per256(&streamed) > 128;
            if reference::SEVERITY_PERCENT[t] == 0 {
                healthy_windows += 1;
                false_alarms += usize::from(alarm);
            } else {
                faulty_windows += 1;
                detected += usize::from(alarm);
                if alarm && first_alarm.is_none() {
                    first_alarm = Some(t);
                }
            }
            run = if alarm { run + 1 } else { 0 };
            if run == SUSTAIN_FRAMES && first_sustained.is_none() {
                first_sustained = Some(t + 1 - SUSTAIN_FRAMES);
            }
        }
        write!(
            results,
            "{t},{},{},{},{}",
            fmt_fixed(seconds(Some(t)), 3),
            reference::SEVERITY_PERCENT[t],
            fault_per256(&streamed),
            usize::from(valid)
        )?;
        for v in frame(t) {
            write!(results, ",{v}")?;
        }
        writeln!(results)?;
    }
    results.flush()?;

    let window_bytes = size_of::<whole::Input>();
    writeln!(
        stdout,
        "frames:                         {} ({WINDOWS} windows of {WINDOW_FRAMES} frames)",
        reference::FRAME_COUNT
    )?;
    writeln!(
        stdout,
        "step() outputs differing from TFLM:    {step_differing} of {}",
        WINDOWS * OUTPUTS
    )?;
    writeln!(
        stdout,
        "forward() outputs differing from TFLM: {whole_differing} of {}",
        WINDOWS * OUTPUTS
    )?;
    writeln!(
        stdout,
        "false alarms:                   {false_alarms} of {healthy_windows} healthy windows"
    )?;
    writeln!(
        stdout,
        "fault detected:                 {detected} of {faulty_windows} faulty windows"
    )?;
    writeln!(
        stdout,
        "first alarm:                    {} s (severity {}%)",
        fmt_fixed(seconds(first_alarm), 2),
        severity(first_alarm)
    )?;
    writeln!(
        stdout,
        "first alarm held for 0.5 s:     {} s (severity {}%)",
        fmt_fixed(seconds(first_sustained), 2),
        severity(first_sustained)
    )?;
    writeln!(
        stdout,
        "memory, forward():              {window_bytes} B input window + {} B arena",
        whole::ARENA_BYTES
    )?;
    writeln!(
        stdout,
        "memory, step():                 {FRAME} B frame + {} B arena + {} B state",
        stream::ARENA_BYTES,
        stream::STATE_BYTES
    )?;
    writeln!(
        stdout,
        "weights:                        {} bytes, shared by both",
        whole::WEIGHT_BYTES
    )?;

    let mut summary = BufWriter::new(File::create(out_dir.join(SUMMARY_CSV))?);
    writeln!(summary, "metric,value")?;
    writeln!(
        summary,
        "frames,{}\nwindows,{WINDOWS}\nwindow_frames,{WINDOW_FRAMES}",
        reference::FRAME_COUNT
    )?;
    writeln!(
        summary,
        "step_outputs_differing,{step_differing}\nforward_outputs_differing,{whole_differing}"
    )?;
    writeln!(
        summary,
        "false_alarms,{false_alarms}\nhealthy_windows,{healthy_windows}\ndetected,{detected}\nfaulty_windows,{faulty_windows}"
    )?;
    writeln!(
        summary,
        "first_alarm_seconds,{}\nfirst_alarm_severity,{}",
        fmt_fixed(seconds(first_alarm), 3),
        severity(first_alarm)
    )?;
    writeln!(
        summary,
        "sustained_alarm_seconds,{}\nsustained_alarm_severity,{}",
        fmt_fixed(seconds(first_sustained), 3),
        severity(first_sustained)
    )?;
    writeln!(
        summary,
        "window_bytes,{window_bytes}\nwhole_arena_bytes,{}",
        whole::ARENA_BYTES
    )?;
    writeln!(
        summary,
        "frame_bytes,{FRAME}\nstream_arena_bytes,{}\nstate_bytes,{}",
        stream::ARENA_BYTES,
        stream::STATE_BYTES
    )?;
    writeln!(summary, "weight_bytes,{}", whole::WEIGHT_BYTES)?;
    summary.flush()?;
    writeln!(stdout, "wrote {RESULTS_CSV} and {SUMMARY_CSV}")?;
    Ok(step_differing + whole_differing)
}
