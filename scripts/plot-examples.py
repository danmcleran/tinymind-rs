#!/usr/bin/env python3
"""Render the example plots for the docs site: xor in both formats, iris,
the handwritten digits, energy efficiency, anomaly detection, the int8 GBDT, the int8 state space, the six int8 transformer examples, the Q-learning and deep
Q-network mazes, the LSTM activity classifier, the air-quality forecaster, the
Elman temporal XOR, the Elman speaker recognition, the GRU XOR, the two LSTM sinusoid and
the gas sensor drift example, the log-mel front end, the vibration anomaly
detector and the vibration fault classifier.

Runs the Rust `xor`, `iris`, `optical_digits`, `energy_efficiency`, `anomaly`, `gbdt_tabular_int8`, `state_space_int8`, `mixed_precision_mlp_int8_qformat`, the six int8 transformer examples, `maze`,
`dqn_maze`, `har_activity`, `air_quality`, `elman_temporal_xor`, `elman_vowels`, `gru_xor`, `lstm_sinusoid`, `lstm_sinusoid_float`, `gas_sensor_drift`, `logmel_vibration`,
`vibration_anomaly` and `vibration_faults` examples (which, except anomaly, write byte-identical output to the C++ examples), then draws the learning curve and decision surface with tinymind's
own plotting style (`examples/plotting/tinymind_plot.py`, imported read-only
from TINYMIND_DIR, default ../tinymind). Writes PNGs to docs/assets/plots/.

Needs matplotlib. Use a virtual environment, for example:

    python3 -m venv /tmp/venv && /tmp/venv/bin/pip install matplotlib
    cargo build --release --examples --features std
    /tmp/venv/bin/python -I -B scripts/plot-examples.py

-B keeps Python from writing __pycache__ into the tinymind checkout.
"""

import csv
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINYMIND_DIR = os.environ.get("TINYMIND_DIR", os.path.join(ROOT, "..", "tinymind"))
sys.path.insert(0, os.path.join(TINYMIND_DIR, "examples", "plotting"))
import tinymind_plot as tp  # noqa: E402

XOR = os.path.join(ROOT, "target", "release", "examples", "xor")
IRIS = os.path.join(ROOT, "target", "release", "examples", "iris")
DIGITS = os.path.join(ROOT, "target", "release", "examples", "optical_digits")
ENERGY = os.path.join(ROOT, "target", "release", "examples", "energy_efficiency")
ANOMALY = os.path.join(ROOT, "target", "release", "examples", "anomaly")
GBDT = os.path.join(ROOT, "target", "release", "examples", "gbdt_tabular_int8")
STATE_SPACE = os.path.join(ROOT, "target", "release", "examples", "state_space_int8")
MIXED_PRECISION = os.path.join(ROOT, "target", "release", "examples", "mixed_precision_mlp_int8_qformat")
ELMAN = os.path.join(ROOT, "target", "release", "examples", "elman_temporal_xor")
ELMAN_VOWELS = os.path.join(ROOT, "target", "release", "examples", "elman_vowels")
GRU_XOR = os.path.join(ROOT, "target", "release", "examples", "gru_xor")
SINUSOID = os.path.join(ROOT, "target", "release", "examples", "lstm_sinusoid")
SINUSOID_FLOAT = os.path.join(ROOT, "target", "release", "examples", "lstm_sinusoid_float")
MAZE = os.path.join(ROOT, "target", "release", "examples", "maze")
DQN_MAZE = os.path.join(ROOT, "target", "release", "examples", "dqn_maze")
HAR = os.path.join(ROOT, "target", "release", "examples", "har_activity")
AIRQ = os.path.join(ROOT, "target", "release", "examples", "air_quality")
GAS = os.path.join(ROOT, "target", "release", "examples", "gas_sensor_drift")
LOGMEL = os.path.join(ROOT, "target", "release", "examples", "logmel_vibration")
VIBRATION = os.path.join(ROOT, "target", "release", "examples", "vibration_anomaly")
VIBRATION_FAULT_CLASSES = os.path.join(ROOT, "target", "release", "examples", "vibration_faults")
ONNX_DIGITS = os.path.join(ROOT, "target", "release", "examples", "onnx_digits_int8")
TFLITE_DIGITS = os.path.join(ROOT, "target", "release", "examples", "tflite_digits_int8")
TFLITE_STREAMING = os.path.join(ROOT, "target", "release", "examples", "tflite_streaming_int8")
TFLITE_MNV3 = os.path.join(ROOT, "target", "release", "examples", "tflite_mobilenet_v3_int8")
TFLITE_FOMO = os.path.join(ROOT, "target", "release", "examples", "tflite_fomo_digits_int8")
TFLITE_AUTOENCODER = os.path.join(ROOT, "target", "release", "examples", "tflite_autoencoder_digits_int8")
TFLITE_ECG = os.path.join(ROOT, "target", "release", "examples", "tflite_ecg_int8")
TFLITE_EEGNET = os.path.join(ROOT, "target", "release", "examples", "tflite_eegnet_int8")
TFLITE_MICRO_SPEECH = os.path.join(ROOT, "target", "release", "examples", "tflite_micro_speech_int8")
ON_DEVICE_TRAINING = os.path.join(ROOT, "target", "release", "examples", "int8_on_device_training")
TRANSFORMERS = ["transformer_encoder_int8", "transformer_encoder_stack_int8",
                "transformer_encoder_stack_softmax_int8", "seq2seq_int8", "seq2seq_softmax_int8"]
TINY_GENERATE = os.path.join(ROOT, "target", "release", "examples", "tiny_generate_int8")
MNV3_GATE_TITLES = ["block 1 gate (after the 3x3 / 2 depthwise, 16 channels)",
                    "block 3 gate (after the 5x5 depthwise, 72 channels)"]
GAS_NAMES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
HAR_NAMES = ["walking", "upstairs", "downstairs", "sitting"]
IRIS_NAMES = ["setosa", "versicolor", "virginica"]
OUT = os.path.join(ROOT, "docs", "assets", "plots")
FORMATS = [("q16.16", "Q16.16", "q16_16"), ("q8.8", "Q8.8", "q8_8")]


def learning_curve(csv, label, png):
    cols, _ = tp.read_csv(csv)
    fig, ax = tp.new_fig(
        "XOR network learning curve (%s)" % label,
        "tinymind-rs: %s fixed-point MLP (2->4->1), tanh hidden + sigmoid output" % label)
    tp.line(ax, cols["iteration"], {"average error": cols["avg_error"]},
            xlabel="training iteration", ylabel="average |error|")
    tp.finish(fig, png, show=False)


def decision_surface(csv, label, png):
    cols, _ = tp.read_csv(csv)
    prob = cols["prob"]
    g = int(round(len(prob) ** 0.5))
    grid = [[0.0] * g for _ in range(g)]
    for k in range(len(prob)):
        grid[k // g][k % g] = prob[k]
    fig, ax = tp.new_fig("XOR decision surface (%s)" % label,
                         "tinymind-rs: fixed-point MLP (2->4->1)")
    im = ax.imshow(grid, origin="lower", extent=(0, 1, 0, 1),
                   cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    axis = [i / (g - 1) for i in range(g)]
    ax.contour(axis, axis, grid, levels=[0.5], colors=tp.FG, linewidths=1.5)
    for (cx, cy, lbl) in [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]:
        ax.scatter([cx], [cy], s=160, edgecolor="white", linewidth=1.5,
                   color=("#C44E52" if lbl else "#4C72B0"), zorder=5)
    ax.set_xlabel("x0")
    ax.set_ylabel("x1")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="P(XOR=1)")
    tp.finish(fig, png, show=False)


def digits(out_dir, png, grid_png):
    """The two figures tinymind's examples/optical_digits/plot.py draws: loss and
    confusion, and a grid of sampled test digits."""
    loss, _ = tp.read_csv(os.path.join(out_dir, "digits_loss.csv"))
    with open(os.path.join(out_dir, "digits_confusion.csv"), newline="") as f:
        rows = list(csv.reader(f))
    mat = [[int(rows[r + 1][c + 1]) for c in range(10)] for r in range(10)]
    total = sum(sum(r) for r in mat)
    acc = sum(mat[i][i] for i in range(10)) / total if total else 0.0
    names = [str(d) for d in range(10)]

    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle("tinymind-rs: handwritten digit classifier (Q16.16 MLP 64-32-10)",
                 fontsize=14, fontweight="bold")
    tp.line(ax1, loss["iter"], {"avg |error|": loss["avg_err"]},
            xlabel="training iteration", ylabel="average |error|")
    ax1.set_title("training loss", fontsize=10, color=tp.MUTED)
    im = ax2.imshow(mat, cmap="Blues")
    ax2.set_xticks(range(10))
    ax2.set_xticklabels(names)
    ax2.set_yticks(range(10))
    ax2.set_yticklabels(names)
    ax2.set_xlabel("predicted digit")
    ax2.set_ylabel("actual digit")
    vmax = max(max(r) for r in mat)
    for r in range(10):
        for c in range(10):
            v = mat[r][c]
            if v:
                ax2.text(c, r, str(v), ha="center", va="center",
                         color="white" if v > vmax / 2 else "#222",
                         fontsize=8, fontweight="bold")
    ax2.set_title("test confusion  (acc=%.3f)" % acc, fontsize=10, color=tp.MUTED)
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(png)
    tp.plt.close(fig)

    with open(os.path.join(out_dir, "digits_samples.csv"), newline="") as f:
        srows = list(csv.reader(f))
    samples = [([int(row[p]) for p in range(64)], int(row[64]), int(row[65]))
               for row in srows[1:] if len(row) >= 66]
    gfig, axes = tp.plt.subplots(5, 8, figsize=(11, 7))
    gfig.suptitle("tinymind-rs: sampled test digits  (red = misclassified)",
                  fontsize=14, fontweight="bold")
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        if i >= len(samples):
            ax.axis("off")
            continue
        px, true, pred = samples[i]
        ax.imshow([px[r * 8:(r + 1) * 8] for r in range(8)], cmap="gray_r", vmin=0, vmax=16)
        wrong = true != pred
        ax.set_title("t=%d p=%d" % (true, pred), fontsize=9,
                     color="#C44E52" if wrong else tp.MUTED,
                     fontweight="bold" if wrong else "normal")
    gfig.tight_layout(rect=(0, 0, 1, 0.95))
    gfig.savefig(grid_png)
    tp.plt.close(gfig)


def air_quality(out_dir, png):
    """The figure tinymind's examples/air_quality/plot.py draws: loss and the
    one-step forecast over the held-out hours."""
    loss, _ = tp.read_csv(os.path.join(out_dir, "airq_loss.csv"))
    fc, _ = tp.read_csv(os.path.join(out_dir, "airq_forecast.csv"))
    true, pred = fc["true"], fc["predicted"]
    mae = sum(abs(t - p) for t, p in zip(true, pred)) / len(true) if true else 0.0
    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(13, 4.6))
    fig.suptitle("tinymind-rs: hourly air-quality LSTM forecaster (Q16.16, 1-16-1)",
                 fontsize=14, fontweight="bold")
    # Epochs counted from 1 so epoch 0 has a place on the log axis.
    tp.line(ax1, [e + 1 for e in loss["epoch"]], {"avg |error|": loss["avg_err"]},
            xlabel="epoch (from 1)", ylabel="average |error|")
    ax1.set_xscale("log")
    ax1.set_title("training loss (log epoch axis)", fontsize=10, color=tp.MUTED)
    tp.line(ax2, fc["hour"], {"true": true, "predicted": pred},
            xlabel="hour", ylabel="CO concentration (series units)")
    ax2.set_title("one-step-ahead forecast over the held-out hours  (MAE=%.3f)" % mae,
                  fontsize=10, color=tp.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(png)
    tp.plt.close(fig)


def iris(out_dir, png):
    """The figure tinymind's examples/iris/plot.py draws: loss, confusion, scatter."""
    loss, _ = tp.read_csv(os.path.join(out_dir, "iris_loss.csv"))
    with open(os.path.join(out_dir, "iris_confusion.csv"), newline="") as f:
        rows = list(csv.reader(f))
    mat = [[int(rows[r + 1][c + 1]) for c in range(3)] for r in range(3)]
    total = sum(sum(r) for r in mat)
    acc = sum(mat[i][i] for i in range(3)) / total if total else 0.0
    scat, _ = tp.read_csv(os.path.join(out_dir, "iris_scatter.csv"))

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("tinymind-rs: Iris species classifier (Q16.16 MLP 4-8-3)",
                 fontsize=14, fontweight="bold")

    tp.line(ax1, loss["iter"], {"avg |error|": loss["avg_err"]},
            xlabel="training iteration", ylabel="average |error|")
    ax1.set_title("training loss", fontsize=10, color=tp.MUTED)

    ax2.imshow(mat, cmap="Blues")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(IRIS_NAMES, rotation=20, ha="right")
    ax2.set_yticks(range(3))
    ax2.set_yticklabels(IRIS_NAMES)
    ax2.set_xlabel("predicted")
    ax2.set_ylabel("actual")
    vmax = max(max(r) for r in mat)
    for r in range(3):
        for c in range(3):
            ax2.text(c, r, str(mat[r][c]), ha="center", va="center",
                     color="white" if mat[r][c] > vmax / 2 else "#222",
                     fontsize=12, fontweight="bold")
    ax2.set_title("test confusion  (acc=%.3f)" % acc, fontsize=10, color=tp.MUTED)
    ax2.grid(False)

    pl, pw = scat["petal_len"], scat["petal_width"]
    tcl, pcl = scat["true_class"], scat["pred_class"]
    for k in range(3):
        xs = [pl[i] for i in range(len(pl)) if int(pcl[i]) == k]
        ys = [pw[i] for i in range(len(pw)) if int(pcl[i]) == k]
        ax3.scatter(xs, ys, s=40, color=tp.PALETTE[k], label=IRIS_NAMES[k],
                    edgecolor="white", linewidth=0.5)
    miss = [i for i in range(len(pl)) if int(pcl[i]) != int(tcl[i])]
    if miss:
        ax3.scatter([pl[i] for i in miss], [pw[i] for i in miss], s=120, marker="x",
                    color="#C44E52", label="misclassified", linewidth=2)
    ax3.set_xlabel("petal length (cm)")
    ax3.set_ylabel("petal width (cm)")
    ax3.set_title("test predictions", fontsize=10, color=tp.MUTED)
    ax3.legend()

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(png)
    tp.plt.close(fig)


def _regression_metrics(true, pred):
    n = len(true)
    mae = sum(abs(pred[i] - true[i]) for i in range(n)) / n
    mean_true = sum(true) / n
    ss_res = sum((pred[i] - true[i]) ** 2 for i in range(n))
    ss_tot = sum((true[i] - mean_true) ** 2 for i in range(n))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return mae, r2


def _predicted_vs_actual(ax, true, pred, name, color):
    mae, r2 = _regression_metrics(true, pred)
    lo = min(min(true), min(pred))
    hi = max(max(true), max(pred))
    ax.plot([lo, hi], [lo, hi], color=tp.MUTED, linestyle="--", linewidth=1.2, label="y = x")
    ax.scatter(true, pred, s=30, color=color, edgecolor="white", linewidth=0.5,
               label="test samples")
    ax.set_xlabel("actual %s" % name)
    ax.set_ylabel("predicted %s" % name)
    ax.set_title("%s  (MAE=%.2f, R²=%.3f)" % (name, mae, r2), fontsize=10, color=tp.MUTED)
    ax.legend()


def energy(out_dir, png):
    """The figure tinymind's examples/energy_efficiency/plot.py draws: loss and
    predicted-vs-actual for both loads."""
    loss, _ = tp.read_csv(os.path.join(out_dir, "energy_loss.csv"))
    pred, _ = tp.read_csv(os.path.join(out_dir, "energy_pred.csv"))

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("tinymind-rs: Energy Efficiency regression (Q16.16 MLP 8-16-2)",
                 fontsize=14, fontweight="bold")
    tp.line(ax1, loss["iter"], {"avg |error|": loss["avg_err"]},
            xlabel="training iteration", ylabel="average |error|")
    ax1.set_title("training loss", fontsize=10, color=tp.MUTED)
    _predicted_vs_actual(ax2, pred["y1_true"], pred["y1_pred"], "heating load", tp.PALETTE[3])
    _predicted_vs_actual(ax3, pred["y2_true"], pred["y2_pred"], "cooling load", tp.PALETTE[0])
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(png)
    tp.plt.close(fig)


def anomaly(out_dir, png):
    """Reconstruction error of every test window by kind, with the threshold."""
    rows = list(csv.DictReader(open(os.path.join(out_dir, "anomaly_scores.csv"), newline="")))
    threshold = int(rows[0]["threshold"]) / 65536.0
    kinds = []
    for r in rows:
        if r["kind"] not in kinds:
            kinds.append(r["kind"])

    tp.apply_style()
    fig, ax = tp.plt.subplots(figsize=(10, 4.6))
    fig.suptitle("tinymind-rs: anomaly detection, autoencoder trained on the device (Q16.16 8-4-8)",
                 fontsize=13, fontweight="bold")
    for i, kind in enumerate(kinds):
        errs = [max(int(r["error"]), 1) / 65536.0 for r in rows if r["kind"] == kind]
        flagged = sum(1 for e in errs if e > threshold)
        # A deterministic spread within each column, so the points do not overlap.
        xs = [i + 0.3 * ((j * 0.618034) % 1.0 - 0.5) for j in range(len(errs))]
        color = tp.PALETTE[0] if kind == "normal" else tp.PALETTE[3]
        ax.scatter(xs, errs, s=16, color=color, edgecolor="white", linewidth=0.4)
        ax.text(i, 1.3, "%d/%d flagged" % (flagged, len(errs)), ha="center",
                fontsize=9, color=tp.MUTED)
    ax.axhline(threshold, color="#C44E52", linestyle="--", linewidth=1.4,
               label="threshold (2 x the largest normal error)")
    ax.set_yscale("log")
    ax.set_ylim(top=2.5)
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels(kinds)
    ax.set_ylabel("reconstruction error (mean squared)")
    ax.legend(loc="lower right")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(png)
    tp.plt.close(fig)


def state_space(out_dir, png):
    """The figure tinymind's examples/state_space_int8/plot.py draws: channel 0
    of the time-invariant layer, float against int8, and the error per step."""
    rows = list(csv.DictReader(open(os.path.join(out_dir, "state_space_int8.csv"), newline="")))
    idx = [int(r["index"]) for r in rows]
    fl = [float(r["float"]) for r in rows]
    q = [float(r["int8"]) for r in rows]
    err = [abs(a - b) for a, b in zip(fl, q)]

    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(12, 4.6))
    fig.suptitle("tinymind-rs: int8 diagonal state space vs float (channel 0, a = 0.88)",
                 fontsize=14, fontweight="bold")
    tp.line(ax1, idx, {"float reference": fl, "int8 dequantized": q},
            xlabel="timestep", ylabel="output", markers=True)
    ax1.set_title("output overlay", fontsize=10, color=tp.MUTED)
    ax2.bar(idx, err, color=tp.PALETTE[3], width=0.9)
    ax2.set_xlabel("timestep")
    ax2.set_ylabel("|int8 - float|")
    ax2.set_title("quantization error per step", fontsize=10, color=tp.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, png)


def transformer_parity(out_dir, name, png):
    """The figure tinymind's examples/transformer_encoder_int8/plot.py (and the
    stack, seq2seq and mixed_precision_mlp_int8_qformat examples' copies of it) draws: the first sample's output,
    float against int8, and the error per element."""
    rows = list(csv.DictReader(open(os.path.join(out_dir, name + ".csv"), newline="")))
    idx = [int(r["index"]) for r in rows]
    fl = [float(r["float"]) for r in rows]
    q = [float(r["int8"]) for r in rows]
    err = [abs(a - b) for a, b in zip(fl, q)]

    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(12, 4.6))
    fig.suptitle("tinymind-rs: int8 vs float parity  (%s)" % name, fontsize=14, fontweight="bold")
    tp.line(ax1, idx, {"float reference": fl, "int8 dequantized": q},
            xlabel="output element", ylabel="value", markers=len(idx) <= 32)
    ax1.set_title("output overlay", fontsize=10, color=tp.MUTED)
    ax2.bar(idx, err, color=tp.PALETTE[3], width=0.9)
    ax2.set_xlabel("output element")
    ax2.set_ylabel("|int8 - float|")
    ax2.set_title("per-element quantization error", fontsize=10, color=tp.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, png)


def tiny_generate(out_dir, png, gen=12):
    """The figure tinymind's examples/tiny_generate_int8/plot.py draws: each
    prompt's generated tokens, float against int8."""
    rows = list(csv.DictReader(open(os.path.join(out_dir, "tiny_generate_int8.csv"), newline="")))
    fl = [int(r["float"]) for r in rows]
    q = [int(r["int8"]) for r in rows]
    nseq = max(1, len(fl) // gen)
    matches = sum(1 for a, b in zip(fl, q) if a == b)

    tp.apply_style()
    fig, axes = tp.plt.subplots(nseq, 1, figsize=(11, 7.2), sharex=True)
    if nseq == 1:
        axes = [axes]
    fig.suptitle("tinymind-rs: int8 greedy decode vs float  --  %d/%d tokens match"
                 % (matches, len(fl)), fontsize=14, fontweight="bold")
    for s, ax in enumerate(axes):
        seq_f = fl[s * gen:(s + 1) * gen]
        seq_q = q[s * gen:(s + 1) * gen]
        steps = list(range(1, len(seq_f) + 1))
        ax.step(steps, seq_f, where="mid", color=tp.PALETTE[0], linewidth=2.2,
                label="float reference" if s == 0 else None)
        ax.scatter(steps, seq_q, color=tp.PALETTE[1], s=44, zorder=3, marker="x",
                   label="int8 decode" if s == 0 else None)
        ax.set_ylabel("prompt %d\ntoken" % s, fontsize=9, color=tp.MUTED)
        ax.set_ylim(-0.7, 7.7)
    axes[-1].set_xlabel("generation step")
    axes[0].legend(loc="upper right", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, png)


def elman(out_dir, png):
    """The figure tinymind's examples/elman_temporal_xor/plot.py draws: the
    target and both networks' outputs over the first held-out steps."""
    rows = list(csv.DictReader(open(os.path.join(out_dir, "elman_temporal_xor.csv"), newline="")))
    step = [int(r["step"]) for r in rows]
    fig, ax = tp.new_fig(
        "tinymind-rs: temporal XOR, Elman (recurrent) vs feed-forward MLP",
        "target[t] = x[t] XOR x[t-1]; the net sees only x[t]. "
        "Elman recovers it from memory (100%); the memoryless MLP sits near 0.5 (51%)")
    tp.line(ax, step,
            {"target (x[t] XOR x[t-1])": [float(r["target"]) for r in rows],
             "Elman (recurrent)": [float(r["elman"]) for r in rows],
             "MLP (no memory)": [float(r["mlp"]) for r in rows]},
            xlabel="timestep", ylabel="output / target", markers=True)
    ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle="--", zorder=0)
    tp.finish(fig, png, show=False)


def vowels(out_dir, png):
    """Two of the figures tinymind's examples/elman_vowels/plot.py draws: the
    training loss and the Q8.8 confusion matrix."""
    loss, _ = tp.read_csv(os.path.join(out_dir, "vowels_loss.csv"))
    accuracy, _ = tp.read_csv(os.path.join(out_dir, "vowels_accuracy.csv"))
    cells, _ = tp.read_csv(os.path.join(out_dir, "vowels_confusion.csv"))
    matrix = [[0] * 9 for _ in range(9)]
    for actual, predicted, count in zip(cells["true_speaker"], cells["predicted_speaker"], cells["count"]):
        matrix[int(actual)][int(predicted)] = int(count)
    q8 = accuracy["accuracy"][accuracy["format"].index("Q8.8")]

    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("tinymind-rs: nine speakers, one vowel (Elman 12-16-9, trained in f64, deployed in Q8.8)",
                 fontsize=14, fontweight="bold")
    tp.line(ax1, loss["epoch"], {"train MSE": loss["mse"]}, xlabel="epoch", ylabel="MSE", logy=True)
    ax1.set_title("training loss (f64)", fontsize=10, color=tp.MUTED)
    im = ax2.imshow(matrix, cmap="Blues", aspect="auto")
    speakers = [str(s + 1) for s in range(9)]
    ax2.set_xticks(range(9), speakers)
    ax2.set_yticks(range(9), speakers)
    ax2.set_xlabel("predicted speaker")
    ax2.set_ylabel("true speaker")
    ax2.set_title("Q8.8 test confusion  (acc=%.2f%%)" % q8, fontsize=10, color=tp.MUTED)
    ax2.grid(False)
    peak = max(map(max, matrix))
    for r, row in enumerate(matrix):
        for c, n in enumerate(row):
            if n:
                ax2.text(c, r, str(n), ha="center", va="center", fontsize=8,
                         color="white" if n > peak / 2 else "#333333")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="utterances")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, png, show=False)


def gru_xor(out_dir, png):
    """The two figures tinymind's examples/gru_xor/plot.py draws, side by side:
    the four-case XOR error through training and the decision surface."""
    curve, _ = tp.read_csv(os.path.join(out_dir, "gru_xor_results.csv"))
    surf, _ = tp.read_csv(os.path.join(out_dir, "gru_xor_decision_surface.csv"))
    prob = surf["prob"]
    g = int(round(len(prob) ** 0.5))
    grid = [[0.0] * g for _ in range(g)]
    for k in range(len(prob)):
        grid[k // g][k % g] = prob[k]

    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("tinymind-rs: GRU XOR (2->8->1, round-up Q16.16, state reset per sample)",
                 fontsize=14, fontweight="bold")
    tp.line(ax1, curve["iteration"], {"4-case XOR error": curve["xor_error"]},
            xlabel="training iteration", ylabel="average |error|")
    ax1.set_title("learning curve", fontsize=10, color=tp.MUTED)
    im = ax2.imshow(grid, origin="lower", extent=(0, 1, 0, 1),
                    cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    axis = [i / (g - 1) for i in range(g)]
    ax2.contour(axis, axis, grid, levels=[0.5], colors=tp.FG, linewidths=1.5)
    for (cx, cy, lbl) in [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]:
        ax2.scatter([cx], [cy], s=160, edgecolor="white", linewidth=1.5,
                    color=("#C44E52" if lbl else "#4C72B0"), zorder=5)
    ax2.set_xlabel("x0")
    ax2.set_ylabel("x1")
    ax2.set_title("decision surface", fontsize=10, color=tp.MUTED)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="P(XOR=1)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, png, show=False)


def sinusoid(out_dir, png):
    """tinymind's examples/lstm_sinusoid/plot.py: the held-out signal and both
    predictions."""
    cols, _ = tp.read_csv(os.path.join(out_dir, "lstm_sinusoid.csv"))
    fig, ax = tp.new_fig(
        "LSTM sinusoid prediction (Q16.16)",
        "tinymind-rs: held-out signal (shifted half a sample), one-step-ahead and free-run")
    tp.line(ax, cols["step"],
            {"ground truth": cols["true"],
             "one-step-ahead": cols["one_step"],
             "free-run (auto-regressive)": cols["free_run"]},
            xlabel="prediction step", ylabel="value", markers=False)
    tp.finish(fig, png, show=False)


def sinusoid_float(out_dir, png):
    """tinymind's examples/lstm_sinusoid_float/plot.py: f64 against Q16.16, one
    panel per prediction mode."""
    cols, _ = tp.read_csv(os.path.join(out_dir, "lstm_sinusoid_float.csv"))
    tp.apply_style()
    fig, (ax_top, ax_bot) = tp.plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    fig.suptitle("tinymind-rs: LSTM sinusoid, f64 vs Q16.16",
                 fontsize=14, fontweight="bold", y=0.98)

    def rms(name):
        errors = [p - t for p, t in zip(cols[name], cols["true"])]
        return (sum(e * e for e in errors) / len(errors)) ** 0.5

    for ax, mode, title in ((ax_top, "one_step", "one-step-ahead (teacher forced)"),
                            (ax_bot, "free_run", "auto-regressive free-run")):
        ax.set_title("%s: RMS error f64 %.4f, Q16.16 %.4f"
                     % (title, rms("float_" + mode), rms("q_" + mode)),
                     fontsize=10, color=tp.MUTED)
        tp.line(ax, cols["step"],
                {"ground truth": cols["true"],
                 "f64": cols["float_" + mode],
                 "Q16.16": cols["q_" + mode]},
                xlabel="prediction step" if ax is ax_bot else None,
                ylabel="value", markers=False)
    tp.finish(fig, png, show=False)


def gbdt(out_dir, png):
    """The int8 ensemble's class over the feature grid, with the split thresholds."""
    rows = list(csv.DictReader(open(os.path.join(out_dir, "gbdt_tabular_int8.csv"), newline="")))
    g = int(round(len(rows) ** 0.5))
    # The CSV runs f1 (rows) outer and f0 (columns) inner.
    grid = [[int(rows[iy * g + ix]["class"]) for ix in range(g)] for iy in range(g)]

    from matplotlib.colors import ListedColormap
    tp.apply_style()
    fig, ax = tp.plt.subplots(figsize=(7.2, 6.4))
    fig.suptitle("tinymind-rs: int8 gradient-boosted trees (5 trees, 3 classes)",
                 fontsize=13, fontweight="bold")
    cmap = ListedColormap([tp.PALETTE[0], tp.PALETTE[1], tp.PALETTE[3]])
    im = ax.imshow(grid, origin="lower", extent=(-1, 1, -1, 1), cmap=cmap, vmin=0, vmax=2,
                   interpolation="nearest", aspect="auto")
    ax.grid(False)
    for x in (-0.15, 0.25):
        ax.axvline(x, color="white", linestyle="--", linewidth=1.0)
    for y in (-0.10, 0.10):
        ax.axhline(y, color="white", linestyle=":", linewidth=1.0)
    ax.set_xlabel("feature 0")
    ax.set_ylabel("feature 1")
    ax.set_title("predicted class over a 48 x 48 grid; dashed and dotted lines: split thresholds",
                 fontsize=9, color=tp.MUTED)
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["class 0", "class 1", "class 2"])
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(png)
    tp.plt.close(fig)


# Fewest moves from each room to the goal (room 5 must step out through its own door).
MAZE_SHORTEST = {0: 2, 1: 1, 2: 3, 3: 2, 4: 1, 5: 1}


def maze(out_dir, png, prefix="maze",
         title="tinymind-rs: Q-learning, the way out of a six-room maze (Q16.16)"):
    """Moves per training episode, and each test episode against the shortest path."""
    def load(name):
        with open(os.path.join(out_dir, name)) as f:
            return [[int(x) for x in line.strip().rstrip(",").split(",")] for line in f if line.strip()]
    train, test = load(prefix + "_training.csv"), load(prefix + "_test.csv")

    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [2, 1]})
    fig.suptitle(title, fontsize=13, fontweight="bold")
    moves = [len(e) - 1 for e in train]
    ax1.scatter(range(len(moves)), moves, s=3, color=tp.PALETTE[0], alpha=0.35, label="moves")
    shortest = [MAZE_SHORTEST[e[0]] for e in train]
    ax1.scatter(range(len(shortest)), shortest, s=2, color=tp.PALETTE[3], alpha=0.5,
                label="shortest from the start room")
    decay = len(moves) - 100
    ax1.axvline(decay, color=tp.MUTED, linestyle="--", linewidth=1.0)
    ax1.text(decay - 60, max(moves) * 0.6, "exploration falls\n1 point per episode", fontsize=9,
             color=tp.MUTED, ha="right")
    ax1.set_yscale("log")
    ax1.set_xlabel("training episode")
    ax1.set_ylabel("moves to the goal")
    ax1.set_title("%d episodes of pure exploration, then 100 of decaying exploration" % decay,
                  fontsize=9, color=tp.MUTED)
    ax1.legend(loc="upper left")

    rooms = sorted(MAZE_SHORTEST)
    taken = [sum(len(e) - 1 for e in test if e[0] == r) / max(1, sum(1 for e in test if e[0] == r))
             for r in rooms]
    xs = range(len(rooms))
    ax2.bar([x - 0.2 for x in xs], [MAZE_SHORTEST[r] for r in rooms], width=0.4,
            color=tp.PALETTE[3], label="shortest")
    ax2.bar([x + 0.2 for x in xs], taken, width=0.4, color=tp.PALETTE[0], label="learned (mean)")
    ax2.set_xticks(list(xs))
    ax2.set_xticklabels(["room %d" % r for r in rooms], fontsize=9)
    ax2.set_ylabel("moves to the goal")
    ax2.set_title("100 test episodes, no exploration", fontsize=9, color=tp.MUTED)
    ax2.legend(loc="upper right")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(png)
    tp.plt.close(fig)


def har(out_dir, png):
    """Training loss, test confusion matrix, and one synthesized window per activity."""
    loss, _ = tp.read_csv(os.path.join(out_dir, "har_loss.csv"))
    with open(os.path.join(out_dir, "har_confusion.csv"), newline="") as f:
        rows = list(csv.reader(f))
    n = len(HAR_NAMES)
    mat = [[int(rows[r + 1][c + 1]) for c in range(n)] for r in range(n)]
    total = sum(sum(r) for r in mat)
    acc = sum(mat[i][i] for i in range(n)) / total
    traces = {}
    with open(os.path.join(out_dir, "har_samples.csv"), newline="") as f:
        for row in csv.DictReader(f):
            tr = traces.setdefault(row["class"], {"t": [], "ax": [], "ay": [], "az": []})
            for k in tr:
                tr[k].append(float(row[k]))

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("tinymind-rs: LSTM activity classifier (Q16.16, 3-16-4)",
                 fontsize=13, fontweight="bold")
    tp.line(ax1, loss["epoch"], {"mean squared error": loss["avg_err"]},
            xlabel="training epoch", ylabel="error at a window's last step")
    ax1.set_title("training loss", fontsize=9, color=tp.MUTED)

    ax2.imshow(mat, cmap="Blues")
    ax2.set_xticks(range(n))
    ax2.set_xticklabels(HAR_NAMES, rotation=20, ha="right")
    ax2.set_yticks(range(n))
    ax2.set_yticklabels(HAR_NAMES)
    ax2.set_xlabel("predicted")
    ax2.set_ylabel("actual")
    vmax = max(max(r) for r in mat)
    for r in range(n):
        for c in range(n):
            ax2.text(c, r, str(mat[r][c]), ha="center", va="center",
                     color="white" if mat[r][c] > vmax / 2 else "#222",
                     fontsize=12, fontweight="bold")
    ax2.set_title("200 test windows, accuracy %.1f%%" % (100 * acc), fontsize=9, color=tp.MUTED)
    ax2.grid(False)

    for k, name in enumerate(HAR_NAMES):
        tr = traces[name]
        for axis, style in (("ax", "-"), ("ay", "--"), ("az", ":")):
            ax3.plot(tr["t"], tr[axis], style, color=tp.PALETTE[k], linewidth=1.4, alpha=0.9,
                     label=name if axis == "ax" else None)
    ax3.set_xlabel("sample in the window")
    ax3.set_ylabel("acceleration / 1.5 g")
    ax3.set_title("one window per activity (solid ax, dashed ay, dotted az)",
                  fontsize=9, color=tp.MUTED)
    ax3.legend(fontsize=8, loc="upper right")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(png)
    tp.plt.close(fig)


def gas_drift(out_dir, png):
    """The figure tinymind's examples/gas_sensor_drift/plot.py draws first:
    training loss, the drift curve and the batch-1 confusion matrix."""
    loss, _ = tp.read_csv(os.path.join(out_dir, "gas_loss.csv"))
    drift, _ = tp.read_csv(os.path.join(out_dir, "gas_drift.csv"))
    with open(os.path.join(out_dir, "gas_confusion.csv"), newline="") as f:
        rows = list(csv.reader(f))
    n = len(GAS_NAMES)
    mat = [[int(rows[r + 1][c + 1]) for c in range(n)] for r in range(n)]
    acc = sum(mat[i][i] for i in range(n)) / sum(sum(r) for r in mat)

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("tinymind-rs: gas sensor array drift (Q16.16, 128-32-6)",
                 fontsize=13, fontweight="bold")
    tp.line(ax1, loss["iter"], {"avg |error|": loss["avg_err"]},
            xlabel="training iteration", ylabel="average |error|")
    ax1.set_title("training loss (batch 1)", fontsize=9, color=tp.MUTED)

    tp.line(ax2, drift["batch"], {"accuracy": drift["accuracy"]},
            xlabel="batch (month)", ylabel="classification accuracy", markers=True)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xticks(drift["batch"])
    ax2.axhline(drift["accuracy"][0], color=tp.MUTED, linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_title("drift: accuracy falls on later batches", fontsize=9, color=tp.MUTED)

    ax3.imshow(mat, cmap="Blues")
    ax3.set_xticks(range(n))
    ax3.set_xticklabels(GAS_NAMES, rotation=35, ha="right")
    ax3.set_yticks(range(n))
    ax3.set_yticklabels(GAS_NAMES)
    ax3.set_xlabel("predicted")
    ax3.set_ylabel("actual")
    vmax = max(max(r) for r in mat)
    for r in range(n):
        for c in range(n):
            ax3.text(c, r, str(mat[r][c]), ha="center", va="center",
                     color="white" if mat[r][c] > vmax / 2 else "#222",
                     fontsize=9, fontweight="bold")
    ax3.set_title("batch 1 validation, accuracy %.1f%%" % (100 * acc), fontsize=9, color=tp.MUTED)
    ax3.grid(False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(png)
    tp.plt.close(fig)


# Each method keeps its colour and marker in every panel, as in tinymind's
# examples/gas_sensor_drift/plot.py. biases + DenseHead lands almost on
# DenseHead, so it is drawn first and dashed.
GAS_METHODS = [
    ("none", "no adaptation", 7, "-", "x"),
    ("renorm", "re-normalize (shots)", 0, "-", "s"),
    ("renorm_all", "re-normalize (whole batch)", 0, "--", "s"),
    ("bias", "backbone biases only", 4, "-", "v"),
    ("bias_head", "biases + DenseHead", 3, "--", "D"),
    ("head", "DenseHead (head only)", 1, "-", "^"),
    ("prototype", "PrototypeHead", 2, "-", "o"),
]


def gas_adapt(out_dir, png):
    """The adaptation comparison: accuracy per batch at 5 labelled samples per
    class, batch 10 against the number of samples, and batch 1 afterwards."""
    rows = {}
    with open(os.path.join(out_dir, "gas_adapt.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["method"], int(r["batch"]), int(r["shots"]))] = (
                float(r["accuracy_mean"]), float(r["accuracy_std"]),
                float(r["batch1_accuracy_mean"]))
    batches = sorted({k[1] for k in rows})
    shots = sorted({k[2] for k in rows})
    last = batches[-1]
    k_mid = 5

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(16, 4.9))
    fig.suptitle("tinymind-rs: adapting the drifted classifier on the device "
                 "(mean of 10 draws of the labelled samples)", fontsize=13, fontweight="bold")
    for key, label, color, style, marker in GAS_METHODS:
        color = tp.PALETTE[color]
        ys = [rows[(key, b, k_mid)][0] for b in batches]
        sd = [rows[(key, b, k_mid)][1] for b in batches]
        ax1.plot(batches, ys, color=color, linestyle=style, marker=marker, markersize=6, label=label)
        ax1.fill_between(batches, [y - d for y, d in zip(ys, sd)], [y + d for y, d in zip(ys, sd)],
                         color=color, alpha=0.12, linewidth=0)
        ax2.plot(shots, [rows[(key, last, k)][0] for k in shots], color=color,
                 linestyle=style, marker=marker, markersize=6, label=label)
        ax3.plot(shots, [rows[(key, last, k)][2] for k in shots], color=color,
                 linestyle=style, marker=marker, markersize=6, label=label)
    ax1.set_xlabel("batch (month)")
    ax1.set_ylabel("accuracy on the rest of the batch")
    ax1.set_xticks(batches)
    ax1.set_ylim(0.75, 1.01)
    ax1.set_title("%d labelled samples per class" % k_mid, fontsize=9, color=tp.MUTED)
    for ax in (ax2, ax3):
        ax.set_xscale("log")
        ax.set_xticks(shots)
        ax.set_xticklabels([str(k) for k in shots])
        ax.minorticks_off()
        ax.set_xlabel("labelled samples per class")
    ax2.set_ylim(0.75, 1.01)
    ax3.set_ylim(0.0, 1.03)
    ax2.set_ylabel("batch %d accuracy" % last)
    ax2.set_title("batch %d: accuracy against labelled samples" % last, fontsize=9, color=tp.MUTED)
    ax3.set_ylabel("batch 1 accuracy")
    ax3.set_title("batch 1 accuracy after adapting to batch %d" % last, fontsize=9, color=tp.MUTED)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(GAS_METHODS), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(png)
    tp.plt.close(fig)


def logmel(out_dir, png):
    """The figure tinymind's examples/logmel_vibration/plot.py draws: the float
    and fixed-point log-mel spectrograms, their difference, and the error by
    band level."""
    with open(os.path.join(out_dir, "logmel_vibration.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    nb = sum(1 for k in rows[0] if k.startswith("fixed_"))
    times = [float(r["time_s"]) for r in rows]
    fixed = [[float(r["fixed_%d" % m]) for r in rows] for m in range(nb)]
    flt = [[float(r["float_%d" % m]) for r in rows] for m in range(nb)]
    diff = [[a - b for a, b in zip(fa, fb)] for fa, fb in zip(fixed, flt)]
    fault_start = next(t for t, r in zip(times, rows) if r["fault"] == "1")
    with open(os.path.join(out_dir, "logmel_vibration_error.csv"), newline="") as f:
        err = list(csv.DictReader(f))

    tp.apply_style()
    fig, axes = tp.plt.subplots(2, 2, figsize=(13, 8.4))
    fig.suptitle("tinymind-rs: fixed-point log-mel front end vs float, synthetic vibration (-50 to -6 dBFS)",
                 fontsize=14, fontweight="bold")
    extent = (times[0], times[-1], -0.5, nb - 0.5)
    lo = min(min(r) for r in flt)
    hi = max(max(r) for r in flt)
    for ax, data, title in ((axes[0][0], flt, "float reference: ln(mel energy)"),
                            (axes[0][1], fixed, "QLogMelSpectrogram, 256 samples, 32 bands (i16, Q8)")):
        im = ax.imshow(data, aspect="auto", origin="lower", extent=extent, cmap="magma", vmin=lo, vmax=hi)
        ax.axvline(fault_start, color="white", linestyle="--", linewidth=1.0)
        ax.text(fault_start + 0.1, nb - 2, "bearing fault starts", color="white", fontsize=8, va="top")
        ax.set_xlabel("time (s); level rises 44 dB across the run")
        ax.set_ylabel("mel band (5 to 1,600 Hz)")
        ax.set_title(title, fontsize=10, color=tp.MUTED)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="nats")

    # Signed error, clipped to +-0.1 nats so the small values show.
    ax = axes[1][0]
    im = ax.imshow(diff, aspect="auto", origin="lower", extent=extent, cmap="RdBu_r", vmin=-0.1, vmax=0.1)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mel band")
    ax.set_title("fixed - float (nats, clipped to +-0.1)", fontsize=10, color=tp.MUTED)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="nats")

    ax = axes[1][1]
    labels = [r["db_below_peak"] + " dB" for r in err]
    xs = list(range(len(labels)))
    width = 0.38
    p99 = [float(r["p99_abs_error"]) for r in err]
    mx = [float(r["max_abs_error"]) for r in err]
    ax.bar([x - width / 2 for x in xs], p99, width, color=tp.PALETTE[0], label="99th percentile")
    ax.bar([x + width / 2 for x in xs], mx, width, color=tp.PALETTE[1], label="max")
    for x, v in zip(xs, mx):
        ax.text(x + width / 2, v, "%.3f" % v, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("band level below the frame's loudest band")
    ax.set_ylabel("|fixed - float| (nats)")
    ax.set_title("error grows only where the int16 FFT's floor is reached", fontsize=10, color=tp.MUTED)
    ax.legend()
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, png)


VIBRATION_DETECTORS = [("kmeans", "on-device k-means, weighted"),
                       ("euclidean", "on-device k-means, Euclidean"),
                       ("gaussian", "host-fitted diagonal Gaussian"),
                       ("fullcov", "host-fitted full-covariance Gaussian")]
VIBRATION_FAULTS = ["bearing", "imbalance", "looseness"]


def vibration(out_dir, png):
    """The figure tinymind's examples/vibration_anomaly/plot.py draws: score over
    threshold through the test run, alarm rates, and the severity at the first
    sustained alarm."""
    with open(os.path.join(out_dir, "vibration_anomaly.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "vibration_anomaly_summary.csv"), newline="") as f:
        summary = list(csv.DictReader(f))
    t0 = float(rows[0]["time_s"])
    t = [float(r["time_s"]) - t0 for r in rows]

    tp.apply_style()
    fig = tp.plt.figure(figsize=(13, 8.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0])
    fig.suptitle("tinymind-rs: on-device vibration anomaly detection, k-means learned frame by frame",
                 fontsize=14, fontweight="bold")

    ax = fig.add_subplot(grid[0, :])
    spans = []
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i]["condition"] != rows[start]["condition"]:
            spans.append((rows[start]["condition"], t[start], t[i - 1]))
            start = i
    for name, a, b in spans:
        if name != "normal":
            ax.axvspan(a, b, color=tp.PALETTE[VIBRATION_FAULTS.index(name) + 4], alpha=0.18, linewidth=0)
            ax.text((a + b) / 2, 30, "%s\n(severity 0 to 1)" % name, ha="center", va="top", fontsize=9,
                    color=tp.FG)
    # The diagonal Gaussian first, thin, so the full-covariance one and the
    # on-device k-means draw on top.
    for i, (key, label) in ((2, VIBRATION_DETECTORS[2]), (3, VIBRATION_DETECTORS[3]), (0, VIBRATION_DETECTORS[0])):
        ratio = [max(float(r[key + "_score"]) / float(r[key + "_threshold"]), 1e-3) for r in rows]
        if key in ("gaussian", "fullcov"):
            # A log-likelihood: measure it from the bias (approximated by the
            # smallest score), as the threshold was.
            bias = min(float(r[key + "_score"]) for r in rows)
            ratio = [max((float(r[key + "_score"]) - bias) / (float(r[key + "_threshold"]) - bias), 1e-3)
                     for r in rows]
        ax.plot(t, ratio, color=tp.PALETTE[i], linewidth=0.6 if i == 2 else 0.9, alpha=0.6 if i == 2 else 0.9,
                label=label)
    ax.axhline(1.0, color=tp.FG, linestyle="--", linewidth=1.0)
    ax.text(t[-1], 1.05, "alarm threshold", ha="right", va="bottom", fontsize=9, color=tp.FG)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 40)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("test time (s)")
    ax.set_ylabel("score / threshold")
    ax.set_title("normal running, then three faults growing from nothing to full severity", fontsize=10,
                 color=tp.MUTED)
    ax.legend(loc="upper left")

    ax = fig.add_subplot(grid[1, 0])
    width = 0.2
    for i, (key, label) in enumerate(VIBRATION_DETECTORS):
        rates = []
        for fault in VIBRATION_FAULTS:
            row = next(r for r in summary if r["detector"] == key and r["condition"] == fault)
            rates.append(100.0 * float(row["alarm_rate"]))
        xs = [x + (i - 1.5) * width for x in range(len(VIBRATION_FAULTS))]
        ax.bar(xs, rates, width, color=tp.PALETTE[i], label=label)
        for x, v in zip(xs, rates):
            ax.text(x, v + 1, "%.0f" % v, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(VIBRATION_FAULTS)))
    ax.set_xticklabels(VIBRATION_FAULTS)
    ax.set_ylim(0, 135)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("frames in alarm (%)")
    false_alarm = {r["detector"]: 100.0 * float(r["alarm_rate"]) for r in summary if r["condition"] == "normal"}
    ax.set_title("alarm rate over each fault segment (false alarms: %.2f / %.2f / %.2f / %.2f%%)"
                 % (false_alarm["kmeans"], false_alarm["euclidean"], false_alarm["gaussian"], false_alarm["fullcov"]),
                 fontsize=9, color=tp.MUTED)
    ax.legend(fontsize=8, loc="upper center", ncol=2)

    ax = fig.add_subplot(grid[1, 1])
    for i, (key, label) in enumerate(VIBRATION_DETECTORS):
        sev = []
        for fault in VIBRATION_FAULTS:
            row = next(r for r in summary if r["detector"] == key and r["condition"] == fault)
            v = float(row["first_sustained_alarm_severity"])
            sev.append(v if v >= 0 else 1.05)
        xs = [x + (i - 1.5) * width for x in range(len(VIBRATION_FAULTS))]
        ax.bar(xs, sev, width, color=tp.PALETTE[i], label=label)
        for x, v in zip(xs, sev):
            ax.text(x, v + 0.02, "never" if v > 1.0 else "%.2f" % v, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(VIBRATION_FAULTS)))
    ax.set_xticklabels(VIBRATION_FAULTS)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("fault severity")
    ax.set_title("severity at the first sustained alarm (lower is earlier)", fontsize=10, color=tp.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, png)


ODT_SCENARIOS = [("photometric", "blur, black level, gain"), ("moved", "the same, moved one pixel")]
ODT_METHODS = [
    ("none", "no adaptation", 7, "--", "x"),
    ("head", "head only", 1, "-", "^"),
    ("bias", "biases only", 4, "-", "v"),
    ("bias_head", "biases + head", 3, "-", "D"),
    ("sparse", "sparse (4/16 channels) + head", 2, "-", "o"),
    ("last_two", "last two layers", 0, "-", "s"),
    ("all_bias_head", "all biases (through the residual) + head", 5, "--", "P"),
]


VIBRATION_SETS = [("logmel32", "log-mel, 32 bands"),
        ("logmel8", "log-mel, 8 bands"),
        ("bands", "QBandEnergies, 8 bands + centroid"),
        ("stats", "QTimeStats, 4 statistics"),
        ("bands+stats", "bands + statistics")]
VIBRATION_CONDITIONS = ["normal"] + VIBRATION_FAULTS


def vibration_condition_color(name):
    return tp.MUTED if name == "normal" else tp.PALETTE[VIBRATION_FAULTS.index(name) + 4]


def vibration_spans(values, times):
    """(value, start, end) for each run of equal values."""
    out = []
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((values[start], times[start], times[i - 1] + 0.04))
            start = i
    return out


def vibration_faults(out_dir, png):
    """The figure tinymind's examples/vibration_faults/plot.py draws: each
    feature set's predictions over one test machine's run, recall by fault
    severity, and balanced accuracy with and without the machine's baseline."""
    with open(os.path.join(out_dir, "vibration_faults.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "vibration_faults_summary.csv"), newline="") as f:
        summary = list(csv.DictReader(f))
    fleets = len({r["fleet"] for r in summary} - {"mean", "worst"})
    machine = rows[0]["machine"]
    run = [r for r in rows if r["machine"] == machine]
    t0 = float(run[0]["time_s"])
    t = [float(r["time_s"]) - t0 for r in run]

    tp.apply_style()
    fig = tp.plt.figure(figsize=(13, 9.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    fig.suptitle("tinymind-rs: vibration fault classification on machines it was not trained on",
                 fontsize=14, fontweight="bold")

    # 1) The truth and each set's prediction over one test machine's run,
    # with the machine's baseline subtracted.
    ax = fig.add_subplot(grid[0, :])
    lanes = [("true condition", [r["condition"] for r in run])]
    for key, label in VIBRATION_SETS:
        lanes.append((label, [r[key + "_baseline"] for r in run]))
    for lane, (label, values) in enumerate(lanes):
        y = len(lanes) - 1 - lane
        for name, a, b in vibration_spans(values, t):
            ax.broken_barh([(a, b - a)], (y - 0.38, 0.76), facecolors=vibration_condition_color(name), linewidth=0)
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels([label for label, _ in reversed(lanes)])
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("test time (s); each fault grows from nothing to full severity over its 60 s")
    ax.set_title("test machine %s, features less its baseline: the condition each frame was given" % machine,
                 fontsize=10, color=tp.MUTED)
    handles = [tp.plt.Rectangle((0, 0), 1, 1, color=vibration_condition_color(c)) for c in VIBRATION_CONDITIONS]
    ax.legend(handles, VIBRATION_CONDITIONS, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=9)

    # 2) Recall on the faults by severity, averaged over the three faults.
    ax = fig.add_subplot(grid[1, 0])
    centres = [12.5, 37.5, 62.5, 87.5]
    for i, (key, label) in enumerate(VIBRATION_SETS):
        recall = []
        for b in range(4):
            values = [float(r["recall"]) for r in summary
                      if r["fleet"] == "mean" and r["mode"] == "baseline" and r["set"] == key
                      and r["condition"] in VIBRATION_FAULTS and r["severity_bin"] == str(b)]
            recall.append(100.0 * sum(values) / len(values))
        ax.plot(centres, recall, color=tp.PALETTE[i], marker="o", linewidth=1.6, label=label)
    ax.set_xticks(centres)
    ax.set_xticklabels(["0-25%", "25-50%", "50-75%", "75-100%"])
    ax.set_xlabel("fault severity")
    ax.set_ylabel("fault frames classified correctly (%)")
    ax.set_ylim(0, 105)
    ax.set_title("recall on the three faults by severity, with the baseline (mean of %d fleets)" % fleets,
                 fontsize=10, color=tp.MUTED)
    ax.legend(fontsize=8, loc="lower right")

    # 3) Balanced accuracy with and without the machine's baseline.
    ax = fig.add_subplot(grid[1, 1])
    width = 0.38
    for m, (mode, label) in enumerate((("absolute", "features as computed"),
                                       ("baseline", "less the machine's baseline"))):
        values = []
        worst = []
        for key, _ in VIBRATION_SETS:
            pick = [r for r in summary if r["mode"] == mode and r["set"] == key and r["condition"] == "balanced"]
            values.append(100.0 * float(next(r for r in pick if r["fleet"] == "mean")["recall"]))
            worst.append(100.0 * float(next(r for r in pick if r["fleet"] == "worst")["recall"]))
        xs = [x + (m - 0.5) * width for x in range(len(VIBRATION_SETS))]
        ax.bar(xs, values, width, color=tp.PALETTE[m * 2], alpha=0.55 if m == 0 else 1.0, label=label)
        # The worst fleet, as a tick below the mean.
        ax.errorbar(xs, values, yerr=[[v - w for v, w in zip(values, worst)], [0] * len(values)], fmt="none",
                    ecolor=tp.FG, elinewidth=1.0, capsize=3)
        for x, v in zip(xs, values):
            ax.text(x, v + 1, "%.0f" % v, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(VIBRATION_SETS)))
    ax.set_xticklabels([key for key, _ in VIBRATION_SETS], fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("balanced accuracy (%)")
    ax.set_title("balanced accuracy, mean of %d fleets (whisker: worst fleet)" % fleets, fontsize=10,
                 color=tp.MUTED)
    ax.legend(fontsize=8, loc="upper center", ncol=2)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, png, show=False)


def on_device_training(out_dir, png):
    """The figure tinymind's examples/int8_on_device_training/plot.py draws:
    accuracy on the shifted test set and on the original one against labelled
    shots per class, for each method and both scenarios (mean and standard
    deviation over 10 draws of the shots)."""
    rows = {}
    with open(os.path.join(out_dir, "int8_on_device_training_summary.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["scenario"], r["method"], int(r["shots"]))] = (
                float(r["shifted_mean"]), float(r["shifted_sd"]), float(r["original_mean"]), float(r["original_sd"]))
    shots = sorted({k[2] for k in rows})

    tp.apply_style()
    fig, axes = tp.plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    fig.suptitle("tinymind-rs: training the int8 digits model on the device after its input shifts",
                 fontsize=14, fontweight="bold")
    for col, (scenario, what) in enumerate(ODT_SCENARIOS):
        for row, (index, domain) in enumerate(((0, "shifted"), (2, "original"))):
            ax = axes[row][col]
            for key, label, color, style, marker in ODT_METHODS:
                color = tp.PALETTE[color]
                ys = [rows[(scenario, key, k)][index] for k in shots]
                sd = [rows[(scenario, key, k)][index + 1] for k in shots]
                ax.plot(shots, ys, color=color, linestyle=style, marker=marker, markersize=6, label=label)
                ax.fill_between(shots, [y - d for y, d in zip(ys, sd)], [y + d for y, d in zip(ys, sd)],
                                color=color, alpha=0.12, linewidth=0)
            ax.set_xscale("log")
            ax.set_xticks(shots)
            ax.set_xticklabels([str(k) for k in shots])
            ax.minorticks_off()
            ax.set_ylim(0.0, 1.0)
            ax.set_ylabel(f"accuracy, {domain} test set")
            if row == 1:
                ax.set_xlabel("labelled shots per class")
            ax.set_title(f"{scenario} ({what}): {domain} digits", fontsize=10, color=tp.MUTED)
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(png)
    tp.plt.close(fig)


def onnx_digits_drift(out_dir, png, rolling_window=150):
    """The figure tinymind's examples/onnx_digits_int8/plot.py draws from the
    --drift CSVs: accuracy over the gain and offset grid, shipped against
    adapted, and rolling accuracy over a stream whose drift grows."""
    with open(os.path.join(out_dir, "onnx_digits_int8_drift.csv"), newline="") as f:
        grid = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    with open(os.path.join(out_dir, "onnx_digits_int8_drift_stream.csv"), newline="") as f:
        stream = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    gains = sorted({r["gain"] for r in grid}, reverse=True)
    offsets = sorted({r["offset"] for r in grid})
    cell = {(r["gain"], r["offset"]): r for r in grid}

    tp.apply_style()
    fig = tp.plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=(1, 1))
    fig.suptitle("test-time adaptation on the optical digits under a simulated sensor drift (x read as gain x + offset)",
                 fontsize=13, fontweight="bold")
    lo = min(min(r["shipped"] for r in grid), min(r["adapted_mean"] for r in grid))
    for col, (key, title) in enumerate((("shipped", "forward(): the model as shipped"),
                                        ("adapted_mean", "forward_adapted(), every frame observed (mean of 10 orders)"))):
        ax = fig.add_subplot(gs[0, col])
        mat = [[cell[(g, o)][key] * 100.0 for o in offsets] for g in gains]
        im = ax.imshow(mat, cmap="viridis", vmin=lo * 100.0, vmax=100.0, aspect="auto")
        for i, g in enumerate(gains):
            for j, o in enumerate(offsets):
                v = mat[i][j]
                ax.text(j, i, "%.1f" % v, ha="center", va="center", fontsize=10,
                        color="black" if v > (lo * 100.0 + 100.0) / 2.0 else "white")
        ax.set_xticks(range(len(offsets)))
        ax.set_xticklabels(["%+.2f" % o for o in offsets])
        ax.set_yticks(range(len(gains)))
        ax.set_yticklabels(["%.1f" % g for g in gains])
        ax.set_xlabel("offset")
        ax.set_ylabel("gain")
        ax.grid(False)
        ax.set_title("%s\naccuracy %%, worst %.1f%%" % (title, min(min(row) for row in mat)),
                     fontsize=10, color=tp.MUTED)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = fig.add_subplot(gs[1, :])
    n = len(stream)

    def rolling(key):
        xs, ys = [], []
        total = 0.0
        for i, r in enumerate(stream):
            total += r[key]
            if i >= rolling_window:
                total -= stream[i - rolling_window][key]
            if i >= rolling_window - 1:
                xs.append(i)
                ys.append(100.0 * total / rolling_window)
        return xs, ys

    for key, label, color in (("shipped", "forward() (shipped)", tp.PALETTE[3]),
                              ("adapted", "forward_adapted(), every frame observed", tp.PALETTE[0]),
                              ("quarter", "forward_adapted(), one frame in four observed", tp.PALETTE[2])):
        xs, ys = rolling(key)
        total = sum(r[key] for r in stream) / n
        ax.plot(xs, ys, label="%s: %.1f%% overall" % (label, 100.0 * total), color=color,
                linewidth=1.6 if key != "quarter" else 1.2, linestyle="-" if key != "quarter" else "--")
    ax.set_xlim(0, n - 1)
    ax.set_xlabel("test digit (stream position); the gain falls from %.1f to %.1f and the offset from %.2f to %.2f"
                  % (stream[0]["gain"], stream[-1]["gain"], stream[0]["offset"], stream[-1]["offset"]))
    ax.set_ylabel("accuracy over the last %d digits (%%)" % rolling_window)
    ax.set_title("a drift that grows over the stream", fontsize=10, color=tp.MUTED)
    ax.legend(loc="lower left")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, png, show=False)


def onnx_digits_uncertainty(out_dir, png):
    """The figure tinymind's examples/onnx_digits_int8/plot.py draws from the
    --uncertainty CSVs: AUROC of each score for wrong predictions under three
    drift conditions, and accuracy against the fraction of frames abstained
    on."""
    with open(os.path.join(out_dir, "onnx_digits_int8_uncertainty.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "onnx_digits_int8_uncertainty_curve.csv"), newline="") as f:
        curve = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    scores = (("max_softmax", "max-softmax"), ("margin", "logit margin"), ("temporal", "temporal (TCUQ-style)"))
    drifts = (("none", "no drift"), ("fixed", "fixed drift\n(gain 0.6, offset +0.10)"), ("episodes", "drift episodes"))
    cell = {(r["drift"], r["score"]): r for r in rows}

    tp.apply_style()
    fig, (ax1, ax2) = tp.plt.subplots(1, 2, figsize=(13, 5.4))
    fig.suptitle("flagging wrong predictions on a simulated camera stream of the optical test digits",
                 fontsize=13, fontweight="bold")
    width = 0.26
    for k, (key, label) in enumerate(scores):
        xs = [i + (k - 1) * width for i in range(len(drifts))]
        ys = [float(cell[(d, key)]["auroc_mean"]) for d, _ in drifts]
        es = [float(cell[(d, key)]["auroc_std"]) for d, _ in drifts]
        ax1.bar(xs, ys, width, yerr=es, label=label, color=tp.PALETTE[k], capsize=3, ecolor=tp.FG)
        for x, y in zip(xs, ys):
            ax1.text(x, y + 0.004, "%.3f" % y, ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(range(len(drifts)))
    ax1.set_xticklabels([name for _, name in drifts])
    lo = min(float(r["auroc_mean"]) for r in rows)
    ax1.set_ylim(lo - 0.05, 1.0)
    ax1.set_ylabel("AUROC for a wrong prediction (mean of 5 noise seeds)")
    ax1.set_title("each digit seen for 6 frames with pixel noise; combiner fitted on training digits",
                  fontsize=10, color=tp.MUTED)
    ax1.legend(loc="lower right")

    for k, (key, label) in enumerate(scores):
        ax2.plot([100.0 * r["abstain"] for r in curve], [100.0 * r[key] for r in curve], label=label,
                 color=tp.PALETTE[k], linewidth=1.6)
    ax2.set_xlabel("frames abstained on, least certain first (%)")
    ax2.set_ylabel("accuracy on the frames kept (%)")
    ax2.set_title("drift episodes, one noise seed", fontsize=10, color=tp.MUTED)
    ax2.legend(loc="lower right")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    tp.finish(fig, png, show=False)


def onnx_digits(out_dir, png):
    """The figure tinymind's examples/onnx_digits_int8/plot.py draws: the arena
    plan, the int8 model's confusion matrix and the logit error of the int8
    and 16x8 models against float activations."""
    import numpy as np

    with open(os.path.join(out_dir, "onnx_digits_int8_plan.csv"), newline="") as f:
        plan = [dict(r) for r in csv.DictReader(f)]
    for r in plan:
        for k in ("offset", "size", "first_layer", "last_layer"):
            r[k] = int(r[k])
    with open(os.path.join(out_dir, "onnx_digits_int8.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    mat = [[0] * 10 for _ in range(10)]
    for r in rows:
        mat[int(r["label"])][int(r["tinymind"])] += 1
    acc = sum(mat[i][i] for i in range(10)) / len(rows)
    agree = sum(r["tinymind"] == r["onnxruntime"] for r in rows)
    with open(os.path.join(out_dir, "onnx_digits_int8_summary.csv"), newline="") as f:
        summary = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}
    arena, unshared, layers = (int(summary[k]) for k in ("arena_bytes", "unshared_bytes", "layers"))
    with open(os.path.join(out_dir, "onnx_digits_int8_logits.csv"), newline="") as f:
        logits = list(csv.DictReader(f))

    tp.apply_style()
    fig = tp.plt.figure(figsize=(13, 10))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1.15, 1])
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    ax3 = fig.add_subplot(grid[1, :])
    fig.suptitle("tinymind-rs: a CNN generated from ONNX in one planned arena, 97% on optical digits",
                 fontsize=14, fontweight="bold")

    for i, r in enumerate(sorted(plan, key=lambda r: r["first_layer"])):
        x0 = r["first_layer"] - 0.42
        width = r["last_layer"] - r["first_layer"] + 0.84
        ax1.add_patch(tp.plt.Rectangle((x0, r["offset"]), width, r["size"],
                                       facecolor=tp.PALETTE[i % len(tp.PALETTE)],
                                       edgecolor=tp.BG, linewidth=1.2, alpha=0.9))
        ax1.text(x0 + width / 2, r["offset"] + r["size"] / 2,
                 "%s\n%d B" % (r["outputs"].replace(" + ", " then "), r["size"]),
                 ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax1.axhline(arena, color=tp.FG, linewidth=1.0, linestyle="--")
    ax1.text(layers - 0.45, arena, "arena %d B; one buffer per output would need %d B" % (arena, unshared),
             ha="right", va="bottom", fontsize=9, color=tp.FG)
    ax1.set_xlim(-0.6, layers - 0.4)
    ax1.set_ylim(0, arena * 1.12)
    ax1.set_xticks(range(layers))
    ax1.set_xlabel("layer (graph order); a box spans the layers its output is live for")
    ax1.set_ylabel("arena offset (bytes)")
    ax1.set_title("activation memory plan", fontsize=10, color=tp.MUTED)
    ax1.grid(axis="x", visible=False)

    im = ax2.imshow(mat, cmap="Blues")
    ax2.set_xticks(range(10))
    ax2.set_yticks(range(10))
    ax2.set_xlabel("predicted digit (int8)")
    ax2.set_ylabel("actual digit")
    vmax = max(max(r) for r in mat)
    for r in range(10):
        for c in range(10):
            if mat[r][c]:
                ax2.text(c, r, str(mat[r][c]), ha="center", va="center", fontsize=8, fontweight="bold",
                         color="white" if mat[r][c] > vmax / 2 else "#222")
    ax2.set_title("test confusion (acc %.3f; same class as ONNX Runtime on %d of %d)"
                  % (acc, agree, len(rows)), fontsize=10, color=tp.MUTED)
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    bins = np.logspace(-6, 0.5, 66)
    for key, label, color in (("int8", "int8 activations", tp.PALETTE[3]),
                              ("int16x8", "int16 activations (16x8)", tp.PALETTE[0])):
        err = np.array([abs(float(r[key]) - float(r["reference"])) for r in logits])
        ax3.hist(np.maximum(err, 1.1e-6), bins=bins, color=color, alpha=0.75,
                 label="%s: mean %.4f, max %.4f" % (label, err.mean(), err.max()))
    ax3.set_xscale("log")
    ax3.set_xlabel("|logit - logit with float activations| (same int8 weights; logits span about %.0f)"
                   % (max(float(r["reference"]) for r in logits) - min(float(r["reference"]) for r in logits)))
    ax3.set_ylabel("logits (%d digits x 10)" % (len(logits) // 10))
    ax3.set_title("activation precision: the 16x8 model's logits are %.0fx closer on average, for %.0f B of arena "
                  "instead of %d\n16x8 accuracy %.4f; same class as the float model on %d of %d digits (int8: %d)"
                  % (summary["mean_logit_error_int8"] / summary["mean_logit_error_16x8"],
                     summary["arena_bytes_16x8"], arena, summary["accuracy_16x8"],
                     summary["same_class_as_float_16x8"], len(rows), summary["same_class_as_float_int8"]),
                  fontsize=10, color=tp.MUTED)
    ax3.legend(loc="upper left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, png, show=False)


TFLITE_LAYERS = ["conv 3x3", "depthwise 3x3", "conv 1x1", "add", "max pool", "conv 3x3", "mean", "dense",
                 "softmax"]


def tflite_digits(out_dir, png):
    """The figure tinymind's examples/tflite_digits_int8/plot.py draws: the
    arena plan and the test confusion of the model generated from the .tflite
    file, whose every output equals TFLite Micro's."""
    with open(os.path.join(out_dir, "tflite_digits_int8_plan.csv"), newline="") as f:
        plan = [dict(r) for r in csv.DictReader(f)]
    for r in plan:
        for k in ("offset", "size", "first_layer", "last_layer"):
            r[k] = int(r[k])
    with open(os.path.join(out_dir, "tflite_digits_int8.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    mat = [[0] * 10 for _ in range(10)]
    for r in rows:
        mat[int(r["label"])][int(r["tinymind"])] += 1
    with open(os.path.join(out_dir, "tflite_digits_int8_summary.csv"), newline="") as f:
        summary = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}
    arena, unshared, layers = (int(summary[k]) for k in ("arena_bytes", "unshared_bytes", "layers"))
    matching = int(summary["digits_matching_tflm"])
    differing = int(summary["outputs_differing_from_tflm"])

    tp.apply_style()
    fig = tp.plt.figure(figsize=(14, 6.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.45, 1])
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    fig.suptitle("tinymind-rs: a Keras CNN from a .tflite file, %d of %d digits give TFLite Micro's exact "
                 "outputs, %.1f%% accurate, one %d-byte arena" % (matching, len(rows), 100 * summary["accuracy"],
                                                                 arena),
                 fontsize=14, fontweight="bold")

    for i, r in enumerate(sorted(plan, key=lambda r: r["first_layer"])):
        x0 = r["first_layer"] - 0.42
        width = r["last_layer"] - r["first_layer"] + 0.84
        ax1.add_patch(tp.plt.Rectangle((x0, r["offset"]), width, r["size"],
                                       facecolor=tp.PALETTE[i % len(tp.PALETTE)],
                                       edgecolor=tp.BG, linewidth=1.2, alpha=0.9))
        ax1.text(x0 + width / 2, r["offset"] + r["size"] / 2,
                 "%s\n%d B" % (r["outputs"].replace(" + ", " then "), r["size"]),
                 ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax1.axhline(arena, color=tp.FG, linewidth=1.0, linestyle="--")
    ax1.text(layers - 0.45, arena, "arena %d B; one buffer per output would need %d B" % (arena, unshared),
             ha="right", va="bottom", fontsize=9, color=tp.FG)
    ax1.set_xlim(-0.6, layers - 0.4)
    ax1.set_ylim(0, arena * 1.12)
    ax1.set_xticks(range(layers))
    ax1.set_xticklabels(TFLITE_LAYERS if len(TFLITE_LAYERS) == layers else range(layers), rotation=30,
                        ha="right")
    ax1.set_ylabel("arena offset (bytes)")
    ax1.set_title("activation memory plan (a box spans the layers its output is live for)",
                  fontsize=10, color=tp.MUTED)
    ax1.grid(axis="x", visible=False)

    im = ax2.imshow(mat, cmap="Blues")
    ax2.set_xticks(range(10))
    ax2.set_yticks(range(10))
    ax2.set_xlabel("predicted digit (tinymind-rs int8)")
    ax2.set_ylabel("actual digit")
    vmax = max(max(r) for r in mat)
    for r in range(10):
        for c in range(10):
            if mat[r][c]:
                ax2.text(c, r, str(mat[r][c]), ha="center", va="center", fontsize=8, fontweight="bold",
                         color="white" if mat[r][c] > vmax / 2 else "#222")
    ax2.set_title("test confusion (%d of %d outputs differ from TFLite Micro)" % (differing, 10 * len(rows)),
                  fontsize=10, color=tp.MUTED)
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    tp.finish(fig, png, show=False)


def tflite_mobilenet_v3(out_dir, png):
    """The figure tinymind's examples/tflite_mobilenet_v3_int8/plot.py draws:
    the test confusion of the MobileNetV3 generated from the .tflite file, and
    what its two squeeze-excite gates do per digit (each digit's mean gate
    minus that channel's mean over all digits)."""
    with open(os.path.join(out_dir, "tflite_mobilenet_v3_int8.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    mat = [[0] * 10 for _ in range(10)]
    for r in rows:
        mat[int(r["label"])][int(r["tinymind"])] += 1
    with open(os.path.join(out_dir, "tflite_mobilenet_v3_int8_summary.csv"), newline="") as f:
        summary = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}
    gates = {}
    with open(os.path.join(out_dir, "tflite_mobilenet_v3_int8_gates.csv"), newline="") as f:
        for r in csv.DictReader(f):
            g, d, c = int(r["gate"]), int(r["digit"]), int(r["channel"])
            gates.setdefault(g, {}).setdefault(d, {})[c] = float(r["mean"])
    heat = []
    for g in sorted(gates):
        channels = max(gates[g][0]) + 1
        heat.append([[gates[g][d][c] for c in range(channels)] for d in range(10)])

    tp.apply_style()
    fig = tp.plt.figure(figsize=(15, 7.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.55], height_ratios=[1, 1])
    ax_conf = fig.add_subplot(grid[:, 0])
    ax_gates = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]
    fig.suptitle("tinymind-rs: MobileNetV3 from a .tflite file: %d of %d digits give TFLite Micro's exact "
                 "outputs, %.1f%% accurate, %d-byte arena"
                 % (int(summary["digits_matching_tflm"]), len(rows), 100 * summary["accuracy"],
                    int(summary["arena_bytes"])),
                 fontsize=14, fontweight="bold")

    vmax = max(max(r) for r in mat)
    ax_conf.imshow(mat, cmap="Blues")
    ax_conf.set_xticks(range(10))
    ax_conf.set_yticks(range(10))
    ax_conf.set_xlabel("predicted digit (tinymind-rs int8)")
    ax_conf.set_ylabel("actual digit")
    for r in range(10):
        for c in range(10):
            if mat[r][c]:
                ax_conf.text(c, r, str(mat[r][c]), ha="center", va="center", fontsize=8, fontweight="bold",
                             color="white" if mat[r][c] > vmax / 2 else "#222")
    ax_conf.set_title("test confusion (%d of %d outputs differ from TFLite Micro)"
                      % (int(summary["outputs_differing_from_tflm"]), 10 * len(rows)), fontsize=10, color=tp.MUTED)
    ax_conf.grid(False)

    for ax, h, title in zip(ax_gates, heat, MNV3_GATE_TITLES):
        channels = len(h[0])
        means = [sum(h[d][c] for d in range(10)) / 10.0 for c in range(channels)]
        dev = [[h[d][c] - means[c] for c in range(channels)] for d in range(10)]
        span = max(abs(v) for row in dev for v in row)
        im = ax.imshow(dev, cmap="RdBu_r", vmin=-span, vmax=span, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(10))
        ax.set_ylabel("actual digit")
        ax.set_xlabel("channel")
        lo, hi = min(min(r) for r in h), max(max(r) for r in h)
        ax.set_title("squeeze-excite %s\nmean gate per digit %.2f to %.2f; shown: minus the channel's mean"
                     % (title, lo, hi), fontsize=10, color=tp.MUTED)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="gate - channel mean")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    tp.finish(fig, png, show=False)


def tflite_streaming(out_dir, png):
    """The figure tinymind's examples/tflite_streaming_int8/plot.py draws: the
    test recording's band energies, the fault probability step() gives frame
    by frame, and the memory step() needs against forward() over the whole
    window."""
    with open(os.path.join(out_dir, "tflite_streaming_int8.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "tflite_streaming_int8_summary.csv"), newline="") as f:
        summary = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}
    bands = sorted((k for k in rows[0] if k.startswith("band")), key=lambda k: int(k[4:]))
    t = [float(r["seconds"]) for r in rows]
    energy = [[int(r[b]) for r in rows] for b in bands]
    valid = [r for r in rows if r["valid"] == "1"]
    tv = [float(r["seconds"]) for r in valid]
    p = [int(r["fault_per256"]) / 256.0 for r in valid]
    sev = [int(r["severity_percent"]) / 100.0 for r in rows]
    differing = int(summary["step_outputs_differing"])

    tp.apply_style()
    fig = tp.plt.figure(figsize=(14, 7.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[1, 1.1])
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(grid[:, 1])
    fig.suptitle("tinymind-rs: a streaming int8 CNN from a .tflite file, one 20 ms frame per step(), every "
                 "output equal to TFLite Micro's (%d of %d differ)" % (differing, 2 * int(summary["windows"])),
                 fontsize=14, fontweight="bold")

    im = ax1.imshow(energy, aspect="auto", origin="lower", cmap="magma",
                    extent=(t[0], t[-1], -0.5, len(bands) - 0.5))
    ax1.set_ylabel("band (0-25 Hz ... 1575-1600 Hz)")
    ax1.set_title("test recording: int8 log band energies, 50 frames per second", fontsize=10, color=tp.MUTED)
    ax1.grid(False)
    fig.colorbar(im, ax=ax1, fraction=0.03, pad=0.01, label="int8")

    ax2.plot(t, sev, color=tp.PALETTE[2], linewidth=1.6, label="fault severity (truth)")
    ax2.plot(tv, p, color=tp.PALETTE[0], linewidth=1.2, label="fault probability from step()")
    ax2.axhline(0.5, color=tp.FG, linewidth=0.8, linestyle="--")
    held = summary["sustained_alarm_seconds"]
    if held >= 0:
        ax2.axvline(held, color=tp.PALETTE[3], linewidth=1.0, linestyle=":")
        ax2.text(held + 0.1, 0.06, "alarm held 0.5 s from %.2f s\n(severity %d%%)"
                 % (held, int(summary["sustained_alarm_severity"])), fontsize=9, color=tp.FG)
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("probability / severity")
    ax2.set_ylim(-0.03, 1.08)
    ax2.set_title("false alarms on %d of %d healthy windows; %d of %d faulty windows flagged"
                  % (summary["false_alarms"], summary["healthy_windows"], summary["detected"],
                     summary["faulty_windows"]), fontsize=10, color=tp.MUTED)
    ax2.legend(loc="upper left", fontsize=9)

    labels = ["forward()\nwhole window", "step()\none frame"]
    window, whole_arena = summary["window_bytes"], summary["whole_arena_bytes"]
    frame, stream_arena, state = summary["frame_bytes"], summary["stream_arena_bytes"], summary["state_bytes"]
    ax3.bar(labels, [window, frame], color=tp.PALETTE[1], label="input")
    ax3.bar(labels, [whole_arena, stream_arena], bottom=[window, frame], color=tp.PALETTE[0], label="arena (scratch)")
    ax3.bar(labels, [0, state], bottom=[window + whole_arena, frame + stream_arena], color=tp.PALETTE[4],
            label="state (kept between steps)")
    for x, total in enumerate([window + whole_arena, frame + stream_arena + state]):
        ax3.text(x, total, "%d B" % total, ha="center", va="bottom", fontsize=10, fontweight="bold", color=tp.FG)
    ax3.set_ylim(0, 1.3 * (window + whole_arena))
    ax3.set_ylabel("RAM (bytes)")
    ax3.set_title("RAM; both read the same %d bytes of weights" % summary["weight_bytes"],
                  fontsize=10, color=tp.MUTED)
    ax3.legend(fontsize=9, loc="upper right")
    ax3.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, png, show=False)


def tflite_fomo(out_dir, png, shown=12, side=32):
    """The figure tinymind's examples/tflite_fomo_digits_int8/plot.py draws:
    twelve test scenes with each digit's box and the detected centroids, and
    precision and recall over the score threshold."""
    with open(os.path.join(out_dir, "tflite_fomo_digits_int8_scenes.csv"), newline="") as f:
        pixels = {int(r["scene"]): [int(r["p%d" % p]) for p in range(side * side)] for r in csv.DictReader(f)}
    with open(os.path.join(out_dir, "tflite_fomo_digits_int8.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "tflite_fomo_digits_int8_thresholds.csv"), newline="") as f:
        curve = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]

    tp.apply_style()
    fig = tp.plt.figure(figsize=(14, 7.2))
    grid = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 0.15, 2.4])
    fig.suptitle("FOMO with tinymind-rs: digits found as centroids in 32 x 32 scenes, every output equal to TFLM's",
                 fontsize=14, fontweight="bold")
    for k in range(shown):
        ax = fig.add_subplot(grid[k // 4, k % 4])
        img = [pixels[k][r * side:(r + 1) * side] for r in range(side)]
        ax.imshow(img, cmap="gray", vmin=0, vmax=16, extent=(0, side, side, 0))
        for r in rows:
            if int(r["scene"]) != k:
                continue
            y, x = float(r["y_px"]), float(r["x_px"])
            if r["kind"] == "truth":
                ax.add_patch(tp.plt.Rectangle((x - 4, y - 4), 8, 8, fill=False, edgecolor=tp.MUTED,
                                              linewidth=1.0, linestyle="--"))
            else:
                good = r["matched"] == "1"
                color = tp.PALETTE[2] if good else tp.PALETTE[3]
                ax.plot(x, y, "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=0.8)
                ax.text(x + 2.2, y - 2.2, r["class"], color=color, fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    ax = fig.add_subplot(grid[:, 5])
    ax.plot([c["threshold"] for c in curve], [c["precision"] for c in curve], label="precision",
            color=tp.PALETTE[0])
    ax.plot([c["threshold"] for c in curve], [c["recall"] for c in curve], label="recall", color=tp.PALETTE[1])
    ax.axvline(0.5, color=tp.MUTED, linewidth=1.0, linestyle="--")
    ax.set_xlabel("score threshold (probability)")
    ax.set_ylim(0.9, 1.0)
    ax.set_xlim(0, 1)
    ax.set_title("over all test scenes", fontsize=10, color=tp.MUTED)
    ax.legend(loc="lower left")
    fig.text(0.02, 0.02, "dashed box: a digit; dot: a detection's centroid and class "
             "(green right, red wrong), threshold 0.5", fontsize=9, color=tp.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    tp.finish(fig, png, show=False)


def tflite_autoencoder(out_dir, png, shown=3):
    """The figure tinymind's examples/tflite_autoencoder_digits_int8/plot.py
    draws: images and the model's copies, the score distributions with the
    alarm threshold, the AUROC of each detector, and the alarm rate over a
    stream."""
    sets = ("normal digit", "unseen digit", "lost columns", "inverted patch", "pixel noise")
    detectors = ("autoencoder", "full Gaussian", "diagonal Gaussian")
    name = "tflite_autoencoder_digits_int8"

    def rows(suffix):
        with open(os.path.join(out_dir, name + suffix + ".csv"), newline="") as f:
            return list(csv.DictReader(f))

    images = {(r["set"], int(r["image"]), r["kind"]): r for r in rows("_images")}
    scores = rows("_scores")
    summary = {(r["detector"], r["set"]): float(r["auroc"]) for r in rows("")}
    stream = rows("_stream")

    tp.apply_style()
    fig = tp.plt.figure(figsize=(15, 8.6))
    fig.suptitle("Int8 autoencoder with tinymind-rs, trained on digits 0 to 4: what it cannot copy is an anomaly",
                 fontsize=14, fontweight="bold")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], left=0.07, right=0.98, top=0.88, bottom=0.08, wspace=0.16)
    grid = outer[0].subgridspec(len(sets), 2 * shown, wspace=0.08, hspace=0.32)
    for s, set_name in enumerate(sets):
        for k in range(shown):
            for half, kind in enumerate(("input", "output")):
                r = images[(set_name, k, kind)]
                ax = fig.add_subplot(grid[s, 2 * k + half])
                ax.imshow([[float(r["p%d" % (8 * y + x)]) for x in range(8)] for y in range(8)],
                          cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if s == 0:
                    ax.set_title(kind, fontsize=9, color=tp.MUTED)
                if half == 1:
                    ax.set_xlabel("error %.0f" % float(r["score_steps"]), fontsize=9)
                if k == 0 and half == 0:
                    ax.set_ylabel(set_name, fontsize=10)

    right = outer[1].subgridspec(3, 1, height_ratios=[1.15, 1.0, 0.8], hspace=0.62)
    ax = fig.add_subplot(right[0])
    edges = [2 * i for i in range(61)]
    for s, set_name in enumerate(sets):
        values = [min(float(r["score_steps"]), 119.9) for r in scores if r["set"] == set_name]
        ax.hist(values, bins=edges, histtype="step", linewidth=1.8, color=tp.PALETTE[(2, 3, 1, 4, 0)[s]],
                label=set_name)
    threshold = float(stream[0]["threshold_steps"])
    ax.set_ylim(0, 1.18 * ax.get_ylim()[1])
    ax.axvline(threshold, color=tp.FG, linestyle="--", linewidth=1.2)
    ax.annotate("alarm above %.1f" % threshold, (threshold, 0.93 * ax.get_ylim()[1]), xytext=(-5, 0),
                textcoords="offset points", ha="right", fontsize=9, color=tp.FG)
    ax.set_xlim(0, 120)
    ax.set_xlabel("reconstruction error (int8 output steps)")
    ax.set_ylabel("images")
    ax.legend(fontsize=8, loc="upper right")

    ax = fig.add_subplot(right[1])
    width = 0.26
    for d, detector in enumerate(detectors):
        xs = [i + (d - 1) * width for i in range(4)]
        ys = [summary[(detector, s)] for s in sets[1:]]
        ax.bar(xs, ys, width=width * 0.92, color=tp.PALETTE[(2, 0, 7)[d]], label=detector)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.008, "%.2f" % y, ha="center", fontsize=8, color=tp.FG)
    ax.set_xticks(range(4))
    ax.set_xticklabels(sets[1:])
    ax.set_ylim(0.5, 1.06)
    ax.set_ylabel("AUROC")
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)

    ax = fig.add_subplot(right[2])
    ax.axvspan(200, 400, color=tp.PALETTE[3], alpha=0.15, linewidth=0)
    ax.plot([int(r["frame"]) for r in stream], [100 * float(r["rate"]) for r in stream], color=tp.PALETTE[2])
    ax.text(300, 8, "unseen digits", ha="center", fontsize=9, color=tp.FG)
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 100)
    ax.set_xlabel("frame of a stream")
    ax.set_ylabel("alarm rate (%)")
    tp.finish(fig, png, show=False)


def tflite_ecg(out_dir, png):
    """The first ventricular beat the model names beside the person's usual one,
    the scores of the 60 beats, and how the model names all 49,650 test beats.
    (tinymind's plot.py draws its cross-validation in the middle, which this
    port does not run; the counts on the right are its test_results.csv.)"""
    name = "tflite_ecg_int8"
    classes = ("N", "S", "V")
    rate, before = 120.0, 40            # samples per second, samples before the beat
    millivolts = 2.0 / 255 * 3.0        # per int8 step: the input's scale is 2 / 255, and 1 is 3 mV
    with open(os.path.join(out_dir, name + ".csv"), newline="") as f:
        beats = list(csv.DictReader(f))
    with open(os.path.join(out_dir, name + "_signals.csv"), newline="") as f:
        signals = list(csv.DictReader(f))
    with open(os.path.join(TINYMIND_DIR, "examples", name, "test_results.csv"), newline="") as f:
        test = [r for r in csv.DictReader(f) if r["kind"] == "int8"]

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.1, 1.5, 0.95]})
    fig.suptitle("Heartbeats in three classes with tinymind-rs: every int8 output equal to TFLite Micro's",
                 fontsize=14, fontweight="bold")

    beat = next(r for r in beats if r["true_class"] == "V" and r["named_class"] == "V")
    mine = [r for r in signals if r["beat"] == beat["beat"]]
    t = [1000.0 * (int(r["sample"]) - before) / rate for r in mine]
    signal = [millivolts * int(r["signal_q"]) for r in mine]
    usual = [millivolts * (int(r["signal_q"]) - int(r["less_usual_q"])) for r in mine]
    ax1.plot(t, usual, color=tp.PALETTE[0], label="usual beat (running average)")
    ax1.plot(t, signal, color=tp.PALETTE[1], label="this beat (V)")
    ax1.fill_between(t, usual, signal, color=tp.PALETTE[1], alpha=0.18, label="difference, one of the inputs")
    ax1.set_ylim(min(signal + usual) - 0.2, max(signal + usual) + 1.1)
    ax1.set_xlabel("time around the beat (ms)")
    ax1.set_ylabel("millivolts")
    ax1.set_title("beat %s, recording %s" % (beat["beat"], beat["recording"]), fontsize=10, color=tp.MUTED)
    ax1.legend(fontsize=9, loc="upper left")

    for g, true in enumerate(classes):
        group = [r for r in beats if r["true_class"] == true]
        x = [g * (len(group) + 2) + i for i in range(len(group))]
        bottom = [0.0] * len(group)
        for k, c in enumerate(classes):
            scores = [int(r[c + "_per256"]) / 256 for r in group]
            ax2.bar(x, scores, bottom=bottom, width=0.9, color=tp.PALETTE[k], label="score of " + c if g == 0 else None)
            bottom = [a + b for a, b in zip(bottom, scores)]
        right = sum(r["named_class"] == true for r in group)
        ax2.text(sum(x) / len(x), 1.02, "true class %s\n%d of %d named %s" % (true, right, len(group), true),
                 ha="center", va="bottom", fontsize=9, color=tp.FG)
    ax2.set_xticks([])
    ax2.set_ylim(0, 1.32)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax2.set_ylabel("score")
    ax2.set_title("the 60 committed beats", fontsize=10, color=tp.MUTED)
    ax2.legend(fontsize=9, loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.02))
    ax2.grid(axis="x", visible=False)

    counts = [[sum(int(r["%s_as_%s" % (a, b)]) for r in test) for b in classes] for a in classes]
    share = [[100.0 * v / sum(row) for v in row] for row in counts]
    ax3.imshow(share, cmap="Blues", vmin=0, vmax=100)
    ax3.set_xticks(range(3), classes)
    ax3.set_yticks(range(3), classes)
    ax3.set_xlabel("named")
    ax3.set_ylabel("true class")
    ax3.grid(False)
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, "{:.1f}%\n{:,}".format(share[i][j], counts[i][j]), ha="center", va="center", fontsize=11,
                     color="white" if share[i][j] > 50 else "black")
    ax3.set_title("{:,} beats of 22 new people".format(sum(map(sum, counts))), fontsize=10, color=tp.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, png, show=False)


def tflite_eegnet(out_dir, png, shown=0):
    """One trial's EEG, the scores of the 20 trials with the electrodes
    combined first, and the memory the two layer orders need. (tinymind's
    plot.py draws the accuracy of its cross-validation, which this port does
    not run.)"""
    samples, electrodes, step_uv = 107, 38, 50 * 10 / 255
    name = "tflite_eegnet_int8"
    classes = ("left fist", "right fist", "rest", "feet")
    with open(os.path.join(out_dir, name + ".csv"), newline="") as f:
        trials = list(csv.DictReader(f))
    with open(os.path.join(out_dir, name + "_summary.csv"), newline="") as f:
        summary = {r["metric"]: int(r["value"]) for r in csv.DictReader(f)}
    with open(os.path.join(ROOT, "data", "eeg_trials.bin"), "rb") as f:
        data = f.read()[shown * samples * electrodes:(shown + 1) * samples * electrodes]
    eeg = [[(v - 256 if v > 127 else v) for v in data[t * electrodes:(t + 1) * electrodes]] for t in range(samples)]

    tp.apply_style()
    fig, (ax1, ax2, ax3) = tp.plt.subplots(1, 3, figsize=(15, 6.6), gridspec_kw={"width_ratios": [1.35, 1.15, 0.8]})
    fig.suptitle("EEGNet with tinymind-rs: which movement was imagined, every int8 output equal to TFLite Micro's",
                 fontsize=14, fontweight="bold")

    # The input grid is 10/255 per step around -1, and the model's input is the
    # signal in units of 50 microvolts.
    seconds = [t * 3 / 160 for t in range(samples)]
    gap = 60
    for e in range(electrodes):
        ax1.plot(seconds, [(eeg[t][e] + 1) * step_uv - gap * e for t in range(samples)],
                 color=tp.PALETTE[0], linewidth=0.8)
    ax1.set_yticks([-gap * e for e in range(0, electrodes, 5)], [str(e + 1) for e in range(0, electrodes, 5)])
    ax1.set_xlim(0, seconds[-1])
    ax1.set_ylim(-gap * (electrodes + 0.5), 2.5 * gap)
    ax1.set_xlabel("seconds after the cue")
    ax1.set_ylabel("electrode (%d uV apart)" % gap)
    ax1.set_title("trial %d: person %s, %s" % (shown, trials[shown]["subject"], trials[shown]["true_class"]),
                  fontsize=10, color=tp.MUTED)
    ax1.grid(False)

    scores = [[int(r[c]) / 256 for c in ("left_per256", "right_per256", "rest_per256", "feet_per256")] for r in trials]
    image = ax2.imshow(scores, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for t, r in enumerate(trials):
        true = classes.index(r["true_class"])
        ax2.add_patch(tp.plt.Rectangle((true - 0.5, t - 0.5), 1, 1, fill=False, edgecolor=tp.PALETTE[1], linewidth=1.8))
        for c in range(4):
            ax2.text(c, t, "%.2f" % scores[t][c], ha="center", va="center", fontsize=8,
                     color="white" if scores[t][c] > 0.5 else "black")
    ax2.set_xticks(range(4), classes)
    ax2.set_yticks(range(len(trials)), ["%d" % t for t in range(len(trials))], fontsize=8)
    ax2.set_ylabel("trial")
    ax2.set_title("scores, electrodes first (box: the true class)", fontsize=10, color=tp.MUTED)
    ax2.grid(False)
    fig.colorbar(image, ax=ax2, fraction=0.04, pad=0.02)

    arenas = [summary["published_arena_bytes"], summary["swapped_arena_bytes"]]
    given = summary["input_bytes"]
    labels = ["published\norder", "electrodes\nfirst"]
    ax3.bar(labels, [given, given], color=tp.PALETTE[1], label="input (one trial)")
    ax3.bar(labels, arenas, bottom=[given, given], color=tp.PALETTE[0], label="arena")
    for x, arena in enumerate(arenas):
        ax3.text(x, given + arena + 400, "{:,} B".format(given + arena), ha="center", va="bottom", fontsize=10,
                 fontweight="bold", color=tp.FG)
    ax3.set_ylim(0, 1.25 * (given + arenas[0]))
    ax3.set_ylabel("RAM (bytes)")
    ax3.set_title("one network, two layer orders", fontsize=10, color=tp.MUTED)
    ax3.legend(fontsize=9, loc="upper right")
    ax3.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tp.finish(fig, png, show=False)


def tflite_micro_speech(out_dir, png):
    """The figure tinymind's examples/tflite_micro_speech_int8/plot.py draws:
    the front end's int8 features for TFLite Micro's four recordings, and the
    keyword model's scores along a five-second stream of all four."""
    recordings = ("yes", "no", "silence", "noise")
    classes = ("silence", "unknown", "yes", "no")
    segments = ("silence", "yes", "noise", "no", "silence")
    with open(os.path.join(out_dir, "tflite_micro_speech_int8_features.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "tflite_micro_speech_int8_stream.csv"), newline="") as f:
        stream = list(csv.DictReader(f))

    tp.apply_style()
    fig = tp.plt.figure(figsize=(14, 8.2))
    grid = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], width_ratios=[1, 1, 1, 1, 0.05])
    fig.suptitle("micro_speech with tinymind-rs: TFLite Micro's front end and keyword model, every value bit-exact",
                 fontsize=14, fontweight="bold")

    for k, name in enumerate(recordings):
        ax = fig.add_subplot(grid[0, k])
        mat = [[int(r["f%d" % c]) for r in rows if r["recording"] == name] for c in range(40)]
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="magma", vmin=-128, vmax=127)
        ax.set_title('"%s" (1 s, 49 frames)' % name, fontsize=11)
        ax.set_xlabel("frame (20 ms)")
        if k == 0:
            ax.set_ylabel("mel channel")
        ax.grid(False)
    fig.colorbar(im, cax=fig.add_subplot(grid[0, 4]), label="int8 feature")

    ax = fig.add_subplot(grid[1, :4])
    t = [float(r["end_s"]) for r in stream]
    for k, seg in enumerate(segments):
        ax.axvspan(k, k + 1, color=tp.GRID, alpha=0.35 if k % 2 == 0 else 0.15, linewidth=0)
        ax.text(k + 0.5, 1.02, seg, ha="center", va="bottom", fontsize=10, color=tp.MUTED,
                transform=ax.get_xaxis_transform())
    for c, name in enumerate(classes):
        ax.plot(t, [int(r[name]) / 256.0 for r in stream], label=name, color=tp.PALETTE[c])
    ax.set_xlim(0, 5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("time at the end of the scored second (s)")
    ax.set_ylabel("score (softmax)")
    ax.set_title("one front end over a 5 s stream, the model on the last second every 40 ms (%d windows)"
                 % len(stream), fontsize=10, color=tp.MUTED, pad=22)
    ax.legend(loc="center left", bbox_to_anchor=(1.005, 0.5))

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    tp.finish(fig, png, show=False)


def main():
    if not all(os.path.exists(p) for p in (XOR, IRIS, DIGITS, ENERGY, ANOMALY, GBDT, STATE_SPACE, MIXED_PRECISION, TINY_GENERATE, ELMAN, GRU_XOR, SINUSOID, SINUSOID_FLOAT, MAZE, DQN_MAZE, HAR, AIRQ, GAS,
                                           LOGMEL, VIBRATION, VIBRATION_FAULT_CLASSES, ONNX_DIGITS, TFLITE_DIGITS,
                                           TFLITE_MNV3, TFLITE_STREAMING, TFLITE_FOMO, TFLITE_MICRO_SPEECH,
                                           ON_DEVICE_TRAINING)):
        sys.exit("build first: cargo build --release --examples --features std")
    os.makedirs(OUT, exist_ok=True)
    for fmt, label, slug in FORMATS:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([XOR, "--format", fmt, tmp], check=True, stdout=subprocess.DEVNULL)
            for kind, fn in (("learning_curve", learning_curve),
                             ("decision_surface", decision_surface)):
                csv = os.path.join(tmp, "xor_training.csv" if kind == "learning_curve"
                                   else "xor_decision_surface.csv")
                png = os.path.join(OUT, "xor_%s_%s.png" % (slug, kind))
                fn(csv, label, png)
                print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([IRIS, tmp, os.path.join(ROOT, "data", "iris.data")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "iris_classifier.png")
        iris(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([DIGITS, tmp, os.path.join(ROOT, "data")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "optical_digits.png")
        grid_png = os.path.join(OUT, "optical_digits_grid.png")
        digits(tmp, png, grid_png)
        print("wrote", os.path.relpath(png, ROOT))
        print("wrote", os.path.relpath(grid_png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ENERGY, tmp, os.path.join(ROOT, "data", "ENB2012_data.csv")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "energy_regression.png")
        energy(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ANOMALY, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "anomaly_scores.png")
        anomaly(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([GBDT, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "gbdt_regions.png")
        gbdt(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([STATE_SPACE, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "state_space_int8.png")
        state_space(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    for name in TRANSFORMERS + ["mixed_precision_mlp_int8_qformat"]:
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(ROOT, "target", "release", "examples", name)
            subprocess.run([exe, tmp], check=True, stdout=subprocess.DEVNULL)
            png = os.path.join(OUT, name + ".png")
            transformer_parity(tmp, name, png)
            print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TINY_GENERATE, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tiny_generate_int8.png")
        tiny_generate(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ELMAN, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "elman_temporal_xor.png")
        elman(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ELMAN_VOWELS, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "elman_vowels.png")
        vowels(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([GRU_XOR, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "gru_xor.png")
        gru_xor(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    for exe, plot, name in ((SINUSOID, sinusoid, "lstm_sinusoid"),
                            (SINUSOID_FLOAT, sinusoid_float, "lstm_sinusoid_float")):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([exe, tmp], check=True, stdout=subprocess.DEVNULL)
            png = os.path.join(OUT, name + ".png")
            plot(tmp, png)
            print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([MAZE, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "maze_paths.png")
        maze(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([DQN_MAZE, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "dqn_maze_paths.png")
        maze(tmp, png, "dqn_maze",
             "tinymind-rs: a deep Q-network finds the way out of a six-room maze (Q16.16)")
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([HAR, tmp, os.path.join(tmp, "har.csv")], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "har_activity.png")
        har(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([AIRQ, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "air_quality.png")
        air_quality(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([GAS, tmp], check=True, stdout=subprocess.DEVNULL)
        for name, fn in (("gas_drift.png", gas_drift), ("gas_adapt.png", gas_adapt)):
            png = os.path.join(OUT, name)
            fn(tmp, png)
            print("wrote", os.path.relpath(png, ROOT))
    for exe, name, fn in ((LOGMEL, "logmel_vibration.png", logmel),
                          (VIBRATION, "vibration_anomaly.png", vibration),
                          (VIBRATION_FAULT_CLASSES, "vibration_faults.png", vibration_faults)):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([exe, tmp], check=True, stdout=subprocess.DEVNULL)
            png = os.path.join(OUT, name)
            fn(tmp, png)
            print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ONNX_DIGITS, tmp, os.path.join(ROOT, "data", "optdigits.tes")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "onnx_digits_int8.png")
        onnx_digits(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ONNX_DIGITS, "--drift", tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "onnx_digits_int8_drift.png")
        onnx_digits_drift(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ONNX_DIGITS, "--uncertainty", tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "onnx_digits_int8_uncertainty.png")
        onnx_digits_uncertainty(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TFLITE_DIGITS, tmp, os.path.join(ROOT, "data", "optdigits.tes")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tflite_digits_int8.png")
        tflite_digits(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TFLITE_MNV3, tmp, os.path.join(ROOT, "data", "optdigits.tes")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tflite_mobilenet_v3_int8.png")
        tflite_mobilenet_v3(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TFLITE_STREAMING, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tflite_streaming_int8.png")
        tflite_streaming(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TFLITE_FOMO, tmp, os.path.join(ROOT, "data", "optdigits.tes")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tflite_fomo_digits_int8.png")
        tflite_fomo(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TFLITE_AUTOENCODER, tmp, os.path.join(ROOT, "data", "optdigits.tra"),
                        os.path.join(ROOT, "data", "optdigits.tes")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tflite_autoencoder_digits_int8.png")
        tflite_autoencoder(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TFLITE_ECG, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tflite_ecg_int8.png")
        tflite_ecg(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TFLITE_EEGNET, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tflite_eegnet_int8.png")
        tflite_eegnet(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([TFLITE_MICRO_SPEECH, tmp, os.path.join(ROOT, "data")],
                       check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "tflite_micro_speech_int8.png")
        tflite_micro_speech(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        # The whole experiment: about two minutes.
        subprocess.run([ON_DEVICE_TRAINING, tmp], check=True, stdout=subprocess.DEVNULL)
        png = os.path.join(OUT, "int8_on_device_training.png")
        on_device_training(tmp, png)
        print("wrote", os.path.relpath(png, ROOT))


if __name__ == "__main__":
    main()
