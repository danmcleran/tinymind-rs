"""The ONNX and TFLite importers as commands: what a good model, a damaged one, a missing one and
one of the wrong kind print, that the options reach the module, and that a weight blob written for
existing code is the module's own. Run by scripts/compare/onnx.sh."""

import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.path.join(ROOT, "tools/import_onnx/tinymind_import_onnx.py")
TFLITE = os.path.join(ROOT, "tools/import_tflite/tinymind_import_tflite.py")
CNN = os.path.join(ROOT, "tools/import_onnx/models/cnn.onnx")
LAYOUT = os.path.join(ROOT, "tools/import_onnx/models/layout.onnx")
DIGITS = os.path.join(ROOT, "data/digits_int8.tflite")

failures = 0


def check(what, ok, run):
    global failures
    if not ok:
        failures += 1
        print(f"FAIL {what}: exit {run.returncode}\n{run.stdout}{run.stderr}")


def command(*args):
    return subprocess.run([sys.executable, "-I", *args], capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "m.rs")

        def accepted(what, tool, model, *options, contains):
            run = command(tool, model, out, "m", *options)
            check(what, run.returncode == 0 and contains in open(out).read(), run)
            return open(out).read()

        def refused(what, tool, model, *options, message):
            run = command(tool, model, out, "m", *options)
            one_line = run.stderr.startswith("error: ") and run.stderr.count("\n") == 1
            check(what, run.returncode != 0 and one_line and message in run.stderr, run)

        accepted("ONNX", ONNX, CNN, contains="pub fn forward(input: &Input) -> Output")
        accepted("ONNX, arena", ONNX, LAYOUT, "--arena", contains="arena: &mut Arena")
        accepted("ONNX, 16x8", ONNX, CNN, "--activation-bits", "16", contains="int16x8")
        accepted("ONNX, uncertainty", ONNX, CNN, "--uncertainty", contains="fn model_uncertainty")
        accepted("TFLite", TFLITE, DIGITS, contains="arena: &mut Arena")
        accepted("TFLite, no arena", TFLITE, DIGITS, "--no-arena",
                 contains="pub fn forward(input: &Input) -> Output")
        refused("ONNX, an operator that needs the arena", ONNX, LAYOUT, message="arena")

        for kind, tool, model in (("ONNX", ONNX, CNN), ("TFLite", TFLITE, DIGITS)):
            cut = os.path.join(tmp, "cut")
            whole = open(model, "rb").read()
            with open(cut, "wb") as f:
                f.write(whole[:len(whole) // 2])
            refused(f"{kind}, half a file", tool, cut, message="not a complete")
            refused(f"{kind}, no file", tool, os.path.join(tmp, "none"), message="No such file")

            arena = ["--arena"] if tool == ONNX else []
            module = accepted(f"{kind}, weight blob", tool, model, "--weights-blob", *arena,
                              contains="LAYOUT_HASH")
            layout = module.split("LAYOUT_HASH: u32 = ")[1].split(";")[0]
            again = os.path.join(tmp, "again.bin")
            run = command(tool, model, out, "m", "--blob-for", layout, "--blob", again)
            blob = open(os.path.join(tmp, "m.bin"), "rb").read()
            check(f"{kind}, --blob-for", run.returncode == 0 and open(again, "rb").read() == blob, run)
            refused(f"{kind}, --blob-for another layout", tool, model, "--blob-for", "0x1",
                    message="0x")
    print("command lines: " + ("ok" if failures == 0 else f"{failures} failures"))
    return failures != 0


if __name__ == "__main__":
    sys.exit(main())
