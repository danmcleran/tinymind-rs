"""The ONNX and TFLite importers as commands: what a good model, a damaged one, a missing one and
one of the wrong kind print, that a message names the options as they are typed, what a mistake in
an importer and a missing Python package print, that the options reach the module, and that a weight blob written for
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
        refused("ONNX, an operator that needs the arena", ONNX, LAYOUT, message="needs --arena")
        refused("ONNX, a blob without the arena", ONNX, CNN, "--weights-blob", message=": --weights-blob needs --arena")
        refused("ONNX, 16x8 of other layers", ONNX, LAYOUT, "--arena", "--activation-bits", "16",
                message="--activation-bits 16 does not cover ")
        import onnx
        open_sizes = onnx.load(CNN)
        for dim, name in zip(open_sizes.graph.input[0].type.tensor_type.shape.dim[2:], ("height", "width")):
            dim.dim_param = name
        open_model = os.path.join(tmp, "open.onnx")
        onnx.save(open_sizes, open_model)
        refused("ONNX, an input without fixed sizes", ONNX, open_model, message="height, width]; a module needs fixed sizes")
        refused("TFLite, a blob without the arena", TFLITE, DIGITS, "--no-arena", "--weights-blob",
                message=": --weights-blob needs the arena (run it without --no-arena)")
        refused("TFLite, a stage of one layer", TFLITE, DIGITS, "--row-stream", "1",
                message=": --row-stream takes a layer count of at least 2, not 1")
        refused("TFLite, no map of classes", TFLITE, DIGITS, "--fomo", "2", message=": --fomo needs ")

        # Importers that stop: one whose own check fails, and one without a package that it needs.
        for what, statement, message in (
                ("a mistake in the importer", "raise AssertionError('add1: operand 0')",
                 "the importer failed on this model (AssertionError: add1: operand 0). That is a mistake in the "
                 "importer, not in the model: please report it"),
                ("a missing package", "import no_such_package",
                 "the importer needs the Python package no_such_package, which this Python does not have")):
            stops = os.path.join(tmp, "stops.py")
            with open(stops, "w") as f:
                f.write(f"import sys\nsys.path.insert(0, {os.path.dirname(ONNX)!r})\nimport command_line\n"
                        f"def main():\n    {statement}\ncommand_line.run(main, 'TFLite')\n")
            refused(what, stops, DIGITS, message=message)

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
