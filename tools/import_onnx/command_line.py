"""The command line that the ONNX and TFLite importers share: the options that shape the
generated module, and errors that end the command with one line instead of a traceback."""

from __future__ import annotations

import argparse
import os
import struct
import sys


def add_module_options(ap: argparse.ArgumentParser) -> None:
    """The three arguments and the options that both importers take."""
    ap.add_argument("model", help="the model to import")
    ap.add_argument("output", help="the Rust module to write")
    ap.add_argument("name", help="the module's name, for its header")
    ap.add_argument("--int4-dense", action="store_true", help="requantize dense layers to packed int4")
    ap.add_argument("--int4-conv", action="store_true", help="requantize convolutions to packed int4")
    ap.add_argument("--palette-bits", type=int, default=None,
                    help="store the weight layers as BITS-bit indices into int8 value tables (1 to 7), "
                         "clustering each output channel's codes when they take more values")
    ap.add_argument("--palette-per-tensor", action="store_true",
                    help="with --palette-bits, one value table per layer instead of one per output channel")
    ap.add_argument("--weights-blob", action="store_true",
                    help="keep no trained value in the module: it binds them at run time from a weight blob, "
                         "written to --blob")
    ap.add_argument("--blob", default=None,
                    help="weight blob file (default: the module's path with the extension .bin)")
    ap.add_argument("--blob-for", default=None, metavar="HASH",
                    help="write only the weight blob, for code generated with --weights-blob whose "
                         "LAYOUT_HASH is HASH (refused when this model's architecture differs)")
    ap.add_argument("--model-version", type=lambda v: int(v, 0), default=0,
                    help="the model version stored in the blob's header")
    ap.add_argument("--train", action="append", default=None, metavar="LAYER=WHAT",
                    help="train LAYER on the device: WHAT is bias, weights, or a comma-separated list of output "
                         "channels (their weights and every bias); the module then has a backward(). Repeatable")
    ap.add_argument("--train-value-type", default="float", metavar="TYPE",
                    help="the type backward() computes deltas in: float (default), double, or qI.F, a signed "
                         "fixed-point QValue of 16 or 32 bits such as q12.20 (no floating point on the target)")
    ap.add_argument("--adapt", action="append", default=None, metavar="LAYER[,LAYER...]",
                    help="adapt these convolution or depthwise layers at test time (tinymind::int8::QTtaAdapter): "
                         "the module then has calibrate(), init_adaptation() and forward_adapted(). Repeatable")
    ap.add_argument("--adapt-pixel-step", type=int, default=1, metavar="N",
                    help="with --adapt, take the statistics from every N-th output pixel (default: 1)")
    ap.add_argument("--no-overlap", action="store_true",
                    help="keep every layer's output apart from its input in the arena (by default a convolution "
                         "or pool whose input dies with it may write over that input)")
    ap.add_argument("--overlap-all", action="store_true",
                    help="also let depthwise and pointwise layers write over their dying input, running them in "
                         "bands of rows (smaller arena, slower layers)")
    ap.add_argument("--overlap-band-rows", type=int, default=1, metavar="N",
                    help="with --overlap-all, output rows per band (default: 1)")
    ap.add_argument("--row-stream", nargs="?", const="auto", default=None, metavar="N",
                    help="run the first layers as one row-streamed stage, whose activations live in windows "
                         "of a few rows: smaller arena, slower layers. Without N, the stage that gives the "
                         "smallest arena; with N, the first N layers")
    ap.add_argument("--uncertainty", action="store_true",
                    help="also write model_uncertainty(output), the output's uncertainty score "
                         "(tinymind::int8::uncertainty): the largest probability turned around after a softmax, "
                         "the gap between the two largest outputs turned around otherwise")
    ap.add_argument("--fomo", type=int, default=None, metavar="N",
                    help="the output is a per-cell softmax over classes (FOMO; class 0 background): also write "
                         "FomoDecoder (tinymind::int8::QFomoDecoder), which turns it into at most N centroid "
                         "detections")
    ap.add_argument("--reconstruction", action="store_true",
                    help="the model is an autoencoder: also write model_reconstruction_error(input, output), the "
                         "root mean squared error between its input and its output "
                         "(tinymind::int8::QReconstructionError), as an anomaly score")


def blob_path(args: argparse.Namespace) -> str:
    return args.blob or os.path.splitext(args.output)[0] + ".bin"


def module_arguments(args: argparse.Namespace, codegen) -> dict:
    """The options as arguments of import_onnx_model and import_tflite_model. `codegen` is the
    tinymind_model_codegen module."""
    if args.row_stream is None:
        row_stream = False
    else:
        row_stream = True if args.row_stream == "auto" else int(args.row_stream)
    return {
        "int4_dense": args.int4_dense,
        "int4_conv": args.int4_conv,
        "palette_bits": args.palette_bits,
        "palette_per_channel": not args.palette_per_tensor,
        "weights_blob": args.weights_blob,
        "blob_path": blob_path(args) if args.weights_blob else None,
        "model_version": args.model_version,
        "trainable": codegen.parse_train_args(args.train) if args.train else None,
        "train_value_type": args.train_value_type,
        "adapt": [n for item in args.adapt for n in item.split(",") if n] if args.adapt else None,
        "adapt_pixel_step": args.adapt_pixel_step,
        "overlap": False if args.no_overlap else ("all" if args.overlap_all else True),
        "overlap_band_rows": args.overlap_band_rows,
        "fomo": args.fomo,
        "uncertainty": args.uncertainty,
        "row_stream": row_stream,
        "reconstruction": args.reconstruction,
    }


def write_blob_only(args: argparse.Namespace, layers, write_weights_blob) -> None:
    """--blob-for: the weight blob for code that exists already."""
    path = blob_path(args)
    blob = write_weights_blob(path, layers, args.palette_bits, not args.palette_per_tensor,
                              args.model_version, layout_hash=int(args.blob_for, 0))
    print(f"wrote {path}: {len(blob.data)} bytes for layout {blob.layout_hash:#010x}, "
          f"model version {blob.model_version}")


def run(main, kind: str) -> None:
    """Run `main` as a command. A model that is refused, damaged or missing ends it with one line.
    Set TINYMIND_TRACEBACK=1 for the traceback."""
    if os.environ.get("TINYMIND_TRACEBACK"):
        sys.exit(main())
    try:
        sys.exit(main())
    except (ValueError, OSError) as e:
        sys.exit(f"error: {e}")
    except Exception as e:
        # DecodeError is protobuf's, which only the ONNX importer loads.
        if not isinstance(e, (struct.error, IndexError)) and type(e).__name__ != "DecodeError":
            raise
        sys.exit(f"error: not a complete {kind} file ({e})")
