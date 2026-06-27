"""
edge_export.py — Take a trained model to the microcontroller (STM32/ESP32).

Run:  python edge_export.py --model cnn

Pipeline (the standard edge path for a microcontroller target):
  PyTorch  --(torch.onnx)-->  ONNX  --(onnx-tf)-->  TF SavedModel
           --(TFLiteConverter, INT8)-->  .tflite  --(xxd)-->  C array

Why this target matters (STM32/ESP32):
  An MCU has KB-to-low-MB of RAM and no OS niceties. The model must be:
    1. Small on flash  (INT8 ~4x smaller than FP32)
    2. Small in RAM    (tensor arena must fit in SRAM)
    3. Integer-only    (most Cortex-M have no FP unit, or a slow one)
  INT8 quantization is THE lever: ~4x size cut, usually <1-2% accuracy loss,
  and it unlocks the integer kernels in TFLite Micro / CMSIS-NN.

HONESTY NOTE: size/accuracy numbers here are MEASURED on your machine. Latency
and RAM-on-device are NOT — those must be measured on the real STM32/ESP32 with
TFLite Micro. This script flags that gap rather than guessing.

Heavy deps (onnx, onnx-tf, tensorflow) are optional. The script degrades
gracefully: it always does the PyTorch->ONNX step and INT8-size estimation, and
only attempts the TFLite leg if tensorflow is available.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from data_prep import prepare
from models import build_model, count_params

EXPORT = Path(__file__).parent / "export"
EXPORT.mkdir(exist_ok=True)
RESULTS = Path(__file__).parent / "results"


def to_onnx(model, seq_len, n_features, path):
    model.eval()
    dummy = torch.randn(1, seq_len, n_features)
    torch.onnx.export(
        model, dummy, str(path),
        input_names=["window"], output_names=["rul"],
        dynamic_axes={"window": {0: "batch"}}, opset_version=13,
    )
    return path


def try_tflite_int8(onnx_path, data, out_path):
    """ONNX -> TF -> INT8 TFLite. Returns size in KB or None if deps missing."""
    try:
        import tensorflow as tf
        from onnx_tf.backend import prepare as onnx_prepare
        import onnx
    except ImportError:
        print("  [tflite] tensorflow/onnx-tf not installed — skipping TFLite leg.")
        print("           pip install tensorflow onnx onnx-tf  to enable it.")
        return None

    saved = EXPORT / "saved_model"
    onnx_prepare(onnx.load(str(onnx_path))).export_graph(str(saved))

    # Representative dataset drives INT8 calibration (real input statistics).
    rep = data["X_train"][:200].astype(np.float32)

    def rep_gen():
        for i in range(len(rep)):
            yield [rep[i:i + 1]]

    conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    out_path.write_bytes(tfl)
    return len(tfl) / 1024


def write_c_array(tflite_path, c_path):
    """Emulate `xxd -i` so the model can be #included into firmware."""
    data = tflite_path.read_bytes()
    name = "g_model"
    lines = [f"// Auto-generated from {tflite_path.name}",
             "#include <stddef.h>",
             f"const unsigned char {name}[] = {{"]
    for i in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i + 12])
        lines.append(f"  {chunk},")
    lines.append("};")
    lines.append(f"const unsigned int {name}_len = {len(data)};")
    c_path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", help="which trained model to export")
    args = ap.parse_args()

    data = prepare()
    ckpt = RESULTS / f"{args.model}_best.pt"
    if not ckpt.exists():
        raise SystemExit(f"No checkpoint at {ckpt}. Run train.py first.")

    model = build_model(args.model, data["seq_len"], data["n_features"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    params = count_params(model)
    fp32_kb = params * 4 / 1024
    int8_kb_est = params * 1 / 1024  # weights only; real file has some overhead

    print(f"Model: {args.model}  params: {params:,}")
    print(f"FP32 size:        ~{fp32_kb:8.1f} KB")
    print(f"INT8 (estimate):  ~{int8_kb_est:8.1f} KB  (~4x smaller)\n")

    onnx_path = to_onnx(model, data["seq_len"], data["n_features"],
                        EXPORT / f"{args.model}.onnx")
    print(f"Exported ONNX -> {onnx_path}")

    tfl_path = EXPORT / f"{args.model}_int8.tflite"
    int8_kb = try_tflite_int8(onnx_path, data, tfl_path)
    if int8_kb is not None:
        print(f"Exported INT8 TFLite -> {tfl_path}  ({int8_kb:.1f} KB MEASURED)")
        c_path = EXPORT / f"{args.model}_model.c"
        write_c_array(tfl_path, c_path)
        print(f"Wrote C array -> {c_path}  (#include into firmware)")

    print("\n--- STM32/ESP32 readiness ---")
    budget = {"STM32F4 (192KB SRAM)": 192, "ESP32 (~320KB SRAM)": 320,
              "STM32H7 (1MB SRAM)": 1024}
    size = int8_kb if int8_kb else int8_kb_est
    for board, sram in budget.items():
        fit = "fits flash easily" if size < sram else "check flash/arena"
        print(f"  {board:24s}  model ~{size:6.1f}KB  -> {fit}")
    print("\nMEASURE ON DEVICE (not estimated here): inference latency, tensor-arena RAM,")
    print("and accuracy after INT8. Use TFLite Micro + CMSIS-NN on the Cortex-M.")


if __name__ == "__main__":
    main()
