# Firmware — RUL inference on a microcontroller (TFLite Micro)

`rul_inference.cpp` is a teaching stub that runs the INT8 RUL model on an
STM32 (Cortex-M4/M7) or ESP32, entirely on-device, with no network.

## Prerequisites

1. Run the Python pipeline first so you have an exported model:
   ```bash
   python ../train.py --models cnn
   python ../edge_export.py --model cnn
   ```
   This produces `export/cnn_model.c` — a C byte array (`g_model[]`) of the
   INT8 TFLite model. Add that `.c` file to your firmware build alongside this
   `.cpp`.

2. A firmware project (STM32CubeIDE / ESP-IDF / PlatformIO) with:
   - **TensorFlow Lite for Microcontrollers** (tflite-micro)
   - **CMSIS-NN** (optimized INT8 kernels for Cortex-M)

## What the stub shows

The five steps every TFLM program performs:

1. **Setup** — load the model, register only the ops it uses, allocate the
   tensor arena.
2. **Fill the input window** — wire in your real sensor ring-buffer here, using
   the *same* normalization (mean/std) as training.
3. **Quantize** float → int8 with the model's input scale/zero-point.
4. **Invoke** the interpreter.
5. **Dequantize** the int8 output back to a RUL value in cycles.

## Must measure on-device (not estimated)

- `arena_used_bytes()` after `AllocateTensors()` → shrink `kTensorArenaSize`.
- Flash used by the model + tflite-micro library.
- Inference latency (toggle a GPIO around `Invoke()` and scope it), including
  under sustained load / thermal throttling.
- Accuracy vs. the PyTorch model on a few known windows (INT8 drift).
