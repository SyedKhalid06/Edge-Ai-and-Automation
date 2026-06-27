# Virtual Sensor — Coolant Temperature (Edge AI)

A **virtual sensor** that infers engine **coolant temperature** from other readily-available ECU signals (RPM, vehicle speed, MAF, throttle, intake pressure/temp, ambient temp) — so you can replace or back up a physical sensor with a model. Built on the **KIT Automotive OBD-II dataset**, with the whole pipeline from raw drives to a microcontroller-ready INT8 C header.

Like the other Edge AI projects here, the models (including the GRU forward pass, backprop-through-time, and INT8 quantization) are written **from scratch in NumPy** so every step is inspectable.

## Pipeline

| Stage | Script | What it does |
|-------|--------|--------------|
| 1 | `01_prepare_data.py` | Reads raw OBD-II drives, cleans + resamples each to 1 Hz, builds 60s→+30s forecasting windows, splits **by drive** (no leakage), standardizes. Saves `clean_dataset.npz`. |
| 2 | `02_train_models.py` | Trains and compares 4 models — Persistence, Ridge, MLP, GRU — on held-out drives. Saves the GRU weights + a comparison chart. |
| 3 | `03_export_quantize.py` | Exports the GRU to **ONNX**, applies **INT8** per-tensor quantization, emits a **TFLite-Micro-style C header** (`coolant_gru_weights.h`), and verifies accuracy holds. |

## Why this matters

A virtual sensor runs on-vehicle, offline, on a cheap microcontroller. The export stage produces an integer-only model small enough for an STM32/ESP32, and reports the FP32→INT8 compression ratio and the accuracy delta so the trade-off is explicit.

## Run it

```bash
pip install numpy pandas matplotlib
```

1. **Get the data.** Download the KIT Automotive **OBD-II dataset** (a set of CSV drive logs) and point the loader at it:
   ```bash
   export OBD_RAW=/path/to/OBD-II-Dataset      # folder of raw *.csv drives
   export VSENSOR_OUT=data                      # where cleaned data is written
   ```
   (On Windows PowerShell use `$env:OBD_RAW="..."`.)
2. Run the stages in order:
   ```bash
   python 01_prepare_data.py
   python 02_train_models.py
   python 03_export_quantize.py
   ```

Artifacts (`clean_dataset.npz`, `gru_weights.npz`, `coolant_gru.onnx`, `coolant_gru_weights.h`, reports, charts) are written to `data/` and are gitignored — they regenerate when you run the pipeline.

> The dataset and all generated binaries are intentionally **not** committed. Only the source code is in the repo.
