# Time-Series RUL — C-MAPSS Edge AI Study

Predict the **Remaining Useful Life (RUL)** of turbofan engines from NASA's **C-MAPSS FD001** dataset — the canonical predictive-maintenance benchmark — and grade five model architectures by how well they fit on a **microcontroller**. The full path is here: EDA → data prep → train/compare → INT8 export → a TFLite-Micro firmware stub for STM32/ESP32.

## The edge-AI angle

The five models are chosen to span the "edge-friendliness" spectrum, so the comparison is about the **accuracy vs. size/compute trade-off**, not just leaderboard RMSE:

| Model | Character | Edge fit |
|-------|-----------|----------|
| MLP | No temporal memory — the honest baseline | tiniest |
| 1D-CNN / TCN | Convs over time, no recurrence | **great** (fast, parallel, quantizes well) |
| GRU | Light RNN | good |
| LSTM | Heavier RNN (3 gates + cell) | heavier |
| Transformer | Self-attention, highest ceiling | heaviest — shown to illustrate the cost |

## Files

| File | Role |
|------|------|
| `eda.py` | Exploratory analysis: run-lengths, which sensors carry signal, which are dead, RUL distribution (justifies clipping). |
| `data_prep.py` | Load C-MAPSS, drop dead sensors, normalize on train stats, clip RUL, build per-engine sliding windows (no leakage). |
| `models.py` | The five architectures + a `build_model` factory. |
| `train.py` | Train and compare all five; reports RMSE, MAE, and the official **asymmetric C-MAPSS score** (late predictions penalized harder). |
| `edge_export.py` | PyTorch → ONNX → INT8 TFLite → C array, with STM32/ESP32 size budgets. |
| `firmware/rul_inference.cpp` | TFLite-Micro inference stub for the MCU — the 5 things every TFLM program must do. |
| `*.ipynb` | Teaching notebooks (illustrated EDA + the full modelling walkthrough). |

## Run it

```bash
pip install -r requirements.txt    # torch, numpy, pandas, matplotlib
```

1. **Get the data.** Download NASA **C-MAPSS** (FD001) and place these CSVs in `data/`:
   `train_FD001.csv`, `test_FD001.csv`, `RUL_FD001.csv`
   (The original C-MAPSS files are space-delimited `.txt`; convert to CSV with the column names `engine_id, cycle, op_setting_1..3, s1..s21`, and add a per-row `RUL` column to the train file.)
2. Explore, then train, then export:
   ```bash
   python eda.py
   python train.py                 # or: python train.py --epochs 40 --models gru cnn
   python edge_export.py --model cnn
   ```

The `firmware/` stub is then compiled into an STM32CubeIDE / ESP-IDF / PlatformIO project that includes the tflite-micro library and CMSIS-NN.

> Datasets, checkpoints (`*.pt`), and exported models are gitignored — only source is committed. A recurring theme in the code: **size and accuracy are measured on your machine; latency and on-device RAM must be measured on the real MCU.**
