# GRU Edge Optimization Demo

A multi-step time-series forecaster and a full **edge-optimization (INT8 quantization)** study — **implemented from scratch in NumPy**, with no deep-learning framework. The point is that every step (the GRU forward pass, backprop-through-time, and the quantization arithmetic) is fully inspectable rather than hidden inside PyTorch/TensorFlow.

## What it does

`gru_edge_optimization.py` runs end-to-end:

1. **Generates a realistic dataset** — 6,500 hours of facility energy demand (kW) with daily + weekly seasonality, a weekend dip, AR(1) correlated noise, and occasional demand spikes.
2. **Builds windows** — 36 past hours → next 10 hours (direct multi-step forecasting).
3. **Implements a single-layer GRU + linear head** — forward pass, **backprop-through-time verified against numerical gradients** (worst-case relative error ~1.7e-8), trained with Adam + gradient clipping and early stopping.
4. **Benchmarks the FP32 baseline** — forecast error (MAE/RMSE/MAPE), model size, latency.
5. **Applies edge optimisation** — FP16, INT8 per-tensor, and INT8 per-channel weight quantization — and re-measures the accuracy/size trade-off.
6. **Saves** the dataset, the 10-step forecast, a results JSON, and charts.

## Key result

INT8 quantization cut model size ~3.8× while changing forecast error by **under 0.2%** — comfortably inside a typical 2% budget. The accompanying [`Optimization-Plan-GRU-RaspberryPi5.md`](Optimization-Plan-GRU-RaspberryPi5.md) turns this into a deployment plan for a Raspberry Pi 5, including the crucial caveat that *a smaller file is not automatically a faster model* — the INT8 speedup is only real on a runtime (ONNX Runtime / LiteRT) that has genuine INT8 kernels.

## Run it

```bash
pip install numpy pandas matplotlib
python gru_edge_optimization.py [output_dir]
```

Outputs (dataset CSV, forecast CSV, `benchmark_results.json`, and PNG charts) are written to `output_dir` (default: current directory). These are gitignored — re-running regenerates them.

## Files

- `gru_edge_optimization.py` — the complete from-scratch implementation.
- `Optimization-Plan-GRU-RaspberryPi5.md` — deployment optimization plan + measured evidence and teaching notes.
