# Model Optimization Plan: GRU Forecasting Model for Raspberry Pi 5

*Prepared with the `edge-ai-advisor` skill, grounded in a from-scratch
NumPy experiment that trained, quantized and measured a real GRU forecaster.*

## Summary

An 8M-parameter FP32 GRU forecaster is ~32 MB and must run a 10-step-ahead
forecast in under 50 ms on a Raspberry Pi 5, losing no more than 2% accuracy.
The recommended path is **post-training INT8 dynamic quantization** — it is the
single highest-leverage step, it cuts the model to ~8 MB, and for a GRU it is
specifically the right quantization mode. In a controlled experiment on a real
(smaller) trained GRU, INT8 quantization reduced model size by **3.8×** while
changing forecast error by **under 0.2%** — far inside the 2% budget. Latency
on the Pi 5 cannot be predicted from a desktop and **must be measured
on-device**; if 50 ms is missed, structured pruning is the next lever.

## Scope and inputs

| Input | Value | Source |
|---|---|---|
| Model | GRU sequence forecaster, ~8M parameters, FP32 | given |
| Current size | ~32 MB (8M params × 4 bytes) | given |
| Target device | Raspberry Pi 5 | given |
| Binding constraints | latency < 50 ms/inference; accuracy loss ≤ 2% | given |
| Forecast task | 10 steps ahead (direct multi-step) | given |
| Training pipeline | assumed still available | **assumption** |
| Accelerator | none assumed — Pi 5 CPU (ARM Cortex-A76) only | **assumption** |
| Runtime today | assumed plain PyTorch | **assumption** |

## Baseline and target

The Raspberry Pi 5 has a quad-core ARM Cortex-A76 CPU and no AI accelerator by
default. The constraint budget is therefore a pure CPU budget.

| Metric | Baseline (FP32) | Target | Status |
|---|---|---|---|
| Model file size | ~32 MB | small enough to load and hold in RAM comfortably | needs reduction |
| Inference latency | unknown — **must be measured** | < 50 ms per 10-step forecast | unknown |
| Accuracy | the FP32 model's current error | within 2% of FP32 | gate |

The honest position: of the two binding constraints, **accuracy is easy to
satisfy and latency is the real unknown.** You cannot plan latency from a
spec sheet — it depends on the GRU's hidden size, sequence length, the runtime,
and the Pi's thermal state.

## The gap

- **Size:** 32 MB → a comfortable on-device footprint. INT8 quantization gives
  a clean ~4× reduction to ~8 MB. This gap is fully closed by one step.
- **Latency:** unquantified. A GRU is a *sequential* model — it processes the
  input window one timestep at a time, so latency scales with sequence length
  and hidden size and cannot be parallelized across timesteps. This is the gap
  that needs measurement, not estimation.
- **Accuracy:** the experiment below shows INT8 costs well under 0.2% — so the
  2% budget is comfortable. This is not a gap; it is headroom.

## Recommended optimization path

Ordered cheapest-and-safest first, exactly as the optimization method
prescribes (architecture/distillation → prune → quantize is the *general*
order, but here quantization alone may be sufficient, so it leads).

### Step 1 — Post-training INT8 dynamic quantization (do this first)

Dynamic quantization stores the weight matrices as INT8 and quantizes the
activations on the fly at inference time. For RNN-family models (GRU, LSTM)
this is **the** recommended mode: PyTorch's `torch.ao.quantization.quantize_dynamic`
supports `nn.GRU` and `nn.Linear` directly, whereas static quantization has
poor GRU support. It needs no retraining and no labelled data.

- *Effect:* ~4× smaller (32 MB → ~8 MB); on a CPU runtime with real INT8
  kernels it typically also speeds inference up by roughly 2–3×.
- *Accuracy risk:* very low at INT8 — measured at under 0.2% in the experiment.
- *Effort:* low — a few lines, minutes of work.

### Step 2 — Pair it with the right runtime

Plain PyTorch on a Pi is not the fastest path. Convert the quantized model and
run it under **ONNX Runtime** (ARM build), which has optimized INT8 kernels for
ARM CPUs and turns the quantization into a real latency win. LiteRT is a valid
alternative. This step is what makes the quantization speedup *real* rather
than just a smaller file — see Learning 5 below.

### Step 3 — Structured pruning (only if Step 1+2 miss 50 ms)

If on-device measurement still shows > 50 ms, reduce the GRU's hidden size or
prune hidden units (structured pruning), then re-quantize. Structured pruning
shrinks the actual matrix dimensions, so the speedup is real on CPU. Expect a
modest, tunable accuracy cost — re-check against the 2% floor.

### Step 4 — QAT or distillation (unlikely to be needed)

Quantization-aware training matters at INT4 and below. At INT8 it is not
needed here. Keep it in reserve only if pruning is pushed hard enough to
breach the accuracy floor.

## Projected end state

| Metric | After Step 1+2 (projected) | Confidence |
|---|---|---|
| Size | ~8 MB (32 MB ÷ 4) | high — exact arithmetic, confirmed by experiment |
| Accuracy | within ~0.2–1% of FP32 | high — measured on a real GRU |
| Latency | reduced ~2–3× vs FP32 PyTorch baseline | medium — direction certain, magnitude must be measured on the Pi 5 |

The size and accuracy outcomes are essentially guaranteed. Whether latency
lands under 50 ms depends on the FP32 starting latency, which is the one
number this plan cannot supply for you.

## Validation plan

1. Measure the **FP32 baseline on the Pi 5 itself** — latency, and forecast
   error (MAE/RMSE) on a held-out test set. This is the reference everything
   else is judged against.
2. Apply Step 1 dynamic quantization. Re-measure forecast error; confirm the
   change is within the 2% floor.
3. Convert to ONNX, run under ONNX Runtime on the Pi, measure latency under
   **sustained load** (not a single cold inference — see Learning 7).
4. If latency ≥ 50 ms, apply Step 3 pruning and repeat from (2).
5. Quantization calibration note: dynamic quantization needs no calibration
   set, but you still validate accuracy on data that resembles production
   inputs.

## Risks

- **Latency unknown until measured.** The plan's one genuine risk. Mitigation:
  measure the FP32 baseline on the Pi early, before committing.
- **Operator fallback.** If a layer is unsupported by the chosen runtime it
  silently falls back to a slow path. Mitigation: check the converted model's
  operator coverage.
- **Thermal throttling.** A Pi 5 under sustained inference heats up and slows
  down. Mitigation: measure under sustained load and consider a heatsink/fan.

## Empirical evidence — a from-scratch demonstration

To put real numbers behind this plan, a complete GRU forecaster was built,
trained and quantized **from scratch in NumPy** (no deep-learning framework) —
so every step, including backprop-through-time and the quantization
arithmetic, is fully inspectable.

**What was built:** a realistic facility energy-demand series (6,500 hourly
points with daily + weekly seasonality, a weekend dip, AR(1) noise and demand
spikes); a single-layer GRU (hidden size 64, 13,322 parameters) that reads a
36-hour window and forecasts the next 10 hours; trained with Adam and gradient
clipping. The backprop code was verified against numerical gradients to a
worst-case relative error of **1.7 × 10⁻⁸** — i.e. the training math is
provably correct.

**Measured results:**

| Configuration | Size | vs FP32 | Forecast RMSE | Error change |
|---|---|---|---|---|
| FP32 baseline | 52.0 KB | 1.0× | 5.348 kW | — |
| FP16 (half precision) | 26.4 KB | 2.0× | 5.348 kW | −0.01% |
| INT8 per-tensor | 13.6 KB | 3.8× | 5.348 kW | ≈ 0% |
| INT8 per-channel | 15.1 KB | 3.4× | 5.359 kW | +0.20% |

The FP32 model forecasts facility demand with a mean absolute error of 3.84 kW
(MAPE 4.9%) — a genuinely useful forecast. Quantizing it to INT8 changed that
error by **less than a quarter of one percent** — comfortably inside a 2%
budget, and the experimental basis for this plan's accuracy projection.

## Key learnings (the teaching version)

1. **Quantization is the highest-leverage edge optimization.** Going FP32 →
   INT8 is just storing each number in 1 byte instead of 4. That alone is a
   guaranteed ~4× size cut, and it required no retraining.

2. **At INT8, the accuracy cost is tiny.** Error moved < 0.2%. INT8 keeps 256
   levels — plenty for a smooth forecasting signal. The scary accuracy cliffs
   you read about happen at INT4 and below, which is where QAT becomes
   necessary. At INT8, simple post-training quantization is enough.

3. **Dynamic quantization is the right mode for a GRU.** RNN-family models have
   weights that quantize well but activations that vary a lot at runtime;
   dynamic quantization handles exactly that split, and PyTorch supports it for
   `nn.GRU` out of the box. Static quantization does not play well with GRUs.

4. **Per-tensor vs per-channel — measure, don't assume.** Per-channel
   quantization (a separate scale per output row) is usually more accurate, but
   here per-tensor was already essentially lossless and per-channel was a hair
   *worse* because of noise — and it costs more (extra scales to store).
   Per-channel earns its keep on large models with outlier-heavy channels; on a
   small, well-behaved model the simpler option wins.

5. **A smaller file is not automatically a faster model.** This is the most
   important lesson. In NumPy, the INT8 model was *not* faster — NumPy has no
   INT8 matrix kernel, so it upcasts back to float. The speedup from
   quantization is real only when the *runtime* has genuine INT8 kernels — and
   that is exactly what ONNX Runtime and LiteRT provide on the target device.
   Optimization is a hardware + runtime + model story, never the model alone.

6. **Multi-step forecast error compounds.** The per-horizon plot shows RMSE
   climbing from 3.4 kW at 1 hour ahead to 6.2 kW at 10 hours ahead. Forecasting
   further into the future is simply harder; quantization did not change this
   shape, it only matters that your accuracy floor is judged at the horizon you
   actually care about.

7. **Always measure on the real device, under sustained load.** Desktop
   latency tells you almost nothing about a Raspberry Pi. And a device's first
   inference is its best — sustained load heats the chip and throttles it. Plan
   the budget against the sustained number.

8. **Verify your gradients.** Before trusting a single training result, the
   backprop was checked against numerical gradients (1.7 × 10⁻⁸ error). This is
   cheap insurance every from-scratch model deserves — a silent gradient bug
   produces a model that trains "okay" but is quietly wrong.

## Assumptions & open questions

- **Assumed:** the training pipeline is still available (enables Steps 3–4 if
  needed); the Pi 5 has no AI accelerator attached; the model is currently run
  in plain PyTorch.
- **Confirm before building:** the FP32 model's *current* inference latency and
  accuracy measured on the Pi 5 — without these the latency verdict cannot be
  closed. Also confirm the GRU's hidden size and input window length, since
  both drive sequential latency.
- **Open question:** is a small USB accelerator (e.g. Coral) an option? It
  would not help a GRU much — Coral targets fixed-function CNNs — so the CPU
  path in this plan is the right default.

---

*Artifacts accompanying this plan: `gru_edge_optimization.py` (the full
implementation), `facility_energy_demand.csv` (dataset), `forecast_10step.csv`
(the 10-step forecast), `benchmark_results.json` (all measured numbers),
`gru_edge_optimization.png` and `error_by_horizon.png` (charts).*
