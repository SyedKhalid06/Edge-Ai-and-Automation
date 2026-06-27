# Credos Edge AI & iSpices Automation

Applied **machine-learning, edge-AI, and automation** projects by **Khalid Syed** — Data Scientist and founder of **Credos IT Solutions** and **iSpices**.

The theme across this repo: take real ML models (time-series forecasting, recurrent nets, deep RL) and make them **small, fast, and deployable on the edge** — plus practical automation tooling for business workflows. Several modules are written **from scratch in NumPy** so every step (GRU forward pass, backprop-through-time, INT8 quantization) is fully inspectable rather than hidden inside a framework.

---

## Repository layout

```
.
├── edge-ai/                     # Credos IT Solutions — edge ML R&D
│   ├── gru-edge-optimization/   # GRU forecaster + INT8 quantization (pure NumPy)
│   ├── virtual-sensor/          # Virtual coolant-temp sensor (OBD-II), GRU → ONNX → INT8 C header
│   ├── timeseries-rul/          # NASA C-MAPSS RUL prediction: 5 models, edge-graded (PyTorch)
│   └── drone-drl/               # Two-fan drone control via deep RL (DDPG / TD3 / SAC)
│
└── ispices-ad-pipeline/         # iSpices — automated Instagram ad-video generator
```

Each folder has its own `README.md` with the what / why / how-to-run.

---

## Project summaries

### 1. GRU Edge Optimization (`edge-ai/gru-edge-optimization/`)
A multi-step time-series forecaster (36h context → 10h horizon) built as a **single-layer GRU + linear head, implemented from scratch in NumPy** — including the GRU forward pass, backprop-through-time with a numerical gradient check, and Adam training. It then applies edge optimisations (FP16, INT8 per-tensor, INT8 per-channel weight quantization) and measures the accuracy/size trade-off. Demonstrates the core edge-AI lever (quantization) with nothing hidden.

### 2. Virtual Sensor (`edge-ai/virtual-sensor/`)
A **virtual coolant-temperature sensor** for automotive use: instead of a physical sensor, a model infers coolant temp from other ECU signals (RPM, speed, MAF, throttle, etc.) using the KIT Automotive **OBD-II dataset**. Three baselines + a GRU are compared, then the GRU is exported to **ONNX** and quantized to **INT8** with a TFLite-Micro-style **C weight header** for microcontroller deployment.

### 3. Time-Series RUL — C-MAPSS (`edge-ai/timeseries-rul/`)
The canonical predictive-maintenance benchmark: predict **Remaining Useful Life** of turbofan engines from NASA's **C-MAPSS FD001**. Five architectures are compared *along the edge-friendliness spectrum* — MLP, 1D-CNN/TCN, GRU, LSTM, Transformer — in **PyTorch**, with a full export path (PyTorch → ONNX → INT8 TFLite → C array) and a **TFLite-Micro inference stub** (`rul_inference.cpp`) for STM32/ESP32.

### 4. Drone DRL (`edge-ai/drone-drl/`)
A 2D **two-fan drone** (side-view quadcopter) that must learn to balance and navigate under rigid-body physics. Continuous-control deep-RL agents — **DDPG, TD3, SAC** — implemented in PyTorch with replay buffers, target networks, and resumable checkpoints, plus a lightweight from-scratch physics engine and benchmarking utilities.

### 5. iSpices Ad Pipeline (`ispices-ad-pipeline/`)
A **fully automated Instagram ad-video generator** for the iSpices cardamom export brand. From a single `config.yaml` it builds a 6-shot (or 4-shot 10s "exporter" hook) storyboard, auto-writes every motion/start/end/negative prompt, calls the **Kling AI** video API (image-to-video from your facility photos, or text-to-video), then stitches the clips with captions, music, CTA and logo into a 9:16 Reel using **ffmpeg**. No manual prompt-writing or video editing.

---

## Tech stack

**Languages:** Python (primary), C/C++ (firmware), some NumPy-only implementations.
**ML / DL:** PyTorch, NumPy (from-scratch GRU/quantization), ONNX, TensorFlow Lite / TFLite-Micro, CMSIS-NN (target).
**Edge targets:** STM32 (Cortex-M4/M7), ESP32, Raspberry Pi.
**Automation:** Kling AI video API, ffmpeg, PyJWT, PyYAML.

---

## Getting started

Each project is self-contained. In general:

```bash
git clone https://github.com/SyedKhalid06/edge-ai-and-automation.git
cd edge-ai-and-automation/edge-ai/<project>
pip install -r requirements.txt   # where present
python <entry_script>.py
```

See each project's own `README.md` for exact commands, datasets, and dependencies.

> **Datasets and model binaries are not committed.** Public datasets (C-MAPSS, KIT OBD-II) are linked in each project README; download them into the indicated `data/` folder before running.

---

## About

**Khalid Syed** — Data Scientist focused on time-series forecasting, edge AI, and AI automation for business.
- **Credos IT Solutions** — AI / edge-ML solutions and R&D.
- **iSpices** — cardamom grading, sorting, and export; AI-driven marketing.

## License

Released under the [MIT License](LICENSE).
