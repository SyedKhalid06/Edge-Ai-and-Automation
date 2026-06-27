"""
GRU multi-step time-series forecaster + edge optimisation (INT8 quantisation),
implemented from scratch in NumPy.

Why from scratch: the sandbox cannot install PyTorch, but more importantly,
hand-writing the GRU forward pass, backprop-through-time (BPTT) and the
quantisation step makes every learning point inspectable -- nothing hidden
inside a framework.

Pipeline:
  1. Generate a realistic facility energy-demand series (trend + daily/weekly
     seasonality + weekend dip + AR(1) noise + spikes).
  2. Build sliding windows: 36 past hours -> next 10 hours (direct multi-step).
  3. Implement a single-layer GRU + linear head; verify BPTT with a numerical
     gradient check; train with Adam + gradient clipping.
  4. Benchmark the FP32 baseline: forecast error, model size, latency.
  5. Apply edge optimisation -- FP16, INT8 per-tensor, INT8 per-channel weight
     quantisation -- and re-measure error + size.
  6. Save dataset, forecast, plots and a results JSON.
"""
import numpy as np, pandas as pd, json, time, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

L_IN, H_OUT = 36, 10          # 36h context window -> 10h forecast horizon
HIDDEN = 64                   # GRU hidden size
EPOCHS, BATCH, LR = 14, 64, 2.5e-3


# ----------------------------------------------------------------------
# 1. Realistic dataset: hourly energy demand (kW) for a facility
# ----------------------------------------------------------------------
def make_series(n=6500):
    t = np.arange(n)
    daily  = 12*np.sin(2*np.pi*t/24) + 4*np.sin(2*np.pi*t/12 + 0.4)
    weekly = 8*np.sin(2*np.pi*t/168 + 0.6)
    dow    = (t // 24) % 7
    weekend = np.where(dow >= 5, -11.0, 0.0)          # lower demand on weekends
    trend  = 0.0016*t                                  # slow growth
    noise  = np.zeros(n)
    for i in range(1, n):                              # AR(1) correlated noise
        noise[i] = 0.75*noise[i-1] + rng.normal(0, 2.0)
    series = 70.0 + trend + daily + weekly + weekend + noise
    for _ in range(n // 500):                          # occasional demand spikes
        idx = int(rng.integers(60, n-60))
        series[idx:idx+int(rng.integers(2, 6))] += rng.normal(16, 4)
    return np.clip(series, 5.0, None).astype(np.float64)


series = make_series()
start = pd.Timestamp("2024-01-01")
stamps = pd.date_range(start, periods=len(series), freq="h")
pd.DataFrame({"timestamp": stamps, "demand_kw": np.round(series, 3)}).to_csv(
    os.path.join(OUT, "facility_energy_demand.csv"), index=False)
print(f"[data] {len(series)} hourly points, "
      f"mean={series.mean():.1f} kW, std={series.std():.1f} kW")


# ----------------------------------------------------------------------
# 2. Sliding windows + chronological split + standardisation
# ----------------------------------------------------------------------
def windows(s, L, H):
    X, Y = [], []
    for i in range(len(s) - L - H):
        X.append(s[i:i+L]); Y.append(s[i+L:i+L+H])
    return np.array(X), np.array(Y)

X, Y = windows(series, L_IN, H_OUT)
n = len(X)
i_tr, i_va = int(n*0.70), int(n*0.85)
mu, sd = series[:int(len(series)*0.70)].mean(), series[:int(len(series)*0.70)].std()

def std(a):   return ((a - mu) / sd).astype(np.float32)
def destd(a): return a * sd + mu

Xtr, Ytr = std(X[:i_tr])[..., None][::2], std(Y[:i_tr])[::2]   # stride 2 for speed
Xva, Yva = std(X[i_tr:i_va])[..., None], std(Y[i_tr:i_va])
Xte, Yte = std(X[i_va:])[..., None], std(Y[i_va:])
print(f"[data] windows: train={len(Xtr)} val={len(Xva)} test={len(Xte)}")


# ----------------------------------------------------------------------
# 3. GRU forecaster -- forward, BPTT backward, Adam
# ----------------------------------------------------------------------
def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

WEIGHTS = ["Wz", "Wr", "Wn", "Uz", "Ur", "Un", "Wo"]   # 2-D -> quantised
BIASES  = ["bz", "br", "bn", "bo"]                       # 1-D -> kept FP32
ALL     = WEIGHTS + BIASES

class GRUForecaster:
    """Single-layer GRU (PyTorch gate convention) + linear forecast head."""
    def __init__(self, D=1, H=HIDDEN, O=H_OUT, seed=0, dtype=np.float32):
        r = np.random.default_rng(seed)
        g = lambda sh, fan: (r.standard_normal(sh) * np.sqrt(1.0/fan)).astype(dtype)
        self.H, self.D, self.O, self.dtype = H, D, O, dtype
        self.Wz, self.Wr, self.Wn = g((H, D), D), g((H, D), D), g((H, D), D)
        self.Uz, self.Ur, self.Un = g((H, H), H), g((H, H), H), g((H, H), H)
        self.bz = np.zeros(H, dtype); self.br = np.zeros(H, dtype); self.bn = np.zeros(H, dtype)
        self.Wo = g((O, H), H);       self.bo = np.zeros(O, dtype)

    def forward(self, Xb, cache=False):
        B, L, _ = Xb.shape
        h = np.zeros((B, self.H), self.dtype)
        cs = []
        for t in range(L):
            x  = Xb[:, t, :]
            z  = sigmoid(x @ self.Wz.T + h @ self.Uz.T + self.bz)
            rg = sigmoid(x @ self.Wr.T + h @ self.Ur.T + self.br)
            uh = h @ self.Un.T
            nt = np.tanh(x @ self.Wn.T + rg*uh + self.bn)
            if cache: cs.append((x, h, z, rg, nt, uh))
            h = (1.0 - z)*nt + z*h
        y = h @ self.Wo.T + self.bo
        return (y, h, cs) if cache else y

    def backward(self, dY, hT, cs):
        gr = {k: np.zeros_like(getattr(self, k)) for k in ALL}
        gr["Wo"] += dY.T @ hT
        gr["bo"] += dY.sum(0)
        dh = dY @ self.Wo
        for x, h_prev, z, rg, nt, uh in reversed(cs):
            dz = dh * (h_prev - nt)
            dn = dh * (1.0 - z)
            dh_prev = dh * z
            dan = dn * (1.0 - nt*nt)
            gr["bn"] += dan.sum(0); gr["Wn"] += dan.T @ x
            drg = dan * uh
            duh = dan * rg
            gr["Un"] += duh.T @ h_prev
            dh_prev += duh @ self.Un
            dar = drg * rg * (1.0 - rg)
            gr["br"] += dar.sum(0); gr["Wr"] += dar.T @ x; gr["Ur"] += dar.T @ h_prev
            dh_prev += dar @ self.Ur
            daz = dz * z * (1.0 - z)
            gr["bz"] += daz.sum(0); gr["Wz"] += daz.T @ x; gr["Uz"] += daz.T @ h_prev
            dh_prev += daz @ self.Uz
            dh = dh_prev
        return gr

    def n_params(self):
        return sum(getattr(self, k).size for k in ALL)


def mse_and_grad(model, Xb, Yb):
    y, hT, cs = model.forward(Xb, cache=True)
    diff = y - Yb
    loss = float(np.mean(diff*diff))
    dY = (2.0 / (Yb.shape[0]*Yb.shape[1])) * diff
    return loss, model.backward(dY, hT, cs)


# ---- 3a. Numerical gradient check (correctness gate for the BPTT code) -----
def gradient_check():
    m = GRUForecaster(D=1, H=5, O=2, seed=1, dtype=np.float64)
    Xb = np.random.default_rng(0).standard_normal((3, 6, 1))
    Yb = np.random.default_rng(1).standard_normal((3, 2))
    _, gr = mse_and_grad(m, Xb, Yb)
    eps, worst = 1e-5, 0.0
    for k in ALL:
        W = getattr(m, k); flat = W.ravel()
        for idx in np.random.default_rng(2).integers(0, flat.size, size=min(4, flat.size)):
            orig = flat[idx]
            flat[idx] = orig + eps; lp = float(np.mean((m.forward(Xb)-Yb)**2))
            flat[idx] = orig - eps; lm = float(np.mean((m.forward(Xb)-Yb)**2))
            flat[idx] = orig
            num = (lp - lm) / (2*eps)
            ana = gr[k].ravel()[idx]
            rel = abs(num-ana) / max(1e-8, abs(num)+abs(ana))
            worst = max(worst, rel)
    return worst

worst = gradient_check()
print(f"[gradcheck] worst relative error vs numerical gradient = {worst:.2e} "
      f"({'PASS' if worst < 1e-4 else 'FAIL'})")
assert worst < 1e-4, "BPTT gradient check failed"


# ---- 3b. Adam optimiser + training loop -----------------------------------
class Adam:
    def __init__(self, model, lr):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, 0.9, 0.999, 1e-8, 0
        self.m = {k: np.zeros_like(getattr(model, k)) for k in ALL}
        self.v = {k: np.zeros_like(getattr(model, k)) for k in ALL}
    def step(self, model, gr):
        self.t += 1
        for k in ALL:
            g = gr[k]
            self.m[k] = self.b1*self.m[k] + (1-self.b1)*g
            self.v[k] = self.b2*self.v[k] + (1-self.b2)*(g*g)
            mh = self.m[k] / (1 - self.b1**self.t)
            vh = self.v[k] / (1 - self.b2**self.t)
            setattr(model, k, getattr(model, k) - self.lr*mh/(np.sqrt(vh)+self.eps))

def clip_grads(gr, max_norm=5.0):
    total = np.sqrt(sum(float(np.sum(g*g)) for g in gr.values()))
    if total > max_norm:
        for k in gr: gr[k] *= max_norm/total
    return total

model = GRUForecaster(seed=0)
opt = Adam(model, LR)
print(f"[model] single-layer GRU, hidden={HIDDEN}, params={model.n_params():,}")

hist = []
best_val, best_state, best_ep = np.inf, None, 0
t0 = time.time()
for ep in range(EPOCHS):
    order = np.random.default_rng(ep).permutation(len(Xtr))
    ep_loss = 0.0; nb = 0
    for s in range(0, len(Xtr) - BATCH, BATCH):
        b = order[s:s+BATCH]
        loss, gr = mse_and_grad(model, Xtr[b], Ytr[b])
        clip_grads(gr)
        opt.step(model, gr)
        ep_loss += loss; nb += 1
    val_loss = float(np.mean((model.forward(Xva) - Yva)**2))
    hist.append((ep_loss/nb, val_loss))
    if val_loss < best_val:                              # early-stopping checkpoint
        best_val, best_ep = val_loss, ep
        best_state = {k: getattr(model, k).copy() for k in ALL}
    if ep % 3 == 0 or ep == EPOCHS-1:
        print(f"[train] epoch {ep:2d}  train_mse={ep_loss/nb:.4f}  val_mse={val_loss:.4f}")
for k in ALL:                                            # restore best-val weights
    setattr(model, k, best_state[k])
print(f"[train] done in {time.time()-t0:.1f}s; restored best epoch {best_ep} "
      f"(val_mse={best_val:.4f})")


# ----------------------------------------------------------------------
# 4 & 5. Benchmark FP32 baseline + quantised variants
# ----------------------------------------------------------------------
def metrics(model, Xs, Ys):
    """Forecast error in real units (kW), de-standardised."""
    pred = destd(model.forward(Xs)); true = destd(Ys)
    err = pred - true
    mae  = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err*err)))
    mape = float(np.mean(np.abs(err)/np.abs(true))*100)
    per_h = np.sqrt(np.mean(err*err, axis=0))            # RMSE per horizon step
    return dict(mae=mae, rmse=rmse, mape=mape, rmse_per_h=per_h.tolist())

def latency_ms(model, x1, runs=200):
    for _ in range(10): model.forward(x1)               # warm-up
    t = time.time()
    for _ in range(runs): model.forward(x1)
    return (time.time()-t)/runs*1000.0

# --- quantisation primitives (weight-only INT8, the storage core of dynamic
#     quantisation; biases stay FP32 because they are tiny and sensitive) ---
def q_per_tensor(W):
    s = max(np.abs(W).max()/127.0, 1e-8)
    q = np.clip(np.round(W/s), -127, 127).astype(np.int8)
    return (q.astype(np.float32)*s).astype(np.float32), 1            # n_scales

def q_per_channel(W):                                   # scale per output row
    s = np.maximum(np.abs(W).max(axis=1, keepdims=True)/127.0, 1e-8)
    q = np.clip(np.round(W/s), -127, 127).astype(np.int8)
    return (q.astype(np.float32)*s).astype(np.float32), W.shape[0]

def quantised_copy(model, mode):
    m = GRUForecaster(seed=999)
    n_scales = 0
    for k in ALL:
        W = getattr(model, k)
        if k in WEIGHTS and mode == "fp16":
            setattr(m, k, W.astype(np.float16).astype(np.float32))
        elif k in WEIGHTS and mode == "int8_pt":
            dq, ns = q_per_tensor(W); setattr(m, k, dq); n_scales += ns
        elif k in WEIGHTS and mode == "int8_pc":
            dq, ns = q_per_channel(W); setattr(m, k, dq); n_scales += ns
        else:
            setattr(m, k, W.copy())
    return m, n_scales

def model_bytes(model, mode):
    """On-disk size: weights at their stored precision + FP32 biases + scales."""
    wp = sum(getattr(model, k).size for k in WEIGHTS)
    bp = sum(getattr(model, k).size for k in BIASES)
    if mode == "fp32": return wp*4 + bp*4, 0
    if mode == "fp16": return wp*2 + bp*4, 0
    _, ns = quantised_copy(model, mode)                  # count scales
    return wp*1 + bp*4 + ns*4, ns

x1 = Xte[:1]
results = {}
configs = [("fp32", "FP32 baseline"), ("fp16", "FP16 (half precision)"),
           ("int8_pt", "INT8 per-tensor"), ("int8_pc", "INT8 per-channel")]
for mode, label in configs:
    m = model if mode == "fp32" else quantised_copy(model, mode)[0]
    mt = metrics(m, Xte, Yte)
    size, ns = model_bytes(model, mode)
    results[mode] = dict(label=label, size_bytes=size, n_scales=ns,
                          latency_ms=latency_ms(m, x1), **mt)
    print(f"[bench] {label:24s} size={size/1024:7.1f} KB  "
          f"RMSE={mt['rmse']:.3f} kW  MAPE={mt['mape']:.2f}%")

base = results["fp32"]
for mode, _ in configs:
    r = results[mode]
    r["size_vs_fp32"]   = base["size_bytes"]/r["size_bytes"]
    r["rmse_increase_pct"] = (r["rmse"]-base["rmse"])/base["rmse"]*100.0

# scale the demonstration up to the user's stated target model ---------------
TARGET_PARAMS = 8_000_000
target = dict(
    fp32_mb = TARGET_PARAMS*4/1e6,
    int8_mb = TARGET_PARAMS*1/1e6,
    note = ("Demo model is small so it trains in the sandbox; quantisation "
            "ratios are size-independent, so the 4x reduction projects "
            "directly to an 8M-parameter model."))


# ----------------------------------------------------------------------
# 6. Save forecast, results JSON and plots
# ----------------------------------------------------------------------
# 10-step-ahead forecast for the final test window
ctx_idx = len(series) - L_IN - H_OUT
ctx = series[ctx_idx:ctx_idx+L_IN]
actual10 = series[ctx_idx+L_IN:ctx_idx+L_IN+H_OUT]
fp32_10  = destd(model.forward(std(ctx)[None, :, None]))[0]
int8_10  = destd(quantised_copy(model, "int8_pc")[0].forward(std(ctx)[None, :, None]))[0]
pd.DataFrame({
    "horizon_hours_ahead": np.arange(1, H_OUT+1),
    "actual_kw": np.round(actual10, 3),
    "forecast_fp32_kw": np.round(fp32_10, 3),
    "forecast_int8_kw": np.round(int8_10, 3),
}).to_csv(os.path.join(OUT, "forecast_10step.csv"), index=False)

with open(os.path.join(OUT, "benchmark_results.json"), "w") as f:
    json.dump(dict(model=dict(hidden=HIDDEN, params=model.n_params(),
                              gradcheck_rel_err=worst),
                   training=dict(epochs=EPOCHS, final=hist[-1]),
                   results=results, target_8M=target), f, indent=2)

# ---- plots ----
fig, ax = plt.subplots(2, 2, figsize=(13, 9))

th = hist
ax[0,0].plot([h[0] for h in th], label="train MSE")
ax[0,0].plot([h[1] for h in th], label="val MSE")
ax[0,0].set_title("Training curve"); ax[0,0].set_xlabel("epoch")
ax[0,0].set_ylabel("MSE (standardised)"); ax[0,0].legend(); ax[0,0].grid(alpha=.3)

xc = np.arange(-L_IN+1, 1); xf = np.arange(1, H_OUT+1)
ax[0,1].plot(xc, ctx, color="0.5", label=f"context ({L_IN} h)")
ax[0,1].plot(xf, actual10, "o-", color="black", label="actual")
ax[0,1].plot(xf, fp32_10, "s--", color="tab:blue", label="FP32 forecast")
ax[0,1].plot(xf, int8_10, "^--", color="tab:red", label="INT8 forecast")
ax[0,1].axvline(0, color="0.7", ls=":")
ax[0,1].set_title("10-step-ahead forecast (final test window)")
ax[0,1].set_xlabel("hours relative to now"); ax[0,1].set_ylabel("demand (kW)")
ax[0,1].legend(); ax[0,1].grid(alpha=.3)

labels = [results[m]["label"] for m, _ in configs]
sizes  = [results[m]["size_bytes"]/1024 for m, _ in configs]
rmses  = [results[m]["rmse"] for m, _ in configs]
cols   = ["tab:blue", "tab:green", "tab:orange", "tab:red"]
ax[1,0].bar(range(4), sizes, color=cols)
ax[1,0].set_xticks(range(4)); ax[1,0].set_xticklabels(labels, rotation=20, ha="right")
ax[1,0].set_title("Model size by precision"); ax[1,0].set_ylabel("KB")
for i, s in enumerate(sizes): ax[1,0].text(i, s, f"{s:.0f}", ha="center", va="bottom")

ax[1,1].bar(range(4), rmses, color=cols)
ax[1,1].set_xticks(range(4)); ax[1,1].set_xticklabels(labels, rotation=20, ha="right")
ax[1,1].set_title("Forecast error by precision"); ax[1,1].set_ylabel("RMSE (kW)")
ax[1,1].set_ylim(min(rmses)*0.97, max(rmses)*1.03)
for i, r in enumerate(rmses): ax[1,1].text(i, r, f"{r:.3f}", ha="center", va="bottom")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "gru_edge_optimization.png"), dpi=110)

# per-horizon error growth
plt.figure(figsize=(7, 4))
plt.plot(range(1, H_OUT+1), base["rmse_per_h"], "o-", color="tab:blue", label="FP32")
plt.plot(range(1, H_OUT+1), results["int8_pc"]["rmse_per_h"], "^-",
         color="tab:red", label="INT8 per-channel")
plt.title("Forecast error grows with horizon")
plt.xlabel("hours ahead"); plt.ylabel("RMSE (kW)")
plt.savefig(os.path.join(OUT, "error_by_horizon.png"), dpi=110)

print("\n[done] artifacts written to", OUT)
print(json.dumps({m: dict(size_KB=round(results[m]["size_bytes"]/1024, 1),
                          rmse=round(results[m]["rmse"], 4),
                          rmse_increase_pct=round(results[m]["rmse_increase_pct"], 2),
                          size_vs_fp32=round(results[m]["size_vs_fp32"], 2))
                  for m, _ in configs}, indent=2))
