"""
train.py — Train and compare all five models on C-MAPSS RUL prediction.

Run from VS Code:  python train.py
Optional:          python train.py --epochs 40 --models gru cnn

Outputs (in ./results):
  - comparison.csv         metrics + size for every model
  - <model>_best.pt        best checkpoint per model (by val RMSE)
  - predictions.png        test predictions vs truth
  - comparison.png         RMSE / params / size bar charts

Metrics:
  RMSE, MAE  — standard regression error (lower = better)
  Score      — the official C-MAPSS asymmetric score: penalizes LATE predictions
               (predicting more life than remains) harder than early ones, because
               a missed failure is worse than an early maintenance call.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from data_prep import prepare
from models import build_model, count_params, MODEL_NAMES

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def cmapss_score(y_true, y_pred):
    """Official PHM08/C-MAPSS score. d = pred - true.
    Late (d>0) penalized with exp(d/10)-1; early (d<0) with exp(-d/13)-1."""
    d = y_pred - y_true
    s = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(np.sum(s))


def make_loaders(data, batch=256):
    def tl(X, y):
        return TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    tr = DataLoader(tl(data["X_train"], data["y_train"]), batch_size=batch, shuffle=True)
    va = DataLoader(tl(data["X_val"], data["y_val"]), batch_size=batch)
    return tr, va


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X).to(DEVICE)).cpu().numpy()
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    mae = float(np.mean(np.abs(pred - y)))
    return rmse, mae, cmapss_score(y, pred), pred


def train_one(name, data, epochs, lr):
    model = build_model(name, data["seq_len"], data["n_features"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    tr, va = make_loaders(data)

    best_rmse, best_state = float("inf"), None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        val_rmse, _, _, _ = evaluate(model, data["X_val"], data["y_val"])
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"  [{name}] epoch {ep:3d}  val RMSE {val_rmse:6.2f}  (best {best_rmse:6.2f})")
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    torch.save(best_state, RESULTS / f"{name}_best.pt")

    te_rmse, te_mae, te_score, te_pred = evaluate(model, data["X_test"], data["y_test"])
    params = count_params(model)
    size_kb = params * 4 / 1024  # FP32 bytes -> KB

    print(f"  [{name}] TEST  RMSE {te_rmse:.2f}  MAE {te_mae:.2f}  "
          f"Score {te_score:.0f}  params {params:,}  ~{size_kb:.1f} KB FP32")
    return {
        "model": name, "test_rmse": te_rmse, "test_mae": te_mae,
        "cmapss_score": te_score, "params": params, "fp32_size_kb": size_kb,
        "train_time_s": round(train_time, 1),
    }, te_pred


def plot_results(rows, data, preds):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plots")
        return

    df = pd.DataFrame(rows).sort_values("test_rmse")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].bar(df["model"], df["test_rmse"], color="#2c7fb8")
    ax[0].set_title("Test RMSE (lower better)"); ax[0].set_ylabel("RMSE (cycles)")
    ax[1].bar(df["model"], df["params"], color="#7fcdbb")
    ax[1].set_title("Parameters"); ax[1].set_yscale("log")
    ax[2].bar(df["model"], df["fp32_size_kb"], color="#fdae6b")
    ax[2].set_title("FP32 size (KB)"); ax[2].set_yscale("log")
    for a in ax: a.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(RESULTS / "comparison.png", dpi=110)

    # Predictions vs truth for the best model
    best = df.iloc[0]["model"]
    order = np.argsort(data["y_test"])
    fig2, ax2 = plt.subplots(figsize=(11, 4))
    ax2.plot(data["y_test"][order], "k-", lw=2, label="True RUL")
    ax2.plot(preds[best][order], ".", ms=5, color="#d95f0e", label=f"{best} pred")
    ax2.set_title(f"Test RUL — true vs predicted ({best})")
    ax2.set_xlabel("Engine (sorted by true RUL)"); ax2.set_ylabel("RUL (cycles)")
    ax2.legend(); fig2.tight_layout(); fig2.savefig(RESULTS / "predictions.png", dpi=110)
    print(f"Saved plots to {RESULTS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES,
                    help=f"subset of {MODEL_NAMES}")
    args = ap.parse_args()

    print(f"Device: {DEVICE}")
    data = prepare()
    print(f"Features: {data['n_features']} | seq_len: {data['seq_len']} | "
          f"train {data['X_train'].shape[0]} / val {data['X_val'].shape[0]} / "
          f"test {data['X_test'].shape[0]} windows\n")

    rows, preds = [], {}
    for name in args.models:
        print(f"=== Training {name.upper()} ===")
        row, pred = train_one(name, data, args.epochs, args.lr)
        rows.append(row); preds[name] = pred
        print()

    df = pd.DataFrame(rows).sort_values("test_rmse").reset_index(drop=True)
    df.to_csv(RESULTS / "comparison.csv", index=False)
    print("=== COMPARISON (sorted by test RMSE) ===")
    print(df.to_string(index=False))
    plot_results(rows, data, preds)


if __name__ == "__main__":
    main()
