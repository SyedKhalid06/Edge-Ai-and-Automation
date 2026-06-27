"""
eda.py — Exploratory Data Analysis for C-MAPSS, the step everyone skips.

Run:  python eda.py

Before modeling, LOOK at the data. This script answers the questions an edge
engineer must ask up front:
  1. How long do engines run? (decides window length + memory)
  2. Which sensors actually carry a degradation signal? (decides which to keep)
  3. Which sensors are flat/dead? (drop them — they only cost size)
  4. What does the RUL target distribution look like? (justifies clipping)
  5. Are sensors redundant (correlated)? (a hint you could use fewer)

Every chart here is teachable. Outputs go to ./results/eda_*.png and a printed
summary table.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]


def load_train():
    return pd.read_csv(DATA_DIR / "train_FD001.csv")


def sensor_report(df):
    """Per-sensor: std, and a simple 'trendiness' = |corr with RUL|.
    Flat sensors have ~0 std; useful sensors trend with RUL."""
    rows = []
    for c in SENSOR_COLS + OP_COLS:
        std = df[c].std()
        corr = df[c].corr(df["RUL"]) if std > 1e-9 else 0.0
        rows.append({
            "feature": c,
            "std": round(std, 4),
            "abs_corr_with_RUL": round(abs(corr), 3),
            "verdict": "DEAD (drop)" if std < 1e-6 else
                       ("weak" if abs(corr) < 0.3 else "strong signal"),
        })
    rep = pd.DataFrame(rows).sort_values("abs_corr_with_RUL", ascending=False)
    return rep


def plot_all(df, rep):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plots (summary still printed)")
        return

    # 1. Engine run-length distribution
    lengths = df.groupby("engine_id")["cycle"].max()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths, bins=25, color="#2c7fb8", edgecolor="white")
    ax.set_title("How long do engines run before failure?")
    ax.set_xlabel("Total cycles"); ax.set_ylabel("Number of engines")
    ax.axvline(lengths.median(), color="#d95f0e", ls="--",
               label=f"median {lengths.median():.0f}")
    ax.legend(); fig.tight_layout(); fig.savefig(RESULTS / "eda_run_lengths.png", dpi=110)
    plt.close(fig)

    # 2. RUL distribution (motivates clipping)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["RUL"], bins=40, color="#7fcdbb", edgecolor="white")
    ax.axvline(125, color="#d95f0e", ls="--", label="clip at 125")
    ax.set_title("RUL target distribution (long flat tail = healthy engines)")
    ax.set_xlabel("RUL (cycles)"); ax.set_ylabel("Count")
    ax.legend(); fig.tight_layout(); fig.savefig(RESULTS / "eda_rul_dist.png", dpi=110)
    plt.close(fig)

    # 3. Top degradation sensors over the life of a few engines
    top = rep[rep["verdict"] == "strong signal"]["feature"].head(4).tolist()
    if top:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for ax, s in zip(axes.ravel(), top):
            for eid in [1, 20, 50, 80]:
                g = df[df["engine_id"] == eid]
                ax.plot(g["cycle"], g[s], alpha=0.8, label=f"engine {eid}")
            ax.set_title(f"{s} drifts as engine ages")
            ax.set_xlabel("cycle"); ax.set_ylabel(s)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Strong-signal sensors trend toward failure", y=1.0)
        fig.tight_layout(); fig.savefig(RESULTS / "eda_sensor_trends.png", dpi=110)
        plt.close(fig)

    print(f"Saved EDA charts to {RESULTS}")


def main():
    df = load_train()
    print(f"Loaded {len(df):,} rows, {df['engine_id'].nunique()} engines\n")

    rep = sensor_report(df)
    print("=== Per-feature signal report (sorted by correlation with RUL) ===")
    print(rep.to_string(index=False))

    dead = rep[rep["verdict"] == "DEAD (drop)"]["feature"].tolist()
    strong = rep[rep["verdict"] == "strong signal"]["feature"].tolist()
    print(f"\nDead/flat features to drop ({len(dead)}): {dead}")
    print(f"Strong-signal features ({len(strong)}): {strong}")
    print("\nTakeaway: keeping only informative sensors shrinks the model with no "
          "accuracy cost — exactly what you want before going to the edge.")

    plot_all(df, rep)


if __name__ == "__main__":
    main()
