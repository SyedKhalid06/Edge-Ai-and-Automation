"""
data_prep.py — NASA C-MAPSS Turbofan data loading + windowing for RUL prediction.

C-MAPSS FD001: 100 turbofan engines run to failure. Each row is one operating
cycle with 3 operating settings + 21 sensor readings. The task: predict
Remaining Useful Life (RUL) — how many cycles until the engine fails.

This is the canonical predictive-maintenance benchmark and a realistic edge
use-case: an STM32/ESP32 on the engine predicts RUL locally, offline.

Pipeline:
  raw CSV -> drop dead sensors -> normalize -> clip RUL -> sliding windows
"""

import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# Sensors that are flat/constant in FD001 (no information) — standard to drop.
# s1, s5, s6, s10, s16, s18, s19 are constant; op_setting_3 is constant too.
DROP_COLS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19", "op_setting_3"]

SEQ_LEN = 30        # window of 30 cycles fed to the model
RUL_CLIP = 125      # cap RUL — engine "health" is flat until degradation begins
VAL_ENGINES = 20    # hold out 20 of 100 engines for validation


def _feature_cols(df):
    return [c for c in df.columns
            if c not in ("engine_id", "cycle", "RUL") and c not in DROP_COLS]


def load_raw():
    """Load train/test CSVs. Train already has a per-row RUL column."""
    train = pd.read_csv(DATA_DIR / "train_FD001.csv")
    test = pd.read_csv(DATA_DIR / "test_FD001.csv")
    rul_test = pd.read_csv(DATA_DIR / "RUL_FD001.csv")  # true RUL at last test cycle
    return train, test, rul_test


def _make_windows(df, feat_cols, seq_len):
    """Sliding windows per engine. X: (N, seq_len, F), y: (N,) RUL at window end."""
    X, y = [], []
    for _, g in df.groupby("engine_id"):
        g = g.sort_values("cycle")
        feats = g[feat_cols].values
        ruls = g["RUL"].values
        if len(g) < seq_len:
            # pad short engines at the front by repeating first row
            pad = np.repeat(feats[:1], seq_len - len(g), axis=0)
            feats = np.vstack([pad, feats])
            ruls = np.concatenate([np.repeat(ruls[:1], seq_len - len(g)), ruls])
        for i in range(len(feats) - seq_len + 1):
            X.append(feats[i:i + seq_len])
            y.append(ruls[i + seq_len - 1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def prepare(seq_len=SEQ_LEN, rul_clip=RUL_CLIP, val_engines=VAL_ENGINES, seed=42):
    """
    Returns a dict with train/val windows, the test set (last window per engine),
    the normalization stats, and feature metadata.
    """
    train, test, rul_test = load_raw()
    feat_cols = _feature_cols(train)

    # Clip RUL — a healthy engine's RUL is effectively unknown/irrelevant; we only
    # need accurate predictions once degradation starts. Clipping is standard.
    train = train.copy()
    train["RUL"] = train["RUL"].clip(upper=rul_clip)

    # Normalize using TRAIN stats only (never peek at test).
    mean = train[feat_cols].mean()
    std = train[feat_cols].std().replace(0, 1.0)
    train[feat_cols] = (train[feat_cols] - mean) / std
    test = test.copy()
    test[feat_cols] = (test[feat_cols] - mean) / std

    # Engine-level train/val split (prevents leakage across windows of one engine).
    rng = np.random.default_rng(seed)
    engines = train["engine_id"].unique()
    rng.shuffle(engines)
    val_ids = set(engines[:val_engines])
    tr_df = train[~train["engine_id"].isin(val_ids)]
    va_df = train[train["engine_id"].isin(val_ids)]

    X_tr, y_tr = _make_windows(tr_df, feat_cols, seq_len)
    X_va, y_va = _make_windows(va_df, feat_cols, seq_len)

    # Test: one prediction per engine — the LAST window of its run.
    X_te, y_te = [], []
    for eid, g in test.groupby("engine_id"):
        g = g.sort_values("cycle")
        feats = g[feat_cols].values
        if len(g) < seq_len:
            pad = np.repeat(feats[:1], seq_len - len(g), axis=0)
            feats = np.vstack([pad, feats])
        X_te.append(feats[-seq_len:])
        true_rul = rul_test.loc[rul_test["engine_id"] == eid, "RUL"].values[0]
        y_te.append(min(true_rul, rul_clip))
    X_te = np.asarray(X_te, dtype=np.float32)
    y_te = np.asarray(y_te, dtype=np.float32)

    return {
        "X_train": X_tr, "y_train": y_tr,
        "X_val": X_va, "y_val": y_va,
        "X_test": X_te, "y_test": y_te,
        "feat_cols": feat_cols,
        "n_features": len(feat_cols),
        "seq_len": seq_len,
        "rul_clip": rul_clip,
        "mean": mean, "std": std,
    }


if __name__ == "__main__":
    d = prepare()
    print(f"Features kept ({d['n_features']}): {d['feat_cols']}")
    print(f"Train windows: {d['X_train'].shape}, Val: {d['X_val'].shape}, Test: {d['X_test'].shape}")
    print(f"RUL range (train): {d['y_train'].min():.0f}–{d['y_train'].max():.0f}")
