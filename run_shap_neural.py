#!/usr/bin/env python3
"""SHAP-style summary для LSTM и TCN (признаки как у LightGBM)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from src.data_utils import (
    build_neural_tensors,
    chronological_split,
    compute_train_stats,
    load_daily,
    make_pivot,
    project_root,
    split_indices,
)
from src.train import load_checkpoint, set_seed

FEATURE_NAMES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "sin_dow",
    "cos_dow",
    "sin_doy",
    "cos_doy",
    "month",
    "is_weekend",
]


@torch.no_grad()
def predict(net, h, cal, material):
    return net(h, cal, material).cpu().numpy()


@torch.no_grad()
def attributions_for_net(net, h, cal, material):
    """
    Interventional attribution: для каждого признака заменяем его
    на baseline (среднее по batch) и смотрим Δ pred.
    shap_ij ≈ pred_full_i - pred_masked_i  (как вклад признака).
    """
    net.eval()
    base_pred = predict(net, h, cal, material)  # (B,)
    B, seq = h.shape
    assert seq >= 14

    # матрица «значений признаков» для раскраски beeswarm
    X = np.column_stack([
        h[:, -1].numpy(),
        h[:, -7].numpy(),
        h[:, -14].numpy(),
        h[:, -7:].mean(dim=1).numpy(),
        cal[:, 0].numpy(),
        cal[:, 1].numpy(),
        cal[:, 2].numpy(),
        cal[:, 3].numpy(),
        cal[:, 4].numpy(),
        cal[:, 5].numpy(),
    ])  # (B, 10)

    # baseline = среднее по batch
    h_base = h.mean(dim=0, keepdim=True).expand_as(h).clone()
    cal_base = cal.mean(dim=0, keepdim=True).expand_as(cal).clone()

    shap_values = np.zeros_like(X)

    # --- лаги / rolling в h ---
    masks = {
        0: ("h", slice(-1, None)),       # lag_1
        1: ("h", slice(-7, -6)),         # lag_7  (один день)
        2: ("h", slice(-14, -13)),       # lag_14
        3: ("h", slice(-7, None)),       # rolling_mean_7 (всё окно 7 дней)
    }
    for j, (which, sl) in masks.items():
        h2 = h.clone()
        h2[:, sl] = h_base[:, sl]
        pred_m = predict(net, h2, cal, material)
        shap_values[:, j] = base_pred - pred_m

    # --- календарь ---
    for j in range(6):
        cal2 = cal.clone()
        cal2[:, j] = cal_base[:, j]
        pred_m = predict(net, h, cal2, material)
        shap_values[:, 4 + j] = base_pred - pred_m

    return shap_values, X


def plot_summary(shap_values, X, title: str, out: Path):
    import shap

    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_values,
        X,
        feature_names=FEATURE_NAMES,
        show=False,
        max_display=10,
    )
    plt.title(title, fontsize=11)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  → {out}")


def main():
    root = project_root()
    try:
        import yaml
        cfg = yaml.safe_load(open(root / "configs" / "experiment.yaml", encoding="utf-8")) or {}
    except Exception:
        cfg = {}

    set_seed(cfg.get("seed", 42))
    df = load_daily()
    A, dates, materials = make_pivot(df)
    train_end, valid_end = chronological_split(
        A.shape[0], cfg.get("train_ratio", 0.70), cfg.get("valid_ratio", 0.15)
    )
    mean, std, season = compute_train_stats(A, dates, train_end)
    seq = cfg.get("sequence_length", 56)
    tensors = build_neural_tensors(A, dates, mean, std, season, seq)
    _, _, idx_te, _ = split_indices(tensors["T"], train_end, valid_end)

    j = len(materials)
    ckpt = root / "checkpoints"
    net_lstm, _ = load_checkpoint(ckpt / "LSTM_final.pt", j, cfg.get("lstm", {}))
    net_tcn, _ = load_checkpoint(ckpt / "TCN_final.pt", j, cfg.get("tcn", {}))

    rng = np.random.default_rng(42)
    n = min(300, len(idx_te))  # хватает для summary
    take = rng.choice(idx_te, size=n, replace=False)
    h = tensors["s"][take]
    c = tensors["c"][take]
    m = tensors["m"][take]

    out_dir = root / "results" / "error_analysis"

    print(f"SHAP-style neural: batch={n}, seq={h.shape[1]}")
    for name, net in [("LSTM", net_lstm), ("TCN", net_tcn)]:
        print(f"  {name}...")
        sv, X = attributions_for_net(net, h, c, m)
        plot_summary(sv, X, f"SHAP-style — {name}", out_dir / f"shap_{name.lower()}_summary.png")

    print("Done.")


if __name__ == "__main__":
    main()