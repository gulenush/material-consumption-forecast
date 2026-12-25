#!/usr/bin/env python3
"""Permutation importance по лагам для LSTM и TCN (без Captum)."""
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


@torch.no_grad()
def perm_importance(net, h, cal, material, n_repeats=3, seed=0):
    net.eval()
    base = net(h, cal, material)
    seq = h.shape[1]
    rng = np.random.default_rng(seed)
    scores = np.zeros(seq, dtype=np.float64)
    for t in range(seq):
        deltas = []
        for _ in range(n_repeats):
            hp = h.clone()
            hp[:, t] = h[rng.permutation(h.shape[0]), t]
            deltas.append((net(hp, cal, material) - base).abs().mean().item())
        scores[t] = float(np.mean(deltas))
    return scores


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
    take = rng.choice(idx_te, size=min(128, len(idx_te)), replace=False)
    h = tensors["s"][take]
    c = tensors["c"][take]
    m = tensors["m"][take]

    print(f"batch={len(h)}, seq={h.shape[1]}")
    attr_lstm = perm_importance(net_lstm, h, c, m)
    attr_tcn = perm_importance(net_tcn, h, c, m)

    def tail(a, k):
        return float(a[-k:].sum() / (a.sum() + 1e-12))

    print(
        f"LSTM: last7={tail(attr_lstm, 7):.1%}, last14={tail(attr_lstm, 14):.1%} | "
        f"TCN: last7={tail(attr_tcn, 7):.1%}, last14={tail(attr_tcn, 14):.1%}"
    )

    lags = np.arange(seq, 0, -1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, attr, name, color in [
        (axes[0], attr_lstm, "LSTM", "#1f77b4"),
        (axes[1], attr_tcn, "TCN", "#2ca02c"),
    ]:
        ax.bar(lags, attr[::-1], color=color, width=1.0, alpha=0.85)
        ax.set_xlabel("Лаг (дней назад)")
        ax.set_title(name)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Среднее |Δ pred|")
    fig.suptitle("Permutation importance: лаги истории", fontsize=12)
    plt.tight_layout()

    out = root / "results" / "error_analysis" / "perm_importance_lstm_tcn.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close()
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()