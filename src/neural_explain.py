"""Интерпретация LSTM/TCN: permutation importance по лагам истории."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


@torch.no_grad()
def _pick_batch(tensors: dict, indices: np.ndarray, n: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    take = indices if len(indices) <= n else rng.choice(indices, size=n, replace=False)
    return tensors["s"][take], tensors["c"][take], tensors["m"][take]


@torch.no_grad()
def permutation_importance_lags(
    net: nn.Module,
    h: torch.Tensor,
    cal: torch.Tensor,
    material: torch.Tensor,
    n_repeats: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """
    Для каждого лага t: перемешиваем h[:, t] по batch и смотрим,
    насколько меняется |pred|. Больше рост → важнее лаг.
    Возвращает (SEQ,) — средняя |Δ pred|.
    """
    net.eval()
    base = net(h, cal, material)  # (B,)
    seq = h.shape[1]
    rng = np.random.default_rng(seed)
    scores = np.zeros(seq, dtype=np.float64)

    for t in range(seq):
        deltas = []
        for r in range(n_repeats):
            h_perm = h.clone()
            idx = rng.permutation(h.shape[0])
            h_perm[:, t] = h[idx, t]
            pred = net(h_perm, cal, material)
            deltas.append((pred - base).abs().mean().item())
        scores[t] = float(np.mean(deltas))
    return scores


def plot_seq_importance(attr_lstm, attr_tcn, out: Path, title: str = "Permutation importance: лаги истории"):
    seq = len(attr_lstm)
    lags = np.arange(seq, 0, -1)  # 56 = самый старый, 1 = вчера

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, attr, name, color in [
        (axes[0], attr_lstm, "LSTM", "#1f77b4"),
        (axes[1], attr_tcn, "TCN", "#2ca02c"),
    ]:
        # attr[0] = самый старый, attr[-1] = вчера → для оси «лаг назад» разворачиваем
        ax.bar(lags, attr[::-1], color=color, width=1.0, alpha=0.85)
        ax.set_xlabel("Лаг (дней назад)")
        ax.set_title(name)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Среднее |Δ pred| при перестановке")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def explain_lstm_tcn(
    net_lstm: nn.Module,
    net_tcn: nn.Module,
    tensors: dict,
    idx_te: np.ndarray,
    out_dir: Path,
    n_samples: int = 128,
    n_steps: int = 32,  # не используется, оставлен для совместимости вызова
) -> Optional[Dict]:
    h, c, m = _pick_batch(tensors, idx_te, n_samples)
    print(f"  Permutation importance: batch={len(h)}, seq={h.shape[1]}")

    attr_lstm = permutation_importance_lags(net_lstm, h, c, m, n_repeats=3)
    attr_tcn = permutation_importance_lags(net_tcn, h, c, m, n_repeats=3)

    out = out_dir / "perm_importance_lstm_tcn.png"
    plot_seq_importance(attr_lstm, attr_tcn, out)
    print(f"  Plot → {out}")

    def tail_share(a: np.ndarray, k: int) -> float:
        return float(a[-k:].sum() / (a.sum() + 1e-12))

    summary = {
        "lstm_share_last7": tail_share(attr_lstm, 7),
        "lstm_share_last14": tail_share(attr_lstm, 14),
        "tcn_share_last7": tail_share(attr_tcn, 7),
        "tcn_share_last14": tail_share(attr_tcn, 14),
    }
    print(
        f"  LSTM: last7={summary['lstm_share_last7']:.1%}, last14={summary['lstm_share_last14']:.1%} | "
        f"TCN: last7={summary['tcn_share_last7']:.1%}, last14={summary['tcn_share_last14']:.1%}"
    )
    return {"attr_lstm": attr_lstm, "attr_tcn": attr_tcn, "summary": summary, "path": str(out)}