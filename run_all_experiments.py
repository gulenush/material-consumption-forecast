#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data_utils import project_root
from src.train import set_seed


def main():
    set_seed(42)
    root = project_root()
    results = root / "results"
    results.mkdir(exist_ok=True)

    print("  ЭКСПЕРИМЕНТ 1 / 3  —  LightGBM baseline")
    from run_baseline import main as run_bl
    run_bl()

    print("  ЭКСПЕРИМЕНТ 2 / 3  —  LSTM + Residual TCN")
    from src.train import run_training
    neural_metrics = run_training(retrain=False)

    print("  ЭКСПЕРИМЕНТ 3 / 3  —  Гибридный ансамбль")
    from src.ensemble import run_ensemble_experiment
    hybrid_summary = run_ensemble_experiment(use_fixed_weights=True)

    # ---- Сводная таблица ----
    rows = [
        {"model": "LightGBM", "role": "baseline", "test_wape_pct": hybrid_summary["test_wape_by_model"]["LightGBM"]},
        {"model": "LSTM", "role": "основная нейросеть", "test_wape_pct": hybrid_summary["test_wape_by_model"]["LSTM"]},
        {"model": "Residual TCN", "role": "улучшенная нейросеть", "test_wape_pct": hybrid_summary["test_wape_by_model"]["TCN"]},
        {"model": "LSTM + TCN", "role": "нейросетевой ансамбль", "test_wape_pct": hybrid_summary["test_wape_by_model"]["Neural"]},
        {"model": "Hybrid (LSTM+TCN+LGBM)", "role": "гибридный ансамбль", "test_wape_pct": hybrid_summary["test_wape_by_model"]["Hybrid"]},
    ]
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(results / "experiment_comparison.csv", index=False)

    print("\n" + "-" * 60)
    print("СВОДНАЯ ТАБЛИЦА (Test WAPE, %)")
    print("-" * 60)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- График сравнения ----
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = ["#94a3b8", "#3b82f6", "#8b5cf6", "#06b6d4", "#10b981"]
    bars = ax.barh(summary_df["model"][::-1], summary_df["test_wape_pct"][::-1], color=colors[::-1])
    ax.set_xlabel("Test WAPE, %")
    ax.set_title("Сравнение моделей")
    for bar, val in zip(bars, summary_df["test_wape_pct"][::-1]):
        ax.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"{val:.3f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(summary_df["test_wape_pct"]) * 1.25)
    fig.tight_layout()
    fig.savefig(results / "model_comparison.png", dpi=160)
    plt.close()
    print("-" * 60)
    print(f"\nГрафик: results/model_comparison.png")
    print("Готово.")


if __name__ == "__main__":
    main()
