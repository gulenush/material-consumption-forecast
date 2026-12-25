"""Гибридный ансамбль: LSTM + TCN + LightGBM.

Веса подбираются только на Validation. На Test применяется фиксированная смесь.
Каждый запуск перезаписывает results/hybrid_test_predictions.csv для error_analysis.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .baseline import evaluate_lightgbm, predict_lightgbm, train_lightgbm
from .data_utils import (
    build_neural_tensors,
    chronological_split,
    compute_train_stats,
    load_daily,
    make_pivot,
    project_root,
    split_indices,
)
from .metrics import wape
from .train import load_checkpoint, predict_neural, set_seed


def search_neural_weights(
    pred_lstm: np.ndarray,
    pred_tcn: np.ndarray,
    actual: np.ndarray,
    grid: int = 21,
) -> Tuple[float, float]:
    best_q, best_score = 0.5, 1e9
    for q in np.linspace(0.0, 1.0, grid):
        blend = q * pred_lstm + (1.0 - q) * pred_tcn
        score = wape(actual, blend)
        if score < best_score:
            best_score, best_q = score, float(q)
    return best_q, best_score


def search_hybrid_alpha(
    pred_neural: np.ndarray,
    pred_lgbm: np.ndarray,
    actual: np.ndarray,
    grid: int = 11,
    max_alpha: float = 0.5,
) -> Tuple[float, float]:
    best_a, best_score = 0.0, 1e9
    for a in np.linspace(0.0, max_alpha, grid):
        blend = (1.0 - a) * pred_neural + a * pred_lgbm
        score = wape(actual, blend)
        if score < best_score:
            best_score, best_a = score, float(a)
    return best_a, best_score


def run_ensemble(
    search: bool = False,
    data_path: Path | None = None,
    q: Optional[float] = None,
    alpha: Optional[float] = None,
) -> Dict:
    root = project_root()
    try:
        import yaml
        with open(root / "configs" / "experiment.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except Exception:
        cfg = {}

    seed = cfg.get("seed", 42)
    seq = cfg.get("sequence_length", 56)
    train_ratio = cfg.get("train_ratio", 0.70)
    valid_ratio = cfg.get("valid_ratio", 0.15)
    lstm_cfg = cfg.get("lstm", {})
    tcn_cfg = cfg.get("tcn", {})

    set_seed(seed)
    df = load_daily(data_path)
    A, dates, materials = make_pivot(df)
    n, j = A.shape
    train_end, valid_end = chronological_split(n, train_ratio, valid_ratio)
    mean, std, season = compute_train_stats(A, dates, train_end)
    tensors = build_neural_tensors(A, dates, mean, std, season, seq)
    idx_tr, idx_va, idx_te, idx_tv = split_indices(tensors["T"], train_end, valid_end)

    ckpt_dir = root / cfg.get("paths", {}).get("checkpoints", "checkpoints")
    results_dir = root / cfg.get("paths", {}).get("results", "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- нейросети ---
    net_lstm, _ = load_checkpoint(ckpt_dir / "LSTM_final.pt", j, lstm_cfg)
    net_tcn, _ = load_checkpoint(ckpt_dir / "TCN_final.pt", j, tcn_cfg)
    lstm_val_path = ckpt_dir / "LSTM_validation.pt"
    tcn_val_path = ckpt_dir / "TCN_validation.pt"
    net_lstm_va = load_checkpoint(lstm_val_path, j, lstm_cfg)[0] if lstm_val_path.exists() else net_lstm
    net_tcn_va = load_checkpoint(tcn_val_path, j, tcn_cfg)[0] if tcn_val_path.exists() else net_tcn

    pred_lstm_va = predict_neural(net_lstm_va, "LSTM", idx_va, tensors, mean, std, season, dates)
    pred_tcn_va = predict_neural(net_tcn_va, "TCN", idx_va, tensors, mean, std, season, dates)
    pred_lstm_te = predict_neural(net_lstm, "LSTM", idx_te, tensors, mean, std, season, dates)
    pred_tcn_te = predict_neural(net_tcn, "TCN", idx_te, tensors, mean, std, season, dates)

    actual_va = A[tensors["T"][idx_va], tensors["M"][idx_va]]
    actual_te = A[tensors["T"][idx_te], tensors["M"][idx_te]]

    lstm_va = wape(actual_va, pred_lstm_va)
    lstm_te = wape(actual_te, pred_lstm_te)
    tcn_va = wape(actual_va, pred_tcn_va)
    tcn_te = wape(actual_te, pred_tcn_te)

    # --- Neural mix ---
    if search or q is None:
        q, neural_va = search_neural_weights(pred_lstm_va, pred_tcn_va, actual_va)
    else:
        q = float(q)
        neural_va = wape(actual_va, q * pred_lstm_va + (1 - q) * pred_tcn_va)

    pred_neural_va = q * pred_lstm_va + (1 - q) * pred_tcn_va
    pred_neural_te = q * pred_lstm_te + (1 - q) * pred_tcn_te
    neural_te = wape(actual_te, pred_neural_te)

    # --- LightGBM ---
    train_end_date = dates[train_end]
    valid_end_date = dates[valid_end]
    lgbm_model, gbm, feature_cols = train_lightgbm(
        df, train_end_date, materials=materials, params=cfg.get("lightgbm")
    )
    pred_lgbm_va_df = predict_lightgbm(lgbm_model, gbm, feature_cols, train_end_date, valid_end_date)
    pred_lgbm_te_df = predict_lightgbm(lgbm_model, gbm, feature_cols, valid_end_date)
    lgbm_va = evaluate_lightgbm(pred_lgbm_va_df)
    lgbm_te = evaluate_lightgbm(pred_lgbm_te_df)

    lgbm_va_map = {
        (pd.Timestamp(r.date), str(r.material_code)): float(r.prediction)
        for r in pred_lgbm_va_df.itertuples()
    }
    lgbm_te_map = {
        (pd.Timestamp(r.date), str(r.material_code)): float(r.prediction)
        for r in pred_lgbm_te_df.itertuples()
    }

    def align(indices, mapping):
        out = []
        for i in indices:
            t = tensors["T"][i]
            m = tensors["M"][i]
            key = (dates[t], str(materials[m]))
            out.append(mapping.get(key, np.nan))
        return np.asarray(out, dtype=float)

    lgbm_va_al = align(idx_va, lgbm_va_map)
    lgbm_te_al = align(idx_te, lgbm_te_map)
    mask_va = np.isfinite(lgbm_va_al)
    mask_te = np.isfinite(lgbm_te_al)

    # --- Hybrid ---
    if search or alpha is None:
        alpha, hybrid_va = search_hybrid_alpha(
            pred_neural_va[mask_va], lgbm_va_al[mask_va], actual_va[mask_va]
        )
    else:
        alpha = float(alpha)
        hybrid_va = wape(
            actual_va[mask_va],
            (1 - alpha) * pred_neural_va[mask_va] + alpha * lgbm_va_al[mask_va],
        )

    hybrid_te_on_mask = (1 - alpha) * pred_neural_te[mask_te] + alpha * lgbm_te_al[mask_te]
    hybrid_te = wape(actual_te[mask_te], hybrid_te_on_mask)

    # полные векторы длины idx_te (где нет LGBM — Hybrid = Neural)
    lgbm_te_full = np.where(mask_te, lgbm_te_al, np.nan)
    hybrid_te_full = pred_neural_te.copy()
    hybrid_te_full[mask_te] = hybrid_te_on_mask

    # ========== SAVE TEST PREDICTIONS (для error_analysis) ==========
    pred_df = pd.DataFrame({
        "date": pd.to_datetime(dates[tensors["T"][idx_te]]),
        "material_code": [materials[int(m)] for m in tensors["M"][idx_te]],
        "actual": actual_te.astype(float),
        "LSTM": pred_lstm_te.astype(float),
        "TCN": pred_tcn_te.astype(float),
        "LightGBM": lgbm_te_full.astype(float),
        "Neural": pred_neural_te.astype(float),
        "Hybrid": hybrid_te_full.astype(float),
    })
    pred_path = results_dir / "hybrid_test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"Test predictions → {pred_path}  ({len(pred_df)} rows)")

    # контроль: WAPE из CSV должен совпасть с summary
    for col, score in [
        ("LSTM", lstm_te),
        ("TCN", tcn_te),
        ("Neural", neural_te),
        ("Hybrid", wape(pred_df["actual"].values, pred_df["Hybrid"].values)),
    ]:
        csv_wape = wape(pred_df["actual"].values, pred_df[col].values)
        print(f"  check {col}: summary/metric={score:.4f}%  csv={csv_wape:.4f}%")
    # ========== END SAVE ==========

    summary = {
        "lstm_share": q,
        "tcn_share": 1.0 - q,
        "lightgbm_share": alpha,
        "q": q,
        "alpha": alpha,
        "validation_wape_hybrid": hybrid_va,
        "test_wape_hybrid": hybrid_te,
        "test_wape_by_model": {
            "baseline(LightGBM)": lgbm_te,
            "LSTM": lstm_te,
            "TCN": tcn_te,
            "Neural": neural_te,
            "Hybrid": hybrid_te,
        },
        "validation_wape_by_model": {
            "baseline(LightGBM)": lgbm_va,
            "LSTM": lstm_va,
            "TCN": tcn_va,
            "Neural": neural_va,
            "Hybrid": hybrid_va,
        },
        "selection": "weights selected only on validation",
    }

    rows = []
    for name in ["baseline(LightGBM)", "LSTM", "TCN", "Neural", "Hybrid"]:
        rows.append({
            "model": name,
            "val_wape": summary["validation_wape_by_model"][name],
            "test_wape": summary["test_wape_by_model"][name],
        })
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(results_dir / "hybrid_model_comparison.csv", index=False)

    import json
    with open(results_dir / "hybrid_weights_and_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(cmp_df))
        w = 0.35
        ax.bar(x - w / 2, cmp_df["val_wape"], w, label="Validation", color="#4C72B0")
        ax.bar(x + w / 2, cmp_df["test_wape"], w, label="Test", color="#55A868")
        ax.set_xticks(x)
        ax.set_xticklabels(cmp_df["model"], rotation=15, ha="right")
        ax.set_ylabel("WAPE, %")
        ax.set_title("Model comparison")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        fig.savefig(results_dir / "model_comparison.png", dpi=140)
        plt.close(fig)
    except Exception as e:
        print("plot skip:", e)

    print("\n=== Ensemble summary ===")
    print(cmp_df.to_string(index=False))
    print(f"\nWeights: LSTM q={q:.3f}, LightGBM α={alpha:.3f}")
    return summary