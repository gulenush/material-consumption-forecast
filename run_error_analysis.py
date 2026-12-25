#!/usr/bin/env python3
"""Раздел 7: результаты и анализ ошибок на Test.

  python run_error_analysis.py
  python run_error_analysis.py --no-refresh
  python run_error_analysis.py --no-shap
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import predict_lightgbm, train_lightgbm
from src.data_utils import (
    build_neural_tensors,
    chronological_split,
    compute_train_stats,
    load_daily,
    make_pivot,
    project_root,
    split_indices,
)
from src.ensemble import search_neural_weights
from src.error_analysis import run_error_analysis
from src.metrics import wape
from src.train import load_checkpoint, predict_neural, set_seed


def rebuild_test_predictions() -> Path:
    """Пересчёт Test-прогнозов: LightGBM, LSTM, TCN, Neural (без Hybrid)."""
    root = project_root()
    try:
        import yaml
        with open(root / "configs" / "experiment.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    seed = cfg.get("seed", 42)
    seq = cfg.get("sequence_length", 56)
    set_seed(seed)

    df = load_daily()
    A, dates, materials = make_pivot(df)
    n, j = A.shape
    train_end, valid_end = chronological_split(
        n, cfg.get("train_ratio", 0.70), cfg.get("valid_ratio", 0.15)
    )
    mean, std, season = compute_train_stats(A, dates, train_end)
    tensors = build_neural_tensors(A, dates, mean, std, season, seq)
    _, idx_va, idx_te, _ = split_indices(tensors["T"], train_end, valid_end)

    ckpt = root / cfg.get("paths", {}).get("checkpoints", "checkpoints")
    lstm_cfg = cfg.get("lstm", {})
    tcn_cfg = cfg.get("tcn", {})

    net_lstm, _ = load_checkpoint(ckpt / "LSTM_final.pt", j, lstm_cfg)
    net_tcn, _ = load_checkpoint(ckpt / "TCN_final.pt", j, tcn_cfg)
    net_lstm_va = (
        load_checkpoint(ckpt / "LSTM_validation.pt", j, lstm_cfg)[0]
        if (ckpt / "LSTM_validation.pt").exists()
        else net_lstm
    )
    net_tcn_va = (
        load_checkpoint(ckpt / "TCN_validation.pt", j, tcn_cfg)[0]
        if (ckpt / "TCN_validation.pt").exists()
        else net_tcn
    )

    pred_lstm_va = predict_neural(net_lstm_va, "LSTM", idx_va, tensors, mean, std, season, dates)
    pred_tcn_va = predict_neural(net_tcn_va, "TCN", idx_va, tensors, mean, std, season, dates)
    pred_lstm_te = predict_neural(net_lstm, "LSTM", idx_te, tensors, mean, std, season, dates)
    pred_tcn_te = predict_neural(net_tcn, "TCN", idx_te, tensors, mean, std, season, dates)

    actual_va = A[tensors["T"][idx_va], tensors["M"][idx_va]]
    actual_te = A[tensors["T"][idx_te], tensors["M"][idx_te]]

    q, _ = search_neural_weights(pred_lstm_va, pred_tcn_va, actual_va)
    pred_neural_te = q * pred_lstm_te + (1.0 - q) * pred_tcn_te

    train_end_date = dates[train_end]
    valid_end_date = dates[valid_end]
    lgbm_model, gbm, feats = train_lightgbm(
        df, train_end_date, materials=materials, params=cfg.get("lightgbm")
    )
    lgbm_te_df = predict_lightgbm(lgbm_model, gbm, feats, valid_end_date)
    te_map = {
        (pd.Timestamp(r.date), str(r.material_code)): float(r.prediction)
        for r in lgbm_te_df.itertuples()
    }

    lgbm_te = []
    for i in idx_te:
        key = (dates[tensors["T"][i]], str(materials[int(tensors["M"][i])]))
        lgbm_te.append(te_map.get(key, np.nan))
    lgbm_te = np.asarray(lgbm_te, dtype=float)

    pred_df = pd.DataFrame({
        "date": pd.to_datetime(dates[tensors["T"][idx_te]]),
        "material_code": [materials[int(m)] for m in tensors["M"][idx_te]],
        "actual": actual_te.astype(float),
        "LightGBM": lgbm_te,
        "LSTM": pred_lstm_te.astype(float),
        "TCN": pred_tcn_te.astype(float),
        "Neural": pred_neural_te.astype(float),
    })

    out = root / "results" / "hybrid_test_predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out, index=False)

    print("Rebuilt predictions:", out)
    print(f"  Neural weights: q(LSTM)={q:.3f}, TCN={1 - q:.3f}")
    for c in ["LightGBM", "LSTM", "TCN", "Neural"]:
        col = pred_df[c].values
        m = np.isfinite(col)
        print(f"  {c}: WAPE={wape(pred_df['actual'].values[m], col[m]):.4f}%")
    return out


def main():
    parser = argparse.ArgumentParser(description="Error analysis (Test)")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--no-shap", action="store_true")
    parser.add_argument("--no-refresh", action="store_true",
                        help="Не пересчитывать predictions")
    args = parser.parse_args()

    print("=" * 60)
    print("РЕЗУЛЬТАТЫ И АНАЛИЗ ОШИБОК (Test)")
    print("=" * 60)

    if not args.no_refresh:
        rebuild_test_predictions()

    run_error_analysis(top_n=args.top, do_shap=not args.no_shap)


if __name__ == "__main__":
    main()