
"""Baseline: LightGBM на лагах и календарных признаках."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .metrics import wape, mae, rmse


def build_lgbm_features(
    df: pd.DataFrame,
    materials: Optional[List[str]] = None,
    lags: Optional[List[int]] = None,
    rolling_windows: Optional[List[int]] = None,
) -> Tuple[pd.DataFrame, list]:
    """Признаки: material_code, day_of_week, лаги и rolling mean.

    Все lag и rolling-признаки рассчитываются только по прошлым
    наблюдениям с использованием shift(1).
    """
    lags = list(lags) if lags is not None else [1, 7, 14]
    rolling_windows = (
        list(rolling_windows)
        if rolling_windows is not None
        else [7]
    )

    gbm = df[
        ["date", "material_code", "consumption_qty"]
    ].copy()

    gbm = gbm.sort_values(
        ["material_code", "date"]
    ).reset_index(drop=True)

    for lag in lags:
        gbm[f"lag_{lag}"] = (
            gbm.groupby("material_code")[
                "consumption_qty"
            ].shift(lag)
        )

    for period in rolling_windows:
        gbm[f"rolling_mean_{period}"] = (
            gbm.groupby("material_code")[
                "consumption_qty"
            ].transform(
                lambda s: s.shift(1).rolling(
                    period,
                    min_periods=period,
                ).mean()
            )
        )

    gbm["day_of_week"] = gbm["date"].dt.dayofweek
    gbm = gbm.dropna().reset_index(drop=True)

    if materials is not None:
        gbm["material_code"] = pd.Categorical(
            gbm["material_code"],
            categories=materials,
        )
    else:
        gbm["material_code"] = (
            gbm["material_code"].astype("category")
        )

    feature_cols = (
        ["material_code", "day_of_week"]
        + [f"lag_{lag}" for lag in lags]
        + [
            f"rolling_mean_{window}"
            for window in rolling_windows
        ]
    )

    return gbm, feature_cols


def train_lightgbm(
    df: pd.DataFrame,
    train_end_date,
    materials: Optional[List[str]] = None,
    params: Optional[dict] = None,
    valid_start_date=None,
    **kwargs,
) -> Tuple[LGBMRegressor, pd.DataFrame, list]:
    """Обучает LightGBM только на Train."""
    params = dict(params or {})

    lags = params.get("lags", [1, 7, 14])
    rolling_windows = params.get(
        "rolling_windows", [7]
    )

    gbm, feature_cols = build_lgbm_features(
        df,
        materials=materials,
        lags=lags,
        rolling_windows=rolling_windows,
    )

    mask_tr = gbm["date"] < train_end_date

    model = LGBMRegressor(
        n_estimators=int(params.get("n_estimators", 120)),
        learning_rate=float(
            params.get("learning_rate", 0.08)
        ),
        num_leaves=int(params.get("num_leaves", 16)),
        max_depth=int(params.get("max_depth", 5)),
        min_child_samples=int(
            params.get("min_child_samples", 30)
        ),
        subsample=float(params.get("subsample", 0.75)),
        colsample_bytree=float(
            params.get("colsample_bytree", 0.75)
        ),
        reg_lambda=float(params.get("reg_lambda", 1.5)),
        random_state=int(params.get("random_state", 42)),
        verbosity=-1,
        n_jobs=1,
    )

    model.fit(
        gbm.loc[mask_tr, feature_cols],
        gbm.loc[mask_tr, "consumption_qty"],
        categorical_feature=["material_code"],
    )

    return model, gbm, feature_cols


def predict_lightgbm(
    model: LGBMRegressor,
    gbm: pd.DataFrame,
    feature_cols: list,
    start,
    end=None,
) -> pd.DataFrame:
    """Прогноз на интервале [start, end)."""
    mask = gbm["date"] >= start

    if end is not None:
        mask &= gbm["date"] < end

    sub = gbm.loc[mask].copy()

    sub["prediction"] = np.maximum(
        0.0,
        model.predict(sub[feature_cols]),
    )

    return sub


def evaluate_lightgbm(pred_df: pd.DataFrame) -> float:
    """WAPE в процентах. Сохранено для совместимости."""
    return wape(
        pred_df["consumption_qty"].values,
        pred_df["prediction"].values,
    )


def evaluate_lightgbm_metrics(
    pred_df: pd.DataFrame,
) -> Dict[str, float]:
    """Рассчитывает WAPE, MAE и RMSE."""
    actual = pred_df[
        "consumption_qty"
    ].to_numpy(dtype=np.float64)

    prediction = pred_df[
        "prediction"
    ].to_numpy(dtype=np.float64)

    return {
        "wape_pct": wape(actual, prediction),
        "mae_t": mae(actual, prediction),
        "rmse_t": rmse(actual, prediction),
    }


def run_baseline(data_path=None) -> Dict:
    """Полный прогон LightGBM baseline."""
    from .data_utils import (
        chronological_split,
        load_daily,
        make_pivot,
        project_root,
    )

    root = project_root()

    try:
        import yaml

        with open(
            root / "configs" / "experiment.yaml",
            encoding="utf-8",
        ) as f:
            cfg = yaml.safe_load(f) or {}

    except Exception:
        cfg = {}

    df = load_daily(data_path)
    A, dates, materials = make_pivot(df)

    train_end, valid_end = chronological_split(
        A.shape[0],
        cfg.get("train_ratio", 0.70),
        cfg.get("valid_ratio", 0.15),
    )

    train_end_date = dates[train_end]
    valid_end_date = dates[valid_end]

    print(f"Train -> {train_end_date.date()}")
    print(
        f"Valid: {train_end_date.date()} -> "
        f"{dates[valid_end - 1].date()}"
    )
    print(
        f"Test:  {valid_end_date.date()} -> "
        f"{dates[-1].date()}"
    )

    model, gbm, feature_cols = train_lightgbm(
        df,
        train_end_date,
        materials=materials,
        params=cfg.get("lightgbm"),
    )

    pred_va = predict_lightgbm(
        model,
        gbm,
        feature_cols,
        train_end_date,
        valid_end_date,
    )

    pred_te = predict_lightgbm(
        model,
        gbm,
        feature_cols,
        valid_end_date,
    )

    va = evaluate_lightgbm_metrics(pred_va)
    te = evaluate_lightgbm_metrics(pred_te)

    print(
        "\nLightGBM — Validation:"
        f"\n  WAPE: {va['wape_pct']:.3f}%"
        f"\n  MAE:  {va['mae_t']:.4f} т"
        f"\n  RMSE: {va['rmse_t']:.4f} т"
    )

    print(
        "\nLightGBM — Test:"
        f"\n  WAPE: {te['wape_pct']:.3f}%"
        f"\n  MAE:  {te['mae_t']:.4f} т"
        f"\n  RMSE: {te['rmse_t']:.4f} т"
    )

    results_dir = (
        root
        / cfg.get("paths", {}).get("results", "results")
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    out = {
        "model": "baseline(LightGBM)",
        "validation_wape_pct": va["wape_pct"],
        "validation_mae_t": va["mae_t"],
        "validation_rmse_t": va["rmse_t"],
        "test_wape_pct": te["wape_pct"],
        "test_mae_t": te["mae_t"],
        "test_rmse_t": te["rmse_t"],
    }

    pd.DataFrame([out]).to_csv(
        results_dir / "baseline_metrics.csv",
        index=False,
    )

    return out
