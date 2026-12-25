
"""Метрики качества прогноза."""
from __future__ import annotations

import numpy as np


def wape(y_true, y_pred) -> float:
    """Weighted Absolute Percentage Error, %.

    WAPE = 100 * sum|y - ŷ| / sum|y|
    Глобальная метрика по всем наблюдениям (материалы × дни).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    denom = np.abs(y_true).sum()

    if denom < 1e-12:
        return float("nan")

    return float(
        100.0 * np.abs(y_true - y_pred).sum() / denom
    )


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    return float(
        np.sqrt(np.mean((y_true - y_pred) ** 2))
    )
