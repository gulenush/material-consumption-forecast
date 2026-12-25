"""Загрузка данных, хронологический сплит, подготовка признаков."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_daily(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or (project_root() / "data" / "daily.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    assert not df.duplicated(["date", "material_code"]).any()
    return df


def make_pivot(df: pd.DataFrame) -> Tuple[np.ndarray, pd.DatetimeIndex, list]:
    """Возвращает матрицу расхода A[t, j], даты, список кодов материалов."""
    piv = df.pivot(index="date", columns="material_code", values="consumption_qty").sort_index()
    A = piv.to_numpy(dtype=np.float32)
    return A, piv.index, list(piv.columns)


def chronological_split(n: int, train_ratio: float = 0.70, valid_ratio: float = 0.15):
    train_end = int(n * train_ratio)
    valid_end = int(n * (train_ratio + valid_ratio))
    return train_end, valid_end


def compute_train_stats(A: np.ndarray, dates: pd.DatetimeIndex, train_end: int):
    """mean и std по Train + сезонность дня недели (median).

    Возвращает mean, std, season[j, 7].
    """
    mean = A[:train_end].mean(axis=0).astype(np.float32)
    std = A[:train_end].std(axis=0).astype(np.float32)
    std = np.maximum(std, mean * 0.15 + 1e-3)

    j = A.shape[1]
    season = np.ones((j, 7), dtype=np.float32)
    for mat in range(j):
        for w in range(7):
            mask = dates[:train_end].dayofweek == w
            if mask.sum() > 5:
                season[mat, w] = float(np.median(A[:train_end, mat][mask]))
        season[mat] = np.maximum(season[mat] / (season[mat].mean() + 1e-6), 0.05)
    return mean, std, season


def build_neural_tensors(
    A: np.ndarray,
    dates: pd.DatetimeIndex,
    mean: np.ndarray,
    std: np.ndarray,
    season: np.ndarray,
    seq: int = 56,
):
    """Окна длины seq + календарные признаки целевого дня.

    Нормализация: (x - mean) / std.
    И LSTM, и TCN используют одни и те же тензоры s / y.
    """
    n, j = A.shape
    xs, cal, mat_idx, ys, ts = [], [], [], [], []

    for t in range(seq, n):
        w = int(dates[t].dayofweek)
        target_cal = [
            np.sin(w * 2 * np.pi / 7),
            np.cos(w * 2 * np.pi / 7),
            np.sin(dates[t].dayofyear * 2 * np.pi / 365.25),
            np.cos(dates[t].dayofyear * 2 * np.pi / 365.25),
            dates[t].month / 12.0,
            1.0 if w >= 5 else 0.0,
        ]
        for mat in range(j):
            hist = (A[t - seq : t, mat] - mean[mat]) / std[mat]
            y = (A[t, mat] - mean[mat]) / std[mat]
            xs.append(hist)
            cal.append(target_cal)
            mat_idx.append(mat)
            ys.append(y)
            ts.append(t)

    s = torch.tensor(np.asarray(xs, dtype=np.float32))
    c = torch.tensor(np.asarray(cal, dtype=np.float32))
    m = torch.tensor(np.asarray(mat_idx, dtype=np.int64))
    y = torch.tensor(np.asarray(ys, dtype=np.float32))
    T = np.asarray(ts, dtype=np.int64)
    M = np.asarray(mat_idx, dtype=np.int64)

    train_end = int(0.70 * n)
    share = A[:train_end].sum(axis=0)
    share = share / (share.sum() + 1e-8)
    weight = torch.tensor(share[M], dtype=torch.float32)

    return {
        "s": s,
        "s_ds": s,
        "c": c,
        "m": m,
        "y": y,
        "y_ds": y,
        "T": T,
        "M": M,
        "weight": weight,
    }


def split_indices(T: np.ndarray, train_end: int, valid_end: int):
    idx_tr = np.where(T < train_end)[0]
    idx_va = np.where((T >= train_end) & (T < valid_end))[0]
    idx_te = np.where(T >= valid_end)[0]
    idx_tv = np.where(T < valid_end)[0]
    return idx_tr, idx_va, idx_te, idx_tv


def make_dataset(tensors: dict, arch: str, indices: np.ndarray) -> TensorDataset:
    return TensorDataset(
        tensors["s"][indices],
        tensors["c"][indices],
        tensors["m"][indices],
        tensors["y"][indices],
        tensors["weight"][indices],
    )