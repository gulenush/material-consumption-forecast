"""Результаты и анализ ошибок (Test)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_utils import chronological_split, load_daily, make_pivot, project_root
from .metrics import wape

MODEL_COLS = ["LightGBM", "LSTM", "TCN", "Neural"]
DISPLAY = {
    "LightGBM": "baseline(LightGBM)",
    "LSTM": "LSTM",
    "TCN": "TCN",
    "Neural": "Neural",
}
DOW_NAMES = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def _results_dir() -> Path:
    return project_root() / "results"


def load_test_predictions(path: Optional[Path] = None) -> pd.DataFrame:
    path = path or (_results_dir() / "hybrid_test_predictions.csv")
    if not path.exists():
        raise FileNotFoundError(
            f"Нет {path}. Запустите: python run_error_analysis.py "
            f"или python run_ensemble.py --search"
        )
    df = pd.read_csv(path, parse_dates=["date"])
    need = {"date", "material_code", "actual", *MODEL_COLS}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"В predictions нет колонок: {missing}")
    return df


def metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in MODEL_COLS:
        y = df["actual"].values
        p = df[col].values
        m = np.isfinite(p)
        err = y[m] - p[m]
        rows.append({
            "model": DISPLAY[col],
            "test_wape_pct": wape(y[m], p[m]),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
        })
    return pd.DataFrame(rows)


def wape_by_material(df: pd.DataFrame, model_col: str = "TCN") -> pd.DataFrame:
    rows = []
    for mat, g in df.groupby("material_code"):
        rows.append({
            "material_code": mat,
            "test_wape_pct": wape(g["actual"].values, g[model_col].values),
            "n": len(g),
            "mean_actual": float(g["actual"].mean()),
        })
    return (
        pd.DataFrame(rows)
        .sort_values("test_wape_pct", ascending=False)
        .reset_index(drop=True)
    )


def wape_by_weekday(df: pd.DataFrame, model_col: str = "TCN") -> pd.DataFrame:
    d = df.copy()
    d["dow"] = d["date"].dt.dayofweek
    rows = []
    for dow in range(7):
        g = d[d["dow"] == dow]
        if len(g) == 0:
            continue
        rows.append({
            "dow": dow,
            "day": DOW_NAMES[dow],
            "test_wape_pct": wape(g["actual"].values, g[model_col].values),
            "n": len(g),
            "mean_actual": float(g["actual"].mean()),
        })
    return pd.DataFrame(rows)


def top_errors(df: pd.DataFrame, model_col: str = "TCN", n: int = 15) -> pd.DataFrame:
    d = df.copy()
    d["error"] = d[model_col] - d["actual"]
    d["abs_error"] = d["error"].abs()
    d["rel_error_pct"] = np.where(
        d["actual"].abs() > 1e-6,
        100.0 * d["error"] / d["actual"],
        np.nan,
    )
    top = d.nlargest(n, "abs_error")[
        ["date", "material_code", "actual", model_col, "error", "abs_error", "rel_error_pct"]
    ].rename(columns={model_col: "prediction"})
    return top.reset_index(drop=True)


def plot_metrics_bar(metrics: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(metrics))
    ax.bar(x, metrics["test_wape_pct"], color="#4C72B0")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["model"], rotation=15, ha="right")
    ax.set_ylabel("Test WAPE, %")
    ax.set_title("Сравнение моделей на Test")
    ax.grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(metrics["test_wape_pct"]):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_error_histograms(df: pd.DataFrame, out: Path):
    models = ["LightGBM", "LSTM", "TCN"]
    errors = {col: (df["actual"].values - df[col].values) for col in models}
    all_err = np.concatenate(list(errors.values()))
    lo, hi = np.percentile(all_err, 0.5), np.percentile(all_err, 99.5)
    pad = 0.05 * (hi - lo + 1e-6)
    bins = np.linspace(lo - pad, hi + pad, 41)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, col in zip(axes, models):
        ax.hist(errors[col], bins=bins, color="#4C72B0", alpha=0.85, edgecolor="white")
        ax.axvline(0, color="red", ls="--", lw=1)
        ax.set_title(DISPLAY[col])
        ax.set_xlabel("error = actual − prediction")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("count")
    fig.suptitle("Распределение ошибок на Test (общая шкала)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_scatter_fact_pred(df: pd.DataFrame, out: Path, model_col: str):
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.scatter(df["actual"], df[model_col], s=8, alpha=0.35, c="#4C72B0")
    lim = max(df["actual"].max(), df[model_col].max()) * 1.02
    ax.plot([0, lim], [0, lim], "r--", lw=1.2, label="y = ŷ")
    ax.set_xlabel("Факт, тонны")
    ax.set_ylabel("Прогноз, тонны")
    ax.set_title(f"Факт vs прогноз — {DISPLAY.get(model_col, model_col)}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    plt.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_wape_by_material(by_mat: pd.DataFrame, out: Path, title: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(by_mat["material_code"], by_mat["test_wape_pct"], color="#55A868")
    ax.set_xlabel("Test WAPE, %")
    ax.set_title(title)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_wape_by_weekday(by_dow: pd.DataFrame, out: Path, model_name: str = "TCN"):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(by_dow["day"], by_dow["test_wape_pct"], color="#8172B2")
    ax.set_ylabel("Test WAPE, %")
    ax.set_title(f"WAPE по дню недели — {model_name}")
    ax.grid(True, axis="y", alpha=0.3)
    for i, v in enumerate(by_dow["test_wape_pct"].values):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def run_shap_lightgbm(out_dir: Path, max_samples: int = 800) -> Optional[Path]:
    try:
        import shap
    except ImportError:
        print("  [SHAP] pip install shap")
        return None

    from .baseline import train_lightgbm

    root = project_root()
    try:
        import yaml
        with open(root / "configs" / "experiment.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    df = load_daily()
    A, dates, materials = make_pivot(df)
    train_end, _ = chronological_split(
        A.shape[0], cfg.get("train_ratio", 0.70), cfg.get("valid_ratio", 0.15)
    )
    train_end_date = dates[train_end]
    model, gbm, feature_cols = train_lightgbm(
        df, train_end_date, materials=materials, params=cfg.get("lightgbm")
    )

    plot_features = [c for c in feature_cols if c != "material_code"] or list(feature_cols)
    mask = gbm["date"] >= train_end_date
    X = gbm.loc[mask, feature_cols].copy()
    if len(X) > max_samples:
        X = X.sample(max_samples, random_state=42)

    contrib = model.predict(X, pred_contrib=True)
    shap_all = np.asarray(contrib)[:, :-1]
    idx = [feature_cols.index(c) for c in plot_features]
    shap_values = shap_all[:, idx]

    X_plot = X[plot_features].copy()
    for c in X_plot.columns:
        if str(X_plot[c].dtype) == "category" or X_plot[c].dtype == object:
            X_plot[c] = pd.Categorical(X_plot[c]).codes.astype(float)
        else:
            X_plot[c] = X_plot[c].astype(float)

    out = out_dir / "shap_lightgbm_summary.png"
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_values, X_plot, feature_names=plot_features, show=False, max_display=12
    )
    plt.title("SHAP — baseline(LightGBM)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  SHAP → {out}")
    return out


def run_error_analysis(
    predictions_path: Optional[Path] = None,
    top_n: int = 15,
    do_shap: bool = True,
) -> Dict:
    out_dir = _results_dir() / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_test_predictions(predictions_path)
    print(f"Test predictions: {len(df)} rows, materials={df.material_code.nunique()}")

    metrics = metrics_table(df)
    metrics.to_csv(out_dir / "test_metrics.csv", index=False)
    print("\n=== Test metrics ===")
    print(metrics.to_string(index=False))

    by_mat = wape_by_material(df, "TCN")
    by_mat.to_csv(out_dir / "wape_by_material_tcn.csv", index=False)

    by_dow = wape_by_weekday(df, "TCN")
    by_dow.to_csv(out_dir / "wape_by_weekday_tcn.csv", index=False)

    top = top_errors(df, "TCN", n=top_n)
    top.to_csv(out_dir / "top_errors_tcn.csv", index=False)
    print(f"\n=== Top-{top_n} errors (TCN) ===")
    print(top.to_string(index=False))

    plot_metrics_bar(metrics, out_dir / "metrics_bar.png")
    plot_error_histograms(df, out_dir / "error_histograms.png")
    for col in ["LightGBM", "LSTM", "TCN", "Neural"]:
        plot_scatter_fact_pred(df, out_dir / f"scatter_{col.lower()}.png", col)
    plot_wape_by_material(by_mat, out_dir / "wape_by_material.png", "WAPE по материалам (TCN)")
    plot_wape_by_weekday(by_dow, out_dir / "wape_by_weekday.png", "TCN")

    shap_path = None
    if do_shap:
        print("\n=== SHAP (LightGBM) ===")
        shap_path = run_shap_lightgbm(out_dir)

    lines = [
        "# Анализ ошибок (Test)",
        "",
        "## Метрики",
        metrics.to_string(index=False),
        "",
        f"## Топ-{top_n} ошибок (TCN)",
        top.to_string(index=False),
        "",
        "## WAPE по материалам (TCN)",
        by_mat.to_string(index=False),
        "",
        "## WAPE по дню недели (TCN)",
        by_dow.to_string(index=False),
        "",
        "## Графики",
        "- metrics_bar.png",
        "- error_histograms.png — LightGBM, LSTM, TCN",
        "- scatter_lightgbm/lstm/tcn/neural.png",
        "- wape_by_material.png, wape_by_weekday.png — TCN",
        "- shap_lightgbm_summary.png",
    ]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nАртефакты → {out_dir}")
    return {
        "metrics": metrics,
        "top_errors": top,
        "by_material": by_mat,
        "by_weekday": by_dow,
        "out_dir": str(out_dir),
        "shap": str(shap_path) if shap_path else None,
    }