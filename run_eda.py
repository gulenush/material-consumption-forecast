#!/usr/bin/env python3
"""
EDA для ежедневного расхода строительных материалов.

Графики:
1. Суммарный расход по датам с границами Train/Val/Test.
2. Средний ежедневный расход по материалам.
3. Heatmap среднего расхода по дням недели и материалам.
4. Boxplot положительного расхода.
5. Доля потенциальных выбросов по материалам.
6. Факт vs прогноз LightGBM на Test.

Таблицы:
- Описательная статистика.
- Распределение нулей и выбросов.

Запуск из корня проекта:
    python run_eda.py

Вход:
    data/daily.csv

Результаты:
    results/eda/
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd


# ============================================================
# 1. ПУТИ И НАСТРОЙКИ
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data" / "daily.csv"

PRED = ROOT / "results" / "hybrid_test_predictions.csv"

OUT = ROOT / "results" / "eda"

OUT.mkdir(parents=True, exist_ok=True)

DAY_NAMES = [
    "Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"
]


# ============================================================
# 2. ЗАГРУЗКА И ПРОВЕРКА ДАННЫХ
# ============================================================

def load_daily() -> pd.DataFrame:

    path = DATA if DATA.exists() else Path("data/daily.csv")

    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла с данными: {path}"
        )

    df = pd.read_csv(path)

    required = {
        "date",
        "material_code",
        "consumption_qty"
    }

    missing_columns = required - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"В daily.csv отсутствуют столбцы: "
            f"{sorted(missing_columns)}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["material_code"] = (
        df["material_code"]
        .astype("string")
        .str.strip()
    )

    df["consumption_qty"] = pd.to_numeric(
        df["consumption_qty"],
        errors="coerce"
    )

    df.loc[
        ~np.isfinite(df["consumption_qty"]),
        "consumption_qty"
    ] = np.nan

    if df["date"].isna().any():
        raise ValueError(
            "В столбце date есть некорректные даты."
        )

    if (
        df["material_code"].isna().any()
        or (df["material_code"] == "").any()
    ):
        raise ValueError(
            "В material_code есть пустые значения."
        )

    duplicates = df.duplicated(
        ["date", "material_code"],
        keep=False
    )

    if duplicates.any():

        example = df.loc[
            duplicates,
            ["date", "material_code"]
        ].head()

        raise ValueError(
            "Обнаружены дубликаты date + material_code.\n"
            f"{example.to_string(index=False)}"
        )

    return (
        df.sort_values(
            ["date", "material_code"]
        )
        .reset_index(drop=True)
    )


# ============================================================
# 3. ХРОНОЛОГИЧЕСКОЕ РАЗДЕЛЕНИЕ
# ============================================================

def split_dates(dates: pd.DatetimeIndex):

    n = len(dates)

    if n < 3:
        raise ValueError(
            "Для Train/Validation/Test нужно минимум 3 даты."
        )

    i_tr = int(n * 0.70)
    i_va = int(n * 0.85)

    i_tr = max(1, min(i_tr, n - 2))
    i_va = max(i_tr + 1, min(i_va, n - 1))

    return dates[i_tr - 1], dates[i_va - 1]


# ============================================================
# 4. ПРЕОБРАЗОВАНИЕ В ШИРОКУЮ ТАБЛИЦУ
# ============================================================

def make_pivot(df: pd.DataFrame) -> pd.DataFrame:

    return (
        df.pivot(
            index="date",
            columns="material_code",
            values="consumption_qty"
        )
        .sort_index()
    )


# ============================================================
# 5. СУММАРНЫЙ РАСХОД И ГРАНИЦЫ ВЫБОРОК
# ============================================================

def plot_total_and_splits(
    piv: pd.DataFrame,
    d_tr,
    d_va
):

    materials = list(piv.columns)

    total = piv.sum(
        axis=1,
        min_count=len(materials)
    )

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    ax.plot(
        total.index,
        total.values,
        lw=1.3,
        label="Суммарный расход"
    )

    ax.axvline(
        d_tr,
        color="red",
        ls="--",
        label="Train | Validation"
    )

    ax.axvline(
        d_va,
        color="green",
        ls="--",
        label="Validation | Test"
    )

    ax.set_title(
        "Суммарный ежедневный расход по всем материалам"
    )

    ax.set_xlabel("Дата")
    ax.set_ylabel("Расход, т")

    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUT / "eda_total_splits.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 6. СТАТИСТИКА РАСПРЕДЕЛЕНИЯ И ВЫБРОСОВ
# ============================================================

def build_distribution_summary(
    piv: pd.DataFrame
) -> pd.DataFrame:

    """
    Рассчитывает статистики по каждому материалу:

    - средний расход;
    - количество нулевых дней;
    - количество положительных дней;
    - количество пропусков;
    - потенциальные выбросы по правилу 1.5 IQR.

    Нулевые значения учитываются в среднем расходе.
    Пропуски не считаются нулевым расходом.
    """

    full_dates = pd.date_range(
        piv.index.min(),
        piv.index.max(),
        freq="D"
    )

    daily = piv.reindex(full_dates)

    expected_days = len(full_dates)

    rows = []

    for material in daily.columns:

        values = daily[material].to_numpy(
            dtype=float
        )

        observed = np.isfinite(values)

        valid_values = values[observed]

        observed_count = len(valid_values)

        zero_count = int(
            np.sum(valid_values == 0)
        )

        positive_values = valid_values[
            valid_values > 0
        ]

        negative_count = int(
            np.sum(valid_values < 0)
        )

        missing_count = (
            expected_days - observed_count
        )

        # Средний расход с учетом нулевых дней
        mean_consumption = (
            float(np.mean(valid_values))
            if observed_count > 0
            else np.nan
        )

        # Статистики положительного расхода
        q1 = np.nan
        q3 = np.nan

        lower_fence = np.nan
        upper_fence = np.nan

        low_outliers = 0
        high_outliers = 0

        outlier_share = np.nan

        if len(positive_values) >= 4:

            q1, q3 = np.percentile(
                positive_values,
                [25, 75]
            )

            iqr = q3 - q1

            if iqr > 0:

                lower_fence = max(
                    0.0,
                    q1 - 1.5 * iqr
                )

                upper_fence = q3 + 1.5 * iqr

                low_outliers = int(
                    np.sum(
                        positive_values < lower_fence
                    )
                )

                high_outliers = int(
                    np.sum(
                        positive_values > upper_fence
                    )
                )

                outlier_share = (
                    100.0
                    * (low_outliers + high_outliers)
                    / len(positive_values)
                )

        rows.append({

            "material_code": str(material),

            "calendar_days": expected_days,

            "observed_days": observed_count,

            "missing_days": missing_count,

            "mean_t": mean_consumption,

            "zero_days": zero_count,

            "positive_days": len(positive_values),

            "negative_values": negative_count,

            "median_positive_t": (
                float(np.median(positive_values))
                if len(positive_values)
                else np.nan
            ),

            "q1_positive_t": (
                float(q1)
                if np.isfinite(q1)
                else np.nan
            ),

            "q3_positive_t": (
                float(q3)
                if np.isfinite(q3)
                else np.nan
            ),

            "iqr_lower_fence_t": (
                float(lower_fence)
                if np.isfinite(lower_fence)
                else np.nan
            ),

            "iqr_upper_fence_t": (
                float(upper_fence)
                if np.isfinite(upper_fence)
                else np.nan
            ),

            "low_outliers_iqr": low_outliers,

            "high_outliers_iqr": high_outliers,

            "outlier_share_among_positive_pct": (
                outlier_share
            ),

            "max_positive_t": (
                float(np.max(positive_values))
                if len(positive_values)
                else np.nan
            ),

        })

    return pd.DataFrame(rows)


# ============================================================
# 7. СРЕДНИЙ ЕЖЕДНЕВНЫЙ РАСХОД ПО МАТЕРИАЛАМ
# ============================================================

def plot_mean_consumption_by_material(
    consumption_stats: pd.DataFrame
):

    plot_data = consumption_stats.sort_values(
        "mean_t",
        ascending=True
    )

    plt.figure(figsize=(12, 7))

    bars = plt.barh(
        plot_data["material_code"],
        plot_data["mean_t"]
    )

    plt.title(
        "Средний ежедневный расход по материалам"
    )

    plt.xlabel(
        "Средний расход, т"
    )

    plt.ylabel(
        "Материал"
    )

    for bar in bars:

        value = bar.get_width()

        if np.isfinite(value):

            plt.text(
                value,
                bar.get_y() + bar.get_height() / 2,
                f" {value:.3f}",
                va="center"
            )

    plt.grid(
        axis="x",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUT / "eda_mean_consumption_by_material.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 8. HEATMAP: СРЕДНИЙ РАСХОД ПО ДНЯМ НЕДЕЛИ И МАТЕРИАЛАМ
# ============================================================

def plot_weekday_heatmap(
    piv: pd.DataFrame,
    d_tr
):

    """
    Строит Heatmap среднего расхода по дням недели.

    Строки - материалы.
    Столбцы - дни недели.
    Значения - средний расход в тоннах.

    Используется только Train.
    Цветовая шкала логарифмическая, чтобы материалы
    с небольшим расходом также были видны.
    """

    # Используем только обучительный период
    train_piv = piv.loc[:d_tr].copy()

    # Средний расход для каждого дня недели
    weekday_means = (
        train_piv
        .groupby(train_piv.index.dayofweek)
        .mean()
        .T
    )

    # Обеспечиваем наличие всех 7 дней недели
    weekday_means = weekday_means.reindex(
        columns=range(7)
    )

    weekday_means.columns = DAY_NAMES

    # Сортируем материалы по среднему расходу
    order = (
        weekday_means.mean(axis=1)
        .sort_values()
        .index
    )

    weekday_means = weekday_means.loc[order]

    values = weekday_means.to_numpy(
        dtype=float
    )

    if not np.isfinite(values).any():

        print(
            "[SKIP] Нет данных для Heatmap."
        )

        return

    # Для LogNorm используются только положительные значения.
    # Нули и пропуски отображаются отдельно.
    positive_mask = (
        np.isfinite(values)
        & (values > 0)
    )

    if not positive_mask.any():

        print(
            "[SKIP] Нет положительных значений для Heatmap."
        )

        return

    positive_values = values[positive_mask]

    vmin = float(
        positive_values.min()
    )

    vmax = float(
        positive_values.max()
    )

    # Защита от одинаковых значений
    if vmax <= vmin:
        vmax = vmin * 1.01

    norm = mcolors.LogNorm(
        vmin=vmin,
        vmax=vmax
    )

    # Маскируем нули и пропуски для LogNorm
    heatmap_values = np.where(
        positive_mask,
        values,
        np.nan
    )

    masked_values = np.ma.masked_invalid(
        heatmap_values
    )

    cmap = plt.get_cmap("YlOrRd").copy()

    # Серый цвет для нулей и отсутствующих значений
    cmap.set_bad("#E5E5E5")

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    image = ax.imshow(
        masked_values,
        aspect="auto",
        cmap=cmap,
        norm=norm
    )

    # Подписи осей
    ax.set_xticks(
        np.arange(len(DAY_NAMES))
    )

    ax.set_xticklabels(
        DAY_NAMES
    )

    ax.set_yticks(
        np.arange(len(weekday_means.index))
    )

    ax.set_yticklabels(
        weekday_means.index
    )

    # Подписываем ячейки значениями
    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            if not np.isfinite(value):

                label = "—"

            elif value == 0:

                label = "0"

            else:

                label = f"{value:.3g}"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="black"
            )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(
        "Средний расход, т (логарифмическая шкала)"
    )

    ax.set_title(
        "Средний расход материалов по дням недели (Train)"
    )

    ax.set_xlabel(
        "День недели"
    )

    ax.set_ylabel(
        "Материал"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "eda_weekday_consumption_heatmap.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Дополнительно сохраняем исходную таблицу средних
    weekday_means.to_csv(
        OUT / "eda_weekday_consumption_summary.csv"
    )

    print(
        "[OK] Heatmap и таблица расхода по дням недели сохранены."
    )


# ============================================================
# 9. BOXPLOT ПОЛОЖИТЕЛЬНОГО РАСХОДА
# ============================================================

def plot_positive_consumption_boxplot(
    piv: pd.DataFrame
):

    """
    Boxplot распределения положительного расхода.

    Нулевые значения исключены.
    Потенциальные выбросы отображаются отдельными точками.
    """

    plot_data = []

    labels = []

    for material in piv.columns:

        values = piv[material].to_numpy(
            dtype=float
        )

        positive = values[
            np.isfinite(values) & (values > 0)
        ]

        if len(positive):

            plot_data.append(positive)

            labels.append(
                f"{material} (n={len(positive)})"
            )

    if not plot_data:

        print(
            "[SKIP] Нет положительных значений для Boxplot."
        )

        return

    # Сортировка по медиане
    order = np.argsort([
        np.median(x)
        for x in plot_data
    ])

    plot_data = [
        plot_data[i]
        for i in order
    ]

    labels = [
        labels[i]
        for i in order
    ]

    height = max(
        5.0,
        0.55 * len(labels) + 1.8
    )

    fig, ax = plt.subplots(
        figsize=(12, height)
    )

    positions = np.arange(
        1,
        len(plot_data) + 1
    )

    ax.boxplot(
        plot_data,
        vert=False,
        positions=positions,
        showfliers=True,
        whis=1.5,
        patch_artist=True
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(labels)

    # Логарифмическая шкала
    ax.set_xscale("log")

    ax.set_title(
        "Распределение положительного дневного расхода по материалам"
    )

    ax.set_xlabel(
        "Положительный расход, т (логарифмическая шкала)"
    )

    ax.set_ylabel(
        "Материал и количество ненулевых наблюдений"
    )

    ax.grid(
        True,
        axis="x",
        which="both",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "eda_distribution_positive_boxplot.png",
        dpi=160
    )

    plt.close(fig)


# ============================================================
# 10. ДОЛЯ ПОТЕНЦИАЛЬНЫХ ВЫБРОСОВ
# ============================================================

def plot_outlier_share(
    summary: pd.DataFrame
):

    data = summary.dropna(
        subset=["outlier_share_among_positive_pct"]
    ).copy()

    if data.empty:

        print(
            "[SKIP] Недостаточно данных для анализа выбросов."
        )

        return

    data = data.sort_values(
        "outlier_share_among_positive_pct",
        ascending=True
    )

    y = np.arange(
        len(data)
    )

    shares = data[
        "outlier_share_among_positive_pct"
    ].to_numpy()

    height = max(
        4.5,
        0.5 * len(data) + 1.8
    )

    fig, ax = plt.subplots(
        figsize=(11, height)
    )

    bars = ax.barh(
        y,
        shares
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        data["material_code"]
    )

    ax.set_xlabel(
        "Потенциальные выбросы среди положительных дней, %"
    )

    ax.set_title(
        "Потенциальные выбросы по материалам: правило 1.5 IQR"
    )

    max_share = float(
        np.nanmax(shares)
    )

    ax.set_xlim(
        0,
        max(5.0, max_share * 1.35 + 3.0)
    )

    ax.grid(
        True,
        axis="x",
        alpha=0.25
    )

    for bar, (_, row) in zip(
        bars,
        data.iterrows()
    ):

        count = int(
            row["low_outliers_iqr"]
            + row["high_outliers_iqr"]
        )

        ax.text(
            bar.get_width() + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.1f}% ({count})",
            va="center",
            fontsize=8
        )

    fig.tight_layout()

    fig.savefig(
        OUT / "eda_outlier_share_by_material.png",
        dpi=160
    )

    plt.close(fig)


# ============================================================
# 11. ФАКТ VS ПРОГНОЗ LIGHTGBM НА TEST
# ============================================================

def plot_lightgbm_predictions():

    if not PRED.exists():

        print(
            f"Нет {PRED.name} — графики факт/LightGBM пропущены."
        )

        return

    pred = pd.read_csv(
        PRED,
        parse_dates=["date"]
    )

    required = {
        "date",
        "material_code",
        "actual",
        "LightGBM"
    }

    missing = required - set(pred.columns)

    if missing:

        print(
            "В файле прогнозов отсутствуют столбцы: "
            f"{sorted(missing)}"
        )

        return

    # Выбираем два материала с наибольшим средним расходом
    means = (
        pred.groupby("material_code")["actual"]
        .mean()
        .sort_values(ascending=False)
    )

    for material_code in list(
        means.head(2).index
    ):

        plot_data = pred[
            pred["material_code"].astype(str)
            == str(material_code)
        ].sort_values("date")

        actual = pd.to_numeric(
            plot_data["actual"],
            errors="coerce"
        ).to_numpy(dtype=float)

        prediction = pd.to_numeric(
            plot_data["LightGBM"],
            errors="coerce"
        ).to_numpy(dtype=float)

        mask = (
            np.isfinite(actual)
            & np.isfinite(prediction)
        )

        if mask.sum() == 0:
            continue

        fig, ax = plt.subplots(
            figsize=(12, 4)
        )

        ax.plot(
            plot_data.loc[mask, "date"],
            actual[mask],
            label="Фактический расход",
            lw=1.8
        )

        ax.plot(
            plot_data.loc[mask, "date"],
            prediction[mask],
            label="Прогноз LightGBM",
            lw=1.5
        )

        ax.set_title(
            f"{material_code}: факт и прогноз LightGBM (Test)"
        )

        ax.set_xlabel("Дата")
        ax.set_ylabel("Расход, т")

        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            OUT / f"eda_lgbm_vs_actual_{material_code}.png",
            dpi=150
        )

        plt.close(fig)


# ============================================================
# 12. ОСНОВНАЯ ФУНКЦИЯ
# ============================================================

def main():

    df = load_daily()

    piv = make_pivot(df)

    materials = list(piv.columns)

    d_tr, d_va = split_dates(piv.index)

    print("=" * 60)
    print("EDA — MATERIAL CONSUMPTION")
    print("=" * 60)

    print(
        f"Количество дней: {len(piv)}"
    )

    print(
        f"Количество материалов: {len(materials)}"
    )

    print(
        f"Train | Validation: до {d_tr.date()}"
    )

    print(
        f"Validation | Test: до {d_va.date()}"
    )

    # --------------------------------------------------------
    # 1. Суммарная динамика расхода
    # --------------------------------------------------------

    print("\n1. Суммарный расход...")

    plot_total_and_splits(
        piv,
        d_tr,
        d_va
    )

    # --------------------------------------------------------
    # 2. Статистика распределения
    # --------------------------------------------------------

    print("\n2. Анализ распределения и выбросов...")

    distribution_summary = build_distribution_summary(
        piv
    )

    distribution_summary.to_csv(
        OUT / "eda_distribution_zero_outlier_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # 3. Средний расход по материалам
    # --------------------------------------------------------

    print("\n3. Средний расход по материалам...")

    plot_mean_consumption_by_material(
        distribution_summary
    )

    # --------------------------------------------------------
    # 4. Heatmap по дням недели
    # --------------------------------------------------------

    print("\n4. Heatmap по дням недели...")

    plot_weekday_heatmap(
        piv,
        d_tr
    )

    # --------------------------------------------------------
    # 5. Boxplot положительного расхода
    # --------------------------------------------------------

    print("\n5. Boxplot положительного расхода...")

    plot_positive_consumption_boxplot(
        piv
    )

    # --------------------------------------------------------
    # 6. Потенциальные выбросы
    # --------------------------------------------------------

    print("\n6. Анализ потенциальных выбросов...")

    plot_outlier_share(
        distribution_summary
    )

    # --------------------------------------------------------
    # 7. Факт vs прогноз LightGBM
    # --------------------------------------------------------

    print("\n7. Факт vs прогноз LightGBM...")

    plot_lightgbm_predictions()

    # --------------------------------------------------------
    # 8. Описательная статистика
    # --------------------------------------------------------

    print("\n8. Описательная статистика...")

    stats = piv.describe().T[
        ["count", "mean", "std", "min", "50%", "max"]
    ].rename(
        columns={"50%": "median"}
    )

    stats.to_csv(
        OUT / "eda_stats_by_material.csv"
    )

    print("\nСтатистика по материалам:")

    print(
        stats.round(3).to_string()
    )

    # --------------------------------------------------------
    # 9. Сводная информация
    # --------------------------------------------------------

    display_cols = [
        "material_code",
        "observed_days",
        "missing_days",
        "mean_t",
        "zero_days",
        "positive_days",
        "negative_values",
        "high_outliers_iqr",
        "outlier_share_among_positive_pct"
    ]

    print("\nСводка по материалам:")

    print(
        distribution_summary[display_cols]
        .round(3)
        .to_string(index=False)
    )

    print("\n" + "=" * 60)

    print(
        f"Все результаты сохранены в:\n{OUT.resolve()}"
    )

    print("=" * 60)


# ============================================================
# 13. ЗАПУСК
# ============================================================

if __name__ == "__main__":
    main()