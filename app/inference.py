
from __future__ import annotations

import datetime as dt
import threading
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "tcn.onnx"
STATS_PATH = Path(__file__).resolve().parent / "norm_stats.npz"

MODEL_VERSION = "tcn-onnx-v1"
EXPECTED_SEQ = 56

_predictor: TCNPredictor | None = None
_predictor_lock = threading.Lock()


def get_materials() -> List[str]:
    """
    Возвращает список поддерживаемых материалов из norm_stats.npz.
    Не загружает саму ONNX-модель.
    """
    if not STATS_PATH.exists():
        return []

    try:
        with np.load(STATS_PATH, allow_pickle=True) as stats:
            materials = [str(x) for x in stats["materials"].tolist()]
        return materials
    except Exception:
        return []


def _calendar_features(date_str: str) -> np.ndarray:
    """
    Формирует те же шесть календарных признаков,
    которые используются моделью.
    """
    try:
        d = dt.date.fromisoformat(date_str)
    except (TypeError, ValueError) as e:
        raise ValueError("Дата должна иметь формат YYYY-MM-DD") from e

    if d.isoformat() != date_str:
        raise ValueError("Дата должна иметь формат YYYY-MM-DD")

    weekday = d.weekday()
    day_of_year = d.timetuple().tm_yday

    return np.array(
        [
            np.sin(weekday * 2 * np.pi / 7),
            np.cos(weekday * 2 * np.pi / 7),
            np.sin(day_of_year * 2 * np.pi / 365.25),
            np.cos(day_of_year * 2 * np.pi / 365.25),
            d.month / 12.0,
            1.0 if weekday >= 5 else 0.0,
        ],
        dtype=np.float32,
    )


class TCNPredictor:
    def __init__(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"ONNX-модель не найдена: {MODEL_PATH}")

        if not STATS_PATH.exists():
            raise FileNotFoundError(
                f"Файл нормализации не найден: {STATS_PATH}"
            )

        with np.load(STATS_PATH, allow_pickle=True) as stats:
            self.mean = np.asarray(stats["mean"], dtype=np.float32).reshape(-1)
            self.std = np.asarray(stats["std"], dtype=np.float32).reshape(-1)
            self.materials = [
                str(x) for x in stats["materials"].tolist()
            ]

            self.seq = (
                int(stats["seq"])
                if "seq" in stats.files
                else EXPECTED_SEQ
            )

        if self.seq != EXPECTED_SEQ:
            raise ValueError(
                f"Ожидалось окно истории {EXPECTED_SEQ}, "
                f"в norm_stats.npz указано {self.seq}"
            )

        if not self.materials:
            raise ValueError("Список материалов пуст")

        if len(self.mean) != len(self.materials):
            raise ValueError("Количество средних значений не совпадает с материалами")

        if len(self.std) != len(self.materials):
            raise ValueError(
                "Количество стандартных отклонений не совпадает с материалами"
            )

        if not np.all(np.isfinite(self.mean)):
            raise ValueError("В norm_stats.npz обнаружены некорректные mean")

        if not np.all(np.isfinite(self.std)) or np.any(self.std <= 0):
            raise ValueError(
                "Стандартные отклонения должны быть конечными и больше нуля"
            )

        self.mat2idx = {
            material: idx
            for idx, material in enumerate(self.materials)
        }

        self.session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )

        required_inputs = {"h", "cal", "material"}
        actual_inputs = {
            item.name for item in self.session.get_inputs()
        }

        if not required_inputs.issubset(actual_inputs):
            raise ValueError(
                f"Неверные входы ONNX-модели. "
                f"Ожидаются {required_inputs}, получены {actual_inputs}"
            )

        self.model_version = MODEL_VERSION

    def predict(
        self,
        material_code: str,
        history_tons: List[float],
        date: str,
    ) -> Tuple[float, float]:
        """
        Возвращает:
        prediction_tons — прогноз расхода в тоннах;
        inference_ms — время выполнения ONNX session.run() в мс.
        """

        if material_code not in self.mat2idx:
            raise ValueError(
                f"Неизвестный материал: {material_code}. "
                f"Доступны: {self.materials}"
            )

        if len(history_tons) != self.seq:
            raise ValueError(
                f"Необходимо ровно {self.seq} значений истории, "
                f"получено {len(history_tons)}"
            )

        try:
            history = np.asarray(history_tons, dtype=np.float32)
        except (TypeError, ValueError) as e:
            raise ValueError("История должна содержать числовые значения") from e

        if history.shape != (self.seq,):
            raise ValueError("История должна быть одномерным массивом")

        if not np.all(np.isfinite(history)):
            raise ValueError("История содержит некорректные значения")

        if np.any(history < 0):
            raise ValueError("Расход материала не может быть отрицательным")

        calendar = _calendar_features(date)

        idx = self.mat2idx[material_code]

        # Нормализация истории для выбранного материала.
        history_normalized = (
            history - self.mean[idx]
        ) / self.std[idx]

        h = history_normalized.reshape(1, self.seq).astype(np.float32)
        cal = calendar.reshape(1, 6).astype(np.float32)
        material = np.array([idx], dtype=np.int64)

        # Измеряем непосредственно время выполнения ONNX-инференса.
        t0 = time.perf_counter()

        output = self.session.run(
            None,
            {
                "h": h,
                "cal": cal,
                "material": material,
            },
        )[0]

        inference_ms = (time.perf_counter() - t0) * 1000.0

        prediction_normalized = float(output.reshape(-1)[0])

        if not np.isfinite(prediction_normalized):
            raise RuntimeError("Модель вернула некорректный прогноз")

        # Обратное преобразование в тонны.
        prediction_tons = (
            prediction_normalized * float(self.std[idx])
            + float(self.mean[idx])
        )

        prediction_tons = max(float(prediction_tons), 0.0)

        return prediction_tons, inference_ms


def get_predictor() -> TCNPredictor:
    """
    Создаёт предиктор один раз и переиспользует его между запросами.
    """
    global _predictor

    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = TCNPredictor()

    return _predictor
