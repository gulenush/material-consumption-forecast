
from __future__ import annotations

import math
from datetime import date as date_type
from typing import List

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    material_code: str = Field(
        ...,
        description="Код материала, например MAT01",
    )

    history: List[float] = Field(
        ...,
        description="История расхода в тоннах, ровно 56 дней",
    )

    date: str = Field(
        ...,
        description="Дата прогноза в формате YYYY-MM-DD",
    )

    @field_validator("material_code")
    @classmethod
    def validate_material_code(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Необходимо указать материал")

        return value

    @field_validator("history")
    @classmethod
    def validate_history(cls, values: List[float]) -> List[float]:
        if len(values) != 56:
            raise ValueError(
                f"История должна содержать ровно 56 значений, "
                f"получено {len(values)}"
            )

        for value in values:
            if not math.isfinite(value):
                raise ValueError(
                    "История содержит пустые или некорректные значения"
                )

            if value < 0:
                raise ValueError(
                    "Расход материала не может быть отрицательным"
                )

        return values

    @field_validator("date")
    @classmethod
    def validate_date(cls, value: str) -> str:
        try:
            parsed = date_type.fromisoformat(value)
        except (TypeError, ValueError) as e:
            raise ValueError(
                "Дата должна существовать и иметь формат YYYY-MM-DD"
            ) from e

        if parsed.isoformat() != value:
            raise ValueError("Используйте формат даты YYYY-MM-DD")

        return value


class PredictResponse(BaseModel):
    material_code: str
    date: str
    prediction_tons: float
    inference_ms: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
