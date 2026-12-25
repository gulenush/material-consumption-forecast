
from __future__ import annotations

import csv
import logging
import math
import re
import time

from contextlib import asynccontextmanager
from datetime import date as date_type
from pathlib import Path
from typing import Any

import gradio as gr

from fastapi import FastAPI, HTTPException, Request, Response

from app.inference import (
    EXPECTED_SEQ,
    MODEL_VERSION,
    get_materials,
    get_predictor,
)

from app.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
)


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

logger = logging.getLogger("material_forecast")


# =========================================================
# FASTAPI
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        predictor = get_predictor()
        logger.info("Model loaded: %s", predictor.model_version)
    except Exception:
        logger.exception("Model loading failed")

    yield


app = FastAPI(
    title="Material Forecast API",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "Request failed: %s %s",
            request.method,
            request.url.path,
        )
        raise

    elapsed_ms = (time.perf_counter() - started) * 1000

    logger.info(
        "%s %s -> %s (%.2f ms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )

    return response


@app.get("/")
def root():
    return {
        "message": "Material Forecast API",
        "docs": "/docs",
        "health": "/health",
        "ui": "/ui",
        "predict": "POST /predict",
    }


@app.get("/health", response_model=HealthResponse)
def health(response: Response):
    try:
        predictor = get_predictor()
        ok = predictor.session is not None
    except Exception:
        ok = False

    response.status_code = 200 if ok else 503

    return HealthResponse(
        status="ok" if ok else "degraded",
        model_loaded=ok,
        model_version=MODEL_VERSION,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    try:
        predictor = get_predictor()

        tons, inference_ms = predictor.predict(
            body.material_code,
            body.history,
            body.date,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e),
        ) from e

    except Exception as e:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Не удалось выполнить прогноз",
        ) from e

    return PredictResponse(
        material_code=body.material_code,
        date=body.date,
        prediction_tons=round(tons, 3),
        inference_ms=round(inference_ms, 3),
        model_version=MODEL_VERSION,
    )


# =========================================================
# CSV PROCESSING
# =========================================================

def _normalise_header(value: Any) -> str:
    return (
        str(value or "")
        .strip()
        .casefold()
        .replace(" ", "_")
    )


def _parse_number(value: Any) -> float:
    if value is None:
        raise ValueError("Обнаружено пустое значение")

    text = str(value).strip()
    text = text.replace("\u00a0", "").replace(" ", "")

    if not text:
        raise ValueError("Обнаружено пустое значение")

    if "," in text and "." not in text:
        text = text.replace(",", ".")

    try:
        number = float(text)
    except ValueError as e:
        raise ValueError(
            f"Некорректное число: {value}"
        ) from e

    if not math.isfinite(number):
        raise ValueError("Число должно быть конечным")

    if number < 0:
        raise ValueError("Расход не может быть отрицательным")

    return number


def _sort_csv_rows(rows: list, date_column: str | None) -> list:
    if not date_column:
        return rows

    def sort_key(row):
        raw_date = str(row.get(date_column, "")).strip()

        try:
            return date_type.fromisoformat(raw_date[:10])
        except ValueError as e:
            raise ValueError(
                f"Некорректная дата в CSV: {raw_date}"
            ) from e

    return sorted(rows, key=sort_key)


def _read_csv_history(
    file_path: str,
    material_code: str,
    seq: int = EXPECTED_SEQ,
) -> list[float]:

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise ValueError("Не удалось прочитать файл")

    if path.suffix.lower() != ".csv":
        raise ValueError("Допускается только CSV-файл")

    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            sample = file.read(4096)
            file.seek(0)

            try:
                dialect = csv.Sniffer().sniff(
                    sample,
                    delimiters=",;\t",
                )
            except csv.Error:
                dialect = csv.excel

            reader = csv.DictReader(file, dialect=dialect)

            fieldnames = reader.fieldnames

            if not fieldnames:
                raise ValueError("CSV-файл пустой")

            columns = {
                _normalise_header(name): name
                for name in fieldnames
                if name is not None
            }

            rows = [
                row
                for row in reader
                if any(
                    str(value or "").strip()
                    for value in row.values()
                    if value is not None
                )
            ]

    except UnicodeDecodeError as e:
        raise ValueError(
            "Сохраните CSV-файл в кодировке UTF-8"
        ) from e

    material_aliases = {
        "material_code",
        "material",
        "code",
        "код_материала",
    }

    value_aliases = {
        "consumption_qty",
        "consumption",
        "consumption_tons",
        "quantity",
        "tons",
        "value",
        "расход",
        "расход_т",
        "количество",
    }

    date_aliases = {
        "date",
        "day",
        "дата",
    }

    material_column = next(
        (
            columns[name]
            for name in material_aliases
            if name in columns
        ),
        None,
    )

    value_column = next(
        (
            columns[name]
            for name in value_aliases
            if name in columns
        ),
        None,
    )

    date_column = next(
        (
            columns[name]
            for name in date_aliases
            if name in columns
        ),
        None,
    )

    selected_material_column = columns.get(
        _normalise_header(material_code)
    )

    if material_column and value_column:

        rows = [
            row
            for row in rows
            if str(row.get(material_column, "")).strip().casefold()
            == material_code.strip().casefold()
        ]

        if not rows:
            raise ValueError(
                f"Данные для {material_code} не найдены"
            )

        rows = _sort_csv_rows(rows, date_column)

        values = [
            _parse_number(row.get(value_column))
            for row in rows
        ]

    elif selected_material_column:

        rows = _sort_csv_rows(rows, date_column)

        values = [
            _parse_number(row.get(selected_material_column))
            for row in rows
            if str(
                row.get(selected_material_column, "")
            ).strip()
        ]

    elif value_column:

        rows = _sort_csv_rows(rows, date_column)

        values = [
            _parse_number(row.get(value_column))
            for row in rows
            if str(row.get(value_column, "")).strip()
        ]

    elif len(columns) == 1:

        only_column = next(iter(columns.values()))

        values = [
            _parse_number(row.get(only_column))
            for row in rows
            if str(row.get(only_column, "")).strip()
        ]

    else:
        raise ValueError(
            "Не удалось определить колонку с расходом материала"
        )

    if len(values) < seq:
        raise ValueError(
            f"Необходимо {seq} значений. "
            f"Получено: {len(values)}."
        )

    return values[-seq:]


# =========================================================
# MANUAL INPUT
# =========================================================

def _parse_manual_history(history_text: str) -> list[float]:
    if not history_text or not history_text.strip():
        raise ValueError("Введите историю расхода")

    # Разделители: пробел, перенос строки или точка с запятой.
    parts = re.split(
        r"[\s;]+",
        history_text.strip(),
    )

    if len(parts) != EXPECTED_SEQ:
        raise ValueError(
            f"Необходимо ввести ровно {EXPECTED_SEQ} значений. "
            f"Сейчас введено: {len(parts)}."
        )

    values = []

    for index, part in enumerate(parts, start=1):
        try:
            value = _parse_number(part)
        except ValueError as e:
            raise ValueError(
                f"Значение №{index}: {e}"
            ) from e

        values.append(value)

    return values


# =========================================================
# COMMON PREDICTION
# =========================================================

def _run_ui_prediction(
    material_code: str,
    target_date: str,
    history: list[float],
) -> str:

    try:
        if not material_code:
            raise ValueError("Выберите материал")

        if not target_date:
            raise ValueError("Укажите дату прогноза")

        predictor = get_predictor()

        tons, inference_ms = predictor.predict(
            material_code,
            history,
            target_date.strip(),
        )

        return f"""
<div class="mf-result-success">
    <div class="mf-result-label">ПРОГНОЗИРУЕМЫЙ РАСХОД</div>
    <div class="mf-result-value">{tons:.3f} т</div>
</div>

| Параметр | Значение |
|---|---|
| Материал | **{material_code}** |
| Дата прогноза | **{target_date}** |
| Модель | **{MODEL_VERSION}** |
| Время инференса | **{inference_ms:.3f} мс** |
"""

    except ValueError as e:
        return f"""
<div class="mf-error">
    <strong>Проверьте входные данные</strong>

    {str(e)}
</div>
"""

    except Exception:
        logger.exception("Web UI prediction failed")

        return """
<div class="mf-error">
    <strong>Ошибка выполнения прогноза</strong>

    Проверьте доступность модели и попробуйте ещё раз.
</div>
"""


# =========================================================
# CSV BUTTON
# =========================================================

def _ui_predict_csv(
    file_path: str | None,
    material_code: str,
    target_date: str,
) -> str:

    try:
        if not file_path:
            raise ValueError("Сначала выберите CSV-файл")

        history = _read_csv_history(
            str(file_path),
            material_code,
        )

        return _run_ui_prediction(
            material_code,
            target_date,
            history,
        )

    except ValueError as e:
        return f"""
<div class="mf-error">
    <strong>Ошибка входных данных</strong>

    {str(e)}
</div>
"""


# =========================================================
# MANUAL INPUT BUTTON
# =========================================================

def _ui_predict_manual(
    material_code: str,
    target_date: str,
    history_text: str,
) -> str:

    try:
        history = _parse_manual_history(history_text)

        return _run_ui_prediction(
            material_code,
            target_date,
            history,
        )

    except ValueError as e:
        return f"""
<div class="mf-error">
    <strong>Ошибка входных данных</strong>

    {str(e)}
</div>
"""


# =========================================================
# UI DESIGN
# =========================================================

UI_CSS = """
/* Main page */

.gradio-container {
    max-width: 1180px !important;
    padding: 16px 22px !important;
    margin: 0 auto !important;
    background: #f1f2ef !important;
}


/* Header */

#mf-header {
    background: #343c3a !important;
    border-left: 5px solid #d17b36 !important;
    border-radius: 9px !important;
    padding: 15px 23px !important;
    margin-bottom: 14px !important;
}

#mf-header h1 {
    color: #ffffff !important;
    font-size: 24px !important;
    font-weight: 650 !important;
    letter-spacing: 1.3px !important;
    margin: 0 0 5px 0 !important;
}

#mf-header p {
    color: #e2e5df !important;
    font-size: 12px !important;
    margin: 0 !important;
}


/* General components */

.block {
    border-radius: 9px !important;
}

label {
    color: #505854 !important;
    font-weight: 550 !important;
    font-size: 13px !important;
}

input, textarea {
    font-size: 13px !important;
}

#mf-controls {
    margin-bottom: 9px !important;
}

#mf-workspace {
    gap: 14px !important;
}


/* Tabs */

.tab-nav {
    border-bottom: 1px solid #d5d9d2 !important;
}

.tab-nav button {
    font-size: 13px !important;
    color: #59615a !important;
}

.tab-nav button.selected {
    color: #777d4d !important;
    border-bottom: 3px solid #777d4d !important;
    font-weight: 650 !important;
}


/* CSV uploader */

#mf-upload {
    min-height: 100px !important;
    max-height: 115px !important;
    overflow: hidden !important;
}

#mf-upload [data-testid="file-upload"] {
    min-height: 86px !important;
    padding: 10px !important;
}


/* Manual input */

#mf-manual textarea {
    min-height: 112px !important;
    max-height: 125px !important;
    line-height: 1.6 !important;
}


/* Buttons */

button.primary {
    background: #c97936 !important;
    border: 1px solid #c97936 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 7px !important;
    min-height: 39px !important;
}

button.primary:hover {
    background: #aa642f !important;
    border-color: #aa642f !important;
}


/* Result panel */

#mf-result-panel {
    background: #ffffff !important;
    border: 1px solid #d8dcd5 !important;
    border-top: 3px solid #777d4d !important;
    border-radius: 10px !important;
    padding: 15px !important;
    min-height: 235px !important;
}

#mf-result-panel h3 {
    color: #454d49 !important;
    font-size: 15px !important;
    margin-top: 0 !important;
}

#mf-result {
    font-size: 13px !important;
}

.mf-result-success {
    padding: 13px;
    background: #f1f2ed;
    border-radius: 7px;
    border-left: 3px solid #777d4d;
    margin-bottom: 12px;
}

.mf-result-label {
    color: #6b725d;
    font-size: 11px;
    font-weight: 650;
    letter-spacing: 0.8px;
}

.mf-result-value {
    color: #333b36;
    font-size: 29px;
    font-weight: 700;
    margin-top: 5px;
}

.mf-error {
    background: #f7eee8;
    border-left: 3px solid #c97936;
    color: #67462f;
    border-radius: 7px;
    padding: 13px;
    font-size: 13px;
}


/* Footer */

#mf-footer {
    color: #858b83 !important;
    text-align: center;
    font-size: 10px !important;
    margin-top: 10px !important;
}

footer {
    display: none !important;
}


/* Smaller screens */

@media (max-width: 700px) {
    .gradio-container {
        padding: 10px !important;
    }

    #mf-header {
        padding: 13px 15px !important;
    }

    #mf-header h1 {
        font-size: 20px !important;
    }
}
"""


# =========================================================
# BUILD GRADIO UI
# =========================================================

def build_ui():
    materials = get_materials()

    with gr.Blocks(
        title="Прогноз материалов",
        theme=gr.themes.Soft(
            primary_hue="orange",
            secondary_hue="lime",
            neutral_hue="slate",
        ),
        css=UI_CSS,
    ) as demo:

        # Header

        gr.HTML(
            """
            <div id="mf-header">
                <h1>ПРОГНОЗ МАТЕРИАЛОВ</h1>
                <p>
                    Система прогнозирования расхода строительных материалов
                </p>
            </div>
            """
        )

        # Material and date

        with gr.Row(elem_id="mf-controls"):

            material_input = gr.Dropdown(
                choices=materials,
                value=materials[0] if materials else None,
                label="Материал",
                interactive=True,
                scale=3,
            )

            date_input = gr.Textbox(
                label="Дата прогноза",
                value="2026-10-29",
                placeholder="YYYY-MM-DD",
                scale=2,
            )

        # Main workspace

        with gr.Row(
            equal_height=True,
            elem_id="mf-workspace",
        ):

            # Input section

            with gr.Column(scale=3):

                with gr.Tabs():

                    # CSV TAB

                    with gr.Tab("Загрузка CSV"):

                        gr.Markdown(
                            "История расхода за последние 56 дней."
                        )

                        csv_file = gr.File(
                            label="CSV-файл",
                            file_types=[".csv"],
                            file_count="single",
                            type="filepath",
                            height=105,
                            elem_id="mf-upload",
                        )

                        gr.Markdown(
                            "<span style='color:#858b83;font-size:11px'>"
                            "Загрузите файл с историей выбранного материала."
                            "</span>"
                        )

                        csv_button = gr.Button(
                            "Рассчитать прогноз",
                            variant="primary",
                        )

                    # MANUAL TAB

                    with gr.Tab("Ручной ввод"):

                        gr.Markdown(
                            "Введите 56 значений расхода в тоннах."
                        )

                        manual_input = gr.Textbox(
                            label="История расхода, т",
                            placeholder=(
                                "12.3  14.1  13.8  15.2  11.9 ..."
                            ),
                            lines=4,
                            max_lines=4,
                            elem_id="mf-manual",
                        )

                        gr.Markdown(
                            """
                            <span style='color:#858b83;font-size:11px'>
                            Разделяйте числа пробелами или переносами строк.
                            Порядок: от самого раннего дня к последнему.
                            </span>
                            """
                        )

                        manual_button = gr.Button(
                            "Рассчитать прогноз",
                            variant="primary",
                        )

            # Result section

            with gr.Column(
                scale=2,
                elem_id="mf-result-panel",
            ):

                gr.Markdown("### Результат прогнозирования")

                result = gr.Markdown(
                    "Загрузите данные или введите историю, чтобы получить прогноз.",
                    elem_id="mf-result",
                )

        # Events

        csv_button.click(
            fn=_ui_predict_csv,
            inputs=[
                csv_file,
                material_input,
                date_input,
            ],
            outputs=result,
        )

        manual_button.click(
            fn=_ui_predict_manual,
            inputs=[
                material_input,
                date_input,
                manual_input,
            ],
            outputs=result,
        )

        gr.HTML(
            """
            <div id="mf-footer">
                MATERIAL FORECAST · RESIDUAL TCN · ONNX RUNTIME
            </div>
            """
        )

    return demo


# =========================================================
# MOUNT UI
# =========================================================

demo = build_ui()

app = gr.mount_gradio_app(
    app,
    demo,
    path="/ui",
)

logger.info("Gradio UI mounted at /ui")
