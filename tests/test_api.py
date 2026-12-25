
from __future__ import annotations

import numpy as np

from fastapi.testclient import TestClient

from app.main import app
from app.inference import get_predictor


client = TestClient(app)


def _valid_payload():
    predictor = get_predictor()

    material = predictor.materials[0]
    idx = predictor.mat2idx[material]

    history = (
        predictor.mean[idx]
        + 0.1 * predictor.std[idx] * np.ones(56)
    ).tolist()

    return {
        "material_code": material,
        "history": history,
        "date": "2026-10-28",
    }


def test_health():
    response = client.get("/health")

    assert response.status_code in (200, 503)

    data = response.json()

    assert data["status"] in ("ok", "degraded")
    assert "model_version" in data
    assert "model_loaded" in data

    if response.status_code == 200:
        assert data["model_loaded"] is True


def test_predict_ok():
    payload = _valid_payload()

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction_tons"] >= 0
    assert data["inference_ms"] >= 0
    assert data["model_version"]
    assert data["material_code"] == payload["material_code"]
    assert data["date"] == payload["date"]


def test_predict_bad_history_length():
    predictor = get_predictor()

    response = client.post(
        "/predict",
        json={
            "material_code": predictor.materials[0],
            "history": [1.0, 2.0, 3.0],
            "date": "2026-10-28",
        },
    )

    assert response.status_code == 422


def test_predict_negative_history():
    payload = _valid_payload()
    payload["history"][0] = -1.0

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422


def test_predict_invalid_date():
    payload = _valid_payload()
    payload["date"] = "2026-99-99"

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422
