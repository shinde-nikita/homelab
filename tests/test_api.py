"""Unit tests for the house price prediction API."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api


VALID_PAYLOAD = {
    "bedrooms": 3,
    "bathrooms": 2.0,
    "sqft_living": 1930,
    "sqft_lot": 6000,
    "floors": 1.0,
    "waterfront": 0,
    "view": 0,
    "condition": 3,
    "sqft_above": 1930,
    "sqft_basement": 0,
    "yr_built": 1980,
    "yr_renovated": 0,
    "city": "Seattle",
    "statezip": "WA 98103",
    "sale_month": 6,
}


def test_lifespan_missing_model_raises(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(api, "METADATA_PATH", tmp_path / "missing.json")

    with pytest.raises(RuntimeError, match="Model file not found"):
        with TestClient(api.app):
            pass


def test_lifespan_missing_metadata_raises(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(api, "METADATA_PATH", tmp_path / "missing_metadata.json")

    with pytest.raises(RuntimeError, match="Model metadata file not found"):
        with TestClient(api.app):
            pass


def test_health_and_metadata_endpoints():
    with TestClient(api.app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}

        options = client.get("/api/options")
        assert options.status_code == 200
        opts = options.json()
        assert "Seattle" in opts["cities"]
        assert "WA 98103" in opts["statezips"]

        info = client.get("/api/model-info")
        assert info.status_code == 200
        assert info.json()["algorithm"] == "Ridge"


def test_predict_valid_payload():
    with TestClient(api.app) as client:
        resp = client.post("/api/predict", json=VALID_PAYLOAD)

    assert resp.status_code == 200
    body = resp.json()
    assert body["currency"] == "USD"
    assert body["predicted_price"] > 0
    assert body["model"] == "Ridge"


def test_predict_valid_with_renovation_and_basement():
    payload = {
        **VALID_PAYLOAD,
        "sqft_living": 2400,
        "sqft_above": 1800,
        "sqft_basement": 600,
        "yr_built": 1975,
        "yr_renovated": 2005,
    }
    with TestClient(api.app) as client:
        resp = client.post("/api/predict", json=payload)

    assert resp.status_code == 200


@pytest.mark.parametrize(
    ("overrides", "expected_msg"),
    [
        ({"sqft_living": 1500, "sqft_above": 1200, "sqft_basement": 400}, "sqft_above + sqft_basement"),
        ({"yr_built": 2005, "yr_renovated": 1995}, "yr_renovated must be 0 or greater than or equal to yr_built"),
        ({"city": "Portland"}, "Choose a city listed in the training data"),
        ({"statezip": "WA 99999"}, "Choose a Washington ZIP code listed in the training data"),
    ],
)
def test_predict_validation_errors(overrides, expected_msg):
    payload = {**VALID_PAYLOAD, **overrides}
    with TestClient(api.app) as client:
        resp = client.post("/api/predict", json=payload)

    assert resp.status_code == 422
    assert expected_msg in resp.text
