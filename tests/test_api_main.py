"""Tests for the "hello world" FastAPI app (T05)."""

import pytest
from fastapi.testclient import TestClient

from flatvalue import __version__
from flatvalue.app.api.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": False}


def test_root_reports_mlflow_uri(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    body = client.get("/").json()
    assert body["version"] == __version__
    assert body["mlflow_tracking_uri"] == "http://mlflow:5000"
