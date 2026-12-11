"""Tests for the "hello world" Streamlit app (T05)."""

from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from flatvalue.app.ui import streamlit_app

APP_PATH = Path(streamlit_app.__file__)


class FakeResponse:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(f"HTTP {self.status}")

    def json(self) -> dict:
        return self.payload


def test_api_url_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_URL", raising=False)
    assert streamlit_app.api_url() == "http://localhost:8000"
    monkeypatch.setenv("API_URL", "http://api:8000/")
    assert streamlit_app.api_url() == "http://api:8000"


def test_check_api_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        streamlit_app.requests, "get", lambda *_a, **_k: FakeResponse({"status": "ok"})
    )
    assert streamlit_app.check_api("http://api:8000") == {"status": "ok"}


def test_check_api_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(streamlit_app.requests, "get", refuse)
    assert streamlit_app.check_api("http://api:8000") is None


def test_check_api_error_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        streamlit_app.requests, "get", lambda *_a, **_k: FakeResponse({}, 503)
    )
    assert streamlit_app.check_api("http://api:8000") is None


def test_page_shows_error_when_api_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    # Nothing listens on port 9 (discard); the request fails fast.
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    page = AppTest.from_file(str(APP_PATH)).run(timeout=10)
    assert page.title[0].value == "FlatValue PL"
    assert "nie odpowiada" in page.error[0].value
