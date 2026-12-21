import json
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from flatvalue.app.ui import streamlit_app

APP_PATH = Path(streamlit_app.__file__)
EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"
EXAMPLE_RESPONSE = json.loads((EXAMPLES / "predict_response.json").read_text())


class FakeResponse:
    def __init__(self, payload: object, status: int = 200) -> None:
        self.payload = payload
        self.status_code = status
        self.reason = "Error" if status >= 400 else "OK"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> object:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def form_values(**overrides: object) -> dict:
    values = json.loads((EXAMPLES / "predict_request_minimal.json").read_text())
    values.update(overrides)
    return values


@pytest.mark.parametrize(
    ("value", "expected"),
    [(645000.0, "645 000 zł"), (912000.4, "912 000 zł"), (1234567.6, "1 234 568 zł")],
)
def test_format_pln(value: float, expected: str) -> None:
    assert streamlit_app.format_pln(value) == expected


def test_field_labels_cover_every_request_field() -> None:
    fields = streamlit_app.ApartmentFeatures.model_fields
    assert set(streamlit_app.FIELD_LABELS) == set(fields)


def test_build_request_accepts_example() -> None:
    payload, errors = streamlit_app.build_request(form_values())
    assert errors == []
    assert payload["city"] == "krakow"
    assert payload["floor_count"] is None


def test_build_request_rejects_floor_above_building() -> None:
    payload, errors = streamlit_app.build_request(form_values(floor=5, floor_count=3))
    assert payload is None
    assert "Piętro (5)" in errors[0]


def test_build_request_reports_out_of_range_field_by_label() -> None:
    payload, errors = streamlit_app.build_request(form_values(square_meters=5.0))
    assert payload is None
    assert errors[0].startswith("Metraż [m²]:")


def test_mock_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_MOCK", raising=False)
    assert not streamlit_app.mock_enabled()
    monkeypatch.setenv("API_MOCK", "1")
    assert streamlit_app.mock_enabled()


def test_mock_response_matches_schema() -> None:
    result = streamlit_app.load_mock_response()
    assert result.price_pln == EXAMPLE_RESPONSE["price_pln"]


def test_mock_response_missing_file(tmp_path: Path) -> None:
    with pytest.raises(streamlit_app.ApiError, match="Tryb mock"):
        streamlit_app.load_mock_response(tmp_path / "missing.json")


def test_predict_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        calls.append((url, kwargs["json"]))
        return FakeResponse(EXAMPLE_RESPONSE)

    monkeypatch.setattr(streamlit_app.requests, "post", fake_post)
    result = streamlit_app.predict("http://api:8000", {"city": "krakow"})
    assert result.model_version == "3"
    assert calls == [("http://api:8000/predict", {"city": "krakow"})]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (requests.ConnectionError("refused"), "nie odpowiada"),
        (requests.Timeout("slow"), "nie odpowiedziało"),
    ],
)
def test_predict_api_unreachable(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: str
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(streamlit_app.requests, "post", fail)
    with pytest.raises(streamlit_app.ApiError, match=expected):
        streamlit_app.predict("http://api:8000", {})


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (FakeResponse({"detail": "Not Found"}, 404), "nie ma jeszcze endpointu"),
        (FakeResponse({"detail": "bad city"}, 422), "odrzuciło dane mieszkania: bad"),
        (FakeResponse(ValueError("not json"), 500), "błąd 500: Error"),
        (FakeResponse({"price_pln": -1}), "nieoczekiwanym formacie"),
    ],
)
def test_predict_api_errors(
    monkeypatch: pytest.MonkeyPatch, response: FakeResponse, expected: str
) -> None:
    monkeypatch.setattr(streamlit_app.requests, "post", lambda *_a, **_k: response)
    with pytest.raises(streamlit_app.ApiError, match=expected):
        streamlit_app.predict("http://api:8000", {})


def run_page() -> AppTest:
    return AppTest.from_file(str(APP_PATH)).run(timeout=10)


def submit(page: AppTest) -> AppTest:
    return page.button[0].click().run(timeout=10)


def test_form_has_contract_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_MOCK", "1")
    page = run_page()
    assert len(page.selectbox[0].options) == 15
    assert "Kraków" in page.selectbox[0].options
    assert [box.label for box in page.checkbox] == [
        "Miejsce parkingowe",
        "Balkon",
        "Winda",
    ]
    area = next(n for n in page.number_input if n.label == "Metraż [m²]")
    assert (area.min, area.max) == (15.0, 500.0)


def test_submit_in_mock_mode_shows_price_and_model_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_MOCK", "1")
    page = submit(run_page())
    assert not page.error
    assert page.metric[0].value == "912 000 zł"
    assert "Model v3" in page.caption[0].value


def test_submit_with_api_down_shows_readable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("API_MOCK", raising=False)
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    page = submit(run_page())
    assert not page.metric
    assert any("nie odpowiada" in error.value for error in page.error)


def test_submit_calls_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_MOCK", raising=False)
    sent = []

    def fake_post(_url: str, **kwargs: object) -> FakeResponse:
        sent.append(kwargs["json"])
        return FakeResponse(EXAMPLE_RESPONSE)

    monkeypatch.setattr(requests, "get", lambda *_a, **_k: FakeResponse({}))
    monkeypatch.setattr(requests, "post", fake_post)
    page = submit(run_page())
    assert page.metric[0].value == "912 000 zł"
    assert sent[0]["city"] == "bialystok"
    assert sent[0]["has_balcony"] is False


def test_floor_above_building_blocks_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_MOCK", "1")
    page = run_page()
    next(n for n in page.number_input if n.label == "Piętro").set_value(5)
    next(n for n in page.number_input if n.label.startswith("Liczba pięter")).set_value(
        3
    )
    page = submit(page)
    assert not page.metric
    assert "nie może być wyższe" in page.error[0].value