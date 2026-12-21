"""Streamlit UI that talks to the API over HTTP (T13).

The form fields and their ranges come from the data contract, the request and
response from the API schemas. The UI holds no ML logic: it only calls
``POST /predict``. With ``API_MOCK=1`` it answers with the example response
from ``docs/examples/predict_response.json`` instead (until T12 is merged).
"""

import json
import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from pydantic import ValidationError

from flatvalue.app.api.schemas import ApartmentFeatures, PredictionResponse
from flatvalue.data.contract import (
    AMENITIES,
    AREA_BOUNDS,
    CENTRE_DISTANCE_BOUNDS,
    CITY_LABELS,
    FEATURE_COLUMNS,
    FLOOR_BOUNDS,
    FLOOR_COUNT_BOUNDS,
    MAX_BUILD_YEAR,
    MIN_BUILD_YEAR,
    POI_DISTANCE_BOUNDS,
    POI_DISTANCES,
    ROOMS_BOUNDS,
    City,
    get_column,
)

DEFAULT_API_URL = "http://localhost:8000"
PREDICT_TIMEOUT = 10.0

PROJECT_ROOT = Path(__file__).resolve().parents[4]
MOCK_RESPONSE_PATH = PROJECT_ROOT / "docs" / "examples" / "predict_response.json"

# The request takes build_year where the model has building_age (data contract).
FIELD_LABELS: dict[str, str] = {
    **{
        name: get_column(name).label
        for name in FEATURE_COLUMNS
        if name != "building_age"
    },
    "build_year": "Rok budowy",
}


class ApiError(Exception):
    """The API could not give a price; the message is ready to show to the user."""


def api_url() -> str:
    """Return the base URL of the API, without a trailing slash."""
    return os.environ.get("API_URL", DEFAULT_API_URL).rstrip("/")


def mock_enabled() -> bool:
    """Whether the UI should answer with the example response (``API_MOCK=1``)."""
    return os.environ.get("API_MOCK", "").strip().lower() in {"1", "true", "yes"}


def check_api(base_url: str, timeout: float = 2.0) -> dict | None:
    """Call ``GET /health`` of the API."""
    try:
        response = requests.get(f"{base_url}/health", timeout=timeout)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def format_pln(value: float) -> str:
    """Format a price as Polish złoty, e.g. ``645 000 zł``."""
    return f"{round(value):,}".replace(",", " ") + " zł"


def build_request(values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Turn form values into a ``POST /predict`` body.

    Args:
        values: Field name -> value from the form; ``None`` means left empty.

    Returns:
        The JSON body and an empty list, or ``None`` and messages in Polish.
    """
    floor, floor_count = values.get("floor"), values.get("floor_count")
    if floor is not None and floor_count is not None and floor > floor_count:
        return None, [
            f"Piętro ({floor}) nie może być wyższe niż liczba pięter "
            f"w budynku ({floor_count})."
        ]
    try:
        features = ApartmentFeatures(**values)
    except ValidationError as exc:
        messages = []
        for error in exc.errors():
            field = str(error["loc"][0]) if error["loc"] else ""
            label = FIELD_LABELS.get(field, field or "Formularz")
            messages.append(f"{label}: {error['msg']}")
        return None, messages
    return features.model_dump(mode="json"), []


def load_mock_response(path: Path = MOCK_RESPONSE_PATH) -> PredictionResponse:
    """Read the example ``POST /predict`` response used in mock mode."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ApiError(f"Tryb mock: nie da się wczytać {path.name} ({exc}).") from exc
    return PredictionResponse.model_validate(payload)


def predict(
    base_url: str, payload: dict[str, Any], timeout: float = PREDICT_TIMEOUT
) -> PredictionResponse:
    """Call ``POST /predict`` and return the parsed response.

    Raises:
        ApiError: The API is down, answered with an error or sent a bad body.
    """
    try:
        response = requests.post(f"{base_url}/predict", json=payload, timeout=timeout)
    except requests.Timeout as exc:
        raise ApiError(
            f"API pod adresem {base_url} nie odpowiedziało w {timeout:.0f} s."
        ) from exc
    except requests.RequestException as exc:
        raise ApiError(
            f"API pod adresem {base_url} nie odpowiada. Sprawdź, czy serwis działa "
            "(`make up`) i czy `API_URL` jest ustawione poprawnie."
        ) from exc
    if response.status_code == 404:
        raise ApiError(f"API pod adresem {base_url} nie ma jeszcze endpointu /predict.")
    if response.status_code == 422:
        raise ApiError(f"API odrzuciło dane mieszkania: {_detail(response)}")
    if response.status_code >= 400:
        raise ApiError(f"API zwróciło błąd {response.status_code}: {_detail(response)}")
    try:
        return PredictionResponse.model_validate(response.json())
    except (ValueError, ValidationError) as exc:
        raise ApiError("API zwróciło odpowiedź w nieoczekiwanym formacie.") from exc


def _detail(response: requests.Response) -> str:
    try:
        detail = response.json().get("detail", "")
    except (ValueError, AttributeError):
        detail = ""
    return str(detail) or response.reason or "brak szczegółów"


def get_prediction(payload: dict[str, Any]) -> PredictionResponse:
    """Return a price from the mock or from the API, depending on ``API_MOCK``."""
    if mock_enabled():
        return load_mock_response()
    return predict(api_url(), payload)


def _range_help(bounds_min: float, bounds_max: float, unit: str = "") -> str:
    suffix = f" {unit}" if unit else ""
    return f"Zakres: {bounds_min:g} – {bounds_max:g}{suffix}."


def render_form() -> dict[str, Any] | None:
    """Draw the apartment form; return its values after submit, else ``None``."""
    with st.form("apartment"):
        city = st.selectbox(
            FIELD_LABELS["city"],
            options=list(City),
            format_func=lambda c: CITY_LABELS[City(c)],
        )
        left, right = st.columns(2)
        values: dict[str, Any] = {
            "city": city,
            "square_meters": left.number_input(
                FIELD_LABELS["square_meters"],
                min_value=AREA_BOUNDS.min_value,
                max_value=AREA_BOUNDS.max_value,
                value=50.0,
                step=0.5,
                help=_range_help(AREA_BOUNDS.min_value, AREA_BOUNDS.max_value, "m²"),
            ),
            "rooms": right.number_input(
                FIELD_LABELS["rooms"],
                min_value=int(ROOMS_BOUNDS.min_value),
                max_value=int(ROOMS_BOUNDS.max_value),
                value=2,
            ),
            "floor": left.number_input(
                FIELD_LABELS["floor"],
                min_value=int(FLOOR_BOUNDS.min_value),
                max_value=int(FLOOR_BOUNDS.max_value),
                value=1,
                help="0 = parter.",
            ),
            "floor_count": right.number_input(
                FIELD_LABELS["floor_count"],
                min_value=int(FLOOR_COUNT_BOUNDS.min_value),
                max_value=int(FLOOR_COUNT_BOUNDS.max_value),
                value=None,
                placeholder="nie wiem",
                help="Opcjonalne.",
            ),
            "build_year": left.number_input(
                FIELD_LABELS["build_year"],
                min_value=MIN_BUILD_YEAR,
                max_value=MAX_BUILD_YEAR,
                value=2000,
            ),
            "centre_distance": right.number_input(
                FIELD_LABELS["centre_distance"],
                min_value=CENTRE_DISTANCE_BOUNDS.min_value,
                max_value=CENTRE_DISTANCE_BOUNDS.max_value,
                value=3.0,
                step=0.1,
            ),
        }
        with st.expander("Odległości do punktów w okolicy (opcjonalne)"):
            for name in POI_DISTANCES:
                values[name] = st.number_input(
                    FIELD_LABELS[name],
                    min_value=POI_DISTANCE_BOUNDS.min_value,
                    max_value=POI_DISTANCE_BOUNDS.max_value,
                    value=None,
                    step=0.1,
                    placeholder="nie wiem",
                )
        columns = st.columns(len(AMENITIES))
        for column, name in zip(columns, AMENITIES, strict=True):
            values[name] = column.checkbox(FIELD_LABELS[name])
        submitted = st.form_submit_button("Wyceń mieszkanie", type="primary")
    return values if submitted else None


def render_result(result: PredictionResponse) -> None:
    """Show the price and, in the footer, which model answered."""
    st.metric("Szacowana cena", format_pln(result.price_pln))
    footer = f"Model v{result.model_version} · dane {result.data_version}"
    if mock_enabled():
        footer += " · odpowiedź przykładowa (API_MOCK)"
    st.caption(footer)


def main() -> None:
    """Render the page."""
    st.set_page_config(page_title="FlatValue PL", page_icon="🏠")
    st.title("FlatValue PL")
    st.write("Wycena mieszkań w polskich miastach.")

    base_url = api_url()
    if mock_enabled():
        st.info("Tryb mock: wyniki pochodzą z przykładowej odpowiedzi, nie z modelu.")
    elif check_api(base_url) is None:
        st.error(f"API pod adresem {base_url} nie odpowiada.")

    values = render_form()
    if values is None:
        return
    payload, errors = build_request(values)
    if payload is None:
        for message in errors:
            st.error(message)
        return
    try:
        result = get_prediction(payload)
    except ApiError as exc:
        st.error(str(exc))
        return
    render_result(result)


if __name__ == "__main__":
    main()