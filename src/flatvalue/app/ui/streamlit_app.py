"""Streamlit UI that talks to the API over HTTP; the form arrives in T13."""

import os

import requests
import streamlit as st

DEFAULT_API_URL = "http://localhost:8000"


def api_url() -> str:
    """Return the base URL of the API, without a trailing slash."""
    return os.environ.get("API_URL", DEFAULT_API_URL).rstrip("/")


def check_api(base_url: str, timeout: float = 2.0) -> dict | None:
    """Call ``GET /health`` of the API."""
    try:
        response = requests.get(f"{base_url}/health", timeout=timeout)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def main() -> None:
    """Render the page."""
    st.set_page_config(page_title="FlatValue PL", page_icon="🏠")
    st.title("FlatValue PL")
    st.write("Wycena mieszkań w polskich miastach – formularz pojawi się w T13.")

    base_url = api_url()
    health = check_api(base_url)
    if health is None:
        st.error(f"API pod adresem {base_url} nie odpowiada.")
    else:
        st.success(f"API działa ({base_url}): {health}")


if __name__ == "__main__":
    main()
