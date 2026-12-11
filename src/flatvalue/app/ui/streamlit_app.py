"""Streamlit form that asks the API for a price estimate.

The API address comes from the ``API_URL`` environment variable.

Status: "hello world" for Docker Compose (T05) that checks the API is up;
the form arrives in T13.
"""

import os

import requests
import streamlit as st

DEFAULT_API_URL = "http://localhost:8000"


def api_url() -> str:
    """Return the base URL of the API, without a trailing slash.

    Returns:
        str: value of ``API_URL`` or the local default.
    """
    return os.environ.get("API_URL", DEFAULT_API_URL).rstrip("/")


def check_api(base_url: str, timeout: float = 2.0) -> dict | None:
    """Call ``GET /health`` of the API.

    Args:
        base_url: base URL of the API.
        timeout: request timeout in seconds.

    Returns:
        dict | None: the health payload, or ``None`` if the API is unreachable
        or unhealthy.
    """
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
