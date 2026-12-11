"""Static checks of the Docker Compose stack (T05) - no Docker needed."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]


def test_three_services() -> None:
    assert set(SERVICES) == {"mlflow", "api", "ui"}


@pytest.mark.parametrize("name", ["mlflow", "api", "ui"])
def test_service_has_healthcheck_and_configurable_port(name: str) -> None:
    service = SERVICES[name]
    assert service["healthcheck"]["test"]
    assert all(re.match(r"\$\{\w+:-\d+\}:\d+$", port) for port in service["ports"])


@pytest.mark.parametrize("name", ["mlflow", "api", "ui"])
def test_dockerfile_is_based_on_python_slim(name: str) -> None:
    dockerfile = ROOT / SERVICES[name]["build"]["dockerfile"]
    bases = re.findall(r"^FROM (\S+)", dockerfile.read_text(), re.M)
    assert bases == ["python:3.11-slim"]


def test_startup_order_waits_for_health() -> None:
    assert SERVICES["api"]["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert SERVICES["ui"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_mlflow_data_is_on_a_named_volume() -> None:
    volume = SERVICES["mlflow"]["volumes"][0].split(":")[0]
    assert volume in COMPOSE["volumes"]
