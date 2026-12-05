"""Smoke tests for the package skeleton: everything imports and is documented."""

import importlib
import pkgutil

import pytest

import flatvalue

MODULE_NAMES = sorted(
    module.name
    for module in pkgutil.walk_packages(flatvalue.__path__, prefix="flatvalue.")
)

EXPECTED_PACKAGES = {
    "flatvalue.data",
    "flatvalue.model",
    "flatvalue.monitoring",
    "flatvalue.pipeline",
    "flatvalue.app",
    "flatvalue.app.api",
    "flatvalue.app.ui",
}


def test_version_is_defined():
    assert isinstance(flatvalue.__version__, str)
    assert flatvalue.__version__


def test_expected_packages_exist():
    assert set(MODULE_NAMES) >= EXPECTED_PACKAGES


@pytest.mark.parametrize("module_name", ["flatvalue", *MODULE_NAMES])
def test_module_imports_and_has_docstring(module_name):
    module = importlib.import_module(module_name)
    assert module.__doc__, f"{module_name} is missing a module docstring"
