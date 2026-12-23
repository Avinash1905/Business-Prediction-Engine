"""Top-level smoke and metadata tests for Business Prediction Engine."""

from __future__ import annotations

import importlib
import re

import pytest

import bpe


def test_package_metadata() -> None:
    """Verify top-level package metadata and get_version() helper."""
    assert bpe.__title__ == "bpe"
    assert bpe.__license__ == "MIT"
    assert "Business Prediction Engine" in bpe.__description__
    assert re.match(r"^\d+\.\d+\.\d+", bpe.get_version())
    assert bpe.get_version() == bpe.__version__


@pytest.mark.parametrize(
    "module_name",
    [
        "bpe.core",
        "bpe.data",
        "bpe.forecasting",
        "bpe.ml",
        "bpe.business",
        "bpe.simulation",
        "bpe.evaluation",
        "bpe.mlops",
        "bpe.workflows",
    ],
)
def test_subpackage_imports(module_name: str) -> None:
    """Core BPE subpackages should import cleanly using stdlib dependencies."""
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_api_and_cli_modules_importable() -> None:
    """API and CLI modules should load cleanly without optional runtime servers."""
    api_mod = importlib.import_module("bpe.api")
    cli_mod = importlib.import_module("bpe.cli")
    assert api_mod is not None
    assert cli_mod is not None
