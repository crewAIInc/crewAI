"""Tests for the crewai.rag module wrapper."""

import importlib
import subprocess
import sys

import pytest

import crewai.rag


@pytest.mark.parametrize("module", ["crewai", "crewai.rag.embeddings"])
def test_import_succeeds_with_warnings_as_errors(module: str) -> None:
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr


def test_child_module_is_bound_on_parent() -> None:
    embeddings = importlib.import_module("crewai.rag.embeddings")

    assert vars(crewai.rag)["embeddings"] is embeddings


def test_setting_other_attributes_is_refused() -> None:
    with pytest.raises(AttributeError, match="'foo' is not allowed"):
        crewai.rag.foo = 1  # type: ignore[attr-defined]


def test_module_with_mismatched_name_is_refused() -> None:
    with pytest.raises(AttributeError, match="'foo' is not allowed"):
        crewai.rag.foo = importlib.import_module("crewai.rag.embeddings")  # type: ignore[attr-defined]
