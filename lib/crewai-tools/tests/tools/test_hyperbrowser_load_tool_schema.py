import sys
from types import ModuleType

import pytest

from crewai_tools.tools.hyperbrowser_load_tool.hyperbrowser_load_tool import (
    HyperbrowserLoadTool,
    HyperbrowserLoadToolSchema,
)


class FakeHyperbrowser:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key


@pytest.fixture(autouse=True)
def fake_hyperbrowser_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("hyperbrowser")
    module.Hyperbrowser = FakeHyperbrowser  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hyperbrowser", module)


def test_params_is_optional() -> None:
    """`params` is typed as optional, so the tool call must not require it."""
    schema = HyperbrowserLoadToolSchema(url="https://example.com", operation="scrape")

    assert schema.params is None
    assert "params" not in HyperbrowserLoadToolSchema.model_json_schema()["required"]


def test_env_only_construction_uses_env_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERBROWSER_API_KEY", "env-key")

    tool = HyperbrowserLoadTool()

    assert tool.api_key == "env-key"
    assert tool.hyperbrowser.api_key == "env-key"


def test_explicit_api_key_takes_precedence_over_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HYPERBROWSER_API_KEY", "env-key")

    tool = HyperbrowserLoadTool(api_key="explicit-key")

    assert tool.api_key == "explicit-key"


def test_missing_api_key_everywhere_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HYPERBROWSER_API_KEY", raising=False)

    with pytest.raises(ValueError, match="HYPERBROWSER_API_KEY"):
        HyperbrowserLoadTool()
