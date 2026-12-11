"""ScrapflyScrapeWebsiteTool builds its client after installing a missing scrapfly-sdk."""

import subprocess
import sys
from types import ModuleType
from typing import Any

import click
import pytest

from crewai_tools.tools.scrapfly_scrape_website_tool.scrapfly_scrape_website_tool import (
    ScrapflyScrapeWebsiteTool,
)


class FakeScrapflyClient:
    def __init__(self, key: str | None) -> None:
        self.key = key


def test_builds_client_after_installing_scrapfly_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A None entry makes `import scrapfly` raise ImportError, as if not installed.
    monkeypatch.setitem(sys.modules, "scrapfly", None)
    monkeypatch.setattr(click, "confirm", lambda *args, **kwargs: True)

    installs: list[list[str]] = []

    def fake_install(cmd: list[str], **kwargs: Any) -> None:
        installs.append(cmd)
        scrapfly = ModuleType("scrapfly")
        scrapfly.ScrapflyClient = FakeScrapflyClient  # type: ignore[attr-defined]
        sys.modules["scrapfly"] = scrapfly

    monkeypatch.setattr(subprocess, "run", fake_install)

    tool = ScrapflyScrapeWebsiteTool(api_key="test-key")

    assert installs == [["uv", "add", "scrapfly-sdk"]]
    assert isinstance(tool.scrapfly, FakeScrapflyClient)
    assert tool.scrapfly.key == "test-key"


def test_declining_the_install_raises_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "scrapfly", None)
    monkeypatch.setattr(click, "confirm", lambda *args, **kwargs: False)

    with pytest.raises(ImportError, match="scrapfly-sdk"):
        ScrapflyScrapeWebsiteTool(api_key="test-key")
