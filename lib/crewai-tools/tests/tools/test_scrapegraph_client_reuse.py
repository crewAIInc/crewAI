import sys
import types
from unittest.mock import MagicMock

import pytest

from crewai_tools.tools.scrapegraph_scrape_tool import scrapegraph_scrape_tool as module


class FakeClient:
    """Stand-in for scrapegraph_py.Client with httpx-style close semantics."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key
        self.closed = False
        self.calls: list[str] = []

    def smartscraper(self, website_url: str, user_prompt: str) -> dict[str, str]:
        if self.closed:
            raise RuntimeError(
                "Cannot send a request, as the client has been closed."
            )
        self.calls.append(website_url)
        return {"result": f"content for {website_url}"}

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    package = types.ModuleType("scrapegraph_py")
    package.Client = FakeClient  # type: ignore[attr-defined]
    logger_module = types.ModuleType("scrapegraph_py.logger")
    logger_module.sgai_logger = MagicMock()  # type: ignore[attr-defined]
    package.logger = logger_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scrapegraph_py", package)
    monkeypatch.setitem(sys.modules, "scrapegraph_py.logger", logger_module)


def test_tool_can_scrape_more_than_once(fake_sdk: None) -> None:
    """A tool instance must stay usable across agent calls.

    ``_run`` used to close the shared client in a ``finally`` block while
    keeping it in ``self._client``, so the second scrape reused a closed
    client and failed.
    """
    tool = module.ScrapegraphScrapeTool(api_key="test-key")

    first = tool._run(website_url="https://example.com/one")
    second = tool._run(website_url="https://example.com/two")

    assert first == {"result": "content for https://example.com/one"}
    assert second == {"result": "content for https://example.com/two"}


def test_close_releases_the_client(fake_sdk: None) -> None:
    tool = module.ScrapegraphScrapeTool(api_key="test-key")
    client = tool._client

    tool.close()

    assert client.closed is True
    assert tool._client is None
    # Closing twice is harmless.
    tool.close()
