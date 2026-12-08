"""Tests for BrowserUseSessionManager against a fake Browser Use API v4."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from typing import Any

from crewai_tools.aws.bedrock.browser import BrowserToolkit
from crewai_tools.tools.browser_use_tool import BrowserUseSessionManager
import httpx
import pytest


pytest.importorskip("browser_use_sdk")

BROWSER_ID = "44444444-4444-4444-4444-444444444444"
CDP_URL = "wss://cdp.example.test/devtools/browser/abc?token=t"


def _browser_session(status: str) -> dict[str, Any]:
    return {
        "id": BROWSER_ID,
        "status": status,
        "cdpUrl": CDP_URL,
        "liveUrl": "https://live.example.test/abc",
        "timeoutAt": "2026-01-01T01:00:00Z",
        "startedAt": "2026-01-01T00:00:00Z",
    }


class FakeBrowsersApi:
    """Records requests and answers like the v4 browsers endpoints."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/api/v4/browsers":
            return httpx.Response(200, json=_browser_session("active"))
        if request.method == "PATCH" and path == f"/api/v4/browsers/{BROWSER_ID}":
            return httpx.Response(200, json=_browser_session("stopped"))
        return httpx.Response(404, json={"detail": "not found"})

    def calls(self) -> list[tuple[str, str, dict[str, Any]]]:
        return [
            (r.method, r.url.path, json.loads(r.content) if r.content else {})
            for r in self.requests
        ]


class FakeBrowser:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeAsyncBrowser(FakeBrowser):
    async def close(self) -> None:  # type: ignore[override]
        self.closed = True


class FakePlaywright:
    """Stands in for playwright's sync and async CDP connect."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.endpoints: list[str] = []

    def _connect(self, endpoint_url: str, **_: Any) -> FakeBrowser:
        self.endpoints.append(endpoint_url)
        if self.fail:
            raise ConnectionError("cdp connect failed")
        return FakeBrowser()

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = self

        class SyncStarter:
            def start(self) -> Any:
                return types.SimpleNamespace(
                    chromium=types.SimpleNamespace(connect_over_cdp=fake._connect)
                )

        class AsyncStarter:
            async def start(self) -> Any:
                async def connect(endpoint_url: str, **kw: Any) -> FakeBrowser:
                    fake._connect(endpoint_url, **kw)
                    return FakeAsyncBrowser()

                return types.SimpleNamespace(
                    chromium=types.SimpleNamespace(connect_over_cdp=connect)
                )

        sync_api = types.ModuleType("playwright.sync_api")
        sync_api.sync_playwright = SyncStarter  # type: ignore[attr-defined]
        async_api = types.ModuleType("playwright.async_api")
        async_api.async_playwright = AsyncStarter  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
        monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)
        monkeypatch.setitem(sys.modules, "playwright.async_api", async_api)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeBrowsersApi:
    fake = FakeBrowsersApi()
    transport = httpx.MockTransport(fake)
    real_client, real_async_client = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "Client", lambda *a, **kw: real_client(*a, transport=transport, **kw)
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, transport=transport, **kw),
    )
    monkeypatch.setenv("BROWSER_USE_API_KEY", "test-key")
    return fake


@pytest.fixture
def playwright(monkeypatch: pytest.MonkeyPatch) -> FakePlaywright:
    fake = FakePlaywright()
    fake.install(monkeypatch)
    return fake


def test_toolkit_drives_a_cloud_browser_over_cdp_and_stops_it(
    api: FakeBrowsersApi, playwright: FakePlaywright
) -> None:
    manager = BrowserUseSessionManager(profile_id="profile-1")
    toolkit = BrowserToolkit(session_manager=manager)

    browser = toolkit.session_manager.get_sync_browser("thread-1")
    assert toolkit.session_manager.get_sync_browser("thread-1") is browser
    toolkit.session_manager.close_sync_browser("thread-1")

    assert playwright.endpoints == [CDP_URL]
    assert browser.closed
    assert api.calls() == [
        ("POST", "/api/v4/browsers", {"profileId": "profile-1"}),
        ("PATCH", f"/api/v4/browsers/{BROWSER_ID}", {"action": "stop"}),
    ]


def test_async_session_creates_and_stops_the_browser(
    api: FakeBrowsersApi, playwright: FakePlaywright
) -> None:
    manager = BrowserUseSessionManager()

    async def run() -> FakeBrowser:
        browser = await manager.get_async_browser("thread-1")
        await manager.close_all_browsers()
        return browser

    browser = asyncio.run(run())

    assert playwright.endpoints == [CDP_URL]
    assert browser.closed
    assert [(m, p) for m, p, _ in api.calls()] == [
        ("POST", "/api/v4/browsers"),
        ("PATCH", f"/api/v4/browsers/{BROWSER_ID}"),
    ]


def test_failed_cdp_connect_stops_the_browser(
    api: FakeBrowsersApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakePlaywright(fail=True).install(monkeypatch)

    with pytest.raises(ConnectionError):
        BrowserUseSessionManager().get_sync_browser("thread-1")

    assert [m for m, _, _ in api.calls()] == ["POST", "PATCH"]


def test_missing_api_key_sends_no_request(
    api: FakeBrowsersApi, playwright: FakePlaywright, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BROWSER_USE_API_KEY")

    with pytest.raises(ValueError, match="BROWSER_USE_API_KEY"):
        BrowserUseSessionManager().get_sync_browser("thread-1")

    assert api.requests == []
