from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from crewai_tools.aws.bedrock.browser.browser_session_manager import (
    BrowserSessionManager,
)
from crewai_tools.tools.browser_use_tool.browser_use_tool import _load_sdk


if TYPE_CHECKING:
    from playwright.async_api import Browser as AsyncBrowser
    from playwright.sync_api import Browser as SyncBrowser

logger = logging.getLogger(__name__)


class BrowserUseCloudBrowser:
    """One Browser Use Cloud browser, stopped through the API."""

    def __init__(self, api_key: str, browser_id: str, cdp_url: str) -> None:
        """Initialize the handle.

        Args:
            api_key: Browser Use Cloud API key used to stop the browser.
            browser_id: ID of the cloud browser session.
            cdp_url: CDP endpoint to connect to.
        """
        self.api_key = api_key
        self.browser_id = browser_id
        self.cdp_url = cdp_url

    def stop(self) -> None:
        """Stop the browser so it no longer uses credits."""
        sdk = _load_sdk()
        with sdk.BrowserUse(api_key=self.api_key) as client:
            client.browsers.stop(self.browser_id)


class BrowserUseSessionManager(BrowserSessionManager):
    """Per-thread Browser Use Cloud browsers for ``BrowserToolkit``.

    Each thread gets its own cloud browser, created on first use with
    ``POST /api/v4/browsers`` and driven by Playwright over its CDP URL.
    Closing a session stops the browser.

    Example:
        ```python
        from crewai_tools.aws.bedrock.browser import BrowserToolkit
        from crewai_tools.tools.browser_use_tool import BrowserUseSessionManager

        toolkit = BrowserToolkit(session_manager=BrowserUseSessionManager())
        browser_tools = toolkit.get_tools()
        ```
    """

    def __init__(
        self,
        api_key: str | None = None,
        profile_id: str | None = None,
        proxy_country_code: str | None = None,
        timeout: int | None = None,
    ) -> None:
        """Initialize the session manager.

        Args:
            api_key: Browser Use Cloud API key. Defaults to ``BROWSER_USE_API_KEY``.
            profile_id: Optional browser profile to load (cookies, logins).
            proxy_country_code: Optional proxy country, for example ``"us"``.
            timeout: Optional browser lifetime in minutes.
        """
        super().__init__()
        self.api_key = api_key or os.getenv("BROWSER_USE_API_KEY")
        options = {
            "profile_id": profile_id,
            "proxy_country_code": proxy_country_code,
            "timeout": timeout,
        }
        self.browser_options: dict[str, Any] = {
            key: value for key, value in options.items() if value is not None
        }

    def _require_api_key(self) -> str:
        if not self.api_key:
            raise ValueError(
                "BROWSER_USE_API_KEY is not set. Create a key at "
                "https://cloud.browser-use.com/settings?tab=api-keys"
            )
        return self.api_key

    def _start_cloud_browser(self) -> BrowserUseCloudBrowser:
        api_key = self._require_api_key()
        sdk = _load_sdk()
        with sdk.BrowserUse(api_key=api_key) as client:
            session = client.browsers.create(**self.browser_options)
        return self._cloud_browser(api_key, session)

    async def _astart_cloud_browser(self) -> BrowserUseCloudBrowser:
        api_key = self._require_api_key()
        sdk = _load_sdk()
        async with sdk.AsyncBrowserUse(api_key=api_key) as client:
            session = await client.browsers.create(**self.browser_options)
        return self._cloud_browser(api_key, session)

    @staticmethod
    def _cloud_browser(api_key: str, session: Any) -> BrowserUseCloudBrowser:
        cloud_browser = BrowserUseCloudBrowser(
            api_key, str(session.id), session.cdp_url or ""
        )
        if not cloud_browser.cdp_url:
            _stop_quietly(cloud_browser)
            raise RuntimeError(
                f"Browser Use browser {cloud_browser.browser_id} has no CDP URL"
            )
        return cloud_browser

    async def _create_async_browser_session(  # type: ignore[override]
        self, thread_id: str
    ) -> tuple[BrowserUseCloudBrowser, AsyncBrowser]:
        cloud_browser = await self._astart_cloud_browser()
        try:
            from playwright.async_api import async_playwright

            playwright = await async_playwright().start()
            browser = await playwright.chromium.connect_over_cdp(
                cloud_browser.cdp_url, timeout=30000
            )
        except BaseException:
            _stop_quietly(cloud_browser)
            raise
        logger.info(
            f"Connected thread {thread_id} to Browser Use browser "
            f"{cloud_browser.browser_id}"
        )
        return cloud_browser, browser

    def _create_sync_browser_session(self, thread_id: str) -> SyncBrowser:
        cloud_browser = self._start_cloud_browser()
        try:
            from playwright.sync_api import sync_playwright

            playwright = sync_playwright().start()
            browser = playwright.chromium.connect_over_cdp(
                cloud_browser.cdp_url, timeout=30000
            )
        except BaseException:
            _stop_quietly(cloud_browser)
            raise
        logger.info(
            f"Connected thread {thread_id} to Browser Use browser "
            f"{cloud_browser.browser_id}"
        )
        with self._lock:
            self._sync_sessions[thread_id] = (cloud_browser, browser)  # type: ignore[assignment]
        return browser


def _stop_quietly(cloud_browser: BrowserUseCloudBrowser) -> None:
    try:
        cloud_browser.stop()
    except Exception as exc:
        logger.warning(
            f"Error stopping Browser Use browser {cloud_browser.browser_id}: {exc}"
        )
