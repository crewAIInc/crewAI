from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
import requests

from crewai_tools.tools.tinyfish_tools._client import (
    MISSING_KEY,
    api_key_env_var,
    error_text,
    headers,
    resolve_api_key,
)


class TinyFishBrowserInput(BaseModel):
    url: str = Field(..., description="The page to open in the remote browser")


class TinyFishBrowserTool(BaseTool):
    name: str = "TinyFish Browser"
    description: str = (
        "Open a page in a TinyFish remote browser (a cloud Chromium with a "
        "residential proxy) and return the rendered page text. The browser session "
        "is closed afterwards. Use it when a page only renders in a real browser; "
        "TinyFish Fetch is faster for ordinary pages."
    )
    args_schema: type[BaseModel] = TinyFishBrowserInput
    api_key: str | None = None
    browser_url: str = "https://api.browser.tinyfish.ai"
    output: Literal["text", "html"] = "text"
    proxy_country_code: str | None = Field(
        default=None, description="Exit country for the session's proxy, e.g. 'DE'"
    )
    navigation_timeout_ms: int = 60000
    max_content_chars: int | None = 20000
    env_vars: list[EnvVar] = Field(default_factory=api_key_env_var)
    package_dependencies: list[str] = Field(
        default_factory=lambda: ["requests", "playwright"]
    )

    def _run(self, url: str, **_: Any) -> str:
        api_key = resolve_api_key(self.api_key)
        if not api_key:
            return MISSING_KEY
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return (
                "Error: TinyFish Browser needs Playwright. Install it with "
                "`uv add playwright` (no local browser download is needed)."
            )

        body: dict[str, Any] = {}
        if self.proxy_country_code:
            body["proxy_config"] = {"country_code": self.proxy_country_code.upper()}
        try:
            resp = requests.post(
                self.browser_url, json=body, headers=headers(api_key), timeout=90
            )
        except requests.RequestException as exc:
            return f"TinyFish Browser session request failed: {exc}"
        if resp.status_code >= 300:
            return error_text("Browser", resp)
        session = resp.json()

        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.connect_over_cdp(session["cdp_url"])
                context = (
                    browser.contexts[0] if browser.contexts else browser.new_context()
                )
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(url, timeout=self.navigation_timeout_ms)
                content = (
                    page.content() if self.output == "html" else page.inner_text("body")
                )
                final_url = page.url
                browser.close()
        except Exception as exc:
            return f"TinyFish Browser could not load {url}: {exc}"
        finally:
            try:
                requests.delete(
                    f"{self.browser_url}/{session['session_id']}",
                    headers=headers(api_key),
                    timeout=30,
                )
            except requests.RequestException:
                pass

        if self.max_content_chars is not None:
            content = content[: self.max_content_chars]
        return f"URL: {final_url}\n\n{content}"
