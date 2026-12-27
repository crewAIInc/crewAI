import logging
import re
import time
from typing import Any
from urllib.parse import urlparse

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, field_validator

from crewai_tools.security.safe_path import validate_url


logger = logging.getLogger(__name__)


class FixedSeleniumScrapingToolSchema(BaseModel):
    """Input for SeleniumScrapingTool."""


class SeleniumScrapingToolSchema(FixedSeleniumScrapingToolSchema):
    """Input for SeleniumScrapingTool."""

    website_url: str = Field(
        ...,
        description="Mandatory website url to read the file. Must start with http:// or https://",
    )
    css_element: str = Field(
        ...,
        description="Mandatory css reference for element to scrape from the website",
    )

    @field_validator("website_url")
    @classmethod
    def validate_website_url(cls, v: str) -> str:
        if not v:
            raise ValueError("Website URL cannot be empty")

        if len(v) > 2048:  # Common maximum URL length
            raise ValueError("URL is too long (max 2048 characters)")

        if not re.match(r"^https?://", v):
            raise ValueError("URL must start with http:// or https://")

        try:
            result = urlparse(v)
            if not all([result.scheme, result.netloc]):
                raise ValueError("Invalid URL format")
        except Exception as e:
            raise ValueError(f"Invalid URL: {e!s}") from e

        if re.search(r"\s", v):
            raise ValueError("URL cannot contain whitespace")

        return v


class SeleniumScrapingTool(BaseTool):
    name: str = "Read a website content"
    description: str = "A tool that can be used to read a website content."
    args_schema: type[BaseModel] = SeleniumScrapingToolSchema
    website_url: str | None = None
    driver: Any | None = None
    cookie: dict[str, Any] | None = None
    wait_time: int | None = 3
    css_element: str | None = None
    return_html: bool | None = False
    _by: Any | None = None
    package_dependencies: list[str] = Field(
        default_factory=lambda: ["selenium", "webdriver-manager"]
    )

    def __init__(
        self,
        website_url: str | None = None,
        cookie: dict[str, Any] | None = None,
        css_element: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import (
                Options,
            )
            from selenium.webdriver.common.by import (
                By,
            )
        except ImportError:
            import click

            if click.confirm(
                "You are missing the 'selenium' and 'webdriver-manager' packages. Would you like to install it?"
            ):
                import subprocess

                subprocess.run(
                    ["uv", "pip", "install", "selenium", "webdriver-manager"],  # noqa: S607
                    check=True,
                )
                from selenium import webdriver
                from selenium.webdriver.chrome.options import (
                    Options,
                )
                from selenium.webdriver.common.by import (
                    By,
                )
            else:
                raise ImportError(
                    "`selenium` and `webdriver-manager` package not found, please run `uv add selenium webdriver-manager`"
                ) from None

        if "driver" not in kwargs:
            if "options" not in kwargs:
                options: Options = Options()
                options.add_argument("--headless")
            else:
                options = kwargs["options"]
            self.driver = webdriver.Chrome(options=options)
        else:
            self.driver = kwargs["driver"]

        self._by = By
        if cookie is not None:
            self.cookie = cookie

        if css_element is not None:
            self.css_element = css_element

        if website_url is not None:
            self.website_url = website_url
            self.description = (
                f"A tool that can be used to read {website_url}'s content."
            )
            self.args_schema = FixedSeleniumScrapingToolSchema

        self._generate_description()

    def _run(
        self,
        **kwargs: Any,
    ) -> Any:
        website_url = kwargs.get("website_url", self.website_url)
        css_element = kwargs.get("css_element", self.css_element)
        return_html = kwargs.get("return_html", self.return_html)
        try:
            self._make_request(website_url, self.cookie, self.wait_time)
            content = self._get_content(css_element, return_html)
            return "\n".join(content)
        except Exception as e:
            return f"Error scraping website: {e!s}"

    def _get_content(
        self, css_element: str | None, return_html: bool | None
    ) -> list[str]:
        content: list[str] = []

        if self._is_css_element_empty(css_element):
            content.append(self._get_body_content(return_html))
        else:
            content.extend(self._get_elements_content(css_element, return_html))

        # The browser follows redirects, and a page can navigate while the tool
        # waits. Checking after the read covers any move made before it.
        if self.driver is None:
            raise RuntimeError("Driver not initialized. Call _run first.")
        validate_url(self.driver.current_url)

        return content

    def _is_css_element_empty(self, css_element: str | None) -> bool:
        return css_element is None or css_element.strip() == ""

    def _get_body_content(self, return_html: bool | None) -> str:
        if self.driver is None or self._by is None:
            raise RuntimeError("Driver not initialized. Call _run first.")
        body_element = self.driver.find_element(self._by.TAG_NAME, "body")

        return str(
            body_element.get_attribute("outerHTML")
            if return_html
            else body_element.text
        )

    def _get_elements_content(
        self, css_element: str | None, return_html: bool | None
    ) -> list[str]:
        if self.driver is None or self._by is None:
            raise RuntimeError("Driver not initialized. Call _run first.")
        elements_content: list[str] = []

        for element in self.driver.find_elements(self._by.CSS_SELECTOR, css_element):
            elements_content.append(  # noqa: PERF401
                element.get_attribute("outerHTML") if return_html else element.text
            )

        return elements_content

    def _make_request(
        self, url: str | None, cookie: dict[str, Any] | None, wait_time: int | None
    ) -> None:
        if not url:
            raise ValueError("URL cannot be empty")

        if not re.match(r"^https?://", url):
            raise ValueError("URL must start with http:// or https://")

        validate_url(url)

        if self.driver is None:
            raise RuntimeError("Driver not initialized. Call _run first.")
        sleep_time = wait_time or 0
        self.driver.get(url)
        time.sleep(sleep_time)
        if cookie and self._is_cookie_for_page(cookie, url, self.driver.current_url):
            self.driver.add_cookie(cookie)
            time.sleep(sleep_time)
            self.driver.get(url)
            time.sleep(sleep_time)

    def _is_cookie_for_page(self, cookie: dict[str, Any], url: str, page: str) -> bool:
        """Whether the open page is on the site the developer chose for the cookie.

        That is the cookie's ``domain`` or else the site of a fixed ``website_url``.
        The page can be elsewhere: the agent may pick it, and a site may redirect.
        """
        host = urlparse(page).hostname or ""
        site = str(cookie.get("domain") or "").lstrip(".").lower()
        if not site and url == self.website_url:
            site = urlparse(url).hostname or ""
            if host and host == site.removeprefix("www."):
                return True
        if site and (host == site or host.endswith(f".{site}")):
            return True
        if not cookie.get("domain"):
            logger.warning(
                "SeleniumScrapingTool did not send its cookie to %s. Add a 'domain' to "
                "the cookie to say which site it is for.",
                host,
            )
        return False

    def close(self) -> None:
        """End the browser session so the process does not linger."""
        if self.driver is not None:
            self.driver.quit()
