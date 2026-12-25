import os
import re
from typing import Any
from urllib.parse import urljoin, urlsplit

from pydantic import Field

from crewai_tools.security.safe_requests import safe_get


try:
    from bs4 import BeautifulSoup

    BEAUTIFULSOUP_AVAILABLE = True
except ImportError:
    BEAUTIFULSOUP_AVAILABLE = False
from crewai.tools import BaseTool
from pydantic import BaseModel


def _link_destination(href: str, base_url: str) -> str | None:
    """Resolve a web link without fetching it or changing its URL semantics."""
    # urlsplit silently removes some controls; reject them before parsing.
    if not href or any(
        char.isspace() or not char.isprintable() or char in '\\<>"`|' for char in href
    ):
        return None
    if re.search(r"%(?![0-9a-fA-F]{2})", href):
        return None
    try:
        original = urlsplit(href)
        if href.startswith("//") and not original.netloc:
            return None
        if original.scheme and (
            original.scheme not in {"http", "https"} or not original.netloc
        ):
            return None
        destination = urljoin(base_url, href)
        parsed = urlsplit(destination)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or any(char in parsed.hostname for char in '\\%<>"')
        ):
            return None
        # Accessing port validates both its syntax and range.
        _ = parsed.port
    except ValueError:
        return None
    # Markdown consumes character references and unescaped parentheses.
    return destination.replace("&", "&amp;").replace("(", r"\(").replace(")", r"\)")


def _markdown_label(label: str) -> str:
    """Keep anchor text literal inside a Markdown link label."""
    label = " ".join(label.split())
    label = label.replace("&", "&amp;")
    return re.sub(r"([\\`*_{}\[\]()#+.!<>|~-])", r"\\\1", label)


class FixedScrapeWebsiteToolSchema(BaseModel):
    """Input for ScrapeWebsiteTool."""


class ScrapeWebsiteToolSchema(FixedScrapeWebsiteToolSchema):
    """Input for ScrapeWebsiteTool."""

    website_url: str = Field(..., description="Mandatory website url to read the file")


class ScrapeWebsiteTool(BaseTool):
    name: str = "Read website content"
    description: str = "A tool that can be used to read a website content."
    args_schema: type[BaseModel] = ScrapeWebsiteToolSchema
    website_url: str | None = None
    cookies: dict[str, str] | None = None
    include_links: bool = Field(
        default=False,
        description="Preserve HTTP(S) links as inline Markdown; otherwise return legacy text.",
    )
    headers: dict[str, str] | None = Field(
        default_factory=lambda: {
            "User-Agent": "CrewAI-ScrapeWebsiteTool",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.9",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
        }
    )

    def __init__(
        self,
        website_url: str | None = None,
        cookies: dict[str, str] | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if not BEAUTIFULSOUP_AVAILABLE:
            raise ImportError(
                "beautifulsoup4 is not installed. Please install it with `pip install crewai-tools[beautifulsoup4]`"
            )

        if website_url is not None:
            self.website_url = website_url
            self.description = (
                f"A tool that can be used to read {website_url}'s content."
            )
            self.args_schema = FixedScrapeWebsiteToolSchema
            self._generate_description()
            if cookies is not None:
                self.cookies = {cookies["name"]: os.getenv(cookies["value"]) or ""}

    def _run(
        self,
        **kwargs: Any,
    ) -> Any:
        website_url: str | None = kwargs.get("website_url", self.website_url)
        if website_url is None:
            raise ValueError("Website URL must be provided.")

        page = safe_get(
            website_url,
            timeout=15,
            headers=self.headers,
            cookies=self.cookies if self.cookies else {},
        )

        page.encoding = page.apparent_encoding
        parsed = BeautifulSoup(page.text, "html.parser")

        if self.include_links:
            base_url = (
                page.url if isinstance(page.url, str) and page.url else website_url
            )
            for anchor in parsed.find_all("a"):
                href = anchor.get("href")
                if not isinstance(href, str):
                    continue
                destination = _link_destination(href, base_url)
                label = anchor.get_text(" ")
                if destination and label.strip():
                    anchor.replace_with(f"[{_markdown_label(label)}]({destination})")

        text = "The following text is scraped website content:\n\n"
        text += parsed.get_text(" ")
        text = re.sub("[ \t]+", " ", text)
        return re.sub("\\s+\n\\s+", "\n", text)
