import json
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


class TinyFishFetchInput(BaseModel):
    urls: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Up to 10 http(s) URLs to read",
    )
    format: Literal["markdown", "html", "json"] = Field(
        default="markdown", description="Output format of each page's content"
    )
    links: bool = Field(
        default=False, description="Also return the links found on each page"
    )


class TinyFishFetchTool(BaseTool):
    name: str = "TinyFish Fetch"
    description: str = (
        "Read up to 10 URLs in one call with TinyFish, including pages that need "
        "JavaScript, and get each page's title and clean content as markdown, HTML "
        "or JSON. Pages that could not be read are listed under 'errors'. Use it when "
        "you already have the URLs."
    )
    args_schema: type[BaseModel] = TinyFishFetchInput
    api_key: str | None = None
    fetch_url: str = "https://api.fetch.tinyfish.ai"
    timeout: int = 120
    max_content_chars: int | None = Field(
        default=20000,
        description="Truncate each page's content to this many characters (None keeps it all)",
    )
    env_vars: list[EnvVar] = Field(default_factory=api_key_env_var)
    package_dependencies: list[str] = Field(default_factory=lambda: ["requests"])

    def _run(
        self,
        urls: list[str],
        format: str = "markdown",
        links: bool = False,
        **_: Any,
    ) -> str:
        api_key = resolve_api_key(self.api_key)
        if not api_key:
            return MISSING_KEY

        payload: dict[str, Any] = {"urls": urls, "format": format}
        if links:
            payload["links"] = True
        try:
            resp = requests.post(
                self.fetch_url,
                json=payload,
                headers=headers(api_key),
                timeout=self.timeout,
            )
        except requests.Timeout:
            return "TinyFish Fetch timed out. Please try again."
        except requests.RequestException as exc:
            return f"TinyFish Fetch request failed: {exc}"
        if resp.status_code >= 300:
            return error_text("Fetch", resp)

        data = resp.json()
        pages = []
        for result in data.get("results", []):
            text = result.get("text")
            if isinstance(text, str) and self.max_content_chars is not None:
                text = text[: self.max_content_chars]
            page = {
                "url": result.get("url"),
                "final_url": result.get("final_url"),
                "title": result.get("title"),
                "text": text,
            }
            if links:
                page["links"] = result.get("links", [])
            pages.append(page)
        return json.dumps(
            {"results": pages, "errors": data.get("errors", [])}, ensure_ascii=False
        )
