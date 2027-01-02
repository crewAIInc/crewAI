import os
import shutil
import subprocess
from typing import Any, Literal

from crewai.tools import BaseTool
from pydantic import BaseModel, Field
import requests

from crewai_tools.security.safe_path import validate_url


OutputFormat = Literal["markdown", "html", "text", "links"]
_VALID_FORMATS: tuple[str, ...] = ("markdown", "html", "text", "links")


class BloodBrowserScrapeToolInput(BaseModel):
    """Input schema for BloodBrowserScrapeTool."""

    website_url: str = Field(
        ...,
        description="Mandatory website URL to render and extract using Blood Browser.",
    )
    output_format: OutputFormat = Field(
        default="markdown",
        description="Output format to extract: markdown, html, text, or links.",
    )


class BloodBrowserScrapeTool(BaseTool):
    """Scrape and render JavaScript pages using Blood Browser (CLI or HTTP server)."""

    name: str = "BloodBrowserScrapeTool"
    description: str = (
        "A tool that renders and extracts web page content using Blood Browser "
        "(supports markdown, html, text, and links)."
    )
    args_schema: type[BaseModel] = BloodBrowserScrapeToolInput
    website_url: str | None = None
    output_format: OutputFormat = "markdown"
    server_url: str | None = None
    blood_path: str | None = None
    timeout: int = 30

    def __init__(
        self,
        website_url: str | None = None,
        output_format: OutputFormat = "markdown",
        server_url: str | None = None,
        blood_path: str | None = None,
        timeout: int = 30,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            output_format=output_format,
            server_url=server_url,
            blood_path=blood_path,
            timeout=timeout,
            **kwargs,
        )
        if website_url is not None:
            self.website_url = website_url
            self.description = (
                f"A tool that can be used to read {website_url}'s content "
                "using Blood Browser."
            )
            self._generate_description()

    def _resolve_executable(self) -> str:
        candidate = (
            self.blood_path
            or os.getenv("BLOOD_BROWSER_PATH")
            or shutil.which("blood-browser")
        )
        if candidate:
            return candidate
        raise RuntimeError(
            "Blood Browser executable not found. Install it from "
            "https://github.com/context-dot-dev/blood-browser, pass `blood_path=...`, "
            "set `BLOOD_BROWSER_PATH`, or pass `server_url=...`."
        )

    def _run(
        self,
        website_url: str | None = None,
        output_format: OutputFormat | None = None,
    ) -> str:
        target_url = website_url or self.website_url
        if not target_url:
            raise ValueError(
                "Website URL must be provided either during initialization or execution."
            )

        fmt = output_format or self.output_format
        if fmt not in _VALID_FORMATS:
            raise ValueError(
                f"Unsupported output_format {fmt!r}; expected one of {_VALID_FORMATS}."
            )

        validated_url = validate_url(target_url)

        if self.server_url:
            endpoint = f"{self.server_url.rstrip('/')}/v1/{fmt}"
            response = requests.post(
                endpoint,
                json={"url": validated_url},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.text

        executable = self._resolve_executable()
        result = subprocess.run(  # noqa: S603
            [executable, fmt, validated_url],
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=True,
        )
        return result.stdout
