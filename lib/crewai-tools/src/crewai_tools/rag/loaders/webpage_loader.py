import re
from typing import Any, Final

from bs4 import BeautifulSoup

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.source_content import SourceContent
from crewai_tools.security.safe_requests import safe_get


_SPACES_PATTERN: Final[re.Pattern[str]] = re.compile(r"[ \t]+")
_NEWLINE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\s+\n\s+")


class WebPageLoader(BaseLoader):
    def load(self, source_content: SourceContent, **kwargs: Any) -> LoaderResult:  # type: ignore[override]
        url = source_content.source
        headers = kwargs.get(
            "headers",
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/96.0.4664.110 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.9",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )

        try:
            response = safe_get(url, timeout=15, headers=headers)
            response.raise_for_status()
            response.encoding = response.apparent_encoding

            soup = BeautifulSoup(response.text, "html.parser")

            for element in soup(["script", "style", "noscript", "template"]):
                element.decompose()

            # Content the page itself hides should not reach the index:
            # ``hidden`` / ``aria-hidden="true"`` subtrees are not visible
            # page text (menus, modals, SEO blocks, ...).
            for element in soup.select('[hidden], [aria-hidden="true"]'):
                element.decompose()

            # Inline styles are the most common way pages hide SEO blocks,
            # menus and modals; display:none / visibility:hidden subtrees
            # are just as invisible as the attribute-hidden ones above.
            for element in soup.select("[style]"):
                raw_style = element.get("style", "")
                style_text = (
                    raw_style
                    if isinstance(raw_style, str)
                    else " ".join(raw_style or [])
                )
                style = re.sub(r"\s+", "", style_text).lower()
                if "display:none" in style or "visibility:hidden" in style:
                    element.decompose()

            text = soup.get_text(" ")
            text = _SPACES_PATTERN.sub(" ", text)
            text = _NEWLINE_PATTERN.sub("\n", text)
            text = text.strip()

            title = (
                soup.title.string.strip() if soup.title and soup.title.string else ""
            )
            metadata = {
                "url": url,
                "title": title,
                "status_code": response.status_code,
                "content_type": response.headers.get("content-type", ""),
            }

            return LoaderResult(
                content=text,
                source=url,
                metadata=metadata,
                doc_id=self.generate_doc_id(source_ref=url, content=text),
            )

        except Exception as e:
            raise ValueError(f"Error loading webpage {url}: {e!s}") from e
