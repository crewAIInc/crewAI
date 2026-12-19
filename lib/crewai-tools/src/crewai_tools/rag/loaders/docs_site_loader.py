"""Documentation site loader."""

from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Tag
import requests

from crewai_tools.rag.base_loader import BaseLoader, LoaderResult
from crewai_tools.rag.source_content import SourceContent
from crewai_tools.security.safe_requests import safe_get


class DocsSiteLoader(BaseLoader):
    """Loader for documentation websites."""

    def load(self, source: SourceContent, **kwargs: Any) -> LoaderResult:  # type: ignore[override]
        """Load content from a documentation site.

        Args:
            source: Documentation site URL
            **kwargs: Additional arguments

        Returns:
            LoaderResult with documentation content
        """
        docs_url = source.source

        try:
            response = safe_get(docs_url, timeout=30)
            response.raise_for_status()
        except (requests.RequestException, ValueError) as e:
            raise ValueError(
                f"Unable to fetch documentation from {docs_url}: {e}"
            ) from e

        soup = BeautifulSoup(response.text, "html.parser")

        for script in soup(["script", "style"]):
            script.decompose()

        title = soup.find("title")
        title_text = title.get_text(strip=True) if title else "Documentation"

        main_content = None
        for selector in [
            "main",
            "article",
            '[role="main"]',
            ".content",
            "#content",
            ".documentation",
        ]:
            candidate = soup.select_one(selector)
            # An empty landmark (JS shell, placeholder) must not shadow
            # the real text elsewhere in the body.
            if candidate and candidate.get_text(strip=True):
                main_content = candidate
                break

        if not main_content:
            body = soup.find("body")
            if isinstance(body, Tag):
                main_content = body

        if not main_content:
            raise ValueError(
                f"Unable to extract content from documentation site: {docs_url}"
            )

        text_parts = [f"Title: {title_text}", ""]

        headings = main_content.find_all(["h1", "h2", "h3"])
        if headings:
            text_parts.append("Table of Contents:")
            for heading in headings[:15]:
                if not isinstance(heading, Tag):
                    continue
                level = int(heading.name[1])
                indent = "  " * (level - 1)
                text_parts.append(f"{indent}- {heading.get_text(strip=True)}")
            text_parts.append("")

        text = main_content.get_text(separator="\n", strip=True)
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        text_parts.extend(lines)

        nav_links = []
        seen_nav_links: set[str] = set()
        docs_netloc = urlparse(docs_url).netloc.lower()
        for nav_selector in ["nav", ".sidebar", ".toc", ".navigation"]:
            nav = soup.select_one(nav_selector)
            if nav:
                links = nav.find_all("a", href=True)
                for link in links[:20]:
                    if not isinstance(link, Tag):
                        continue
                    href = link.get("href", "")
                    if not isinstance(href, str):
                        continue
                    href = href.strip()
                    if not href or href.startswith(("#", "mailto:", "tel:")):
                        continue
                    # Documentation navs commonly use absolute URLs for
                    # same-site pages; resolving every href with urljoin
                    # keeps those, while the netloc check still leaves
                    # external links out of the related-pages list.
                    full_url = urljoin(docs_url, href)
                    parsed = urlparse(full_url)
                    if parsed.scheme not in ("http", "https"):
                        continue
                    if parsed.netloc.lower() != docs_netloc:
                        continue
                    # One nav element can match several selectors above
                    # (e.g. <nav class="sidebar">), and navs often repeat
                    # a page under different labels, so dedupe by URL.
                    if full_url in seen_nav_links:
                        continue
                    seen_nav_links.add(full_url)
                    nav_links.append(f"- {link.get_text(strip=True)}: {full_url}")

        if nav_links:
            text_parts.append("")
            text_parts.append("Related documentation pages:")
            text_parts.extend(nav_links[:10])

        content = "\n".join(text_parts)

        if len(content) > 100000:
            content = content[:100000] + "\n\n[Content truncated...]"

        return LoaderResult(
            content=content,
            source=docs_url,
            metadata={
                "source": docs_url,
                "title": title_text,
                "domain": urlparse(docs_url).netloc,
            },
            doc_id=self.generate_doc_id(source_ref=docs_url, content=content),
        )
