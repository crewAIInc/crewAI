from unittest.mock import patch

from crewai_tools.rag.base_loader import BaseLoader
from crewai_tools.rag.loaders.docs_site_loader import DocsSiteLoader
from crewai_tools.rag.source_content import SourceContent
import pytest
from requests import Response


@pytest.mark.parametrize(
    "docs_url",
    ["https://docs.example.com/guide", "https://example.com/docs/guide?version=2"],
)
def test_load_preserves_document_source(docs_url: str) -> None:
    """Keep the original URL available for document attribution and replacement."""
    response = Response()
    response.status_code = 200
    response.url = docs_url
    response.encoding = "utf-8"
    response._content = (
        b"<html><title>Guide</title><main><h1>Getting started</h1>"
        b"<p>Install the package.</p></main></html>"
    )

    with patch(
        "crewai_tools.rag.loaders.docs_site_loader.safe_get", return_value=response
    ) as mock_get:
        result = DocsSiteLoader().load(SourceContent(docs_url))

    mock_get.assert_called_once_with(docs_url, timeout=30)
    assert "Install the package." in result.content
    assert result.source == docs_url
    assert result.metadata["source"] == docs_url
    assert result.doc_id == BaseLoader.generate_doc_id(docs_url, result.content)


def test_load_includes_same_site_absolute_nav_links_once() -> None:
    """Keep absolute same-site nav links; drop external and duplicate entries."""
    docs_url = "https://docs.example.com/guide"
    response = Response()
    response.status_code = 200
    response.url = docs_url
    response.encoding = "utf-8"
    response._content = (
        b"<html><title>Guide</title><body>"
        b'<nav class="sidebar">'
        b'<a href="/guide">Guide</a>'
        b'<a href="https://docs.example.com/api">API</a>'
        b'<a href="https://docs.example.com/api">API again</a>'
        b'<a href="https://github.com/example/project">GitHub</a>'
        b'<a href="mailto:docs@example.com">Mail</a>'
        b'<a href="#top">Top</a>'
        b"</nav>"
        b"<main><h1>Getting started</h1><p>Install the package.</p></main>"
        b"</body></html>"
    )

    with patch(
        "crewai_tools.rag.loaders.docs_site_loader.safe_get", return_value=response
    ):
        result = DocsSiteLoader().load(SourceContent(docs_url))

    assert "- Guide: https://docs.example.com/guide" in result.content
    assert "- API: https://docs.example.com/api" in result.content
    assert result.content.count("https://docs.example.com/api") == 1
    assert result.content.count("https://docs.example.com/guide") == 1
    assert "github.com/example" not in result.content
    assert "mailto:" not in result.content


@pytest.mark.parametrize(
    ("final_url", "api_url"),
    [
        ("https://docs.example.com/guide/", "https://docs.example.com/api"),
        ("https://help.example.com/v2/", "https://help.example.com/api"),
    ],
)
def test_nav_uses_redirect_destination_but_preserves_source(
    final_url: str, api_url: str
) -> None:
    requested = "https://docs.example.com/guide"
    response = Response()
    response.status_code = 200
    response.url = final_url
    response._content = (
        b'<nav><a href="install">Install</a><a href="/api">API</a>'
        b'<a href="https://other.example.com/">Other</a></nav>'
        b"<main>Getting started</main>"
    )

    with patch(
        "crewai_tools.rag.loaders.docs_site_loader.safe_get", return_value=response
    ):
        result = DocsSiteLoader().load(SourceContent(requested))

    assert f"- Install: {final_url}install" in result.content
    assert f"- API: {api_url}" in result.content
    assert "other.example.com" not in result.content
    assert result.source == result.metadata["source"] == requested
    assert result.doc_id == BaseLoader.generate_doc_id(requested, result.content)
